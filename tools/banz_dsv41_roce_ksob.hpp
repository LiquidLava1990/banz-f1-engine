// SPDX-License-Identifier: Apache-2.0
#pragma once
// Self-contained in-chain hardware `kSob` RoCEv2 AllReduce driver for DeepSeek-V4.1 TP4.
//
// Eliminates per-AllReduce host `roce_bar_` consensus, host PCIe BAR MMIO doorbell writes,
// host NIC CQ polling loops, and separate TPC reduction launch round-trips by compiling:
//   1. Strictly ordered 2x32b Scheduler-ARC `SchedCmdLbwWrite` NIC UMR doorbells (`dw0` at +0,
//      `dw1` commit at +4) driving dedicated isolated `G2NicCmplMode::kSob` QPs,
//   2. Hardware Sync Manager (`SM_MON`) `MON_ARM` + Scheduler-ARC `FENCE_WAIT` waiting on
//      16-bank ring `SOB[0..15]` (tracking peer RX `kSob`, plus either EDMA TX staging into a
//      disjoint per-bank TX buffer for RX-only `wait_target = n_active` or local TX ACK `kSob`
//      when staging is inactive so in-place `dst_va == src_va` reduction is race-free),
//   3. Causal `SOB[bank] = 0` reset strictly after `FENCE_WAIT` unblocks, and
//   4. Deterministic canonical rank-order `(((r0 + r1) + r2) + r3)` TPC reduction
//      (`banz_roce_reduce_bf16.o` for BF16 `mixer_allreduce`, `banz_fp32_sum4_ordered.o` for
//      FP32 `ffn_allreduce`) followed by `DISPATCH_BARRIER`
// into cached 256B-aligned device CCBs with O(1) in-place `dw0` (`wqe_pi`) patching.
//
// Fail-closed contract:
//   - Opt-in via `BANZ_DSV41_ROCE_KSOB=1` (default `0`: existing host-doorbell RoCE untouched).
//   - Requires `world == 4`, active `DirectHblRoce` backend with dedicated `kSob` QPs
//     (`RoceOrShmCollective::has_dedicated_ksob_qps()`), valid `compute0` SM1 SOB/monitor
//     resources, and unanimous 4-rank init consensus. Any failure leaves `ready() == false`
//     on all 4 ranks so callers cleanly fall back to `allreduce_device_bf16/fp32_deterministic_rank`.

#include "banz_dsv41_roce_fp32.hpp"

#include "banz/edma_sram_prefetch.hpp"
#include "banz/roce_inchain_doorbell.hpp"
#include "banz/scal_loader.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <bitset>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#if defined(__unix__)
#include <dlfcn.h>
#endif

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

namespace banz::dsv41 {

inline constexpr uint32_t kKsobWorldSize              = 4u;
inline constexpr uint32_t kKsobNumBanks               = 16u; // 16-bank large/RS+AG/multi-chunk ring
inline constexpr uint32_t kKsobBankMask               = kKsobNumBanks - 1u;
inline constexpr uint32_t kKsobSmallNumBanks          = 128u; // Dedicated 128-bank small-message (<= 64 KiB) ring
inline constexpr uint32_t kKsobSmallBankMask          = kKsobSmallNumBanks - 1u;
inline constexpr uint32_t kKsobMaxBanks               = kKsobSmallNumBanks;
inline constexpr size_t   kKsobSmallMaxBytes          = 65536u; // 64 KiB small-message ring ceiling
inline constexpr size_t   kKsobSmallSlotBytes         = 65536u; // 64 KiB/peer/bank (24 MiB RX + 8 MiB TX = 32 MiB HBM)
inline constexpr uint32_t kKsobSmallMinWqDepth        = 256u;   // Safe WQE headroom >= 2x small ring depth
inline constexpr size_t   kKsobMinSlotMiB             = 1u;
inline constexpr size_t   kKsobDefaultSlotMiB         = 3u;
inline constexpr size_t   kKsobMaxSlotMiB             = 64u;
inline constexpr size_t   kKsobDefaultSlotBytes       = kKsobDefaultSlotMiB * 1024u * 1024u; // 3 MiB/peer/bank (12 MiB RS+AG chunk)
inline constexpr size_t   kKsobDefaultMinBytes        = 4096u; // In-chain HW kSob floor (unlocks b=1 10-20 KiB & MtpDraft 50 KiB)
inline constexpr uint32_t kKsobDefaultSingleLinkBytes = 65536u; // 64 KiB: b=1 (10/20 KiB) 1L (6 LBW), b=8/96/2048 (>=80 KiB) 3L (18 LBW, 37.5 GB/s/peer)
inline constexpr size_t   kKsobDefaultNoHostWaitMaxBytes = 64u * 1024u * 1024u; // 64 MiB: b=1..2048 & MtpDraft use pre_sig + HW CG early retirement
inline constexpr size_t   kKsobDefaultRsAgMinBytes        = 262144u; // 256 KiB: b=1..24 use 1-hop DirectFullMesh + Fused Reduce; b=32/40/48/64/96/2048 use 2-phase RS+AG (2x less wire, 4x less reduce)
inline constexpr size_t   kKsobDefaultFusedReduceMaxBytes = 524288u; // 512 KiB: covers b<=24 BF16 & FP32-via-BF16 (and larger if RS_AG_MIN_BYTES explicitly raised) Direct-RX Fused Reduce
inline constexpr size_t   kKsobDefaultTxStageMaxBytes = 524288u; // 512 KiB: b=1/8/24 & MtpDraft EDMA-stage src->tx_bank[bank] for RX-only wait_target=n_active
inline constexpr size_t   kKsobDefaultMaxPayloadBytes = 64u * 1024u * 1024u; // 64 MiB: unlocks multi-chunk b=2048 (20 MiB BF16 / 40 MiB FP32)
inline constexpr uint32_t kKsobDefaultSplitFfnMinRows = 64u; // Min rows for SPLIT_FFN=2 override (activates b=64/96/2048, keeps b=48 at 1 phase)
inline constexpr uint32_t kKsobMaxActiveEndpoints     = (kKsobWorldSize - 1u) * banz::kG2LinksPerPeer; // 9
inline constexpr uint32_t kKsobSobSlotOffset          = 16u;  // Disjoint from CrossStream(0..3), Wave(4..12), PChain(top 24)
inline constexpr uint32_t kKsobMonSlotOffset          = 16u;  // Disjoint from CrossStream/Wave/EDMA(0..15), PChain(top 26)
inline constexpr uint32_t kKsobPchainTopSobs          = 24u;  // DirectScalCard::ChainSyncState top 24 SOBs
inline constexpr uint32_t kKsobPchainTopMons          = 26u;  // DirectScalCard::ChainSyncState top 26 monitors
// Minimum SM1 SOB pool size for combined Large-16 (16 RX + 1 pre + 16 AG) + Small-128 (128 RX + 1 pre)
// plus low-16 and top-24 guards: 40 + 16 + 1 + 16 + 128 + 1 = 202 SOBs.
inline constexpr uint32_t kKsobSmallMinSobPoolSize    =
    kKsobSobSlotOffset + kKsobPchainTopSobs + kKsobNumBanks + 1u + kKsobNumBanks + kKsobSmallNumBanks + 1u;
inline constexpr uint8_t  kKsobFenceId                = 60u;  // Disjoint from kChainFenceId(63), Wave(62), Compute1Wave(61)
inline constexpr uint32_t kKsobForbiddenSobLbw        = 0xFC107FE0u;
inline constexpr size_t   kKsobMaxCachedCcbs          = 1024u; // Covers 64 active shapes x 16 banks without exhausting SCAL shared pools
inline constexpr size_t   kKsobSmallMaxCachedCcbs     = 2048u; // Dedicated cache headroom for 128-bank small-message shapes (16 shapes x 128 banks)
inline constexpr std::chrono::seconds kKsobMeshWait{60};

static_assert((kKsobNumBanks >= 2u) && ((kKsobNumBanks & (kKsobNumBanks - 1u)) == 0u),
              "DSv4.1 kSob bank count must be a power of 2 >= 2");
static_assert((kKsobSmallNumBanks >= 2u) && ((kKsobSmallNumBanks & (kKsobSmallNumBanks - 1u)) == 0u) &&
                  (kKsobSmallNumBanks <= 255u),
              "DSv4.1 kSob small-ring bank count must be a power of 2 in [2..128]");
static_assert((kKsobSmallSlotBytes == 65536u) && ((kKsobSmallSlotBytes % 256u) == 0u),
              "DSv4.1 kSob small-ring slot must be 64 KiB and 256B-aligned");
static_assert(kKsobSmallMinSobPoolSize == 202u,
              "DSv4.1 kSob combined large+small SOB pool minimum must be 202 SOBs");
static_assert(kKsobFenceId < 61u && kKsobFenceId != static_cast<uint8_t>(::ge::kChainFenceId),
              "DSv4.1 kSob fence_id must be disjoint from existing Scheduler-ARC fences (61..63)");

enum class KsobRingClass : uint8_t {
    kLarge16  = 0u, // Legacy 16-bank ring for large (> 64 KiB), multi-chunk, or RS+AG collectives
    kSmall128 = 1u, // Dedicated 128-bank ring for <= 64 KiB DirectFullMesh decode collectives
};

// Opt-in lever: `BANZ_DSV41_ROCE_KSOB_SMALL_RING128=1` enables the dedicated 128-bank small-message
// (<= 64 KiB) kSob ring class alongside the existing 16-bank large/RS+AG ring (default `0` for A/B).
inline bool roce_ksob_small_ring128_on() noexcept {
    const char* v = std::getenv("BANZ_DSV41_ROCE_KSOB_SMALL_RING128");
    return v != nullptr && std::strcmp(v, "1") == 0;
}

// Opt-in lever: `BANZ_DSV41_ROCE_KSOB=1` enables the in-chain hardware kSob RoCEv2 driver.
// Unset, empty, `0`, or any other value returns `false` so existing host-doorbell RoCE is untouched.
inline bool roce_ksob_on() noexcept {
    const char* v = std::getenv("BANZ_DSV41_ROCE_KSOB");
    return v != nullptr && std::strcmp(v, "1") == 0;
}

// Track both requester TX ACK kSob (via RQ WQE) and responder RX kSob (via SQ WQE) on the same
// ping-pong SOB so in-place `dst_va == src_va` reduction is hardware race-free (default on).
// Setting `BANZ_DSV41_ROCE_KSOB_TX_SYNC=0` enables RX-only `wait_target = n_active` (eliminating
// RoCEv2 ACK RTT from FENCE_WAIT) for strictly disjoint out-of-place buffers (`src_va != dst_va`),
// while still fail-closed enforcing TX ACK sync whenever `[src_va, src_va+bytes)` overlaps dst.
inline bool roce_ksob_tx_sync_on() noexcept {
    const char* v = std::getenv("BANZ_DSV41_ROCE_KSOB_TX_SYNC");
    return v == nullptr || std::strcmp(v, "0") != 0;
}

// Opt-out lever (`BANZ_DSV41_ROCE_KSOB_NO_HOST_WAIT`, default ON = `1`):
// When `BANZ_DSV41_ROCE_KSOB_ASYNC=1` is active on force-ordered `compute0` and
// `BANZ_STEP_FAMILY_TIMING` is off, eliminates blocking per-call host `card_->wait_chain()` stalls
// by prepending a hardware Engine-to-Scheduler `pre_sig` TPC ECB fence (`TPC0 MSG_LONG(pre_sob, +1)
// -> MON_ARM(pre_sob >= 1) -> FENCE_WAIT(60, 1) -> pre_sob = 0`) strictly before NIC UMR doorbells
// and polling completed CG targets non-blockingly via `try_poll_compute_cg()`.
// Set `BANZ_DSV41_ROCE_KSOB_NO_HOST_WAIT=0` to revert to host `wait_chain()` before doorbells.
inline bool roce_ksob_no_host_wait_on() noexcept {
    const char* v = std::getenv("BANZ_DSV41_ROCE_KSOB_NO_HOST_WAIT");
    return v == nullptr || std::strcmp(v, "0") != 0;
}

// Maximum payload byte size eligible for `no_host_wait` (`BANZ_DSV41_ROCE_KSOB_NO_HOST_WAIT_MAX_BYTES`).
// Defaults to `262144` bytes (256 KiB): small decode payloads (`b=1..8`, `<= 160 KiB`, and 1U `MtpDraft`
// `<= 100 KiB`) skip host `wait_chain()` via the hardware `pre_sig` fence for -3.1 ms/step overlap, while
// larger batch payloads (`b=48/64/96`, `MtpDraft` 80/120 rows, `>= 480 KiB`) revert to host `wait_chain()`
// before doorbells. Setting `0` disables `no_host_wait` for all non-empty payloads.
inline size_t roce_ksob_no_host_wait_max_bytes() noexcept {
    const char* v = std::getenv("BANZ_DSV41_ROCE_KSOB_NO_HOST_WAIT_MAX_BYTES");
    if (v == nullptr || v[0] == '\0' || v[0] < '0' || v[0] > '9') return kKsobDefaultNoHostWaitMaxBytes;
    char* end = nullptr;
    const unsigned long long parsed = std::strtoull(v, &end, 10);
    if (end == v || *end != '\0') return kKsobDefaultNoHostWaitMaxBytes;
    return static_cast<size_t>(parsed);
}

// Token tracking an in-flight split kSob AllReduce between `kick_allreduce_async` (doorbells)
// and `finish_allreduce_async` (wait + deterministic TPC reduction, plus AG/tail chunks for RS+AG).
struct KsobInflightToken {
    bool     active             = false;
    bool     is_fp32            = false;
    bool     is_bf16_wire       = false;
    bool     is_rs_ag           = false;
    bool     is_tx_staged       = false;
    bool     is_deferred_reduce = false;
    bool     is_small_ring      = false;
    bool     effective_tx_sync  = true;
    uint32_t bank              = 0u;
    uint32_t active_links      = 0u;
    uint32_t bytes             = 0u;
    uint64_t call_seq          = 0ULL;
    uint64_t bank_cycle        = 0ULL;
    uint64_t src_va            = 0ULL;
    uint64_t dst_va            = 0ULL;
    size_t   numel             = 0u;
    size_t   total_numel       = 0u;
    size_t   max_chunk_elems   = 0u;
    uint64_t kick_target       = 0ULL;
    std::array<uint64_t, kKsobWorldSize> peer_dst_vas{};

    void reset() noexcept { *this = KsobInflightToken{}; }
};

// Opt-in asynchronous `compute0` submission (`BANZ_DSV41_ROCE_KSOB_ASYNC=1`, default OFF for
// fail-closed safety; requires `BANZ_DSV41_ROCE_KSOB=1`).
// Before emitting NIC doorbells (`SchedCmdLbwWrite`), waits for prior async producer chains on
// `compute0` (`wait_chain`) and any residual in-flight kSob CCB, then verifies the cross-rank
// per-rank `KsobMesh` bank generation barrier before returning asynchronously so post-AllReduce
// compute segments overlap with NIC RDMA + TPC reduction on force-ordered `compute0`.
inline bool roce_ksob_async_on() noexcept {
    if (!roce_ksob_on()) return false;
    const char* v = std::getenv("BANZ_DSV41_ROCE_KSOB_ASYNC");
    return v != nullptr && std::strcmp(v, "1") == 0;
}

// Minimum payload byte threshold for in-chain hardware kSob RoCEv2 (`BANZ_DSV41_ROCE_KSOB_MIN_BYTES`).
// Defaults to `4096` bytes when `roce_ksob_on()` is true (overriding the 65536 B host-AR threshold
// so small decode payloads like `b=1` 10-20 KiB and `MtpDraft` 50 KiB run on in-chain HW kSob).
// Returns `SIZE_MAX` (fail-closed) when `roce_ksob_on()` is false.
inline size_t roce_ksob_min_bytes() noexcept {
    if (!roce_ksob_on()) return std::numeric_limits<size_t>::max();
    const char* v = std::getenv("BANZ_DSV41_ROCE_KSOB_MIN_BYTES");
    if (v == nullptr || v[0] == '\0' || v[0] < '0' || v[0] > '9') return kKsobDefaultMinBytes;
    char* end = nullptr;
    const unsigned long long n = std::strtoull(v, &end, 10);
    if (end == v || *end != '\0') return kKsobDefaultMinBytes;
    return static_cast<size_t>(n);
}

// Optional RX staging slot size override (`BANZ_DSV41_ROCE_KSOB_SLOT_MIB`, default 3 MiB,
// clamped to [1..64] MiB; total RX arena = kKsobNumBanks * (world - 1) peers * slot_bytes).
inline size_t roce_ksob_slot_bytes() noexcept {
    const char* v = std::getenv("BANZ_DSV41_ROCE_KSOB_SLOT_MIB");
    if (v == nullptr || v[0] < '0' || v[0] > '9') return kKsobDefaultSlotBytes;
    char* end = nullptr;
    const unsigned long mib = std::strtoul(v, &end, 10);
    if (end == v || *end != '\0') return kKsobDefaultSlotBytes;
    const size_t clamped = std::clamp<size_t>(static_cast<size_t>(mib), kKsobMinSlotMiB, kKsobMaxSlotMiB);
    return clamped * 1024u * 1024u;
}

// Single-link payload threshold (`BANZ_DSV41_ROCE_KSOB_SINGLE_LINK_BYTES`, falling back to
// `BANZ_DSV41_ROCE_SINGLE_LINK_BYTES`, default `262144` bytes). Payloads strictly below this
// threshold use 1 link/peer (3 endpoints, 6 LBW writes) instead of 3 links/peer (9
// endpoints, 18 LBW writes). Set to `0` to force all provisioned links.
inline uint32_t roce_ksob_single_link_bytes() noexcept {
    auto parse_u32 = [](const char* v, uint32_t& out) noexcept -> bool {
        if (v == nullptr || v[0] == '\0' || v[0] < '0' || v[0] > '9') return false;
        char* end = nullptr;
        const unsigned long long n = std::strtoull(v, &end, 10);
        if (end == v || *end != '\0' || n > 0xFFFFFFFFULL) return false;
        out = static_cast<uint32_t>(n);
        return true;
    };
    uint32_t val = kKsobDefaultSingleLinkBytes;
    if (parse_u32(std::getenv("BANZ_DSV41_ROCE_KSOB_SINGLE_LINK_BYTES"), val)) return val;
    if (parse_u32(std::getenv("BANZ_DSV41_ROCE_SINGLE_LINK_BYTES"), val)) return val;
    return kKsobDefaultSingleLinkBytes;
}

// Opt-out lever (`BANZ_DSV41_ROCE_KSOB_RS_AG`, default ON = `1`):
// Enables 2-phase in-chain hardware kSob Reduce-Scatter + AllGather for payloads >=
// `BANZ_DSV41_ROCE_KSOB_RS_AG_MIN_BYTES`, cutting wire traffic 2x and TPC reduction work 4x
// with zero TX ACK RTT in Phase 1 while preserving canonical `(((r0+r1)+r2)+r3)` bit-exactness.
inline bool roce_ksob_rs_ag_on() noexcept {
    const char* v = std::getenv("BANZ_DSV41_ROCE_KSOB_RS_AG");
    return v == nullptr || std::strcmp(v, "0") != 0;
}

// Minimum payload byte threshold for in-chain kSob RS+AG (`BANZ_DSV41_ROCE_KSOB_RS_AG_MIN_BYTES`,
// default `262144` = 256 KiB). Payloads below this threshold (`b=1..24`, `<= 240 KiB`) use 1-hop DirectFullMesh.
inline size_t roce_ksob_rs_ag_min_bytes() noexcept {
    const char* v = std::getenv("BANZ_DSV41_ROCE_KSOB_RS_AG_MIN_BYTES");
    if (v == nullptr || v[0] == '\0' || v[0] < '0' || v[0] > '9') return kKsobDefaultRsAgMinBytes;
    char* end = nullptr;
    const unsigned long long n = std::strtoull(v, &end, 10);
    if (end == v || *end != '\0') return kKsobDefaultRsAgMinBytes;
    return static_cast<size_t>(std::max<unsigned long long>(n, banz::kG2MinScatterGatherBytes));
}

// Maximum payload bytes handled by in-chain kSob via multi-chunk pipelining
// (`BANZ_DSV41_ROCE_KSOB_MAX_BYTES`, default `67108864` = 64 MiB). Set to `0` to cap payloads
// at `rx_slot_bytes()` (disabling multi-chunk pipelining).
inline size_t roce_ksob_max_bytes() noexcept {
    const char* v = std::getenv("BANZ_DSV41_ROCE_KSOB_MAX_BYTES");
    if (v == nullptr || v[0] == '\0' || v[0] < '0' || v[0] > '9') return kKsobDefaultMaxPayloadBytes;
    char* end = nullptr;
    const unsigned long long n = std::strtoull(v, &end, 10);
    if (end == v || *end != '\0') return kKsobDefaultMaxPayloadBytes;
    return static_cast<size_t>(std::min<unsigned long long>(n, 0xFFFFFFFFULL));
}

// Opt-out lever (`BANZ_DSV41_ROCE_KSOB_WARM_ICACHE`, default ON = `1`):
// Uses warm TPC I-cache (`0x0Eu`: D/L/T invalidate only) for repeated reduction launches after
// one-time per-dtype cold prime (`0x0Fu`), eliminating 80+ 24-TPC I-cache flushes per step and
// halving `hbm_shared` slab usage for cached reduction PreparedLaunches.
inline bool roce_ksob_warm_icache_on() noexcept {
    const char* v = std::getenv("BANZ_DSV41_ROCE_KSOB_WARM_ICACHE");
    return v == nullptr || std::strcmp(v, "0") != 0;
}

// Opt-out lever (`BANZ_DSV41_ROCE_KSOB_RS_AG_DST_CACHE`, default ON = `1`):
// Caches peer `dst_va` tuples per `(dst_va, total_numel, elem_bytes, kernel_epoch)` after the
// first 4-rank RS+AG rendezvous so steady-state RS+AG calls skip the per-call CPU barrier spin
// (cutting `bank_wait_us` on b=96/2048 from ~10 ms to ~0 ms while remaining fail-closed against
// asymmetric VA reuse via non-blocking tagged `rs_ag_slot` publication).
inline bool roce_ksob_rs_ag_dst_cache_on() noexcept {
    const char* v = std::getenv("BANZ_DSV41_ROCE_KSOB_RS_AG_DST_CACHE");
    return v == nullptr || std::strcmp(v, "0") != 0;
}

// Opt-out lever (`BANZ_DSV41_ROCE_KSOB_TX_STAGE`, default ON = `1`):
// For 1-hop DirectFullMesh payloads <= `BANZ_DSV41_ROCE_KSOB_TX_STAGE_MAX_BYTES` where
// `src_va` and `dst_va` overlap, dispatches an in-chain TPC pre_sig fence followed by a
// compute-EDMA copy `src_va -> tx_bank[bank]` whose hardware `wr_comp` signals `pre_sob` before
// NIC doorbells (verified 100% coherent and -6.0 ms on b=8 live silicon).
inline bool roce_ksob_tx_stage_on() noexcept {
    const char* v = std::getenv("BANZ_DSV41_ROCE_KSOB_TX_STAGE");
    return v == nullptr || std::strcmp(v, "0") != 0;
}

// Maximum payload bytes eligible for in-chain EDMA TX staging
// (`BANZ_DSV41_ROCE_KSOB_TX_STAGE_MAX_BYTES`, default `524288` = 512 KiB). Set to `0` to disable.
inline size_t roce_ksob_tx_stage_max_bytes() noexcept {
    const char* v = std::getenv("BANZ_DSV41_ROCE_KSOB_TX_STAGE_MAX_BYTES");
    if (v == nullptr || v[0] == '\0' || v[0] < '0' || v[0] > '9') return kKsobDefaultTxStageMaxBytes;
    char* end = nullptr;
    const unsigned long long n = std::strtoull(v, &end, 10);
    if (end == v || *end != '\0') return kKsobDefaultTxStageMaxBytes;
    return static_cast<size_t>(std::min<unsigned long long>(n, 0xFFFFFFFFULL));
}

// Opt-out lever (`BANZ_DSV41_ROCE_FUSED_REDUCE`, default ON = `1`):
// Enables Direct-RX Fused RoCE AllReduce on single-chunk 1-hop DirectFullMesh payloads: skips the
// 5-EDMA `TX_STAGE` copy and standalone `pl_reduce` TPC launch, waits on the hardware `kSob` RX
// fence (`MON_ARM -> FENCE_WAIT -> SOB=0 -> DISPATCH_BARRIER`), and returns the peer/canonical RX
// VAs so the immediately following consumer (`mhc_ms_post_bf16` or `banz_dsv4_moe_combine_f32`)
// reduces all ranks directly in FP32 registers while writing to a disjoint output tensor.
inline bool roce_ksob_fused_reduce_on() noexcept {
    const char* v = std::getenv("BANZ_DSV41_ROCE_FUSED_REDUCE");
    return v == nullptr || std::strcmp(v, "0") != 0;
}

// Maximum payload byte size eligible for Direct-RX Fused RoCE AllReduce
// (`BANZ_DSV41_ROCE_FUSED_REDUCE_MAX_BYTES`, default `524288` = 512 KiB).
// Covers `b <= 24` BF16 (`<= 240 KiB`) and FP32-via-BF16 cleanly while keeping
// larger batch payloads (`b=32/40/48` `>= 320 KiB`) on 2-phase RS+AG (`RS_AG_MIN_BYTES=262144`).
// Set to `0` to disable Direct-RX Fused Reduce for all non-empty payloads.
inline size_t roce_ksob_fused_reduce_max_bytes() noexcept {
    const char* v = std::getenv("BANZ_DSV41_ROCE_FUSED_REDUCE_MAX_BYTES");
    if (v == nullptr || v[0] == '\0' || v[0] < '0' || v[0] > '9') return kKsobDefaultFusedReduceMaxBytes;
    char* end = nullptr;
    const unsigned long long n = std::strtoull(v, &end, 10);
    if (end == v || *end != '\0') return kKsobDefaultFusedReduceMaxBytes;
    return static_cast<size_t>(std::min<unsigned long long>(n, 0xFFFFFFFFULL));
}

// Minimum bucket row count for `BANZ_DSV41_ROCE_KSOB_SPLIT_FFN=2` on non-VMoE buckets
// (`BANZ_DSV41_ROCE_KSOB_SPLIT_FFN_MIN_ROWS`, default `64`). Keeps `b=48` (`B=8`) at 1 phase
// (avoiding an extra split barrier) while enabling split overlap on `b=64, 96, 2048`. Set to `0`
// to allow `SPLIT_FFN=2` on all buckets including `b=48`.
inline uint32_t roce_ksob_split_ffn_min_rows() noexcept {
    const char* v = std::getenv("BANZ_DSV41_ROCE_KSOB_SPLIT_FFN_MIN_ROWS");
    if (v == nullptr || v[0] == '\0' || v[0] < '0' || v[0] > '9') return kKsobDefaultSplitFfnMinRows;
    char* end = nullptr;
    const unsigned long long n = std::strtoull(v, &end, 10);
    if (end == v || *end != '\0' || n > 0xFFFFFFFFULL) return kKsobDefaultSplitFfnMinRows;
    return static_cast<uint32_t>(n);
}

// Split overlapped `ffn_allreduce` mode (`BANZ_DSV41_ROCE_KSOB_SPLIT_FFN`):
//   - `0`: disabled everywhere
//   - unset or `1` (default): enabled only when `vmoe_active` (`b=1..24`)
//   - `2`: enabled when `vmoe_active` OR `rows >= roce_ksob_split_ffn_min_rows()` (`b=64/96/2048`)
inline int roce_ksob_split_ffn_mode() noexcept {
    const char* v = std::getenv("BANZ_DSV41_ROCE_KSOB_SPLIT_FFN");
    if (v == nullptr || v[0] == '\0') return 1;
    if (std::strcmp(v, "0") == 0) return 0;
    if (std::strcmp(v, "2") == 0) return 2;
    return 1;
}

inline bool roce_ksob_split_ffn_active(uint32_t rows, bool vmoe_active) noexcept {
    const int mode = roce_ksob_split_ffn_mode();
    if (mode == 0) return false;
    if (mode == 2) return vmoe_active || rows >= roce_ksob_split_ffn_min_rows();
    return vmoe_active;
}

// Opt-out lever (`BANZ_DSV41_KSOB_FFN_AR_BF16`, default ON = `1`):
// Transports FP32 `ffn_allreduce` (`moe_y`) over in-chain hardware `kSob` RoCEv2 in BF16 across
// all buckets (`b=1..2048`): in-chain TPC cast FP32->BF16 into per-bank TX / RS+AG staging,
// half-byte BF16 RDMA (1-link `< 64 KiB` on `b=6`, RS+AG BF16 on `b=48..2048`), and in-chain
// BF16->FP32 reduction (or Direct-RX BF16 fused reduction in `moe_combine_shared`).
// Set `BANZ_DSV41_KSOB_FFN_AR_BF16=0` to use full FP32 wire transport (and `PREFILL_AR_BF16`).
inline bool roce_ksob_ffn_ar_bf16_on() noexcept {
    const char* v = std::getenv("BANZ_DSV41_KSOB_FFN_AR_BF16");
    return v == nullptr || std::strcmp(v, "0") != 0;
}

// Per-step / cumulative counters for Direct-RX Fused RoCE AllReduce diagnostics.
struct KsobFusedReduceStats {
    uint32_t total_calls      = 0u;
    uint32_t defer_candidates = 0u;
    uint32_t fused_total      = 0u;
    uint32_t fused_mixer      = 0u;
    uint32_t fused_moe        = 0u;
};

// Zero-wait ring telemetry counters tracking actual blocking stalls vs non-blocking bank reuse
// across the 16-bank large ring and dedicated 128-bank small-message ring.
struct KsobRingTelemetryStats {
    uint64_t ring_wrap_waits   = 0ULL; // Actual local CG wait or peer barrier spin on self-bank reuse
    uint64_t small_ring_calls  = 0ULL; // Chunks dispatched on dedicated 128-bank small-message ring
    uint64_t large_ring_calls  = 0ULL; // Chunks dispatched on 16-bank large/RS+AG/multi-chunk ring
    uint64_t alias_waits       = 0ULL; // Actual waits triggered by overlapping VA alias hazards
    uint64_t db_fifo_waits     = 0ULL; // Actual spins waiting for NIC DB FIFO credits
    uint64_t ccb_cache_misses  = 0ULL; // Newly compiled CCB entries (large + small caches)
    uint64_t bank_reuse_checks = 0ULL; // Calls where bank_cycle >= 1 (ready or waited)
};

// Metadata returned by `*_maybe_defer` when Direct-RX Fused RoCE AllReduce is active.
// All peer RDMA WRITEs for `bank` are strictly ordered before the next `compute0` op via the
// wait-only CCB's `FENCE_WAIT` + `DISPATCH_BARRIER`. Callers may bind `rank_va[0..world-1]` in
// canonical rank order (`rank_va[local_rank] == src_va`) for 0-ULP bit-exactness across all ranks,
// or `src_va` + `peer_va[0..n_peers-1]` in ascending peer rank order.
struct DeferredReduceInfo {
    bool     active        = false;
    bool     is_bf16       = false;
    uint32_t world         = 0u;
    uint32_t local_rank    = 0u;
    uint32_t n_peers       = 0u;
    uint32_t bank          = 0u;
    uint64_t src_va        = 0ULL;
    uint64_t peer_va[7]{};
    uint64_t rank_va[8]{};
    bool     is_small_ring = false;

    void reset() noexcept { *this = DeferredReduceInfo{}; }
};

namespace ksob_detail {

// Cached check for `BANZ_STEP_FAMILY_TIMING=1`: when active, `execute_allreduce` disables
// `async_submit_` early-return so `[FAM]` X-rays attribute exact `ALLREDUCE_NIC` time to the
// collective instead of leaking its GPU wait onto the immediately following `moe_combine_shared`.
inline bool step_family_timing_on() noexcept {
    static const bool enabled = []() noexcept {
        const char* v = std::getenv("BANZ_STEP_FAMILY_TIMING");
        return v != nullptr && std::strcmp(v, "1") == 0;
    }();
    return enabled;
}

// Matches `DirectScalCard::build_chain_ccb` (`BANZ_CHAIN_MT_BARRIER`, default ON): use `{MME, TPC}`
// two-group barriers instead of waking idle EDMA + ROTATOR ARCs on every AllReduce CCB.
inline bool use_mt_barrier_on() noexcept {
    static const bool enabled = []() noexcept {
        const char* v = std::getenv("BANZ_CHAIN_MT_BARRIER");
        return v == nullptr || v[0] != '0';
    }();
    return enabled;
}

inline bool va_ranges_overlap(uint64_t a_lo, uint64_t a_hi, uint64_t b_lo, uint64_t b_hi) noexcept {
    return a_lo < b_hi && b_lo < a_hi;
}

struct ScalStreamInfoAbi {
    const char* name;
    void*       scheduler_handle;
    unsigned    index;
    unsigned    type;
    unsigned    current_pi;
    void*       control_core_buffer;
    unsigned    submission_alignment;
    unsigned    command_alignment;
    unsigned    priority;
    bool        isDirectMode;
    uint64_t    fenceCounterAddress;
};

struct ScalSoPoolInfoAbi {
    void*       scal;
    unsigned    smIndex;
    uint64_t    smBaseAddr;
    const char* name;
    unsigned    size;
    unsigned    baseIdx;
    unsigned    dcoreIndex;
};

struct ScalControlCoreInfoV2Abi {
    void*       scal;
    const char* name;
    unsigned    idx;
    uint64_t    dccm_message_queue_address;
    unsigned    hdCore;
};

struct ScalBufferInfoAbi {
    void*    pool;
    uint32_t core_address;
    void*    host_address;
    uint64_t device_address;
};

struct ScalCgInfoV3Abi {
    void*    scheduler_handle;
    unsigned index_in_scheduler;
    unsigned sm;
    uint64_t sm_base_addr;
    unsigned sos_base;
    unsigned sos_num;
    unsigned long_so_sm;
    uint64_t long_so_sm_base_addr;
    unsigned long_so_index;
    uint64_t current_value;
    uint64_t tdr_value;
    bool     tdr_enabled;
    unsigned tdr_sos;
    uint64_t timeoutUs;
    bool     timeoutDisabled;
    bool     force_order;
    unsigned force_order_inc_value;
    unsigned num_slave_schedulers;
    void*    slave_schedulers[5];
    unsigned index_in_slave_schedulers[5];
    bool     isDirectMode;
};
static_assert(sizeof(ScalCgInfoV3Abi) == 0xA8, "ScalCgInfoV3Abi size mismatch with libscal.so 1.24.2");

struct ScalHostFenceCounterInfoAbi {
    const char*              name;
    unsigned                 sm;
    unsigned                 cq_index;
    unsigned                 so_index;
    unsigned                 master_monitor_index;
    const volatile uint64_t* ctr;
    const uint64_t*          request_counter;
    bool                     isr_enabled;
    uint64_t                 abi_tail_guard[8];
};

inline const volatile uint64_t* probe_scal_cg_counter_ptr(void* cg_handle,
                                                          const ScalCgInfoV3Abi& cg_info) noexcept {
    if (!cg_handle || cg_info.isDirectMode) return nullptr;
    const auto* base = reinterpret_cast<const uint8_t*>(cg_handle);
    auto rd_u32 = [&](size_t off) noexcept -> uint32_t {
        uint32_t v = 0u;
        std::memcpy(&v, base + off, sizeof(v));
        return v;
    };
    auto rd_u8 = [&](size_t off) noexcept -> uint8_t {
        return base[off];
    };
    auto rd_u64 = [&](size_t off) noexcept -> uint64_t {
        uint64_t v = 0ULL;
        std::memcpy(&v, base + off, sizeof(v));
        return v;
    };
    if (rd_u32(0x3cu) != cg_info.long_so_sm) return nullptr;
    if (rd_u32(0x40u) != cg_info.long_so_index) return nullptr;
    if ((rd_u8(0x50u) != 0u) != cg_info.tdr_enabled) return nullptr;
    if (cg_info.tdr_enabled && rd_u32(0x54u) != cg_info.tdr_sos) return nullptr;
    if (rd_u32(0xe0u) != cg_info.index_in_scheduler) return nullptr;
    if ((rd_u8(0xf0u) != 0u) != cg_info.force_order) return nullptr;
    if (rd_u32(0xf4u) != cg_info.force_order_inc_value) return nullptr;

    const uint64_t ptr_raw = rd_u64(0x48u);
    if (ptr_raw < 0x10000ULL || ptr_raw >= 0x0000800000000000ULL || (ptr_raw & 7ULL) != 0ULL) {
        return nullptr;
    }
    const auto* cand = reinterpret_cast<const volatile uint64_t*>(static_cast<uintptr_t>(ptr_raw));
    const uint64_t observed = __atomic_load_n(cand, __ATOMIC_ACQUIRE);
    if (observed == 0xFFFFFFFFFFFFFFFFULL || observed != cg_info.current_value) {
        return nullptr;
    }
    return cand;
}

inline void store_release_fence() noexcept {
    std::atomic_thread_fence(std::memory_order_release);
#if defined(__x86_64__) || defined(_M_X64)
    _mm_sfence();
#else
    std::atomic_thread_fence(std::memory_order_seq_cst);
#endif
}

inline void cpu_relax() noexcept {
#if defined(__x86_64__) || defined(_M_X64)
    _mm_pause();
#endif
}

inline bool is_hcl_loaded_in_process() noexcept {
#if defined(__unix__)
    const char* override_env = std::getenv("BANZ_ALLOW_PCHAIN_WITH_HCL");
    if (override_env != nullptr && std::strcmp(override_env, "1") == 0) return false;
    static constexpr const char* kLibs[] = {
        "libhcl.so", "/usr/lib/habanalabs/libhcl.so",
        "libhccl.so", "/usr/lib/habanalabs/libhccl.so",
    };
    for (const char* lib : kLibs) {
        void* h = ::dlopen(lib, RTLD_LAZY | RTLD_NOLOAD);
        if (h != nullptr) {
            ::dlclose(h);
            return true;
        }
    }
    (void)::dlerror();
#endif
    return false;
}

inline uint32_t lbw64_to_lbu32(uint64_t lbw64) noexcept {
    return banz::inchain_roce::kG2LbuWindowBase +
           static_cast<uint32_t>(lbw64 - banz::inchain_roce::kG2CfgBase);
}

inline bool compute_stripes(uint32_t payload_bytes,
                            uint32_t elem_bytes,
                            uint32_t active_links,
                            std::array<uint32_t, banz::kG2LinksPerPeer>& out_off,
                            std::array<uint32_t, banz::kG2LinksPerPeer>& out_len) noexcept {
    out_off = {};
    out_len = {};
    if (payload_bytes == 0u || elem_bytes == 0u || (payload_bytes % elem_bytes) != 0u ||
        active_links == 0u || active_links > banz::kG2LinksPerPeer) {
        return false;
    }
    if (active_links == 1u) {
        out_off[0] = 0u;
        out_len[0] = payload_bytes;
        return true;
    }
    uint32_t base = (payload_bytes / active_links) & ~(banz::kG2RdmaStripeAlignBytes - 1u);
    if (base == 0u) {
        base = (payload_bytes / active_links) & ~(elem_bytes - 1u);
    }
    if (base == 0u) return false;
    for (uint32_t li = 0u; li < active_links; ++li) {
        out_off[li] = li * base;
        out_len[li] = (li + 1u == active_links) ? (payload_bytes - out_off[li]) : base;
        if (out_len[li] == 0u || (out_len[li] % elem_bytes) != 0u) return false;
    }
    return true;
}

// Lockstep class selector identical across all 4 ranks: routes <= 64 KiB single-chunk
// DirectFullMesh traffic to the dedicated 128-bank small ring when active; all > 64 KiB,
// multi-chunk, and RS+AG traffic stays on the existing 16-bank large ring.
inline constexpr bool select_ksob_small_ring128(uint64_t total_wire_bytes,
                                                bool is_rs_ag,
                                                bool small_ring128_active) noexcept {
    return small_ring128_active && !is_rs_ag && total_wire_bytes > 0ULL &&
           total_wire_bytes <= static_cast<uint64_t>(kKsobSmallMaxBytes);
}

struct KsobSmallRingHbmBudget {
    uint64_t rx_bytes    = 0ULL;
    uint64_t tx_bytes    = 0ULL;
    uint64_t total_bytes = 0ULL;
};

// Computes usable NIC DB FIFO credits for a power-of-2 FIFO depth, honoring the 1-entry ring
// sentinel, hardware +1 CI lag guard (`kG2DbFifoValidatedExtraGuard`), and validated wave cap (61).
inline constexpr uint32_t ksob_usable_db_fifo_credits(uint32_t fifo_max_entries) noexcept {
    constexpr uint32_t kGuard = 1u + banz::inchain_roce::kG2DbFifoValidatedExtraGuard;
    if (fifo_max_entries < 4u || (fifo_max_entries & (fifo_max_entries - 1u)) != 0u ||
        fifo_max_entries <= kGuard) {
        return 0u;
    }
    const uint32_t avail = fifo_max_entries - kGuard;
    return (avail < banz::inchain_roce::kG2DbFifoValidatedWaveCap)
               ? avail
               : banz::inchain_roce::kG2DbFifoValidatedWaveCap;
}

// Polls/spins on a single endpoint's hardware `fifo_ci_ptr` until `needed_entries` DB FIFO credits
// are available (exact match to `wait_db_fifo_credits` in the per-call kSob path).
template <typename AbortPred>
inline bool wait_single_ep_db_fifo_credits(uint32_t hw_nic,
                                           uint32_t fifo_max_entries,
                                           uint32_t live_pi,
                                           const volatile uint32_t* ci_ptr,
                                           uint32_t needed_entries,
                                           double timeout_ms,
                                           AbortPred&& is_aborted,
                                           std::string* abort_msg_fn_err,
                                           bool& out_waited,
                                           std::string* err) {
    if (ci_ptr == nullptr) return true;
    const uint32_t usable_cap = ksob_usable_db_fifo_credits(fifo_max_entries);
    if (usable_cap == 0u) {
        if (err != nullptr) {
            *err = "prepare_inchain_ar_batch: invalid NIC DB FIFO size on hw_nic " +
                   std::to_string(hw_nic);
        }
        return false;
    }
    const uint32_t eff_need = (needed_entries == 0u) ? 1u
                                                     : ((needed_entries > usable_cap) ? usable_cap : needed_entries);
    if (banz::inchain_roce::has_db_fifo_credit_fast(fifo_max_entries, live_pi, *ci_ptr, eff_need)) {
        return true;
    }
    out_waited = true;
    const double clamped_ms = (std::isfinite(timeout_ms) && timeout_ms > 0.0)
                                  ? std::min(timeout_ms, 1.0e9)
                                  : 2000.0;
    const auto deadline = std::chrono::steady_clock::now() +
                          std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                              std::chrono::duration<double, std::milli>(clamped_ms));
    uint32_t spins = 0u;
    for (;;) {
        const uint32_t live_ci = *ci_ptr;
        if (banz::inchain_roce::has_db_fifo_credit_fast(fifo_max_entries, live_pi, live_ci, eff_need)) {
            return true;
        }
        if (is_aborted()) {
            if (err != nullptr && abort_msg_fn_err != nullptr) *err = *abort_msg_fn_err;
            return false;
        }
        if ((++spins & 0x3Fu) == 0u && std::chrono::steady_clock::now() >= deadline) {
            if (err != nullptr) {
                *err = "prepare_inchain_ar_batch: timed out waiting for " + std::to_string(eff_need) +
                       " NIC DB FIFO credits on hw_nic " + std::to_string(hw_nic) +
                       " (pi=" + std::to_string(live_pi) + " ci=" + std::to_string(live_ci) +
                       " max=" + std::to_string(fifo_max_entries) + ")";
            }
            return false;
        }
        cpu_relax();
    }
}

inline constexpr KsobSmallRingHbmBudget compute_small_ring128_hbm_budget(
    uint32_t world_size = kKsobWorldSize,
    uint32_t num_banks  = kKsobSmallNumBanks,
    size_t   slot_bytes = kKsobSmallSlotBytes) noexcept {
    const uint64_t peer_slots = (world_size > 1u) ? static_cast<uint64_t>(world_size - 1u) : 0ULL;
    const uint64_t rx = static_cast<uint64_t>(num_banks) * peer_slots * static_cast<uint64_t>(slot_bytes);
    const uint64_t tx = static_cast<uint64_t>(num_banks) * static_cast<uint64_t>(slot_bytes);
    return KsobSmallRingHbmBudget{rx, tx, rx + tx};
}

static_assert(compute_small_ring128_hbm_budget().rx_bytes == 24ULL * 1024ULL * 1024ULL,
              "Small 128-bank RX arena must be exactly 24 MiB");
static_assert(compute_small_ring128_hbm_budget().tx_bytes == 8ULL * 1024ULL * 1024ULL,
              "Small 128-bank TX arena must be exactly 8 MiB");
static_assert(compute_small_ring128_hbm_budget().total_bytes == 32ULL * 1024ULL * 1024ULL,
              "Small 128-bank total HBM budget must be exactly 32 MiB");

struct KsobSmallRingSobLayout {
    bool     valid           = false;
    uint32_t min_pool_sobs   = kKsobSmallMinSobPoolSize;
    uint32_t small_sob_first = 0u;
    uint32_t small_sob_last  = 0u;
    uint32_t small_pre_sob   = 0u;
    std::array<uint16_t, kKsobSmallNumBanks> sob_id{};
    std::array<uint64_t, kKsobSmallNumBanks> sob_lbw64{};
    std::array<uint32_t, kKsobSmallNumBanks> sob_lbw27{};
    std::array<uint32_t, kKsobSmallNumBanks> sob_lbu32{};
    uint16_t pre_sob_id      = 0u;
    uint64_t pre_sob_lbw64   = 0ULL;
    uint32_t pre_sob_lbw27   = 0u;
    uint32_t pre_sob_lbu32   = 0u;
    const char* reject_reason = nullptr;
};

// Pure fail-closed validator & address planner for the dedicated 128-bank small-message SOB slice.
// Layout inside SM1 `network_gp_sos_2` (base = `pool_base_idx`):
//   - [0 .. 15]   : 16 low-guard SOBs (CrossStream / Wave)
//   - [16 .. 31]  : 16 Large-16 RX SOBs
//   - [32]        : 1 Large-16 pre_sob
//   - [33 .. 48]  : 16 Large-16 AG SOBs
//   - [49 .. 176] : 128 Small-128 RX SOBs
//   - [177]       : 1 Small-128 independent pre_sob
//   - [size-24 .. size-1] : 24 top-guard SOBs (PChain)
// Requires `pool_size >= 202`, all IDs <= 8191, same 2048-SOB monitor group, valid LBW27, and no
// forbidden LBW address.
inline bool validate_and_plan_small_ring128_sobs(uint32_t sm_dcore,
                                                 uint32_t pool_base_idx,
                                                 uint32_t pool_size,
                                                 KsobSmallRingSobLayout& out) noexcept {
    out = KsobSmallRingSobLayout{};
    out.min_pool_sobs = kKsobSmallMinSobPoolSize;
    if (sm_dcore > banz::inchain_roce::kG2MaxDcoreIndex) {
        out.reject_reason = "sm_dcore exceeds Gaudi 2 DCORE limit";
        return false;
    }
    if (pool_size < kKsobSmallMinSobPoolSize) {
        out.reject_reason = "SM1 SOB pool smaller than 202 SOBs required for combined 16+128 rings";
        return false;
    }
    if (pool_base_idx > banz::inchain_roce::kG2MaxSobId) {
        out.reject_reason = "pool_base_idx exceeds Gaudi 2 SOB ID limit (8191)";
        return false;
    }
    const uint32_t large_sob_first = pool_base_idx + kKsobSobSlotOffset;
    const uint32_t small_sob_first = large_sob_first + (2u * kKsobNumBanks) + 1u;
    const uint32_t small_sob_last  = small_sob_first + (kKsobSmallNumBanks - 1u);
    const uint32_t small_pre_sob   = small_sob_last + 1u;
    const uint32_t top_guard_start = pool_base_idx + (pool_size - kKsobPchainTopSobs);
    if (small_pre_sob >= top_guard_start) {
        out.reject_reason = "small-ring SOB slice overlaps top-24 PChain guard";
        return false;
    }
    if (small_pre_sob > banz::inchain_roce::kG2MaxSobId) {
        out.reject_reason = "small-ring SOB index exceeds Gaudi 2 8191 SOB ID limit";
        return false;
    }
    if ((large_sob_first >> banz::inchain_roce::kG2SobBankGroupShift) !=
        (small_pre_sob >> banz::inchain_roce::kG2SobBankGroupShift)) {
        out.reject_reason = "small-ring SOBs cross 2048-SOB monitor group boundary";
        return false;
    }

    for (uint32_t b = 0u; b < kKsobSmallNumBanks; ++b) {
        const uint16_t sid = static_cast<uint16_t>(small_sob_first + b);
        out.sob_id[b]      = sid;
        if (!banz::inchain_roce::compute_sm_sob_addrs(
                sm_dcore, sid, out.sob_lbw64[b], out.sob_lbw27[b], out.sob_lbu32[b]) ||
            !banz::inchain_roce::validate_remote_sob_lbw27(out.sob_lbw27[b]) ||
            out.sob_lbu32[b] == kKsobForbiddenSobLbw) {
            out               = KsobSmallRingSobLayout{};
            out.min_pool_sobs = kKsobSmallMinSobPoolSize;
            out.reject_reason = "invalid or forbidden small-ring RX SOB LBW address";
            return false;
        }
    }
    out.pre_sob_id = static_cast<uint16_t>(small_pre_sob);
    if (!banz::inchain_roce::compute_sm_sob_addrs(
            sm_dcore, out.pre_sob_id, out.pre_sob_lbw64, out.pre_sob_lbw27, out.pre_sob_lbu32) ||
        !banz::inchain_roce::validate_remote_sob_lbw27(out.pre_sob_lbw27) ||
        out.pre_sob_lbu32 == kKsobForbiddenSobLbw) {
        out               = KsobSmallRingSobLayout{};
        out.min_pool_sobs = kKsobSmallMinSobPoolSize;
        out.reject_reason = "invalid or forbidden small-ring pre_sob LBW address";
        return false;
    }

    out.small_sob_first = small_sob_first;
    out.small_sob_last  = small_sob_last;
    out.small_pre_sob   = small_pre_sob;
    out.valid           = true;
    return true;
}

template <uint32_t NBanks>
struct KsobRingTracking {
    static_assert((NBanks >= 2u) && ((NBanks & (NBanks - 1u)) == 0u),
                  "KsobRingTracking bank count must be a power of 2 >= 2");
    static constexpr uint32_t kNumBanks = NBanks;
    static constexpr uint32_t kBankMask = NBanks - 1u;

    uint64_t                     ring_call_seq = 0ULL;
    std::array<uint64_t, NBanks> inflight_target{};
    std::array<uint64_t, NBanks> inflight_dst_lo{};
    std::array<uint64_t, NBanks> inflight_dst_hi{};
    std::array<uint64_t, NBanks> inflight_src_lo{};
    std::array<uint64_t, NBanks> inflight_src_hi{};
    std::array<bool, NBanks>     inflight_tx_unsynced{};
    std::array<uint64_t, NBanks> inflight_call_seq{};
    std::array<bool, NBanks>     deferred_pending{};
    std::array<uint64_t, NBanks> bank_cycle{};

    void reset_inflight() noexcept {
        inflight_target.fill(0ULL);
        inflight_dst_lo.fill(0ULL);
        inflight_dst_hi.fill(0ULL);
        inflight_src_lo.fill(0ULL);
        inflight_src_hi.fill(0ULL);
        inflight_tx_unsynced.fill(false);
        inflight_call_seq.fill(0ULL);
        deferred_pending.fill(false);
    }

    void reset_all() noexcept {
        ring_call_seq = 0ULL;
        reset_inflight();
        bank_cycle.fill(0ULL);
    }

    uint32_t next_bank() const noexcept {
        return static_cast<uint32_t>(ring_call_seq & kBankMask);
    }

    bool any_inflight() const noexcept {
        for (uint32_t b = 0u; b < NBanks; ++b) {
            if (inflight_target[b] != 0ULL) return true;
        }
        return false;
    }

    bool any_deferred_pending() const noexcept {
        for (uint32_t b = 0u; b < NBanks; ++b) {
            if (deferred_pending[b]) return true;
        }
        return false;
    }

    uint64_t max_target() const noexcept {
        uint64_t tgt = 0ULL;
        for (uint32_t b = 0u; b < NBanks; ++b) {
            if (inflight_target[b] > tgt) tgt = inflight_target[b];
        }
        return tgt;
    }
};

// Common VA/source-overlap hazard scanner using `std::bitset<kKsobMaxBanks>` (`128` bits) so
// bank indices >= 32 (`32..127`) never shift a 32-bit integer or invoke undefined behavior.
template <uint32_t NBanks>
inline void scan_ring_hazards(KsobRingTracking<NBanks>& ring,
                              KsobRingClass ring_class,
                              KsobRingClass target_class,
                              uint32_t target_bank,
                              uint64_t src_va,
                              uint64_t src_hi,
                              uint64_t dst_va,
                              uint64_t dst_hi,
                              bool no_host_wait_active,
                              bool compute_force_order,
                              bool split_inflight_active,
                              uint64_t global_call_seq,
                              uint64_t& self_need_tgt,
                              uint64_t& alias_need_tgt,
                              std::bitset<kKsobMaxBanks>& unsynced_src_barrier_mask) noexcept {
    static_assert(NBanks <= kKsobMaxBanks, "Ring bank count exceeds hazard bitset capacity");
    for (uint32_t ob = 0u; ob < NBanks; ++ob) {
        const uint64_t otgt = ring.inflight_target[ob];
        if (otgt == 0ULL) continue;
        const bool same_slot = (ring_class == target_class) && (ob == target_bank);
        if (!no_host_wait_active && !same_slot && otgt > alias_need_tgt) {
            const uint64_t o_lo = ring.inflight_dst_lo[ob];
            const uint64_t o_hi = ring.inflight_dst_hi[ob];
            if (va_ranges_overlap(o_lo, o_hi, src_va, src_hi) ||
                va_ranges_overlap(o_lo, o_hi, dst_va, dst_hi)) {
                alias_need_tgt = otgt;
            }
        }
        if (ring.inflight_tx_unsynced[ob] &&
            va_ranges_overlap(ring.inflight_src_lo[ob], ring.inflight_src_hi[ob], dst_va, dst_hi)) {
            // On force-ordered compute0, if at least one full-mesh kSob AllReduce (with hardware
            // FENCE_WAIT across all ranks) has executed strictly between `ob` and `global_call_seq`,
            // every peer causally completed `ob`'s FENCE_WAIT (proving our requester NIC finished
            // DMA-reading `ob`'s source VA) strictly before our intervening FENCE_WAIT unblocked.
            const bool causally_retired =
                !same_slot && compute_force_order && !split_inflight_active &&
                (global_call_seq >= ring.inflight_call_seq[ob] + 2ULL);
            if (causally_retired) {
                ring.inflight_tx_unsynced[ob] = false;
            } else {
                if (same_slot) {
                    if (otgt > self_need_tgt) self_need_tgt = otgt;
                } else {
                    if (otgt > alias_need_tgt) alias_need_tgt = otgt;
                }
                unsynced_src_barrier_mask.set(ob);
            }
        }
    }
}

// Per-collective 4-rank rendezvous mesh exchanging ping-pong RX HBM VAs and 27-bit SOB LBW
// offsets across ranks, with two-phase unanimous fail-closed consensus and per-bank cross-rank
// generation barriers preventing premature RDMA writes into peers' active `rx_arena[bank]`.
struct KsobMesh {
    std::mutex              mu;
    std::condition_variable cv;
    uint32_t                attached_ranks = 0u;
    uint32_t                phase1_arrived = 0u;
    uint32_t                phase2_arrived = 0u;
    bool                    phase1_all_ok  = true;
    bool                    phase2_all_ok  = true;
    uint32_t                ref_links               = 0u;
    size_t                  ref_slot_bytes          = 0u;
    size_t                  ref_min_bytes           = 0u;
    size_t                  ref_max_bytes           = 0u;
    uint32_t                ref_single_link_bytes   = 0u;
    size_t                  ref_rs_ag_min_bytes     = 0u;
    bool                    ref_rs_ag_ready         = false;
    size_t                  ref_tx_stage_max_bytes  = 0u;
    bool                    ref_tx_stage_ready      = false;
    size_t                  ref_bf16_tx_slot_bytes  = 0u;
    bool                    ref_bf16_wire_ready     = false;
    bool                    ref_small_ring128_ready = false;
    std::string             first_err;

    // rx_bank_va[dst_rank][bank][src_rank] (Large-16 ring)
    uint64_t rx_bank_va[kKsobWorldSize][kKsobNumBanks][kKsobWorldSize]{};
    // small_rx_bank_va[dst_rank][bank][src_rank] (Small-128 ring, 64 KiB/peer/bank)
    uint64_t small_rx_bank_va[kKsobWorldSize][kKsobSmallNumBanks][kKsobWorldSize]{};
    // bf16_ag_va[dst_rank] (fixed RS+AG BF16 wire destination buffer per rank)
    uint64_t bf16_ag_va[kKsobWorldSize]{};
    // sob_lbw27[dst_rank][bank] (Large-16 DirectFullMesh & RS phase)
    uint32_t sob_lbw27[kKsobWorldSize][kKsobNumBanks]{};
    // sob_ag_lbw27[dst_rank][bank] (Large-16 dedicated AG phase SOB for 2-phase RS+AG)
    uint32_t sob_ag_lbw27[kKsobWorldSize][kKsobNumBanks]{};
    // small_sob_lbw27[dst_rank][bank] (Small-128 disjoint RX SOBs)
    uint32_t small_sob_lbw27[kKsobWorldSize][kKsobSmallNumBanks]{};

    // Sealed once init finishes or aborts so subsequent sessions never collide with an old mesh.
    std::atomic<bool> sealed{false};

    // Per-rank monotonic bank completion watermarks, lock-free HW CG early-retirement state,
    // RS+AG peer dst_va rendezvous slots, and runtime diagnostics.
    struct alignas(64) RankSyncSlot {
        std::array<std::atomic<uint64_t>, kKsobNumBanks>      done_cycle{};
        // Published inflight completion target for `bank` at cycle `inflight_cycle[bank]`.
        // Allows peer ranks to observe hardware GPU completion of `bank` in ~5 ns via `hw_cg_ctr`
        // without waiting for this rank's CPU thread to enter its next AllReduce.
        std::array<std::atomic<uint64_t>, kKsobNumBanks>      inflight_target{};
        std::array<std::atomic<uint64_t>, kKsobNumBanks>      inflight_cycle{};
        // Independent 128-bank small-message ring synchronization slots.
        std::array<std::atomic<uint64_t>, kKsobSmallNumBanks> small_done_cycle{};
        std::array<std::atomic<uint64_t>, kKsobSmallNumBanks> small_inflight_target{};
        std::array<std::atomic<uint64_t>, kKsobSmallNumBanks> small_inflight_cycle{};
        std::atomic<const volatile uint64_t*>                 hw_cg_ctr{nullptr};
        std::atomic<uint32_t>                                 hw_cg_readers{0u};
        struct alignas(64) RsAgSlot {
            std::atomic<uint64_t> dst_va{0ULL};
            std::atomic<uint64_t> numel_elem{0ULL};
            std::atomic<uint64_t> seq{std::numeric_limits<uint64_t>::max()};
        };
        std::array<RsAgSlot, kKsobNumBanks>                   rs_ag_slot{};
        alignas(64) std::atomic<uint64_t>                     call_seq{0ULL};
        std::atomic<uint64_t>                                 last_bytes{0ULL};
        std::atomic<uint32_t>                                 last_bank{0u};
        std::atomic<uint32_t>                                 active_links{0u};
        std::atomic<uint32_t>                                 in_barrier{0u};
    };
    std::array<RankSyncSlot, kKsobWorldSize> rank_sync{};
    alignas(64) std::atomic<bool>            aborted{false};
    alignas(64) std::atomic<int32_t>         abort_rank{-1};
    mutable std::mutex                       abort_mu;
    std::string                              abort_reason;

    static constexpr uint32_t ring_bank_count(KsobRingClass rc) noexcept {
        return (rc == KsobRingClass::kSmall128) ? kKsobSmallNumBanks : kKsobNumBanks;
    }

    static std::atomic<uint64_t>& done_cycle_atom(RankSyncSlot& slot,
                                                  uint32_t bank,
                                                  KsobRingClass rc) noexcept {
        return (rc == KsobRingClass::kSmall128) ? slot.small_done_cycle[bank] : slot.done_cycle[bank];
    }

    static const std::atomic<uint64_t>& done_cycle_atom(const RankSyncSlot& slot,
                                                        uint32_t bank,
                                                        KsobRingClass rc) noexcept {
        return (rc == KsobRingClass::kSmall128) ? slot.small_done_cycle[bank] : slot.done_cycle[bank];
    }

    static std::atomic<uint64_t>& inflight_target_atom(RankSyncSlot& slot,
                                                       uint32_t bank,
                                                       KsobRingClass rc) noexcept {
        return (rc == KsobRingClass::kSmall128) ? slot.small_inflight_target[bank] : slot.inflight_target[bank];
    }

    static std::atomic<uint64_t>& inflight_cycle_atom(RankSyncSlot& slot,
                                                      uint32_t bank,
                                                      KsobRingClass rc) noexcept {
        return (rc == KsobRingClass::kSmall128) ? slot.small_inflight_cycle[bank] : slot.inflight_cycle[bank];
    }

    void note_fail_locked(bool& flag, const std::string& msg) {
        flag = false;
        if (first_err.empty() && !msg.empty()) first_err = msg;
    }

    void reset_runtime_sync() noexcept {
        for (auto& slot : rank_sync) {
            for (auto& dc : slot.done_cycle) {
                dc.store(0ULL, std::memory_order_relaxed);
            }
            for (auto& it : slot.inflight_target) {
                it.store(0ULL, std::memory_order_relaxed);
            }
            for (auto& ic : slot.inflight_cycle) {
                ic.store(0ULL, std::memory_order_relaxed);
            }
            for (auto& dc : slot.small_done_cycle) {
                dc.store(0ULL, std::memory_order_relaxed);
            }
            for (auto& it : slot.small_inflight_target) {
                it.store(0ULL, std::memory_order_relaxed);
            }
            for (auto& ic : slot.small_inflight_cycle) {
                ic.store(0ULL, std::memory_order_relaxed);
            }
            for (auto& rs : slot.rs_ag_slot) {
                rs.dst_va.store(0ULL, std::memory_order_relaxed);
                rs.numel_elem.store(0ULL, std::memory_order_relaxed);
                rs.seq.store(std::numeric_limits<uint64_t>::max(), std::memory_order_relaxed);
            }
            slot.call_seq.store(0ULL, std::memory_order_relaxed);
            slot.last_bytes.store(0ULL, std::memory_order_relaxed);
            slot.last_bank.store(0u, std::memory_order_relaxed);
            slot.active_links.store(0u, std::memory_order_relaxed);
            slot.in_barrier.store(0u, std::memory_order_relaxed);
        }
        {
            std::lock_guard<std::mutex> lock(abort_mu);
            abort_reason.clear();
        }
        abort_rank.store(-1, std::memory_order_relaxed);
        aborted.store(false, std::memory_order_release);
    }

    void attach_hw_cg_ctr(uint32_t rank, const volatile uint64_t* ctr) noexcept {
        if (rank >= kKsobWorldSize) return;
        rank_sync[rank].hw_cg_ctr.store(ctr, std::memory_order_seq_cst);
    }

    void detach_hw_cg_ctr(uint32_t rank) noexcept {
        if (rank >= kKsobWorldSize) return;
        auto& slot = rank_sync[rank];
        slot.hw_cg_ctr.store(nullptr, std::memory_order_seq_cst);
        while (slot.hw_cg_readers.load(std::memory_order_seq_cst) != 0u) {
            cpu_relax();
        }
    }

    // Publishes `rank`'s inflight CG completion target for `bank` at cycle `cycle` (where
    // `cycle` is the post-increment `bank_cycle[bank]` that `wait_bank_generation_barrier`
    // will later query). Only called once the final CCB consuming `bank` has been submitted.
    void publish_bank_inflight(uint32_t rank,
                               uint32_t bank,
                               uint64_t cycle,
                               uint64_t target,
                               KsobRingClass rc = KsobRingClass::kLarge16) noexcept {
        if (rank >= kKsobWorldSize || bank >= ring_bank_count(rc) || cycle == 0ULL || target == 0ULL) return;
        auto& slot = rank_sync[rank];
        inflight_cycle_atom(slot, bank, rc).store(0ULL, std::memory_order_release);
        inflight_target_atom(slot, bank, rc).store(target, std::memory_order_release);
        inflight_cycle_atom(slot, bank, rc).store(cycle, std::memory_order_release);
    }

    void clear_bank_inflight(uint32_t rank,
                             uint32_t bank,
                             KsobRingClass rc = KsobRingClass::kLarge16) noexcept {
        if (rank >= kKsobWorldSize || bank >= ring_bank_count(rc)) return;
        auto& slot = rank_sync[rank];
        inflight_cycle_atom(slot, bank, rc).store(0ULL, std::memory_order_release);
        inflight_target_atom(slot, bank, rc).store(0ULL, std::memory_order_release);
    }

    // Wait-free ~5 ns hardware check: returns true iff `peer`'s compute0 CG host fence counter
    // has already passed `peer`'s published completion target for `(bank, expected_cycle)`.
    bool try_observe_peer_hw_bank_done(uint32_t peer,
                                       uint32_t bank,
                                       uint64_t expected_cycle,
                                       KsobRingClass rc = KsobRingClass::kLarge16) noexcept {
        if (peer >= kKsobWorldSize || bank >= ring_bank_count(rc) || expected_cycle == 0ULL) return false;
        auto& slot = rank_sync[peer];
        // Pre-check cycle and counter pointer with plain acquire loads before bumping `hw_cg_readers`
        // so spinning threads never cause cross-core LOCK XADD cache-line bouncing.
        if (inflight_cycle_atom(slot, bank, rc).load(std::memory_order_acquire) != expected_cycle) return false;
        if (slot.hw_cg_ctr.load(std::memory_order_acquire) == nullptr) return false;
        slot.hw_cg_readers.fetch_add(1u, std::memory_order_seq_cst);
        const volatile uint64_t* ctr = slot.hw_cg_ctr.load(std::memory_order_seq_cst);
        bool done = false;
        if (ctr != nullptr) {
            const uint64_t cyc1 = inflight_cycle_atom(slot, bank, rc).load(std::memory_order_acquire);
            if (cyc1 == expected_cycle) {
                const uint64_t tgt  = inflight_target_atom(slot, bank, rc).load(std::memory_order_acquire);
                const uint64_t cyc2 = inflight_cycle_atom(slot, bank, rc).load(std::memory_order_acquire);
                if (cyc2 == expected_cycle && tgt != 0ULL) {
                    const uint64_t hw_val = __atomic_load_n(ctr, __ATOMIC_ACQUIRE);
                    if (hw_val != 0xFFFFFFFFFFFFFFFFULL && hw_val >= tgt) {
                        done = true;
                    }
                }
            }
        }
        slot.hw_cg_readers.fetch_sub(1u, std::memory_order_release);
        return done;
    }

    static constexpr uint64_t kRsAgSeqHitFlag = (1ULL << 63);

    // Non-blocking ~3 ns publication used when a rank takes its cached RS+AG peer `dst_va`
    // fast path: never spins waiting on peers, while allowing any peer that unexpectedly misses
    // to immediately observe the cache-hit flag and fail closed rather than hanging or racing.
    void publish_rs_ag_dst_va_hit(uint32_t rank,
                                  uint32_t bank,
                                  uint64_t seq_tag,
                                  uint64_t dst_va,
                                  size_t total_numel,
                                  uint32_t elem_bytes) noexcept {
        if (rank >= kKsobWorldSize || bank >= kKsobNumBanks || (seq_tag & kRsAgSeqHitFlag) != 0ULL) {
            return;
        }
        const uint64_t my_tag = (static_cast<uint64_t>(total_numel) << 4u) |
                                static_cast<uint64_t>(elem_bytes & 0xFu);
        auto& my_slot = rank_sync[rank].rs_ag_slot[bank];
        my_slot.dst_va.store(dst_va, std::memory_order_relaxed);
        my_slot.numel_elem.store(my_tag, std::memory_order_relaxed);
        my_slot.seq.store(seq_tag | kRsAgSeqHitFlag, std::memory_order_release);
    }

    // Exchanges and strictly validates per-rank `dst_va` + `(total_numel, elem_bytes)` across
    // all `world` ranks for 2-phase RS+AG AllGather. Caller must already have passed
    // `wait_bank_generation_barrier(bank)` so `rs_ag_slot[bank]` from prior cycles is idle.
    bool exchange_rs_ag_dst_va(uint32_t rank,
                               uint32_t bank,
                               uint64_t seq_tag,
                               uint64_t dst_va,
                               size_t total_numel,
                               uint32_t elem_bytes,
                               uint32_t world,
                               double timeout_ms,
                               std::array<uint64_t, kKsobWorldSize>& out_peer_dst_va,
                               std::string* err = nullptr) {
        out_peer_dst_va.fill(0ULL);
        if (bank >= kKsobNumBanks || world == 0u || world > kKsobWorldSize || rank >= world ||
            dst_va == 0ULL || total_numel == 0u || (elem_bytes != 2u && elem_bytes != 4u) ||
            (seq_tag & kRsAgSeqHitFlag) != 0ULL) {
            const std::string msg = "Dsv41KsobAllReduce: invalid parameters in RS+AG dst_va exchange";
            signal_abort(rank, msg);
            if (err != nullptr) *err = msg;
            return false;
        }
        if (aborted.load(std::memory_order_acquire)) {
            if (err != nullptr) *err = abort_summary();
            return false;
        }

        const uint64_t my_tag = (static_cast<uint64_t>(total_numel) << 4u) |
                                static_cast<uint64_t>(elem_bytes & 0xFu);
        auto& my_slot = rank_sync[rank].rs_ag_slot[bank];
        my_slot.dst_va.store(dst_va, std::memory_order_relaxed);
        my_slot.numel_elem.store(my_tag, std::memory_order_relaxed);
        my_slot.seq.store(seq_tag, std::memory_order_release);

        auto all_published = [&]() noexcept -> bool {
            for (uint32_t r = 0u; r < world; ++r) {
                const uint64_t s = rank_sync[r].rs_ag_slot[bank].seq.load(std::memory_order_acquire);
                if (s == std::numeric_limits<uint64_t>::max() ||
                    (s & ~kRsAgSeqHitFlag) != seq_tag) {
                    return false;
                }
            }
            return true;
        };

        if (!all_published()) {
            const double clamped_ms = (std::isfinite(timeout_ms) && timeout_ms > 0.0)
                                          ? std::min(timeout_ms, 1.0e9)
                                          : 30000.0;
            bool has_deadline = false;
            std::chrono::steady_clock::time_point deadline{};
            uint32_t spins = 0u;
            for (;;) {
                if (all_published()) break;
                if (aborted.load(std::memory_order_acquire)) {
                    if (err != nullptr) *err = abort_summary();
                    return false;
                }
                if (!has_deadline) {
                    deadline = std::chrono::steady_clock::now() +
                               std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                                   std::chrono::duration<double, std::milli>(clamped_ms));
                    has_deadline = true;
                } else if ((++spins & 0x3Fu) == 0u &&
                           std::chrono::steady_clock::now() >= deadline) {
                    const std::string msg =
                        "Dsv41KsobAllReduce: timed out after " +
                        std::to_string(static_cast<uint64_t>(clamped_ms)) +
                        "ms in RS+AG dst_va exchange (rank=" + std::to_string(rank) +
                        " bank=" + std::to_string(bank) + " seq=" + std::to_string(seq_tag) + ")";
                    std::fprintf(stderr, "[ERROR] %s\n", msg.c_str());
                    std::fflush(stderr);
                    signal_abort(rank, msg);
                    if (err != nullptr) *err = msg;
                    return false;
                }
                cpu_relax();
            }
        }

        if (aborted.load(std::memory_order_acquire)) {
            if (err != nullptr) *err = abort_summary();
            return false;
        }
        for (uint32_t r = 0u; r < world; ++r) {
            const auto& ps   = rank_sync[r].rs_ag_slot[bank];
            const uint64_t pseq = ps.seq.load(std::memory_order_acquire);
            if (r != rank && (pseq & kRsAgSeqHitFlag) != 0ULL) {
                const std::string msg =
                    "Dsv41KsobAllReduce: asymmetric RS+AG dst_va cache hit on peer " +
                    std::to_string(r) + " while rank " + std::to_string(rank) +
                    " missed (bank=" + std::to_string(bank) + " seq=" + std::to_string(seq_tag) +
                    "; disable BANZ_DSV41_ROCE_KSOB_RS_AG_DST_CACHE=0 for dynamic per-call VAs)";
                signal_abort(rank, msg);
                if (err != nullptr) *err = msg;
                return false;
            }
            const uint64_t pva  = ps.dst_va.load(std::memory_order_relaxed);
            const uint64_t ptag = ps.numel_elem.load(std::memory_order_relaxed);
            if (pva == 0ULL || ptag != my_tag) {
                const std::string msg =
                    "Dsv41KsobAllReduce: cross-rank RS+AG dst_va/shape mismatch on peer " +
                    std::to_string(r) + " (bank=" + std::to_string(bank) +
                    " seq=" + std::to_string(seq_tag) + ")";
                signal_abort(rank, msg);
                if (err != nullptr) *err = msg;
                return false;
            }
            out_peer_dst_va[r] = pva;
        }
        return true;
    }

    void signal_abort(uint32_t rank = 0xFFFFFFFFu, const std::string& reason = {}) noexcept {
        if (rank < kKsobWorldSize) {
            int32_t expected = -1;
            (void)abort_rank.compare_exchange_strong(
                expected, static_cast<int32_t>(rank), std::memory_order_acq_rel);
        }
        if (!reason.empty()) {
            try {
                std::lock_guard<std::mutex> lock(abort_mu);
                if (abort_reason.empty()) abort_reason = reason;
            } catch (...) {
            }
        }
        aborted.store(true, std::memory_order_release);
    }

    std::string abort_summary() const {
        const int32_t ar = abort_rank.load(std::memory_order_acquire);
        std::string   why;
        {
            std::lock_guard<std::mutex> lock(abort_mu);
            why = abort_reason;
        }
        std::string out = "Dsv41KsobAllReduce: peer rank aborted";
        if (ar >= 0) out += " (origin_rank=" + std::to_string(ar) + ")";
        if (!why.empty()) out += ": " + why;
        return out;
    }

    // Monotonically publishes that `rank` has finished local `compute0` consumption of `bank`
    // through cycle `completed_cycle - 1` (`done_cycle[bank] >= completed_cycle`). Idempotent.
    void mark_bank_done(uint32_t rank,
                        uint32_t bank,
                        uint64_t completed_cycle,
                        KsobRingClass rc = KsobRingClass::kLarge16) noexcept {
        if (rank >= kKsobWorldSize || bank >= ring_bank_count(rc) || completed_cycle == 0ULL) return;
        auto&    atom = done_cycle_atom(rank_sync[rank], bank, rc);
        uint64_t cur  = atom.load(std::memory_order_relaxed);
        while (cur < completed_cycle &&
               !atom.compare_exchange_weak(cur, completed_cycle,
                                           std::memory_order_release,
                                           std::memory_order_relaxed)) {
        }
    }

    void record_call_telemetry(uint32_t rank,
                               uint64_t call_seq,
                               uint32_t bank,
                               uint64_t bytes,
                               uint32_t active_links) noexcept {
        if (rank >= kKsobWorldSize) return;
        auto& slot = rank_sync[rank];
        slot.call_seq.store(call_seq, std::memory_order_relaxed);
        slot.last_bytes.store(bytes, std::memory_order_relaxed);
        slot.last_bank.store(bank, std::memory_order_relaxed);
        slot.active_links.store(active_links, std::memory_order_relaxed);
    }

    std::string format_barrier_diagnostics(uint32_t rank,
                                           uint32_t bank,
                                           uint64_t expected_cycle,
                                           uint32_t world,
                                           double timeout_ms,
                                           KsobRingClass rc = KsobRingClass::kLarge16) const {
        const uint32_t w         = std::min<uint32_t>(world, kKsobWorldSize);
        const uint32_t nbanks    = ring_bank_count(rc);
        const uint32_t safe_bank = (bank < nbanks) ? bank : 0u;
        const uint32_t prev_bank = (safe_bank + nbanks - 1u) & (nbanks - 1u);
        std::string msg = "Dsv41KsobAllReduce: timed out after " +
                          std::to_string(static_cast<uint64_t>(timeout_ms)) +
                          "ms in cross-rank bank generation barrier (ring=" +
                          std::string(rc == KsobRingClass::kSmall128 ? "small128" : "large16") +
                          " rank=" + std::to_string(rank) +
                          " bank=" + std::to_string(bank) +
                          " expected_gen=" + std::to_string(expected_cycle) +
                          " observed_bank_gens=[";
        for (uint32_t r = 0u; r < w; ++r) {
            if (r > 0u) msg += ",";
            msg += std::to_string(done_cycle_atom(rank_sync[r], safe_bank, rc).load(std::memory_order_acquire));
        }
        msg += "] prev_bank_gens=[";
        for (uint32_t r = 0u; r < w; ++r) {
            if (r > 0u) msg += ",";
            msg += std::to_string(done_cycle_atom(rank_sync[r], prev_bank, rc).load(std::memory_order_acquire));
        }
        msg += "] call_seqs=[";
        for (uint32_t r = 0u; r < w; ++r) {
            if (r > 0u) msg += ",";
            msg += std::to_string(rank_sync[r].call_seq.load(std::memory_order_relaxed));
        }
        msg += "] last_banks=[";
        for (uint32_t r = 0u; r < w; ++r) {
            if (r > 0u) msg += ",";
            msg += std::to_string(rank_sync[r].last_bank.load(std::memory_order_relaxed));
        }
        msg += "] last_bytes=[";
        for (uint32_t r = 0u; r < w; ++r) {
            if (r > 0u) msg += ",";
            msg += std::to_string(rank_sync[r].last_bytes.load(std::memory_order_relaxed));
        }
        msg += "] active_links=[";
        for (uint32_t r = 0u; r < w; ++r) {
            if (r > 0u) msg += ",";
            msg += std::to_string(rank_sync[r].active_links.load(std::memory_order_relaxed));
        }
        msg += "] in_barrier=[";
        for (uint32_t r = 0u; r < w; ++r) {
            if (r > 0u) msg += ",";
            msg += std::to_string(rank_sync[r].in_barrier.load(std::memory_order_relaxed));
        }
        msg += "])";
        return msg;
    }

    // Waits until all `world` ranks have completed local `compute0` consumption of `bank` for
    // cycle `bank_cycle - 1`. On `bank_cycle == 0` (first use of `bank`), returns immediately
    // unless `aborted` is raised. Fails fast if `aborted` is set by any peer or if `timeout_ms`
    // elapses (logging exact rank/bank/expected/observed gens to stderr and signaling `aborted`
    // so waiting peers wake up immediately without hanging).
    bool wait_bank_generation_barrier(uint32_t rank,
                                      uint32_t bank,
                                      uint64_t bank_cycle,
                                      uint32_t world,
                                      double timeout_ms,
                                      std::string* err = nullptr,
                                      KsobRingClass rc = KsobRingClass::kLarge16,
                                      bool* out_waited = nullptr) {
        if (out_waited != nullptr) *out_waited = false;
        const uint32_t nbanks = ring_bank_count(rc);
        if (bank >= nbanks || world == 0u || world > kKsobWorldSize || rank >= world) {
            const std::string msg =
                "Dsv41KsobAllReduce: invalid rank/bank/world in bank barrier (rank=" +
                std::to_string(rank) + " bank=" + std::to_string(bank) +
                " nbanks=" + std::to_string(nbanks) +
                " world=" + std::to_string(world) + ")";
            signal_abort(rank, msg);
            if (err != nullptr) *err = msg;
            return false;
        }
        if (aborted.load(std::memory_order_acquire)) {
            if (err != nullptr) *err = abort_summary();
            return false;
        }
        if (bank_cycle == 0ULL) return true;

        mark_bank_done(rank, bank, bank_cycle, rc);

        auto all_peers_ready = [&]() noexcept -> bool {
            for (uint32_t r = 0u; r < world; ++r) {
                if (done_cycle_atom(rank_sync[r], bank, rc).load(std::memory_order_acquire) >= bank_cycle) {
                    continue;
                }
                if (try_observe_peer_hw_bank_done(r, bank, bank_cycle, rc)) {
                    continue;
                }
                return false;
            }
            return true;
        };

        if (!all_peers_ready()) {
            if (out_waited != nullptr) *out_waited = true;
            rank_sync[rank].in_barrier.store(1u, std::memory_order_relaxed);
            struct BarrierGuard {
                std::atomic<uint32_t>& flag;
                ~BarrierGuard() { flag.store(0u, std::memory_order_relaxed); }
            } guard{rank_sync[rank].in_barrier};

            const double clamped_ms = (std::isfinite(timeout_ms) && timeout_ms > 0.0)
                                          ? std::min(timeout_ms, 1.0e9)
                                          : 30000.0;
            bool has_deadline = false;
            std::chrono::steady_clock::time_point deadline{};
            uint32_t spins = 0u;
            for (;;) {
                if (all_peers_ready()) {
                    break;
                }
                if (aborted.load(std::memory_order_acquire)) {
                    if (err != nullptr) *err = abort_summary();
                    return false;
                }
                if (!has_deadline) {
                    deadline = std::chrono::steady_clock::now() +
                               std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                                   std::chrono::duration<double, std::milli>(clamped_ms));
                    has_deadline = true;
                } else if ((++spins & 0x3Fu) == 0u &&
                           std::chrono::steady_clock::now() >= deadline) {
                    const std::string msg =
                        format_barrier_diagnostics(rank, bank, bank_cycle, world, clamped_ms, rc);
                    std::fprintf(stderr, "[ERROR] %s\n", msg.c_str());
                    std::fflush(stderr);
                    signal_abort(rank, msg);
                    if (err != nullptr) *err = msg;
                    return false;
                }
                cpu_relax();
            }
        }

        if (aborted.load(std::memory_order_acquire)) {
            if (err != nullptr) *err = abort_summary();
            return false;
        }
        return true;
    }
};

inline std::mutex& mesh_registry_mutex() noexcept {
    static std::mutex mu;
    return mu;
}

inline std::unordered_map<const banz::RoceOrShmCollective*, std::weak_ptr<KsobMesh>>&
mesh_registry() {
    static std::unordered_map<const banz::RoceOrShmCollective*, std::weak_ptr<KsobMesh>> reg;
    return reg;
}

inline std::shared_ptr<KsobMesh> acquire_mesh(const banz::RoceOrShmCollective* roce) {
    std::lock_guard<std::mutex> lock(mesh_registry_mutex());
    auto& reg = mesh_registry();
    std::shared_ptr<KsobMesh> mesh;
    if (auto it = reg.find(roce); it != reg.end()) {
        mesh = it->second.lock();
        if (mesh != nullptr &&
            (mesh->attached_ranks >= kKsobWorldSize ||
             mesh->sealed.load(std::memory_order_acquire))) {
            mesh.reset();
        }
    }
    if (mesh == nullptr) {
        mesh = std::make_shared<KsobMesh>();
        reg[roce] = mesh;
    }
    if (++mesh->attached_ranks >= kKsobWorldSize) {
        reg.erase(roce);
    }
    return mesh;
}

inline void prune_mesh_if_expired(const banz::RoceOrShmCollective* roce) noexcept {
    std::lock_guard<std::mutex> lock(mesh_registry_mutex());
    auto& reg = mesh_registry();
    auto it = reg.find(roce);
    if (it != reg.end() && it->second.expired()) reg.erase(it);
}

inline constexpr uint8_t kCcbFlagTxSync      = 0x01u;
inline constexpr uint8_t kCcbFlagPreSigFence = 0x02u;
inline constexpr uint8_t kCcbFlagSplit       = 0x04u;
inline constexpr uint8_t kCcbFlagRsAg        = 0x08u;
inline constexpr uint8_t kCcbFlagColdIcache  = 0x10u;
inline constexpr uint8_t kCcbFlagTxStage     = 0x20u;
inline constexpr uint8_t kCcbFlagDeferReduce = 0x40u;
inline constexpr uint8_t kCcbFlagBf16Wire    = 0x80u;

struct KsobCcbKey {
    uint8_t  is_fp32      = 0u;
    uint8_t  bank         = 0u;
    uint8_t  active_links = 0u;
    uint8_t  flags        = 0u; // bit 0: tx_sync, bit 1: pre_sig_fence, bit 2: split, bit 3: rs_ag, bit 4: cold_icache, bit 5: tx_stage
    uint8_t  ring_class   = 0u; // 0: Large-16 ring, 1: Small-128 ring
    uint64_t src_va       = 0ULL;
    uint64_t dst_va       = 0ULL;
    size_t   numel        = 0u;
    uint64_t kernel_epoch = 0ULL;

    bool operator==(const KsobCcbKey& o) const noexcept {
        return is_fp32 == o.is_fp32 && bank == o.bank && active_links == o.active_links &&
               flags == o.flags && ring_class == o.ring_class && src_va == o.src_va &&
               dst_va == o.dst_va && numel == o.numel && kernel_epoch == o.kernel_epoch;
    }
};

struct KsobCcbKeyHash {
    size_t operator()(const KsobCcbKey& k) const noexcept {
        uint64_t h = 14695981039346656037ULL;
        const uint64_t tag = static_cast<uint64_t>(k.is_fp32) |
                             (static_cast<uint64_t>(k.bank) << 8u) |
                             (static_cast<uint64_t>(k.active_links) << 16u) |
                             (static_cast<uint64_t>(k.flags) << 24u) |
                             (static_cast<uint64_t>(k.ring_class) << 32u);
        const uint64_t vs[5] = {tag, k.src_va, k.dst_va, static_cast<uint64_t>(k.numel), k.kernel_epoch};
        for (uint64_t v : vs) {
            h ^= v;
            h *= 1099511628211ULL;
        }
        return static_cast<size_t>(h);
    }
};

struct KsobEndpoint {
    uint32_t                    peer_rank            = 0u;
    uint32_t                    link_idx             = 0u;
    uint32_t                    hw_nic               = banz::kG2InvalidNic;
    uint32_t                    qp_num               = 0u;
    uint32_t                    wq_depth             = 0u;
    uint32_t                    wq_mask              = 0u;
    uint32_t                    wqe_pi               = 0u;
    uint32_t                    fifo_max_entries     = 0u;
    uint32_t                    db_fifo_lbu_addr     = 0u;
    uint64_t                    db_fifo_lbw_addr     = 0ULL;
    banz::G2NicSqWqe*           swq_ring             = nullptr;
    banz::G2NicRqWqe*           rwq_ring             = nullptr;
    banz::DirectRocePortState*  port_state           = nullptr;
    const volatile uint32_t*    fifo_ci_ptr          = nullptr;
    uint64_t                    peer_rx_va[kKsobNumBanks]{};
    uint32_t                    peer_sob_lbw27[kKsobNumBanks]{};
    uint32_t                    peer_sob_ag_lbw27[kKsobNumBanks]{};
    uint64_t                    small_peer_rx_va[kKsobSmallNumBanks]{};
    uint32_t                    small_peer_sob_lbw27[kKsobSmallNumBanks]{};
};

struct KsobSyncHw {
    bool                                  ready                       = false;
    uint32_t                              sm_dcore                    = 1u;
    uint64_t                              sm_base_addr                = 0ULL;
    uint32_t                              sob_pool_size               = 0u;
    uint16_t                              sob_id[kKsobNumBanks]{};
    uint64_t                              sob_lbw64[kKsobNumBanks]{};
    uint32_t                              sob_lbw27[kKsobNumBanks]{};
    uint32_t                              sob_lbu32[kKsobNumBanks]{};
    // Dedicated AllGather-phase SOBs for 2-phase in-chain RS+AG.
    bool                                  sob_ag_ready                = false;
    uint16_t                              sob_ag_id[kKsobNumBanks]{};
    uint64_t                              sob_ag_lbw64[kKsobNumBanks]{};
    uint32_t                              sob_ag_lbw27[kKsobNumBanks]{};
    uint32_t                              sob_ag_lbu32[kKsobNumBanks]{};
    // Dedicated 128-bank small-message ring SOBs + independent pre_sig fence.
    bool                                  small_ring_ready            = false;
    uint16_t                              small_sob_id[kKsobSmallNumBanks]{};
    uint64_t                              small_sob_lbw64[kKsobSmallNumBanks]{};
    uint32_t                              small_sob_lbw27[kKsobSmallNumBanks]{};
    uint32_t                              small_sob_lbu32[kKsobSmallNumBanks]{};
    bool                                  small_pre_sig_ready         = false;
    uint16_t                              small_pre_sob_id            = 0u;
    uint64_t                              small_pre_sob_lbw64         = 0ULL;
    uint32_t                              small_pre_sob_lbw27         = 0u;
    uint32_t                              small_pre_sob_lbu32         = 0u;
    void*                                 small_pre_sig_scal_buf      = nullptr;
    uint64_t                              small_pre_sig_exec_dev_va   = 0ULL;
    uint32_t                              small_pre_sig_dyn_core_addr = 0u;
    const char*                           small_ring_reject_reason    = nullptr;
    uint16_t                              mon_id                      = 0u;
    banz::inchain_roce::SmMonitorRegAddrs mon_addrs{};
    uint32_t                              mon_arm_lbu32               = 0u;
    uint64_t                              sched_dccm_mq               = 0ULL;
    uint8_t                               fence_id                    = kKsobFenceId;
    // Hardware Engine-to-Scheduler pre_sig fence resources (zero-host-wait compute0 ordering).
    bool                                  pre_sig_ready               = false;
    uint16_t                              pre_sob_id                  = 0u;
    uint64_t                              pre_sob_lbw64               = 0ULL;
    uint32_t                              pre_sob_lbw27               = 0u;
    uint32_t                              pre_sob_lbu32               = 0u;
    void*                                 pre_sig_scal_buf            = nullptr;
    void*                                 pre_sig_owner_scal          = nullptr;
    uint64_t                              pre_sig_owner_id            = 0ULL;
    uint64_t                              pre_sig_exec_dev_va         = 0ULL;
    uint32_t                              pre_sig_dyn_core_addr       = 0u;
    // Hardware compute-EDMA TX staging verified on silicon (copies src_va -> tx_bank[bank]
    // with wr_comp -> pre_sob before doorbells, enabling RX-only wait_target = n_active).
    bool                                  tx_stage_ready              = false;
    // Direct ~5 ns host-mapped compute0 CG completion counter for non-blocking bank retirement.
    const volatile uint64_t*              cg_host_fence_ctr           = nullptr;
};

struct KsobTxStageEcbSpec {
    uint64_t exec_dev_va       = 0ULL;
    uint32_t dyn_core_addr     = 0u;
    uint16_t static_chunks     = 1u;
    bool     single_static     = true;
    bool     single_dynamic    = true;
    uint16_t eng_offset_chunks = 0u;
    uint16_t pre_sob_id        = 0u;
    uint32_t pre_sob_lbu32     = 0u;
    uint16_t edma_wait_target  = 0u; // Exact total_slices of EDMA wr_comp SOB increments
};

// Compiles a 256B-aligned Scheduler-ARC kSob CCB with in-chain compute-EDMA TX staging
// (`src_va -> local_tx_va_[bank]`):
//   1. `ALLOC_BARRIER_V2` over `{MME, TPC, EDMA}` (or all 4 groups), stalling EDMA behind
//      prior force-ordered compute0 producers,
//   2. `UPDATE_RECIPE_BASE0(EDMA)` + `DISPATCH_ECB_V3(kScalGroupEdma)` copying `src_va` into
//      `local_tx_va_[bank]` and incrementing `pre_sob` via hardware `wr_comp`,
//   3. `MON_ARM(pre_sob >= edma_wait_target)` -> `FENCE_WAIT(fence_id, 1)` -> `pre_sob = 0`,
//   4. Strictly ordered 2x32b NIC UMR doorbells reading disjoint `local_tx_va_[bank]`,
//   5. (Fused mode only) RX-only `MON_ARM(bank_sob >= n_active)` -> `FENCE_WAIT` -> `bank_sob = 0`
//      -> `UPDATE_RECIPE_BASE0(TPC)` + `DISPATCH_ECB_V3(kScalGroupTpc, pl_reduce)`,
//   6. `DISPATCH_BARRIER` + 256B padding.
inline bool build_ksob_tx_stage_ccb(const banz::inchain_roce::KsobCcbBuildSpec& spec,
                                    const KsobTxStageEcbSpec& tx_spec,
                                    bool is_split_kick,
                                    banz::inchain_roce::KsobCcbBuildResult& out,
                                    std::string* err_msg = nullptr) {
    out = banz::inchain_roce::KsobCcbBuildResult{};
    auto fail = [&](const char* msg) -> bool {
        if (err_msg) *err_msg = msg;
        return false;
    };
    if (spec.bar_grps == nullptr || spec.bar_ngrps == 0u || spec.bar_ngrps > 4u ||
        spec.bar_target == 0u || spec.bar_target > 0x3FFFu) {
        return fail("build_ksob_tx_stage_ccb: invalid barrier groups or target");
    }
    bool has_edma_grp = false;
    for (uint8_t i = 0u; i < spec.bar_ngrps; ++i) {
        if (spec.bar_grps[i] == ::ge::kScalGroupEdma) has_edma_grp = true;
    }
    if (!has_edma_grp) {
        return fail("build_ksob_tx_stage_ccb: barrier groups must include kScalGroupEdma");
    }
    if (spec.pre_sig.enabled) {
        if (spec.pre_sig.exec_dev_va == 0ULL || spec.pre_sig.dyn_core_addr == 0u ||
            (spec.pre_sig.dyn_core_addr & 0xFFu) != 0u ||
            (spec.pre_sig.pre_sob_lbu32 & 0xF0000000u) != 0xF0000000u) {
            return fail("build_ksob_tx_stage_ccb: invalid pre_sig fence specification");
        }
    }
    if (tx_spec.exec_dev_va == 0ULL || tx_spec.dyn_core_addr == 0u ||
        (tx_spec.dyn_core_addr & 0xFFu) != 0u ||
        tx_spec.edma_wait_target == 0u ||
        tx_spec.edma_wait_target > banz::inchain_roce::kG2SafeMaxSobValue ||
        (spec.mon_arm_lbu32 & 0xF0000000u) != 0xF0000000u ||
        (tx_spec.pre_sob_lbu32 & 0xF0000000u) != 0xF0000000u) {
        return fail("build_ksob_tx_stage_ccb: invalid EDMA tx_stage ECB or pre_sob specification");
    }
    if (spec.doorbells == nullptr || spec.num_doorbells == 0u ||
        spec.num_doorbells > banz::inchain_roce::kKsobMaxCcbDoorbells) {
        return fail("build_ksob_tx_stage_ccb: invalid doorbell list or count");
    }
    if (!is_split_kick) {
        if ((spec.bank_sob_lbu32 & 0xF0000000u) != 0xF0000000u ||
            spec.wait_target == 0u || spec.wait_target != static_cast<uint16_t>(spec.num_doorbells)) {
            return fail("build_ksob_tx_stage_ccb: fused TX-staged CCB requires RX-only wait_target == num_doorbells");
        }
        if (spec.reduce.exec_dev_va == 0ULL || spec.reduce.dyn_core_addr == 0u ||
            (spec.reduce.dyn_core_addr & 0xFFu) != 0u) {
            return fail("build_ksob_tx_stage_ccb: invalid reduction ECB specification");
        }
    }

    const uint8_t edma_only[1] = {::ge::kScalGroupEdma};
    const uint8_t tpc_only[1]  = {::ge::kScalGroupTpc};
    ::ge::CommandStreamBuilder ccb;
    ccb.set_command_alignment(spec.cmd_align > 0u ? spec.cmd_align : ::ge::kCcbAlignBytes);
    ccb.emit_alloc_barrier_v2(spec.cg_index, spec.bar_target, spec.bar_grps, spec.bar_ngrps,
                              /*alloc_so_set=*/true, /*rel_so_set=*/true, 1u,
                              /*b2b_exec_with_no_fence=*/false);

    // 0. Optional Engine-to-Scheduler TPC pre_sig fence: stalls Scheduler-ARC until all prior
    //    {MME, TPC} producers in CCB N-1 retire `src_va` to HBM BEFORE EDMA is dispatched.
    if (spec.pre_sig.enabled) {
        ccb.emit_update_recipe_base0(spec.pre_sig.exec_dev_va, tpc_only, 1u);
        ccb.emit_dispatch_ecb_v3(::ge::kScalGroupTpc,
                                 spec.pre_sig.dyn_core_addr,
                                 /*static_ecb_offset_chunks=*/1u,
                                 /*single_static=*/true,
                                 /*single_dynamic=*/true,
                                 /*static_ecb_eng_offset_chunks=*/0u);
        const uint32_t tpc_pre_arm = ::ge::make_g2_mon_arm(
            spec.pre_sig.pre_sob_id, 1u, /*equal_mode=*/false);
        ccb.emit_lbw_write(spec.mon_arm_lbu32, tpc_pre_arm, false, 0u, 0u);
        ccb.emit_fence_wait(spec.fence_id, 1u);
        ccb.emit_lbw_write(spec.pre_sig.pre_sob_lbu32, 0u, false, 0u, 0u);
    }

    // 1. EDMA copy `src_va -> local_tx_va_[bank]` + hardware wr_comp wait on `pre_sob`.
    ccb.emit_update_recipe_base0(tx_spec.exec_dev_va, edma_only, 1u);
    ccb.emit_dispatch_ecb_v3(::ge::kScalGroupEdma,
                             tx_spec.dyn_core_addr,
                             tx_spec.static_chunks,
                             tx_spec.single_static,
                             tx_spec.single_dynamic,
                             tx_spec.eng_offset_chunks);
    const uint32_t pre_arm = ::ge::make_g2_mon_arm(
        tx_spec.pre_sob_id, tx_spec.edma_wait_target, /*equal_mode=*/false);
    ccb.emit_lbw_write(spec.mon_arm_lbu32, pre_arm, false, 0u, 0u);
    ccb.emit_fence_wait(spec.fence_id, 1u);
    ccb.emit_lbw_write(tx_spec.pre_sob_lbu32, 0u, false, 0u, 0u);

    // 2. Strictly ordered 2x32b NIC UMR doorbells reading `local_tx_va_[bank]`.
    for (uint32_t i = 0u; i < spec.num_doorbells; ++i) {
        const uint32_t lbu0 = spec.doorbells[i].db_fifo_lbu_addr;
        const uint32_t lbu1 = lbu0 + 4u;
        if ((lbu0 & 0xF0000000u) != 0xF0000000u || (lbu0 & 7u) != 0u) {
            return fail("build_ksob_tx_stage_ccb: invalid doorbell LBU address");
        }
        ccb.emit_lbw_write(lbu0, banz::inchain_roce::kKsobDw0PatchSentinel, false, 0u, 0u);
        const size_t dw0_off = ccb.bytes().size() - sizeof(uint32_t);
        ccb.emit_lbw_write(lbu1, spec.doorbells[i].dw1, false, 0u, 0u);
        out.dw0_byte_offsets[i] = static_cast<uint32_t>(dw0_off);
    }
    out.num_doorbells = spec.num_doorbells;

    // 3. Fused mode: RX-only wait (`wait_target = n_active`) + deterministic canonical reduction.
    if (!is_split_kick) {
        const uint32_t arm_val = ::ge::make_g2_mon_arm(
            spec.bank_sob_id, spec.wait_target, /*equal_mode=*/false);
        ccb.emit_lbw_write(spec.mon_arm_lbu32, arm_val, false, 0u, 0u);
        ccb.emit_fence_wait(spec.fence_id, 1u);
        ccb.emit_lbw_write(spec.bank_sob_lbu32, 0u, false, 0u, 0u);

        ccb.emit_update_recipe_base0(spec.reduce.exec_dev_va, tpc_only, 1u);
        ccb.emit_dispatch_ecb_v3(::ge::kScalGroupTpc,
                                 spec.reduce.dyn_core_addr,
                                 spec.reduce.static_chunks,
                                 spec.reduce.single_static,
                                 spec.reduce.single_dynamic,
                                 spec.reduce.eng_offset_chunks);
    }

    ccb.emit_dispatch_barrier(spec.bar_grps, spec.bar_ngrps);
    ccb.pad_to_256();
    if (ccb.has_error() || ccb.bytes().empty() || (ccb.bytes().size() % ::ge::kCcbAlignBytes) != 0u) {
        return fail("build_ksob_tx_stage_ccb: CCB compilation failed or misaligned");
    }

    out.ccb_bytes = ccb.bytes();
    for (uint32_t i = 0u; i < spec.num_doorbells; ++i) {
        const uint32_t off = out.dw0_byte_offsets[i];
        if (off < sizeof(uint32_t) || off + sizeof(uint32_t) > out.ccb_bytes.size()) {
            out = banz::inchain_roce::KsobCcbBuildResult{};
            return fail("build_ksob_tx_stage_ccb: dw0 patch offset out of bounds");
        }
        uint32_t dst_lbu  = 0u;
        uint32_t sentinel = 0u;
        std::memcpy(&dst_lbu, out.ccb_bytes.data() + off - sizeof(uint32_t), sizeof(uint32_t));
        std::memcpy(&sentinel, out.ccb_bytes.data() + off, sizeof(uint32_t));
        if (dst_lbu != spec.doorbells[i].db_fifo_lbu_addr ||
            sentinel != banz::inchain_roce::kKsobDw0PatchSentinel) {
            out = banz::inchain_roce::KsobCcbBuildResult{};
            return fail("build_ksob_tx_stage_ccb: dw0 patch site verification mismatch");
        }
    }
    return true;
}

// Structural binary packet verifier for `build_ksob_tx_stage_ccb` (used in CPU unit tests).
inline bool verify_ksob_tx_stage_ccb(const std::vector<uint8_t>& ccb_bytes,
                                     const banz::inchain_roce::KsobCcbBuildSpec& spec,
                                     const KsobTxStageEcbSpec& tx_spec,
                                     bool is_split_kick,
                                     banz::inchain_roce::KsobCcbVerifySummary* out_summary = nullptr,
                                     std::string* err_msg = nullptr) {
    banz::inchain_roce::KsobCcbVerifySummary sum{};
    auto fail = [&](const char* msg) -> bool {
        if (err_msg) *err_msg = msg;
        return false;
    };
    if (ccb_bytes.empty() || (ccb_bytes.size() % ::ge::kCcbAlignBytes) != 0u) {
        return fail("verify_ksob_tx_stage_ccb: CCB empty or not 256B aligned");
    }
    const uint32_t exp_tpc_pre_arm = spec.pre_sig.enabled
                                         ? ::ge::make_g2_mon_arm(spec.pre_sig.pre_sob_id, 1u, false)
                                         : 0u;
    const uint32_t exp_pre_arm = ::ge::make_g2_mon_arm(tx_spec.pre_sob_id, tx_spec.edma_wait_target, false);
    const uint32_t exp_rx_arm  = is_split_kick ? 0u : ::ge::make_g2_mon_arm(spec.bank_sob_id, spec.wait_target, false);

    size_t   pos                = 0u;
    uint32_t db_idx             = 0u;
    bool     pending_dw1        = false;
    bool     seen_tpc_pre_ecb   = !spec.pre_sig.enabled;
    bool     seen_tpc_pre_fence = !spec.pre_sig.enabled;
    bool     seen_tpc_pre_rst   = !spec.pre_sig.enabled;
    bool     seen_edma_ecb      = false;
    bool     seen_pre_fence     = false;
    bool     seen_pre_rst       = false;
    bool     seen_first_db      = false;
    bool     seen_rx_fence      = false;
    bool     seen_rx_rst        = false;
    bool     seen_red_ecb       = false;

    while (pos < ccb_bytes.size()) {
        if (pos + 4u > ccb_bytes.size()) return fail("verify_ksob_tx_stage_ccb: truncated header");
        uint32_t w0 = 0u;
        std::memcpy(&w0, ccb_bytes.data() + pos, sizeof(w0));
        const uint32_t op = w0 & 0x1Fu;
        if (op == ::ge::kOpNop) {
            ::ge::SchedCmdNop nop{};
            std::memcpy(&nop, ccb_bytes.data() + pos, sizeof(nop));
            const size_t nbytes = static_cast<size_t>(nop.padding_count + 1u) * 4u;
            if (pos + nbytes > ccb_bytes.size()) return fail("verify_ksob_tx_stage_ccb: NOP overrun");
            pos += nbytes;
            continue;
        }
        if (op == ::ge::kOpAllocBarrierV2) {
            if (pos + sizeof(::ge::SchedCmdAllocBarrierV2) > ccb_bytes.size()) {
                return fail("verify_ksob_tx_stage_ccb: truncated ALLOC_BARRIER_V2");
            }
            ::ge::SchedCmdAllocBarrierV2 cmd{};
            std::memcpy(&cmd, ccb_bytes.data() + pos, sizeof(cmd));
            if (cmd.b2b_exec_with_no_fence != 0u || cmd.target_value != spec.bar_target ||
                cmd.comp_group_index != (spec.cg_index & 0x0Fu)) {
                return fail("verify_ksob_tx_stage_ccb: ALLOC_BARRIER_V2 mismatch");
            }
            ++sum.alloc_barriers;
            pos += sizeof(cmd);
            continue;
        }
        if (op == ::ge::kOpDispatchBarrier) {
            if (pos + sizeof(::ge::SchedCmdDispatchBarrier) > ccb_bytes.size()) {
                return fail("verify_ksob_tx_stage_ccb: truncated DISPATCH_BARRIER");
            }
            ++sum.dispatch_barriers;
            pos += sizeof(::ge::SchedCmdDispatchBarrier);
            continue;
        }
        if (op == ::ge::kOpUpdateRecipeBaseV2) {
            if (pos + sizeof(::ge::SchedCmdUpdateRecipeBaseV2Hdr) > ccb_bytes.size()) {
                return fail("verify_ksob_tx_stage_ccb: truncated UPDATE_RECIPE_BASE_V2");
            }
            ::ge::SchedCmdUpdateRecipeBaseV2Hdr hdr{};
            std::memcpy(&hdr, ccb_bytes.data() + pos, sizeof(hdr));
            const size_t sz = sizeof(hdr) + static_cast<size_t>(hdr.num_recipe_addrs) * sizeof(uint64_t);
            if (pos + sz > ccb_bytes.size()) return fail("verify_ksob_tx_stage_ccb: truncated recipe addrs");
            ++sum.update_recipe_cmds;
            pos += sz;
            continue;
        }
        if (op == ::ge::kOpDispatchComputeEcbListV3) {
            if (pos + sizeof(::ge::SchedCmdDispatchComputeEcbV3) > ccb_bytes.size()) {
                return fail("verify_ksob_tx_stage_ccb: truncated DISPATCH_ECB_V3");
            }
            ::ge::SchedCmdDispatchComputeEcbV3 cmd{};
            std::memcpy(&cmd, ccb_bytes.data() + pos, sizeof(cmd));
            ++sum.dispatch_ecb_cmds;
            if (spec.pre_sig.enabled && !seen_tpc_pre_ecb &&
                cmd.engine_group_type == ::ge::kScalGroupTpc &&
                cmd.dynamic_ecb_list_addr_256 == ((spec.pre_sig.dyn_core_addr >> 8) & 0x00FFFFFFu)) {
                if (seen_edma_ecb || seen_first_db) {
                    return fail("verify_ksob_tx_stage_ccb: TPC pre_sig ECB after EDMA/doorbells");
                }
                seen_tpc_pre_ecb = true;
            } else if (!seen_edma_ecb &&
                cmd.engine_group_type == ::ge::kScalGroupEdma &&
                cmd.dynamic_ecb_list_addr_256 == ((tx_spec.dyn_core_addr >> 8) & 0x00FFFFFFu)) {
                if (!seen_tpc_pre_fence || !seen_tpc_pre_rst || seen_first_db) {
                    return fail("verify_ksob_tx_stage_ccb: EDMA ECB before TPC pre_sig or after doorbells");
                }
                seen_edma_ecb = true;
            } else if (!is_split_kick &&
                       cmd.engine_group_type == ::ge::kScalGroupTpc &&
                       cmd.dynamic_ecb_list_addr_256 == ((spec.reduce.dyn_core_addr >> 8) & 0x00FFFFFFu)) {
                if (!seen_rx_fence || !seen_rx_rst) {
                    return fail("verify_ksob_tx_stage_ccb: reduce ECB before RX fence/reset");
                }
                seen_red_ecb = true;
            } else {
                return fail("verify_ksob_tx_stage_ccb: unexpected DISPATCH_ECB_V3 target");
            }
            pos += sizeof(cmd);
            continue;
        }
        if (op == ::ge::kOpFenceWait) {
            if (pos + sizeof(::ge::SchedCmdFenceWait) > ccb_bytes.size()) {
                return fail("verify_ksob_tx_stage_ccb: truncated FENCE_WAIT");
            }
            ::ge::SchedCmdFenceWait cmd{};
            std::memcpy(&cmd, ccb_bytes.data() + pos, sizeof(cmd));
            if (cmd.fence_id != (spec.fence_id & 0x3Fu) || cmd.target != 1u) {
                return fail("verify_ksob_tx_stage_ccb: FENCE_WAIT mismatch");
            }
            ++sum.fence_waits;
            if (!seen_tpc_pre_fence && sum.pre_sig_arms > 0u) {
                seen_tpc_pre_fence = true;
            } else if (seen_edma_ecb && sum.pre_sig_arms > (spec.pre_sig.enabled ? 1u : 0u) && !seen_pre_fence) {
                seen_pre_fence = true;
            } else if (sum.rx_arms > 0u && !seen_rx_fence) {
                seen_rx_fence = true;
            }
            pos += sizeof(cmd);
            continue;
        }
        if (op == ::ge::kOpLbwWrite) {
            if (pos + sizeof(::ge::SchedCmdLbwWrite) > ccb_bytes.size()) {
                return fail("verify_ksob_tx_stage_ccb: truncated LBW_WRITE");
            }
            ::ge::SchedCmdLbwWrite cmd{};
            std::memcpy(&cmd, ccb_bytes.data() + pos, sizeof(cmd));
            if (cmd.dst_addr == spec.mon_arm_lbu32) {
                if (spec.pre_sig.enabled && !seen_edma_ecb && cmd.src_data == exp_tpc_pre_arm && sum.pre_sig_arms == 0u) {
                    if (!seen_tpc_pre_ecb) return fail("verify_ksob_tx_stage_ccb: TPC pre_sig MON_ARM before ECB");
                    ++sum.pre_sig_arms;
                } else if (!seen_first_db && cmd.src_data == exp_pre_arm &&
                           sum.pre_sig_arms == (spec.pre_sig.enabled ? 1u : 0u)) {
                    if (!seen_edma_ecb) return fail("verify_ksob_tx_stage_ccb: pre_sob MON_ARM before EDMA ECB");
                    ++sum.pre_sig_arms;
                } else if (!is_split_kick && cmd.src_data == exp_rx_arm) {
                    if (pending_dw1 || db_idx != spec.num_doorbells) {
                        return fail("verify_ksob_tx_stage_ccb: RX MON_ARM before all doorbells");
                    }
                    ++sum.rx_arms;
                    sum.decoded_wait_target = static_cast<uint16_t>((cmd.src_data >> 17) & 0x7FFFu);
                    sum.rx_wait_after_db    = true;
                } else {
                    return fail("verify_ksob_tx_stage_ccb: unexpected MON_ARM value");
                }
            } else if (spec.pre_sig.enabled && !seen_tpc_pre_rst &&
                       cmd.dst_addr == spec.pre_sig.pre_sob_lbu32 && cmd.src_data == 0u) {
                if (!seen_tpc_pre_fence || seen_edma_ecb) {
                    return fail("verify_ksob_tx_stage_ccb: TPC pre_sob reset out of order");
                }
                ++sum.pre_sig_resets;
                seen_tpc_pre_rst = true;
            } else if (cmd.dst_addr == tx_spec.pre_sob_lbu32 && cmd.src_data == 0u) {
                if (!seen_pre_fence || seen_first_db) {
                    return fail("verify_ksob_tx_stage_ccb: pre_sob reset out of order");
                }
                ++sum.pre_sig_resets;
                seen_pre_rst = true;
            } else if (!is_split_kick && cmd.dst_addr == spec.bank_sob_lbu32 && cmd.src_data == 0u) {
                if (!seen_rx_fence || seen_red_ecb) {
                    return fail("verify_ksob_tx_stage_ccb: bank_sob reset out of order");
                }
                ++sum.rx_resets;
                seen_rx_rst = true;
            } else if (db_idx < spec.num_doorbells) {
                const uint32_t lbu0 = spec.doorbells[db_idx].db_fifo_lbu_addr;
                if (!pending_dw1) {
                    if (cmd.dst_addr != lbu0) return fail("verify_ksob_tx_stage_ccb: dw0 LBU mismatch");
                    if (!seen_first_db) {
                        seen_first_db         = true;
                        sum.pre_sig_before_db = (seen_edma_ecb && seen_pre_fence && seen_pre_rst);
                    }
                    pending_dw1 = true;
                } else {
                    if (cmd.dst_addr != lbu0 + 4u || cmd.src_data != spec.doorbells[db_idx].dw1) {
                        return fail("verify_ksob_tx_stage_ccb: dw1 LBU or value mismatch");
                    }
                    pending_dw1 = false;
                    ++db_idx;
                    ++sum.doorbell_pairs;
                }
            } else {
                return fail("verify_ksob_tx_stage_ccb: unexpected LBW_WRITE");
            }
            pos += sizeof(cmd);
            continue;
        }
        return fail("verify_ksob_tx_stage_ccb: unexpected Scheduler-ARC opcode");
    }

    const uint32_t exp_pre_count = spec.pre_sig.enabled ? 2u : 1u;
    if (pending_dw1 || sum.alloc_barriers != 1u || sum.dispatch_barriers != 1u ||
        sum.doorbell_pairs != spec.num_doorbells || !sum.pre_sig_before_db ||
        sum.pre_sig_arms != exp_pre_count || sum.pre_sig_resets != exp_pre_count) {
        return fail("verify_ksob_tx_stage_ccb: incomplete EDMA tx_stage or doorbell sequence");
    }
    if (!is_split_kick) {
        sum.rx_wait_before_red = (seen_rx_fence && seen_rx_rst && seen_red_ecb);
        if (!sum.rx_wait_before_red || !sum.rx_wait_after_db || sum.rx_arms != 1u ||
            sum.rx_resets != 1u || sum.decoded_wait_target != spec.wait_target) {
            return fail("verify_ksob_tx_stage_ccb: incomplete RX wait or reduce sequence");
        }
    } else if (sum.rx_arms != 0u || sum.rx_resets != 0u || seen_red_ecb) {
        return fail("verify_ksob_tx_stage_ccb: split-kick must not contain RX wait or reduce");
    }
    if (out_summary) *out_summary = sum;
    return true;
}

// Compiles a 256B-aligned Scheduler-ARC split-finish Wait-Only CCB for Direct-RX Fused AllReduce:
// `ALLOC_BARRIER_V2` -> `MON_ARM(bank_sob >= wait_target)` -> `FENCE_WAIT(fence_id, 1)` ->
// `bank_sob = 0` -> `DISPATCH_BARRIER` (omitting `pl_reduce` completely so the immediately
// following consumer TPC on force-ordered `compute0` reads `src_va` + `local_rx_va_[bank]` directly).
inline bool build_ksob_split_wait_only_ccb(const banz::inchain_roce::KsobCcbBuildSpec& spec,
                                           banz::inchain_roce::KsobCcbBuildResult& out,
                                           std::string* err_msg = nullptr) {
    out = banz::inchain_roce::KsobCcbBuildResult{};
    auto fail = [&](const char* msg) -> bool {
        if (err_msg) *err_msg = msg;
        return false;
    };
    if (spec.bar_grps == nullptr || spec.bar_ngrps == 0u || spec.bar_ngrps > 4u ||
        spec.bar_target == 0u || spec.bar_target > 0x3FFFu) {
        return fail("build_ksob_split_wait_only_ccb: invalid barrier groups or target");
    }
    if ((spec.mon_arm_lbu32 & 0xF0000000u) != 0xF0000000u ||
        (spec.bank_sob_lbu32 & 0xF0000000u) != 0xF0000000u ||
        spec.wait_target == 0u || spec.wait_target > banz::inchain_roce::kG2SafeMaxSobValue) {
        return fail("build_ksob_split_wait_only_ccb: invalid wait specification");
    }

    ::ge::CommandStreamBuilder ccb;
    ccb.set_command_alignment(spec.cmd_align > 0u ? spec.cmd_align : ::ge::kCcbAlignBytes);
    ccb.emit_alloc_barrier_v2(spec.cg_index, spec.bar_target, spec.bar_grps, spec.bar_ngrps,
                              /*alloc_so_set=*/true, /*rel_so_set=*/true, 1u,
                              /*b2b_exec_with_no_fence=*/false);
    const uint32_t arm_val = ::ge::make_g2_mon_arm(
        spec.bank_sob_id, spec.wait_target, /*equal_mode=*/false);
    ccb.emit_lbw_write(spec.mon_arm_lbu32, arm_val, false, 0u, 0u);
    ccb.emit_fence_wait(spec.fence_id, 1u);
    ccb.emit_lbw_write(spec.bank_sob_lbu32, 0u, false, 0u, 0u);
    ccb.emit_dispatch_barrier(spec.bar_grps, spec.bar_ngrps);
    ccb.pad_to_256();
    if (ccb.has_error() || ccb.bytes().empty() || (ccb.bytes().size() % ::ge::kCcbAlignBytes) != 0u) {
        return fail("build_ksob_split_wait_only_ccb: CCB compilation failed or misaligned");
    }
    out.ccb_bytes = ccb.bytes();
    return true;
}

// Builds `banz_roce_reduce_bf16.o` unary cast launch params (`flags=4`: FP32->BF16, `flags=8`: BF16->FP32).
inline bool build_bf16_cast_tpc_params(uint64_t kernel_text_hbm_va,
                                       uint64_t kernel_code_hash,
                                       bool small_vlm,
                                       uint64_t src_va,
                                       uint64_t dst_va,
                                       size_t numel,
                                       bool f32_to_bf16,
                                       ::ge::TpcLaunchParams& out_params,
                                       std::string* err = nullptr) {
    out_params = ::ge::TpcLaunchParams{};
    constexpr size_t kMaxTpcCoord = static_cast<size_t>(std::numeric_limits<int32_t>::max());
    if (kernel_text_hbm_va == 0ULL || src_va == 0ULL || dst_va == 0ULL ||
        numel == 0u || numel > kMaxTpcCoord) {
        if (err != nullptr) *err = "build_bf16_cast_tpc_params: invalid VA or numel";
        return false;
    }
    const uint64_t tiles64 = (static_cast<uint64_t>(numel) + 127ULL) / 128ULL;
    if (tiles64 * 128ULL > static_cast<uint64_t>(kMaxTpcCoord)) {
        if (err != nullptr) *err = "build_bf16_cast_tpc_params: tile coord exceeds INT32_MAX";
        return false;
    }
    const uint32_t n32   = static_cast<uint32_t>(numel);
    const uint32_t tiles = static_cast<uint32_t>(tiles64);
    const uint32_t box0  = std::max<uint32_t>(1u, (tiles + banz::kG2DefaultTpcCores - 1u) / banz::kG2DefaultTpcCores);

    out_params.kernel_text_hbm_va = kernel_text_hbm_va;
    out_params.code_hash          = kernel_code_hash;
    out_params.small_vlm          = small_vlm;
    out_params.grid_size[0]       = tiles;
    out_params.grid_size[1]       = 1u;
    out_params.box_size[0]        = box0;
    out_params.box_size[1]        = 1u;
    out_params.tensors.reserve(10u);
    out_params.tensors.push_back(::ge::make_tpc_tensor_2d(
        src_va, f32_to_bf16 ? ::ge::kTpcDtFp32 : ::ge::kTpcDtBf16, n32, 1u, /*bypass_l0_cache=*/true));
    for (uint32_t r = 1u; r < ::ge::kMaxWorldSize; ++r) {
        out_params.tensors.push_back(::ge::make_tpc_tensor_2d(src_va, ::ge::kTpcDtBf16, 1u, 1u, false));
    }
    out_params.tensors.push_back(::ge::make_tpc_tensor_2d(
        dst_va, f32_to_bf16 ? ::ge::kTpcDtBf16 : ::ge::kTpcDtFp32, n32, 1u, /*bypass_l0_cache=*/false));
    out_params.tensors.push_back(::ge::make_tpc_tensor_2d(dst_va, ::ge::kTpcDtBf16, 1u, 1u, false));
    out_params.srfs = {1u, n32, f32_to_bf16 ? 4u : 8u};
    return true;
}

// Builds `banz_roce_reduce_bf16.o` BF16-inputs -> FP32-output reduction launch params (`flags |= 2`).
inline bool build_bf16_reduce_to_fp32_tpc_params(uint64_t kernel_text_hbm_va,
                                                 uint64_t kernel_code_hash,
                                                 bool small_vlm,
                                                 const banz::DeterministicReduceDesc& desc,
                                                 ::ge::TpcLaunchParams& out_params,
                                                 std::string* err = nullptr) {
    if (!banz::build_roce_reduce_tpc_params(banz::RoceReduceKernelKind::BanzRoceReduceBf16,
                                            kernel_text_hbm_va,
                                            kernel_code_hash,
                                            desc,
                                            out_params,
                                            /*ones_fp32_hbm_va=*/0ULL,
                                            banz::kG2DefaultTpcCores,
                                            err)) {
        return false;
    }
    if (out_params.tensors.size() < 10u || out_params.srfs.size() < 3u) {
        if (err != nullptr) *err = "build_bf16_reduce_to_fp32_tpc_params: unexpected tensor/SRF layout";
        return false;
    }
    out_params.small_vlm  = small_vlm;
    out_params.tensors[8] = ::ge::make_tpc_tensor_2d(
        desc.dst_hbm_va, ::ge::kTpcDtFp32, static_cast<uint32_t>(desc.numel), 1u, /*bypass_l0_cache=*/false);
    out_params.srfs[2] |= 2u;
    return true;
}

// Compiles a 256B-aligned single-TPC compute0 CCB (`ALLOC_BARRIER_V2 -> UPDATE_RECIPE_BASE0 ->
// DISPATCH_ECB_V3 -> DISPATCH_BARRIER`) used for in-chain pre-RDMA and post-AG BF16 cast steps.
inline bool build_single_tpc_ccb(uint32_t cmd_align,
                                 uint8_t cg_index,
                                 uint16_t bar_target,
                                 const uint8_t* bar_grps,
                                 uint8_t bar_ngrps,
                                 const ::ge::PreparedLaunch& pl,
                                 std::vector<uint8_t>& out_ccb,
                                 std::string* err = nullptr) {
    out_ccb.clear();
    if (!pl.valid() || bar_grps == nullptr || bar_ngrps == 0u || bar_ngrps > 4u || bar_target == 0u) {
        if (err != nullptr) *err = "build_single_tpc_ccb: invalid PreparedLaunch or barrier spec";
        return false;
    }
    const uint8_t tpc_only[1] = {::ge::kScalGroupTpc};
    ::ge::CommandStreamBuilder ccb;
    ccb.set_command_alignment(cmd_align > 0u ? cmd_align : ::ge::kCcbAlignBytes);
    ccb.emit_alloc_barrier_v2(cg_index, bar_target, bar_grps, bar_ngrps,
                              /*alloc_so_set=*/true, /*rel_so_set=*/true, 1u,
                              /*b2b_exec_with_no_fence=*/false);
    ccb.emit_update_recipe_base0(pl.exec_dev_va, tpc_only, 1u);
    ccb.emit_dispatch_ecb_v3(::ge::kScalGroupTpc,
                             pl.dyn_core_addr,
                             pl.static_chunks,
                             pl.single_static,
                             pl.single_dynamic,
                             pl.eng_offset_chunks);
    ccb.emit_dispatch_barrier(bar_grps, bar_ngrps);
    ccb.pad_to_256();
    if (ccb.has_error() || ccb.bytes().empty() || (ccb.bytes().size() % ::ge::kCcbAlignBytes) != 0u) {
        if (err != nullptr) *err = "build_single_tpc_ccb: CCB build failed or misaligned";
        return false;
    }
    out_ccb = ccb.bytes();
    return true;
}

struct RsAgDstKey {
    uint64_t dst_va       = 0ULL;
    size_t   total_numel  = 0u;
    uint32_t elem_bytes   = 0u;
    uint64_t kernel_epoch = 0ULL;

    bool operator==(const RsAgDstKey& o) const noexcept {
        return dst_va == o.dst_va && total_numel == o.total_numel &&
               elem_bytes == o.elem_bytes && kernel_epoch == o.kernel_epoch;
    }
};

struct RsAgDstKeyHash {
    size_t operator()(const RsAgDstKey& k) const noexcept {
        uint64_t h = 14695981039346656037ULL;
        const uint64_t vs[4] = {
            k.dst_va, static_cast<uint64_t>(k.total_numel),
            static_cast<uint64_t>(k.elem_bytes), k.kernel_epoch
        };
        for (uint64_t v : vs) {
            h ^= v;
            h *= 1099511628211ULL;
        }
        return static_cast<size_t>(h);
    }
};

struct RsAgDstHotSlot {
    bool                                 valid = false;
    RsAgDstKey                           key{};
    std::array<uint64_t, kKsobWorldSize> peer_dst_vas{};
};

struct KsobCachedCcb {
    ::ge::PreparedLaunch                        pl_reduce{};
    ::ge::PreparedLaunch                        pl_cast_in{};
    ::ge::PreparedLaunch                        pl_cast_out{};
    void*                                       tx_stage_scal_buf    = nullptr;
    uint64_t                                    tx_stage_exec_dev_va = 0ULL;
    uint32_t                                    tx_stage_dyn_core    = 0u;
    uint32_t                                    tx_stage_edma_sigs   = 0u;
    std::vector<uint8_t>                        cast_in_ccb_bytes;  // CCB 0: FP32->BF16 pre-RDMA cast
    std::vector<uint8_t>                        ccb_bytes;          // Fused CCB, RS+Reduce CCB 1, or split Kick CCB
    std::vector<uint8_t>                        finish_ccb_bytes;   // Split Wait+Reduce CCB (empty when fused)
    std::vector<uint8_t>                        ag_ccb_bytes;       // RS+AG CCB 2: pre_sig + AG doorbells + AG wait
    std::vector<uint8_t>                        cast_out_ccb_bytes; // CCB 3: BF16->FP32 post-AG cast (RS+AG bf16_wire)
    std::array<uint32_t, kKsobMaxActiveEndpoints> dw0_byte_offsets{};
    std::array<uint32_t, kKsobMaxActiveEndpoints> ag_dw0_byte_offsets{};
    std::array<uint32_t, kKsobMaxActiveEndpoints> ep_indices{};
    std::array<uint64_t, kKsobMaxActiveEndpoints> ep_src_va{};
    std::array<uint64_t, kKsobMaxActiveEndpoints> ep_peer_rx_va{};
    std::array<uint32_t, kKsobMaxActiveEndpoints> ep_peer_sob_lbw27{};
    std::array<uint32_t, kKsobMaxActiveEndpoints> ep_stripe_len{};
    // RS+AG Phase 2 (AllGather) per-endpoint metadata (our rank's reduced shard -> peer dst_va).
    std::array<uint64_t, kKsobMaxActiveEndpoints> ep_ag_src_va{};
    std::array<uint64_t, kKsobMaxActiveEndpoints> ep_ag_dst_off{};
    std::array<uint32_t, kKsobMaxActiveEndpoints> ep_ag_peer_sob_lbw27{};
    std::array<uint32_t, kKsobMaxActiveEndpoints> ep_ag_stripe_len{};
    uint32_t                                    num_active_eps     = 0u;
    bool                                        is_split           = false;
    bool                                        is_rs_ag           = false;
    bool                                        is_tx_staged       = false;
    bool                                        is_deferred_reduce = false;
    bool                                        is_bf16_wire       = false;
    bool                                        effective_tx_sync  = true;
    bool                                        pre_sig_fence      = false;
    uint64_t                                    last_use           = 0ULL;
};

struct KsobHotCacheSlot {
    KsobCcbKey     key{};
    KsobCachedCcb* entry = nullptr;
};

struct KsobFamStats {
    uint64_t calls           = 0ULL;
    uint64_t rs_ag_calls     = 0ULL;
    uint64_t rs_ag_hits      = 0ULL;
    uint64_t tx_staged_calls = 0ULL;
    uint64_t deferred_calls  = 0ULL;
    uint64_t bf16_wire_calls = 0ULL;
    uint64_t chunks          = 0ULL;
    double   wait_chain_u    = 0.0;
    double   bank_wait_u     = 0.0;
    double   wqe_prep_u      = 0.0;
    double   submit_u        = 0.0;
    double   gpu_wait_u      = 0.0;
};

} // namespace ksob_detail

// Per-rank self-contained TP4 in-chain hardware `kSob` RoCEv2 AllReduce driver.
// Single-owner-thread per rank (must be initialized, executed, and cleared on `card`'s owner thread).
class Dsv41KsobAllReduce {
public:
    Dsv41KsobAllReduce() = default;
    Dsv41KsobAllReduce(const Dsv41KsobAllReduce&)            = delete;
    Dsv41KsobAllReduce& operator=(const Dsv41KsobAllReduce&) = delete;
    ~Dsv41KsobAllReduce() { clear(); }

    bool     ready() const noexcept { return ready_ && !poisoned_; }
    bool     poisoned() const noexcept { return poisoned_; }
    uint32_t rank() const noexcept { return rank_; }
    uint32_t world_size() const noexcept { return world_size_; }
    uint32_t provisioned_links() const noexcept { return provisioned_links_; }
    size_t   rx_slot_bytes() const noexcept { return rx_slot_bytes_; }
    size_t   min_bytes() const noexcept { return min_bytes_; }
    size_t   max_bytes() const noexcept { return max_bytes_; }
    uint32_t single_link_bytes() const noexcept { return single_link_bytes_; }
    bool     tx_sync_enabled() const noexcept { return tx_sync_; }
    bool     async_submit_enabled() const noexcept { return async_submit_; }
    bool     no_host_wait_enabled() const noexcept { return no_host_wait_; }
    size_t   no_host_wait_max_bytes() const noexcept { return no_host_wait_max_bytes_; }
    bool     rs_ag_enabled() const noexcept { return rs_ag_enabled_ && rs_ag_ready_; }
    size_t   rs_ag_min_bytes() const noexcept { return rs_ag_min_bytes_; }
    bool     rs_ag_dst_cache_enabled() const noexcept { return rs_ag_dst_cache_enabled_; }
    bool     tx_stage_enabled() const noexcept { return tx_stage_enabled_ && tx_stage_ready_; }
    size_t   tx_stage_max_bytes() const noexcept { return tx_stage_max_bytes_; }
    bool     fused_reduce_enabled() const noexcept { return fused_reduce_enabled_; }
    size_t   fused_reduce_max_bytes() const noexcept { return fused_reduce_max_bytes_; }
    bool     bf16_wire_enabled() const noexcept { return bf16_wire_enabled_; }
    bool     bf16_wire_ready() const noexcept { return ready() && bf16_wire_enabled_ && bf16_wire_ready_; }
    bool     warm_icache_enabled() const noexcept { return warm_icache_; }
    bool     step_no_host_wait() const noexcept { return step_no_host_wait_; }
    void     set_step_no_host_wait(bool allow) noexcept { step_no_host_wait_ = allow; }
    bool     pre_sig_fence_ready() const noexcept { return sync_hw_.pre_sig_ready; }
    bool     has_split_inflight() const noexcept { return split_inflight_active_; }
    bool     small_ring128_requested() const noexcept { return small_ring128_requested_; }
    bool     small_ring128_active() const noexcept { return ready() && small_ring128_active_; }
    bool     has_inflight() const noexcept {
        if (split_inflight_active_ || has_inflight_ || inflight_target_ != 0ULL) return true;
        if (large_ring_.any_inflight()) return true;
        if (small_ring128_active_ && small_ring_.any_inflight()) return true;
        return false;
    }
    uint64_t calls_completed() const noexcept { return call_seq_; }
    uint64_t large_calls_completed() const noexcept { return large_ring_.ring_call_seq; }
    uint64_t small_calls_completed() const noexcept { return small_ring_.ring_call_seq; }
    KsobFusedReduceStats   step_fused_stats() const noexcept { return step_fused_stats_; }
    KsobFusedReduceStats   total_fused_stats() const noexcept { return total_fused_stats_; }
    KsobRingTelemetryStats step_ring_telemetry() const noexcept { return step_ring_telemetry_; }
    KsobRingTelemetryStats ring_telemetry() const noexcept { return ring_telemetry_; }
    void reset_step_ring_telemetry() noexcept { step_ring_telemetry_ = KsobRingTelemetryStats{}; }
    void reset_step_fused_stats() noexcept {
        step_fused_stats_    = KsobFusedReduceStats{};
        step_ring_telemetry_ = KsobRingTelemetryStats{};
    }

    // Logs a one-time-per-bucket Direct-RX Fused Reduce + ring telemetry summary on rank 0 so
    // silicon logs prove exact fusion counts and zero-wait ring wrap statistics.
    void log_step_fused_stats_once(uint32_t rows, uint32_t expected_total = 0u) {
        if (rank_ != 0u || rows == 0u) return;
        const uint32_t denom = (expected_total > 0u)
                                   ? expected_total
                                   : ((step_fused_stats_.defer_candidates > 0u)
                                          ? step_fused_stats_.defer_candidates
                                          : step_fused_stats_.total_calls);
        if (denom == 0u) return;
        for (uint32_t seen : logged_fused_rows_) {
            if (seen == rows) return;
        }
        logged_fused_rows_.push_back(rows);
        std::fprintf(stderr,
                     "[INFO] dsv41 roce_ksob fused_reduce: rows=%u fused=%u/%u (mixer=%u moe=%u) "
                     "small_ring128=%d ring_wrap_waits=%llu small_calls=%llu large_calls=%llu "
                     "alias_waits=%llu db_fifo_waits=%llu\n",
                     rows,
                     step_fused_stats_.fused_total,
                     denom,
                     step_fused_stats_.fused_mixer,
                     step_fused_stats_.fused_moe,
                     small_ring128_active_ ? 1 : 0,
                     static_cast<unsigned long long>(step_ring_telemetry_.ring_wrap_waits),
                     static_cast<unsigned long long>(step_ring_telemetry_.small_ring_calls),
                     static_cast<unsigned long long>(step_ring_telemetry_.large_ring_calls),
                     static_cast<unsigned long long>(step_ring_telemetry_.alias_waits),
                     static_cast<unsigned long long>(step_ring_telemetry_.db_fifo_waits));
    }
    uint64_t bank_inflight_target(uint32_t bank) const noexcept {
        return bank < kKsobNumBanks ? large_ring_.inflight_target[bank] : 0ULL;
    }
    uint64_t bank_cycle(uint32_t bank) const noexcept {
        return bank < kKsobNumBanks ? large_ring_.bank_cycle[bank] : 0ULL;
    }
    uint64_t small_bank_inflight_target(uint32_t bank) const noexcept {
        return bank < kKsobSmallNumBanks ? small_ring_.inflight_target[bank] : 0ULL;
    }
    uint64_t small_bank_cycle(uint32_t bank) const noexcept {
        return bank < kKsobSmallNumBanks ? small_ring_.bank_cycle[bank] : 0ULL;
    }

    bool supports_payload(size_t bytes) const noexcept {
        return ready() && bytes > 0u && bytes >= min_bytes_ &&
               bytes <= max_bytes_ && bytes <= 0xFFFFFFFFu;
    }

    // Returns true if this op (`mixer_allreduce`/`ffn_allreduce` in BF16 or FP32, or `idx_allreduce` in BF16)
    // is eligible for the in-chain kSob fast path. Dispatch selects the reduction kernel purely by `dtype`.
    bool supports_op(std::string_view op_name, uint32_t dtype, size_t bytes) const noexcept {
        if (!supports_payload(bytes)) return false;
        if (op_name == "mixer_allreduce" || op_name == "ffn_allreduce") {
            if (dtype == ::ge::kTpcDtBf16) {
                return bf16_kernel_.valid() && (bytes % sizeof(uint16_t)) == 0u;
            }
            if (dtype == ::ge::kTpcDtFp32) {
                return fp32_kernel_.valid() && (bytes % sizeof(float)) == 0u;
            }
            return false;
        }
        if (op_name == "idx_allreduce" && dtype == ::ge::kTpcDtBf16) {
            return bf16_kernel_.valid() && (bytes % sizeof(uint16_t)) == 0u;
        }
        return false;
    }

    // Initializes TP4 dedicated kSob peer QPs, ping-pong RX HBM staging buffers, SM1 monitor +
    // SOB hardware hygiene, and resident BF16/FP32 deterministic reduction kernels with unanimous
    // 4-rank fail-closed consensus. Returns false (leaving `ready() == false`) on any error.
    bool init(::ge::DirectScalCard& card,
              banz::RoceOrShmCollective& roce,
              const std::string& elf_dir,
              uint32_t rank,
              uint32_t world,
              std::string* err = nullptr,
              size_t rx_slot_bytes = 0u) {
        clear();
        auto fail_local = [&](const std::string& msg) -> bool {
            if (err != nullptr) *err = msg;
            return false;
        };

        if (!roce_ksob_on()) {
            return fail_local("BANZ_DSV41_ROCE_KSOB is off");
        }
        if (world != kKsobWorldSize) {
            return fail_local("Dsv41KsobAllReduce requires world == 4 (got " + std::to_string(world) + ")");
        }
        if (rank >= kKsobWorldSize) {
            return fail_local("Dsv41KsobAllReduce rank out of range (" + std::to_string(rank) + ")");
        }

        // Attach to shared 4-rank rendezvous mesh so every rank votes cleanly even on local failure.
        auto mesh = ksob_detail::acquire_mesh(&roce);
        card_     = &card;
        roce_     = &roce;
        rank_     = rank;
        world_size_ = world;
        mesh_     = mesh;
        tx_sync_                = roce_ksob_tx_sync_on();
        async_submit_           = roce_ksob_async_on();
        no_host_wait_           = roce_ksob_no_host_wait_on();
        no_host_wait_max_bytes_ = roce_ksob_no_host_wait_max_bytes();
        rs_ag_enabled_          = roce_ksob_rs_ag_on();
        rs_ag_min_bytes_        = roce_ksob_rs_ag_min_bytes();
        rs_ag_dst_cache_enabled_ = roce_ksob_rs_ag_dst_cache_on();
        tx_stage_enabled_       = roce_ksob_tx_stage_on();
        tx_stage_max_bytes_     = roce_ksob_tx_stage_max_bytes();
        fused_reduce_enabled_   = roce_ksob_fused_reduce_on();
        fused_reduce_max_bytes_ = roce_ksob_fused_reduce_max_bytes();
        bf16_wire_enabled_       = roce_ksob_ffn_ar_bf16_on();
        warm_icache_             = roce_ksob_warm_icache_on();
        small_ring128_requested_ = roce_ksob_small_ring128_on();
        small_ring128_active_    = false;
        step_no_host_wait_       = true;
        min_bytes_              = roce_ksob_min_bytes();
        single_link_bytes_      = roce_ksob_single_link_bytes();

        std::string local_err;
        bool        phase1_ok = false;

        const size_t requested_slot = (rx_slot_bytes > 0u) ? rx_slot_bytes : roce_ksob_slot_bytes();
        const size_t aligned_slot   = static_cast<size_t>(detail::align_up_256(
            std::max<size_t>(requested_slot, 4096u)));
        const size_t env_max_bytes  = roce_ksob_max_bytes();
        max_bytes_                  = (env_max_bytes == 0u)
                                          ? aligned_slot
                                          : std::max<size_t>(aligned_slot, env_max_bytes);

        if (!card.is_open() || card.poisoned()) {
            local_err = "DirectScalCard is not open or is poisoned";
        } else if (roce.active_backend() != banz::RoceBackendKind::DirectHblRoce) {
            local_err = "RoceOrShmCollective backend is not DirectHblRoce";
        } else if (roce.world_size() != kKsobWorldSize) {
            local_err = "RoceOrShmCollective world_size != 4";
        } else if (!roce.has_dedicated_ksob_qps()) {
            local_err = "Dedicated kSob QPs not provisioned on RoceOrShmCollective "
                        "(set cfg.provision_ksob_qps=true or BANZ_ROCE_INCHAIN_KSOB=1)";
        } else {
            const uint32_t links = roce.active_links_per_peer();
            if (links == 0u || links > banz::kG2LinksPerPeer) {
                local_err = "Invalid active_links_per_peer (" + std::to_string(links) + ")";
            } else {
                phase1_ok = init_local_resources(card, roce, elf_dir, rank, links, aligned_slot, local_err);
            }
        }

        const bool local_rs_ag_ready =
            phase1_ok && rs_ag_enabled_ && sync_hw_.sob_ag_ready &&
            sync_hw_.pre_sig_ready && card.compute_force_order();
        const bool local_tx_stage_ready =
            phase1_ok && tx_stage_enabled_ && sync_hw_.tx_stage_ready &&
            tx_arena_.valid() && tx_slot_bytes_ > 0u && card.compute_force_order();
        const bool local_bf16_wire_ready =
            phase1_ok && bf16_wire_enabled_ && sync_hw_.pre_sig_ready && card.compute_force_order() &&
            bf16_kernel_.valid() && bf16_tx_slot_bytes_ > 0u && local_bf16_tx_va_[0] != 0ULL &&
            (!local_rs_ag_ready || (bf16_rs_src_va_ != 0ULL && bf16_rs_ag_va_ != 0ULL));
        const bool local_small_ring128_ready =
            phase1_ok && small_ring128_requested_ && small_ring128_local_ready_ &&
            sync_hw_.small_ring_ready && sync_hw_.small_pre_sig_ready &&
            small_rx_arena_.valid() && small_tx_arena_.valid() && card.compute_force_order();

        // Phase 1 rendezvous: publish RX bank VAs & SOB LBW27s and wait for all 4 ranks.
        bool all_p1_ok = false;
        {
            std::unique_lock<std::mutex> lock(mesh->mu);
            if (phase1_ok) {
                if (mesh->ref_links == 0u) {
                    mesh->ref_links               = provisioned_links_;
                    mesh->ref_slot_bytes          = rx_slot_bytes_;
                    mesh->ref_min_bytes           = min_bytes_;
                    mesh->ref_max_bytes           = max_bytes_;
                    mesh->ref_single_link_bytes   = single_link_bytes_;
                    mesh->ref_rs_ag_min_bytes     = rs_ag_min_bytes_;
                    mesh->ref_rs_ag_ready         = local_rs_ag_ready;
                    mesh->ref_tx_stage_max_bytes  = tx_slot_bytes_;
                    mesh->ref_tx_stage_ready      = local_tx_stage_ready;
                    mesh->ref_bf16_tx_slot_bytes  = bf16_tx_slot_bytes_;
                    mesh->ref_bf16_wire_ready     = local_bf16_wire_ready;
                    mesh->ref_small_ring128_ready = local_small_ring128_ready;
                } else if (mesh->ref_links != provisioned_links_ ||
                           mesh->ref_slot_bytes != rx_slot_bytes_ ||
                           mesh->ref_min_bytes != min_bytes_ ||
                           mesh->ref_max_bytes != max_bytes_ ||
                           mesh->ref_single_link_bytes != single_link_bytes_ ||
                           mesh->ref_rs_ag_min_bytes != rs_ag_min_bytes_ ||
                           mesh->ref_tx_stage_max_bytes != tx_slot_bytes_ ||
                           mesh->ref_bf16_tx_slot_bytes != bf16_tx_slot_bytes_) {
                    phase1_ok = false;
                    local_err = "Cross-rank mismatch in kSob links, rx_slot_bytes, min/max_bytes, single_link_bytes, rs_ag_min_bytes, tx_stage_max_bytes, or bf16_tx_slot_bytes";
                } else {
                    mesh->ref_rs_ag_ready         = mesh->ref_rs_ag_ready && local_rs_ag_ready;
                    mesh->ref_tx_stage_ready      = mesh->ref_tx_stage_ready && local_tx_stage_ready;
                    mesh->ref_bf16_wire_ready     = mesh->ref_bf16_wire_ready && local_bf16_wire_ready;
                    mesh->ref_small_ring128_ready = mesh->ref_small_ring128_ready && local_small_ring128_ready;
                }
            }
            if (phase1_ok) {
                mesh->bf16_ag_va[rank] = bf16_rs_ag_va_;
                for (uint32_t b = 0u; b < kKsobNumBanks; ++b) {
                    mesh->sob_lbw27[rank][b]    = sync_hw_.sob_lbw27[b];
                    mesh->sob_ag_lbw27[rank][b] = sync_hw_.sob_ag_ready ? sync_hw_.sob_ag_lbw27[b] : 0u;
                    for (uint32_t sr = 0u; sr < kKsobWorldSize; ++sr) {
                        mesh->rx_bank_va[rank][b][sr] = local_rx_va_[b][sr];
                    }
                }
                if (local_small_ring128_ready) {
                    for (uint32_t b = 0u; b < kKsobSmallNumBanks; ++b) {
                        mesh->small_sob_lbw27[rank][b] = sync_hw_.small_sob_lbw27[b];
                        for (uint32_t sr = 0u; sr < kKsobWorldSize; ++sr) {
                            mesh->small_rx_bank_va[rank][b][sr] = local_small_rx_va_[b][sr];
                        }
                    }
                }
            } else {
                mesh->note_fail_locked(mesh->phase1_all_ok,
                                       "rank " + std::to_string(rank) + ": " + local_err);
            }
            if (++mesh->phase1_arrived == kKsobWorldSize) {
                mesh->cv.notify_all();
            }
            const bool arrived = mesh->cv.wait_for(
                lock, kKsobMeshWait, [&mesh] { return mesh->phase1_arrived == kKsobWorldSize; });
            if (!arrived) {
                mesh->sealed.store(true, std::memory_order_release);
                mesh->signal_abort();
                mesh->note_fail_locked(mesh->phase1_all_ok,
                                       "rank " + std::to_string(rank) + ": phase-1 rendezvous timeout");
            }
            all_p1_ok = arrived && mesh->phase1_all_ok;
            if (all_p1_ok) {
                rs_ag_ready_          = mesh->ref_rs_ag_ready;
                tx_stage_ready_       = mesh->ref_tx_stage_ready;
                bf16_wire_ready_      = mesh->ref_bf16_wire_ready;
                small_ring128_active_ = mesh->ref_small_ring128_ready;
            }
            if (!all_p1_ok && local_err.empty()) local_err = mesh->first_err;
        }
        if (all_p1_ok && !small_ring128_active_) {
            // Another rank fell back to 16-bank ring: release local small-ring HBM cleanly.
            if (small_tx_arena_.valid()) {
                card.free_hbm(small_tx_arena_);
                small_tx_arena_ = ::ge::HbmAlloc{};
            }
            if (small_rx_arena_.valid()) {
                card.free_hbm(small_rx_arena_);
                small_rx_arena_ = ::ge::HbmAlloc{};
            }
            local_small_rx_va_ = {};
            local_small_tx_va_.fill(0ULL);
        }

        // Phase 2: bind peer RX VAs & peer SOB LBW27s from shared mesh, validate strictly, then vote.
        bool phase2_ok = false;
        if (all_p1_ok) {
            phase2_ok = bind_peer_targets_from_mesh(*mesh, rank, local_err);
        }

        bool all_p2_ok = false;
        {
            std::unique_lock<std::mutex> lock(mesh->mu);
            if (!phase2_ok) {
                mesh->note_fail_locked(mesh->phase2_all_ok,
                                       "rank " + std::to_string(rank) + ": " +
                                           (local_err.empty() ? std::string("peer bind failed") : local_err));
            }
            if (++mesh->phase2_arrived == kKsobWorldSize) {
                mesh->reset_runtime_sync();
                mesh->sealed.store(true, std::memory_order_release);
                mesh->cv.notify_all();
            }
            const bool voted = mesh->cv.wait_for(
                lock, kKsobMeshWait, [&mesh] { return mesh->phase2_arrived == kKsobWorldSize; });
            if (!voted) {
                mesh->sealed.store(true, std::memory_order_release);
                mesh->signal_abort();
                mesh->note_fail_locked(mesh->phase2_all_ok,
                                       "rank " + std::to_string(rank) + ": phase-2 consensus timeout");
            }
            all_p2_ok = all_p1_ok && voted && mesh->phase2_all_ok;
            if (!all_p2_ok) local_err = mesh->first_err;
        }

        if (!all_p2_ok) {
            clear();
            return fail_local(local_err.empty() ? "TP4 kSob init failed consensus" : local_err);
        }

        ready_                 = true;
        poisoned_              = false;
        has_inflight_          = false;
        split_inflight_active_ = false;
        split_inflight_tok_.reset();
        inflight_target_       = 0ULL;
        last_observed_cg_      = 0ULL;
        call_seq_              = 0ULL;
        icache_primed_[0]      = false;
        icache_primed_[1]      = false;
        large_ring_.reset_all();
        small_ring_.reset_all();
        invalidate_hot_ccb_cache();
        clear_rs_ag_dst_cache();
        fam_stats_           = ksob_detail::KsobFamStats{};
        step_fused_stats_    = KsobFusedReduceStats{};
        total_fused_stats_   = KsobFusedReduceStats{};
        step_ring_telemetry_ = KsobRingTelemetryStats{};
        ring_telemetry_      = KsobRingTelemetryStats{};
        logged_fused_rows_.clear();
        if (sync_hw_.cg_host_fence_ctr != nullptr) {
            mesh->attach_hw_cg_ctr(rank_, sync_hw_.cg_host_fence_ctr);
        }
        if (rank_ == 0u && small_ring128_requested_) {
            if (small_ring128_active_) {
                std::fprintf(stderr,
                             "[INFO] dsv41 roce_ksob small_ring128=ACTIVE "
                             "(banks=%u slot=%zuB rx_tx_hbm=32MiB sobs=[%u..%u]+pre=%u pool=%u)\n",
                             kKsobSmallNumBanks,
                             kKsobSmallSlotBytes,
                             static_cast<unsigned>(sync_hw_.small_sob_id[0]),
                             static_cast<unsigned>(sync_hw_.small_sob_id[kKsobSmallNumBanks - 1u]),
                             static_cast<unsigned>(sync_hw_.small_pre_sob_id),
                             sync_hw_.sob_pool_size);
            } else {
                std::fprintf(stderr,
                             "[WARN] dsv41 roce_ksob small_ring128=FALLBACK_16 "
                             "(pool=%u min_req=%u reason=%s)\n",
                             sync_hw_.sob_pool_size,
                             kKsobSmallMinSobPoolSize,
                             sync_hw_.small_ring_reject_reason != nullptr
                                 ? sync_hw_.small_ring_reject_reason
                                 : "cross-rank/wq/hbm guard");
            }
        }
        return true;
    }

    // Pre-compiles and caches all ring banks' CCBs + reduction PreparedLaunches for a given
    // `(is_fp32, src_va, dst_va, numel)` shape (e.g. `B * 5120` BF16 `mixer_allreduce` or FP32
    // `ffn_allreduce`) so the first step incurs zero prepare overhead.
    bool precompile_entry(bool is_fp32,
                          uint64_t src_va,
                          uint64_t dst_va,
                          size_t numel,
                          std::string* err = nullptr) {
        return precompile_entry_impl(is_fp32, src_va, dst_va, numel, /*is_split=*/false, /*defer_reduce=*/false, err);
    }

    // Pre-compiles and caches all ring banks' split Kick (doorbell-only) + Finish (wait+reduce)
    // CCBs for overlapped `ffn_allreduce` behind shared-expert compute.
    bool precompile_split_entry(bool is_fp32,
                                uint64_t src_va,
                                uint64_t dst_va,
                                size_t numel,
                                std::string* err = nullptr) {
        return precompile_entry_impl(is_fp32, src_va, dst_va, numel, /*is_split=*/true, /*defer_reduce=*/false, err);
    }

    // Pre-compiles and caches all ring banks' Direct-RX Fused Wait-Only CCBs (zero EDMA TX_STAGE,
    // zero pl_reduce TPC launch) for a single-chunk DirectFullMesh `(is_fp32, src_va, numel)` shape.
    bool precompile_deferred_entry(bool is_fp32,
                                   uint64_t src_va,
                                   size_t numel,
                                   bool is_split = false,
                                   std::string* err = nullptr) {
        return precompile_entry_impl(is_fp32, src_va, src_va, numel, is_split, /*defer_reduce=*/true, err);
    }

    // Returns true if `(is_fp32, numel)` qualifies for Direct-RX Fused RoCE AllReduce (single-chunk
    // 1-hop DirectFullMesh payload with `BANZ_DSV41_ROCE_FUSED_REDUCE=1` and non-null `out_defer`).
    bool can_defer_reduce(bool is_fp32,
                          size_t numel,
                          const DeferredReduceInfo* out_defer) const noexcept {
        if (out_defer == nullptr || !fused_reduce_enabled_ || !ready()) return false;
        if (world_size_ < 2u || world_size_ > kKsobWorldSize) return false;
        bool   use_rs_ag       = false;
        bool   use_bf16_wire   = false;
        size_t max_chunk_elems = 0u;
        if (!resolve_plan_for_payload(is_fp32, numel, use_rs_ag, max_chunk_elems, &use_bf16_wire)) return false;
        if (use_rs_ag || numel > max_chunk_elems) return false;
        const uint32_t wire_elem_bytes = (is_fp32 && !use_bf16_wire) ? sizeof(float) : sizeof(uint16_t);
        const uint64_t wire_bytes64    = static_cast<uint64_t>(numel) * wire_elem_bytes;
        return wire_bytes64 > 0ULL && wire_bytes64 <= rx_slot_bytes_ && wire_bytes64 <= fused_reduce_max_bytes_ &&
               (!use_bf16_wire || wire_bytes64 <= bf16_tx_slot_bytes_);
    }

    // Returns the contiguous inter-peer RX byte stride (`peer_va[1] - peer_va[0]`) for a single-chunk
    // BF16 deferred Direct-RX AllReduce of `numel` elements, or 0 if ineligible.
    uint64_t deferred_bf16_peer_stride_bytes(size_t numel) const noexcept {
        if (!ready() || !fused_reduce_enabled_ || world_size_ != kKsobWorldSize) return 0ULL;
        bool   use_rs_ag       = false;
        size_t max_chunk_elems = 0u;
        if (!resolve_plan_for_payload(/*is_fp32=*/false, numel, use_rs_ag, max_chunk_elems, nullptr)) return 0ULL;
        if (use_rs_ag || numel > max_chunk_elems) return 0ULL;
        const uint64_t wire_bytes64 = static_cast<uint64_t>(numel) * sizeof(uint16_t);
        if (wire_bytes64 == 0ULL || wire_bytes64 > rx_slot_bytes_ || wire_bytes64 > fused_reduce_max_bytes_) {
            return 0ULL;
        }
        const bool is_small =
            ksob_detail::select_ksob_small_ring128(wire_bytes64, /*is_rs_ag=*/false, small_ring128_active_);
        return is_small ? static_cast<uint64_t>(kKsobSmallSlotBytes) : static_cast<uint64_t>(rx_slot_bytes_);
    }

    // Snapshot of immutable hardware resources needed to compile `ChainOpKind::kRoceInChainAr`
    // ops directly inside a multi-layer `PreparedChain` (`BANZ_DSV41_DD_SINGLE_CHAIN_AR=1`).
    struct KsobInChainHardwareSpec {
        uint32_t rank                       = 0u;
        uint32_t world_size                 = 0u;
        uint32_t sm_dcore                   = 1u;
        uint32_t provisioned_links          = 0u;
        uint32_t single_link_bytes          = kKsobDefaultSingleLinkBytes;
        bool     small_ring128_ready        = false;
        bool     tx_sync_cfg                = true;
        bool     has_rwq                    = false;
        uint32_t num_endpoints              = 0u; // (world_size - 1) * provisioned_links
        uint32_t min_fifo_usable_credits    = 0u; // Minimum usable DB FIFO credits across endpoints (<= 61)
        std::array<uint64_t, kKsobMaxActiveEndpoints> ep_db_fifo_lbw64{};
        std::array<uint32_t, kKsobMaxActiveEndpoints> ep_db_dw1{};
        std::array<uint32_t, kKsobMaxActiveEndpoints> ep_peer_rank{};
        std::array<uint32_t, kKsobMaxActiveEndpoints> ep_link_idx{};
        std::array<uint16_t, kKsobSmallNumBanks>                   small_sob_id{};
        std::array<uint64_t, kKsobSmallNumBanks>                   small_sob_lbw64{};
        std::array<std::array<uint64_t, kKsobWorldSize>, kKsobSmallNumBanks> small_rx_va{};
        uint64_t small_rx_peer_stride_bytes = kKsobSmallSlotBytes;
        RoceFp32Kernel bf16_reduce_kernel{};

        bool valid() const noexcept {
            return small_ring128_ready && world_size == kKsobWorldSize && rank < kKsobWorldSize &&
                   provisioned_links > 0u && num_endpoints >= (kKsobWorldSize - 1u);
        }
    };

    // Per-AR dynamic Host-ECB patch values returned by `prepare_inchain_ar_batch` after staging
    // all SQ/RQ WQEs in host ring memory with a single trailing release fence.
    struct KsobInChainArSlotPatch {
        uint32_t bank          = 0u; // Small-ring bank index [0..127]
        uint16_t rx_sob_id     = 0u; // SM1 SOB ID for `bank`
        uint16_t wait_target   = 0u; // num_doorbells (RX-only) or 2*num_doorbells (TX+RX)
        uint64_t rx_sob_lbw64  = 0ULL;
        uint32_t num_doorbells = 0u;
        std::array<uint32_t, kKsobMaxActiveEndpoints> dw0{};
        std::array<uint64_t, kKsobWorldSize>                       rank_rx_va{};
        uint64_t peers_base_va = 0ULL; // Contiguous 3-peer RX base VA for Direct-RX hc_fused_fp8
    };

    // Exports hardware endpoint/SOB addresses for compiling in-chain `ChainOpKind::kRoceInChainAr`
    // mega-chains. Fails closed unless `small_ring128` is active on a TP4 mesh.
    bool export_inchain_hw_spec(KsobInChainHardwareSpec& out) const noexcept {
        out = KsobInChainHardwareSpec{};
        if (!ready() || !small_ring128_active_ || world_size_ != kKsobWorldSize ||
            rank_ >= kKsobWorldSize || provisioned_links_ == 0u || endpoints_.empty() ||
            endpoints_.size() > kKsobMaxActiveEndpoints) {
            return false;
        }
        out.rank                       = rank_;
        out.world_size                 = world_size_;
        out.sm_dcore                   = sync_hw_.sm_dcore;
        out.provisioned_links          = provisioned_links_;
        out.single_link_bytes          = single_link_bytes_;
        out.small_ring128_ready        = small_ring128_active_;
        out.tx_sync_cfg                = tx_sync_;
        out.has_rwq                    = has_rwq_;
        out.num_endpoints              = static_cast<uint32_t>(endpoints_.size());
        out.small_rx_peer_stride_bytes = kKsobSmallSlotBytes;
        out.bf16_reduce_kernel         = bf16_kernel_;
        uint32_t min_usable = std::numeric_limits<uint32_t>::max();
        for (size_t i = 0u; i < endpoints_.size(); ++i) {
            const auto& ep = endpoints_[i];
            out.ep_db_fifo_lbw64[i] = ep.db_fifo_lbw_addr;
            out.ep_db_dw1[i]        = (static_cast<uint32_t>(ep.hw_nic & 0xFFu) << 24u) |
                                      (ep.qp_num & 0x00FFFFFFu);
            out.ep_peer_rank[i]     = ep.peer_rank;
            out.ep_link_idx[i]      = ep.link_idx;
            const uint32_t u = ksob_detail::ksob_usable_db_fifo_credits(ep.fifo_max_entries);
            if (u > 0u && u < min_usable) min_usable = u;
        }
        out.min_fifo_usable_credits =
            (min_usable == std::numeric_limits<uint32_t>::max()) ? 0u : min_usable;
        for (uint32_t b = 0u; b < kKsobSmallNumBanks; ++b) {
            out.small_sob_id[b]    = sync_hw_.small_sob_id[b];
            out.small_sob_lbw64[b] = sync_hw_.small_sob_lbw64[b];
            for (uint32_t r = 0u; r < kKsobWorldSize; ++r) {
                out.small_rx_va[b][r] = local_small_rx_va_[b][r];
            }
        }
        return out.valid();
    }

    // Pre-stages `num_ars` consecutive small-ring128 BF16 AllReduces in host SWQ/RWQ ring memory
    // ahead of launching one unbroken `PreparedChain` containing `num_ars` `kRoceInChainAr` ops.
    // Advances `small_ring_` and `endpoints_[].wqe_pi` atomically as the single source of truth so
    // any interleaved host-submitted kSob AllReduces (e.g. `idx_allreduce`) stay 100% coherent.
    bool prepare_inchain_ar_batch(const uint64_t* src_vas,
                                  const uint64_t* dst_vas,
                                  uint32_t num_ars,
                                  size_t elems_bf16,
                                  bool direct_rx_mode,
                                  std::vector<KsobInChainArSlotPatch>& out_patches,
                                  std::string* err = nullptr,
                                  double timeout_ms = 30000.0) {
        out_patches.clear();
        auto fail_collective = [&](const std::string& msg) -> bool {
            if (mesh_ != nullptr) mesh_->signal_abort(rank_, msg);
            poisoned_ = true;
            if (err != nullptr) *err = msg;
            return false;
        };
        if (!ready() || !small_ring128_active_) {
            if (err != nullptr) *err = "prepare_inchain_ar_batch requires ready small_ring128";
            return false;
        }
        if (split_inflight_active_) {
            return fail_collective("prepare_inchain_ar_batch: split kSob allreduce still inflight");
        }
        if (num_ars == 0u || num_ars > kKsobSmallNumBanks || src_vas == nullptr || dst_vas == nullptr ||
            elems_bf16 == 0u) {
            if (err != nullptr) *err = "prepare_inchain_ar_batch: invalid num_ars, buffers, or elems";
            return false;
        }
        const uint64_t wire_bytes64 = static_cast<uint64_t>(elems_bf16) * sizeof(uint16_t);
        if (wire_bytes64 == 0ULL || wire_bytes64 > kKsobSmallMaxBytes) {
            if (err != nullptr) *err = "prepare_inchain_ar_batch: payload exceeds 64 KiB small_ring128 limit";
            return false;
        }
        const uint32_t wire_bytes = static_cast<uint32_t>(wire_bytes64);
        const uint32_t active_links = banz::inchain_roce::select_adaptive_links_per_peer(
            wire_bytes, provisioned_links_, single_link_bytes_);
        const uint32_t n_eps = (world_size_ - 1u) * active_links;
        if (n_eps == 0u || n_eps > endpoints_.size() || n_eps > kKsobMaxActiveEndpoints) {
            if (err != nullptr) *err = "prepare_inchain_ar_batch: active endpoint count out of range";
            return false;
        }

        std::array<uint32_t, banz::kG2LinksPerPeer> stripe_off{};
        std::array<uint32_t, banz::kG2LinksPerPeer> stripe_len{};
        if (!ksob_detail::compute_stripes(wire_bytes, sizeof(uint16_t), active_links, stripe_off, stripe_len)) {
            if (err != nullptr) *err = "prepare_inchain_ar_batch: failed to stripe BF16 payload";
            return false;
        }

        // Verify all `num_ars` banks in `small_ring128` are retired before writing WQEs.
        // Because `num_ars <= 80 < 128`, non-overlapping back-to-back steps incur 0 wrap waits.
        uint64_t need_wait_tgt = 0ULL;
        for (uint32_t k = 0u; k < num_ars; ++k) {
            const uint32_t bank = static_cast<uint32_t>((small_ring_.ring_call_seq + k) & kKsobSmallBankMask);
            if (small_ring_.inflight_target[bank] > need_wait_tgt) {
                need_wait_tgt = small_ring_.inflight_target[bank];
            }
        }
        if (need_wait_tgt != 0ULL && card_ != nullptr && card_->is_open()) {
            const uint64_t hw_done = (sync_hw_.cg_host_fence_ctr != nullptr)
                                         ? __atomic_load_n(sync_hw_.cg_host_fence_ctr, __ATOMIC_ACQUIRE)
                                         : 0ULL;
            if (hw_done >= need_wait_tgt) {
                retire_inflight_up_to(hw_done);
            } else {
                std::string werr;
                if (!card_->wait_compute_cg(need_wait_tgt, timeout_ms, &werr)) {
                    return fail_collective("prepare_inchain_ar_batch: bank wrap wait failed: " + werr);
                }
                ++ring_telemetry_.ring_wrap_waits;
                ++step_ring_telemetry_.ring_wrap_waits;
                retire_inflight_up_to(need_wait_tgt);
            }
        }

        // Ensure sufficient NIC DB FIFO credits for all `num_ars` doorbells in this mega-chain,
        // polling/spinning on hardware `*ep.fifo_ci_ptr` for retired credits from prior steps
        // (e.g. `bucket=1` 80 small_calls immediately before `bucket=6`) just like `wait_db_fifo_credits`.
        uint32_t min_ep_usable = std::numeric_limits<uint32_t>::max();
        for (uint32_t i = 0u; i < n_eps; ++i) {
            const auto& ep = endpoints_[i];
            if (ep.swq_ring == nullptr || ep.wq_depth < num_ars) {
                if (err != nullptr) *err = "prepare_inchain_ar_batch: endpoint SWQ missing or wq_depth < num_ars";
                return false;
            }
            const uint32_t u = ksob_detail::ksob_usable_db_fifo_credits(ep.fifo_max_entries);
            if (u > 0u && u < min_ep_usable) min_ep_usable = u;
        }
        // If a mega-chain exceeds the single-window FIFO cap, drain any prior inflight compute CG first
        // so the NIC FIFO is completely empty before advancing `fifo_pi` past a full ring cycle.
        if (min_ep_usable != std::numeric_limits<uint32_t>::max() && num_ars > min_ep_usable &&
            inflight_target_ != 0ULL && card_ != nullptr && card_->is_open()) {
            const uint64_t hw_done = (sync_hw_.cg_host_fence_ctr != nullptr)
                                         ? __atomic_load_n(sync_hw_.cg_host_fence_ctr, __ATOMIC_ACQUIRE)
                                         : 0ULL;
            if (hw_done < inflight_target_) {
                std::string werr;
                if (!card_->wait_compute_cg(inflight_target_, timeout_ms, &werr)) {
                    return fail_collective("prepare_inchain_ar_batch: pre-wave CG drain failed: " + werr);
                }
            }
            retire_inflight_up_to(inflight_target_);
        }
        bool any_db_fifo_waited = false;
        for (uint32_t i = 0u; i < n_eps; ++i) {
            const auto& ep = endpoints_[i];
            if (ep.fifo_ci_ptr == nullptr) continue;
            if (ep.port_state == nullptr || !ep.port_state->ready) {
                return fail_collective("prepare_inchain_ar_batch: port state unavailable for hw_nic " +
                                       std::to_string(ep.hw_nic));
            }
            const uint32_t live_pi = ep.port_state->fifo_pi;
            std::string abort_str;
            auto is_aborted = [&]() -> bool {
                if (mesh_ != nullptr && mesh_->aborted.load(std::memory_order_acquire)) {
                    abort_str = mesh_->abort_summary();
                    return true;
                }
                return false;
            };
            std::string ferr;
            if (!ksob_detail::wait_single_ep_db_fifo_credits(
                    ep.hw_nic, ep.fifo_max_entries, live_pi, ep.fifo_ci_ptr, num_ars,
                    timeout_ms, is_aborted, &abort_str, any_db_fifo_waited, &ferr)) {
                return fail_collective(ferr.empty() ? "prepare_inchain_ar_batch: NIC DB FIFO credit wait failed" : ferr);
            }
        }
        if (any_db_fifo_waited) {
            ++ring_telemetry_.db_fifo_waits;
            ++step_ring_telemetry_.db_fifo_waits;
        }

        out_patches.resize(num_ars);
        for (uint32_t k = 0u; k < num_ars; ++k) {
            const uint64_t src_va = src_vas[k];
            const uint64_t dst_va = dst_vas[k];
            if (src_va == 0ULL || dst_va == 0ULL) {
                if (err != nullptr) *err = "prepare_inchain_ar_batch: null src_va or dst_va";
                return false;
            }
            bool eff_tx_sync = false;
            if (!direct_rx_mode) {
                std::string tx_err;
                if (!banz::inchain_roce::resolve_ksob_effective_tx_sync(
                        tx_sync_, has_rwq_, src_va, dst_va, wire_bytes64, eff_tx_sync, &tx_err)) {
                    if (err != nullptr) *err = tx_err;
                    return false;
                }
            }
            const uint32_t bank            = small_ring_.next_bank();
            const uint32_t local_sob_lbw27 = sync_hw_.small_sob_lbw27[bank];
            const bool     rq_tx_sync      = (!direct_rx_mode) && eff_tx_sync;

            KsobInChainArSlotPatch& p = out_patches[k];
            p.bank          = bank;
            p.rx_sob_id     = sync_hw_.small_sob_id[bank];
            p.rx_sob_lbw64  = sync_hw_.small_sob_lbw64[bank];
            p.num_doorbells = n_eps;
            p.wait_target   = static_cast<uint16_t>(rq_tx_sync ? (2u * n_eps) : n_eps);

            for (uint32_t i = 0u; i < n_eps; ++i) {
                auto&          ep   = endpoints_[i];
                const uint32_t slot = ep.wqe_pi & ep.wq_mask;
                const uint32_t li   = ep.link_idx;
                const uint32_t off  = stripe_off[li];
                const uint32_t len  = stripe_len[li];

                const banz::G2NicSqWqe sq = banz::inchain_roce::make_ksob_linear_sq_wqe(
                    slot,
                    src_va + static_cast<uint64_t>(off),
                    ep.small_peer_rx_va[bank] + static_cast<uint64_t>(off),
                    len,
                    ep.small_peer_sob_lbw27[bank],
                    /*ack_req=*/true);
                banz::inchain_roce::write_sq_wqe_burst(&ep.swq_ring[slot], sq);

                if (ep.rwq_ring != nullptr) {
                    const banz::G2NicRqWqe rq = banz::inchain_roce::make_ksob_linear_rq_wqe(
                        slot, len, rq_tx_sync, local_sob_lbw27);
                    banz::inchain_roce::write_rq_wqe_burst(&ep.rwq_ring[slot], rq);
                }

                const uint32_t next_pi = (slot + 1u) & ep.wq_mask;
                ep.wqe_pi              = next_pi;
                p.dw0[i]               = next_pi & banz::inchain_roce::kG2MaxWqePi;
            }

            DeferredReduceInfo dinfo{};
            fill_deferred_reduce_info(bank, src_va, /*is_bf16=*/true, /*is_small_ring=*/true, dinfo);
            for (uint32_t r = 0u; r < kKsobWorldSize; ++r) {
                p.rank_rx_va[r] = dinfo.rank_va[r];
            }
            p.peers_base_va = dinfo.peer_va[0];

            if (mesh_ != nullptr) {
                mesh_->record_call_telemetry(rank_, call_seq_, bank, wire_bytes64, active_links);
            }
            small_ring_.bank_cycle[bank]   += 1ULL;
            small_ring_.ring_call_seq      += 1ULL;
            call_seq_                      += 1ULL;
            ++ring_telemetry_.small_ring_calls;
            ++step_ring_telemetry_.small_ring_calls;
            ++step_fused_stats_.total_calls;
            ++total_fused_stats_.total_calls;
            if (direct_rx_mode) {
                ++step_fused_stats_.defer_candidates;
                ++total_fused_stats_.defer_candidates;
                ++step_fused_stats_.fused_total;
                ++total_fused_stats_.fused_total;
            }
        }

        // Advance host-side DB FIFO producer mirror cleanly and flush all staged WQEs to RAM.
        for (uint32_t i = 0u; i < n_eps; ++i) {
            auto& ep = endpoints_[i];
            if (ep.port_state != nullptr) {
                ep.port_state->fifo_pi =
                    (ep.port_state->fifo_pi + num_ars) & (ep.fifo_max_entries - 1u);
            }
        }
        ksob_detail::store_release_fence();
        return true;
    }

    // Signals an immediate mesh-wide abort when an external caller (e.g. single-chain mega-chain
    // launch or hook failure) aborts before/during a collective step so peer ranks never stall
    // waiting on NIC DB FIFO credits or kSob signals.
    void signal_external_abort(const std::string& reason) noexcept {
        if (mesh_ != nullptr) {
            mesh_->signal_abort(rank_, reason.empty() ? std::string("external collective abort") : reason);
        }
        poisoned_ = true;
    }

    // Records the submitted `compute0` completion-group target for all banks used by one
    // in-chain mega-chain launch so subsequent wrap checks retire accurately.
    void record_inchain_ar_batch_target(const std::vector<KsobInChainArSlotPatch>& patches,
                                        uint64_t submitted_target) noexcept {
        if (submitted_target == 0ULL || patches.empty()) return;
        promote_pending_deferred_banks(submitted_target);
        for (const auto& p : patches) {
            if (p.bank < kKsobSmallNumBanks) {
                small_ring_.inflight_target[p.bank]  = submitted_target;
                small_ring_.deferred_pending[p.bank] = false;
            }
        }
        if (submitted_target > inflight_target_) inflight_target_ = submitted_target;
        has_inflight_ = true;
    }

    // Executes TP4 deterministic BF16 AllReduce (`mixer_allreduce`, canonical `(((r0+r1)+r2)+r3)`
    // FP32 RNE via `banz_roce_reduce_bf16.o`) completely inside a cached device CCB.
    bool allreduce_bf16(uint64_t src_va,
                        uint64_t dst_va,
                        size_t numel,
                        double timeout_ms = 30000.0,
                        std::string* err = nullptr) {
        return execute_allreduce(/*is_fp32=*/false, src_va, dst_va, numel, timeout_ms, nullptr, err);
    }

    // Executes BF16 AllReduce with optional Direct-RX Fused deferred reduction (`out_defer != nullptr`).
    // When eligible, skips 5-EDMA `TX_STAGE` and `pl_reduce`, waits for peer RX `kSob` completion
    // on `compute0`, and fills `*out_defer` (`active == true`) with canonical `rank_va[0..world-1]`
    // and `peer_va[0..n_peers-1]` for the immediately following consumer (`mhc_ms_post_bf16`).
    // Otherwise runs standard full AllReduce and leaves `out_defer->active == false`.
    bool allreduce_bf16_maybe_defer(uint64_t src_va,
                                    uint64_t dst_va,
                                    size_t numel,
                                    double timeout_ms,
                                    DeferredReduceInfo* out_defer,
                                    std::string* err = nullptr) {
        return execute_allreduce(/*is_fp32=*/false, src_va, dst_va, numel, timeout_ms, out_defer, err);
    }

    // Executes TP4 deterministic FP32 AllReduce (`ffn_allreduce`, canonical `((r0+r1)+r2)+r3`
    // via `banz_fp32_sum4_ordered.o`) completely inside a cached device CCB.
    bool allreduce_fp32(uint64_t src_va,
                        uint64_t dst_va,
                        size_t count,
                        double timeout_ms = 30000.0,
                        std::string* err = nullptr) {
        return execute_allreduce(/*is_fp32=*/true, src_va, dst_va, count, timeout_ms, nullptr, err);
    }

    // Executes FP32 AllReduce with optional Direct-RX Fused deferred reduction (`out_defer != nullptr`).
    // When eligible, skips 5-EDMA `TX_STAGE` and `pl_reduce`, waits for peer RX `kSob` completion
    // on `compute0`, and fills `*out_defer` (`active == true`) with canonical `rank_va[0..world-1]`
    // and `peer_va[0..n_peers-1]` for the immediately following consumer (`banz_dsv4_moe_combine_f32`).
    // Otherwise runs standard full AllReduce and leaves `out_defer->active == false`.
    bool allreduce_fp32_maybe_defer(uint64_t src_va,
                                    uint64_t dst_va,
                                    size_t count,
                                    double timeout_ms,
                                    DeferredReduceInfo* out_defer,
                                    std::string* err = nullptr) {
        return execute_allreduce(/*is_fp32=*/true, src_va, dst_va, count, timeout_ms, out_defer, err);
    }

    // Phase 1 of split overlapped kSob AllReduce: allocates bank, builds SQ/RQ WQEs, submits the
    // Doorbell-only Kick CCB (`ALLOC_BARRIER_V2` + [pre_sig fence] + NIC UMR doorbells +
    // `DISPATCH_BARRIER`), and returns immediately so independent compute (e.g. `dsv4_shared_up ->
    // moe_shared_act -> dsv4_shared_down`) executes on `compute0` while NIC RDMA flies in the
    // background. Caller MUST pair with `finish_allreduce_async(tok)` before any other kSob op.
    bool kick_allreduce_async(uint64_t src_va,
                              uint64_t dst_va,
                              size_t bytes,
                              bool is_fp32,
                              KsobInflightToken& tok,
                              std::string* err = nullptr,
                              double timeout_ms = 30000.0) {
        tok.reset();
        return execute_kick_async(src_va, dst_va, bytes, is_fp32, /*allow_defer=*/false, tok, timeout_ms, err);
    }

    // Phase 1 of split overlapped kSob AllReduce with optional Direct-RX Fused deferred reduction.
    // When `allow_defer` is true and payload is eligible, skips 5-EDMA `TX_STAGE` inside the Kick
    // CCB (`tok.is_deferred_reduce = true`). Must be paired with `finish_allreduce_async_maybe_defer`.
    bool kick_allreduce_async_maybe_defer(uint64_t src_va,
                                          uint64_t dst_va,
                                          size_t bytes,
                                          bool is_fp32,
                                          bool allow_defer,
                                          KsobInflightToken& tok,
                                          std::string* err = nullptr,
                                          double timeout_ms = 30000.0) {
        tok.reset();
        return execute_kick_async(src_va, dst_va, bytes, is_fp32, allow_defer, tok, timeout_ms, err);
    }

    // Phase 2 of split overlapped kSob AllReduce: submits the Wait+Reduce Finish CCB
    // (`ALLOC_BARRIER_V2` + `MON_ARM(SOB[bank], wait_target)` + `FENCE_WAIT(60, 1)` +
    // `SOB[bank]=0` + `UPDATE_RECIPE_BASE_V2` + `DISPATCH_ECB_V3(pl_reduce)` + `DISPATCH_BARRIER`),
    // returning immediately under `async_submit_` (or waiting synchronously when sync/FAM timing).
    bool finish_allreduce_async(const KsobInflightToken& tok,
                                std::string* err = nullptr,
                                double timeout_ms = 30000.0) {
        return execute_finish_async(tok, nullptr, timeout_ms, err);
    }

    // Phase 2 of split overlapped kSob AllReduce with Direct-RX Fused deferred reduction.
    // When `tok.is_deferred_reduce` is true, submits a Wait-Only Finish CCB (skipping `pl_reduce`)
    // and fills `*out_defer` (`active == true`) with canonical `rank_va[0..world-1]` and `peer_va`.
    bool finish_allreduce_async_maybe_defer(const KsobInflightToken& tok,
                                            DeferredReduceInfo* out_defer,
                                            std::string* err = nullptr,
                                            double timeout_ms = 30000.0) {
        return execute_finish_async(tok, out_defer, timeout_ms, err);
    }

    // Fail-closed abort helper for caller error-handling paths when a step terminates after
    // `kick_allreduce_async` before `finish_allreduce_async` can be submitted.
    void abort_split_inflight(const std::string& reason = "aborted split kSob allreduce") noexcept {
        if (!split_inflight_active_) return;
        split_inflight_active_ = false;
        split_inflight_tok_.reset();
        if (mesh_ != nullptr) mesh_->signal_abort(rank_, reason);
        poisoned_ = true;
    }

    // Waits for any in-flight async kSob CCB (no-op when synchronous or none pending) and
    // publishes retired bank completion watermarks into the shared `KsobMesh`.
    bool wait_inflight(double timeout_ms = 2000.0, std::string* err = nullptr) {
        if (split_inflight_active_) {
            const std::string msg = "wait_inflight: split kSob allreduce kicked without finish_allreduce_async";
            abort_split_inflight(msg);
            if (err != nullptr) *err = msg;
            return false;
        }
        uint64_t tgt = max_inflight_target();
        const bool any_deferred = has_pending_deferred_banks();
        if (!has_inflight_ && tgt == 0ULL && !any_deferred) return true;
        if (card_ == nullptr || !card_->is_open() || card_->poisoned()) {
            has_inflight_    = false;
            inflight_target_ = 0ULL;
            large_ring_.reset_inflight();
            small_ring_.reset_inflight();
            const std::string msg = "wait_inflight: card is closed or poisoned";
            if (mesh_ != nullptr) mesh_->signal_abort(rank_, msg);
            poisoned_        = true;
            if (err != nullptr) *err = msg;
            return false;
        }
        if (any_deferred) {
            const uint64_t chain_tgt = card_->last_async_chain_target();
            if (chain_tgt > tgt) tgt = chain_tgt;
        }
        std::string werr;
        if (!card_->wait_compute_cg(tgt, timeout_ms, &werr)) {
            has_inflight_    = false;
            inflight_target_ = 0ULL;
            large_ring_.reset_inflight();
            small_ring_.reset_inflight();
            const std::string msg = "wait_inflight: " + werr;
            if (mesh_ != nullptr) mesh_->signal_abort(rank_, msg);
            poisoned_ = true;
            if (err != nullptr) *err = werr;
            return false;
        }
        large_ring_.deferred_pending.fill(false);
        small_ring_.deferred_pending.fill(false);
        retire_inflight_up_to(tgt);
        return true;
    }

    // Releases all cached PreparedLaunches, multi-bank RX HBM buffers, and loaded reduce kernels.
    void clear() noexcept {
        if (rank_ == 0u && ready_ &&
            (ring_telemetry_.small_ring_calls > 0ULL || ring_telemetry_.large_ring_calls > 0ULL)) {
            std::fprintf(stderr,
                         "[INFO] dsv41 roce_ksob ring_summary: small_ring128=%d "
                         "small_calls=%llu large_calls=%llu ring_wrap_waits=%llu "
                         "alias_waits=%llu db_fifo_waits=%llu reuse_checks=%llu cache_misses=%llu\n",
                         small_ring128_active_ ? 1 : 0,
                         static_cast<unsigned long long>(ring_telemetry_.small_ring_calls),
                         static_cast<unsigned long long>(ring_telemetry_.large_ring_calls),
                         static_cast<unsigned long long>(ring_telemetry_.ring_wrap_waits),
                         static_cast<unsigned long long>(ring_telemetry_.alias_waits),
                         static_cast<unsigned long long>(ring_telemetry_.db_fifo_waits),
                         static_cast<unsigned long long>(ring_telemetry_.bank_reuse_checks),
                         static_cast<unsigned long long>(ring_telemetry_.ccb_cache_misses));
        }
        if (split_inflight_active_ && mesh_ != nullptr) {
            mesh_->signal_abort(rank_, "clear: split kSob allreduce was never finished");
        }
        uint64_t tgt = max_inflight_target();
        const bool any_deferred = has_pending_deferred_banks();
        if (!split_inflight_active_ && (has_inflight_ || tgt != 0ULL || any_deferred) &&
            card_ != nullptr && card_->is_open() && !card_->poisoned()) {
            if (any_deferred) {
                const uint64_t chain_tgt = card_->last_async_chain_target();
                if (chain_tgt > tgt) tgt = chain_tgt;
            }
            std::string werr;
            if (card_->wait_compute_cg(tgt, 2000.0, &werr)) {
                large_ring_.deferred_pending.fill(false);
                small_ring_.deferred_pending.fill(false);
                retire_inflight_up_to(tgt);
            } else if (mesh_ != nullptr) {
                mesh_->signal_abort(rank_, "clear: wait_compute_cg failed: " + werr);
            }
        } else if ((poisoned_ || has_inflight_ || tgt != 0ULL || any_deferred) && mesh_ != nullptr) {
            mesh_->signal_abort(rank_, "clear: poisoned or incomplete inflight state");
        }
        if (mesh_ != nullptr) {
            mesh_->detach_hw_cg_ctr(rank_);
        }
        split_inflight_active_ = false;
        split_inflight_tok_.reset();
        has_inflight_    = false;
        inflight_target_ = 0ULL;
        large_ring_.reset_all();
        small_ring_.reset_all();
        invalidate_hot_ccb_cache();
        clear_rs_ag_dst_cache();
        fam_stats_           = ksob_detail::KsobFamStats{};
        step_fused_stats_    = KsobFusedReduceStats{};
        total_fused_stats_   = KsobFusedReduceStats{};
        step_ring_telemetry_ = KsobRingTelemetryStats{};
        ring_telemetry_      = KsobRingTelemetryStats{};
        logged_fused_rows_.clear();

        free_all_cached_entries_locked();
        free_pre_sig_scal_buf_locked();
        if (card_ != nullptr && card_->is_open()) {
            if (small_tx_arena_.valid()) card_->free_hbm(small_tx_arena_);
            if (small_rx_arena_.valid()) card_->free_hbm(small_rx_arena_);
            if (bf16_rs_arena_.valid()) card_->free_hbm(bf16_rs_arena_);
            if (bf16_tx_arena_.valid()) card_->free_hbm(bf16_tx_arena_);
            if (tx_arena_.valid()) card_->free_hbm(tx_arena_);
            if (rx_arena_.valid()) card_->free_hbm(rx_arena_);
            if (fp32_kernel_.text_alloc.valid()) card_->free_hbm(fp32_kernel_.text_alloc);
            if (bf16_kernel_.text_alloc.valid()) card_->free_hbm(bf16_kernel_.text_alloc);
        }
        ccb_cache_.clear();
        small_ccb_cache_.clear();
        endpoints_.clear();
        small_tx_arena_    = ::ge::HbmAlloc{};
        small_rx_arena_    = ::ge::HbmAlloc{};
        bf16_rs_arena_     = ::ge::HbmAlloc{};
        bf16_tx_arena_     = ::ge::HbmAlloc{};
        tx_arena_          = ::ge::HbmAlloc{};
        rx_arena_          = ::ge::HbmAlloc{};
        fp32_kernel_       = RoceFp32Kernel{};
        bf16_kernel_       = RoceFp32Kernel{};
        sync_hw_           = ksob_detail::KsobSyncHw{};
        local_rx_va_       = {};
        local_tx_va_       = {};
        local_small_rx_va_ = {};
        local_small_tx_va_ = {};
        local_bf16_tx_va_  = {};
        peer_bf16_ag_va_   = {};
        bf16_rs_src_va_    = 0ULL;
        bf16_rs_ag_va_     = 0ULL;
        bf16_tx_slot_bytes_ = 0u;
        const auto* old_roce = roce_;
        mesh_.reset();
        if (old_roce != nullptr) ksob_detail::prune_mesh_if_expired(old_roce);
        card_              = nullptr;
        roce_              = nullptr;
        rank_              = 0u;
        world_size_        = 0u;
        provisioned_links_ = 0u;
        rx_slot_bytes_     = 0u;
        tx_slot_bytes_     = 0u;
        min_bytes_         = 0u;
        max_bytes_         = 0u;
        single_link_bytes_ = kKsobDefaultSingleLinkBytes;
        has_rwq_                 = false;
        no_host_wait_            = true;
        no_host_wait_max_bytes_  = kKsobDefaultNoHostWaitMaxBytes;
        rs_ag_enabled_           = true;
        rs_ag_ready_             = false;
        rs_ag_min_bytes_         = kKsobDefaultRsAgMinBytes;
        rs_ag_dst_cache_enabled_ = true;
        tx_stage_enabled_        = true;
        tx_stage_ready_          = false;
        tx_stage_max_bytes_      = kKsobDefaultTxStageMaxBytes;
        fused_reduce_enabled_    = true;
        fused_reduce_max_bytes_  = kKsobDefaultFusedReduceMaxBytes;
        bf16_wire_enabled_       = true;
        bf16_wire_ready_         = false;
        warm_icache_             = true;
        small_ring128_requested_   = false;
        small_ring128_local_ready_ = false;
        small_ring128_active_      = false;
        icache_primed_[0]        = false;
        icache_primed_[1]        = false;
        step_no_host_wait_       = true;
        last_observed_cg_        = 0ULL;
        cached_epoch_      = 0ULL;
        cache_tick_        = 0ULL;
        call_seq_          = 0ULL;
        ready_             = false;
        poisoned_          = false;
    }

private:
    bool init_local_resources(::ge::DirectScalCard& card,
                              banz::RoceOrShmCollective& roce,
                              const std::string& elf_dir,
                              uint32_t rank,
                              uint32_t links,
                              size_t aligned_slot,
                              std::string& err) {
        // 1. Validate local module & build verified kSob QP endpoint table.
        const uint32_t local_mod = card.module_id();
        if (local_mod >= 8u) {
            err = "Unsupported Gaudi 2 module_id " + std::to_string(local_mod);
            return false;
        }
        const bool is_nb    = (local_mod <= 3u);
        const bool allow_nb = is_nb && ::ge::DirectScalCard::is_module_allowed(local_mod);
        if (is_nb && !allow_nb) {
            err = "Node B module " + std::to_string(local_mod) + " not permitted by BANZ_ALLOWED_MODULES";
            return false;
        }
        const uint8_t peer_mask = is_nb ? banz::inchain_roce::kNodeBModuleMask
                                        : banz::inchain_roce::kNodeAModuleMask;

        banz::DirectRoceCard* rcard = roce.roce_card(rank);
        if (rcard == nullptr) {
            err = "roce_card(" + std::to_string(rank) + ") is null";
            return false;
        }

        endpoints_.clear();
        endpoints_.reserve((kKsobWorldSize - 1u) * links);
        uint32_t seen_nic_mask   = 0u;
        bool     all_rwq_present = true;
        uint32_t min_ep_wq_depth = std::numeric_limits<uint32_t>::max();

        // Link-major, cyclic ring-rotated peer order: every time slot sends a 1-to-1 permutation
        // across all 4 cards (zero 3-to-1 receiver incast) while keeping link 0 contiguous for
        // single-link payloads. Canonical rank reduction order `[0,1,2,3]` is unaffected.
        for (uint32_t li = 0u; li < links; ++li) {
            for (uint32_t step = 1u; step < kKsobWorldSize; ++step) {
                const uint32_t peer = (rank + step) % kKsobWorldSize;
                const uint32_t nic = roce.peer_hw_nic(rank, peer, li);
                const auto*    ps  = (nic < banz::kG2MaxNics) ? rcard->port_state(nic) : nullptr;
                const auto*    qs  = roce.peer_ksob_qp_state(rank, peer, li);
                if (ps == nullptr || !ps->ready) {
                    err = "NIC port " + std::to_string(nic) + " not ready for peer " + std::to_string(peer);
                    return false;
                }
                if (qs == nullptr || !qs->connected || qs->qp_num == 0u ||
                    qs->swq_cpu == nullptr || qs->wq_depth < 4u ||
                    (qs->wq_depth & (qs->wq_depth - 1u)) != 0u) {
                    err = "Invalid kSob QP state for peer " + std::to_string(peer) +
                          " link " + std::to_string(li);
                    return false;
                }
                if (tx_sync_ && qs->rwq_cpu == nullptr) {
                    err = "kSob QP missing rwq_cpu required for TX ACK sync";
                    return false;
                }
                if (qs->rwq_cpu == nullptr) {
                    all_rwq_present = false;
                }

                uint64_t lbw64      = 0ULL;
                uint32_t lbu32      = 0u;
                uint8_t  remote_mod = 0xFFu;
                banz::inchain_roce::InChainFallbackReason reason =
                    banz::inchain_roce::InChainFallbackReason::kNone;
                if (!banz::inchain_roce::derive_and_validate_db_fifo_lbw(
                        local_mod, ps->hw_nic, ps->fifo_num, ps->fifo_regs_offset,
                        peer_mask, allow_nb, /*expected_lbw_addr=*/0ULL,
                        lbw64, lbu32, remote_mod, &reason, &err, /*allow_cross_node=*/false)) {
                    return false;
                }
                if ((seen_nic_mask & (1u << ps->hw_nic)) != 0u) {
                    err = "Duplicate hw_nic " + std::to_string(ps->hw_nic) + " across kSob endpoints";
                    return false;
                }
                seen_nic_mask |= (1u << ps->hw_nic);

                uint32_t max_entries  = 0u;
                uint32_t free_credits = 0u;
                const uint32_t live_ci = ps->fifo_ci_cpu
                                             ? *reinterpret_cast<const volatile uint32_t*>(ps->fifo_ci_cpu)
                                             : 0u;
                if (!banz::inchain_roce::validate_db_fifo_credits(
                        ps->fifo_size, ps->fifo_pi, live_ci, 1u, max_entries, free_credits)) {
                    err = "DB FIFO credit validation failed on hw_nic " + std::to_string(ps->hw_nic);
                    return false;
                }

                ksob_detail::KsobEndpoint ep{};
                ep.peer_rank        = peer;
                ep.link_idx         = li;
                ep.hw_nic           = ps->hw_nic;
                ep.qp_num           = qs->qp_num;
                ep.wq_depth         = qs->wq_depth;
                ep.wq_mask          = qs->wq_depth - 1u;
                ep.wqe_pi           = qs->pi & ep.wq_mask;
                ep.fifo_max_entries = max_entries;
                ep.db_fifo_lbw_addr = lbw64;
                ep.db_fifo_lbu_addr = lbu32;
                ep.swq_ring         = static_cast<banz::G2NicSqWqe*>(qs->swq_cpu);
                ep.rwq_ring         = static_cast<banz::G2NicRqWqe*>(qs->rwq_cpu);
                ep.port_state       = const_cast<banz::DirectRocePortState*>(ps);
                ep.fifo_ci_ptr      = ps->fifo_ci_cpu
                                          ? reinterpret_cast<const volatile uint32_t*>(ps->fifo_ci_cpu)
                                          : nullptr;
                if (ep.wq_depth < min_ep_wq_depth) min_ep_wq_depth = ep.wq_depth;
                endpoints_.push_back(ep);
            }
        }

        // 2. Initialize compute0 SM1 SOB[0..kKsobNumBanks-1] + monitor + optional small-128 SOB slice.
        if (!init_hardware_sync(card, sync_hw_, small_ring128_requested_, err)) {
            return false;
        }

        // 3. Allocate dedicated ring RX HBM staging arena: [kKsobNumBanks][3 peers][aligned_slot]
        //    (self slot `sr == rank` is never RDMA-written since reduce reads `src_va` directly).
        constexpr uint32_t kNumPeerSlots = kKsobWorldSize - 1u;
        const uint64_t total_rx_bytes = static_cast<uint64_t>(kKsobNumBanks) *
                                        static_cast<uint64_t>(kNumPeerSlots) *
                                        static_cast<uint64_t>(aligned_slot);
        rx_arena_ = card.alloc_hbm(total_rx_bytes, &err);
        if (!rx_arena_.valid()) {
            if (err.empty()) err = "alloc_hbm failed for kSob ring RX arena";
            return false;
        }
        for (uint32_t b = 0u; b < kKsobNumBanks; ++b) {
            uint32_t peer_slot = 0u;
            for (uint32_t sr = 0u; sr < kKsobWorldSize; ++sr) {
                if (sr == rank) {
                    local_rx_va_[b][sr] = 0ULL;
                } else {
                    const uint64_t idx = static_cast<uint64_t>(b) * kNumPeerSlots + peer_slot;
                    local_rx_va_[b][sr] = rx_arena_.dev_va + idx * static_cast<uint64_t>(aligned_slot);
                    ++peer_slot;
                }
            }
        }

        // 4. Optional disjoint TX staging arena (`[kKsobNumBanks][tx_slot_bytes]`) + Pass 4 live
        //    EDMA `tx_stage` silicon self-test so small in-place payloads (`b=1/8/24`, <= 512 KiB)
        //    eliminate `tx_sync=1` RC ACK RTT cleanly with zero race risk.
        tx_slot_bytes_ = 0u;
        local_tx_va_.fill(0ULL);
        sync_hw_.tx_stage_ready = false;
        if (tx_stage_enabled_ && tx_stage_max_bytes_ > 0u && sync_hw_.pre_sig_ready &&
            card.compute_force_order() && card.edma_completions() > 0u) {
            const size_t cand_tx_slot = static_cast<size_t>(detail::align_up_256(
                std::min<size_t>(tx_stage_max_bytes_, aligned_slot)));
            if (cand_tx_slot >= 2048u) {
                const uint64_t total_tx_bytes =
                    static_cast<uint64_t>(kKsobNumBanks) * static_cast<uint64_t>(cand_tx_slot);
                std::string tx_alloc_err;
                ::ge::HbmAlloc tx_alloc = card.alloc_hbm(total_tx_bytes, &tx_alloc_err);
                if (tx_alloc.valid()) {
                    if (init_tx_stage_self_test(card, sync_hw_, rx_arena_.dev_va, tx_alloc.dev_va, cand_tx_slot)) {
                        tx_arena_      = tx_alloc;
                        tx_slot_bytes_ = cand_tx_slot;
                        for (uint32_t b = 0u; b < kKsobNumBanks; ++b) {
                            local_tx_va_[b] = tx_arena_.dev_va +
                                              static_cast<uint64_t>(b) * static_cast<uint64_t>(tx_slot_bytes_);
                        }
                        sync_hw_.tx_stage_ready = true;
                    } else {
                        card.free_hbm(tx_alloc);
                    }
                }
            }
        }

        // 4b. BF16-wire staging for FP32 `ffn_allreduce` (`BANZ_DSV41_KSOB_FFN_AR_BF16=1`):
        //     - Per-bank DirectFullMesh TX slots (`local_bf16_tx_va_[0..15]`, >= 512 KiB/bank):
        //       reuses `tx_arena_` when already >= 512 KiB/bank (zero extra HBM), else allocates 8 MiB.
        //     - Fixed RS+AG BF16 src + ag buffers (`2 * 4 * aligned_slot`, e.g. 24 MiB) so RS+AG
        //       BF16-wire handles `b=48..2048` in-chain with zero runtime peer dst_va spin.
        bf16_tx_slot_bytes_ = 0u;
        local_bf16_tx_va_.fill(0ULL);
        bf16_rs_src_va_ = 0ULL;
        bf16_rs_ag_va_  = 0ULL;
        if (bf16_wire_enabled_ && sync_hw_.pre_sig_ready && card.compute_force_order()) {
            const size_t min_bf16_tx = static_cast<size_t>(detail::align_up_256(
                std::min<size_t>(std::max<size_t>(524288u, fused_reduce_max_bytes_), aligned_slot)));
            if (tx_arena_.valid() && tx_slot_bytes_ >= min_bf16_tx) {
                bf16_tx_slot_bytes_ = tx_slot_bytes_;
                local_bf16_tx_va_   = local_tx_va_;
            } else if (min_bf16_tx >= 4096u) {
                const uint64_t total_b =
                    static_cast<uint64_t>(kKsobNumBanks) * static_cast<uint64_t>(min_bf16_tx);
                std::string berr;
                bf16_tx_arena_ = card.alloc_hbm(total_b, &berr);
                if (bf16_tx_arena_.valid()) {
                    bf16_tx_slot_bytes_ = min_bf16_tx;
                    for (uint32_t b = 0u; b < kKsobNumBanks; ++b) {
                        local_bf16_tx_va_[b] = bf16_tx_arena_.dev_va +
                                               static_cast<uint64_t>(b) * static_cast<uint64_t>(bf16_tx_slot_bytes_);
                    }
                }
            }
            if (bf16_tx_slot_bytes_ > 0u && rs_ag_enabled_ && sync_hw_.sob_ag_ready) {
                const uint64_t rs_chunk_b = detail::align_up_256(
                    static_cast<uint64_t>(kKsobWorldSize) * static_cast<uint64_t>(aligned_slot));
                std::string rerr;
                bf16_rs_arena_ = card.alloc_hbm(2ULL * rs_chunk_b, &rerr);
                if (bf16_rs_arena_.valid()) {
                    bf16_rs_src_va_ = bf16_rs_arena_.dev_va;
                    bf16_rs_ag_va_  = bf16_rs_arena_.dev_va + rs_chunk_b;
                }
            }
        }

        // 4c. Optional dedicated 128-bank small-message (<= 64 KiB) ring HBM arenas:
        //     RX (`128 * 3 * 64 KiB = 24 MiB`) + TX (`128 * 64 KiB = 8 MiB`) = `32 MiB` global HBM.
        //     Fail-closed: any SOB pool/WQ depth/allocation guard failure keeps `small_ring128_local_ready_ = false`
        //     so callers transparently fall back to the 16-bank large ring with zero crash.
        small_ring128_local_ready_ = false;
        local_small_rx_va_         = {};
        local_small_tx_va_.fill(0ULL);
        if (small_ring128_requested_) {
            if (!sync_hw_.small_ring_ready || !sync_hw_.small_pre_sig_ready) {
                if (sync_hw_.small_ring_reject_reason == nullptr) {
                    sync_hw_.small_ring_reject_reason = "small-ring SOBs or pre_sig fence unavailable";
                }
            } else if (min_ep_wq_depth < kKsobSmallMinWqDepth) {
                sync_hw_.small_ring_reject_reason = "QP wq_depth < 256 insufficient for 128-bank small ring";
            } else if (!card.compute_force_order()) {
                sync_hw_.small_ring_reject_reason = "compute0 force_order required for 128-bank small ring";
            } else {
                const auto budget = ksob_detail::compute_small_ring128_hbm_budget();
                std::string s_rx_err;
                std::string s_tx_err;
                ::ge::HbmAlloc s_rx = card.alloc_hbm(budget.rx_bytes, &s_rx_err);
                ::ge::HbmAlloc s_tx = s_rx.valid() ? card.alloc_hbm(budget.tx_bytes, &s_tx_err) : ::ge::HbmAlloc{};
                if (s_rx.valid() && s_tx.valid()) {
                    small_rx_arena_ = s_rx;
                    small_tx_arena_ = s_tx;
                    for (uint32_t b = 0u; b < kKsobSmallNumBanks; ++b) {
                        uint32_t peer_slot = 0u;
                        for (uint32_t sr = 0u; sr < kKsobWorldSize; ++sr) {
                            if (sr == rank) {
                                local_small_rx_va_[b][sr] = 0ULL;
                            } else {
                                const uint64_t idx = static_cast<uint64_t>(b) * kNumPeerSlots + peer_slot;
                                local_small_rx_va_[b][sr] =
                                    small_rx_arena_.dev_va + idx * static_cast<uint64_t>(kKsobSmallSlotBytes);
                                ++peer_slot;
                            }
                        }
                        local_small_tx_va_[b] =
                            small_tx_arena_.dev_va +
                            static_cast<uint64_t>(b) * static_cast<uint64_t>(kKsobSmallSlotBytes);
                    }
                    small_ring128_local_ready_ = true;
                } else {
                    if (s_tx.valid()) card.free_hbm(s_tx);
                    if (s_rx.valid()) card.free_hbm(s_rx);
                    sync_hw_.small_ring_reject_reason = "alloc_hbm failed for 32 MiB small-ring RX/TX arenas";
                }
            }
        }

        // 5. Load deterministic TP4 reduction kernels (both BF16 mixer_allreduce & FP32 ffn_allreduce).
        if (!load_roce_kernel_file(card, elf_dir, kRoceFp32KernelFile, fp32_kernel_, err)) {
            err = "FP32 reduce kernel: " + err;
            return false;
        }
        if (!load_roce_kernel_file(card, elf_dir, kRoceBf16KernelFile, bf16_kernel_, err)) {
            err = "BF16 reduce kernel: " + err;
            return false;
        }

        provisioned_links_ = links;
        rx_slot_bytes_     = aligned_slot;
        has_rwq_           = all_rwq_present && !endpoints_.empty();
        cached_epoch_      = card.kernel_epoch();
        return true;
    }

    static bool stage_ecb_image_to_scal_buf(::ge::DirectScalCard& card,
                                            const std::vector<uint8_t>& ecb_img,
                                            void*& out_buf,
                                            uint64_t& out_exec_dev_va,
                                            uint32_t& out_dyn_core_addr) noexcept {
        out_buf           = nullptr;
        out_exec_dev_va   = 0ULL;
        out_dyn_core_addr = 0u;
#if !defined(__unix__)
        (void)card;
        (void)ecb_img;
        return false;
#else
        if (!card.is_open() || card.scal_handle() == nullptr || ecb_img.empty() ||
            (ecb_img.size() % ::ge::kEcbChunkBytes) != 0u) {
            return false;
        }
        ::ge::ScalApiTable api{};
        if (!::ge::load_scal_api(api, nullptr)) return false;
        struct ScalApiGuard {
            ::ge::ScalApiTable& tbl;
            ~ScalApiGuard() { ::ge::unload_scal_api(tbl); }
        } api_guard{api};
        if (api.scal_get_pool_handle_by_name == nullptr || api.scal_allocate_buffer == nullptr ||
            api.scal_free_buffer == nullptr || api.scal_buffer_get_info == nullptr) {
            return false;
        }

        using FnGetByName = int (*)(void*, const char*, void**);
        using FnAllocBuf  = int (*)(void*, uint64_t, void**);
        using FnFreeBuf   = int (*)(void*);
        using FnBufInfo   = int (*)(void*, ksob_detail::ScalBufferInfoAbi*);
        auto fn_pool      = reinterpret_cast<FnGetByName>(api.scal_get_pool_handle_by_name);
        auto fn_alloc     = reinterpret_cast<FnAllocBuf>(api.scal_allocate_buffer);
        auto fn_free      = reinterpret_cast<FnFreeBuf>(api.scal_free_buffer);
        auto fn_binfo     = reinterpret_cast<FnBufInfo>(api.scal_buffer_get_info);

        void* scal      = card.scal_handle();
        void* host_pool = nullptr;
        void* hbm_pool  = nullptr;
        (void)fn_pool(scal, "host_shared", &host_pool);
        (void)fn_pool(scal, "hbm_shared", &hbm_pool);
        if (host_pool == nullptr) return false;

        void* host_buf = nullptr;
        ksob_detail::ScalBufferInfoAbi host_info{};
        if (fn_alloc(host_pool, ecb_img.size(), &host_buf) != 0 || host_buf == nullptr ||
            fn_binfo(host_buf, &host_info) != 0 || host_info.host_address == nullptr ||
            host_info.device_address == 0ULL) {
            if (host_buf != nullptr) (void)fn_free(host_buf);
            return false;
        }
        std::memcpy(host_info.host_address, ecb_img.data(), ecb_img.size());
        ksob_detail::store_release_fence();

        if (hbm_pool != nullptr) {
            void* hbm_buf = nullptr;
            ksob_detail::ScalBufferInfoAbi hbm_info{};
            if (fn_alloc(hbm_pool, ecb_img.size(), &hbm_buf) == 0 && hbm_buf != nullptr &&
                fn_binfo(hbm_buf, &hbm_info) == 0 && hbm_info.device_address != 0ULL &&
                hbm_info.core_address != 0u && (hbm_info.core_address & 0xFFu) == 0u &&
                card.memcpy_h2d(hbm_info.device_address, host_info.device_address,
                                ecb_img.size(), nullptr, nullptr)) {
                (void)fn_free(host_buf);
                out_buf           = hbm_buf;
                out_exec_dev_va   = hbm_info.device_address;
                out_dyn_core_addr = hbm_info.core_address;
                return true;
            }
            if (hbm_buf != nullptr) (void)fn_free(hbm_buf);
        }

        if (host_info.core_address != 0u && (host_info.core_address & 0xFFu) == 0u) {
            out_buf           = host_buf;
            out_exec_dev_va   = host_info.device_address;
            out_dyn_core_addr = host_info.core_address;
            return true;
        }
        (void)fn_free(host_buf);
        return false;
#endif
    }

    static bool init_tx_stage_self_test(::ge::DirectScalCard& card,
                                        const ksob_detail::KsobSyncHw& hw,
                                        uint64_t src_hbm_va,
                                        uint64_t dst_hbm_va,
                                        size_t slot_bytes) noexcept {
#if !defined(__unix__)
        (void)card;
        (void)hw;
        (void)src_hbm_va;
        (void)dst_hbm_va;
        (void)slot_bytes;
        return false;
#else
        constexpr size_t kTestBytes = 2048u;
        if (!card.is_open() || !hw.pre_sig_ready || hw.pre_sob_lbw64 == 0ULL ||
            hw.pre_sob_lbu32 == 0u || src_hbm_va == 0ULL || dst_hbm_va == 0ULL ||
            slot_bytes < kTestBytes || card.scratch_host_ptr() == nullptr ||
            card.scratch_dev_va() == 0ULL || card.scratch_bytes() < kTestBytes) {
            return false;
        }
        const uint32_t total_edmas = card.edma_completions();
        if (total_edmas == 0u || total_edmas > 8u) return false;
        const uint32_t active_edmas = std::min<uint32_t>(total_edmas, banz::sram_prefetch::kMaxEdmaEngines);

        banz::sram_prefetch::PrefetchPayloadItem item{};
        item.hbm_src_va = src_hbm_va;
        item.sram_va    = dst_hbm_va;
        item.bytes      = kTestBytes;
        banz::sram_prefetch::EdmaStaticEcbResult edma_res{};
        if (!banz::sram_prefetch::build_static_qman_5edma_ecb_image(
                {item}, active_edmas, total_edmas, hw.pre_sob_lbw64,
                banz::sram_prefetch::EdmaQmanSyncMode::MonotonicSobMon, nullptr, edma_res, nullptr) ||
            edma_res.total_slices == 0u ||
            edma_res.total_slices > banz::inchain_roce::kG2SafeMaxSobValue) {
            return false;
        }

        void*    edma_buf      = nullptr;
        uint64_t edma_exec_va  = 0ULL;
        uint32_t edma_dyn_core = 0u;
        if (!stage_ecb_image_to_scal_buf(card, edma_res.image, edma_buf, edma_exec_va, edma_dyn_core)) {
            return false;
        }
        struct FreeBufGuard {
            ::ge::DirectScalCard& c;
            void*&                b;
            ~FreeBufGuard() {
                if (b == nullptr) return;
                ::ge::ScalApiTable api{};
                if (::ge::load_scal_api(api, nullptr)) {
                    if (api.scal_free_buffer != nullptr) {
                        using FnFreeBuf = int (*)(void*);
                        reinterpret_cast<FnFreeBuf>(api.scal_free_buffer)(b);
                    }
                    ::ge::unload_scal_api(api);
                }
                b = nullptr;
            }
        } buf_guard{card, edma_buf};

        // Seed deterministic pattern in src_hbm_va and zero dst_hbm_va via card scratch.
        std::array<uint32_t, kTestBytes / sizeof(uint32_t)> expected{};
        for (size_t i = 0u; i < expected.size(); ++i) {
            expected[i] = 0xA5C35A3Cu ^ static_cast<uint32_t>(i * 2654435761u);
        }
        std::memcpy(card.scratch_host_ptr(), expected.data(), kTestBytes);
        if (!card.memcpy_h2d(src_hbm_va, card.scratch_dev_va(), kTestBytes, nullptr, nullptr)) {
            return false;
        }
        std::memset(card.scratch_host_ptr(), 0, kTestBytes);
        if (!card.memcpy_h2d(dst_hbm_va, card.scratch_dev_va(), kTestBytes, nullptr, nullptr)) {
            return false;
        }

        const uint8_t mt_grps[2]  = {::ge::kScalGroupMme, ::ge::kScalGroupTpc};
        const uint8_t mte_grps[3] = {::ge::kScalGroupMme, ::ge::kScalGroupTpc, ::ge::kScalGroupEdma};
        const uint8_t all_grps[4] = {
            ::ge::kScalGroupMme, ::ge::kScalGroupTpc, ::ge::kScalGroupEdma, ::ge::kScalGroupRtr
        };
        const uint8_t edma_only[1] = {::ge::kScalGroupEdma};
        const uint32_t fo_inc      = card.compute_force_order() ? card.compute_force_order_inc() : 0u;
        const uint32_t mt_target   = card.mme_completions() + card.tpc_completions() + fo_inc;
        const uint32_t mte_target  = mt_target + total_edmas;
        const bool use_mt          = ksob_detail::use_mt_barrier_on() &&
                                     card.mme_completions() > 0u && card.tpc_completions() > 0u &&
                                     mte_target > 0u && mte_target <= 0x3FFFu;

        // Submit a dummy `{MME, TPC}` barrier CCB immediately followed by `{MME, TPC, EDMA}` EDMA copy
        // + `MON_ARM(pre_sob >= total_slices)` -> `FENCE_WAIT` -> `pre_sob = 0` to prove live ordering.
        ::ge::CommandStreamBuilder ccb0;
        ccb0.set_command_alignment(card.compute_cmd_align());
        ccb0.emit_alloc_barrier_v2(static_cast<uint8_t>(card.compute_cg_index()),
                                   use_mt ? static_cast<uint16_t>(mt_target)
                                          : card.compute_barrier_target_all(),
                                   use_mt ? mt_grps : all_grps, use_mt ? 2u : 4u, true, true, 1u);
        ccb0.emit_dispatch_barrier(use_mt ? mt_grps : all_grps, use_mt ? 2u : 4u);
        ccb0.pad_to_256();

        ::ge::CommandStreamBuilder ccb1;
        ccb1.set_command_alignment(card.compute_cmd_align());
        ccb1.emit_alloc_barrier_v2(static_cast<uint8_t>(card.compute_cg_index()),
                                   use_mt ? static_cast<uint16_t>(mte_target)
                                          : card.compute_barrier_target_all(),
                                   use_mt ? mte_grps : all_grps, use_mt ? 3u : 4u, true, true, 1u);
        ccb1.emit_update_recipe_base0(edma_exec_va, edma_only, 1u);
        ccb1.emit_dispatch_ecb_v3(::ge::kScalGroupEdma, edma_dyn_core, edma_res.static_chunks,
                                  edma_res.single_static, /*single_dynamic=*/true,
                                  edma_res.eng_offset_chunks);
        const uint32_t pre_arm = ::ge::make_g2_mon_arm(
            hw.pre_sob_id, static_cast<uint16_t>(edma_res.total_slices), false);
        ccb1.emit_lbw_write(hw.mon_arm_lbu32, pre_arm, false, 0u, 0u);
        ccb1.emit_fence_wait(hw.fence_id, 1u);
        ccb1.emit_lbw_write(hw.pre_sob_lbu32, 0u, false, 0u, 0u);
        ccb1.emit_dispatch_barrier(use_mt ? mte_grps : all_grps, use_mt ? 3u : 4u);
        ccb1.pad_to_256();

        uint64_t tgt0 = 0ULL, tgt1 = 0ULL;
        std::string serr;
        if (ccb0.has_error() || ccb1.has_error() ||
            !card.submit_compute_ccb(ccb0.bytes(), &tgt0, nullptr, &serr) ||
            !card.submit_compute_ccb(ccb1.bytes(), &tgt1, nullptr, &serr) ||
            !card.wait_compute_cg(tgt1, 2000.0, &serr)) {
            return false;
        }
        std::memset(card.scratch_host_ptr(), 0, kTestBytes);
        if (!card.memcpy_d2h(card.scratch_dev_va(), dst_hbm_va, kTestBytes, nullptr, nullptr)) {
            return false;
        }
        const bool ok = (std::memcmp(card.scratch_host_ptr(), expected.data(), kTestBytes) == 0);
        // Zero test region cleanly before normal collectives start.
        std::memset(card.scratch_host_ptr(), 0, kTestBytes);
        (void)card.memcpy_h2d(src_hbm_va, card.scratch_dev_va(), kTestBytes, nullptr, nullptr);
        (void)card.memcpy_h2d(dst_hbm_va, card.scratch_dev_va(), kTestBytes, nullptr, nullptr);
        return ok;
#endif
    }

    void free_scal_buf_locked(void*& buf) noexcept {
#if defined(__unix__)
        if (buf != nullptr && card_ != nullptr && card_->is_open() &&
            card_->scal_handle() == sync_hw_.pre_sig_owner_scal &&
            card_->scal_instance_id() == sync_hw_.pre_sig_owner_id) {
            ::ge::ScalApiTable api{};
            if (::ge::load_scal_api(api, nullptr)) {
                if (api.scal_free_buffer != nullptr) {
                    using FnFreeBuf = int (*)(void*);
                    reinterpret_cast<FnFreeBuf>(api.scal_free_buffer)(buf);
                }
                ::ge::unload_scal_api(api);
            }
        }
#endif
        buf = nullptr;
    }

    void free_all_cached_entries_locked() noexcept {
        if (card_ == nullptr || !card_->is_open()) return;
#if defined(__unix__)
        ::ge::ScalApiTable api{};
        bool api_loaded = false;
        bool can_free_scal_buf = false;
        auto probe_scal_free = [&](const auto& cache) {
            if (api_loaded) return;
            for (const auto& kv : cache) {
                if (kv.second.tx_stage_scal_buf != nullptr) {
                    api_loaded = ::ge::load_scal_api(api, nullptr);
                    can_free_scal_buf = (api_loaded && api.scal_free_buffer != nullptr);
                    break;
                }
            }
        };
        if (card_->scal_handle() == sync_hw_.pre_sig_owner_scal &&
            card_->scal_instance_id() == sync_hw_.pre_sig_owner_id) {
            probe_scal_free(ccb_cache_);
            probe_scal_free(small_ccb_cache_);
        }
#endif
        auto free_cache = [&](auto& cache) {
            for (auto& kv : cache) {
                if (kv.second.pl_reduce.valid()) {
                    card_->free_prepared_launch(kv.second.pl_reduce);
                }
                if (kv.second.pl_cast_in.valid()) {
                    card_->free_prepared_launch(kv.second.pl_cast_in);
                }
                if (kv.second.pl_cast_out.valid()) {
                    card_->free_prepared_launch(kv.second.pl_cast_out);
                }
#if defined(__unix__)
                if (kv.second.tx_stage_scal_buf != nullptr) {
                    if (can_free_scal_buf) {
                        using FnFreeBufInt = int (*)(void*);
                        (void)reinterpret_cast<FnFreeBufInt>(api.scal_free_buffer)(kv.second.tx_stage_scal_buf);
                    }
                    kv.second.tx_stage_scal_buf = nullptr;
                }
#else
                kv.second.tx_stage_scal_buf = nullptr;
#endif
            }
        };
        free_cache(ccb_cache_);
        free_cache(small_ccb_cache_);
#if defined(__unix__)
        if (api_loaded) {
            ::ge::unload_scal_api(api);
        }
#endif
    }

    void clear_rs_ag_dst_cache() noexcept {
        rs_ag_dst_cache_.clear();
        for (auto& slot : hot_rs_ag_dst_) {
            slot = ksob_detail::RsAgDstHotSlot{};
        }
        hot_rs_ag_dst_next_ = 0u;
    }

    void free_pre_sig_scal_buf_locked() noexcept {
        free_scal_buf_locked(sync_hw_.pre_sig_scal_buf);
        free_scal_buf_locked(sync_hw_.small_pre_sig_scal_buf);
        sync_hw_.pre_sig_owner_scal          = nullptr;
        sync_hw_.pre_sig_owner_id            = 0ULL;
        sync_hw_.pre_sig_exec_dev_va         = 0ULL;
        sync_hw_.pre_sig_dyn_core_addr       = 0u;
        sync_hw_.pre_sig_ready               = false;
        sync_hw_.small_pre_sig_exec_dev_va   = 0ULL;
        sync_hw_.small_pre_sig_dyn_core_addr = 0u;
        sync_hw_.small_pre_sig_ready         = false;
        sync_hw_.small_ring_ready            = false;
        sync_hw_.tx_stage_ready              = false;
    }

    static bool init_hardware_sync(::ge::DirectScalCard& card,
                                   ksob_detail::KsobSyncHw& out,
                                   bool want_small_ring128,
                                   std::string& err) {
        out = ksob_detail::KsobSyncHw{};
        if (!card.is_open() || card.scal_handle() == nullptr) {
            err = "init_hardware_sync: DirectScalCard not open";
            return false;
        }
#if !defined(__unix__)
        (void)want_small_ring128;
        err = "init_hardware_sync: requires Linux Gaudi libscal.so";
        return false;
#else
        if (ksob_detail::is_hcl_loaded_in_process()) {
            err = "init_hardware_sync: HCL loaded in-process; SM1 network_gp_*_2 pool blocked";
            return false;
        }
        ::ge::ScalApiTable api{};
        if (!::ge::load_scal_api(api, &err)) return false;
        struct ScalApiGuard {
            ::ge::ScalApiTable& tbl;
            ~ScalApiGuard() { ::ge::unload_scal_api(tbl); }
        } api_guard{api};

        using FnGetByName  = int (*)(void*, const char*, void**);
        using FnStrmInfo   = int (*)(void*, ksob_detail::ScalStreamInfoAbi*);
        using FnSoPoolInfo = int (*)(void*, ksob_detail::ScalSoPoolInfoAbi*);
        using FnCoreInfoV2 = int (*)(void*, ksob_detail::ScalControlCoreInfoV2Abi*);

        auto fn_get_strm  = reinterpret_cast<FnGetByName>(api.scal_get_stream_handle_by_name);
        auto fn_strm_info = reinterpret_cast<FnStrmInfo>(api.scal_stream_get_info);
        auto fn_so_pool   = reinterpret_cast<FnGetByName>(api.scal_get_so_pool_handle_by_name);
        auto fn_so_info   = reinterpret_cast<FnSoPoolInfo>(api.scal_so_pool_get_info);
        auto fn_mon_pool  = reinterpret_cast<FnGetByName>(api.scal_get_so_monitor_handle_by_name);
        auto fn_mon_info  = reinterpret_cast<FnSoPoolInfo>(::dlsym(api.handle, "scal_monitor_pool_get_info"));
        auto fn_core_info = reinterpret_cast<FnCoreInfoV2>(::dlsym(api.handle, "scal_control_core_get_infoV2"));
        if (!fn_get_strm || !fn_strm_info || !fn_so_pool || !fn_so_info ||
            !fn_mon_pool || !fn_mon_info || !fn_core_info) {
            err = "init_hardware_sync: required libscal.so stream/monitor/core symbols unavailable";
            return false;
        }

        void* scal = card.scal_handle();
        void* compute0 = nullptr;
        if (fn_get_strm(scal, "compute0", &compute0) != 0 || compute0 == nullptr) {
            err = "init_hardware_sync: scal_get_stream_handle_by_name(compute0) failed";
            return false;
        }
        ksob_detail::ScalStreamInfoAbi si{};
        if (fn_strm_info(compute0, &si) != 0 || si.scheduler_handle == nullptr) {
            err = "init_hardware_sync: scal_stream_get_info(compute0) failed";
            return false;
        }
        ksob_detail::ScalControlCoreInfoV2Abi cinfo{};
        if (fn_core_info(si.scheduler_handle, &cinfo) != 0 || cinfo.dccm_message_queue_address == 0ULL) {
            err = "init_hardware_sync: failed to query compute0 scheduler dccm_message_queue_address";
            return false;
        }

        void* sp = nullptr;
        void* mp = nullptr;
        ksob_detail::ScalSoPoolInfoAbi spi{};
        ksob_detail::ScalSoPoolInfoAbi mpi{};
        if (fn_so_pool(scal, "network_gp_sos_2", &sp) != 0 || sp == nullptr ||
            fn_mon_pool(scal, "network_gp_monitors_2", &mp) != 0 || mp == nullptr ||
            fn_so_info(sp, &spi) != 0 || fn_mon_info(mp, &mpi) != 0 ||
            spi.smIndex != mpi.smIndex || spi.smIndex > banz::inchain_roce::kG2MaxDcoreIndex) {
            err = "init_hardware_sync: same-SM network_gp_*_2 pool unavailable";
            return false;
        }
        if (spi.size <= kKsobPchainTopSobs + kKsobSobSlotOffset + (kKsobNumBanks - 1u) ||
            mpi.size <= kKsobPchainTopMons + kKsobMonSlotOffset) {
            err = "init_hardware_sync: SM1 pool too small for disjoint kSob SOB/monitor slots";
            return false;
        }

        const uint32_t sob_first = spi.baseIdx + kKsobSobSlotOffset;
        const uint32_t sob_last  = sob_first + (kKsobNumBanks - 1u);
        const uint32_t mon       = mpi.baseIdx + kKsobMonSlotOffset;
        if (sob_last > banz::inchain_roce::kG2MaxSobId || mon > banz::inchain_roce::kG2MaxMonId) {
            err = "init_hardware_sync: SOB or monitor index exceeds Gaudi 2 hardware limit";
            return false;
        }
        if ((sob_first >> banz::inchain_roce::kG2SobBankGroupShift) !=
            (sob_last >> banz::inchain_roce::kG2SobBankGroupShift)) {
            err = "init_hardware_sync: ping-pong SOBs cross 2048-SOB monitor group boundary";
            return false;
        }

        const uint64_t expected_sm_base =
            banz::inchain_roce::kG2Dcore0SmObjsBase +
            static_cast<uint64_t>(spi.smIndex) * banz::inchain_roce::kG2DcoreStride;
        if (spi.smBaseAddr != 0ULL && spi.smBaseAddr != expected_sm_base) {
            err = "init_hardware_sync: SM base address mismatch against Gaudi 2 DCORE stride";
            return false;
        }
        out.sm_dcore      = spi.smIndex;
        out.sm_base_addr  = expected_sm_base;
        out.sob_pool_size = spi.size;
        out.mon_id        = static_cast<uint16_t>(mon);
        out.sched_dccm_mq = cinfo.dccm_message_queue_address;
        out.fence_id      = kKsobFenceId;
        out.pre_sig_owner_scal = scal;
        out.pre_sig_owner_id   = card.scal_instance_id();

        for (uint32_t b = 0u; b < kKsobNumBanks; ++b) {
            out.sob_id[b] = static_cast<uint16_t>(sob_first + b);
            if (!banz::inchain_roce::compute_sm_sob_addrs(
                    out.sm_dcore, out.sob_id[b], out.sob_lbw64[b], out.sob_lbw27[b], out.sob_lbu32[b]) ||
                !banz::inchain_roce::validate_remote_sob_lbw27(out.sob_lbw27[b]) ||
                out.sob_lbu32[b] == kKsobForbiddenSobLbw) {
                err = "init_hardware_sync: invalid SM SOB address encoding";
                out = ksob_detail::KsobSyncHw{};
                return false;
            }
        }
        const bool have_pre_sob_slot =
            (spi.size > kKsobPchainTopSobs + kKsobSobSlotOffset + kKsobNumBanks) &&
            ((sob_last + 1u) <= banz::inchain_roce::kG2MaxSobId) &&
            ((sob_first >> banz::inchain_roce::kG2SobBankGroupShift) ==
             ((sob_last + 1u) >> banz::inchain_roce::kG2SobBankGroupShift));
        if (have_pre_sob_slot) {
            out.pre_sob_id = static_cast<uint16_t>(sob_last + 1u);
            if (!banz::inchain_roce::compute_sm_sob_addrs(
                    out.sm_dcore, out.pre_sob_id, out.pre_sob_lbw64, out.pre_sob_lbw27, out.pre_sob_lbu32) ||
                !banz::inchain_roce::validate_remote_sob_lbw27(out.pre_sob_lbw27) ||
                out.pre_sob_lbu32 == kKsobForbiddenSobLbw) {
                out.pre_sob_id    = 0u;
                out.pre_sob_lbw64 = 0ULL;
                out.pre_sob_lbw27 = 0u;
                out.pre_sob_lbu32 = 0u;
            }
        }
        // Dedicated AllGather-phase SOBs (`sob_ag_id[0..kKsobNumBanks-1]`) for 2-phase in-chain RS+AG.
        // Placed immediately after `pre_sob_id` within the same 2048-SOB monitor group so the shared
        // `mon_id` can arm `sob_id[b]`, `pre_sob_id`, and `sob_ag_id[b]` with zero MON_CONFIG rewrite.
        const uint32_t ag_first = sob_last + 2u;
        const uint32_t ag_last  = ag_first + (kKsobNumBanks - 1u);
        const bool have_ag_sob_slots =
            (out.pre_sob_lbu32 != 0u) &&
            (spi.size > kKsobPchainTopSobs + kKsobSobSlotOffset + (2u * kKsobNumBanks)) &&
            (ag_last <= banz::inchain_roce::kG2MaxSobId) &&
            ((sob_first >> banz::inchain_roce::kG2SobBankGroupShift) ==
             (ag_last >> banz::inchain_roce::kG2SobBankGroupShift));
        if (have_ag_sob_slots) {
            bool all_ag_ok = true;
            for (uint32_t b = 0u; b < kKsobNumBanks; ++b) {
                out.sob_ag_id[b] = static_cast<uint16_t>(ag_first + b);
                if (!banz::inchain_roce::compute_sm_sob_addrs(
                        out.sm_dcore, out.sob_ag_id[b], out.sob_ag_lbw64[b],
                        out.sob_ag_lbw27[b], out.sob_ag_lbu32[b]) ||
                    !banz::inchain_roce::validate_remote_sob_lbw27(out.sob_ag_lbw27[b]) ||
                    out.sob_ag_lbu32[b] == kKsobForbiddenSobLbw) {
                    all_ag_ok = false;
                    break;
                }
            }
            if (all_ag_ok) {
                out.sob_ag_ready = true;
            } else {
                for (uint32_t b = 0u; b < kKsobNumBanks; ++b) {
                    out.sob_ag_id[b]    = 0u;
                    out.sob_ag_lbw64[b] = 0ULL;
                    out.sob_ag_lbw27[b] = 0u;
                    out.sob_ag_lbu32[b] = 0u;
                }
                out.sob_ag_ready = false;
            }
        }
        if (!banz::inchain_roce::compute_sm_mon_addrs(out.sm_dcore, out.mon_id, out.mon_addrs)) {
            err = "init_hardware_sync: invalid SM monitor register addresses";
            out = ksob_detail::KsobSyncHw{};
            return false;
        }
        out.mon_arm_lbu32 = ksob_detail::lbw64_to_lbu32(out.mon_addrs.arm);

        const uint8_t all_grps[4] = {
            ::ge::kScalGroupMme, ::ge::kScalGroupTpc, ::ge::kScalGroupEdma, ::ge::kScalGroupRtr
        };
        const uint32_t mon_cfg_val = ::ge::make_g2_mon_config(
            out.sob_id[0], /*wr_num=*/0u, /*cq_en=*/false, /*lbw_en=*/false, /*long_sob=*/false);
        const uint32_t disarm_arm_val = ::ge::make_g2_mon_arm(
            out.sob_id[0], /*target_val=*/0u, /*equal_mode=*/false);

        // Pass 1: Zero SOB[0..kKsobNumBanks-1] (+ optional pre_sob) and disarm any stale armed state on mon_id.
        {
            ::ge::CommandStreamBuilder ccb;
            ccb.set_command_alignment(card.compute_cmd_align());
            ccb.emit_alloc_barrier_v2(static_cast<uint8_t>(card.compute_cg_index()),
                                      card.compute_barrier_target_all(), all_grps, 4u, true, true, 1u);
            for (uint32_t b = 0u; b < kKsobNumBanks; ++b) {
                ccb.emit_lbw_write(out.sob_lbu32[b], 0u);
            }
            if (out.pre_sob_lbu32 != 0u) {
                ccb.emit_lbw_write(out.pre_sob_lbu32, 0u);
            }
            if (out.sob_ag_ready) {
                for (uint32_t b = 0u; b < kKsobNumBanks; ++b) {
                    ccb.emit_lbw_write(out.sob_ag_lbu32[b], 0u);
                }
            }
            ccb.emit_lbw_write(ksob_detail::lbw64_to_lbu32(out.mon_addrs.pay_addrl),
                               static_cast<uint32_t>(out.sob_lbw64[0] & 0xFFFFFFFFULL));
            ccb.emit_lbw_write(ksob_detail::lbw64_to_lbu32(out.mon_addrs.pay_addrh),
                               static_cast<uint32_t>(out.sob_lbw64[0] >> 32u));
            ccb.emit_lbw_write(ksob_detail::lbw64_to_lbu32(out.mon_addrs.pay_data), 0x80000000u);
            ccb.emit_lbw_write(ksob_detail::lbw64_to_lbu32(out.mon_addrs.config), mon_cfg_val);
            ccb.emit_lbw_write(out.mon_arm_lbu32, disarm_arm_val);
            ccb.emit_dispatch_barrier(all_grps, 4u);
            ccb.pad_to_256();
            if (ccb.has_error()) {
                err = "init_hardware_sync: CommandStreamBuilder error during monitor disarm pass";
                out = ksob_detail::KsobSyncHw{};
                return false;
            }
            uint64_t tgt = 0ULL;
            if (!card.submit_compute_ccb(ccb.bytes(), &tgt, nullptr, &err) ||
                !card.wait_compute_cg(tgt, 2000.0, &err)) {
                out = ksob_detail::KsobSyncHw{};
                return false;
            }
        }

        // Pass 2: Permanently program mon_id payload -> compute0 scheduler DCCM MQ fence_id (60),
        // permanent MON_CONFIG for the shared 2048-SOB group, and re-zero SOB[0..kKsobNumBanks-1] (+ pre_sob).
        {
            ::ge::SchedMonExpFenceUpdate upd{};
            upd.opcode   = 0u; // MON_EXP_FENCE_UPDATE
            upd.fence_id = out.fence_id & 0x3Fu;
            uint32_t pay_data = 0u;
            std::memcpy(&pay_data, &upd, sizeof(pay_data));

            ::ge::CommandStreamBuilder ccb;
            ccb.set_command_alignment(card.compute_cmd_align());
            ccb.emit_alloc_barrier_v2(static_cast<uint8_t>(card.compute_cg_index()),
                                      card.compute_barrier_target_all(), all_grps, 4u, true, true, 1u);
            ccb.emit_lbw_write(ksob_detail::lbw64_to_lbu32(out.mon_addrs.pay_addrl),
                               static_cast<uint32_t>(out.sched_dccm_mq & 0xFFFFFFFFULL));
            ccb.emit_lbw_write(ksob_detail::lbw64_to_lbu32(out.mon_addrs.pay_addrh),
                               static_cast<uint32_t>(out.sched_dccm_mq >> 32u));
            ccb.emit_lbw_write(ksob_detail::lbw64_to_lbu32(out.mon_addrs.pay_data), pay_data);
            ccb.emit_lbw_write(ksob_detail::lbw64_to_lbu32(out.mon_addrs.config), mon_cfg_val);
            for (uint32_t b = 0u; b < kKsobNumBanks; ++b) {
                ccb.emit_lbw_write(out.sob_lbu32[b], 0u);
            }
            if (out.pre_sob_lbu32 != 0u) {
                ccb.emit_lbw_write(out.pre_sob_lbu32, 0u);
            }
            if (out.sob_ag_ready) {
                for (uint32_t b = 0u; b < kKsobNumBanks; ++b) {
                    ccb.emit_lbw_write(out.sob_ag_lbu32[b], 0u);
                }
            }
            ccb.emit_dispatch_barrier(all_grps, 4u);
            ccb.pad_to_256();
            if (ccb.has_error()) {
                err = "init_hardware_sync: CommandStreamBuilder error during monitor setup pass";
                out = ksob_detail::KsobSyncHw{};
                return false;
            }
            uint64_t tgt = 0ULL;
            if (!card.submit_compute_ccb(ccb.bytes(), &tgt, nullptr, &err) ||
                !card.wait_compute_cg(tgt, 2000.0, &err)) {
                out = ksob_detail::KsobSyncHw{};
                return false;
            }
        }

        // Pass 3 (optional zero-host-wait Engine-to-Scheduler pre_sig fence self-test):
        // Builds a 768B static TPC ECB (`TPC0` emits `MSG_LONG(pre_sob, +1)`) staged in `hbm_shared`
        // (or `host_shared` fallback) and runs a one-shot silicon round-trip proving `pre_sig ->
        // MON_ARM(pre_sob >= 1) -> FENCE_WAIT(60, 1) -> pre_sob = 0` completes cleanly. If any step
        // fails, gracefully disables `pre_sig_ready` so runtime falls back to host `wait_chain()`.
        if (out.pre_sob_lbu32 != 0u && api.scal_get_pool_handle_by_name != nullptr &&
            api.scal_allocate_buffer != nullptr && api.scal_free_buffer != nullptr &&
            api.scal_buffer_get_info != nullptr) {
            using FnAllocBuf = int (*)(void*, uint64_t, void**);
            using FnFreeBuf  = int (*)(void*);
            using FnBufInfo  = int (*)(void*, ksob_detail::ScalBufferInfoAbi*);
            auto fn_pool     = reinterpret_cast<FnGetByName>(api.scal_get_pool_handle_by_name);
            auto fn_alloc    = reinterpret_cast<FnAllocBuf>(api.scal_allocate_buffer);
            auto fn_free     = reinterpret_cast<FnFreeBuf>(api.scal_free_buffer);
            auto fn_binfo    = reinterpret_cast<FnBufInfo>(api.scal_buffer_get_info);

            const uint32_t n_tpcs = std::max<uint32_t>(1u, std::min<uint32_t>(card.tpc_completions(), 24u));
            std::vector<uint8_t> ecb_img;
            if (banz::inchain_roce::build_ksob_pre_signal_tpc_ecb(n_tpcs, out.pre_sob_lbw64, ecb_img, nullptr)) {
                void* host_pool = nullptr;
                void* hbm_pool  = nullptr;
                (void)fn_pool(scal, "host_shared", &host_pool);
                (void)fn_pool(scal, "hbm_shared", &hbm_pool);

                void* exec_buf = nullptr;
                ksob_detail::ScalBufferInfoAbi exec_info{};
                bool staged_ok = false;

                if (host_pool != nullptr) {
                    void* host_buf = nullptr;
                    ksob_detail::ScalBufferInfoAbi host_info{};
                    if (fn_alloc(host_pool, ecb_img.size(), &host_buf) == 0 && host_buf != nullptr &&
                        fn_binfo(host_buf, &host_info) == 0 && host_info.host_address != nullptr &&
                        host_info.device_address != 0ULL) {
                        std::memcpy(host_info.host_address, ecb_img.data(), ecb_img.size());
                        ksob_detail::store_release_fence();
                        if (hbm_pool != nullptr) {
                            void* hbm_buf = nullptr;
                            ksob_detail::ScalBufferInfoAbi hbm_info{};
                            if (fn_alloc(hbm_pool, ecb_img.size(), &hbm_buf) == 0 && hbm_buf != nullptr &&
                                fn_binfo(hbm_buf, &hbm_info) == 0 && hbm_info.device_address != 0ULL &&
                                hbm_info.core_address != 0u && (hbm_info.core_address & 0xFFu) == 0u &&
                                card.memcpy_h2d(hbm_info.device_address, host_info.device_address,
                                                ecb_img.size(), nullptr, nullptr)) {
                                exec_buf  = hbm_buf;
                                exec_info = hbm_info;
                                staged_ok = true;
                                (void)fn_free(host_buf);
                                host_buf = nullptr;
                            } else if (hbm_buf != nullptr) {
                                (void)fn_free(hbm_buf);
                            }
                        }
                        if (!staged_ok && host_buf != nullptr) {
                            if (host_info.core_address != 0u && (host_info.core_address & 0xFFu) == 0u) {
                                exec_buf  = host_buf;
                                exec_info = host_info;
                                staged_ok = true;
                                host_buf  = nullptr;
                            } else {
                                (void)fn_free(host_buf);
                                host_buf = nullptr;
                            }
                        }
                    } else if (host_buf != nullptr) {
                        (void)fn_free(host_buf);
                    }
                }

                if (staged_ok && exec_buf != nullptr) {
                    const uint8_t tpc_only[1] = {::ge::kScalGroupTpc};
                    ::ge::CommandStreamBuilder ccb;
                    ccb.set_command_alignment(card.compute_cmd_align());
                    ccb.emit_alloc_barrier_v2(static_cast<uint8_t>(card.compute_cg_index()),
                                              card.compute_barrier_target_all(), all_grps, 4u, true, true, 1u);
                    ccb.emit_update_recipe_base0(exec_info.device_address, tpc_only, 1u);
                    ccb.emit_dispatch_ecb_v3(::ge::kScalGroupTpc, exec_info.core_address,
                                             /*static_chunks=*/1u, /*single_static=*/true,
                                             /*single_dynamic=*/true, /*eng_off_chunks=*/0u);
                    const uint32_t pre_arm = ::ge::make_g2_mon_arm(out.pre_sob_id, 1u, false);
                    ccb.emit_lbw_write(out.mon_arm_lbu32, pre_arm, false, 0u, 0u);
                    ccb.emit_fence_wait(out.fence_id, 1u);
                    ccb.emit_lbw_write(out.pre_sob_lbu32, 0u, false, 0u, 0u);
                    ccb.emit_dispatch_barrier(all_grps, 4u);
                    ccb.pad_to_256();
                    uint64_t tgt = 0ULL;
                    std::string perr;
                    if (!ccb.has_error() &&
                        card.submit_compute_ccb(ccb.bytes(), &tgt, nullptr, &perr) &&
                        card.wait_compute_cg(tgt, 2000.0, &perr)) {
                        out.pre_sig_scal_buf      = exec_buf;
                        out.pre_sig_owner_scal    = scal;
                        out.pre_sig_owner_id      = card.scal_instance_id();
                        out.pre_sig_exec_dev_va   = exec_info.device_address;
                        out.pre_sig_dyn_core_addr = exec_info.core_address;
                        out.pre_sig_ready         = true;
                    } else {
                        (void)fn_free(exec_buf);
                    }
                }
            }
        }

        // Pass 2b & 3b (optional dedicated 128-bank small-message ring SOBs + independent pre_sig):
        // Validates `spi.size >= 202`, same 2048-SOB monitor group, `<= 8191`, and every LBW27/LBU32;
        // zeroes all 128 small RX SOBs + independent `small_pre_sob`, then runs a live silicon
        // round-trip on `small_pre_sig`. Any failure falls back cleanly (`small_ring_ready = false`).
        if (want_small_ring128) {
            ksob_detail::KsobSmallRingSobLayout small_layout{};
            if (!ksob_detail::validate_and_plan_small_ring128_sobs(
                    spi.smIndex, spi.baseIdx, spi.size, small_layout)) {
                out.small_ring_reject_reason = small_layout.reject_reason;
            } else {
                // Pass 2b: Zero all 128 small RX SOBs + independent small pre_sob.
                ::ge::CommandStreamBuilder ccb_s;
                ccb_s.set_command_alignment(card.compute_cmd_align());
                ccb_s.emit_alloc_barrier_v2(static_cast<uint8_t>(card.compute_cg_index()),
                                            card.compute_barrier_target_all(), all_grps, 4u, true, true, 1u);
                for (uint32_t b = 0u; b < kKsobSmallNumBanks; ++b) {
                    ccb_s.emit_lbw_write(small_layout.sob_lbu32[b], 0u);
                }
                ccb_s.emit_lbw_write(small_layout.pre_sob_lbu32, 0u);
                ccb_s.emit_dispatch_barrier(all_grps, 4u);
                ccb_s.pad_to_256();
                uint64_t stgt = 0ULL;
                std::string serr;
                if (ccb_s.has_error() ||
                    !card.submit_compute_ccb(ccb_s.bytes(), &stgt, nullptr, &serr) ||
                    !card.wait_compute_cg(stgt, 2000.0, &serr)) {
                    out.small_ring_reject_reason = "small-ring Pass 2b SOB zeroing failed";
                } else {
                    for (uint32_t b = 0u; b < kKsobSmallNumBanks; ++b) {
                        out.small_sob_id[b]    = small_layout.sob_id[b];
                        out.small_sob_lbw64[b] = small_layout.sob_lbw64[b];
                        out.small_sob_lbw27[b] = small_layout.sob_lbw27[b];
                        out.small_sob_lbu32[b] = small_layout.sob_lbu32[b];
                    }
                    out.small_pre_sob_id    = small_layout.pre_sob_id;
                    out.small_pre_sob_lbw64 = small_layout.pre_sob_lbw64;
                    out.small_pre_sob_lbw27 = small_layout.pre_sob_lbw27;
                    out.small_pre_sob_lbu32 = small_layout.pre_sob_lbu32;

                    // Pass 3b: Stage & silicon round-trip independent small_pre_sig TPC ECB.
                    const uint32_t n_tpcs = std::max<uint32_t>(1u, std::min<uint32_t>(card.tpc_completions(), 24u));
                    std::vector<uint8_t> secb_img;
                    void*    s_exec_buf  = nullptr;
                    uint64_t s_exec_va   = 0ULL;
                    uint32_t s_dyn_core  = 0u;
                    if (banz::inchain_roce::build_ksob_pre_signal_tpc_ecb(
                            n_tpcs, out.small_pre_sob_lbw64, secb_img, nullptr) &&
                        stage_ecb_image_to_scal_buf(card, secb_img, s_exec_buf, s_exec_va, s_dyn_core)) {
                        const uint8_t tpc_only[1] = {::ge::kScalGroupTpc};
                        ::ge::CommandStreamBuilder ccb_p;
                        ccb_p.set_command_alignment(card.compute_cmd_align());
                        ccb_p.emit_alloc_barrier_v2(static_cast<uint8_t>(card.compute_cg_index()),
                                                    card.compute_barrier_target_all(), all_grps, 4u, true, true, 1u);
                        ccb_p.emit_update_recipe_base0(s_exec_va, tpc_only, 1u);
                        ccb_p.emit_dispatch_ecb_v3(::ge::kScalGroupTpc, s_dyn_core,
                                                   /*static_chunks=*/1u, /*single_static=*/true,
                                                   /*single_dynamic=*/true, /*eng_off_chunks=*/0u);
                        const uint32_t sp_arm = ::ge::make_g2_mon_arm(out.small_pre_sob_id, 1u, false);
                        ccb_p.emit_lbw_write(out.mon_arm_lbu32, sp_arm, false, 0u, 0u);
                        ccb_p.emit_fence_wait(out.fence_id, 1u);
                        ccb_p.emit_lbw_write(out.small_pre_sob_lbu32, 0u, false, 0u, 0u);
                        ccb_p.emit_dispatch_barrier(all_grps, 4u);
                        ccb_p.pad_to_256();
                        uint64_t ptgt = 0ULL;
                        std::string perr;
                        if (!ccb_p.has_error() &&
                            card.submit_compute_ccb(ccb_p.bytes(), &ptgt, nullptr, &perr) &&
                            card.wait_compute_cg(ptgt, 2000.0, &perr)) {
                            out.small_pre_sig_scal_buf      = s_exec_buf;
                            out.small_pre_sig_exec_dev_va   = s_exec_va;
                            out.small_pre_sig_dyn_core_addr = s_dyn_core;
                            out.small_pre_sig_ready         = true;
                            out.small_ring_ready            = true;
                        } else {
                            if (api.scal_free_buffer != nullptr && s_exec_buf != nullptr) {
                                using FnFreeBuf = int (*)(void*);
                                (void)reinterpret_cast<FnFreeBuf>(api.scal_free_buffer)(s_exec_buf);
                            }
                            out.small_ring_reject_reason = "small-ring Pass 3b pre_sig self-test failed";
                        }
                    } else {
                        out.small_ring_reject_reason = "small-ring Pass 3b pre_sig ECB staging failed";
                    }
                }
            }
        }

        // Direct ~5 ns compute0 CG host fence counter for non-blocking bank retirement &
        // cross-rank hardware GPU completion observation (eliminating CPU-skew barrier stalls).
        {
            const char* direct_poll_env = std::getenv("BANZ_DIRECT_CG_POLL");
            const bool allow_direct_poll = (!direct_poll_env || std::strcmp(direct_poll_env, "0") != 0);
            if (allow_direct_poll &&
                api.scal_get_completion_group_handle_by_name != nullptr &&
                api.scal_completion_group_get_infoV3 != nullptr) {
                using FnCgInfoV3 = int (*)(void*, ksob_detail::ScalCgInfoV3Abi*);
                auto fn_cg_by_name = reinterpret_cast<FnGetByName>(api.scal_get_completion_group_handle_by_name);
                auto fn_cg_info    = reinterpret_cast<FnCgInfoV3>(api.scal_completion_group_get_infoV3);
                void* cg_handle    = nullptr;
                ksob_detail::ScalCgInfoV3Abi cg_info{};
                if (fn_cg_by_name(scal, "compute_completion_queue0", &cg_handle) == 0 &&
                    cg_handle != nullptr &&
                    fn_cg_info(cg_handle, &cg_info) == 0) {
                    if (api.scal_get_host_fence_counter_handle_by_name != nullptr &&
                        api.scal_host_fence_counter_get_info != nullptr) {
                        using FnHfcInfo = int (*)(void*, ksob_detail::ScalHostFenceCounterInfoAbi*);
                        auto fn_hfc_by_name = reinterpret_cast<FnGetByName>(api.scal_get_host_fence_counter_handle_by_name);
                        auto fn_hfc_info    = reinterpret_cast<FnHfcInfo>(api.scal_host_fence_counter_get_info);
                        void* hfc_handle    = nullptr;
                        if (fn_hfc_by_name(scal, "compute_completion_queue0", &hfc_handle) == 0 &&
                            hfc_handle != nullptr) {
                            ksob_detail::ScalHostFenceCounterInfoAbi hfc_info{};
                            constexpr uint64_t kTailGuardCanary = 0x5A5A5A5AA5A5A5A5ULL;
                            for (uint64_t& g : hfc_info.abi_tail_guard) g = kTailGuardCanary;
                            if (fn_hfc_info(hfc_handle, &hfc_info) == 0 &&
                                hfc_info.abi_tail_guard[0] == kTailGuardCanary &&
                                hfc_info.abi_tail_guard[7] == kTailGuardCanary &&
                                hfc_info.ctr != nullptr) {
                                const uint64_t obs = __atomic_load_n(hfc_info.ctr, __ATOMIC_ACQUIRE);
                                if (obs != 0xFFFFFFFFFFFFFFFFULL && obs == cg_info.current_value) {
                                    out.cg_host_fence_ctr = hfc_info.ctr;
                                }
                            }
                        }
                    }
                    if (out.cg_host_fence_ctr == nullptr) {
                        out.cg_host_fence_ctr = ksob_detail::probe_scal_cg_counter_ptr(cg_handle, cg_info);
                    }
                }
            }
        }

        out.ready = true;
        return true;
#endif
    }

    bool bind_peer_targets_from_mesh(const ksob_detail::KsobMesh& mesh,
                                     uint32_t self_rank,
                                     std::string& err) {
        for (auto& ep : endpoints_) {
            const uint32_t p = ep.peer_rank;
            if (p >= kKsobWorldSize || p == self_rank) {
                err = "bind_peer_targets_from_mesh: invalid peer_rank";
                return false;
            }
            for (uint32_t b = 0u; b < kKsobNumBanks; ++b) {
                ep.peer_rx_va[b]        = mesh.rx_bank_va[p][b][self_rank];
                ep.peer_sob_lbw27[b]    = mesh.sob_lbw27[p][b];
                ep.peer_sob_ag_lbw27[b] = rs_ag_ready_ ? mesh.sob_ag_lbw27[p][b] : 0u;
                if (ep.peer_rx_va[b] == 0ULL ||
                    !banz::inchain_roce::validate_remote_sob_lbw27(ep.peer_sob_lbw27[b])) {
                    err = "bind_peer_targets_from_mesh: invalid peer RX VA or SOB LBW27";
                    return false;
                }
                if (rs_ag_ready_) {
                    if (!banz::inchain_roce::validate_remote_sob_lbw27(ep.peer_sob_ag_lbw27[b]) ||
                        ep.peer_sob_ag_lbw27[b] == ep.peer_sob_lbw27[b]) {
                        err = "bind_peer_targets_from_mesh: invalid or aliased peer AG SOB LBW27";
                        return false;
                    }
                }
            }
            for (uint32_t a = 0u; a < kKsobNumBanks; ++a) {
                for (uint32_t b = a + 1u; b < kKsobNumBanks; ++b) {
                    if (ep.peer_rx_va[a] == ep.peer_rx_va[b] ||
                        ep.peer_sob_lbw27[a] == ep.peer_sob_lbw27[b] ||
                        (rs_ag_ready_ && (ep.peer_sob_ag_lbw27[a] == ep.peer_sob_ag_lbw27[b] ||
                                          ep.peer_sob_ag_lbw27[a] == ep.peer_sob_lbw27[b] ||
                                          ep.peer_sob_ag_lbw27[b] == ep.peer_sob_lbw27[a]))) {
                        err = "bind_peer_targets_from_mesh: aliased ring banks on peer " + std::to_string(p);
                        return false;
                    }
                }
            }
            if (small_ring128_active_) {
                for (uint32_t b = 0u; b < kKsobSmallNumBanks; ++b) {
                    ep.small_peer_rx_va[b]     = mesh.small_rx_bank_va[p][b][self_rank];
                    ep.small_peer_sob_lbw27[b] = mesh.small_sob_lbw27[p][b];
                    if (ep.small_peer_rx_va[b] == 0ULL ||
                        !banz::inchain_roce::validate_remote_sob_lbw27(ep.small_peer_sob_lbw27[b])) {
                        err = "bind_peer_targets_from_mesh: invalid peer small-ring RX VA or SOB LBW27";
                        return false;
                    }
                    // Verify strict disjointness from all Large-16 RX and AG SOBs.
                    for (uint32_t lb = 0u; lb < kKsobNumBanks; ++lb) {
                        if (ep.small_peer_sob_lbw27[b] == ep.peer_sob_lbw27[lb] ||
                            (rs_ag_ready_ && ep.small_peer_sob_lbw27[b] == ep.peer_sob_ag_lbw27[lb])) {
                            err = "bind_peer_targets_from_mesh: small-ring SOB collides with large-ring SOB";
                            return false;
                        }
                    }
                }
                for (uint32_t a = 0u; a < kKsobSmallNumBanks; ++a) {
                    for (uint32_t b = a + 1u; b < kKsobSmallNumBanks; ++b) {
                        if (ep.small_peer_rx_va[a] == ep.small_peer_rx_va[b] ||
                            ep.small_peer_sob_lbw27[a] == ep.small_peer_sob_lbw27[b]) {
                            err = "bind_peer_targets_from_mesh: aliased small-ring banks on peer " +
                                  std::to_string(p);
                            return false;
                        }
                    }
                }
            }
        }
        if (bf16_wire_ready_ && rs_ag_ready_) {
            for (uint32_t r = 0u; r < kKsobWorldSize; ++r) {
                peer_bf16_ag_va_[r] = mesh.bf16_ag_va[r];
                if (peer_bf16_ag_va_[r] == 0ULL) {
                    err = "bind_peer_targets_from_mesh: missing peer bf16_ag_va";
                    return false;
                }
            }
        } else {
            peer_bf16_ag_va_.fill(0ULL);
        }
        return !endpoints_.empty();
    }

    void invalidate_hot_ccb_cache() noexcept {
        for (auto& dtype_row : hot_ccb_) {
            for (auto& mode_row : dtype_row) {
                for (auto& slot : mode_row) {
                    slot = ksob_detail::KsobHotCacheSlot{};
                }
            }
        }
        for (auto& dtype_row : small_hot_ccb_) {
            for (auto& mode_row : dtype_row) {
                for (auto& slot : mode_row) {
                    slot = ksob_detail::KsobHotCacheSlot{};
                }
            }
        }
    }

    uint64_t max_inflight_target() const noexcept {
        uint64_t tgt = std::max(inflight_target_, large_ring_.max_target());
        if (small_ring128_active_) {
            tgt = std::max(tgt, small_ring_.max_target());
        }
        return tgt;
    }

    void poll_local_cg_and_retire() noexcept {
        if (sync_hw_.cg_host_fence_ctr == nullptr) return;
        const uint64_t obs = __atomic_load_n(sync_hw_.cg_host_fence_ctr, __ATOMIC_ACQUIRE);
        if (obs == 0xFFFFFFFFFFFFFFFFULL || obs < last_observed_cg_) {
            sync_hw_.cg_host_fence_ctr = nullptr;
            if (mesh_ != nullptr) mesh_->detach_hw_cg_ctr(rank_);
            return;
        }
        if (obs > last_observed_cg_) last_observed_cg_ = obs;
        if (obs > 0ULL) {
            retire_inflight_up_to(obs);
        }
    }

    bool has_pending_deferred_banks() const noexcept {
        return large_ring_.any_deferred_pending() ||
               (small_ring128_active_ && small_ring_.any_deferred_pending());
    }

    // Populates canonical rank-order (`rank_va[0..world-1]`, where `rank_va[rank_] == src_va`)
    // and ascending peer-order (`peer_va[0..n_peers-1]`) VAs for a Direct-RX Fused AllReduce bank.
    void fill_deferred_reduce_info(uint32_t bank,
                                   uint64_t src_va,
                                   bool is_bf16,
                                   bool is_small_ring,
                                   DeferredReduceInfo& out) const noexcept {
        out.reset();
        out.active        = true;
        out.is_bf16       = is_bf16;
        out.world         = world_size_;
        out.local_rank    = rank_;
        out.n_peers       = (world_size_ > 0u) ? (world_size_ - 1u) : 0u;
        out.bank          = bank;
        out.src_va        = src_va;
        out.is_small_ring = is_small_ring;
        uint32_t pi       = 0u;
        for (uint32_t r = 0u; r < world_size_ && r < kKsobWorldSize; ++r) {
            if (r == rank_) {
                out.rank_va[r] = src_va;
            } else {
                const uint64_t rva = is_small_ring ? local_small_rx_va_[bank][r] : local_rx_va_[bank][r];
                out.rank_va[r] = rva;
                if (pi < 7u) out.peer_va[pi++] = rva;
            }
        }
    }

    // Any earlier deferred-reduce bank whose consumer TPC ran on force-ordered `compute0`
    // strictly BEFORE `ordering_target` can now safely tie its retirement watermark to
    // `ordering_target`, guaranteeing peers never reuse that bank before the consumer finishes.
    void promote_pending_deferred_banks(uint64_t ordering_target) noexcept {
        if (ordering_target == 0ULL) return;
        auto promote_ring = [&](auto& ring, KsobRingClass rc) noexcept {
            for (uint32_t b = 0u; b < ring.kNumBanks; ++b) {
                if (!ring.deferred_pending[b]) continue;
                ring.deferred_pending[b] = false;
                if (ring.inflight_target[b] < ordering_target) {
                    ring.inflight_target[b] = ordering_target;
                }
                if (mesh_ != nullptr) {
                    mesh_->publish_bank_inflight(rank_, b, ring.bank_cycle[b], ring.inflight_target[b], rc);
                }
            }
        };
        promote_ring(large_ring_, KsobRingClass::kLarge16);
        if (small_ring128_active_) {
            promote_ring(small_ring_, KsobRingClass::kSmall128);
        }
    }

    void retire_inflight_up_to(uint64_t completed_target) noexcept {
        bool any_left = false;
        const KsobRingClass split_rc =
            split_inflight_tok_.is_small_ring ? KsobRingClass::kSmall128 : KsobRingClass::kLarge16;
        auto retire_ring = [&](auto& ring, KsobRingClass rc) noexcept {
            for (uint32_t b = 0u; b < ring.kNumBanks; ++b) {
                // Never retire an active split-kicked bank until `finish_allreduce_async` submits
                // its Wait+Reduce (and AG) CCB and that finish target completes, and never retire a
                // deferred-reduce bank until its consumer TPC is ordered behind a subsequent target!
                if ((split_inflight_active_ && split_rc == rc && b == split_inflight_tok_.bank) ||
                    ring.deferred_pending[b]) {
                    any_left = true;
                    continue;
                }
                if (ring.inflight_target[b] != 0ULL && ring.inflight_target[b] <= completed_target) {
                    ring.inflight_target[b]      = 0ULL;
                    ring.inflight_dst_lo[b]      = 0ULL;
                    ring.inflight_dst_hi[b]      = 0ULL;
                    ring.inflight_src_lo[b]      = 0ULL;
                    ring.inflight_src_hi[b]      = 0ULL;
                    ring.inflight_tx_unsynced[b] = false;
                    ring.inflight_call_seq[b]    = 0ULL;
                    if (mesh_ != nullptr) {
                        mesh_->mark_bank_done(rank_, b, ring.bank_cycle[b], rc);
                        mesh_->clear_bank_inflight(rank_, b, rc);
                    }
                }
                if (ring.inflight_target[b] != 0ULL) any_left = true;
            }
        };
        retire_ring(large_ring_, KsobRingClass::kLarge16);
        if (small_ring128_active_) {
            retire_ring(small_ring_, KsobRingClass::kSmall128);
        }
        if (!split_inflight_active_ && inflight_target_ != 0ULL && inflight_target_ <= completed_target) {
            inflight_target_ = 0ULL;
        }
        has_inflight_ = (split_inflight_active_ || inflight_target_ != 0ULL || any_left);
    }

    void flush_ccb_cache_locked() noexcept {
        uint64_t tgt = max_inflight_target();
        const bool any_deferred = has_pending_deferred_banks();
        if (!split_inflight_active_ && (has_inflight_ || tgt != 0ULL || any_deferred) &&
            card_ != nullptr && card_->is_open() && !card_->poisoned()) {
            if (any_deferred) {
                const uint64_t chain_tgt = card_->last_async_chain_target();
                if (chain_tgt > tgt) tgt = chain_tgt;
            }
            std::string werr;
            if (card_->wait_compute_cg(tgt, 2000.0, &werr)) {
                large_ring_.deferred_pending.fill(false);
                small_ring_.deferred_pending.fill(false);
                retire_inflight_up_to(tgt);
            } else {
                if (mesh_ != nullptr) {
                    mesh_->signal_abort(rank_, "flush_ccb_cache_locked: wait_compute_cg failed: " + werr);
                }
                poisoned_ = true;
            }
        }
        has_inflight_    = split_inflight_active_;
        inflight_target_ = 0ULL;
        large_ring_.reset_inflight();
        small_ring_.reset_inflight();
        icache_primed_[0] = false;
        icache_primed_[1] = false;
        invalidate_hot_ccb_cache();
        clear_rs_ag_dst_cache();
        free_all_cached_entries_locked();
        ccb_cache_.clear();
        small_ccb_cache_.clear();
    }

    // Returns true when an FP32 collective should run over in-chain BF16 wire transport.
    bool should_use_bf16_wire(bool is_fp32, size_t numel) const noexcept {
        if (!is_fp32 || !bf16_wire_enabled_ || !bf16_wire_ready_ || numel == 0u) return false;
        const uint64_t wire_bytes64 = static_cast<uint64_t>(numel) * sizeof(uint16_t);
        if (wire_bytes64 == 0ULL || wire_bytes64 > max_bytes_ || wire_bytes64 > 0xFFFFFFFFULL) return false;
        const bool want_rs_ag =
            rs_ag_ready_ && rs_ag_enabled_ &&
            wire_bytes64 >= rs_ag_min_bytes_ &&
            numel >= static_cast<size_t>(kKsobWorldSize) * banz::kG2DetShardAlignElems;
        if (want_rs_ag) {
            return bf16_rs_src_va_ != 0ULL && bf16_rs_ag_va_ != 0ULL && peer_bf16_ag_va_[rank_] != 0ULL;
        }
        return wire_bytes64 <= bf16_tx_slot_bytes_ && wire_bytes64 <= rx_slot_bytes_;
    }

    // Computes chunking, BF16-wire selection, and RS+AG eligibility identically across all 4 ranks.
    bool resolve_plan_for_payload(bool is_fp32,
                                  size_t numel,
                                  bool& out_use_rs_ag,
                                  size_t& out_max_chunk_elems,
                                  bool* out_use_bf16_wire = nullptr) const noexcept {
        out_use_rs_ag       = false;
        out_max_chunk_elems = 0u;
        if (out_use_bf16_wire != nullptr) *out_use_bf16_wire = false;
        const uint32_t caller_elem_bytes = is_fp32 ? sizeof(float) : sizeof(uint16_t);
        const uint64_t caller_bytes64    = static_cast<uint64_t>(numel) * caller_elem_bytes;
        if (numel == 0u || caller_bytes64 == 0ULL || caller_bytes64 > max_bytes_ || caller_bytes64 > 0xFFFFFFFFULL) {
            return false;
        }
        const bool use_bf16_wire = should_use_bf16_wire(is_fp32, numel);
        if (out_use_bf16_wire != nullptr) *out_use_bf16_wire = use_bf16_wire;
        const uint32_t wire_elem_bytes = (is_fp32 && !use_bf16_wire) ? sizeof(float) : sizeof(uint16_t);
        const uint64_t wire_bytes64    = static_cast<uint64_t>(numel) * wire_elem_bytes;
        const size_t   base_slot_elems = rx_slot_bytes_ / wire_elem_bytes;
        if (base_slot_elems == 0u) return false;
        const bool want_rs_ag =
            rs_ag_ready_ && rs_ag_enabled_ &&
            wire_bytes64 >= rs_ag_min_bytes_ &&
            numel >= static_cast<size_t>(kKsobWorldSize) * banz::kG2DetShardAlignElems;
        if (want_rs_ag) {
            const size_t aligned_slot =
                (base_slot_elems / banz::kG2DetShardAlignElems) * banz::kG2DetShardAlignElems;
            if (aligned_slot >= banz::kG2DetShardAlignElems) {
                out_use_rs_ag       = true;
                out_max_chunk_elems = aligned_slot * static_cast<size_t>(kKsobWorldSize);
                return true;
            }
        }
        out_use_rs_ag       = false;
        out_max_chunk_elems = use_bf16_wire
                                  ? std::min<size_t>(base_slot_elems, bf16_tx_slot_bytes_ / sizeof(uint16_t))
                                  : base_slot_elems;
        return out_max_chunk_elems > 0u;
    }

    // Computes symmetric RS+AG active link count from the smallest shard so all 4 ranks
    // unanimously agree on exact per-peer stripe counts and `wait_target`.
    bool compute_rs_ag_shards_and_links(size_t chunk_numel,
                                        uint32_t elem_bytes,
                                        std::array<banz::DeterministicArShard, ::ge::kMaxWorldSize>& out_shards,
                                        uint32_t& out_active_links) const noexcept {
        out_shards       = {};
        out_active_links = 0u;
        if (chunk_numel < static_cast<size_t>(kKsobWorldSize) * banz::kG2DetShardAlignElems) {
            return false;
        }
        const size_t max_shard_elems = banz::compute_deterministic_ar_shards(
            kKsobWorldSize, chunk_numel, out_shards, banz::kG2DetShardAlignElems);
        const uint64_t max_shard_bytes = static_cast<uint64_t>(max_shard_elems) * elem_bytes;
        if (max_shard_elems == 0u || max_shard_bytes > rx_slot_bytes_ ||
            max_shard_bytes > 0xFFFFFFFFULL) {
            return false;
        }
        uint64_t min_shard_bytes = std::numeric_limits<uint64_t>::max();
        for (uint32_t r = 0u; r < kKsobWorldSize; ++r) {
            const uint64_t sb = out_shards[r].byte_count(elem_bytes);
            if (sb == 0ULL || sb > rx_slot_bytes_ || sb > 0xFFFFFFFFULL) return false;
            if (sb < min_shard_bytes) min_shard_bytes = sb;
        }
        out_active_links = banz::inchain_roce::select_adaptive_links_per_peer(
            static_cast<uint32_t>(min_shard_bytes), provisioned_links_, single_link_bytes_);
        return out_active_links >= 1u && out_active_links <= provisioned_links_;
    }

    bool precompile_entry_impl(bool is_fp32,
                               uint64_t src_va,
                               uint64_t dst_va,
                               size_t numel,
                               bool is_split,
                               bool defer_reduce,
                               std::string* err) {
        if (!ready()) {
            if (err != nullptr) *err = "Dsv41KsobAllReduce is not ready";
            return false;
        }
        bool   use_rs_ag       = false;
        bool   use_bf16_wire   = false;
        size_t max_chunk_elems = 0u;
        if (!resolve_plan_for_payload(is_fp32, numel, use_rs_ag, max_chunk_elems, &use_bf16_wire)) {
            if (err != nullptr) *err = "precompile_entry: payload bytes out of range";
            return false;
        }
        const uint32_t caller_elem_bytes = is_fp32 ? sizeof(float) : sizeof(uint16_t);
        const uint32_t wire_elem_bytes   = (is_fp32 && !use_bf16_wire) ? sizeof(float) : sizeof(uint16_t);
        const uint64_t caller_bytes64    = static_cast<uint64_t>(numel) * caller_elem_bytes;
        const uint64_t wire_bytes64      = static_cast<uint64_t>(numel) * wire_elem_bytes;
        const bool eff_defer =
            defer_reduce && fused_reduce_enabled_ && !use_rs_ag &&
            numel <= max_chunk_elems && wire_bytes64 <= rx_slot_bytes_ &&
            wire_bytes64 <= fused_reduce_max_bytes_ &&
            (!use_bf16_wire || wire_bytes64 <= bf16_tx_slot_bytes_);
        bool effective_tx_sync = false;
        if (!eff_defer) {
            if (!banz::inchain_roce::resolve_ksob_effective_tx_sync(
                    tx_sync_, has_rwq_, src_va, dst_va, caller_bytes64, effective_tx_sync, err)) {
                return false;
            }
        }
        const bool pre_sig_base =
            async_submit_ && no_host_wait_ && step_no_host_wait_ &&
            caller_bytes64 <= no_host_wait_max_bytes_ && sync_hw_.pre_sig_ready &&
            card_ != nullptr && card_->compute_force_order() && !ksob_detail::step_family_timing_on();
        const bool need_cold = (eff_defer && !use_bf16_wire) ? false : !warm_icache_;

        for (size_t off = 0u, cidx = 0u; off < numel; off += max_chunk_elems, ++cidx) {
            const size_t   chunk_elems = std::min(max_chunk_elems, numel - off);
            const uint64_t byte_off    = static_cast<uint64_t>(off) * caller_elem_bytes;
            const uint64_t c_src       = src_va + byte_off;
            const uint64_t c_dst       = dst_va + byte_off;
            const bool     c_split     = is_split && (cidx == 0u);
            const bool     c_pre_sig   = use_bf16_wire || (pre_sig_base && (cidx == 0u));
            std::array<banz::DeterministicArShard, ::ge::kMaxWorldSize> shards{};
            uint32_t active_links = 0u;
            const bool chunk_rs_ag =
                use_rs_ag && compute_rs_ag_shards_and_links(chunk_elems, wire_elem_bytes, shards, active_links);
            const uint64_t c_wire_bytes = static_cast<uint64_t>(chunk_elems) * wire_elem_bytes;
            if (!chunk_rs_ag) {
                active_links = banz::inchain_roce::select_adaptive_links_per_peer(
                    static_cast<uint32_t>(c_wire_bytes), provisioned_links_, single_link_bytes_);
            }
            const bool chunk_small_ring =
                ksob_detail::select_ksob_small_ring128(wire_bytes64, chunk_rs_ag, small_ring128_active_);
            const size_t eff_tx_slot = chunk_small_ring ? kKsobSmallSlotBytes : tx_slot_bytes_;
            const bool chunk_tx_stage =
                !use_bf16_wire && !eff_defer && !chunk_rs_ag && effective_tx_sync &&
                tx_stage_enabled_ && tx_stage_ready_ &&
                eff_tx_slot > 0u && c_wire_bytes <= eff_tx_slot;
            const uint32_t nbanks = chunk_small_ring ? kKsobSmallNumBanks : kKsobNumBanks;
            for (uint32_t bank = 0u; bank < nbanks; ++bank) {
                if (get_or_compile_ccb(is_fp32, use_bf16_wire, chunk_small_ring, bank, active_links,
                                       effective_tx_sync, c_pre_sig, c_split, chunk_rs_ag, chunk_tx_stage,
                                       need_cold, eff_defer, c_src, c_dst, chunk_elems, err) == nullptr) {
                    return false;
                }
            }
        }
        return true;
    }

    static uint8_t make_ccb_flags(bool effective_tx_sync,
                                  bool pre_sig_fence,
                                  bool is_split,
                                  bool is_rs_ag,
                                  bool is_tx_staged,
                                  bool cold_icache,
                                  bool is_deferred_reduce,
                                  bool is_bf16_wire) noexcept {
        return static_cast<uint8_t>((effective_tx_sync ? ksob_detail::kCcbFlagTxSync : 0u) |
                                    (pre_sig_fence ? ksob_detail::kCcbFlagPreSigFence : 0u) |
                                    (is_split ? ksob_detail::kCcbFlagSplit : 0u) |
                                    (is_rs_ag ? ksob_detail::kCcbFlagRsAg : 0u) |
                                    (is_tx_staged ? ksob_detail::kCcbFlagTxStage : 0u) |
                                    (cold_icache ? ksob_detail::kCcbFlagColdIcache : 0u) |
                                    (is_deferred_reduce ? ksob_detail::kCcbFlagDeferReduce : 0u) |
                                    (is_bf16_wire ? ksob_detail::kCcbFlagBf16Wire : 0u));
    }

    ksob_detail::KsobCachedCcb* get_or_compile_ccb(bool is_fp32,
                                                   bool is_bf16_wire,
                                                   bool is_small_ring,
                                                   uint32_t bank,
                                                   uint32_t active_links,
                                                   bool effective_tx_sync,
                                                   bool pre_sig_fence,
                                                   bool is_split,
                                                   bool is_rs_ag,
                                                   bool is_tx_staged,
                                                   bool cold_icache,
                                                   bool is_deferred_reduce,
                                                   uint64_t src_va,
                                                   uint64_t dst_va,
                                                   size_t numel,
                                                   std::string* err,
                                                   double timeout_ms = 2000.0) {
        if (is_small_ring) {
            if (!small_ring128_active_ || bank >= kKsobSmallNumBanks || is_rs_ag) {
                if (err != nullptr) *err = "get_or_compile_ccb: invalid small-ring bank or RS+AG combination";
                return nullptr;
            }
        } else if (bank >= kKsobNumBanks) {
            if (err != nullptr) *err = "get_or_compile_ccb: large-ring bank index out of range";
            return nullptr;
        }
        const uint64_t epoch = card_->kernel_epoch();
        if (epoch != cached_epoch_) {
            if (split_inflight_active_) {
                if (err != nullptr) *err = "get_or_compile_ccb: kernel_epoch changed during active split kSob allreduce";
                return nullptr;
            }
            flush_ccb_cache_locked();
            cached_epoch_ = epoch;
        }

        const uint8_t flags = make_ccb_flags(
            effective_tx_sync, pre_sig_fence, is_split, is_rs_ag, is_tx_staged, cold_icache,
            is_deferred_reduce, is_bf16_wire);
        const ksob_detail::KsobCcbKey key{
            static_cast<uint8_t>(is_fp32 ? 1u : 0u),
            static_cast<uint8_t>(bank),
            static_cast<uint8_t>(active_links),
            flags,
            static_cast<uint8_t>(is_small_ring ? 1u : 0u),
            src_va,
            dst_va,
            numel,
            epoch
        };
        auto& active_cache    = is_small_ring ? small_ccb_cache_ : ccb_cache_;
        const size_t max_cap  = is_small_ring ? kKsobSmallMaxCachedCcbs : kKsobMaxCachedCcbs;
        auto& hot = is_small_ring
                        ? small_hot_ccb_[is_fp32 ? 1u : 0u][is_split ? 1u : 0u][bank]
                        : hot_ccb_[is_fp32 ? 1u : 0u][is_split ? 1u : 0u][bank];
        if (hot.entry != nullptr && hot.key == key) {
            hot.entry->last_use = ++cache_tick_;
            return hot.entry;
        }
        if (auto it = active_cache.find(key); it != active_cache.end()) {
            it->second.last_use = ++cache_tick_;
            hot.key             = key;
            hot.entry           = &it->second;
            return &it->second;
        }

        if (active_cache.size() >= max_cap) {
            if (split_inflight_active_) {
                if (err != nullptr) *err = "get_or_compile_ccb: cannot evict CCB cache during active split kick";
                return nullptr;
            }
            // Drain any in-flight CCB before evicting LRU entry so no active CCB loses its ECB.
            if (has_inflight() && !wait_inflight(timeout_ms, err)) return nullptr;
            auto victim = active_cache.begin();
            for (auto vit = active_cache.begin(); vit != active_cache.end(); ++vit) {
                if (vit->second.last_use < victim->second.last_use) victim = vit;
            }
            if (victim->second.pl_reduce.valid()) {
                card_->free_prepared_launch(victim->second.pl_reduce);
            }
            if (victim->second.pl_cast_in.valid()) {
                card_->free_prepared_launch(victim->second.pl_cast_in);
            }
            if (victim->second.pl_cast_out.valid()) {
                card_->free_prepared_launch(victim->second.pl_cast_out);
            }
            if (victim->second.tx_stage_scal_buf != nullptr) {
                free_scal_buf_locked(victim->second.tx_stage_scal_buf);
            }
            active_cache.erase(victim);
            invalidate_hot_ccb_cache();
        }

        const bool     class_pre_sig_ready   = is_small_ring ? sync_hw_.small_pre_sig_ready : sync_hw_.pre_sig_ready;
        const uint16_t class_pre_sob_id      = is_small_ring ? sync_hw_.small_pre_sob_id : sync_hw_.pre_sob_id;
        const uint64_t class_pre_sob_lbw64   = is_small_ring ? sync_hw_.small_pre_sob_lbw64 : sync_hw_.pre_sob_lbw64;
        const uint32_t class_pre_sob_lbu32   = is_small_ring ? sync_hw_.small_pre_sob_lbu32 : sync_hw_.pre_sob_lbu32;
        const uint64_t class_pre_exec_va     = is_small_ring ? sync_hw_.small_pre_sig_exec_dev_va : sync_hw_.pre_sig_exec_dev_va;
        const uint32_t class_pre_dyn_core    = is_small_ring ? sync_hw_.small_pre_sig_dyn_core_addr : sync_hw_.pre_sig_dyn_core_addr;
        const uint16_t class_bank_sob_id     = is_small_ring ? sync_hw_.small_sob_id[bank] : sync_hw_.sob_id[bank];
        const uint32_t class_bank_sob_lbu32  = is_small_ring ? sync_hw_.small_sob_lbu32[bank] : sync_hw_.sob_lbu32[bank];
        const size_t   class_rx_slot_bytes   = is_small_ring ? kKsobSmallSlotBytes : rx_slot_bytes_;
        const size_t   class_tx_slot_bytes   = is_small_ring ? kKsobSmallSlotBytes : tx_slot_bytes_;
        const size_t   class_bf16_tx_bytes   = is_small_ring ? kKsobSmallSlotBytes : bf16_tx_slot_bytes_;
        const uint64_t class_tx_va           = is_small_ring ? local_small_tx_va_[bank] : local_tx_va_[bank];
        const uint64_t class_bf16_tx_va      = is_small_ring ? local_small_tx_va_[bank] : local_bf16_tx_va_[bank];
        const auto     class_rx_va_for_rank  = [&](uint32_t r) noexcept -> uint64_t {
            return is_small_ring ? local_small_rx_va_[bank][r] : local_rx_va_[bank][r];
        };

        if (is_bf16_wire && (!is_fp32 || !bf16_wire_ready_ || is_tx_staged || !class_pre_sig_ready)) {
            if (err != nullptr) *err = "get_or_compile_ccb: invalid BF16-wire configuration";
            return nullptr;
        }
        const uint32_t wire_elem_bytes = (is_fp32 && !is_bf16_wire) ? sizeof(float) : sizeof(uint16_t);
        const uint64_t wire_bytes64    = static_cast<uint64_t>(numel) * wire_elem_bytes;
        if (wire_bytes64 == 0ULL || wire_bytes64 > 0xFFFFFFFFULL) {
            if (err != nullptr) *err = "get_or_compile_ccb: payload bytes out of range";
            return nullptr;
        }
        if (is_deferred_reduce && (is_rs_ag || is_tx_staged)) {
            if (err != nullptr) *err = "get_or_compile_ccb: defer_reduce cannot combine with RS+AG or EDMA tx_stage";
            return nullptr;
        }
        if (is_tx_staged && (is_rs_ag || !tx_stage_ready_ || class_tx_va == 0ULL ||
                             wire_bytes64 > class_tx_slot_bytes || !class_pre_sig_ready)) {
            if (err != nullptr) *err = "get_or_compile_ccb: EDMA tx_stage requested but hardware not ready or payload exceeds tx_slot_bytes";
            return nullptr;
        }
        if (is_bf16_wire) {
            if (is_rs_ag && (bf16_rs_src_va_ == 0ULL || bf16_rs_ag_va_ == 0ULL)) {
                if (err != nullptr) *err = "get_or_compile_ccb: RS+AG BF16-wire staging buffers unavailable";
                return nullptr;
            }
            if (!is_rs_ag && (class_bf16_tx_va == 0ULL || wire_bytes64 > class_bf16_tx_bytes)) {
                if (err != nullptr) *err = "get_or_compile_ccb: DirectFullMesh BF16-wire payload exceeds tx_slot_bytes";
                return nullptr;
            }
        }

        std::array<banz::DeterministicArShard, ::ge::kMaxWorldSize> shards{};
        std::array<uint32_t, banz::kG2LinksPerPeer> stripe_off{};
        std::array<uint32_t, banz::kG2LinksPerPeer> stripe_len{};
        std::array<std::array<uint32_t, banz::kG2LinksPerPeer>, kKsobWorldSize> rs_stripe_off{};
        std::array<std::array<uint32_t, banz::kG2LinksPerPeer>, kKsobWorldSize> rs_stripe_len{};

        if (is_rs_ag) {
            if (!rs_ag_ready_ || !sync_hw_.sob_ag_ready || !sync_hw_.pre_sig_ready) {
                if (err != nullptr) *err = "get_or_compile_ccb: RS+AG hardware resources not ready";
                return nullptr;
            }
            uint32_t expected_links = 0u;
            if (!compute_rs_ag_shards_and_links(numel, wire_elem_bytes, shards, expected_links) ||
                expected_links != active_links) {
                if (err != nullptr) *err = "get_or_compile_ccb: RS+AG shard or link validation failed";
                return nullptr;
            }
            for (uint32_t r = 0u; r < kKsobWorldSize; ++r) {
                const uint32_t sbytes = static_cast<uint32_t>(shards[r].byte_count(wire_elem_bytes));
                if (!ksob_detail::compute_stripes(
                        sbytes, wire_elem_bytes, active_links, rs_stripe_off[r], rs_stripe_len[r])) {
                    if (err != nullptr) *err = "get_or_compile_ccb: failed to stripe RS+AG shard across links";
                    return nullptr;
                }
            }
        } else {
            if (wire_bytes64 > class_rx_slot_bytes) {
                if (err != nullptr) *err = "get_or_compile_ccb: DirectFullMesh payload exceeds rx_slot_bytes";
                return nullptr;
            }
            if (!ksob_detail::compute_stripes(
                    static_cast<uint32_t>(wire_bytes64), wire_elem_bytes, active_links, stripe_off, stripe_len)) {
                if (err != nullptr) *err = "get_or_compile_ccb: failed to stripe payload across links";
                return nullptr;
            }
        }

        // 0. If EDMA tx_stage is enabled for this shape, compile & stage the static 5-EDMA copy ECB
        //    (`src_va -> class_tx_va`, hardware `wr_comp` -> `class_pre_sob`).
        void*    tx_stage_buf      = nullptr;
        uint64_t tx_stage_exec_va  = 0ULL;
        uint32_t tx_stage_dyn_core = 0u;
        uint16_t tx_stage_static_c = 1u;
        bool     tx_stage_s_stat   = true;
        uint16_t tx_stage_eng_off  = 0u;
        uint32_t tx_stage_sigs     = 0u;
        if (is_tx_staged) {
            const uint32_t total_edmas = card_->edma_completions();
            const uint32_t active_edmas =
                std::min<uint32_t>(total_edmas, banz::sram_prefetch::kMaxEdmaEngines);
            if (total_edmas == 0u || total_edmas > 8u || active_edmas == 0u) {
                if (err != nullptr) *err = "get_or_compile_ccb: invalid compute EDMA engine count";
                return nullptr;
            }
            banz::sram_prefetch::PrefetchPayloadItem item{};
            item.hbm_src_va = src_va;
            item.sram_va    = class_tx_va;
            item.bytes      = wire_bytes64;
            banz::sram_prefetch::EdmaStaticEcbResult edma_res{};
            if (!banz::sram_prefetch::build_static_qman_5edma_ecb_image(
                    {item}, active_edmas, total_edmas, class_pre_sob_lbw64,
                    banz::sram_prefetch::EdmaQmanSyncMode::MonotonicSobMon, nullptr, edma_res, err) ||
                edma_res.total_slices == 0u ||
                edma_res.total_slices > banz::inchain_roce::kG2SafeMaxSobValue) {
                if (err != nullptr && err->empty()) *err = "get_or_compile_ccb: failed to build EDMA tx_stage ECB";
                return nullptr;
            }
            if (!stage_ecb_image_to_scal_buf(*card_, edma_res.image, tx_stage_buf,
                                             tx_stage_exec_va, tx_stage_dyn_core)) {
                if (err != nullptr) *err = "get_or_compile_ccb: failed to stage EDMA tx_stage ECB in SCAL pool";
                return nullptr;
            }
            tx_stage_static_c = edma_res.static_chunks;
            tx_stage_s_stat   = edma_res.single_static;
            tx_stage_eng_off  = edma_res.eng_offset_chunks;
            tx_stage_sigs     = edma_res.total_slices;
        }

        // 0b. If BF16-wire is active, prepare in-chain pre-RDMA FP32->BF16 cast (`pl_cast_in`) and,
        //     for RS+AG, post-AG BF16->FP32 cast (`pl_cast_out`) using resident `bf16_kernel_`.
        const uint64_t wire_src_va =
            is_bf16_wire ? (is_rs_ag ? bf16_rs_src_va_ : class_bf16_tx_va)
                         : (is_tx_staged ? class_tx_va : src_va);
        const uint64_t wire_ag_dst_va = (is_bf16_wire && is_rs_ag) ? bf16_rs_ag_va_ : dst_va;

        ::ge::PreparedLaunch pl_cast_in{};
        ::ge::PreparedLaunch pl_cast_out{};
        auto cleanup_prep = [&]() noexcept {
            if (pl_cast_in.valid()) card_->free_prepared_launch(pl_cast_in);
            if (pl_cast_out.valid()) card_->free_prepared_launch(pl_cast_out);
            if (tx_stage_buf != nullptr) free_scal_buf_locked(tx_stage_buf);
        };
        if (is_bf16_wire) {
            ::ge::TpcLaunchParams cast_in_p{};
            if (!ksob_detail::build_bf16_cast_tpc_params(
                    bf16_kernel_.dev_va(), bf16_kernel_.code_hash, bf16_kernel_.small_vlm,
                    src_va, wire_src_va, numel, /*f32_to_bf16=*/true, cast_in_p, err) ||
                !card_->prepare_tpc_launch(cast_in_p, pl_cast_in, err, /*invalidate_icache=*/cold_icache)) {
                cleanup_prep();
                return nullptr;
            }
            if (is_rs_ag) {
                ::ge::TpcLaunchParams cast_out_p{};
                if (!ksob_detail::build_bf16_cast_tpc_params(
                        bf16_kernel_.dev_va(), bf16_kernel_.code_hash, bf16_kernel_.small_vlm,
                        bf16_rs_ag_va_, dst_va, numel, /*f32_to_bf16=*/false, cast_out_p, err) ||
                    !card_->prepare_tpc_launch(cast_out_p, pl_cast_out, err,
                                               /*invalidate_icache=*/!warm_icache_)) {
                    cleanup_prep();
                    return nullptr;
                }
            }
        }

        // 1. Build deterministic canonical rank-order [0, 1, 2, 3] reduction launch params
        //    (skipped completely when `is_deferred_reduce` is active since the immediately
        //    following consumer TPC reduces `wire_src_va + local_rx_va_[bank]` directly in registers).
        ::ge::PreparedLaunch pl_red{};
        if (!is_deferred_reduce) {
            banz::DeterministicReduceDesc desc{};
            desc.world_size        = kKsobWorldSize;
            desc.local_rank        = rank_;
            desc.elem_bytes        = wire_elem_bytes;
            desc.fuse_residual_add = false;
            if (is_rs_ag) {
                const uint64_t my_off = shards[rank_].byte_offset(wire_elem_bytes);
                desc.numel            = shards[rank_].elem_count;
                desc.dst_hbm_va       = wire_ag_dst_va + my_off;
                desc.algorithm        = banz::DeterministicArAlgorithm::FullMeshScatterGather;
                for (uint32_t r = 0u; r < kKsobWorldSize; ++r) {
                    desc.slot_hbm_vas[r] = (r == rank_) ? (wire_src_va + my_off) : local_rx_va_[bank][r];
                }
            } else {
                desc.numel            = numel;
                desc.dst_hbm_va       = dst_va;
                desc.algorithm        = banz::DeterministicArAlgorithm::DirectFullMesh;
                for (uint32_t r = 0u; r < kKsobWorldSize; ++r) {
                    desc.slot_hbm_vas[r] = (r == rank_) ? wire_src_va : class_rx_va_for_rank(r);
                }
            }

            ::ge::TpcLaunchParams tp_params{};
            if (is_fp32 && !is_bf16_wire) {
                if (!build_fp32_sum4_tpc_params(fp32_kernel_.dev_va(),
                                                fp32_kernel_.code_hash,
                                                fp32_kernel_.small_vlm,
                                                desc,
                                                tp_params,
                                                err)) {
                    cleanup_prep();
                    return nullptr;
                }
            } else if (is_bf16_wire && !is_rs_ag) {
                // DirectFullMesh BF16-wire: reduce 4x BF16 directly into FP32 `dst_va` (`flags |= 2`).
                if (!ksob_detail::build_bf16_reduce_to_fp32_tpc_params(
                        bf16_kernel_.dev_va(),
                        bf16_kernel_.code_hash,
                        bf16_kernel_.small_vlm,
                        desc,
                        tp_params,
                        err)) {
                    cleanup_prep();
                    return nullptr;
                }
            } else {
                if (!banz::build_roce_reduce_tpc_params(banz::RoceReduceKernelKind::BanzRoceReduceBf16,
                                                        bf16_kernel_.dev_va(),
                                                        bf16_kernel_.code_hash,
                                                        desc,
                                                        tp_params,
                                                        /*ones_fp32_hbm_va=*/0ULL,
                                                        banz::kG2DefaultTpcCores,
                                                        err)) {
                    cleanup_prep();
                    return nullptr;
                }
                tp_params.small_vlm = bf16_kernel_.small_vlm;
            }

            const bool red_cold_icache = is_bf16_wire ? !warm_icache_ : cold_icache;
            if (!card_->prepare_tpc_launch(tp_params, pl_red, err, /*invalidate_icache=*/red_cold_icache)) {
                cleanup_prep();
                return nullptr;
            }
        }

        // 2. Gather active endpoint metadata & compile fused/split/wait-only (+ cast/AG) CCBs.
        ksob_detail::KsobCachedCcb entry{};
        entry.pl_reduce            = std::move(pl_red);
        entry.pl_cast_in           = std::move(pl_cast_in);
        entry.pl_cast_out          = std::move(pl_cast_out);
        entry.tx_stage_scal_buf    = tx_stage_buf;
        entry.tx_stage_exec_dev_va = tx_stage_exec_va;
        entry.tx_stage_dyn_core    = tx_stage_dyn_core;
        entry.tx_stage_edma_sigs   = tx_stage_sigs;
        entry.is_split             = is_split;
        entry.is_rs_ag             = is_rs_ag;
        entry.is_tx_staged         = is_tx_staged;
        entry.is_deferred_reduce   = is_deferred_reduce;
        entry.is_bf16_wire         = is_bf16_wire;
        entry.effective_tx_sync    = effective_tx_sync;
        entry.pre_sig_fence        = pre_sig_fence;
        entry.last_use             = ++cache_tick_;
        tx_stage_buf               = nullptr; // Ownership transferred to `entry`.

        auto cleanup_entry = [&]() noexcept {
            if (entry.pl_reduce.valid()) {
                card_->free_prepared_launch(entry.pl_reduce);
            }
            if (entry.pl_cast_in.valid()) {
                card_->free_prepared_launch(entry.pl_cast_in);
            }
            if (entry.pl_cast_out.valid()) {
                card_->free_prepared_launch(entry.pl_cast_out);
            }
            if (entry.tx_stage_scal_buf != nullptr) {
                free_scal_buf_locked(entry.tx_stage_scal_buf);
            }
        };

        const uint32_t expected_active = (kKsobWorldSize - 1u) * active_links;
        std::array<banz::inchain_roce::KsobDoorbellTarget, kKsobMaxActiveEndpoints> db_targets{};
        uint32_t n_active = 0u;
        const uint64_t my_shard_off = is_rs_ag ? shards[rank_].byte_offset(wire_elem_bytes) : 0ULL;
        for (size_t ei = 0u; ei < endpoints_.size(); ++ei) {
            const auto& ep = endpoints_[ei];
            if (ep.link_idx >= active_links) continue;
            if (n_active >= kKsobMaxActiveEndpoints) {
                cleanup_entry();
                if (err != nullptr) *err = "kSob active endpoint count exceeds TP4 max (9)";
                return nullptr;
            }
            banz::inchain_roce::DoorbellDwords dw{};
            if (!banz::inchain_roce::encode_doorbell_dwords(
                    0u, ep.qp_num, ep.hw_nic, ep.wq_depth, dw, err)) {
                cleanup_entry();
                return nullptr;
            }
            db_targets[n_active].db_fifo_lbu_addr = ep.db_fifo_lbu_addr;
            db_targets[n_active].dw1              = dw.dw1;

            entry.ep_indices[n_active] = static_cast<uint32_t>(ei);
            if (is_rs_ag) {
                const uint32_t peer       = ep.peer_rank;
                const uint64_t p_off      = shards[peer].byte_offset(wire_elem_bytes);
                const uint32_t rs_off     = rs_stripe_off[peer][ep.link_idx];
                const uint32_t rs_len     = rs_stripe_len[peer][ep.link_idx];
                entry.ep_src_va[n_active]         = wire_src_va + p_off + static_cast<uint64_t>(rs_off);
                entry.ep_peer_rx_va[n_active]     = ep.peer_rx_va[bank] + static_cast<uint64_t>(rs_off);
                entry.ep_peer_sob_lbw27[n_active] = ep.peer_sob_lbw27[bank];
                entry.ep_stripe_len[n_active]     = rs_len;

                const uint32_t ag_off = rs_stripe_off[rank_][ep.link_idx];
                const uint32_t ag_len = rs_stripe_len[rank_][ep.link_idx];
                entry.ep_ag_src_va[n_active]         = wire_ag_dst_va + my_shard_off + static_cast<uint64_t>(ag_off);
                entry.ep_ag_dst_off[n_active]        = my_shard_off + static_cast<uint64_t>(ag_off);
                entry.ep_ag_peer_sob_lbw27[n_active] = ep.peer_sob_ag_lbw27[bank];
                entry.ep_ag_stripe_len[n_active]     = ag_len;
            } else {
                const uint32_t off = stripe_off[ep.link_idx];
                const uint32_t len = stripe_len[ep.link_idx];
                const uint64_t peer_rx = is_small_ring ? ep.small_peer_rx_va[bank] : ep.peer_rx_va[bank];
                const uint32_t peer_sob = is_small_ring ? ep.small_peer_sob_lbw27[bank] : ep.peer_sob_lbw27[bank];
                entry.ep_src_va[n_active]         = wire_src_va + static_cast<uint64_t>(off);
                entry.ep_peer_rx_va[n_active]     = peer_rx + static_cast<uint64_t>(off);
                entry.ep_peer_sob_lbw27[n_active] = peer_sob;
                entry.ep_stripe_len[n_active]     = len;
            }
            ++n_active;
        }
        if (n_active != expected_active) {
            cleanup_entry();
            if (err != nullptr) *err = "kSob active endpoint count mismatch";
            return nullptr;
        }
        entry.num_active_eps = n_active;

        const uint8_t all_grps[4] = {
            ::ge::kScalGroupMme, ::ge::kScalGroupTpc, ::ge::kScalGroupEdma, ::ge::kScalGroupRtr
        };
        const uint8_t mt_grps[2]  = {::ge::kScalGroupMme, ::ge::kScalGroupTpc};
        const uint8_t mte_grps[3] = {::ge::kScalGroupMme, ::ge::kScalGroupTpc, ::ge::kScalGroupEdma};
        const uint32_t fo_inc = card_->compute_force_order() ? card_->compute_force_order_inc() : 0u;
        const uint32_t mt_target_u32  = card_->mme_completions() + card_->tpc_completions() + fo_inc;
        const uint32_t mte_target_u32 = mt_target_u32 + card_->edma_completions();
        const bool use_mt = ksob_detail::use_mt_barrier_on() &&
                            card_->mme_completions() > 0u && card_->tpc_completions() > 0u &&
                            mt_target_u32 > 0u && mt_target_u32 <= 0x3FFFu;
        const bool use_mte = use_mt && card_->edma_completions() > 0u &&
                             mte_target_u32 > 0u && mte_target_u32 <= 0x3FFFu;

        banz::inchain_roce::KsobCcbBuildSpec spec{};
        spec.cmd_align      = card_->compute_cmd_align();
        spec.cg_index       = static_cast<uint8_t>(card_->compute_cg_index());
        spec.bar_target     = use_mt ? static_cast<uint16_t>(mt_target_u32)
                                     : card_->compute_barrier_target_all();
        spec.bar_grps       = use_mt ? mt_grps : all_grps;
        spec.bar_ngrps      = use_mt ? 2u : 4u;
        spec.mon_arm_lbu32  = sync_hw_.mon_arm_lbu32;
        spec.fence_id       = sync_hw_.fence_id;
        spec.bank_sob_id    = class_bank_sob_id;
        spec.bank_sob_lbu32 = class_bank_sob_lbu32;
        // Under RS+AG, EDMA tx_stage, BF16-wire (disjoint TX staging), or Direct-RX defer_reduce,
        // Phase 1 / DirectFullMesh is strictly RX-only (`wait_target = n_active`): no local
        // reduction overwrites the RDMA source buffer.
        spec.wait_target    = static_cast<uint16_t>(
            (!is_rs_ag && !is_tx_staged && !is_bf16_wire && !is_deferred_reduce && effective_tx_sync)
                ? (2u * n_active)
                : n_active);
        spec.doorbells      = db_targets.data();
        spec.num_doorbells  = n_active;
        if (pre_sig_fence) {
            if (!class_pre_sig_ready) {
                cleanup_entry();
                if (err != nullptr) *err = "kSob pre_sig_fence requested but hardware pre_sig ECB not ready";
                return nullptr;
            }
            spec.pre_sig.enabled       = true;
            spec.pre_sig.exec_dev_va   = class_pre_exec_va;
            spec.pre_sig.dyn_core_addr = class_pre_dyn_core;
            spec.pre_sig.pre_sob_id    = class_pre_sob_id;
            spec.pre_sig.pre_sob_lbu32 = class_pre_sob_lbu32;
        }
        if (!is_deferred_reduce) {
            spec.reduce.exec_dev_va       = entry.pl_reduce.exec_dev_va;
            spec.reduce.dyn_core_addr     = entry.pl_reduce.dyn_core_addr;
            spec.reduce.static_chunks     = entry.pl_reduce.static_chunks;
            spec.reduce.single_static     = entry.pl_reduce.single_static;
            spec.reduce.single_dynamic    = entry.pl_reduce.single_dynamic;
            spec.reduce.eng_offset_chunks = entry.pl_reduce.eng_offset_chunks;
        }

        if (is_bf16_wire) {
            if (!ksob_detail::build_single_tpc_ccb(spec.cmd_align, spec.cg_index, spec.bar_target,
                                                   spec.bar_grps, spec.bar_ngrps, entry.pl_cast_in,
                                                   entry.cast_in_ccb_bytes, err)) {
                cleanup_entry();
                return nullptr;
            }
            if (is_rs_ag &&
                !ksob_detail::build_single_tpc_ccb(spec.cmd_align, spec.cg_index, spec.bar_target,
                                                   spec.bar_grps, spec.bar_ngrps, entry.pl_cast_out,
                                                   entry.cast_out_ccb_bytes, err)) {
                cleanup_entry();
                return nullptr;
            }
        }

        banz::inchain_roce::KsobCcbBuildResult primary_res{};
        bool primary_ok = false;
        if (is_deferred_reduce) {
            // Direct-RX Fused AllReduce: zero 5-EDMA TX_STAGE, zero pl_reduce TPC launch.
            // Fused mode uses `build_ksob_ag_ccb` (`KsobCcbMode::kAgWaitOnly`: ALLOC_BARRIER_V2 ->
            // [pre_sig] -> doorbells -> MON_ARM + FENCE_WAIT + SOB=0 -> DISPATCH_BARRIER);
            // split mode uses `build_ksob_split_kick_ccb` + `build_ksob_split_wait_only_ccb`.
            primary_ok = is_split
                             ? banz::inchain_roce::build_ksob_split_kick_ccb(spec, primary_res, err)
                             : banz::inchain_roce::build_ksob_ag_ccb(spec, primary_res, err);
        } else if (is_tx_staged) {
            banz::inchain_roce::KsobCcbBuildSpec tx_ccb_spec = spec;
            tx_ccb_spec.bar_target = use_mte ? static_cast<uint16_t>(mte_target_u32)
                                             : card_->compute_barrier_target_all();
            tx_ccb_spec.bar_grps   = use_mte ? mte_grps : all_grps;
            tx_ccb_spec.bar_ngrps  = use_mte ? 3u : 4u;
            ksob_detail::KsobTxStageEcbSpec tx_spec{};
            tx_spec.exec_dev_va       = entry.tx_stage_exec_dev_va;
            tx_spec.dyn_core_addr     = entry.tx_stage_dyn_core;
            tx_spec.static_chunks     = tx_stage_static_c;
            tx_spec.single_static     = tx_stage_s_stat;
            tx_spec.single_dynamic    = true;
            tx_spec.eng_offset_chunks = tx_stage_eng_off;
            tx_spec.pre_sob_id        = class_pre_sob_id;
            tx_spec.pre_sob_lbu32     = class_pre_sob_lbu32;
            tx_spec.edma_wait_target  = static_cast<uint16_t>(entry.tx_stage_edma_sigs);
            primary_ok = ksob_detail::build_ksob_tx_stage_ccb(
                tx_ccb_spec, tx_spec, is_split, primary_res, err);
        } else {
            primary_ok = is_split
                             ? banz::inchain_roce::build_ksob_split_kick_ccb(spec, primary_res, err)
                             : banz::inchain_roce::build_ksob_fused_ccb(spec, primary_res, err);
        }
        if (!primary_ok) {
            cleanup_entry();
            return nullptr;
        }
        entry.ccb_bytes = std::move(primary_res.ccb_bytes);
        for (uint32_t i = 0u; i < n_active; ++i) {
            entry.dw0_byte_offsets[i] = primary_res.dw0_byte_offsets[i];
        }

        if (is_split) {
            banz::inchain_roce::KsobCcbBuildResult finish_res{};
            const bool finish_ok = is_deferred_reduce
                                       ? ksob_detail::build_ksob_split_wait_only_ccb(spec, finish_res, err)
                                       : banz::inchain_roce::build_ksob_split_finish_ccb(spec, finish_res, err);
            if (!finish_ok) {
                cleanup_entry();
                return nullptr;
            }
            entry.finish_ccb_bytes = std::move(finish_res.ccb_bytes);
        }

        if (is_rs_ag) {
            // CCB 2 (AllGather): mandatory hardware pre_sig fence behind CCB 1's pl_reduce ->
            // AG doorbells -> MON_ARM(sob_ag[bank], ag_wait_target) -> FENCE_WAIT -> sob_ag=0.
            banz::inchain_roce::KsobCcbBuildSpec ag_spec = spec;
            ag_spec.bank_sob_id           = sync_hw_.sob_ag_id[bank];
            ag_spec.bank_sob_lbu32        = sync_hw_.sob_ag_lbu32[bank];
            ag_spec.wait_target           = static_cast<uint16_t>(effective_tx_sync ? (2u * n_active) : n_active);
            ag_spec.pre_sig.enabled       = true;
            ag_spec.pre_sig.exec_dev_va   = sync_hw_.pre_sig_exec_dev_va;
            ag_spec.pre_sig.dyn_core_addr = sync_hw_.pre_sig_dyn_core_addr;
            ag_spec.pre_sig.pre_sob_id    = sync_hw_.pre_sob_id;
            ag_spec.pre_sig.pre_sob_lbu32 = sync_hw_.pre_sob_lbu32;

            banz::inchain_roce::KsobCcbBuildResult ag_res{};
            if (!banz::inchain_roce::build_ksob_ag_ccb(ag_spec, ag_res, err)) {
                cleanup_entry();
                return nullptr;
            }
            entry.ag_ccb_bytes = std::move(ag_res.ccb_bytes);
            for (uint32_t i = 0u; i < n_active; ++i) {
                entry.ag_dw0_byte_offsets[i] = ag_res.dw0_byte_offsets[i];
            }
        }

        auto inserted = active_cache.emplace(key, std::move(entry));
        ++ring_telemetry_.ccb_cache_misses;
        ++step_ring_telemetry_.ccb_cache_misses;
        hot.key       = key;
        hot.entry     = &inserted.first->second;
        return &inserted.first->second;
    }

    bool wait_db_fifo_credits(const ksob_detail::KsobCachedCcb& entry,
                              double timeout_ms,
                              std::array<uint32_t, kKsobMaxActiveEndpoints>& out_live_pi,
                              std::string* err,
                              uint32_t needed_entries = 1u,
                              bool* out_waited = nullptr) const {
        if (out_waited != nullptr) *out_waited = false;
        const double clamped_ms = (std::isfinite(timeout_ms) && timeout_ms > 0.0)
                                      ? std::min(timeout_ms, 1.0e9)
                                      : 2000.0;
        bool has_deadline = false;
        std::chrono::steady_clock::time_point deadline{};

        for (uint32_t i = 0u; i < entry.num_active_eps; ++i) {
            const auto& ep = endpoints_[entry.ep_indices[i]];
            const auto* ps = ep.port_state;
            if (ps == nullptr || !ps->ready) {
                if (err != nullptr) *err = "kSob port state unavailable for hw_nic " + std::to_string(ep.hw_nic);
                return false;
            }
            const uint32_t live_pi = ps->fifo_pi;
            out_live_pi[i]         = live_pi;
            const auto* ci_ptr     = ep.fifo_ci_ptr;
            if (ci_ptr == nullptr) continue;

            if (banz::inchain_roce::has_db_fifo_credit_fast(
                    ep.fifo_max_entries, live_pi, *ci_ptr, needed_entries)) {
                continue;
            }
            if (out_waited != nullptr) *out_waited = true;
            uint32_t spins = 0u;
            for (;;) {
                const uint32_t live_ci = *ci_ptr;
                if (banz::inchain_roce::has_db_fifo_credit_fast(
                        ep.fifo_max_entries, live_pi, live_ci, needed_entries)) {
                    break;
                }
                if (mesh_ != nullptr && mesh_->aborted.load(std::memory_order_acquire)) {
                    if (err != nullptr) *err = mesh_->abort_summary();
                    return false;
                }
                if (!has_deadline) {
                    deadline = std::chrono::steady_clock::now() +
                               std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                                   std::chrono::duration<double, std::milli>(clamped_ms));
                    has_deadline = true;
                } else if ((++spins & 0x3Fu) == 0u &&
                           std::chrono::steady_clock::now() >= deadline) {
                    if (err != nullptr) {
                        *err = "kSob timed out waiting for NIC DB FIFO credit on hw_nic " +
                               std::to_string(ep.hw_nic);
                    }
                    return false;
                }
                ksob_detail::cpu_relax();
            }
        }
        return true;
    }

    struct DoorbellSubmitMeta {
        uint64_t                            submitted_target  = 0ULL;
        uint64_t                            call_seq          = 0ULL;
        uint64_t                            post_bank_cycle   = 0ULL;
        uint32_t                            bank              = 0u;
        uint32_t                            active_links      = 0u;
        uint32_t                            bytes             = 0u;
        bool                                effective_tx_sync = true;
        bool                                pre_sig_fence     = false;
        bool                                is_rs_ag           = false;
        bool                                is_tx_staged       = false;
        bool                                is_deferred_reduce = false;
        bool                                is_bf16_wire       = false;
        bool                                is_small_ring      = false;
        bool                                cold_icache        = false;
        bool                                fam_timing        = false;
        std::chrono::steady_clock::time_point t_wc0{};
        std::chrono::steady_clock::time_point t_bw0{};
        std::chrono::steady_clock::time_point t_prep0{};
        std::chrono::steady_clock::time_point t_sub0{};
        std::chrono::steady_clock::time_point t_wait0{};
    };

    // Resolves peer `dst_va` tuples for 2-phase RS+AG using our lock-free sticky cache after the
    // first 4-rank rendezvous per `(dst_va, total_numel, elem_bytes, kernel_epoch)`.
    // Eliminates the per-call 4-rank CPU spin barrier (`bank_wait_us`: ~10.9 ms -> ~0 ms) while
    // publishing a non-blocking hit tag so any unexpected asymmetric VA miss fails closed immediately.
    bool resolve_rs_ag_peer_dst_vas(uint32_t bank0,
                                    uint64_t seq_tag,
                                    uint64_t dst_va,
                                    size_t total_numel,
                                    uint32_t elem_bytes,
                                    double timeout_ms,
                                    std::array<uint64_t, kKsobWorldSize>& out_peer_dst_vas,
                                    bool& out_cache_hit,
                                    std::string* err) {
        out_cache_hit = false;
        const uint64_t epoch = card_->kernel_epoch();
        if (epoch != cached_epoch_) {
            flush_ccb_cache_locked();
            cached_epoch_ = epoch;
        }
        const ksob_detail::RsAgDstKey dkey{dst_va, total_numel, elem_bytes, epoch};
        if (rs_ag_dst_cache_enabled_) {
            for (const auto& hs : hot_rs_ag_dst_) {
                if (hs.valid && hs.key == dkey) {
                    out_peer_dst_vas = hs.peer_dst_vas;
                    mesh_->publish_rs_ag_dst_va_hit(rank_, bank0, seq_tag, dst_va, total_numel, elem_bytes);
                    out_cache_hit = true;
                    return true;
                }
            }
            if (auto it = rs_ag_dst_cache_.find(dkey); it != rs_ag_dst_cache_.end()) {
                out_peer_dst_vas = it->second;
                auto& slot       = hot_rs_ag_dst_[hot_rs_ag_dst_next_ & 3u];
                ++hot_rs_ag_dst_next_;
                slot.valid        = true;
                slot.key          = dkey;
                slot.peer_dst_vas = it->second;
                mesh_->publish_rs_ag_dst_va_hit(rank_, bank0, seq_tag, dst_va, total_numel, elem_bytes);
                out_cache_hit = true;
                return true;
            }
        }

        std::string xerr;
        if (!mesh_->exchange_rs_ag_dst_va(rank_, bank0, seq_tag, dst_va, total_numel,
                                          elem_bytes, world_size_, timeout_ms,
                                          out_peer_dst_vas, &xerr)) {
            poisoned_ = true;
            if (err != nullptr) *err = xerr;
            return false;
        }
        if (rs_ag_dst_cache_enabled_) {
            if (rs_ag_dst_cache_.size() >= 1024u) {
                clear_rs_ag_dst_cache();
            }
            rs_ag_dst_cache_.emplace(dkey, out_peer_dst_vas);
            auto& slot       = hot_rs_ag_dst_[hot_rs_ag_dst_next_ & 3u];
            ++hot_rs_ag_dst_next_;
            slot.valid        = true;
            slot.key          = dkey;
            slot.peer_dst_vas = out_peer_dst_vas;
        }
        return true;
    }

    // Pre-doorbell compute ordering, bank retirement, and cross-rank bank generation barrier.
    bool prepare_bank_for_submit(KsobRingClass ring_class,
                                 uint32_t bank,
                                 uint64_t bank_cycle,
                                 uint64_t src_va,
                                 uint64_t dst_va,
                                 uint64_t bytes64,
                                 bool no_host_wait_active,
                                 bool skip_wait_chain,
                                 double timeout_ms,
                                 bool fam_timing,
                                 DoorbellSubmitMeta& out_meta,
                                 std::string* err) {
        auto fail_collective = [&](const std::string& msg) -> bool {
            if (mesh_ != nullptr) mesh_->signal_abort(rank_, msg);
            poisoned_ = true;
            if (err != nullptr) *err = msg;
            return false;
        };
        const auto fam_now = [&]() noexcept {
            return fam_timing ? std::chrono::steady_clock::now()
                              : std::chrono::steady_clock::time_point{};
        };

        out_meta.t_wc0 = fam_now();
        if (no_host_wait_active || skip_wait_chain) {
            poll_local_cg_and_retire();
        } else {
            const uint64_t chain_tgt = card_->last_async_chain_target();
            std::string    werr;
            if (!card_->wait_chain(&werr, timeout_ms)) {
                return fail_collective("Dsv41KsobAllReduce: pre-doorbell wait_chain failed: " + werr);
            }
            if (chain_tgt != 0ULL) {
                retire_inflight_up_to(chain_tgt);
            }
            poll_local_cg_and_retire();
        }
        out_meta.t_bw0 = fam_now();

        bool self_local_waited  = false;
        bool self_peer_waited   = false;
        bool alias_local_waited = false;
        bool alias_peer_waited  = false;
        if (bank_cycle >= 1ULL) {
            ++ring_telemetry_.bank_reuse_checks;
            ++step_ring_telemetry_.bank_reuse_checks;
        }

        {
            const bool is_small = (ring_class == KsobRingClass::kSmall128);
            uint64_t self_need_tgt = is_small ? small_ring_.inflight_target[bank]
                                              : large_ring_.inflight_target[bank];
            uint64_t alias_need_tgt = 0ULL;
            const uint64_t src_hi   = src_va + bytes64;
            const uint64_t dst_hi   = dst_va + bytes64;
            std::bitset<kKsobMaxBanks> large_unsynced_mask{};
            std::bitset<kKsobMaxBanks> small_unsynced_mask{};
            if (has_inflight_) {
                const bool fo = card_->compute_force_order();
                ksob_detail::scan_ring_hazards(
                    large_ring_, KsobRingClass::kLarge16, ring_class, bank,
                    src_va, src_hi, dst_va, dst_hi, no_host_wait_active, fo,
                    split_inflight_active_, call_seq_, self_need_tgt, alias_need_tgt,
                    large_unsynced_mask);
                if (small_ring128_active_) {
                    ksob_detail::scan_ring_hazards(
                        small_ring_, KsobRingClass::kSmall128, ring_class, bank,
                        src_va, src_hi, dst_va, dst_hi, no_host_wait_active, fo,
                        split_inflight_active_, call_seq_, self_need_tgt, alias_need_tgt,
                        small_unsynced_mask);
                }
            }
            const bool self_deferred = is_small ? small_ring_.deferred_pending[bank]
                                                : large_ring_.deferred_pending[bank];
            if (self_deferred) {
                const uint64_t chain_tgt = card_->last_async_chain_target();
                if (chain_tgt > self_need_tgt) self_need_tgt = chain_tgt;
            }
            const uint64_t need_tgt = std::max(self_need_tgt, alias_need_tgt);
            if (need_tgt != 0ULL) {
                if (self_need_tgt != 0ULL) self_local_waited = true;
                if (alias_need_tgt != 0ULL) alias_local_waited = true;
                std::string werr;
                if (!card_->wait_compute_cg(need_tgt, timeout_ms, &werr)) {
                    return fail_collective("Dsv41KsobAllReduce: pre-doorbell wait_compute_cg failed: " + werr);
                }
                if (is_small) {
                    if (small_ring_.deferred_pending[bank]) small_ring_.deferred_pending[bank] = false;
                } else {
                    if (large_ring_.deferred_pending[bank]) large_ring_.deferred_pending[bank] = false;
                }
                retire_inflight_up_to(need_tgt);
                poll_local_cg_and_retire();
            }
            auto drain_unsynced_mask = [&](auto& ring,
                                           KsobRingClass oc,
                                           std::bitset<kKsobMaxBanks>& mask) -> bool {
                if (!mask.any()) return true;
                for (uint32_t ob = 0u; ob < ring.kNumBanks; ++ob) {
                    if (!mask.test(ob)) continue;
                    mask.reset(ob);
                    // Self-bank generation barrier is executed immediately below; skip duplicate here.
                    if (oc == ring_class && ob == bank) continue;
                    if (ring.bank_cycle[ob] >= 1ULL) {
                        bool waited = false;
                        std::string berr;
                        if (!mesh_->wait_bank_generation_barrier(
                                rank_, ob, ring.bank_cycle[ob], world_size_, timeout_ms, &berr, oc, &waited)) {
                            poisoned_ = true;
                            if (err != nullptr) *err = berr;
                            return false;
                        }
                        if (waited) alias_peer_waited = true;
                    }
                }
                return true;
            };
            if (!drain_unsynced_mask(large_ring_, KsobRingClass::kLarge16, large_unsynced_mask)) {
                return false;
            }
            if (small_ring128_active_ &&
                !drain_unsynced_mask(small_ring_, KsobRingClass::kSmall128, small_unsynced_mask)) {
                return false;
            }
        }
        if (bank_cycle >= 1ULL) {
            bool waited = false;
            std::string berr;
            if (!mesh_->wait_bank_generation_barrier(
                    rank_, bank, bank_cycle, world_size_, timeout_ms, &berr, ring_class, &waited)) {
                poisoned_ = true;
                if (err != nullptr) *err = berr;
                return false;
            }
            if (waited) self_peer_waited = true;
        }
        if (self_local_waited || self_peer_waited) {
            ++ring_telemetry_.ring_wrap_waits;
            ++step_ring_telemetry_.ring_wrap_waits;
        }
        if (alias_local_waited || alias_peer_waited) {
            ++ring_telemetry_.alias_waits;
            ++step_ring_telemetry_.alias_waits;
        }
        out_meta.t_prep0 = fam_now();
        return true;
    }

    bool prepare_and_submit_doorbells(bool is_fp32,
                                      bool is_bf16_wire,
                                      bool is_split,
                                      bool is_rs_ag,
                                      bool defer_reduce,
                                      const std::array<uint64_t, kKsobWorldSize>* peer_dst_vas,
                                      uint64_t src_va,
                                      uint64_t dst_va,
                                      size_t numel,
                                      uint64_t total_payload_bytes,
                                      bool is_first_chunk,
                                      bool bank_already_prepared,
                                      double timeout_ms,
                                      DoorbellSubmitMeta& out_meta,
                                      std::string* err) {
        const auto saved_wc0   = out_meta.t_wc0;
        const auto saved_bw0   = out_meta.t_bw0;
        const auto saved_prep0 = out_meta.t_prep0;
        out_meta = DoorbellSubmitMeta{};
        if (bank_already_prepared) {
            out_meta.t_wc0   = saved_wc0;
            out_meta.t_bw0   = saved_bw0;
            out_meta.t_prep0 = saved_prep0;
        }
        auto fail_collective = [&](const std::string& msg) -> bool {
            if (mesh_ != nullptr) mesh_->signal_abort(rank_, msg);
            poisoned_ = true;
            if (err != nullptr) *err = msg;
            return false;
        };

        if (!ready()) {
            if (poisoned_ && mesh_ != nullptr) {
                return fail_collective("Dsv41KsobAllReduce is poisoned");
            }
            if (err != nullptr) *err = "Dsv41KsobAllReduce not ready";
            return false;
        }
        if (split_inflight_active_) {
            return fail_collective("Dsv41KsobAllReduce: cannot start new allreduce while split kick is inflight");
        }
        if (card_ == nullptr || !card_->is_open() || card_->poisoned() || roce_ == nullptr || mesh_ == nullptr) {
            return fail_collective("Dsv41KsobAllReduce: card or collective unavailable");
        }
        if (mesh_->aborted.load(std::memory_order_acquire)) {
            poisoned_ = true;
            if (err != nullptr) *err = mesh_->abort_summary();
            return false;
        }
        if (!std::isfinite(timeout_ms) || timeout_ms <= 0.0) {
            return fail_collective("Dsv41KsobAllReduce: timeout_ms must be finite and > 0");
        }

        const uint32_t caller_elem_bytes = is_fp32 ? sizeof(float) : sizeof(uint16_t);
        const uint32_t wire_elem_bytes   = (is_fp32 && !is_bf16_wire) ? sizeof(float) : sizeof(uint16_t);
        const uint64_t caller_bytes64    = static_cast<uint64_t>(numel) * caller_elem_bytes;
        const uint64_t wire_bytes64      = static_cast<uint64_t>(numel) * wire_elem_bytes;
        if (numel == 0u || caller_bytes64 == 0ULL || caller_bytes64 > 0xFFFFFFFFULL ||
            wire_bytes64 == 0ULL || wire_bytes64 > 0xFFFFFFFFULL ||
            (!is_rs_ag && wire_bytes64 > rx_slot_bytes_) ||
            src_va == 0ULL || dst_va == 0ULL || (src_va % caller_elem_bytes) != 0ULL ||
            (dst_va % caller_elem_bytes) != 0ULL ||
            caller_bytes64 > std::numeric_limits<uint64_t>::max() - src_va ||
            caller_bytes64 > std::numeric_limits<uint64_t>::max() - dst_va) {
            return fail_collective("Dsv41KsobAllReduce: invalid VA, alignment, or payload size");
        }
        if (is_rs_ag && (peer_dst_vas == nullptr || !rs_ag_ready_)) {
            return fail_collective("Dsv41KsobAllReduce: RS+AG requested without peer_dst_vas or hardware readiness");
        }

        if (defer_reduce && is_rs_ag) {
            return fail_collective("Dsv41KsobAllReduce: defer_reduce cannot combine with RS+AG");
        }

        bool effective_tx_sync = false;
        if (!defer_reduce) {
            std::string tx_err;
            if (!banz::inchain_roce::resolve_ksob_effective_tx_sync(
                    tx_sync_, has_rwq_, src_va, dst_va, caller_bytes64, effective_tx_sync, &tx_err)) {
                return fail_collective(tx_err);
            }
        }

        const uint32_t wire_bytes = static_cast<uint32_t>(wire_bytes64);
        uint32_t active_links = 0u;
        if (is_rs_ag) {
            std::array<banz::DeterministicArShard, ::ge::kMaxWorldSize> shards{};
            if (!compute_rs_ag_shards_and_links(numel, wire_elem_bytes, shards, active_links)) {
                return fail_collective("Dsv41KsobAllReduce: RS+AG shard validation failed");
            }
        } else {
            active_links = banz::inchain_roce::select_adaptive_links_per_peer(
                wire_bytes, provisioned_links_, single_link_bytes_);
        }

        const uint64_t total_wire_bytes =
            (is_fp32 && is_bf16_wire) ? (total_payload_bytes / 2ULL) : total_payload_bytes;
        const bool is_small_ring =
            ksob_detail::select_ksob_small_ring128(total_wire_bytes, is_rs_ag, small_ring128_active_);
        const KsobRingClass ring_class =
            is_small_ring ? KsobRingClass::kSmall128 : KsobRingClass::kLarge16;

        const uint64_t my_global_seq = call_seq_;
        const uint32_t bank          = is_small_ring ? small_ring_.next_bank() : large_ring_.next_bank();
        const uint64_t bank_cycle    = is_small_ring ? small_ring_.bank_cycle[bank] : large_ring_.bank_cycle[bank];
        mesh_->record_call_telemetry(rank_, my_global_seq, bank, wire_bytes64, active_links);

        const bool fam_timing = ksob_detail::step_family_timing_on();
        const bool class_pre_sig_ready =
            is_small_ring ? sync_hw_.small_pre_sig_ready : sync_hw_.pre_sig_ready;
        const bool no_host_wait_active =
            async_submit_ && no_host_wait_ && step_no_host_wait_ &&
            total_payload_bytes <= no_host_wait_max_bytes_ && class_pre_sig_ready &&
            card_->compute_force_order() && !fam_timing;
        const size_t class_tx_slot_bytes = is_small_ring ? kKsobSmallSlotBytes : tx_slot_bytes_;
        const bool use_tx_stage =
            !is_bf16_wire && !defer_reduce && !is_rs_ag && effective_tx_sync &&
            tx_stage_enabled_ && tx_stage_ready_ &&
            class_tx_slot_bytes > 0u && wire_bytes64 <= class_tx_slot_bytes;
        // Under BF16-wire, CCB 0 (`pl_cast_in`) precedes CCB 1 on every chunk so `pre_sig` is
        // always required to stall NIC doorbells behind the 24-TPC cast completion.
        const bool ccb1_pre_sig = is_bf16_wire || (no_host_wait_active && is_first_chunk);
        const uint32_t dt_idx   = (is_fp32 && !is_bf16_wire) ? 1u : 0u;
        const bool cold_icache  = (defer_reduce && !is_bf16_wire) ? false : (!warm_icache_ || !icache_primed_[dt_idx]);

        const auto fam_now = [&]() noexcept {
            return fam_timing ? std::chrono::steady_clock::now()
                              : std::chrono::steady_clock::time_point{};
        };

        out_meta.fam_timing         = fam_timing;
        out_meta.effective_tx_sync  = effective_tx_sync;
        out_meta.pre_sig_fence      = ccb1_pre_sig;
        out_meta.is_rs_ag           = is_rs_ag;
        out_meta.is_tx_staged       = use_tx_stage;
        out_meta.is_deferred_reduce = defer_reduce;
        out_meta.is_bf16_wire       = is_bf16_wire;
        out_meta.is_small_ring      = is_small_ring;
        out_meta.cold_icache        = cold_icache;
        out_meta.bank               = bank;
        out_meta.active_links       = active_links;
        out_meta.bytes              = wire_bytes;
        out_meta.call_seq           = my_global_seq;

        if (!bank_already_prepared) {
            if (!prepare_bank_for_submit(ring_class, bank, bank_cycle, src_va, dst_va, caller_bytes64,
                                         no_host_wait_active, !is_first_chunk,
                                         timeout_ms, fam_timing, out_meta, err)) {
                return false;
            }
        }

        std::string cerr;
        ksob_detail::KsobCachedCcb* entry = get_or_compile_ccb(
            is_fp32, is_bf16_wire, is_small_ring, bank, active_links, effective_tx_sync,
            ccb1_pre_sig, is_split, is_rs_ag, use_tx_stage, cold_icache, defer_reduce,
            src_va, dst_va, numel, &cerr, timeout_ms);
        if (entry == nullptr) {
            return fail_collective(cerr.empty() ? "Dsv41KsobAllReduce: get_or_compile_ccb failed" : cerr);
        }

        const bool fused_rs_ag = is_rs_ag && !is_split;
        const uint32_t db_entries_needed = fused_rs_ag ? 2u : 1u;
        std::array<uint32_t, kKsobMaxActiveEndpoints> live_fifo_pi{};
        bool fifo_waited = false;
        if (!wait_db_fifo_credits(*entry, timeout_ms, live_fifo_pi, &cerr, db_entries_needed, &fifo_waited)) {
            return fail_collective(cerr.empty() ? "Dsv41KsobAllReduce: wait_db_fifo_credits failed" : cerr);
        }
        if (fifo_waited) {
            ++ring_telemetry_.db_fifo_waits;
            ++step_ring_telemetry_.db_fifo_waits;
        }

        const uint32_t local_sob_lbw27 =
            is_small_ring ? sync_hw_.small_sob_lbw27[bank] : sync_hw_.sob_lbw27[bank];
        const uint32_t local_sob_ag_lbw27 =
            is_small_ring ? 0u : sync_hw_.sob_ag_lbw27[bank];
        const uint32_t n_eps              = entry->num_active_eps;
        std::array<uint32_t, kKsobMaxActiveEndpoints> next_pis{};

        if (fused_rs_ag) {
            // Write BOTH Phase 1 RS WQE (`slot_rs`) and Phase 2 AG WQE (`slot_ag = slot_rs + 1`)
            // in one burst with a single store fence, then submit CCB 0 + CCB 1 + CCB 2 (+ CCB 3)!
            for (uint32_t i = 0u; i < n_eps; ++i) {
                auto&          ep      = endpoints_[entry->ep_indices[i]];
                const uint32_t slot_rs = ep.wqe_pi & ep.wq_mask;
                const uint32_t slot_ag = (slot_rs + 1u) & ep.wq_mask;
                const uint32_t rs_len  = entry->ep_stripe_len[i];
                const uint32_t ag_len  = entry->ep_ag_stripe_len[i];

                // Phase 1 RS: plain RDMA WRITE into peer RX bank; RQ kNone (zero TX ACK wait!).
                const banz::G2NicSqWqe sq_rs = banz::inchain_roce::make_ksob_linear_sq_wqe(
                    slot_rs, entry->ep_src_va[i], entry->ep_peer_rx_va[i], rs_len,
                    entry->ep_peer_sob_lbw27[i], /*ack_req=*/true);
                banz::inchain_roce::write_sq_wqe_burst(&ep.swq_ring[slot_rs], sq_rs);
                if (ep.rwq_ring != nullptr) {
                    const banz::G2NicRqWqe rq_rs = banz::inchain_roce::make_ksob_linear_rq_wqe(
                        slot_rs, rs_len, /*tx_sync=*/false, 0u);
                    banz::inchain_roce::write_rq_wqe_burst(&ep.rwq_ring[slot_rs], rq_rs);
                }

                // Phase 2 AG: plain RDMA WRITE of reduced shard[rank_] directly into peer AG dst!
                const uint64_t peer_ag_dst = (*peer_dst_vas)[ep.peer_rank] + entry->ep_ag_dst_off[i];
                const banz::G2NicSqWqe sq_ag = banz::inchain_roce::make_ksob_linear_sq_wqe(
                    slot_ag, entry->ep_ag_src_va[i], peer_ag_dst, ag_len,
                    entry->ep_ag_peer_sob_lbw27[i], /*ack_req=*/true);
                banz::inchain_roce::write_sq_wqe_burst(&ep.swq_ring[slot_ag], sq_ag);
                if (ep.rwq_ring != nullptr) {
                    const banz::G2NicRqWqe rq_ag = banz::inchain_roce::make_ksob_linear_rq_wqe(
                        slot_ag, ag_len, effective_tx_sync, local_sob_ag_lbw27);
                    banz::inchain_roce::write_rq_wqe_burst(&ep.rwq_ring[slot_ag], rq_ag);
                }

                const uint32_t pi_after_rs = slot_ag;
                const uint32_t pi_after_ag = (slot_ag + 1u) & ep.wq_mask;
                next_pis[i] = pi_after_ag;
                const uint32_t dw0_rs = pi_after_rs & banz::inchain_roce::kG2MaxWqePi;
                const uint32_t dw0_ag = pi_after_ag & banz::inchain_roce::kG2MaxWqePi;
                std::memcpy(entry->ccb_bytes.data() + entry->dw0_byte_offsets[i], &dw0_rs, sizeof(uint32_t));
                std::memcpy(entry->ag_ccb_bytes.data() + entry->ag_dw0_byte_offsets[i], &dw0_ag, sizeof(uint32_t));
            }
        } else {
            // DirectFullMesh (fused, tx-staged, bf16-wire, defer-reduce, or split-kick) OR split-RS+AG Kick.
            const bool rq_tx_sync =
                (!is_rs_ag) && (!entry->is_tx_staged) && (!entry->is_bf16_wire) &&
                (!entry->is_deferred_reduce) && effective_tx_sync;
            for (uint32_t i = 0u; i < n_eps; ++i) {
                auto&          ep   = endpoints_[entry->ep_indices[i]];
                const uint32_t slot = ep.wqe_pi & ep.wq_mask;
                const uint32_t len  = entry->ep_stripe_len[i];

                const banz::G2NicSqWqe sq = banz::inchain_roce::make_ksob_linear_sq_wqe(
                    slot,
                    entry->ep_src_va[i],
                    entry->ep_peer_rx_va[i],
                    len,
                    entry->ep_peer_sob_lbw27[i],
                    /*ack_req=*/true);
                banz::inchain_roce::write_sq_wqe_burst(&ep.swq_ring[slot], sq);

                if (ep.rwq_ring != nullptr) {
                    const banz::G2NicRqWqe rq = banz::inchain_roce::make_ksob_linear_rq_wqe(
                        slot, len, rq_tx_sync, local_sob_lbw27);
                    banz::inchain_roce::write_rq_wqe_burst(&ep.rwq_ring[slot], rq);
                }

                const uint32_t next_pi = (slot + 1u) & ep.wq_mask;
                next_pis[i]            = next_pi;
                const uint32_t dw0     = next_pi & banz::inchain_roce::kG2MaxWqePi;
                std::memcpy(entry->ccb_bytes.data() + entry->dw0_byte_offsets[i], &dw0, sizeof(uint32_t));
            }
        }

        // Single store fence making all SQ/RQ WQE burst stores visible to NIC DMA before CCB submit.
        ksob_detail::store_release_fence();
        out_meta.t_sub0 = fam_now();

        uint64_t tgt = 0ULL;
        if (is_bf16_wire) {
            uint64_t cast_in_tgt = 0ULL;
            if (!card_->submit_compute_ccb(entry->cast_in_ccb_bytes, &cast_in_tgt, nullptr, &cerr)) {
                return fail_collective(cerr.empty() ? "Dsv41KsobAllReduce: submit_compute_ccb(cast_in) failed" : cerr);
            }
            icache_primed_[0] = true;
        }
        if (!card_->submit_compute_ccb(entry->ccb_bytes, &tgt, nullptr, &cerr)) {
            return fail_collective(cerr.empty() ? "Dsv41KsobAllReduce: submit_compute_ccb failed" : cerr);
        }
        if (fused_rs_ag) {
            uint64_t ag_tgt = 0ULL;
            if (!card_->submit_compute_ccb(entry->ag_ccb_bytes, &ag_tgt, nullptr, &cerr)) {
                return fail_collective(cerr.empty() ? "Dsv41KsobAllReduce: submit_compute_ccb(AG) failed" : cerr);
            }
            tgt = ag_tgt;
            if (is_bf16_wire) {
                uint64_t cast_out_tgt = 0ULL;
                if (!card_->submit_compute_ccb(entry->cast_out_ccb_bytes, &cast_out_tgt, nullptr, &cerr)) {
                    return fail_collective(cerr.empty() ? "Dsv41KsobAllReduce: submit_compute_ccb(cast_out) failed" : cerr);
                }
                tgt = cast_out_tgt;
            }
        }
        if (!is_split && !defer_reduce) {
            icache_primed_[dt_idx] = true;
        }
        // Any prior deferred-reduce bank's consumer TPC executed strictly BEFORE this CCB on
        // force-ordered `compute0`; tie its retirement watermark to `tgt` and publish to peers.
        promote_pending_deferred_banks(tgt);

        // Commit WQE producer indices and synchronize DirectRocePortState::fifo_pi.
        for (uint32_t i = 0u; i < n_eps; ++i) {
            auto& ep  = endpoints_[entry->ep_indices[i]];
            ep.wqe_pi = next_pis[i];
            if (ep.port_state != nullptr) {
                ep.port_state->fifo_pi = (live_fifo_pi[i] + db_entries_needed) & (ep.fifo_max_entries - 1u);
            }
        }
        const uint64_t tracked_src_lo =
            is_bf16_wire
                ? (is_rs_ag ? bf16_rs_ag_va_ : (is_small_ring ? local_small_tx_va_[bank] : local_bf16_tx_va_[bank]))
                : (entry->is_tx_staged ? (is_small_ring ? local_small_tx_va_[bank] : local_tx_va_[bank])
                                       : (is_rs_ag ? dst_va : src_va));
        const bool tx_unsynced =
            (!effective_tx_sync) || entry->is_tx_staged || is_bf16_wire || defer_reduce;
        uint64_t post_cycle = 0ULL;
        auto commit_ring_slot = [&](auto& ring) noexcept {
            ++ring.bank_cycle[bank];
            ++ring.ring_call_seq;
            post_cycle                     = ring.bank_cycle[bank];
            ring.inflight_target[bank]     = tgt;
            ring.inflight_dst_lo[bank]     = defer_reduce ? 0ULL : dst_va;
            ring.inflight_dst_hi[bank]     = defer_reduce ? 0ULL : (dst_va + caller_bytes64);
            ring.inflight_src_lo[bank]     = tracked_src_lo;
            ring.inflight_src_hi[bank]     = tracked_src_lo + wire_bytes64;
            ring.inflight_tx_unsynced[bank] = tx_unsynced;
            ring.inflight_call_seq[bank]   = my_global_seq;
            ring.deferred_pending[bank]    = (!is_split && defer_reduce);
        };
        if (is_small_ring) {
            commit_ring_slot(small_ring_);
            ++ring_telemetry_.small_ring_calls;
            ++step_ring_telemetry_.small_ring_calls;
        } else {
            commit_ring_slot(large_ring_);
            ++ring_telemetry_.large_ring_calls;
            ++step_ring_telemetry_.large_ring_calls;
        }
        ++call_seq_;
        inflight_target_ = tgt;
        has_inflight_    = true;

        if (!is_split && !defer_reduce && mesh_ != nullptr) {
            mesh_->publish_bank_inflight(rank_, bank, post_cycle, tgt, ring_class);
        }

        out_meta.submitted_target = tgt;
        out_meta.post_bank_cycle  = post_cycle;
        out_meta.t_wait0          = fam_now();
        return true;
    }

    bool execute_allreduce(bool is_fp32,
                           uint64_t src_va,
                           uint64_t dst_va,
                           size_t numel,
                           double timeout_ms,
                           DeferredReduceInfo* out_defer,
                           std::string* err) {
        if (out_defer != nullptr) out_defer->reset();
        if (!ready()) {
            if (poisoned_ && mesh_ != nullptr) {
                mesh_->signal_abort(rank_, "Dsv41KsobAllReduce is poisoned");
            }
            if (err != nullptr) *err = poisoned_ ? "Dsv41KsobAllReduce is poisoned" : "Dsv41KsobAllReduce not ready";
            return false;
        }
        bool   use_rs_ag       = false;
        bool   use_bf16_wire   = false;
        size_t max_chunk_elems = 0u;
        if (!resolve_plan_for_payload(is_fp32, numel, use_rs_ag, max_chunk_elems, &use_bf16_wire)) {
            const std::string msg = "Dsv41KsobAllReduce: payload bytes out of range";
            if (mesh_ != nullptr) mesh_->signal_abort(rank_, msg);
            poisoned_ = true;
            if (err != nullptr) *err = msg;
            return false;
        }
        const uint32_t caller_elem_bytes = is_fp32 ? sizeof(float) : sizeof(uint16_t);
        const uint32_t wire_elem_bytes   = (is_fp32 && !use_bf16_wire) ? sizeof(float) : sizeof(uint16_t);
        const uint64_t caller_bytes64    = static_cast<uint64_t>(numel) * caller_elem_bytes;
        const uint64_t wire_bytes64      = static_cast<uint64_t>(numel) * wire_elem_bytes;
        const bool defer_reduce =
            (out_defer != nullptr) && fused_reduce_enabled_ &&
            world_size_ >= 2u && world_size_ <= kKsobWorldSize &&
            !use_rs_ag && numel <= max_chunk_elems && wire_bytes64 <= rx_slot_bytes_ &&
            wire_bytes64 <= fused_reduce_max_bytes_ &&
            (!use_bf16_wire || wire_bytes64 <= bf16_tx_slot_bytes_);
        const bool fam_timing        = ksob_detail::step_family_timing_on();
        const bool no_host_wait_active =
            async_submit_ && no_host_wait_ && step_no_host_wait_ &&
            caller_bytes64 <= no_host_wait_max_bytes_ && sync_hw_.pre_sig_ready &&
            card_ != nullptr && card_->compute_force_order() && !fam_timing;

        std::array<uint64_t, kKsobWorldSize> base_peer_dst_vas{};
        DoorbellSubmitMeta first_meta{};
        bool bank0_prepared  = false;
        bool rs_ag_cache_hit = false;

        if (use_rs_ag) {
            if (split_inflight_active_ || card_ == nullptr || !card_->is_open() ||
                card_->poisoned() || mesh_ == nullptr) {
                const std::string msg = "Dsv41KsobAllReduce: unavailable or split inflight before RS+AG";
                if (mesh_ != nullptr) mesh_->signal_abort(rank_, msg);
                poisoned_ = true;
                if (err != nullptr) *err = msg;
                return false;
            }
            if (use_bf16_wire) {
                base_peer_dst_vas = peer_bf16_ag_va_;
                rs_ag_cache_hit   = true;
            } else {
                const uint32_t bank0     = large_ring_.next_bank();
                const uint64_t bank0_cyc = large_ring_.bank_cycle[bank0];
                if (!prepare_bank_for_submit(KsobRingClass::kLarge16, bank0, bank0_cyc, src_va, dst_va,
                                             caller_bytes64, no_host_wait_active, /*skip_wait_chain=*/false,
                                             timeout_ms, fam_timing, first_meta, err)) {
                    return false;
                }
                bank0_prepared = true;
                if (!resolve_rs_ag_peer_dst_vas(bank0, call_seq_, dst_va, numel, caller_elem_bytes,
                                                timeout_ms, base_peer_dst_vas, rs_ag_cache_hit, err)) {
                    return false;
                }
                if (fam_timing) {
                    first_meta.t_prep0 = std::chrono::steady_clock::now();
                }
            }
        }

        const auto fam_us = [](std::chrono::steady_clock::time_point a,
                               std::chrono::steady_clock::time_point b) noexcept {
            return std::chrono::duration<double, std::micro>(b - a).count();
        };
        double acc_wc_u = 0.0, acc_bw_u = 0.0, acc_prep_u = 0.0, acc_sub_u = 0.0;
        uint64_t last_target     = 0ULL;
        uint32_t last_bank       = 0u;
        uint32_t last_links      = 0u;
        uint64_t num_chunks      = 0ULL;
        bool     used_rs_ag      = false;
        bool     used_tx_stg     = false;
        bool     used_small_ring = false;
        std::chrono::steady_clock::time_point last_t_wait0{};

        for (size_t off = 0u, cidx = 0u; off < numel; off += max_chunk_elems, ++cidx) {
            const size_t   chunk_elems = std::min(max_chunk_elems, numel - off);
            const uint64_t byte_off    = static_cast<uint64_t>(off) * caller_elem_bytes;
            const uint64_t c_src       = src_va + byte_off;
            const uint64_t c_dst       = dst_va + byte_off;
            const bool     chunk_rs_ag =
                use_rs_ag && (chunk_elems >= static_cast<size_t>(kKsobWorldSize) * banz::kG2DetShardAlignElems);

            std::array<uint64_t, kKsobWorldSize> chunk_peer_dst{};
            if (chunk_rs_ag) {
                for (uint32_t r = 0u; r < kKsobWorldSize; ++r) {
                    chunk_peer_dst[r] = use_bf16_wire ? peer_bf16_ag_va_[r] : (base_peer_dst_vas[r] + byte_off);
                }
            }

            DoorbellSubmitMeta meta = (cidx == 0u && bank0_prepared) ? first_meta : DoorbellSubmitMeta{};
            if (!prepare_and_submit_doorbells(is_fp32, use_bf16_wire, /*is_split=*/false, chunk_rs_ag, defer_reduce,
                                              chunk_rs_ag ? &chunk_peer_dst : nullptr,
                                              c_src, c_dst, chunk_elems, caller_bytes64,
                                              /*is_first_chunk=*/(cidx == 0u),
                                              /*bank_already_prepared=*/(cidx == 0u && bank0_prepared),
                                              timeout_ms, meta, err)) {
                return false;
            }
            last_target     = meta.submitted_target;
            last_bank       = meta.bank;
            last_links      = meta.active_links;
            last_t_wait0    = meta.t_wait0;
            used_rs_ag      = used_rs_ag || chunk_rs_ag;
            used_tx_stg     = used_tx_stg || meta.is_tx_staged;
            used_small_ring = meta.is_small_ring;
            ++num_chunks;
            if (fam_timing) {
                acc_wc_u   += fam_us(meta.t_wc0, meta.t_bw0);
                acc_bw_u   += fam_us(meta.t_bw0, meta.t_prep0);
                acc_prep_u += fam_us(meta.t_prep0, meta.t_sub0);
                acc_sub_u  += fam_us(meta.t_sub0, meta.t_wait0);
            }
        }

        if (defer_reduce) {
            const uint64_t defer_src =
                use_bf16_wire
                    ? (used_small_ring ? local_small_tx_va_[last_bank] : local_bf16_tx_va_[last_bank])
                    : src_va;
            fill_deferred_reduce_info(last_bank, defer_src, use_bf16_wire, used_small_ring, *out_defer);
        }
        ++step_fused_stats_.total_calls;
        ++total_fused_stats_.total_calls;
        if (out_defer != nullptr) {
            ++step_fused_stats_.defer_candidates;
            ++total_fused_stats_.defer_candidates;
        }
        if (defer_reduce) {
            ++step_fused_stats_.fused_total;
            ++total_fused_stats_.fused_total;
            if (is_fp32) {
                ++step_fused_stats_.fused_moe;
                ++total_fused_stats_.fused_moe;
            } else {
                ++step_fused_stats_.fused_mixer;
                ++total_fused_stats_.fused_mixer;
            }
        }

        // Under `BANZ_STEP_FAMILY_TIMING=1`, force synchronous CG wait so `[FAM]` X-rays attribute
        // exact `ALLREDUCE_NIC` time here instead of leaking onto the following op.
        if (async_submit_ && !fam_timing && card_->compute_force_order()) {
            return true;
        }
        std::string werr;
        if (!card_->wait_compute_cg(last_target, timeout_ms, &werr)) {
            if (out_defer != nullptr) out_defer->reset();
            if (mesh_ != nullptr) mesh_->signal_abort(rank_, "Dsv41KsobAllReduce: sync wait_compute_cg failed: " + werr);
            poisoned_ = true;
            if (err != nullptr) *err = "Dsv41KsobAllReduce: sync wait_compute_cg failed: " + werr;
            return false;
        }
        retire_inflight_up_to(last_target);

        if (fam_timing) {
            const auto t_end = std::chrono::steady_clock::now();
            fam_stats_.calls           += 1ULL;
            fam_stats_.rs_ag_calls     += used_rs_ag ? 1ULL : 0ULL;
            fam_stats_.rs_ag_hits      += (used_rs_ag && rs_ag_cache_hit) ? 1ULL : 0ULL;
            fam_stats_.tx_staged_calls += used_tx_stg ? 1ULL : 0ULL;
            fam_stats_.deferred_calls  += defer_reduce ? 1ULL : 0ULL;
            fam_stats_.bf16_wire_calls += use_bf16_wire ? 1ULL : 0ULL;
            fam_stats_.chunks          += num_chunks;
            fam_stats_.wait_chain_u    += acc_wc_u;
            fam_stats_.bank_wait_u     += acc_bw_u;
            fam_stats_.wqe_prep_u      += acc_prep_u;
            fam_stats_.submit_u        += acc_sub_u;
            fam_stats_.gpu_wait_u      += fam_us(last_t_wait0, t_end);
            if (rank_ == 0u && (fam_stats_.calls % 88ULL) == 0ULL) {
                std::fprintf(stderr,
                             "[KSOB_FAM calls=%llu rs_ag=%llu rs_ag_hit=%llu tx_stage=%llu defer=%llu bf16_wire=%llu chunks=%llu "
                             "banks=%u small128=%d small_calls=%llu large_calls=%llu wrap_waits=%llu alias_waits=%llu fifo_waits=%llu "
                             "links=%u bytes=%llu] "
                             "wait_chain_us=%.1f bank_wait_us=%.1f wqe_prep_us=%.1f "
                             "submit_us=%.1f gpu_wait_us=%.1f\n",
                             static_cast<unsigned long long>(fam_stats_.calls),
                             static_cast<unsigned long long>(fam_stats_.rs_ag_calls),
                             static_cast<unsigned long long>(fam_stats_.rs_ag_hits),
                             static_cast<unsigned long long>(fam_stats_.tx_staged_calls),
                             static_cast<unsigned long long>(fam_stats_.deferred_calls),
                             static_cast<unsigned long long>(fam_stats_.bf16_wire_calls),
                             static_cast<unsigned long long>(fam_stats_.chunks),
                             used_small_ring ? kKsobSmallNumBanks : kKsobNumBanks,
                             small_ring128_active_ ? 1 : 0,
                             static_cast<unsigned long long>(ring_telemetry_.small_ring_calls),
                             static_cast<unsigned long long>(ring_telemetry_.large_ring_calls),
                             static_cast<unsigned long long>(ring_telemetry_.ring_wrap_waits),
                             static_cast<unsigned long long>(ring_telemetry_.alias_waits),
                             static_cast<unsigned long long>(ring_telemetry_.db_fifo_waits),
                             last_links,
                             static_cast<unsigned long long>(wire_bytes64),
                             fam_stats_.wait_chain_u, fam_stats_.bank_wait_u,
                             fam_stats_.wqe_prep_u, fam_stats_.submit_u, fam_stats_.gpu_wait_u);
                fam_stats_ = ksob_detail::KsobFamStats{};
            }
        }
        return true;
    }

    bool execute_kick_async(uint64_t src_va,
                            uint64_t dst_va,
                            size_t bytes,
                            bool is_fp32,
                            bool allow_defer,
                            KsobInflightToken& tok,
                            double timeout_ms,
                            std::string* err) {
        const uint32_t caller_elem_bytes = is_fp32 ? sizeof(float) : sizeof(uint16_t);
        if (bytes == 0u || (bytes % caller_elem_bytes) != 0u) {
            if (err != nullptr) *err = "kick_allreduce_async: bytes must be non-zero multiple of element size";
            return false;
        }
        const size_t total_numel = bytes / caller_elem_bytes;
        bool   use_rs_ag         = false;
        bool   use_bf16_wire     = false;
        size_t max_chunk_elems   = 0u;
        if (!resolve_plan_for_payload(is_fp32, total_numel, use_rs_ag, max_chunk_elems, &use_bf16_wire)) {
            if (err != nullptr) *err = "kick_allreduce_async: payload bytes out of range";
            return false;
        }
        const uint32_t wire_elem_bytes = (is_fp32 && !use_bf16_wire) ? sizeof(float) : sizeof(uint16_t);
        const uint64_t wire_bytes64    = static_cast<uint64_t>(total_numel) * wire_elem_bytes;
        const size_t   chunk0_elems    = std::min(max_chunk_elems, total_numel);
        const bool     chunk0_rs_ag    =
            use_rs_ag && (chunk0_elems >= static_cast<size_t>(kKsobWorldSize) * banz::kG2DetShardAlignElems);
        const bool     defer_reduce    =
            allow_defer && fused_reduce_enabled_ &&
            world_size_ >= 2u && world_size_ <= kKsobWorldSize &&
            !chunk0_rs_ag && total_numel <= max_chunk_elems &&
            wire_bytes64 <= rx_slot_bytes_ &&
            wire_bytes64 <= fused_reduce_max_bytes_ &&
            (!use_bf16_wire || wire_bytes64 <= bf16_tx_slot_bytes_);

        const bool fam_timing = ksob_detail::step_family_timing_on();
        const bool no_host_wait_active =
            async_submit_ && no_host_wait_ && step_no_host_wait_ &&
            static_cast<uint64_t>(bytes) <= no_host_wait_max_bytes_ && sync_hw_.pre_sig_ready &&
            card_ != nullptr && card_->compute_force_order() && !fam_timing;

        std::array<uint64_t, kKsobWorldSize> peer_dst_vas{};
        DoorbellSubmitMeta meta{};
        bool bank0_prepared = false;

        if (chunk0_rs_ag) {
            if (split_inflight_active_ || card_ == nullptr || !card_->is_open() ||
                card_->poisoned() || mesh_ == nullptr) {
                const std::string msg = "kick_allreduce_async: unavailable or split inflight before RS+AG";
                if (mesh_ != nullptr) mesh_->signal_abort(rank_, msg);
                poisoned_ = true;
                if (err != nullptr) *err = msg;
                return false;
            }
            if (use_bf16_wire) {
                peer_dst_vas = peer_bf16_ag_va_;
            } else {
                const uint32_t bank0     = large_ring_.next_bank();
                const uint64_t bank0_cyc = large_ring_.bank_cycle[bank0];
                if (!prepare_bank_for_submit(KsobRingClass::kLarge16, bank0, bank0_cyc, src_va, dst_va,
                                             static_cast<uint64_t>(bytes), no_host_wait_active,
                                             /*skip_wait_chain=*/false, timeout_ms, fam_timing, meta, err)) {
                    return false;
                }
                bank0_prepared = true;
                bool rs_ag_hit = false;
                if (!resolve_rs_ag_peer_dst_vas(bank0, call_seq_, dst_va, total_numel, caller_elem_bytes,
                                                timeout_ms, peer_dst_vas, rs_ag_hit, err)) {
                    return false;
                }
            }
        }

        if (!prepare_and_submit_doorbells(is_fp32, use_bf16_wire, /*is_split=*/true, chunk0_rs_ag, defer_reduce,
                                          chunk0_rs_ag ? &peer_dst_vas : nullptr,
                                          src_va, dst_va, chunk0_elems, static_cast<uint64_t>(bytes),
                                          /*is_first_chunk=*/true, bank0_prepared,
                                          timeout_ms, meta, err)) {
            return false;
        }

        tok.active             = true;
        tok.is_fp32            = is_fp32;
        tok.is_bf16_wire       = use_bf16_wire;
        tok.is_rs_ag           = chunk0_rs_ag;
        tok.is_tx_staged       = meta.is_tx_staged;
        tok.is_deferred_reduce = defer_reduce;
        tok.is_small_ring      = meta.is_small_ring;
        tok.effective_tx_sync  = meta.effective_tx_sync;
        tok.bank               = meta.bank;
        tok.active_links       = meta.active_links;
        tok.bytes              = meta.bytes;
        tok.call_seq           = meta.call_seq;
        tok.bank_cycle         = meta.post_bank_cycle;
        tok.src_va             = src_va;
        tok.dst_va             = dst_va;
        tok.numel              = chunk0_elems;
        tok.total_numel        = total_numel;
        tok.max_chunk_elems    = max_chunk_elems;
        tok.kick_target        = meta.submitted_target;
        tok.peer_dst_vas       = peer_dst_vas;

        split_inflight_active_  = true;
        split_inflight_tok_     = tok;
        split_inflight_pre_sig_ = meta.pre_sig_fence;
        split_inflight_cold_ic_ = meta.cold_icache;
        return true;
    }

    bool execute_finish_async(const KsobInflightToken& tok,
                              DeferredReduceInfo* out_defer,
                              double timeout_ms,
                              std::string* err) {
        if (out_defer != nullptr) out_defer->reset();
        auto fail_collective = [&](const std::string& msg) -> bool {
            if (out_defer != nullptr) out_defer->reset();
            split_inflight_active_ = false;
            split_inflight_tok_.reset();
            if (mesh_ != nullptr) mesh_->signal_abort(rank_, msg);
            poisoned_ = true;
            if (err != nullptr) *err = msg;
            return false;
        };

        if (!ready()) {
            if (poisoned_ && mesh_ != nullptr) {
                return fail_collective("finish_allreduce_async: Dsv41KsobAllReduce is poisoned");
            }
            if (err != nullptr) *err = "finish_allreduce_async: Dsv41KsobAllReduce not ready";
            return false;
        }
        if (card_ == nullptr || !card_->is_open() || card_->poisoned() || mesh_ == nullptr) {
            return fail_collective("finish_allreduce_async: card or mesh unavailable");
        }
        if (mesh_->aborted.load(std::memory_order_acquire)) {
            split_inflight_active_ = false;
            split_inflight_tok_.reset();
            poisoned_ = true;
            if (err != nullptr) *err = mesh_->abort_summary();
            return false;
        }
        if (!split_inflight_active_ || !tok.active ||
            tok.bank != split_inflight_tok_.bank ||
            tok.call_seq != split_inflight_tok_.call_seq ||
            tok.src_va != split_inflight_tok_.src_va ||
            tok.dst_va != split_inflight_tok_.dst_va ||
            tok.bytes != split_inflight_tok_.bytes ||
            tok.is_fp32 != split_inflight_tok_.is_fp32 ||
            tok.is_bf16_wire != split_inflight_tok_.is_bf16_wire ||
            tok.is_rs_ag != split_inflight_tok_.is_rs_ag ||
            tok.is_tx_staged != split_inflight_tok_.is_tx_staged ||
            tok.is_deferred_reduce != split_inflight_tok_.is_deferred_reduce ||
            tok.is_small_ring != split_inflight_tok_.is_small_ring ||
            tok.active_links != split_inflight_tok_.active_links ||
            tok.kick_target != split_inflight_tok_.kick_target) {
            return fail_collective("finish_allreduce_async: token mismatch or no active split kick");
        }
        if (tok.is_deferred_reduce && out_defer == nullptr) {
            return fail_collective("finish_allreduce_async: deferred split token requires non-null out_defer");
        }
        if (!std::isfinite(timeout_ms) || timeout_ms <= 0.0) {
            return fail_collective("finish_allreduce_async: timeout_ms must be finite and > 0");
        }

        poll_local_cg_and_retire();

        std::string cerr;
        ksob_detail::KsobCachedCcb* entry = get_or_compile_ccb(
            tok.is_fp32, tok.is_bf16_wire, tok.is_small_ring, tok.bank, tok.active_links,
            tok.effective_tx_sync, split_inflight_pre_sig_, /*is_split=*/true, tok.is_rs_ag,
            tok.is_tx_staged, split_inflight_cold_ic_, tok.is_deferred_reduce,
            tok.src_va, tok.dst_va, tok.numel, &cerr, timeout_ms);
        if (entry == nullptr || entry->finish_ccb_bytes.empty()) {
            return fail_collective(cerr.empty()
                                       ? "finish_allreduce_async: missing cached split finish CCB"
                                       : cerr);
        }

        uint64_t finish_tgt = 0ULL;
        if (!card_->submit_compute_ccb(entry->finish_ccb_bytes, &finish_tgt, nullptr, &cerr)) {
            return fail_collective(cerr.empty()
                                       ? "finish_allreduce_async: submit_compute_ccb failed"
                                       : cerr);
        }
        if (!tok.is_deferred_reduce) {
            icache_primed_[(tok.is_fp32 && !tok.is_bf16_wire) ? 1u : 0u] = true;
        }
        promote_pending_deferred_banks(finish_tgt);

        if (tok.is_rs_ag) {
            if (entry->ag_ccb_bytes.empty()) {
                return fail_collective("finish_allreduce_async: missing cached RS+AG CCB 2");
            }
            std::array<uint32_t, kKsobMaxActiveEndpoints> live_fifo_pi{};
            bool ag_fifo_waited = false;
            if (!wait_db_fifo_credits(*entry, timeout_ms, live_fifo_pi, &cerr,
                                      /*needed_entries=*/1u, &ag_fifo_waited)) {
                return fail_collective(cerr.empty() ? "finish_allreduce_async: wait_db_fifo_credits(AG) failed" : cerr);
            }
            if (ag_fifo_waited) {
                ++ring_telemetry_.db_fifo_waits;
                ++step_ring_telemetry_.db_fifo_waits;
            }
            const uint32_t local_sob_ag_lbw27 = sync_hw_.sob_ag_lbw27[tok.bank];
            const uint32_t n_eps              = entry->num_active_eps;
            std::array<uint32_t, kKsobMaxActiveEndpoints> next_pis{};
            for (uint32_t i = 0u; i < n_eps; ++i) {
                auto&          ep      = endpoints_[entry->ep_indices[i]];
                const uint32_t slot_ag = ep.wqe_pi & ep.wq_mask;
                const uint32_t ag_len  = entry->ep_ag_stripe_len[i];
                const uint64_t peer_ag_dst = tok.peer_dst_vas[ep.peer_rank] + entry->ep_ag_dst_off[i];
                const banz::G2NicSqWqe sq_ag = banz::inchain_roce::make_ksob_linear_sq_wqe(
                    slot_ag, entry->ep_ag_src_va[i], peer_ag_dst, ag_len,
                    entry->ep_ag_peer_sob_lbw27[i], /*ack_req=*/true);
                banz::inchain_roce::write_sq_wqe_burst(&ep.swq_ring[slot_ag], sq_ag);
                if (ep.rwq_ring != nullptr) {
                    const banz::G2NicRqWqe rq_ag = banz::inchain_roce::make_ksob_linear_rq_wqe(
                        slot_ag, ag_len, tok.effective_tx_sync, local_sob_ag_lbw27);
                    banz::inchain_roce::write_rq_wqe_burst(&ep.rwq_ring[slot_ag], rq_ag);
                }
                const uint32_t next_pi = (slot_ag + 1u) & ep.wq_mask;
                next_pis[i] = next_pi;
                const uint32_t dw0_ag = next_pi & banz::inchain_roce::kG2MaxWqePi;
                std::memcpy(entry->ag_ccb_bytes.data() + entry->ag_dw0_byte_offsets[i], &dw0_ag, sizeof(uint32_t));
            }
            ksob_detail::store_release_fence();
            uint64_t ag_tgt = 0ULL;
            if (!card_->submit_compute_ccb(entry->ag_ccb_bytes, &ag_tgt, nullptr, &cerr)) {
                return fail_collective(cerr.empty() ? "finish_allreduce_async: submit_compute_ccb(AG) failed" : cerr);
            }
            for (uint32_t i = 0u; i < n_eps; ++i) {
                auto& ep  = endpoints_[entry->ep_indices[i]];
                ep.wqe_pi = next_pis[i];
                if (ep.port_state != nullptr) {
                    ep.port_state->fifo_pi = (live_fifo_pi[i] + 1u) & (ep.fifo_max_entries - 1u);
                }
            }
            finish_tgt = ag_tgt;
            if (tok.is_bf16_wire) {
                if (entry->cast_out_ccb_bytes.empty()) {
                    return fail_collective("finish_allreduce_async: missing cached BF16-wire cast_out CCB 3");
                }
                uint64_t cast_out_tgt = 0ULL;
                if (!card_->submit_compute_ccb(entry->cast_out_ccb_bytes, &cast_out_tgt, nullptr, &cerr)) {
                    return fail_collective(cerr.empty() ? "finish_allreduce_async: submit_compute_ccb(cast_out) failed" : cerr);
                }
                finish_tgt = cast_out_tgt;
            }
        }

        split_inflight_active_ = false;
        split_inflight_tok_.reset();
        const KsobRingClass finish_rc =
            tok.is_small_ring ? KsobRingClass::kSmall128 : KsobRingClass::kLarge16;
        if (tok.is_small_ring) {
            small_ring_.inflight_target[tok.bank]  = finish_tgt;
            small_ring_.deferred_pending[tok.bank] = tok.is_deferred_reduce;
        } else {
            large_ring_.inflight_target[tok.bank]  = finish_tgt;
            large_ring_.deferred_pending[tok.bank] = tok.is_deferred_reduce;
        }
        inflight_target_ = finish_tgt;
        has_inflight_    = true;
        if (!tok.is_deferred_reduce && mesh_ != nullptr) {
            mesh_->publish_bank_inflight(rank_, tok.bank, tok.bank_cycle, finish_tgt, finish_rc);
        }
        if (tok.is_deferred_reduce) {
            const uint64_t defer_src =
                tok.is_bf16_wire
                    ? (tok.is_small_ring ? local_small_tx_va_[tok.bank] : local_bf16_tx_va_[tok.bank])
                    : tok.src_va;
            fill_deferred_reduce_info(tok.bank, defer_src, tok.is_bf16_wire, tok.is_small_ring, *out_defer);
        }
        ++step_fused_stats_.total_calls;
        ++total_fused_stats_.total_calls;
        if (out_defer != nullptr) {
            ++step_fused_stats_.defer_candidates;
            ++total_fused_stats_.defer_candidates;
        }
        if (tok.is_deferred_reduce) {
            ++step_fused_stats_.fused_total;
            ++total_fused_stats_.fused_total;
            if (tok.is_fp32) {
                ++step_fused_stats_.fused_moe;
                ++total_fused_stats_.fused_moe;
            } else {
                ++step_fused_stats_.fused_mixer;
                ++total_fused_stats_.fused_mixer;
            }
        }

        // Complete any remaining chunks for oversized multi-chunk split payloads (e.g. b=2048).
        uint64_t last_tgt = finish_tgt;
        if (tok.total_numel > tok.numel && tok.max_chunk_elems > 0u) {
            const uint32_t caller_elem_bytes = tok.is_fp32 ? sizeof(float) : sizeof(uint16_t);
            const uint64_t caller_bytes64    = static_cast<uint64_t>(tok.total_numel) * caller_elem_bytes;
            for (size_t off = tok.numel; off < tok.total_numel; off += tok.max_chunk_elems) {
                const size_t   chunk_elems = std::min(tok.max_chunk_elems, tok.total_numel - off);
                const uint64_t byte_off    = static_cast<uint64_t>(off) * caller_elem_bytes;
                const bool     chunk_rs_ag =
                    tok.is_rs_ag &&
                    (chunk_elems >= static_cast<size_t>(kKsobWorldSize) * banz::kG2DetShardAlignElems);
                std::array<uint64_t, kKsobWorldSize> chunk_peer_dst{};
                if (chunk_rs_ag) {
                    for (uint32_t r = 0u; r < kKsobWorldSize; ++r) {
                        chunk_peer_dst[r] = tok.is_bf16_wire ? peer_bf16_ag_va_[r] : (tok.peer_dst_vas[r] + byte_off);
                    }
                }
                DoorbellSubmitMeta tail_meta{};
                if (!prepare_and_submit_doorbells(tok.is_fp32, tok.is_bf16_wire, /*is_split=*/false, chunk_rs_ag,
                                                  /*defer_reduce=*/false,
                                                  chunk_rs_ag ? &chunk_peer_dst : nullptr,
                                                  tok.src_va + byte_off, tok.dst_va + byte_off,
                                                  chunk_elems, caller_bytes64,
                                                  /*is_first_chunk=*/false,
                                                  /*bank_already_prepared=*/false,
                                                  timeout_ms, tail_meta, err)) {
                    return false;
                }
                last_tgt = tail_meta.submitted_target;
            }
        }

        const bool fam_timing = ksob_detail::step_family_timing_on();
        if (async_submit_ && !fam_timing && card_->compute_force_order()) {
            return true;
        }
        std::string werr;
        if (!card_->wait_compute_cg(last_tgt, timeout_ms, &werr)) {
            return fail_collective("finish_allreduce_async: sync wait_compute_cg failed: " + werr);
        }
        retire_inflight_up_to(last_tgt);
        return true;
    }

    ::ge::DirectScalCard*                   card_              = nullptr;
    banz::RoceOrShmCollective*              roce_              = nullptr;
    std::shared_ptr<ksob_detail::KsobMesh>  mesh_;
    uint32_t                                rank_              = 0u;
    uint32_t                                world_size_        = 0u;
    uint32_t                                provisioned_links_ = 0u;
    size_t                                  rx_slot_bytes_     = 0u;
    size_t                                  tx_slot_bytes_     = 0u;
    size_t                                  bf16_tx_slot_bytes_ = 0u;
    size_t                                  min_bytes_         = 0u;
    size_t                                  max_bytes_         = 0u;
    uint32_t                                single_link_bytes_ = kKsobDefaultSingleLinkBytes;
    bool                                    tx_sync_           = true;
    bool                                    has_rwq_           = false;
    bool                                    async_submit_           = false;
    bool                                    no_host_wait_           = true;
    size_t                                  no_host_wait_max_bytes_ = kKsobDefaultNoHostWaitMaxBytes;
    bool                                    rs_ag_enabled_          = true;
    bool                                    rs_ag_ready_            = false;
    size_t                                  rs_ag_min_bytes_        = kKsobDefaultRsAgMinBytes;
    bool                                    rs_ag_dst_cache_enabled_ = true;
    bool                                    tx_stage_enabled_       = true;
    bool                                    tx_stage_ready_         = false;
    size_t                                  tx_stage_max_bytes_     = kKsobDefaultTxStageMaxBytes;
    bool                                    fused_reduce_enabled_   = true;
    size_t                                  fused_reduce_max_bytes_ = kKsobDefaultFusedReduceMaxBytes;
    bool                                    bf16_wire_enabled_         = true;
    bool                                    bf16_wire_ready_           = false;
    bool                                    warm_icache_               = true;
    bool                                    small_ring128_requested_   = false;
    bool                                    small_ring128_local_ready_ = false;
    bool                                    small_ring128_active_      = false;
    std::array<bool, 2u>                    icache_primed_{false, false};
    bool                                    step_no_host_wait_         = true;
    bool                                    ready_                     = false;
    bool                                    poisoned_          = false;
    bool                                    has_inflight_      = false;
    bool                                    split_inflight_active_  = false;
    bool                                    split_inflight_pre_sig_ = false;
    bool                                    split_inflight_cold_ic_ = false;
    KsobInflightToken                       split_inflight_tok_{};
    uint64_t                                inflight_target_   = 0ULL;
    uint64_t                                last_observed_cg_  = 0ULL;
    ksob_detail::KsobRingTracking<kKsobNumBanks>      large_ring_{};
    ksob_detail::KsobRingTracking<kKsobSmallNumBanks> small_ring_{};
    uint64_t                                cached_epoch_      = 0ULL;
    uint64_t                                cache_tick_        = 0ULL;
    uint64_t                                call_seq_          = 0ULL;

    ::ge::HbmAlloc                          rx_arena_{};
    ::ge::HbmAlloc                          tx_arena_{};
    ::ge::HbmAlloc                          small_rx_arena_{};
    ::ge::HbmAlloc                          small_tx_arena_{};
    ::ge::HbmAlloc                          bf16_tx_arena_{};
    ::ge::HbmAlloc                          bf16_rs_arena_{};
    std::array<std::array<uint64_t, kKsobWorldSize>, kKsobNumBanks>      local_rx_va_{};
    std::array<uint64_t, kKsobNumBanks>                                  local_tx_va_{};
    std::array<std::array<uint64_t, kKsobWorldSize>, kKsobSmallNumBanks> local_small_rx_va_{};
    std::array<uint64_t, kKsobSmallNumBanks>                             local_small_tx_va_{};
    std::array<uint64_t, kKsobNumBanks>                                  local_bf16_tx_va_{};
    std::array<uint64_t, kKsobWorldSize>                                 peer_bf16_ag_va_{};
    uint64_t                                                             bf16_rs_src_va_ = 0ULL;
    uint64_t                                                             bf16_rs_ag_va_  = 0ULL;
    RoceFp32Kernel                          fp32_kernel_{};
    RoceFp32Kernel                          bf16_kernel_{};
    ksob_detail::KsobSyncHw                 sync_hw_{};
    std::vector<ksob_detail::KsobEndpoint>  endpoints_;
    std::array<std::array<std::array<ksob_detail::KsobHotCacheSlot, kKsobNumBanks>, 2u>, 2u>      hot_ccb_{};
    std::array<std::array<std::array<ksob_detail::KsobHotCacheSlot, kKsobSmallNumBanks>, 2u>, 2u> small_hot_ccb_{};
    std::array<ksob_detail::RsAgDstHotSlot, 4u>                          hot_rs_ag_dst_{};
    uint32_t                                                             hot_rs_ag_dst_next_ = 0u;
    std::unordered_map<ksob_detail::RsAgDstKey,
                       std::array<uint64_t, kKsobWorldSize>,
                       ksob_detail::RsAgDstKeyHash>                      rs_ag_dst_cache_;
    ksob_detail::KsobFamStats               fam_stats_{};
    KsobFusedReduceStats                    step_fused_stats_{};
    KsobFusedReduceStats                    total_fused_stats_{};
    KsobRingTelemetryStats                  step_ring_telemetry_{};
    KsobRingTelemetryStats                  ring_telemetry_{};
    std::vector<uint32_t>                   logged_fused_rows_;
    std::unordered_map<ksob_detail::KsobCcbKey,
                       ksob_detail::KsobCachedCcb,
                       ksob_detail::KsobCcbKeyHash> ccb_cache_;
    std::unordered_map<ksob_detail::KsobCcbKey,
                       ksob_detail::KsobCachedCcb,
                       ksob_detail::KsobCcbKeyHash> small_ccb_cache_;
};

} // namespace banz::dsv41

namespace banz::dsv41_weights {
using ::banz::dsv41::DeferredReduceInfo;
using ::banz::dsv41::Dsv41KsobAllReduce;
using ::banz::dsv41::KsobFusedReduceStats;
using ::banz::dsv41::KsobInflightToken;
using ::banz::dsv41::KsobRingClass;
using ::banz::dsv41::KsobRingTelemetryStats;
using ::banz::dsv41::kKsobDefaultFusedReduceMaxBytes;
using ::banz::dsv41::kKsobDefaultMaxPayloadBytes;
using ::banz::dsv41::kKsobDefaultMinBytes;
using ::banz::dsv41::kKsobDefaultNoHostWaitMaxBytes;
using ::banz::dsv41::kKsobDefaultRsAgMinBytes;
using ::banz::dsv41::kKsobDefaultSingleLinkBytes;
using ::banz::dsv41::kKsobDefaultSplitFfnMinRows;
using ::banz::dsv41::kKsobDefaultTxStageMaxBytes;
using ::banz::dsv41::kKsobMaxBanks;
using ::banz::dsv41::kKsobSmallBankMask;
using ::banz::dsv41::kKsobSmallMaxBytes;
using ::banz::dsv41::kKsobSmallMaxCachedCcbs;
using ::banz::dsv41::kKsobSmallMinSobPoolSize;
using ::banz::dsv41::kKsobSmallMinWqDepth;
using ::banz::dsv41::kKsobSmallNumBanks;
using ::banz::dsv41::kKsobSmallSlotBytes;
using ::banz::dsv41::roce_ksob_async_on;
using ::banz::dsv41::roce_ksob_ffn_ar_bf16_on;
using ::banz::dsv41::roce_ksob_fused_reduce_max_bytes;
using ::banz::dsv41::roce_ksob_fused_reduce_on;
using ::banz::dsv41::roce_ksob_max_bytes;
using ::banz::dsv41::roce_ksob_min_bytes;
using ::banz::dsv41::roce_ksob_no_host_wait_max_bytes;
using ::banz::dsv41::roce_ksob_no_host_wait_on;
using ::banz::dsv41::roce_ksob_on;
using ::banz::dsv41::roce_ksob_rs_ag_dst_cache_on;
using ::banz::dsv41::roce_ksob_rs_ag_min_bytes;
using ::banz::dsv41::roce_ksob_rs_ag_on;
using ::banz::dsv41::roce_ksob_single_link_bytes;
using ::banz::dsv41::roce_ksob_slot_bytes;
using ::banz::dsv41::roce_ksob_small_ring128_on;
using ::banz::dsv41::roce_ksob_split_ffn_active;
using ::banz::dsv41::roce_ksob_split_ffn_min_rows;
using ::banz::dsv41::roce_ksob_split_ffn_mode;
using ::banz::dsv41::roce_ksob_tx_stage_max_bytes;
using ::banz::dsv41::roce_ksob_tx_stage_on;
using ::banz::dsv41::roce_ksob_tx_sync_on;
using ::banz::dsv41::roce_ksob_warm_icache_on;
} // namespace banz::dsv41_weights
