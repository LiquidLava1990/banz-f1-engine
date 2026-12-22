// SPDX-License-Identifier: Apache-2.0
#pragma once
// Native Unbroken-Chain Direct-SCAL Decode Engine for DeepSeek V4.1 1214
// (`tools/banz_dsv41_direct_decode.hpp`).
//
// Controls (opt-in; default OFF so existing serving & parity paths are untouched):
//   - BANZ_DSV41_DIRECT_DECODE          : Master opt-in ("0" default, "1" enables direct decode).
//   - BANZ_DSV41_DIRECT_DECODE_MAX_ROWS : Max padded row bucket eligible for direct decode
//                                         (default 96; clamped to [6 .. 96]).
//   - BANZ_DSV41_DIRECT_DECODE_AR_DRAIN : "1" restores the host drain ahead of every RoCE AllReduce
//                                         (default "0": the collective fences itself behind in-flight chains).
//
// Supported row buckets: {6, 8, 12, 16, 24, 48, 64, 72, 96} (bounded by BANZ_DSV41_DIRECT_DECODE_MAX_ROWS).
//
// Architecture:
//   1. Zero-D2H / Zero-H2D Direct-PCIe Fast-AR for rows <= 8 (`DirectPcieFastAr`):
//      - Final Attention TPC kernel (`banz_dsv4_dec_dq_pcie_send_bf16`) and final RMW-MoE
//        epilogue (`banz_dsv4_dec_rmw_2op_f8` Mode 2) write BF16 partials directly into
//        PCIe-mapped host RAM (`fast_ar_send_va`), avoiding any PDMA D2H copy.
//      - Host waits once on the unbroken chain completion, runs a 4-thread lock-free
//        AVX-512/AVX2 canonical rank-order BF16 RTNE sum `(((r0 + r1) + r2) + r3)` into
//        shared `recv_buf`, and the consumer TPC kernel (`banz_dsv4_dec_hc_fused_fp8`)
//        reads directly from `fast_ar_recv_va`, avoiding any PDMA H2D copy.
//      - For rows >= 24 (`b=24..96`), dispatches directly through `banz-f1`'s 900G
//        `RoceKsobCollective` BF16 AllReduce while keeping 1 unbroken Attention chain
//        and 1 unbroken FFN-prep + 1 unbroken RMW-MoE chain per layer.
//   2. One Pre-Compiled Unbroken `PreparedChain` per Layer for Attention (`attn_chains_[40]`):
//      - Packs all 17 attention ops (`hc_fused -> bf16_to_f8_row M3 -> qkv_a || hc_proj -> attn_glue M0 -> q_b ->
//        attn_glue M1 -> mla_qk (BF16) -> dq_pcie_send M1 (4-head SRAM Softmax) -> mla_pv (BF16) ->
//        mla_pv_oq -> o_a -> bf16_to_f8_row M1 -> bf16_to_f8_row M3 -> o_b || mhc_sinkhorn ->
//        dq_pcie_send M0`) into ONE Hardware-SOB chain with explicit 24-SOB dependencies
//        (`kChainOpExplicitSobSlots`), zero StepExecutor barriers, and zero host breaks.
//      - Dynamic per-step KV slot VAs and destination VAs are updated in-place in < 0.2 us/layer
//        via pre-recorded byte offsets into PCIe-mapped Host-ECB.
//   3. One Unbroken `ffn_prep` Chain + Zero-Compile Host-ECB Patched 45 MiB SRAM RMW-MoE:
//      - `ffn_prep` executes `hc_fused -> bf16_to_f8_row M3 -> router + shared_up + hc_proj -> shared_mid_f8 +
//        shared_down || router_f32 -> dec_route_rmw_i32 || mhc_sinkhorn`, writing 4-byte `n_used`
//        directly over PCIe to `host_n_used_ptr` while `shared_down` + `mhc_sinkhorn` continue async.
//      - Host spins on `*host_n_used_ptr` with zero GPU drain, patches the pre-compiled exact-K
//        45 MiB SRAM RMW-MoE Host-ECB (`cap=8` for `b=6..8`; lossless 2-tier `cap=8` + `cap=32` for
//        `b=24..96`) in < 10 us, and submits it on force-ordered `compute0`; Mode 2 epilogue adds rescaled
//        `shared_down` directly in-pass and zeroes `comm_acc_f32` for the next layer.
//      - Consecutive full-size chunks of one layer run from a ring of Host-ECB copies, so no chunk
//        ever re-patches an image a pending launch still reads and no mid-layer host drain is needed.
//        Ring copies enter warm (no I-cache invalidate): the chunk before them ran the same single
//        kernel on every TPC engine, which is the only handoff a chain-wide warm entry is proven for.
//   4. Proven Silicon Invariants Enforced by Construction:
//      - MME attention QK and PV descriptors strictly use BF16 inputs (never FP8).
//      - Both Attention+FFN-prep and 4-Slot 45 MiB RMW-MoE SRAM layouts are verified <= 47 MiB
//        and pairwise non-overlapping (`rmw_slot[1] == rmw_slot[0] + I * H` contiguous).
//      - Fail-closed fallback on any unsupported bucket, missing kernel/weight, MTP/tree-meta
//        step, world != 4, or disabled env toggle.

#include "banz/hw_direct_scal.hpp"
#include "banz/scal_packets.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

#if defined(__linux__)
#include <dlfcn.h>
#endif

namespace banz::dsv41 {

// ============================================================================
// 1. Constants, Env Controls & Model Topology
// ============================================================================

inline constexpr uint32_t kDirectDecodeWorldSize          = 4u;
inline constexpr uint32_t kDirectDecodeNumLayers          = 40u;
inline constexpr uint32_t kDirectDecodeDefaultMaxRows     = 96u;
inline constexpr uint32_t kDirectDecodeMinRows            = 6u;
inline constexpr uint32_t kDirectDecodeMaxRowsCap         = 96u;
inline constexpr uint32_t kDirectDecodeFastArMaxRows      = 8u;
inline constexpr uint32_t kDirectDecodeCapSmall           = 8u;
inline constexpr uint32_t kDirectDecodeCapLarge           = 32u;
inline constexpr uint32_t kDirectDecodeMaxExactKSmall     = 22u; // Single-chain exact-K ceiling for b=6..8
inline constexpr uint32_t kDirectDecodeMaxExactKLarge     = 8u;  // Single-chain exact-K ceiling for cap=32 tier
inline constexpr uint32_t kDirectDecodeMaxM8Slots         = 96u;
inline constexpr uint32_t kDirectDecodeMaxM32Slots        = 96u;
inline constexpr uint32_t kDirectDecodeTwoTierMinRows     = 24u; // Row buckets routed through the cap=8 + cap=32 tiers
inline constexpr uint32_t kDirectDecodeRouteFlagTwoTier   = 64u; // `ROUTE_FLAG_TWO_TIER` of `banz_dsv4_dec_route_rmw_i32`
inline constexpr uint32_t kDirectDecodeRouteAbiTwoTier    = 0x52543254u; // `ROUTE_ABI_TWO_TIER`: third published word
inline constexpr uint32_t kDirectDecodeDefaultTpcCores    = 24u;
inline constexpr uint32_t kDirectDecodeMaxAttnOpsStandard = 17u;
inline constexpr uint64_t kDirectDecodeSramAlignBytes     = 256ULL;
inline constexpr uint64_t kDirectDecodeSramReservedBottom = 256ULL * 1024ULL;       // 256 KiB SCAL bottom guard
inline constexpr uint64_t kDirectDecodeMaxSramBytes       = 47ULL * 1024ULL * 1024ULL; // 47 MiB strict cap
inline constexpr uint64_t kDirectDecodeG2TotalSramBytes   = 50329600ULL;            // Live Gaudi 2 usable SRAM
inline constexpr uint32_t kDirectDecodeInvalidOffset      = 0xFFFFFFFFu;
inline constexpr uint32_t kDirectDecodePendingNUsed       = 0xFFFFFFFFu;

inline constexpr std::array<uint32_t, 9> kDirectDecodeSupportedBuckets = {
    6u, 8u, 12u, 16u, 24u, 48u, 64u, 72u, 96u
};

// Real decode TPC kernel symbols (verified present in `kernels/src/` & `tpc_elfs/`).
struct DirectDecodeKernelNames {
    // 6 fused <32 KiB decode ELFs
    static constexpr const char* kHcFusedFp8       = "banz_dsv4_dec_hc_fused_fp8";
    static constexpr const char* kAttnGlueBf16     = "banz_dsv4_dec_attn_glue_bf16";
    static constexpr const char* kDqPcieSendBf16   = "banz_dsv4_dec_dq_pcie_send_bf16";
    // Mode 1 of `banz_dsv4_dec_dq_pcie_send_bf16` implements 4-head interleaved SRAM MLA Softmax + inv_l.
    static constexpr const char* kSoftmaxSramBf16  = kDqPcieSendBf16;
    static constexpr const char* kMlaPvOqBf16      = "banz_dsv4_dec_mla_pv_oq_bf16";
    static constexpr const char* kRouteRmwI32      = "banz_dsv4_dec_route_rmw_i32";
    static constexpr const char* kRmw2OpF8         = "banz_dsv4_dec_rmw_2op_f8";
    // 4 resident core ELFs
    static constexpr const char* kBf16ToF8Row      = "banz_dsv4_bf16_to_f8_row";
    static constexpr const char* kHcSinkhornF32    = "mhc_sinkhorn_f32";
    static constexpr const char* kSharedMidF8      = "banz_dsv4_shared_mid_f8";
    static constexpr const char* kRouterF32        = "banz_dsv4_router_f32";
    // 3 optional auxiliary ELFs (KV-source compression, Engram & live paged-attention O-quant)
    static constexpr const char* kCsaPoolF32       = "banz_dsv41_csa_pool_f32";
    static constexpr const char* kKvWriteBf16      = "banz_dsv41_kv_write_bf16";
    static constexpr const char* kEngramGateBf16   = "banz_dsv4_engram_gate_bf16";
    static constexpr const char* kKvPrepFusedBf16  = "banz_dsv4_kv_prep_fused_bf16";
    // 3 optional floor-cut ELFs (the StepExecutor's collapse kernel and its on-card Vector-MoE pair)
    static constexpr const char* kHcNormQ32Bf16       = "banz_dsv4_hc_norm_q32_bf16";
    static constexpr const char* kMoeActivePlanI32    = "banz_dsv4_moe_active_plan_i32";
    static constexpr const char* kVmoeF8              = "banz_dsv4_mxfp4_vmoe_f8";
    // 4 optional batched MME paged-attention ELFs (`BANZ_DSV41_DD_MME_ATTN=1`, rows in {6,8,24,48,64,72,96})
    static constexpr const char* kKvGatherBf16        = "banz_dsv4_kv_gather_bf16";
    static constexpr const char* kMmeDsaSoftmaxBf16   = "banz_mme_dsa_softmax_bf16";
    static constexpr const char* kMmePrefillFlashSink = "banz_mme_prefill_flash_sink_bf16";
    static constexpr const char* kDdKvKeylist         = "banz_dsv4_dd_kv_keylist";
    // 4 optional TP4 SRAM Ping-Pong MoE + Device QMAN ELFs (`BANZ_DSV41_DD_TP4_PINGPONG=1`, rows <= 6)
    static constexpr const char* kTp4SramPackQman     = "banz_dsv4_tp4_sram_pack_qman";
    static constexpr const char* kTp4DeqBatchedF8     = "banz_dsv4_mxfp4_deq_tp4_batched_f8";
    static constexpr const char* kTp4SramSwigluF8     = "banz_dsv4_sram_swiglu_f8";
    static constexpr const char* kTp4MmeReduceF8      = "banz_dsv4_mxfp4_mme_reduce_f8";
    // Optional TP4 shared-expert boot slicer (`BANZ_DSV41_DD_SHARED_TP4=1`) + VMoE A2 split ELFs (`BANZ_DSV41_DD_VMOE_A2=1`)
    static constexpr const char* kSliceSharedTp4      = "banz_dsv4_slice_shared_tp4";
    static constexpr const char* kRepackVmoeA2        = "banz_dsv4_mxfp4_repack_a2";
    static constexpr const char* kUnpackSramF8A2      = "banz_dsv4_mxfp4_unpack_sram_f8_a2";
    static constexpr const char* kVmoeA2M0            = "banz_dsv4_mxfp4_vmoe_a2_m0";
    static constexpr const char* kVmoeA2M1            = "banz_dsv4_mxfp4_vmoe_a2_m1";
    // Optional fused adjacent-serial TPC kernels (`BANZ_DSV41_FUSED_TPC_OPS=1`)
    static constexpr const char* kHcStageQ32Bf16      = "banz_dsv4_dec_hc_stage_q32_bf16";
    static constexpr const char* kDqSinkhornBf16      = "banz_dsv4_dec_dq_sinkhorn_bf16";
};

inline constexpr uint64_t dd_align_up(uint64_t v, uint64_t align) noexcept {
    return (align == 0ULL) ? v : ((v + align - 1ULL) & ~(align - 1ULL));
}

// Route sets: `banz_dsv4_dec_route_rmw_i32` takes at most 128 local experts a launch. An EP4 rank plans its 96
// experts as one set. A TP4-sharded rank holds all 384 and plans them as 4 contiguous sets of 96, each with tile
// tables and published counts of its own: set g's tables sit g table sizes past set 0's, its counts g x 16 B on.
inline constexpr uint32_t kDirectDecodeMaxRouteSets       = 4u;
inline constexpr uint64_t kDirectDecodeRouteSetCountBytes = 16ULL;

inline constexpr uint64_t dd_route_meta_table_bytes(uint32_t cap, uint32_t slots) noexcept {
    return dd_align_up(uint64_t(cap + 1u) * slots * 4ULL, 256ULL); // I32 [cap + 1, slots]
}
inline constexpr uint64_t dd_route_w_table_bytes(uint32_t cap, uint32_t slots) noexcept {
    return dd_align_up(uint64_t(cap) * slots * 4ULL, 256ULL); // FP32 [cap, slots]
}

inline constexpr uint32_t dd_ceil_div(uint32_t a, uint32_t b) noexcept {
    return (b == 0u) ? 0u : ((a + b - 1u) / b);
}

inline uint32_t dd_f32_bits(float v) noexcept {
    uint32_t u = 0u;
    std::memcpy(&u, &v, sizeof(u));
    return u;
}

// Opt-in toggle: `BANZ_DSV41_DIRECT_DECODE=1` (default OFF = 0).
inline bool direct_decode_on() noexcept {
    const char* v = std::getenv("BANZ_DSV41_DIRECT_DECODE");
    return v != nullptr && std::strcmp(v, "1") == 0;
}

// Maximum row bucket handled by direct decode (`BANZ_DSV41_DIRECT_DECODE_MAX_ROWS`, default 96).
inline uint32_t direct_decode_max_rows() noexcept {
    const char* v = std::getenv("BANZ_DSV41_DIRECT_DECODE_MAX_ROWS");
    if (v == nullptr || v[0] == '\0' || v[0] < '0' || v[0] > '9') {
        return kDirectDecodeDefaultMaxRows;
    }
    char* endp = nullptr;
    const unsigned long parsed = std::strtoul(v, &endp, 10);
    if (endp == v || *endp != '\0') return kDirectDecodeDefaultMaxRows;
    if (parsed < kDirectDecodeMinRows) return kDirectDecodeMinRows;
    if (parsed > kDirectDecodeMaxRowsCap) return kDirectDecodeMaxRowsCap;
    return static_cast<uint32_t>(parsed);
}

inline constexpr bool is_direct_decode_bucket(uint32_t rows,
                                              uint32_t max_rows = kDirectDecodeDefaultMaxRows) noexcept {
    if (rows == 0u || rows > max_rows) return false;
    for (uint32_t b : kDirectDecodeSupportedBuckets) {
        if (b == rows) return true;
    }
    return false;
}

// Opt-in toggle for direct TPC PCIe I/O (`BANZ_DSV41_DIRECT_DECODE_PCIE_IO=1`).
// Default OFF (0) on live silicon: keeps ALL TPC reads/writes strictly in HBM/SRAM, using
// battle-proven HBM-to-HBM Direct-RoCE and PDMA D2H to prevent VT-d DMAR faults on HL-225.
inline bool direct_decode_pcie_tpc_io_on() noexcept {
    const char* v = std::getenv("BANZ_DSV41_DIRECT_DECODE_PCIE_IO");
    return v != nullptr && std::strcmp(v, "1") == 0;
}

// Opt-out toggle (`BANZ_DSV41_DIRECT_DECODE_AR_DRAIN=1`): drain every in-flight chain on the host before a
// RoCE AllReduce, as the engine did before the collective's own pre-doorbell ordering was relied on.
inline bool direct_decode_ar_drain_on() noexcept {
    const char* v = std::getenv("BANZ_DSV41_DIRECT_DECODE_AR_DRAIN");
    return v != nullptr && std::strcmp(v, "1") == 0;
}

inline constexpr bool direct_decode_uses_fast_ar(uint32_t rows) noexcept {
    return rows > 0u && rows <= kDirectDecodeFastArMaxRows;
}

// A "0"/"1" bisect flag: `fallback` when unset or anything but a leading '0' or '1'.
inline bool dd_env_flag(const char* name, bool fallback) noexcept {
    const char* v = std::getenv(name);
    if (v == nullptr || (v[0] != '0' && v[0] != '1')) return fallback;
    return v[0] == '1';
}

// ---- Spin-then-park fan-out barrier (the crew's 4-rank decode / verify / MTP hand-off) ----

inline constexpr uint32_t kFanoutSpinDefaultUs = 200u;
inline constexpr uint32_t kFanoutSpinMaxUs     = 5000u;
inline constexpr uint32_t kFanoutPauseBurst    = 32u;  // relax hints between two clock reads

// The spin budget text `v` in microseconds: unset, empty or malformed gives the default, above the cap gives the cap.
inline uint32_t fanout_spin_us_parse(const char* v) noexcept {
    if (v == nullptr || v[0] < '0' || v[0] > '9') return kFanoutSpinDefaultUs;
    char*               endp   = nullptr;
    const unsigned long parsed = std::strtoul(v, &endp, 10);
    if (endp == v || *endp != '\0') return kFanoutSpinDefaultUs;
    return parsed > kFanoutSpinMaxUs ? kFanoutSpinMaxUs : static_cast<uint32_t>(parsed);
}

// `BANZ_DSV41_FANOUT_SPIN_US` (default 200, at most 5000; 0 parks at once, the behaviour before the spin).
inline uint32_t fanout_spin_us() noexcept {
    return fanout_spin_us_parse(std::getenv("BANZ_DSV41_FANOUT_SPIN_US"));
}

inline void fanout_cpu_relax() noexcept {
#if defined(__x86_64__) || defined(_M_X64)
    _mm_pause();
#else
    std::this_thread::yield();
#endif
}

// Polls `ready` until it holds or `spin_us` elapse: bursts of relax hints, a yield after each burst once half the
// budget is gone. True when `ready` held before the budget ran out.
template <typename Ready>
inline bool fanout_spin_until(uint32_t spin_us, Ready&& ready) {
    if (ready()) return true;
    if (spin_us == 0u) return false;
    using clk           = std::chrono::steady_clock;
    const auto t0       = clk::now();
    const auto budget   = std::chrono::microseconds(spin_us);
    const auto deadline = t0 + budget;
    const auto half     = t0 + budget / 2;
    for (;;) {
        for (uint32_t k = 0u; k < kFanoutPauseBurst; ++k) {
            if (ready()) return true;
            fanout_cpu_relax();
        }
        const auto now = clk::now();
        if (now >= deadline) return ready();
        if (now >= half) std::this_thread::yield();
    }
}

// Spin-then-park on state the caller's mutex guards. `hint_ready` reads a lock-free mirror of that state and runs
// with the mutex released; `locked_ready` is the condvar predicate. The park is the plain predicate wait, so a
// notify that lands between the spin and the park is never lost.
template <typename HintReady, typename LockedReady>
inline void fanout_spin_then_park(std::unique_lock<std::mutex>& lock, std::condition_variable& cv, uint32_t spin_us,
                                  HintReady&& hint_ready, LockedReady&& locked_ready) {
    if (spin_us > 0u && !locked_ready()) {
        lock.unlock();
        (void)fanout_spin_until(spin_us, hint_ready);
        lock.lock();
    }
    cv.wait(lock, locked_ready);
}

// One crew's fan-out barrier: the leader posts a work generation, each of `world` workers takes every generation
// once and reports it. Every method runs with the crew's mutex held (the waits release it while they spin or park).
template <typename Work>
class FanoutBarrier {
public:
    FanoutBarrier(uint32_t world, uint32_t spin_us) noexcept : world_(world), spin_us_(spin_us) {}

    uint32_t spin_us() const noexcept { return spin_us_; }
    uint64_t serial() const noexcept { return serial_; }
    uint32_t done() const noexcept { return done_; }

    // Leader: publishes `w` as the next generation. `reset_done` starts a new count of reports (a stop order
    // keeps the count, so a leader still waiting on the last generation is not stranded).
    void post(const Work& w, bool reset_done = true) {
        work_ = w;
        if (reset_done) set_done(0u);
        ++serial_;
        serial_hint_.store(serial_, std::memory_order_release);
        work_cv_.notify_all();
    }

    // Leader: returns once every worker reported.
    void wait_all_done(std::unique_lock<std::mutex>& lock) {
        fanout_spin_then_park(
            lock, done_cv_, spin_us_,
            [this] { return done_hint_.load(std::memory_order_acquire) == world_; },
            [this] { return done_ == world_; });
    }

    // Worker: blocks until a generation after `seen`, then takes that generation's work.
    void wait_work(std::unique_lock<std::mutex>& lock, uint64_t& seen, Work& w) {
        fanout_spin_then_park(
            lock, work_cv_, spin_us_,
            [this, &seen] { return serial_hint_.load(std::memory_order_acquire) != seen; },
            [this, &seen] { return serial_ != seen; });
        seen = serial_;
        w    = work_;
    }

    // Worker: counts one report and wakes the leader.
    void report_done() {
        set_done(done_ + 1u);
        done_cv_.notify_all();
    }

private:
    void set_done(uint32_t n) noexcept {
        done_ = n;
        done_hint_.store(n, std::memory_order_release);
    }

    uint32_t                world_;
    uint32_t                spin_us_;
    Work                    work_{};
    uint64_t                serial_ = 0u;
    uint32_t                done_   = 0u;
    std::atomic<uint64_t>   serial_hint_{0u};
    std::atomic<uint32_t>   done_hint_{0u};
    std::condition_variable work_cv_, done_cv_;
};

struct DirectDecodeConfig {
    bool     enabled            = false;
    uint32_t max_rows           = kDirectDecodeDefaultMaxRows;
    bool     inline_hc_small_b  = true;  // Inline hc_proj MME + sinkhorn for rows <= 8
    bool     inline_hc_large_b  = true;  // Inline hc_proj MME + sinkhorn for rows >= 24
    bool     dual_tile_comp_kv  = false; // Optional split window(256)+comp(512) MME tiles
    bool     use_3op_rmw_moe    = true;  // 3-OP overlapped 4-slot SRAM RMW-MoE schedule
    bool     use_host_ecb       = true;  // Patch pre-compiled Host-ECB in place (<10 us)
    bool     use_pcie_tpc_io    = false; // Strictly device HBM by default; opt-in only via BANZ_DSV41_DIRECT_DECODE_PCIE_IO=1
    bool     drain_before_roce_ar = false; // Host drain ahead of every RoCE AllReduce (BANZ_DSV41_DIRECT_DECODE_AR_DRAIN=1)
    // Floor cuts, each with a "0" bisect flag:
    bool     shared_rank0_only  = true;  // BANZ_DSV41_DD_SHARED_R0_ONLY: ranks 1..3 skip the shared expert they never add
    bool     shared_tp4         = false; // BANZ_DSV41_DD_SHARED_TP4: shard shared expert TP4 (I/4=576/rank, 0 extra AR)
    bool     attn_compact       = true;  // BANZ_DSV41_DD_ATTN_COMPACT: collapse + norm + per-32 FP8 quant in one launch
    bool     inline_vmoe        = false; // BANZ_DSV41_DD_VMOE: rows <= 16 run the routed MoE on card, no route read
    bool     vmoe_a2            = false; // BANZ_DSV41_DD_VMOE_A2: 3-VPU-op A2 split two-ELF VMoE (rows <= 16, boot repack)
    bool     rmw_double_buf     = false; // BANZ_DSV41_DD_4OP_MOE: rows >= 24 double-buffer the w13 SRAM tile
    bool     batched_mme_attn   = false; // BANZ_DSV41_DD_MME_ATTN: rows >= 24 run paged attention via batched MME
    bool     tp4_pingpong       = false; // BANZ_DSV41_DD_TP4_PINGPONG: TP4 SRAM Ping-Pong MoE + Device QMAN (rows <= 6)
    bool     ep4_pingpong       = false; // BANZ_DSV41_DD_EP4_PINGPONG: EP4 SRAM Ping-Pong MoE + Device QMAN (rows <= 6)
    bool     async_ordered_hooks = true; // BANZ_DSV41_DD_ASYNC_HOOKS: elide pre-hook drains when hooks order on compute0
    bool     disjoint_tpc_cores = false; // BANZ_DSV41_DD_DISJOINT_TPC_CORES: spread parallel small-grid TPC ops across disjoint core bands (0, 6, 12, 18)
    bool     smart_cache_inv    = false; // BANZ_DSV41_DD_SMART_CACHE_INV: selective TPC D/L/T cache invalidation (keeps I-cache + first-op rules intact)
    bool     ep4_pp_dyn_skip    = false; // BANZ_DSV41_DD_EP4_PP_DYNAMIC_SKIP: skip empty EP4 Ping-Pong TPC stages via device-patched HBM QMAN triggers
    bool     direct_rx_ar       = false; // BANZ_DSV41_DD_DIRECT_RX_AR: fold 4-rank RoCE kSob BF16 AR into hc_fused_fp8 (0 CCB2 pl_reduce)
    bool     fused_tpc_ops      = false; // BANZ_DSV41_FUSED_TPC_OPS: fuse back-to-back serial TPC ops (default 0)
    bool     fused_tpc_ops_ext  = false; // BANZ_DSV41_FUSED_TPC_OPS_EXT: default for fused_sinkhorn & fused_router_pack
    bool     fused_sinkhorn     = false; // BANZ_DSV41_FUSED_SINKHORN: fuse 80x mhc_sinkhorn into dq_send (K4) & ep4_reduce (K5)
    bool     fused_router_pack  = false; // BANZ_DSV41_FUSED_ROUTER_PACK: fuse 40x router_f32 + ep4_sram_pack_qman (K3)
    bool     late_shared        = false; // BANZ_DSV41_DD_LATE_SHARED: defer rank-0 shared_mid+shared_down after W13 loop (default = fused_tpc_ops)
    bool     single_chain_ar    = false; // BANZ_DSV41_DD_SINGLE_CHAIN_AR: collapse per-layer Attn+AR+FFN+AR into unbroken mega-chain(s)
    uint32_t single_chain_max_layers = kDirectDecodeNumLayers; // BANZ_DSV41_DD_SINGLE_CHAIN_MAX_LAYERS (1..40, default 40)
    uint64_t direct_rx_small_stride_bytes = 65536ULL;  // Contiguous inter-peer RX stride for small_ring128 (64 KiB)
    uint64_t direct_rx_large_stride_bytes = 0ULL;      // Contiguous inter-peer RX stride for large_ring16 (rx_slot_bytes)
    uint64_t direct_rx_max_bytes          = 262144ULL; // Max payload bytes eligible for Direct-RX (keeps b>=48 RS+AG untouched)
    double   chain_timeout_ms   = 5000.0;
    uint64_t fast_ar_spin_limit = 500000000ULL;

    uint64_t direct_rx_stride_for_bytes(uint64_t wire_bytes) const noexcept {
        if (!direct_rx_ar || wire_bytes == 0ULL || wire_bytes > direct_rx_max_bytes) return 0ULL;
        if (direct_rx_small_stride_bytes >= wire_bytes && wire_bytes <= 65536ULL &&
            (direct_rx_small_stride_bytes % sizeof(uint16_t)) == 0ULL) {
            return direct_rx_small_stride_bytes;
        }
        if (direct_rx_large_stride_bytes >= wire_bytes &&
            (direct_rx_large_stride_bytes % sizeof(uint16_t)) == 0ULL) {
            return direct_rx_large_stride_bytes;
        }
        return 0ULL;
    }

    static DirectDecodeConfig from_env() noexcept {
        DirectDecodeConfig c{};
        c.enabled              = direct_decode_on();
        c.max_rows             = direct_decode_max_rows();
        c.use_pcie_tpc_io      = direct_decode_pcie_tpc_io_on();
        c.drain_before_roce_ar = direct_decode_ar_drain_on();
        c.shared_rank0_only    = dd_env_flag("BANZ_DSV41_DD_SHARED_R0_ONLY", true);
        c.shared_tp4           = dd_env_flag("BANZ_DSV41_DD_SHARED_TP4", false);
        c.attn_compact         = dd_env_flag("BANZ_DSV41_DD_ATTN_COMPACT", true);
        c.inline_vmoe          = dd_env_flag("BANZ_DSV41_DD_VMOE", false);
        c.vmoe_a2              = dd_env_flag("BANZ_DSV41_DD_VMOE_A2", false);
        c.rmw_double_buf       = dd_env_flag("BANZ_DSV41_DD_4OP_MOE", false);
        c.batched_mme_attn     = dd_env_flag("BANZ_DSV41_DD_MME_ATTN", false);
        c.tp4_pingpong         = dd_env_flag("BANZ_DSV41_DD_TP4_PINGPONG", false);
        c.ep4_pingpong         = dd_env_flag("BANZ_DSV41_DD_EP4_PINGPONG", false);
        c.async_ordered_hooks  = dd_env_flag("BANZ_DSV41_DD_ASYNC_HOOKS", true);
        c.disjoint_tpc_cores   = dd_env_flag("BANZ_DSV41_DD_DISJOINT_TPC_CORES", false);
        c.smart_cache_inv      = dd_env_flag("BANZ_DSV41_DD_SMART_CACHE_INV", false);
        c.ep4_pp_dyn_skip      = dd_env_flag("BANZ_DSV41_DD_EP4_PP_DYNAMIC_SKIP", false);
        c.direct_rx_ar         = dd_env_flag("BANZ_DSV41_DD_DIRECT_RX_AR", false);
        c.fused_tpc_ops        = dd_env_flag("BANZ_DSV41_FUSED_TPC_OPS", false);
        c.fused_tpc_ops_ext    = dd_env_flag("BANZ_DSV41_FUSED_TPC_OPS_EXT", c.fused_tpc_ops);
        const bool ext_def     = c.fused_tpc_ops && c.fused_tpc_ops_ext;
        c.fused_sinkhorn       = dd_env_flag("BANZ_DSV41_FUSED_SINKHORN", ext_def);
        c.fused_router_pack    = dd_env_flag("BANZ_DSV41_FUSED_ROUTER_PACK", ext_def);
        c.late_shared          = dd_env_flag("BANZ_DSV41_DD_LATE_SHARED", c.fused_tpc_ops);
        c.single_chain_ar      = dd_env_flag("BANZ_DSV41_DD_SINGLE_CHAIN_AR", false);
        if (const char* mv = std::getenv("BANZ_DSV41_DD_SINGLE_CHAIN_MAX_LAYERS");
            mv != nullptr && mv[0] >= '1' && mv[0] <= '9') {
            char* end = nullptr;
            const unsigned long parsed = std::strtoul(mv, &end, 10);
            if (end != mv && *end == '\0' && parsed >= 1ul && parsed <= kDirectDecodeNumLayers) {
                c.single_chain_max_layers = static_cast<uint32_t>(parsed);
            }
        }
        return c;
    }
};

// DeepSeek V4.1 1214 authoritative dimensions (TP4 / EP4).
struct DirectDecodeDims {
    uint32_t num_layers         = kDirectDecodeNumLayers;
    uint32_t hidden_size        = 5120u;
    uint32_t hc_mult            = 4u;
    uint32_t world_size         = kDirectDecodeWorldSize;
    uint32_t num_local_heads    = 16u;
    uint32_t head_dim           = 512u;
    uint32_t q_lora_rank        = 1280u;
    uint32_t kv_lora_rank       = 512u;
    uint32_t qa_kv_dim          = 1792u; // q_lora_rank + kv_lora_rank
    uint32_t qb_dim             = 8192u; // num_local_heads * head_dim
    uint32_t idx_q_dim          = 1024u;
    uint32_t idx_head_dim       = 128u;
    uint32_t o_local_groups     = 2u;
    uint32_t o_group_in         = 4096u; // 8 heads * 512
    uint32_t o_lora_rank        = 1024u;
    uint32_t wob_in             = 2048u; // o_local_groups * o_lora_rank
    uint32_t shared_inter       = 2304u; // Full shared expert intermediate (gate+up = 4608)
    bool     shared_tp_sharded  = false; // true => TP4-sharded shared expert (`rank_shared_inter() = 576`, all 4 ranks add)
    uint32_t moe_inter          = 2304u; // Routed expert I = 2304, the whole expert (11.25 MiB FP8 per matrix)
    uint32_t num_routed_experts = 384u;
    uint32_t local_experts      = 96u;   // 384 / 4: the experts of one route set
    // A TP4-sharded MoE pack (`tp4_shard_576_contig_w13`): the rank holds all 384 experts, each at 1 / world of
    // the intermediate (576), instead of 96 whole ones. `moe_inter` stays the whole expert's width.
    bool     moe_tp_sharded     = false;
    uint32_t topk               = 6u;    // DeepSeek V4.1 1214 num_experts_per_tok = 6
    uint32_t rope_dim           = 64u;
    uint32_t kv_ring            = 128u;
    uint32_t kv_slots           = 1u;
    uint32_t window_buf_cap     = 256u;  // MME window tile width (BF16)
    uint32_t comp_tile_w        = 512u;  // MME compressed tile width (BF16)
    uint32_t max_rope_seq       = 131072u;
    float    rms_norm_eps       = 1.0e-20f;
    float    hc_rms_eps         = 1.0e-20f;
    float    hc_pre_eps         = 1.0e-6f;
    float    hc_sinkhorn_eps    = 1.0e-6f;
    float    hc_post_mult       = 2.0f;
    uint32_t hc_sinkhorn_iters  = 20u;
    float    softmax_scale      = 0.044194173824159216f; // 1 / sqrt(512)
    float    swiglu_limit       = 10.0f;
    float    gate_temp          = 1.0f;
    float    route_scale        = 1.5f;

    // Intermediate width this rank holds of the shared expert: 2304 (replicated) or 576 (TP4-sharded).
    constexpr uint32_t rank_shared_inter() const noexcept {
        return shared_tp_sharded ? shared_inter / std::max(1u, world_size) : shared_inter;
    }
    // Intermediate width this rank holds of a routed expert: 2304 (EP4) or 576 (TP4-sharded).
    constexpr uint32_t rank_moe_inter() const noexcept {
        return moe_tp_sharded ? moe_inter / std::max(1u, world_size) : moe_inter;
    }
    // Routed experts this rank holds: 96 (EP4, `e % world == rank`) or all 384 (TP4-sharded, local id == e).
    constexpr uint32_t rank_experts() const noexcept { return moe_tp_sharded ? num_routed_experts : local_experts; }
    // Global id of the rank's local expert `l`: `world * l + rank` (EP4) or `l` itself (TP4-sharded).
    constexpr uint32_t expert_id(uint32_t rank, uint32_t l) const noexcept {
        return moe_tp_sharded ? l : world_size * l + rank;
    }
    // Route sets of `local_experts` the rank plans them in: 1 (EP4) or 4 (TP4-sharded).
    constexpr uint32_t route_sets() const noexcept {
        return moe_tp_sharded ? rank_experts() / std::max(1u, local_experts) : 1u;
    }
    // Ranks whose partial of an expert the FFN AllReduce sums: 1 (EP4, the owner) or `world` (TP4-sharded slices).
    constexpr uint32_t ranks_per_expert() const noexcept { return moe_tp_sharded ? world_size : 1u; }
    constexpr bool     moe_inter_tail64() const noexcept { return (rank_moe_inter() % 256u) == 64u; }

    constexpr uint64_t rmw_matrix_bytes() const noexcept {
        return static_cast<uint64_t>(rank_moe_inter()) * static_cast<uint64_t>(hidden_size);
    }
};

// DeepSeek V4.1 1214 layer topology helpers.
struct DirectDecodeTopology {
    static constexpr bool is_engram_layer(uint32_t layer) noexcept {
        return layer == 1u || layer == 14u;
    }
    static constexpr bool is_target_tap_layer(uint32_t layer) noexcept {
        return layer == 37u || layer == 38u || layer == 39u;
    }
    static constexpr bool is_kv_source(uint32_t layer) noexcept {
        return layer == 2u || layer == 8u || layer == 14u || layer == 20u;
    }
    static constexpr bool is_index_source(uint32_t layer) noexcept {
        return layer == 2u || layer == 8u || layer == 14u || layer == 20u ||
               layer == 24u || layer == 28u || layer == 32u || layer == 36u;
    }
    static constexpr uint32_t compress_ratio(uint32_t layer) noexcept {
        if (layer < 2u) return 0u;
        if (layer < 20u) return 2u;
        return 1u;
    }
    static constexpr int32_t kv_pool_index(uint32_t layer) noexcept {
        if (layer < 2u) return -1;
        if (layer < 8u) return 0;
        if (layer < 14u) return 1;
        if (layer < 20u) return 2;
        return 3;
    }
    static constexpr bool can_fuse_post_ffn(uint32_t layer) noexcept {
        return layer >= 2u && !is_engram_layer(layer);
    }
};

// ============================================================================
// 2. Header-Only Gaudi 2 TPC Tensor Helpers (Zero Link Dependencies)
// ============================================================================

inline ::ge::BlockTpcTensor dd_make_tpc_tensor_1d(uint64_t dev_va,
                                                  ::ge::TpcTensorDataType dt,
                                                  uint32_t dim0_size,
                                                  bool bypass_l0 = false) noexcept {
    ::ge::BlockTpcTensor t{};
    t.base_addr_low  = static_cast<uint32_t>(dev_va & 0xFFFFFFFFULL);
    t.base_addr_high = static_cast<uint32_t>(dev_va >> 32u);
    t.tensor_config  = (static_cast<uint32_t>(dt) & 0xFu) | (0x1Fu << 8u) |
                       (bypass_l0 ? (1u << 25u) : 0u);
    t.dim_0_size     = std::max(1u, dim0_size);
    t.dim_0_stride   = 1u;
    t.dim_1_size     = 1u;
    t.dim_1_stride   = t.dim_0_size;
    t.dim_2_size     = 1u;
    t.dim_3_size     = 1u;
    t.dim_4_size     = 1u;
    return t;
}

inline ::ge::BlockTpcTensor dd_make_tpc_tensor_2d(uint64_t dev_va,
                                                  ::ge::TpcTensorDataType dt,
                                                  uint32_t dim0_size,
                                                  uint32_t dim1_size,
                                                  bool bypass_l0 = false) noexcept {
    ::ge::BlockTpcTensor t = dd_make_tpc_tensor_1d(dev_va, dt, dim0_size, bypass_l0);
    const uint32_t d1      = std::max(1u, dim1_size);
    const uint32_t last_d  = (d1 > 1u) ? 1u : 0u;
    t.tensor_config        = (static_cast<uint32_t>(dt) & 0xFu) | (0x1Fu << 8u) |
                             (last_d << 16u) | (bypass_l0 ? (1u << 25u) : 0u);
    t.dim_1_size           = d1;
    t.dim_1_stride         = t.dim_0_size;
    return t;
}

inline ::ge::BlockTpcTensor dd_make_tpc_tensor_3d(uint64_t dev_va,
                                                  ::ge::TpcTensorDataType dt,
                                                  uint32_t dim0_size,
                                                  uint32_t dim1_size,
                                                  uint32_t dim2_size,
                                                  bool bypass_l0 = false) noexcept {
    ::ge::BlockTpcTensor t = dd_make_tpc_tensor_2d(dev_va, dt, dim0_size, dim1_size, bypass_l0);
    const uint32_t d2      = std::max(1u, dim2_size);
    const uint32_t last_d  = (d2 > 1u) ? 2u : ((t.dim_1_size > 1u) ? 1u : 0u);
    t.tensor_config        = (static_cast<uint32_t>(dt) & 0xFu) | (0x1Fu << 8u) |
                             (last_d << 16u) | (bypass_l0 ? (1u << 25u) : 0u);
    t.dim_2_size           = d2;
    t.dim_2_stride         = t.dim_0_size * t.dim_1_size;
    return t;
}

inline ::ge::BlockTpcTensor dd_make_tpc_tensor_4d(uint64_t dev_va,
                                                  ::ge::TpcTensorDataType dt,
                                                  uint32_t dim0_size,
                                                  uint32_t dim1_size,
                                                  uint32_t dim2_size,
                                                  uint32_t dim3_size,
                                                  bool bypass_l0 = false) noexcept {
    ::ge::BlockTpcTensor t = dd_make_tpc_tensor_3d(dev_va, dt, dim0_size, dim1_size, dim2_size, bypass_l0);
    const uint32_t d3      = std::max(1u, dim3_size);
    const uint32_t last_d  = (d3 > 1u) ? 3u : ((t.dim_2_size > 1u) ? 2u : ((t.dim_1_size > 1u) ? 1u : 0u));
    t.tensor_config        = (static_cast<uint32_t>(dt) & 0xFu) | (0x1Fu << 8u) |
                             (last_d << 16u) | (bypass_l0 ? (1u << 25u) : 0u);
    t.dim_3_size           = d3;
    t.dim_3_stride         = t.dim_0_size * t.dim_1_size * t.dim_2_size;
    return t;
}

inline ::ge::BlockTpcTensor dd_make_tpc_tensor_2d_strided(uint64_t dev_va,
                                                          ::ge::TpcTensorDataType dt,
                                                          uint32_t dim0_size,
                                                          uint32_t dim1_size,
                                                          uint32_t dim1_stride,
                                                          bool bypass_l0 = false) noexcept {
    ::ge::BlockTpcTensor t = dd_make_tpc_tensor_2d(dev_va, dt, dim0_size, dim1_size, bypass_l0);
    t.dim_1_stride         = std::max(t.dim_0_size, dim1_stride);
    return t;
}

inline ::ge::BlockTpcTensor dd_make_tpc_tensor_3d_strided(uint64_t dev_va,
                                                          ::ge::TpcTensorDataType dt,
                                                          uint32_t dim0_size,
                                                          uint32_t dim1_size,
                                                          uint32_t dim1_stride,
                                                          uint32_t dim2_size,
                                                          uint32_t dim2_stride,
                                                          bool bypass_l0 = false) noexcept {
    ::ge::BlockTpcTensor t = dd_make_tpc_tensor_3d(dev_va, dt, dim0_size, dim1_size, dim2_size, bypass_l0);
    t.dim_1_stride         = std::max(1u, dim1_stride);
    t.dim_2_stride         = std::max(1u, dim2_stride);
    return t;
}

// A 4D view with explicit element strides of dims 1..3 (the runners' `tensor_4d_strided` encoding).
inline ::ge::BlockTpcTensor dd_make_tpc_tensor_4d_strided(uint64_t dev_va,
                                                          ::ge::TpcTensorDataType dt,
                                                          uint32_t dim0_size,
                                                          uint32_t dim1_size,
                                                          uint32_t dim2_size,
                                                          uint32_t dim3_size,
                                                          uint32_t dim1_stride,
                                                          uint32_t dim2_stride,
                                                          uint32_t dim3_stride,
                                                          bool bypass_l0 = false) noexcept {
    ::ge::BlockTpcTensor t =
        dd_make_tpc_tensor_4d(dev_va, dt, dim0_size, dim1_size, dim2_size, dim3_size, bypass_l0);
    t.dim_1_stride = std::max(1u, dim1_stride);
    t.dim_2_stride = std::max(1u, dim2_stride);
    t.dim_3_stride = std::max(1u, dim3_stride);
    return t;
}

inline uint64_t dd_tensor_va(const ::ge::BlockTpcTensor& t) noexcept {
    return static_cast<uint64_t>(t.base_addr_low) | (static_cast<uint64_t>(t.base_addr_high) << 32u);
}

inline constexpr uint32_t dd_align_up_64(uint32_t v) noexcept {
    return (v + 63u) & ~63u;
}

inline uint32_t dd_active_tpcs(uint32_t items, uint32_t max_tpcs = kDirectDecodeDefaultTpcCores) noexcept {
    return std::max(1u, std::min(items, max_tpcs));
}

// ============================================================================
// 3. Strictly Validated <= 47 MiB Gaudi 2 SRAM Layouts
// ============================================================================

struct SramRegion {
    const char* name  = "";
    uint64_t    addr  = 0ULL;
    uint64_t    bytes = 0ULL;
};

class SramArenaBuilder {
public:
    SramArenaBuilder(uint64_t usable_base, uint64_t budget_bytes) noexcept
        : base_(dd_align_up(usable_base, kDirectDecodeSramAlignBytes)),
          cursor_(base_),
          limit_(base_ + budget_bytes) {}

    uint64_t alloc(const char* name, uint64_t raw_bytes, uint64_t align = kDirectDecodeSramAlignBytes) {
        const uint64_t a     = std::max<uint64_t>(align, kDirectDecodeSramAlignBytes);
        const uint64_t start = dd_align_up(cursor_, a);
        const uint64_t sz    = dd_align_up(std::max<uint64_t>(raw_bytes, 1ULL), kDirectDecodeSramAlignBytes);
        if (start < base_ || start + sz > limit_) {
            overflow_      = true;
            overflow_name_ = name;
            return 0ULL;
        }
        regions_.push_back(SramRegion{name, start, sz});
        cursor_ = start + sz;
        return start;
    }

    bool     overflow() const noexcept { return overflow_; }
    uint64_t base() const noexcept { return base_; }
    uint64_t used_bytes() const noexcept { return cursor_ - base_; }
    uint64_t limit_bytes() const noexcept { return limit_ - base_; }
    const std::vector<SramRegion>& regions() const noexcept { return regions_; }

    bool validate(std::string* err = nullptr) const {
        if (overflow_) {
            if (err != nullptr) {
                *err = std::string("SRAM arena overflow allocating ") + overflow_name_;
            }
            return false;
        }
        if (used_bytes() > limit_bytes()) {
            if (err != nullptr) *err = "SRAM arena exceeds configured budget";
            return false;
        }
        for (size_t i = 0u; i < regions_.size(); ++i) {
            const SramRegion& a = regions_[i];
            if (a.bytes == 0ULL || (a.addr & (kDirectDecodeSramAlignBytes - 1ULL)) != 0ULL) {
                if (err != nullptr) *err = std::string("Unaligned or empty SRAM region: ") + a.name;
                return false;
            }
            if (a.addr < base_ || a.addr + a.bytes > limit_) {
                if (err != nullptr) *err = std::string("Out-of-bounds SRAM region: ") + a.name;
                return false;
            }
            for (size_t j = i + 1u; j < regions_.size(); ++j) {
                const SramRegion& b = regions_[j];
                if (a.addr < b.addr + b.bytes && b.addr < a.addr + a.bytes) {
                    if (err != nullptr) {
                        *err = std::string("Overlapping SRAM regions: ") + a.name + " vs " + b.name;
                    }
                    return false;
                }
            }
        }
        return true;
    }

private:
    uint64_t                base_          = 0ULL;
    uint64_t                cursor_        = 0ULL;
    uint64_t                limit_         = 0ULL;
    bool                    overflow_      = false;
    const char*             overflow_name_ = "";
    std::vector<SramRegion> regions_;
};

// Attention + FFN-Prep scratch SRAM layout for row bucket R (fits comfortably within <= 47 MiB;
// ~1.5 MiB at R=6, ~23.1 MiB at R=96).
struct DirectDecodeAttnSramLayout {
    uint64_t base          = 0ULL;
    uint64_t total_bytes   = 0ULL;
    uint32_t rows          = 0u;

    uint64_t x_norm        = 0ULL; // [R, H] BF16
    uint64_t x_fp8         = 0ULL; // [R, H] FP8_143
    uint64_t x_scale       = 0ULL; // [R, 64] FP32
    uint64_t qa_kv_raw     = 0ULL; // [R, 1792] BF16
    uint64_t qr_fp8        = 0ULL; // [R, 1280] FP8_143
    uint64_t qr_s          = 0ULL; // [R] FP32
    uint64_t q_raw         = 0ULL; // [R, 8192 + 1024] BF16
    uint64_t q_all         = 0ULL; // [R, 16, 512] BF16
    uint64_t idx_q         = 0ULL; // [R, 1024] BF16
    uint64_t comp_x_f32    = 0ULL; // [R, H] FP32
    uint64_t comp_kv_f32   = 0ULL; // [R, 512] FP32
    uint64_t comp_sc_f32   = 0ULL; // [R, 512] FP32
    uint64_t comp_lat_bf16 = 0ULL; // [R, 512] BF16
    uint64_t comp_valid    = 0ULL; // [R] I32
    uint64_t idx_k_raw     = 0ULL; // [R, 128] BF16
    uint64_t idx_k_norm    = 0ULL; // [R, 128] BF16
    uint64_t mla_s         = 0ULL; // [R * 16, 256] BF16
    uint64_t mla_s1        = 0ULL; // [R * 16, 512] BF16
    uint64_t mla_p         = 0ULL; // [R * 16, 256] BF16
    uint64_t mla_p1        = 0ULL; // [R * 16, 512] BF16
    uint64_t mla_pv        = 0ULL; // [R * 16, 512] FP32
    uint64_t mla_o_acc     = 0ULL; // [R * 16, 512] FP32
    uint64_t mla_m         = 0ULL; // [R * 16] FP32
    uint64_t mla_l         = 0ULL; // [R * 16] FP32
    uint64_t mla_alpha     = 0ULL; // [R * 16] FP32
    uint64_t o_g_fp8[2]    = {0ULL, 0ULL}; // Contiguous 3D [4096, 2, R] (o_g_fp8[0] base, [1] +4096*R)
    uint64_t o_row_scale   = 0ULL;         // [align_up_64(R), 2] FP32 (per-(row, group) scale for o_a)
    uint64_t woa_raw[2]    = {0ULL, 0ULL}; // Contiguous [2048, R] BF16 (woa_raw[0] base, [1] +1024*R)
    uint64_t wob_fp8       = 0ULL; // [R, 2048] FP8_143
    uint64_t wob_s         = 0ULL; // [R] FP32
    uint64_t attn_raw      = 0ULL; // [R, H] BF16

    // FFN-Prep staging buffers (kept disjoint in same arena; <= 2.2 MiB at R=96).
    uint64_t router_logits = 0ULL; // [R, 384] FP32
    uint64_t se_gu_raw     = 0ULL; // [R, 2 * shared_inter] BF16
    uint64_t se_hq         = 0ULL; // [R, shared_inter] FP8_143
    uint64_t se_hs         = 0ULL; // [R] FP32
    uint64_t se_out_raw    = 0ULL; // [R, H] BF16
    uint64_t ffn_x_q32     = 0ULL; // [R, H] BF16 `ffn_in_q8` rows of the inline Vector-MoE (0 unless asked for)

    std::vector<SramRegion> regions;

    static bool build(uint64_t sram_base,
                      uint64_t sram_total_bytes,
                      uint32_t rows,
                      const DirectDecodeDims& d,
                      DirectDecodeAttnSramLayout& out,
                      std::string* err = nullptr,
                      bool with_ffn_x_q32 = false) {
        if (sram_total_bytes <= kDirectDecodeSramReservedBottom) {
            if (err != nullptr) *err = "SRAM window too small for bottom guard";
            return false;
        }
        const uint64_t usable_base = sram_base + kDirectDecodeSramReservedBottom;
        const uint64_t budget      = std::min<uint64_t>(
            sram_total_bytes - kDirectDecodeSramReservedBottom, kDirectDecodeMaxSramBytes);
        SramArenaBuilder ab(usable_base, budget);
        const uint64_t R  = static_cast<uint64_t>(rows);
        const uint64_t qR = R * static_cast<uint64_t>(d.num_local_heads);

        DirectDecodeAttnSramLayout s{};
        s.base          = ab.base();
        s.rows          = rows;
        s.x_norm        = ab.alloc("x_norm", R * d.hidden_size * 2ULL);
        s.x_fp8         = ab.alloc("x_fp8", R * d.hidden_size * 1ULL);
        s.x_scale       = ab.alloc("x_scale", R * 64ULL * 4ULL);
        s.qa_kv_raw     = ab.alloc("qa_kv_raw", R * d.qa_kv_dim * 2ULL);
        s.qr_fp8        = ab.alloc("qr_fp8", R * d.q_lora_rank * 1ULL);
        s.qr_s          = ab.alloc("qr_s", R * 4ULL);
        s.q_raw         = ab.alloc("q_raw", R * (d.qb_dim + d.idx_q_dim) * 2ULL);
        s.q_all         = ab.alloc("q_all", qR * d.head_dim * 2ULL);
        s.idx_q         = ab.alloc("idx_q", R * d.idx_q_dim * 2ULL);
        s.comp_x_f32    = ab.alloc("comp_x_f32", R * d.hidden_size * 4ULL);
        s.comp_kv_f32   = ab.alloc("comp_kv_f32", R * d.kv_lora_rank * 4ULL);
        s.comp_sc_f32   = ab.alloc("comp_sc_f32", R * d.kv_lora_rank * 4ULL);
        s.comp_lat_bf16 = ab.alloc("comp_lat_bf16", R * d.kv_lora_rank * 2ULL);
        s.comp_valid    = ab.alloc("comp_valid", R * 4ULL);
        s.idx_k_raw     = ab.alloc("idx_k_raw", R * d.idx_head_dim * 2ULL);
        s.idx_k_norm    = ab.alloc("idx_k_norm", R * d.idx_head_dim * 2ULL);
        s.mla_s         = ab.alloc("mla_s", qR * d.window_buf_cap * 2ULL);
        s.mla_s1        = ab.alloc("mla_s1", qR * d.comp_tile_w * 2ULL);
        s.mla_p         = ab.alloc("mla_p", qR * d.window_buf_cap * 2ULL);
        s.mla_p1        = ab.alloc("mla_p1", qR * d.comp_tile_w * 2ULL);
        s.mla_pv        = ab.alloc("mla_pv", qR * d.head_dim * 4ULL);
        s.mla_o_acc     = ab.alloc("mla_o_acc", qR * d.head_dim * 4ULL);
        s.mla_m         = ab.alloc("mla_m", qR * 4ULL);
        s.mla_l         = ab.alloc("mla_l", qR * 4ULL);
        s.mla_alpha     = ab.alloc("mla_alpha", qR * 4ULL);
        const uint64_t o_f8_bytes = R * d.o_group_in * d.o_local_groups * 1ULL;
        s.o_g_fp8[0]    = ab.alloc("o_g_fp8_all", o_f8_bytes);
        s.o_g_fp8[1]    = s.o_g_fp8[0] + R * d.o_group_in * 1ULL;
        s.o_row_scale   = ab.alloc("o_row_scale", static_cast<uint64_t>(dd_align_up_64(rows)) * d.o_local_groups * 4ULL);
        s.woa_raw[0]    = ab.alloc("woa_raw_all", R * d.wob_in * 2ULL);
        s.woa_raw[1]    = s.woa_raw[0] + R * d.o_lora_rank * 2ULL;
        s.wob_fp8       = ab.alloc("wob_fp8", R * d.wob_in * 1ULL);
        s.wob_s         = ab.alloc("wob_s", R * 4ULL);
        s.attn_raw      = ab.alloc("attn_raw", R * d.hidden_size * 2ULL);
        s.router_logits = ab.alloc("router_logits", R * d.num_routed_experts * 4ULL);
        const uint64_t sh_i = static_cast<uint64_t>(d.rank_shared_inter());
        s.se_gu_raw     = ab.alloc("se_gu_raw", R * (2ULL * sh_i) * 2ULL);
        s.se_hq         = ab.alloc("se_hq", R * sh_i * 1ULL);
        s.se_hs         = ab.alloc("se_hs", R * 4ULL);
        s.se_out_raw    = ab.alloc("se_out_raw", R * d.hidden_size * 2ULL);
        // Allocated last and only for the buckets that run the inline Vector-MoE: every other bucket keeps
        // the layout (and the SRAM budget) it had.
        if (with_ffn_x_q32) s.ffn_x_q32 = ab.alloc("ffn_x_q32", R * d.hidden_size * 2ULL);

        if (!ab.validate(err)) return false;
        s.total_bytes = ab.used_bytes();
        s.regions     = ab.regions();
        out           = std::move(s);
        return true;
    }
};

// 4-Slot 45 MiB SRAM Layout for 3-OP RMW-MoE (time-multiplexed after Attention + FFN-Prep):
//   - rmw_slot[0..1] : 22.50 MiB strictly contiguous w13 `[2*I, H]` FP8 bank
//   - rmw_slot[2..3] : 22.50 MiB double-buffered w2 `[I, H]` FP8 banks (bank 0 & bank 1)
//   - Double-buffered activation tiles for cap_max <= 32: 1.64 MiB
//   - Grand total = 46.64 MiB (48,907,264 B) <= 47.00 MiB (49,283,072 B)!
struct DirectDecodeRmwSramLayout {
    uint64_t base        = 0ULL;
    uint64_t total_bytes = 0ULL;
    uint32_t cap_max     = kDirectDecodeCapLarge;

    uint64_t rmw_slot[4] = {0ULL, 0ULL, 0ULL, 0ULL}; // [0..1] contiguous w13, [2..3] double-buf w2
    uint64_t x_tile[2]   = {0ULL, 0ULL};             // [cap_max, H] FP8_143
    uint64_t xs_tile[2]  = {0ULL, 0ULL};             // [cap_max] FP32
    uint64_t hq_tile[2]  = {0ULL, 0ULL};             // [cap_max, I] FP8_143
    uint64_t hs_tile[2]  = {0ULL, 0ULL};             // [cap_max] FP32
    uint64_t gu_raw[2]   = {0ULL, 0ULL};             // [cap_max, 2*I] BF16
    uint64_t out_raw[2]  = {0ULL, 0ULL};             // [cap_max, H] BF16

    std::vector<SramRegion> regions;

    static bool build(uint64_t sram_base,
                      uint64_t sram_total_bytes,
                      uint32_t cap_max,
                      const DirectDecodeDims& d,
                      DirectDecodeRmwSramLayout& out,
                      std::string* err = nullptr) {
        if (sram_total_bytes <= kDirectDecodeSramReservedBottom) {
            if (err != nullptr) *err = "SRAM window too small for RMW-MoE bottom guard";
            return false;
        }
        const uint64_t usable_base = sram_base + kDirectDecodeSramReservedBottom;
        const uint64_t budget      = std::min<uint64_t>(
            sram_total_bytes - kDirectDecodeSramReservedBottom, kDirectDecodeMaxSramBytes);
        SramArenaBuilder ab(usable_base, budget);
        const uint64_t slot_bytes = d.rmw_matrix_bytes(); // 2304 * 5120 = 11,796,480 B (11.25 MiB); 576 * 5120 TP4
        const uint64_t C          = static_cast<uint64_t>(cap_max);
        const uint64_t I          = d.rank_moe_inter();

        DirectDecodeRmwSramLayout s{};
        s.base        = ab.base();
        s.cap_max     = cap_max;
        s.rmw_slot[0] = ab.alloc("rmw_slot0_w1", slot_bytes);
        s.rmw_slot[1] = ab.alloc("rmw_slot1_w3", slot_bytes);
        s.rmw_slot[2] = ab.alloc("rmw_slot2_w2_b0", slot_bytes);
        s.rmw_slot[3] = ab.alloc("rmw_slot3_w2_b1", slot_bytes);
        if (s.rmw_slot[1] != s.rmw_slot[0] + slot_bytes) {
            if (err != nullptr) *err = "RMW-MoE rmw_slot[0..1] must be strictly contiguous for w13";
            return false;
        }
        s.x_tile[0]   = ab.alloc("x_tile_0", C * d.hidden_size * 1ULL);
        s.x_tile[1]   = ab.alloc("x_tile_1", C * d.hidden_size * 1ULL);
        s.xs_tile[0]  = ab.alloc("xs_tile_0", C * 4ULL);
        s.xs_tile[1]  = ab.alloc("xs_tile_1", C * 4ULL);
        s.hq_tile[0]  = ab.alloc("hq_tile_0", C * I * 1ULL);
        s.hq_tile[1]  = ab.alloc("hq_tile_1", C * I * 1ULL);
        s.hs_tile[0]  = ab.alloc("hs_tile_0", C * 4ULL);
        s.hs_tile[1]  = ab.alloc("hs_tile_1", C * 4ULL);
        s.gu_raw[0]   = ab.alloc("gu_raw_0", C * (2ULL * I) * 2ULL);
        s.gu_raw[1]   = ab.alloc("gu_raw_1", C * (2ULL * I) * 2ULL);
        s.out_raw[0]  = ab.alloc("out_raw_0", C * d.hidden_size * 2ULL);
        s.out_raw[1]  = ab.alloc("out_raw_1", C * d.hidden_size * 2ULL);

        if (!ab.validate(err)) return false;
        s.total_bytes = ab.used_bytes();
        s.regions     = ab.regions();
        out           = std::move(s);
        return true;
    }
};

// ============================================================================
// 4. Zero-D2H / Zero-H2D Direct-PCIe Fast-AR (4-Thread Lock-Free Canonical Sum)
// ============================================================================

inline void direct_cpu_relax() noexcept {
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
    _mm_pause();
#endif
}

inline float direct_bf16_to_f32(uint16_t h) noexcept {
    const uint32_t u = static_cast<uint32_t>(h) << 16u;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline uint16_t direct_f32_to_bf16_rtne(float f) noexcept {
    uint32_t u = 0u;
    std::memcpy(&u, &f, sizeof(u));
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<uint16_t>((u >> 16u) | 0x0040u); // Quiet NaN preserving sign/payload
    }
    const uint32_t lsb = (u >> 16u) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16u);
}

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
__attribute__((noinline, target("avx512f,avx512bw,avx512vl")))
inline void direct_fast_ar_sum4_bf16_avx512(const uint16_t* __restrict r0,
                                            const uint16_t* __restrict r1,
                                            const uint16_t* __restrict r2,
                                            const uint16_t* __restrict r3,
                                            uint16_t* __restrict dst,
                                            size_t n) noexcept {
    const __m512i v_abs_mask = _mm512_set1_epi32(0x7FFFFFFF);
    const __m512i v_inf      = _mm512_set1_epi32(0x7F800000);
    const __m512i v_one      = _mm512_set1_epi32(1);
    const __m512i v_bias     = _mm512_set1_epi32(0x7FFF);
    const __m512i v_hi16     = _mm512_set1_epi32(static_cast<int>(0xFFFF0000u));
    const __m512i v_qnan_hi  = _mm512_set1_epi32(0x00400000);
#define BANZ_DD_LOAD16_BF16(PTR)                                                                         \
    _mm512_castsi512_ps(_mm512_slli_epi32(                                                               \
        _mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(PTR))), 16))
#define BANZ_DD_RTNE16_HI(X, OUT_I)                                                                      \
    do {                                                                                                 \
        const __m512i   _u   = _mm512_castps_si512(X);                                                   \
        const __m512i   _ab  = _mm512_and_si512(_u, v_abs_mask);                                         \
        const __mmask16 _nan = _mm512_cmpgt_epu32_mask(_ab, v_inf);                                      \
        const __m512i   _lsb = _mm512_and_si512(_mm512_srli_epi32(_u, 16), v_one);                       \
        const __m512i   _rnd = _mm512_and_si512(                                                         \
            _mm512_add_epi32(_u, _mm512_add_epi32(v_bias, _lsb)), v_hi16);                               \
        const __m512i   _qn  = _mm512_or_si512(_mm512_and_si512(_u, v_hi16), v_qnan_hi);                 \
        (OUT_I)              = _mm512_mask_mov_epi32(_rnd, _nan, _qn);                                   \
    } while (0)
    size_t i = 0u;
    for (; i + 16u <= n; i += 16u) {
        const __m512 f0 = BANZ_DD_LOAD16_BF16(r0 + i);
        const __m512 f1 = BANZ_DD_LOAD16_BF16(r1 + i);
        const __m512 f2 = BANZ_DD_LOAD16_BF16(r2 + i);
        const __m512 f3 = BANZ_DD_LOAD16_BF16(r3 + i);
        __m512i acc;
        BANZ_DD_RTNE16_HI(_mm512_add_ps(f0, f1), acc);
        BANZ_DD_RTNE16_HI(_mm512_add_ps(_mm512_castsi512_ps(acc), f2), acc);
        BANZ_DD_RTNE16_HI(_mm512_add_ps(_mm512_castsi512_ps(acc), f3), acc);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i),
                            _mm512_cvtepi32_epi16(_mm512_srli_epi32(acc, 16)));
    }
#undef BANZ_DD_RTNE16_HI
#undef BANZ_DD_LOAD16_BF16
    for (; i < n; ++i) {
        uint16_t a = direct_f32_to_bf16_rtne(direct_bf16_to_f32(r0[i]) + direct_bf16_to_f32(r1[i]));
        a          = direct_f32_to_bf16_rtne(direct_bf16_to_f32(a) + direct_bf16_to_f32(r2[i]));
        dst[i]     = direct_f32_to_bf16_rtne(direct_bf16_to_f32(a) + direct_bf16_to_f32(r3[i]));
    }
}

__attribute__((noinline, target("avx2")))
inline void direct_fast_ar_sum4_bf16_avx2(const uint16_t* __restrict r0,
                                          const uint16_t* __restrict r1,
                                          const uint16_t* __restrict r2,
                                          const uint16_t* __restrict r3,
                                          uint16_t* __restrict dst,
                                          size_t n) noexcept {
    const __m256i v_abs_mask = _mm256_set1_epi32(0x7FFFFFFF);
    const __m256i v_inf      = _mm256_set1_epi32(0x7F800000);
    const __m256i v_one      = _mm256_set1_epi32(1);
    const __m256i v_bias     = _mm256_set1_epi32(0x7FFF);
    const __m256i v_hi16     = _mm256_set1_epi32(static_cast<int>(0xFFFF0000u));
    const __m256i v_qnan_hi  = _mm256_set1_epi32(0x00400000);
#define BANZ_DD_LOAD8_BF16(PTR)                                                                          \
    _mm256_castsi256_ps(_mm256_slli_epi32(                                                               \
        _mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(PTR))), 16))
#define BANZ_DD_RTNE8_HI(X, OUT_I)                                                                       \
    do {                                                                                                 \
        const __m256i _u   = _mm256_castps_si256(X);                                                     \
        const __m256i _ab  = _mm256_and_si256(_u, v_abs_mask);                                           \
        const __m256i _nan = _mm256_cmpgt_epi32(_ab, v_inf);                                             \
        const __m256i _lsb = _mm256_and_si256(_mm256_srli_epi32(_u, 16), v_one);                         \
        const __m256i _rnd = _mm256_and_si256(                                                           \
            _mm256_add_epi32(_u, _mm256_add_epi32(v_bias, _lsb)), v_hi16);                               \
        const __m256i _qn  = _mm256_or_si256(_mm256_and_si256(_u, v_hi16), v_qnan_hi);                   \
        (OUT_I)            = _mm256_blendv_epi8(_rnd, _qn, _nan);                                        \
    } while (0)
    size_t i = 0u;
    for (; i + 8u <= n; i += 8u) {
        const __m256 f0 = BANZ_DD_LOAD8_BF16(r0 + i);
        const __m256 f1 = BANZ_DD_LOAD8_BF16(r1 + i);
        const __m256 f2 = BANZ_DD_LOAD8_BF16(r2 + i);
        const __m256 f3 = BANZ_DD_LOAD8_BF16(r3 + i);
        __m256i acc;
        BANZ_DD_RTNE8_HI(_mm256_add_ps(f0, f1), acc);
        BANZ_DD_RTNE8_HI(_mm256_add_ps(_mm256_castsi256_ps(acc), f2), acc);
        BANZ_DD_RTNE8_HI(_mm256_add_ps(_mm256_castsi256_ps(acc), f3), acc);
        const __m256i sh = _mm256_srli_epi32(acc, 16);
        const __m128i lo = _mm256_castsi256_si128(sh);
        const __m128i hi = _mm256_extracti128_si256(sh, 1);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i), _mm_packus_epi32(lo, hi));
    }
#undef BANZ_DD_RTNE8_HI
#undef BANZ_DD_LOAD8_BF16
    for (; i < n; ++i) {
        uint16_t a = direct_f32_to_bf16_rtne(direct_bf16_to_f32(r0[i]) + direct_bf16_to_f32(r1[i]));
        a          = direct_f32_to_bf16_rtne(direct_bf16_to_f32(a) + direct_bf16_to_f32(r2[i]));
        dst[i]     = direct_f32_to_bf16_rtne(direct_bf16_to_f32(a) + direct_bf16_to_f32(r3[i]));
    }
}
#endif

// Exact canonical rank-order BF16 RTNE reduction `(((r0 + r1) + r2) + r3)` (0-ULP bit-exact
// across AVX-512, AVX2, scalar, and Gaudi 2 `banz_roce_reduce_bf16.o`).
inline void direct_fast_ar_sum4_bf16_canonical(const uint16_t* r0,
                                               const uint16_t* r1,
                                               const uint16_t* r2,
                                               const uint16_t* r3,
                                               uint16_t* dst,
                                               size_t n) noexcept {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    static const bool has_avx512 = __builtin_cpu_supports("avx512f") &&
                                   __builtin_cpu_supports("avx512bw") &&
                                   __builtin_cpu_supports("avx512vl");
    if (has_avx512) {
        direct_fast_ar_sum4_bf16_avx512(r0, r1, r2, r3, dst, n);
        return;
    }
    static const bool has_avx2 = __builtin_cpu_supports("avx2");
    if (has_avx2) {
        direct_fast_ar_sum4_bf16_avx2(r0, r1, r2, r3, dst, n);
        return;
    }
#endif
    for (size_t i = 0u; i < n; ++i) {
        uint16_t a = direct_f32_to_bf16_rtne(direct_bf16_to_f32(r0[i]) + direct_bf16_to_f32(r1[i]));
        a          = direct_f32_to_bf16_rtne(direct_bf16_to_f32(a) + direct_bf16_to_f32(r2[i]));
        dst[i]     = direct_f32_to_bf16_rtne(direct_bf16_to_f32(a) + direct_bf16_to_f32(r3[i]));
    }
}

// View binding into either `banz-f1`'s existing `FastShmArArena` or a standalone 2 MiB THP arena.
// Zero PDMA D2H / H2D: TPC kernels write directly into `send_dev_va` and read directly from `recv_dev_va`.
struct alignas(64) DirectPcieFastArArena {
    static constexpr uint32_t kWorld     = kDirectDecodeWorldSize;
    static constexpr size_t   kMaxElems  = kDirectDecodeFastArMaxRows * 5120u; // 8 * 5120 = 40,960 BF16
    static constexpr size_t   kSlotBytes = kMaxElems * sizeof(uint16_t);       // 81,920 B (80 KiB)
    struct alignas(64) SeqSlot {
        std::atomic<uint64_t> v{0ULL};
    };
    struct alignas(64) MailboxSlot {
        std::atomic<uint32_t> n_used{kDirectDecodePendingNUsed};
        uint32_t              n_used_large = 0u; // Optional cap=32 count for 2-tier routing
    };
    alignas(64) std::atomic<bool> aborted{false};
    SeqSlot     ready_seq[kWorld];
    SeqSlot     done_seq[kWorld];
    MailboxSlot route_mailbox[kWorld];
    alignas(4096) uint16_t send_buf[kWorld][kMaxElems];
    alignas(4096) uint16_t recv_buf[kMaxElems];
};

struct DirectPcieFastArHandle {
    uint32_t              rank          = 0u;
    uint32_t              world         = kDirectDecodeWorldSize;
    std::atomic<bool>*    aborted       = nullptr;
    std::atomic<uint64_t>* ready_seq[4] = {nullptr, nullptr, nullptr, nullptr};
    std::atomic<uint64_t>* done_seq[4]  = {nullptr, nullptr, nullptr, nullptr};
    uint16_t*             send_host[4]  = {nullptr, nullptr, nullptr, nullptr};
    uint16_t*             recv_host     = nullptr;
    size_t                cap_elems     = 0u;
    uint64_t              send_dev_va   = 0ULL; // This rank's PCIe-mapped send_buf[rank]
    uint64_t              recv_dev_va   = 0ULL; // Shared PCIe-mapped recv_buf
    uint64_t              seq           = 0ULL;

    bool valid() const noexcept {
        if (world != kDirectDecodeWorldSize || rank >= kDirectDecodeWorldSize) return false;
        if (aborted == nullptr || recv_host == nullptr || cap_elems == 0u) return false;
        if (send_dev_va == 0ULL || recv_dev_va == 0ULL) return false;
        for (uint32_t r = 0u; r < kDirectDecodeWorldSize; ++r) {
            if (ready_seq[r] == nullptr || done_seq[r] == nullptr || send_host[r] == nullptr) {
                return false;
            }
        }
        return true;
    }

    static DirectPcieFastArHandle bind_arena(DirectPcieFastArArena& arena,
                                             uint32_t rank,
                                             uint64_t arena_dev_va) noexcept {
        DirectPcieFastArHandle h{};
        h.rank      = rank;
        h.world     = kDirectDecodeWorldSize;
        h.aborted   = &arena.aborted;
        h.recv_host = arena.recv_buf;
        h.cap_elems = DirectPcieFastArArena::kMaxElems;
        for (uint32_t r = 0u; r < kDirectDecodeWorldSize; ++r) {
            h.ready_seq[r] = &arena.ready_seq[r].v;
            h.done_seq[r]  = &arena.done_seq[r].v;
            h.send_host[r] = arena.send_buf[r];
        }
        const auto base_u = reinterpret_cast<uintptr_t>(&arena);
        if (arena_dev_va != 0ULL && rank < kDirectDecodeWorldSize) {
            h.send_dev_va = arena_dev_va +
                            static_cast<uint64_t>(reinterpret_cast<uintptr_t>(arena.send_buf[rank]) - base_u);
            h.recv_dev_va = arena_dev_va +
                            static_cast<uint64_t>(reinterpret_cast<uintptr_t>(arena.recv_buf) - base_u);
        }
        return h;
    }

    // Bind directly to `banz-f1`'s existing `FastShmArArena` (from `banz_dsv41_session.hpp`).
    template <typename SessionFastArArenaT>
    static DirectPcieFastArHandle bind_session_arena(SessionFastArArenaT& arena,
                                                     uint32_t rank,
                                                     uint64_t send_va,
                                                     uint64_t recv_va) noexcept {
        DirectPcieFastArHandle h{};
        h.rank        = rank;
        h.world       = kDirectDecodeWorldSize;
        h.aborted     = &arena.aborted;
        h.recv_host   = reinterpret_cast<uint16_t*>(arena.recv_buf);
        h.cap_elems   = SessionFastArArenaT::kSlotBytes / sizeof(uint16_t);
        h.send_dev_va = send_va;
        h.recv_dev_va = recv_va;
        for (uint32_t r = 0u; r < kDirectDecodeWorldSize; ++r) {
            h.ready_seq[r] = &arena.ready_seq[r].v;
            h.done_seq[r]  = &arena.done_seq[r].v;
            h.send_host[r] = reinterpret_cast<uint16_t*>(arena.send_buf[r]);
        }
        return h;
    }

    // 4-thread lock-free canonical rank-order BF16 AllReduce directly on PCIe-mapped host buffers.
    // Caller must have waited on the producer chain completion before invoking this method.
    bool allreduce_bf16(size_t elems, uint64_t spin_limit = 500000000ULL, std::string* err = nullptr,
                        int32_t layer_idx = -1, const char* phase = "ar") noexcept {
        if (!valid() || elems == 0u || elems > cap_elems) {
            if (err != nullptr) *err = "DirectPcieFastArHandle invalid or element count out of bounds";
            return false;
        }
        const uint64_t s = ++seq;
        ready_seq[rank]->store(s, std::memory_order_release);
        const auto t_start = std::chrono::steady_clock::now();
        // Minimum 15 s wall-clock timeout so cold first-step bucket compilation on one rank never false-trips.
        const double max_wait_ms = (spin_limit < 1000000ULL) ? 50.0 : 15000.0;
        for (uint32_t r = 0u; r < kDirectDecodeWorldSize; ++r) {
            uint64_t spins = 0u;
            while (ready_seq[r]->load(std::memory_order_acquire) < s) {
                const bool is_aborted = aborted->load(std::memory_order_acquire);
                bool timed_out = false;
                if (!is_aborted && ((++spins & 4095ULL) == 0ULL)) {
                    const double el_ms =
                        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_start).count();
                    if (el_ms >= max_wait_ms && spins >= std::min<uint64_t>(spin_limit, 4096ULL)) {
                        timed_out = true;
                    }
                }
                if (is_aborted || timed_out || (spin_limit < 1000000ULL && spins > spin_limit)) {
                    aborted->store(true, std::memory_order_release);
                    if (err != nullptr) {
                        *err = std::string("DirectPcieFastAr ready barrier ") +
                               (is_aborted ? "aborted" : "timed out") + " (rank=" + std::to_string(rank) +
                               " wait_r=" + std::to_string(r) + " got=" +
                               std::to_string(ready_seq[r]->load(std::memory_order_relaxed)) +
                               " want=" + std::to_string(s) + " L=" + std::to_string(layer_idx) +
                               " phase=" + (phase ? phase : "ar") + ")";
                    }
                    return false;
                }
                direct_cpu_relax();
            }
        }
        const size_t chunk = (elems / kDirectDecodeWorldSize) & ~size_t(15u);
        const size_t beg   = static_cast<size_t>(rank) * chunk;
        const size_t cnt   = (rank + 1u == kDirectDecodeWorldSize) ? (elems - beg) : chunk;
        direct_fast_ar_sum4_bf16_canonical(send_host[0] + beg,
                                           send_host[1] + beg,
                                           send_host[2] + beg,
                                           send_host[3] + beg,
                                           recv_host + beg,
                                           cnt);
        done_seq[rank]->store(s, std::memory_order_release);
        const auto t_done = std::chrono::steady_clock::now();
        for (uint32_t r = 0u; r < kDirectDecodeWorldSize; ++r) {
            uint64_t spins = 0u;
            while (done_seq[r]->load(std::memory_order_acquire) < s) {
                const bool is_aborted = aborted->load(std::memory_order_acquire);
                bool timed_out = false;
                if (!is_aborted && ((++spins & 4095ULL) == 0ULL)) {
                    const double el_ms =
                        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_done).count();
                    if (el_ms >= max_wait_ms && spins >= std::min<uint64_t>(spin_limit, 4096ULL)) {
                        timed_out = true;
                    }
                }
                if (is_aborted || timed_out || (spin_limit < 1000000ULL && spins > spin_limit)) {
                    aborted->store(true, std::memory_order_release);
                    if (err != nullptr) {
                        *err = std::string("DirectPcieFastAr done barrier ") +
                               (is_aborted ? "aborted" : "timed out") + " (rank=" + std::to_string(rank) +
                               " wait_r=" + std::to_string(r) + " got=" +
                               std::to_string(done_seq[r]->load(std::memory_order_relaxed)) +
                               " want=" + std::to_string(s) + " L=" + std::to_string(layer_idx) +
                               " phase=" + (phase ? phase : "ar") + ")";
                    }
                    return false;
                }
                direct_cpu_relax();
            }
        }
        std::atomic_thread_fence(std::memory_order_seq_cst);
        return true;
    }

    void signal_abort() noexcept {
        if (aborted != nullptr) aborted->store(true, std::memory_order_release);
    }
};

// ============================================================================
// 5. Lightweight Host-ECB VA & SRF Binary Patcher (< 0.2 us/attn, < 10 us/MoE)
// ============================================================================

enum class EcbPatchTag : uint16_t {
    kNone                = 0u,
    // Attention dynamic per-step tags
    kWinKvAddr           = 1u,
    kCompKvAddr          = 2u,
    kCompKvStateAddr     = 3u,
    kCompScStateAddr     = 4u,
    kKvPosSrf            = 5u,
    kSeqLenSrf           = 6u,
    kKvRingSrf           = 7u,
    // RMW-MoE per-layer dynamic tags
    kFp4Pk13Addr         = 8u,
    kFp4St13Addr         = 9u,
    kFp4Cc13Addr         = 10u,
    kFp4Cs13Addr         = 11u,
    kFp4Pk2Addr          = 12u,
    kFp4St2Addr          = 13u,
    kFp4Cc2Addr          = 14u,
    kFp4Cs2Addr          = 15u,
    kSharedDownScaleAddr = 16u,
    kRmwMetaAddr         = 17u,
    kRmwWeightAddr       = 18u,
    kFinDstAddr          = 19u,
    kFinRowsSrf          = 20u,
    // Batched MME paged attention per-step key-list & mask bases (group offsets kept in addend)
    kDdAttnGatherPbAddr  = 21u,
    kDdAttnGatherSlAddr  = 22u,
    kDdAttnMaskAddr      = 23u,
    // Direct-RX RoCE kSob AR fold into `banz_dsv4_dec_hc_fused_fp8` (T1 self, T10 3-peer, SRF1 flags)
    kDirectRxSubAddr     = 24u,
    kDirectRxPeersAddr   = 25u,
    kDirectRxFlagsSrf    = 26u,
    kPerExpertFp4        = 27u, // Per-slot non-contiguous .bnzw FP4 VA (exp_slot + exp_kind)
    kCount               = 28u,
};

inline constexpr uint32_t kHcfFlagDirectRx4      = (1u << 6u);
inline constexpr uint32_t kHcfFlagDirectRx3p     = (1u << 7u);
inline constexpr uint32_t kHcfFlagLocalRankShift = 8u;

enum class PerExpertFp4Kind : uint8_t {
    kW1Pk  = 0u,
    kW1St  = 1u,
    kW3Pk  = 2u,
    kW3St  = 3u,
    kW2Pk  = 4u,
    kW2St  = 5u,
    kCount = 6u,
};

inline constexpr uint64_t kEcbSentinelVaBase         = 0x0000D57400000000ULL;
inline constexpr uint64_t kEcbSentinelVaStride       = 0x0000000010000000ULL; // 256 MiB spacing per tag
inline constexpr uint64_t kEcbSentinelMaxDelta       = 0x0000000004000000ULL; // 64 MiB MME addend window
inline constexpr uint64_t kEcbPerExpertSentinelBase  = 0x0000D57800000000ULL;
inline constexpr uint64_t kEcbPerExpertSentinelStride= 0x0000000001000000ULL; // 16 MiB spacing per (slot, kind)
inline constexpr uint64_t kEcbPerExpertMaxDelta      = 0x0000000000400000ULL; // 4 MiB addend window
inline constexpr uint32_t kEcbSentinelSrfBase             = 0x5E710000u;
inline constexpr uint32_t kEcbDirectRxFlagsSentinelPrefix = 0x5E720000u;

inline constexpr uint64_t make_ecb_sentinel_va(EcbPatchTag tag) noexcept {
    return kEcbSentinelVaBase + static_cast<uint64_t>(tag) * kEcbSentinelVaStride;
}

inline constexpr uint64_t make_per_expert_sentinel_va(uint32_t slot, PerExpertFp4Kind kind) noexcept {
    const uint64_t idx = static_cast<uint64_t>(slot) * static_cast<uint64_t>(PerExpertFp4Kind::kCount) +
                         static_cast<uint64_t>(kind);
    return kEcbPerExpertSentinelBase + idx * kEcbPerExpertSentinelStride;
}

inline constexpr uint32_t make_ecb_sentinel_srf(EcbPatchTag tag) noexcept {
    return kEcbSentinelSrfBase + static_cast<uint32_t>(tag);
}

inline constexpr uint32_t make_direct_rx_flags_sentinel(uint32_t base_flags) noexcept {
    return kEcbDirectRxFlagsSentinelPrefix | (base_flags & 0x3Fu);
}

struct EcbPatchSite {
    EcbPatchTag tag       = EcbPatchTag::kNone;
    uint32_t    offset_lo = kDirectDecodeInvalidOffset; // Byte offset of low 32b word (or SRF word)
    uint32_t    offset_hi = kDirectDecodeInvalidOffset; // Byte offset of high 32b word (invalid for SRF)
    int64_t     addend    = 0LL;                        // Preserves per-engine MME delta_a/b/c
    bool        is_srf    = false;
    uint8_t     exp_slot  = 0u;                         // Chunk-local expert slot [0..21] for kPerExpertFp4
    uint8_t     exp_kind  = 0u;                         // PerExpertFp4Kind for kPerExpertFp4
};

struct EcbPatchValues {
    static constexpr size_t kN     = static_cast<size_t>(EcbPatchTag::kCount);
    static constexpr size_t kKinds = static_cast<size_t>(PerExpertFp4Kind::kCount);
    std::array<uint64_t, kN> va{};
    std::array<uint32_t, kN> srf{};
    std::array<bool, kN>     has{};
    // Optional per-expert VA tables for non-contiguous .bnzw FP4 layouts (zero extra HBM).
    std::array<const uint64_t*, kKinds>                    per_expert_vas{};
    uint32_t                                               per_expert_count = 0u;
    std::array<int32_t, kDirectDecodeMaxExactKSmall>       slot_eids{};
    uint32_t                                               num_slot_eids = 0u;

    void set_va(EcbPatchTag tag, uint64_t v) noexcept {
        const size_t idx = static_cast<size_t>(tag);
        if (idx < kN) {
            va[idx]  = v;
            has[idx] = true;
        }
    }
    void set_srf(EcbPatchTag tag, uint32_t v) noexcept {
        const size_t idx = static_cast<size_t>(tag);
        if (idx < kN) {
            srf[idx] = v;
            has[idx] = true;
        }
    }
    void set_per_expert_tables(const uint64_t* w1_pk,
                               const uint64_t* w1_st,
                               const uint64_t* w3_pk,
                               const uint64_t* w3_st,
                               const uint64_t* w2_pk,
                               const uint64_t* w2_st,
                               uint32_t n_local) noexcept {
        per_expert_vas[static_cast<size_t>(PerExpertFp4Kind::kW1Pk)] = w1_pk;
        per_expert_vas[static_cast<size_t>(PerExpertFp4Kind::kW1St)] = w1_st;
        per_expert_vas[static_cast<size_t>(PerExpertFp4Kind::kW3Pk)] = w3_pk;
        per_expert_vas[static_cast<size_t>(PerExpertFp4Kind::kW3St)] = w3_st;
        per_expert_vas[static_cast<size_t>(PerExpertFp4Kind::kW2Pk)] = w2_pk;
        per_expert_vas[static_cast<size_t>(PerExpertFp4Kind::kW2St)] = w2_st;
        per_expert_count = n_local;
        has[static_cast<size_t>(EcbPatchTag::kPerExpertFp4)] =
            (w1_pk != nullptr && w1_st != nullptr && w3_pk != nullptr &&
             w3_st != nullptr && w2_pk != nullptr && w2_st != nullptr && n_local > 0u);
    }
};

struct EcbPatchTable {
    std::vector<EcbPatchSite> tpc_sites;
    std::vector<EcbPatchSite> mme_sites;

    size_t total_sites() const noexcept { return tpc_sites.size() + mme_sites.size(); }

    static bool apply_to_image(uint8_t* img,
                               size_t img_bytes,
                               const std::vector<EcbPatchSite>& sites,
                               const EcbPatchValues& vals,
                               size_t* patched_count = nullptr) noexcept {
        size_t cnt = 0u;
        for (const EcbPatchSite& site : sites) {
            const size_t tidx = static_cast<size_t>(site.tag);
            if (tidx >= EcbPatchValues::kN || !vals.has[tidx]) continue;
            if (site.is_srf) {
                if (site.offset_lo == kDirectDecodeInvalidOffset ||
                    static_cast<size_t>(site.offset_lo) + 4u > img_bytes) {
                    return false;
                }
                const uint32_t w = (site.tag == EcbPatchTag::kDirectRxFlagsSrf)
                                       ? (static_cast<uint32_t>(site.addend) | vals.srf[tidx])
                                       : vals.srf[tidx];
                std::memcpy(img + site.offset_lo, &w, sizeof(w));
                ++cnt;
            } else {
                if (site.offset_lo == kDirectDecodeInvalidOffset ||
                    site.offset_hi == kDirectDecodeInvalidOffset ||
                    static_cast<size_t>(site.offset_lo) + 4u > img_bytes ||
                    static_cast<size_t>(site.offset_hi) + 4u > img_bytes) {
                    return false;
                }
                uint64_t base_va = vals.va[tidx];
                if (site.tag == EcbPatchTag::kPerExpertFp4) {
                    if (site.exp_slot >= vals.num_slot_eids ||
                        site.exp_kind >= EcbPatchValues::kKinds ||
                        vals.per_expert_vas[site.exp_kind] == nullptr) {
                        return false;
                    }
                    const int32_t eid = vals.slot_eids[site.exp_slot];
                    if (eid < 0 || static_cast<uint32_t>(eid) >= vals.per_expert_count) {
                        return false;
                    }
                    base_va = vals.per_expert_vas[site.exp_kind][static_cast<uint32_t>(eid)];
                    if (base_va == 0ULL) return false;
                }
                const uint64_t eff = static_cast<uint64_t>(static_cast<int64_t>(base_va) + site.addend);
                const uint32_t lo  = static_cast<uint32_t>(eff & 0xFFFFFFFFULL);
                const uint32_t hi  = static_cast<uint32_t>(eff >> 32u);
                std::memcpy(img + site.offset_lo, &lo, sizeof(lo));
                std::memcpy(img + site.offset_hi, &hi, sizeof(hi));
                ++cnt;
            }
        }
        if (patched_count != nullptr) *patched_count += cnt;
        return true;
    }

    bool apply(uint8_t* tpc_img,
               size_t tpc_bytes,
               uint8_t* mme_img,
               size_t mme_bytes,
               const EcbPatchValues& vals,
               size_t* patched_count = nullptr) const noexcept {
        if (tpc_img != nullptr && !tpc_sites.empty()) {
            if (!apply_to_image(tpc_img, tpc_bytes, tpc_sites, vals, patched_count)) return false;
        }
        if (mme_img != nullptr && !mme_sites.empty()) {
            if (!apply_to_image(mme_img, mme_bytes, mme_sites, vals, patched_count)) return false;
        }
        std::atomic_thread_fence(std::memory_order_release);
        return true;
    }
};

namespace detail_ecb {

inline constexpr uint16_t kRegTpcSrf0   = static_cast<uint16_t>(::ge::kRegTpcNonTensorBase + 60u); // 0xBB20
inline constexpr uint16_t kRegTpcSrfEnd = static_cast<uint16_t>(kRegTpcSrf0 + 32u * 4u);           // 0xBBA0

inline bool is_tpc_tensor_lo_reg(uint16_t reg) noexcept {
    if (reg < ::ge::kRegTpcTensor0Base) return false;
    const uint32_t rel = static_cast<uint32_t>(reg - ::ge::kRegTpcTensor0Base);
    if (rel >= 16u * sizeof(::ge::BlockTpcTensor)) return false;
    return (rel % sizeof(::ge::BlockTpcTensor)) == 0u;
}

inline bool is_mme_base_lo_reg(uint16_t reg) noexcept {
    return reg == ::ge::kRegMmeBaseAddrCout1Lo ||
           reg == static_cast<uint16_t>(::ge::kRegMmeBaseAddrCout1Lo + 0x08u) ||
           reg == static_cast<uint16_t>(::ge::kRegMmeBaseAddrCout1Lo + 0x10u) ||
           reg == static_cast<uint16_t>(::ge::kRegMmeBaseAddrCout1Lo + 0x18u);
}

inline bool is_tpc_srf_reg(uint16_t reg) noexcept {
    return reg >= kRegTpcSrf0 && reg < kRegTpcSrfEnd && (((reg - kRegTpcSrf0) & 3u) == 0u);
}

inline bool match_va_sentinel_ex(uint64_t observed,
                                 EcbPatchTag& out_tag,
                                 int64_t& out_addend,
                                 uint8_t& out_slot,
                                 uint8_t& out_kind) noexcept {
    out_slot = 0u;
    out_kind = 0u;
    for (uint16_t t = 1u; t < static_cast<uint16_t>(EcbPatchTag::kPerExpertFp4); ++t) {
        const auto     tag  = static_cast<EcbPatchTag>(t);
        const uint64_t sent = make_ecb_sentinel_va(tag);
        const int64_t  diff = static_cast<int64_t>(observed) - static_cast<int64_t>(sent);
        if (diff >= -static_cast<int64_t>(kEcbSentinelMaxDelta) &&
            diff <= static_cast<int64_t>(kEcbSentinelMaxDelta)) {
            out_tag    = tag;
            out_addend = diff;
            return true;
        }
    }
    constexpr uint32_t kTotalPerExp =
        kDirectDecodeMaxExactKSmall * static_cast<uint32_t>(PerExpertFp4Kind::kCount);
    const int64_t rel = static_cast<int64_t>(observed) - static_cast<int64_t>(kEcbPerExpertSentinelBase);
    if (rel >= -static_cast<int64_t>(kEcbPerExpertMaxDelta)) {
        const uint64_t shifted = static_cast<uint64_t>(rel + static_cast<int64_t>(kEcbPerExpertMaxDelta));
        const uint64_t idx     = shifted / kEcbPerExpertSentinelStride;
        if (idx < kTotalPerExp) {
            const uint64_t sent = kEcbPerExpertSentinelBase + idx * kEcbPerExpertSentinelStride;
            const int64_t  diff = static_cast<int64_t>(observed) - static_cast<int64_t>(sent);
            if (diff >= -static_cast<int64_t>(kEcbPerExpertMaxDelta) &&
                diff <= static_cast<int64_t>(kEcbPerExpertMaxDelta)) {
                out_tag    = EcbPatchTag::kPerExpertFp4;
                out_addend = diff;
                out_slot   = static_cast<uint8_t>(idx / static_cast<uint64_t>(PerExpertFp4Kind::kCount));
                out_kind   = static_cast<uint8_t>(idx % static_cast<uint64_t>(PerExpertFp4Kind::kCount));
                return true;
            }
        }
    }
    return false;
}

inline bool match_va_sentinel(uint64_t observed, EcbPatchTag& out_tag, int64_t& out_addend) noexcept {
    uint8_t sl = 0u, kd = 0u;
    return match_va_sentinel_ex(observed, out_tag, out_addend, sl, kd);
}

inline bool match_srf_sentinel_ex(uint32_t observed, EcbPatchTag& out_tag, int64_t& out_addend) noexcept {
    out_addend = 0LL;
    if ((observed & 0xFFFF0000u) == kEcbDirectRxFlagsSentinelPrefix) {
        out_tag    = EcbPatchTag::kDirectRxFlagsSrf;
        out_addend = static_cast<int64_t>(observed & 0x3Fu);
        return true;
    }
    for (uint16_t t = 1u; t < static_cast<uint16_t>(EcbPatchTag::kCount); ++t) {
        const auto tag = static_cast<EcbPatchTag>(t);
        if (observed == make_ecb_sentinel_srf(tag)) {
            out_tag = tag;
            return true;
        }
    }
    return false;
}

inline bool match_srf_sentinel(uint32_t observed, EcbPatchTag& out_tag) noexcept {
    int64_t addend = 0LL;
    return match_srf_sentinel_ex(observed, out_tag, addend);
}

// Walks a QMAN payload buffer at `[base_off, base_off + payload_bytes)` inside `img`, recording
// every TPC tensor VA, TPC SRF word, and MME base VA matching a registered sentinel.
inline bool scan_qman_payload_block(const uint8_t* img,
                                    size_t img_size,
                                    uint32_t base_off,
                                    uint32_t payload_bytes,
                                    bool is_mme,
                                    std::vector<EcbPatchSite>& out_sites,
                                    std::string* err = nullptr) {
    if (static_cast<size_t>(base_off) + static_cast<size_t>(payload_bytes) > img_size) {
        if (err != nullptr) *err = "QMAN payload block extends beyond ECB image";
        return false;
    }
    // Track isolated WREG32 low-word writes when low/high are emitted in separate packets.
    uint16_t pending_lo_reg = 0u;
    uint32_t pending_lo_off = kDirectDecodeInvalidOffset;
    uint32_t pending_lo_val = 0u;

    uint32_t pos = 0u;
    while (pos + 8u <= payload_bytes) {
        const uint32_t abs_pos = base_off + pos;
        uint32_t w0 = 0u;
        uint32_t w1 = 0u;
        std::memcpy(&w0, img + abs_pos, 4u);
        std::memcpy(&w1, img + abs_pos + 4u, 4u);
        const uint32_t opcode = (w1 >> 24u) & 0x1Fu;

        if (opcode == ::ge::kQmanWreg32) {
            const uint16_t reg = static_cast<uint16_t>((w1 >> 8u) & 0xFFFFu);
            if (!is_mme && is_tpc_srf_reg(reg)) {
                EcbPatchTag tag = EcbPatchTag::kNone;
                int64_t addend  = 0LL;
                if (match_srf_sentinel_ex(w0, tag, addend)) {
                    out_sites.push_back(EcbPatchSite{tag, abs_pos, kDirectDecodeInvalidOffset, addend, true});
                }
            } else if ((!is_mme && is_tpc_tensor_lo_reg(reg)) || (is_mme && is_mme_base_lo_reg(reg))) {
                pending_lo_reg = reg;
                pending_lo_off = abs_pos;
                pending_lo_val = w0;
            } else if (pending_lo_off != kDirectDecodeInvalidOffset &&
                       reg == static_cast<uint16_t>(pending_lo_reg + 4u)) {
                const uint64_t va = static_cast<uint64_t>(pending_lo_val) | (static_cast<uint64_t>(w0) << 32u);
                EcbPatchTag tag = EcbPatchTag::kNone;
                int64_t addend  = 0LL;
                uint8_t eslot = 0u, ekind = 0u;
                if (match_va_sentinel_ex(va, tag, addend, eslot, ekind)) {
                    out_sites.push_back(EcbPatchSite{tag, pending_lo_off, abs_pos, addend, false, eslot, ekind});
                }
                pending_lo_off = kDirectDecodeInvalidOffset;
            } else {
                pending_lo_off = kDirectDecodeInvalidOffset;
            }
            pos += 8u;
        } else if (opcode == ::ge::kQmanWregBulk) {
            const uint32_t size64    = w0 & 0xFFFFu;
            const uint16_t start_reg = static_cast<uint16_t>((w1 >> 8u) & 0xFFFFu);
            const uint32_t pkt_bytes = 8u + size64 * 8u;
            if (pos + pkt_bytes > payload_bytes) {
                if (err != nullptr) *err = "WREG_BULK packet overflows QMAN payload block";
                return false;
            }
            const uint32_t data_abs = abs_pos + 8u;
            const uint32_t num_dw   = size64 * 2u;

            // Handle split low(WREG32) + high(first DW of WREG_BULK) pattern used by DirectScalCard!
            if (pending_lo_off != kDirectDecodeInvalidOffset && num_dw >= 1u &&
                start_reg == static_cast<uint16_t>(pending_lo_reg + 4u)) {
                uint32_t hi = 0u;
                std::memcpy(&hi, img + data_abs, 4u);
                const uint64_t va = static_cast<uint64_t>(pending_lo_val) | (static_cast<uint64_t>(hi) << 32u);
                EcbPatchTag tag = EcbPatchTag::kNone;
                int64_t addend  = 0LL;
                uint8_t eslot = 0u, ekind = 0u;
                if (match_va_sentinel_ex(va, tag, addend, eslot, ekind)) {
                    out_sites.push_back(EcbPatchSite{tag, pending_lo_off, data_abs, addend, false, eslot, ekind});
                }
            }
            pending_lo_off = kDirectDecodeInvalidOffset;

            for (uint32_t d = 0u; d < num_dw; ++d) {
                const uint16_t reg = static_cast<uint16_t>(start_reg + d * 4u);
                const uint32_t off = data_abs + d * 4u;
                if (!is_mme && is_tpc_srf_reg(reg)) {
                    uint32_t sval = 0u;
                    std::memcpy(&sval, img + off, 4u);
                    EcbPatchTag tag = EcbPatchTag::kNone;
                    int64_t addend  = 0LL;
                    if (match_srf_sentinel_ex(sval, tag, addend)) {
                        out_sites.push_back(EcbPatchSite{tag, off, kDirectDecodeInvalidOffset, addend, true, 0u, 0u});
                    }
                } else if (d + 1u < num_dw &&
                           ((!is_mme && is_tpc_tensor_lo_reg(reg)) || (is_mme && is_mme_base_lo_reg(reg)))) {
                    uint32_t lo = 0u;
                    uint32_t hi = 0u;
                    std::memcpy(&lo, img + off, 4u);
                    std::memcpy(&hi, img + off + 4u, 4u);
                    const uint64_t va = static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32u);
                    EcbPatchTag tag = EcbPatchTag::kNone;
                    int64_t addend  = 0LL;
                    uint8_t eslot = 0u, ekind = 0u;
                    if (match_va_sentinel_ex(va, tag, addend, eslot, ekind)) {
                        out_sites.push_back(EcbPatchSite{tag, off, off + 4u, addend, false, eslot, ekind});
                    }
                }
            }
            pos += pkt_bytes;
        } else if (opcode == ::ge::kQmanMsgLong) {
            pending_lo_off = kDirectDecodeInvalidOffset;
            if (pos + 16u > payload_bytes) break;
            pos += 16u;
        } else if (opcode == ::ge::kQmanMsgShort || opcode == ::ge::kQmanFence || opcode == ::ge::kQmanNop) {
            pending_lo_off = kDirectDecodeInvalidOffset;
            pos += 8u;
        } else {
            // Unrecognized padding / end of stream
            break;
        }
    }
    return true;
}

// Scans a complete Gaudi 2 Static+Dynamic ECB image (`tpc_img` or `mme_img`) produced by
// `ge::compile_chain_images` (or `build_synthetic_ecb_image`), walking all unique
// `EngCmdStaticDescV2` QMAN payload spans to locate every patchable VA and SRF offset.
inline bool scan_ecb_image_for_patches(const std::vector<uint8_t>& img,
                                       uint16_t stat_chunks,
                                       uint16_t eng_off_chunks,
                                       uint32_t num_engines,
                                       bool single_static,
                                       bool is_mme,
                                       std::vector<EcbPatchSite>& out_sites,
                                       std::string* err = nullptr,
                                       bool has_dyn_hbm_qman = false) {
    out_sites.clear();
    if (img.empty()) return true;
    const uint32_t stat_base = static_cast<uint32_t>(stat_chunks) * ::ge::kEcbChunkBytes;
    if (stat_base >= img.size()) {
        if (err != nullptr) *err = "Static ECB base exceeds image size";
        return false;
    }

    // Deduplicate identical (addr_offset, size) QMAN blocks referenced by multiple engines.
    std::vector<std::pair<uint32_t, uint32_t>> seen_spans;
    const uint32_t n_lists = std::max(1u, num_engines);
    (void)single_static;

    for (uint32_t e = 0u; e < n_lists; ++e) {
        const uint32_t list_off = stat_base + e * static_cast<uint32_t>(eng_off_chunks) * ::ge::kEcbChunkBytes;
        if (list_off + sizeof(::ge::EngCmdListSize) > img.size()) continue;

        ::ge::EngCmdListSize hdr{};
        std::memcpy(&hdr, img.data() + list_off, sizeof(hdr));
        if (hdr.cmd_type != ::ge::kEcbListSize || hdr.list_size < 4u ||
            static_cast<size_t>(list_off) + hdr.list_size > img.size()) {
            if (err != nullptr) *err = "Malformed EngCmdListSize header in Static ECB";
            return false;
        }

        uint32_t p = list_off + 4u;
        const uint32_t end = list_off + hdr.list_size;
        while (p + 4u <= end) {
            uint32_t dw = 0u;
            std::memcpy(&dw, img.data() + p, 4u);
            const uint32_t cmd_type = dw & 0xFu;
            if (cmd_type == ::ge::kEcbStaticDescV2) {
                if (p + sizeof(::ge::EngCmdStaticDescV2) > end) break;
                ::ge::EngCmdStaticDescV2 sd{};
                std::memcpy(&sd, img.data() + p, sizeof(sd));
                p += sizeof(::ge::EngCmdStaticDescV2);
                if (has_dyn_hbm_qman && sd.addr_index == ::ge::kDynHbmQmanRecipeBaseIndex) {
                    continue; // Device-generated HBM QMAN stage lives in recipe_base[1], not inside img
                }
                const std::pair<uint32_t, uint32_t> span{sd.addr_offset, static_cast<uint32_t>(sd.size)};
                if (sd.size >= 8u &&
                    std::find(seen_spans.begin(), seen_spans.end(), span) == seen_spans.end()) {
                    seen_spans.push_back(span);
                    if (!scan_qman_payload_block(img.data(), img.size(), sd.addr_offset, sd.size,
                                                 is_mme, out_sites, err)) {
                        return false;
                    }
                }
            } else if (cmd_type == ::ge::kEcbNop) {
                ::ge::EngCmdNop np{};
                std::memcpy(&np, img.data() + p, sizeof(np));
                p += 4u + np.padding * 4u;
            } else if (cmd_type == ::ge::kEcbSchedDma || cmd_type == ::ge::kEcbSchedDmaV2 ||
                       cmd_type == ::ge::kEcbCmdBanzMoeExec) {
                p += 8u;
            } else {
                p += 4u;
            }
        }
    }
    return true;
}

// Standalone header-only Gaudi 2 Static+Dynamic ECB builder for unit/parity tests (emits genuine
// EngCmdListSize + EngCmdStaticDescV2 + QMAN WREG_BULK TPC/MME descriptor payloads).
inline bool build_synthetic_chain_ecb(const std::vector<::ge::ChainOpSpec>& ops,
                                      ::ge::CompiledChainImages& out,
                                      std::string* err = nullptr,
                                      uint64_t mme_rw_qman_hbm_va = 0ULL,
                                      uint64_t tpc_rw_qman_hbm_va = 0ULL) {
    out = ::ge::CompiledChainImages{};
    std::vector<uint8_t> tpc_payload;
    std::vector<uint8_t> mme_payload;
    struct SynthDesc {
        uint32_t off        = 0u;
        uint32_t sz         = 0u;
        uint8_t  addr_index = 0u;
        bool     abs_off    = false;
    };
    std::vector<SynthDesc> tpc_descs;
    std::vector<SynthDesc> mme_descs;

    auto append_wreg_bulk = [](std::vector<uint8_t>& buf, uint16_t reg, const uint32_t* dws, uint32_t num_dws) {
        const uint32_t qwords = (num_dws + 1u) / 2u;
        ::ge::QmanPacketWregBulkHdr hdr{};
        hdr.size64     = static_cast<uint16_t>(qwords);
        hdr.reg_offset = reg;
        hdr.opcode     = ::ge::kQmanWregBulk;
        const size_t base = buf.size();
        buf.resize(base + 8u + static_cast<size_t>(qwords) * 8u, 0u);
        std::memcpy(buf.data() + base, &hdr, sizeof(hdr));
        std::memcpy(buf.data() + base + 8u, dws, static_cast<size_t>(num_dws) * 4u);
    };

    for (const ::ge::ChainOpSpec& op : ops) {
        ++out.op_count;
        if (op.wait_sob_mask != 0u) ++out.barrier_count;
        if (op.engine_group == ::ge::kScalGroupTpc) {
            ++out.tpc_op_count;
            const uint32_t start = static_cast<uint32_t>(tpc_payload.size());
            for (size_t ti = 0u; ti < op.tpc.tensors.size(); ++ti) {
                const uint16_t reg = static_cast<uint16_t>(
                    ::ge::kRegTpcTensor0Base + ti * sizeof(::ge::BlockTpcTensor));
                uint32_t raw[20];
                std::memcpy(raw, &op.tpc.tensors[ti], sizeof(raw));
                append_wreg_bulk(tpc_payload, reg, raw, 20u);
            }
            ::ge::BlockTpcNonTensorDesc ntd{};
            ntd.kernel_base_address_low  = static_cast<uint32_t>(op.tpc.kernel_text_hbm_va & 0xFFFFFFFFULL);
            ntd.kernel_base_address_high = static_cast<uint32_t>(op.tpc.kernel_text_hbm_va >> 32u);
            const size_t nsrf            = std::min<size_t>(op.tpc.srfs.size(), 32u);
            for (size_t s = 0u; s < nsrf; ++s) ntd.srf[s] = op.tpc.srfs[s];
            uint32_t ntd_raw[53];
            std::memcpy(ntd_raw, &ntd, sizeof(ntd_raw));
            append_wreg_bulk(tpc_payload, ::ge::kRegTpcNonTensorBase, ntd_raw, 52u);
            const uint32_t sz = static_cast<uint32_t>(tpc_payload.size()) - start;
            if (sz > ::ge::kMaxEngStaticDescBytes) {
                if (err != nullptr) *err = "Synthetic TPC descriptor exceeds 8191 B";
                return false;
            }
            tpc_descs.push_back(SynthDesc{start, sz, 0u, false});
            if ((op.flags & ::ge::kChainOpDynHbmTpcTrigger) != 0u) {
                if (!::ge::is_valid_g2_hbm_qman_va(tpc_rw_qman_hbm_va)) {
                    if (err != nullptr) *err = "Synthetic kChainOpDynHbmTpcTrigger requires valid HBM tpc_rw_qman_hbm_va";
                    return false;
                }
                if (op.dyn_tpc_qman_size == 0u || op.dyn_tpc_qman_size > ::ge::kDynHbmQmanMaxStageBytes ||
                    (op.dyn_tpc_qman_size & 7u) != 0u || (op.dyn_tpc_qman_off & 255u) != 0u) {
                    if (err != nullptr) *err = "Synthetic kChainOpDynHbmTpcTrigger invalid dyn_tpc_qman_off/size";
                    return false;
                }
                ++out.dyn_hbm_tpc_count;
                tpc_descs.push_back(SynthDesc{op.dyn_tpc_qman_off, op.dyn_tpc_qman_size,
                                              ::ge::kDynHbmQmanRecipeBaseIndex, true});
            }
        } else if (op.engine_group == ::ge::kScalGroupMme) {
            ++out.mme_op_count;
            if (op.kind == ::ge::ChainOpKind::kDynHbmQmanMme) {
                if (!::ge::is_valid_g2_hbm_qman_va(mme_rw_qman_hbm_va)) {
                    if (err != nullptr) *err = "Synthetic kDynHbmQmanMme requires valid HBM mme_rw_qman_hbm_va";
                    return false;
                }
                ++out.dyn_hbm_qman_count;
                const uint32_t sz = (op.mme_engine_mask & 1u) ? op.dyn_qman_size[0] : op.dyn_qman_size[1];
                const uint32_t of = (op.mme_engine_mask & 1u) ? op.dyn_qman_off[0] : op.dyn_qman_off[1];
                if (sz == 0u || sz > ::ge::kDynHbmQmanMaxStageBytes || (sz & 7u) != 0u || (of & 255u) != 0u) {
                    if (err != nullptr) *err = "Synthetic kDynHbmQmanMme invalid dyn_qman_off/size";
                    return false;
                }
                mme_descs.push_back(SynthDesc{of, sz, ::ge::kDynHbmQmanRecipeBaseIndex, true});
            } else {
                const uint32_t start = static_cast<uint32_t>(mme_payload.size());
                std::array<uint32_t, 182> dws{};
                if (op.mme_tmpl != nullptr && !op.mme_tmpl->dwords.empty()) {
                    const size_t n = std::min(dws.size(), op.mme_tmpl->dwords.size());
                    std::memcpy(dws.data(), op.mme_tmpl->dwords.data(), n * sizeof(uint32_t));
                }
                const int64_t da = (op.mme_tmpl != nullptr) ? op.mme_tmpl->delta_a : 0LL;
                const int64_t db = (op.mme_tmpl != nullptr) ? op.mme_tmpl->delta_b : 0LL;
                const int64_t dc = (op.mme_tmpl != nullptr) ? op.mme_tmpl->delta_c : 0LL;
                auto stamp64 = [&](size_t dw_idx, uint64_t va) {
                    dws[dw_idx]      = static_cast<uint32_t>(va & 0xFFFFFFFFULL);
                    dws[dw_idx + 1u] = static_cast<uint32_t>(va >> 32u);
                };
                stamp64(0u, op.mme_addr_cout1);
                stamp64(2u, static_cast<uint64_t>(static_cast<int64_t>(op.mme_addr_c) + dc));
                stamp64(4u, static_cast<uint64_t>(static_cast<int64_t>(op.mme_addr_a) + da));
                stamp64(6u, static_cast<uint64_t>(static_cast<int64_t>(op.mme_addr_b) + db));
                append_wreg_bulk(mme_payload, ::ge::kRegMmeBaseAddrCout1Lo, dws.data(), 182u);
                const uint32_t sz = static_cast<uint32_t>(mme_payload.size()) - start;
                mme_descs.push_back(SynthDesc{start, sz, 0u, false});
            }
        }
    }
    if (out.dyn_hbm_qman_count > 0u || mme_rw_qman_hbm_va != 0ULL) {
        out.mme_rw_qman_hbm_va = mme_rw_qman_hbm_va;
    }
    if (out.dyn_hbm_tpc_count > 0u || tpc_rw_qman_hbm_va != 0ULL) {
        out.tpc_rw_qman_hbm_va = tpc_rw_qman_hbm_va;
    }

    auto assemble = [](const std::vector<uint8_t>& payload,
                       const std::vector<SynthDesc>& descs,
                       std::vector<uint8_t>& img,
                       uint16_t& stat_chunks) {
        if (descs.empty()) return;
        // Chunk 0 (256 B): Dynamic ECB NOP(switch_cq=1).
        // Chunk 1..S: Static ECB EngCmdListSize + EngCmdStaticDescV2s (padded to 256 B).
        // Payload immediately follows Static ECB.
        stat_chunks = 1u;
        const uint32_t raw_stat_bytes = 4u + static_cast<uint32_t>(descs.size()) * sizeof(::ge::EngCmdStaticDescV2);
        const uint32_t stat_bytes     = static_cast<uint32_t>(dd_align_up(raw_stat_bytes, ::ge::kEcbChunkBytes));
        const uint32_t payload_base   = ::ge::kEcbChunkBytes + stat_bytes;
        const uint32_t total_bytes    = static_cast<uint32_t>(
            dd_align_up(payload_base + static_cast<uint32_t>(payload.size()), ::ge::kEcbChunkBytes));

        img.assign(total_bytes, 0u);
        ::ge::EngCmdListSize dyn_ls{};
        dyn_ls.cmd_type  = ::ge::kEcbListSize;
        dyn_ls.list_size = ::ge::kEcbChunkBytes;
        std::memcpy(img.data(), &dyn_ls, sizeof(dyn_ls));
        ::ge::EngCmdNop dyn_nop{};
        dyn_nop.cmd_type  = ::ge::kEcbNop;
        dyn_nop.switch_cq = 1u;
        dyn_nop.padding   = (::ge::kEcbChunkBytes - 8u) / 4u;
        std::memcpy(img.data() + 4u, &dyn_nop, sizeof(dyn_nop));

        ::ge::EngCmdListSize stat_ls{};
        stat_ls.cmd_type  = ::ge::kEcbListSize;
        stat_ls.list_size = stat_bytes;
        std::memcpy(img.data() + ::ge::kEcbChunkBytes, &stat_ls, sizeof(stat_ls));

        uint32_t cur = ::ge::kEcbChunkBytes + 4u;
        for (const SynthDesc& d : descs) {
            ::ge::EngCmdStaticDescV2 sd{};
            sd.cmd_type    = ::ge::kEcbStaticDescV2;
            sd.cpu_index   = ::ge::kCpuIndexAll;
            sd.size        = static_cast<uint16_t>(d.sz);
            sd.addr_index  = d.addr_index;
            sd.addr_offset = d.abs_off ? d.off : (payload_base + d.off);
            std::memcpy(img.data() + cur, &sd, sizeof(sd));
            cur += sizeof(sd);
        }
        if (cur < ::ge::kEcbChunkBytes + stat_bytes) {
            ::ge::EngCmdNop pad{};
            pad.cmd_type = ::ge::kEcbNop;
            pad.padding  = (::ge::kEcbChunkBytes + stat_bytes - cur - 4u) / 4u;
            std::memcpy(img.data() + cur, &pad, sizeof(pad));
        }
        std::memcpy(img.data() + payload_base, payload.data(), payload.size());
    };

    assemble(tpc_payload, tpc_descs, out.tpc_img, out.tpc_stat_chunks);
    assemble(mme_payload, mme_descs, out.mme_img, out.mme_stat_chunks);
    out.tpc_single_static = true;
    out.mme_single_static = true;
    return true;
}

} // namespace detail_ecb

// Persistent Host-ECB chain image (resides in PCIe-mapped host RAM so patches take < 0.2..10 us
// with zero PDMA staging and zero chain recompile).
struct PatchedHostEcbChain {
    std::vector<uint8_t> tpc_cpu_copy;
    std::vector<uint8_t> mme_cpu_copy;
    uint8_t*             tpc_host_ptr = nullptr;
    uint8_t*             mme_host_ptr = nullptr;
    ::ge::PreparedChain  prepared{};
    EcbPatchTable        patches{};
    uint32_t             op_count      = 0u;
    uint32_t             tpc_op_count  = 0u;
    uint32_t             mme_op_count  = 0u;
    uint32_t             barrier_count = 0u;
    // Kernel VA every TPC engine runs first AND last in this chain (each TPC op covers all engines with the
    // same kernel); 0 when the chain mixes kernels or leaves an engine out. The only fact a warm entry needs.
    uint64_t             uniform_isa          = 0ULL;
    bool                 warm_entry           = false; // Compiled without the first-op I-cache invalidate
    uint32_t             direct_rx_base_flags = 0u;    // Baseline SRF 1 `flags` for hc_fused_fp8 Op 0
    bool                 has_direct_rx_sites  = false; // True => Host-ECB patchable Direct-RX T1/T10/SRF1 present
    bool                 valid                = false;

    uint8_t* tpc_mutable_ptr() noexcept {
        return (tpc_host_ptr != nullptr) ? tpc_host_ptr : (tpc_cpu_copy.empty() ? nullptr : tpc_cpu_copy.data());
    }
    uint8_t* mme_mutable_ptr() noexcept {
        return (mme_host_ptr != nullptr) ? mme_host_ptr : (mme_cpu_copy.empty() ? nullptr : mme_cpu_copy.data());
    }
    bool direct_rx_patchable() const noexcept {
        return valid && has_direct_rx_sites &&
               (tpc_host_ptr != nullptr || !tpc_cpu_copy.empty());
    }
    size_t tpc_bytes() const noexcept { return prepared.tpc_image_bytes; }
    size_t mme_bytes() const noexcept { return prepared.mme_image_bytes; }
    size_t image_bytes() const noexcept { return tpc_bytes() + mme_bytes(); }

    bool patch(const EcbPatchValues& vals, size_t* patched_count = nullptr) noexcept {
        if (!valid) return false;
        return patches.apply(tpc_mutable_ptr(), tpc_bytes(), mme_mutable_ptr(), mme_bytes(), vals, patched_count);
    }
};

// ============================================================================
// 6. Runtime Bindings: Kernels, Layer Weights, MME Templates & Dynamic Step Args
// ============================================================================

struct DirectDecodeKernelEntry {
    uint64_t hbm_va    = 0ULL;
    uint64_t code_hash = 0ULL;
    bool     small_vlm = false;
    bool     valid() const noexcept { return hbm_va != 0ULL; }
};

struct DirectDecodeKernelBank {
    // 6 fused <32 KiB decode ELFs
    DirectDecodeKernelEntry hc_fused_fp8;      // banz_dsv4_dec_hc_fused_fp8 (10T, 5 SRF)
    DirectDecodeKernelEntry attn_glue_bf16;    // banz_dsv4_dec_attn_glue_bf16 (13T, 4 SRF)
    DirectDecodeKernelEntry dq_pcie_send_bf16; // banz_dsv4_dec_dq_pcie_send_bf16 (8T, 5 SRF; M0=PCIe send, M1=Softmax)
    DirectDecodeKernelEntry mla_pv_oq_bf16;    // banz_dsv4_dec_mla_pv_oq_bf16 (9T, 2 SRF)
    DirectDecodeKernelEntry route_rmw_i32;     // banz_dsv4_dec_route_rmw_i32 (8T, 6 SRF)
    DirectDecodeKernelEntry rmw_2op_f8;        // banz_dsv4_dec_rmw_2op_f8 (15T, 7 SRF; M0/M1/M2)
    // 4 resident core ELFs
    DirectDecodeKernelEntry bf16_to_f8_row;    // banz_dsv4_bf16_to_f8_row (4T, 3 SRF; M1 grouped rescale, M3 quant)
    DirectDecodeKernelEntry hc_sinkhorn_f32;   // mhc_sinkhorn_f32 (7T, 5 SRF)
    DirectDecodeKernelEntry shared_mid_f8;     // banz_dsv4_shared_mid_f8 (5T, 4 SRF)
    DirectDecodeKernelEntry router_f32;        // banz_dsv4_router_f32 (6T, 5 SRF)
    // 4 optional auxiliary ELFs (KV-source compression, Engram & live paged-attention O-quant)
    DirectDecodeKernelEntry csa_pool_f32;      // banz_dsv41_csa_pool_f32 (7T, 1 SRF)
    DirectDecodeKernelEntry kv_write_bf16;     // banz_dsv41_kv_write_bf16 (5T, 2 SRF)
    DirectDecodeKernelEntry engram_gate_bf16;  // banz_dsv4_engram_gate_bf16 (5T, 4 SRF)
    DirectDecodeKernelEntry kv_prep_fused_bf16;// banz_dsv4_kv_prep_fused_bf16 (7T, 4 SRF; Mode 1/3 O-inv-rope+quant)
    // Optional: the StepExecutor's collapse + RMSNorm + per-32 act_quant kernel (5T or 13T, 2 SRF)
    DirectDecodeKernelEntry hc_norm_q32;            // banz_dsv4_hc_norm_q32_bf16
    // Optional: batched MME paged-attention ELFs (`BANZ_DSV41_DD_MME_ATTN=1`)
    DirectDecodeKernelEntry kv_gather_bf16;         // banz_dsv4_kv_gather_bf16 (5T, 2 SRF in mode 0)
    DirectDecodeKernelEntry mme_dsa_softmax_bf16;   // banz_mme_dsa_softmax_bf16 (4T, 9 SRF)
    DirectDecodeKernelEntry mme_prefill_flash_sink; // banz_mme_prefill_flash_sink_bf16 (8T, 13 SRF)
    DirectDecodeKernelEntry dd_kv_keylist;          // banz_dsv4_dd_kv_keylist (7T, 8 SRF; on-device key list)
    // Optional fused adjacent-serial TPC kernels (`BANZ_DSV41_FUSED_TPC_OPS=1`)
    DirectDecodeKernelEntry hc_stage_q32;           // banz_dsv4_dec_hc_stage_q32_bf16 (10T or 11T, 3 SRF)
    DirectDecodeKernelEntry dq_sinkhorn_bf16;       // banz_dsv4_dec_dq_sinkhorn_bf16 (11T, 7 SRF)
    // The loaded `rmw_2op_f8` ELF takes an intermediate that ends in a 64 wide tail (Mode 1 SwiGLU and the `w2`
    // unpack at 576 = 2 x 256 + 64). The session vouches for it; an ELF built before the tail must leave it false.
    bool                    rmw_inter_tail64 = false;

    bool core_complete() const noexcept {
        return hc_fused_fp8.valid() && attn_glue_bf16.valid() && dq_pcie_send_bf16.valid() &&
               mla_pv_oq_bf16.valid() && route_rmw_i32.valid() && rmw_2op_f8.valid() &&
               bf16_to_f8_row.valid() && hc_sinkhorn_f32.valid() && shared_mid_f8.valid() &&
               router_f32.valid();
    }
    bool mme_attn_complete() const noexcept {
        return kv_gather_bf16.valid() && mme_dsa_softmax_bf16.valid() && mme_prefill_flash_sink.valid();
    }
};

struct DirectDecodeMmeBank {
    // Dense FP8_143 -> BF16 projections
    ::ge::MmeDescriptorTemplate qkv_a{};
    ::ge::MmeDescriptorTemplate q_b{};
    ::ge::MmeDescriptorTemplate o_a{};       // 2-group FP8_143 BGEMM (`attn_o_a_proj`, batch=2)
    ::ge::MmeDescriptorTemplate o_b{};
    ::ge::MmeDescriptorTemplate shared_up{};
    ::ge::MmeDescriptorTemplate shared_down{};

    // BF16 Attention & Auxiliary projections (strictly BF16 per BANZ_DSV41_MME_ATTN_FP8=0!)
    ::ge::MmeDescriptorTemplate o_a_bf16{};  // Optional BF16 2-group BGEMM when BANZ_DSV41_DENSE_FP8_ATTN_OA=0
    ::ge::MmeDescriptorTemplate hc_proj_bf16{};
    ::ge::MmeDescriptorTemplate router_bf16{};
    ::ge::MmeDescriptorTemplate mla_qk_w256_bf16{};
    ::ge::MmeDescriptorTemplate mla_pv_w256_bf16{};
    ::ge::MmeDescriptorTemplate mla_qk_w512_bf16{};
    ::ge::MmeDescriptorTemplate mla_pv_w512_bf16{};

    // Routed MoE FP8_143 -> BF16 (weight operand B in SRAM)
    ::ge::MmeDescriptorTemplate moe_w13_cap8{};
    ::ge::MmeDescriptorTemplate moe_w2_cap8{};
    ::ge::MmeDescriptorTemplate moe_w13_cap32{};
    ::ge::MmeDescriptorTemplate moe_w2_cap32{};

    // Optional batched MME paged-attention BGEMM templates (`BANZ_DSV41_DD_MME_ATTN=1`, rows >= 24)
    uint32_t                    dd_mme_attn_keys = 0u;
    ::ge::MmeDescriptorTemplate dd_mme_attn_qk{}; // [g][16][512] x [g][keys][512] BF16 -> FP32
    ::ge::MmeDescriptorTemplate dd_mme_attn_pv{}; // [g][16][keys] x [g][keys][512] BF16 -> FP32

    static bool tmpl_ready(const ::ge::MmeDescriptorTemplate& t) noexcept {
        return t.key.m > 0u && t.key.k > 0u && t.key.n > 0u &&
               (!t.descs.empty() || t.dwords[0] != 0u || t.dwords[10] != 0u);
    }

    bool attn_ready() const noexcept {
        return tmpl_ready(qkv_a) && tmpl_ready(q_b) && (tmpl_ready(o_a) || tmpl_ready(o_a_bf16)) &&
               tmpl_ready(o_b) && tmpl_ready(mla_qk_w256_bf16) && tmpl_ready(mla_pv_w256_bf16);
    }
    bool moe_cap8_ready() const noexcept {
        return tmpl_ready(router_bf16) && tmpl_ready(shared_up) && tmpl_ready(shared_down) &&
               tmpl_ready(moe_w13_cap8) && tmpl_ready(moe_w2_cap8);
    }
    bool moe_cap32_ready() const noexcept {
        return tmpl_ready(moe_w13_cap32) && tmpl_ready(moe_w2_cap32);
    }
    bool dd_mme_attn_ready() const noexcept {
        return dd_mme_attn_keys > 0u && tmpl_ready(dd_mme_attn_qk) && tmpl_ready(dd_mme_attn_pv);
    }
};

struct DirectDecodeLayerWeights {
    // Attention norms & dense FP8 weights (aliased directly from `DenseFp8Cache` + `WeightAddrs`)
    uint64_t attn_norm_va      = 0ULL;
    uint64_t q_norm_va         = 0ULL;
    uint64_t kv_norm_va        = 0ULL;
    uint64_t attn_sink_va      = 0ULL;
    uint64_t qkv_a_w_va        = 0ULL;
    uint64_t qkv_a_s_va        = 0ULL;
    uint64_t q_b_w_va          = 0ULL;
    uint64_t q_b_s_va          = 0ULL;
    uint64_t o_a_w_va          = 0ULL;
    uint64_t o_a_s_va          = 0ULL;
    bool     o_a_is_fp8        = true; // false => o_a_w_va is BF16 attn_o_a_proj (o_a_s_va unread)
    uint64_t o_b_w_va          = 0ULL;
    uint64_t o_b_s_va          = 0ULL;

    // mHC projection weights (BF16 `fn` from `HcMixesMmeCache`, FP32 `scale`/`base` from `WeightAddrs`)
    uint64_t hc_attn_fn_va     = 0ULL;
    uint64_t hc_attn_scale_va  = 0ULL;
    uint64_t hc_attn_base_va   = 0ULL;
    uint64_t hc_ffn_fn_va      = 0ULL;
    uint64_t hc_ffn_scale_va   = 0ULL;
    uint64_t hc_ffn_base_va    = 0ULL;

    // FFN norms, Router & Shared Expert FP8 weights
    uint64_t ffn_norm_va       = 0ULL;
    uint64_t gate_weight_va    = 0ULL;
    uint64_t gate_bias_va      = 0ULL;
    uint64_t gate_bias_vl_va   = 0ULL; // Optional VL bias (defaults to gate_bias_va when 0)
    uint64_t shared_up_w_va    = 0ULL;
    uint64_t shared_up_s_va    = 0ULL;
    uint64_t shared_down_w_va  = 0ULL;
    uint64_t shared_down_s_va  = 0ULL;

    // Local Routed FP4 SWZ-0x100 MoE weights & PoT per-channel `c_code` / `c_scale`. EP4: 96 whole experts, local
    // l is expert `world * l + expert_start_idx`, I = 2304. TP4-sharded: all 384, local l is expert l, I = 576.
    uint32_t expert_start_idx  = 0u;
    uint32_t local_n_experts   = 96u;
    bool     fp4_contiguous_w13 = true; // false => separate per-expert .bnzw VAs patched via Host-ECB
    uint32_t fp4_w13_stride    = 0u; // Byte stride between consecutive local experts in fp4_pk13_va (0 -> dense)
    uint32_t fp4_s13_stride    = 0u; // Byte stride between consecutive local experts in fp4_st13_va (0 -> dense)
    uint32_t fp4_w2_stride     = 0u; // Byte stride between consecutive local experts in fp4_pk2_va  (0 -> dense)
    uint32_t fp4_s2_stride     = 0u; // Byte stride between consecutive local experts in fp4_st2_va  (0 -> dense)
    uint64_t fp4_pk13_va       = 0ULL; // U8  [2560, 4608, E] SWZ-0x100 packed w1||w3 (contiguous mode)
    uint64_t fp4_st13_va       = 0ULL; // U8  [160,  4608, E] UE8M0 block scales (contiguous mode)
    uint64_t fp4_cc13_va       = 0ULL; // U8  [4608, E]       PoT per-channel c_code (always contiguous)
    uint64_t fp4_cs13_va       = 0ULL; // F32 [4608, E]       PoT per-channel c_scale (always contiguous)
    uint64_t fp4_pk2_va        = 0ULL; // U8  [1152, 5120, E] SWZ-0x100 packed w2 (contiguous mode)
    uint64_t fp4_st2_va        = 0ULL; // U8  [72,   5120, E] UE8M0 block scales (contiguous mode)
    uint64_t fp4_cc2_va        = 0ULL; // U8  [5120, E]       PoT per-channel c_code (always contiguous)
    uint64_t fp4_cs2_va        = 0ULL; // F32 [5120, E]       PoT per-channel c_scale (always contiguous)
    // Per-local-expert VA tables supporting arbitrary non-contiguous `.bnzw` weight layouts (0 extra HBM!).
    // Sized for up to 384 experts/rank (supports both EP4 96/rank and TP4-sharded 384/rank).
    std::array<uint64_t, 384> w1_pk_va{};
    std::array<uint64_t, 384> w1_st_va{};
    std::array<uint64_t, 384> w3_pk_va{};
    std::array<uint64_t, 384> w3_st_va{};
    std::array<uint64_t, 384> w2_pk_va{};
    std::array<uint64_t, 384> w2_st_va{};

    // KV pool default bases & ring geometry (aliased directly from `r.views.kv[li]`)
    uint32_t kv_ring             = 128u;
    uint32_t kv_slots            = 1u;
    uint32_t kv_slot_elem_stride = 0u; // dim_3_stride in BF16 elements ((pool_rows / slots) * kv_row; 0 -> ring * 512)
    uint64_t win_kv_base_va      = 0ULL;
    uint64_t comp_kv_base_va     = 0ULL;
    uint64_t comp_kv_state_va    = 0ULL;
    uint64_t comp_sc_state_va    = 0ULL;

    bool valid() const noexcept {
        const bool base_ok = attn_norm_va != 0ULL && q_norm_va != 0ULL && kv_norm_va != 0ULL &&
                             attn_sink_va != 0ULL && qkv_a_w_va != 0ULL && qkv_a_s_va != 0ULL &&
                             q_b_w_va != 0ULL && q_b_s_va != 0ULL && o_a_w_va != 0ULL &&
                             (!o_a_is_fp8 || o_a_s_va != 0ULL) &&
                             o_b_w_va != 0ULL && o_b_s_va != 0ULL && ffn_norm_va != 0ULL &&
                             gate_weight_va != 0ULL && gate_bias_va != 0ULL &&
                             shared_up_w_va != 0ULL && shared_up_s_va != 0ULL &&
                             shared_down_w_va != 0ULL && shared_down_s_va != 0ULL &&
                             fp4_cc13_va != 0ULL && fp4_cs13_va != 0ULL &&
                             fp4_cc2_va != 0ULL && fp4_cs2_va != 0ULL &&
                             win_kv_base_va != 0ULL;
        if (!base_ok) return false;
        if (fp4_contiguous_w13) {
            return fp4_pk13_va != 0ULL && fp4_st13_va != 0ULL && fp4_pk2_va != 0ULL && fp4_st2_va != 0ULL;
        }
        if (local_n_experts == 0u || local_n_experts > w1_pk_va.size()) return false;
        for (uint32_t l = 0u; l < local_n_experts; ++l) {
            if (w1_pk_va[l] == 0ULL || w1_st_va[l] == 0ULL || w3_pk_va[l] == 0ULL ||
                w3_st_va[l] == 0ULL || w2_pk_va[l] == 0ULL || w2_st_va[l] == 0ULL) {
                return false;
            }
        }
        return true;
    }
};

struct DirectDecodeWorkspaceVas {
    // Persistent per-step HBM activation & control buffers
    uint64_t x_res_va            = 0ULL; // [H, 4, R] BF16 mHC residual stream
    uint64_t hc_raw_mixes_va     = 0ULL; // [R, 24] FP32 (token-fastest mixes_t for mhc_sinkhorn_f32)
    uint64_t hc_ms_va            = 0ULL; // [R] FP32 (4-stream mean square for mhc_sinkhorn_f32)
    uint64_t pre_mix_va          = 0ULL; // [R, 4] FP32 (token-fastest pre_t)
    uint64_t attn_hc_pre_va      = 0ULL; // [R, 4] FP32
    uint64_t attn_hc_post_va     = 0ULL; // [R, 4] FP32
    uint64_t attn_hc_comb_va     = 0ULL; // [R, 16] FP32
    uint64_t ffn_hc_post_va      = 0ULL; // [R, 4] FP32
    uint64_t ffn_hc_comb_va      = 0ULL; // [R, 16] FP32
    uint64_t rope_pos_va         = 0ULL; // [R] I32
    uint64_t kv_pos_va           = 0ULL; // [R] I32 (aliases rope_pos_va when 0)
    uint64_t row_slots_va        = 0ULL; // [R] I32 (chat slot per row)
    uint64_t is_image_va         = 0ULL; // [R] I32 (optional VL flag; aliases rope_pos_va when 0)
    uint64_t rope_base_tab_va    = 0ULL; // [128, max_seq] FP32 (64cos, 64sin from views.rope)
    uint64_t rope_yarn_tab_va    = 0ULL; // [128, max_seq] FP32 (sparse YaRN from views.rope; aliases base when 0)
    uint64_t win_mask_va         = 0ULL; // [256, R] BF16 (0.0 valid, -inf masked)
    uint64_t comp_mask_r1_va     = 0ULL; // [512, R] BF16
    uint64_t comp_mask_r2_va     = 0ULL; // [512, R] BF16
    uint64_t ffn_x_fp8_va        = 0ULL; // [H, R] FP8_143
    uint64_t ffn_x_scale_va      = 0ULL; // [R] FP32
    uint64_t se_out_hbm_va       = 0ULL; // [H, R] BF16 raw shared_down output (survives RMW SRAM multiplex)
    uint64_t se_hs_hbm_va        = 0ULL; // [R] FP32 shared_down input row_scale
    uint64_t topk_idx_va         = 0ULL; // [6, R] I32
    uint64_t topk_w_va           = 0ULL; // [6, R] FP32
    uint64_t rmw_meta_cap8_va    = 0ULL; // [9, 96] I32 ([0,s]=local_eid, [1..8,s]=tok_idx)
    uint64_t rmw_w_cap8_va       = 0ULL; // [8, 96] FP32
    uint64_t rmw_meta_cap32_va   = 0ULL; // [33, 96] I32 ([0,s]=local_eid, [1..32,s]=tok_idx)
    uint64_t rmw_w_cap32_va      = 0ULL; // [32, 96] FP32
    uint64_t dev_route_meta_va   = 0ULL; // [2] I32 on-device {n_used, total_rows}, or {n_cap8, n_cap32} on 2-tier buckets
    // Route set `g`'s tables and published counts (set 0 is the only one on an EP4 pack; see `kDirectDecodeMaxRouteSets`).
    constexpr uint64_t set_meta_cap8_va(uint32_t g) const noexcept {
        return rmw_meta_cap8_va + g * dd_route_meta_table_bytes(kDirectDecodeCapSmall, kDirectDecodeMaxM8Slots);
    }
    constexpr uint64_t set_w_cap8_va(uint32_t g) const noexcept {
        return rmw_w_cap8_va + g * dd_route_w_table_bytes(kDirectDecodeCapSmall, kDirectDecodeMaxM8Slots);
    }
    constexpr uint64_t set_meta_cap32_va(uint32_t g) const noexcept {
        return rmw_meta_cap32_va + g * dd_route_meta_table_bytes(kDirectDecodeCapLarge, kDirectDecodeMaxM32Slots);
    }
    constexpr uint64_t set_w_cap32_va(uint32_t g) const noexcept {
        return rmw_w_cap32_va + g * dd_route_w_table_bytes(kDirectDecodeCapLarge, kDirectDecodeMaxM32Slots);
    }
    constexpr uint64_t set_route_counts_va(uint32_t g) const noexcept {
        return dev_route_meta_va + g * kDirectDecodeRouteSetCountBytes;
    }
    uint64_t comm_acc_f32_va     = 0ULL; // [H, R] FP32 routed MoE partial accumulator (zeroed by Mode 2)
    // HBM communication buffers for rows >= 24 (900G RoceKsobCollective)
    uint64_t comm_tx_hbm_va      = 0ULL; // [H, R] BF16
    uint64_t comm_rx_hbm_va      = 0ULL; // [H, R] BF16
    // Optional HBM buffers for live L0/L1/L14 identity hc_ms and split index-source layers
    uint64_t zero_post_va        = 0ULL; // [R, 4] zeroed FP32 (enables L0/L1/L14 identity hc_ms in Mode 2)
    uint64_t idx_qr_fp8_va       = 0ULL; // [1280, R] FP8_143 HBM q_lat surviving kv_source/idx hook
    uint64_t idx_qr_s_va         = 0ULL; // [R] FP32 HBM q_lat scale surviving kv_source/idx hook
    uint64_t idx_q_all_va        = 0ULL; // [512, 16, R] BF16 HBM q_all surviving kv_source/idx hook
    // Optional HBM key-list & bitmask buffers for batched MME paged attention (`BANZ_DSV41_DD_MME_ATTN=1`)
    uint64_t dd_mme_attn_pb_va    = 0ULL; // I32 [keys, max_rows]
    uint64_t dd_mme_attn_sl_va    = 0ULL; // I32 [keys, max_rows]
    uint64_t dd_mme_attn_mask_va  = 0ULL; // U32 [keys / 32, max_rows]
    uint32_t dd_mme_attn_max_keys = 0u;   // Capacity in keys_per_row allocated in the 3 buffers above
    // PCIe-mapped host 4-byte mailbox where `banz_dsv4_dec_route_rmw_i32` writes `n_used` async!
    volatile uint32_t*      host_n_used_ptr          = nullptr;
    uint64_t                host_n_used_dev_va       = 0ULL;
    // 2-tier PCIe mailbox words right behind `host_n_used`: `[1]` = cap=32 tile count, `[2]` = route ABI tag.
    volatile uint32_t*      host_n_used_c32_ptr      = nullptr;
    uint64_t                host_n_used_c32_va       = 0ULL;
    volatile uint32_t*      host_route_abi_ptr       = nullptr;
    // Optional PCIe-mapped host views of `rmw_meta_cap8_va` / `rmw_meta_cap32_va` for zero-D2H eid lookup!
    const volatile int32_t* host_rmw_meta_cap8_ptr   = nullptr;
    const volatile int32_t* host_rmw_meta_cap32_ptr  = nullptr;

    bool valid() const noexcept {
        return x_res_va != 0ULL && hc_raw_mixes_va != 0ULL && hc_ms_va != 0ULL &&
               pre_mix_va != 0ULL && attn_hc_pre_va != 0ULL && attn_hc_post_va != 0ULL &&
               attn_hc_comb_va != 0ULL && ffn_hc_post_va != 0ULL && ffn_hc_comb_va != 0ULL &&
               rope_pos_va != 0ULL && row_slots_va != 0ULL && rope_base_tab_va != 0ULL &&
               win_mask_va != 0ULL && ffn_x_fp8_va != 0ULL && ffn_x_scale_va != 0ULL &&
               se_out_hbm_va != 0ULL && se_hs_hbm_va != 0ULL &&
               topk_idx_va != 0ULL && topk_w_va != 0ULL &&
               rmw_meta_cap8_va != 0ULL && rmw_w_cap8_va != 0ULL &&
               dev_route_meta_va != 0ULL && comm_acc_f32_va != 0ULL &&
               host_n_used_ptr != nullptr && host_n_used_dev_va != 0ULL;
    }
};

// Optional live-step boundary & special-layer callbacks preserving 100% coherence for
// Embedding, Engram (L1, L14), KV-source compression/indexer (L2, L8, L14, L20),
// MTP target taps (L37..L39), and Final RMSNorm + LM Head.
struct DirectDecodeStepHooks {
    using StepHookFn   = std::function<bool(std::string* err)>;
    using LayerHookFn  = std::function<bool(uint32_t layer_id, std::string* err)>;
    using PhaseDebugFn = std::function<void(uint32_t layer_id, const char* phase, uint64_t buf_va, size_t elems)>;

    StepHookFn   before_layers_fn;  // Embedding + L0 mHC pre + step mask/pos upload
    LayerHookFn  kv_source_layer_fn;// Compressed KV write + indexer on L2/L8/L14/L20
    LayerHookFn  engram_layer_fn;   // Engram wkv + engram_gate on L1/L14
    LayerHookFn  target_tap_fn;     // MTP hidden tap capture on L37/L38/L39
    StepHookFn   after_layers_fn;   // Final L39 post-FFN mHC + final norm + lm_head -> step.logits
    PhaseDebugFn debug_phase_fn;    // Optional 1-shot Layer-0 oracle capture (unset in prod)
    // Caller-certified: every bound hook orders its device work on force-ordered `compute0` with no
    // mid-step PDMA readback of in-flight compute outputs, allowing the engine to elide pre-hook drains.
    bool         async_ordered_hooks = false;
};

// Dynamic per-step metadata passed into `try_step(...)` (updated via Host-ECB in < 0.2 us/layer).
struct DirectDecodeStepRequest {
    uint32_t bucket_rows            = 0u;
    uint32_t active_rows            = 0u;
    uint32_t world_size             = kDirectDecodeWorldSize;
    uint32_t rank                   = 0u;
    uint32_t kv_pos                 = 0u;
    uint32_t seq_len                = 0u;
    uint32_t kv_ring                = 128u;
    bool     has_tree_meta          = false;
    bool     has_custom_rope_pos    = false;
    bool     is_mtp_graph           = false;
    // Live-session fail-closed coherence gates: when `require_full_step_hooks` is true,
    // `try_step` declines cleanly (returns false with empty err -> StepExecutor fallback)
    // unless every active model stage has its live callback attached in `hooks`.
    bool     require_full_step_hooks = false;
    bool     has_engram              = true;
    bool     has_kv_sources          = true;
    bool     has_index_sources       = false; // true => invoke kv_source_layer_fn on all 8 index-source layers
    bool     has_target_taps         = false;
    bool     profile_timing          = false; // true => collect per-phase attn/moe/ar/hooks microsecond breakdown
    DirectDecodeStepHooks hooks{};
    // Optional per-layer KV slot address overrides (when non-empty, size == num_layers).
    std::vector<uint64_t> layer_win_kv_va;
    std::vector<uint64_t> layer_comp_kv_va;
    // Optional per-layer batched MME attention key-list & mask overrides (empty => workspace buffers).
    std::vector<uint64_t> layer_dd_attn_pb_va;
    std::vector<uint64_t> layer_dd_attn_sl_va;
    std::vector<uint64_t> layer_dd_attn_mask_va;
};

struct DirectDecodeStepStats {
    uint32_t layers_executed     = 0u;
    uint32_t attn_chains_run     = 0u;
    uint32_t ffn_prep_chains_run = 0u;
    uint32_t rmw_moe_chains_run  = 0u;
    uint32_t fast_ar_calls        = 0u;
    uint32_t roce_ksob_calls      = 0u;
    uint32_t direct_rx_ar_calls   = 0u; // RoCE kSob ARs folded directly into hc_fused_fp8 (0 CCB2 pl_reduce)
    uint32_t roce_pl_reduce_calls = 0u; // Non-deferred RoCE kSob ARs that executed CCB2 pl_reduce
    uint32_t engram_hooks_run    = 0u;
    uint32_t kv_source_hooks_run = 0u;
    uint32_t target_tap_hooks_run= 0u;
    uint32_t host_breaks_in_attn = 0u; // Proven == 0
    uint32_t host_breaks_in_moe  = 0u; // Proven == 0
    uint32_t host_drains         = 0u; // Blocking host waits on in-flight chains
    uint32_t rmw_mid_drains      = 0u; // Drains forced by re-patching a full-size mid chunk (0 with a full ring)
    uint32_t warm_entry_chains   = 0u; // Chains launched without a first-op I-cache invalidate
    uint32_t route_reads         = 0u; // Per-layer route counts brought to the host (mailbox spin or D2H read)
    uint32_t vmoe_layers         = 0u; // Layers whose routed MoE ran as the inline on-card Vector-MoE chain
    uint32_t vmoe_a2_layers      = 0u; // Layers whose routed MoE ran as the 3-VPU-op A2 split two-ELF VMoE chain
    uint32_t tp4_pp_layers       = 0u; // Layers whose routed MoE ran via TP4 SRAM Ping-Pong + Device QMAN
    uint32_t ep4_pp_layers       = 0u; // Layers whose routed MoE ran via EP4 SRAM Ping-Pong + Device QMAN
    uint32_t mme_attn_layers     = 0u; // Layers whose paged attention ran via batched MME attention
    uint32_t single_chain_segments_run = 0u; // Mega-chain PreparedChain launches when single_chain_ar is active
    uint32_t single_chain_inchain_ars  = 0u; // In-chain kRoceInChainAr ops executed inside mega-chain(s)
    // Routed tiles this rank ran per layer over the layers that read their route (0 layers: all three stay 0).
    uint32_t n_used_min          = 0u;
    uint32_t n_used_max          = 0u;
    uint32_t n_used_sum          = 0u;
    uint64_t total_patches       = 0ULL;
    double   attn_patch_us       = 0.0;
    double   moe_patch_us        = 0.0;
    double   attn_us             = 0.0;
    double   moe_us              = 0.0;
    double   ar_us               = 0.0;
    double   hooks_us            = 0.0;
    double   step_us             = 0.0;
};

// Optional live per-layer paged/sparse attention binding extracted from a session `BucketPlan`.
// Embeds `mla_dsa_attn_decode_sink_bf16` (>= 24 WGs!) + `banz_dsv4_kv_prep_fused_bf16` directly
// inside the unbroken Attention chain for full multi-slot + compressed DSA sparse coherence.
struct DirectDecodePagedAttnLayer {
    ::ge::TpcLaunchParams mla_attn{};
    uint64_t              attn_in_va    = 0ULL; // HBM L{li}.attn_in written directly on split layers
    bool                  split_for_idx = false;
    bool valid() const noexcept { return mla_attn.kernel_text_hbm_va != 0ULL && mla_attn.tensors.size() >= 11u; }
};

// Collective callback for `rows >= 24` wrapping `banz-f1`'s 900G `RoceKsobCollective` BF16 AR.
using DirectDecodeRoceArFn = std::function<bool(uint64_t src_va,
                                                uint64_t dst_va,
                                                size_t num_bf16_elems,
                                                std::string* err)>;

// Deferred Direct-RX bank descriptor populated by `DirectDecodeRoceDeferArFn` (zero header coupling).
struct DirectDecodeDeferredRx {
    bool                    active     = false;
    uint32_t                local_rank = 0u;
    uint64_t                src_va     = 0ULL;
    std::array<uint64_t, 3> peer_va{}; // Contiguous 3 peer RX bank VAs in ascending peer rank order
};

// Optional deferred Direct-RX RoCE kSob BF16 AR callback (`BANZ_DSV41_DD_DIRECT_RX_AR=1`).
// When eligible, skips EDMA tx_stage + CCB2 `pl_reduce` and fills `*out_defer` (`active == true`).
using DirectDecodeRoceDeferArFn = std::function<bool(uint64_t src_va,
                                                     uint64_t dst_va,
                                                     size_t num_bf16_elems,
                                                     DirectDecodeDeferredRx* out_defer,
                                                     std::string* err)>;

// ============================================================================
// 7. Chain Builders: Attention (15-17 ops), FFN-Prep (9-11 ops), 3-OP RMW-MoE
// ============================================================================

namespace detail_dag {

inline constexpr int32_t dd_disjoint_tpc_start(bool enabled,
                                               uint32_t start_core,
                                               uint32_t max_tpcs = kDirectDecodeDefaultTpcCores) noexcept {
    return (enabled && start_core < max_tpcs) ? static_cast<int32_t>(start_core) : -1;
}

inline constexpr uint8_t dd_smart_inv_flag(bool enabled, uint8_t flag) noexcept {
    return enabled ? flag : 0u;
}

inline ::ge::ChainOpSpec make_tpc_op(const DirectDecodeKernelEntry& k,
                                     std::vector<::ge::BlockTpcTensor> tensors,
                                     std::vector<uint32_t> srfs,
                                     uint32_t grid0,
                                     uint32_t active_tpcs,
                                     uint32_t wait_mask,
                                     int32_t signal_slot,
                                     bool pin_tpc0 = false,
                                     int32_t explicit_start_tpc = -1,
                                     uint8_t extra_flags = 0u) {
    ::ge::ChainOpSpec op{};
    op.engine_group = ::ge::kScalGroupTpc;
    op.kind         = ::ge::ChainOpKind::kNormal;
    op.wait_before  = ::ge::ChainBarrierMode::kNone;
    const bool has_explicit_start = pin_tpc0 || (explicit_start_tpc >= 0);
    op.flags        = static_cast<uint8_t>(::ge::kChainOpExplicitSobSlots |
                                           (has_explicit_start ? ::ge::kChainOpExplicitTpcStart : 0u) |
                                           extra_flags);
    op.tpc_start_engine = (explicit_start_tpc >= 0) ? static_cast<uint8_t>(explicit_start_tpc) : 0u;
    op.wait_sob_mask = wait_mask;
    if (signal_slot >= 0) {
        op.signal_after    = true;
        op.signal_sob_slot = static_cast<uint8_t>(signal_slot);
    } else {
        op.signal_after    = false;
        op.signal_sob_slot = 0u;
    }
    op.tpc.kernel_text_hbm_va = k.hbm_va;
    op.tpc.code_hash          = k.code_hash;
    op.tpc.small_vlm          = k.small_vlm;
    op.tpc.tensors            = std::move(tensors);
    op.tpc.srfs               = std::move(srfs);
    op.tpc.grid_size[0]       = std::max(1u, grid0);
    op.tpc.box_size[0]        = std::max(1u, dd_ceil_div(op.tpc.grid_size[0], std::max(1u, active_tpcs)));
    return op;
}

inline ::ge::ChainOpSpec make_tpc_op_3d(const DirectDecodeKernelEntry& k,
                                         std::vector<::ge::BlockTpcTensor> tensors,
                                         std::vector<uint32_t> srfs,
                                         uint32_t grid0,
                                         uint32_t grid1,
                                         uint32_t grid2,
                                         uint32_t box0,
                                         uint32_t box1,
                                         uint32_t box2,
                                         uint32_t wait_mask,
                                         int32_t signal_slot,
                                         bool pin_tpc0 = false,
                                         int32_t explicit_start_tpc = -1,
                                         uint8_t extra_flags = 0u) {
    ::ge::ChainOpSpec op{};
    op.engine_group     = ::ge::kScalGroupTpc;
    op.kind             = ::ge::ChainOpKind::kNormal;
    op.wait_before      = ::ge::ChainBarrierMode::kNone;
    const bool has_explicit_start = pin_tpc0 || (explicit_start_tpc >= 0);
    op.flags            = static_cast<uint8_t>(::ge::kChainOpExplicitSobSlots |
                                               (has_explicit_start ? ::ge::kChainOpExplicitTpcStart : 0u) |
                                               extra_flags);
    op.tpc_start_engine = (explicit_start_tpc >= 0) ? static_cast<uint8_t>(explicit_start_tpc) : 0u;
    op.wait_sob_mask    = wait_mask;
    if (signal_slot >= 0) {
        op.signal_after    = true;
        op.signal_sob_slot = static_cast<uint8_t>(signal_slot);
    } else {
        op.signal_after    = false;
        op.signal_sob_slot = 0u;
    }
    op.tpc.kernel_text_hbm_va = k.hbm_va;
    op.tpc.code_hash          = k.code_hash;
    op.tpc.small_vlm          = k.small_vlm;
    op.tpc.tensors            = std::move(tensors);
    op.tpc.srfs               = std::move(srfs);
    op.tpc.grid_size[0]       = std::max(1u, grid0);
    op.tpc.grid_size[1]       = std::max(1u, grid1);
    op.tpc.grid_size[2]       = std::max(1u, grid2);
    op.tpc.box_size[0]        = std::max(1u, box0);
    op.tpc.box_size[1]        = std::max(1u, box1);
    op.tpc.box_size[2]        = std::max(1u, box2);
    return op;
}

inline ::ge::ChainOpSpec make_mme_op(const ::ge::MmeDescriptorTemplate* tmpl,
                                     uint64_t addr_a,
                                     uint64_t addr_b,
                                     uint64_t addr_c,
                                     uint32_t wait_mask,
                                     int32_t signal_slot,
                                     uint64_t addr_cout1 = 0ULL) {
    ::ge::ChainOpSpec op{};
    op.engine_group   = ::ge::kScalGroupMme;
    op.kind           = ::ge::ChainOpKind::kNormal;
    op.wait_before    = ::ge::ChainBarrierMode::kNone;
    op.flags          = ::ge::kChainOpExplicitSobSlots;
    op.wait_sob_mask  = wait_mask;
    if (signal_slot >= 0) {
        op.signal_after    = true;
        op.signal_sob_slot = static_cast<uint8_t>(signal_slot);
    } else {
        op.signal_after    = false;
        op.signal_sob_slot = 0u;
    }
    op.mme_tmpl       = tmpl;
    op.mme_addr_a     = addr_a;
    op.mme_addr_b     = addr_b;
    op.mme_addr_c     = addr_c;
    op.mme_addr_cout1 = addr_cout1;
    return op;
}

inline constexpr uint32_t tpc_sob_bit(uint32_t slot) noexcept {
    return 1u << (slot & 15u);
}

inline constexpr uint32_t mme_sob_bit(uint32_t slot) noexcept {
    return 1u << (16u + (slot & 7u));
}

} // namespace detail_dag
} // namespace banz::dsv41
#include "banz_dsv41_dd_4op_moe.hpp"
#include "banz_dsv41_dd_mme_attn.hpp"
namespace banz::dsv41 {
namespace detail_dag {

// `banz_dsv4_bf16_to_f8_row` Mode 3 (4T, 3 SRF): exact `act_quant(x, 32, "ue8m0")` + dynamic per-row FP8_143 of
// one normed BF16 stage input `[width, rows]`. model.py's FP8 Linear fake-quantizes its input on the per-32
// UE8M0 grid, and the StepExecutor feeds `qkv_a`, `shared_up` and the routed up GEMMs from `attn_in_q8` /
// `ffn_in_q8`. `banz_dsv4_dec_hc_fused_fp8` emits per-row codes of the unquantized rows, so this op rewrites
// `out_fp8_va` + `out_scale_va` on the exact grid before any FP8 MME reads them.
inline ::ge::ChainOpSpec make_stage_input_q32_op(const DirectDecodeKernelBank& kb,
                                                 uint32_t rows,
                                                 uint32_t width,
                                                 uint64_t norm_bf16_va,
                                                 uint64_t out_fp8_va,
                                                 uint64_t out_scale_va,
                                                 uint32_t wait_mask,
                                                 int32_t signal_slot,
                                                 int32_t explicit_start_tpc = -1,
                                                 uint8_t extra_flags = 0u) {
    std::vector<::ge::BlockTpcTensor> t = {
        dd_make_tpc_tensor_2d(norm_bf16_va, ::ge::kTpcDtBf16, width, rows),
        dd_make_tpc_tensor_2d(out_fp8_va, ::ge::kTpcDtFp8_143, width, rows),
        dd_make_tpc_tensor_1d(out_scale_va, ::ge::kTpcDtFp32, rows),
        dd_make_tpc_tensor_1d(out_scale_va, ::ge::kTpcDtFp32, 1u), // col_scale: unread in mode 3
    };
    return make_tpc_op(kb.bf16_to_f8_row, std::move(t), {3u /*mode=3*/, rows, width},
                       rows, dd_active_tpcs(rows), wait_mask, signal_slot,
                       /*pin_tpc0=*/false, explicit_start_tpc, extra_flags);
}

// ---- Folded stage input: `banz_dsv4_hc_norm_q32_bf16`, the collapse kernel the StepExecutor runs ----
//
// One launch computes what `banz_dsv4_dec_hc_fused_fp8` Mode 1 plus `banz_dsv4_bf16_to_f8_row` Mode 3 compute in two:
// the hc_pre collapse of the 4 streams, RMSNorm, the BF16 normed rows, and `act_quant(n, 32, "ue8m0")` as per-row
// FP8_143 codes with the FP32 row scale on plane 1 of the code tensor (`fp8_va + dim_2_stride`).
inline constexpr uint32_t kHcNormFlagHcPre   = 1u;  // x is the 4-stream state [D, 4, R], collapsed with `pre`
inline constexpr uint32_t kHcNormFlagOut     = 2u;  // write BF16 normed rows to T3
inline constexpr uint32_t kHcNormFlagOutQ    = 4u;  // write BF16 act_quant rows to T4
inline constexpr uint32_t kHcNormFlagFp8Q    = 8u;  // T4 is FP8_143 [D, R, 2]: codes on plane 0, row scale on plane 1
inline constexpr uint32_t kHcNormFlagDualFp8 = 32u; // keep BF16 T4 and emit the FP8 planes to trailing T12
inline constexpr uint32_t kHcNormSinkhornPad = 7u;  // T5..T11: the fused Sinkhorn slots, unread without flag 16

// The FP8 code tensor of the collapse kernel: plane 1 starts `scale_va - fp8_va` bytes behind the codes.
inline ::ge::BlockTpcTensor make_fp8_scale_planes_tensor(uint64_t fp8_va, uint64_t scale_va, uint32_t width,
                                                         uint32_t rows) noexcept {
    // Use 3D builder so `tensor_config` sets `last_dim = 2`; otherwise the TPC AGU drops dim 2 and overwrites fp8_va.
    ::ge::BlockTpcTensor t = dd_make_tpc_tensor_3d(fp8_va, ::ge::kTpcDtFp8_143, width, rows, 2u);
    t.dim_2_stride         = static_cast<uint32_t>(scale_va - fp8_va);
    return t;
}

// Whether `scale_va` can be plane 1 of the codes at `fp8_va`: behind every code byte, on the 256 B grid the
// StepExecutor uses (`align_up_256(width * rows)` there), and within a 32-bit stride.
inline constexpr bool fp8_scale_planes_ok(uint64_t fp8_va, uint64_t scale_va, uint32_t width, uint32_t rows) noexcept {
    if (fp8_va == 0ULL || scale_va <= fp8_va || (fp8_va % 256ULL) != 0ULL) return false;
    const uint64_t stride = scale_va - fp8_va;
    return stride >= static_cast<uint64_t>(width) * rows && (stride % 256ULL) == 0ULL && stride <= 0xFFFFFFFFULL;
}

// Whether a stage may fold its collapse and input quant into the one launch (`BANZ_DSV41_DD_ATTN_COMPACT`).
inline bool stage_norm_q32_foldable(const DirectDecodeConfig& cfg, const DirectDecodeKernelBank& kb, uint64_t fp8_va,
                                    uint64_t scale_va, uint32_t width, uint32_t rows) noexcept {
    return cfg.attn_compact && kb.hc_norm_q32.valid() && (width % 128u) == 0u &&
           fp8_scale_planes_ok(fp8_va, scale_va, width, rows);
}

struct StageNormQ32Vas {
    uint64_t x_res_va  = 0ULL; // [D, 4, R] BF16 stream state
    uint64_t pre_va    = 0ULL; // [R, 4] FP32 pre mix, token fastest
    uint64_t weight_va = 0ULL; // [D] BF16 RMSNorm weight
    uint64_t norm_va   = 0ULL; // [D, R] BF16 normed rows (out)
    uint64_t q32_va    = 0ULL; // [D, R] BF16 act_quant rows (0: none; the Vector-MoE reads them as `ffn_in_q8`)
    uint64_t fp8_va    = 0ULL; // [D, R] FP8_143 codes (0: none)
    uint64_t scale_va  = 0ULL; // [R] FP32 row scale, plane 1 of the codes
};

// The collapse launch for the outputs `v` names: 5 tensors as the StepExecutor binds them, or 13 when BF16
// act_quant rows and FP8 codes are both wanted (flags 4 | 32, the codes on trailing T12).
inline ::ge::ChainOpSpec make_stage_norm_q32_op(const DirectDecodeKernelBank& kb,
                                                const DirectDecodeDims& d,
                                                uint32_t rows,
                                                const StageNormQ32Vas& v,
                                                uint32_t wait_mask,
                                                int32_t signal_slot,
                                                int32_t explicit_start_tpc = -1,
                                                uint8_t extra_flags = 0u) {
    const uint32_t width   = d.hidden_size;
    const bool     want_q  = (v.q32_va != 0ULL);
    const bool     want_f8 = (v.fp8_va != 0ULL);
    const bool     dual    = want_q && want_f8;
    uint32_t       flags   = kHcNormFlagHcPre | kHcNormFlagOut;
    if (want_q) flags |= kHcNormFlagOutQ;
    if (want_f8) flags |= dual ? kHcNormFlagDualFp8 : kHcNormFlagFp8Q;

    const ::ge::BlockTpcTensor pre_t = dd_make_tpc_tensor_2d(v.pre_va, ::ge::kTpcDtFp32, rows, d.hc_mult);
    const ::ge::BlockTpcTensor f8_t  =
        want_f8 ? make_fp8_scale_planes_tensor(v.fp8_va, v.scale_va, width, rows) : ::ge::BlockTpcTensor{};
    std::vector<::ge::BlockTpcTensor> t = {
        dd_make_tpc_tensor_3d(v.x_res_va, ::ge::kTpcDtBf16, width, d.hc_mult, rows),
        pre_t,
        dd_make_tpc_tensor_1d(v.weight_va, ::ge::kTpcDtBf16, width),
        dd_make_tpc_tensor_2d(v.norm_va, ::ge::kTpcDtBf16, width, rows),
        (want_f8 && !dual) ? f8_t
                           : dd_make_tpc_tensor_2d(want_q ? v.q32_va : v.norm_va, ::ge::kTpcDtBf16, width, rows),
    };
    if (dual) {
        t.insert(t.end(), kHcNormSinkhornPad, pre_t);
        t.push_back(f8_t);
    }
    return make_tpc_op(kb.hc_norm_q32, std::move(t), {dd_f32_bits(d.rms_norm_eps), flags},
                       rows, dd_active_tpcs(rows), wait_mask, signal_slot,
                       /*pin_tpc0=*/false, explicit_start_tpc, extra_flags);
}

inline uint64_t dd_direct_rx_peer_stride(const DirectDecodeConfig& cfg,
                                         uint32_t rows,
                                         const DirectDecodeDims& d) noexcept {
    if (cfg.use_pcie_tpc_io && direct_decode_uses_fast_ar(rows)) return 0ULL;
    const uint64_t wire_bytes = static_cast<uint64_t>(rows) * static_cast<uint64_t>(d.hidden_size) * sizeof(uint16_t);
    return cfg.direct_rx_stride_for_bytes(wire_bytes);
}

inline void dd_apply_direct_rx_to_hc_op(std::vector<::ge::BlockTpcTensor>& t,
                                        uint32_t& flags_srf,
                                        uint32_t hidden_size,
                                        uint32_t rows,
                                        uint64_t peer_stride_bytes) {
    if (peer_stride_bytes == 0ULL) return;
    t[1] = dd_make_tpc_tensor_2d(make_ecb_sentinel_va(EcbPatchTag::kDirectRxSubAddr),
                                 ::ge::kTpcDtBf16, hidden_size, rows);
    t.push_back(dd_make_tpc_tensor_3d_strided(
        make_ecb_sentinel_va(EcbPatchTag::kDirectRxPeersAddr),
        ::ge::kTpcDtBf16, hidden_size, rows, hidden_size, 3u,
        static_cast<uint32_t>(peer_stride_bytes / sizeof(uint16_t))));
    flags_srf = make_direct_rx_flags_sentinel(flags_srf);
}

struct HcStageQ32Vas {
    uint64_t x_res_va  = 0ULL;
    uint64_t h_sub_va  = 0ULL;
    uint64_t post_va   = 0ULL;
    uint64_t comb_va   = 0ULL;
    uint64_t pre_va    = 0ULL;
    uint64_t weight_va = 0ULL;
    uint64_t ms_va     = 0ULL;
    uint64_t norm_va   = 0ULL;
    uint64_t q32_va    = 0ULL;
    uint64_t fp8_va    = 0ULL;
    uint64_t scale_va  = 0ULL;
};

inline ::ge::ChainOpSpec make_hc_stage_q32_op(const DirectDecodeKernelBank& kb,
                                              const DirectDecodeDims& d,
                                              uint32_t rows,
                                              const HcStageQ32Vas& v,
                                              uint32_t flags,
                                              uint64_t peer_stride_bytes,
                                              int32_t signal_slot,
                                              int32_t explicit_start_tpc = -1) {
    const uint32_t H = d.hidden_size;
    std::vector<::ge::BlockTpcTensor> t = {
        dd_make_tpc_tensor_3d(v.x_res_va, ::ge::kTpcDtBf16, H, d.hc_mult, rows),
        dd_make_tpc_tensor_2d(v.h_sub_va, ::ge::kTpcDtBf16, H, rows),
        dd_make_tpc_tensor_2d(v.post_va, ::ge::kTpcDtFp32, rows, d.hc_mult),
        dd_make_tpc_tensor_2d(v.comb_va, ::ge::kTpcDtFp32, rows, d.hc_mult * d.hc_mult),
        dd_make_tpc_tensor_2d(v.pre_va, ::ge::kTpcDtFp32, rows, d.hc_mult),
        dd_make_tpc_tensor_1d(v.weight_va, ::ge::kTpcDtBf16, H),
        dd_make_tpc_tensor_1d(v.ms_va, ::ge::kTpcDtFp32, rows),
        dd_make_tpc_tensor_2d(v.norm_va, ::ge::kTpcDtBf16, H, rows),
        dd_make_tpc_tensor_2d(v.q32_va != 0ULL ? v.q32_va : v.norm_va, ::ge::kTpcDtBf16, H, rows),
        make_fp8_scale_planes_tensor(v.fp8_va, v.scale_va, H, rows),
    };
    if (v.q32_va != 0ULL) flags |= 8u; // HCS_FLAG_OUT_Q32
    dd_apply_direct_rx_to_hc_op(t, flags, H, rows, peer_stride_bytes);
    return make_tpc_op(kb.hc_stage_q32, std::move(t), {flags, dd_f32_bits(d.rms_norm_eps), rows}, rows,
                       dd_active_tpcs(rows), 0u, signal_slot, /*pin_tpc0=*/false, explicit_start_tpc);
}

// 1-op Direct-RX post-FFN mHC residual scatter chain (`L0`, `L13`, `L39` hook boundaries).
inline std::vector<::ge::ChainOpSpec> build_post_ffn_scatter_direct_rx_ops(uint32_t rows,
                                                                           const DirectDecodeDims& d,
                                                                           const DirectDecodeConfig& cfg,
                                                                           const DirectDecodeKernelBank& kb,
                                                                           const DirectDecodeWorkspaceVas& ws,
                                                                           uint64_t peer_stride_bytes) {
    std::vector<::ge::ChainOpSpec> ops;
    if (peer_stride_bytes == 0ULL) return ops;
    std::vector<::ge::BlockTpcTensor> t = {
        dd_make_tpc_tensor_3d(ws.x_res_va, ::ge::kTpcDtBf16, d.hidden_size, d.hc_mult, rows),
        dd_make_tpc_tensor_2d(ws.comm_rx_hbm_va, ::ge::kTpcDtBf16, d.hidden_size, rows),
        dd_make_tpc_tensor_2d(ws.ffn_hc_post_va, ::ge::kTpcDtFp32, rows, d.hc_mult),
        dd_make_tpc_tensor_2d(ws.ffn_hc_comb_va, ::ge::kTpcDtFp32, rows, d.hc_mult * d.hc_mult),
        dd_make_tpc_tensor_2d(ws.pre_mix_va, ::ge::kTpcDtFp32, rows, d.hc_mult),
        dd_make_tpc_tensor_1d(ws.x_res_va, ::ge::kTpcDtBf16, d.hidden_size),
        dd_make_tpc_tensor_1d(ws.hc_ms_va, ::ge::kTpcDtFp32, rows),
        dd_make_tpc_tensor_2d(ws.x_res_va, ::ge::kTpcDtBf16, d.hidden_size, rows),
        dd_make_tpc_tensor_2d(ws.x_res_va, ::ge::kTpcDtFp8_143, d.hidden_size, rows),
        dd_make_tpc_tensor_1d(ws.hc_ms_va, ::ge::kTpcDtFp32, rows),
    };
    uint32_t flags = 16u /*HCF_FLAG_SKIP_MS*/;
    dd_apply_direct_rx_to_hc_op(t, flags, d.hidden_size, rows, peer_stride_bytes);
    ops.push_back(make_tpc_op(
        kb.hc_fused_fp8, std::move(t),
        {0u /*mode=0: post-residual scatter only*/, flags, dd_f32_bits(d.hc_rms_eps), dd_f32_bits(d.rms_norm_eps), rows},
        rows, dd_active_tpcs(rows), 0u, -1,
        /*pin_tpc0=*/false, dd_disjoint_tpc_start(cfg.disjoint_tpc_cores, 0u)));
    return ops;
}

// Builds ONE unbroken Attention `ChainOpSpec` DAG for layer `li` (`<= 17` ops on standard layers,
// 0 host breaks, explicit 24-SOB dependencies, sentinel VAs stamped for Host-ECB patching).
// Every kernel call matches the exact `main(...)` tensor count, layout, and SRF order of the
// compiled `tpc_elfs/` binaries.
inline std::vector<::ge::ChainOpSpec> build_attn_chain_ops(uint32_t layer_id,
                                                           uint32_t rows,
                                                           const DirectDecodeDims& d,
                                                           const DirectDecodeConfig& cfg,
                                                           const DirectDecodeAttnSramLayout& S,
                                                           const DirectDecodeKernelBank& kb,
                                                           const DirectDecodeMmeBank& mb,
                                                           const DirectDecodeLayerWeights& lw,
                                                           const DirectDecodeWorkspaceVas& ws,
                                                           uint64_t comm_rx_va,
                                                           uint64_t comm_tx_va) {
    std::vector<::ge::ChainOpSpec> ops;
    ops.reserve(18u);

    const uint32_t q_rows      = rows * d.num_local_heads;
    const bool     has_comp    = (DirectDecodeTopology::compress_ratio(layer_id) > 0u);
    const bool     is_kv_src   = DirectDecodeTopology::is_kv_source(layer_id);
    const bool     dual_tile   = has_comp && cfg.dual_tile_comp_kv &&
                                 DirectDecodeMmeBank::tmpl_ready(mb.mla_qk_w512_bf16) &&
                                 DirectDecodeMmeBank::tmpl_ready(mb.mla_pv_w512_bf16);
    const bool     inline_hc   = (direct_decode_uses_fast_ar(rows) ? cfg.inline_hc_small_b : cfg.inline_hc_large_b) &&
                                 DirectDecodeMmeBank::tmpl_ready(mb.hc_proj_bf16) && lw.hc_attn_fn_va != 0ULL &&
                                 lw.hc_attn_scale_va != 0ULL && lw.hc_attn_base_va != 0ULL;
    const bool     fuse_post   = DirectDecodeTopology::can_fuse_post_ffn(layer_id);
    const uint64_t rope_tab_va = (has_comp && ws.rope_yarn_tab_va != 0ULL) ? ws.rope_yarn_tab_va : ws.rope_base_tab_va;
    const uint64_t kv_pos_va   = (ws.kv_pos_va != 0ULL) ? ws.kv_pos_va : ws.rope_pos_va;
    const uint32_t kv_ring     = (lw.kv_ring > 0u) ? lw.kv_ring : d.kv_ring;
    const uint32_t kv_slots    = std::max(1u, lw.kv_slots);
    const uint64_t win_sent    = make_ecb_sentinel_va(EcbPatchTag::kWinKvAddr);
    const uint64_t comp_sent   = make_ecb_sentinel_va(EcbPatchTag::kCompKvAddr);
    const uint64_t dst_sent    = make_ecb_sentinel_va(EcbPatchTag::kFinDstAddr);
    const uint32_t rs_stride   = dd_align_up_64(rows);

    // Explicit SOB slot assignments (TPC 0..7, MME 0..6):
    constexpr int32_t kT0_Norm     = 0;
    constexpr int32_t kT1_GlueM0   = 1;
    constexpr int32_t kT2_GlueM1   = 2;
    constexpr int32_t kT3_Softmax  = 3;
    constexpr int32_t kT4_PvOq     = 4;
    constexpr int32_t kT5_WoaResc  = 5;
    constexpr int32_t kT6_WobQuant = 6;
    constexpr int32_t kT7_NormQ    = 7;

    constexpr int32_t kM0_QkvA     = 0;
    constexpr int32_t kM1_HcProj   = 1;
    constexpr int32_t kM2_QB       = 2;
    constexpr int32_t kM3_MlaQk    = 3;
    constexpr int32_t kM4_MlaPv    = 4;
    constexpr int32_t kM5_OA       = 5;
    constexpr int32_t kM6_OB       = 6;

    // Op 0 (TPC): `banz_dsv4_dec_hc_fused_fp8` (10T, 5 SRF)
    // Mode 2 (L>=2 non-Engram) = post-residual(ffn) + ms + pre-collapse + RMSNorm + FP8_143;
    // Mode 2 + HCF_FLAG_POST_BCAST with zero_post_va (L0, L1, L14) = identity post + exact ms + pre-collapse + RMSNorm + FP8_143;
    // Mode 1 (fallback when zero_post_va == 0) = pre-collapse + RMSNorm + FP8_143.
    // Reads `h_sub` directly from `fast_ar_recv_va` (rows <= 8, ZERO H2D!) or `comm_rx_hbm_va`.
    {
        const bool use_id_ms = (!fuse_post && ws.zero_post_va != 0ULL);
        std::vector<::ge::BlockTpcTensor> t = {
            dd_make_tpc_tensor_3d(ws.x_res_va, ::ge::kTpcDtBf16, d.hidden_size, d.hc_mult, rows),
            dd_make_tpc_tensor_2d(use_id_ms ? ws.x_res_va : comm_rx_va, ::ge::kTpcDtBf16, d.hidden_size, rows),
            dd_make_tpc_tensor_2d(use_id_ms ? ws.zero_post_va : ws.ffn_hc_post_va, ::ge::kTpcDtFp32, rows, d.hc_mult),
            dd_make_tpc_tensor_2d(ws.ffn_hc_comb_va, ::ge::kTpcDtFp32, rows, d.hc_mult * d.hc_mult),
            dd_make_tpc_tensor_2d(ws.pre_mix_va, ::ge::kTpcDtFp32, rows, d.hc_mult),
            dd_make_tpc_tensor_1d(lw.attn_norm_va, ::ge::kTpcDtBf16, d.hidden_size),
            dd_make_tpc_tensor_1d(ws.hc_ms_va, ::ge::kTpcDtFp32, rows),
            dd_make_tpc_tensor_2d(S.x_norm, ::ge::kTpcDtBf16, d.hidden_size, rows),
            dd_make_tpc_tensor_2d(S.x_fp8, ::ge::kTpcDtFp8_143, d.hidden_size, rows),
            dd_make_tpc_tensor_1d(S.x_scale, ::ge::kTpcDtFp32, rows),
        };
        const uint32_t mode  = (fuse_post || use_id_ms) ? 2u : 1u;
        uint32_t       flags = 2u /*HCF_FLAG_WRITE_NORM*/ |
                               (use_id_ms ? 32u /*HCF_FLAG_POST_BCAST*/ : 0u) |
                               (inline_hc ? 0u : 16u /*HCF_FLAG_SKIP_MS*/);
        if (fuse_post) {
            dd_apply_direct_rx_to_hc_op(t, flags, d.hidden_size, rows, dd_direct_rx_peer_stride(cfg, rows, d));
        }
        std::vector<uint32_t> srfs = {
            mode,
            flags,
            dd_f32_bits(d.hc_rms_eps),
            dd_f32_bits(d.rms_norm_eps),
            rows,
        };
        ops.push_back(make_tpc_op(kb.hc_fused_fp8, std::move(t), std::move(srfs),
                                  rows, dd_active_tpcs(rows), 0u, kT0_Norm,
                                  /*pin_tpc0=*/false, dd_disjoint_tpc_start(cfg.disjoint_tpc_cores, 0u)));
    }

    // Op 0b (TPC): per-32 UE8M0 act_quant + per-row FP8_143 of `attn_in` (waits T0 -> signals T7)
    ops.push_back(make_stage_input_q32_op(kb, rows, d.hidden_size, S.x_norm, S.x_fp8, S.x_scale,
                                          tpc_sob_bit(kT0_Norm), kT7_NormQ,
                                          dd_disjoint_tpc_start(cfg.disjoint_tpc_cores, 0u),
                                          dd_smart_inv_flag(cfg.smart_cache_inv, ::ge::kChainOpSkipDcacheInv)));

    // Op 1 (MME): qkv_a FP8 MME (waits T7 -> signals M0)
    ops.push_back(make_mme_op(&mb.qkv_a, S.x_fp8, lw.qkv_a_w_va, S.qa_kv_raw,
                              tpc_sob_bit(kT7_NormQ), kM0_QkvA));

    // Op 2 (MME, pipelined in parallel with qkv_a): hc_proj BF16 -> FP32 MME (waits T0 -> signals M1)
    // Exact `HcMixesMmeCache` layout: `A = fn_bf16 [24, 20480]`, `B = x_res [R, 20480]`, `C = mixes_t [R, 24]`.
    if (inline_hc) {
        ops.push_back(make_mme_op(&mb.hc_proj_bf16, lw.hc_attn_fn_va, ws.x_res_va, ws.hc_raw_mixes_va,
                                  tpc_sob_bit(kT0_Norm), kM1_HcProj));
    }

    // Op 3 (TPC): `banz_dsv4_dec_attn_glue_bf16` Mode 0 (13T, 4 SRF)
    // qkv_a dq + q_norm/Q32/FP8 + kv_norm/RoPE/FQ + window ring scatter (+ linear KV on KV-source layers).
    {
        const bool     split_qkv = (rows <= 12u);
        const uint32_t items     = split_qkv ? (2u * rows) : rows;
        const uint32_t glue_flg  = 1u /*q_q32_fq*/ | (split_qkv ? 4u : 0u) | (is_kv_src ? 16u : 0u);
        ::ge::BlockTpcTensor win_t =
            dd_make_tpc_tensor_4d(win_sent, ::ge::kTpcDtBf16, d.kv_lora_rank, kv_ring, 1u, kv_slots);
        if (lw.kv_slot_elem_stride > 0u) {
            win_t.dim_3_stride = lw.kv_slot_elem_stride;
        }
        std::vector<::ge::BlockTpcTensor> t = {
            dd_make_tpc_tensor_2d(S.qa_kv_raw, ::ge::kTpcDtBf16, d.qa_kv_dim, rows),
            dd_make_tpc_tensor_1d(S.x_scale, ::ge::kTpcDtFp32, rows),
            dd_make_tpc_tensor_1d(lw.qkv_a_s_va, ::ge::kTpcDtFp32, d.qa_kv_dim),
            dd_make_tpc_tensor_1d(lw.q_norm_va, ::ge::kTpcDtBf16, d.q_lora_rank),
            dd_make_tpc_tensor_1d(lw.kv_norm_va, ::ge::kTpcDtBf16, d.kv_lora_rank),
            dd_make_tpc_tensor_2d(S.qr_fp8, ::ge::kTpcDtFp8_143, d.q_lora_rank, rows),
            dd_make_tpc_tensor_1d(S.qr_s, ::ge::kTpcDtFp32, rows),
            win_t,
            dd_make_tpc_tensor_1d(ws.rope_pos_va, ::ge::kTpcDtInt32, rows),
            dd_make_tpc_tensor_1d(kv_pos_va, ::ge::kTpcDtInt32, rows),
            dd_make_tpc_tensor_1d(ws.row_slots_va, ::ge::kTpcDtInt32, rows),
            dd_make_tpc_tensor_2d(rope_tab_va, ::ge::kTpcDtFp32, 128u, d.max_rope_seq),
            dd_make_tpc_tensor_2d(S.comp_lat_bf16, ::ge::kTpcDtBf16, d.kv_lora_rank, rows),
        };
        std::vector<uint32_t> srfs = {
            0u /*mode=0*/,
            dd_f32_bits(d.rms_norm_eps),
            d.rope_dim,
            glue_flg,
        };
        ops.push_back(make_tpc_op(kb.attn_glue_bf16, std::move(t), std::move(srfs),
                                  items, dd_active_tpcs(items), mme_sob_bit(kM0_QkvA), kT1_GlueM0,
                                  /*pin_tpc0=*/false,
                                  dd_disjoint_tpc_start(cfg.disjoint_tpc_cores && rows <= 6u, 6u)));
    }

    // Op 4 (MME): q_b FP8 MME (waits T1 -> signals M2)
    ops.push_back(make_mme_op(&mb.q_b, S.qr_fp8, lw.q_b_w_va, S.q_raw,
                              tpc_sob_bit(kT1_GlueM0), kM2_QB));

    // Op 5 (TPC): `banz_dsv4_dec_attn_glue_bf16` Mode 1 (13T, 4 SRF)
    // 16-head parallel q_b dq + tail-64 Q-RoPE -> S.q_all `[512, 16, R]`.
    {
        const uint32_t items = q_rows;
        std::vector<::ge::BlockTpcTensor> t = {
            dd_make_tpc_tensor_2d(S.q_raw, ::ge::kTpcDtBf16, d.qb_dim, rows),
            dd_make_tpc_tensor_1d(S.qr_s, ::ge::kTpcDtFp32, rows),
            dd_make_tpc_tensor_1d(lw.q_b_s_va, ::ge::kTpcDtFp32, d.qb_dim),
            dd_make_tpc_tensor_1d(lw.q_norm_va, ::ge::kTpcDtBf16, d.q_lora_rank),
            dd_make_tpc_tensor_1d(lw.kv_norm_va, ::ge::kTpcDtBf16, d.kv_lora_rank),
            dd_make_tpc_tensor_3d(S.q_all, ::ge::kTpcDtBf16, d.head_dim, d.num_local_heads, rows),
            dd_make_tpc_tensor_1d(S.qr_s, ::ge::kTpcDtFp32, rows),
            dd_make_tpc_tensor_3d(S.q_all, ::ge::kTpcDtBf16, d.head_dim, d.num_local_heads, rows),
            dd_make_tpc_tensor_1d(ws.rope_pos_va, ::ge::kTpcDtInt32, rows),
            dd_make_tpc_tensor_1d(kv_pos_va, ::ge::kTpcDtInt32, rows),
            dd_make_tpc_tensor_1d(ws.row_slots_va, ::ge::kTpcDtInt32, rows),
            dd_make_tpc_tensor_2d(rope_tab_va, ::ge::kTpcDtFp32, 128u, d.max_rope_seq),
            dd_make_tpc_tensor_2d(S.comp_lat_bf16, ::ge::kTpcDtBf16, d.kv_lora_rank, rows),
        };
        std::vector<uint32_t> srfs = {
            1u /*mode=1*/,
            dd_f32_bits(d.rms_norm_eps),
            d.rope_dim,
            0u /*flags*/,
        };
        ops.push_back(make_tpc_op(kb.attn_glue_bf16, std::move(t), std::move(srfs),
                                  items, dd_active_tpcs(items), mme_sob_bit(kM2_QB), kT2_GlueM1));
    }

    // Op 6 (MME): mla_qk BF16 MME (strictly BF16 per BANZ_DSV41_MME_ATTN_FP8=0; Host-ECB patched KV VA)
    ops.push_back(make_mme_op(&mb.mla_qk_w256_bf16, S.q_all, win_sent, S.mla_s,
                              tpc_sob_bit(kT2_GlueM1), kM3_MlaQk));
    if (dual_tile) {
        ops.push_back(make_mme_op(&mb.mla_qk_w512_bf16, S.q_all, comp_sent, S.mla_s1,
                                  tpc_sob_bit(kT2_GlueM1), kM3_MlaQk));
    }

    // Op 7 (TPC): `banz_dsv4_dec_dq_pcie_send_bf16` Mode 1 (8T, 5 SRF)
    // Single-pass 4-head interleaved SRAM MLA Softmax + attention sink + `inv_l = 1/l`.
    {
        const uint32_t head_groups = std::max(1u, d.num_local_heads >> 2u);
        const uint32_t items       = rows * head_groups;
        const uint64_t cmask_va    = (DirectDecodeTopology::compress_ratio(layer_id) == 2u && ws.comp_mask_r2_va != 0ULL)
                                         ? ws.comp_mask_r2_va
                                         : (ws.comp_mask_r1_va != 0ULL ? ws.comp_mask_r1_va : ws.win_mask_va);
        std::vector<::ge::BlockTpcTensor> t = {
            dd_make_tpc_tensor_2d(S.mla_s, ::ge::kTpcDtBf16, d.window_buf_cap, q_rows),
            dd_make_tpc_tensor_2d(S.mla_s1, ::ge::kTpcDtBf16, d.comp_tile_w, q_rows),
            dd_make_tpc_tensor_2d(ws.win_mask_va, ::ge::kTpcDtBf16, d.window_buf_cap, rows),
            dd_make_tpc_tensor_2d(dual_tile ? cmask_va : ws.win_mask_va, ::ge::kTpcDtBf16,
                                  dual_tile ? d.comp_tile_w : d.window_buf_cap, rows),
            dd_make_tpc_tensor_1d(lw.attn_sink_va, ::ge::kTpcDtFp32, d.num_local_heads),
            dd_make_tpc_tensor_2d(S.mla_p, ::ge::kTpcDtBf16, d.window_buf_cap, q_rows),
            dd_make_tpc_tensor_2d(S.mla_p1, ::ge::kTpcDtBf16, d.comp_tile_w, q_rows),
            dd_make_tpc_tensor_2d(S.mla_l, ::ge::kTpcDtFp32, 1u, q_rows),
        };
        const uint32_t sm_flags = dual_tile ? 0u : 1u /*SM_FLAG_WIN_ONLY*/;
        std::vector<uint32_t> srfs = {
            1u /*mode=1: SRAM 4-head MLA softmax*/,
            sm_flags,
            dd_f32_bits(d.softmax_scale),
            d.num_local_heads,
            head_groups,
        };
        ops.push_back(make_tpc_op(kb.dq_pcie_send_bf16, std::move(t), std::move(srfs),
                                  items, dd_active_tpcs(items), mme_sob_bit(kM3_MlaQk), kT3_Softmax,
                                  /*pin_tpc0=*/false, -1,
                                  dd_smart_inv_flag(cfg.smart_cache_inv, ::ge::kChainOpSkipDcacheInv)));
    }

    // Op 8 (MME): mla_pv BF16 MME (strictly BF16 per BANZ_DSV41_MME_ATTN_FP8=0; Host-ECB patched KV VA)
    if (!dual_tile) {
        ops.push_back(make_mme_op(&mb.mla_pv_w256_bf16, S.mla_p, win_sent, S.mla_pv,
                                  tpc_sob_bit(kT3_Softmax), kM4_MlaPv));
    } else {
        ops.push_back(make_mme_op(&mb.mla_pv_w256_bf16, S.mla_p, win_sent, S.mla_o_acc,
                                  tpc_sob_bit(kT3_Softmax), kM4_MlaPv));
        ops.push_back(make_mme_op(&mb.mla_pv_w512_bf16, S.mla_p1, comp_sent, S.mla_pv,
                                  tpc_sob_bit(kT3_Softmax), kM4_MlaPv));
    }

    // Op 9 (TPC): `banz_dsv4_dec_mla_pv_oq_bf16` (9T, 2 SRF)
    // PV finalize (`* inv_l` [+ merge `o_acc`]) + tail-64 inverse RoPE + Q32 FQ + 3D `[4096, 2, R]` FP8_143 quant.
    {
        const uint32_t items = d.o_local_groups * rows;
        std::vector<::ge::BlockTpcTensor> t = {
            dd_make_tpc_tensor_2d(S.mla_pv, ::ge::kTpcDtFp32, d.head_dim, q_rows),
            dd_make_tpc_tensor_2d(S.mla_o_acc, ::ge::kTpcDtFp32, d.head_dim, q_rows),
            dd_make_tpc_tensor_2d(S.mla_alpha, ::ge::kTpcDtFp32, 1u, q_rows),
            dd_make_tpc_tensor_2d(S.mla_l, ::ge::kTpcDtFp32, 1u, q_rows),
            dd_make_tpc_tensor_1d(ws.rope_pos_va, ::ge::kTpcDtInt32, rows),
            dd_make_tpc_tensor_2d(rope_tab_va, ::ge::kTpcDtFp32, 128u, d.max_rope_seq),
            dd_make_tpc_tensor_3d(S.o_g_fp8[0], ::ge::kTpcDtFp8_143, d.o_group_in, d.o_local_groups, rows),
            dd_make_tpc_tensor_2d_strided(S.o_row_scale, ::ge::kTpcDtFp32, rows, d.o_local_groups, rs_stride),
            dd_make_tpc_tensor_2d(S.o_g_fp8[1], ::ge::kTpcDtFp8_143, d.o_group_in, rows),
        };
        const uint32_t pvoq_flags = (dual_tile ? 1u /*merge_oacc*/ : 0u) | 4u /*apply_q32_fq*/;
        ops.push_back(make_tpc_op(kb.mla_pv_oq_bf16, std::move(t), {pvoq_flags, d.rope_dim},
                                  items, dd_active_tpcs(items), mme_sob_bit(kM4_MlaPv), kT4_PvOq,
                                  /*pin_tpc0=*/false,
                                  dd_disjoint_tpc_start(cfg.disjoint_tpc_cores && rows <= 6u, 6u)));
    }

    // Op 10 (MME): o_a grouped FP8_143 BGEMM (`batch=2`, `[4096, 2, R] -> [1024, 2, R]`)
    ops.push_back(make_mme_op(&mb.o_a, S.o_g_fp8[0], lw.o_a_w_va, S.woa_raw[0],
                              tpc_sob_bit(kT4_PvOq), kM5_OA));

    // Ops 11 + 12 (TPC): `bf16_to_f8_row` Mode 4 (fused grouped rescale + Q32 + FP8_143) when enabled,
    // else separate Mode 1 + Mode 3.
    const bool fuse_oa = cfg.fused_tpc_ops && (d.wob_in % 256u) == 0u && d.o_local_groups == 2u;
    if (fuse_oa) {
        std::vector<::ge::BlockTpcTensor> t = {
            dd_make_tpc_tensor_2d(S.woa_raw[0], ::ge::kTpcDtBf16, d.wob_in, rows),
            dd_make_tpc_tensor_2d(S.wob_fp8, ::ge::kTpcDtFp8_143, d.wob_in, rows),
            dd_make_tpc_tensor_1d(S.wob_s, ::ge::kTpcDtFp32, rows),
            dd_make_tpc_tensor_1d(lw.o_a_s_va, ::ge::kTpcDtFp32, d.wob_in),
            dd_make_tpc_tensor_2d_strided(S.o_row_scale, ::ge::kTpcDtFp32, rows, d.o_local_groups, rs_stride),
        };
        ops.push_back(make_tpc_op(kb.bf16_to_f8_row, std::move(t), {4u /*mode=4*/, rows, d.wob_in},
                                  rows, dd_active_tpcs(rows), mme_sob_bit(kM5_OA), kT6_WobQuant,
                                  /*pin_tpc0=*/false,
                                  dd_disjoint_tpc_start(cfg.disjoint_tpc_cores && rows <= 6u, 0u)));
    } else {
        {
            const uint32_t n_chunks = dd_ceil_div(d.o_lora_rank, 128u);
            const uint32_t g_cnt    = d.o_local_groups;
            uint32_t box0 = n_chunks, box1 = 1u, box2 = 1u;
            if (rows * g_cnt >= kDirectDecodeDefaultTpcCores) {
                const uint32_t g_sp = std::min(g_cnt, kDirectDecodeDefaultTpcCores);
                box2 = dd_ceil_div(g_cnt, g_sp);
                box1 = dd_ceil_div(rows, std::max(1u, kDirectDecodeDefaultTpcCores / g_sp));
            } else {
                const uint32_t c_sp = std::max(1u, kDirectDecodeDefaultTpcCores / std::max(1u, rows * g_cnt));
                box0 = dd_ceil_div(n_chunks, c_sp);
            }
            std::vector<::ge::BlockTpcTensor> t = {
                dd_make_tpc_tensor_3d_strided(S.woa_raw[0], ::ge::kTpcDtBf16,
                                              d.o_lora_rank, rows, g_cnt * d.o_lora_rank, g_cnt, d.o_lora_rank),
                dd_make_tpc_tensor_3d_strided(S.woa_raw[0], ::ge::kTpcDtBf16,
                                              d.o_lora_rank, rows, g_cnt * d.o_lora_rank, g_cnt, d.o_lora_rank),
                dd_make_tpc_tensor_2d_strided(S.o_row_scale, ::ge::kTpcDtFp32, rows, g_cnt, rs_stride),
                dd_make_tpc_tensor_2d(lw.o_a_s_va, ::ge::kTpcDtFp32, d.o_lora_rank, g_cnt),
            };
            ops.push_back(make_tpc_op_3d(kb.bf16_to_f8_row, std::move(t), {1u /*mode=1*/, rows, d.o_lora_rank},
                                         n_chunks, rows, g_cnt, box0, box1, box2,
                                         mme_sob_bit(kM5_OA), kT5_WoaResc));
        }
        {
            std::vector<::ge::BlockTpcTensor> t = {
                dd_make_tpc_tensor_2d(S.woa_raw[0], ::ge::kTpcDtBf16, d.wob_in, rows),
                dd_make_tpc_tensor_2d(S.wob_fp8, ::ge::kTpcDtFp8_143, d.wob_in, rows),
                dd_make_tpc_tensor_1d(S.wob_s, ::ge::kTpcDtFp32, rows),
                dd_make_tpc_tensor_1d(lw.o_b_s_va, ::ge::kTpcDtFp32, 1u),
            };
            ops.push_back(make_tpc_op(kb.bf16_to_f8_row, std::move(t), {3u /*mode=3*/, rows, d.wob_in},
                                      rows, dd_active_tpcs(rows), tpc_sob_bit(kT5_WoaResc), kT6_WobQuant,
                                      /*pin_tpc0=*/false,
                                      dd_disjoint_tpc_start(cfg.disjoint_tpc_cores && rows <= 6u, 0u),
                                      dd_smart_inv_flag(cfg.smart_cache_inv, ::ge::kChainOpSkipDcacheInv)));
        }
    }

    // Op 13 (MME): o_b FP8 MME (waits T6 -> signals M6)
    ops.push_back(make_mme_op(&mb.o_b, S.wob_fp8, lw.o_b_w_va, S.attn_raw,
                              tpc_sob_bit(kT6_WobQuant), kM6_OB));

    // Ops 14 + 15 (TPC): fused `banz_dsv4_dec_dq_sinkhorn_bf16` (eliminates standalone mhc_sinkhorn_f32
    // cold swap) or separate `mhc_sinkhorn_f32` + `dq_pcie_send_bf16` Mode 0.
    const bool use_fused_dq_sink = cfg.fused_sinkhorn && kb.dq_sinkhorn_bf16.valid();
    if (use_fused_dq_sink) {
        const uint32_t np = (rows <= 8u) ? 4u : 1u;
        const uint32_t g0 = rows * np;
        const uint64_t sc_va = inline_hc ? lw.hc_attn_scale_va : ws.hc_ms_va;
        const uint64_t bs_va = inline_hc ? lw.hc_attn_base_va  : ws.hc_ms_va;
        std::vector<::ge::BlockTpcTensor> t = {
            dd_make_tpc_tensor_2d(S.attn_raw, ::ge::kTpcDtBf16, d.hidden_size, rows),
            dd_make_tpc_tensor_1d(S.wob_s, ::ge::kTpcDtFp32, rows),
            dd_make_tpc_tensor_1d(lw.o_b_s_va, ::ge::kTpcDtFp32, d.hidden_size),
            dd_make_tpc_tensor_2d(dst_sent != 0ULL ? dst_sent : comm_tx_va,
                                  ::ge::kTpcDtBf16, d.hidden_size, rows),
            dd_make_tpc_tensor_2d(ws.hc_raw_mixes_va, ::ge::kTpcDtFp32, rows, 24u),
            dd_make_tpc_tensor_1d(ws.hc_ms_va, ::ge::kTpcDtFp32, rows),
            dd_make_tpc_tensor_1d(sc_va, ::ge::kTpcDtFp32, 3u),
            dd_make_tpc_tensor_1d(bs_va, ::ge::kTpcDtFp32, 24u),
            dd_make_tpc_tensor_2d(ws.attn_hc_pre_va, ::ge::kTpcDtFp32, rows, d.hc_mult),
            dd_make_tpc_tensor_2d(ws.attn_hc_post_va, ::ge::kTpcDtFp32, rows, d.hc_mult),
            dd_make_tpc_tensor_2d(ws.attn_hc_comb_va, ::ge::kTpcDtFp32, rows, d.hc_mult * d.hc_mult),
        };
        std::vector<uint32_t> srfs = {
            np,
            inline_hc ? 1u : 0u,
            dd_f32_bits(d.hc_rms_eps),
            dd_f32_bits(d.hc_pre_eps),
            dd_f32_bits(d.hc_sinkhorn_eps),
            dd_f32_bits(d.hc_post_mult),
            d.hc_sinkhorn_iters,
        };
        const uint32_t wait_dq = mme_sob_bit(kM6_OB) | (inline_hc ? mme_sob_bit(kM1_HcProj) : 0u);
        ops.push_back(make_tpc_op(kb.dq_sinkhorn_bf16, std::move(t), std::move(srfs),
                                  g0, dd_active_tpcs(g0), wait_dq, -1));
    } else {
        if (inline_hc) {
            const uint32_t tiles = dd_ceil_div(rows, 64u);
            std::vector<::ge::BlockTpcTensor> t = {
                dd_make_tpc_tensor_2d(ws.hc_raw_mixes_va, ::ge::kTpcDtFp32, rows, 24u),
                dd_make_tpc_tensor_1d(ws.hc_ms_va, ::ge::kTpcDtFp32, rows),
                dd_make_tpc_tensor_1d(lw.hc_attn_scale_va, ::ge::kTpcDtFp32, 3u),
                dd_make_tpc_tensor_1d(lw.hc_attn_base_va, ::ge::kTpcDtFp32, 24u),
                dd_make_tpc_tensor_2d(ws.attn_hc_pre_va, ::ge::kTpcDtFp32, rows, d.hc_mult),
                dd_make_tpc_tensor_2d(ws.attn_hc_post_va, ::ge::kTpcDtFp32, rows, d.hc_mult),
                dd_make_tpc_tensor_2d(ws.attn_hc_comb_va, ::ge::kTpcDtFp32, rows, d.hc_mult * d.hc_mult),
            };
            std::vector<uint32_t> srfs = {
                dd_f32_bits(d.hc_rms_eps),
                dd_f32_bits(d.hc_pre_eps),
                dd_f32_bits(d.hc_sinkhorn_eps),
                dd_f32_bits(d.hc_post_mult),
                d.hc_sinkhorn_iters,
            };
            ops.push_back(make_tpc_op(kb.hc_sinkhorn_f32, std::move(t), std::move(srfs),
                                      tiles, dd_active_tpcs(tiles), mme_sob_bit(kM1_HcProj), -1,
                                      /*pin_tpc0=*/false,
                                      dd_disjoint_tpc_start(cfg.disjoint_tpc_cores && rows <= 12u, 18u),
                                      dd_smart_inv_flag(cfg.smart_cache_inv, ::ge::kChainOpSkipDcacheInv)));
        }
        {
            const uint32_t np = (rows <= 8u) ? 4u : 1u;
            const uint32_t g0 = rows * np;
            std::vector<::ge::BlockTpcTensor> t = {
                dd_make_tpc_tensor_2d(S.attn_raw, ::ge::kTpcDtBf16, d.hidden_size, rows),
                dd_make_tpc_tensor_1d(S.wob_s, ::ge::kTpcDtFp32, rows),
                dd_make_tpc_tensor_1d(lw.o_b_s_va, ::ge::kTpcDtFp32, d.hidden_size),
                dd_make_tpc_tensor_2d(S.attn_raw, ::ge::kTpcDtBf16, d.hidden_size, rows),
                dd_make_tpc_tensor_2d(dst_sent != 0ULL ? dst_sent : comm_tx_va,
                                      ::ge::kTpcDtBf16, d.hidden_size, rows),
                dd_make_tpc_tensor_1d(ws.dev_route_meta_va, ::ge::kTpcDtInt32, 1u),
                dd_make_tpc_tensor_1d(S.wob_s, ::ge::kTpcDtFp32, 1u),
                dd_make_tpc_tensor_1d(S.wob_s, ::ge::kTpcDtFp32, 1u),
            };
            std::vector<uint32_t> srfs = {
                0u /*mode=0: FP8 dequant -> PCIe BF16 store*/,
                0u /*flags*/,
                dd_f32_bits(1.0f),
                np,
                0u /*sig_val*/,
            };
            ops.push_back(make_tpc_op(kb.dq_pcie_send_bf16, std::move(t), std::move(srfs),
                                      g0, dd_active_tpcs(g0), mme_sob_bit(kM6_OB), -1));
        }
    }

    return ops;
}

// Builds live multi-slot paged/sparse Attention chain(s) for layer `layer_id` embedding the
// proven `mla_dsa_attn_decode_sink_bf16` kernel (>= 24 WGs on b=6!) + `banz_dsv4_kv_prep_fused_bf16`
// directly into the unbroken hardware-SOB chain. On index-source layers (`pa.split_for_idx == true`),
// splits cleanly into `out_pre_ops` (up to `q_all` + `attn_in` + `qr_fp8` + `mhc_sinkhorn`) and
// `out_post_ops` (`mla_dsa_attn_decode_sink_bf16` -> `kv_prep_fused` -> `o_a` -> `o_b` -> `dq_pcie_send`)
// so `kv_source_layer_fn(li)` runs `csa_*` + `idx_*` + `idx_allreduce` before sparse attention reads `mask`.
inline void build_paged_attn_chain_ops(uint32_t layer_id,
                                       uint32_t rows,
                                       const DirectDecodeDims& d,
                                       const DirectDecodeConfig& cfg,
                                       const DirectDecodeAttnSramLayout& S,
                                       const DirectDecodeKernelBank& kb,
                                       const DirectDecodeMmeBank& mb,
                                       const DirectDecodeLayerWeights& lw,
                                       const DirectDecodeWorkspaceVas& ws,
                                       const DirectDecodePagedAttnLayer& pa,
                                       uint64_t comm_rx_va,
                                       uint64_t comm_tx_va,
                                       std::vector<::ge::ChainOpSpec>& out_pre_ops,
                                       std::vector<::ge::ChainOpSpec>& out_post_ops,
                                       const DdMmeAttnPlan* mme_attn_plan = nullptr,
                                       std::vector<DdMmeAttnPatchSite>* out_mme_patch_sites = nullptr,
                                       bool* out_used_mme_attn = nullptr,
                                       bool* out_used_ondev_keylist = nullptr) {
    out_pre_ops.clear();
    out_post_ops.clear();
    if (out_mme_patch_sites != nullptr) out_mme_patch_sites->clear();
    if (out_used_mme_attn != nullptr) *out_used_mme_attn = false;
    if (out_used_ondev_keylist != nullptr) *out_used_ondev_keylist = false;
    out_pre_ops.reserve(16u);
    if (pa.split_for_idx) out_post_ops.reserve(10u);

    const uint32_t q_rows      = rows * d.num_local_heads;
    const bool     has_comp    = (DirectDecodeTopology::compress_ratio(layer_id) > 0u);
    const bool     inline_hc   = (direct_decode_uses_fast_ar(rows) ? cfg.inline_hc_small_b : cfg.inline_hc_large_b) &&
                                 DirectDecodeMmeBank::tmpl_ready(mb.hc_proj_bf16) && lw.hc_attn_fn_va != 0ULL &&
                                 lw.hc_attn_scale_va != 0ULL && lw.hc_attn_base_va != 0ULL;
    const bool     fuse_post   = DirectDecodeTopology::can_fuse_post_ffn(layer_id);
    const bool     use_id_ms   = (!fuse_post && ws.zero_post_va != 0ULL);
    const uint64_t rope_tab_va = (has_comp && ws.rope_yarn_tab_va != 0ULL) ? ws.rope_yarn_tab_va : ws.rope_base_tab_va;
    const uint64_t kv_pos_va   = (ws.kv_pos_va != 0ULL) ? ws.kv_pos_va : ws.rope_pos_va;
    const uint32_t kv_ring     = (lw.kv_ring > 0u) ? lw.kv_ring : d.kv_ring;
    const uint32_t kv_slots    = std::max(1u, lw.kv_slots);
    const uint64_t win_sent    = make_ecb_sentinel_va(EcbPatchTag::kWinKvAddr);
    const uint64_t dst_sent    = make_ecb_sentinel_va(EcbPatchTag::kFinDstAddr);
    const uint32_t rs_stride   = dd_align_up_64(rows);
    const uint64_t norm_dst_va = (pa.split_for_idx && pa.attn_in_va != 0ULL) ? pa.attn_in_va : S.x_norm;
    const bool     oa_fp8      = lw.o_a_is_fp8 && DirectDecodeMmeBank::tmpl_ready(mb.o_a);
    const bool     fold_stage  = inline_hc && cfg.fused_tpc_ops && kb.hc_stage_q32.valid() &&
                                 (d.hidden_size % 256u) == 0u &&
                                 fp8_scale_planes_ok(S.x_fp8, S.x_scale, d.hidden_size, rows);
    const bool     fold_q32    = fold_stage ||
                                 (inline_hc &&
                                  stage_norm_q32_foldable(cfg, kb, S.x_fp8, S.x_scale, d.hidden_size, rows));

    constexpr int32_t kT0_Norm     = 0;
    constexpr int32_t kT1_GlueM0   = 1;
    constexpr int32_t kT2_GlueM1   = 2;
    constexpr int32_t kT3_MlaAttn  = 3;
    constexpr int32_t kT4_KvPrep   = 4;
    constexpr int32_t kT5_WoaResc  = 5;
    constexpr int32_t kT6_WobQuant = 6;
    constexpr int32_t kT7_PostMs   = 7;
    constexpr int32_t kT8_Sink     = 8;
    constexpr int32_t kT9_NormQ    = 9;

    constexpr int32_t kM0_QkvA     = 0;
    constexpr int32_t kM1_HcProj   = 1;
    constexpr int32_t kM2_QB       = 2;
    constexpr int32_t kM5_OA       = 5;
    constexpr int32_t kM6_OB       = 6;

    // Op 0 (TPC + MME + TPC): Exact mHC pre-attention sequence (0 host breaks!):
    //   When `inline_hc`: Mode 0 (post-FFN + hc_ms) -> { hc_proj_bf16 || Mode 1 (pre-collapse + attn_norm + FP8) }.
    //   The attention collapse reads the pre mix handed in by the block before (`ws.pre_mix_va`: the L(li-1)
    //   FFN Sinkhorn pre, the identity mix on L0), the pairing the StepExecutor routes as `prev.ffn_pre`.
    //   This layer's own attention Sinkhorn (`attn_hc_pre/post/comb`) feeds only the post-attention scatter
    //   and the FFN collapse, so `mhc_sinkhorn_f32` is emitted late and overlaps the `o_b` MME.
    //   When `!inline_hc`: Mode 2/1 using pre-existing `ws.pre_mix_va`.
    if (fold_stage) {
        HcStageQ32Vas v{};
        v.x_res_va  = ws.x_res_va;
        v.h_sub_va  = use_id_ms ? ws.x_res_va : comm_rx_va;
        v.post_va   = use_id_ms ? ws.zero_post_va : ws.ffn_hc_post_va;
        v.comb_va   = ws.ffn_hc_comb_va;
        v.pre_va    = ws.pre_mix_va;
        v.weight_va = lw.attn_norm_va;
        v.ms_va     = ws.hc_ms_va;
        v.norm_va   = norm_dst_va;
        v.fp8_va    = S.x_fp8;
        v.scale_va  = S.x_scale;
        out_pre_ops.push_back(make_hc_stage_q32_op(kb, d, rows, v, use_id_ms ? 32u : 0u,
                                                   fuse_post ? dd_direct_rx_peer_stride(cfg, rows, d) : 0ULL,
                                                   kT0_Norm, dd_disjoint_tpc_start(cfg.disjoint_tpc_cores, 0u)));
    } else if (inline_hc) {
        {
            std::vector<::ge::BlockTpcTensor> t = {
                dd_make_tpc_tensor_3d(ws.x_res_va, ::ge::kTpcDtBf16, d.hidden_size, d.hc_mult, rows),
                dd_make_tpc_tensor_2d(use_id_ms ? ws.x_res_va : comm_rx_va, ::ge::kTpcDtBf16, d.hidden_size, rows),
                dd_make_tpc_tensor_2d(use_id_ms ? ws.zero_post_va : ws.ffn_hc_post_va, ::ge::kTpcDtFp32, rows, d.hc_mult),
                dd_make_tpc_tensor_2d(ws.ffn_hc_comb_va, ::ge::kTpcDtFp32, rows, d.hc_mult * d.hc_mult),
                dd_make_tpc_tensor_2d(ws.attn_hc_pre_va, ::ge::kTpcDtFp32, rows, d.hc_mult),
                dd_make_tpc_tensor_1d(lw.attn_norm_va, ::ge::kTpcDtBf16, d.hidden_size),
                dd_make_tpc_tensor_1d(ws.hc_ms_va, ::ge::kTpcDtFp32, rows),
                dd_make_tpc_tensor_2d(norm_dst_va, ::ge::kTpcDtBf16, d.hidden_size, rows),
                dd_make_tpc_tensor_2d(S.x_fp8, ::ge::kTpcDtFp8_143, d.hidden_size, rows),
                dd_make_tpc_tensor_1d(S.x_scale, ::ge::kTpcDtFp32, rows),
            };
            uint32_t flags = use_id_ms ? 32u /*HCF_FLAG_POST_BCAST*/ : 0u;
            if (fuse_post) {
                dd_apply_direct_rx_to_hc_op(t, flags, d.hidden_size, rows, dd_direct_rx_peer_stride(cfg, rows, d));
            }
            out_pre_ops.push_back(make_tpc_op(
                kb.hc_fused_fp8, std::move(t),
                {0u /*mode=0: post+ms*/, flags, dd_f32_bits(d.hc_rms_eps), dd_f32_bits(d.rms_norm_eps), rows},
                rows, dd_active_tpcs(rows), 0u, kT7_PostMs,
                /*pin_tpc0=*/false, dd_disjoint_tpc_start(cfg.disjoint_tpc_cores, 0u)));
        }
        out_pre_ops.push_back(make_mme_op(&mb.hc_proj_bf16, lw.hc_attn_fn_va, ws.x_res_va, ws.hc_raw_mixes_va,
                                          tpc_sob_bit(kT7_PostMs), kM1_HcProj));
        if (fold_q32) {
            // Collapse + attn_norm + per-32 act_quant + FP8 codes in the one launch (signals T0: no Op 0b).
            StageNormQ32Vas nv{};
            nv.x_res_va  = ws.x_res_va;
            nv.pre_va    = ws.pre_mix_va;
            nv.weight_va = lw.attn_norm_va;
            nv.norm_va   = norm_dst_va;
            nv.fp8_va    = S.x_fp8;
            nv.scale_va  = S.x_scale;
            out_pre_ops.push_back(make_stage_norm_q32_op(kb, d, rows, nv, tpc_sob_bit(kT7_PostMs), kT0_Norm,
                                                         dd_disjoint_tpc_start(cfg.disjoint_tpc_cores, 0u)));
        } else {
            std::vector<::ge::BlockTpcTensor> t = {
                dd_make_tpc_tensor_3d(ws.x_res_va, ::ge::kTpcDtBf16, d.hidden_size, d.hc_mult, rows),
                dd_make_tpc_tensor_2d(ws.x_res_va, ::ge::kTpcDtBf16, d.hidden_size, rows),
                dd_make_tpc_tensor_2d(ws.ffn_hc_post_va, ::ge::kTpcDtFp32, rows, d.hc_mult),
                dd_make_tpc_tensor_2d(ws.ffn_hc_comb_va, ::ge::kTpcDtFp32, rows, d.hc_mult * d.hc_mult),
                dd_make_tpc_tensor_2d(ws.pre_mix_va, ::ge::kTpcDtFp32, rows, d.hc_mult),
                dd_make_tpc_tensor_1d(lw.attn_norm_va, ::ge::kTpcDtBf16, d.hidden_size),
                dd_make_tpc_tensor_1d(ws.hc_ms_va, ::ge::kTpcDtFp32, rows),
                dd_make_tpc_tensor_2d(norm_dst_va, ::ge::kTpcDtBf16, d.hidden_size, rows),
                dd_make_tpc_tensor_2d(S.x_fp8, ::ge::kTpcDtFp8_143, d.hidden_size, rows),
                dd_make_tpc_tensor_1d(S.x_scale, ::ge::kTpcDtFp32, rows),
            };
            out_pre_ops.push_back(make_tpc_op(
                kb.hc_fused_fp8, std::move(t),
                {1u /*mode=1: pre+norm+fp8*/, 2u /*HCF_FLAG_WRITE_NORM*/, dd_f32_bits(d.hc_rms_eps), dd_f32_bits(d.rms_norm_eps), rows},
                rows, dd_active_tpcs(rows), tpc_sob_bit(kT7_PostMs), kT0_Norm,
                /*pin_tpc0=*/false, dd_disjoint_tpc_start(cfg.disjoint_tpc_cores, 0u),
                dd_smart_inv_flag(cfg.smart_cache_inv, ::ge::kChainOpSkipDltCacheInv)));
        }
    } else {
        std::vector<::ge::BlockTpcTensor> t = {
            dd_make_tpc_tensor_3d(ws.x_res_va, ::ge::kTpcDtBf16, d.hidden_size, d.hc_mult, rows),
            dd_make_tpc_tensor_2d(use_id_ms ? ws.x_res_va : comm_rx_va, ::ge::kTpcDtBf16, d.hidden_size, rows),
            dd_make_tpc_tensor_2d(use_id_ms ? ws.zero_post_va : ws.ffn_hc_post_va, ::ge::kTpcDtFp32, rows, d.hc_mult),
            dd_make_tpc_tensor_2d(ws.ffn_hc_comb_va, ::ge::kTpcDtFp32, rows, d.hc_mult * d.hc_mult),
            dd_make_tpc_tensor_2d(ws.pre_mix_va, ::ge::kTpcDtFp32, rows, d.hc_mult),
            dd_make_tpc_tensor_1d(lw.attn_norm_va, ::ge::kTpcDtBf16, d.hidden_size),
            dd_make_tpc_tensor_1d(ws.hc_ms_va, ::ge::kTpcDtFp32, rows),
            dd_make_tpc_tensor_2d(norm_dst_va, ::ge::kTpcDtBf16, d.hidden_size, rows),
            dd_make_tpc_tensor_2d(S.x_fp8, ::ge::kTpcDtFp8_143, d.hidden_size, rows),
            dd_make_tpc_tensor_1d(S.x_scale, ::ge::kTpcDtFp32, rows),
        };
        const uint32_t mode  = (fuse_post || use_id_ms) ? 2u : 1u;
        uint32_t       flags = 2u /*HCF_FLAG_WRITE_NORM*/ |
                               (use_id_ms ? 32u /*HCF_FLAG_POST_BCAST*/ : 0u) |
                               16u /*HCF_FLAG_SKIP_MS*/;
        if (fuse_post) {
            dd_apply_direct_rx_to_hc_op(t, flags, d.hidden_size, rows, dd_direct_rx_peer_stride(cfg, rows, d));
        }
        out_pre_ops.push_back(make_tpc_op(
            kb.hc_fused_fp8, std::move(t),
            {mode, flags, dd_f32_bits(d.hc_rms_eps), dd_f32_bits(d.rms_norm_eps), rows},
            rows, dd_active_tpcs(rows), 0u, kT0_Norm,
            /*pin_tpc0=*/false, dd_disjoint_tpc_start(cfg.disjoint_tpc_cores, 0u)));
    }

    // Op 0b (TPC): per-32 UE8M0 act_quant + per-row FP8_143 of `attn_in` (SRAM `x_norm`, or the HBM
    // `L{li}.attn_in` rows on split layers) -> `x_fp8` + `x_scale`. Folded into the collapse launch above
    // when `fold_q32`, which then signals T0 with the codes already written.
    if (!fold_q32) {
        out_pre_ops.push_back(make_stage_input_q32_op(kb, rows, d.hidden_size, norm_dst_va, S.x_fp8, S.x_scale,
                                                      tpc_sob_bit(kT0_Norm), kT9_NormQ,
                                                      dd_disjoint_tpc_start(cfg.disjoint_tpc_cores, 0u),
                                                      dd_smart_inv_flag(cfg.smart_cache_inv, ::ge::kChainOpSkipDcacheInv)));
    }

    // Op 1 (MME): qkv_a FP8 MME
    out_pre_ops.push_back(make_mme_op(&mb.qkv_a, S.x_fp8, lw.qkv_a_w_va, S.qa_kv_raw,
                                      tpc_sob_bit(fold_q32 ? kT0_Norm : kT9_NormQ), kM0_QkvA));
    if (fold_stage) {
        out_pre_ops.push_back(make_mme_op(&mb.hc_proj_bf16, lw.hc_attn_fn_va, ws.x_res_va, ws.hc_raw_mixes_va,
                                          tpc_sob_bit(kT0_Norm), kM1_HcProj));
    }

    // Op 3 (TPC): `banz_dsv4_dec_attn_glue_bf16` Mode 0 (qkv_a dq + q_norm FP8 + kv_norm/RoPE/FQ + win ring scatter)
    {
        const bool     split_qkv = (rows <= 12u);
        const uint32_t items     = split_qkv ? (2u * rows) : rows;
        const uint32_t glue_flg  = 1u /*q_q32_fq*/ | (split_qkv ? 4u : 0u);
        ::ge::BlockTpcTensor win_t =
            dd_make_tpc_tensor_4d(win_sent, ::ge::kTpcDtBf16, d.kv_lora_rank, kv_ring, 1u, kv_slots);
        if (lw.kv_slot_elem_stride > 0u) {
            win_t.dim_3_stride = lw.kv_slot_elem_stride;
        }
        std::vector<::ge::BlockTpcTensor> t = {
            dd_make_tpc_tensor_2d(S.qa_kv_raw, ::ge::kTpcDtBf16, d.qa_kv_dim, rows),
            dd_make_tpc_tensor_1d(S.x_scale, ::ge::kTpcDtFp32, rows),
            dd_make_tpc_tensor_1d(lw.qkv_a_s_va, ::ge::kTpcDtFp32, d.qa_kv_dim),
            dd_make_tpc_tensor_1d(lw.q_norm_va, ::ge::kTpcDtBf16, d.q_lora_rank),
            dd_make_tpc_tensor_1d(lw.kv_norm_va, ::ge::kTpcDtBf16, d.kv_lora_rank),
            dd_make_tpc_tensor_2d(S.qr_fp8, ::ge::kTpcDtFp8_143, d.q_lora_rank, rows),
            dd_make_tpc_tensor_1d(S.qr_s, ::ge::kTpcDtFp32, rows),
            win_t,
            dd_make_tpc_tensor_1d(ws.rope_pos_va, ::ge::kTpcDtInt32, rows),
            dd_make_tpc_tensor_1d(kv_pos_va, ::ge::kTpcDtInt32, rows),
            dd_make_tpc_tensor_1d(ws.row_slots_va, ::ge::kTpcDtInt32, rows),
            dd_make_tpc_tensor_2d(rope_tab_va, ::ge::kTpcDtFp32, 128u, d.max_rope_seq),
            dd_make_tpc_tensor_2d(S.comp_lat_bf16, ::ge::kTpcDtBf16, d.kv_lora_rank, rows),
        };
        out_pre_ops.push_back(make_tpc_op(kb.attn_glue_bf16, std::move(t),
                                          {0u, dd_f32_bits(d.rms_norm_eps), d.rope_dim, glue_flg},
                                          items, dd_active_tpcs(items), mme_sob_bit(kM0_QkvA), kT1_GlueM0,
                                          /*pin_tpc0=*/false,
                                          dd_disjoint_tpc_start(cfg.disjoint_tpc_cores && rows <= 6u, 6u)));
    }

    // Op 4 (MME): q_b FP8 MME
    out_pre_ops.push_back(make_mme_op(&mb.q_b, S.qr_fp8, lw.q_b_w_va, S.q_raw,
                                      tpc_sob_bit(kT1_GlueM0), kM2_QB));

    // Op 5 (TPC): `banz_dsv4_dec_attn_glue_bf16` Mode 1 (q_b dq + tail-64 Q-RoPE -> S.q_all)
    {
        std::vector<::ge::BlockTpcTensor> t = {
            dd_make_tpc_tensor_2d(S.q_raw, ::ge::kTpcDtBf16, d.qb_dim, rows),
            dd_make_tpc_tensor_1d(S.qr_s, ::ge::kTpcDtFp32, rows),
            dd_make_tpc_tensor_1d(lw.q_b_s_va, ::ge::kTpcDtFp32, d.qb_dim),
            dd_make_tpc_tensor_1d(lw.q_norm_va, ::ge::kTpcDtBf16, d.q_lora_rank),
            dd_make_tpc_tensor_1d(lw.kv_norm_va, ::ge::kTpcDtBf16, d.kv_lora_rank),
            dd_make_tpc_tensor_3d(S.q_all, ::ge::kTpcDtBf16, d.head_dim, d.num_local_heads, rows),
            dd_make_tpc_tensor_1d(S.qr_s, ::ge::kTpcDtFp32, rows),
            dd_make_tpc_tensor_3d(S.q_all, ::ge::kTpcDtBf16, d.head_dim, d.num_local_heads, rows),
            dd_make_tpc_tensor_1d(ws.rope_pos_va, ::ge::kTpcDtInt32, rows),
            dd_make_tpc_tensor_1d(kv_pos_va, ::ge::kTpcDtInt32, rows),
            dd_make_tpc_tensor_1d(ws.row_slots_va, ::ge::kTpcDtInt32, rows),
            dd_make_tpc_tensor_2d(rope_tab_va, ::ge::kTpcDtFp32, 128u, d.max_rope_seq),
            dd_make_tpc_tensor_2d(S.comp_lat_bf16, ::ge::kTpcDtBf16, d.kv_lora_rank, rows),
        };
        out_pre_ops.push_back(make_tpc_op(
            kb.attn_glue_bf16, std::move(t), {1u, dd_f32_bits(d.rms_norm_eps), d.rope_dim, 0u},
            q_rows, dd_active_tpcs(q_rows), mme_sob_bit(kM2_QB),
            pa.split_for_idx ? -1 : kT2_GlueM1));
    }

    std::vector<::ge::ChainOpSpec>& post_dst = pa.split_for_idx ? out_post_ops : out_pre_ops;

    // Op 6: Batched MME paged attention (`BANZ_DSV41_DD_MME_ATTN=1`, rows >= 24) when planned and valid,
    // else fail-closed to the proven TPC `mla_dsa_attn_decode_sink_bf16` launch reading `S.q_all` -> `S.mla_pv`.
    bool emitted_mme_attn = false;
    if (mme_attn_plan != nullptr) {
        ::ge::TpcLaunchParams mla_patched = pa.mla_attn;
        auto set_va = [](::ge::BlockTpcTensor& t, uint64_t va) noexcept {
            t.base_addr_low  = static_cast<uint32_t>(va & 0xFFFFFFFFULL);
            t.base_addr_high = static_cast<uint32_t>(va >> 32u);
        };
        if (mla_patched.tensors.size() >= 10u) {
            if (lw.comp_kv_base_va != 0ULL && dd_tensor_va(mla_patched.tensors[1]) == lw.comp_kv_base_va) {
                set_va(mla_patched.tensors[1], make_ecb_sentinel_va(EcbPatchTag::kCompKvAddr));
            }
            if (lw.win_kv_base_va != 0ULL && dd_tensor_va(mla_patched.tensors[9]) == lw.win_kv_base_va) {
                set_va(mla_patched.tensors[9], win_sent);
            }
        }
        const bool     use_ondev_kl = kb.dd_kv_keylist.valid();
        const uint32_t kl_mode      = (mme_attn_plan->shape.keys_per_row <= kDdMmeAttnShortKeys)
                                          ? kDdKvKeylistModeDense
                                          : kDdKvKeylistModeSparse;
        const uint64_t kl_pb_va = (mme_attn_plan->gather_pb_va != 0ULL) ? mme_attn_plan->gather_pb_va
                                                                        : ws.dd_mme_attn_pb_va;
        const uint64_t kl_sl_va = (mme_attn_plan->gather_sl_va != 0ULL) ? mme_attn_plan->gather_sl_va
                                                                        : ws.dd_mme_attn_sl_va;
        const uint64_t kl_mk_va = (mme_attn_plan->mask_va != 0ULL) ? mme_attn_plan->mask_va
                                                                   : ws.dd_mme_attn_mask_va;
        // On non-split layers wait on `kT1_GlueM0` so the current token's KV is guaranteed written to
        // `win_cache` before `kv_keylist` signals `G0` (`gather_entry_wait_mask`) to read it.
        const uint32_t    kl_wait_mask = pa.split_for_idx ? 0u : tpc_sob_bit(kT1_GlueM0);
        DdKvKeylistParams klp{};
        ::ge::ChainOpSpec kl_op{};
        const bool kl_ok = use_ondev_kl &&
            DdKvKeylistParams::from_paged_attn(
                mla_patched, kb.dd_kv_keylist, rows, mme_attn_plan->shape.keys_per_row, kl_mode,
                kl_pb_va, kl_sl_va, kl_mk_va, kl_wait_mask, kDdKvKeylistSobSlot, klp) &&
            build_dd_kv_keylist_tpc_op(klp, kl_op);
        const auto slots = kl_ok ? DdMmeAttnChainSlots::paged_with_keylist(pa.split_for_idx)
                                 : DdMmeAttnChainSlots::paged(pa.split_for_idx);
        DdMmeAttnChain mme_chain{};
        if (DdBatchedMmeAttn::emit_batched_mme_attn(*mme_attn_plan, mla_patched, S.q_all, S.mla_pv,
                                                    slots, mme_chain)) {
            post_dst.reserve(post_dst.size() + (kl_ok ? 1u : 0u) + mme_chain.ops.size());
            if (kl_ok) {
                post_dst.push_back(std::move(kl_op));
            }
            const uint32_t op_base = static_cast<uint32_t>(post_dst.size());
            for (::ge::ChainOpSpec& op : mme_chain.ops) {
                post_dst.push_back(std::move(op));
            }
            if (out_mme_patch_sites != nullptr) {
                for (DdMmeAttnPatchSite& site : mme_chain.patch_sites) {
                    site.op_index += op_base;
                }
                *out_mme_patch_sites = std::move(mme_chain.patch_sites);
            }
            if (out_used_mme_attn != nullptr) *out_used_mme_attn = true;
            if (out_used_ondev_keylist != nullptr) *out_used_ondev_keylist = kl_ok;
            emitted_mme_attn = true;
        }
    }
    if (!emitted_mme_attn) {
        ::ge::ChainOpSpec aop{};
        aop.engine_group    = ::ge::kScalGroupTpc;
        aop.kind            = ::ge::ChainOpKind::kNormal;
        aop.wait_before     = ::ge::ChainBarrierMode::kNone;
        aop.flags           = ::ge::kChainOpExplicitSobSlots;
        aop.wait_sob_mask   = pa.split_for_idx ? 0u : tpc_sob_bit(kT2_GlueM1);
        aop.signal_after    = true;
        aop.signal_sob_slot = static_cast<uint8_t>(kT3_MlaAttn);
        aop.tpc             = pa.mla_attn;
        aop.tpc.tensors[0].base_addr_low  = static_cast<uint32_t>(S.q_all & 0xFFFFFFFFULL);
        aop.tpc.tensors[0].base_addr_high = static_cast<uint32_t>(S.q_all >> 32u);
        aop.tpc.tensors[6].base_addr_low  = static_cast<uint32_t>(S.mla_pv & 0xFFFFFFFFULL);
        aop.tpc.tensors[6].base_addr_high = static_cast<uint32_t>(S.mla_pv >> 32u);
        post_dst.push_back(std::move(aop));
    }

    // Op 7 (TPC): `banz_dsv4_kv_prep_fused_bf16` Mode 3 (FP8 o_a) or Mode 1 (BF16 o_a)
    {
        const uint32_t g_cnt = d.o_local_groups;
        const uint32_t h_per = std::max(1u, d.num_local_heads / g_cnt);
        const uint32_t pairs = rows * g_cnt;
        uint32_t bh = h_per, br = 1u, bg = 1u;
        if (pairs > kDirectDecodeDefaultTpcCores) {
            br = dd_ceil_div(rows, std::max(1u, kDirectDecodeDefaultTpcCores / g_cnt));
        } else if (cfg.disjoint_tpc_cores && !oa_fp8 && pairs < kDirectDecodeDefaultTpcCores && h_per > 1u) {
            // Mode 1 (BF16 inverse RoPE) has zero cross-head reductions: split heads across 24 TPCs (0-ULP exact).
            const uint32_t h_sp = std::min(h_per, kDirectDecodeDefaultTpcCores / std::max(1u, pairs));
            bh = dd_ceil_div(h_per, std::max(1u, h_sp));
        }
        std::vector<::ge::BlockTpcTensor> t = {
            dd_make_tpc_tensor_4d(S.mla_pv, ::ge::kTpcDtBf16, d.head_dim, h_per, g_cnt, rows),
            oa_fp8 ? dd_make_tpc_tensor_2d_strided(S.o_row_scale, ::ge::kTpcDtFp32, rows, g_cnt, rs_stride)
                   : dd_make_tpc_tensor_2d(S.mla_pv, ::ge::kTpcDtBf16, d.head_dim, 1u),
            dd_make_tpc_tensor_1d(ws.rope_pos_va, ::ge::kTpcDtInt32, rows),
            dd_make_tpc_tensor_2d(rope_tab_va, ::ge::kTpcDtFp32, 128u, d.max_rope_seq),
            oa_fp8 ? dd_make_tpc_tensor_4d(S.o_g_fp8[0], ::ge::kTpcDtFp8_143, d.head_dim, h_per, g_cnt, rows)
                   : dd_make_tpc_tensor_4d(S.mla_pv, ::ge::kTpcDtBf16, d.head_dim, h_per, g_cnt, rows),
        };
        const int32_t kvp_start = dd_disjoint_tpc_start(cfg.disjoint_tpc_cores && oa_fp8 && rows <= 6u, 6u);
        post_dst.push_back(make_tpc_op_3d(
            kb.kv_prep_fused_bf16, std::move(t), {oa_fp8 ? 3u : 1u, 0u, 1u /*inverse*/, d.rope_dim},
            h_per, rows, g_cnt, bh, br, bg, tpc_sob_bit(kT3_MlaAttn), kT4_KvPrep,
            /*pin_tpc0=*/false, kvp_start));
    }

    // Op 8 (MME): o_a grouped BGEMM (FP8 when oa_fp8, else BF16)
    const bool fuse_oa = oa_fp8 && cfg.fused_tpc_ops && (d.wob_in % 256u) == 0u && d.o_local_groups == 2u;
    if (oa_fp8) {
        post_dst.push_back(make_mme_op(&mb.o_a, S.o_g_fp8[0], lw.o_a_w_va, S.woa_raw[0],
                                       tpc_sob_bit(kT4_KvPrep), kM5_OA));
        if (!fuse_oa) {
            const uint32_t n_chunks = dd_ceil_div(d.o_lora_rank, 128u);
            const uint32_t g_cnt    = d.o_local_groups;
            uint32_t box0 = n_chunks, box1 = 1u, box2 = 1u;
            if (rows * g_cnt >= kDirectDecodeDefaultTpcCores) {
                const uint32_t g_sp = std::min(g_cnt, kDirectDecodeDefaultTpcCores);
                box2 = dd_ceil_div(g_cnt, g_sp);
                box1 = dd_ceil_div(rows, std::max(1u, kDirectDecodeDefaultTpcCores / g_sp));
            } else {
                const uint32_t c_sp = std::max(1u, kDirectDecodeDefaultTpcCores / std::max(1u, rows * g_cnt));
                box0 = dd_ceil_div(n_chunks, c_sp);
            }
            std::vector<::ge::BlockTpcTensor> t = {
                dd_make_tpc_tensor_3d_strided(S.woa_raw[0], ::ge::kTpcDtBf16,
                                              d.o_lora_rank, rows, g_cnt * d.o_lora_rank, g_cnt, d.o_lora_rank),
                dd_make_tpc_tensor_3d_strided(S.woa_raw[0], ::ge::kTpcDtBf16,
                                              d.o_lora_rank, rows, g_cnt * d.o_lora_rank, g_cnt, d.o_lora_rank),
                dd_make_tpc_tensor_2d_strided(S.o_row_scale, ::ge::kTpcDtFp32, rows, g_cnt, rs_stride),
                dd_make_tpc_tensor_2d(lw.o_a_s_va, ::ge::kTpcDtFp32, d.o_lora_rank, g_cnt),
            };
            post_dst.push_back(make_tpc_op_3d(kb.bf16_to_f8_row, std::move(t), {1u, rows, d.o_lora_rank},
                                              n_chunks, rows, g_cnt, box0, box1, box2,
                                              mme_sob_bit(kM5_OA), kT5_WoaResc));
        }
    } else {
        post_dst.push_back(make_mme_op(&mb.o_a_bf16, S.mla_pv, lw.o_a_w_va, S.woa_raw[0],
                                       tpc_sob_bit(kT4_KvPrep), kM5_OA));
    }

    // Op 10 (TPC): `bf16_to_f8_row` Mode 4 (fused grouped rescale + Q32 + FP8_143) or Mode 3
    if (fuse_oa) {
        std::vector<::ge::BlockTpcTensor> t = {
            dd_make_tpc_tensor_2d(S.woa_raw[0], ::ge::kTpcDtBf16, d.wob_in, rows),
            dd_make_tpc_tensor_2d(S.wob_fp8, ::ge::kTpcDtFp8_143, d.wob_in, rows),
            dd_make_tpc_tensor_1d(S.wob_s, ::ge::kTpcDtFp32, rows),
            dd_make_tpc_tensor_1d(lw.o_a_s_va, ::ge::kTpcDtFp32, d.wob_in),
            dd_make_tpc_tensor_2d_strided(S.o_row_scale, ::ge::kTpcDtFp32, rows, d.o_local_groups, rs_stride),
        };
        post_dst.push_back(make_tpc_op(kb.bf16_to_f8_row, std::move(t), {4u, rows, d.wob_in}, rows,
                                       dd_active_tpcs(rows), mme_sob_bit(kM5_OA), kT6_WobQuant,
                                       /*pin_tpc0=*/false,
                                       dd_disjoint_tpc_start(cfg.disjoint_tpc_cores && rows <= 6u, 0u)));
    } else {
        std::vector<::ge::BlockTpcTensor> t = {
            dd_make_tpc_tensor_2d(S.woa_raw[0], ::ge::kTpcDtBf16, d.wob_in, rows),
            dd_make_tpc_tensor_2d(S.wob_fp8, ::ge::kTpcDtFp8_143, d.wob_in, rows),
            dd_make_tpc_tensor_1d(S.wob_s, ::ge::kTpcDtFp32, rows),
            dd_make_tpc_tensor_1d(lw.o_b_s_va, ::ge::kTpcDtFp32, 1u),
        };
        post_dst.push_back(make_tpc_op(kb.bf16_to_f8_row, std::move(t), {3u, rows, d.wob_in},
                                       rows, dd_active_tpcs(rows),
                                       oa_fp8 ? tpc_sob_bit(kT5_WoaResc) : mme_sob_bit(kM5_OA), kT6_WobQuant,
                                       /*pin_tpc0=*/false,
                                       dd_disjoint_tpc_start(cfg.disjoint_tpc_cores && rows <= 6u, 0u),
                                       dd_smart_inv_flag(cfg.smart_cache_inv, ::ge::kChainOpSkipDcacheInv)));
    }

    // Op 11 (MME): o_b FP8 MME
    post_dst.push_back(make_mme_op(&mb.o_b, S.wob_fp8, lw.o_b_w_va, S.attn_raw,
                                   tpc_sob_bit(kT6_WobQuant), kM6_OB));

    // Ops 12 + 13 (TPC): fused `banz_dsv4_dec_dq_sinkhorn_bf16` (eliminates standalone mhc_sinkhorn_f32
    // cold swap) or separate `mhc_sinkhorn_f32` + `dq_pcie_send_bf16` Mode 0.
    const bool use_fused_dq_sink = cfg.fused_sinkhorn && kb.dq_sinkhorn_bf16.valid();
    if (use_fused_dq_sink) {
        const uint32_t np = (rows <= 8u) ? 4u : 1u;
        const uint32_t g0 = rows * np;
        const uint64_t sc_va = inline_hc ? lw.hc_attn_scale_va : ws.hc_ms_va;
        const uint64_t bs_va = inline_hc ? lw.hc_attn_base_va  : ws.hc_ms_va;
        std::vector<::ge::BlockTpcTensor> t = {
            dd_make_tpc_tensor_2d(S.attn_raw, ::ge::kTpcDtBf16, d.hidden_size, rows),
            dd_make_tpc_tensor_1d(S.wob_s, ::ge::kTpcDtFp32, rows),
            dd_make_tpc_tensor_1d(lw.o_b_s_va, ::ge::kTpcDtFp32, d.hidden_size),
            dd_make_tpc_tensor_2d(dst_sent != 0ULL ? dst_sent : comm_tx_va,
                                  ::ge::kTpcDtBf16, d.hidden_size, rows),
            dd_make_tpc_tensor_2d(ws.hc_raw_mixes_va, ::ge::kTpcDtFp32, rows, 24u),
            dd_make_tpc_tensor_1d(ws.hc_ms_va, ::ge::kTpcDtFp32, rows),
            dd_make_tpc_tensor_1d(sc_va, ::ge::kTpcDtFp32, 3u),
            dd_make_tpc_tensor_1d(bs_va, ::ge::kTpcDtFp32, 24u),
            dd_make_tpc_tensor_2d(ws.attn_hc_pre_va, ::ge::kTpcDtFp32, rows, d.hc_mult),
            dd_make_tpc_tensor_2d(ws.attn_hc_post_va, ::ge::kTpcDtFp32, rows, d.hc_mult),
            dd_make_tpc_tensor_2d(ws.attn_hc_comb_va, ::ge::kTpcDtFp32, rows, d.hc_mult * d.hc_mult),
        };
        std::vector<uint32_t> srfs = {
            np,
            inline_hc ? 1u : 0u,
            dd_f32_bits(d.hc_rms_eps),
            dd_f32_bits(d.hc_pre_eps),
            dd_f32_bits(d.hc_sinkhorn_eps),
            dd_f32_bits(d.hc_post_mult),
            d.hc_sinkhorn_iters,
        };
        const uint32_t wait_dq = mme_sob_bit(kM6_OB) |
                                 ((inline_hc && !pa.split_for_idx) ? mme_sob_bit(kM1_HcProj) : 0u);
        post_dst.push_back(make_tpc_op(kb.dq_sinkhorn_bf16, std::move(t), std::move(srfs),
                                       g0, dd_active_tpcs(g0), wait_dq, -1));
    } else {
        if (inline_hc) {
            const uint32_t tiles = dd_ceil_div(rows, 64u);
            std::vector<::ge::BlockTpcTensor> t = {
                dd_make_tpc_tensor_2d(ws.hc_raw_mixes_va, ::ge::kTpcDtFp32, rows, 24u),
                dd_make_tpc_tensor_1d(ws.hc_ms_va, ::ge::kTpcDtFp32, rows),
                dd_make_tpc_tensor_1d(lw.hc_attn_scale_va, ::ge::kTpcDtFp32, 3u),
                dd_make_tpc_tensor_1d(lw.hc_attn_base_va, ::ge::kTpcDtFp32, 24u),
                dd_make_tpc_tensor_2d(ws.attn_hc_pre_va, ::ge::kTpcDtFp32, rows, d.hc_mult),
                dd_make_tpc_tensor_2d(ws.attn_hc_post_va, ::ge::kTpcDtFp32, rows, d.hc_mult),
                dd_make_tpc_tensor_2d(ws.attn_hc_comb_va, ::ge::kTpcDtFp32, rows, d.hc_mult * d.hc_mult),
            };
            post_dst.push_back(make_tpc_op(kb.hc_sinkhorn_f32, std::move(t),
                                           {dd_f32_bits(d.hc_rms_eps), dd_f32_bits(d.hc_pre_eps),
                                            dd_f32_bits(d.hc_sinkhorn_eps), dd_f32_bits(d.hc_post_mult), d.hc_sinkhorn_iters},
                                           tiles, dd_active_tpcs(tiles),
                                           pa.split_for_idx ? 0u : mme_sob_bit(kM1_HcProj), kT8_Sink,
                                           /*pin_tpc0=*/false,
                                           dd_disjoint_tpc_start(cfg.disjoint_tpc_cores && rows <= 12u, 18u),
                                           dd_smart_inv_flag(cfg.smart_cache_inv, ::ge::kChainOpSkipDcacheInv)));
        }
        {
            const uint32_t np = (rows <= 8u) ? 4u : 1u;
            const uint32_t g0 = rows * np;
            std::vector<::ge::BlockTpcTensor> t = {
                dd_make_tpc_tensor_2d(S.attn_raw, ::ge::kTpcDtBf16, d.hidden_size, rows),
                dd_make_tpc_tensor_1d(S.wob_s, ::ge::kTpcDtFp32, rows),
                dd_make_tpc_tensor_1d(lw.o_b_s_va, ::ge::kTpcDtFp32, d.hidden_size),
                dd_make_tpc_tensor_2d(S.attn_raw, ::ge::kTpcDtBf16, d.hidden_size, rows),
                dd_make_tpc_tensor_2d(dst_sent != 0ULL ? dst_sent : comm_tx_va,
                                      ::ge::kTpcDtBf16, d.hidden_size, rows),
                dd_make_tpc_tensor_1d(ws.dev_route_meta_va, ::ge::kTpcDtInt32, 1u),
                dd_make_tpc_tensor_1d(S.wob_s, ::ge::kTpcDtFp32, 1u),
                dd_make_tpc_tensor_1d(S.wob_s, ::ge::kTpcDtFp32, 1u),
            };
            post_dst.push_back(make_tpc_op(kb.dq_pcie_send_bf16, std::move(t),
                                           {0u, 0u, dd_f32_bits(1.0f), np, 0u},
                                           g0, dd_active_tpcs(g0), mme_sob_bit(kM6_OB), -1));
        }
    }
}

// Appends the zero-copy strided alias tensors of one route tier: `exp_meta` writes `[0, t] = local_eid` at
// stride `cap + 1`, then `slot_tok` at `meta_va + 4` overwrites `[1..cap, t]` with token IDs + `-1` tail,
// producing the exact `[cap + 1, T]` table `banz_dsv4_dec_rmw_2op_f8` consumes, plus `slot_w` `[cap, T]`.
inline void append_route_tier_tensors(std::vector<::ge::BlockTpcTensor>& t,
                                      uint64_t meta_va,
                                      uint64_t weight_va,
                                      uint32_t cap,
                                      uint32_t tiles) {
    t.push_back(dd_make_tpc_tensor_2d_strided(meta_va, ::ge::kTpcDtInt32, 3u, tiles, cap + 1u));
    t.push_back(dd_make_tpc_tensor_2d_strided(meta_va + 4ULL, ::ge::kTpcDtInt32, cap, tiles, cap + 1u));
    t.push_back(dd_make_tpc_tensor_2d(weight_va, ::ge::kTpcDtFp32, cap, tiles));
}

// The replicated shared expert of one layer: `shared_up` FP8 MME -> `banz_dsv4_shared_mid_f8` -> `shared_down`
// FP8 MME into HBM `ws.se_out_hbm_va` (+ `ws.se_hs_hbm_va`), which the Mode 2 epilogue rescales and adds.
// `wait_codes` is the SOB bit of the launch that wrote the `ffn_x` FP8 codes.
// Shared expert mid (TPC) and down (MME). Emitted late on rank 0 so `shared_mid` never fences
// `router_f32` / `pack_qman` in the per-core TPC queue while `shared_up` runs on MME.
inline void append_shared_tail_ops(std::vector<::ge::ChainOpSpec>& ops,
                                   uint32_t rows,
                                   const DirectDecodeDims& d,
                                   const DirectDecodeAttnSramLayout& S,
                                   const DirectDecodeKernelBank& kb,
                                   const DirectDecodeMmeBank& mb,
                                   const DirectDecodeLayerWeights& lw,
                                   const DirectDecodeWorkspaceVas& ws,
                                   int32_t m_shared_up,
                                   int32_t t_swiglu,
                                   int32_t m_shared_down,
                                   int32_t swiglu_start_tpc = -1) {
    const uint32_t sh_i = d.rank_shared_inter();
    std::vector<::ge::BlockTpcTensor> t = {
        dd_make_tpc_tensor_2d(S.se_gu_raw, ::ge::kTpcDtBf16, 2u * sh_i, rows),
        dd_make_tpc_tensor_1d(ws.ffn_x_scale_va, ::ge::kTpcDtFp32, rows),
        dd_make_tpc_tensor_1d(lw.shared_up_s_va, ::ge::kTpcDtFp32, 2u * sh_i),
        dd_make_tpc_tensor_2d(S.se_hq, ::ge::kTpcDtFp8_143, sh_i, rows),
        dd_make_tpc_tensor_1d(ws.se_hs_hbm_va, ::ge::kTpcDtFp32, rows),
    };
    ops.push_back(make_tpc_op(kb.shared_mid_f8, std::move(t),
                              {dd_f32_bits(d.swiglu_limit), rows, sh_i, 0u},
                              rows, dd_active_tpcs(rows), mme_sob_bit(static_cast<uint32_t>(m_shared_up)), t_swiglu,
                              /*pin_tpc0=*/false, swiglu_start_tpc));
    ops.push_back(make_mme_op(&mb.shared_down, S.se_hq, lw.shared_down_w_va, ws.se_out_hbm_va,
                              tpc_sob_bit(static_cast<uint32_t>(t_swiglu)), m_shared_down));
}

inline void append_shared_expert_ops(std::vector<::ge::ChainOpSpec>& ops,
                                     uint32_t rows,
                                     const DirectDecodeDims& d,
                                     const DirectDecodeAttnSramLayout& S,
                                     const DirectDecodeKernelBank& kb,
                                     const DirectDecodeMmeBank& mb,
                                     const DirectDecodeLayerWeights& lw,
                                     const DirectDecodeWorkspaceVas& ws,
                                     uint32_t wait_codes,
                                     int32_t m_shared_up,
                                     int32_t t_swiglu,
                                     int32_t m_shared_down,
                                     int32_t swiglu_start_tpc = -1) {
    ops.push_back(make_mme_op(&mb.shared_up, ws.ffn_x_fp8_va, lw.shared_up_w_va, S.se_gu_raw, wait_codes,
                              m_shared_up));
    append_shared_tail_ops(ops, rows, d, S, kb, mb, lw, ws, m_shared_up, t_swiglu, m_shared_down, swiglu_start_tpc);
}

// Builds ONE unbroken `ffn_prep` `ChainOpSpec` DAG for layer `li` (9-11 ops, 0 host breaks).
// `banz_dsv4_dec_route_rmw_i32` runs on TPC0 immediately after `banz_dsv4_router_f32`, packing
// ascending-sorted local expert assignments via zero-copy strided aliasing directly into
// `rmw_meta` `[cap+1, 96]` + `rmw_w` `[cap, 96]` and publishing the tile counts to `dev_route_meta_va`
// (and, with `write_host_n_used_pcie`, to `ws.host_n_used_dev_va`) while `shared_down` MME +
// `mhc_sinkhorn_f32` run asynchronously. `two_tier_route` binds the cap=8 tables as tier A and the
// cap=32 tables as tier B: experts routed <= 8 rows stay on M=8 tiles and only hot experts pay M=32.
struct FfnStageOptions {
    bool     write_host_n_used_pcie = false; // Strictly device HBM unless explicitly opted in
    bool     two_tier_route         = false; // cap=8 tier A + cap=32 tier B route tables
    bool     with_shared_expert     = true;  // false on a rank whose epilogue drops the shared expert
    bool     defer_shared_tail      = false; // true: caller emits shared_mid + shared_down later (after W13)
    bool     emit_route             = true;  // false: the inline Vector-MoE or TP4 Ping-Pong plans on card
    bool     emit_router            = true;  // false: fused router+pack_qman runs top-k inside EP4 Ping-Pong
    bool     emit_sinkhorn          = true;  // false: fused reduce+sinkhorn runs Sinkhorn at FFN epilogue
    bool     want_fp8_codes         = false; // true: always emit ffn_x_fp8 + ffn_x_scale even when shared/route off
    uint64_t x_q32_va               = 0ULL;  // Nonzero: also write the BF16 act_quant rows (`ffn_in_q8`) there
};

// SOB slots of the FFN stage chain (TPC 0..5, MME 0..3); the inline Vector-MoE takes TPC 6..8 behind them.
inline constexpr int32_t kFfnT0_Norm     = 0;
inline constexpr int32_t kFfnT1_Swiglu   = 1;
inline constexpr int32_t kFfnT2_Topk     = 2;
inline constexpr int32_t kFfnT3_PostMs   = 3;
inline constexpr int32_t kFfnT4_Sink     = 4;
inline constexpr int32_t kFfnT5_NormQ    = 5;
inline constexpr int32_t kFfnM0_Router   = 0;
inline constexpr int32_t kFfnM1_SharedUp = 1;
inline constexpr int32_t kFfnM2_HcProj   = 2;
inline constexpr int32_t kFfnM3_SharedDn = 3;

// One route set of a layer: `banz_dsv4_dec_route_rmw_i32` (8T, or 11T with the cap=32 tier B tables; 6 SRF) packs
// the set's routed rows into the set's tile tables and publishes its tile counts. A tile never clamps: rows over
// its cap split across more tiles.
//   EP4: one set, the rank's strided experts (`ROUTE_FLAG_STRIDED_EP`, `e = world * l + rank`).
//   TP4-sharded: the rank holds every expert and the kernel takes at most 128 a launch, so set g is the experts
//     `[g * 96, (g + 1) * 96)`: the kernel's contiguous mapping with `rank = g`, `world = sets`. Every rank plans
//     the same sets, so each rank's partial covers each routed (token, expert) once and the FFN AllReduce sums the
//     ranks' 576 wide slices of it.
inline ::ge::ChainOpSpec make_route_set_op(uint32_t rows,
                                           uint32_t rank,
                                           uint32_t set,
                                           const DirectDecodeDims& d,
                                           const DirectDecodeKernelBank& kb,
                                           const DirectDecodeLayerWeights& lw,
                                           const DirectDecodeWorkspaceVas& ws,
                                           const FfnStageOptions& o,
                                           int32_t explicit_start_tpc = -1) {
    const uint32_t sets       = d.route_sets();
    const uint32_t e_local    = std::max(1u, lw.local_n_experts / sets);
    // Two tiers publish {n_cap8, n_cap32, ROUTE_ABI_TWO_TIER}; a single tier keeps its proven 1 + 2 words.
    const uint32_t host_words = o.two_tier_route ? 3u : 1u;
    const uint32_t dev_words  = o.two_tier_route ? 3u : 2u;
    const uint64_t counts_off = uint64_t(set) * kDirectDecodeRouteSetCountBytes;
    const uint64_t counts_va  = ws.set_route_counts_va(set);
    std::vector<::ge::BlockTpcTensor> t = {
        dd_make_tpc_tensor_2d(ws.topk_idx_va, ::ge::kTpcDtInt32, d.topk, rows),
        dd_make_tpc_tensor_2d(ws.topk_w_va, ::ge::kTpcDtFp32, d.topk, rows),
        dd_make_tpc_tensor_1d(ws.rope_pos_va, ::ge::kTpcDtInt32, rows),
    };
    append_route_tier_tensors(t, ws.set_meta_cap8_va(set), ws.set_w_cap8_va(set), kDirectDecodeCapSmall, e_local);
    t.push_back(dd_make_tpc_tensor_1d(o.write_host_n_used_pcie ? ws.host_n_used_dev_va + counts_off : counts_va,
                                      ::ge::kTpcDtInt32, host_words));
    t.push_back(dd_make_tpc_tensor_1d(counts_va, ::ge::kTpcDtInt32, dev_words));
    if (o.two_tier_route) {
        append_route_tier_tensors(t, ws.set_meta_cap32_va(set), ws.set_w_cap32_va(set), kDirectDecodeCapLarge,
                                  kDirectDecodeMaxM32Slots);
    }
    const uint32_t route_flags = 1u /*ROUTE_FLAG_CHECK_POS*/ |
                                 (d.moe_tp_sharded ? 0u : 2u /*ROUTE_FLAG_STRIDED_EP*/) |
                                 4u /*ROUTE_FLAG_LAYOUT_2D*/ |
                                 (o.two_tier_route ? kDirectDecodeRouteFlagTwoTier : 0u);
    std::vector<uint32_t> srfs = {
        rows,
        d.topk,
        e_local,
        d.moe_tp_sharded ? set : rank,
        d.moe_tp_sharded ? sets : d.world_size,
        route_flags,
    };
    return make_tpc_op(kb.route_rmw_i32, std::move(t), std::move(srfs),
                       1u, 1u, tpc_sob_bit(kFfnT2_Topk), -1,
                       /*pin_tpc0=*/(explicit_start_tpc < 0), explicit_start_tpc);
}

// Whether the FFN stage can also write the BF16 act_quant rows: the collapse kernel must be loaded, and a rank
// that still needs the FP8 codes (its shared expert reads them) must have the row scale as their plane 1.
inline bool ffn_stage_supports_q32(const DirectDecodeKernelBank& kb, const DirectDecodeWorkspaceVas& ws,
                                   const DirectDecodeDims& d, uint32_t rows, bool with_shared_expert) noexcept {
    if (!kb.hc_norm_q32.valid() || (d.hidden_size % 128u) != 0u) return false;
    return !with_shared_expert || fp8_scale_planes_ok(ws.ffn_x_fp8_va, ws.ffn_x_scale_va, d.hidden_size, rows);
}

inline std::vector<::ge::ChainOpSpec> build_ffn_stage_ops(uint32_t rows,
                                                          uint32_t rank,
                                                          const DirectDecodeDims& d,
                                                          const DirectDecodeConfig& cfg,
                                                          const DirectDecodeAttnSramLayout& S,
                                                          const DirectDecodeKernelBank& kb,
                                                          const DirectDecodeMmeBank& mb,
                                                          const DirectDecodeLayerWeights& lw,
                                                          const DirectDecodeWorkspaceVas& ws,
                                                          uint64_t comm_rx_va,
                                                          const FfnStageOptions& o) {
    std::vector<::ge::ChainOpSpec> ops;
    ops.reserve(14u);

    const bool inline_hc = (direct_decode_uses_fast_ar(rows) ? cfg.inline_hc_small_b : cfg.inline_hc_large_b) &&
                           DirectDecodeMmeBank::tmpl_ready(mb.hc_proj_bf16) && lw.hc_ffn_fn_va != 0ULL &&
                           lw.hc_ffn_scale_va != 0ULL && lw.hc_ffn_base_va != 0ULL;
    const bool want_q32  = (o.x_q32_va != 0ULL);
    // The FP8 codes of `ffn_in`: read by the shared expert, RMW-MoE gathers, and TP4 Ping-Pong pack_qman.
    const bool want_codes = o.with_shared_expert || o.emit_route || o.want_fp8_codes;
    const bool fold_stage = inline_hc && cfg.fused_tpc_ops && kb.hc_stage_q32.valid() &&
                            (d.hidden_size % 256u) == 0u &&
                            fp8_scale_planes_ok(ws.ffn_x_fp8_va, ws.ffn_x_scale_va, d.hidden_size, rows);
    const bool fold_q32   = fold_stage || want_q32 ||
                            (inline_hc && stage_norm_q32_foldable(cfg, kb, ws.ffn_x_fp8_va, ws.ffn_x_scale_va,
                                                                  d.hidden_size, rows));
    // The collapse runs as its own launch behind the post scatter whenever the Sinkhorn is inline or the
    // collapse kernel has to write the act_quant rows (unless folded into hc_stage_q32).
    const bool split_collapse = !fold_stage && (inline_hc || want_q32);
    const uint64_t bias_vl_va  = (lw.gate_bias_vl_va != 0ULL) ? lw.gate_bias_vl_va : lw.gate_bias_va;
    const uint64_t is_img_va   = (ws.is_image_va != 0ULL) ? ws.is_image_va : ws.rope_pos_va;

    constexpr int32_t kT0_Norm     = kFfnT0_Norm;
    constexpr int32_t kT1_Swiglu   = kFfnT1_Swiglu;
    constexpr int32_t kT2_Topk     = kFfnT2_Topk;
    constexpr int32_t kT3_PostMs   = kFfnT3_PostMs;
    constexpr int32_t kT4_Sink     = kFfnT4_Sink;
    constexpr int32_t kT5_NormQ    = kFfnT5_NormQ;

    constexpr int32_t kM0_Router   = kFfnM0_Router;
    constexpr int32_t kM1_SharedUp = kFfnM1_SharedUp;
    constexpr int32_t kM2_HcProj   = kFfnM2_HcProj;
    constexpr int32_t kM3_SharedDn = kFfnM3_SharedDn;

    // Op 0: Exact mHC pre-FFN sequence (0 host breaks!):
    //   When `inline_hc`: Mode 0 (post-Attn + hc_ms) -> { hc_proj_bf16 (lw.hc_ffn_fn_va) || Mode 1 (pre-collapse +
    //   ffn_rmsnorm + FP8_143 quant) }. The FFN collapse reads this block's attention Sinkhorn pre
    //   (`ws.attn_hc_pre_va`), the pairing the StepExecutor routes as `attn_pre`. The FFN Sinkhorn
    //   (`pre_mix_va` = the pre handed to the next block's attention collapse and to `final_norm`, plus
    //   `ffn_hc_post/comb`) is emitted after `router_f32` and overlaps the shared expert.
    if (fold_stage) {
        HcStageQ32Vas v{};
        v.x_res_va  = ws.x_res_va;
        v.h_sub_va  = comm_rx_va;
        v.post_va   = ws.attn_hc_post_va;
        v.comb_va   = ws.attn_hc_comb_va;
        v.pre_va    = ws.attn_hc_pre_va;
        v.weight_va = lw.ffn_norm_va;
        v.ms_va     = ws.hc_ms_va;
        v.norm_va   = S.x_norm;
        v.q32_va    = o.x_q32_va;
        v.fp8_va    = ws.ffn_x_fp8_va;
        v.scale_va  = ws.ffn_x_scale_va;
        ops.push_back(make_hc_stage_q32_op(kb, d, rows, v, 0u, dd_direct_rx_peer_stride(cfg, rows, d), kT0_Norm,
                                           dd_disjoint_tpc_start(cfg.disjoint_tpc_cores, 0u)));
    } else if (split_collapse) {
        {
            std::vector<::ge::BlockTpcTensor> t = {
                dd_make_tpc_tensor_3d(ws.x_res_va, ::ge::kTpcDtBf16, d.hidden_size, d.hc_mult, rows),
                dd_make_tpc_tensor_2d(comm_rx_va, ::ge::kTpcDtBf16, d.hidden_size, rows),
                dd_make_tpc_tensor_2d(ws.attn_hc_post_va, ::ge::kTpcDtFp32, rows, d.hc_mult),
                dd_make_tpc_tensor_2d(ws.attn_hc_comb_va, ::ge::kTpcDtFp32, rows, d.hc_mult * d.hc_mult),
                dd_make_tpc_tensor_2d(ws.pre_mix_va, ::ge::kTpcDtFp32, rows, d.hc_mult),
                dd_make_tpc_tensor_1d(lw.ffn_norm_va, ::ge::kTpcDtBf16, d.hidden_size),
                dd_make_tpc_tensor_1d(ws.hc_ms_va, ::ge::kTpcDtFp32, rows),
                dd_make_tpc_tensor_2d(S.x_norm, ::ge::kTpcDtBf16, d.hidden_size, rows),
                dd_make_tpc_tensor_2d(ws.ffn_x_fp8_va, ::ge::kTpcDtFp8_143, d.hidden_size, rows),
                dd_make_tpc_tensor_1d(ws.ffn_x_scale_va, ::ge::kTpcDtFp32, rows),
            };
            // Without the inline Sinkhorn nothing reads `hc_ms`, as on the fused Mode 2 path below.
            uint32_t flags = inline_hc ? 0u : 16u /*HCF_FLAG_SKIP_MS*/;
            dd_apply_direct_rx_to_hc_op(t, flags, d.hidden_size, rows, dd_direct_rx_peer_stride(cfg, rows, d));
            ops.push_back(make_tpc_op(kb.hc_fused_fp8, std::move(t),
                                      {0u /*mode=0: post+ms*/, flags,
                                       dd_f32_bits(d.hc_rms_eps), dd_f32_bits(d.rms_norm_eps), rows},
                                      rows, dd_active_tpcs(rows), 0u, kT3_PostMs,
                                      /*pin_tpc0=*/false, dd_disjoint_tpc_start(cfg.disjoint_tpc_cores, 0u)));
        }
        if (inline_hc) {
            ops.push_back(make_mme_op(&mb.hc_proj_bf16, lw.hc_ffn_fn_va, ws.x_res_va, ws.hc_raw_mixes_va,
                                      tpc_sob_bit(kT3_PostMs), kM2_HcProj));
        }
        if (fold_q32) {
            // Collapse + ffn_norm + per-32 act_quant in the one launch (signals T0: no Op 0b): the FP8 codes
            // for the readers that take them, and the BF16 act_quant rows for the inline Vector-MoE.
            StageNormQ32Vas nv{};
            nv.x_res_va  = ws.x_res_va;
            nv.pre_va    = ws.attn_hc_pre_va;
            nv.weight_va = lw.ffn_norm_va;
            nv.norm_va   = S.x_norm;
            nv.q32_va    = o.x_q32_va;
            nv.fp8_va    = want_codes ? ws.ffn_x_fp8_va : 0ULL;
            nv.scale_va  = want_codes ? ws.ffn_x_scale_va : 0ULL;
            ops.push_back(make_stage_norm_q32_op(kb, d, rows, nv, tpc_sob_bit(kT3_PostMs), kT0_Norm,
                                                 dd_disjoint_tpc_start(cfg.disjoint_tpc_cores, 0u)));
        } else {
            std::vector<::ge::BlockTpcTensor> t = {
                dd_make_tpc_tensor_3d(ws.x_res_va, ::ge::kTpcDtBf16, d.hidden_size, d.hc_mult, rows),
                dd_make_tpc_tensor_2d(comm_rx_va, ::ge::kTpcDtBf16, d.hidden_size, rows),
                dd_make_tpc_tensor_2d(ws.attn_hc_post_va, ::ge::kTpcDtFp32, rows, d.hc_mult),
                dd_make_tpc_tensor_2d(ws.attn_hc_comb_va, ::ge::kTpcDtFp32, rows, d.hc_mult * d.hc_mult),
                dd_make_tpc_tensor_2d(ws.attn_hc_pre_va, ::ge::kTpcDtFp32, rows, d.hc_mult),
                dd_make_tpc_tensor_1d(lw.ffn_norm_va, ::ge::kTpcDtBf16, d.hidden_size),
                dd_make_tpc_tensor_1d(ws.hc_ms_va, ::ge::kTpcDtFp32, rows),
                dd_make_tpc_tensor_2d(S.x_norm, ::ge::kTpcDtBf16, d.hidden_size, rows),
                dd_make_tpc_tensor_2d(ws.ffn_x_fp8_va, ::ge::kTpcDtFp8_143, d.hidden_size, rows),
                dd_make_tpc_tensor_1d(ws.ffn_x_scale_va, ::ge::kTpcDtFp32, rows),
            };
            ops.push_back(make_tpc_op(kb.hc_fused_fp8, std::move(t),
                                      {1u /*mode=1: pre+norm+fp8*/, 2u /*HCF_FLAG_WRITE_NORM*/, dd_f32_bits(d.hc_rms_eps),
                                       dd_f32_bits(d.rms_norm_eps), rows},
                                      rows, dd_active_tpcs(rows), tpc_sob_bit(kT3_PostMs), kT0_Norm,
                                      /*pin_tpc0=*/false, dd_disjoint_tpc_start(cfg.disjoint_tpc_cores, 0u),
                                      dd_smart_inv_flag(cfg.smart_cache_inv, ::ge::kChainOpSkipDltCacheInv)));
        }
    } else {
        std::vector<::ge::BlockTpcTensor> t = {
            dd_make_tpc_tensor_3d(ws.x_res_va, ::ge::kTpcDtBf16, d.hidden_size, d.hc_mult, rows),
            dd_make_tpc_tensor_2d(comm_rx_va, ::ge::kTpcDtBf16, d.hidden_size, rows),
            dd_make_tpc_tensor_2d(ws.attn_hc_post_va, ::ge::kTpcDtFp32, rows, d.hc_mult),
            dd_make_tpc_tensor_2d(ws.attn_hc_comb_va, ::ge::kTpcDtFp32, rows, d.hc_mult * d.hc_mult),
            dd_make_tpc_tensor_2d(ws.attn_hc_pre_va, ::ge::kTpcDtFp32, rows, d.hc_mult),
            dd_make_tpc_tensor_1d(lw.ffn_norm_va, ::ge::kTpcDtBf16, d.hidden_size),
            dd_make_tpc_tensor_1d(ws.hc_ms_va, ::ge::kTpcDtFp32, rows),
            dd_make_tpc_tensor_2d(S.x_norm, ::ge::kTpcDtBf16, d.hidden_size, rows),
            dd_make_tpc_tensor_2d(ws.ffn_x_fp8_va, ::ge::kTpcDtFp8_143, d.hidden_size, rows),
            dd_make_tpc_tensor_1d(ws.ffn_x_scale_va, ::ge::kTpcDtFp32, rows),
        };
        uint32_t flags = 2u /*HCF_FLAG_WRITE_NORM*/ | 16u /*HCF_FLAG_SKIP_MS*/;
        dd_apply_direct_rx_to_hc_op(t, flags, d.hidden_size, rows, dd_direct_rx_peer_stride(cfg, rows, d));
        ops.push_back(make_tpc_op(kb.hc_fused_fp8, std::move(t),
                                  {2u /*mode=2*/, flags,
                                   dd_f32_bits(d.hc_rms_eps), dd_f32_bits(d.rms_norm_eps), rows},
                                  rows, dd_active_tpcs(rows), 0u, kT0_Norm,
                                  /*pin_tpc0=*/false, dd_disjoint_tpc_start(cfg.disjoint_tpc_cores, 0u)));
    }

    // Op 0b (TPC): per-32 UE8M0 act_quant + per-row FP8_143 of `ffn_in` (waits T0 -> signals T5).
    // The router keeps reading the unquantized BF16 `x_norm` rows, as the StepExecutor routes `ffn_in`.
    // Folded into the collapse launch above when `fold_q32`, which then signals T0 with the codes written.
    if (!fold_q32) {
        ops.push_back(make_stage_input_q32_op(kb, rows, d.hidden_size, S.x_norm, ws.ffn_x_fp8_va,
                                              ws.ffn_x_scale_va, tpc_sob_bit(kT0_Norm), kT5_NormQ,
                                              dd_disjoint_tpc_start(cfg.disjoint_tpc_cores, 0u),
                                              dd_smart_inv_flag(cfg.smart_cache_inv, ::ge::kChainOpSkipDcacheInv)));
    }

    // Op 1 (MME): router BF16 -> FP32 MME (waits T0 -> signals M0)
    ops.push_back(make_mme_op(&mb.router_bf16, S.x_norm, lw.gate_weight_va, S.router_logits,
                              tpc_sob_bit(kT0_Norm), kM0_Router));
    if (fold_stage) {
        ops.push_back(make_mme_op(&mb.hc_proj_bf16, lw.hc_ffn_fn_va, ws.x_res_va, ws.hc_raw_mixes_va,
                                  tpc_sob_bit(kT0_Norm), kM2_HcProj));
    }

    // Disjoint TPC core bands for parallel small-grid FFN branches (`BANZ_DSV41_DD_DISJOINT_TPC_CORES=1`):
    //   rows <= 6: hc/norm [0..5], shared_mid [6..11], router_f32 [12..17], mhc_sinkhorn [18], route_rmw [19..22]
    //   rows == 8: hc/norm [0..7], shared_mid [8..15], router_f32 [16..23], mhc_sinkhorn [0],  route_rmw [1..4]
    //   rows ==12: shared_mid [12..23], router_f32 [0..11], multi-set route_rmw [18..21]
    const int32_t sh_mid_start =
        !cfg.disjoint_tpc_cores ? -1
                                : (rows <= 6u ? 6 : (rows <= 8u ? 8 : (rows <= 12u ? 12 : -1)));
    const int32_t router_start =
        !cfg.disjoint_tpc_cores ? -1
                                : (rows <= 6u ? 12 : (rows <= 8u ? 16 : (rows <= 12u ? 0 : -1)));
    const int32_t sink_start =
        !cfg.disjoint_tpc_cores ? -1
                                : (rows <= 6u ? 18 : (rows <= 8u ? 0 : -1));

    // Ops 2, 4, 5: the replicated shared expert. When `defer_shared_tail` is set, only `shared_up` MME
    // is queued here so `shared_mid` never fences `router_f32`/`pack_qman` in the TPC queue.
    const uint32_t wait_codes = tpc_sob_bit(fold_q32 ? kT0_Norm : kT5_NormQ);
    if (o.with_shared_expert && o.defer_shared_tail) {
        ops.push_back(make_mme_op(&mb.shared_up, ws.ffn_x_fp8_va, lw.shared_up_w_va, S.se_gu_raw, wait_codes,
                                  kM1_SharedUp));
    } else if (o.with_shared_expert) {
        append_shared_expert_ops(ops, rows, d, S, kb, mb, lw, ws, wait_codes, kM1_SharedUp, kT1_Swiglu,
                                 kM3_SharedDn, sh_mid_start);
    }

    // Op 6 (TPC): `banz_dsv4_router_f32` (skipped when fused into router_pack_qman)
    if (o.emit_router) {
        std::vector<::ge::BlockTpcTensor> t = {
            dd_make_tpc_tensor_2d(S.router_logits, ::ge::kTpcDtFp32, d.num_routed_experts, rows),
            dd_make_tpc_tensor_1d(lw.gate_bias_va, ::ge::kTpcDtFp32, d.num_routed_experts),
            dd_make_tpc_tensor_1d(bias_vl_va, ::ge::kTpcDtFp32, d.num_routed_experts),
            dd_make_tpc_tensor_1d(is_img_va, ::ge::kTpcDtInt32, rows),
            dd_make_tpc_tensor_2d(ws.topk_idx_va, ::ge::kTpcDtInt32, d.topk, rows),
            dd_make_tpc_tensor_2d(ws.topk_w_va, ::ge::kTpcDtFp32, d.topk, rows),
        };
        const uint32_t use_vl = (lw.gate_bias_vl_va != 0ULL && lw.gate_bias_vl_va != lw.gate_bias_va) ? 1u : 0u;
        std::vector<uint32_t> srfs = {
            d.topk,
            dd_f32_bits(1.0f / d.gate_temp),
            dd_f32_bits(d.route_scale),
            use_vl,
            1u /*renorm*/,
        };
        ops.push_back(make_tpc_op(kb.router_f32, std::move(t), std::move(srfs),
                                  rows, dd_active_tpcs(rows), mme_sob_bit(kM0_Router), kT2_Topk,
                                  /*pin_tpc0=*/false, router_start,
                                  dd_smart_inv_flag(cfg.smart_cache_inv, ::ge::kChainOpSkipDcacheInv)));
    }

    // Op 6b (TPC): `mhc_sinkhorn_f32` (skipped when fused into ep4_reduce_sinkhorn)
    if (inline_hc && o.emit_sinkhorn) {
        const uint32_t tiles = dd_ceil_div(rows, 64u);
        std::vector<::ge::BlockTpcTensor> t = {
            dd_make_tpc_tensor_2d(ws.hc_raw_mixes_va, ::ge::kTpcDtFp32, rows, 24u),
            dd_make_tpc_tensor_1d(ws.hc_ms_va, ::ge::kTpcDtFp32, rows),
            dd_make_tpc_tensor_1d(lw.hc_ffn_scale_va, ::ge::kTpcDtFp32, 3u),
            dd_make_tpc_tensor_1d(lw.hc_ffn_base_va, ::ge::kTpcDtFp32, 24u),
            dd_make_tpc_tensor_2d(ws.pre_mix_va, ::ge::kTpcDtFp32, rows, d.hc_mult),
            dd_make_tpc_tensor_2d(ws.ffn_hc_post_va, ::ge::kTpcDtFp32, rows, d.hc_mult),
            dd_make_tpc_tensor_2d(ws.ffn_hc_comb_va, ::ge::kTpcDtFp32, rows, d.hc_mult * d.hc_mult),
        };
        std::vector<uint32_t> srfs = {
            dd_f32_bits(d.hc_rms_eps),
            dd_f32_bits(d.hc_pre_eps),
            dd_f32_bits(d.hc_sinkhorn_eps),
            dd_f32_bits(d.hc_post_mult),
            d.hc_sinkhorn_iters,
        };
        ops.push_back(make_tpc_op(kb.hc_sinkhorn_f32, std::move(t), std::move(srfs),
                                  tiles, dd_active_tpcs(tiles), mme_sob_bit(kM2_HcProj), kT4_Sink,
                                  /*pin_tpc0=*/false, sink_start,
                                  dd_smart_inv_flag(cfg.smart_cache_inv, ::ge::kChainOpSkipDcacheInv)));
    }

    // Op 7 (TPC0 pinned, or cores 19..22 when disjoint_tpc_cores=1): `banz_dsv4_dec_route_rmw_i32`, one launch a
    // route set (`make_route_set_op`): 1 on an EP4 pack, 4 on a TP4-sharded one. They stay the chain's last TPC ops.
    if (o.emit_route) {
        const uint32_t n_sets = d.route_sets();
        for (uint32_t set = 0u; set < n_sets; ++set) {
            int32_t route_start = -1;
            if (cfg.disjoint_tpc_cores) {
                if (rows <= 6u) {
                    route_start = static_cast<int32_t>(19u + (set & 3u));
                } else if (rows <= 8u) {
                    route_start = static_cast<int32_t>(1u + (set & 3u));
                } else if (n_sets > 1u) {
                    route_start = static_cast<int32_t>(18u + (set & 3u));
                }
            }
            ops.push_back(make_route_set_op(rows, rank, set, d, kb, lw, ws, o, route_start));
        }
    }

    return ops;
}

// The `ffn_prep` chain of layer `layer_id`: the FFN stage with its route op (see `build_ffn_stage_ops`).
// `with_shared_expert == false` drops the three shared expert ops on a rank that never adds them.
inline std::vector<::ge::ChainOpSpec> build_ffn_prep_chain_ops(uint32_t layer_id,
                                                               uint32_t rows,
                                                               uint32_t rank,
                                                               const DirectDecodeDims& d,
                                                               const DirectDecodeConfig& cfg,
                                                               const DirectDecodeAttnSramLayout& S,
                                                               const DirectDecodeKernelBank& kb,
                                                               const DirectDecodeMmeBank& mb,
                                                               const DirectDecodeLayerWeights& lw,
                                                               const DirectDecodeWorkspaceVas& ws,
                                                               uint64_t comm_rx_va,
                                                               bool write_host_n_used_pcie = false,
                                                               bool two_tier_route = false,
                                                               bool with_shared_expert = true) {
    (void)layer_id;
    FfnStageOptions o{};
    o.write_host_n_used_pcie = write_host_n_used_pcie;
    o.two_tier_route         = two_tier_route;
    o.with_shared_expert     = with_shared_expert;
    return build_ffn_stage_ops(rows, rank, d, cfg, S, kb, mb, lw, ws, comm_rx_va, o);
}

// Builds ONE pre-compiled exact-`k_exp` 45 MiB 4-Slot SRAM RMW-MoE `ChainOpSpec` DAG using the
// single-ISA `banz_dsv4_dec_rmw_2op_f8` kernel (15 tensors, 7 SRFs, Modes 0/1/2), 0 I-cache
// switches, 0 host breaks, and sentinel VAs stamped for < 10 us per-layer Host-ECB patching!
inline std::vector<::ge::ChainOpSpec> build_rmw_moe_chain_ops(uint32_t k_exp,
                                                              uint32_t cap,
                                                              uint32_t total_slots,
                                                              uint32_t start_slot,
                                                              uint32_t rows,
                                                              bool emit_final_bf16,
                                                              bool use_3op,
                                                              const DirectDecodeDims& d,
                                                              const DirectDecodeRmwSramLayout& S,
                                                              const DirectDecodeKernelBank& kb,
                                                              const ::ge::MmeDescriptorTemplate* w13_tmpl,
                                                              const ::ge::MmeDescriptorTemplate* w2_tmpl,
                                                              const DirectDecodeWorkspaceVas& ws,
                                                              uint32_t fp4_w13_stride = 0u,
                                                              uint32_t fp4_s13_stride = 0u,
                                                              uint32_t fp4_w2_stride = 0u,
                                                              uint32_t fp4_s2_stride = 0u,
                                                              bool per_expert_va_patch = false,
                                                              bool add_shared_in_epilogue = true) {
    (void)use_3op;
    std::vector<::ge::ChainOpSpec> ops;
    if (k_exp == 0u) return ops;
    ops.reserve(static_cast<size_t>(k_exp) * (per_expert_va_patch ? 5u : 4u) + 4u);

    const uint32_t H          = d.hidden_size;
    const uint32_t I          = d.rank_moe_inter();
    const uint32_t E          = d.local_experts; // The experts of one route set
    const uint32_t w13_stride = (fp4_w13_stride > 0u) ? fp4_w13_stride : ((H / 2u) * (2u * I));
    const uint32_t s13_stride = (fp4_s13_stride > 0u) ? fp4_s13_stride : ((H / 32u) * (2u * I));
    const uint32_t w2_stride  = (fp4_w2_stride > 0u) ? fp4_w2_stride : ((I / 2u) * H);
    const uint32_t s2_stride  = (fp4_s2_stride > 0u) ? fp4_s2_stride : ((I / 32u) * H);

    const uint64_t pk13_va  = make_ecb_sentinel_va(EcbPatchTag::kFp4Pk13Addr);
    const uint64_t st13_va  = make_ecb_sentinel_va(EcbPatchTag::kFp4St13Addr);
    const uint64_t cc13_va  = make_ecb_sentinel_va(EcbPatchTag::kFp4Cc13Addr);
    const uint64_t cs13_va  = make_ecb_sentinel_va(EcbPatchTag::kFp4Cs13Addr);
    const uint64_t pk2_va   = make_ecb_sentinel_va(EcbPatchTag::kFp4Pk2Addr);
    const uint64_t st2_va   = make_ecb_sentinel_va(EcbPatchTag::kFp4St2Addr);
    const uint64_t cc2_va   = make_ecb_sentinel_va(EcbPatchTag::kFp4Cc2Addr);
    const uint64_t cs2_va   = make_ecb_sentinel_va(EcbPatchTag::kFp4Cs2Addr);
    const uint64_t sh_cs_va = make_ecb_sentinel_va(EcbPatchTag::kSharedDownScaleAddr);
    const uint64_t meta_va  = make_ecb_sentinel_va(EcbPatchTag::kRmwMetaAddr);
    const uint64_t wt_va    = make_ecb_sentinel_va(EcbPatchTag::kRmwWeightAddr);
    const uint64_t fin_va   = make_ecb_sentinel_va(EcbPatchTag::kFinDstAddr);

    // Monotonic modulo-16 TPC SOB / modulo-8 MME SOB allocators (hardware SOB counters accumulate
    // monotonically up to 32767 so slot reuse across iterations is 100% race-free).
    uint32_t next_tpc_sob = 0u;
    uint32_t next_mme_sob = 0u;
    auto alloc_tpc_sob = [&]() noexcept -> int32_t {
        return static_cast<int32_t>((next_tpc_sob++) & 15u);
    };
    auto alloc_mme_sob = [&]() noexcept -> int32_t {
        return static_cast<int32_t>((next_mme_sob++) & 7u);
    };

    // Mode 0 (contiguous w1||w3, or final ScatterAdd-only when exp_slot < 0):
    // Gather `x_hbm -> x_tile[g_b], xs_tile[g_b]` (when exp_slot >= 0) + Expand `w13 -> rmw_slot[0]`
    // [+ optional ScatterAdd when sc_slot >= 0].
    auto push_mode0 = [&](int32_t sc_slot, uint32_t sc_b, int32_t exp_slot, uint32_t g_b,
                          uint32_t wait_mask, int32_t sig_slot) {
        const uint32_t flg = ((exp_slot >= 0) ? 1u /*do_gather*/ : 0u) | 4u /*w_in_swiglu*/;
        std::vector<::ge::BlockTpcTensor> t = {
            dd_make_tpc_tensor_3d_strided(pk13_va, ::ge::kTpcDtUint8, H / 2u, 2u * I, H / 2u, E, w13_stride),
            dd_make_tpc_tensor_3d_strided(st13_va, ::ge::kTpcDtUint8, H / 32u, 2u * I, H / 32u, E, s13_stride),
            dd_make_tpc_tensor_2d(cc13_va, ::ge::kTpcDtUint8, 2u * I, E),
            dd_make_tpc_tensor_2d(S.rmw_slot[0], ::ge::kTpcDtFp8_143, H, 2u * I),
            dd_make_tpc_tensor_2d(meta_va, ::ge::kTpcDtInt32, cap + 1u, total_slots),
            dd_make_tpc_tensor_2d(wt_va, ::ge::kTpcDtFp32, cap, total_slots),
            dd_make_tpc_tensor_2d(cs13_va, ::ge::kTpcDtFp32, 2u * I, E),
            dd_make_tpc_tensor_2d(cs2_va, ::ge::kTpcDtFp32, H, E),
            dd_make_tpc_tensor_2d(ws.ffn_x_fp8_va, ::ge::kTpcDtFp8_143, H, rows),
            dd_make_tpc_tensor_1d(ws.ffn_x_scale_va, ::ge::kTpcDtFp32, rows),
            dd_make_tpc_tensor_2d(S.x_tile[g_b], ::ge::kTpcDtFp8_143, H, cap),
            dd_make_tpc_tensor_1d(S.xs_tile[g_b], ::ge::kTpcDtFp32, cap),
            dd_make_tpc_tensor_2d(S.out_raw[sc_b], ::ge::kTpcDtBf16, H, cap),
            dd_make_tpc_tensor_1d(S.hs_tile[sc_b], ::ge::kTpcDtFp32, cap),
            dd_make_tpc_tensor_2d(ws.comm_acc_f32_va, ::ge::kTpcDtFp32, H, rows),
        };
        std::vector<uint32_t> srfs = {
            0u /*mode=0*/,
            static_cast<uint32_t>(-1),
            static_cast<uint32_t>(sc_slot),
            static_cast<uint32_t>(exp_slot),
            cap,
            dd_f32_bits(d.swiglu_limit),
            flg,
        };
        ops.push_back(make_tpc_op(kb.rmw_2op_f8, std::move(t), std::move(srfs),
                                  kDirectDecodeDefaultTpcCores, kDirectDecodeDefaultTpcCores,
                                  wait_mask, sig_slot));
    };

    // Mode 0 (per-expert `.bnzw` VA patching): splits `w1 -> rmw_slot[0]` (with gather) + `w3 -> rmw_slot[1]`
    // so arbitrary non-contiguous `.bnzw` expert weights unpack directly into contiguous `rmw_slot[0..1]`
    // for ONE fused `w13` MME with ZERO extra HBM!
    auto push_mode0_split_bnzw = [&](uint32_t rel_slot, int32_t exp_slot, uint32_t g_b,
                                     uint32_t wait_mask, int32_t sig_w1, int32_t sig_w3) {
        const uint64_t w1_pk = make_per_expert_sentinel_va(rel_slot, PerExpertFp4Kind::kW1Pk);
        const uint64_t w1_st = make_per_expert_sentinel_va(rel_slot, PerExpertFp4Kind::kW1St);
        const uint64_t w3_pk = make_per_expert_sentinel_va(rel_slot, PerExpertFp4Kind::kW3Pk);
        const uint64_t w3_st = make_per_expert_sentinel_va(rel_slot, PerExpertFp4Kind::kW3St);
        {
            std::vector<::ge::BlockTpcTensor> t = {
                dd_make_tpc_tensor_2d(w1_pk, ::ge::kTpcDtUint8, H / 2u, I),
                dd_make_tpc_tensor_2d(w1_st, ::ge::kTpcDtUint8, H / 32u, I),
                dd_make_tpc_tensor_2d_strided(cc13_va, ::ge::kTpcDtUint8, I, E, 2u * I),
                dd_make_tpc_tensor_2d(S.rmw_slot[0], ::ge::kTpcDtFp8_143, H, I),
                dd_make_tpc_tensor_2d(meta_va, ::ge::kTpcDtInt32, cap + 1u, total_slots),
                dd_make_tpc_tensor_2d(wt_va, ::ge::kTpcDtFp32, cap, total_slots),
                dd_make_tpc_tensor_2d(cs13_va, ::ge::kTpcDtFp32, 2u * I, E),
                dd_make_tpc_tensor_2d(cs2_va, ::ge::kTpcDtFp32, H, E),
                dd_make_tpc_tensor_2d(ws.ffn_x_fp8_va, ::ge::kTpcDtFp8_143, H, rows),
                dd_make_tpc_tensor_1d(ws.ffn_x_scale_va, ::ge::kTpcDtFp32, rows),
                dd_make_tpc_tensor_2d(S.x_tile[g_b], ::ge::kTpcDtFp8_143, H, cap),
                dd_make_tpc_tensor_1d(S.xs_tile[g_b], ::ge::kTpcDtFp32, cap),
                dd_make_tpc_tensor_2d(S.out_raw[0], ::ge::kTpcDtBf16, H, cap),
                dd_make_tpc_tensor_1d(S.hs_tile[0], ::ge::kTpcDtFp32, cap),
                dd_make_tpc_tensor_2d(ws.comm_acc_f32_va, ::ge::kTpcDtFp32, H, rows),
            };
            ops.push_back(make_tpc_op(
                kb.rmw_2op_f8, std::move(t),
                {0u, static_cast<uint32_t>(-1), static_cast<uint32_t>(-1), static_cast<uint32_t>(exp_slot),
                 cap, dd_f32_bits(d.swiglu_limit), 1u /*do_gather*/ | 4u /*w_in_swiglu*/},
                kDirectDecodeDefaultTpcCores, kDirectDecodeDefaultTpcCores, wait_mask, sig_w1));
        }
        {
            std::vector<::ge::BlockTpcTensor> t = {
                dd_make_tpc_tensor_2d(w3_pk, ::ge::kTpcDtUint8, H / 2u, I),
                dd_make_tpc_tensor_2d(w3_st, ::ge::kTpcDtUint8, H / 32u, I),
                dd_make_tpc_tensor_2d_strided(cc13_va + I, ::ge::kTpcDtUint8, I, E, 2u * I),
                dd_make_tpc_tensor_2d(S.rmw_slot[1], ::ge::kTpcDtFp8_143, H, I),
                dd_make_tpc_tensor_2d(meta_va, ::ge::kTpcDtInt32, cap + 1u, total_slots),
                dd_make_tpc_tensor_2d(wt_va, ::ge::kTpcDtFp32, cap, total_slots),
                dd_make_tpc_tensor_2d(cs13_va, ::ge::kTpcDtFp32, 2u * I, E),
                dd_make_tpc_tensor_2d(cs2_va, ::ge::kTpcDtFp32, H, E),
                dd_make_tpc_tensor_2d(ws.ffn_x_fp8_va, ::ge::kTpcDtFp8_143, H, rows),
                dd_make_tpc_tensor_1d(ws.ffn_x_scale_va, ::ge::kTpcDtFp32, rows),
                dd_make_tpc_tensor_2d(S.x_tile[g_b], ::ge::kTpcDtFp8_143, H, cap),
                dd_make_tpc_tensor_1d(S.xs_tile[g_b], ::ge::kTpcDtFp32, cap),
                dd_make_tpc_tensor_2d(S.out_raw[0], ::ge::kTpcDtBf16, H, cap),
                dd_make_tpc_tensor_1d(S.hs_tile[0], ::ge::kTpcDtFp32, cap),
                dd_make_tpc_tensor_2d(ws.comm_acc_f32_va, ::ge::kTpcDtFp32, H, rows),
            };
            ops.push_back(make_tpc_op(
                kb.rmw_2op_f8, std::move(t),
                {0u, static_cast<uint32_t>(-1), static_cast<uint32_t>(-1), static_cast<uint32_t>(exp_slot),
                 cap, dd_f32_bits(d.swiglu_limit), 4u /*w_in_swiglu, no duplicate gather*/},
                kDirectDecodeDefaultTpcCores, kDirectDecodeDefaultTpcCores,
                tpc_sob_bit(static_cast<uint32_t>(sig_w1)), sig_w3));
        }
    };

    // Mode 1: SwiGLU(`sw_slot`, bank `sw_b`) + ScatterAdd(`sc_slot`, bank `sc_b`) + Expand `w2(exp_slot) -> rmw_slot[2 + sw_b]`.
    auto push_mode1 = [&](uint32_t rel_slot, int32_t sw_slot, uint32_t sw_b, int32_t sc_slot, uint32_t sc_b,
                          int32_t exp_slot, uint32_t wait_mask, int32_t sig_slot) {
        const uint32_t flg = 4u /*w_in_swiglu*/ | 8u /*apply_q32*/;
        const ::ge::BlockTpcTensor w2_pk_t =
            per_expert_va_patch
                ? dd_make_tpc_tensor_2d(make_per_expert_sentinel_va(rel_slot, PerExpertFp4Kind::kW2Pk),
                                        ::ge::kTpcDtUint8, I / 2u, H)
                : dd_make_tpc_tensor_3d_strided(pk2_va, ::ge::kTpcDtUint8, I / 2u, H, I / 2u, E, w2_stride);
        const ::ge::BlockTpcTensor w2_st_t =
            per_expert_va_patch
                ? dd_make_tpc_tensor_2d(make_per_expert_sentinel_va(rel_slot, PerExpertFp4Kind::kW2St),
                                        ::ge::kTpcDtUint8, I / 32u, H)
                : dd_make_tpc_tensor_3d_strided(st2_va, ::ge::kTpcDtUint8, I / 32u, H, I / 32u, E, s2_stride);
        std::vector<::ge::BlockTpcTensor> t = {
            w2_pk_t,
            w2_st_t,
            dd_make_tpc_tensor_2d(cc2_va, ::ge::kTpcDtUint8, H, E),
            dd_make_tpc_tensor_2d(S.rmw_slot[2u + sw_b], ::ge::kTpcDtFp8_143, I, H),
            dd_make_tpc_tensor_2d(meta_va, ::ge::kTpcDtInt32, cap + 1u, total_slots),
            dd_make_tpc_tensor_2d(wt_va, ::ge::kTpcDtFp32, cap, total_slots),
            dd_make_tpc_tensor_2d(cs13_va, ::ge::kTpcDtFp32, 2u * I, E),
            dd_make_tpc_tensor_2d(cs2_va, ::ge::kTpcDtFp32, H, E),
            dd_make_tpc_tensor_2d(S.gu_raw[sw_b], ::ge::kTpcDtBf16, 2u * I, cap),
            dd_make_tpc_tensor_1d(S.xs_tile[sw_b], ::ge::kTpcDtFp32, cap),
            dd_make_tpc_tensor_2d(S.hq_tile[sw_b], ::ge::kTpcDtFp8_143, I, cap),
            dd_make_tpc_tensor_1d(S.hs_tile[sw_b], ::ge::kTpcDtFp32, cap),
            dd_make_tpc_tensor_2d(S.out_raw[sc_b], ::ge::kTpcDtBf16, H, cap),
            dd_make_tpc_tensor_1d(S.hs_tile[sc_b], ::ge::kTpcDtFp32, cap),
            dd_make_tpc_tensor_2d(ws.comm_acc_f32_va, ::ge::kTpcDtFp32, H, rows),
        };
        std::vector<uint32_t> srfs = {
            1u /*mode=1*/,
            static_cast<uint32_t>(sw_slot),
            static_cast<uint32_t>(sc_slot),
            static_cast<uint32_t>(exp_slot),
            cap,
            dd_f32_bits(d.swiglu_limit),
            flg,
        };
        ops.push_back(make_tpc_op(kb.rmw_2op_f8, std::move(t), std::move(srfs),
                                  kDirectDecodeDefaultTpcCores, kDirectDecodeDefaultTpcCores,
                                  wait_mask, sig_slot));
    };

    // Mode 2: Final Epilogue ScatterAdd(`sc_slot`) + rescaled `shared_down` HBM add (Rank 0 only;
    // Ranks 1..3 set `skip_shared` so the 4-rank AllReduce yields 1.0x shared_down, not 4.0x!)
    // + direct BF16 store to `fast_ar_send_va` / `comm_tx_hbm_va` + zero `comm_acc_f32`!
    auto push_mode2 = [&](int32_t sc_slot, uint32_t sc_b, uint32_t wait_mask, int32_t sig_slot) {
        const uint32_t flg = 4u /*w_in_swiglu*/ | 64u /*zero_acc*/ |
                             (add_shared_in_epilogue ? 32u /*sh_rescale*/ : 16u /*skip_shared*/);
        const uint32_t cap_rows = (rows << 16u) | cap;
        std::vector<::ge::BlockTpcTensor> t = {
            dd_make_tpc_tensor_2d(S.rmw_slot[2u], ::ge::kTpcDtUint8, I / 2u, H),
            dd_make_tpc_tensor_2d(S.rmw_slot[2u], ::ge::kTpcDtUint8, I / 32u, H),
            dd_make_tpc_tensor_2d(cc2_va, ::ge::kTpcDtUint8, H, E),
            dd_make_tpc_tensor_2d(S.rmw_slot[2u], ::ge::kTpcDtFp8_143, I, H),
            dd_make_tpc_tensor_2d(meta_va, ::ge::kTpcDtInt32, cap + 1u, total_slots),
            dd_make_tpc_tensor_2d(wt_va, ::ge::kTpcDtFp32, cap, total_slots),
            dd_make_tpc_tensor_1d(sh_cs_va, ::ge::kTpcDtFp32, H),
            dd_make_tpc_tensor_2d(cs2_va, ::ge::kTpcDtFp32, H, E),
            dd_make_tpc_tensor_2d(ws.se_out_hbm_va, ::ge::kTpcDtBf16, H, rows),
            dd_make_tpc_tensor_1d(ws.se_hs_hbm_va, ::ge::kTpcDtFp32, rows),
            dd_make_tpc_tensor_2d(fin_va, ::ge::kTpcDtBf16, H, rows),
            dd_make_tpc_tensor_1d(ws.se_hs_hbm_va, ::ge::kTpcDtFp32, rows),
            dd_make_tpc_tensor_2d(S.out_raw[sc_b], ::ge::kTpcDtBf16, H, cap),
            dd_make_tpc_tensor_1d(S.hs_tile[sc_b], ::ge::kTpcDtFp32, cap),
            dd_make_tpc_tensor_2d(ws.comm_acc_f32_va, ::ge::kTpcDtFp32, H, rows),
        };
        std::vector<uint32_t> srfs = {
            2u /*mode=2: epilogue*/,
            static_cast<uint32_t>(-1),
            static_cast<uint32_t>(sc_slot),
            static_cast<uint32_t>(-1),
            cap_rows,
            dd_f32_bits(d.swiglu_limit),
            flg,
        };
        ops.push_back(make_tpc_op(kb.rmw_2op_f8, std::move(t), std::move(srfs),
                                  kDirectDecodeDefaultTpcCores, kDirectDecodeDefaultTpcCores,
                                  wait_mask, sig_slot));
    };

    // Prologue: gather(0) + unpack w13(0) -> MME w13(0)
    int32_t m_w13     = alloc_mme_sob();
    int32_t m_w2_prev = -1;
    if (per_expert_va_patch) {
        const int32_t t_w1 = alloc_tpc_sob();
        const int32_t t_w3 = alloc_tpc_sob();
        push_mode0_split_bnzw(0u, static_cast<int32_t>(start_slot), 0u, 0u, t_w1, t_w3);
        ops.push_back(make_mme_op(w13_tmpl, S.x_tile[0], S.rmw_slot[0], S.gu_raw[0],
                                  tpc_sob_bit(static_cast<uint32_t>(t_w1)) | tpc_sob_bit(static_cast<uint32_t>(t_w3)),
                                  m_w13));
    } else {
        const int32_t t_w13_0 = alloc_tpc_sob();
        push_mode0(-1, 0u, static_cast<int32_t>(start_slot), 0u, 0u, t_w13_0);
        ops.push_back(make_mme_op(w13_tmpl, S.x_tile[0], S.rmw_slot[0], S.gu_raw[0],
                                  tpc_sob_bit(static_cast<uint32_t>(t_w13_0)), m_w13));
    }

    int32_t m_last_w2 = -1;
    for (uint32_t k = 0u; k < k_exp; ++k) {
        const uint32_t b  = k & 1u;
        const uint32_t bn = b ^ 1u;
        const bool     hn = (k + 1u < k_exp);

        const int32_t  t_m1    = alloc_tpc_sob();
        const int32_t  m_w2    = alloc_mme_sob();
        const uint32_t wait_m1 = mme_sob_bit(static_cast<uint32_t>(m_w13)) |
                                 ((m_w2_prev >= 0) ? mme_sob_bit(static_cast<uint32_t>(m_w2_prev)) : 0u);

        // Mode 1: SwiGLU(k) + ScatterAdd(k-1) + Unpack w2(k) -> rmw_slot[2 + b]
        push_mode1(k, static_cast<int32_t>(start_slot + k), b,
                   (k >= 1u) ? static_cast<int32_t>(start_slot + k - 1u) : -1, bn,
                   static_cast<int32_t>(start_slot + k), wait_m1, t_m1);

        // MME w2(k) overlaps 100% with Mode 0(k+1) gather + unpack w13(k+1)!
        ops.push_back(make_mme_op(w2_tmpl, S.hq_tile[b], S.rmw_slot[2u + b], S.out_raw[b],
                                  tpc_sob_bit(static_cast<uint32_t>(t_m1)), m_w2));

        if (hn) {
            const int32_t m_w13_next = alloc_mme_sob();
            if (per_expert_va_patch) {
                const int32_t t_w1 = alloc_tpc_sob();
                const int32_t t_w3 = alloc_tpc_sob();
                push_mode0_split_bnzw(k + 1u, static_cast<int32_t>(start_slot + k + 1u), bn,
                                      tpc_sob_bit(static_cast<uint32_t>(t_m1)), t_w1, t_w3);
                ops.push_back(make_mme_op(
                    w13_tmpl, S.x_tile[bn], S.rmw_slot[0], S.gu_raw[bn],
                    tpc_sob_bit(static_cast<uint32_t>(t_w1)) | tpc_sob_bit(static_cast<uint32_t>(t_w3)),
                    m_w13_next));
            } else {
                const int32_t t_w13_next = alloc_tpc_sob();
                push_mode0(-1, 0u, static_cast<int32_t>(start_slot + k + 1u), bn,
                           tpc_sob_bit(static_cast<uint32_t>(t_m1)), t_w13_next);
                ops.push_back(make_mme_op(w13_tmpl, S.x_tile[bn], S.rmw_slot[0], S.gu_raw[bn],
                                          tpc_sob_bit(static_cast<uint32_t>(t_w13_next)), m_w13_next));
            }
            m_w2_prev = m_w2;
            m_w13     = m_w13_next;
        } else {
            m_last_w2 = m_w2;
        }
    }

    // Epilogue for final expert `K - 1`:
    //   - `emit_final_bf16 == true` : Mode 2 (ScatterAdd + rescaled shared_down [Rank 0] + PCIe BF16 store + zero_acc)
    //   - `emit_final_bf16 == false`: Mode 0 with `exp_slot = -1` (ScatterAdd only into `comm_acc_f32`)
    const uint32_t wait_final = (m_last_w2 >= 0) ? mme_sob_bit(static_cast<uint32_t>(m_last_w2)) : 0u;
    const uint32_t bl         = (k_exp - 1u) & 1u;
    if (emit_final_bf16) {
        push_mode2(static_cast<int32_t>(start_slot + k_exp - 1u), bl, wait_final, -1);
    } else {
        push_mode0(static_cast<int32_t>(start_slot + k_exp - 1u), bl, -1, 0u, wait_final, -1);
    }

    return ops;
}

// 1-op fallback chain when `n_used == 0` (no local routed experts picked on this rank):
// runs `banz_dsv4_dec_rmw_2op_f8` Mode 2 with `sc_slot = -1`, adding rescaled `shared_down`
// (`ws.se_out_hbm_va`, Rank 0 only) directly to `comm_acc_f32`, storing BF16 directly to
// `fast_ar_send_va` / `comm_tx_hbm_va`, and zeroing `comm_acc_f32`!
// The Mode 2 epilogue alone (`sc_slot = -1`): `fin = bf16(comm_acc + rescaled shared_down)` on the rank that
// adds the shared expert, `fin = bf16(comm_acc)` elsewhere, then `comm_acc = 0`. `sh_cs_va` is the layer's
// `shared_down` column scale and `fin_va` the AllReduce send buffer (sentinels when the image is patched).
inline ::ge::ChainOpSpec make_shared_epilogue_op(uint32_t rows,
                                                 const DirectDecodeDims& d,
                                                 const DirectDecodeRmwSramLayout& S,
                                                 const DirectDecodeKernelBank& kb,
                                                 const DirectDecodeWorkspaceVas& ws,
                                                 bool add_shared_in_epilogue,
                                                 uint64_t sh_cs_va,
                                                 uint64_t fin_va,
                                                 uint32_t wait_mask) {
    const uint32_t H        = d.hidden_size;
    const uint32_t I        = d.rank_moe_inter();
    const uint32_t flg      = 64u /*zero_acc*/ |
                              (add_shared_in_epilogue ? 32u /*sh_rescale*/ : 16u /*skip_shared*/);
    const uint32_t cap_rows = (rows << 16u) | kDirectDecodeCapSmall;

    std::vector<::ge::BlockTpcTensor> t = {
        dd_make_tpc_tensor_2d(S.rmw_slot[2], ::ge::kTpcDtUint8, I / 2u, H),
        dd_make_tpc_tensor_2d(S.rmw_slot[2], ::ge::kTpcDtUint8, I / 32u, H),
        dd_make_tpc_tensor_1d(S.rmw_slot[2], ::ge::kTpcDtUint8, H),
        dd_make_tpc_tensor_2d(S.rmw_slot[2], ::ge::kTpcDtFp8_143, I, H),
        dd_make_tpc_tensor_2d(ws.rmw_meta_cap8_va, ::ge::kTpcDtInt32, kDirectDecodeCapSmall + 1u,
                              kDirectDecodeMaxM8Slots),
        dd_make_tpc_tensor_2d(ws.rmw_w_cap8_va, ::ge::kTpcDtFp32, kDirectDecodeCapSmall,
                              kDirectDecodeMaxM8Slots),
        dd_make_tpc_tensor_1d(sh_cs_va, ::ge::kTpcDtFp32, H),
        dd_make_tpc_tensor_1d(sh_cs_va, ::ge::kTpcDtFp32, H),
        dd_make_tpc_tensor_2d(ws.se_out_hbm_va, ::ge::kTpcDtBf16, H, rows),
        dd_make_tpc_tensor_1d(ws.se_hs_hbm_va, ::ge::kTpcDtFp32, rows),
        dd_make_tpc_tensor_2d(fin_va, ::ge::kTpcDtBf16, H, rows),
        dd_make_tpc_tensor_1d(ws.se_hs_hbm_va, ::ge::kTpcDtFp32, rows),
        dd_make_tpc_tensor_2d(S.out_raw[0], ::ge::kTpcDtBf16, H, kDirectDecodeCapSmall),
        dd_make_tpc_tensor_1d(S.hs_tile[0], ::ge::kTpcDtFp32, kDirectDecodeCapSmall),
        dd_make_tpc_tensor_2d(ws.comm_acc_f32_va, ::ge::kTpcDtFp32, H, rows),
    };
    std::vector<uint32_t> srfs = {
        2u /*mode=2: epilogue*/,
        static_cast<uint32_t>(-1),
        static_cast<uint32_t>(-1),
        static_cast<uint32_t>(-1),
        cap_rows,
        dd_f32_bits(d.swiglu_limit),
        flg,
    };
    return make_tpc_op(kb.rmw_2op_f8, std::move(t), std::move(srfs),
                       kDirectDecodeDefaultTpcCores, kDirectDecodeDefaultTpcCores, wait_mask, -1);
}

inline std::vector<::ge::ChainOpSpec> build_zero_expert_send_ops(uint32_t rows,
                                                                 const DirectDecodeDims& d,
                                                                 const DirectDecodeRmwSramLayout& S,
                                                                 const DirectDecodeKernelBank& kb,
                                                                 const DirectDecodeWorkspaceVas& ws,
                                                                 bool add_shared_in_epilogue = true) {
    return {make_shared_epilogue_op(rows, d, S, kb, ws, add_shared_in_epilogue,
                                    make_ecb_sentinel_va(EcbPatchTag::kSharedDownScaleAddr),
                                    make_ecb_sentinel_va(EcbPatchTag::kFinDstAddr), 0u)};
}

// ============================================================================
// Inline on-card Vector-MoE for rows <= 16 (`BANZ_DSV41_DD_VMOE=1`)
// ============================================================================
//
// One chain per layer runs the whole FFN stage: the collapse, router and shared expert of `ffn_prep`, then
// `banz_dsv4_moe_active_plan_i32` compacts the routed picks on the card and `banz_dsv4_mxfp4_vmoe_f8` runs the
// up projections with SwiGLU (Mode 0) and the down projections (Mode 1) straight from the MXFP4 weights in
// HBM, and the Mode 2 epilogue sends the BF16 partial. The host reads no route and drains nothing between the
// stage's launches. Tensor and SRF order are the StepExecutor Vector-MoE's (`tools/banz_dsv41_vmoe.hpp`:
// `make_active_plan_params`, `make_vmoe_mode0_params`, `make_vmoe_mode1_params`), weights stay MXFP4.

inline constexpr uint32_t kDdVmoeMaxRows        = 16u;
inline constexpr uint32_t kDdVmoeMetaInts       = 64u;   // `kVmoeMetaInts`
inline constexpr uint32_t kDdVmoeMaxPlanExperts = 384u;  // `AP_MAX_E_LOCAL` of the planner ELF
inline constexpr uint32_t kDdVmoeMaxKernelK     = 8192u; // The FP8 MAC kernel's K ceiling
inline constexpr uint32_t kDdVmoeFlagLinearW    = 1u << 0;
inline constexpr uint32_t kDdVmoeFlagAccumY     = 1u << 1;
inline constexpr uint32_t kDdVmoeFlagQ32Act     = 1u << 2;
inline constexpr uint32_t kDdVmoeFlagMulWInMid  = 1u << 3;
inline constexpr uint32_t kDdVmoeFlagBalancedN  = 1u << 4;
inline constexpr uint32_t kDdVmoeFlagM1SplitRem = 1u << 5;
inline constexpr uint32_t kDdVmoeFlagFp8Mac     = 1u << 6;
inline constexpr uint32_t kDdVmoeFlagHotFp8     = 1u << 7;
inline constexpr uint32_t kDdVmoeWorkerShift    = 8u;
// SOB slots behind the FFN stage's: every planner launch, every Mode 0 and every Mode 1 share one each.
inline constexpr int32_t  kDdVmoeT6_Plan        = 6;
inline constexpr int32_t  kDdVmoeT7_Up          = 7;
inline constexpr int32_t  kDdVmoeT8_Down        = 8;

enum class DdVmoeLayoutKind : uint8_t {
    kEp4 = 0u, // 96 whole experts a rank (`e % 4 == rank`), intermediate 2304
    kTp4 = 1u, // All 384 experts on every rank, each sharded to intermediate 576
};

// Which routed experts a rank holds and how wide its slice of each is. The planner ELF takes at most 128
// local experts a launch, so a rank plans its experts in `groups()` strided sets of `group_experts()`: set g
// holds the experts `e % world == rank` (EP4, one set) or `e % 4 == g` (TP4, four sets, every rank alike).
struct DdVmoeLayout {
    DdVmoeLayoutKind kind    = DdVmoeLayoutKind::kEp4;
    uint32_t         n_local = 96u;
    uint32_t         inter   = 2304u;

    static DdVmoeLayout ep4(const DirectDecodeDims& d) noexcept {
        return DdVmoeLayout{DdVmoeLayoutKind::kEp4, d.local_experts, d.moe_inter};
    }
    static DdVmoeLayout tp4(const DirectDecodeDims& d) noexcept {
        return DdVmoeLayout{DdVmoeLayoutKind::kTp4, d.num_routed_experts,
                            d.moe_inter / std::max(1u, d.world_size)};
    }
    // The layout of the pack `d` describes.
    static DdVmoeLayout of(const DirectDecodeDims& d) noexcept { return d.moe_tp_sharded ? tp4(d) : ep4(d); }
    // Every rank holds every expert under its own id (TP4), or the strided ones `e % world == rank` (EP4).
    constexpr bool     is_tp4() const noexcept { return kind == DdVmoeLayoutKind::kTp4; }
    constexpr uint32_t expert_stride() const noexcept { return is_tp4() ? 1u : 4u; }
    constexpr uint32_t expert_start(uint32_t rank) const noexcept { return is_tp4() ? 0u : rank; }
    constexpr uint32_t groups() const noexcept { return 1u; }
    constexpr uint32_t group_experts() const noexcept { return n_local / groups(); }
    constexpr const char* name() const noexcept { return kind == DdVmoeLayoutKind::kTp4 ? "tp4" : "ep4"; }
};

// The launch guard of `banz_dsv4_mxfp4_vmoe_f8` (`main`: `b0 | b1 | b2`, a refused launch writes nothing):
// SWZ-0x100 weights, K a multiple of 256 up to 8192, N a multiple of 32 (Mode 0) or 64 (Mode 1).
inline constexpr bool dd_vmoe_f8_accepts(uint32_t k, uint32_t n, bool mode1, bool is_swz) noexcept {
    return is_swz && k >= 256u && k <= kDdVmoeMaxKernelK && (k % 256u) == 0u && n > 0u &&
           (n % (mode1 ? 64u : 32u)) == 0u;
}

// Why the loaded ELFs cannot run `lay`, or nullptr when they can. `k_tail64` says the loaded Mode 1 takes a
// K that ends in a 64-wide tail (TP4's 576 = 2 x 256 + 64): kernels/src/banz_dsv4_mxfp4_vmoe_f8.c does
// (`has_tail64`), an ELF built before that refuses the launch and must leave the flag false.
inline const char* dd_vmoe_layout_blocker(const DdVmoeLayout& lay, const DirectDecodeDims& d, bool is_swz,
                                          bool k_tail64) noexcept {
    if (!is_swz) return "the FP8 MAC kernel needs SWZ-0x100 MXFP4 weights";
    if (lay.n_local == 0u || lay.inter == 0u || (lay.n_local % lay.groups()) != 0u ||
        lay.group_experts() > kDdVmoeMaxPlanExperts) {
        return "the planner takes at most 128 local experts a launch";
    }
    if (!dd_vmoe_f8_accepts(d.hidden_size, lay.inter, /*mode1=*/false, is_swz)) {
        return "the up projection shape (K = hidden, N = intermediate) fails the kernel's launch guard";
    }
    const bool tail64 = k_tail64 && (lay.inter % 256u) == 64u && lay.inter <= kDdVmoeMaxKernelK;
    if (!tail64 && !dd_vmoe_f8_accepts(lay.inter, d.hidden_size, /*mode1=*/true, is_swz)) {
        return "the down projection K (intermediate) is not a multiple of 256: banz_dsv4_mxfp4_vmoe_f8 "
               "refuses the launch (needs an ELF with the 64-wide K tail)";
    }
    return nullptr;
}

// One planner set's HBM scratch (the StepExecutor's `VmoeScratchLayout`), `mid` rows padded to whole 256 B lines.
struct DdVmoeScratchLayout {
    uint64_t active_e_off   = 0ULL;
    uint64_t active_cnt_off = 0ULL;
    uint64_t active_tok_off = 0ULL;
    uint64_t active_w_off   = 0ULL;
    uint64_t meta_out_off   = 0ULL;
    uint64_t mid_off        = 0ULL;
    uint64_t total_bytes    = 0ULL;
    uint32_t max_slots      = 0u;
    uint32_t max_ae         = 0u;
    uint32_t mid_row_elems  = 0u; // BF16 elements between two (slot, expert) rows of `mid`

    static DdVmoeScratchLayout compute(uint32_t rows, uint32_t top_k, uint32_t group_experts,
                                       uint32_t inter) noexcept {
        DdVmoeScratchLayout s{};
        s.max_slots     = std::max(1u, rows);
        s.max_ae        = std::min(group_experts, std::max(1u, rows * top_k));
        s.mid_row_elems = static_cast<uint32_t>(dd_align_up(inter, 128ULL));
        const uint64_t n = group_experts;
        uint64_t off = 0ULL;
        s.active_e_off   = off; off += dd_align_up(n * sizeof(int32_t), 256ULL);
        s.active_cnt_off = off; off += dd_align_up(n * sizeof(int32_t), 256ULL);
        s.active_tok_off = off; off += dd_align_up(uint64_t(s.max_slots) * n * sizeof(int32_t), 256ULL);
        s.active_w_off   = off; off += dd_align_up(uint64_t(s.max_slots) * n * sizeof(float), 256ULL);
        s.meta_out_off   = off; off += dd_align_up(uint64_t(kDdVmoeMetaInts) * sizeof(int32_t), 256ULL);
        s.mid_off        = off;
        off += dd_align_up(uint64_t(s.mid_row_elems) * s.max_slots * s.max_ae * sizeof(uint16_t), 256ULL);
        s.total_bytes    = off;
        return s;
    }
};

// HBM scratch one rank needs for `rows`-row buckets of `lay`: one planner-set slab per set, back to back.
inline uint64_t dd_vmoe_scratch_bytes(const DdVmoeLayout& lay, uint32_t rows, uint32_t top_k) noexcept {
    return DdVmoeScratchLayout::compute(rows, top_k, lay.group_experts(), lay.inter).total_bytes * lay.groups();
}

// One layer's MXFP4 routed expert weights as the Vector-MoE kernels read them (dim 0 fastest, SWZ-0x100):
//   up_w U8 [H/2, inter, 2, n_local] (w1, w3), up_sc U8 [H/32, inter, 2, n_local],
//   dn_w U8 [inter/2, H, 1, n_local] (w2),     dn_sc U8 [inter/32, H, 1, n_local].
struct DirectDecodeVmoeLayerWeights {
    ::ge::BlockTpcTensor up_w{};
    ::ge::BlockTpcTensor up_sc{};
    ::ge::BlockTpcTensor dn_w{};
    ::ge::BlockTpcTensor dn_sc{};
    bool                 hot_fp8_on = false;
    ::ge::BlockTpcTensor hot_map{};
    ::ge::BlockTpcTensor up_hot_w{};
    ::ge::BlockTpcTensor up_hot_cs{};
    ::ge::BlockTpcTensor dn_hot_w{};
    ::ge::BlockTpcTensor dn_hot_cs{};

    bool valid() const noexcept {
        return dd_tensor_va(up_w) != 0ULL && dd_tensor_va(up_sc) != 0ULL && dd_tensor_va(dn_w) != 0ULL &&
               dd_tensor_va(dn_sc) != 0ULL;
    }
};

// What the session hands the engine to run the routed MoE on card.
struct DirectDecodeVmoeBinding {
    DirectDecodeKernelEntry                   active_plan;  // banz_dsv4_moe_active_plan_i32 (7T, 5 SRF)
    DirectDecodeKernelEntry                   vmoe_f8;      // banz_dsv4_mxfp4_vmoe_f8 (12T, 4 SRF)
    DdVmoeLayout                              layout{};
    bool                                      weights_swz = true;
    bool                                      f8_k_tail64 = false; // The loaded Mode 1 takes K % 256 == 64
    uint64_t                                  scratch_va    = 0ULL; // Zeroed HBM slab
    uint64_t                                  scratch_bytes = 0ULL;
    std::vector<DirectDecodeVmoeLayerWeights> layers;               // [num_layers]

    bool kernels_loaded() const noexcept { return active_plan.valid() && vmoe_f8.valid(); }
};

// The uniform 4D window over `parts` matrices of every local expert: `part_vas[l * parts + p]` must sit at
// `base + p * part_stride + l * expert_stride` (the kernels index experts by one stride).
inline bool dd_vmoe_uniform_window(const std::vector<uint64_t>& part_vas, uint32_t row_bytes, uint32_t n_rows,
                                   uint32_t parts, uint32_t n_local, ::ge::BlockTpcTensor& out, std::string* err) {
    auto fail = [err](const char* why) {
        if (err != nullptr) *err = why;
        return false;
    };
    if (parts == 0u || parts > 2u || n_local == 0u || part_vas.size() != size_t(parts) * n_local) {
        return fail("vmoe weights: unexpected matrix count");
    }
    const uint64_t mat_bytes = uint64_t(row_bytes) * n_rows;
    const uint64_t base      = part_vas[0];
    if (base == 0ULL) return fail("vmoe weights: zero base VA");
    const uint64_t p1 = (parts > 1u) ? part_vas[1] : (base + mat_bytes);
    const uint64_t l1 = (n_local > 1u) ? part_vas[parts] : (base + (p1 - base) * parts);
    if (p1 < base || l1 < base) return fail("vmoe weights: descending matrix or expert VAs");
    const uint64_t s2 = p1 - base;
    const uint64_t s3 = l1 - base;
    if (s2 < mat_bytes || s3 < s2 * (parts - 1u) + mat_bytes) return fail("vmoe weights: overlapping strides");
    if (s2 > 0xFFFFFFFFULL || s3 > 0xFFFFFFFFULL) return fail("vmoe weights: expert stride exceeds 32 bits");
    for (uint32_t l = 0u; l < n_local; ++l) {
        for (uint32_t p = 0u; p < parts; ++p) {
            if (part_vas[size_t(l) * parts + p] != base + uint64_t(p) * s2 + uint64_t(l) * s3) {
                return fail("vmoe weights: non-uniform expert spacing (the kernels need one expert stride)");
            }
        }
    }
    out = dd_make_tpc_tensor_4d_strided(base, ::ge::kTpcDtUint8, row_bytes, n_rows, parts, n_local, row_bytes,
                                        static_cast<uint32_t>(s2), static_cast<uint32_t>(s3));
    return true;
}

// The Vector-MoE weight windows of one layer for `lay`, from the engine's own expert VAs (contiguous `w1 || w3`
// packs or the per-expert `.bnzw` tables): every expert the rank holds, `lay.inter` wide.
inline bool build_vmoe_layer_weights(const DirectDecodeLayerWeights& lw, const DirectDecodeDims& d,
                                     const DdVmoeLayout& lay, DirectDecodeVmoeLayerWeights& out,
                                     std::string* err = nullptr) {
    const uint32_t H = d.hidden_size, I = lay.inter, E = lw.local_n_experts;
    if (E == 0u || E > lw.w1_pk_va.size() || E != lay.n_local) {
        if (err != nullptr) {
            *err = "vmoe weights: local expert count outside [1, 96] (EP4) or not the " +
                   std::to_string(lay.n_local) + " experts of the " + lay.name() + " layout";
        }
        return false;
    }
    std::vector<uint64_t> up_w(size_t(E) * 2u), up_sc(size_t(E) * 2u), dn_w(E), dn_sc(E);
    for (uint32_t l = 0u; l < E; ++l) {
        if (lw.fp4_contiguous_w13) {
            const uint64_t w13 = lw.fp4_w13_stride ? lw.fp4_w13_stride : uint64_t(H / 2u) * (2u * I);
            const uint64_t s13 = lw.fp4_s13_stride ? lw.fp4_s13_stride : uint64_t(H / 32u) * (2u * I);
            const uint64_t w2  = lw.fp4_w2_stride ? lw.fp4_w2_stride : uint64_t(I / 2u) * H;
            const uint64_t s2  = lw.fp4_s2_stride ? lw.fp4_s2_stride : uint64_t(I / 32u) * H;
            up_w[l * 2u]       = lw.fp4_pk13_va + l * w13;
            up_w[l * 2u + 1u]  = up_w[l * 2u] + uint64_t(H / 2u) * I;
            up_sc[l * 2u]      = lw.fp4_st13_va + l * s13;
            up_sc[l * 2u + 1u] = up_sc[l * 2u] + uint64_t(H / 32u) * I;
            dn_w[l]            = lw.fp4_pk2_va + l * w2;
            dn_sc[l]           = lw.fp4_st2_va + l * s2;
        } else {
            up_w[l * 2u]       = lw.w1_pk_va[l];
            up_w[l * 2u + 1u]  = lw.w3_pk_va[l];
            up_sc[l * 2u]      = lw.w1_st_va[l];
            up_sc[l * 2u + 1u] = lw.w3_st_va[l];
            dn_w[l]            = lw.w2_pk_va[l];
            dn_sc[l]           = lw.w2_st_va[l];
        }
    }
    return dd_vmoe_uniform_window(up_w, H / 2u, I, 2u, E, out.up_w, err) &&
           dd_vmoe_uniform_window(up_sc, H / 32u, I, 2u, E, out.up_sc, err) &&
           dd_vmoe_uniform_window(dn_w, I / 2u, H, 1u, E, out.dn_w, err) &&
           dd_vmoe_uniform_window(dn_sc, I / 32u, H, 1u, E, out.dn_sc, err);
}

// The EP4 windows (96 whole experts, intermediate 2304).
inline bool build_vmoe_ep4_layer_weights(const DirectDecodeLayerWeights& lw, const DirectDecodeDims& d,
                                         DirectDecodeVmoeLayerWeights& out, std::string* err = nullptr) {
    return build_vmoe_layer_weights(lw, d, DdVmoeLayout::ep4(d), out, err);
}

// Planner set `g` of a weight window: the experts `l % groups == g`, `group_experts` of them, one stride on.
inline ::ge::BlockTpcTensor dd_vmoe_group_window(const ::ge::BlockTpcTensor& all, uint32_t g, uint32_t groups,
                                                 uint32_t group_experts) noexcept {
    if (groups <= 1u) return all;
    ::ge::BlockTpcTensor t = all;
    const uint64_t va      = dd_tensor_va(all) + uint64_t(g) * all.dim_3_stride;
    t.base_addr_low        = static_cast<uint32_t>(va & 0xFFFFFFFFULL);
    t.base_addr_high       = static_cast<uint32_t>(va >> 32u);
    t.dim_3_size           = group_experts;
    t.dim_3_stride         = all.dim_3_stride * groups;
    return t;
}

struct DdVmoeGroupTensors {
    ::ge::BlockTpcTensor active_e, active_cnt, active_tok, active_w, meta, mid;
    ::ge::BlockTpcTensor hot_map, hot_w, hot_cs; // Unread without the hot-bank flag; bound as the StepExecutor does
};

inline DdVmoeGroupTensors dd_vmoe_group_tensors(uint64_t slab_va, const DdVmoeScratchLayout& sl,
                                                uint32_t group_experts, uint32_t inter) noexcept {
    DdVmoeGroupTensors t{};
    t.active_e   = dd_make_tpc_tensor_1d(slab_va + sl.active_e_off, ::ge::kTpcDtInt32, group_experts);
    t.active_cnt = dd_make_tpc_tensor_1d(slab_va + sl.active_cnt_off, ::ge::kTpcDtInt32, group_experts);
    t.active_tok = dd_make_tpc_tensor_2d(slab_va + sl.active_tok_off, ::ge::kTpcDtInt32, sl.max_slots, group_experts);
    t.active_w   = dd_make_tpc_tensor_2d(slab_va + sl.active_w_off, ::ge::kTpcDtFp32, sl.max_slots, group_experts);
    t.meta       = dd_make_tpc_tensor_1d(slab_va + sl.meta_out_off, ::ge::kTpcDtInt32, kDdVmoeMetaInts);
    t.mid        = dd_make_tpc_tensor_3d_strided(slab_va + sl.mid_off, ::ge::kTpcDtBf16, inter, sl.max_slots,
                                                 sl.mid_row_elems, sl.max_ae, sl.mid_row_elems * sl.max_slots);
    t.hot_map    = dd_make_tpc_tensor_1d(slab_va, ::ge::kTpcDtInt32, 1u);
    t.hot_w      = dd_make_tpc_tensor_4d(slab_va, ::ge::kTpcDtFp8_143, 1u, 1u, 1u, 1u);
    t.hot_cs     = dd_make_tpc_tensor_3d(slab_va, ::ge::kTpcDtFp32, 1u, 1u, 1u);
    return t;
}

// `banz_dsv4_moe_active_plan_i32` (7T, 5 SRF) on TPC 0 (or disjoint core 19+g when enabled).
inline ::ge::ChainOpSpec make_vmoe_plan_op(const DirectDecodeVmoeBinding& b, const DirectDecodeDims& d,
                                           const DirectDecodeWorkspaceVas& ws, const DdVmoeGroupTensors& gt,
                                           uint32_t rows, uint32_t group_experts, uint32_t plan_rank,
                                           uint32_t plan_world, int32_t explicit_start_tpc = -1) {
    std::vector<::ge::BlockTpcTensor> t = {
        dd_make_tpc_tensor_2d(ws.topk_idx_va, ::ge::kTpcDtInt32, d.topk, rows),
        dd_make_tpc_tensor_2d(ws.topk_w_va, ::ge::kTpcDtFp32, d.topk, rows),
        gt.active_e, gt.active_cnt, gt.active_tok, gt.active_w, gt.meta,
    };
    return make_tpc_op(b.active_plan, std::move(t), {rows, d.topk, group_experts, plan_rank, plan_world},
                       1u, 1u, tpc_sob_bit(kFfnT2_Topk), kDdVmoeT6_Plan,
                       /*pin_tpc0=*/(explicit_start_tpc < 0), explicit_start_tpc);
}

// `banz_dsv4_mxfp4_vmoe_f8` Mode 0 (12T, 4 SRF): up projections + SwiGLU * route weight + per-32 act_quant
// into `mid`. The flat (expert, 128-column) partition runs on all widths >= 128 (including TP4's 576 = 18 tiles).
inline ::ge::ChainOpSpec make_vmoe_up_op(const DirectDecodeVmoeBinding& b, const DirectDecodeDims& d,
                                         const DdVmoeGroupTensors& gt, const DdVmoeScratchLayout& sl,
                                         const ::ge::BlockTpcTensor& up_w, const ::ge::BlockTpcTensor& up_sc,
                                         uint64_t x_q32_va, uint32_t rows, uint32_t group_experts, uint32_t inter,
                                         uint32_t n_tpc, bool use_hot = false,
                                         const ::ge::BlockTpcTensor* hot_map = nullptr,
                                         const ::ge::BlockTpcTensor* hot_w = nullptr,
                                         const ::ge::BlockTpcTensor* hot_cs = nullptr) {
    const uint32_t g0       = inter / 32u;
    const bool     use_flat = n_tpc > 0u && n_tpc <= 255u && g0 >= 4u &&
                              group_experts <= kDdVmoeMaxPlanExperts;
    const bool     hot_on   = use_hot && hot_map != nullptr && hot_w != nullptr && hot_cs != nullptr;
    uint32_t grid0 = g0, grid1 = sl.max_ae, box0 = 1u, box1 = 1u;
    if (use_flat) {
        grid0 = n_tpc;
        grid1 = 1u;
    } else if ((g0 % 4u) != 0u) {
        box0 = 4u; // Whole 256 B lines of a padded `mid` row a box: no two TPCs share a line
    } else if (g0 >= n_tpc) {
        box0 = (dd_ceil_div(g0, n_tpc) + 3u) & ~3u;
        box1 = sl.max_ae;
    } else {
        box0 = 4u;
        box1 = sl.max_ae;
    }
    std::vector<::ge::BlockTpcTensor> t = {
        dd_make_tpc_tensor_2d(x_q32_va, ::ge::kTpcDtBf16, d.hidden_size, rows),
        up_w, up_sc, gt.active_e, gt.active_cnt, gt.active_tok, gt.active_w, gt.meta, gt.mid,
        hot_on ? *hot_map : gt.hot_map, hot_on ? *hot_w : gt.hot_w, hot_on ? *hot_cs : gt.hot_cs,
    };
    const uint32_t flags = kDdVmoeFlagQ32Act | kDdVmoeFlagMulWInMid | kDdVmoeFlagFp8Mac |
                           (hot_on ? kDdVmoeFlagHotFp8 : 0u) |
                           (use_flat ? (kDdVmoeFlagBalancedN | (n_tpc << kDdVmoeWorkerShift)) : 0u);
    return make_tpc_op_3d(b.vmoe_f8, std::move(t), {0u /*mode 0*/, rows, flags, dd_f32_bits(d.swiglu_limit)},
                          grid0, grid1, 1u, box0, box1, 1u,
                          tpc_sob_bit(kDdVmoeT6_Plan) | tpc_sob_bit(kFfnT0_Norm), kDdVmoeT7_Up);
}

// `banz_dsv4_mxfp4_vmoe_f8` Mode 1 (12T, 4 SRF): down projections of `mid` into the FP32 partial `y`.
// `accumulate` adds to what an earlier planner set wrote; without it the launch starts `y` from zero.
inline ::ge::ChainOpSpec make_vmoe_down_op(const DirectDecodeVmoeBinding& b, const DirectDecodeDims& d,
                                           const DdVmoeGroupTensors& gt, const ::ge::BlockTpcTensor& dn_w,
                                           const ::ge::BlockTpcTensor& dn_sc, uint64_t y_va, uint32_t rows,
                                           uint32_t n_tpc, bool accumulate, bool use_hot = false,
                                           const ::ge::BlockTpcTensor* hot_map = nullptr,
                                           const ::ge::BlockTpcTensor* hot_w = nullptr,
                                           const ::ge::BlockTpcTensor* hot_cs = nullptr) {
    const uint32_t g0           = d.hidden_size / 64u;
    const bool     use_balanced = n_tpc > 0u && n_tpc <= 255u && g0 > n_tpc && (g0 % n_tpc) != 0u;
    const bool     hot_on       = use_hot && hot_map != nullptr && hot_w != nullptr && hot_cs != nullptr;
    const uint32_t grid0        = use_balanced ? n_tpc : g0;
    const uint32_t box0         = use_balanced ? 1u : std::max(1u, dd_ceil_div(g0, std::max(1u, n_tpc)));
    std::vector<::ge::BlockTpcTensor> t = {
        gt.mid, dn_w, dn_sc, gt.active_e, gt.active_cnt, gt.active_tok, gt.active_w, gt.meta,
        dd_make_tpc_tensor_2d(y_va, ::ge::kTpcDtFp32, d.hidden_size, rows),
        hot_on ? *hot_map : gt.hot_map, hot_on ? *hot_w : gt.hot_w, hot_on ? *hot_cs : gt.hot_cs,
    };
    const uint32_t flags = kDdVmoeFlagMulWInMid | kDdVmoeFlagFp8Mac |
                           (hot_on ? kDdVmoeFlagHotFp8 : 0u) |
                           (use_balanced ? (kDdVmoeFlagBalancedN | (n_tpc << kDdVmoeWorkerShift)) : 0u) |
                           ((use_balanced && rows >= 2u) ? kDdVmoeFlagM1SplitRem : 0u) |
                           (accumulate ? kDdVmoeFlagAccumY : 0u);
    const uint32_t wait  = tpc_sob_bit(kDdVmoeT7_Up) | (accumulate ? tpc_sob_bit(kDdVmoeT8_Down) : 0u);
    return make_tpc_op_3d(b.vmoe_f8, std::move(t), {1u /*mode 1*/, rows, flags, dd_f32_bits(d.swiglu_limit)},
                          grid0, 1u, 1u, box0, 1u, 1u, wait, kDdVmoeT8_Down);
}

// Builds ONE unbroken FFN chain with the routed MoE inline: `[ffn stage without the route] -> active_plan ->
// vmoe Mode 0 -> vmoe Mode 1 -> Mode 2 epilogue` (one planner/Mode 0/Mode 1 triple per planner set).
// Empty when the stage cannot hand the Vector-MoE its BF16 act_quant rows (`ffn_stage_supports_q32`, or a
// bucket layout built without the `ffn_x_q32` region).
inline std::vector<::ge::ChainOpSpec> build_ffn_vmoe_chain_ops(uint32_t rows,
                                                               uint32_t rank,
                                                               const DirectDecodeDims& d,
                                                               const DirectDecodeConfig& cfg,
                                                               const DirectDecodeAttnSramLayout& S,
                                                               const DirectDecodeRmwSramLayout& rmw_sram,
                                                               const DirectDecodeKernelBank& kb,
                                                               const DirectDecodeMmeBank& mb,
                                                               const DirectDecodeLayerWeights& lw,
                                                               const DirectDecodeWorkspaceVas& ws,
                                                               const DirectDecodeVmoeBinding& b,
                                                               const DirectDecodeVmoeLayerWeights& vw,
                                                               uint64_t comm_rx_va,
                                                               uint64_t comm_tx_va,
                                                               bool with_shared_expert,
                                                               bool add_shared_in_epilogue,
                                                               uint32_t n_tpc) {
    if (S.ffn_x_q32 == 0ULL || !ffn_stage_supports_q32(kb, ws, d, rows, with_shared_expert)) return {};
    FfnStageOptions o{};
    o.with_shared_expert = with_shared_expert;
    o.emit_route         = false;
    o.x_q32_va           = S.ffn_x_q32;
    std::vector<::ge::ChainOpSpec> ops = build_ffn_stage_ops(rows, rank, d, cfg, S, kb, mb, lw, ws, comm_rx_va, o);

    const DdVmoeLayout&       lay    = b.layout;
    const uint32_t            groups = lay.groups();
    const uint32_t            n_grp  = lay.group_experts();
    const DdVmoeScratchLayout sl     = DdVmoeScratchLayout::compute(rows, d.topk, n_grp, lay.inter);
    std::vector<DdVmoeGroupTensors> gts(groups);
    for (uint32_t g = 0u; g < groups; ++g) {
        gts[g] = dd_vmoe_group_tensors(b.scratch_va + uint64_t(g) * sl.total_bytes, sl, n_grp, lay.inter);
        const uint32_t plan_rank  = (lay.kind == DdVmoeLayoutKind::kTp4) ? g : rank;
        const uint32_t plan_world = (lay.kind == DdVmoeLayoutKind::kTp4) ? groups : d.world_size;
        int32_t plan_start = -1;
        if (cfg.disjoint_tpc_cores) {
            if (rows <= 6u) {
                plan_start = static_cast<int32_t>(19u + (g & 3u));
            } else if (rows <= 8u) {
                plan_start = static_cast<int32_t>(1u + (g & 3u));
            } else if (groups > 1u) {
                plan_start = static_cast<int32_t>(18u + (g & 3u));
            }
        }
        ops.push_back(make_vmoe_plan_op(b, d, ws, gts[g], rows, n_grp, plan_rank, plan_world, plan_start));
    }
    const bool use_hot = vw.hot_fp8_on && groups == 1u;
    for (uint32_t g = 0u; g < groups; ++g) {
        ops.push_back(make_vmoe_up_op(b, d, gts[g], sl, dd_vmoe_group_window(vw.up_w, g, groups, n_grp),
                                      dd_vmoe_group_window(vw.up_sc, g, groups, n_grp), S.ffn_x_q32, rows, n_grp,
                                      lay.inter, n_tpc, use_hot, &vw.hot_map, &vw.up_hot_w, &vw.up_hot_cs));
    }
    for (uint32_t g = 0u; g < groups; ++g) {
        ops.push_back(make_vmoe_down_op(b, d, gts[g], dd_vmoe_group_window(vw.dn_w, g, groups, n_grp),
                                        dd_vmoe_group_window(vw.dn_sc, g, groups, n_grp), ws.comm_acc_f32_va,
                                        rows, n_tpc, /*accumulate=*/g > 0u, use_hot, &vw.hot_map, &vw.dn_hot_w,
                                        &vw.dn_hot_cs));
    }
    // The epilogue reads the shared expert's HBM rows on the rank that adds them: wait for `shared_down` too.
    const uint32_t wait_shared = (with_shared_expert && add_shared_in_epilogue) ? mme_sob_bit(kFfnM3_SharedDn) : 0u;
    ops.push_back(make_shared_epilogue_op(rows, d, rmw_sram, kb, ws, add_shared_in_epilogue, lw.shared_down_s_va,
                                          comm_tx_va, tpc_sob_bit(kDdVmoeT8_Down) | wait_shared));
    return ops;
}

// Base VAs of a route set's first expert in the layer's packed weights and channel tables (the layer's own for
// set 0, the only set of an EP4 pack). The RMW-MoE chains index a set's experts from these bases with one stride,
// so set g of a TP4-sharded pack reads the experts `[g * 96, (g + 1) * 96)` of the contiguous grid.
struct DdRouteSetBases {
    uint64_t pk13 = 0ULL, st13 = 0ULL, pk2 = 0ULL, st2 = 0ULL, cc13 = 0ULL, cs13 = 0ULL, cc2 = 0ULL, cs2 = 0ULL;
};

inline DdRouteSetBases dd_route_set_bases(const DirectDecodeLayerWeights& lw, const DirectDecodeDims& d,
                                          uint32_t set) noexcept {
    const uint64_t first = uint64_t(set) * d.local_experts;
    const uint64_t H = d.hidden_size, I = d.rank_moe_inter();
    DdRouteSetBases b{};
    b.pk13 = lw.fp4_pk13_va + first * (lw.fp4_w13_stride ? lw.fp4_w13_stride : (H / 2ULL) * (2ULL * I));
    b.st13 = lw.fp4_st13_va + first * (lw.fp4_s13_stride ? lw.fp4_s13_stride : (H / 32ULL) * (2ULL * I));
    b.pk2  = lw.fp4_pk2_va + first * (lw.fp4_w2_stride ? lw.fp4_w2_stride : (I / 2ULL) * H);
    b.st2  = lw.fp4_st2_va + first * (lw.fp4_s2_stride ? lw.fp4_s2_stride : (I / 32ULL) * H);
    b.cc13 = lw.fp4_cc13_va + first * 2ULL * I;                 // U8  [2 * I, E]
    b.cs13 = lw.fp4_cs13_va + first * 2ULL * I * sizeof(float); // F32 [2 * I, E]
    b.cc2  = lw.fp4_cc2_va + first * H;                         // U8  [H, E]
    b.cs2  = lw.fp4_cs2_va + first * H * sizeof(float);         // F32 [H, E]
    return b;
}

// Index-space boxes of one TPC op (`ceil(grid / box)` per dimension, as the chain compiler counts them).
inline uint64_t tpc_op_box_count(const ::ge::TpcLaunchParams& tp) noexcept {
    uint64_t boxes = 1ULL;
    for (size_t dim = 0u; dim < 5u; ++dim) {
        const uint64_t grid = tp.grid_size[dim];
        const uint64_t box  = std::max<uint64_t>(1ULL, tp.box_size[dim]);
        if (grid > 1ULL) boxes *= (grid - 1ULL) / box + 1ULL;
    }
    return boxes;
}

// Kernel VA every TPC engine runs first and last in `ops`: non-zero only when all TPC ops share one kernel
// and each spans at least `num_tpc` boxes with the compiler's default placement (`assign_chain_tpc_engines`
// then occupies `min(boxes, num_tpc)` = every engine). Ops that pin a start engine, join a sibling group
// or balance rows across engines are refused: their engine coverage is not proven here. A chain like that
// may enter warm right behind another chain with the same value, and nowhere else: any other handoff
// leaves some engine holding a different kernel in its I-cache.
inline uint64_t chain_uniform_tpc_isa(const std::vector<::ge::ChainOpSpec>& ops, uint32_t num_tpc) noexcept {
    uint64_t isa = 0ULL;
    for (const ::ge::ChainOpSpec& op : ops) {
        if (op.engine_group != ::ge::kScalGroupTpc) continue;
        const uint64_t kva     = op.tpc.kernel_text_hbm_va;
        const bool     placed  = (op.flags & (::ge::kChainOpExplicitTpcStart | ::ge::kChainOpSameGroupAsPrev)) != 0u;
        if (placed || op.row_balance.active()) return 0ULL;
        if (kva == 0ULL || (isa != 0ULL && kva != isa)) return 0ULL;
        if (tpc_op_box_count(op.tpc) < static_cast<uint64_t>(std::max(1u, num_tpc))) return 0ULL;
        isa = kva;
    }
    return isa;
}

} // namespace detail_dag

// The inline Vector-MoE's binding types are part of the engine's interface.
using detail_dag::DdVmoeLayout;
using detail_dag::DdVmoeLayoutKind;
using detail_dag::DirectDecodeVmoeBinding;
using detail_dag::DirectDecodeVmoeLayerWeights;

// Boot-time TP4 Shared-Expert FP8 weight slice layout (`BANZ_DSV41_DD_SHARED_TP4=1`).
// Slices `dsv4_shared_up` `[H, 2*I]` -> `[H, 2*I_loc]`, `shared_up_s` `[2*I]` -> `[2*I_loc]`,
// and `dsv4_shared_down` `[I, H]` -> `[I_loc, H]` (~8.44 MiB/layer = 337.7 MiB/rank for 40L)
// without modifying `DenseFp8Cache` (preserving StepExecutor/CP4 prefill fallback intact).
struct SharedTp4SliceLayout {
    uint64_t up_w_bytes   = 0ULL;
    uint64_t up_s_bytes   = 0ULL;
    uint64_t down_w_bytes = 0ULL;
    uint64_t layer_stride = 0ULL;
    uint64_t total_bytes  = 0ULL;

    static constexpr SharedTp4SliceLayout compute(const DirectDecodeDims& d) noexcept {
        SharedTp4SliceLayout l{};
        const uint64_t i_loc = d.shared_inter / std::max(1u, d.world_size);
        l.up_w_bytes   = dd_align_up(uint64_t(d.hidden_size) * (2ULL * i_loc), 256ULL);
        l.up_s_bytes   = dd_align_up((2ULL * i_loc) * 4ULL, 256ULL);
        l.down_w_bytes = dd_align_up(i_loc * uint64_t(d.hidden_size), 256ULL);
        l.layer_stride = l.up_w_bytes + l.up_s_bytes + l.down_w_bytes;
        l.total_bytes  = l.layer_stride * uint64_t(d.num_layers);
        return l;
    }

    constexpr uint64_t up_w_va(uint64_t base, uint32_t li) const noexcept {
        return base + uint64_t(li) * layer_stride;
    }
    constexpr uint64_t up_s_va(uint64_t base, uint32_t li) const noexcept {
        return up_w_va(base, li) + up_w_bytes;
    }
    constexpr uint64_t down_w_va(uint64_t base, uint32_t li) const noexcept {
        return up_s_va(base, li) + up_s_bytes;
    }
};

namespace detail_dag {

// Builds a single `banz_dsv4_slice_shared_tp4` TPC launch (`mode = 0` for `shared_up` + scales,
// `mode = 1` for `shared_down`). `small_vlm = true` (0 B VLM).
inline ::ge::TpcLaunchParams make_slice_shared_tp4_launch(const DirectDecodeKernelEntry& kern,
                                                          uint32_t mode,
                                                          uint32_t rank,
                                                          const DirectDecodeDims& d,
                                                          uint64_t src_w_va,
                                                          uint64_t dst_w_va,
                                                          uint64_t src_s_va,
                                                          uint64_t dst_s_va,
                                                          uint32_t n_tpc = kDirectDecodeDefaultTpcCores) {
    ::ge::TpcLaunchParams p{};
    p.kernel_text_hbm_va = kern.hbm_va;
    p.code_hash          = kern.code_hash;
    p.small_vlm          = kern.small_vlm;
    const uint32_t i_loc = d.shared_inter / std::max(1u, d.world_size);
    if (mode == 0u) {
        p.tensors = {
            dd_make_tpc_tensor_2d(src_w_va, ::ge::kTpcDtUint8, d.hidden_size, 2u * d.shared_inter),
            dd_make_tpc_tensor_2d(dst_w_va, ::ge::kTpcDtUint8, d.hidden_size, 2u * i_loc),
            dd_make_tpc_tensor_1d(src_s_va, ::ge::kTpcDtFp32, 2u * d.shared_inter),
            dd_make_tpc_tensor_1d(dst_s_va, ::ge::kTpcDtFp32, 2u * i_loc),
        };
    } else {
        p.tensors = {
            dd_make_tpc_tensor_2d(src_w_va, ::ge::kTpcDtUint8, d.shared_inter, d.hidden_size),
            dd_make_tpc_tensor_2d(dst_w_va, ::ge::kTpcDtUint8, i_loc, d.hidden_size),
            dd_make_tpc_tensor_1d(src_s_va != 0ULL ? src_s_va : dst_w_va, ::ge::kTpcDtFp32, 1u),
            dd_make_tpc_tensor_1d(dst_s_va != 0ULL ? dst_s_va : dst_w_va, ::ge::kTpcDtFp32, 1u),
        };
    }
    p.srfs = {mode, rank, d.world_size, d.shared_inter};
    const uint32_t g0 = std::max(1u, std::min(n_tpc, 24u));
    p.grid_size[0] = g0;
    p.box_size[0]  = 1u;
    return p;
}

} // namespace detail_dag

} // namespace banz::dsv41
#include "banz_dsv41_tp4_pingpong.hpp"
#include "banz_dsv41_ep4_pingpong.hpp"
#include "banz_dsv41_vmoe_a2.hpp"
#include "banz_dsv41_single_chain_ar.hpp"
namespace banz::dsv41 {

// ============================================================================
// 8. Host-ECB Memory Pool (SCAL `host_shared` on Linux, aligned CPU pool offline)
// ============================================================================

struct HostEcbSlice {
    uint8_t* host_ptr  = nullptr;
    uint64_t dev_va    = 0ULL;
    uint32_t core_addr = 0u;
    uint32_t bytes     = 0u;
    bool     valid() const noexcept { return host_ptr != nullptr && dev_va != 0ULL && bytes > 0u; }
};

class HostEcbArena {
public:
    HostEcbArena() = default;
    ~HostEcbArena() { reset(); }

    HostEcbArena(const HostEcbArena&)            = delete;
    HostEcbArena& operator=(const HostEcbArena&) = delete;

    // Allocates an offline CPU-backed multi-slab arena (for unit tests and dry-run plan verification).
    bool init_cpu(size_t initial_bytes, uint64_t synth_dev_va = 0x0000100080000000ULL,
                  uint32_t synth_core_addr = 0x50000000u, size_t max_bytes = 512u * 1024u * 1024u) {
        reset();
        use_scal_        = false;
        slab_bytes_      = std::max<size_t>(4u * 1024u * 1024u,
                                            static_cast<size_t>(dd_align_up(initial_bytes, ::ge::kEcbChunkBytes)));
        max_bytes_       = std::max<size_t>(slab_bytes_, max_bytes);
        next_synth_dev_  = synth_dev_va;
        next_synth_core_ = synth_core_addr;
        return add_slab(slab_bytes_, nullptr);
    }

    // Allocates real PCIe-mapped `host_shared` SCAL slabs on demand from an open `DirectScalCard` handle.
    bool init_scal(void* scal_handle, size_t initial_bytes, std::string* err = nullptr,
                   size_t max_bytes = 512u * 1024u * 1024u) {
        reset();
#if defined(__linux__)
        if (scal_handle == nullptr) {
            if (err != nullptr) *err = "HostEcbArena::init_scal called with null scal_handle";
            return false;
        }
        using GetPoolFn  = int (*)(void*, const char*, void**);
        using AllocBufFn = int (*)(void*, uint64_t, void**);
        using FreeBufFn  = int (*)(void*);
        struct ScalBufInfo {
            void*    pool;
            uint32_t core_address;
            void*    host_address;
            uint64_t device_address;
        };
        using BufInfoFn = int (*)(void*, ScalBufInfo*);

        void* dl = ::dlopen("libscal.so", RTLD_LAZY | RTLD_NOLOAD);
        if (dl == nullptr) dl = ::dlopen("libscal.so", RTLD_LAZY);
        if (dl == nullptr) {
            if (err != nullptr) *err = "HostEcbArena: libscal.so not loaded";
            return false;
        }
        auto fn_pool  = reinterpret_cast<GetPoolFn>(::dlsym(dl, "scal_get_pool_handle_by_name"));
        auto fn_alloc = reinterpret_cast<AllocBufFn>(::dlsym(dl, "scal_allocate_buffer"));
        auto fn_free  = reinterpret_cast<FreeBufFn>(::dlsym(dl, "scal_free_buffer"));
        auto fn_info  = reinterpret_cast<BufInfoFn>(::dlsym(dl, "scal_buffer_get_info"));
        if (!fn_pool || !fn_alloc || !fn_free || !fn_info) {
            if (err != nullptr) *err = "HostEcbArena: missing SCAL pool/buffer symbols";
            return false;
        }
        void* pool = nullptr;
        if (fn_pool(scal_handle, "host_shared", &pool) != 0 || pool == nullptr) {
            if (err != nullptr) *err = "HostEcbArena: host_shared pool lookup failed";
            return false;
        }
        use_scal_      = true;
        scal_pool_     = pool;
        scal_alloc_fn_ = reinterpret_cast<void*>(fn_alloc);
        scal_free_fn_  = reinterpret_cast<void*>(fn_free);
        scal_info_fn_  = reinterpret_cast<void*>(fn_info);
        slab_bytes_    = std::max<size_t>(4u * 1024u * 1024u,
                                          static_cast<size_t>(dd_align_up(initial_bytes, 4096ULL)));
        max_bytes_     = std::max<size_t>(slab_bytes_, max_bytes);
        return add_slab(slab_bytes_, err);
#else
        (void)scal_handle;
        (void)initial_bytes;
        (void)max_bytes;
        if (err != nullptr) *err = "HostEcbArena::init_scal is Linux-only";
        return false;
#endif
    }

    HostEcbSlice alloc(size_t bytes) noexcept {
        if (bytes == 0u || slabs_.empty()) return {};
        const size_t aligned = static_cast<size_t>(dd_align_up(bytes, ::ge::kEcbChunkBytes));
        Slab* target = nullptr;
        for (auto& sl : slabs_) {
            if (sl.cursor + aligned <= sl.cap) {
                target = &sl;
                break;
            }
        }
        if (target == nullptr) {
            const size_t next_sz = std::max<size_t>(slab_bytes_, static_cast<size_t>(dd_align_up(aligned, 4096ULL)));
            if (!add_slab(next_sz, nullptr)) return {};
            target = &slabs_.back();
        }
        if (target->cursor + aligned > target->cap) return {};
        HostEcbSlice s{};
        s.host_ptr  = target->host_base + target->cursor;
        s.dev_va    = target->dev_base + target->cursor;
        s.core_addr = target->core_base + static_cast<uint32_t>(target->cursor);
        s.bytes     = static_cast<uint32_t>(aligned);
        target->cursor += aligned;
        total_used_ += aligned;
        return s;
    }

    void rewind_slabs() noexcept {
        for (auto& sl : slabs_) sl.cursor = 0u;
        total_used_ = 0u;
    }

    void reset() noexcept {
#if defined(__linux__)
        if (scal_free_fn_ != nullptr) {
            using FreeBufFn = int (*)(void*);
            auto fn_free = reinterpret_cast<FreeBufFn>(scal_free_fn_);
            for (auto& sl : slabs_) {
                if (sl.scal_buf != nullptr) fn_free(sl.scal_buf);
            }
        }
#endif
        slabs_.clear();
        use_scal_        = false;
        scal_pool_       = nullptr;
        scal_alloc_fn_   = nullptr;
        scal_free_fn_    = nullptr;
        scal_info_fn_    = nullptr;
        slab_bytes_      = 0u;
        max_bytes_       = 0u;
        total_used_      = 0u;
        total_cap_       = 0u;
        next_synth_dev_  = 0ULL;
        next_synth_core_ = 0u;
    }

    size_t used_bytes() const noexcept { return total_used_; }
    size_t capacity_bytes() const noexcept { return total_cap_; }
    size_t slab_count() const noexcept { return slabs_.size(); }

    bool overlaps_dev_va(uint64_t va, uint64_t bytes) const noexcept {
        if (va == 0ULL || bytes == 0ULL) return false;
        const uint64_t end = (va <= std::numeric_limits<uint64_t>::max() - bytes)
                                 ? (va + bytes)
                                 : std::numeric_limits<uint64_t>::max();
        for (const Slab& sl : slabs_) {
            if (sl.dev_base == 0ULL || sl.cap == 0u) continue;
            const uint64_t sl_end = sl.dev_base + static_cast<uint64_t>(sl.cap);
            if (va < sl_end && sl.dev_base < end) return true;
        }
        return false;
    }

private:
    struct Slab {
        void*                scal_buf  = nullptr;
        std::vector<uint8_t> cpu_buf;
        uint8_t*             host_base = nullptr;
        uint64_t             dev_base  = 0ULL;
        uint32_t             core_base = 0u;
        size_t               cap       = 0u;
        size_t               cursor    = 0u;
    };

    bool add_slab(size_t bytes, std::string* err) noexcept {
        const size_t sz = static_cast<size_t>(dd_align_up(bytes, 4096ULL));
        if (sz == 0u || total_cap_ + sz > max_bytes_) {
            if (err != nullptr) *err = "HostEcbArena: max capacity exceeded";
            return false;
        }
        Slab sl{};
        if (use_scal_) {
#if defined(__linux__)
            using AllocBufFn = int (*)(void*, uint64_t, void**);
            struct ScalBufInfo {
                void*    pool;
                uint32_t core_address;
                void*    host_address;
                uint64_t device_address;
            };
            using BufInfoFn = int (*)(void*, ScalBufInfo*);
            using FreeBufFn = int (*)(void*);
            if (!scal_pool_ || !scal_alloc_fn_ || !scal_free_fn_ || !scal_info_fn_) return false;
            auto fn_alloc = reinterpret_cast<AllocBufFn>(scal_alloc_fn_);
            auto fn_info  = reinterpret_cast<BufInfoFn>(scal_info_fn_);
            auto fn_free  = reinterpret_cast<FreeBufFn>(scal_free_fn_);
            void* buf = nullptr;
            if (fn_alloc(scal_pool_, sz, &buf) != 0 || buf == nullptr) {
                if (err != nullptr) *err = "HostEcbArena: host_shared slab allocation failed";
                return false;
            }
            ScalBufInfo info{};
            if (fn_info(buf, &info) != 0 || info.host_address == nullptr || info.device_address == 0ULL) {
                fn_free(buf);
                if (err != nullptr) *err = "HostEcbArena: scal_buffer_get_info failed";
                return false;
            }
            sl.scal_buf  = buf;
            sl.host_base = static_cast<uint8_t*>(info.host_address);
            sl.dev_base  = info.device_address;
            sl.core_base = info.core_address;
            sl.cap       = sz;
#else
            return false;
#endif
        } else {
            try {
                sl.cpu_buf.assign(sz, 0u);
            } catch (...) {
                return false;
            }
            sl.host_base = sl.cpu_buf.data();
            sl.dev_base  = next_synth_dev_;
            sl.core_base = next_synth_core_;
            sl.cap       = sz;
            next_synth_dev_ += sz;
            next_synth_core_ += static_cast<uint32_t>(sz);
        }
        total_cap_ += sz;
        slabs_.push_back(std::move(sl));
        return true;
    }

    std::vector<Slab> slabs_;
    bool              use_scal_        = false;
    void*             scal_pool_       = nullptr;
    void*             scal_alloc_fn_   = nullptr;
    void*             scal_free_fn_    = nullptr;
    void*             scal_info_fn_    = nullptr;
    size_t            slab_bytes_      = 0u;
    size_t            max_bytes_       = 0u;
    size_t            total_used_      = 0u;
    size_t            total_cap_       = 0u;
    uint64_t          next_synth_dev_  = 0ULL;
    uint32_t          next_synth_core_ = 0u;
};

// ============================================================================
// 9. Unbroken-Chain Direct-SCAL Decode Engine (`DirectDecodeEngine`)
// ============================================================================

struct DirectDecodeBucketState {
    uint32_t                               rows = 0u;
    DirectDecodeAttnSramLayout             attn_sram{};
    DirectDecodeRmwSramLayout              rmw_sram{};
    std::vector<PatchedHostEcbChain>       attn_chains;        // [num_layers] unbroken attention chains (or pre-idx split)
    std::vector<PatchedHostEcbChain>       attn_post_chains;   // [num_layers] post-idx attention chains (split layers only)
    std::vector<PatchedHostEcbChain>       ffn_prep_chains;    // [num_layers] unbroken ffn_prep chains
    // Pre-compiled exact-K 3-OP 45 MiB SRAM RMW-MoE chains (1-indexed: [k] runs exactly k experts!).
    // `rmw_cap8_final[k]` ends with Mode 2 direct BF16 store; `rmw_cap8_mid[k]` leaves FP32 in comm_acc.
    std::vector<PatchedHostEcbChain>       rmw_cap8_final;     // [1 .. kDirectDecodeMaxExactKSmall]
    std::vector<PatchedHostEcbChain>       rmw_cap8_mid;       // [1 .. kDirectDecodeMaxExactKSmall]
    std::vector<PatchedHostEcbChain>       rmw_cap32_final;    // [1 .. kDirectDecodeMaxExactKLarge] (rows >= 24)
    std::vector<PatchedHostEcbChain>       rmw_cap32_mid;      // [1 .. kDirectDecodeMaxExactKLarge] (rows >= 24)
    // Warm-entry Host-ECB copies of the full-size mid chain (`rmw_cap8_mid[22]` / `rmw_cap32_mid[8]`): the
    // n-th full non-final chunk of a layer runs from copy n - 1, so a pending launch is never re-patched.
    std::vector<PatchedHostEcbChain>       rmw_cap8_ring;
    std::vector<PatchedHostEcbChain>       rmw_cap32_ring;
    PatchedHostEcbChain                    zero_expert_send;   // 1-op fallback when n_used == 0
    std::array<PatchedHostEcbChain, 3>     post_ffn_scatter_direct_rx; // L0/L13/L39 1-op Direct-RX post-FFN scatter
    uint64_t                               direct_rx_peer_stride_bytes = 0ULL; // >0 => Direct-RX compiled into bucket
    std::vector<PatchedHostEcbChain>              vmoe_chains;          // [num_layers] FFN stage + inline Vector-MoE (rows <= 16)
    std::vector<PatchedHostEcbChain>              vmoe_a2_chains;       // [num_layers] FFN stage + VMoE A2 split two-ELF (rows <= 16)
    std::vector<PatchedHostEcbChain>              tp4_pp_chains;        // [num_layers] FFN stage + TP4 SRAM Ping-Pong MoE (rows <= 6)
    std::vector<PatchedHostEcbChain>              ep4_pp_chains;        // [num_layers] FFN stage + EP4 SRAM Ping-Pong MoE (rows <= 6)
    std::vector<PatchedHostEcbChain>              ep4_pp_fallback_chains; // [num_layers] wider k_sram fallback EP4 Ping-Pong
    DdMmeAttnPlan                                 mme_attn_plan{};      // Active batched MME paged-attn plan
    std::vector<std::vector<DdMmeAttnPatchSite>>  mme_attn_patch_sites; // [num_layers] recorded Host-ECB patch sites
    uint64_t                                      mme_attn_layer_mask    = 0ULL; // bit `li` set => layer `li` uses batched MME attn
    uint32_t                                      mme_attn_keys_per_row  = 0u;   // Planned K (256 or 640) for this bucket
    uint32_t                                      mme_attn_keylist_mode  = 0u;   // 0=dense (K<=256), 1=sparse (K>256)
    bool                                          mme_attn_active        = false;
    bool                                          mme_attn_ondev_keylist = false; // true => on-device kv_keylist (0 host drains)
    bool                                          vmoe_ready          = false; // true => `run_ffn` launches `vmoe_chains`
    bool                                          vmoe_a2_ready       = false; // true => `run_ffn` launches `vmoe_a2_chains`
    bool                                          tp4_pp_ready        = false; // true => `run_ffn` launches `tp4_pp_chains`
    bool                                          ep4_pp_ready        = false; // true => `run_ffn` launches `ep4_pp_chains`
    bool                                          ep4_pp_fallback_ready = false; // true => overflow-safe wider k_sram tier staged
    bool                                          ep4_pp_using_fallback = false; // true => promoted to wider k_sram tier after spike
    bool                                          two_tier_route      = false; // true => cap=8 tier A + cap=32 tier B route
    bool                                          use_per_expert_fp4  = false; // true => real .bnzw per-expert VA Host-ECB patching
    std::vector<DirectDecodePagedAttnLayer>       paged_attn_layers;
    DirectDecodeEp4PingPongBinding                ep4_pp_binding{};
    bool                                          has_ep4_pp_binding  = false;
    SingleChainBucketPlan                         single_chain_plan{};
    bool                                          single_chain_ready  = false;
    bool                                          paged_attn_attached = false;
    bool                                          ready               = false;
};

// Compiler + launcher adapter allowing zero-overhead live `ge::DirectScalCard` binding AND
// 100% deterministic standalone CPU testing without linking `libhl-thunk.so` / `libscal.so`.
struct DirectDecodeBackend {
    using CompileFn = std::function<bool(const std::vector<::ge::ChainOpSpec>& ops,
                                         const ::ge::ChainBuildOptions& opts,
                                         ::ge::CompiledChainImages& out,
                                         std::string* err)>;
    using LaunchSyncFn    = std::function<bool(const ::ge::PreparedChain& ch, double timeout_ms, std::string* err)>;
    using LaunchAsyncFn   = std::function<bool(const ::ge::PreparedChain& ch, std::string* err)>;
    using WaitChainFn     = std::function<bool(double timeout_ms, std::string* err)>;
    // What the HBM-only route read must bring to the host after `ffn_prep` drained.
    struct RouteReadRequest {
        bool     two_tier       = false; // `dev_route_meta` holds {n_cap8, n_cap32, abi} instead of {n_used, total_rows}
        bool     need_host_eids = false; // Host-ECB per-expert FP4 patching reads `local_eid` of every tile
        uint32_t sets           = 1u;    // Route sets that published (4 on a TP4-sharded pack), 16 B apart
    };
    // The tile counts of one route set.
    struct RouteSetCounts {
        uint32_t n_cap8  = 0u;
        uint32_t n_cap32 = 0u;
        uint32_t abi_tag = 0u;
    };
    // What `banz_dsv4_dec_route_rmw_i32` published for one layer: route set 0 in the three words every pack
    // has, the further sets of a TP4-sharded pack in `more`.
    struct RoutePublish {
        uint32_t n_cap8  = 0u; // Tier A tiles (negative as int32: refused launch)
        uint32_t n_cap32 = 0u; // Tier B tiles (2-tier buckets only)
        uint32_t abi_tag = 0u; // `kDirectDecodeRouteAbiTwoTier` from a 2-tier capable kernel ELF
        std::array<RouteSetCounts, kDirectDecodeMaxRouteSets - 1u> more{}; // Route sets 1..3

        RouteSetCounts set(uint32_t g) const noexcept {
            if (g == 0u) return RouteSetCounts{n_cap8, n_cap32, abi_tag};
            return (g <= more.size()) ? more[g - 1u] : RouteSetCounts{};
        }
    };
    using ReadRouteMetaFn =
        std::function<bool(const RouteReadRequest& rq, RoutePublish& out, std::string* err)>;
    using StageHbmMmeFn =
        std::function<bool(const std::vector<uint8_t>& mme_img, ::ge::PreparedChain& io_chain, std::string* err)>;
    using StageHbmTpcFn =
        std::function<bool(const std::vector<uint8_t>& tpc_img, ::ge::PreparedChain& io_chain, std::string* err)>;
    using FreeHbmChainFn    = std::function<void(::ge::PreparedChain& ch)>;
    using LiveKernelEpochFn = std::function<uint64_t()>;

    void*           owner_scal        = nullptr;
    uint64_t        owner_instance_id = 0ULL;
    uint64_t        kernel_epoch      = 1ULL;
    uint32_t        num_tpc           = kDirectDecodeDefaultTpcCores;
    uint32_t        num_mme           = 2u;
    uint64_t        sram_base         = 0x1000FFFFFD000000ULL;
    uint64_t        sram_bytes        = kDirectDecodeG2TotalSramBytes;
    bool            use_scal_host_ecb = false;
    // The RoCE AllReduce callback orders its own doorbells behind every chain already submitted on this
    // card (hardware pre-signal fence or its own host wait), so the engine need not drain ahead of it.
    bool            collective_orders_after_chains = false;
    CompileFn       compile_fn;
    LaunchSyncFn    launch_sync_fn;
    LaunchAsyncFn   launch_async_fn;
    WaitChainFn     wait_chain_fn;
    ReadRouteMetaFn read_route_meta_fn;
    StageHbmMmeFn   stage_hbm_mme_fn;
    StageHbmTpcFn   stage_hbm_tpc_fn;
    FreeHbmChainFn    free_hbm_chain_fn;
    LiveKernelEpochFn live_kernel_epoch_fn;

    // Template binder for real `ge::DirectScalCard` (instantiated only when linked with `banz_f1`).
    template <typename CardT>
    static DirectDecodeBackend from_direct_scal_card(CardT& card) {
        std::string init_err;
        (void)card.init_chain_sync(&init_err);
        DirectDecodeBackend b{};
        b.owner_scal        = card.scal_handle();
        b.owner_instance_id = card.scal_instance_id();
        b.kernel_epoch      = card.kernel_epoch();
        b.live_kernel_epoch_fn = [&card]() noexcept -> uint64_t { return card.kernel_epoch(); };
        b.num_tpc           = card.chain_num_tpc();
        b.num_mme           = card.chain_num_mme();
        b.sram_base         = card.sram_base_addr();
        b.sram_bytes        = card.sram_size_bytes();
        b.use_scal_host_ecb = true;
        b.compile_fn        = [&card](const std::vector<::ge::ChainOpSpec>& ops,
                               const ::ge::ChainBuildOptions& opts,
                               ::ge::CompiledChainImages& out,
                               std::string* err) -> bool {
            if constexpr (requires { card.compile_chain_images(ops, opts, out, err); }) {
                return card.compile_chain_images(ops, opts, out, err);
            } else {
                ::ge::ChainSyncConfig sync_cfg{};
                if (!card.get_chain_sync_config(sync_cfg, err)) return false;
                return ::ge::compile_chain_images(ops, sync_cfg, opts, out, err);
            }
        };
        b.launch_sync_fn = [&card](const ::ge::PreparedChain& ch, double timeout_ms, std::string* err) -> bool {
            return card.launch_chain_sync(ch, nullptr, err, timeout_ms);
        };
        b.launch_async_fn = [&card](const ::ge::PreparedChain& ch, std::string* err) -> bool {
            return card.has_async_chain() ? card.launch_chain_async(ch, err)
                                          : card.launch_chain_sync(ch, nullptr, err, 5000.0);
        };
        b.wait_chain_fn = [&card](double timeout_ms, std::string* err) -> bool {
            return card.wait_chain(err, timeout_ms);
        };
        b.stage_hbm_mme_fn = [&card](const std::vector<uint8_t>& mme_img,
                                     ::ge::PreparedChain& io_chain,
                                     std::string* err) -> bool {
            return card.stage_hbm_mme_chain_image(mme_img, io_chain, err);
        };
        b.stage_hbm_tpc_fn = [&card](const std::vector<uint8_t>& tpc_img,
                                     ::ge::PreparedChain& io_chain,
                                     std::string* err) -> bool {
            return card.stage_hbm_tpc_chain_image(tpc_img, io_chain, err);
        };
        b.free_hbm_chain_fn = [&card](::ge::PreparedChain& ch) noexcept {
            card.free_prepared_chain(ch);
        };
        return b;
    }

    // Standalone CPU backend for unit/parity tests (uses real Gaudi 2 QMAN/ECB binary image layout).
    static DirectDecodeBackend make_cpu_mock(LaunchAsyncFn on_launch = {}, WaitChainFn on_wait = {}) {
        DirectDecodeBackend b{};
        b.use_scal_host_ecb = false;
        b.compile_fn        = [](const std::vector<::ge::ChainOpSpec>& ops,
                          const ::ge::ChainBuildOptions& opts,
                          ::ge::CompiledChainImages& out,
                          std::string* err) -> bool {
            return detail_ecb::build_synthetic_chain_ecb(
                ops, out, err, opts.mme_rw_qman_hbm_va, opts.tpc_rw_qman_hbm_va);
        };
        b.launch_async_fn = on_launch ? on_launch
                                      : LaunchAsyncFn{[](const ::ge::PreparedChain&, std::string*) { return true; }};
        b.launch_sync_fn  = [la = b.launch_async_fn](const ::ge::PreparedChain& ch, double, std::string* err) {
            return la(ch, err);
        };
        b.wait_chain_fn   = on_wait ? on_wait
                                    : WaitChainFn{[](double, std::string*) { return true; }};
        b.read_route_meta_fn = [](const RouteReadRequest&, RoutePublish& out, std::string*) -> bool {
            out = RoutePublish{};
            return true;
        };
        auto mock_hbm_lo = std::make_shared<uint32_t>(0x02000000u);
        b.stage_hbm_mme_fn = [mock_hbm_lo](const std::vector<uint8_t>& mme_img,
                                           ::ge::PreparedChain& io_chain,
                                           std::string* err) -> bool {
            if (!::ge::validate_dyn_hbm_qman_va(io_chain.mme_rw_qman_hbm_va, err)) return false;
            const uint32_t aligned = static_cast<uint32_t>(
                dd_align_up(mme_img.size(), ::ge::kDynHbmQmanOffsetAlignBytes));
            const uint64_t hi_mask = io_chain.mme_rw_qman_hbm_va & 0xFFFFFFFF00000000ULL;
            const uint32_t lo      = *mock_hbm_lo;
            *mock_hbm_lo += aligned;
            io_chain.mme_exec_dev_va   = hi_mask | static_cast<uint64_t>(lo);
            io_chain.mme_dyn_core_addr = 0x41000000u + (lo - 0x02000000u);
            io_chain.mme_image_bytes   = static_cast<uint32_t>(mme_img.size());
            return true;
        };
        b.stage_hbm_tpc_fn = [mock_hbm_lo](const std::vector<uint8_t>& tpc_img,
                                           ::ge::PreparedChain& io_chain,
                                           std::string* err) -> bool {
            if (!::ge::validate_dyn_hbm_qman_va(io_chain.tpc_rw_qman_hbm_va, err)) return false;
            const uint32_t aligned = static_cast<uint32_t>(
                dd_align_up(tpc_img.size(), ::ge::kDynHbmQmanOffsetAlignBytes));
            const uint64_t hi_mask = io_chain.tpc_rw_qman_hbm_va & 0xFFFFFFFF00000000ULL;
            const uint32_t lo      = *mock_hbm_lo;
            *mock_hbm_lo += aligned;
            io_chain.tpc_exec_dev_va   = hi_mask | static_cast<uint64_t>(lo);
            io_chain.tpc_dyn_core_addr = 0x41000000u + (lo - 0x02000000u);
            io_chain.tpc_image_bytes   = static_cast<uint32_t>(tpc_img.size());
            return true;
        };
        return b;
    }
};

class DirectDecodeEngine {
public:
    DirectDecodeEngine() = default;
    ~DirectDecodeEngine() { clear(); }

    DirectDecodeEngine(const DirectDecodeEngine&)            = delete;
    DirectDecodeEngine& operator=(const DirectDecodeEngine&) = delete;

    // Single-MME-bank convenience initializer (used by single-bucket callers & CPU unit tests).
    bool init(const DirectDecodeConfig& cfg,
              const DirectDecodeDims& dims,
              const DirectDecodeBackend& backend,
              const DirectDecodeKernelBank& kernels,
              const DirectDecodeMmeBank& mme_bank,
              const std::vector<DirectDecodeLayerWeights>& layers,
              const DirectDecodeWorkspaceVas& ws,
              const DirectPcieFastArHandle& fast_ar,
              DirectDecodeRoceArFn roce_ar_fn,
              const std::vector<uint32_t>& buckets_to_prepare,
              std::string* err = nullptr,
              uint32_t rank = 0u) {
        std::unordered_map<uint32_t, DirectDecodeMmeBank> per_bucket;
        for (uint32_t rows : buckets_to_prepare) {
            per_bucket.emplace(rows, mme_bank);
        }
        return init_multi_bucket(cfg, dims, backend, kernels, per_bucket, layers, ws, fast_ar,
                                 std::move(roce_ar_fn), buckets_to_prepare, rank, err);
    }

    // Multi-bucket initializer: pre-compiles unbroken Attention, FFN-prep, and exact-K 45 MiB
    // SRAM RMW-MoE chains for every requested bucket using each bucket's exact MME templates.
    // Fails closed cleanly on any missing weight, missing kernel, SRAM overflow, or world != 4.
    bool init_multi_bucket(const DirectDecodeConfig& cfg,
                           const DirectDecodeDims& dims,
                           const DirectDecodeBackend& backend,
                           const DirectDecodeKernelBank& kernels,
                           const std::unordered_map<uint32_t, DirectDecodeMmeBank>& mme_banks,
                           const std::vector<DirectDecodeLayerWeights>& layers,
                           const DirectDecodeWorkspaceVas& ws,
                           const DirectPcieFastArHandle& fast_ar,
                           DirectDecodeRoceArFn roce_ar_fn,
                           const std::vector<uint32_t>& buckets_to_prepare,
                           uint32_t rank = 0u,
                           std::string* err = nullptr) {
        clear();
        cfg_       = cfg;
        dims_      = dims;
        backend_   = backend;
        kernels_   = kernels;
        mme_banks_ = mme_banks;
        layers_    = layers;
        ws_        = ws;
        fast_ar_   = fast_ar;
        roce_ar_   = std::move(roce_ar_fn);
        rank_      = (fast_ar_.valid() && rank == 0u) ? fast_ar_.rank : rank;

        if (!cfg_.enabled) {
            return true; // Disabled by env: cleanly stay inactive (fail-closed fallback in try_step)
        }
        if (dims_.world_size != kDirectDecodeWorldSize) {
            if (err != nullptr) *err = "DirectDecodeEngine requires world_size == 4";
            return false;
        }
        if (rank_ >= kDirectDecodeWorldSize) {
            if (err != nullptr) *err = "DirectDecodeEngine rank out of range [0..3]";
            return false;
        }
        if (layers_.size() != dims_.num_layers || layers_.empty()) {
            if (err != nullptr) *err = "DirectDecodeEngine layer weight count mismatch";
            return false;
        }
        for (size_t li = 0u; li < layers_.size(); ++li) {
            if (!layers_[li].valid()) {
                if (err != nullptr) *err = "DirectDecodeEngine missing required weight VA on layer " + std::to_string(li);
                return false;
            }
            // The route kernel writes one cap=8 tile per local expert of a route set into a fixed [9, 96] table.
            if (!route_set_experts_ok(layers_[li].local_n_experts)) {
                if (err != nullptr) {
                    *err = "DirectDecodeEngine local expert count outside [1, 96] a route set on layer " +
                           std::to_string(li);
                }
                return false;
            }
        }
        if (const char* why = moe_geometry_blocker()) {
            if (err != nullptr) *err = std::string("DirectDecodeEngine ") + why;
            return false;
        }
        if (!kernels_.core_complete()) {
            if (err != nullptr) *err = "DirectDecodeEngine missing required decode TPC kernel ELFs";
            return false;
        }
        if (!ws_.valid()) {
            if (err != nullptr) *err = "DirectDecodeEngine missing required workspace or host_n_used PCIe VA";
            return false;
        }
        if (!backend_.compile_fn || !backend_.launch_async_fn || !backend_.wait_chain_fn) {
            if (err != nullptr) *err = "DirectDecodeEngine backend callbacks incomplete";
            return false;
        }

        // Allocate multi-slab Host-ECB arena (32 MiB slabs growing dynamically up to 960 MiB inside host_shared).
        const bool arena_ok = backend_.use_scal_host_ecb
                                  ? host_ecb_.init_scal(backend_.owner_scal, kHostEcbSlabBytes, err, kHostEcbMaxBytes)
                                  : host_ecb_.init_cpu(kHostEcbSlabBytes, 0x0000100080000000ULL, 0x50000000u, kHostEcbMaxBytes);
        if (!arena_ok) return false;

        for (uint32_t rows : buckets_to_prepare) {
            if (!is_direct_decode_bucket(rows, cfg_.max_rows)) continue;
            const auto mit = mme_banks_.find(rows);
            if (mit == mme_banks_.end() || !mit->second.attn_ready() || !mit->second.moe_cap8_ready()) {
                if (err != nullptr) *err = "DirectDecodeEngine missing required MME templates for bucket " + std::to_string(rows);
                clear();
                return false;
            }
            const bool use_fast_ar = uses_pcie_fast_ar(rows);
            if (use_fast_ar && !fast_ar_.valid()) {
                if (err != nullptr) *err = "DirectDecodeEngine rows <= 8 with PCIe Fast-AR requires valid DirectPcieFastArHandle";
                clear();
                return false;
            }
            if (!use_fast_ar && (!roce_ar_ || ws_.comm_tx_hbm_va == 0ULL || ws_.comm_rx_hbm_va == 0ULL)) {
                if (err != nullptr) *err = "DirectDecodeEngine HBM-only AllReduce requires valid RoceKsobCollective + HBM comm buffers";
                clear();
                return false;
            }
            if (!prepare_bucket(rows, mit->second, err)) {
                clear();
                return false;
            }
        }

        initialized_ = !buckets_.empty();
        return initialized_;
    }

    void clear() noexcept {
        detach_single_chain_ar();
        detach_vmoe_a2();
        detach_tp4_pingpong();
        detach_ep4_pingpong();
        buckets_.clear();
        mme_banks_.clear();
        host_ecb_.reset();
        roce_defer_ar_                = {};
        last_ffn_post_scatter_applied_ = false;
        initialized_                  = false;
    }

    bool ready() const noexcept { return initialized_ && cfg_.enabled; }

    void set_roce_defer_ar(DirectDecodeRoceDeferArFn fn) noexcept {
        roce_defer_ar_ = std::move(fn);
    }

    bool direct_rx_ar_active(uint32_t rows) const noexcept {
        const DirectDecodeBucketState* bs = bucket_state(rows);
        return ready() && bs != nullptr && bs->direct_rx_peer_stride_bytes > 0ULL &&
               !uses_pcie_fast_ar(rows) && static_cast<bool>(roce_defer_ar_);
    }

    // True immediately after L0/L13/L39 Direct-RX post-FFN scatter executed on device before the
    // engram / after_layers hook, so those hooks skip duplicate `dd_append_mhc_post_ffn_op`.
    bool last_ffn_post_scatter_applied() const noexcept {
        return last_ffn_post_scatter_applied_;
    }

    bool uses_pcie_fast_ar(uint32_t rows) const noexcept {
        return cfg_.use_pcie_tpc_io && direct_decode_uses_fast_ar(rows);
    }

    bool uses_pcie_route_mailbox() const noexcept {
        return cfg_.use_pcie_tpc_io;
    }

    void sync_fast_ar_seq(uint64_t seq) noexcept { fast_ar_.seq = seq; }
    uint64_t fast_ar_seq() const noexcept { return fast_ar_.seq; }

    // Synchronizes staged chain `kernel_epoch` after unrelated accelerator ELFs load during boot prewarm
    // (DirectDecodeEngine's own ELFs are immutable once loaded at init).
    void sync_kernel_epoch(uint64_t epoch) noexcept {
        if (epoch == 0ULL) return;
        auto stamp = [epoch](PatchedHostEcbChain& ch) noexcept {
            if (ch.valid) ch.prepared.kernel_epoch = epoch;
        };
        if (epoch == backend_.kernel_epoch) {
            // Even if backend_.kernel_epoch already matches, keep any newly attached single-chain
            // mega-chain segments strictly aligned to `epoch`.
            for (auto& kv : buckets_) {
                if (!kv.second) continue;
                for (auto& seg : kv.second->single_chain_plan.segments) {
                    if (seg.chain.valid && seg.chain.prepared.kernel_epoch != epoch) {
                        seg.chain.prepared.kernel_epoch = epoch;
                    }
                }
            }
            return;
        }
        backend_.kernel_epoch = epoch;
        for (auto& kv : buckets_) {
            if (!kv.second) continue;
            DirectDecodeBucketState& bs = *kv.second;
            for (auto& ch : bs.attn_chains) stamp(ch);
            for (auto& ch : bs.attn_post_chains) stamp(ch);
            for (auto& ch : bs.ffn_prep_chains) stamp(ch);
            for (auto& ch : bs.rmw_cap8_mid) stamp(ch);
            for (auto& ch : bs.rmw_cap8_final) stamp(ch);
            for (auto& ch : bs.rmw_cap32_mid) stamp(ch);
            for (auto& ch : bs.rmw_cap32_final) stamp(ch);
            for (auto& ch : bs.rmw_cap8_ring) stamp(ch);
            for (auto& ch : bs.rmw_cap32_ring) stamp(ch);
            for (auto& ch : bs.vmoe_chains) stamp(ch);
            for (auto& ch : bs.vmoe_a2_chains) stamp(ch);
            for (auto& ch : bs.tp4_pp_chains) stamp(ch);
            for (auto& ch : bs.ep4_pp_chains) stamp(ch);
            for (auto& ch : bs.ep4_pp_fallback_chains) stamp(ch);
            stamp(bs.zero_expert_send);
            for (auto& ch : bs.post_ffn_scatter_direct_rx) stamp(ch);
            for (auto& seg : bs.single_chain_plan.segments) stamp(seg.chain);
        }
    }

    bool supports_bucket(uint32_t rows) const noexcept {
        return ready() && is_direct_decode_bucket(rows, cfg_.max_rows) &&
               buckets_.find(rows) != buckets_.end();
    }

    const DirectDecodeBucketState* bucket_state(uint32_t rows) const noexcept {
        const auto it = buckets_.find(rows);
        return (it != buckets_.end()) ? it->second.get() : nullptr;
    }

    const DirectDecodeMmeBank* mme_bank(uint32_t rows) const noexcept {
        const auto it = mme_banks_.find(rows);
        return (it != mme_banks_.end()) ? &it->second : nullptr;
    }

    const DirectDecodeWorkspaceVas& workspace() const noexcept { return ws_; }
    const DirectDecodeKernelBank&   kernels() const noexcept { return kernels_; }
    const DirectDecodeDims&         dims() const noexcept { return dims_; }
    const DirectDecodeConfig&       config() const noexcept { return cfg_; }
    bool backend_collective_orders_after_chains() const noexcept { return backend_.collective_orders_after_chains; }
    const DirectDecodeLayerWeights* layer_weights(uint32_t li) const noexcept {
        return (li < layers_.size()) ? &layers_[li] : nullptr;
    }

    // Upgrades a prepared bucket's Attention chains to embed live multi-slot paged/sparse
    // `mla_dsa_attn_decode_sink_bf16` (>= 24 WGs!) + `banz_dsv4_kv_prep_fused_bf16` from `BucketPlan`.
    bool attach_paged_bucket(uint32_t rows,
                             const std::vector<DirectDecodePagedAttnLayer>& paged_layers,
                             std::string* err = nullptr) {
        if (!ready()) {
            if (err != nullptr) *err = "DirectDecodeEngine not initialized";
            return false;
        }
        auto bit = buckets_.find(rows);
        auto mit = mme_banks_.find(rows);
        if (bit == buckets_.end() || mit == mme_banks_.end() || !bit->second->ready) {
            if (err != nullptr) *err = "DirectDecodeEngine bucket " + std::to_string(rows) + " not prepared";
            return false;
        }
        if (paged_layers.size() != dims_.num_layers) {
            if (err != nullptr) *err = "DirectDecodeEngine paged attention layer count mismatch";
            return false;
        }
        if (!kernels_.kv_prep_fused_bf16.valid()) {
            if (err != nullptr) *err = "DirectDecodeEngine missing banz_dsv4_kv_prep_fused_bf16 ELF";
            return false;
        }
        for (uint32_t li = 0u; li < dims_.num_layers; ++li) {
            if (!paged_layers[li].valid()) {
                if (err != nullptr) *err = "DirectDecodeEngine invalid paged attention params at L" + std::to_string(li);
                return false;
            }
        }
        DirectDecodeBucketState& bs = *bit->second;
        const bool     use_fast_ar  = uses_pcie_fast_ar(rows);
        const uint64_t comm_rx_va   = use_fast_ar ? fast_ar_.recv_dev_va : ws_.comm_rx_hbm_va;
        const uint64_t comm_tx_va   = use_fast_ar ? fast_ar_.send_dev_va : ws_.comm_tx_hbm_va;

        // Opt-in batched MME paged attention (`BANZ_DSV41_DD_MME_ATTN=1`, rows in {6,8,24,48,64,72,96}): fail-closed
        // to TPC `mla_dsa_attn_decode_sink_bf16` whenever any kernel, BGEMM template, workspace buffer or SRAM tile fails.
        DdMmeAttnPlan mme_plan{};
        bool          try_mme_attn = false;
        if (cfg_.batched_mme_attn && rows >= kDdMmeAttnMinRows && DdMmeAttnShape::is_bucket(rows) &&
            kernels_.mme_attn_complete() && mit->second.dd_mme_attn_ready() && ws_.dd_mme_attn_pb_va != 0ULL &&
            ws_.dd_mme_attn_sl_va != 0ULL && ws_.dd_mme_attn_mask_va != 0ULL &&
            mit->second.dd_mme_attn_keys <= ws_.dd_mme_attn_max_keys) {
            const uint32_t keys = mit->second.dd_mme_attn_keys;
            if (DdMmeAttnShape::plan(rows, keys, DdMmeAttnSramLayout::free_after(bs.attn_sram), mme_plan.shape) &&
                DdMmeAttnSramLayout::build_after(bs.attn_sram, mme_plan.shape, mme_plan.sram) &&
                mme_plan.sram.combined_bytes() <= kDirectDecodeMaxSramBytes) {
                mme_plan.kernels      = DdMmeAttnKernels{kernels_.kv_gather_bf16, kernels_.mme_dsa_softmax_bf16,
                                                         kernels_.mme_prefill_flash_sink};
                mme_plan.qk_tmpl      = &mit->second.dd_mme_attn_qk;
                mme_plan.pv_tmpl      = &mit->second.dd_mme_attn_pv;
                mme_plan.gather_pb_va = make_ecb_sentinel_va(EcbPatchTag::kDdAttnGatherPbAddr);
                mme_plan.gather_sl_va = make_ecb_sentinel_va(EcbPatchTag::kDdAttnGatherSlAddr);
                mme_plan.mask_va      = make_ecb_sentinel_va(EcbPatchTag::kDdAttnMaskAddr);
                try_mme_attn          = true;
            }
        }

        std::vector<PatchedHostEcbChain>             new_pre(dims_.num_layers);
        std::vector<PatchedHostEcbChain>             new_post(dims_.num_layers);
        std::vector<std::vector<DdMmeAttnPatchSite>> new_mme_sites(dims_.num_layers);
        std::vector<::ge::ChainOpSpec>               pre_ops;
        std::vector<::ge::ChainOpSpec>               post_ops;
        uint64_t                                     mme_mask         = 0ULL;
        bool                                         all_mme_ondev_kl = true;
        for (uint32_t li = 0u; li < dims_.num_layers; ++li) {
            bool used_mme      = false;
            bool used_ondev_kl = false;
            detail_dag::build_paged_attn_chain_ops(
                li, rows, dims_, cfg_, bs.attn_sram, kernels_, mit->second, layers_[li], ws_,
                paged_layers[li], comm_rx_va, comm_tx_va, pre_ops, post_ops,
                try_mme_attn ? &mme_plan : nullptr, &new_mme_sites[li], &used_mme, &used_ondev_kl);
            if (!compile_and_stage_chain(pre_ops, new_pre[li], err)) return false;
            if (!post_ops.empty()) {
                if (!compile_and_stage_chain(post_ops, new_post[li], err)) return false;
            }
            if (used_mme) {
                if (li < 64u) mme_mask |= (1ULL << li);
                if (!used_ondev_kl) all_mme_ondev_kl = false;
            }
        }
        bs.attn_chains          = std::move(new_pre);
        bs.attn_post_chains     = std::move(new_post);
        bs.paged_attn_layers    = paged_layers;
        bs.mme_attn_patch_sites = std::move(new_mme_sites);
        bs.mme_attn_layer_mask  = mme_mask;
        bs.mme_attn_active      = (mme_mask != 0ULL);
        if (bs.mme_attn_active) {
            mme_plan.gather_pb_va    = ws_.dd_mme_attn_pb_va;
            mme_plan.gather_sl_va    = ws_.dd_mme_attn_sl_va;
            mme_plan.mask_va         = ws_.dd_mme_attn_mask_va;
            bs.mme_attn_plan         = mme_plan;
            bs.mme_attn_ondev_keylist = all_mme_ondev_kl;
            bs.mme_attn_keys_per_row  = mme_plan.shape.keys_per_row;
            bs.mme_attn_keylist_mode  = (mme_plan.shape.keys_per_row <= kDdMmeAttnShortKeys)
                                            ? kDdKvKeylistModeDense
                                            : kDdKvKeylistModeSparse;
        } else {
            bs.mme_attn_plan          = DdMmeAttnPlan{};
            bs.mme_attn_ondev_keylist = false;
            bs.mme_attn_keys_per_row  = 0u;
            bs.mme_attn_keylist_mode  = 0u;
        }
        bs.paged_attn_attached = true;
        return true;
    }

    // Attaches the inline on-card Vector-MoE (`BANZ_DSV41_DD_VMOE=1`) to every prepared bucket of at most 16
    // rows: their FFN stage then runs as one chain a layer, with no route read and no host drain inside it.
    // False with the reason in `err` when the flag is off, the loaded ELFs or the weights cannot run
    // `b.layout`, or the scratch slab is short; every bucket then keeps the RMW-MoE path.
    bool attach_vmoe(const DirectDecodeVmoeBinding& b, std::string* err = nullptr) {
        auto fail = [err](std::string why) {
            if (err != nullptr) *err = std::move(why);
            return false;
        };
        if (!ready()) return fail("DirectDecodeEngine not initialized");
        if (!cfg_.inline_vmoe) return fail("BANZ_DSV41_DD_VMOE is off");
        if (!b.kernels_loaded()) return fail("vmoe: banz_dsv4_moe_active_plan_i32 / banz_dsv4_mxfp4_vmoe_f8 not loaded");
        if (b.layers.size() != dims_.num_layers) return fail("vmoe: layer weight count mismatch");
        if (const char* why = detail_dag::dd_vmoe_layout_blocker(b.layout, dims_, b.weights_swz, b.f8_k_tail64)) {
            return fail(std::string("vmoe: ") + why);
        }
        for (uint32_t li = 0u; li < dims_.num_layers; ++li) {
            if (!b.layers[li].valid()) return fail("vmoe: missing expert weight window on layer " + std::to_string(li));
        }
        // All or nothing: the caller frees the scratch slab on a refusal, so no bucket may keep a chain on it.
        uint32_t attached = 0u;
        for (auto& kv : buckets_) {
            DirectDecodeBucketState& bs = *kv.second;
            if (!bs.ready || bs.rows > detail_dag::kDdVmoeMaxRows || bs.tp4_pp_ready || bs.ep4_pp_ready ||
                bs.vmoe_a2_ready) {
                continue;
            }
            if (!attach_vmoe_bucket(bs, b, err)) {
                detach_vmoe();
                return false;
            }
            ++attached;
        }
        if (attached == 0u) return fail("vmoe: no prepared bucket of at most 16 rows");
        vmoe_layout_ = b.layout;
        return true;
    }

    // Puts every bucket back on the RMW-MoE path (their staged inline images stay in the Host-ECB arena).
    void detach_vmoe() noexcept {
        for (auto& kv : buckets_) {
            kv.second->vmoe_ready = false;
            kv.second->vmoe_chains.clear();
        }
    }

    bool vmoe_active(uint32_t rows) const noexcept {
        const DirectDecodeBucketState* bs = bucket_state(rows);
        return bs != nullptr && bs->vmoe_ready;
    }
    const char* vmoe_layout_name() const noexcept { return vmoe_layout_.name(); }

    // Attaches TP4 SRAM Ping-Pong MoE + Device-Generated HBM QMAN (`BANZ_DSV41_DD_TP4_PINGPONG=1`)
    // to prepared buckets with `rows <= 6`. Strictly disjoint from `inline_vmoe` and `rmw_moe`,
    // enforces HBM-only `recipe_base[1]` (`validate_dyn_hbm_qman_pair` + HostEcbArena non-overlap),
    // and fails closed cleanly on any invariant violation.
    bool attach_tp4_pingpong(const DirectDecodeTp4PingPongBinding& b, std::string* err = nullptr) {
        auto fail = [err](std::string why) {
            if (err != nullptr) *err = std::move(why);
            return false;
        };
        if (!ready()) return fail("DirectDecodeEngine not initialized");
        if (!cfg_.tp4_pingpong) return fail("BANZ_DSV41_DD_TP4_PINGPONG is off");
        if (!dims_.moe_tp_sharded || dims_.rank_moe_inter() != kTp4PingPongInter ||
            dims_.rank_experts() != kTp4PingPongExperts || dims_.hidden_size != kTp4PingPongHidden) {
            return fail("tp4_pingpong: requires TP4-sharded MoE pack (I_rank=576, E=384, H=5120)");
        }
        if (!b.valid(err)) return false;
        if (host_ecb_.overlaps_dev_va(b.ws.slab_base_va, b.ws.slab_bytes) ||
            host_ecb_.overlaps_dev_va(b.ws.qman_hbm_va, b.ws.qman_hbm_bytes)) {
            return fail("tp4_pingpong: workspace or qman_hbm overlaps HostEcbArena (forbidden)");
        }
        for (uint32_t li = 0u; li < dims_.num_layers; ++li) {
            if (!layers_[li].fp4_contiguous_w13) {
                return fail("tp4_pingpong: requires contiguous FP4 w1||w3 weights at L" + std::to_string(li));
            }
        }
        uint32_t attached = 0u;
        for (auto& kv : buckets_) {
            DirectDecodeBucketState& bs = *kv.second;
            if (!bs.ready || bs.rows > kTp4PingPongMaxRows || bs.vmoe_ready || bs.vmoe_a2_ready || bs.ep4_pp_ready) {
                continue;
            }
            if (!stage_tp4_pingpong_chains(bs, b, err)) {
                detach_tp4_pingpong();
                return false;
            }
            ++attached;
        }
        if (attached == 0u) return fail("tp4_pingpong: no eligible prepared bucket with rows <= 6");
        return true;
    }

    void detach_tp4_pingpong() noexcept {
        for (auto& kv : buckets_) {
            if (!kv.second) continue;
            for (auto& ch : kv.second->tp4_pp_chains) {
                release_hbm_chain(ch);
            }
            kv.second->tp4_pp_ready = false;
            kv.second->tp4_pp_chains.clear();
        }
    }

    bool tp4_pingpong_active(uint32_t rows) const noexcept {
        const DirectDecodeBucketState* bs = bucket_state(rows);
        return bs != nullptr && bs->tp4_pp_ready;
    }

    // Attaches EP4 SRAM Ping-Pong MoE + Device-Generated HBM QMAN (`BANZ_DSV41_DD_EP4_PINGPONG=1`)
    // to prepared buckets with `rows <= 6`. Strictly disjoint from `inline_vmoe` and `rmw_moe`,
    // supports both live 4D-strided EP4 `.bnzw` packs and contiguous `w1||w3` EP4 packs,
    // enforces HBM-only `recipe_base[1]` (`validate_dyn_hbm_qman_pair` + HostEcbArena non-overlap),
    // and fails closed cleanly on any invariant violation.
    bool attach_ep4_pingpong(const DirectDecodeEp4PingPongBinding& b, std::string* err = nullptr) {
        auto fail = [err](std::string why) {
            if (err != nullptr) *err = std::move(why);
            return false;
        };
        if (!ready()) return fail("DirectDecodeEngine not initialized");
        if (!cfg_.ep4_pingpong) return fail("BANZ_DSV41_DD_EP4_PINGPONG is off");
        if (dims_.moe_tp_sharded || dims_.rank_moe_inter() != kEp4PingPongInter ||
            dims_.rank_experts() != kEp4PingPongLocalExperts || dims_.hidden_size != kEp4PingPongHidden) {
            return fail("ep4_pingpong: requires EP4 MoE pack (I_rank=2304, E_local=96, H=5120)");
        }
        if (!b.valid(err)) return false;
        if (host_ecb_.overlaps_dev_va(b.ws.slab_base_va, b.ws.slab_bytes) ||
            host_ecb_.overlaps_dev_va(b.ws.qman_hbm_va, b.ws.qman_hbm_bytes)) {
            return fail("ep4_pingpong: workspace or qman_hbm overlaps HostEcbArena (forbidden)");
        }
        uint32_t attached = 0u;
        for (auto& kv : buckets_) {
            DirectDecodeBucketState& bs = *kv.second;
            if (!bs.ready || bs.rows > kEp4PingPongMaxRows || bs.vmoe_ready || bs.vmoe_a2_ready || bs.tp4_pp_ready) {
                continue;
            }
            if (!stage_ep4_pingpong_chains(bs, b, err)) {
                detach_ep4_pingpong();
                return false;
            }
            bs.ep4_pp_binding     = b;
            bs.has_ep4_pp_binding = true;
            ++attached;
        }
        if (attached == 0u) return fail("ep4_pingpong: no eligible prepared bucket with rows <= 6");
        return true;
    }

    void detach_ep4_pingpong() noexcept {
        for (auto& kv : buckets_) {
            if (!kv.second) continue;
            for (auto& ch : kv.second->ep4_pp_chains) {
                release_hbm_chain(ch);
            }
            for (auto& ch : kv.second->ep4_pp_fallback_chains) {
                release_hbm_chain(ch);
            }
            kv.second->ep4_pp_ready          = false;
            kv.second->ep4_pp_fallback_ready = false;
            kv.second->ep4_pp_using_fallback = false;
            kv.second->ep4_pp_chains.clear();
            kv.second->ep4_pp_fallback_chains.clear();
            kv.second->ep4_pp_binding     = DirectDecodeEp4PingPongBinding{};
            kv.second->has_ep4_pp_binding = false;
        }
    }

    bool attach_ep4_pingpong_fallback(const DirectDecodeEp4PingPongBinding& b, std::string* err = nullptr) {
        auto fail = [err](std::string why) {
            if (err != nullptr) *err = std::move(why);
            return false;
        };
        if (!ready()) return fail("DirectDecodeEngine not initialized");
        if (!cfg_.ep4_pingpong) return fail("BANZ_DSV41_DD_EP4_PINGPONG is off");
        if (!b.valid(err)) return false;
        if (host_ecb_.overlaps_dev_va(b.ws.slab_base_va, b.ws.slab_bytes) ||
            host_ecb_.overlaps_dev_va(b.ws.qman_hbm_va, b.ws.qman_hbm_bytes)) {
            return fail("ep4_pingpong_fallback: workspace or qman_hbm overlaps HostEcbArena (forbidden)");
        }
        uint32_t attached = 0u;
        for (auto& kv : buckets_) {
            DirectDecodeBucketState& bs = *kv.second;
            if (!bs.ready || !bs.ep4_pp_ready || bs.rows > kEp4PingPongMaxRows) continue;
            if (!stage_ep4_pingpong_chains_into(bs, b, bs.ep4_pp_fallback_chains, err)) {
                for (auto& kv2 : buckets_) {
                    if (!kv2.second) continue;
                    for (auto& ch : kv2.second->ep4_pp_fallback_chains) release_hbm_chain(ch);
                    kv2.second->ep4_pp_fallback_ready = false;
                    kv2.second->ep4_pp_using_fallback = false;
                    kv2.second->ep4_pp_fallback_chains.clear();
                }
                return false;
            }
            bs.ep4_pp_fallback_ready = true;
            ++attached;
        }
        if (attached == 0u) return fail("ep4_pingpong_fallback: no active primary EP4 Ping-Pong bucket");
        return true;
    }

    bool promote_ep4_pingpong_to_fallback(uint32_t rows) noexcept {
        auto it = buckets_.find(rows);
        if (it == buckets_.end() || !it->second || !it->second->ep4_pp_fallback_ready) return false;
        detach_single_chain_ar_bucket(*it->second);
        it->second->ep4_pp_using_fallback = true;
        return true;
    }

    // Attaches unbroken Single-Chain In-Chain RoCEv2 AllReduce mega-chains (`BANZ_DSV41_DD_SINGLE_CHAIN_AR=1`)
    // to eligible `rows <= 6` buckets (or a single bucket when `target_rows != 0`).
    // Collapses per-layer Attention + RoCE AR + EP4 Ping-Pong FFN + RoCE AR into 1..N mega-chains
    // with all 80 RoCEv2 AllReduces executed in-chain via `ge::ChainOpKind::kRoceInChainAr`.
    bool attach_single_chain_ar(const DirectDecodeSingleChainArBinding& bind,
                                std::string* err = nullptr,
                                uint32_t target_rows = 0u) {
        auto fail = [err](std::string why) {
            if (err != nullptr) *err = std::move(why);
            return false;
        };
        if (!ready()) return fail("DirectDecodeEngine not initialized");
        if (!cfg_.single_chain_ar) return fail("BANZ_DSV41_DD_SINGLE_CHAIN_AR is off");
        if (!bind.valid(err)) return false;
        if (bind.rank != rank_ || bind.world_size != dims_.world_size) {
            return fail("single_chain_ar: rank/world_size mismatch");
        }
        if (backend_.live_kernel_epoch_fn) {
            const uint64_t live_ep = backend_.live_kernel_epoch_fn();
            if (live_ep != 0ULL) sync_kernel_epoch(live_ep);
        }
        uint32_t attached = 0u;
        for (auto& kv : buckets_) {
            DirectDecodeBucketState& bs = *kv.second;
            if (!bs.ready || bs.rows > kDdSingleChainMaxRows) continue;
            if (target_rows != 0u && bs.rows != target_rows) continue;
            if (uses_pcie_fast_ar(bs.rows)) continue;
            if (!bs.ep4_pp_ready || !bs.has_ep4_pp_binding || bs.ep4_pp_using_fallback) continue;
            if (bs.ep4_pp_binding.plan.dynamic_skip) {
                if (target_rows != 0u) {
                    return fail("single_chain_ar: requires CPU-writable Host-ECB TPC (disable BANZ_DSV41_DD_EP4_PP_DYNAMIC_SKIP)");
                }
                continue;
            }
            if (bs.mme_attn_active) {
                if (target_rows != 0u) {
                    return fail("single_chain_ar: batched MME paged attn not combined with single-chain mega-chains");
                }
                continue;
            }
            if (!stage_single_chain_ar_bucket(bs, bind, err)) {
                detach_single_chain_ar_bucket(bs);
                return false;
            }
            ++attached;
        }
        if (attached == 0u) {
            return fail("single_chain_ar: no eligible prepared EP4 Ping-Pong bucket with rows <= 6");
        }
        return true;
    }

    void detach_single_chain_ar_bucket(DirectDecodeBucketState& bs) noexcept {
        for (auto& seg : bs.single_chain_plan.segments) {
            release_hbm_chain(seg.chain);
        }
        bs.single_chain_plan  = SingleChainBucketPlan{};
        bs.single_chain_ready = false;
    }

    void detach_single_chain_ar() noexcept {
        for (auto& kv : buckets_) {
            if (!kv.second) continue;
            detach_single_chain_ar_bucket(*kv.second);
        }
    }

    bool single_chain_ar_active(uint32_t rows) const noexcept {
        const DirectDecodeBucketState* bs = bucket_state(rows);
        return bs != nullptr && bs->single_chain_ready && bs->single_chain_plan.valid();
    }

    uint32_t single_chain_segment_count(uint32_t rows) const noexcept {
        const DirectDecodeBucketState* bs = bucket_state(rows);
        return (bs != nullptr && bs->single_chain_ready)
                   ? static_cast<uint32_t>(bs->single_chain_plan.segments.size())
                   : 0u;
    }

    size_t single_chain_mme_hbm_bytes(uint32_t rows) const noexcept {
        const DirectDecodeBucketState* bs = bucket_state(rows);
        return (bs != nullptr && bs->single_chain_ready) ? bs->single_chain_plan.total_mme_hbm_bytes : 0u;
    }

    size_t single_chain_tpc_host_bytes(uint32_t rows) const noexcept {
        const DirectDecodeBucketState* bs = bucket_state(rows);
        return (bs != nullptr && bs->single_chain_ready) ? bs->single_chain_plan.total_tpc_host_bytes : 0u;
    }

    bool ep4_pingpong_using_fallback(uint32_t rows) const noexcept {
        const DirectDecodeBucketState* bs = bucket_state(rows);
        return bs != nullptr && bs->ep4_pp_using_fallback;
    }

    bool ep4_pingpong_active(uint32_t rows) const noexcept {
        const DirectDecodeBucketState* bs = bucket_state(rows);
        return bs != nullptr && bs->ep4_pp_ready;
    }

    // Attaches the 3-VPU-op VMoE A2 split two-ELF path (`BANZ_DSV41_DD_VMOE_A2=1`) to prepared
    // EP4 buckets with `rows <= 16`. Mutually exclusive with `vmoe`, `tp4_pingpong`, `ep4_pingpong`
    // because A2 repacks weights in-place from SWZ-0x100 to A2 layout.
    bool attach_vmoe_a2(const DirectDecodeVmoeA2Binding& b, std::string* err = nullptr) {
        auto fail = [err](std::string why) {
            if (err != nullptr) *err = std::move(why);
            return false;
        };
        if (!ready()) return fail("DirectDecodeEngine not initialized");
        if (!cfg_.vmoe_a2) return fail("BANZ_DSV41_DD_VMOE_A2 is off");
        if (dims_.moe_tp_sharded || dims_.hidden_size != kDdVmoeA2W13K || dims_.rank_moe_inter() != kDdVmoeA2W2K) {
            return fail("vmoe_a2: requires EP4 MoE pack (H=5120, I_rank=2304)");
        }
        if (!b.kernels_loaded()) {
            return fail("vmoe_a2: banz_dsv4_moe_active_plan_i32 / vmoe_a2_m0 / vmoe_a2_m1 not loaded");
        }
        if (!b.repacked_in_place) {
            return fail("vmoe_a2: weights must be boot-repacked to A2 layout before attaching");
        }
        if (b.layers.size() != dims_.num_layers) return fail("vmoe_a2: layer weight count mismatch");
        for (uint32_t li = 0u; li < dims_.num_layers; ++li) {
            if (!b.layers[li].valid()) return fail("vmoe_a2: missing expert weight window at L" + std::to_string(li));
        }
        uint32_t attached = 0u;
        for (auto& kv : buckets_) {
            DirectDecodeBucketState& bs = *kv.second;
            if (!bs.ready || bs.rows > kDdVmoeA2MaxRows || bs.tp4_pp_ready || bs.ep4_pp_ready || bs.vmoe_ready) {
                continue;
            }
            const auto mit = mme_banks_.find(bs.rows);
            if (mit == mme_banks_.end()) {
                detach_vmoe_a2();
                return fail("vmoe_a2: no MME bank for bucket " + std::to_string(bs.rows));
            }
            const uint64_t need = detail_dag::dd_vmoe_scratch_bytes(DdVmoeLayout::ep4(dims_), bs.rows, dims_.topk);
            if (b.scratch_va == 0ULL || b.scratch_bytes < need) {
                detach_vmoe_a2();
                return fail("vmoe_a2: scratch slab too small for bucket " + std::to_string(bs.rows));
            }
            if (!stage_vmoe_a2_chains(bs, mit->second, b, err)) {
                detach_vmoe_a2();
                return false;
            }
            ++attached;
        }
        if (attached == 0u) return fail("vmoe_a2: no eligible prepared bucket with rows <= 16");
        return true;
    }

    void detach_vmoe_a2() noexcept {
        for (auto& kv : buckets_) {
            if (!kv.second) continue;
            kv.second->vmoe_a2_ready = false;
            kv.second->vmoe_a2_chains.clear();
        }
    }

    bool vmoe_a2_active(uint32_t rows) const noexcept {
        const DirectDecodeBucketState* bs = bucket_state(rows);
        return bs != nullptr && bs->vmoe_a2_ready;
    }

    // Fail-closed eligibility gate + full 40-layer unbroken-chain decode execution.
    // Returns `false` with empty `err` when declining (caller falls back cleanly to standard `step_launch`).
    // Returns `false` with non-empty `err` ONLY on a real runtime hardware/collective fault.
    //
    // Host drains: the host blocks on in-flight chains only where it touches what they wrote itself (a hook,
    // the HBM route read, the PCIe Fast-AR sum, the step end). Ahead of a RoCE AllReduce the drain is skipped
    // when the collective orders its doorbells behind in-flight chains (`collective_orders_after_chains`).
    // Host-ECB reuse stays race-free: an image is re-patched only behind a drain point that follows its last
    // launch (attention images once per step; RMW-MoE images after the next layer's route read, which either
    // drains or spins on a mailbox word the force-ordered card writes after every earlier chain).
    bool try_step(const DirectDecodeStepRequest& req,
                  DirectDecodeStepStats* out_stats = nullptr,
                  std::string* err = nullptr) {
        if (!can_handle_request(req)) {
            return false; // Clean decline -> standard step_launch fallback
        }
        auto it = buckets_.find(req.bucket_rows);
        if (it == buckets_.end() || !it->second->ready) {
            return false;
        }
        StepRun run(req, *it->second, err);
        run.use_fast_ar    = uses_pcie_fast_ar(run.bs.rows);
        run.comm_tx_va     = run.use_fast_ar ? fast_ar_.send_dev_va : ws_.comm_tx_hbm_va;
        run.comm_rx_va     = run.use_fast_ar ? fast_ar_.recv_dev_va : ws_.comm_rx_hbm_va;
        run.attn_tx_va     = run.comm_tx_va;
        run.pingpong_comm  = (!run.use_fast_ar && run.bs.direct_rx_peer_stride_bytes > 0ULL);
        run.ffn_tx_va      = run.pingpong_comm ? ws_.comm_rx_hbm_va : run.comm_tx_va;
        run.direct_rx_active = run.pingpong_comm && static_cast<bool>(roce_defer_ar_);
        run.ar_elems       = static_cast<size_t>(run.bs.rows) * static_cast<size_t>(dims_.hidden_size);
        last_ffn_post_scatter_applied_ = false;
        run.elide_ar_drain = !run.use_fast_ar && backend_.collective_orders_after_chains &&
                             !cfg_.drain_before_roce_ar;
        run.elide_hook_drain = run.elide_ar_drain && cfg_.async_ordered_hooks &&
                               req.hooks.async_ordered_hooks && !req.hooks.debug_phase_fn &&
                               (!run.bs.mme_attn_active || run.bs.mme_attn_ondev_keylist);
        if (run.comm_tx_va == 0ULL) {
            if (err != nullptr) *err = "DirectDecodeEngine null comm_tx_va (DMAR guard)";
            return false;
        }

        const auto t_step0 = StepClock::now();
        if (!run_step_phases(run)) {
            abandon_step(run);
            return false;
        }
        run.stats.step_us = us_since(t_step0);
        if (out_stats != nullptr) *out_stats = run.stats;
        return true;
    }

    bool can_handle_request(const DirectDecodeStepRequest& req) const noexcept {
        if (!ready()) return false;
        if (req.world_size != kDirectDecodeWorldSize) return false;
        if (req.is_mtp_graph) return false;
        if (req.has_custom_rope_pos && (ws_.kv_pos_va == 0ULL || ws_.kv_pos_va == ws_.rope_pos_va)) return false;
        if (req.active_rows == 0u || req.active_rows > req.bucket_rows) return false;
        if (!is_direct_decode_bucket(req.bucket_rows, cfg_.max_rows)) return false;
        const auto it = buckets_.find(req.bucket_rows);
        if (it == buckets_.end() || !it->second->ready) return false;
        if (req.has_tree_meta && (!it->second->paged_attn_attached || it->second->mme_attn_active)) return false;
        if (req.require_full_step_hooks) {
            if (!req.hooks.before_layers_fn || !req.hooks.after_layers_fn) return false;
            if (req.has_engram && !req.hooks.engram_layer_fn) return false;
            if (req.has_kv_sources && !req.hooks.kv_source_layer_fn) return false;
            if (req.has_target_taps && !req.hooks.target_tap_fn) return false;
        }
        return true;
    }

private:
    using StepClock = std::chrono::steady_clock;

    static constexpr size_t kHostEcbSlabBytes       = 32u * 1024u * 1024u;
    static constexpr size_t kHostEcbMaxBytes        = 960u * 1024u * 1024u;
    // Ring copies are optional (a missing copy costs one drain), so they never take the arena's second half
    // away from the mandatory chains of later buckets and paged-attention attaches.
    static constexpr size_t kHostEcbRingBudgetBytes = kHostEcbMaxBytes / 2u;

    static double us_since(StepClock::time_point t0) noexcept {
        return std::chrono::duration<double, std::micro>(StepClock::now() - t0).count();
    }

    // Per-step execution state threaded through the phase helpers.
    struct StepRun {
        StepRun(const DirectDecodeStepRequest& r, DirectDecodeBucketState& b, std::string* e) noexcept
            : req(r), bs(b), err(e) {}

        const DirectDecodeStepRequest& req;
        DirectDecodeBucketState&       bs;
        std::string*                   err;
        DirectDecodeStepStats          stats{};
        uint64_t                       comm_tx_va       = 0ULL;
        uint64_t                       comm_rx_va       = 0ULL;
        uint64_t                       attn_tx_va       = 0ULL;
        uint64_t                       ffn_tx_va        = 0ULL;
        size_t                         ar_elems         = 0u;
        bool                           use_fast_ar      = false;
        bool                           pingpong_comm    = false; // True => attn writes comm_tx_hbm_va, ffn writes comm_rx_hbm_va
        bool                           direct_rx_active = false; // True => defer RoCE kSob AR into hc_fused_fp8
        bool                           elide_ar_drain   = false;
        bool                           elide_hook_drain = false;
        bool                           chain_pending    = false; // A chain was launched since the last host drain
        uint64_t                       tpc_isa          = 0ULL;  // Kernel every TPC engine ran last (0 = unknown)
        DirectDecodeDeferredRx         pending_attn_rx{};        // Deferred attn_ar -> consumed by run_ffn(li)
        DirectDecodeDeferredRx         pending_ffn_rx{};         // Deferred ffn_ar  -> consumed by attn(li+1)
        // RMW-MoE images launched since the last drain; tracked on TP4-sharded packs only (`settle_image_reuse`).
        std::vector<const PatchedHostEcbChain*> pending_rmw_images;
    };

    // The tiles one route set routed into each tier.
    struct RouteSetTiles {
        uint32_t c8  = 0u;
        uint32_t c32 = 0u;
        constexpr uint32_t total() const noexcept { return c8 + c32; }
    };
    using RouteTiles = std::array<RouteSetTiles, kDirectDecodeMaxRouteSets>;

    // One routed-expert tier of a layer's RMW-MoE dispatch (`cap` rows per tile, `max_k` tiles per chain).
    struct RmwTier {
        uint32_t                          set           = 0u; // Route set whose experts and tables it runs
        uint32_t                          total_k       = 0u;
        uint32_t                          max_k         = 0u;
        uint32_t                          cap           = 0u;
        uint64_t                          meta_base     = 0ULL;
        uint64_t                          wt_base       = 0ULL;
        const volatile int32_t*           host_meta_ptr = nullptr;
        std::vector<PatchedHostEcbChain>* mid           = nullptr;
        std::vector<PatchedHostEcbChain>* fin           = nullptr;
        std::vector<PatchedHostEcbChain>* ring          = nullptr;
        bool                              is_last       = false; // Its last chunk ends the layer (Mode 2 epilogue)
    };

    // Compile-time shape of one RMW-MoE tier for `prepare_bucket`.
    struct RmwTierBuild {
        uint32_t                            cap       = 0u;
        uint32_t                            max_k     = 0u;
        uint32_t                            slots     = 0u;
        uint32_t                            max_tiles = 0u;    // Most tiles one layer can route into this tier
        bool                                followed  = false; // Another tier may run behind it (all chunks mid)
        const ::ge::MmeDescriptorTemplate*  w13       = nullptr;
        const ::ge::MmeDescriptorTemplate*  w2        = nullptr;
        std::vector<PatchedHostEcbChain>*   mid       = nullptr;
        std::vector<PatchedHostEcbChain>*   fin       = nullptr;
        std::vector<PatchedHostEcbChain>*   ring      = nullptr;
    };

    bool can_run_single_chain_ar(const StepRun& run) const noexcept {
        const DirectDecodeBucketState& bs = run.bs;
        if (!bs.single_chain_ready || !bs.single_chain_plan.valid()) return false;
        if (run.use_fast_ar || run.req.hooks.debug_phase_fn) return false;
        if (bs.ep4_pp_using_fallback) return false;
        const SingleChainBucketPlan& sp = bs.single_chain_plan;
        const bool req_engram  = run.req.has_engram && static_cast<bool>(run.req.hooks.engram_layer_fn);
        const bool req_kv_src  = run.req.has_kv_sources && static_cast<bool>(run.req.hooks.kv_source_layer_fn);
        const bool req_idx_src = req_kv_src && run.req.has_index_sources;
        const bool req_taps    = run.req.has_target_taps && static_cast<bool>(run.req.hooks.target_tap_fn);
        if (req_engram != sp.has_engram || req_kv_src != sp.has_kv_sources ||
            req_idx_src != sp.has_index_sources || req_taps != sp.has_target_taps) {
            return false;
        }
        if (!sp.paged_attn_mode) {
            // Non-paged MME ops baked lw.win_kv_base_va / lw.comp_kv_base_va into immutable hbm_shared.
            for (uint32_t li = 0u; li < dims_.num_layers; ++li) {
                if (li < run.req.layer_win_kv_va.size() && run.req.layer_win_kv_va[li] != 0ULL &&
                    run.req.layer_win_kv_va[li] != layers_[li].win_kv_base_va) {
                    return false;
                }
                if (li < run.req.layer_comp_kv_va.size() && run.req.layer_comp_kv_va[li] != 0ULL &&
                    run.req.layer_comp_kv_va[li] != layers_[li].comp_kv_base_va) {
                    return false;
                }
            }
        }
        return true;
    }

    bool run_step_single_chain_ar(StepRun& run) {
        SingleChainBucketPlan& sp = run.bs.single_chain_plan;
        const bool prof           = run.req.profile_timing;
        const auto t_sc0          = prof ? StepClock::now() : StepClock::time_point{};
        std::vector<SingleChainArSlotPatch> patches;
        SingleChainArSlotPatch prev_seg_last_ar{};
        bool has_prev_seg_last_ar = false;

        auto sync_live_epoch = [&]() noexcept {
            if (backend_.live_kernel_epoch_fn) {
                const uint64_t live_ep = backend_.live_kernel_epoch_fn();
                if (live_ep != 0ULL) sync_kernel_epoch(live_ep);
            }
        };
        auto fail_abort = [&]() noexcept -> bool {
            if (sp.abort_collective_fn) {
                const std::string why = (run.err != nullptr && !run.err->empty())
                                            ? *run.err
                                            : std::string("single_chain_ar segment failure");
                sp.abort_collective_fn(why);
            }
            return false;
        };

        sync_live_epoch();
        for (SingleChainCompiledSegment& seg : sp.segments) {
            for (const SingleChainHookEvent& hk : seg.pre_hooks) {
                if (hk.kind == SingleChainHookKind::kEngram && run.req.hooks.engram_layer_fn) {
                    if (!run_hook(run, run.req.hooks.engram_layer_fn, hk.layer_id)) return fail_abort();
                    last_ffn_post_scatter_applied_ = false;
                    ++run.stats.engram_hooks_run;
                } else if (hk.kind == SingleChainHookKind::kKvSource && run.req.hooks.kv_source_layer_fn) {
                    if (!run_hook(run, run.req.hooks.kv_source_layer_fn, hk.layer_id)) return fail_abort();
                    ++run.stats.kv_source_hooks_run;
                } else if (hk.kind == SingleChainHookKind::kTargetTap && run.req.hooks.target_tap_fn) {
                    if (!run_hook(run, run.req.hooks.target_tap_fn, hk.layer_id)) return fail_abort();
                    ++run.stats.target_tap_hooks_run;
                }
            }

            // Re-sync live kernel_epoch right after pre-hooks (e.g., if a prefill or KV-source
            // hook lazy-loaded an unrelated ELF) and before staging DB doorbells / launching.
            sync_live_epoch();

            patches.clear();
            if (!seg.ar_src_vas.empty()) {
                if (!sp.prepare_batch_fn(seg.ar_src_vas.data(),
                                         seg.ar_dst_vas.data(),
                                         static_cast<uint32_t>(seg.ar_src_vas.size()),
                                         run.ar_elems,
                                         seg.direct_rx_mode,
                                         patches,
                                         run.err)) {
                    return fail_abort();
                }
            }

            const auto tp0 = StepClock::now();
            if (!detail_single_chain::patch_single_chain_segment(
                    seg, layers_, run.req, patches,
                    has_prev_seg_last_ar ? &prev_seg_last_ar : nullptr, run.err)) {
                return fail_abort();
            }
            run.stats.attn_patch_us += us_since(tp0);

            if (!launch_chain(run, seg.chain)) return fail_abort();
            if (!patches.empty() && sp.commit_target_fn) {
                sp.commit_target_fn(patches);
            }

            ++run.stats.single_chain_segments_run;
            run.stats.single_chain_inchain_ars += static_cast<uint32_t>(patches.size());
            run.stats.roce_ksob_calls          += static_cast<uint32_t>(patches.size());
            if (seg.direct_rx_mode) {
                run.stats.direct_rx_ar_calls += static_cast<uint32_t>(patches.size());
            } else {
                run.stats.roce_pl_reduce_calls += static_cast<uint32_t>(patches.size());
            }
            run.stats.attn_chains_run     += seg.attn_count;
            run.stats.ffn_prep_chains_run += seg.ffn_count;
            run.stats.ep4_pp_layers       += seg.ffn_count;
            run.stats.layers_executed     += seg.layers_completed;

            last_ffn_post_scatter_applied_ = seg.ends_with_scatter;
            if (!patches.empty() && !seg.ends_with_scatter) {
                prev_seg_last_ar     = patches.back();
                has_prev_seg_last_ar = true;
            } else {
                has_prev_seg_last_ar = false;
            }
        }
        if (prof) run.stats.attn_us += us_since(t_sc0);
        return true;
    }

    bool run_step_phases(StepRun& run) {
        if (!run_hook(run, run.req.hooks.before_layers_fn)) return false;
        if (can_run_single_chain_ar(run)) {
            if (!run_step_single_chain_ar(run)) return false;
        } else {
            for (uint32_t li = 0u; li < dims_.num_layers; ++li) {
                if (!run_layer(run, li)) return false;
            }
        }
        if (!run_hook(run, run.req.hooks.after_layers_fn)) return false;
        last_ffn_post_scatter_applied_ = false;
        return drain_chains(run);
    }

    // A failed step still drains what it launched (best effort, the step's own error is kept), so the next
    // step never re-patches a Host-ECB image a chain of this one still reads.
    void abandon_step(StepRun& run) {
        last_ffn_post_scatter_applied_ = false;
        if (!run.chain_pending) return;
        std::string drain_err;
        (void)backend_.wait_chain_fn(cfg_.chain_timeout_ms, &drain_err);
        run.chain_pending = false;
    }

    bool launch_chain(StepRun& run, const PatchedHostEcbChain& ch) {
        if (!backend_.launch_async_fn(ch.prepared, run.err)) return false;
        run.chain_pending = true;
        run.tpc_isa       = ch.uniform_isa;
        if (ch.warm_entry) ++run.stats.warm_entry_chains;
        return true;
    }

    // Blocks until every chain launched in this step completed (no host call when none is pending).
    bool drain_chains(StepRun& run) {
        if (!run.chain_pending) return true;
        if (!backend_.wait_chain_fn(cfg_.chain_timeout_ms, run.err)) return false;
        run.chain_pending = false;
        run.pending_rmw_images.clear();
        ++run.stats.host_drains;
        return true;
    }

    // Drain ahead of an AllReduce unless the collective orders itself behind in-flight chains. The Fast-AR
    // sum runs on the host over PCIe-mapped partials, so it always needs the producer chain finished.
    bool settle_before_allreduce(StepRun& run) {
        return (run.use_fast_ar || !run.elide_ar_drain) ? drain_chains(run) : true;
    }

    // Runs one host hook. Drains in-flight chains first unless `elide_hook_drain` is active (hooks
    // certified to submit force-ordered `compute0` work with no mid-step PDMA readback). Always
    // clears `tpc_isa` because hook chains launch kernels this engine does not track.
    template <typename HookFn, typename... Args>
    bool run_hook(StepRun& run, const HookFn& fn, Args... args) {
        if (!fn) return true;
        if (!run.elide_hook_drain && !drain_chains(run)) return false;
        const bool prof = run.req.profile_timing;
        const auto th0  = prof ? StepClock::now() : StepClock::time_point{};
        const bool ok   = fn(args..., run.err);
        if (run.elide_hook_drain) run.chain_pending = true;
        if (!ok) return false;
        if (prof) run.stats.hooks_us += us_since(th0);
        run.tpc_isa = 0ULL;
        return true;
    }

    bool run_layer(StepRun& run, uint32_t li) {
        const DirectDecodeStepHooks& hooks = run.req.hooks;
        // Optional Engram pre-block update on L1 & L14 (after L(li-1) post-FFN, before L(li) Attention).
        if (DirectDecodeTopology::is_engram_layer(li) && hooks.engram_layer_fn) {
            if (!run_hook(run, hooks.engram_layer_fn, li)) return false;
            last_ffn_post_scatter_applied_ = false;
            ++run.stats.engram_hooks_run;
        } else {
            last_ffn_post_scatter_applied_ = false;
        }
        if (!run_attention(run, li)) return false;
        if (!run_allreduce(run, li, /*is_ffn=*/false)) return false;
        // Optional MTP target hidden tap (L37, L38, L39): `ws_.x_res_va` holds exact `L(li-1).hc` once the
        // attention chain applied the previous post-FFN update and until `ffn_prep` modifies it; the hook's
        // drain guarantees the former.
        if (DirectDecodeTopology::is_target_tap_layer(li) && hooks.target_tap_fn) {
            if (!run_hook(run, hooks.target_tap_fn, li)) return false;
            ++run.stats.target_tap_hooks_run;
        }
        if (!run_ffn(run, li)) return false;
        if (!run_allreduce(run, li, /*is_ffn=*/true)) return false;
        ++run.stats.layers_executed;
        return true;
    }

    // Phase A: Host-ECB patch (< 0.2 us/layer) + Attention chain(s), with the KV-source / DSA indexer hook.
    //   - Split paged layers (L2, L8, L14, L20, L24, L28, L32, L36): the hook runs between the pre and post
    //     chains so `csa_kv_write` and `idx_emit` populate compressed KV + sparse mask before sparse attention.
    //   - Non-split layers: the hook runs behind `attn_chains[li]` on KV-source (or index-source) layers.
    bool run_attention(StepRun& run, uint32_t li) {
        DirectDecodeBucketState& bs = run.bs;
        const bool prof     = run.req.profile_timing;
        auto       seg0     = prof ? StepClock::now() : StepClock::time_point{};
        const bool is_split = (li < bs.attn_post_chains.size() && bs.attn_post_chains[li].valid);
        if (!patch_attention(run, li, is_split)) return false;
        if (!launch_chain(run, bs.attn_chains[li])) return false;

        const bool want_kv_idx_hook =
            is_split || DirectDecodeTopology::is_kv_source(li) ||
            (run.req.has_index_sources && DirectDecodeTopology::is_index_source(li));
        if (want_kv_idx_hook && run.req.hooks.kv_source_layer_fn) {
            if (!run.elide_hook_drain && !drain_chains(run)) return false;
            if (prof) run.stats.attn_us += us_since(seg0);
            if (!run_hook(run, run.req.hooks.kv_source_layer_fn, li)) return false;
            ++run.stats.kv_source_hooks_run;
            seg0 = prof ? StepClock::now() : StepClock::time_point{};
        }
        if (is_split && !launch_chain(run, bs.attn_post_chains[li])) return false;
        ++run.stats.attn_chains_run;
        if (li < 64u && (bs.mme_attn_layer_mask & (1ULL << li)) != 0ULL) ++run.stats.mme_attn_layers;
        if (!settle_before_allreduce(run)) return false;
        if (prof) run.stats.attn_us += us_since(seg0);
        return true;
    }

    bool patch_attention(StepRun& run, uint32_t li, bool is_split) {
        const DirectDecodeLayerWeights& lw  = layers_[li];
        const DirectDecodeStepRequest&  req = run.req;
        const auto tp0 = StepClock::now();
        const uint64_t win_va  = (li < req.layer_win_kv_va.size() && req.layer_win_kv_va[li] != 0ULL)
                                     ? req.layer_win_kv_va[li]
                                     : lw.win_kv_base_va;
        const uint64_t comp_va = (li < req.layer_comp_kv_va.size() && req.layer_comp_kv_va[li] != 0ULL)
                                     ? req.layer_comp_kv_va[li]
                                     : lw.comp_kv_base_va;
        if (win_va == 0ULL) {
            if (run.err != nullptr) {
                *run.err = "DirectDecodeEngine null win_va at L" + std::to_string(li) + " (DMAR guard)";
            }
            return false;
        }
        EcbPatchValues pv{};
        pv.set_va(EcbPatchTag::kWinKvAddr, win_va);
        pv.set_va(EcbPatchTag::kCompKvAddr, comp_va);
        pv.set_va(EcbPatchTag::kFinDstAddr, run.attn_tx_va);
        if (run.bs.attn_chains[li].direct_rx_patchable()) {
            fill_direct_rx_patch_values(run.pending_ffn_rx, run.ffn_tx_va, pv);
            run.pending_ffn_rx = {};
        }
        if (li < 64u && (run.bs.mme_attn_layer_mask & (1ULL << li)) != 0ULL) {
            const uint64_t pb_va = (li < req.layer_dd_attn_pb_va.size() && req.layer_dd_attn_pb_va[li] != 0ULL)
                                       ? req.layer_dd_attn_pb_va[li]
                                       : ws_.dd_mme_attn_pb_va;
            const uint64_t sl_va = (li < req.layer_dd_attn_sl_va.size() && req.layer_dd_attn_sl_va[li] != 0ULL)
                                       ? req.layer_dd_attn_sl_va[li]
                                       : ws_.dd_mme_attn_sl_va;
            const uint64_t mk_va = (li < req.layer_dd_attn_mask_va.size() && req.layer_dd_attn_mask_va[li] != 0ULL)
                                       ? req.layer_dd_attn_mask_va[li]
                                       : ws_.dd_mme_attn_mask_va;
            if (pb_va == 0ULL || sl_va == 0ULL || mk_va == 0ULL) {
                if (run.err != nullptr) {
                    *run.err = "DirectDecodeEngine null batched MME attn list/mask VA at L" + std::to_string(li);
                }
                return false;
            }
            pv.set_va(EcbPatchTag::kDdAttnGatherPbAddr, pb_va);
            pv.set_va(EcbPatchTag::kDdAttnGatherSlAddr, sl_va);
            pv.set_va(EcbPatchTag::kDdAttnMaskAddr, mk_va);
        }
        size_t n_pat = 0u;
        if (!run.bs.attn_chains[li].patch(pv, &n_pat) ||
            (is_split && !run.bs.attn_post_chains[li].patch(pv, &n_pat))) {
            if (run.err != nullptr) {
                *run.err = "DirectDecodeEngine Attention Host-ECB patch failed at L" + std::to_string(li);
            }
            return false;
        }
        run.stats.total_patches += n_pat;
        run.stats.attn_patch_us += us_since(tp0);
        return true;
    }

    static void fill_direct_rx_patch_values(const DirectDecodeDeferredRx& rx,
                                            uint64_t fallback_va,
                                            EcbPatchValues& pv) noexcept {
        if (rx.active) {
            pv.set_va(EcbPatchTag::kDirectRxSubAddr, rx.src_va);
            pv.set_va(EcbPatchTag::kDirectRxPeersAddr, rx.peer_va[0]);
            pv.set_srf(EcbPatchTag::kDirectRxFlagsSrf,
                       kHcfFlagDirectRx3p | ((rx.local_rank & 3u) << kHcfFlagLocalRankShift));
        } else {
            pv.set_va(EcbPatchTag::kDirectRxSubAddr, fallback_va);
            pv.set_va(EcbPatchTag::kDirectRxPeersAddr, fallback_va);
            pv.set_srf(EcbPatchTag::kDirectRxFlagsSrf, 0u);
        }
    }

    bool patch_direct_rx_chain(StepRun& run,
                               PatchedHostEcbChain& ch,
                               DirectDecodeDeferredRx& rx,
                               uint64_t fallback_va,
                               const char* tag) {
        if (!ch.direct_rx_patchable()) {
            rx = {};
            return true;
        }
        EcbPatchValues pv{};
        fill_direct_rx_patch_values(rx, fallback_va, pv);
        rx = {};
        size_t n_pat = 0u;
        if (!ch.patch(pv, &n_pat)) {
            if (run.err != nullptr) *run.err = std::string("DirectDecodeEngine Direct-RX Host-ECB patch failed: ") + tag;
            return false;
        }
        run.stats.total_patches += n_pat;
        return true;
    }

    bool validate_deferred_rx(const StepRun& run,
                              const DirectDecodeDeferredRx& rx,
                              uint32_t li,
                              bool is_ffn) const {
        if (!rx.active) return true;
        const uint64_t stride = run.bs.direct_rx_peer_stride_bytes;
        const bool ok = (rx.local_rank < kDirectDecodeWorldSize) &&
                        (rx.src_va != 0ULL) &&
                        (rx.peer_va[0] != 0ULL) &&
                        (stride > 0ULL) &&
                        (rx.peer_va[1] == rx.peer_va[0] + stride) &&
                        (rx.peer_va[2] == rx.peer_va[1] + stride);
        if (!ok && run.err != nullptr) {
            *run.err = "DirectDecodeEngine invalid Direct-RX peer bank geometry at L" + std::to_string(li) +
                       (is_ffn ? " ffn" : " attn") + " (expected contiguous stride=" + std::to_string(stride) + ")";
        }
        return ok;
    }

    bool can_defer_ffn_consumer(const StepRun& run, uint32_t li) const noexcept {
        if (!run.direct_rx_active) return false;
        const DirectDecodeBucketState& bs = run.bs;
        if (bs.tp4_pp_ready) return li < bs.tp4_pp_chains.size() && bs.tp4_pp_chains[li].direct_rx_patchable();
        if (bs.vmoe_a2_ready) return li < bs.vmoe_a2_chains.size() && bs.vmoe_a2_chains[li].direct_rx_patchable();
        if (bs.ep4_pp_ready) {
            const auto& chains = (bs.ep4_pp_using_fallback && bs.ep4_pp_fallback_ready)
                                     ? bs.ep4_pp_fallback_chains
                                     : bs.ep4_pp_chains;
            return li < chains.size() && chains[li].direct_rx_patchable();
        }
        if (bs.vmoe_ready) return li < bs.vmoe_chains.size() && bs.vmoe_chains[li].direct_rx_patchable();
        return li < bs.ffn_prep_chains.size() && bs.ffn_prep_chains[li].direct_rx_patchable();
    }

    // Slot index [0..2] in `post_ffn_scatter_direct_rx` for hook boundaries (L0->0, L13->1, L39->2), or -1.
    int32_t post_ffn_scatter_slot_for(uint32_t li) const noexcept {
        if (li + 1u == dims_.num_layers) return 2;
        if (DirectDecodeTopology::is_engram_layer(li + 1u)) return (li == 0u) ? 0 : 1;
        return -1;
    }

    bool can_defer_post_ffn_consumer(const StepRun& run, uint32_t li) const noexcept {
        if (!run.direct_rx_active) return false;
        const int32_t slot = post_ffn_scatter_slot_for(li);
        if (slot >= 0) {
            return run.bs.post_ffn_scatter_direct_rx[static_cast<size_t>(slot)].direct_rx_patchable();
        }
        const uint32_t next_li = li + 1u;
        return next_li < run.bs.attn_chains.size() && run.bs.attn_chains[next_li].direct_rx_patchable();
    }

    // Phases B / E: AllReduce (Direct-PCIe Fast-AR for R <= 8 when opted in, RoceKsob otherwise).
    bool run_allreduce(StepRun& run, uint32_t li, bool is_ffn) {
        const bool prof = run.req.profile_timing;
        const auto tar0 = prof ? StepClock::now() : StepClock::time_point{};
        if (run.use_fast_ar) {
            if (!fast_ar_.allreduce_bf16(run.ar_elems, cfg_.fast_ar_spin_limit, run.err,
                                         static_cast<int32_t>(li), is_ffn ? "ffn" : "attn")) {
                return false;
            }
            ++run.stats.fast_ar_calls;
        } else {
            const uint64_t src_va = is_ffn ? run.ffn_tx_va : run.attn_tx_va;
            const uint64_t dst_va = run.pingpong_comm ? src_va : ws_.comm_rx_hbm_va;
            const bool want_defer = !run.req.hooks.debug_phase_fn &&
                                    (is_ffn ? can_defer_post_ffn_consumer(run, li)
                                            : can_defer_ffn_consumer(run, li));
            if (want_defer) {
                DirectDecodeDeferredRx rx{};
                if (!roce_defer_ar_(src_va, dst_va, run.ar_elems, &rx, run.err)) return false;
                if (!validate_deferred_rx(run, rx, li, is_ffn)) return false;
                ++run.stats.roce_ksob_calls;
                if (rx.active) {
                    ++run.stats.direct_rx_ar_calls;
                    if (!is_ffn) {
                        run.pending_attn_rx = rx;
                    } else {
                        const int32_t slot = post_ffn_scatter_slot_for(li);
                        if (slot >= 0) {
                            PatchedHostEcbChain& sc = run.bs.post_ffn_scatter_direct_rx[static_cast<size_t>(slot)];
                            if (!patch_direct_rx_chain(run, sc, rx, dst_va, "post_ffn_scatter")) return false;
                            if (!launch_chain(run, sc)) return false;
                            last_ffn_post_scatter_applied_ = true;
                        } else {
                            run.pending_ffn_rx = rx;
                        }
                    }
                } else {
                    ++run.stats.roce_pl_reduce_calls;
                    run.tpc_isa = 0ULL;
                    if (!is_ffn) {
                        run.pending_attn_rx = {};
                    } else {
                        run.pending_ffn_rx             = {};
                        last_ffn_post_scatter_applied_ = false;
                    }
                }
            } else {
                if (!roce_ar_(src_va, dst_va, run.ar_elems, run.err)) return false;
                ++run.stats.roce_ksob_calls;
                ++run.stats.roce_pl_reduce_calls;
                run.tpc_isa = 0ULL; // The reduction kernel ran on TPC engines this engine does not track
                if (!is_ffn) {
                    run.pending_attn_rx = {};
                } else {
                    run.pending_ffn_rx             = {};
                    last_ffn_post_scatter_applied_ = false;
                }
            }
        }
        if (prof) run.stats.ar_us += us_since(tar0);
        if (li == 0u && run.req.hooks.debug_phase_fn) {
            if (!drain_chains(run)) return false; // The oracle reads device buffers over PDMA
            const uint64_t dbg_va = run.pingpong_comm ? (is_ffn ? run.ffn_tx_va : run.attn_tx_va) : run.comm_rx_va;
            run.req.hooks.debug_phase_fn(li, is_ffn ? "ffn_ar" : "attn_ar", dbg_va, run.ar_elems);
        }
        return true;
    }

    // Phases C + D: unbroken `ffn_prep` + route tile counts, then Host-ECB patch (< 10 us) and exact-K
    // 45 MiB SRAM RMW-MoE launch on force-ordered compute0 while the card finishes `shared_down`.
    bool run_ffn(StepRun& run, uint32_t li) {
        const bool prof = run.req.profile_timing;
        const auto tm0  = prof ? StepClock::now() : StepClock::time_point{};
        if (run.bs.tp4_pp_ready) {
            if (!run_ffn_tp4_pingpong(run, li)) return false;
        } else if (run.bs.vmoe_a2_ready) {
            if (!run_ffn_vmoe_a2(run, li)) return false;
        } else if (run.bs.ep4_pp_ready) {
            if (!run_ffn_ep4_pingpong(run, li)) return false;
        } else if (run.bs.vmoe_ready) {
            if (!run_ffn_vmoe(run, li)) return false;
        } else {
            RouteTiles tiles{};
            if (!run_route(run, li, tiles)) return false;
            uint32_t routed = 0u;
            for (const RouteSetTiles& t : tiles) routed += t.total();
            note_route_tiles(run.stats, routed);
            if (!dispatch_rmw_moe_for_layer(run, li, tiles)) return false;
        }
        if (!settle_before_allreduce(run)) return false;
        if (prof) run.stats.moe_us += us_since(tm0);
        return true;
    }

    // Phases C + D as ONE unbroken TP4 SRAM Ping-Pong + Device QMAN chain per layer (0 drains, 0 route reads).
    bool run_ffn_tp4_pingpong(StepRun& run, uint32_t li) {
        if (!patch_direct_rx_chain(run, run.bs.tp4_pp_chains[li], run.pending_attn_rx, run.attn_tx_va, "tp4_pp")) {
            return false;
        }
        if (!launch_chain(run, run.bs.tp4_pp_chains[li])) return false;
        ++run.stats.ffn_prep_chains_run;
        ++run.stats.tp4_pp_layers;
        return true;
    }

    // Phases C + D as ONE unbroken EP4 SRAM Ping-Pong + Device QMAN chain per layer (0 drains, 0 route reads).
    bool run_ffn_ep4_pingpong(StepRun& run, uint32_t li) {
        auto& chains = (run.bs.ep4_pp_using_fallback && run.bs.ep4_pp_fallback_ready)
                           ? run.bs.ep4_pp_fallback_chains
                           : run.bs.ep4_pp_chains;
        if (!patch_direct_rx_chain(run, chains[li], run.pending_attn_rx, run.attn_tx_va, "ep4_pp")) {
            return false;
        }
        if (!launch_chain(run, chains[li])) return false;
        ++run.stats.ffn_prep_chains_run;
        ++run.stats.ep4_pp_layers;
        return true;
    }

    // Phases C + D as ONE unbroken 3-VPU-op VMoE A2 split two-ELF chain per layer (0 drains, 0 route reads).
    bool run_ffn_vmoe_a2(StepRun& run, uint32_t li) {
        if (!patch_direct_rx_chain(run, run.bs.vmoe_a2_chains[li], run.pending_attn_rx, run.attn_tx_va, "vmoe_a2")) {
            return false;
        }
        if (!launch_chain(run, run.bs.vmoe_a2_chains[li])) return false;
        ++run.stats.ffn_prep_chains_run;
        ++run.stats.vmoe_a2_layers;
        return true;
    }

    // Phases C + D as ONE launch: the FFN stage, the on-card expert plan and both Vector-MoE modes. The host
    // learns no route (the card indexes the experts itself) and touches nothing until the AllReduce.
    bool run_ffn_vmoe(StepRun& run, uint32_t li) {
        if (!patch_direct_rx_chain(run, run.bs.vmoe_chains[li], run.pending_attn_rx, run.attn_tx_va, "vmoe")) {
            return false;
        }
        if (!launch_chain(run, run.bs.vmoe_chains[li])) return false;
        ++run.stats.ffn_prep_chains_run;
        ++run.stats.vmoe_layers;
        return true;
    }

    // One layer's routed tile count into the step's min / max / sum (the `[PROF_DD]` per-expert cost split).
    static void note_route_tiles(DirectDecodeStepStats& st, uint32_t tiles) noexcept {
        st.n_used_min = (st.route_reads == 0u) ? tiles : std::min(st.n_used_min, tiles);
        st.n_used_max = std::max(st.n_used_max, tiles);
        st.n_used_sum += tiles;
        ++st.route_reads;
    }

    // Launches `ffn_prep` and returns the route tile counts of every route set: a PCIe mailbox spin when opted
    // in (zero drain, one set only), else a drain plus the HBM route read (PDMA D2H, the DMAR-safe default).
    bool run_route(StepRun& run, uint32_t li, RouteTiles& tiles) {
        DirectDecodeBucketState& bs = run.bs;
        const bool mailbox = uses_pcie_route_mailbox();
        if (mailbox) {
            store_mailbox_u32(ws_.host_n_used_ptr, kDirectDecodePendingNUsed);
            if (ws_.host_n_used_c32_ptr != nullptr) {
                store_mailbox_u32(ws_.host_n_used_c32_ptr, 0u);
            }
            if (ws_.host_route_abi_ptr != nullptr) {
                store_mailbox_u32(ws_.host_route_abi_ptr, 0u); // Every launch must publish its own tag
            }
        }
        if (!patch_direct_rx_chain(run, bs.ffn_prep_chains[li], run.pending_attn_rx, run.attn_tx_va, "ffn_prep")) {
            return false;
        }
        if (!launch_chain(run, bs.ffn_prep_chains[li])) return false;
        ++run.stats.ffn_prep_chains_run;

        DirectDecodeBackend::RoutePublish pub{};
        if (mailbox) {
            if (!spin_wait_n_used(ws_.host_n_used_ptr, pub.n_cap8, run.err)) return false;
            if (bs.two_tier_route) {
                pub.n_cap32 = load_mailbox_u32(ws_.host_n_used_c32_ptr);
                pub.abi_tag = load_mailbox_u32(ws_.host_route_abi_ptr);
            }
        } else {
            if (!drain_chains(run)) return false;
            DirectDecodeBackend::RouteReadRequest rq{};
            rq.two_tier       = bs.two_tier_route;
            rq.need_host_eids = bs.use_per_expert_fp4;
            rq.sets           = dims_.route_sets();
            if (!backend_.read_route_meta_fn(rq, pub, run.err)) return false;
        }
        for (uint32_t set = 0u; set < dims_.route_sets(); ++set) {
            const DirectDecodeBackend::RouteSetCounts counts = pub.set(set);
            if (!check_route_publish(run, li, set, counts)) return false;
            tiles[set] = RouteSetTiles{counts.n_cap8, bs.two_tier_route ? counts.n_cap32 : 0u};
        }
        return true;
    }

    // A refused launch, a count beyond its tile table, or a 2-tier bucket served by a route kernel ELF that
    // predates the tier split (no ABI tag: its second word is `total_rows`, not a tile count) is a hard fault.
    bool check_route_publish(const StepRun& run, uint32_t li, uint32_t set,
                             const DirectDecodeBackend::RouteSetCounts& pub) const {
        const bool two_tier = run.bs.two_tier_route;
        const char* why     = nullptr;
        if (static_cast<int32_t>(pub.n_cap8) < 0) {
            why = "refused its launch (-2 invalid launch, -3 tile table overflow)";
        } else if (two_tier && pub.abi_tag != kDirectDecodeRouteAbiTwoTier) {
            why = "ELF predates the 2-tier route (rebuild banz_dsv4_dec_route_rmw_i32)";
        } else if (pub.n_cap8 > kDirectDecodeMaxM8Slots || (two_tier && pub.n_cap32 > kDirectDecodeMaxM32Slots)) {
            why = "published out-of-range tile counts";
        }
        if (why == nullptr) return true;
        if (run.err != nullptr) {
            *run.err = std::string("DirectDecodeEngine route_rmw_i32 ") + why +
                       " (n_cap8=" + std::to_string(static_cast<int32_t>(pub.n_cap8)) +
                       ", n_cap32=" + std::to_string(static_cast<int32_t>(pub.n_cap32)) +
                       ") at L" + std::to_string(li) + " route set " + std::to_string(set);
        }
        return false;
    }

    static void store_mailbox_u32(volatile uint32_t* ptr, uint32_t val) noexcept {
#if defined(__GNUC__) || defined(__clang__)
        __atomic_store_n(ptr, val, __ATOMIC_RELEASE);
#else
        *ptr = val;
        std::atomic_thread_fence(std::memory_order_release);
#endif
    }

    static uint32_t load_mailbox_u32(const volatile uint32_t* ptr) noexcept {
#if defined(__GNUC__) || defined(__clang__)
        return __atomic_load_n(ptr, __ATOMIC_ACQUIRE);
#else
        const uint32_t v = *ptr;
        std::atomic_thread_fence(std::memory_order_acquire);
        return v;
#endif
    }

    bool spin_wait_n_used(const volatile uint32_t* ptr, uint32_t& out_val, std::string* err) const noexcept {
        uint64_t spins = 0u;
        const auto t_start = std::chrono::steady_clock::now();
        const double max_wait_ms = (cfg_.fast_ar_spin_limit < 1000000ULL) ? 50.0 : 15000.0;
        while (true) {
            const uint32_t v = load_mailbox_u32(ptr);
            if (v != kDirectDecodePendingNUsed) {
                out_val = v;
                return true;
            }
            if (((++spins & 4095ULL) == 0ULL)) {
                const double el_ms =
                    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_start).count();
                if (el_ms >= max_wait_ms) {
                    if (err != nullptr) *err = "DirectDecodeEngine timed out spinning on host_n_used PCIe mailbox";
                    return false;
                }
            }
            if (cfg_.fast_ar_spin_limit < 1000000ULL && spins > cfg_.fast_ar_spin_limit) {
                if (err != nullptr) *err = "DirectDecodeEngine timed out spinning on host_n_used PCIe mailbox";
                return false;
            }
            direct_cpu_relax();
        }
    }

    bool scan_patch_sites(const ::ge::CompiledChainImages& compiled, EcbPatchTable& pt, std::string* err) const {
        if (!compiled.tpc_img.empty() &&
            !detail_ecb::scan_ecb_image_for_patches(
                compiled.tpc_img, compiled.tpc_stat_chunks, compiled.tpc_eng_off_chunks,
                backend_.num_tpc, compiled.tpc_single_static, /*is_mme=*/false, pt.tpc_sites, err,
                /*has_dyn_hbm_qman=*/compiled.dyn_hbm_tpc_count > 0u)) {
            return false;
        }
        if (!compiled.mme_img.empty() &&
            !detail_ecb::scan_ecb_image_for_patches(
                compiled.mme_img, compiled.mme_stat_chunks, compiled.mme_eng_off_chunks,
                backend_.num_mme, compiled.mme_single_static, /*is_mme=*/true, pt.mme_sites, err,
                /*has_dyn_hbm_qman=*/compiled.dyn_hbm_qman_count > 0u)) {
            return false;
        }
        return true;
    }

    void release_hbm_chain(PatchedHostEcbChain& ch) noexcept {
        if (backend_.free_hbm_chain_fn &&
            (ch.prepared.mme_scal_buf != nullptr || ch.prepared.mme_slab_block.valid() ||
             ch.prepared.tpc_scal_buf != nullptr || ch.prepared.tpc_slab_block.valid())) {
            backend_.free_hbm_chain_fn(ch.prepared);
        }
    }

    // Copies one compiled chain image into the PCIe-mapped Host-ECB arena.
    bool stage_host_ecb(const std::vector<uint8_t>& img, const char* kind, HostEcbSlice& out, std::string* err) {
        out = host_ecb_.alloc(img.size());
        if (out.valid()) {
            std::memcpy(out.host_ptr, img.data(), img.size());
            return true;
        }
        if (err != nullptr) {
            *err = std::string("HostEcbArena exhausted staging ") + kind + " chain image (req=" +
                   std::to_string(img.size()) + " used=" + std::to_string(host_ecb_.used_bytes()) +
                   " cap=" + std::to_string(host_ecb_.capacity_bytes()) +
                   " slabs=" + std::to_string(host_ecb_.slab_count()) + ")";
        }
        return false;
    }

    bool stage_chain_images(const ::ge::CompiledChainImages& compiled, PatchedHostEcbChain& ch, std::string* err) {
        if (!compiled.tpc_img.empty()) {
            if (compiled.dyn_hbm_tpc_count > 0u || compiled.tpc_rw_qman_hbm_va != 0ULL) {
                if (!backend_.stage_hbm_tpc_fn) {
                    if (err != nullptr) {
                        *err = "DirectDecodeEngine: kChainOpDynHbmTpcTrigger requires stage_hbm_tpc_fn "
                               "(TPC image must reside in hbm_shared, not HostEcbArena)";
                    }
                    return false;
                }
                ch.tpc_host_ptr                = nullptr;
                ch.prepared.tpc_stat_chunks    = compiled.tpc_stat_chunks;
                ch.prepared.tpc_eng_off_chunks = compiled.tpc_eng_off_chunks;
                ch.prepared.tpc_single_static  = compiled.tpc_single_static;
                ch.prepared.tpc_image_bytes    = static_cast<uint32_t>(compiled.tpc_img.size());
                if (!backend_.stage_hbm_tpc_fn(compiled.tpc_img, ch.prepared, err)) {
                    return false;
                }
                if (!::ge::validate_dyn_hbm_qman_pair(ch.prepared.tpc_exec_dev_va,
                                                      ch.prepared.tpc_rw_qman_hbm_va, err)) {
                    release_hbm_chain(ch);
                    return false;
                }
                ch.patches.tpc_sites.clear(); // HBM-staged TPC ECB is immutable / never host-patched
            } else {
                HostEcbSlice s{};
                if (!stage_host_ecb(compiled.tpc_img, "TPC", s, err)) return false;
                ch.tpc_host_ptr                = s.host_ptr;
                ch.prepared.tpc_exec_dev_va    = s.dev_va;
                ch.prepared.tpc_dyn_core_addr  = s.core_addr;
                ch.prepared.tpc_stat_chunks    = compiled.tpc_stat_chunks;
                ch.prepared.tpc_eng_off_chunks = compiled.tpc_eng_off_chunks;
                ch.prepared.tpc_single_static  = compiled.tpc_single_static;
                ch.prepared.tpc_image_bytes    = static_cast<uint32_t>(compiled.tpc_img.size());
            }
        }
        if (!compiled.mme_img.empty()) {
            if (compiled.dyn_hbm_qman_count > 0u || compiled.mme_rw_qman_hbm_va != 0ULL) {
                if (!backend_.stage_hbm_mme_fn) {
                    release_hbm_chain(ch);
                    if (err != nullptr) {
                        *err = "DirectDecodeEngine: kDynHbmQmanMme requires stage_hbm_mme_fn "
                               "(MME image must reside in hbm_shared, not HostEcbArena)";
                    }
                    return false;
                }
                ch.mme_host_ptr                = nullptr;
                ch.prepared.mme_stat_chunks    = compiled.mme_stat_chunks;
                ch.prepared.mme_eng_off_chunks = compiled.mme_eng_off_chunks;
                ch.prepared.mme_single_static  = compiled.mme_single_static;
                ch.prepared.mme_image_bytes    = static_cast<uint32_t>(compiled.mme_img.size());
                if (!backend_.stage_hbm_mme_fn(compiled.mme_img, ch.prepared, err)) {
                    release_hbm_chain(ch);
                    return false;
                }
                if (!::ge::validate_dyn_hbm_qman_pair(ch.prepared.mme_exec_dev_va,
                                                      ch.prepared.mme_rw_qman_hbm_va, err)) {
                    release_hbm_chain(ch);
                    return false;
                }
                ch.patches.mme_sites.clear(); // HBM-staged MME ECB is immutable / never host-patched
            } else {
                HostEcbSlice s{};
                if (!stage_host_ecb(compiled.mme_img, "MME", s, err)) {
                    release_hbm_chain(ch);
                    return false;
                }
                ch.mme_host_ptr                = s.host_ptr;
                ch.prepared.mme_exec_dev_va    = s.dev_va;
                ch.prepared.mme_dyn_core_addr  = s.core_addr;
                ch.prepared.mme_stat_chunks    = compiled.mme_stat_chunks;
                ch.prepared.mme_eng_off_chunks = compiled.mme_eng_off_chunks;
                ch.prepared.mme_single_static  = compiled.mme_single_static;
                ch.prepared.mme_image_bytes    = static_cast<uint32_t>(compiled.mme_img.size());
            }
        }
        return true;
    }

    // Compiles `ops` into one Host-ECB chain. `cold_entry` invalidates each TPC engine's I-cache on its first
    // op, which is required whenever the engine cannot prove what that engine ran last; a warm entry is only
    // accepted for a chain whose every TPC engine starts and ends on one kernel (`uniform_isa`), and is only
    // launched behind a chain with the same `uniform_isa`.
    bool compile_and_stage_chain(const std::vector<::ge::ChainOpSpec>& ops,
                                 PatchedHostEcbChain& out,
                                 std::string* err,
                                 bool cold_entry = true,
                                 uint64_t mme_rw_qman_hbm_va = 0ULL,
                                 uint64_t tpc_rw_qman_hbm_va = 0ULL) {
        const uint64_t uniform_isa = detail_dag::chain_uniform_tpc_isa(ops, backend_.num_tpc);
        if (!cold_entry && uniform_isa == 0ULL) {
            if (err != nullptr) {
                *err = "DirectDecodeEngine refuses a warm-entry chain that mixes kernels or skips a TPC engine";
            }
            return false;
        }
        ::ge::ChainBuildOptions opts{};
        opts.use_tpc_auto_signal           = true;
        opts.enable_shadow_preload         = true;
        opts.omit_mme_qman_delay           = true;
        opts.in_chain_sob_reset            = true;
        opts.initial_cold_icache           = cold_entry;
        opts.enable_tpc_shadow_preload_fix = true;
        opts.enable_mme_hw_autosignal      = true;
        opts.enable_qman_compaction        = true;
        opts.enable_qman_delta_compaction  = false; // Keep explicit tensor/MME base packets for O(1) patching
        opts.enable_smart_cache_inv        = cfg_.smart_cache_inv;
        opts.mme_rw_qman_hbm_va            = mme_rw_qman_hbm_va;
        opts.tpc_rw_qman_hbm_va            = tpc_rw_qman_hbm_va;

        ::ge::CompiledChainImages compiled{};
        if (!backend_.compile_fn(ops, opts, compiled, err)) return false;

        PatchedHostEcbChain ch{};
        if (!scan_patch_sites(compiled, ch.patches, err)) return false;
        ch.op_count      = compiled.op_count;
        ch.tpc_op_count  = compiled.tpc_op_count;
        ch.mme_op_count  = compiled.mme_op_count;
        ch.barrier_count = compiled.barrier_count;
        ch.uniform_isa   = uniform_isa;
        ch.warm_entry    = !cold_entry;

        ch.prepared.owner_scal         = backend_.owner_scal;
        ch.prepared.owner_instance_id  = backend_.owner_instance_id;
        ch.prepared.kernel_epoch       = backend_.kernel_epoch;
        ch.prepared.op_count           = compiled.op_count;
        ch.prepared.tpc_op_count       = compiled.tpc_op_count;
        ch.prepared.mme_op_count       = compiled.mme_op_count;
        ch.prepared.barrier_count      = compiled.barrier_count;
        ch.prepared.dyn_hbm_qman_count = compiled.dyn_hbm_qman_count;
        ch.prepared.mme_rw_qman_hbm_va = compiled.mme_rw_qman_hbm_va;
        ch.prepared.dyn_hbm_tpc_count  = compiled.dyn_hbm_tpc_count;
        ch.prepared.tpc_rw_qman_hbm_va = compiled.tpc_rw_qman_hbm_va;
        ch.prepared.in_chain_sob_reset = compiled.in_chain_sob_reset;
        ch.prepared.used_sobs          = compiled.used_sobs;
        if (!stage_chain_images(compiled, ch, err)) return false;

        bool has_sub = false, has_peers = false, has_flags = false;
        for (const EcbPatchSite& s : ch.patches.tpc_sites) {
            if (s.tag == EcbPatchTag::kDirectRxSubAddr) has_sub = true;
            else if (s.tag == EcbPatchTag::kDirectRxPeersAddr) has_peers = true;
            else if (s.tag == EcbPatchTag::kDirectRxFlagsSrf) has_flags = true;
        }
        ch.has_direct_rx_sites = (ch.tpc_mutable_ptr() != nullptr) && has_sub && has_peers && has_flags;

        ch.valid = ch.prepared.valid();
        out      = std::move(ch);
        return out.valid;
    }

    bool prepare_bucket(uint32_t rows, const DirectDecodeMmeBank& mb, std::string* err) {
        auto bs  = std::make_unique<DirectDecodeBucketState>();
        bs->rows                        = rows;
        bs->direct_rx_peer_stride_bytes = detail_dag::dd_direct_rx_peer_stride(cfg_, rows, dims_);

        const bool vmoe_bucket = (cfg_.inline_vmoe || cfg_.vmoe_a2) && rows <= detail_dag::kDdVmoeMaxRows;
        if (!DirectDecodeAttnSramLayout::build(backend_.sram_base, backend_.sram_bytes, rows, dims_,
                                               bs->attn_sram, err, /*with_ffn_x_q32=*/vmoe_bucket)) {
            return false;
        }
        const uint32_t cap_max = (rows >= kDirectDecodeTwoTierMinRows) ? kDirectDecodeCapLarge
                                                                       : kDirectDecodeCapSmall;
        if (!DirectDecodeRmwSramLayout::build(backend_.sram_base, backend_.sram_bytes, cap_max, dims_,
                                              bs->rmw_sram, err)) {
            return false;
        }
        if (!resolve_route_mode(*bs, mb, err)) return false;
        if (!stage_layer_chains(*bs, mb, err)) return false;
        if (!stage_rmw_chains(*bs, mb, err)) return false;

        // 1-op fallback for `n_used == 0` (Mode 2 epilogue with sc_slot = -1)
        const auto zero_ops = detail_dag::build_zero_expert_send_ops(rows, dims_, bs->rmw_sram, kernels_, ws_,
                                                                     adds_shared_expert());
        if (!compile_and_stage_chain(zero_ops, bs->zero_expert_send, err)) return false;

        // 3x 1-op Direct-RX post-FFN scatter chains (L0, L13, L39) so zero images are reused within a step.
        if (bs->direct_rx_peer_stride_bytes > 0ULL) {
            const auto sc_ops = detail_dag::build_post_ffn_scatter_direct_rx_ops(
                rows, dims_, cfg_, kernels_, ws_, bs->direct_rx_peer_stride_bytes);
            for (size_t s = 0u; s < bs->post_ffn_scatter_direct_rx.size(); ++s) {
                if (!compile_and_stage_chain(sc_ops, bs->post_ffn_scatter_direct_rx[s], err)) return false;
            }
        }

        bs->ready      = true;
        buckets_[rows] = std::move(bs);
        return true;
    }

    // When TP4-sharded (`shared_tp_sharded`), every rank computes 1/4 of the shared expert and adds it
    // before the existing FFN AllReduce (0 extra AllReduce). Otherwise replicated Rank 0 adds it once.
    bool adds_shared_expert() const noexcept { return dims_.shared_tp_sharded || (rank_ == 0u); }

    // Ranks 1..3 skip the replicated shared expert unless bisect disables it; TP4-sharded runs on all ranks.
    bool runs_shared_expert() const noexcept { return adds_shared_expert() || !cfg_.shared_rank0_only; }

    // One bucket's share of `attach_vmoe`: its MME bank, enough scratch for its rows, then its 40 chains.
    bool attach_vmoe_bucket(DirectDecodeBucketState& bs, const DirectDecodeVmoeBinding& b, std::string* err) {
        auto fail = [err](std::string why) {
            if (err != nullptr) *err = std::move(why);
            return false;
        };
        const auto mit = mme_banks_.find(bs.rows);
        if (mit == mme_banks_.end()) return fail("vmoe: no MME bank for bucket " + std::to_string(bs.rows));
        if (b.scratch_va == 0ULL ||
            b.scratch_bytes < detail_dag::dd_vmoe_scratch_bytes(b.layout, bs.rows, dims_.topk)) {
            return fail("vmoe: scratch slab too small for the " + std::to_string(bs.rows) + " row bucket");
        }
        return stage_vmoe_chains(bs, mit->second, b, err);
    }

    // Compiles the inline Vector-MoE chains of one bucket; the bucket only switches over once all 40 staged.
    bool stage_vmoe_chains(DirectDecodeBucketState& bs, const DirectDecodeMmeBank& mb,
                           const DirectDecodeVmoeBinding& b, std::string* err) {
        const bool     use_fast_ar = uses_pcie_fast_ar(bs.rows);
        const bool     pp_comm     = (!use_fast_ar && bs.direct_rx_peer_stride_bytes > 0ULL);
        const uint64_t comm_rx_va  = use_fast_ar ? fast_ar_.recv_dev_va
                                                 : (pp_comm ? ws_.comm_tx_hbm_va : ws_.comm_rx_hbm_va);
        const uint64_t comm_tx_va  = use_fast_ar ? fast_ar_.send_dev_va
                                                 : (pp_comm ? ws_.comm_rx_hbm_va : ws_.comm_tx_hbm_va);
        std::vector<PatchedHostEcbChain> chains(dims_.num_layers);
        for (uint32_t li = 0u; li < dims_.num_layers; ++li) {
            const auto ops = detail_dag::build_ffn_vmoe_chain_ops(
                bs.rows, rank_, dims_, cfg_, bs.attn_sram, bs.rmw_sram, kernels_, mb, layers_[li], ws_, b,
                b.layers[li], comm_rx_va, comm_tx_va, runs_shared_expert(), adds_shared_expert(),
                backend_.num_tpc);
            if (ops.empty()) {
                if (err != nullptr) {
                    *err = "DirectDecodeEngine vmoe: the FFN stage cannot write act_quant rows (needs "
                           "banz_dsv4_hc_norm_q32_bf16, ffn_x_scale as plane 1 of ffn_x_fp8, and the flag on "
                           "when the bucket was prepared)";
                }
                return false;
            }
            if (!compile_and_stage_chain(ops, chains[li], err)) return false;
        }
        bs.vmoe_chains = std::move(chains);
        bs.vmoe_ready  = true;
        return true;
    }

    bool stage_tp4_pingpong_chains(DirectDecodeBucketState& bs,
                                   const DirectDecodeTp4PingPongBinding& b,
                                   std::string* err) {
        const auto mit = mme_banks_.find(bs.rows);
        if (mit == mme_banks_.end()) {
            if (err != nullptr) *err = "tp4_pingpong: no MME bank for bucket " + std::to_string(bs.rows);
            return false;
        }
        const bool     use_fast_ar = uses_pcie_fast_ar(bs.rows);
        const bool     pp_comm     = (!use_fast_ar && bs.direct_rx_peer_stride_bytes > 0ULL);
        const uint64_t comm_rx_va  = use_fast_ar ? fast_ar_.recv_dev_va
                                                 : (pp_comm ? ws_.comm_tx_hbm_va : ws_.comm_rx_hbm_va);
        const uint64_t comm_tx_va  = use_fast_ar ? fast_ar_.send_dev_va
                                                 : (pp_comm ? ws_.comm_rx_hbm_va : ws_.comm_tx_hbm_va);
        std::vector<PatchedHostEcbChain> chains(dims_.num_layers);
        for (uint32_t li = 0u; li < dims_.num_layers; ++li) {
            const auto ops = detail_dag::build_ffn_tp4_pingpong_chain_ops(
                bs.rows, rank_, dims_, cfg_, bs.attn_sram, kernels_, mit->second, layers_[li], ws_, b,
                comm_rx_va, comm_tx_va, runs_shared_expert(), adds_shared_expert());
            if (ops.empty()) {
                for (uint32_t k = 0u; k < li; ++k) release_hbm_chain(chains[k]);
                if (err != nullptr) {
                    *err = "tp4_pingpong: failed to build chain ops at L" + std::to_string(li);
                }
                return false;
            }
            if (!compile_and_stage_chain(ops, chains[li], err, /*cold_entry=*/true, b.ws.qman_hbm_va)) {
                for (uint32_t k = 0u; k < li; ++k) release_hbm_chain(chains[k]);
                return false;
            }
        }
        bs.tp4_pp_chains = std::move(chains);
        bs.tp4_pp_ready  = true;
        return true;
    }

    bool stage_ep4_pingpong_chains_into(DirectDecodeBucketState& bs,
                                        const DirectDecodeEp4PingPongBinding& b,
                                        std::vector<PatchedHostEcbChain>& dst_chains,
                                        std::string* err) {
        const auto mit = mme_banks_.find(bs.rows);
        if (mit == mme_banks_.end()) {
            if (err != nullptr) *err = "ep4_pingpong: no MME bank for bucket " + std::to_string(bs.rows);
            return false;
        }
        const bool     use_fast_ar = uses_pcie_fast_ar(bs.rows);
        const bool     pp_comm     = (!use_fast_ar && bs.direct_rx_peer_stride_bytes > 0ULL);
        const uint64_t comm_rx_va  = use_fast_ar ? fast_ar_.recv_dev_va
                                                 : (pp_comm ? ws_.comm_tx_hbm_va : ws_.comm_rx_hbm_va);
        const uint64_t comm_tx_va  = use_fast_ar ? fast_ar_.send_dev_va
                                                 : (pp_comm ? ws_.comm_rx_hbm_va : ws_.comm_tx_hbm_va);
        // When `dynamic_skip` stages TPC ECB in immutable hbm_shared, omit Direct-RX sentinels in FFN Op 0
        // so `attn_ar` cleanly falls back to standard AR into `comm_tx_hbm_va` while all 40 `ffn_ar`s still
        // run Direct-RX into Host-ECB `attn_chains` / `post_ffn_scatter_direct_rx`!
        DirectDecodeConfig eff_cfg = cfg_;
        if (b.plan.dynamic_skip) eff_cfg.direct_rx_ar = false;
        std::vector<PatchedHostEcbChain> chains(dims_.num_layers);
        for (uint32_t li = 0u; li < dims_.num_layers; ++li) {
            std::string berr;
            const auto ops = detail_dag::build_ffn_ep4_pingpong_chain_ops(
                bs.rows, rank_, dims_, eff_cfg, bs.attn_sram, kernels_, mit->second, layers_[li], ws_, b,
                comm_rx_va, comm_tx_va, runs_shared_expert(), adds_shared_expert(), &berr);
            if (ops.empty()) {
                for (uint32_t k = 0u; k < li; ++k) release_hbm_chain(chains[k]);
                if (err != nullptr) {
                    *err = berr.empty() ? ("ep4_pingpong: failed to build chain ops at L" + std::to_string(li))
                                        : ("ep4_pingpong: L" + std::to_string(li) + ": " + berr);
                }
                return false;
            }
            const uint64_t tpc_qman_va = b.plan.dynamic_skip ? b.ws.qman_hbm_va : 0ULL;
            if (!compile_and_stage_chain(ops, chains[li], err, /*cold_entry=*/true, b.ws.qman_hbm_va, tpc_qman_va)) {
                for (uint32_t k = 0u; k < li; ++k) release_hbm_chain(chains[k]);
                return false;
            }
        }
        dst_chains = std::move(chains);
        return true;
    }

    bool stage_ep4_pingpong_chains(DirectDecodeBucketState& bs,
                                   const DirectDecodeEp4PingPongBinding& b,
                                   std::string* err) {
        if (!stage_ep4_pingpong_chains_into(bs, b, bs.ep4_pp_chains, err)) return false;
        bs.ep4_pp_ready = true;
        return true;
    }

    bool stage_single_chain_ar_bucket(DirectDecodeBucketState& bs,
                                      const DirectDecodeSingleChainArBinding& bind,
                                      std::string* err) {
        const auto mit = mme_banks_.find(bs.rows);
        if (mit == mme_banks_.end()) {
            if (err != nullptr) *err = "single_chain_ar: no MME bank for bucket " + std::to_string(bs.rows);
            return false;
        }
        const DirectDecodeMmeBank& mb          = mit->second;
        const DirectDecodeEp4PingPongBinding& pp = bs.ep4_pp_binding;
        const bool direct_rx_mode =
            cfg_.direct_rx_ar && (bs.direct_rx_peer_stride_bytes > 0ULL) &&
            (bind.small_rx_peer_stride_bytes == bs.direct_rx_peer_stride_bytes);
        if (!direct_rx_mode && !bind.bf16_reduce_kernel.valid()) {
            if (err != nullptr) {
                *err = "single_chain_ar: requires Direct-RX (BANZ_DSV41_DD_DIRECT_RX_AR=1) or resident bf16_reduce_kernel";
            }
            return false;
        }

        const uint64_t attn_tx_va  = ws_.comm_tx_hbm_va;
        const uint64_t ffn_tx_va   = direct_rx_mode ? ws_.comm_rx_hbm_va : ws_.comm_tx_hbm_va;
        const uint64_t attn_rx_va  = ws_.comm_rx_hbm_va;
        const uint64_t ffn_rx_va   = direct_rx_mode ? ws_.comm_tx_hbm_va : ws_.comm_rx_hbm_va;
        const uint32_t ar_elems    = bs.rows * dims_.hidden_size;

        DirectDecodeConfig eff_cfg = cfg_;
        eff_cfg.direct_rx_ar       = direct_rx_mode;

        const bool paged_mode = bs.paged_attn_attached && bs.paged_attn_layers.size() == dims_.num_layers;
        std::vector<bool> split_mask(dims_.num_layers, false);
        if (paged_mode) {
            for (uint32_t li = 0u; li < dims_.num_layers; ++li) {
                split_mask[li] = bs.paged_attn_layers[li].split_for_idx;
            }
        }
        uint32_t max_layers = std::max(1u, std::min(cfg_.single_chain_max_layers, bind.max_layers_per_chain));
        if (bind.min_fifo_usable_credits > 0u) {
            // Each layer emits 2 ARs (attn_ar + ffn_ar); cap per-chain layers so no mega-chain batch
            // ever requests more doorbells than a single NIC DB FIFO credit window holds.
            const uint32_t fifo_layer_cap = std::max(1u, bind.min_fifo_usable_credits / 2u);
            max_layers = std::min(max_layers, fifo_layer_cap);
        }
        const auto planned_segs = detail_single_chain::plan_single_chain_segments(
            dims_.num_layers, bind.has_engram, bind.has_kv_sources, bind.has_index_sources, bind.has_target_taps,
            paged_mode, split_mask, direct_rx_mode, max_layers);
        if (planned_segs.empty()) {
            if (err != nullptr) *err = "single_chain_ar: segment planner produced 0 segments";
            return false;
        }

        detach_single_chain_ar_bucket(bs);
        SingleChainBucketPlan plan{};
        plan.rows                 = bs.rows;
        plan.direct_rx_mode       = direct_rx_mode;
        plan.has_engram           = bind.has_engram;
        plan.has_kv_sources       = bind.has_kv_sources;
        plan.has_index_sources    = bind.has_index_sources;
        plan.has_target_taps      = bind.has_target_taps;
        plan.paged_attn_mode      = paged_mode;
        plan.max_layers_per_chain = max_layers;
        plan.prepare_batch_fn     = bind.prepare_batch_fn;
        plan.commit_target_fn     = bind.commit_target_fn;
        plan.abort_collective_fn  = bind.abort_collective_fn;
        plan.segments.reserve(planned_segs.size());

        auto cleanup_plan = [&]() noexcept {
            for (auto& seg : plan.segments) release_hbm_chain(seg.chain);
            plan.segments.clear();
        };

        for (const auto& ps : planned_segs) {
            SingleChainCompiledSegment seg{};
            seg.pre_hooks         = ps.pre_hooks;
            seg.steps             = ps.steps;
            seg.direct_rx_mode    = direct_rx_mode;
            seg.consumes_prev_ar  = ps.consumes_prev_ar;
            seg.ends_with_scatter = ps.ends_with_scatter;
            seg.mme_uses_baked_kv = !paged_mode;

            std::vector<::ge::ChainOpSpec>         seg_ops;
            std::vector<::ge::RoceInChainArOpSpec> ar_specs;
            ar_specs.reserve(kDdSingleChainMaxArsPerStep);
            seg_ops.reserve(ps.steps.size() * 32u);

            uint32_t last_prod_wait_mask = 0u;
            bool     has_prior_in_seg_ar = false;
            uint32_t last_ar_slot        = 0u;
            uint64_t last_ar_src_va      = ffn_tx_va;
            bool     seg_has_ep4_mme     = false;

            for (size_t si = 0u; si < ps.steps.size(); ++si) {
                const SingleChainStepEntry& st = ps.steps[si];
                const bool next_is_ar =
                    (si + 1u < ps.steps.size()) &&
                    (ps.steps[si + 1u].kind == SingleChainStepKind::kAttnAr ||
                     ps.steps[si + 1u].kind == SingleChainStepKind::kFfnAr);

                if (st.kind == SingleChainStepKind::kAttnFull ||
                    st.kind == SingleChainStepKind::kAttnPre ||
                    st.kind == SingleChainStepKind::kAttnPost) {
                    std::vector<::ge::ChainOpSpec> sub_ops;
                    if (paged_mode) {
                        std::vector<::ge::ChainOpSpec> pre_ops, post_ops;
                        detail_dag::build_paged_attn_chain_ops(
                            st.layer_id, bs.rows, dims_, eff_cfg, bs.attn_sram, kernels_, mb, layers_[st.layer_id],
                            ws_, bs.paged_attn_layers[st.layer_id], attn_rx_va, attn_tx_va, pre_ops, post_ops);
                        sub_ops = (st.kind == SingleChainStepKind::kAttnPost)
                                      ? std::move(post_ops)
                                      : std::move(pre_ops);
                    } else {
                        sub_ops = detail_dag::build_attn_chain_ops(
                            st.layer_id, bs.rows, dims_, eff_cfg, bs.attn_sram, kernels_, mb,
                            layers_[st.layer_id], ws_, attn_rx_va, attn_tx_va);
                    }
                    if (sub_ops.empty()) {
                        cleanup_plan();
                        if (err != nullptr) *err = "single_chain_ar: empty attn ops at L" + std::to_string(st.layer_id);
                        return false;
                    }
                    const bool fuse_post = DirectDecodeTopology::can_fuse_post_ffn(st.layer_id);
                    const bool inc_drx   = direct_rx_mode && fuse_post && (st.kind != SingleChainStepKind::kAttnPost) &&
                                           (has_prior_in_seg_ar || (si == 0u && ps.consumes_prev_ar));
                    const uint32_t inc_slot = has_prior_in_seg_ar ? last_ar_slot : kScCrossSegIncomingArSlot;
                    const uint64_t inc_self = has_prior_in_seg_ar ? last_ar_src_va : ffn_tx_va;
                    detail_single_chain::rewrite_sublayer_sentinels(
                        sub_ops, st.layer_id, rank_, layers_[st.layer_id], attn_tx_va,
                        /*bake_mme_kv=*/!paged_mode, inc_drx, inc_slot, inc_self);
                    last_prod_wait_mask = detail_single_chain::stitch_sublayer_into_mega_chain(
                        seg_ops, sub_ops, has_prior_in_seg_ar, next_is_ar);
                    if (st.kind != SingleChainStepKind::kAttnPre) ++seg.attn_count;
                } else if (st.kind == SingleChainStepKind::kFfnEp4Pp) {
                    std::string berr;
                    std::vector<::ge::ChainOpSpec> sub_ops = detail_dag::build_ffn_ep4_pingpong_chain_ops(
                        bs.rows, rank_, dims_, eff_cfg, bs.attn_sram, kernels_, mb, layers_[st.layer_id], ws_, pp,
                        ffn_rx_va, ffn_tx_va, runs_shared_expert(), adds_shared_expert(), &berr);
                    if (sub_ops.empty()) {
                        cleanup_plan();
                        if (err != nullptr) {
                            *err = berr.empty()
                                       ? ("single_chain_ar: empty ep4_pp ops at L" + std::to_string(st.layer_id))
                                       : ("single_chain_ar: " + berr);
                        }
                        return false;
                    }
                    const bool inc_drx = direct_rx_mode && (has_prior_in_seg_ar || (si == 0u && ps.consumes_prev_ar));
                    const uint32_t inc_slot = has_prior_in_seg_ar ? last_ar_slot : kScCrossSegIncomingArSlot;
                    const uint64_t inc_self = has_prior_in_seg_ar ? last_ar_src_va : attn_tx_va;
                    detail_single_chain::rewrite_sublayer_sentinels(
                        sub_ops, st.layer_id, rank_, layers_[st.layer_id], attn_tx_va,
                        /*bake_mme_kv=*/true, inc_drx, inc_slot, inc_self);
                    last_prod_wait_mask = detail_single_chain::stitch_sublayer_into_mega_chain(
                        seg_ops, sub_ops, has_prior_in_seg_ar, next_is_ar);
                    seg_has_ep4_mme = true;
                    ++seg.ffn_count;
                    ++seg.layers_completed;
                } else if (st.kind == SingleChainStepKind::kAttnAr || st.kind == SingleChainStepKind::kFfnAr) {
                    const bool     is_ffn = (st.kind == SingleChainStepKind::kFfnAr);
                    const uint64_t src_va = is_ffn ? ffn_tx_va : attn_tx_va;
                    const uint64_t dst_va = direct_rx_mode ? src_va : ws_.comm_rx_hbm_va;
                    if (!detail_single_chain::append_inchain_ar_op(
                            seg_ops, ar_specs, bind, st.ar_slot, ar_elems, src_va, dst_va,
                            last_prod_wait_mask, direct_rx_mode, backend_.num_tpc, err)) {
                        cleanup_plan();
                        return false;
                    }
                    seg.ar_src_vas.push_back(src_va);
                    seg.ar_dst_vas.push_back(dst_va);
                    has_prior_in_seg_ar = true;
                    last_ar_slot        = st.ar_slot;
                    last_ar_src_va      = src_va;
                    last_prod_wait_mask = 0u;
                } else if (st.kind == SingleChainStepKind::kPostScatter) {
                    std::vector<::ge::ChainOpSpec> sc_ops = detail_dag::build_post_ffn_scatter_direct_rx_ops(
                        bs.rows, dims_, eff_cfg, kernels_, ws_, bs.direct_rx_peer_stride_bytes);
                    if (sc_ops.empty()) {
                        cleanup_plan();
                        if (err != nullptr) *err = "single_chain_ar: empty post_ffn_scatter ops";
                        return false;
                    }
                    detail_single_chain::rewrite_sublayer_sentinels(
                        sc_ops, st.layer_id, rank_, layers_[st.layer_id], attn_tx_va,
                        /*bake_mme_kv=*/true, /*has_incoming_direct_rx=*/true, last_ar_slot, last_ar_src_va);
                    (void)detail_single_chain::stitch_sublayer_into_mega_chain(
                        seg_ops, sc_ops, has_prior_in_seg_ar, /*signal_for_ar=*/false);
                }
            }

            ::ge::ChainBuildOptions opts{};
            opts.use_tpc_auto_signal           = true;
            opts.enable_shadow_preload         = true;
            opts.omit_mme_qman_delay           = true;
            opts.in_chain_sob_reset            = true;
            opts.initial_cold_icache           = true;
            opts.enable_tpc_shadow_preload_fix = true;
            opts.enable_mme_hw_autosignal      = true;
            opts.enable_qman_compaction        = true;
            opts.enable_qman_delta_compaction  = false;
            opts.enable_smart_cache_inv        = cfg_.smart_cache_inv;
            opts.mme_rw_qman_hbm_va            = seg_has_ep4_mme ? pp.ws.qman_hbm_va : 0ULL;
            opts.tpc_rw_qman_hbm_va            = 0ULL; // TPC image stays CPU-writable in HostEcbArena

            ::ge::CompiledChainImages compiled{};
            if (!backend_.compile_fn(seg_ops, opts, compiled, err)) {
                cleanup_plan();
                return false;
            }
            if (bind.min_fifo_usable_credits > 0u && seg.ar_src_vas.size() > bind.min_fifo_usable_credits) {
                cleanup_plan();
                if (err != nullptr) {
                    *err = "single_chain_ar: segment AR count (" + std::to_string(seg.ar_src_vas.size()) +
                           ") exceeds NIC DB FIFO usable credits (" + std::to_string(bind.min_fifo_usable_credits) + ")";
                }
                return false;
            }
            if (compiled.roce_inchain_ar_bindings.size() != seg.ar_src_vas.size()) {
                cleanup_plan();
                if (err != nullptr) {
                    *err = "single_chain_ar: compiled roce_inchain_ar_bindings count mismatch (" +
                           std::to_string(compiled.roce_inchain_ar_bindings.size()) + " vs " +
                           std::to_string(seg.ar_src_vas.size()) + ")";
                }
                return false;
            }
            if (!detail_single_chain::scan_sc_tpc_image_va_sites(
                    compiled.tpc_img, compiled.tpc_stat_chunks, compiled.tpc_eng_off_chunks,
                    backend_.num_tpc, seg.va_sites, err)) {
                cleanup_plan();
                return false;
            }

            PatchedHostEcbChain ch{};
            ch.op_count                    = compiled.op_count;
            ch.tpc_op_count                = compiled.tpc_op_count;
            ch.mme_op_count                = compiled.mme_op_count;
            ch.barrier_count               = compiled.barrier_count;
            ch.prepared.owner_scal         = backend_.owner_scal;
            ch.prepared.owner_instance_id  = backend_.owner_instance_id;
            ch.prepared.kernel_epoch       = backend_.kernel_epoch;
            ch.prepared.op_count           = compiled.op_count;
            ch.prepared.tpc_op_count       = compiled.tpc_op_count;
            ch.prepared.mme_op_count       = compiled.mme_op_count;
            ch.prepared.barrier_count      = compiled.barrier_count;
            ch.prepared.dyn_hbm_qman_count = compiled.dyn_hbm_qman_count;
            ch.prepared.mme_rw_qman_hbm_va = compiled.mme_rw_qman_hbm_va;
            ch.prepared.dyn_hbm_tpc_count  = compiled.dyn_hbm_tpc_count;
            ch.prepared.tpc_rw_qman_hbm_va = compiled.tpc_rw_qman_hbm_va;
            ch.prepared.in_chain_sob_reset = compiled.in_chain_sob_reset;
            ch.prepared.used_sobs          = compiled.used_sobs;
            if (!stage_chain_images(compiled, ch, err)) {
                cleanup_plan();
                return false;
            }
            ch.valid = ch.prepared.valid();
            if (!ch.valid || ch.tpc_mutable_ptr() == nullptr) {
                release_hbm_chain(ch);
                cleanup_plan();
                if (err != nullptr) *err = "single_chain_ar: staged mega-chain invalid or TPC not Host-ECB";
                return false;
            }

            seg.ar_bindings = std::move(compiled.roce_inchain_ar_bindings);
            plan.total_inchain_ars    += static_cast<uint32_t>(seg.ar_bindings.size());
            plan.total_tpc_host_bytes += compiled.tpc_img.size();
            if (compiled.dyn_hbm_qman_count > 0u || compiled.mme_rw_qman_hbm_va != 0ULL) {
                plan.total_mme_hbm_bytes += compiled.mme_img.size();
            }
            seg.chain = std::move(ch);
            plan.segments.push_back(std::move(seg));
        }

        if (plan.total_inchain_ars != dims_.num_layers * 2u) {
            cleanup_plan();
            if (err != nullptr) {
                *err = "single_chain_ar: expected " + std::to_string(dims_.num_layers * 2u) +
                       " in-chain ARs, got " + std::to_string(plan.total_inchain_ars);
            }
            return false;
        }
        bs.single_chain_plan  = std::move(plan);
        bs.single_chain_ready = true;
        return true;
    }

    bool stage_vmoe_a2_chains(DirectDecodeBucketState& bs,
                              const DirectDecodeMmeBank& mb,
                              const DirectDecodeVmoeA2Binding& b,
                              std::string* err) {
        const bool     use_fast_ar = uses_pcie_fast_ar(bs.rows);
        const bool     pp_comm     = (!use_fast_ar && bs.direct_rx_peer_stride_bytes > 0ULL);
        const uint64_t comm_rx_va  = use_fast_ar ? fast_ar_.recv_dev_va
                                                 : (pp_comm ? ws_.comm_tx_hbm_va : ws_.comm_rx_hbm_va);
        const uint64_t comm_tx_va  = use_fast_ar ? fast_ar_.send_dev_va
                                                 : (pp_comm ? ws_.comm_rx_hbm_va : ws_.comm_tx_hbm_va);
        std::vector<PatchedHostEcbChain> chains(dims_.num_layers);
        for (uint32_t li = 0u; li < dims_.num_layers; ++li) {
            const auto ops = detail_dag::build_ffn_vmoe_a2_chain_ops(
                bs.rows, rank_, dims_, cfg_, bs.attn_sram, bs.rmw_sram, kernels_, mb, layers_[li], ws_, b,
                b.layers[li], comm_rx_va, comm_tx_va, runs_shared_expert(), adds_shared_expert(),
                backend_.num_tpc);
            if (ops.empty()) {
                if (err != nullptr) {
                    *err = "DirectDecodeEngine vmoe_a2: failed to build chain ops at L" + std::to_string(li);
                }
                return false;
            }
            if (!compile_and_stage_chain(ops, chains[li], err)) return false;
        }
        bs.vmoe_a2_chains = std::move(chains);
        bs.vmoe_a2_ready  = true;
        return true;
    }

    // Picks the bucket's route layout and fails closed when a table or mailbox word it needs is missing.
    // Buckets of >= 24 rows route two tiers: a single cap=8 tier could overflow its 96 tiles there, and a
    // single cap=32 tier pads every expert to M=32.
    bool resolve_route_mode(DirectDecodeBucketState& bs, const DirectDecodeMmeBank& mb, std::string* err) const {
        auto fail = [err](const char* why) {
            if (err != nullptr) *err = why;
            return false;
        };
        bs.two_tier_route = (bs.rows >= kDirectDecodeTwoTierMinRows);
        if (bs.two_tier_route &&
            (!mb.moe_cap32_ready() || ws_.rmw_meta_cap32_va == 0ULL || ws_.rmw_w_cap32_va == 0ULL)) {
            return fail("DirectDecodeEngine rows >= 24 require cap=32 MME templates and rmw_meta_cap32 / rmw_w_cap32");
        }
        if (bs.two_tier_route && uses_pcie_route_mailbox() &&
            (ws_.host_n_used_c32_ptr == nullptr || ws_.host_route_abi_ptr == nullptr)) {
            return fail("DirectDecodeEngine 2-tier PCIe route mailbox requires host_n_used_c32_ptr + host_route_abi_ptr");
        }
        bs.use_per_expert_fp4 = std::any_of(layers_.begin(), layers_.end(), [](const DirectDecodeLayerWeights& lw) {
            return !lw.fp4_contiguous_w13;
        });
        if (bs.use_per_expert_fp4 && ws_.host_rmw_meta_cap8_ptr == nullptr) {
            return fail("Non-contiguous .bnzw FP4 requires PCIe host_rmw_meta_cap8_ptr");
        }
        if (bs.use_per_expert_fp4 && bs.two_tier_route && ws_.host_rmw_meta_cap32_ptr == nullptr) {
            return fail("Non-contiguous .bnzw FP4 on R>=24 requires PCIe host_rmw_meta_cap32_ptr");
        }
        // A TP4-sharded rank plans four route sets: their windows are byte offsets into one contiguous expert
        // grid, and only the HBM route read brings all four counts to the host.
        if (dims_.route_sets() > 1u && bs.use_per_expert_fp4) {
            return fail("DirectDecodeEngine TP4-sharded experts must be contiguous w1||w3 with one expert stride "
                        "(tools/banz_dsv41_repack_tp4_moe.py)");
        }
        if (dims_.route_sets() > 1u && uses_pcie_route_mailbox()) {
            return fail("DirectDecodeEngine TP4-sharded route sets need the HBM route read (read_route_meta_fn, "
                        "BANZ_DSV41_DIRECT_DECODE_PCIE_IO=0)");
        }
        return true;
    }

    // A layer's experts split into whole route sets of at most 96 (one cap=8 tile table a set).
    bool route_set_experts_ok(uint32_t local_n_experts) const noexcept {
        const uint32_t sets = dims_.route_sets();
        if (sets == 0u || local_n_experts == 0u || (local_n_experts % sets) != 0u) return false;
        const uint32_t a_set = local_n_experts / sets;
        // The sets of a TP4-sharded rank are addressed as `set * dims_.local_experts` experts into the grid.
        return a_set <= kDirectDecodeMaxM8Slots && (sets == 1u || a_set == dims_.local_experts);
    }

    // Why the loaded kernels cannot run the routed expert geometry of `dims_`, or nullptr when they can.
    const char* moe_geometry_blocker() const noexcept {
        if (dims_.route_sets() == 0u || dims_.route_sets() > kDirectDecodeMaxRouteSets) {
            return "routed experts do not split into 1..4 route sets of local_experts";
        }
        const uint32_t tail = dims_.rank_moe_inter() % 256u;
        if (dims_.rank_moe_inter() == 0u || (tail != 0u && tail != 64u)) {
            return "routed expert intermediate a rank must be n x 256 or n x 256 + 64";
        }
        if (tail == 64u && !kernels_.rmw_inter_tail64) {
            return "routed expert intermediate ends in a 64 wide tail and the loaded banz_dsv4_dec_rmw_2op_f8 "
                   "does not take one (DirectDecodeKernelBank::rmw_inter_tail64)";
        }
        return nullptr;
    }

    bool stage_layer_chains(DirectDecodeBucketState& bs, const DirectDecodeMmeBank& mb, std::string* err) {
        const bool     use_fast_ar = uses_pcie_fast_ar(bs.rows);
        const bool     pp_comm     = (!use_fast_ar && bs.direct_rx_peer_stride_bytes > 0ULL);
        const uint64_t attn_rx_va  = use_fast_ar ? fast_ar_.recv_dev_va : ws_.comm_rx_hbm_va;
        const uint64_t ffn_rx_va   = use_fast_ar ? fast_ar_.recv_dev_va
                                                 : (pp_comm ? ws_.comm_tx_hbm_va : ws_.comm_rx_hbm_va);
        const uint64_t comm_tx_va  = use_fast_ar ? fast_ar_.send_dev_va : ws_.comm_tx_hbm_va;

        bs.attn_chains.resize(dims_.num_layers);
        bs.ffn_prep_chains.resize(dims_.num_layers);
        for (uint32_t li = 0u; li < dims_.num_layers; ++li) {
            const auto attn_ops = detail_dag::build_attn_chain_ops(
                li, bs.rows, dims_, cfg_, bs.attn_sram, kernels_, mb, layers_[li], ws_, attn_rx_va, comm_tx_va);
            if (!compile_and_stage_chain(attn_ops, bs.attn_chains[li], err)) return false;

            const auto prep_ops = detail_dag::build_ffn_prep_chain_ops(
                li, bs.rows, rank_, dims_, cfg_, bs.attn_sram, kernels_, mb, layers_[li], ws_, ffn_rx_va,
                uses_pcie_route_mailbox(), bs.two_tier_route, runs_shared_expert());
            if (!compile_and_stage_chain(prep_ops, bs.ffn_prep_chains[li], err)) return false;
        }
        return true;
    }

    // Pre-compiles the exact-K 45 MiB SRAM RMW-MoE chains: the cap=8 tier for every bucket, plus the cap=32
    // tier behind it on 2-tier buckets (experts routed more than 8 rows, at most `picks / 9` tiles).
    bool stage_rmw_chains(DirectDecodeBucketState& bs, const DirectDecodeMmeBank& mb, std::string* err) {
        const uint32_t picks = bs.rows * dims_.topk;
        RmwTierBuild small{};
        small.cap       = kDirectDecodeCapSmall;
        small.max_k     = kDirectDecodeMaxExactKSmall;
        small.slots     = kDirectDecodeMaxM8Slots;
        small.max_tiles = std::min(kDirectDecodeMaxM8Slots, picks);
        // A later tier or a later route set may run behind it.
        const bool more_sets = dims_.route_sets() > 1u;
        small.followed  = bs.two_tier_route || more_sets;
        small.w13       = &mb.moe_w13_cap8;
        small.w2        = &mb.moe_w2_cap8;
        small.mid       = &bs.rmw_cap8_mid;
        small.fin       = &bs.rmw_cap8_final;
        small.ring      = &bs.rmw_cap8_ring;
        if (!stage_rmw_tier(bs, small, err)) return false;
        if (!bs.two_tier_route) return true;

        RmwTierBuild large{};
        large.cap       = kDirectDecodeCapLarge;
        large.max_k     = kDirectDecodeMaxExactKLarge;
        large.slots     = kDirectDecodeMaxM32Slots;
        large.max_tiles = std::min(kDirectDecodeMaxM32Slots, picks / (kDirectDecodeCapSmall + 1u));
        large.followed  = more_sets;
        large.w13       = &mb.moe_w13_cap32;
        large.w2        = &mb.moe_w2_cap32;
        large.mid       = &bs.rmw_cap32_mid;
        large.fin       = &bs.rmw_cap32_final;
        large.ring      = &bs.rmw_cap32_ring;
        return stage_rmw_tier(bs, large, err);
    }

    std::vector<::ge::ChainOpSpec> rmw_tier_ops(const DirectDecodeBucketState& bs,
                                                const RmwTierBuild& tier,
                                                uint32_t k,
                                                bool emit_final_bf16) const {
        const DirectDecodeLayerWeights& l0 = layers_[0];
        if (cfg_.rmw_double_buf) {
            auto ops = emit_double_buf_rmw_chunk(k, tier.cap, tier.slots, 0u, bs.rows, emit_final_bf16, dims_,
                                                 bs.rmw_sram, kernels_, tier.w13, tier.w2, ws_, l0.fp4_w13_stride,
                                                 l0.fp4_s13_stride, l0.fp4_w2_stride, l0.fp4_s2_stride,
                                                 bs.use_per_expert_fp4, adds_shared_expert());
            if (!ops.empty()) return ops;
        }
        return detail_dag::build_rmw_moe_chain_ops(
            k, tier.cap, tier.slots, 0u, bs.rows, emit_final_bf16, cfg_.use_3op_rmw_moe, dims_, bs.rmw_sram,
            kernels_, tier.w13, tier.w2, ws_,
            l0.fp4_w13_stride, l0.fp4_s13_stride, l0.fp4_w2_stride, l0.fp4_s2_stride,
            bs.use_per_expert_fp4, adds_shared_expert());
    }

    // `fin[k]` ends with the Mode 2 direct BF16 store, `mid[k]` leaves FP32 in `comm_acc` (1-indexed by k).
    bool stage_rmw_tier(DirectDecodeBucketState& bs, const RmwTierBuild& tier, std::string* err) {
        tier.fin->resize(tier.max_k + 1u);
        tier.mid->resize(tier.max_k + 1u);
        for (uint32_t k = 1u; k <= tier.max_k; ++k) {
            if (!compile_and_stage_chain(rmw_tier_ops(bs, tier, k, true), (*tier.fin)[k], err)) return false;
            if (!compile_and_stage_chain(rmw_tier_ops(bs, tier, k, false), (*tier.mid)[k], err)) return false;
        }
        return stage_rmw_ring(bs, tier, err);
    }

    // Stages the extra Host-ECB copies of `mid[max_k]` one layer can need: `mid[max_k]` serves the first
    // full non-final chunk and each further one takes its own copy. A copy enters warm when the chain is
    // single-kernel on every TPC engine (the chunk ahead of it then left exactly that kernel behind).
    bool stage_rmw_ring(DirectDecodeBucketState& bs, const RmwTierBuild& tier, std::string* err) {
        const uint32_t tiles_ahead_of_last = tier.followed ? tier.max_tiles : (std::max(1u, tier.max_tiles) - 1u);
        const uint32_t full_mid_chunks     = tiles_ahead_of_last / tier.max_k;
        const PatchedHostEcbChain& first   = (*tier.mid)[tier.max_k];
        for (uint32_t copy = 1u; copy < full_mid_chunks; ++copy) {
            if (host_ecb_.used_bytes() + first.image_bytes() > kHostEcbRingBudgetBytes) break;
            PatchedHostEcbChain ch{};
            if (!compile_and_stage_chain(rmw_tier_ops(bs, tier, tier.max_k, false), ch, err,
                                         /*cold_entry=*/first.uniform_isa == 0ULL)) {
                return false;
            }
            tier.ring->push_back(std::move(ch));
        }
        return true;
    }

    // Runs every route set that routed a tile, in set order; only the last of them ends the layer (Mode 2).
    bool dispatch_rmw_moe_for_layer(StepRun& run, uint32_t li, const RouteTiles& tiles) {
        const uint32_t sets = dims_.route_sets();
        uint32_t       last = sets; // No set routed anything
        for (uint32_t set = 0u; set < sets; ++set) {
            if (tiles[set].total() > 0u) last = set;
        }
        if (last == sets) return launch_zero_expert_send(run, li);
        for (uint32_t set = 0u; set <= last; ++set) {
            if (tiles[set].total() == 0u) continue;
            if (!dispatch_route_set(run, li, set, tiles[set], set == last)) return false;
        }
        return true;
    }

    // One route set: its cap=8 tier, then its cap=32 tier.
    bool dispatch_route_set(StepRun& run, uint32_t li, uint32_t set, const RouteSetTiles& n, bool ends_layer) {
        DirectDecodeBucketState& bs = run.bs;
        const bool has_c32 = (n.c32 > 0u);
        if (n.c8 > 0u) {
            RmwTier small{};
            small.set           = set;
            small.total_k       = n.c8;
            small.max_k         = kDirectDecodeMaxExactKSmall;
            small.cap           = kDirectDecodeCapSmall;
            small.meta_base     = ws_.set_meta_cap8_va(set);
            small.wt_base       = ws_.set_w_cap8_va(set);
            small.host_meta_ptr = ws_.host_rmw_meta_cap8_ptr;
            small.mid           = &bs.rmw_cap8_mid;
            small.fin           = &bs.rmw_cap8_final;
            small.ring          = &bs.rmw_cap8_ring;
            small.is_last       = ends_layer && !has_c32;
            if (!launch_rmw_tier(run, li, small)) return false;
        }
        if (!has_c32) return true;

        RmwTier large{};
        large.set           = set;
        large.total_k       = n.c32;
        large.max_k         = kDirectDecodeMaxExactKLarge;
        large.cap           = kDirectDecodeCapLarge;
        large.meta_base     = ws_.set_meta_cap32_va(set);
        large.wt_base       = ws_.set_w_cap32_va(set);
        large.host_meta_ptr = ws_.host_rmw_meta_cap32_ptr;
        large.mid           = &bs.rmw_cap32_mid;
        large.fin           = &bs.rmw_cap32_final;
        large.ring          = &bs.rmw_cap32_ring;
        large.is_last       = ends_layer;
        return launch_rmw_tier(run, li, large);
    }

    bool launch_zero_expert_send(StepRun& run, uint32_t li) {
        EcbPatchValues pv{};
        pv.set_va(EcbPatchTag::kSharedDownScaleAddr, layers_[li].shared_down_s_va);
        pv.set_va(EcbPatchTag::kFinDstAddr, run.ffn_tx_va);
        size_t n_pat = 0u;
        if (!run.bs.zero_expert_send.patch(pv, &n_pat)) {
            if (run.err != nullptr) *run.err = "Zero-expert send Host-ECB patch failed";
            return false;
        }
        run.stats.total_patches += n_pat;
        if (!launch_chain(run, run.bs.zero_expert_send)) return false;
        ++run.stats.rmw_moe_chains_run;
        return true;
    }

    // Launches one tier as back-to-back exact-K chunks with no host wait in between.
    bool launch_rmw_tier(StepRun& run, uint32_t li, const RmwTier& tier) {
        uint32_t done          = 0u;
        uint32_t full_mid_uses = 0u; // Full-size non-final chunks launched since the last drain
        while (done < tier.total_k) {
            const uint32_t chunk  = std::min(tier.total_k - done, tier.max_k);
            const bool     is_fin = tier.is_last && (done + chunk == tier.total_k);
            PatchedHostEcbChain* ch = is_fin ? &(*tier.fin)[chunk] : &(*tier.mid)[chunk];
            if (!is_fin && chunk == tier.max_k) {
                ch = pick_full_mid_chain(run, tier, full_mid_uses);
                if (ch == nullptr) return false;
            }
            if (!settle_image_reuse(run, *ch)) return false;
            if (!patch_rmw_chunk(run, li, tier, *ch, done, chunk)) return false;
            if (!launch_chain(run, *ch)) return false;
            ++run.stats.rmw_moe_chains_run;
            done += chunk;
        }
        return true;
    }

    // A TP4-sharded layer runs up to four route sets through the same exact-K images. An image a pending chain
    // still reads must not be re-patched, so its next use inside the layer first waits for the chains ahead of
    // it. An EP4 layer runs one set, whose only repeated image the ring already covers: nothing is tracked.
    bool settle_image_reuse(StepRun& run, const PatchedHostEcbChain& ch) {
        if (dims_.route_sets() <= 1u) return true;
        const auto& pending = run.pending_rmw_images;
        if (std::find(pending.begin(), pending.end(), &ch) != pending.end()) {
            if (!drain_chains(run)) return false;
            ++run.stats.rmw_mid_drains;
        }
        run.pending_rmw_images.push_back(&ch);
        return true;
    }

    // Host-ECB image for the next full-size non-final chunk of a layer (the only chunk shape a layer can
    // repeat). The first use takes the cold `mid[max_k]`; each later use takes the next ring copy. A warm
    // copy is legal only while every TPC engine still holds its kernel: by construction the chunk launched
    // just ahead of it is an RMW chunk of the same tier, and the `tpc_isa` comparison keeps that a checked
    // fact rather than an assumption. Past the ring the pending chunks are drained and `mid[max_k]` reused.
    PatchedHostEcbChain* pick_full_mid_chain(StepRun& run, const RmwTier& tier, uint32_t& uses) {
        PatchedHostEcbChain& first = (*tier.mid)[tier.max_k];
        if (uses >= 1u && uses <= tier.ring->size()) {
            PatchedHostEcbChain& copy = (*tier.ring)[uses - 1u];
            if (copy.valid && (!copy.warm_entry || copy.uniform_isa == run.tpc_isa)) {
                ++uses;
                return &copy;
            }
        }
        if (uses >= 1u) {
            if (!drain_chains(run)) return nullptr;
            ++run.stats.rmw_mid_drains;
        }
        uses = 1u;
        return &first;
    }

    bool patch_rmw_chunk(StepRun& run,
                         uint32_t li,
                         const RmwTier& tier,
                         PatchedHostEcbChain& ch,
                         uint32_t done,
                         uint32_t chunk) {
        const DirectDecodeLayerWeights& lw = layers_[li];
        const detail_dag::DdRouteSetBases at = detail_dag::dd_route_set_bases(lw, dims_, tier.set);
        const auto tp0 = StepClock::now();
        EcbPatchValues pv{};
        if (run.bs.use_per_expert_fp4) {
            if (!load_chunk_eids(run, li, tier, done, chunk, pv)) return false;
        } else {
            pv.set_va(EcbPatchTag::kFp4Pk13Addr, at.pk13);
            pv.set_va(EcbPatchTag::kFp4St13Addr, at.st13);
            pv.set_va(EcbPatchTag::kFp4Pk2Addr, at.pk2);
            pv.set_va(EcbPatchTag::kFp4St2Addr, at.st2);
        }
        const uint64_t meta_row_bytes = static_cast<uint64_t>(tier.cap + 1u) * 4ULL;
        const uint64_t wt_row_bytes   = static_cast<uint64_t>(tier.cap) * 4ULL;
        pv.set_va(EcbPatchTag::kFp4Cc13Addr, at.cc13);
        pv.set_va(EcbPatchTag::kFp4Cs13Addr, at.cs13);
        pv.set_va(EcbPatchTag::kFp4Cc2Addr, at.cc2);
        pv.set_va(EcbPatchTag::kFp4Cs2Addr, at.cs2);
        pv.set_va(EcbPatchTag::kSharedDownScaleAddr, lw.shared_down_s_va);
        pv.set_va(EcbPatchTag::kRmwMetaAddr, tier.meta_base + static_cast<uint64_t>(done) * meta_row_bytes);
        pv.set_va(EcbPatchTag::kRmwWeightAddr, tier.wt_base + static_cast<uint64_t>(done) * wt_row_bytes);
        pv.set_va(EcbPatchTag::kFinDstAddr, run.ffn_tx_va);
        size_t n_pat = 0u;
        if (!ch.patch(pv, &n_pat)) {
            if (run.err != nullptr) *run.err = "RMW-MoE Host-ECB patch failed at L" + std::to_string(li);
            return false;
        }
        run.stats.total_patches += n_pat;
        run.stats.moe_patch_us  += us_since(tp0);
        return true;
    }

    // Reads the chunk's `local_eid` per tile from the host view of the route table for per-expert FP4 patching.
    bool load_chunk_eids(StepRun& run,
                         uint32_t li,
                         const RmwTier& tier,
                         uint32_t done,
                         uint32_t chunk,
                         EcbPatchValues& pv) const {
        const DirectDecodeLayerWeights& lw = layers_[li];
        if (tier.host_meta_ptr == nullptr) {
            if (run.err != nullptr) *run.err = "Missing PCIe host_meta_ptr for per-expert FP4 VA patching";
            return false;
        }
        pv.set_per_expert_tables(lw.w1_pk_va.data(), lw.w1_st_va.data(),
                                 lw.w3_pk_va.data(), lw.w3_st_va.data(),
                                 lw.w2_pk_va.data(), lw.w2_st_va.data(),
                                 lw.local_n_experts);
        pv.num_slot_eids = chunk;
        for (uint32_t s = 0u; s < chunk; ++s) {
            const int32_t eid = static_cast<int32_t>(
                load_mailbox_u32(reinterpret_cast<const volatile uint32_t*>(
                    tier.host_meta_ptr + static_cast<size_t>(done + s) * (tier.cap + 1u))));
            if (eid < 0 || static_cast<uint32_t>(eid) >= lw.local_n_experts) {
                if (run.err != nullptr) {
                    *run.err = "Invalid routed local_eid=" + std::to_string(eid) +
                               " at L" + std::to_string(li) + " slot=" + std::to_string(done + s);
                }
                return false;
            }
            pv.slot_eids[s] = eid;
        }
        return true;
    }

    DirectDecodeConfig                                                     cfg_{};
    DirectDecodeDims                                                       dims_{};
    DirectDecodeBackend                                                    backend_{};
    DirectDecodeKernelBank                                                 kernels_{};
    std::unordered_map<uint32_t, DirectDecodeMmeBank>                      mme_banks_;
    std::vector<DirectDecodeLayerWeights>                                  layers_;
    DirectDecodeWorkspaceVas                                               ws_{};
    DirectPcieFastArHandle                                                 fast_ar_{};
    DirectDecodeRoceArFn                                                   roce_ar_;
    DirectDecodeRoceDeferArFn                                              roce_defer_ar_;
    HostEcbArena                                                           host_ecb_;
    std::unordered_map<uint32_t, std::unique_ptr<DirectDecodeBucketState>> buckets_;
    uint32_t                                                               rank_                          = 0u;
    bool                                                                   last_ffn_post_scatter_applied_ = false;
    bool                                                                   initialized_                   = false;
    DdVmoeLayout                                                           vmoe_layout_{};
};

} // namespace banz::dsv41
