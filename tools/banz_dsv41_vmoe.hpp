// SPDX-License-Identifier: Apache-2.0
#pragma once
// Opt-in zero-host-sync on-device Vector-MoE & active-expert planner for DeepSeek V4.1 low-batch decode.
// Controlled by BANZ_DSV41_VMOE=1 (default off), BANZ_DSV41_VMOE_MAX_ROWS (default 24, clamped [1..128]),
// BANZ_DSV41_VMOE_FLAT_M0 (default 1 = cost-weighted flattened 1D (ae, nt) Mode 0 partition; 0 = legacy 2D grid),
// BANZ_DSV41_VMOE_M1_SPLIT_REM (default 1 = token-sliced remainder N-tiles in Mode 1 balanced grid; 0 = off),
// BANZ_DSV41_VMOE_INLINE (default 0; 1 = zero-chain-break inline expansion via StepOpHooks::expand_pred/expand_fn
// with O(1) skip+block span jumping), BANZ_DSV41_VMOE_FP8_MAC (default 1 = native 256-wide Gaudi 2 FP8_143 MAC
// backend on SWZ-0x100 weights with K <= 8192; 0 = bit-exact BF16 fallback), BANZ_DSV41_VMOE_HOT_FP8_MIB
// (default "auto" = pre-unpacked native linear FP8_143 hot-expert HBM cache auto-sized to free_hbm -
// BANZ_DSV41_VMOE_HOT_RESERVE_GIB reserve [default 1.5 GiB] capped at min(n_local, 16) experts/layer on
// backbone and 1536 MiB with 512 MiB reserve on MTP so b=2048 scratch/EPLB/MTP never OOM; 0 = disabled;
// explicit MiB in [1..65536] respected), BANZ_DSV41_VMOE_HOT_RESERVE_GIB (default 1.5 GiB, clamped
// [0.5..32.0]), BANZ_DSV41_VMOE_HOT_SKEW_ALLOC (default 0; 1 = flat global slot pool across all layers
// with greedy skew-weighted variable k_L in [1..8] slots/layer), BANZ_DSV41_VMOE_HOT_DELTA_SWAP
// (default 1 = preserve surviving hot slots in-place and unpack only newly promoted delta slots;
// 0 = full rebuild), and BANZ_DSV41_VMOE_SHARED_OVERLAP
// (default 0 = serial; 1 = overlap dsv4_shared_up MME concurrently with TPC VMOE while keeping shared_act/down
// behind RoCE ffn_allreduce; 2 = overlap both dsv4_shared_up MME with vmoe_m0 and dsv4_shared_down MME with vmoe_m1).
//
// In low-batch decode (T in 1..32), the standard sparse unpack_sram path drains the compute0 stream after
// every layer's moe_route, copies topk_ids D2H, and skips idle per-expert tiles on the host (40 host drains
// per step). With BANZ_DSV41_VMOE_INLINE=1, moe_route expands inline inside the enclosing StepExecutor
// PreparedChain into [moe_route, active_plan, (shared_up MME), vmoe_m0, vmoe_m1] while keeping O(1) skip+block
// spans over all routed MoE ops, eliminating all 40 per-layer VMOE chain breaks and preserving full
// compatibility with BANZ_DSV41_ROCE_KSOB_SPLIT_FFN and ONE shared HBM scratch slab reused across layers.

#include "banz_dsv41_dense_fp8.hpp"
#include "banz_dsv41_roce_fp32.hpp"

#include "banz/dsv41_driver.hpp"
#include "banz/step_executor.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <unordered_map>
#include <vector>

namespace banz::dsv41 {

inline constexpr const char* kVmoeActivePlanFile = "banz_dsv4_moe_active_plan_i32.o";
inline constexpr const char* kVmoeKernelFile     = "banz_dsv4_mxfp4_vmoe_bf16.o";
inline constexpr const char* kVmoeF8KernelFile   = "banz_dsv4_mxfp4_vmoe_f8.o";
inline constexpr const char* kVmoeFp8UnpackFile  = "banz_dsv4_mxfp4_unpack_sram_f8_pc.o";
inline constexpr const char* kVmoeActivePlanName = "banz_dsv4_moe_active_plan_i32";
inline constexpr const char* kVmoeKernelName     = "banz_dsv4_mxfp4_vmoe_bf16";
inline constexpr const char* kVmoeF8KernelName   = "banz_dsv4_mxfp4_vmoe_f8";
inline constexpr const char* kVmoeFp8UnpackName  = "banz_dsv4_mxfp4_unpack_sram_f8_pc";

inline constexpr uint32_t kVmoeDefaultMaxRows          = 24u;
inline constexpr uint32_t kVmoeMaxSupportedRows        = 128u;
inline constexpr uint32_t kVmoeDefaultHotFp8Mib        = 8192u;
inline constexpr uint32_t kVmoeHotFp8BudgetAuto        = 0xFFFFFFFFu;
inline constexpr uint64_t kVmoeDefaultHotAdaptInterval = 64ULL;
inline constexpr uint32_t kVmoeDefaultHotMaxSwap       = 16u;
inline constexpr double   kVmoeDefaultHotReserveGib = 1.5;
inline constexpr double   kVmoeMinHotReserveGib     = 0.5;
inline constexpr double   kVmoeMaxHotReserveGib     = 32.0;
inline constexpr uint32_t kVmoeHotSkewMaxPerLayer   = 8u;
inline constexpr uint32_t kVmoeMetaInts            = 64u;
inline constexpr uint32_t kVmoeFlagLinearW       = 1u << 0;
inline constexpr uint32_t kVmoeFlagAccumY        = 1u << 1;
inline constexpr uint32_t kVmoeFlagQ32Act        = 1u << 2;
inline constexpr uint32_t kVmoeFlagMulWInMid     = 1u << 3;
inline constexpr uint32_t kVmoeFlagBalancedN     = 1u << 4;
inline constexpr uint32_t kVmoeFlagM1SplitRem    = 1u << 5;
inline constexpr uint32_t kVmoeFlagFp8Mac        = 1u << 6;
inline constexpr uint32_t kVmoeFlagHotFp8        = 1u << 7;
inline constexpr uint32_t kVmoeWorkerCountShift  = 8u;
inline constexpr float    kVmoeSwigluLimit       = 10.0f;

inline bool vmoe_on() noexcept {
    static const bool on = []() noexcept {
        const char* v = std::getenv("BANZ_DSV41_VMOE");
        return v != nullptr && std::strcmp(v, "1") == 0;
    }();
    return on;
}

inline bool vmoe_flat_m0_on() noexcept {
    static const bool on = []() noexcept {
        const char* v = std::getenv("BANZ_DSV41_VMOE_FLAT_M0");
        return v == nullptr || std::strcmp(v, "0") != 0;
    }();
    return on;
}

inline bool vmoe_m1_split_rem_on() noexcept {
    static const bool on = []() noexcept {
        const char* v = std::getenv("BANZ_DSV41_VMOE_M1_SPLIT_REM");
        return v == nullptr || std::strcmp(v, "0") != 0;
    }();
    return on;
}

inline bool vmoe_inline_on() noexcept {
    static const bool on = []() noexcept {
        const char* v = std::getenv("BANZ_DSV41_VMOE_INLINE");
        return v != nullptr && std::strcmp(v, "1") == 0;
    }();
    return on;
}

inline bool vmoe_fp8_mac_on() noexcept {
    static const bool on = []() noexcept {
        const char* v = std::getenv("BANZ_DSV41_VMOE_FP8_MAC");
        return v == nullptr || std::strcmp(v, "0") != 0;
    }();
    return on;
}

inline uint32_t vmoe_hot_fp8_mib() noexcept {
    static const uint32_t mib = []() noexcept -> uint32_t {
        const char* v = std::getenv("BANZ_DSV41_VMOE_HOT_FP8_MIB");
        if (v == nullptr || v[0] == '\0' ||
            std::strcmp(v, "auto") == 0 || std::strcmp(v, "AUTO") == 0) {
            return kVmoeHotFp8BudgetAuto;
        }
        if (v[0] < '0' || v[0] > '9') return kVmoeHotFp8BudgetAuto;
        char* end = nullptr;
        const unsigned long parsed = std::strtoul(v, &end, 10);
        if (end == v || *end != '\0') return kVmoeHotFp8BudgetAuto;
        if (parsed == 0ul) return 0u;
        if (parsed > 65536ul) return 65536u;
        return static_cast<uint32_t>(parsed);
    }();
    return mib;
}

inline double vmoe_hot_reserve_gib() noexcept {
    const char* v = std::getenv("BANZ_DSV41_VMOE_HOT_RESERVE_GIB");
    if (v == nullptr || v[0] == '\0') return kVmoeDefaultHotReserveGib;
    char* end = nullptr;
    const double parsed = std::strtod(v, &end);
    if (end == v || *end != '\0' || !std::isfinite(parsed)) return kVmoeDefaultHotReserveGib;
    if (parsed < kVmoeMinHotReserveGib) return kVmoeMinHotReserveGib;
    if (parsed > kVmoeMaxHotReserveGib) return kVmoeMaxHotReserveGib;
    return parsed;
}

inline bool vmoe_hot_skew_alloc_on() noexcept {
    const char* v = std::getenv("BANZ_DSV41_VMOE_HOT_SKEW_ALLOC");
    return v != nullptr && std::strcmp(v, "1") == 0;
}

inline bool vmoe_hot_delta_swap_on() noexcept {
    const char* v = std::getenv("BANZ_DSV41_VMOE_HOT_DELTA_SWAP");
    return v == nullptr || std::strcmp(v, "0") != 0;
}

// First warmup adapt step and incremental adapt cadence (`BANZ_DSV41_VMOE_HOT_FP8_ADAPT_INTERVAL`,
// default 64 steps; 0 disables runtime adapt; clamped [0..65536]). Read dynamically for unit tests.
inline uint64_t vmoe_hot_fp8_adapt_interval() noexcept {
    const char* v = std::getenv("BANZ_DSV41_VMOE_HOT_FP8_ADAPT_INTERVAL");
    if (v == nullptr || v[0] == '\0') return kVmoeDefaultHotAdaptInterval;
    if (v[0] < '0' || v[0] > '9') return kVmoeDefaultHotAdaptInterval;
    char* end = nullptr;
    const unsigned long long parsed = std::strtoull(v, &end, 10);
    if (end == v || *end != '\0') return kVmoeDefaultHotAdaptInterval;
    if (parsed == 0ULL) return 0ULL;
    return std::min<uint64_t>(static_cast<uint64_t>(parsed), 65536ULL);
}

// Cap incremental delta swaps unpacked per adapt cycle (`BANZ_DSV41_VMOE_HOT_FP8_MAX_SWAP`,
// default 16 slots so adapt takes < 1.8 ms instead of 16.94 ms; 0 = unlimited; clamped [0..4096]).
inline uint32_t vmoe_hot_fp8_max_swap() noexcept {
    const char* v = std::getenv("BANZ_DSV41_VMOE_HOT_FP8_MAX_SWAP");
    if (v == nullptr || v[0] == '\0') return kVmoeDefaultHotMaxSwap;
    if (v[0] < '0' || v[0] > '9') return kVmoeDefaultHotMaxSwap;
    char* end = nullptr;
    const unsigned long parsed = std::strtoul(v, &end, 10);
    if (end == v || *end != '\0') return kVmoeDefaultHotMaxSwap;
    if (parsed == 0ul) return 0u;
    return static_cast<uint32_t>(std::min<unsigned long>(parsed, 4096ul));
}

inline int vmoe_shared_overlap_mode() noexcept {
    static const int mode = []() noexcept -> int {
        const char* v = std::getenv("BANZ_DSV41_VMOE_SHARED_OVERLAP");
        if (v == nullptr || v[0] == '\0') return 0;
        if (std::strcmp(v, "2") == 0) return 2;
        if (std::strcmp(v, "1") == 0) return 1;
        return 0;
    }();
    return mode;
}

inline bool vmoe_family_timing_on() noexcept {
    static const bool on = []() noexcept {
        const char* v = std::getenv("BANZ_STEP_FAMILY_TIMING");
        return v != nullptr && std::strcmp(v, "1") == 0;
    }();
    return on;
}

inline uint32_t vmoe_max_rows() noexcept {
    static const uint32_t max_rows = []() noexcept -> uint32_t {
        const char* v = std::getenv("BANZ_DSV41_VMOE_MAX_ROWS");
        if (v == nullptr || v[0] < '0' || v[0] > '9') return kVmoeDefaultMaxRows;
        char* end = nullptr;
        const unsigned long parsed = std::strtoul(v, &end, 10);
        if (end == v || *end != '\0') return kVmoeDefaultMaxRows;
        if (parsed < 1ul) return 1u;
        if (parsed > kVmoeMaxSupportedRows) return kVmoeMaxSupportedRows;
        return static_cast<uint32_t>(parsed);
    }();
    return max_rows;
}

struct VmoeScratchLayout {
    uint64_t active_e_off   = 0ULL;
    uint64_t active_cnt_off = 0ULL;
    uint64_t active_tok_off = 0ULL;
    uint64_t active_w_off   = 0ULL;
    uint64_t meta_out_off   = 0ULL;
    uint64_t mid_off        = 0ULL;
    uint64_t total_bytes    = 0ULL;
    uint32_t max_slots      = 0u;
    uint32_t max_ae         = 0u;

    static VmoeScratchLayout compute(uint32_t rows, uint32_t top_k, uint32_t n_local, uint32_t inter) noexcept {
        VmoeScratchLayout s{};
        s.max_slots = std::max<uint32_t>(1u, rows);
        s.max_ae    = std::min<uint32_t>(n_local, std::max<uint32_t>(1u, rows * top_k));
        uint64_t off = 0ULL;
        s.active_e_off   = off; off += detail::align_up_256(uint64_t(n_local) * sizeof(int32_t));
        s.active_cnt_off = off; off += detail::align_up_256(uint64_t(n_local) * sizeof(int32_t));
        s.active_tok_off = off; off += detail::align_up_256(uint64_t(s.max_slots) * n_local * sizeof(int32_t));
        s.active_w_off   = off; off += detail::align_up_256(uint64_t(s.max_slots) * n_local * sizeof(float));
        s.meta_out_off   = off; off += detail::align_up_256(uint64_t(kVmoeMetaInts) * sizeof(int32_t));
        s.mid_off        = off; off += detail::align_up_256(uint64_t(inter) * s.max_slots * s.max_ae * sizeof(uint16_t));
        s.total_bytes    = off;
        return s;
    }
};

struct VmoeLayerPlan {
    int32_t                                      layer_idx            = -1;
    bool                                         is_swz               = false;
    bool                                         inline_ready         = false;
    int                                          shared_overlap_mode  = 0;
    bool                                         shared_uses_fp8      = false;
    uint64_t                                     inline_sig           = 0ULL;
    std::array<::ge::TpcLaunchParams, 4>         inline_tpc{};
    std::vector<::ge::MmeDescriptorTemplate>     owned_mme_tmpls;
    std::vector<::ge::ChainOpSpec>               base_ops;
    bool                                         has_deferred_rescale = false;
    ::ge::TpcLaunchParams                        deferred_rescale_tpc{};
    uint64_t                                     deferred_rescale_sig = 0ULL;
    mutable ::ge::PreparedChain                  deferred_rescale_chain{};
    mutable bool                                 chain_has_route      = false;
    mutable ::ge::PreparedChain                  chain{};
};

struct VmoePlanIndex {
    bool                                        attempted           = false;
    bool                                        usable              = false;
    bool                                        all_swz             = false;
    bool                                        inline_enabled      = false;
    bool                                        fp8_mac             = false;
    int                                         shared_overlap_mode = 0;
    bool                                        shared_overlap_fp8  = false;
    uint32_t                                    rows                = 0u;
    uint32_t                                    top_k               = 0u;
    uint32_t                                    n_local             = 0u;
    uint32_t                                    hidden              = 0u;
    uint32_t                                    inter               = 0u;
    uint32_t                                    max_slots           = 0u;
    uint32_t                                    max_ae              = 0u;
    uint64_t                                    epoch               = 0ULL;
    uint64_t                                    scratch_va          = 0ULL;
    uint64_t                                    scratch_bytes       = 0ULL;
    ::ge::ChainBuildOptions                     chain_opts{};
    std::unordered_map<int32_t, VmoeLayerPlan>      layers;
    std::array<const ::ge::PreparedChain*, 128>     layer_chains{};
    std::array<const VmoeLayerPlan*, 128>           layer_plans{};
    std::array<uint8_t, 128>                        layer_mask{};
    // Precomputed skip-block lengths and O(1) dispatch_idx masks for routed MoE skip / inline / rescale.
    std::vector<uint32_t>                       skip_spans;
    std::vector<uint8_t>                        skip_mask;
    std::vector<uint8_t>                        route_mask;
    std::vector<uint8_t>                        deferred_rescale_mask;
};

struct VmoeCache {
    struct KernelSlot {
        RoceFp32Kernel owned{};
        bool           borrowed  = false;
        bool           tried     = false;
        uint64_t       va        = 0ULL;
        uint64_t       code_hash = 0ULL;
        bool           small_vlm = false;

        bool valid() const noexcept { return va != 0ULL; }
    };

    struct ExtractedWeights {
        ::ge::BlockTpcTensor up_w{};
        ::ge::BlockTpcTensor up_sc{};
        ::ge::BlockTpcTensor dn_w{};
        ::ge::BlockTpcTensor dn_sc{};
        uint64_t             up_w_base  = 0ULL;
        uint64_t             up_w_s2    = 0ULL;
        uint64_t             up_w_s3    = 0ULL;
        uint64_t             up_sc_base = 0ULL;
        uint64_t             up_sc_s2   = 0ULL;
        uint64_t             up_sc_s3   = 0ULL;
        uint64_t             dn_w_base  = 0ULL;
        uint64_t             dn_w_s3    = 0ULL;
        uint64_t             dn_sc_base = 0ULL;
        uint64_t             dn_sc_s3   = 0ULL;
        bool                 is_swz     = false;
    };

    // Per-rank self-contained native linear FP8_143 hot-expert HBM bank for `banz_dsv4_mxfp4_vmoe_f8`.
    // Layout per slot matches `banz_dsv4_mxfp4_unpack_sram_f8_pc` (`w1`, `w3`, `w2` contiguous in HBM
    // + FP32 per-channel `c_scale`), indexed at runtime via fixed per-layer `t_hot_map[e, 0]` so
    // adaptive hot-expert updates NEVER change HBM VAs and NEVER invalidate cached PreparedChains!
    // Supports both uniform per-layer allocation and skew-weighted flat global slot pool allocation
    // (`BANZ_DSV41_VMOE_HOT_SKEW_ALLOC=1`) with in-place incremental delta hot-swap
    // (`BANZ_DSV41_VMOE_HOT_DELTA_SWAP=1`).
    struct HotFp8Bank {
        struct LayerSlotInfo {
            int32_t              layer_idx         = -1;
            uint64_t             w_va              = 0ULL;
            uint64_t             cs_va             = 0ULL;
            uint64_t             map_va            = 0ULL;
            size_t               map_off           = 0u;
            ExtractedWeights     src{};
            uint32_t             k_assigned        = 0u;    // Current hot slots assigned to this layer
            uint64_t             last_total_hits   = 0ULL;  // Layer hits observed on last adapt
            uint64_t             last_covered_hits = 0ULL;  // Covered layer hits on last adapt
            float                last_hit_pct      = 0.0f;  // Observed per-layer hit coverage % [0..100]
            std::vector<int32_t>  slot_expert;    // Uniform mode: [k_slots], local_e resident in slot or -1
            std::vector<int32_t>  slot_of;        // [n_local], slot index (local or global) or -1
            std::vector<uint64_t> hit_counts;     // [n_local], combined GPU + external routed picks
            std::vector<uint64_t> ext_hit_counts; // [n_local], cumulative external (CompactMoE) picks
        };

        static constexpr uint32_t                 kBatchExperts         = 16u;
        static constexpr std::array<uint64_t, 3>  kWarmupRefreshSteps   = {64ULL, 256ULL, 1024ULL};
        static constexpr uint64_t                 kRefreshIntervalSteps = 2048ULL;

        bool                       initialized         = false;
        bool                       attempted           = false;
        bool                       adapted             = false;
        bool                       prewarm_flushed     = false;
        bool                       pending_delta_swaps = false;
        bool                       skew_alloc_enabled  = false;
        uint32_t                   n_local            = 0u;
        uint32_t                   hidden             = 0u;
        uint32_t                   inter              = 0u;
        uint32_t                   k_slots            = 0u;
        uint32_t                   total_slots        = 0u;
        uint32_t                   max_k_per_layer    = 0u;
        uint64_t                   mat_bytes          = 0ULL;
        uint64_t                   slot_bytes         = 0ULL;
        uint32_t                   cs_m0_part_elems   = 0u;
        uint32_t                   cs_m1_part_elems   = 0u;
        uint32_t                   cs_slot_elems      = 0u;
        uint32_t                   map_row_elems      = 0u;
        uint64_t                   cc_slot_bytes      = 0ULL;
        uint64_t                   cc_base_va         = 0ULL;
        uint64_t                   maps_bytes         = 0ULL;
        uint64_t                   weights_bytes      = 0ULL;
        uint64_t                   steps_seen         = 0ULL;
        uint64_t                   last_refresh_step  = 0ULL;
        ::ge::HbmAlloc             weights_slab{};
        ::ge::HbmAlloc             scales_slab{};
        ::ge::HbmAlloc             maps_slab{};
        std::vector<uint8_t>       host_maps_storage;
        size_t                     host_maps_base_off = 0u;
        size_t                     host_maps_mapped_b = 0u;
        uint64_t                   host_maps_dev_va   = 0ULL;
        std::vector<LayerSlotInfo> layers;
        std::vector<int32_t>       global_slot_layer;  // Skew mode: [total_slots], layer index `li` or -1
        std::vector<int32_t>       global_slot_expert; // Skew mode: [total_slots], `local_e` or -1
        std::array<int32_t, 128>   layer_lut{};

        HotFp8Bank() { layer_lut.fill(-1); }

        uint32_t bound_slot_count() const noexcept {
            return skew_alloc_enabled ? total_slots : k_slots;
        }

        bool active() const noexcept {
            return initialized && total_slots > 0u && k_slots > 0u &&
                   weights_slab.valid() && scales_slab.valid() && maps_slab.valid();
        }

        const LayerSlotInfo* find_layer(int32_t lid) const noexcept {
            if (!active() || lid < 0 || static_cast<size_t>(lid) >= layer_lut.size()) return nullptr;
            const int32_t li = layer_lut[static_cast<size_t>(lid)];
            return (li >= 0 && static_cast<size_t>(li) < layers.size()) ? &layers[static_cast<size_t>(li)] : nullptr;
        }

        // Per-layer hot-expert coverage percentage [0..100] exposed to external consumers (e.g. CompactMoE)
        // for per-layer Tight-M hot-FP8 bypass gating (`layer_hit_pct >= BANZ_DSV41_COMPACT_MOE_HOT_MIN_PCT`).
        // Returns < 0.0f when inactive or layer is unknown.
        float layer_hit_pct(int32_t lid) const noexcept {
            const LayerSlotInfo* lsi = find_layer(lid);
            if (lsi == nullptr || n_local == 0u) return -1.0f;
            if (adapted && lsi->last_total_hits > 0ULL) {
                return lsi->last_hit_pct;
            }
            return 100.0f * static_cast<float>(lsi->k_assigned) / static_cast<float>(n_local);
        }

        uint32_t layer_k_slots(int32_t lid) const noexcept {
            const LayerSlotInfo* lsi = find_layer(lid);
            return (lsi != nullptr) ? lsi->k_assigned : 0u;
        }

        // O(1) lookup for external FP8 MME consumers (e.g., CompactMoE) sharing this pre-unpacked HBM slab.
        // Slot layout (`w1`, `w3`, `w2` contiguous in native linear `FP8_143` via `banz_dsv4_mxfp4_unpack_sram_f8_pc`
        // Mode 0 + Mode 1) is bit-for-bit identical to CompactMoE's `HotExpertFp8Cache` and `MoeChanScaleTable`.
        bool lookup_for_compact(int32_t lid, uint32_t local_e,
                                uint64_t* w1_va, uint64_t* w3_va, uint64_t* w2_va) const noexcept {
            const LayerSlotInfo* lsi = find_layer(lid);
            if (lsi == nullptr || local_e >= n_local) return false;
            const int32_t slot = lsi->slot_of[local_e];
            if (slot < 0 || static_cast<uint32_t>(slot) >= bound_slot_count()) return false;
            const uint64_t base = lsi->w_va + static_cast<uint64_t>(slot) * slot_bytes;
            if (w1_va != nullptr) *w1_va = base;
            if (w3_va != nullptr) *w3_va = base + mat_bytes;
            if (w2_va != nullptr) *w2_va = base + 2ULL * mat_bytes;
            return true;
        }

        // Exposes stable per-layer `slot_of` pointer + fixed VA geometry for zero-overhead live-coherent
        // inner-loop lookups across adaptive hot-expert swaps (in skew mode `w_va` is the flat global pool
        // base and `k_slots_out` is `total_slots`).
        bool get_layer_view_for_compact(int32_t lid,
                                        const int32_t** slot_of_out,
                                        uint32_t* n_local_out,
                                        uint32_t* k_slots_out,
                                        uint64_t* w_va_out,
                                        uint64_t* slot_bytes_out,
                                        uint64_t* mat_bytes_out) const noexcept {
            const LayerSlotInfo* lsi = find_layer(lid);
            if (lsi == nullptr || lsi->slot_of.size() < n_local || lsi->w_va == 0ULL) return false;
            if (slot_of_out != nullptr) *slot_of_out       = lsi->slot_of.data();
            if (n_local_out != nullptr) *n_local_out       = n_local;
            if (k_slots_out != nullptr) *k_slots_out       = bound_slot_count();
            if (w_va_out != nullptr) *w_va_out             = lsi->w_va;
            if (slot_bytes_out != nullptr) *slot_bytes_out = slot_bytes;
            if (mat_bytes_out != nullptr) *mat_bytes_out   = mat_bytes;
            return true;
        }

        void record_external_layer_counts(int32_t lid, const uint32_t* counts, uint32_t n_local_in) noexcept {
            if (!active() || counts == nullptr || lid < 0 || static_cast<size_t>(lid) >= layer_lut.size()) return;
            const int32_t li = layer_lut[static_cast<size_t>(lid)];
            if (li < 0 || static_cast<size_t>(li) >= layers.size()) return;
            LayerSlotInfo& lsi = layers[static_cast<size_t>(li)];
            const uint32_t n = std::min<uint32_t>(n_local_in, n_local);
            for (uint32_t e = 0u; e < n; ++e) {
                lsi.ext_hit_counts[e] += counts[e];
            }
        }

        void on_external_step_complete() noexcept {
            if (!active()) return;
            ++steps_seen;
        }

        uint8_t* host_maps_ptr() noexcept {
            return host_maps_storage.empty() ? nullptr : (host_maps_storage.data() + host_maps_base_off);
        }

        void clear(::ge::DirectScalCard& dev) noexcept {
            if (dev.is_open()) {
                if (host_maps_dev_va != 0ULL) dev.unmap_host(host_maps_dev_va);
                if (maps_slab.valid()) dev.free_hbm(maps_slab);
                if (scales_slab.valid()) dev.free_hbm(scales_slab);
                if (weights_slab.valid()) dev.free_hbm(weights_slab);
            }
            host_maps_dev_va   = 0ULL;
            host_maps_storage.clear();
            host_maps_base_off = 0u;
            host_maps_mapped_b = 0u;
            maps_slab          = ::ge::HbmAlloc{};
            scales_slab        = ::ge::HbmAlloc{};
            weights_slab       = ::ge::HbmAlloc{};
            layers.clear();
            global_slot_layer.clear();
            global_slot_expert.clear();
            layer_lut.fill(-1);
            initialized         = false;
            attempted           = false;
            adapted             = false;
            prewarm_flushed     = false;
            pending_delta_swaps = false;
            skew_alloc_enabled  = false;
            n_local            = 0u;
            hidden             = 0u;
            inter              = 0u;
            k_slots            = 0u;
            total_slots        = 0u;
            max_k_per_layer    = 0u;
            mat_bytes          = 0ULL;
            slot_bytes         = 0ULL;
            cs_m0_part_elems   = 0u;
            cs_m1_part_elems   = 0u;
            cs_slot_elems      = 0u;
            map_row_elems      = 0u;
            cc_slot_bytes      = 0ULL;
            cc_base_va         = 0ULL;
            maps_bytes         = 0ULL;
            weights_bytes      = 0ULL;
            steps_seen         = 0ULL;
            last_refresh_step  = 0ULL;
        }

        static ::ge::TpcLaunchParams make_unpack_mode0_params(const KernelSlot& unpack_kern,
                                                              uint64_t in_scales_va,
                                                              uint64_t c_code_va,
                                                              uint64_t c_scale_va,
                                                              uint32_t k_dim,
                                                              uint32_t n_dim,
                                                              uint32_t n_tpc) {
            const uint32_t tiles_k = k_dim / 256u;
            const uint32_t kb_dim  = k_dim / 32u;
            const uint32_t box0    = std::max(1u, (n_dim + n_tpc - 1u) / n_tpc);
            ::ge::TpcLaunchParams p{};
            p.kernel_text_hbm_va = unpack_kern.va;
            p.code_hash          = unpack_kern.code_hash;
            p.small_vlm          = unpack_kern.small_vlm;
            p.grid_size[0]       = n_dim;
            p.grid_size[1]       = 1u;
            p.box_size[0]        = box0;
            p.box_size[1]        = 1u;
            p.tensors.reserve(5u);
            p.tensors.push_back(binders::to_block(binders::tensor_2d(in_scales_va, ::ge::kTpcDtUint8, 1u, 1u)));
            p.tensors.push_back(binders::to_block(binders::tensor_2d(in_scales_va, ::ge::kTpcDtUint8, kb_dim, n_dim)));
            p.tensors.push_back(binders::to_block(binders::tensor_2d(c_code_va, ::ge::kTpcDtUint8, 1u, 1u)));
            p.tensors.push_back(binders::to_block(binders::tensor_2d(c_code_va, ::ge::kTpcDtUint8, n_dim, 1u)));
            p.tensors.push_back(binders::to_block(binders::tensor_2d(c_scale_va, ::ge::kTpcDtFp32, n_dim, 1u)));
            p.srfs = {tiles_k, n_dim, 0u};
            return p;
        }

        static ::ge::TpcLaunchParams make_unpack_mode1_params(const KernelSlot& unpack_kern,
                                                              uint64_t in_packed_w_va,
                                                              uint64_t in_scales_va,
                                                              uint64_t out_f8_va,
                                                              uint64_t c_code_va,
                                                              uint64_t c_scale_va,
                                                              uint32_t k_dim,
                                                              uint32_t n_dim,
                                                              uint32_t n_tpc) {
            const uint32_t tiles_k = k_dim / 256u;
            const uint32_t box1    = std::max(1u, (n_dim + n_tpc - 1u) / n_tpc);
            ::ge::TpcLaunchParams p{};
            p.kernel_text_hbm_va = unpack_kern.va;
            p.code_hash          = unpack_kern.code_hash;
            p.small_vlm          = unpack_kern.small_vlm;
            p.grid_size[0]       = tiles_k;
            p.grid_size[1]       = n_dim;
            p.box_size[0]        = tiles_k;
            p.box_size[1]        = box1;
            p.tensors.reserve(5u);
            p.tensors.push_back(binders::to_block(binders::tensor_2d(in_packed_w_va, ::ge::kTpcDtUint8, k_dim / 2u, n_dim)));
            p.tensors.push_back(binders::to_block(binders::tensor_2d(in_scales_va, ::ge::kTpcDtUint8, k_dim / 32u, n_dim)));
            p.tensors.push_back(binders::to_block(binders::tensor_2d(out_f8_va, ::ge::kTpcDtFp8_143, k_dim, n_dim)));
            p.tensors.push_back(binders::to_block(binders::tensor_2d(c_code_va, ::ge::kTpcDtUint8, n_dim, 1u)));
            p.tensors.push_back(binders::to_block(binders::tensor_2d(c_scale_va, ::ge::kTpcDtFp32, n_dim, 1u)));
            p.srfs = {tiles_k, n_dim, 1u};
            return p;
        }

        struct UnpackJob {
            size_t   li       = 0u;
            uint32_t slot_idx = 0u;
            uint32_t local_e  = 0u;
        };

        bool run_unpack_jobs(::ge::DirectScalCard& dev, const KernelSlot& unpack_kern,
                             const std::vector<UnpackJob>& jobs, uint32_t n_tpc, std::string* err) const {
            if (jobs.empty()) return true;
            if (!unpack_kern.valid() || !dev.is_open()) {
                if (err != nullptr) *err = "vmoe hot_fp8: unpack kernel unavailable";
                return false;
            }
            ::ge::ChainBuildOptions opts{};
            opts.in_chain_sob_reset           = true;
            opts.enable_qman_delta_compaction = false;
            opts.enable_qman_compaction       = true;

            const uint64_t cc_m0_b = detail::align_up_256(uint64_t(inter));
            const uint64_t cs_slot_b = uint64_t(cs_slot_elems) * sizeof(float);
            const uint64_t cs_m0_b   = uint64_t(cs_m0_part_elems) * sizeof(float);

            std::vector<::ge::ChainOpSpec> ops;
            ops.reserve(size_t(kBatchExperts) * 6u);
            size_t cursor = 0u;
            while (cursor < jobs.size()) {
                const size_t take = std::min<size_t>(kBatchExperts, jobs.size() - cursor);
                ops.clear();
                // Phase 1: Mode 0 (compute_chan_scale) for all `take` experts in parallel-friendly sequence.
                for (size_t b = 0u; b < take; ++b) {
                    const UnpackJob& jb       = jobs[cursor + b];
                    const LayerSlotInfo& lsi  = layers[jb.li];
                    const uint64_t cc_va      = cc_base_va + uint64_t(b) * cc_slot_bytes;
                    const uint64_t cc_w1      = cc_va;
                    const uint64_t cc_w3      = cc_va + cc_m0_b;
                    const uint64_t cc_w2      = cc_va + 2ULL * cc_m0_b;
                    const uint64_t cs_base    = lsi.cs_va + uint64_t(jb.slot_idx) * cs_slot_b;
                    const uint64_t cs_w1      = cs_base;
                    const uint64_t cs_w3      = cs_base + cs_m0_b;
                    const uint64_t cs_w2      = cs_base + 2ULL * cs_m0_b;
                    const uint64_t sc_w1      = lsi.src.up_sc_base + uint64_t(jb.local_e) * lsi.src.up_sc_s3;
                    const uint64_t sc_w3      = sc_w1 + lsi.src.up_sc_s2;
                    const uint64_t sc_w2      = lsi.src.dn_sc_base + uint64_t(jb.local_e) * lsi.src.dn_sc_s3;

                    auto push_op = [&](const ::ge::TpcLaunchParams& tp, ::ge::ChainBarrierMode wait) {
                        ::ge::ChainOpSpec cop{};
                        cop.engine_group = ::ge::kScalGroupTpc;
                        cop.wait_before  = wait;
                        cop.signal_after = true;
                        cop.tpc          = tp;
                        ops.push_back(std::move(cop));
                    };
                    push_op(make_unpack_mode0_params(unpack_kern, sc_w1, cc_w1, cs_w1, hidden, inter, n_tpc),
                            ::ge::ChainBarrierMode::kNone);
                    push_op(make_unpack_mode0_params(unpack_kern, sc_w3, cc_w3, cs_w3, hidden, inter, n_tpc),
                            ::ge::ChainBarrierMode::kNone);
                    push_op(make_unpack_mode0_params(unpack_kern, sc_w2, cc_w2, cs_w2, inter, hidden, n_tpc),
                            ::ge::ChainBarrierMode::kNone);
                }
                // Phase 2: Mode 1 (SWZ-0x100 -> linear FP8_143 HBM unpack) after single TPC barrier.
                for (size_t b = 0u; b < take; ++b) {
                    const UnpackJob& jb      = jobs[cursor + b];
                    const LayerSlotInfo& lsi = layers[jb.li];
                    const uint64_t cc_va     = cc_base_va + uint64_t(b) * cc_slot_bytes;
                    const uint64_t cc_w1     = cc_va;
                    const uint64_t cc_w3     = cc_va + cc_m0_b;
                    const uint64_t cc_w2     = cc_va + 2ULL * cc_m0_b;
                    const uint64_t cs_base   = lsi.cs_va + uint64_t(jb.slot_idx) * cs_slot_b;
                    const uint64_t cs_w1     = cs_base;
                    const uint64_t cs_w3     = cs_base + cs_m0_b;
                    const uint64_t cs_w2     = cs_base + 2ULL * cs_m0_b;
                    const uint64_t w_base    = lsi.w_va + uint64_t(jb.slot_idx) * slot_bytes;
                    const uint64_t dst_w1    = w_base;
                    const uint64_t dst_w3    = w_base + mat_bytes;
                    const uint64_t dst_w2    = w_base + 2ULL * mat_bytes;
                    const uint64_t src_w1    = lsi.src.up_w_base + uint64_t(jb.local_e) * lsi.src.up_w_s3;
                    const uint64_t src_w3    = src_w1 + lsi.src.up_w_s2;
                    const uint64_t src_sc1   = lsi.src.up_sc_base + uint64_t(jb.local_e) * lsi.src.up_sc_s3;
                    const uint64_t src_sc3   = src_sc1 + lsi.src.up_sc_s2;
                    const uint64_t src_w2    = lsi.src.dn_w_base + uint64_t(jb.local_e) * lsi.src.dn_w_s3;
                    const uint64_t src_sc2   = lsi.src.dn_sc_base + uint64_t(jb.local_e) * lsi.src.dn_sc_s3;

                    auto push_op = [&](const ::ge::TpcLaunchParams& tp, ::ge::ChainBarrierMode wait) {
                        ::ge::ChainOpSpec cop{};
                        cop.engine_group = ::ge::kScalGroupTpc;
                        cop.wait_before  = wait;
                        cop.signal_after = true;
                        cop.tpc          = tp;
                        ops.push_back(std::move(cop));
                    };
                    push_op(make_unpack_mode1_params(unpack_kern, src_w1, src_sc1, dst_w1, cc_w1, cs_w1, hidden, inter, n_tpc),
                            (b == 0u) ? ::ge::ChainBarrierMode::kWaitTpc : ::ge::ChainBarrierMode::kNone);
                    push_op(make_unpack_mode1_params(unpack_kern, src_w3, src_sc3, dst_w3, cc_w3, cs_w3, hidden, inter, n_tpc),
                            ::ge::ChainBarrierMode::kNone);
                    push_op(make_unpack_mode1_params(unpack_kern, src_w2, src_sc2, dst_w2, cc_w2, cs_w2, inter, hidden, n_tpc),
                            ::ge::ChainBarrierMode::kNone);
                }
                if (!dev.launch_temp_chain_sync(ops, opts, err, 15000.0)) return false;
                cursor += take;
            }
            return true;
        }

        bool upload_maps(::ge::DirectScalCard& dev, bool zero_hits, std::string* err) {
            uint8_t* ptr = host_maps_ptr();
            if (ptr == nullptr || host_maps_dev_va == 0ULL || !maps_slab.valid()) return false;
            const size_t row_b = size_t(map_row_elems) * sizeof(int32_t);
            for (const LayerSlotInfo& lsi : layers) {
                int32_t* row0 = reinterpret_cast<int32_t*>(ptr + lsi.map_off);
                for (uint32_t e = 0u; e < map_row_elems; ++e) {
                    row0[e] = (e < n_local) ? lsi.slot_of[e] : -1;
                }
                if (zero_hits) {
                    std::memset(ptr + lsi.map_off + row_b, 0, row_b);
                }
            }
            return dev.memcpy_h2d(maps_slab.dev_va, host_maps_dev_va, maps_bytes, nullptr, err);
        }

        bool ensure_initialized(::ge::DirectScalCard& dev,
                                const std::vector<int32_t>& lids,
                                const std::vector<ExtractedWeights>& ews,
                                const KernelSlot& unpack_kern,
                                uint32_t n_local_in,
                                uint32_t hidden_in,
                                uint32_t inter_in,
                                uint32_t n_tpc,
                                uint32_t rank,
                                std::string* err) {
            if (initialized) return true;
            if (attempted) return false;
            attempted = true;

            const uint32_t budget_mib = vmoe_hot_fp8_mib();
            if (budget_mib == 0u || lids.empty() || lids.size() != ews.size() || !unpack_kern.valid() ||
                n_local_in == 0u || hidden_in == 0u || inter_in == 0u ||
                (hidden_in % 256u) != 0u || (inter_in % 256u) != 0u) {
                return false;
            }
            for (const ExtractedWeights& ew : ews) {
                if (!ew.is_swz || ew.up_w_base == 0ULL || ew.dn_w_base == 0ULL) return false;
            }

            const uint64_t m_bytes    = detail::align_up_256(uint64_t(hidden_in) * uint64_t(inter_in));
            const uint64_t s_bytes    = m_bytes * 3ULL;
            if (s_bytes > std::numeric_limits<uint32_t>::max()) return false;

            const uint32_t n_layers  = static_cast<uint32_t>(lids.size());
            const bool     is_mtp    = (n_layers <= 8u);
            const bool     is_auto   = (budget_mib == kVmoeHotFp8BudgetAuto);
            const bool     want_skew = vmoe_hot_skew_alloc_on() && !is_mtp && (n_layers > 1u);
            const uint64_t per_k_b   = s_bytes * uint64_t(n_layers);
            if (per_k_b == 0ULL) return false;

            const uint32_t cs_m0_e = (inter_in + 63u) & ~63u;
            const uint32_t cs_m1_e = (hidden_in + 63u) & ~63u;
            const uint32_t cs_sl_e = 2u * cs_m0_e + cs_m1_e;
            const uint64_t cs_sl_b = uint64_t(cs_sl_e) * sizeof(float);
            const uint64_t cc_m0_b = detail::align_up_256(uint64_t(inter_in));
            const uint64_t cc_m1_b = detail::align_up_256(uint64_t(hidden_in));
            const uint64_t cc_sl_b = 2ULL * cc_m0_b + cc_m1_b;
            const uint64_t cc_tot  = uint64_t(kBatchExperts) * cc_sl_b;
            const uint32_t mr_e    = (n_local_in + 63u) & ~63u;
            const uint64_t m_tot   = detail::align_up_256(uint64_t(n_layers) * 2ULL * uint64_t(mr_e) * sizeof(int32_t));

            // Keep a strict configurable HBM reserve (default 1.5 GiB on Backbone via
            // BANZ_DSV41_VMOE_HOT_RESERVE_GIB / 512 MiB on MTP) so b=2048 prefill scratch,
            // EPLB & MTP hot_fp8 never OOM.
            const double   reserve_gib = is_mtp ? 0.5 : vmoe_hot_reserve_gib();
            const uint64_t reserve_bytes =
                is_mtp ? (512ULL * 1024ULL * 1024ULL)
                       : (static_cast<uint64_t>(std::llround(reserve_gib * 1024.0)) * 1024ULL * 1024ULL);

            uint32_t eff_budget_mib = 0u;
            uint32_t alloc_total    = 0u;
            uint32_t k_uniform      = 0u;
            uint32_t skew_max_k     = std::min<uint32_t>(n_local_in, kVmoeHotSkewMaxPerLayer);
            std::string aerr;

            if (want_skew) {
                uint32_t ts_cap = 0u;
                if (is_auto) {
                    ts_cap         = n_layers * skew_max_k;
                    eff_budget_mib = static_cast<uint32_t>((uint64_t(ts_cap) * s_bytes) / (1024ULL * 1024ULL));
                } else {
                    eff_budget_mib          = budget_mib;
                    const uint64_t budget_b = static_cast<uint64_t>(eff_budget_mib) * 1024ULL * 1024ULL;
                    ts_cap = static_cast<uint32_t>(
                        std::min<uint64_t>(budget_b / s_bytes, uint64_t(n_layers) * uint64_t(skew_max_k)));
                }
                if (ts_cap < n_layers) return false;

                ::ge::HbmAlloc reserve_guard = dev.alloc_hbm(reserve_bytes, nullptr);
                if (reserve_guard.valid()) {
                    // Binary search exact largest flat global slot pool in [n_layers..ts_cap] fitting
                    // inside `free_hbm - reserve_bytes` (zero per-layer quantization waste).
                    uint32_t lo = n_layers, hi = ts_cap, best_ts = 0u;
                    while (lo <= hi) {
                        const uint32_t mid  = lo + ((hi - lo) >> 1u);
                        const uint64_t p_wb = uint64_t(mid) * s_bytes;
                        const uint64_t p_sb = detail::align_up_256(uint64_t(mid) * cs_sl_b + cc_tot);
                        ::ge::HbmAlloc probe = dev.alloc_hbm(p_wb + p_sb + m_tot, nullptr);
                        if (probe.valid()) {
                            dev.free_hbm(probe);
                            best_ts = mid;
                            lo      = mid + 1u;
                        } else {
                            if (mid <= n_layers) break;
                            hi = mid - 1u;
                        }
                    }
                    uint32_t ts = best_ts;
                    while (ts >= n_layers) {
                        const uint64_t wb = uint64_t(ts) * s_bytes;
                        const uint64_t sb = detail::align_up_256(uint64_t(ts) * cs_sl_b + cc_tot);
                        ::ge::HbmAlloc wa = dev.alloc_hbm(wb, &aerr);
                        if (wa.valid()) {
                            ::ge::HbmAlloc sa = dev.alloc_hbm(sb, &aerr);
                            if (sa.valid()) {
                                ::ge::HbmAlloc ma = dev.alloc_hbm(m_tot, &aerr);
                                if (ma.valid()) {
                                    weights_slab  = wa;
                                    scales_slab   = sa;
                                    maps_slab     = ma;
                                    weights_bytes = wb;
                                    alloc_total   = ts;
                                    k_uniform     = ts / n_layers;
                                    break;
                                }
                                dev.free_hbm(sa);
                            }
                            dev.free_hbm(wa);
                        }
                        --ts;
                    }
                    dev.free_hbm(reserve_guard);
                } else {
                    char msg[128];
                    std::snprintf(msg, sizeof(msg),
                                  "insufficient HBM headroom (<%.2f GiB free for vmoe hot_fp8 skew pool)",
                                  reserve_gib);
                    aerr = msg;
                }
            } else {
                uint32_t k_max = 0u;
                if (is_auto) {
                    if (is_mtp) {
                        eff_budget_mib          = 1536u;
                        const uint64_t budget_b = static_cast<uint64_t>(eff_budget_mib) * 1024ULL * 1024ULL;
                        k_max = static_cast<uint32_t>(std::min<uint64_t>(budget_b / per_k_b, n_local_in));
                    } else {
                        // Auto-size Backbone to `free_hbm - reserve_gib` reserve, capped at min(n_local, 16)
                        // experts/layer so b=2048 FP8 scratch, EPLB, and MTP hot_fp8 never OOM.
                        k_max          = std::min<uint32_t>(n_local_in, 16u);
                        eff_budget_mib = static_cast<uint32_t>((uint64_t(k_max) * per_k_b) / (1024ULL * 1024ULL));
                    }
                } else {
                    eff_budget_mib          = is_mtp ? std::min<uint32_t>(budget_mib, 1536u) : budget_mib;
                    const uint64_t budget_b = static_cast<uint64_t>(eff_budget_mib) * 1024ULL * 1024ULL;
                    k_max = static_cast<uint32_t>(std::min<uint64_t>(budget_b / per_k_b, n_local_in));
                }
                if (k_max == 0u) return false;

                ::ge::HbmAlloc reserve_guard = dev.alloc_hbm(reserve_bytes, nullptr);
                uint32_t k = k_max;
                if (reserve_guard.valid()) {
                    if (is_auto && !is_mtp && k_max > 2u) {
                        // Binary search largest k in [1..k_max] fitting inside `free_hbm - reserve_bytes`
                        // (freeing each probe before the next so probing never fragments HBM).
                        uint32_t lo = 1u, hi = k_max, best_k = 0u;
                        while (lo <= hi) {
                            const uint32_t mid  = lo + ((hi - lo) >> 1u);
                            const uint64_t p_wb = uint64_t(mid) * per_k_b;
                            const uint64_t p_sb = detail::align_up_256(uint64_t(n_layers) * uint64_t(mid) * cs_sl_b + cc_tot);
                            ::ge::HbmAlloc probe = dev.alloc_hbm(p_wb + p_sb + m_tot, nullptr);
                            if (probe.valid()) {
                                dev.free_hbm(probe);
                                best_k = mid;
                                lo     = mid + 1u;
                            } else {
                                if (mid <= 1u) break;
                                hi = mid - 1u;
                            }
                        }
                        k = best_k;
                    }
                    while (k > 0u) {
                        const uint64_t wb = uint64_t(k) * per_k_b;
                        const uint64_t sb = detail::align_up_256(uint64_t(n_layers) * uint64_t(k) * cs_sl_b + cc_tot);
                        ::ge::HbmAlloc wa = dev.alloc_hbm(wb, &aerr);
                        if (wa.valid()) {
                            ::ge::HbmAlloc sa = dev.alloc_hbm(sb, &aerr);
                            if (sa.valid()) {
                                ::ge::HbmAlloc ma = dev.alloc_hbm(m_tot, &aerr);
                                if (ma.valid()) {
                                    weights_slab  = wa;
                                    scales_slab   = sa;
                                    maps_slab     = ma;
                                    weights_bytes = wb;
                                    k_uniform     = k;
                                    alloc_total   = k * n_layers;
                                    break;
                                }
                                dev.free_hbm(sa);
                            }
                            dev.free_hbm(wa);
                        }
                        --k;
                    }
                    dev.free_hbm(reserve_guard);
                } else {
                    if (is_mtp) {
                        aerr = "insufficient HBM headroom (<512 MiB free for MTP vmoe hot_fp8)";
                    } else {
                        char msg[128];
                        std::snprintf(msg, sizeof(msg),
                                      "insufficient HBM headroom (<%.2f GiB free for vmoe hot_fp8)",
                                      reserve_gib);
                        aerr = msg;
                    }
                }
            }

            if (alloc_total == 0u || k_uniform == 0u || !weights_slab.valid() || !scales_slab.valid() || !maps_slab.valid()) {
                if (rank == 0u) {
                    if (is_auto) {
                        std::fprintf(stderr,
                                     "[WARN] vmoe: BANZ_DSV41_VMOE_HOT_FP8_MIB=auto (layers=%u, skew=%d) HBM alloc failed (%s); disabled\n",
                                     n_layers, want_skew ? 1 : 0, aerr.c_str());
                    } else {
                        std::fprintf(stderr,
                                     "[WARN] vmoe: BANZ_DSV41_VMOE_HOT_FP8_MIB=%u (eff=%u, layers=%u, skew=%d) HBM alloc failed (%s); disabled\n",
                                     budget_mib, eff_budget_mib, n_layers, want_skew ? 1 : 0, aerr.c_str());
                    }
                }
                if (err != nullptr) *err = aerr;
                return false;
            }

            // Page-align host staging buffer for zero-copy PDMA upload/download of per-layer hot maps.
            constexpr size_t kPageAlign = 4096u;
            host_maps_mapped_b = ((size_t(m_tot) + kPageAlign - 1u) / kPageAlign) * kPageAlign;
            host_maps_storage.assign(host_maps_mapped_b + kPageAlign - 1u, 0u);
            const uintptr_t raw_p = reinterpret_cast<uintptr_t>(host_maps_storage.data());
            host_maps_base_off    = (kPageAlign - (raw_p % kPageAlign)) % kPageAlign;
            host_maps_dev_va      = dev.map_host(host_maps_ptr(), host_maps_mapped_b, &aerr);
            if (host_maps_dev_va == 0ULL) {
                clear(dev);
                attempted = true;
                if (rank == 0u) {
                    std::fprintf(stderr, "[WARN] vmoe: hot_fp8 map_host failed (%s); disabled\n", aerr.c_str());
                }
                if (err != nullptr) *err = aerr;
                return false;
            }

            skew_alloc_enabled = want_skew;
            n_local            = n_local_in;
            hidden             = hidden_in;
            inter              = inter_in;
            k_slots            = k_uniform;
            total_slots        = alloc_total;
            max_k_per_layer    = want_skew ? skew_max_k : k_uniform;
            mat_bytes          = m_bytes;
            slot_bytes         = s_bytes;
            cs_m0_part_elems   = cs_m0_e;
            cs_m1_part_elems   = cs_m1_e;
            cs_slot_elems      = cs_sl_e;
            map_row_elems      = mr_e;
            cc_slot_bytes      = cc_sl_b;
            cc_base_va         = scales_slab.dev_va + uint64_t(total_slots) * cs_sl_b;
            maps_bytes         = m_tot;
            layer_lut.fill(-1);

            layers.clear();
            layers.resize(lids.size());
            global_slot_layer.clear();
            global_slot_expert.clear();
            const size_t layer_map_b = 2u * size_t(map_row_elems) * sizeof(int32_t);
            std::vector<UnpackJob> init_jobs;
            init_jobs.reserve(size_t(total_slots));

            uint32_t boot_min_k = std::numeric_limits<uint32_t>::max();
            uint32_t boot_max_k = 0u;
            if (skew_alloc_enabled) {
                global_slot_layer.assign(total_slots, -1);
                global_slot_expert.assign(total_slots, -1);
                const uint32_t q   = total_slots / n_layers;
                const uint32_t rem = total_slots % n_layers;
                uint32_t g_cursor  = 0u;
                for (size_t li = 0u; li < lids.size(); ++li) {
                    LayerSlotInfo& lsi = layers[li];
                    lsi.layer_idx = lids[li];
                    lsi.w_va      = weights_slab.dev_va;
                    lsi.cs_va     = scales_slab.dev_va;
                    lsi.map_off   = li * layer_map_b;
                    lsi.map_va    = maps_slab.dev_va + uint64_t(lsi.map_off);
                    lsi.src       = ews[li];
                    lsi.slot_expert.clear();
                    lsi.slot_of.assign(n_local, -1);
                    lsi.hit_counts.assign(n_local, 0ULL);
                    lsi.ext_hit_counts.assign(n_local, 0ULL);
                    const uint32_t k_init = std::min<uint32_t>(
                        max_k_per_layer, q + (static_cast<uint32_t>(li) < rem ? 1u : 0u));
                    lsi.k_assigned = k_init;
                    lsi.last_hit_pct = 100.0f * static_cast<float>(k_init) / static_cast<float>(n_local);
                    boot_min_k = std::min(boot_min_k, k_init);
                    boot_max_k = std::max(boot_max_k, k_init);
                    for (uint32_t e = 0u; e < k_init && g_cursor < total_slots; ++e) {
                        const uint32_t g = g_cursor++;
                        global_slot_layer[g]  = static_cast<int32_t>(li);
                        global_slot_expert[g] = static_cast<int32_t>(e);
                        lsi.slot_of[e]        = static_cast<int32_t>(g);
                        init_jobs.push_back(UnpackJob{li, g, e});
                    }
                    if (lsi.layer_idx >= 0 && static_cast<size_t>(lsi.layer_idx) < layer_lut.size()) {
                        layer_lut[static_cast<size_t>(lsi.layer_idx)] = static_cast<int32_t>(li);
                    }
                }
            } else {
                const uint64_t layer_w_stride  = uint64_t(k_slots) * slot_bytes;
                const uint64_t layer_cs_stride = uint64_t(k_slots) * cs_sl_b;
                boot_min_k = k_slots;
                boot_max_k = k_slots;
                for (size_t li = 0u; li < lids.size(); ++li) {
                    LayerSlotInfo& lsi = layers[li];
                    lsi.layer_idx  = lids[li];
                    lsi.w_va       = weights_slab.dev_va + uint64_t(li) * layer_w_stride;
                    lsi.cs_va      = scales_slab.dev_va + uint64_t(li) * layer_cs_stride;
                    lsi.map_off    = li * layer_map_b;
                    lsi.map_va     = maps_slab.dev_va + uint64_t(lsi.map_off);
                    lsi.src        = ews[li];
                    lsi.k_assigned = k_slots;
                    lsi.last_hit_pct = 100.0f * static_cast<float>(k_slots) / static_cast<float>(n_local);
                    lsi.slot_expert.assign(k_slots, -1);
                    lsi.slot_of.assign(n_local, -1);
                    lsi.hit_counts.assign(n_local, 0ULL);
                    lsi.ext_hit_counts.assign(n_local, 0ULL);
                    for (uint32_t s = 0u; s < k_slots; ++s) {
                        lsi.slot_expert[s] = static_cast<int32_t>(s);
                        lsi.slot_of[s]     = static_cast<int32_t>(s);
                        init_jobs.push_back(UnpackJob{li, s, s});
                    }
                    if (lsi.layer_idx >= 0 && static_cast<size_t>(lsi.layer_idx) < layer_lut.size()) {
                        layer_lut[static_cast<size_t>(lsi.layer_idx)] = static_cast<int32_t>(li);
                    }
                }
            }

            const auto t0 = std::chrono::steady_clock::now();
            std::string uerr;
            if (!run_unpack_jobs(dev, unpack_kern, init_jobs, n_tpc, &uerr) ||
                !upload_maps(dev, /*zero_hits=*/true, &uerr)) {
                clear(dev);
                attempted = true;
                if (rank == 0u) {
                    std::fprintf(stderr, "[WARN] vmoe: hot_fp8 boot unpack failed (%s); disabled\n", uerr.c_str());
                }
                if (err != nullptr) *err = uerr;
                return false;
            }
            const double init_ms =
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            initialized = true;
            if (rank == 0u) {
                const uint64_t adapt_int = vmoe_hot_fp8_adapt_interval();
                const uint32_t max_swap  = vmoe_hot_fp8_max_swap();
                if (is_auto) {
                    std::fprintf(stderr,
                                 "[INFO] dsv41 vmoe hot_fp8_bank: enabled (budget=auto, alloc=%.1f MiB, "
                                 "reserve=%.2f GiB, skew=%d, delta=%d, adapt_int=%llu, max_swap=%u, "
                                 "k=%u..%u/%u x %u layers = %u slots, boot_unpack=%.2f ms)\n",
                                 static_cast<double>(weights_bytes) / (1024.0 * 1024.0),
                                 static_cast<double>(reserve_bytes) / (1024.0 * 1024.0 * 1024.0),
                                 skew_alloc_enabled ? 1 : 0, vmoe_hot_delta_swap_on() ? 1 : 0,
                                 static_cast<unsigned long long>(adapt_int), max_swap,
                                 boot_min_k, boot_max_k, n_local, n_layers, total_slots, init_ms);
                } else {
                    std::fprintf(stderr,
                                 "[INFO] dsv41 vmoe hot_fp8_bank: enabled (budget=%u MiB, alloc=%.1f MiB, "
                                 "reserve=%.2f GiB, skew=%d, delta=%d, adapt_int=%llu, max_swap=%u, "
                                 "k=%u..%u/%u x %u layers = %u slots, boot_unpack=%.2f ms)\n",
                                 eff_budget_mib, static_cast<double>(weights_bytes) / (1024.0 * 1024.0),
                                 static_cast<double>(reserve_bytes) / (1024.0 * 1024.0 * 1024.0),
                                 skew_alloc_enabled ? 1 : 0, vmoe_hot_delta_swap_on() ? 1 : 0,
                                 static_cast<unsigned long long>(adapt_int), max_swap,
                                 boot_min_k, boot_max_k, n_local, n_layers, total_slots, init_ms);
                }
            }
            return true;
        }

        // Optional external seeding (e.g., from pre-profiled routing histograms or CompactMoE hot lists).
        bool seed_hot_experts(::ge::DirectScalCard& dev,
                              const KernelSlot& unpack_kern,
                              const std::vector<std::vector<uint32_t>>& hot_eids_per_layer,
                              uint32_t n_tpc,
                              uint32_t rank,
                              std::string* err) {
            if (!active()) return false;
            if (!dev.wait_chain(err, 5000.0)) return false;
            std::vector<UnpackJob> jobs;
            for (size_t li = 0u; li < layers.size(); ++li) {
                LayerSlotInfo& lsi = layers[li];
                const size_t idx = (lsi.layer_idx >= 0 && static_cast<size_t>(lsi.layer_idx) < hot_eids_per_layer.size())
                                       ? static_cast<size_t>(lsi.layer_idx)
                                       : li;
                if (idx >= hot_eids_per_layer.size()) continue;
                const uint32_t cap_k = skew_alloc_enabled ? lsi.k_assigned : k_slots;
                if (cap_k == 0u) continue;
                std::vector<uint32_t> want;
                want.reserve(cap_k);
                for (uint32_t e : hot_eids_per_layer[idx]) {
                    if (e < n_local && std::find(want.begin(), want.end(), e) == want.end()) {
                        want.push_back(e);
                        if (want.size() == cap_k) break;
                    }
                }
                if (want.empty()) continue;

                if (skew_alloc_enabled) {
                    std::vector<uint32_t> layer_gslots;
                    layer_gslots.reserve(cap_k);
                    for (uint32_t g = 0u; g < total_slots; ++g) {
                        if (global_slot_layer[g] == static_cast<int32_t>(li)) {
                            layer_gslots.push_back(g);
                        }
                    }
                    std::vector<uint8_t> keep_pos(layer_gslots.size(), 0u);
                    std::vector<uint32_t> incoming;
                    for (uint32_t e : want) {
                        const int32_t cur_g = lsi.slot_of[e];
                        bool found = false;
                        if (cur_g >= 0 && static_cast<uint32_t>(cur_g) < total_slots) {
                            for (size_t pi = 0u; pi < layer_gslots.size(); ++pi) {
                                if (layer_gslots[pi] == static_cast<uint32_t>(cur_g)) {
                                    keep_pos[pi] = 1u;
                                    found = true;
                                    break;
                                }
                            }
                        }
                        if (!found) incoming.push_back(e);
                    }
                    size_t inc_i = 0u;
                    for (size_t pi = 0u; pi < layer_gslots.size() && inc_i < incoming.size(); ++pi) {
                        if (keep_pos[pi]) continue;
                        const uint32_t g     = layer_gslots[pi];
                        const int32_t  old_e = global_slot_expert[g];
                        if (old_e >= 0 && static_cast<uint32_t>(old_e) < n_local) {
                            lsi.slot_of[static_cast<size_t>(old_e)] = -1;
                        }
                        const uint32_t new_e = incoming[inc_i++];
                        global_slot_expert[g] = static_cast<int32_t>(new_e);
                        lsi.slot_of[new_e]    = static_cast<int32_t>(g);
                        jobs.push_back(UnpackJob{li, g, new_e});
                    }
                } else {
                    std::vector<uint8_t> keep_slot(k_slots, 0u);
                    std::vector<uint32_t> incoming;
                    for (uint32_t e : want) {
                        const int32_t cur_s = lsi.slot_of[e];
                        if (cur_s >= 0 && static_cast<uint32_t>(cur_s) < k_slots) {
                            keep_slot[static_cast<size_t>(cur_s)] = 1u;
                        } else {
                            incoming.push_back(e);
                        }
                    }
                    size_t inc_i = 0u;
                    for (uint32_t s = 0u; s < k_slots && inc_i < incoming.size(); ++s) {
                        if (keep_slot[s]) continue;
                        const int32_t old_e = lsi.slot_expert[s];
                        if (old_e >= 0 && static_cast<uint32_t>(old_e) < n_local) {
                            lsi.slot_of[static_cast<size_t>(old_e)] = -1;
                        }
                        const uint32_t new_e = incoming[inc_i++];
                        lsi.slot_expert[s] = static_cast<int32_t>(new_e);
                        lsi.slot_of[new_e] = static_cast<int32_t>(s);
                        jobs.push_back(UnpackJob{li, s, new_e});
                    }
                }
            }
            if (jobs.empty()) return true;
            const auto t0 = std::chrono::steady_clock::now();
            if (!run_unpack_jobs(dev, unpack_kern, jobs, n_tpc, err) ||
                !upload_maps(dev, /*zero_hits=*/false, err)) {
                return false;
            }
            adapted = true;
            if (rank == 0u) {
                const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                std::fprintf(stderr, "[INFO] dsv41 vmoe hot_fp8_bank: seeded %zu/%u slots in %.2f ms\n",
                             jobs.size(), total_slots, ms);
            }
            return true;
        }

        // Pure-CPU skew-weighted variable-k_L global slot pool planner + incremental delta hot-swap.
        // Assigns k_L in [1..max_k_per_layer] greedily by global marginal routing gain across all layers
        // (guaranteed >= 1 slot/layer, capped at max_k_per_layer), preserving surviving (layer, expert)
        // entries IN-PLACE when `delta_swap == true` so only newly promoted entries are unpacked.
        static void plan_skew_delta_adapt(std::vector<LayerSlotInfo>& layers_io,
                                          std::vector<int32_t>& gslot_layer_io,
                                          std::vector<int32_t>& gslot_expert_io,
                                          uint32_t n_local_in,
                                          uint32_t total_slots_in,
                                          uint32_t max_k_in,
                                          bool greedy_promote,
                                          bool delta_swap,
                                          std::vector<UnpackJob>& jobs_out,
                                          uint64_t& covered_hits_out,
                                          uint32_t& min_k_out,
                                          uint32_t& max_k_out,
                                          uint32_t max_swaps = 0u,
                                          bool* capped_out = nullptr) {
            jobs_out.clear();
            covered_hits_out = 0ULL;
            min_k_out        = 0u;
            max_k_out        = 0u;
            if (capped_out != nullptr) *capped_out = false;
            const size_t n_layers = layers_io.size();
            if (n_layers == 0u || n_local_in == 0u || total_slots_in < n_layers || max_k_in == 0u) return;

            const uint32_t max_k = std::min<uint32_t>(n_local_in, max_k_in);

            // Step 1: Guaranteed minimum 1 slot per layer (hottest expert; tie-break prefers resident).
            std::vector<std::vector<uint8_t>> want(n_layers, std::vector<uint8_t>(n_local_in, 0u));
            std::vector<uint32_t>             best_e_of_layer(n_layers, 0u);
            std::vector<uint32_t>             target_k(n_layers, 0u);
            uint32_t                          rem_slots = total_slots_in;

            for (size_t li = 0u; li < n_layers; ++li) {
                const LayerSlotInfo& lsi = layers_io[li];
                uint32_t best_e = 0u;
                uint64_t best_c = lsi.hit_counts[0];
                bool     best_r = (lsi.slot_of[0] >= 0);
                for (uint32_t e = 1u; e < n_local_in; ++e) {
                    const uint64_t c = lsi.hit_counts[e];
                    const bool     r = (lsi.slot_of[e] >= 0);
                    if (c > best_c || (c == best_c && r && !best_r)) {
                        best_e = e;
                        best_c = c;
                        best_r = r;
                    }
                }
                best_e_of_layer[li] = best_e;
                want[li][best_e]    = 1u;
                target_k[li]        = 1u;
                --rem_slots;
            }

            // Step 2: Greedy global marginal-gain fill for remaining slots up to max_k per layer.
            struct Cand {
                size_t   li       = 0u;
                uint32_t e        = 0u;
                uint64_t hits     = 0ULL;
                uint8_t  resident = 0u;
            };
            std::vector<Cand> cands;
            cands.reserve(n_layers * size_t(n_local_in));
            for (size_t li = 0u; li < n_layers; ++li) {
                const LayerSlotInfo& lsi = layers_io[li];
                for (uint32_t e = 0u; e < n_local_in; ++e) {
                    if (want[li][e] != 0u) continue;
                    const uint64_t h = lsi.hit_counts[e];
                    const bool     r = (lsi.slot_of[e] >= 0);
                    if (h > 0ULL || r) {
                        cands.push_back(Cand{li, e, h, r ? uint8_t{1u} : uint8_t{0u}});
                    }
                }
            }
            std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) noexcept {
                if (a.hits != b.hits) return a.hits > b.hits;
                if (a.resident != b.resident) return a.resident > b.resident;
                if (a.li != b.li) return a.li < b.li;
                return a.e < b.e;
            });
            for (const Cand& c : cands) {
                if (rem_slots == 0u) break;
                if (target_k[c.li] >= max_k) continue;
                want[c.li][c.e] = 1u;
                ++target_k[c.li];
                --rem_slots;
            }

            if (!delta_swap) {
                // Non-delta full rebuild mode (A/B benchmark baseline): unpack every assigned target slot.
                for (LayerSlotInfo& lsi : layers_io) {
                    std::fill(lsi.slot_of.begin(), lsi.slot_of.end(), -1);
                }
                std::fill(gslot_layer_io.begin(), gslot_layer_io.end(), -1);
                std::fill(gslot_expert_io.begin(), gslot_expert_io.end(), -1);
                uint32_t g = 0u;
                for (size_t li = 0u; li < n_layers; ++li) {
                    for (uint32_t e = 0u; e < n_local_in && g < total_slots_in; ++e) {
                        if (want[li][e] == 0u) continue;
                        gslot_layer_io[g]         = static_cast<int32_t>(li);
                        gslot_expert_io[g]        = static_cast<int32_t>(e);
                        layers_io[li].slot_of[e]  = static_cast<int32_t>(g);
                        jobs_out.push_back(UnpackJob{li, g, e});
                        ++g;
                    }
                }
            } else {
                // Step 3: Preserve every surviving (layer, expert) IN-PLACE (zero unpack, zero copy!).
                std::vector<uint8_t>  slot_kept(total_slots_in, 0u);
                std::vector<uint32_t> layer_kept_cnt(n_layers, 0u);
                std::vector<uint32_t> total_res_cnt(n_layers, 0u);

                for (uint32_t g = 0u; g < total_slots_in; ++g) {
                    const int32_t cur_li = gslot_layer_io[g];
                    const int32_t cur_e  = gslot_expert_io[g];
                    if (cur_li >= 0 && static_cast<size_t>(cur_li) < n_layers &&
                        cur_e >= 0 && static_cast<uint32_t>(cur_e) < n_local_in) {
                        ++total_res_cnt[static_cast<size_t>(cur_li)];
                        if (want[static_cast<size_t>(cur_li)][static_cast<size_t>(cur_e)] == 1u) {
                            slot_kept[g] = 1u;
                            want[static_cast<size_t>(cur_li)][static_cast<size_t>(cur_e)] = 2u; // satisfied in-place
                            ++layer_kept_cnt[static_cast<size_t>(cur_li)];
                        }
                    }
                }

                // Helper to execute an in-place replacement of global slot `g` with `(new_li, new_e)`.
                auto apply_swap = [&](uint32_t g, size_t new_li, uint32_t new_e) {
                    const int32_t old_li = gslot_layer_io[g];
                    const int32_t old_e  = gslot_expert_io[g];
                    if (old_li >= 0 && static_cast<size_t>(old_li) < n_layers &&
                        old_e >= 0 && static_cast<uint32_t>(old_e) < n_local_in) {
                        layers_io[static_cast<size_t>(old_li)].slot_of[static_cast<size_t>(old_e)] = -1;
                        if (total_res_cnt[static_cast<size_t>(old_li)] > 0u) {
                            --total_res_cnt[static_cast<size_t>(old_li)];
                        }
                    }
                    gslot_layer_io[g]             = static_cast<int32_t>(new_li);
                    gslot_expert_io[g]            = static_cast<int32_t>(new_e);
                    layers_io[new_li].slot_of[new_e] = static_cast<int32_t>(g);
                    slot_kept[g]                  = 1u;
                    ++layer_kept_cnt[new_li];
                    ++total_res_cnt[new_li];
                    want[new_li][new_e]           = 2u;
                    jobs_out.push_back(UnpackJob{new_li, g, new_e});
                };

                auto slot_hits = [&](uint32_t g) noexcept -> uint64_t {
                    const int32_t li = gslot_layer_io[g];
                    const int32_t e  = gslot_expert_io[g];
                    if (li < 0 || static_cast<size_t>(li) >= n_layers ||
                        e < 0 || static_cast<uint32_t>(e) >= n_local_in) {
                        return 0ULL;
                    }
                    return layers_io[static_cast<size_t>(li)].hit_counts[static_cast<size_t>(e)];
                };

                // Phase 1: Guarantee every layer has >= 1 kept slot before cross-layer evictions.
                // Order unkept layers by hottest expert hit count descending so swap caps prioritize top gain.
                std::vector<size_t> p1_layers;
                p1_layers.reserve(n_layers);
                for (size_t li = 0u; li < n_layers; ++li) {
                    if (layer_kept_cnt[li] == 0u) p1_layers.push_back(li);
                }
                if (max_swaps > 0u && p1_layers.size() > 1u) {
                    std::sort(p1_layers.begin(), p1_layers.end(), [&](size_t a, size_t b) noexcept {
                        const uint64_t ha = layers_io[a].hit_counts[best_e_of_layer[a]];
                        const uint64_t hb = layers_io[b].hit_counts[best_e_of_layer[b]];
                        if (ha != hb) return ha > hb;
                        return a < b;
                    });
                }
                for (size_t li : p1_layers) {
                    if (layer_kept_cnt[li] > 0u) continue;
                    const uint32_t best_e = best_e_of_layer[li];
                    const uint64_t new_c  = layers_io[li].hit_counts[best_e];

                    // Find coldest unkept victim slot belonging to this layer (or any empty/coldest victim).
                    int64_t  own_victim   = -1;
                    uint64_t own_vic_hits = std::numeric_limits<uint64_t>::max();
                    int64_t  any_victim   = -1;
                    uint64_t any_vic_hits = std::numeric_limits<uint64_t>::max();
                    for (uint32_t g = 0u; g < total_slots_in; ++g) {
                        if (slot_kept[g] != 0u) continue;
                        const int32_t gli = gslot_layer_io[g];
                        const uint64_t h  = slot_hits(g);
                        if (gli == static_cast<int32_t>(li)) {
                            if (own_victim < 0 || h < own_vic_hits) {
                                own_victim   = static_cast<int64_t>(g);
                                own_vic_hits = h;
                            }
                        } else if (gli < 0 || total_res_cnt[static_cast<size_t>(gli)] > 1u) {
                            if (any_victim < 0 || h < any_vic_hits) {
                                any_victim   = static_cast<int64_t>(g);
                                any_vic_hits = h;
                            }
                        }
                    }
                    const int64_t vic = (own_victim >= 0) ? own_victim : any_victim;
                    if (vic < 0) continue;
                    const uint32_t g     = static_cast<uint32_t>(vic);
                    const int32_t  old_e = gslot_expert_io[g];
                    const uint64_t old_c = slot_hits(g);
                    const bool     promote =
                        (old_e < 0) || (own_victim < 0) ||
                        (greedy_promote ? (new_c > old_c) : (new_c * 4ULL >= old_c * 5ULL));
                    if (promote) {
                        if (max_swaps > 0u && jobs_out.size() >= max_swaps) {
                            if (capped_out != nullptr) *capped_out = true;
                            break;
                        }
                        apply_swap(g, li, best_e);
                    } else {
                        // Hysteresis keeps the layer's near-tied existing resident expert in-place (zero unpack).
                        slot_kept[g] = 1u;
                        ++layer_kept_cnt[li];
                        want[li][best_e] = 0u;
                    }
                }

                // Phase 2: Pair remaining incoming promotions (hottest first) against remaining unkept victims.
                std::vector<Cand> incoming;
                for (size_t li = 0u; li < n_layers; ++li) {
                    const LayerSlotInfo& lsi = layers_io[li];
                    for (uint32_t e = 0u; e < n_local_in; ++e) {
                        if (want[li][e] == 1u && lsi.hit_counts[e] > 0ULL) {
                            incoming.push_back(Cand{li, e, lsi.hit_counts[e], 0u});
                        }
                    }
                }
                std::sort(incoming.begin(), incoming.end(), [](const Cand& a, const Cand& b) noexcept {
                    if (a.hits != b.hits) return a.hits > b.hits;
                    if (a.li != b.li) return a.li < b.li;
                    return a.e < b.e;
                });

                std::vector<uint32_t> victims;
                victims.reserve(total_slots_in);
                for (uint32_t g = 0u; g < total_slots_in; ++g) {
                    if (slot_kept[g] == 0u) victims.push_back(g);
                }
                std::sort(victims.begin(), victims.end(), [&](uint32_t a, uint32_t b) noexcept {
                    const bool ea = (gslot_layer_io[a] < 0 || gslot_expert_io[a] < 0);
                    const bool eb = (gslot_layer_io[b] < 0 || gslot_expert_io[b] < 0);
                    if (ea != eb) return ea;
                    const uint64_t ha = slot_hits(a);
                    const uint64_t hb = slot_hits(b);
                    if (ha != hb) return ha < hb;
                    return a < b;
                });

                for (const Cand& inc : incoming) {
                    // Pick coldest eligible victim (if `inc.li` is already at `max_k` resident slots,
                    // replace one of `inc.li`'s own unkept victims so `k_L` never exceeds `max_k`).
                    const bool need_own = (total_res_cnt[inc.li] >= max_k);
                    int64_t    pick_g   = -1;
                    for (uint32_t g : victims) {
                        if (slot_kept[g] != 0u) continue;
                        if (need_own && gslot_layer_io[g] != static_cast<int32_t>(inc.li)) continue;
                        pick_g = static_cast<int64_t>(g);
                        break;
                    }
                    if (pick_g < 0) continue;
                    const uint32_t g     = static_cast<uint32_t>(pick_g);
                    const bool     empty = (gslot_layer_io[g] < 0 || gslot_expert_io[g] < 0);
                    const uint64_t old_c = slot_hits(g);
                    const uint64_t new_c = inc.hits;
                    const bool     promote =
                        empty ? (new_c > 0ULL)
                              : (greedy_promote ? (new_c > old_c) : (new_c * 4ULL >= old_c * 5ULL));
                    if (!promote) {
                        if (!need_own) break; // Sorted hottest-vs-coldest: no later non-own pair can pass.
                        continue;
                    }
                    if (max_swaps > 0u && jobs_out.size() >= max_swaps) {
                        if (capped_out != nullptr) *capped_out = true;
                        break;
                    }
                    apply_swap(g, inc.li, inc.e);
                }
            }

            // Final per-layer accounting & coverage metrics.
            min_k_out = std::numeric_limits<uint32_t>::max();
            max_k_out = 0u;
            for (size_t li = 0u; li < n_layers; ++li) {
                LayerSlotInfo& lsi = layers_io[li];
                uint64_t layer_tot = 0ULL;
                uint64_t layer_cov = 0ULL;
                uint32_t k_cnt     = 0u;
                for (uint32_t e = 0u; e < n_local_in; ++e) {
                    layer_tot += lsi.hit_counts[e];
                    if (lsi.slot_of[e] >= 0) {
                        ++k_cnt;
                        layer_cov += lsi.hit_counts[e];
                    }
                }
                lsi.k_assigned        = k_cnt;
                lsi.last_total_hits   = layer_tot;
                lsi.last_covered_hits = layer_cov;
                lsi.last_hit_pct = (layer_tot > 0ULL)
                                       ? (100.0f * static_cast<float>(layer_cov) / static_cast<float>(layer_tot))
                                       : (100.0f * static_cast<float>(k_cnt) / static_cast<float>(n_local_in));
                covered_hits_out += layer_cov;
                min_k_out = std::min(min_k_out, k_cnt);
                max_k_out = std::max(max_k_out, k_cnt);
            }
            if (min_k_out == std::numeric_limits<uint32_t>::max()) min_k_out = 0u;
        }

        // Pure-CPU uniform per-layer slot planner with optional incremental delta hot-swap
        // and global gain-ranked `max_swaps` cap (0 = unlimited).
        static void plan_uniform_delta_adapt(std::vector<LayerSlotInfo>& layers_io,
                                             uint32_t n_local_in,
                                             uint32_t k_slots_in,
                                             bool greedy_promote,
                                             bool delta_swap,
                                             std::vector<UnpackJob>& jobs_out,
                                             uint64_t& covered_hits_out,
                                             uint32_t& min_k_out,
                                             uint32_t& max_k_out,
                                             uint32_t max_swaps = 0u,
                                             bool* capped_out = nullptr) {
            jobs_out.clear();
            covered_hits_out = 0ULL;
            min_k_out        = k_slots_in;
            max_k_out        = k_slots_in;
            if (capped_out != nullptr) *capped_out = false;
            if (layers_io.empty() || n_local_in == 0u || k_slots_in == 0u) return;

            struct PendingUniformSwap {
                size_t   li    = 0u;
                uint32_t slot  = 0u;
                uint32_t new_e = 0u;
                uint64_t gain  = 0ULL;
                uint64_t new_c = 0ULL;
            };
            std::vector<PendingUniformSwap> capped_swaps;
            const bool use_global_cap = delta_swap && (max_swaps > 0u);

            std::vector<uint32_t> ranked(n_local_in);
            for (size_t li = 0u; li < layers_io.size(); ++li) {
                LayerSlotInfo& lsi = layers_io[li];
                for (uint32_t e = 0u; e < n_local_in; ++e) ranked[e] = e;
                std::partial_sort(ranked.begin(), ranked.begin() + k_slots_in, ranked.end(),
                                  [&](uint32_t a, uint32_t b) noexcept {
                                      if (lsi.hit_counts[a] != lsi.hit_counts[b]) {
                                          return lsi.hit_counts[a] > lsi.hit_counts[b];
                                      }
                                      const bool ra = (lsi.slot_of[a] >= 0);
                                      const bool rb = (lsi.slot_of[b] >= 0);
                                      if (ra != rb) return ra;
                                      return a < b;
                                  });

                if (!delta_swap) {
                    std::fill(lsi.slot_of.begin(), lsi.slot_of.end(), -1);
                    for (uint32_t s = 0u; s < k_slots_in; ++s) {
                        const uint32_t e = ranked[s];
                        lsi.slot_expert[s] = static_cast<int32_t>(e);
                        lsi.slot_of[e]     = static_cast<int32_t>(s);
                        jobs_out.push_back(UnpackJob{li, s, e});
                    }
                } else {
                    std::vector<uint8_t> want_cached(n_local_in, 0u);
                    for (uint32_t i = 0u; i < k_slots_in; ++i) want_cached[ranked[i]] = 1u;

                    std::vector<uint32_t> incoming;
                    for (uint32_t i = 0u; i < k_slots_in; ++i) {
                        const uint32_t e = ranked[i];
                        if (lsi.hit_counts[e] > 0ULL && lsi.slot_of[e] < 0) incoming.push_back(e);
                    }
                    std::vector<uint32_t> cold_slots;
                    for (uint32_t s = 0u; s < k_slots_in; ++s) {
                        const int32_t le = lsi.slot_expert[s];
                        if (le < 0 || !want_cached[static_cast<size_t>(le)]) cold_slots.push_back(s);
                    }
                    std::sort(cold_slots.begin(), cold_slots.end(), [&](uint32_t a, uint32_t b) noexcept {
                        const uint64_t ca = (lsi.slot_expert[a] >= 0) ? lsi.hit_counts[static_cast<size_t>(lsi.slot_expert[a])] : 0ULL;
                        const uint64_t cb = (lsi.slot_expert[b] >= 0) ? lsi.hit_counts[static_cast<size_t>(lsi.slot_expert[b])] : 0ULL;
                        if (ca != cb) return ca < cb;
                        return a < b;
                    });

                    const size_t n_pairs = std::min(incoming.size(), cold_slots.size());
                    for (size_t i = 0u; i < n_pairs; ++i) {
                        const uint32_t s     = cold_slots[i];
                        const uint32_t new_e = incoming[i];
                        const int32_t  old_e = lsi.slot_expert[s];
                        const uint64_t old_c = (old_e >= 0) ? lsi.hit_counts[static_cast<size_t>(old_e)] : 0ULL;
                        const uint64_t new_c = lsi.hit_counts[new_e];
                        const bool     promote = greedy_promote ? (new_c > old_c) : (new_c * 4ULL >= old_c * 5ULL);
                        if (!promote) continue;
                        if (use_global_cap) {
                            const uint64_t gain = (new_c > old_c) ? (new_c - old_c) : 0ULL;
                            capped_swaps.push_back(PendingUniformSwap{li, s, new_e, gain, new_c});
                        } else {
                            if (old_e >= 0 && static_cast<uint32_t>(old_e) < n_local_in) {
                                lsi.slot_of[static_cast<size_t>(old_e)] = -1;
                            }
                            lsi.slot_expert[s] = static_cast<int32_t>(new_e);
                            lsi.slot_of[new_e] = static_cast<int32_t>(s);
                            jobs_out.push_back(UnpackJob{li, s, new_e});
                        }
                    }
                }
            }

            if (use_global_cap && !capped_swaps.empty()) {
                std::sort(capped_swaps.begin(), capped_swaps.end(),
                          [](const PendingUniformSwap& a, const PendingUniformSwap& b) noexcept {
                              if (a.gain != b.gain) return a.gain > b.gain;
                              if (a.new_c != b.new_c) return a.new_c > b.new_c;
                              if (a.li != b.li) return a.li < b.li;
                              return a.new_e < b.new_e;
                          });
                if (capped_swaps.size() > max_swaps && capped_out != nullptr) {
                    *capped_out = true;
                }
                const size_t take = std::min<size_t>(capped_swaps.size(), max_swaps);
                jobs_out.reserve(take);
                for (size_t i = 0u; i < take; ++i) {
                    const PendingUniformSwap& sw = capped_swaps[i];
                    LayerSlotInfo& lsi           = layers_io[sw.li];
                    const int32_t old_e          = lsi.slot_expert[sw.slot];
                    if (old_e >= 0 && static_cast<uint32_t>(old_e) < n_local_in) {
                        lsi.slot_of[static_cast<size_t>(old_e)] = -1;
                    }
                    lsi.slot_expert[sw.slot] = static_cast<int32_t>(sw.new_e);
                    lsi.slot_of[sw.new_e]    = static_cast<int32_t>(sw.slot);
                    jobs_out.push_back(UnpackJob{sw.li, sw.slot, sw.new_e});
                }
            }

            for (size_t li = 0u; li < layers_io.size(); ++li) {
                LayerSlotInfo& lsi = layers_io[li];
                uint64_t layer_tot = 0ULL;
                uint64_t layer_cov = 0ULL;
                for (uint32_t e = 0u; e < n_local_in; ++e) layer_tot += lsi.hit_counts[e];
                for (uint32_t s = 0u; s < k_slots_in; ++s) {
                    const int32_t le = lsi.slot_expert[s];
                    if (le >= 0 && static_cast<uint32_t>(le) < n_local_in) {
                        layer_cov += lsi.hit_counts[static_cast<size_t>(le)];
                    }
                }
                lsi.k_assigned        = k_slots_in;
                lsi.last_total_hits   = layer_tot;
                lsi.last_covered_hits = layer_cov;
                lsi.last_hit_pct = (layer_tot > 0ULL)
                                       ? (100.0f * static_cast<float>(layer_cov) / static_cast<float>(layer_tot))
                                       : (100.0f * static_cast<float>(k_slots_in) / static_cast<float>(n_local_in));
                covered_hits_out += layer_cov;
            }
        }

        // Shared adaptive promotion core used by both VMOE and attached external consumers (CompactMoE).
        // Uses a bounded incremental schedule starting at `BANZ_DSV41_VMOE_HOT_FP8_ADAPT_INTERVAL`
        // (default 64 steps -> milestones 64, 256, 1024, then every 2048 steps) with each adapt cycle
        // capped to `BANZ_DSV41_VMOE_HOT_FP8_MAX_SWAP` (default 16 slots -> < 1.8 ms instead of 16.94 ms).
        // Always drains prior GPU work via `dev.wait_chain` before modifying any cached HBM slot.
        bool run_adapt_impl(::ge::DirectScalCard& dev, const KernelSlot& unpack_kern,
                            uint32_t n_tpc, uint32_t rank, std::string* err) {
            const uint64_t adapt_interval = vmoe_hot_fp8_adapt_interval();
            if (adapt_interval == 0ULL) return true;

            const std::array<uint64_t, 3> milestones = {
                adapt_interval,
                adapt_interval * 4ULL,
                adapt_interval * 16ULL,
            };
            const uint64_t periodic_interval = std::max<uint64_t>(kRefreshIntervalSteps, adapt_interval * 32ULL);

            bool is_warmup_refresh   = false;
            bool is_periodic_refresh = false;
            bool is_pending_slice    = false;
            for (uint64_t milestone : milestones) {
                if (steps_seen >= milestone && last_refresh_step < milestone) {
                    is_warmup_refresh = true;
                    break;
                }
            }
            if (!is_warmup_refresh && pending_delta_swaps &&
                steps_seen >= last_refresh_step + adapt_interval) {
                is_pending_slice = true;
            }
            if (!is_warmup_refresh && !is_pending_slice && last_refresh_step >= milestones.back() &&
                steps_seen >= last_refresh_step + periodic_interval) {
                is_periodic_refresh = true;
            }
            if (!is_warmup_refresh && !is_pending_slice && !is_periodic_refresh) return true;

            const bool     greedy_promote = (steps_seen <= milestones[1]);
            const bool     delta_swap     = vmoe_hot_delta_swap_on();
            const uint32_t max_swap       = delta_swap ? vmoe_hot_fp8_max_swap() : 0u;

            if (!dev.wait_chain(err, 5000.0)) return false;
            if (!dev.memcpy_d2h(host_maps_dev_va, maps_slab.dev_va, maps_bytes, nullptr, err)) return false;

            const uint8_t* ptr   = host_maps_ptr();
            const size_t   row_b = size_t(map_row_elems) * sizeof(int32_t);
            uint64_t       total_hits = 0ULL;
            for (LayerSlotInfo& lsi : layers) {
                const int32_t* row1 = reinterpret_cast<const int32_t*>(ptr + lsi.map_off + row_b);
                for (uint32_t e = 0u; e < n_local; ++e) {
                    const uint64_t gpu_h = (row1[e] > 0) ? static_cast<uint64_t>(row1[e]) : 0ULL;
                    const uint64_t h     = gpu_h + lsi.ext_hit_counts[e];
                    lsi.hit_counts[e]    = h;
                    total_hits          += h;
                }
            }
            // If no real routed step has executed yet (e.g., dry-run prewarm), retry once hits appear.
            if (total_hits == 0ULL) return true;

            std::vector<UnpackJob> jobs;
            uint64_t               covered_hits = 0ULL;
            uint32_t               min_k        = 0u;
            uint32_t               max_k        = 0u;
            bool                   swaps_capped = false;
            if (skew_alloc_enabled) {
                plan_skew_delta_adapt(layers, global_slot_layer, global_slot_expert,
                                      n_local, total_slots, max_k_per_layer,
                                      greedy_promote, delta_swap,
                                      jobs, covered_hits, min_k, max_k,
                                      max_swap, &swaps_capped);
            } else {
                plan_uniform_delta_adapt(layers, n_local, k_slots,
                                         greedy_promote, delta_swap,
                                         jobs, covered_hits, min_k, max_k,
                                         max_swap, &swaps_capped);
            }

            // Keep real traffic histogram intact across capped incremental slices; flush once initial
            // convergence completes (or on periodic refresh).
            const bool is_prewarm_flush = !prewarm_flushed && !swaps_capped;
            const bool reset_hits       = is_prewarm_flush || (is_periodic_refresh && !swaps_capped);

            const auto t0 = std::chrono::steady_clock::now();
            if (!jobs.empty()) {
                if (!run_unpack_jobs(dev, unpack_kern, jobs, n_tpc, err)) {
                    return false;
                }
            }
            if (!jobs.empty() || reset_hits) {
                if (!upload_maps(dev, /*zero_hits=*/reset_hits, err)) {
                    return false;
                }
                if (reset_hits) {
                    for (LayerSlotInfo& lsi : layers) {
                        std::fill(lsi.ext_hit_counts.begin(), lsi.ext_hit_counts.end(), 0ULL);
                    }
                }
            }
            adapted             = true;
            if (is_prewarm_flush) prewarm_flushed = true;
            pending_delta_swaps = swaps_capped;
            last_refresh_step   = steps_seen;
            if (rank == 0u) {
                const double ms  = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                const double pct = (total_hits > 0ULL) ? (100.0 * static_cast<double>(covered_hits) / static_cast<double>(total_hits)) : 0.0;
                std::fprintf(stderr,
                             "[INFO] dsv41 vmoe hot_fp8_bank: adapted %zu/%u slots (k=%u..%u, skew=%d, delta=%d, max_swap=%u, capped=%d) in %.2f ms "
                             "(hit_cov=%.1f%% over %llu picks, step=%llu%s)\n",
                             jobs.size(), total_slots, min_k, max_k,
                             skew_alloc_enabled ? 1 : 0, delta_swap ? 1 : 0, max_swap, swaps_capped ? 1 : 0,
                             ms, pct, static_cast<unsigned long long>(total_hits),
                             static_cast<unsigned long long>(steps_seen),
                             reset_hits ? ", counters_reset" : "");
            }
            return true;
        }

        // Fast multi-stage adaptive hot-expert promotion (steps 16, 64, 256, 1024, then every 2048 steps;
        // discards prewarm hit counts after step 16). Zero D2H and zero host sync on steady-state steps!
        bool maybe_refresh_on_step(::ge::DirectScalCard& dev, const KernelSlot& unpack_kern,
                                   uint32_t n_tpc, uint32_t rank, std::string* err) {
            if (!active()) return true;
            ++steps_seen;
            return run_adapt_impl(dev, unpack_kern, n_tpc, rank, err);
        }

        // Step-boundary adaptive refresh triggered by an attached external consumer (e.g., CompactMoE).
        // Follows the same geometric milestone schedule and drains GPU chain before swapping any HBM slot.
        bool maybe_adapt_external(::ge::DirectScalCard& dev, const KernelSlot& unpack_kern,
                                  uint32_t n_tpc, uint32_t rank, std::string* err) {
            if (!active() || steps_seen == 0ULL) return true;
            return run_adapt_impl(dev, unpack_kern, n_tpc, rank, err);
        }
    };

    KernelSlot                                   plan_kern{};
    KernelSlot                                   vmoe_kern{};
    KernelSlot                                   vmoe_f8_kern{};
    KernelSlot                                   unpack_f8_kern{};
    // Optional VMoE A2 split two-ELF mode (borrowed VAs from DirectDecodeLiveState when weights
    // are boot-repacked in-place to A2 layout via `BANZ_DSV41_DD_VMOE_A2=1`, backbone only).
    bool                                         a2_mode         = false;
    uint64_t                                     vmoe_a2_m0_va   = 0ULL;
    uint64_t                                     vmoe_a2_m0_hash = 0ULL;
    bool                                         vmoe_a2_m0_svlm = false;
    uint64_t                                     vmoe_a2_m1_va   = 0ULL;
    uint64_t                                     vmoe_a2_m1_hash = 0ULL;
    bool                                         vmoe_a2_m1_svlm = false;
    HotFp8Bank                                   hot_bank{};

    void enable_a2_mode(uint64_t m0_va, uint64_t m0_hash, bool m0_svlm,
                        uint64_t m1_va, uint64_t m1_hash, bool m1_svlm) noexcept {
        a2_mode         = (m0_va != 0ULL && m1_va != 0ULL);
        vmoe_a2_m0_va   = m0_va;
        vmoe_a2_m0_hash = m0_hash;
        vmoe_a2_m0_svlm = m0_svlm;
        vmoe_a2_m1_va   = m1_va;
        vmoe_a2_m1_hash = m1_hash;
        vmoe_a2_m1_svlm = m1_svlm;
    }
    uint64_t                                     kern_epoch    = 0ULL;
    ::ge::HbmAlloc                               scratch_alloc{};
    uint64_t                                     scratch_bytes = 0ULL;
    std::array<uint64_t, 2>                      logged_rows_mask{};
    std::unordered_map<uint64_t, VmoePlanIndex>  plans;

    static uint64_t mix(uint64_t h, uint64_t v) noexcept {
        return (h ^ v) * 1099511628211ULL;
    }

    static uint64_t tensor_va(const ::ge::BlockTpcTensor& t) noexcept {
        return static_cast<uint64_t>(t.base_addr_low) | (static_cast<uint64_t>(t.base_addr_high) << 32u);
    }

    static uint32_t float_bits(float v) noexcept {
        uint32_t bits = 0u;
        std::memcpy(&bits, &v, sizeof(bits));
        return bits;
    }

    static ::ge::ChainBarrierMode wait_for_prev_group(uint8_t prev_group) noexcept {
        if (prev_group == ::ge::kScalGroupMme) return ::ge::ChainBarrierMode::kWaitMme;
        if (prev_group == ::ge::kScalGroupTpc) return ::ge::ChainBarrierMode::kWaitTpc;
        if (prev_group != 0xFFu) return ::ge::ChainBarrierMode::kWaitAll;
        return ::ge::ChainBarrierMode::kNone;
    }

    static uint64_t hash_tpc_params(uint64_t h, const ::ge::TpcLaunchParams& p) noexcept {
        h = mix(h, p.kernel_text_hbm_va);
        h = mix(h, p.code_hash);
        h = mix(h, p.small_vlm ? 1ULL : 0ULL);
        for (uint32_t d = 0u; d < 5u; ++d) {
            h = mix(h, (static_cast<uint64_t>(p.grid_size[d]) << 32u) | p.box_size[d]);
        }
        h = mix(h, static_cast<uint64_t>(p.tensors.size()));
        for (const auto& t : p.tensors) {
            h = mix(h, tensor_va(t));
            h = mix(h, (static_cast<uint64_t>(t.dim_0_size) << 32u) | t.dim_1_size);
            h = mix(h, (static_cast<uint64_t>(t.dim_2_size) << 32u) | t.dim_3_size);
            h = mix(h, static_cast<uint64_t>(t.tensor_config));
        }
        h = mix(h, static_cast<uint64_t>(p.srfs.size()));
        for (uint32_t s : p.srfs) h = mix(h, static_cast<uint64_t>(s));
        return h;
    }

    static bool is_vmoe_layer(const std::array<uint8_t, 128>& mask, int32_t lid) noexcept {
        return lid >= 0 && static_cast<size_t>(lid) < mask.size() && mask[static_cast<size_t>(lid)] != 0u;
    }

    // Routed MoE ops replaced by the 3-op VMOE chain (never touches dsv4_shared_* or moe_combine_shared).
    static bool is_vmoe_skip_op(const std::string& name) noexcept {
        return name == "moe_slots" || name == "moe_dispatch" || name == "moe_act" || name == "moe_combine" ||
               name == "dsv4_moe_up" || name.rfind("dsv4_moe_up/", 0) == 0u ||
               name == "dsv4_moe_down" || name.rfind("dsv4_moe_down/", 0) == 0u;
    }

    static bool parse_expand_tile_load(const std::string& op_name, uint32_t& tile_out, uint32_t& load_out) noexcept {
        const size_t pos = op_name.rfind("/x");
        if (pos == std::string::npos || pos + 2u >= op_name.size()) return false;
        const char* s = op_name.c_str() + pos + 2u;
        if (*s < '0' || *s > '9') return false;
        char* end = nullptr;
        const unsigned long tv = std::strtoul(s, &end, 10);
        if (end == s || tv > 0xFFFFFFFFul) return false;
        uint32_t lv = 0u;
        if (*end == '.') {
            const char* ls = end + 1;
            if (*ls < '0' || *ls > '9') return false;
            char* lend = nullptr;
            const unsigned long parsed_l = std::strtoul(ls, &lend, 10);
            if (lend == ls || *lend != '\0' || parsed_l > 0xFFFFFFFFul) return false;
            lv = static_cast<uint32_t>(parsed_l);
        } else if (*end != '\0') {
            return false;
        }
        tile_out = static_cast<uint32_t>(tv);
        load_out = lv;
        return true;
    }

    static ::ge::ChainBuildOptions default_chain_opts(bool enable_tpc_rotate = false) noexcept {
        ::ge::ChainBuildOptions opts{};
        opts.in_chain_sob_reset = true;
        opts.rotate_single_box_tpc = enable_tpc_rotate;
        static const bool cold_icache = []() noexcept {
            const char* v = std::getenv("BANZ_DSV41_COLD_ICACHE");
            return v != nullptr && v[0] == '1';
        }();
        opts.initial_cold_icache = cold_icache;
        const char* dc = std::getenv("BANZ_CHAIN_DELTA_COMPACTION");
        opts.enable_qman_delta_compaction = (dc == nullptr || dc[0] != '0');
        const char* tb = std::getenv("BANZ_CHAIN_TURBO");
        if (tb != nullptr && tb[0] == '1') {
            opts.enable_tpc_shadow_preload_fix = true;
            opts.enable_mme_hw_autosignal      = true;
            opts.enable_qman_compaction        = true;
        }
        const char* b2b = std::getenv("BANZ_CHAIN_MME_B2B");
        if (b2b != nullptr && b2b[0] == '1') {
            opts.enable_mme_b2b_no_eb = true;
        }
        return opts;
    }

    static bool ensure_kernel(::ge::DirectScalCard& dev, RankDriver& d, const std::string& elfs_dir,
                              const char* reg_name, const char* file_name, KernelSlot& ks, std::string* err) {
        if (ks.valid()) return true;
        if (ks.tried) return false;
        ks.tried = true;
        if (const ::ge::TpcKernelSlot* slot = d.executor().tpc_registry().find(reg_name)) {
            ks.borrowed  = true;
            ks.va        = slot->hbm_va;
            ks.code_hash = slot->code_hash != 0ULL ? slot->code_hash : slot->fnv1a_hash;
            ks.small_vlm = slot->image.small_vlm;
            return true;
        }
        std::string load_err;
        if (!load_roce_kernel_file(dev, elfs_dir, file_name, ks.owned, load_err)) {
            if (err != nullptr) *err = std::string("vmoe: ") + file_name + ": " + load_err;
            return false;
        }
        ks.borrowed  = false;
        ks.va        = ks.owned.dev_va();
        ks.code_hash = ks.owned.code_hash;
        ks.small_vlm = ks.owned.small_vlm;
        return true;
    }

    bool ensure_kernels(::ge::DirectScalCard& dev, RankDriver& d, const std::string& elfs_dir, std::string* err) {
        const uint64_t cur_epoch = dev.kernel_epoch();
        if (cur_epoch != kern_epoch) {
            if (plan_kern.borrowed) plan_kern = KernelSlot{};
            if (vmoe_kern.borrowed) vmoe_kern = KernelSlot{};
            if (vmoe_f8_kern.borrowed) vmoe_f8_kern = KernelSlot{};
            if (unpack_f8_kern.borrowed) unpack_f8_kern = KernelSlot{};
            kern_epoch = cur_epoch;
        }
        const bool ok = ensure_kernel(dev, d, elfs_dir, kVmoeActivePlanName, kVmoeActivePlanFile, plan_kern, err) &&
                        ensure_kernel(dev, d, elfs_dir, kVmoeKernelName, kVmoeKernelFile, vmoe_kern, err) &&
                        (!vmoe_fp8_mac_on() || ensure_kernel(dev, d, elfs_dir, kVmoeF8KernelName, kVmoeF8KernelFile, vmoe_f8_kern, err));
        if (ok && vmoe_fp8_mac_on() && vmoe_hot_fp8_mib() > 0u) {
            std::string ign;
            (void)ensure_kernel(dev, d, elfs_dir, kVmoeFp8UnpackName, kVmoeFp8UnpackFile, unpack_f8_kern, &ign);
        }
        kern_epoch = dev.kernel_epoch();
        return ok;
    }

    static void free_kernel(::ge::DirectScalCard& dev, KernelSlot& ks) noexcept {
        if (!ks.borrowed && ks.owned.text_alloc.valid() && dev.is_open()) {
            dev.free_hbm(ks.owned.text_alloc);
        }
        ks = KernelSlot{};
    }

    void free_plan_chains(::ge::DirectScalCard& dev, VmoePlanIndex& pi) noexcept {
        if (dev.is_open()) {
            for (auto& kv : pi.layers) {
                if (kv.second.chain.valid()) dev.free_prepared_chain(kv.second.chain);
                if (kv.second.deferred_rescale_chain.valid()) dev.free_prepared_chain(kv.second.deferred_rescale_chain);
            }
        }
        pi.layers.clear();
        pi.layer_chains.fill(nullptr);
        pi.layer_plans.fill(nullptr);
        pi.layer_mask.fill(0u);
        pi.skip_spans.clear();
        pi.skip_mask.clear();
        pi.route_mask.clear();
        pi.deferred_rescale_mask.clear();
        pi.usable              = false;
        pi.all_swz             = false;
        pi.inline_enabled      = false;
        pi.fp8_mac             = false;
        pi.shared_overlap_mode = 0;
        pi.shared_overlap_fp8  = false;
        pi.scratch_va          = 0ULL;
        pi.scratch_bytes       = 0ULL;
    }

    bool ensure_scratch(::ge::DirectScalCard& dev, uint64_t need_bytes, const VmoePlanIndex* keep_pi,
                        std::string* err) {
        const uint64_t aligned = detail::align_up_256(need_bytes);
        if (scratch_alloc.valid() && scratch_bytes >= aligned) return true;
        if (scratch_alloc.valid() && dev.is_open()) {
            // Reallocating the shared scratch slab invalidates any other plan whose chains baked the old VA.
            for (auto& kv : plans) {
                if (&kv.second != keep_pi && kv.second.usable) {
                    free_plan_chains(dev, kv.second);
                    kv.second.attempted = false;
                }
            }
            dev.free_hbm(scratch_alloc);
        }
        scratch_alloc = dev.alloc_hbm(aligned, err);
        if (!scratch_alloc.valid()) {
            scratch_bytes = 0ULL;
            return false;
        }
        scratch_bytes = aligned;
        return true;
    }

    void clear(::ge::DirectScalCard& dev) noexcept {
        for (auto& kv : plans) free_plan_chains(dev, kv.second);
        plans.clear();
        hot_bank.clear(dev);
        if (scratch_alloc.valid() && dev.is_open()) {
            dev.free_hbm(scratch_alloc);
        }
        scratch_alloc = ::ge::HbmAlloc{};
        scratch_bytes = 0ULL;
        free_kernel(dev, unpack_f8_kern);
        free_kernel(dev, vmoe_f8_kern);
        free_kernel(dev, vmoe_kern);
        free_kernel(dev, plan_kern);
        kern_epoch       = 0ULL;
        a2_mode          = false;
        vmoe_a2_m0_va    = 0ULL;
        vmoe_a2_m0_hash  = 0ULL;
        vmoe_a2_m0_svlm  = false;
        vmoe_a2_m1_va    = 0ULL;
        vmoe_a2_m1_hash  = 0ULL;
        vmoe_a2_m1_svlm  = false;
        logged_rows_mask.fill(0ULL);
    }

    // Reconstructs a uniform 4D strided tensor [d0, n_dim, parts, n_local] from per-tile HBM VAs.
    static bool build_uniform_4d_tensor(const std::vector<uint64_t>& vas, uint32_t d0, uint32_t n_dim,
                                        uint32_t parts, uint32_t n_local, ::ge::BlockTpcTensor& out,
                                        std::string& err, uint64_t* base_out = nullptr,
                                        uint64_t* s2_out = nullptr, uint64_t* s3_out = nullptr) {
        if (vas.size() != size_t(parts) * size_t(n_local) || n_local == 0u || parts == 0u || parts > 2u) {
            err = "unexpected tile count";
            return false;
        }
        const uint64_t elem_bytes = uint64_t(d0) * uint64_t(n_dim);
        const uint64_t base       = vas[0];
        if (base == 0ULL) {
            err = "zero base VA";
            return false;
        }
        const uint64_t p1 = (parts > 1u) ? vas[1] : (base + elem_bytes);
        if (p1 < base) {
            err = "negative part stride";
            return false;
        }
        const uint64_t s2 = p1 - base;
        const uint64_t l1 = (n_local > 1u) ? vas[parts] : (base + s2 * parts);
        if (l1 < base) {
            err = "negative expert stride";
            return false;
        }
        const uint64_t s3 = l1 - base;
        if (s2 < elem_bytes || s3 < s2 * uint64_t(parts - 1u) + elem_bytes) {
            err = "overlapping part or expert stride";
            return false;
        }
        if (s2 > std::numeric_limits<uint32_t>::max() || s3 > std::numeric_limits<uint32_t>::max()) {
            err = "expert stride exceeds 32 bits";
            return false;
        }
        for (uint32_t l = 0u; l < n_local; ++l) {
            for (uint32_t p = 0u; p < parts; ++p) {
                const uint64_t want = base + uint64_t(p) * s2 + uint64_t(l) * s3;
                if (vas[size_t(l) * parts + p] != want) {
                    err = "non-uniform expert tensor spacing";
                    return false;
                }
            }
        }
        out = binders::to_block(binders::tensor_4d_strided(
            base, ::ge::kTpcDtUint8, d0, n_dim, parts, n_local, d0,
            static_cast<uint32_t>(s2), static_cast<uint32_t>(s3)));
        // Enforce l0cd=0 (L0 caching enabled) so adjacent 128B 4->8 unpack halves coalesce into 256B HBM lines.
        constexpr uint32_t kL0cdBit = 1u << 25;
        out.tensor_config &= ~kL0cdBit;
        if (base_out != nullptr) *base_out = base;
        if (s2_out != nullptr) *s2_out = s2;
        if (s3_out != nullptr) *s3_out = s3;
        return true;
    }

    static bool extract_layer_weights(RankDriver& d, const LiveStepBuffers& bufs,
                                      const std::vector<const OpDispatchRecord*>& up_recs,
                                      const std::vector<const OpDispatchRecord*>& dn_recs,
                                      uint32_t n_local, uint32_t hidden, uint32_t inter,
                                      ExtractedWeights& out, std::string& err) {
        out = ExtractedWeights{};
        auto bind_tpc = [&](const OpDispatchRecord& rec, ::ge::TpcLaunchParams& params) -> bool {
            const ::ge::TpcKernelSlot* slot = d.executor().tpc_registry().find(rec.tpc_kernel_name);
            if (slot == nullptr) {
                err = "missing TPC slot " + rec.tpc_kernel_name;
                return false;
            }
            params = ::ge::TpcLaunchParams{};
            params.kernel_text_hbm_va = slot->hbm_va;
            params.small_vlm          = slot->image.small_vlm;
            params.code_hash          = slot->code_hash != 0ULL ? slot->code_hash : slot->fnv1a_hash;
            params.grid_size[0]       = rec.tpc_grid_x;
            params.box_size[0]        = 1u;
            return bufs.tpc_params_cb(rec, params, &err);
        };

        // Fast path: compact rgemv graphs already bind the exact 4D strided expert windows on dsv4_moe_up/down.
        if (up_recs.size() == 1u && dn_recs.size() == 1u &&
            up_recs[0]->op_name == "dsv4_moe_up" && dn_recs[0]->op_name == "dsv4_moe_down" &&
            up_recs[0]->op_kind == StepOpKind::TPC && dn_recs[0]->op_kind == StepOpKind::TPC) {
            ::ge::TpcLaunchParams up_p{}, dn_p{};
            if (!bind_tpc(*up_recs[0], up_p) || !bind_tpc(*dn_recs[0], dn_p)) return false;
            if (up_p.tensors.size() < 3u || dn_p.tensors.size() < 3u) {
                err = "rgemv params missing weight/scale tensors";
                return false;
            }
            const auto& uw = up_p.tensors[1];
            const auto& us = up_p.tensors[2];
            const auto& dw = dn_p.tensors[1];
            const auto& ds = dn_p.tensors[2];
            if (uw.dim_0_size != hidden / 2u || uw.dim_1_size != inter || uw.dim_2_size != 2u || uw.dim_3_size != n_local ||
                us.dim_0_size != hidden / 32u || us.dim_1_size != inter || us.dim_2_size != 2u || us.dim_3_size != n_local ||
                dw.dim_0_size != inter / 2u || dw.dim_1_size != hidden || dw.dim_2_size != 1u || dw.dim_3_size != n_local ||
                ds.dim_0_size != inter / 32u || ds.dim_1_size != hidden || ds.dim_2_size != 1u || ds.dim_3_size != n_local) {
                err = "rgemv weight/scale shape mismatch";
                return false;
            }
            out.up_w   = uw;
            out.up_sc  = us;
            out.dn_w   = dw;
            out.dn_sc  = ds;
            // Enforce l0cd=0 (L0 caching enabled) so adjacent 128B halves coalesce into 256B HBM cache lines.
            constexpr uint32_t kL0cdBit = 1u << 25;
            out.up_w.tensor_config  &= ~kL0cdBit;
            out.up_sc.tensor_config &= ~kL0cdBit;
            out.dn_w.tensor_config  &= ~kL0cdBit;
            out.dn_sc.tensor_config &= ~kL0cdBit;
            out.is_swz = false; // rgemv always consumes linear MXFP4 nibbles
            return true;
        }

        // Standard unpack_sram path: collect per-tile expand VAs (w1/w3 for up, w2 for down) and detect SWZ 0x100.
        // Handles both whole-expert tiles (23 MiB SRAM) and sub-tiled experts (smaller BANZ_DSV41_TILE_MIB).
        bool swz_set = false;
        bool swz_val = false;
        auto parse_phase = [&](const std::vector<const OpDispatchRecord*>& recs, uint32_t parts,
                               uint32_t k_dim, uint32_t n_dim,
                               ::ge::BlockTpcTensor& w_out, ::ge::BlockTpcTensor& sc_out,
                               uint64_t* w_base_out, uint64_t* w_s2_out, uint64_t* w_s3_out,
                               uint64_t* s_base_out, uint64_t* s_s2_out, uint64_t* s_s3_out) -> bool {
            struct ExpandRef {
                uint32_t                tile = 0u;
                uint32_t                load = 0u;
                const OpDispatchRecord* rec  = nullptr;
            };
            std::vector<ExpandRef> exp_refs;
            exp_refs.reserve(recs.size());
            for (const OpDispatchRecord* rec : recs) {
                if (rec->op_kind != StepOpKind::TPC) continue;
                uint32_t ti = 0u, li = 0u;
                if (!parse_expand_tile_load(rec->op_name, ti, li)) {
                    err = "invalid expand tile name " + rec->op_name;
                    return false;
                }
                exp_refs.push_back(ExpandRef{ti, li, rec});
            }
            if (exp_refs.empty()) {
                err = "no expand tiles found";
                return false;
            }
            std::sort(exp_refs.begin(), exp_refs.end(), [](const ExpandRef& a, const ExpandRef& b) noexcept {
                return a.tile != b.tile ? a.tile < b.tile : a.load < b.load;
            });

            const uint32_t n_parts = parts * n_local;
            const uint64_t wb      = k_dim / 2u;
            const uint64_t sb      = k_dim / 32u;
            std::vector<uint64_t> w_vas(n_parts, 0ULL);
            std::vector<uint64_t> s_vas(n_parts, 0ULL);
            uint64_t row_cursor = 0ULL;
            const uint64_t total_rows = uint64_t(n_parts) * uint64_t(n_dim);

            for (const ExpandRef& er : exp_refs) {
                ::ge::TpcLaunchParams params{};
                if (!bind_tpc(*er.rec, params)) return false;
                if (params.tensors.size() < 3u ||
                    params.tensors[0].dim_0_size != wb || params.tensors[1].dim_0_size != sb ||
                    params.tensors[0].dim_1_size == 0u ||
                    params.tensors[0].dim_1_size != params.tensors[1].dim_1_size) {
                    err = "unexpected MXFP4 tensor shape on " + er.rec->op_name;
                    return false;
                }
                if (params.srfs.size() >= 4u && params.srfs[3] != 0x3F800000u) {
                    err = "non-unit global_scale on " + er.rec->op_name;
                    return false;
                }
                const uint64_t pva = tensor_va(params.tensors[0]);
                const uint64_t sva = tensor_va(params.tensors[1]);
                if (pva == 0ULL || sva == 0ULL) {
                    err = "zero weight/scale VA on " + er.rec->op_name;
                    return false;
                }
                const bool tile_swz = (params.srfs.size() >= 3u &&
                                       (params.srfs[2] == 256u || params.srfs[2] == 0x100u));
                if (!swz_set) {
                    swz_set = true;
                    swz_val = tile_swz;
                } else if (swz_val != tile_swz) {
                    err = "mixed linear and SWZ-0x100 tiles on " + er.rec->op_name;
                    return false;
                }

                const uint64_t r_rows = params.tensors[0].dim_1_size;
                const uint64_t p_idx  = row_cursor / n_dim;
                const uint64_t r_off  = row_cursor % n_dim;
                if (p_idx >= n_parts || r_off + r_rows > n_dim) {
                    err = "expand tile crosses expert boundary on " + er.rec->op_name;
                    return false;
                }
                if (r_off == 0ULL) {
                    w_vas[static_cast<size_t>(p_idx)] = pva;
                    s_vas[static_cast<size_t>(p_idx)] = sva;
                } else {
                    const uint64_t want_pva = w_vas[static_cast<size_t>(p_idx)] + r_off * wb;
                    const uint64_t want_sva = s_vas[static_cast<size_t>(p_idx)] + r_off * sb;
                    if (pva != want_pva || sva != want_sva) {
                        err = "non-contiguous sub-tile on " + er.rec->op_name;
                        return false;
                    }
                }
                row_cursor += r_rows;
            }
            if (row_cursor != total_rows) {
                err = "incomplete expand tile coverage";
                return false;
            }
            return build_uniform_4d_tensor(w_vas, k_dim / 2u, n_dim, parts, n_local, w_out, err,
                                           w_base_out, w_s2_out, w_s3_out) &&
                   build_uniform_4d_tensor(s_vas, k_dim / 32u, n_dim, parts, n_local, sc_out, err,
                                           s_base_out, s_s2_out, s_s3_out);
        };

        if (!parse_phase(up_recs, 2u, hidden, inter, out.up_w, out.up_sc,
                         &out.up_w_base, &out.up_w_s2, &out.up_w_s3,
                         &out.up_sc_base, &out.up_sc_s2, &out.up_sc_s3) ||
            !parse_phase(dn_recs, 1u, inter, hidden, out.dn_w, out.dn_sc,
                         &out.dn_w_base, nullptr, &out.dn_w_s3,
                         &out.dn_sc_base, nullptr, &out.dn_sc_s3)) {
            return false;
        }
        out.is_swz = swz_val;
        return true;
    }

    ::ge::TpcLaunchParams make_active_plan_params(uint64_t topk_ids_va, uint64_t topk_w_va,
                                                  uint64_t scratch_va, const VmoeScratchLayout& sl,
                                                  uint32_t rows, uint32_t top_k, uint32_t n_local,
                                                  uint32_t rank, uint32_t world) const {
        ::ge::TpcLaunchParams p{};
        p.kernel_text_hbm_va = plan_kern.va;
        p.code_hash          = plan_kern.code_hash;
        p.small_vlm          = plan_kern.small_vlm;
        p.grid_size[0]       = 1u;
        p.grid_size[1]       = 1u;
        p.box_size[0]        = 1u;
        p.box_size[1]        = 1u;
        p.tensors.reserve(7u);
        p.tensors.push_back(binders::to_block(binders::tensor_2d(topk_ids_va, ::ge::kTpcDtInt32, top_k, rows)));
        p.tensors.push_back(binders::to_block(binders::tensor_2d(topk_w_va, ::ge::kTpcDtFp32, top_k, rows)));
        p.tensors.push_back(binders::to_block(binders::tensor_1d(scratch_va + sl.active_e_off, ::ge::kTpcDtInt32, n_local)));
        p.tensors.push_back(binders::to_block(binders::tensor_1d(scratch_va + sl.active_cnt_off, ::ge::kTpcDtInt32, n_local)));
        p.tensors.push_back(binders::to_block(binders::tensor_2d(scratch_va + sl.active_tok_off, ::ge::kTpcDtInt32, sl.max_slots, n_local)));
        p.tensors.push_back(binders::to_block(binders::tensor_2d(scratch_va + sl.active_w_off, ::ge::kTpcDtFp32, sl.max_slots, n_local)));
        p.tensors.push_back(binders::to_block(binders::tensor_1d(scratch_va + sl.meta_out_off, ::ge::kTpcDtInt32, kVmoeMetaInts)));
        p.srfs = {rows, top_k, n_local, rank, world};
        return p;
    }

    ::ge::TpcLaunchParams make_vmoe_mode0_params(uint64_t x_va, const ::ge::BlockTpcTensor& up_w,
                                                 const ::ge::BlockTpcTensor& up_sc, uint64_t scratch_va,
                                                 const VmoeScratchLayout& sl, uint32_t rows, uint32_t n_local,
                                                 uint32_t hidden, uint32_t inter, bool is_swz,
                                                 uint32_t n_tpc,
                                                 const HotFp8Bank::LayerSlotInfo* hot_layer = nullptr) const {
        const uint32_t g0       = inter / 32u;
        // Flat Mode 0 partitions in 256B cache-line super-tiles (4 nt = 128 BF16s) so NO two TPCs
        // ever share a 256B cache line in `mid`; requires (inter % 128) == 0 and n_local <= 128.
        const bool     use_flat = vmoe_flat_m0_on() && (n_tpc > 0u) && (n_tpc <= 255u) &&
                                  (g0 >= n_tpc) && ((g0 % 4u) == 0u) && (n_local <= 128u);
        uint32_t grid0 = g0;
        uint32_t grid1 = sl.max_ae;
        uint32_t b0    = 1u;
        uint32_t b1    = 1u;
        if (use_flat) {
            // Cost-weighted flattened 1D (ae, cl) partition across all n_tpc TPCs (256B line-disjoint):
            // each TPC touches ~1-2 experts instead of all n_act, cutting VLM activation reloads ~10x at b=8.
            grid0 = n_tpc;
            grid1 = 1u;
            b0    = 1u;
            b1    = 1u;
        } else if (g0 >= n_tpc) {
            // Legacy 2D grid: pack full [0..max_ae) inside dim-1 of each box and round b0 up to
            // a multiple of 4 nt (128 BF16s = 256B cache line) when divisible so NO two TPCs
            // ever share a 256B cache line in `mid` even with BANZ_DSV41_VMOE_FLAT_M0=0.
            b0 = (g0 + n_tpc - 1u) / n_tpc;
            if ((g0 % 4u) == 0u) b0 = (b0 + 3u) & ~3u;
            b1 = sl.max_ae;
        } else if ((g0 % 4u) == 0u) {
            b0 = 4u;
            b1 = sl.max_ae;
        }
        const bool use_a2  = a2_mode && (hidden == 5120u) && (inter == 2304u) && (vmoe_a2_m0_va != 0ULL);
        const bool use_fp8 = !use_a2 && vmoe_fp8_mac_on() && is_swz && (hidden <= 8192u) && (vmoe_f8_kern.va != 0ULL);
        const bool use_hot = use_fp8 && (hot_layer != nullptr) && hot_bank.active();
        const KernelSlot& ks = use_fp8 ? vmoe_f8_kern : vmoe_kern;
        ::ge::TpcLaunchParams p{};
        p.kernel_text_hbm_va = use_a2 ? vmoe_a2_m0_va : ks.va;
        p.code_hash          = use_a2 ? vmoe_a2_m0_hash : ks.code_hash;
        p.small_vlm          = use_a2 ? vmoe_a2_m0_svlm : ks.small_vlm;
        p.grid_size[0]       = grid0;
        p.grid_size[1]       = grid1;
        p.box_size[0]        = b0;
        p.box_size[1]        = b1;
        p.tensors.reserve(use_fp8 ? 12u : 9u);
        p.tensors.push_back(binders::to_block(binders::tensor_2d(x_va, ::ge::kTpcDtBf16, hidden, rows)));
        p.tensors.push_back(up_w);
        p.tensors.push_back(up_sc);
        p.tensors.push_back(binders::to_block(binders::tensor_1d(scratch_va + sl.active_e_off, ::ge::kTpcDtInt32, n_local)));
        p.tensors.push_back(binders::to_block(binders::tensor_1d(scratch_va + sl.active_cnt_off, ::ge::kTpcDtInt32, n_local)));
        p.tensors.push_back(binders::to_block(binders::tensor_2d(scratch_va + sl.active_tok_off, ::ge::kTpcDtInt32, sl.max_slots, n_local)));
        p.tensors.push_back(binders::to_block(binders::tensor_2d(scratch_va + sl.active_w_off, ::ge::kTpcDtFp32, sl.max_slots, n_local)));
        p.tensors.push_back(binders::to_block(binders::tensor_1d(scratch_va + sl.meta_out_off, ::ge::kTpcDtInt32, kVmoeMetaInts)));
        p.tensors.push_back(binders::to_block(binders::tensor_3d(scratch_va + sl.mid_off, ::ge::kTpcDtBf16, inter, sl.max_slots, sl.max_ae)));
        if (use_a2) {
            const uint32_t flags = kVmoeFlagQ32Act | kVmoeFlagMulWInMid |
                                   (use_flat ? (kVmoeFlagBalancedN | (n_tpc << kVmoeWorkerCountShift)) : 0u);
            p.srfs = {rows, flags, float_bits(kVmoeSwigluLimit)};
            return p;
        }
        if (use_fp8) {
            if (use_hot) {
                const uint32_t bound_slots = hot_bank.bound_slot_count();
                p.tensors.push_back(binders::to_block(binders::tensor_2d_strided(
                    hot_layer->map_va, ::ge::kTpcDtInt32, n_local, 2u, hot_bank.map_row_elems)));
                ::ge::BlockTpcTensor hw = binders::to_block(binders::tensor_4d_strided(
                    hot_layer->w_va, ::ge::kTpcDtFp8_143, hidden, inter, 2u, bound_slots,
                    hidden, static_cast<uint32_t>(hot_bank.mat_bytes), static_cast<uint32_t>(hot_bank.slot_bytes)));
                constexpr uint32_t kL0cdBit = 1u << 25;
                hw.tensor_config &= ~kL0cdBit;
                p.tensors.push_back(hw);
                p.tensors.push_back(binders::to_block(binders::tensor_3d_strided(
                    hot_layer->cs_va, ::ge::kTpcDtFp32, inter, 2u, bound_slots,
                    hot_bank.cs_m0_part_elems, hot_bank.cs_slot_elems)));
            } else {
                p.tensors.push_back(binders::to_block(binders::tensor_1d(scratch_va, ::ge::kTpcDtInt32, 1u)));
                p.tensors.push_back(binders::to_block(binders::tensor_4d(scratch_va, ::ge::kTpcDtFp8_143, 1u, 1u, 1u, 1u)));
                p.tensors.push_back(binders::to_block(binders::tensor_3d(scratch_va, ::ge::kTpcDtFp32, 1u, 1u, 1u)));
            }
        }
        const uint32_t flags = kVmoeFlagQ32Act | kVmoeFlagMulWInMid |
                               (is_swz ? 0u : kVmoeFlagLinearW) |
                               (use_fp8 ? kVmoeFlagFp8Mac : 0u) |
                               (use_hot ? kVmoeFlagHotFp8 : 0u) |
                               (use_flat ? (kVmoeFlagBalancedN | (n_tpc << kVmoeWorkerCountShift)) : 0u);
        p.srfs = {0u, rows, flags, float_bits(kVmoeSwigluLimit)};
        return p;
    }

    ::ge::TpcLaunchParams make_vmoe_mode1_params(const ::ge::BlockTpcTensor& dn_w,
                                                 const ::ge::BlockTpcTensor& dn_sc, uint64_t moe_y_va,
                                                 uint64_t scratch_va, const VmoeScratchLayout& sl,
                                                 uint32_t rows, uint32_t n_local, uint32_t hidden,
                                                 uint32_t inter, bool is_swz, uint32_t n_tpc,
                                                 const HotFp8Bank::LayerSlotInfo* hot_layer = nullptr) const {
        const uint32_t g0 = hidden / 64u;
        // When g0 is not divisible by n_tpc (e.g. hidden=5120 -> g0=80 across 24 TPCs), strictly
        // 64-float (256B cache-line) balanced partitioning activates ALL 24/24 TPCs (8 TPCs x 4 tiles
        // + 16 TPCs x 3 tiles, zero partial stores, zero cross-TPC 256B cache-line sharing).
        const bool     use_balanced = (g0 > n_tpc) && ((g0 % n_tpc) != 0u) && (n_tpc > 0u) && (n_tpc <= 255u);
        const uint32_t grid0        = use_balanced ? n_tpc : g0;
        const uint32_t box0         = use_balanced ? 1u : std::max<uint32_t>(1u, (g0 + n_tpc - 1u) / n_tpc);
        const bool use_a2           = a2_mode && (hidden == 5120u) && (inter == 2304u) && (vmoe_a2_m1_va != 0ULL);
        const bool use_fp8          = !use_a2 && vmoe_fp8_mac_on() && is_swz && (inter <= 8192u) && (vmoe_f8_kern.va != 0ULL);
        const bool use_hot          = use_fp8 && (hot_layer != nullptr) && hot_bank.active();
        const KernelSlot& ks        = use_fp8 ? vmoe_f8_kern : vmoe_kern;
        ::ge::TpcLaunchParams p{};
        p.kernel_text_hbm_va = use_a2 ? vmoe_a2_m1_va : ks.va;
        p.code_hash          = use_a2 ? vmoe_a2_m1_hash : ks.code_hash;
        p.small_vlm          = use_a2 ? vmoe_a2_m1_svlm : ks.small_vlm;
        p.grid_size[0]       = grid0;
        p.grid_size[1]       = 1u;
        p.box_size[0]        = box0;
        p.box_size[1]        = 1u;
        p.tensors.reserve(use_fp8 ? 12u : 9u);
        p.tensors.push_back(binders::to_block(binders::tensor_3d(scratch_va + sl.mid_off, ::ge::kTpcDtBf16, inter, sl.max_slots, sl.max_ae)));
        p.tensors.push_back(dn_w);
        p.tensors.push_back(dn_sc);
        p.tensors.push_back(binders::to_block(binders::tensor_1d(scratch_va + sl.active_e_off, ::ge::kTpcDtInt32, n_local)));
        p.tensors.push_back(binders::to_block(binders::tensor_1d(scratch_va + sl.active_cnt_off, ::ge::kTpcDtInt32, n_local)));
        p.tensors.push_back(binders::to_block(binders::tensor_2d(scratch_va + sl.active_tok_off, ::ge::kTpcDtInt32, sl.max_slots, n_local)));
        p.tensors.push_back(binders::to_block(binders::tensor_2d(scratch_va + sl.active_w_off, ::ge::kTpcDtFp32, sl.max_slots, n_local)));
        p.tensors.push_back(binders::to_block(binders::tensor_1d(scratch_va + sl.meta_out_off, ::ge::kTpcDtInt32, kVmoeMetaInts)));
        p.tensors.push_back(binders::to_block(binders::tensor_2d(moe_y_va, ::ge::kTpcDtFp32, hidden, rows)));
        if (use_a2) {
            const bool use_m1_split_rem = use_balanced && vmoe_m1_split_rem_on() && (rows >= 2u);
            const uint32_t flags = kVmoeFlagMulWInMid |
                                   (use_balanced ? (kVmoeFlagBalancedN | (n_tpc << kVmoeWorkerCountShift)) : 0u) |
                                   (use_m1_split_rem ? kVmoeFlagM1SplitRem : 0u);
            p.srfs = {rows, flags};
            return p;
        }
        if (use_fp8) {
            if (use_hot) {
                const uint32_t bound_slots = hot_bank.bound_slot_count();
                p.tensors.push_back(binders::to_block(binders::tensor_2d_strided(
                    hot_layer->map_va, ::ge::kTpcDtInt32, n_local, 2u, hot_bank.map_row_elems)));
                ::ge::BlockTpcTensor hw = binders::to_block(binders::tensor_4d_strided(
                    hot_layer->w_va + 2ULL * hot_bank.mat_bytes, ::ge::kTpcDtFp8_143, inter, hidden, 1u, bound_slots,
                    inter, static_cast<uint32_t>(hot_bank.mat_bytes), static_cast<uint32_t>(hot_bank.slot_bytes)));
                constexpr uint32_t kL0cdBit = 1u << 25;
                hw.tensor_config &= ~kL0cdBit;
                p.tensors.push_back(hw);
                p.tensors.push_back(binders::to_block(binders::tensor_3d_strided(
                    hot_layer->cs_va + uint64_t(2u * hot_bank.cs_m0_part_elems) * sizeof(float),
                    ::ge::kTpcDtFp32, hidden, 1u, bound_slots,
                    hot_bank.cs_m1_part_elems, hot_bank.cs_slot_elems)));
            } else {
                p.tensors.push_back(binders::to_block(binders::tensor_1d(scratch_va, ::ge::kTpcDtInt32, 1u)));
                p.tensors.push_back(binders::to_block(binders::tensor_4d(scratch_va, ::ge::kTpcDtFp8_143, 1u, 1u, 1u, 1u)));
                p.tensors.push_back(binders::to_block(binders::tensor_3d(scratch_va, ::ge::kTpcDtFp32, 1u, 1u, 1u)));
            }
        }
        // VMOE_FLAG_ACCUM_Y=0 so mode 1 initializes y_out=0.0f (clean zeroing even when n_act==0);
        // VMOE_FLAG_MUL_W_IN_MID=1 because mode 0 already scaled mid by route_w prior to q32 quant.
        // VMOE_FLAG_M1_SPLIT_REM distributes remainder N-tiles (e.g. 80 = 24x3 + 8) across TPCs
        // along the token dimension for 100% 256B cache-line-disjoint balanced execution when rows >= 2.
        const bool use_m1_split_rem = use_balanced && vmoe_m1_split_rem_on() && (rows >= 2u);
        const uint32_t flags = kVmoeFlagMulWInMid |
                               (is_swz ? 0u : kVmoeFlagLinearW) |
                               (use_fp8 ? kVmoeFlagFp8Mac : 0u) |
                               (use_hot ? kVmoeFlagHotFp8 : 0u) |
                               (use_balanced ? (kVmoeFlagBalancedN | (n_tpc << kVmoeWorkerCountShift)) : 0u) |
                               (use_m1_split_rem ? kVmoeFlagM1SplitRem : 0u);
        p.srfs = {1u, rows, flags, float_bits(kVmoeSwigluLimit)};
        return p;
    }

    static bool hot_bank_feature_enabled() noexcept {
        return vmoe_on() && vmoe_fp8_mac_on() && vmoe_hot_fp8_mib() > 0u;
    }

    // Allows an attached external consumer (e.g., CompactMoE on prefill-first boot) to lazily initialize
    // the ONE shared `hot_bank` slab before VMOE's first decode step, preventing duplicate HBM allocation.
    bool ensure_hot_bank_initialized(::ge::DirectScalCard& dev, RankDriver& d, const LiveStepBuffers& bufs,
                                     const std::string& elfs_dir, uint32_t rank, uint32_t world,
                                     std::string* err) {
        if (hot_bank.active()) return true;
        if (hot_bank.attempted) return false;
        if (!hot_bank_feature_enabled() || !dev.is_open() || !dev.has_qman_chain_sync() || !bufs.tpc_params_cb) {
            return false;
        }
        const auto& spec = d.graph().spec();
        if (!spec.ffn.moe.enabled || spec.ffn.moe.n_routed_experts == 0u || world == 0u || rank >= world ||
            (spec.ffn.moe.n_routed_experts % world) != 0u) {
            return false;
        }
        const uint32_t n_local = spec.ffn.moe.n_routed_experts / world;
        const uint32_t hidden  = spec.hidden_size;
        const uint32_t inter   = spec.ffn.moe.moe_intermediate_size;
        if (n_local == 0u || n_local > 128u || hidden == 0u || inter == 0u ||
            hidden > 8192u || inter > 8192u || (hidden % 256u) != 0u || (inter % 256u) != 0u) {
            return false;
        }
        const uint64_t cur_epoch = dev.kernel_epoch();
        if (cur_epoch != kern_epoch) {
            if (plan_kern.borrowed) plan_kern = KernelSlot{};
            if (vmoe_kern.borrowed) vmoe_kern = KernelSlot{};
            if (vmoe_f8_kern.borrowed) vmoe_f8_kern = KernelSlot{};
            if (unpack_f8_kern.borrowed) unpack_f8_kern = KernelSlot{};
            kern_epoch = cur_epoch;
        }
        if (!ensure_kernel(dev, d, elfs_dir, kVmoeFp8UnpackName, kVmoeFp8UnpackFile, unpack_f8_kern, err)) {
            return false;
        }
        kern_epoch = dev.kernel_epoch();

        struct SimpleLayerRecs {
            bool                                 has_route   = false;
            bool                                 has_combine = false;
            std::vector<const OpDispatchRecord*> up;
            std::vector<const OpDispatchRecord*> down;
        };
        std::unordered_map<int32_t, SimpleLayerRecs> by_layer;
        for (const OpDispatchRecord& op : d.trace().ops) {
            if (op.layer_idx < 0 || static_cast<size_t>(op.layer_idx) >= hot_bank.layer_lut.size()) continue;
            if (op.op_name == kRouterOp && op.op_kind == StepOpKind::TPC) {
                by_layer[op.layer_idx].has_route = true;
            } else if (op.op_name == "moe_combine") {
                by_layer[op.layer_idx].has_combine = true;
            } else if (op.op_name == "dsv4_moe_up" || op.op_name.rfind("dsv4_moe_up/", 0) == 0u) {
                by_layer[op.layer_idx].up.push_back(&op);
            } else if (op.op_name == "dsv4_moe_down" || op.op_name.rfind("dsv4_moe_down/", 0) == 0u) {
                by_layer[op.layer_idx].down.push_back(&op);
            }
        }
        std::vector<int32_t> lids;
        lids.reserve(by_layer.size());
        for (const auto& kv : by_layer) {
            if (kv.second.has_route && kv.second.has_combine && !kv.second.up.empty() && !kv.second.down.empty()) {
                lids.push_back(kv.first);
            }
        }
        if (lids.empty()) return false;
        std::sort(lids.begin(), lids.end());

        std::vector<ExtractedWeights> layer_ews(lids.size());
        std::string werr;
        for (size_t li = 0u; li < lids.size(); ++li) {
            const SimpleLayerRecs& lr = by_layer.at(lids[li]);
            if (!extract_layer_weights(d, bufs, lr.up, lr.down, n_local, hidden, inter, layer_ews[li], werr) ||
                !layer_ews[li].is_swz) {
                if (err != nullptr && !werr.empty()) *err = werr;
                return false;
            }
        }
        const uint32_t n_tpc = std::max<uint32_t>(1u, dev.chain_num_tpc());
        return hot_bank.ensure_initialized(dev, lids, layer_ews, unpack_f8_kern, n_local, hidden, inter,
                                           n_tpc, rank, err);
    }

    bool maybe_adapt_hot_bank_external(::ge::DirectScalCard& dev, uint32_t rank, std::string* err) {
        if (!hot_bank.active()) return true;
        return hot_bank.maybe_adapt_external(dev, unpack_f8_kern,
                                             std::max<uint32_t>(1u, dev.chain_num_tpc()), rank, err);
    }

    bool seed_hot_experts(::ge::DirectScalCard& dev,
                          const std::vector<std::vector<uint32_t>>& hot_eids_per_layer,
                          uint32_t rank = 0u,
                          std::string* err = nullptr) {
        return hot_bank.seed_hot_experts(
            dev, unpack_f8_kern, hot_eids_per_layer, std::max<uint32_t>(1u, dev.chain_num_tpc()), rank, err);
    }

    static uint64_t hash_chain_ops(uint64_t h, const std::vector<::ge::ChainOpSpec>& ops) noexcept {
        h = mix(h, static_cast<uint64_t>(ops.size()));
        for (const auto& op : ops) {
            h = mix(h, (static_cast<uint64_t>(op.engine_group) << 24u) |
                           (static_cast<uint64_t>(static_cast<uint8_t>(op.wait_before)) << 16u) |
                           (static_cast<uint64_t>(op.flags) << 8u) |
                           (op.signal_after ? 1ULL : 0ULL));
            if (op.engine_group == ::ge::kScalGroupTpc) {
                h = hash_tpc_params(h, op.tpc);
            } else {
                h = mix(h, op.mme_addr_a);
                h = mix(h, op.mme_addr_b);
                h = mix(h, op.mme_addr_c);
                h = mix(h, static_cast<uint64_t>(reinterpret_cast<uintptr_t>(op.mme_tmpl)));
            }
        }
        return h;
    }

    static bool resolve_bf16_mme_op(RankDriver& d, const LiveStepBuffers& bufs, const OpDispatchRecord& rec,
                                    std::vector<::ge::MmeDescriptorTemplate>& owned_tmpls,
                                    ::ge::ChainOpSpec& out_op, std::string& err) {
        if (rec.op_kind != StepOpKind::MME || rec.rmw_fused || !bufs.mme_addrs_cb) {
            err = "bf16 shared op not eligible: " + rec.op_name;
            return false;
        }
        const auto tmpl = d.executor().mme_cache().lookup(rec.mme_shape);
        if (!tmpl.has_value()) {
            err = "missing MME template for " + rec.op_name;
            return false;
        }
        const std::string wkey = "L" + std::to_string(rec.layer_idx) + "." + rec.op_name;
        auto wit = bufs.op_weight_vas.find(wkey);
        if (wit == bufs.op_weight_vas.end()) wit = bufs.op_weight_vas.find(rec.op_name);
        if (wit == bufs.op_weight_vas.end() || wit->second == 0ULL) {
            err = "missing weight VA for " + wkey;
            return false;
        }
        uint64_t a_va = 0ULL;
        uint64_t c_va = 0ULL;
        if (!bufs.mme_addrs_cb(rec, a_va, c_va, &err) || a_va == 0ULL || c_va == 0ULL) {
            if (err.empty()) err = "missing MME A/C VA for " + wkey;
            return false;
        }
        owned_tmpls.push_back(*tmpl);
        out_op = ::ge::ChainOpSpec{};
        out_op.engine_group = ::ge::kScalGroupMme;
        out_op.signal_after = true;
        out_op.mme_tmpl     = &owned_tmpls.back();
        out_op.mme_addr_a   = a_va;
        out_op.mme_addr_b   = wit->second;
        out_op.mme_addr_c   = c_va;
        return true;
    }

    static void stamp_fp8_mme_b2b(::ge::ChainOpSpec& op,
                                  uint64_t a_lo, uint64_t a_sz,
                                  uint64_t b_lo, uint64_t b_sz,
                                  uint64_t c_lo, uint64_t c_sz) noexcept {
        if (a_sz == 0ULL || b_sz == 0ULL || c_sz == 0ULL) return;
        op.mme_b2b_reads[0]        = {a_lo, a_lo + a_sz};
        op.mme_b2b_reads[1]        = {b_lo, b_lo + b_sz};
        op.mme_b2b_read_count      = 2u;
        op.mme_b2b_writes[0]       = {c_lo, c_lo + c_sz};
        op.mme_b2b_write_count     = 1u;
        op.mme_b2b_footprint_valid = true;
    }

    struct SplitFp8SharedOps {
        ::ge::TpcLaunchParams          quant_tpc{};
        std::vector<::ge::ChainOpSpec> mme_ops;
        ::ge::TpcLaunchParams          rescale_tpc{};
    };

    static bool build_fp8_shared_split(DenseFp8Cache& df8, const LiveStepBuffers& bufs,
                                       const OpDispatchRecord& rec, uint32_t rows, bool allow_dual_mme,
                                       SplitFp8SharedOps& out, std::string& err) {
        out = SplitFp8SharedOps{};
        if (!df8.ready || !df8.kernels_ready || rec.op_kind != StepOpKind::MME || rec.rmw_fused ||
            !bufs.mme_addrs_cb) {
            err = "dense_fp8 shared op not eligible: " + rec.op_name;
            return false;
        }
        const DenseFp8Cache::WeightEntry* entry = df8.find(rec.layer_idx, rec.op_name);
        if (entry == nullptr) {
            err = "dense_fp8 missing entry for " + rec.op_name;
            return false;
        }
        uint64_t a_va = 0ULL;
        uint64_t c_va = 0ULL;
        if (!bufs.mme_addrs_cb(rec, a_va, c_va, &err) || a_va == 0ULL || c_va == 0ULL) {
            if (err.empty()) err = "missing MME A/C VA for " + rec.op_name;
            return false;
        }
        const uint32_t eff_rows = (rec.mme_shape.m > 0u) ? rec.mme_shape.m : rows;
        const uint64_t need_a   = uint64_t(eff_rows) * uint64_t(entry->k);
        const uint64_t need_s   = uint64_t(eff_rows) * sizeof(float);
        if (!df8.scratch_alloc.valid() || df8.scratch_a_f8_bytes < need_a || df8.scratch_scale_bytes < need_s) {
            err = "dense_fp8 scratch too small for " + rec.op_name;
            return false;
        }
        const bool use_dual = allow_dual_mme && (eff_rows >= kDenseFp8DualMmeMinRows);
        const DenseFp8Cache::DualMmeTemplates* tmpls =
            df8.get_or_compile_template(eff_rows, entry->k, entry->n, ::ge::MmeMemorySpace::HBM, use_dual, &err);
        if (tmpls == nullptr) return false;

        out.quant_tpc = build_bf16_to_f8_row_launch(
            df8.row_va, df8.row_hash, df8.row_small_vlm,
            a_va, df8.scratch_a_f8_va, df8.scratch_row_scale_va,
            entry->c_scale_va, entry->k, eff_rows);

        const uint64_t a_bytes = uint64_t(eff_rows) * uint64_t(entry->k);
        const uint64_t b_bytes = uint64_t(entry->n) * uint64_t(entry->k);
        const uint64_t c_bytes = uint64_t(eff_rows) * uint64_t(entry->n) * sizeof(uint16_t);
        if (use_dual && tmpls->has_dual_split) {
            const uint32_t half_n     = entry->n / 2u;
            const uint64_t b_half_off = uint64_t(half_n) * uint64_t(entry->k);
            const uint64_t c_half_off = uint64_t(half_n) * sizeof(uint16_t);

            ::ge::ChainOpSpec m0{};
            m0.engine_group = ::ge::kScalGroupMme;
            m0.wait_before  = ::ge::ChainBarrierMode::kWaitTpc;
            m0.signal_after = true;
            m0.mme_tmpl     = &tmpls->dual_e0;
            m0.mme_addr_a   = df8.scratch_a_f8_va;
            m0.mme_addr_b   = entry->weight_f8_va;
            m0.mme_addr_c   = c_va;
            stamp_fp8_mme_b2b(m0, df8.scratch_a_f8_va, a_bytes,
                              entry->weight_f8_va, b_half_off,
                              c_va, (eff_rows == 1u) ? c_half_off : c_bytes);
            out.mme_ops.push_back(std::move(m0));

            ::ge::ChainOpSpec m1{};
            m1.engine_group = ::ge::kScalGroupMme;
            m1.wait_before  = ::ge::ChainBarrierMode::kWaitTpc;
            m1.signal_after = true;
            m1.flags        = static_cast<uint8_t>(m1.flags | ::ge::kChainOpSameGroupAsPrev);
            m1.mme_tmpl     = &tmpls->dual_e1;
            m1.mme_addr_a   = df8.scratch_a_f8_va;
            m1.mme_addr_b   = entry->weight_f8_va + b_half_off;
            m1.mme_addr_c   = c_va + c_half_off;
            stamp_fp8_mme_b2b(m1, df8.scratch_a_f8_va, a_bytes,
                              entry->weight_f8_va + b_half_off, b_bytes - b_half_off,
                              c_va + c_half_off, c_bytes - c_half_off);
            out.mme_ops.push_back(std::move(m1));
        } else {
            ::ge::ChainOpSpec mop{};
            mop.engine_group = ::ge::kScalGroupMme;
            mop.wait_before  = ::ge::ChainBarrierMode::kWaitTpc;
            mop.signal_after = true;
            mop.mme_tmpl     = &tmpls->coop;
            mop.mme_addr_a   = df8.scratch_a_f8_va;
            mop.mme_addr_b   = entry->weight_f8_va;
            mop.mme_addr_c   = c_va;
            stamp_fp8_mme_b2b(mop, df8.scratch_a_f8_va, a_bytes,
                              entry->weight_f8_va, b_bytes,
                              c_va, c_bytes);
            out.mme_ops.push_back(std::move(mop));
        }

        out.rescale_tpc = build_f8_post_mme_rescale_launch(
            df8.row_va, df8.row_hash, df8.row_small_vlm,
            c_va, c_va, df8.scratch_row_scale_va, entry->c_scale_va,
            entry->n, eff_rows, /*f32_in=*/false);
        return true;
    }

    VmoePlanIndex* plan_for(::ge::DirectScalCard& dev, RankDriver& d, uint64_t arena,
                            const LiveStepBuffers& bufs, const std::string& elfs_dir,
                            uint32_t rank, uint32_t world,
                            DenseFp8Cache* dense_fp8 = nullptr) {
        if (!dev.is_open() || !dev.has_qman_chain_sync() || !bufs.tpc_params_cb) {
            return nullptr;
        }
        uint32_t rows = 0u;
        for (const OpDispatchRecord& op : d.trace().ops) {
            if (op.op_name == kRouterOp) {
                rows = op.rows;
                break;
            }
        }
        const uint32_t max_rows = std::min(vmoe_max_rows(), kVmoeMaxSupportedRows);
        if (rows == 0u || rows > max_rows) return nullptr;
        // This overlay plans, banks and caches whole experts `e % world == rank`. A TP-sharded MoE pack (every
        // expert on every rank, a slice wide) runs its low batch decode through Direct Decode's inline Vector-MoE.
        if (moe_rank_shard(d.graph()).tp_sharded_moe) return nullptr;

        // Fail-closed shared-expert overlap gating:
        // - Disabled under BANZ_STEP_FAMILY_TIMING=1 so per-op profiling remains exact.
        // - If BANZ_DSV41_DENSE_FP8=1 is active, requires a ready DenseFp8Cache* (never runs BF16 MME on FP8 weights).
        int want_shared_overlap = vmoe_family_timing_on() ? 0 : vmoe_shared_overlap_mode();
        const bool df8_env_on   = dense_fp8_on();
        const bool use_df8_sh   = (dense_fp8 != nullptr && dense_fp8->ready && dense_fp8->kernels_ready);
        if (want_shared_overlap > 0 && df8_env_on && !use_df8_sh) {
            want_shared_overlap = 0;
        }

        uint64_t key = 14695981039346656037ULL;
        key = mix(key, static_cast<uint64_t>(reinterpret_cast<uintptr_t>(&d)));
        key = mix(key, arena);
        key = mix(key, bufs.tpc_bind_key);
        key = mix(key, static_cast<uint64_t>(rows));
        key = mix(key, (static_cast<uint64_t>(world) << 32u) | static_cast<uint64_t>(rank));
        key = mix(key, (static_cast<uint64_t>(want_shared_overlap) << 1u) | (use_df8_sh ? 1ULL : 0ULL));

        VmoePlanIndex& pi = plans[key];
        const uint64_t pre_epoch = dev.kernel_epoch();
        if (pi.attempted && pi.epoch == pre_epoch &&
            (!pi.usable || (scratch_alloc.valid() && pi.scratch_va == scratch_alloc.dev_va))) {
            if (pi.usable && hot_bank.active()) {
                std::string herr;
                (void)hot_bank.maybe_refresh_on_step(
                    dev, unpack_f8_kern, std::max<uint32_t>(1u, dev.chain_num_tpc()), rank, &herr);
            }
            return pi.usable ? &pi : nullptr;
        }
        free_plan_chains(dev, pi);
        pi.attempted = true;
        pi.epoch     = pre_epoch;
        pi.rows      = rows;

        const auto& spec = d.graph().spec();
        if (!spec.ffn.moe.enabled || spec.ffn.moe.n_routed_experts == 0u || world == 0u || rank >= world ||
            (spec.ffn.moe.n_routed_experts % world) != 0u) {
            return nullptr;
        }
        const uint32_t n_local = spec.ffn.moe.n_routed_experts / world;
        const uint32_t hidden  = spec.hidden_size;
        const uint32_t inter   = spec.ffn.moe.moe_intermediate_size;
        const uint32_t top_k   = spec.ffn.moe.num_experts_per_tok;
        if (n_local == 0u || n_local > 128u || top_k == 0u || top_k > 16u ||
            hidden == 0u || (hidden % 256u) != 0u || inter == 0u || (inter % 256u) != 0u) {
            return nullptr;
        }

        std::string warn_err;
        if (!ensure_kernels(dev, d, elfs_dir, &warn_err)) {
            if (rank == 0u) {
                std::fprintf(stderr, "[WARN] %s (falling back to standard MoE)\n", warn_err.c_str());
            }
            return nullptr;
        }
        pi.epoch = dev.kernel_epoch();

        // Collect routed MoE and shared-expert dispatch records by layer.
        struct LayerRecs {
            const OpDispatchRecord*              route_rec       = nullptr;
            bool                                 has_combine     = false;
            const OpDispatchRecord*              shared_up_rec   = nullptr;
            const OpDispatchRecord*              shared_act_rec  = nullptr;
            const OpDispatchRecord*              shared_down_rec = nullptr;
            std::vector<const OpDispatchRecord*> up;
            std::vector<const OpDispatchRecord*> down;
        };
        std::unordered_map<int32_t, LayerRecs> by_layer;
        for (const OpDispatchRecord& op : d.trace().ops) {
            if (op.layer_idx < 0 || static_cast<size_t>(op.layer_idx) >= pi.layer_mask.size()) continue;
            if (op.op_name == kRouterOp && op.op_kind == StepOpKind::TPC) {
                by_layer[op.layer_idx].route_rec = &op;
            } else if (op.op_name == "moe_combine") {
                by_layer[op.layer_idx].has_combine = true;
            } else if (op.op_name == "dsv4_shared_up" && op.op_kind == StepOpKind::MME) {
                by_layer[op.layer_idx].shared_up_rec = &op;
            } else if (op.op_name == "moe_shared_act" && op.op_kind == StepOpKind::TPC) {
                by_layer[op.layer_idx].shared_act_rec = &op;
            } else if (op.op_name == "dsv4_shared_down" && op.op_kind == StepOpKind::MME) {
                by_layer[op.layer_idx].shared_down_rec = &op;
            } else if (op.op_name == "dsv4_moe_up" || op.op_name.rfind("dsv4_moe_up/", 0) == 0u) {
                by_layer[op.layer_idx].up.push_back(&op);
            } else if (op.op_name == "dsv4_moe_down" || op.op_name.rfind("dsv4_moe_down/", 0) == 0u) {
                by_layer[op.layer_idx].down.push_back(&op);
            }
        }
        if (by_layer.empty()) return nullptr;

        std::vector<int32_t> lids;
        lids.reserve(by_layer.size());
        for (const auto& kv : by_layer) {
            if (kv.second.route_rec != nullptr && kv.second.has_combine &&
                !kv.second.up.empty() && !kv.second.down.empty()) {
                lids.push_back(kv.first);
            }
        }
        if (lids.empty()) return nullptr;
        std::sort(lids.begin(), lids.end());

        // Verify shared-expert records exist on all VMOE layers before enabling shared overlap.
        if (want_shared_overlap > 0) {
            if (use_df8_sh && !dense_fp8->ensure_scratch(dev, rows, std::max(hidden, inter), &warn_err)) {
                want_shared_overlap = 0;
            }
            for (int32_t lid : lids) {
                const LayerRecs& lr = by_layer.at(lid);
                if (lr.shared_up_rec == nullptr) {
                    want_shared_overlap = 0;
                    break;
                }
                if (want_shared_overlap == 2 && (lr.shared_act_rec == nullptr || lr.shared_down_rec == nullptr)) {
                    want_shared_overlap = 1;
                }
            }
        }

        // Pre-allocate the shared scratch slab ONCE at the active row ceiling (32 by default when
        // max_rows >= 8, or explicit max_rows up to 128 when opted in) so bucket transitions never
        // resize scratch_alloc and never invalidate other buckets' cached PreparedChains.
        const uint32_t prealloc_rows =
            (max_rows <= kVmoeDefaultMaxRows)
                ? ((max_rows >= 8u) ? kVmoeDefaultMaxRows : max_rows)
                : max_rows;
        const VmoeScratchLayout prealloc_sl = VmoeScratchLayout::compute(prealloc_rows, top_k, n_local, inter);
        const VmoeScratchLayout sl          = VmoeScratchLayout::compute(rows, top_k, n_local, inter);
        const uint64_t          alloc_bytes = std::max(sl.total_bytes, prealloc_sl.total_bytes);
        if (!ensure_scratch(dev, alloc_bytes, &pi, &warn_err)) {
            if (rank == 0u) {
                std::fprintf(stderr, "[WARN] vmoe: scratch HBM alloc (%llu B) failed: %s\n",
                             static_cast<unsigned long long>(alloc_bytes), warn_err.c_str());
            }
            return nullptr;
        }

        const auto& aplan = d.activation_plan();
        const ::ge::ChainBuildOptions chain_opts = default_chain_opts(/*enable_tpc_rotate=*/want_shared_overlap > 0);
        pi.chain_opts = chain_opts;
        const uint32_t n_tpc = std::max<uint32_t>(1u, dev.chain_num_tpc());
        const uint64_t scr_va = scratch_alloc.dev_va;
        const bool want_inline = vmoe_inline_on();
        const bool allow_dual_mme = dual_mme_on();
        bool all_swz = true;
        bool all_inline = want_inline;
        int  eff_shared_mode = want_shared_overlap;

        struct LayerActVAs {
            uint64_t x_va   = 0ULL;
            uint64_t ids_va = 0ULL;
            uint64_t tw_va  = 0ULL;
            uint64_t y_va   = 0ULL;
        };
        std::vector<LayerActVAs>      layer_acts(lids.size());
        std::vector<ExtractedWeights> layer_ews(lids.size());

        // Pass 1: validate activation buffers and extract per-layer MXFP4 weight windows.
        for (size_t li = 0u; li < lids.size(); ++li) {
            const int32_t lid = lids[li];
            const std::string pfx = "L" + std::to_string(lid) + ".";
            const act::PlannedBuffer* b_x   = aplan.find(pfx + "ffn_in_q8");
            const act::PlannedBuffer* b_ids = aplan.find(pfx + "topk_ids");
            const act::PlannedBuffer* b_tw  = aplan.find(pfx + "topk_w");
            const act::PlannedBuffer* b_y   = aplan.find(pfx + "moe_y");
            if (b_x == nullptr || b_ids == nullptr || b_tw == nullptr || b_y == nullptr) {
                warn_err = "missing activation buffer on L" + std::to_string(lid);
                free_plan_chains(dev, pi);
                if (rank == 0u) std::fprintf(stderr, "[WARN] vmoe: %s\n", warn_err.c_str());
                return nullptr;
            }
            if (b_x->dtype != ::ge::kTpcDtBf16 || b_x->bytes < uint64_t(hidden) * rows * sizeof(uint16_t) ||
                b_ids->dtype != ::ge::kTpcDtInt32 || b_ids->bytes < uint64_t(top_k) * rows * sizeof(int32_t) ||
                b_tw->dtype != ::ge::kTpcDtFp32 || b_tw->bytes < uint64_t(top_k) * rows * sizeof(float) ||
                b_y->dtype != ::ge::kTpcDtFp32 || b_y->bytes < uint64_t(hidden) * rows * sizeof(float)) {
                warn_err = "activation dtype/size mismatch on L" + std::to_string(lid);
                free_plan_chains(dev, pi);
                if (rank == 0u) std::fprintf(stderr, "[WARN] vmoe: %s\n", warn_err.c_str());
                return nullptr;
            }
            layer_acts[li] = LayerActVAs{arena + b_x->offset, arena + b_ids->offset,
                                         arena + b_tw->offset, arena + b_y->offset};

            const LayerRecs& lr = by_layer.at(lid);
            if (!extract_layer_weights(d, bufs, lr.up, lr.down, n_local, hidden, inter, layer_ews[li], warn_err)) {
                free_plan_chains(dev, pi);
                if (rank == 0u) {
                    std::fprintf(stderr, "[WARN] vmoe: L%d weight extraction failed (%s); falling back\n",
                                 lid, warn_err.c_str());
                }
                return nullptr;
            }
            all_swz = all_swz && layer_ews[li].is_swz;
        }

        // Initialize the persistent pre-unpacked native linear FP8_143 hot-expert bank ONCE across all buckets.
        const bool bank_was_active = hot_bank.active();
        if (vmoe_fp8_mac_on() && all_swz && (hidden <= 8192u) && (inter <= 8192u) &&
            vmoe_hot_fp8_mib() > 0u && unpack_f8_kern.valid() && !hot_bank.attempted) {
            std::string herr;
            (void)hot_bank.ensure_initialized(
                dev, lids, layer_ews, unpack_f8_kern, n_local, hidden, inter, n_tpc, rank, &herr);
        }

        // Pass 2: build per-layer TPC launches (binding fixed hot_bank VAs when active) and chains.
        for (size_t li = 0u; li < lids.size(); ++li) {
            const int32_t lid             = lids[li];
            const LayerActVAs& lact       = layer_acts[li];
            const ExtractedWeights& ew    = layer_ews[li];
            const LayerRecs& lr           = by_layer.at(lid);
            const HotFp8Bank::LayerSlotInfo* hli = hot_bank.find_layer(lid);

            const ::ge::TpcLaunchParams ap_tpc =
                make_active_plan_params(lact.ids_va, lact.tw_va,
                                        scr_va, sl, rows, top_k, n_local, rank, world);
            const ::ge::TpcLaunchParams m0_tpc =
                make_vmoe_mode0_params(lact.x_va, ew.up_w, ew.up_sc,
                                       scr_va, sl, rows, n_local, hidden, inter, ew.is_swz, n_tpc, hli);
            const ::ge::TpcLaunchParams m1_tpc =
                make_vmoe_mode1_params(ew.dn_w, ew.dn_sc, lact.y_va,
                                       scr_va, sl, rows, n_local, hidden, inter, ew.is_swz, n_tpc, hli);

            // Construct VmoeLayerPlan in-place inside node-based pi.layers so owned_mme_tmpls pointers stay stable.
            VmoeLayerPlan& lp = pi.layers[lid];
            lp = VmoeLayerPlan{};
            lp.layer_idx = lid;
            lp.is_swz    = ew.is_swz;
            lp.inline_tpc[1] = ap_tpc;
            lp.inline_tpc[2] = m0_tpc;
            lp.inline_tpc[3] = m1_tpc;
            lp.owned_mme_tmpls.reserve(2u);

            // Build shared-expert concurrent overlap ops when enabled (fail-closed to mode 0 if any bind fails).
            int layer_sh_mode = eff_shared_mode;
            SplitFp8SharedOps sh_up_fp8{};
            SplitFp8SharedOps sh_dn_fp8{};
            ::ge::ChainOpSpec sh_up_bf16{};
            ::ge::ChainOpSpec sh_dn_bf16{};
            ::ge::TpcLaunchParams sh_act_tpc{};
            if (layer_sh_mode > 0) {
                std::string sh_err;
                bool up_ok = false;
                if (use_df8_sh) {
                    up_ok = build_fp8_shared_split(*dense_fp8, bufs, *lr.shared_up_rec, rows, allow_dual_mme,
                                                   sh_up_fp8, sh_err);
                } else {
                    up_ok = resolve_bf16_mme_op(d, bufs, *lr.shared_up_rec, lp.owned_mme_tmpls, sh_up_bf16, sh_err);
                }
                if (!up_ok) {
                    layer_sh_mode = 0;
                    eff_shared_mode = 0;
                    lp.owned_mme_tmpls.clear();
                    if (rank == 0u) {
                        std::fprintf(stderr, "[WARN] vmoe: L%d shared_overlap up bind failed (%s); disabling overlap\n",
                                     lid, sh_err.c_str());
                    }
                } else if (layer_sh_mode == 2) {
                    bool dn_ok = false;
                    const ::ge::TpcKernelSlot* aslot =
                        d.executor().tpc_registry().find(lr.shared_act_rec->tpc_kernel_name);
                    if (aslot != nullptr && aslot->hbm_va != 0ULL) {
                        sh_act_tpc.kernel_text_hbm_va = aslot->hbm_va;
                        sh_act_tpc.small_vlm          = aslot->image.small_vlm;
                        sh_act_tpc.code_hash          = (aslot->code_hash != 0ULL) ? aslot->code_hash : aslot->fnv1a_hash;
                        sh_act_tpc.grid_size[0]       = lr.shared_act_rec->tpc_grid_x;
                        sh_act_tpc.box_size[0]        = 1u;
                        if (bufs.tpc_params_cb(*lr.shared_act_rec, sh_act_tpc, &sh_err)) {
                            if (use_df8_sh) {
                                dn_ok = build_fp8_shared_split(*dense_fp8, bufs, *lr.shared_down_rec, rows,
                                                               allow_dual_mme, sh_dn_fp8, sh_err);
                            } else {
                                dn_ok = resolve_bf16_mme_op(d, bufs, *lr.shared_down_rec, lp.owned_mme_tmpls,
                                                            sh_dn_bf16, sh_err);
                            }
                        }
                    }
                    if (!dn_ok) {
                        layer_sh_mode = 1;
                        eff_shared_mode = 1;
                        if (!use_df8_sh && lp.owned_mme_tmpls.size() > 1u) lp.owned_mme_tmpls.resize(1u);
                    }
                }
            }

            lp.shared_overlap_mode = layer_sh_mode;
            lp.shared_uses_fp8     = (layer_sh_mode > 0) && use_df8_sh;

            // Assemble lp.base_ops (all post-moe_route ops for this layer).
            lp.base_ops.clear();
            auto push_tpc = [&](const ::ge::TpcLaunchParams& tp, ::ge::ChainBarrierMode wait, uint8_t flg = 0u) {
                ::ge::ChainOpSpec op{};
                op.engine_group = ::ge::kScalGroupTpc;
                op.wait_before  = wait;
                op.signal_after = true;
                op.flags        = flg;
                op.tpc          = tp;
                lp.base_ops.push_back(std::move(op));
            };

            if (layer_sh_mode == 0) {
                push_tpc(lp.inline_tpc[1], ::ge::ChainBarrierMode::kNone);
                push_tpc(lp.inline_tpc[2], ::ge::ChainBarrierMode::kWaitTpc);
                push_tpc(lp.inline_tpc[3], ::ge::ChainBarrierMode::kWaitTpc);
            } else if (layer_sh_mode == 1) {
                if (use_df8_sh) {
                    // 1) shared_up quant (TPC 0..rows-1) + active_plan (1 box, same group if rows < n_tpc -> concurrent!)
                    const bool par_ap = (rows < n_tpc);
                    push_tpc(sh_up_fp8.quant_tpc, ::ge::ChainBarrierMode::kNone);
                    push_tpc(lp.inline_tpc[1],
                             par_ap ? ::ge::ChainBarrierMode::kNone : ::ge::ChainBarrierMode::kWaitTpc,
                             par_ap ? ::ge::kChainOpSameGroupAsPrev : 0u);
                    // 2) dsv4_shared_up MME (waits for TPC prep) + vmoe_m0 (same group -> waits ONLY for TPC prep,
                    //    runs 100% CONCURRENTLY with dsv4_shared_up MME!)
                    for (const auto& mop : sh_up_fp8.mme_ops) lp.base_ops.push_back(mop);
                    push_tpc(lp.inline_tpc[2], ::ge::ChainBarrierMode::kWaitTpc, ::ge::kChainOpSameGroupAsPrev);
                    // 3) vmoe_m1 waits ONLY for vmoe_m0 TPC (still overlaps any remaining shared_up MME tail).
                    push_tpc(lp.inline_tpc[3], ::ge::ChainBarrierMode::kWaitTpc);
                    // 4) Defer shared_up rescale (~5 us) to the dsv4_shared_up slot after kick_allreduce_async.
                    lp.has_deferred_rescale = true;
                    lp.deferred_rescale_tpc = sh_up_fp8.rescale_tpc;
                } else {
                    // BF16 MME: ffn_in_q8 is already complete before moe_route; launch active_plan + shared_up MME,
                    // then vmoe_m0 (same group as shared_up MME -> waits ONLY for active_plan TPC, runs concurrently!).
                    push_tpc(lp.inline_tpc[1], ::ge::ChainBarrierMode::kNone);
                    sh_up_bf16.wait_before = ::ge::ChainBarrierMode::kNone;
                    lp.base_ops.push_back(sh_up_bf16);
                    push_tpc(lp.inline_tpc[2], ::ge::ChainBarrierMode::kWaitTpc, ::ge::kChainOpSameGroupAsPrev);
                    push_tpc(lp.inline_tpc[3], ::ge::ChainBarrierMode::kWaitTpc);
                }
            } else {
                // Mode 2: overlap shared_up MME with vmoe_m0 AND shared_down MME with vmoe_m1.
                if (use_df8_sh) {
                    const bool par_ap = (rows < n_tpc);
                    push_tpc(sh_up_fp8.quant_tpc, ::ge::ChainBarrierMode::kNone);
                    push_tpc(lp.inline_tpc[1],
                             par_ap ? ::ge::ChainBarrierMode::kNone : ::ge::ChainBarrierMode::kWaitTpc,
                             par_ap ? ::ge::kChainOpSameGroupAsPrev : 0u);
                    for (const auto& mop : sh_up_fp8.mme_ops) lp.base_ops.push_back(mop);
                    push_tpc(lp.inline_tpc[2], ::ge::ChainBarrierMode::kWaitTpc, ::ge::kChainOpSameGroupAsPrev);
                    // Mid-barrier: wait for BOTH vmoe_m0 TPC and shared_up MME, then rescale -> shared_act -> dn_quant.
                    push_tpc(sh_up_fp8.rescale_tpc, ::ge::ChainBarrierMode::kWaitAll);
                    push_tpc(sh_act_tpc, ::ge::ChainBarrierMode::kWaitTpc);
                    push_tpc(sh_dn_fp8.quant_tpc, ::ge::ChainBarrierMode::kWaitTpc);
                    // Overlap shared_down MME with vmoe_m1!
                    for (const auto& mop : sh_dn_fp8.mme_ops) lp.base_ops.push_back(mop);
                    push_tpc(lp.inline_tpc[3], ::ge::ChainBarrierMode::kWaitTpc, ::ge::kChainOpSameGroupAsPrev);
                    lp.has_deferred_rescale = true;
                    lp.deferred_rescale_tpc = sh_dn_fp8.rescale_tpc;
                } else {
                    push_tpc(lp.inline_tpc[1], ::ge::ChainBarrierMode::kNone);
                    sh_up_bf16.wait_before = ::ge::ChainBarrierMode::kNone;
                    lp.base_ops.push_back(sh_up_bf16);
                    push_tpc(lp.inline_tpc[2], ::ge::ChainBarrierMode::kWaitTpc, ::ge::kChainOpSameGroupAsPrev);
                    push_tpc(sh_act_tpc, ::ge::ChainBarrierMode::kWaitAll);
                    sh_dn_bf16.wait_before = ::ge::ChainBarrierMode::kWaitTpc;
                    lp.base_ops.push_back(sh_dn_bf16);
                    push_tpc(lp.inline_tpc[3], ::ge::ChainBarrierMode::kWaitTpc, ::ge::kChainOpSameGroupAsPrev);
                }
            }

            if (lp.has_deferred_rescale) {
                uint64_t dsig = 14695981039346656037ULL;
                dsig = mix(dsig, 0x564D4F4552534331ULL); // "VMOERSC1"
                dsig = mix(dsig, static_cast<uint64_t>(lid));
                lp.deferred_rescale_sig = hash_tpc_params(dsig, lp.deferred_rescale_tpc);
                std::vector<::ge::ChainOpSpec> rops(1u);
                rops[0].engine_group = ::ge::kScalGroupTpc;
                rops[0].wait_before  = ::ge::ChainBarrierMode::kNone;
                rops[0].signal_after = true;
                rops[0].tpc          = lp.deferred_rescale_tpc;
                if (!dev.prepare_chain(rops, lp.deferred_rescale_chain, chain_opts, &warn_err)) {
                    free_plan_chains(dev, pi);
                    if (rank == 0u) {
                        std::fprintf(stderr, "[WARN] vmoe: L%d deferred rescale prepare_chain failed (%s)\n",
                                     lid, warn_err.c_str());
                    }
                    return nullptr;
                }
            }

            bool layer_inline_ok = false;
            if (want_inline && lr.route_rec != nullptr) {
                const ::ge::TpcKernelSlot* rslot =
                    d.executor().tpc_registry().find(lr.route_rec->tpc_kernel_name);
                if (rslot != nullptr && rslot->hbm_va != 0ULL) {
                    ::ge::TpcLaunchParams route_p{};
                    route_p.kernel_text_hbm_va = rslot->hbm_va;
                    route_p.small_vlm          = rslot->image.small_vlm;
                    route_p.code_hash          = (rslot->code_hash != 0ULL) ? rslot->code_hash : rslot->fnv1a_hash;
                    route_p.grid_size[0]       = lr.route_rec->tpc_grid_x;
                    route_p.box_size[0]        = 1u;
                    std::string r_err;
                    if (bufs.tpc_params_cb(*lr.route_rec, route_p, &r_err)) {
                        lp.inline_tpc[0] = std::move(route_p);
                        uint64_t isig = 14695981039346656037ULL;
                        isig = mix(isig, 0x564D4F45494E4C32ULL); // "VMOEINL2"
                        isig = mix(isig, static_cast<uint64_t>(lid));
                        isig = hash_tpc_params(isig, lp.inline_tpc[0]);
                        isig = hash_chain_ops(isig, lp.base_ops);
                        lp.inline_sig   = isig;
                        lp.inline_ready = true;
                        layer_inline_ok = true;
                    }
                }
            }
            all_inline = all_inline && layer_inline_ok;

            if (!layer_inline_ok) {
                if (!dev.prepare_chain(lp.base_ops, lp.chain, chain_opts, &warn_err)) {
                    free_plan_chains(dev, pi);
                    if (rank == 0u) {
                        std::fprintf(stderr, "[WARN] vmoe: L%d prepare_chain failed (%s); falling back\n",
                                     lid, warn_err.c_str());
                    }
                    return nullptr;
                }
                lp.chain_has_route = false;
            }
            all_swz = all_swz && ew.is_swz;
            pi.layer_mask[static_cast<size_t>(lid)] = 1u;
            pi.layer_chains[static_cast<size_t>(lid)] = &lp.chain;
            pi.layer_plans[static_cast<size_t>(lid)]  = &lp;
        }

        // If any layer failed inline route binding, fall back cleanly to legacy PreparedChain on all layers.
        if (want_inline && !all_inline) {
            for (auto& kv : pi.layers) {
                VmoeLayerPlan& lp = kv.second;
                if (lp.chain.valid()) continue;
                if (!dev.prepare_chain(lp.base_ops, lp.chain, chain_opts, &warn_err)) {
                    free_plan_chains(dev, pi);
                    if (rank == 0u) {
                        std::fprintf(stderr, "[WARN] vmoe: L%d fallback prepare_chain failed (%s)\n",
                                     lp.layer_idx, warn_err.c_str());
                    }
                    return nullptr;
                }
                lp.chain_has_route = false;
            }
        }

        // Precompute contiguous skip-block spans and O(1) dispatch_idx masks (including absorbed shared ops).
        const auto& trace_ops = d.trace().ops;
        pi.skip_spans.assign(trace_ops.size(), 0u);
        pi.skip_mask.assign(trace_ops.size(), 0u);
        pi.route_mask.assign(trace_ops.size(), 0u);
        pi.deferred_rescale_mask.assign(trace_ops.size(), 0u);

        auto layer_skips_op = [&](const OpDispatchRecord& op) noexcept -> bool {
            if (!is_vmoe_layer(pi.layer_mask, op.layer_idx)) return false;
            if (is_vmoe_skip_op(op.op_name)) return true;
            const VmoeLayerPlan* lp = pi.layer_plans[static_cast<size_t>(op.layer_idx)];
            if (lp == nullptr || lp->shared_overlap_mode == 0) return false;
            if (lp->shared_overlap_mode == 1) {
                return !lp->has_deferred_rescale && op.op_name == "dsv4_shared_up";
            }
            // Mode 2: shared_up and moe_shared_act always ran inside VMOE; shared_down skips if BF16 MME.
            if (op.op_name == "dsv4_shared_up" || op.op_name == "moe_shared_act") return true;
            return !lp->has_deferred_rescale && op.op_name == "dsv4_shared_down";
        };

        for (const OpDispatchRecord& op : trace_ops) {
            const uint32_t didx = op.dispatch_idx;
            if (didx >= trace_ops.size() || !is_vmoe_layer(pi.layer_mask, op.layer_idx)) continue;
            const VmoeLayerPlan* lp = pi.layer_plans[static_cast<size_t>(op.layer_idx)];
            if (op.op_name == kRouterOp && op.op_kind == StepOpKind::TPC) {
                pi.route_mask[didx] = 1u;
            } else if (layer_skips_op(op)) {
                pi.skip_mask[didx] = 1u;
            } else if (lp != nullptr && lp->has_deferred_rescale) {
                if ((lp->shared_overlap_mode == 1 && op.op_name == "dsv4_shared_up") ||
                    (lp->shared_overlap_mode == 2 && op.op_name == "dsv4_shared_down")) {
                    pi.deferred_rescale_mask[didx] = 1u;
                }
            }
        }
        size_t i = 0u;
        while (i < trace_ops.size()) {
            const OpDispatchRecord& op = trace_ops[i];
            if (!layer_skips_op(op)) {
                ++i;
                continue;
            }
            const int32_t lid = op.layer_idx;
            size_t j = i + 1u;
            while (j < trace_ops.size() && trace_ops[j].layer_idx == lid && layer_skips_op(trace_ops[j])) {
                ++j;
            }
            for (size_t k = i; k < j; ++k) {
                const uint32_t didx = trace_ops[k].dispatch_idx;
                if (didx < pi.skip_spans.size()) {
                    pi.skip_spans[didx] = static_cast<uint32_t>(j - k);
                }
            }
            i = j;
        }

        pi.usable              = !pi.layers.empty();
        pi.all_swz             = all_swz;
        pi.inline_enabled      = all_inline && pi.usable;
        pi.fp8_mac             = vmoe_fp8_mac_on() && all_swz && (hidden <= 8192u) && (inter <= 8192u);
        pi.shared_overlap_mode = eff_shared_mode;
        pi.shared_overlap_fp8  = (eff_shared_mode > 0) && use_df8_sh;
        pi.top_k               = top_k;
        pi.n_local             = n_local;
        pi.hidden              = hidden;
        pi.inter               = inter;
        pi.max_slots           = sl.max_slots;
        pi.max_ae              = sl.max_ae;
        pi.scratch_va          = scr_va;
        pi.scratch_bytes       = sl.total_bytes;

        if (pi.usable && bank_was_active && hot_bank.active()) {
            std::string herr;
            (void)hot_bank.maybe_refresh_on_step(dev, unpack_f8_kern, n_tpc, rank, &herr);
        }

        const size_t   row_word = (rows < 128u) ? (rows >> 6u) : 1u;
        const uint64_t row_bit  = (rows < 128u) ? (1ULL << (rows & 63u)) : (1ULL << 63u);
        if (pi.usable && (logged_rows_mask[row_word] & row_bit) == 0ULL && rank == 0u) {
            logged_rows_mask[row_word] |= row_bit;
            std::fprintf(stderr,
                         "[INFO] dsv41 vmoe: active on %zu layers (rows=%u max_ae=%u n_local=%u swz=%d "
                         "fp8=%d hot_fp8=%u/%u(slots=%u,skew=%d) inline=%d shared_ov=%d(fp8=%d) flat_m0=%d m1_split_rem=%d scratch=%.2f KiB async=%d)\n",
                         pi.layers.size(), rows, sl.max_ae, n_local, all_swz ? 1 : 0,
                         pi.fp8_mac ? 1 : 0,
                         hot_bank.active() ? hot_bank.k_slots : 0u, n_local,
                         hot_bank.active() ? hot_bank.total_slots : 0u,
                         (hot_bank.active() && hot_bank.skew_alloc_enabled) ? 1 : 0,
                         pi.inline_enabled ? 1 : 0,
                         pi.shared_overlap_mode,
                         pi.shared_overlap_fp8 ? 1 : 0,
                         vmoe_flat_m0_on() ? 1 : 0,
                         vmoe_m1_split_rem_on() ? 1 : 0,
                         static_cast<double>(sl.total_bytes) / 1024.0,
                         dev.has_async_chain() ? 1 : 0);
        }
        return pi.usable ? &pi : nullptr;
    }

    bool run_layer(::ge::DirectScalCard& dev, const VmoePlanIndex& pi, int32_t lid, std::string* err) const {
        const ::ge::PreparedChain* ch_ptr =
            (lid >= 0 && static_cast<size_t>(lid) < pi.layer_chains.size())
                ? pi.layer_chains[static_cast<size_t>(lid)]
                : nullptr;
        if (ch_ptr == nullptr || !ch_ptr->valid()) {
            if (err != nullptr) *err = "vmoe: missing prepared chain for layer " + std::to_string(lid);
            return false;
        }
        const ::ge::PreparedChain& ch = *ch_ptr;
        if (dev.has_async_chain() && ch.in_chain_sob_reset) {
            return dev.launch_chain_async(ch, err);
        }
        return dev.launch_chain_sync(ch, nullptr, err, 5000.0);
    }

    bool run_deferred_rescale(::ge::DirectScalCard& dev, const VmoePlanIndex& pi, int32_t lid, std::string* err) const {
        const VmoeLayerPlan* lp =
            (lid >= 0 && static_cast<size_t>(lid) < pi.layer_plans.size())
                ? pi.layer_plans[static_cast<size_t>(lid)]
                : nullptr;
        if (lp == nullptr || !lp->deferred_rescale_chain.valid()) {
            if (err != nullptr) *err = "vmoe: missing deferred rescale chain for layer " + std::to_string(lid);
            return false;
        }
        const ::ge::PreparedChain& ch = lp->deferred_rescale_chain;
        if (dev.has_async_chain() && ch.in_chain_sob_reset) {
            return dev.launch_chain_async(ch, err);
        }
        return dev.launch_chain_sync(ch, nullptr, err, 5000.0);
    }

    // Helper: append [moe_route, ...base_ops] into `out_ops` with exact entry barriers for inline expansion.
    static void append_inline_route_and_vmoe(const VmoeLayerPlan& lp, ::ge::ChainBarrierMode entry_wait,
                                             std::vector<::ge::ChainOpSpec>& out_ops) {
        ::ge::ChainOpSpec rop{};
        rop.engine_group = ::ge::kScalGroupTpc;
        rop.wait_before  = entry_wait;
        rop.signal_after = true;
        rop.tpc          = lp.inline_tpc[0];
        out_ops.push_back(std::move(rop));

        for (size_t oi = 0u; oi < lp.base_ops.size(); ++oi) {
            ::ge::ChainOpSpec cop = lp.base_ops[oi];
            // Any initial base_op that had kNone (starting a standalone chain) now waits for moe_route TPC
            // unless it is a BF16 shared_up MME (which reads ffn_in_q8, already ready before moe_route).
            if (cop.wait_before == ::ge::ChainBarrierMode::kNone) {
                if (cop.engine_group == ::ge::kScalGroupTpc) {
                    cop.wait_before = ::ge::ChainBarrierMode::kWaitTpc;
                } else {
                    cop.wait_before = entry_wait;
                }
            }
            out_ops.push_back(std::move(cop));
        }
    }

    // Lazy PreparedChain fallback ([moe_route, ...base_ops]) for non-chained execution or
    // BANZ_STEP_FAMILY_TIMING=1 when inline expansion is enabled.
    bool run_layer_inline_fallback(::ge::DirectScalCard& dev, const VmoePlanIndex& pi, int32_t lid,
                                   std::string* err) const {
        const VmoeLayerPlan* lp =
            (lid >= 0 && static_cast<size_t>(lid) < pi.layer_plans.size())
                ? pi.layer_plans[static_cast<size_t>(lid)]
                : nullptr;
        if (lp == nullptr || !lp->inline_ready) {
            if (err != nullptr) *err = "vmoe: missing inline plan for layer " + std::to_string(lid);
            return false;
        }
        if (!lp->chain.valid() || !lp->chain_has_route) {
            if (lp->chain.valid() && dev.is_open()) {
                dev.free_prepared_chain(lp->chain);
            }
            std::vector<::ge::ChainOpSpec> ops;
            ops.reserve(1u + lp->base_ops.size());
            append_inline_route_and_vmoe(*lp, ::ge::ChainBarrierMode::kNone, ops);
            if (!dev.prepare_chain(ops, lp->chain, pi.chain_opts, err)) {
                return false;
            }
            lp->chain_has_route = true;
        }
        if (dev.has_async_chain() && lp->chain.in_chain_sob_reset) {
            return dev.launch_chain_async(lp->chain, err);
        }
        return dev.launch_chain_sync(lp->chain, nullptr, err, 5000.0);
    }

    void install_hooks(::ge::DirectScalCard& dev, LiveStepBuffers& bufs, const VmoePlanIndex& pi) const {
        const auto lmask             = pi.layer_mask;
        const VmoePlanIndex* pi_ptr  = &pi;
        auto orig_skip               = bufs.op_hooks.skip;
        auto orig_sync               = bufs.op_hooks.sync_after;
        auto orig_async              = bufs.op_hooks.async_after;
        auto orig_after              = bufs.op_hooks.after;
        auto orig_block              = bufs.op_hooks.block;

        auto is_route = [pi_ptr](const OpDispatchRecord& rec) noexcept -> bool {
            return rec.dispatch_idx < pi_ptr->route_mask.size() &&
                   pi_ptr->route_mask[rec.dispatch_idx] != 0u;
        };
        auto is_skip = [pi_ptr](const OpDispatchRecord& rec) noexcept -> bool {
            return rec.dispatch_idx < pi_ptr->skip_mask.size() &&
                   pi_ptr->skip_mask[rec.dispatch_idx] != 0u;
        };
        auto is_def_rescale = [pi_ptr](const OpDispatchRecord& rec) noexcept -> bool {
            return rec.dispatch_idx < pi_ptr->deferred_rescale_mask.size() &&
                   pi_ptr->deferred_rescale_mask[rec.dispatch_idx] != 0u;
        };

        // ALWAYS keep O(1) skip + block jump spans over skipped routed (and absorbed shared) ops so
        // StepExecutor never iterates ~23,000 skipped records per step — even when BANZ_DSV41_VMOE_INLINE=1!
        bufs.op_hooks.skip = [orig_skip, is_skip](const OpDispatchRecord& rec) -> bool {
            if (is_skip(rec)) return true;
            return orig_skip ? orig_skip(rec) : false;
        };
        bufs.op_hooks.block = [orig_block, pi_ptr, is_skip](const OpDispatchRecord& rec) -> uint32_t {
            if (is_skip(rec)) {
                return rec.dispatch_idx < pi_ptr->skip_spans.size() ? pi_ptr->skip_spans[rec.dispatch_idx] : 0u;
            }
            return orig_block ? orig_block(rec) : 0u;
        };

        const bool has_def_rescale = pi.shared_overlap_fp8 && (pi.shared_overlap_mode > 0);
        if (pi.inline_enabled || has_def_rescale) {
            auto orig_ep = std::move(bufs.op_hooks.expand_pred);
            auto orig_ef = std::move(bufs.op_hooks.expand_fn);
            auto orig_rp = std::move(bufs.op_hooks.replace_pred);
            auto orig_rf = std::move(bufs.op_hooks.replace_fn);
            const bool inline_on = pi.inline_enabled;

            bufs.op_hooks.expand_pred = [orig_ep, is_route, is_def_rescale, inline_on, has_def_rescale](
                                            const OpDispatchRecord& rec) -> bool {
                if (orig_ep && orig_ep(rec)) return true;
                if (inline_on && is_route(rec)) return true;
                if (has_def_rescale && is_def_rescale(rec)) return true;
                return false;
            };
            bufs.op_hooks.expand_fn = [pi_ptr, orig_ep, orig_ef = std::move(orig_ef), is_route, is_def_rescale,
                                       inline_on, has_def_rescale](
                                          const OpDispatchRecord& rec,
                                          uint8_t prev_group,
                                          std::vector<::ge::MmeDescriptorTemplate>& owned_tmpls,
                                          std::vector<::ge::ChainOpSpec>& out_ops,
                                          uint64_t& seg_sig,
                                          uint8_t& out_last_group,
                                          std::string* e) -> bool {
                if (orig_ep && orig_ef && orig_ep(rec)) {
                    return orig_ef(rec, prev_group, owned_tmpls, out_ops, seg_sig, out_last_group, e);
                }
                if (inline_on && is_route(rec)) {
                    const VmoeLayerPlan* lp =
                        (rec.layer_idx >= 0 && static_cast<size_t>(rec.layer_idx) < pi_ptr->layer_plans.size())
                            ? pi_ptr->layer_plans[static_cast<size_t>(rec.layer_idx)]
                            : nullptr;
                    if (lp == nullptr || !lp->inline_ready) {
                        if (e != nullptr) *e = "vmoe: missing inline plan for layer " + std::to_string(rec.layer_idx);
                        return false;
                    }
                    const ::ge::ChainBarrierMode entry_wait = wait_for_prev_group(prev_group);
                    append_inline_route_and_vmoe(*lp, entry_wait, out_ops);
                    // When shared MME overlapped with TPC VMOE, mark both groups active (0xFE -> kWaitAll).
                    out_last_group = (lp->shared_overlap_mode > 0)
                                         ? uint8_t{0xFEu}
                                         : static_cast<uint8_t>(::ge::kScalGroupTpc);
                    seg_sig        = mix(seg_sig, lp->inline_sig);
                    seg_sig        = mix(seg_sig, (static_cast<uint64_t>(static_cast<uint8_t>(entry_wait)) << 8u) |
                                                      static_cast<uint64_t>(prev_group));
                    return true;
                }
                if (has_def_rescale && is_def_rescale(rec)) {
                    const VmoeLayerPlan* lp =
                        (rec.layer_idx >= 0 && static_cast<size_t>(rec.layer_idx) < pi_ptr->layer_plans.size())
                            ? pi_ptr->layer_plans[static_cast<size_t>(rec.layer_idx)]
                            : nullptr;
                    if (lp == nullptr || !lp->has_deferred_rescale) {
                        if (e != nullptr) *e = "vmoe: missing deferred rescale for layer " + std::to_string(rec.layer_idx);
                        return false;
                    }
                    const ::ge::ChainBarrierMode entry_wait =
                        (prev_group == 0xFFu) ? ::ge::ChainBarrierMode::kNone : ::ge::ChainBarrierMode::kWaitAll;
                    ::ge::ChainOpSpec cop{};
                    cop.engine_group = ::ge::kScalGroupTpc;
                    cop.wait_before  = entry_wait;
                    cop.signal_after = true;
                    cop.tpc          = lp->deferred_rescale_tpc;
                    out_ops.push_back(std::move(cop));
                    out_last_group = ::ge::kScalGroupTpc;
                    seg_sig        = mix(seg_sig, lp->deferred_rescale_sig);
                    seg_sig        = mix(seg_sig, static_cast<uint64_t>(static_cast<uint8_t>(entry_wait)));
                    return true;
                }
                if (e != nullptr) *e = "vmoe: unexpected op in expand_fn: " + rec.op_name;
                return false;
            };

            bufs.op_hooks.replace_pred = [orig_rp, is_route, is_def_rescale, inline_on, has_def_rescale](
                                             const OpDispatchRecord& rec) -> bool {
                if (orig_rp && orig_rp(rec)) return true;
                if (inline_on && is_route(rec)) return true;
                if (has_def_rescale && is_def_rescale(rec)) return true;
                return false;
            };
            bufs.op_hooks.replace_fn = [this, &dev, pi_ptr, orig_rp = std::move(orig_rp),
                                        orig_rf = std::move(orig_rf), is_route, is_def_rescale,
                                        inline_on, has_def_rescale](
                                           const OpDispatchRecord& rec, std::string* e) -> bool {
                if (orig_rp && orig_rf && orig_rp(rec)) {
                    return orig_rf(rec, e);
                }
                if (inline_on && is_route(rec)) {
                    return run_layer_inline_fallback(dev, *pi_ptr, rec.layer_idx, e);
                }
                if (has_def_rescale && is_def_rescale(rec)) {
                    return run_deferred_rescale(dev, *pi_ptr, rec.layer_idx, e);
                }
                if (e != nullptr) *e = "vmoe: unexpected op in replace_fn: " + rec.op_name;
                return false;
            };
        }

        if (pi.inline_enabled) {
            bufs.op_hooks.sync_after = [orig_sync, is_route](const OpDispatchRecord& rec) -> bool {
                if (is_route(rec)) return false;
                return orig_sync ? orig_sync(rec) : false;
            };
            bufs.op_hooks.after = [orig_after, is_route](const OpDispatchRecord& rec, std::string* e) -> bool {
                if (is_route(rec)) return true;
                return orig_after ? orig_after(rec, e) : true;
            };
            return;
        }

        bufs.op_hooks.sync_after = [orig_sync, lmask](const OpDispatchRecord& rec) -> bool {
            if (is_vmoe_layer(lmask, rec.layer_idx) && rec.op_name == kRouterOp) {
                // Suppress host sparse_hooks sync_after("moe_route") for zero-host-sync on-device dispatch.
                return false;
            }
            return orig_sync ? orig_sync(rec) : false;
        };

        bufs.op_hooks.async_after = [orig_async, lmask](const OpDispatchRecord& rec) -> bool {
            if (is_vmoe_layer(lmask, rec.layer_idx) && rec.op_name == kRouterOp) return true;
            return orig_async ? orig_async(rec) : false;
        };

        bufs.op_hooks.after = [this, &dev, pi_ptr, lmask, orig_after](const OpDispatchRecord& rec,
                                                                      std::string* e) -> bool {
            if (is_vmoe_layer(lmask, rec.layer_idx) && rec.op_name == kRouterOp) {
                return run_layer(dev, *pi_ptr, rec.layer_idx, e);
            }
            return orig_after ? orig_after(rec, e) : true;
        };
    }

    void install_hooks(::ge::DirectScalCard& dev, LiveStepBuffers& bufs, const VmoePlanIndex& pi,
                       StepOpHooks& saved_hooks, bool& wrapped_hooks) const {
        if (!wrapped_hooks) {
            saved_hooks   = bufs.op_hooks;
            wrapped_hooks = true;
        }
        install_hooks(dev, bufs, pi);
    }
};

} // namespace banz::dsv41

namespace banz::dsv41_weights {
using ::banz::dsv41::VmoeCache;
using ::banz::dsv41::VmoeLayerPlan;
using ::banz::dsv41::VmoePlanIndex;
using ::banz::dsv41::VmoeScratchLayout;
using ::banz::dsv41::kVmoeActivePlanFile;
using ::banz::dsv41::kVmoeActivePlanName;
using ::banz::dsv41::kVmoeFlagAccumY;
using ::banz::dsv41::kVmoeFlagBalancedN;
using ::banz::dsv41::kVmoeFlagFp8Mac;
using ::banz::dsv41::kVmoeFlagHotFp8;
using ::banz::dsv41::kVmoeFlagM1SplitRem;
using ::banz::dsv41::kVmoeFlagLinearW;
using ::banz::dsv41::kVmoeFlagMulWInMid;
using ::banz::dsv41::kVmoeFlagQ32Act;
using ::banz::dsv41::kVmoeWorkerCountShift;
using ::banz::dsv41::kVmoeKernelFile;
using ::banz::dsv41::kVmoeKernelName;
using ::banz::dsv41::kVmoeFp8UnpackFile;
using ::banz::dsv41::kVmoeFp8UnpackName;
using ::banz::dsv41::kVmoeDefaultHotFp8Mib;
using ::banz::dsv41::kVmoeDefaultHotAdaptInterval;
using ::banz::dsv41::kVmoeDefaultHotMaxSwap;
using ::banz::dsv41::kVmoeDefaultHotReserveGib;
using ::banz::dsv41::kVmoeHotFp8BudgetAuto;
using ::banz::dsv41::kVmoeHotSkewMaxPerLayer;
using ::banz::dsv41::kVmoeDefaultMaxRows;
using ::banz::dsv41::kVmoeMaxSupportedRows;
using ::banz::dsv41::kVmoeMetaInts;
using ::banz::dsv41::kVmoeSwigluLimit;
using ::banz::dsv41::vmoe_family_timing_on;
using ::banz::dsv41::vmoe_flat_m0_on;
using ::banz::dsv41::vmoe_fp8_mac_on;
using ::banz::dsv41::vmoe_hot_delta_swap_on;
using ::banz::dsv41::vmoe_hot_fp8_adapt_interval;
using ::banz::dsv41::vmoe_hot_fp8_max_swap;
using ::banz::dsv41::vmoe_hot_fp8_mib;
using ::banz::dsv41::vmoe_hot_reserve_gib;
using ::banz::dsv41::vmoe_hot_skew_alloc_on;
using ::banz::dsv41::vmoe_inline_on;
using ::banz::dsv41::vmoe_m1_split_rem_on;
using ::banz::dsv41::vmoe_max_rows;
using ::banz::dsv41::vmoe_on;
using ::banz::dsv41::vmoe_shared_overlap_mode;
} // namespace banz::dsv41_weights
