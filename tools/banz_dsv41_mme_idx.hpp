// SPDX-License-Identifier: Apache-2.0
#pragma once
// Opt-in FP8_143 Matrix-Engine DSA Indexer for DeepSeek V4.1 large-row prefill chunks.
// Controlled by BANZ_DSV41_MME_IDX=1 (default off).
//
// Replaces the TPC dot-product indexer kernel (`banz_dsv41_idx_score_bf16`) on large prefill
// chunks (rows >= 64) across all 8 index source layers (L2, 8, 14, 20, 24, 28, 32, 36) by:
//   1. `banz_dsv41_idx_q_to_f8.o` (Mode 0): 24-TPC dynamic per-head FP8_143 quant of
//      `idx_q [128, H, R]` -> SRAM `q_f8 [128, H*R_pad]` + fused FP32 `w_eff [H, R_pad]`.
//   2. `banz_dsv41_idx_q_to_f8.o` (Mode 1): 24-TPC gather + FP8_143 quant of active paged
//      indexer keys into dual ping-pong SRAM banks `k_f8[0..1] [128, S_tile]` + `k_sc[0..1]`.
//   3. Native Gaudi 2 MME FP8_143->BF16 GEMM (`M = R_tile*H, K = 128, N = S_tile, trans_b = 1`)
//      computing all H heads against shared `k_f8` in 1 single SRAM pass (`dots <= 2.0 MiB`
//      in dual ping-pong SRAM banks `dots[0..1]`, zero HBM spill), with exact MME B2B VA
//      footprints (`mme_b2b_footprint_valid = true`) + HW auto-signal so MME Engine Barriers
//      are elided across disjoint ping-pong R-tiles and S-tiles.
//   4. `banz_dsv41_idx_mme_reduce_f32.o`: 24-TPC ReLU + `k_scale` + `w_eff` FP32 head sum +
//      exact per-row causal mask (`s >= n_valid[r] -> -inf`) writing BF16 `scores_out[S_act, R]`
//      bit-compatible with existing `idx_allreduce` + `idx_select` ABI.
//
// Zero-drain fused paths (cached async `PreparedChain`s, zero mid-indexer host waits):
//   - Optional prologue fusion of `idx_wproj` BF16 MME directly ahead of `quant_q` (`fuse_wproj=true`,
//     controlled by `BANZ_DSV41_MME_IDX_FUSE_WPROJ=1`, default on).
//   - Optional epilogue / post-AR fusion of `[idx_cand_select + idx_cand_emit +] idx_select + idx_emit`
//     into one cached async `PreparedChain` (`fuse_emit=true` for single-rank or `run_post_ar_emit(...)`
//     right after `idx_allreduce`, controlled by `BANZ_DSV41_MME_IDX_FUSE_EMIT=1`, default on).
//
// Total SRAM footprint inside `d.slots()[0]`: <= 8.39 MiB (zero extra HBM scratch allocs).

#include "banz_dsv41_compact_moe.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

namespace banz::dsv41 {

inline constexpr const char* kMmeIdxQ2F8File   = "banz_dsv41_idx_q_to_f8.o";
inline constexpr const char* kMmeIdxReduceFile = "banz_dsv41_idx_mme_reduce_f32.o";

inline constexpr uint32_t kMmeIdxDim             = 128u;
inline constexpr uint32_t kMmeIdxDefaultRTile    = 64u;
inline constexpr uint32_t kMmeIdxLargeRTile      = 128u;
inline constexpr uint32_t kMmeIdxXLargeRTile     = 256u;
inline constexpr uint32_t kMmeIdxDefaultSTile    = 1024u;
inline constexpr uint32_t kMmeIdxMaxSTile        = 2048u;
inline constexpr uint32_t kMmeIdxXLargeMaxM      = 2048u; // R_tile * H_local <= 2048 => dots <= 8.0 MiB/bank @ S=2048
inline constexpr uint32_t kMmeIdxMaxM            = 1024u; // R_tile * H_local <= 1024 => dots <= 2.0 MiB/bank @ S=1024
inline constexpr uint32_t kMmeIdxFallbackMaxM    = 512u;  // Fallback if SRAM window is tight
inline constexpr uint32_t kMmeIdxMaxSramRows     = 4096u;
inline constexpr uint32_t kMmeIdxMaxCachedChains = 1024u;
inline constexpr uint32_t kMmeIdxMaxChunkOps     = 288u;  // 32K/chunk @ R_tile=256,S=2048 (274 ops), 8K @ R=128,S=1024

inline constexpr uint32_t kMmeIdxQ2F8ModeQuantQ    = 0u;
inline constexpr uint32_t kMmeIdxQ2F8ModeGatherK   = 1u;
inline constexpr uint32_t kMmeIdxQ2F8ModeCheckCand = 2u;
inline constexpr uint32_t kMmeIdxQ2F8FlagCheckPos  = 1u << 1;
inline constexpr uint32_t kMmeIdxQ2F8FlagUseCand   = 1u << 0;
inline constexpr uint32_t kMmeIdxCandProbeTpcs     = 24u;
inline constexpr uint32_t kMmeIdxCandProbeRowInts  = 64u;
inline constexpr uint64_t kMmeIdxCandProbeBytes    =
    uint64_t(kMmeIdxCandProbeTpcs) * uint64_t(kMmeIdxCandProbeRowInts) * sizeof(int32_t);

inline bool mme_idx_on() noexcept {
    static const bool on = []() noexcept {
        const char* v = std::getenv("BANZ_DSV41_MME_IDX");
        return v != nullptr && std::strcmp(v, "1") == 0;
    }();
    return on;
}

inline uint32_t mme_idx_min_rows() noexcept {
    static const uint32_t min_r = []() noexcept -> uint32_t {
        if (const char* v = std::getenv("BANZ_DSV41_MME_IDX_MIN_ROWS"); v != nullptr && v[0] != '\0') {
            const unsigned long parsed = std::strtoul(v, nullptr, 10);
            if (parsed >= 16ul && parsed <= kMmeIdxMaxSramRows) {
                return static_cast<uint32_t>(parsed);
            }
        }
        return 64u;
    }();
    return min_r;
}

inline bool mme_idx_cand_on() noexcept {
    static const bool on = []() noexcept {
        if (!mme_idx_on()) return false;
        const char* v = std::getenv("BANZ_DSV41_MME_IDX_CAND");
        return v == nullptr || std::strcmp(v, "0") != 0;
    }();
    return on;
}

inline uint32_t mme_idx_r_tile_override() noexcept {
    static const uint32_t rt = []() noexcept -> uint32_t {
        if (const char* v = std::getenv("BANZ_DSV41_MME_IDX_R_TILE"); v != nullptr && v[0] != '\0') {
            const unsigned long parsed = std::strtoul(v, nullptr, 10);
            if (parsed == 64ul || parsed == 128ul || parsed == 256ul) return static_cast<uint32_t>(parsed);
        }
        return 0u;
    }();
    return rt;
}

inline uint32_t mme_idx_s_tile_cap() noexcept {
    static const uint32_t cap = []() noexcept -> uint32_t {
        if (const char* v = std::getenv("BANZ_DSV41_MME_IDX_S_TILE"); v != nullptr && v[0] != '\0') {
            const unsigned long parsed = std::strtoul(v, nullptr, 10);
            if (parsed == 512ul || parsed == 1024ul || parsed == 2048ul) return static_cast<uint32_t>(parsed);
        }
        return kMmeIdxMaxSTile;
    }();
    return cap;
}

inline bool mme_idx_explicit_sob_on() noexcept {
    static const bool on = []() noexcept {
        const char* v = std::getenv("BANZ_DSV41_MME_IDX_EXPLICIT_SOB");
        return v == nullptr || std::strcmp(v, "0") != 0;
    }();
    return on;
}

inline bool mme_idx_b2b_on() noexcept {
    static const bool on = []() noexcept {
        const char* v = std::getenv("BANZ_DSV41_MME_IDX_B2B");
        return v == nullptr || std::strcmp(v, "0") != 0;
    }();
    return on;
}

inline bool mme_idx_fuse_wproj_on() noexcept {
    static const bool on = []() noexcept {
        const char* v = std::getenv("BANZ_DSV41_MME_IDX_FUSE_WPROJ");
        return v == nullptr || std::strcmp(v, "0") != 0;
    }();
    return on;
}

inline bool mme_idx_fuse_emit_on() noexcept {
    static const bool on = []() noexcept {
        const char* v = std::getenv("BANZ_DSV41_MME_IDX_FUSE_EMIT");
        return v == nullptr || std::strcmp(v, "0") != 0;
    }();
    return on;
}

inline bool mme_idx_cand_probe_gpu_on() noexcept {
    static const bool on = []() noexcept {
        const char* v = std::getenv("BANZ_DSV41_MME_IDX_CAND_PROBE_GPU");
        return v == nullptr || std::strcmp(v, "0") != 0;
    }();
    return on;
}

struct MmeIdxLayerPlan {
    int32_t  layer_idx    = -1;
    uint32_t rows         = 0u;
    uint32_t heads_local  = 0u;
    uint32_t full_slots   = 0u;
    uint32_t ratio        = 1u;
    uint32_t use_cand     = 0u;
    uint32_t block_size   = 0u;
    uint32_t num_blocks   = 0u;
    uint32_t mb           = 0u;
    uint32_t bt_rows      = 0u;
    uint32_t mc           = 0u;
    uint32_t cand_rows    = 0u;
    uint32_t w_scale_bits = 0u;

    uint64_t scores_va    = 0ULL;
    uint64_t bt_va        = 0ULL;
    uint64_t cand_va      = 0ULL;

    ::ge::BlockTpcTensor q_t{};
    ::ge::BlockTpcTensor w_t{};
    ::ge::BlockTpcTensor positions_t{};
    ::ge::BlockTpcTensor bt_t{};
    ::ge::BlockTpcTensor keys_t{};
    ::ge::BlockTpcTensor cand_t{};
    ::ge::BlockTpcTensor scores_full_t{};

    // Optional fused `idx_wproj` BF16 MME prologue (attn_in [rows, H] @ wproj^T -> idx_w [rows, H_local]).
    bool     has_wproj       = false;
    uint64_t wproj_a_va      = 0ULL;
    uint64_t wproj_b_va      = 0ULL;
    uint64_t wproj_c_va      = 0ULL;
    uint32_t wproj_m         = 0u;
    uint32_t wproj_k         = 0u;
    uint32_t wproj_n         = 0u;
    uint8_t  wproj_in_bytes  = 2u;
    uint8_t  wproj_out_bytes = 2u;

    // Optional fused post-AR selection + emit TPC ops (`idx_cand_select/emit` on L20, `idx_select/emit` on all).
    bool                  has_cand_select = false;
    bool                  has_cand_emit   = false;
    bool                  has_select      = false;
    bool                  has_emit        = false;
    ::ge::TpcLaunchParams cand_select_base{};
    ::ge::TpcLaunchParams cand_emit_base{};
    ::ge::TpcLaunchParams select_base{};
    ::ge::TpcLaunchParams emit_base{};
    uint64_t              cand_out_va   = 0ULL;
    uint32_t              cand_out_mc   = 0u;
    uint32_t              cand_out_rows = 0u;
};

struct MmeIdxPlanIndex {
    bool     attempted      = false;
    bool     usable         = false;
    bool     has_wproj_tmpl = false;
    bool     has_tmpl_2048  = false;
    uint32_t rows           = 0u;
    uint32_t heads_local    = 0u;
    uint32_t r_tile         = kMmeIdxDefaultRTile;
    uint32_t s_tile_cap     = kMmeIdxDefaultSTile;
    uint32_t rank           = 0u;
    uint64_t epoch          = 0ULL;

    ::ge::MmeDescriptorTemplate tmpl_2048{};
    ::ge::MmeDescriptorTemplate tmpl_1024{};
    ::ge::MmeDescriptorTemplate tmpl_512{};
    ::ge::MmeDescriptorTemplate tmpl_256{};
    ::ge::MmeDescriptorTemplate tmpl_128{};
    ::ge::MmeDescriptorTemplate tmpl_wproj{};

    std::unordered_map<int32_t, MmeIdxLayerPlan> layers;
    std::array<uint8_t, 128>                     layer_mask{};

    const ::ge::MmeDescriptorTemplate& s_tmpl(uint32_t st) const noexcept {
        if (st == 128u) return tmpl_128;
        if (st == 256u) return tmpl_256;
        if (st == 512u) return tmpl_512;
        if (st == 2048u && has_tmpl_2048) return tmpl_2048;
        return tmpl_1024;
    }

    bool covers_layer(int32_t lid) const noexcept {
        return usable && lid >= 0 && static_cast<size_t>(lid) < layer_mask.size() &&
               layer_mask[static_cast<size_t>(lid)] != 0u;
    }

    bool can_fuse_wproj(int32_t lid) const noexcept {
        if (!mme_idx_fuse_wproj_on() || !has_wproj_tmpl || !covers_layer(lid)) return false;
        const auto it = layers.find(lid);
        return it != layers.end() && it->second.has_wproj;
    }

    bool can_fuse_post_ar(int32_t lid) const noexcept {
        if (!mme_idx_fuse_emit_on() || !covers_layer(lid)) return false;
        const auto it = layers.find(lid);
        if (it == layers.end()) return false;
        const MmeIdxLayerPlan& lp = it->second;
        if (!lp.has_select || !lp.has_emit) return false;
        if (lp.has_cand_select != lp.has_cand_emit) return false;
        return true;
    }
};

struct MmeIdxCache {
    RoceFp32Kernel k_q2f8{};
    RoceFp32Kernel k_reduce{};
    bool           q2f8_borrowed   = false;
    bool           reduce_borrowed = false;
    uint64_t       q2f8_va   = 0ULL, q2f8_hash   = 0ULL;
    uint64_t       reduce_va = 0ULL, reduce_hash = 0ULL;
    bool                  q2f8_sv              = false, reduce_sv = false;
    bool                  kernels_tried        = false;
    bool                  logged_temp_fallback = false;
    std::vector<uint32_t> logged_rows;

    // On-die SRAM layout inside `d.slots()[0]` (<= 8.39 MiB total, zero HBM spill):
    //   q_f8     : 128 * 8 * 4096 * 1B = 4.000 MiB (or H * max_rows <= 4.00 MiB)
    //   w_eff    :   8 * 4096 * 4B     = 0.125 MiB
    //   k_f8[2]  : 2 * 128 * 1024 * 1B = 0.250 MiB (dual ping-pong K banks)
    //   k_sc[2]  : 2 * 1024 * 4B       = 0.008 MiB
    //   dots[2]  : 2 * 1024 * 1024 * 2B = 4.000 MiB (dual ping-pong MME output banks; 2.0 MiB in 512-M fallback)
    //   dummy    : 256 B
    uint64_t sram_q_f8_va    = 0ULL;
    uint64_t sram_w_eff_va   = 0ULL;
    uint64_t sram_k_f8_va[2] = {0ULL, 0ULL};
    uint64_t sram_k_sc_va[2] = {0ULL, 0ULL};
    uint64_t sram_dots_va[2] = {0ULL, 0ULL};
    uint64_t sram_dummy_va   = 0ULL;
    uint64_t sram_q_f8_cap   = 0ULL;
    uint64_t sram_w_eff_cap  = 0ULL;
    uint64_t sram_used_bytes = 0ULL;
    uint32_t sram_max_m      = 0u;
    uint32_t sram_max_s      = 0u;

    std::unordered_map<uint64_t, MmeIdxPlanIndex> plans;

    struct ChainEntry {
        ::ge::PreparedChain ch{};
        uint64_t            last_use = 0ULL;
    };
    std::unordered_map<uint64_t, ChainEntry> chains;
    uint64_t                                 use_tick = 0ULL;
    bool                                     pending_async_idx = false;
    uint64_t                                 cand_emit_cg_target = 0ULL;
    bool                                     cand_emit_done = false;
    ::ge::HbmAlloc                           cand_probe_hbm{};
    bool                                     cand_probe_emitted = false;
    uint64_t                                 cand_probe_cand_va = 0ULL;
    uint32_t                                 cand_probe_mc      = 0u;
    uint32_t                                 cand_probe_rows    = 0u;
    uint32_t                                 cand_probe_tag     = 0u;

    // Per-step host metadata for O(1) sequence-uniformity & shared cand[] verification (cleared in begin_step()).
    std::vector<int32_t> h_row_slots;
    bool                 have_row_slots = false;
    std::vector<int32_t> h_cand_probe;
    struct CandProbeResult {
        bool     ok      = false;
        uint32_t ref_row = 0u;
    };
    std::unordered_map<uint64_t, CandProbeResult> step_cand_probe;

    static uint64_t mix(uint64_t h, uint64_t v) noexcept {
        return (h ^ v) * 1099511628211ULL;
    }

    static uint64_t tensor_va(const ::ge::BlockTpcTensor& t) noexcept {
        return uint64_t(t.base_addr_low) | (uint64_t(t.base_addr_high) << 32u);
    }

    static uint8_t mme_dtype_bytes(::ge::MmeDType dt) noexcept {
        switch (dt) {
            case ::ge::MmeDType::FP8_143:
            case ::ge::MmeDType::FP8_152:
                return 1u;
            case ::ge::MmeDType::FP32:
                return 4u;
            case ::ge::MmeDType::BF16:
            case ::ge::MmeDType::FP16:
            default:
                return 2u;
        }
    }

    static uint64_t resolve_op_weight_va(const ::banz::OpDispatchRecord& rec,
                                         const ::banz::LiveStepBuffers& bufs) noexcept {
        if (rec.layer_idx >= 0) {
            const std::string scoped = "L" + std::to_string(rec.layer_idx) + "." + rec.op_name;
            if (auto it = bufs.op_weight_vas.find(scoped);
                it != bufs.op_weight_vas.end() && it->second != 0ULL) {
                return it->second;
            }
            if (bufs.weights != nullptr) {
                if (const auto* tv = bufs.weights->find(scoped); tv != nullptr && tv->valid()) {
                    return tv->addr;
                }
            }
        }
        if (auto it = bufs.op_weight_vas.find(rec.op_name);
            it != bufs.op_weight_vas.end() && it->second != 0ULL) {
            return it->second;
        }
        if (bufs.weights != nullptr) {
            if (const auto* tv = bufs.weights->find(rec.op_name); tv != nullptr && tv->valid()) {
                return tv->addr;
            }
        }
        return 0ULL;
    }

    static void stamp_mme_b2b_footprint(::ge::ChainOpSpec& op,
                                        uint64_t a_lo, uint64_t a_bytes,
                                        uint64_t b_lo, uint64_t b_bytes,
                                        uint64_t c_lo, uint64_t c_bytes) noexcept {
        if (a_bytes == 0ULL || b_bytes == 0ULL || c_bytes == 0ULL) return;
        op.mme_b2b_reads[0]        = {a_lo, a_lo + a_bytes};
        op.mme_b2b_reads[1]        = {b_lo, b_lo + b_bytes};
        op.mme_b2b_read_count      = 2u;
        op.mme_b2b_writes[0]       = {c_lo, c_lo + c_bytes};
        op.mme_b2b_write_count     = 1u;
        op.mme_b2b_footprint_valid = true;
    }

    static ::ge::ChainBuildOptions mme_idx_chain_opts() noexcept {
        ::ge::ChainBuildOptions opts = CompactMoeCache::default_chain_opts();
        opts.in_chain_sob_reset           = true;
        opts.enable_tpc_shadow_preload_fix = true;
        opts.enable_qman_compaction       = true;
        if (mme_idx_b2b_on()) {
            opts.enable_mme_hw_autosignal = true;
            opts.enable_mme_b2b_no_eb     = true;
        }
        opts.min_hbm_slab_free_bytes = 110ULL * 1024ULL * 1024ULL;
        return opts;
    }

    static bool is_idx_score_op(const std::string& name) noexcept {
        return name == "idx_score";
    }

    bool mark_rows_logged(uint32_t rows) {
        if (std::find(logged_rows.begin(), logged_rows.end(), rows) != logged_rows.end()) return false;
        logged_rows.push_back(rows);
        return true;
    }

    void begin_step() {
        have_row_slots      = false;
        cand_emit_cg_target = 0ULL;
        cand_emit_done      = false;
        cand_probe_emitted  = false;
        cand_probe_cand_va  = 0ULL;
        cand_probe_mc       = 0u;
        cand_probe_rows     = 0u;
        cand_probe_tag      = 0u;
        step_cand_probe.clear();
    }

    void set_host_row_slots(const int32_t* ptr, size_t n) {
        if (ptr != nullptr && n > 0u) {
            h_row_slots.assign(ptr, ptr + n);
            have_row_slots = true;
        }
    }

    bool load_one(::ge::DirectScalCard& dev, RankDriver& d, const std::string& elfs_dir, const char* name,
                  const char* file, RoceFp32Kernel& dst, bool& borrowed, uint64_t& va, uint64_t& hash, bool& sv,
                  std::string* err) {
        if (const ::ge::TpcKernelSlot* slot = d.executor().tpc_registry().find(name)) {
            borrowed = true;
            va       = slot->hbm_va;
            hash     = slot->code_hash != 0ULL ? slot->code_hash : slot->fnv1a_hash;
            sv       = slot->image.small_vlm;
            return true;
        }
        std::string le;
        if (!load_roce_kernel_file(dev, elfs_dir, file, dst, le)) {
            if (err != nullptr) *err = std::string("mme_idx: ") + le;
            return false;
        }
        borrowed = false;
        va       = dst.dev_va();
        hash     = dst.code_hash;
        sv       = dst.small_vlm;
        return true;
    }

    bool ensure_resources(::ge::DirectScalCard& dev, RankDriver& d, const std::string& elfs_dir, std::string* err) {
        if (q2f8_va != 0ULL && reduce_va != 0ULL && sram_q_f8_va != 0ULL) return true;
        if (kernels_tried) return false;
        kernels_tried = true;

        if (!load_one(dev, d, elfs_dir, "banz_dsv41_idx_q_to_f8", kMmeIdxQ2F8File, k_q2f8, q2f8_borrowed,
                      q2f8_va, q2f8_hash, q2f8_sv, err) ||
            !load_one(dev, d, elfs_dir, "banz_dsv41_idx_mme_reduce_f32", kMmeIdxReduceFile, k_reduce, reduce_borrowed,
                      reduce_va, reduce_hash, reduce_sv, err)) {
            return false;
        }

        const uint64_t sram_base = d.slots()[0];
        const auto     sram_win  = dev.query_sram_window();
        const uint64_t q_bytes   = detail::align_up_256(uint64_t(kMmeIdxDim) * 8ULL * kMmeIdxMaxSramRows);
        const uint64_t w_bytes   = detail::align_up_256(8ULL * kMmeIdxMaxSramRows * sizeof(float));

        const uint32_t req_s_cap = mme_idx_s_tile_cap();
        struct SramTier {
            uint32_t max_m;
            uint32_t max_s;
        };
        const SramTier tiers[4] = {
            {kMmeIdxXLargeMaxM, std::min(req_s_cap, kMmeIdxMaxSTile)},
            {kMmeIdxXLargeMaxM, std::min(req_s_cap, kMmeIdxDefaultSTile)},
            {kMmeIdxMaxM,       std::min(req_s_cap, kMmeIdxDefaultSTile)},
            {kMmeIdxFallbackMaxM, std::min(req_s_cap, kMmeIdxDefaultSTile)},
        };

        uint32_t max_m     = 0u;
        uint32_t max_s     = 0u;
        uint64_t k_bytes   = 0ULL;
        uint64_t ksc_bytes = 0ULL;
        uint64_t dot_bytes = 0ULL;
        uint64_t need_sram = 0ULL;
        if (sram_base != 0ULL && sram_win.has_value() && sram_base >= sram_win->base) {
            const uint64_t sram_end = sram_win->base + sram_win->bytes;
            for (const SramTier& tier : tiers) {
                const uint64_t kb  = detail::align_up_256(uint64_t(kMmeIdxDim) * tier.max_s);
                const uint64_t ksb = detail::align_up_256(uint64_t(tier.max_s) * sizeof(float));
                const uint64_t db  = detail::align_up_256(uint64_t(tier.max_m) * tier.max_s * sizeof(uint16_t));
                const uint64_t tot = q_bytes + w_bytes + 2ULL * (kb + ksb + db) + 4096ULL;
                if (sram_base + tot <= sram_end) {
                    max_m     = tier.max_m;
                    max_s     = tier.max_s;
                    k_bytes   = kb;
                    ksc_bytes = ksb;
                    dot_bytes = db;
                    need_sram = tot;
                    break;
                }
            }
        }
        if (max_m == 0u || max_s == 0u) {
            if (err != nullptr) *err = "mme_idx: insufficient SRAM window";
            return false;
        }

        uint64_t cur    = detail::align_up_256(sram_base);
        sram_q_f8_va    = cur; cur += q_bytes;
        sram_w_eff_va   = cur; cur += w_bytes;
        sram_k_f8_va[0] = cur; cur += k_bytes;
        sram_k_f8_va[1] = cur; cur += k_bytes;
        sram_k_sc_va[0] = cur; cur += ksc_bytes;
        sram_k_sc_va[1] = cur; cur += ksc_bytes;
        sram_dots_va[0] = cur; cur += dot_bytes;
        sram_dots_va[1] = cur; cur += dot_bytes;
        sram_dummy_va   = cur;
        sram_q_f8_cap   = q_bytes;
        sram_w_eff_cap  = w_bytes;
        sram_used_bytes = need_sram;
        sram_max_m      = max_m;
        sram_max_s      = max_s;
        if (mme_idx_cand_probe_gpu_on() && !cand_probe_hbm.valid()) {
            std::string perr;
            cand_probe_hbm = dev.alloc_hbm(kMmeIdxCandProbeBytes, &perr);
        }
        return true;
    }

    void drain_async(::ge::DirectScalCard& dev) noexcept {
        if (pending_async_idx && dev.is_open()) {
            std::string we;
            (void)dev.wait_chain(&we, 5000.0);
        }
        pending_async_idx = false;
    }

    void clear_chains(::ge::DirectScalCard& dev) noexcept {
        if (dev.is_open()) {
            drain_async(dev);
            for (auto& kv : chains) {
                if (kv.second.ch.valid()) dev.free_prepared_chain(kv.second.ch);
            }
        }
        chains.clear();
    }

    void clear(::ge::DirectScalCard& dev) noexcept {
        clear_chains(dev);
        plans.clear();
        if (dev.is_open()) {
            if (!q2f8_borrowed && k_q2f8.text_alloc.valid()) dev.free_hbm(k_q2f8.text_alloc);
            if (!reduce_borrowed && k_reduce.text_alloc.valid()) dev.free_hbm(k_reduce.text_alloc);
            if (cand_probe_hbm.valid()) dev.free_hbm(cand_probe_hbm);
        }
        cand_probe_hbm = {};
        k_q2f8 = k_reduce = {};
        q2f8_va = reduce_va = 0ULL;
        q2f8_hash = reduce_hash = 0ULL;
        q2f8_borrowed = reduce_borrowed = false;
        sram_q_f8_va = sram_w_eff_va = sram_dummy_va = 0ULL;
        sram_k_f8_va[0] = sram_k_f8_va[1] = 0ULL;
        sram_k_sc_va[0] = sram_k_sc_va[1] = 0ULL;
        sram_dots_va[0] = sram_dots_va[1] = 0ULL;
        sram_q_f8_cap = sram_w_eff_cap = sram_used_bytes = 0ULL;
        sram_max_m = 0u;
        sram_max_s = 0u;
        cand_emit_cg_target = 0ULL;
        cand_emit_done      = false;
        cand_probe_emitted  = false;
        cand_probe_cand_va  = 0ULL;
        cand_probe_mc       = 0u;
        cand_probe_rows     = 0u;
        cand_probe_tag      = 0u;
        kernels_tried = false;
        logged_temp_fallback = false;
        logged_rows.clear();
        step_cand_probe.clear();
    }

    static bool compile_fp8_template(uint32_t m_tile, uint32_t s_tile, ::ge::MmeDescriptorTemplate& out,
                                     std::string* err) {
        ::ge::MmeShapeKey key{};
        key.m         = m_tile;
        key.k         = kMmeIdxDim;
        key.n         = s_tile;
        key.dtype     = ::ge::MmeDType::FP8_143;
        key.trans_a   = 0u;
        key.trans_b   = 1u;
        key.out_dtype = ::ge::MmeDType::BF16;
        key.batch     = 1u;

        ::ge::NativeMmeOptions opts{};
        opts.mem_a           = ::ge::MmeMemorySpace::SRAM;
        opts.mem_b           = ::ge::MmeMemorySpace::SRAM;
        opts.mem_c           = ::ge::MmeMemorySpace::SRAM;
        opts.enable_sb_reuse = true;
        opts.fp8_bias_a      = 7u;
        opts.fp8_bias_b      = 7u;
        opts.fp8_bias_out    = 0u;

        ::ge::NativeMmeCompileResult cr = ::ge::compile_gaudi2_mme_descriptor(key, opts);
        if (!cr.ok) {
            if (err != nullptr) *err = "mme_idx: compile_gaudi2_mme_descriptor failed: " + cr.error;
            return false;
        }
        std::string verr;
        if (!::ge::validate_gaudi2_mme_desc(cr.tmpl, &verr)) {
            if (err != nullptr) *err = "mme_idx: validate_gaudi2_mme_desc failed: " + verr;
            return false;
        }
        out = std::move(cr.tmpl);
        return true;
    }

    MmeIdxPlanIndex* plan_for(::ge::DirectScalCard& dev, RankDriver& d, uint64_t arena, const LiveStepBuffers& bufs,
                              const std::string& elfs_dir, uint32_t rank) {
        if (!dev.is_open() || !dev.has_qman_chain_sync() || !bufs.tpc_params_cb) {
            return nullptr;
        }
        uint32_t rows = 0u;
        for (const OpDispatchRecord& op : d.trace().ops) {
            if (is_idx_score_op(op.op_name)) {
                rows = op.rows;
                break;
            }
        }
        if (rows < mme_idx_min_rows() || rows > kMmeIdxMaxSramRows) return nullptr;

        uint64_t key = 14695981039346656037ULL;
        key = mix(key, static_cast<uint64_t>(reinterpret_cast<uintptr_t>(&d)));
        key = mix(key, arena);
        key = mix(key, static_cast<uint64_t>(rows));

        const uint64_t   cur_epoch = dev.kernel_epoch();
        MmeIdxPlanIndex& pi        = plans[key];
        if (pi.attempted && pi.epoch == cur_epoch) return pi.usable ? &pi : nullptr;
        if (pi.epoch != 0ULL && pi.epoch != cur_epoch) clear_chains(dev);

        pi.attempted      = true;
        pi.usable         = false;
        pi.has_wproj_tmpl = false;
        pi.has_tmpl_2048  = false;
        pi.epoch          = cur_epoch;
        pi.rows           = rows;
        pi.heads_local    = 0u;
        pi.r_tile         = kMmeIdxDefaultRTile;
        pi.s_tile_cap     = kMmeIdxDefaultSTile;
        pi.layers.clear();
        pi.layer_mask.fill(0u);

        std::string warn_err;
        if (!ensure_resources(dev, d, elfs_dir, &warn_err)) {
            if (rank == 0u) std::fprintf(stderr, "[WARN] %s (falling back to TPC indexer)\n", warn_err.c_str());
            return nullptr;
        }

        const auto& spec = d.graph().spec();
        uint32_t    common_h = 0u;
        for (const OpDispatchRecord& op : d.trace().ops) {
            if (op.layer_idx < 0 || static_cast<size_t>(op.layer_idx) >= pi.layer_mask.size()) continue;
            if (!is_idx_score_op(op.op_name)) continue;
            if (!spec.is_index_source_layer(static_cast<uint32_t>(op.layer_idx))) continue;

            ::ge::TpcLaunchParams p{};
            if (const ::ge::TpcKernelSlot* slot = d.executor().tpc_registry().find(op.tpc_kernel_name)) {
                p.kernel_text_hbm_va = slot->hbm_va;
                p.small_vlm          = slot->image.small_vlm;
                p.code_hash          = slot->code_hash != 0ULL ? slot->code_hash : slot->fnv1a_hash;
            } else {
                p.kernel_text_hbm_va = q2f8_va; // non-zero placeholder satisfies binder check
            }
            if (!bufs.tpc_params_cb(op, p, &warn_err)) continue;
            if (p.tensors.size() < 7u || p.srfs.size() < 3u) continue;
            const uint32_t h_local = p.tensors[0].dim_1_size;
            if (p.tensors[0].dim_0_size != kMmeIdxDim || h_local == 0u || h_local > 32u) continue;
            if (p.tensors[4].dim_0_size != kMmeIdxDim || p.tensors[4].dim_1_size == 0u) continue;
            if (p.tensors[6].dim_0_size < 128u || (p.tensors[6].dim_0_size % 128u) != 0u) continue;
            if (common_h == 0u) {
                common_h = h_local;
            } else if (common_h != h_local) {
                continue;
            }

            MmeIdxLayerPlan lp{};
            lp.layer_idx     = op.layer_idx;
            lp.rows          = rows;
            lp.heads_local   = h_local;
            lp.full_slots    = p.tensors[6].dim_0_size;
            lp.ratio         = std::max(1u, p.srfs[0]);
            lp.use_cand      = p.srfs[1];
            lp.w_scale_bits  = p.srfs[2];
            lp.block_size    = p.tensors[4].dim_1_size;
            lp.num_blocks    = p.tensors[4].dim_3_size;
            lp.mb            = p.tensors[3].dim_0_size;
            lp.bt_rows       = p.tensors[3].dim_1_size;
            lp.mc            = p.tensors[5].dim_0_size;
            lp.cand_rows     = p.tensors[5].dim_1_size;
            lp.scores_va     = tensor_va(p.tensors[6]);
            lp.bt_va         = tensor_va(p.tensors[3]);
            lp.cand_va       = tensor_va(p.tensors[5]);
            lp.q_t           = p.tensors[0];
            lp.w_t           = p.tensors[1];
            lp.positions_t   = p.tensors[2];
            lp.bt_t          = p.tensors[3];
            lp.keys_t        = p.tensors[4];
            lp.cand_t        = p.tensors[5];
            lp.scores_full_t = p.tensors[6];

            pi.layer_mask[static_cast<size_t>(op.layer_idx)] = 1u;
            pi.layers.emplace(op.layer_idx, lp);
        }

        if (pi.layers.empty() || common_h == 0u) return nullptr;

        uint32_t r_tile = 64u;
        if (common_h <= 8u) {
            if (rows >= 512u && sram_max_m >= kMmeIdxXLargeMaxM) {
                r_tile = kMmeIdxXLargeRTile;
            } else if (rows >= 256u && sram_max_m >= kMmeIdxMaxM) {
                r_tile = kMmeIdxLargeRTile;
            } else {
                r_tile = 64u;
            }
        } else if (common_h <= 16u) {
            if (rows >= 256u && sram_max_m >= kMmeIdxXLargeMaxM) {
                r_tile = kMmeIdxLargeRTile;
            } else if (rows >= 128u && sram_max_m >= kMmeIdxMaxM) {
                r_tile = 64u;
            } else {
                r_tile = 32u;
            }
        } else {
            if (rows >= 128u && sram_max_m >= kMmeIdxXLargeMaxM) {
                r_tile = 64u;
            } else if (rows >= 64u && sram_max_m >= kMmeIdxMaxM) {
                r_tile = 32u;
            } else {
                r_tile = 16u;
            }
        }
        if (const uint32_t rt_override = mme_idx_r_tile_override(); rt_override != 0u) {
            if (rt_override * common_h <= sram_max_m) {
                r_tile = rt_override;
            }
        }

        const uint32_t want_s_cap = std::min(sram_max_s, mme_idx_s_tile_cap());
        auto compile_all_tmpls = [&](uint32_t rt, std::string* cerr) -> bool {
            const uint32_t mt        = rt * common_h;
            const uint32_t r_pad_max = ((rows + rt - 1u) / rt) * rt;
            if (mt > sram_max_m ||
                uint64_t(kMmeIdxDim) * common_h * r_pad_max > sram_q_f8_cap ||
                uint64_t(common_h) * r_pad_max * sizeof(float) > sram_w_eff_cap) {
                if (cerr != nullptr) *cerr = "mme_idx: shape exceeds SRAM budget";
                return false;
            }
            pi.has_tmpl_2048 = false;
            if (!compile_fp8_template(mt, 1024u, pi.tmpl_1024, cerr) ||
                !compile_fp8_template(mt, 512u, pi.tmpl_512, cerr) ||
                !compile_fp8_template(mt, 256u, pi.tmpl_256, cerr) ||
                !compile_fp8_template(mt, 128u, pi.tmpl_128, cerr)) {
                return false;
            }
            if (want_s_cap >= 2048u) {
                std::string err2048;
                if (compile_fp8_template(mt, 2048u, pi.tmpl_2048, &err2048)) {
                    pi.has_tmpl_2048 = true;
                }
            }
            return true;
        };

        bool compiled_ok = compile_all_tmpls(r_tile, &warn_err);
        while (!compiled_ok && r_tile > 16u) {
            const uint32_t next_rt = r_tile >> 1u;
            const uint32_t min_rt  = (common_h <= 8u) ? 64u : ((common_h <= 16u) ? 32u : 16u);
            if (next_rt < min_rt) break;
            r_tile      = next_rt;
            compiled_ok = compile_all_tmpls(r_tile, &warn_err);
        }
        if (!compiled_ok) {
            if (rank == 0u) std::fprintf(stderr, "[WARN] %s (falling back to TPC indexer)\n", warn_err.c_str());
            return nullptr;
        }

        pi.heads_local = common_h;
        pi.r_tile      = r_tile;
        pi.s_tile_cap  = pi.has_tmpl_2048 ? 2048u : std::min(want_s_cap, kMmeIdxDefaultSTile);
        pi.rank        = rank;
        pi.usable      = true;

        // Second pass: capture optional fused `idx_wproj` MME prologue and post-AR
        // `[idx_cand_select, idx_cand_emit,] idx_select, idx_emit` TPC ops so the full
        // indexer pipeline runs from cached async PreparedChains with zero host syncs.
        size_t wproj_layers   = 0u;
        size_t post_ar_layers = 0u;
        for (const OpDispatchRecord& op : d.trace().ops) {
            if (!pi.covers_layer(op.layer_idx)) continue;
            auto lit = pi.layers.find(op.layer_idx);
            if (lit == pi.layers.end()) continue;
            MmeIdxLayerPlan& lp = lit->second;

            if (op.op_kind == ::banz::StepOpKind::MME && !op.rmw_fused && op.op_name == "idx_wproj" &&
                bufs.mme_addrs_cb) {
                uint64_t a_va = 0ULL;
                uint64_t c_va = 0ULL;
                const uint64_t b_va = resolve_op_weight_va(op, bufs);
                std::string merr;
                if (b_va != 0ULL && bufs.mme_addrs_cb(op, a_va, c_va, &merr) &&
                    a_va != 0ULL && c_va != 0ULL && c_va == tensor_va(lp.w_t) &&
                    op.mme_shape.m == rows && op.mme_shape.k > 0u && op.mme_shape.n == lp.heads_local &&
                    mme_dtype_bytes(op.mme_shape.out_dtype) == 2u) {
                    if (!pi.has_wproj_tmpl) {
                        if (auto cached = d.executor().mme_cache().lookup(op.mme_shape);
                            cached.has_value() && !cached->descs.empty()) {
                            pi.tmpl_wproj     = std::move(*cached);
                            pi.has_wproj_tmpl = true;
                        } else {
                            ::ge::NativeMmeOptions wopts{};
                            wopts.mem_a           = ::ge::MmeMemorySpace::HBM;
                            wopts.mem_b           = ::ge::MmeMemorySpace::HBM;
                            wopts.mem_c           = ::ge::MmeMemorySpace::HBM;
                            wopts.enable_sb_reuse = true;
                            auto cr = ::ge::compile_gaudi2_mme_descriptor(op.mme_shape, wopts);
                            std::string verr;
                            if (cr.ok && !cr.tmpl.descs.empty() && ::ge::validate_gaudi2_mme_desc(cr.tmpl, &verr)) {
                                pi.tmpl_wproj     = std::move(cr.tmpl);
                                pi.has_wproj_tmpl = true;
                            }
                        }
                    }
                    if (pi.has_wproj_tmpl &&
                        pi.tmpl_wproj.key.m == op.mme_shape.m &&
                        pi.tmpl_wproj.key.k == op.mme_shape.k &&
                        pi.tmpl_wproj.key.n == op.mme_shape.n &&
                        pi.tmpl_wproj.key.trans_a == op.mme_shape.trans_a &&
                        pi.tmpl_wproj.key.trans_b == op.mme_shape.trans_b &&
                        pi.tmpl_wproj.key.batch == op.mme_shape.batch &&
                        pi.tmpl_wproj.key.dtype == op.mme_shape.dtype &&
                        pi.tmpl_wproj.key.out_dtype == op.mme_shape.out_dtype) {
                        lp.has_wproj       = true;
                        lp.wproj_a_va      = a_va;
                        lp.wproj_b_va      = b_va;
                        lp.wproj_c_va      = c_va;
                        lp.wproj_m         = op.mme_shape.m;
                        lp.wproj_k         = op.mme_shape.k;
                        lp.wproj_n         = op.mme_shape.n;
                        lp.wproj_in_bytes  = mme_dtype_bytes(op.mme_shape.dtype);
                        lp.wproj_out_bytes = mme_dtype_bytes(op.mme_shape.out_dtype);
                    }
                }
            } else if (op.op_kind == ::banz::StepOpKind::TPC &&
                       (op.op_name == "idx_cand_select" || op.op_name == "idx_cand_emit" ||
                        op.op_name == "idx_select" || op.op_name == "idx_emit")) {
                const ::ge::TpcKernelSlot* slot = d.executor().tpc_registry().find(op.tpc_kernel_name);
                if (slot != nullptr && slot->hbm_va != 0ULL) {
                    ::ge::TpcLaunchParams p{};
                    p.kernel_text_hbm_va = slot->hbm_va;
                    p.small_vlm          = slot->image.small_vlm;
                    p.code_hash          = slot->code_hash != 0ULL ? slot->code_hash : slot->fnv1a_hash;
                    p.grid_size[0]       = op.tpc_grid_x;
                    p.box_size[0]        = 1u;
                    std::string berr;
                    if (bufs.tpc_params_cb(op, p, &berr)) {
                        if (op.op_name == "idx_cand_select") {
                            lp.cand_select_base = std::move(p);
                            lp.has_cand_select  = true;
                        } else if (op.op_name == "idx_cand_emit") {
                            if (p.tensors.size() >= 6u) {
                                lp.cand_out_va   = tensor_va(p.tensors[5]);
                                lp.cand_out_mc   = p.tensors[5].dim_0_size;
                                lp.cand_out_rows = p.tensors[5].dim_1_size;
                            }
                            lp.cand_emit_base = std::move(p);
                            lp.has_cand_emit  = true;
                        } else if (op.op_name == "idx_select") {
                            lp.select_base = std::move(p);
                            lp.has_select  = true;
                        } else if (op.op_name == "idx_emit") {
                            lp.emit_base = std::move(p);
                            lp.has_emit  = true;
                        }
                    }
                }
            }
        }
        for (const auto& kv : pi.layers) {
            if (pi.can_fuse_wproj(kv.first)) ++wproj_layers;
            if (pi.can_fuse_post_ar(kv.first)) ++post_ar_layers;
        }

        if (rank == 0u && mark_rows_logged(rows)) {
            std::fprintf(stderr,
                         "[INFO] dsv41 mme_idx: enabled (rows=%u, H=%u, R_tile=%u, S_tile=%u, "
                         "layers=%zu, cand=%u, b2b=%u, esob=%u, wproj=%zu, post_ar=%zu, fp8_143->bf16, sram<=%.1f MiB)\n",
                         rows, common_h, r_tile, pi.s_tile_cap, pi.layers.size(),
                         mme_idx_cand_on() ? 1u : 0u, mme_idx_b2b_on() ? 1u : 0u,
                         mme_idx_explicit_sob_on() ? 1u : 0u,
                         wproj_layers, post_ar_layers,
                         static_cast<double>(sram_used_bytes) / (1024.0 * 1024.0));
        }
        return &pi;
    }

    static void decompose_s_tiles(uint32_t s_act, uint32_t s_cap,
                                  std::vector<std::pair<uint32_t, uint32_t>>& out) {
        out.clear();
        uint32_t s = 0u;
        while (s < s_act) {
            const uint32_t rem = s_act - s;
            uint32_t       st  = 128u;
            if (rem >= 2048u && s_cap >= 2048u) {
                st = 2048u;
            } else if (rem >= 1024u && s_cap >= 1024u) {
                st = 1024u;
            } else if (rem >= 512u) {
                st = 512u;
            } else if (rem >= 256u) {
                st = 256u;
            } else {
                st = 128u;
            }
            out.emplace_back(s, st);
            s += st;
        }
    }

    static void apply_explicit_sob(::ge::ChainOpSpec& op, bool use_explicit, uint8_t sig_slot,
                                   uint32_t wait_mask) noexcept {
        if (!use_explicit) return;
        op.flags           |= ::ge::kChainOpExplicitSobSlots;
        op.signal_sob_slot  = sig_slot;
        op.wait_sob_mask    = wait_mask;
    }

    void append_wproj_op(const MmeIdxPlanIndex& pi, const MmeIdxLayerPlan& lp,
                         std::vector<::ge::ChainOpSpec>& ops,
                         bool use_explicit = false, uint8_t sig_slot = 0u) const {
        const uint64_t a_bytes = uint64_t(lp.wproj_m) * uint64_t(lp.wproj_k) * uint64_t(lp.wproj_in_bytes);
        const uint64_t b_bytes = uint64_t(lp.wproj_n) * uint64_t(lp.wproj_k) * uint64_t(lp.wproj_in_bytes);
        const uint64_t c_bytes = uint64_t(lp.wproj_m) * uint64_t(lp.wproj_n) * uint64_t(lp.wproj_out_bytes);
        ::ge::ChainOpSpec op{};
        op.engine_group = ::ge::kScalGroupMme;
        op.wait_before  = ::ge::ChainBarrierMode::kNone;
        op.signal_after = true;
        apply_explicit_sob(op, use_explicit, sig_slot, 0u);
        op.mme_tmpl     = &pi.tmpl_wproj;
        op.mme_addr_a   = lp.wproj_a_va;
        op.mme_addr_b   = lp.wproj_b_va;
        op.mme_addr_c   = lp.wproj_c_va;
        stamp_mme_b2b_footprint(op, lp.wproj_a_va, a_bytes, lp.wproj_b_va, b_bytes, lp.wproj_c_va, c_bytes);
        ops.push_back(std::move(op));
    }

    void append_quant_q_op(const MmeIdxLayerPlan& lp, uint32_t r_real, uint32_t r_pad,
                           std::vector<::ge::ChainOpSpec>& ops,
                           ::ge::ChainBarrierMode wait_mode = ::ge::ChainBarrierMode::kNone,
                           bool use_explicit = false, uint8_t sig_slot = 0u, uint32_t wait_mask = 0u) const {
        const uint32_t tpcs = banz::kG2DefaultTpcCores;
        const auto q_f8_t  = ::ge::make_tpc_tensor_2d(sram_q_f8_va, ::ge::kTpcDtUint8, kMmeIdxDim,
                                                      lp.heads_local * r_pad);
        const auto w_eff_t = ::ge::make_tpc_tensor_2d(sram_w_eff_va, ::ge::kTpcDtFp32, lp.heads_local, r_pad);

        ::ge::ChainOpSpec op{};
        op.engine_group           = ::ge::kScalGroupTpc;
        op.wait_before            = wait_mode;
        op.signal_after           = true;
        apply_explicit_sob(op, use_explicit, sig_slot, wait_mask);
        op.tpc.kernel_text_hbm_va = q2f8_va;
        op.tpc.code_hash          = q2f8_hash;
        op.tpc.small_vlm          = q2f8_sv;
        op.tpc.grid_size[0]       = r_pad;
        op.tpc.grid_size[1]       = 1u;
        op.tpc.box_size[0]        = (r_pad + tpcs - 1u) / tpcs;
        op.tpc.box_size[1]        = 1u;
        op.tpc.tensors            = {lp.q_t, lp.w_t, lp.positions_t, q_f8_t, w_eff_t};
        op.tpc.srfs               = {kMmeIdxQ2F8ModeQuantQ, lp.heads_local, r_real, r_pad,
                                     lp.w_scale_bits, 0u, kMmeIdxQ2F8FlagCheckPos};
        ops.push_back(std::move(op));
    }

    void append_gather_k_op(const MmeIdxLayerPlan& lp, uint32_t s0, uint32_t st_len, uint32_t s_valid_max,
                            uint32_t bt_row, uint32_t kb, ::ge::ChainBarrierMode wait_mode,
                            std::vector<::ge::ChainOpSpec>& ops,
                            bool use_explicit = false, uint8_t sig_slot = 0u, uint32_t wait_mask = 0u) const {
        const uint32_t tpcs  = banz::kG2DefaultTpcCores;
        const auto     kf8_t = ::ge::make_tpc_tensor_2d(sram_k_f8_va[kb], ::ge::kTpcDtUint8, kMmeIdxDim, st_len);
        const auto     ksc_t = ::ge::make_tpc_tensor_2d(sram_k_sc_va[kb], ::ge::kTpcDtFp32, st_len, 1u);

        ::ge::ChainOpSpec op{};
        op.engine_group           = ::ge::kScalGroupTpc;
        op.wait_before            = wait_mode;
        op.signal_after           = true;
        apply_explicit_sob(op, use_explicit, sig_slot, wait_mask);
        op.tpc.kernel_text_hbm_va = q2f8_va;
        op.tpc.code_hash          = q2f8_hash;
        op.tpc.small_vlm          = q2f8_sv;
        op.tpc.grid_size[0]       = st_len;
        op.tpc.grid_size[1]       = 1u;
        op.tpc.box_size[0]        = (st_len + tpcs - 1u) / tpcs;
        op.tpc.box_size[1]        = 1u;
        op.tpc.tensors            = {lp.keys_t, lp.bt_t, lp.cand_t, kf8_t, ksc_t};
        op.tpc.srfs               = {kMmeIdxQ2F8ModeGatherK, s0, st_len, s_valid_max, 0u, bt_row,
                                     lp.use_cand != 0u ? kMmeIdxQ2F8FlagUseCand : 0u};
        ops.push_back(std::move(op));
    }

    void append_mme_dots_op(const MmeIdxPlanIndex& pi, const MmeIdxLayerPlan& lp, uint32_t rc, uint32_t st_len,
                            uint32_t kb, uint32_t db, ::ge::ChainBarrierMode wait_mode,
                            std::vector<::ge::ChainOpSpec>& ops,
                            bool use_explicit = false, uint8_t sig_slot = 0u, uint32_t wait_mask = 0u) const {
        const uint64_t a_va    = sram_q_f8_va + uint64_t(rc) * pi.r_tile * lp.heads_local * kMmeIdxDim;
        const uint64_t a_bytes = uint64_t(pi.r_tile) * uint64_t(lp.heads_local) * uint64_t(kMmeIdxDim);
        const uint64_t b_va    = sram_k_f8_va[kb];
        const uint64_t b_bytes = uint64_t(st_len) * uint64_t(kMmeIdxDim);
        const uint64_t c_va    = sram_dots_va[db];
        const uint64_t c_bytes = uint64_t(pi.r_tile) * uint64_t(lp.heads_local) * uint64_t(st_len) * sizeof(uint16_t);

        ::ge::ChainOpSpec op{};
        op.engine_group = ::ge::kScalGroupMme;
        op.wait_before  = wait_mode;
        op.signal_after = true;
        apply_explicit_sob(op, use_explicit, sig_slot, wait_mask);
        op.mme_tmpl     = &pi.s_tmpl(st_len);
        op.mme_addr_a   = a_va;
        op.mme_addr_b   = b_va;
        op.mme_addr_c   = c_va;
        stamp_mme_b2b_footprint(op, a_va, a_bytes, b_va, b_bytes, c_va, c_bytes);
        ops.push_back(std::move(op));
    }

    void append_reduce_op(const MmeIdxPlanIndex& pi, const MmeIdxLayerPlan& lp, uint32_t rc, uint32_t r_real,
                          uint32_t r_pad, uint32_t s0, uint32_t st_len, uint32_t s_act, uint32_t kb, uint32_t db,
                          ::ge::ChainBarrierMode wait_mode, std::vector<::ge::ChainOpSpec>& ops,
                          bool use_explicit = false, uint8_t sig_slot = 0u, uint32_t wait_mask = 0u) const {
        const uint32_t tpcs     = banz::kG2DefaultTpcCores;
        const uint32_t n_chunks = st_len / 128u;
        const uint32_t items    = pi.r_tile * n_chunks;
        const uint32_t r_start  = rc * pi.r_tile;

        const auto dots_t   = ::ge::make_tpc_tensor_2d(sram_dots_va[db], ::ge::kTpcDtBf16, st_len,
                                                       lp.heads_local * pi.r_tile);
        const auto ksc_t    = ::ge::make_tpc_tensor_2d(sram_k_sc_va[kb], ::ge::kTpcDtFp32, st_len, 1u);
        const auto w_eff_t  = ::ge::make_tpc_tensor_2d(sram_w_eff_va, ::ge::kTpcDtFp32, lp.heads_local, r_pad);
        const auto scores_t = ::ge::make_tpc_tensor_2d(lp.scores_va, ::ge::kTpcDtBf16, s_act, lp.rows);

        ::ge::ChainOpSpec op{};
        op.engine_group           = ::ge::kScalGroupTpc;
        op.wait_before            = wait_mode;
        op.signal_after           = true;
        apply_explicit_sob(op, use_explicit, sig_slot, wait_mask);
        op.tpc.kernel_text_hbm_va = reduce_va;
        op.tpc.code_hash          = reduce_hash;
        op.tpc.small_vlm          = reduce_sv;
        op.tpc.grid_size[0]       = items;
        op.tpc.grid_size[1]       = 1u;
        op.tpc.box_size[0]        = (items + tpcs - 1u) / tpcs;
        op.tpc.box_size[1]        = 1u;
        op.tpc.tensors            = {dots_t, ksc_t, w_eff_t, lp.positions_t, lp.cand_t, scores_t};
        op.tpc.srfs               = {lp.heads_local, r_start, pi.r_tile, r_real, s0, st_len, lp.ratio, lp.use_cand, 0u};
        ops.push_back(std::move(op));
    }

    static ::ge::TpcLaunchParams patch_select_scores_params(const ::ge::TpcLaunchParams& base,
                                                            const MmeIdxLayerPlan& lp,
                                                            uint32_t s_act) {
        ::ge::TpcLaunchParams p = base;
        for (::ge::BlockTpcTensor& t : p.tensors) {
            if (tensor_va(t) == lp.scores_va && t.dim_0_size == lp.full_slots && t.dim_1_size == lp.rows) {
                const uint32_t orig_cfg = t.tensor_config;
                const uint32_t orig_pad = t.padding_value;
                t = ::ge::make_tpc_tensor_2d(lp.scores_va, ::ge::kTpcDtBf16, s_act, lp.rows);
                t.tensor_config = orig_cfg;
                t.padding_value = orig_pad;
                break;
            }
        }
        const uint32_t tpcs = banz::kG2DefaultTpcCores;
        p.grid_size[0] = 1u;
        p.grid_size[1] = lp.rows;
        p.grid_size[2] = 1u;
        p.box_size[0]  = 1u;
        p.box_size[1]  = std::max(1u, (lp.rows + tpcs - 1u) / tpcs);
        p.box_size[2]  = 1u;
        return p;
    }

    static uint32_t make_cand_probe_tag(uint64_t cand_va, uint32_t mc, uint32_t rows) noexcept {
        uint64_t h = 14695981039346656037ULL;
        h = mix(h, cand_va);
        h = mix(h, mc);
        h = mix(h, rows);
        return static_cast<uint32_t>(h ^ (h >> 32u)) | 1u;
    }

    bool can_append_gpu_cand_probe(const MmeIdxLayerPlan& lp) const noexcept {
        return mme_idx_cand_probe_gpu_on() && q2f8_va != 0ULL && cand_probe_hbm.valid() &&
               lp.has_cand_emit && lp.cand_emit_base.tensors.size() >= 6u &&
               lp.cand_out_va != 0ULL && lp.cand_out_mc >= 1u && lp.cand_out_rows >= 1u;
    }

    size_t post_ar_op_count(const MmeIdxLayerPlan& lp) const noexcept {
        size_t n = 0u;
        if (lp.has_cand_select && lp.has_cand_emit) n += 2u;
        if (lp.has_select && lp.has_emit) n += 2u;
        if (can_append_gpu_cand_probe(lp)) n += 1u;
        return n;
    }

    void append_post_ar_ops(const MmeIdxLayerPlan& lp, uint32_t s_act,
                            ::ge::ChainBarrierMode first_wait,
                            std::vector<::ge::ChainOpSpec>& ops,
                            bool use_explicit = false, uint8_t sig_slot = 5u,
                            uint32_t first_wait_mask = 0u) const {
        auto push_tpc = [&](::ge::TpcLaunchParams tp, ::ge::ChainBarrierMode wait_mode, uint32_t wmask) {
            ::ge::ChainOpSpec op{};
            op.engine_group = ::ge::kScalGroupTpc;
            op.wait_before  = wait_mode;
            op.signal_after = true;
            apply_explicit_sob(op, use_explicit, sig_slot, wmask);
            op.tpc          = std::move(tp);
            ops.push_back(std::move(op));
        };

        ::ge::ChainBarrierMode w  = first_wait;
        uint32_t               wm = first_wait_mask;
        const uint32_t         post_mask = 1u << sig_slot;
        if (lp.has_cand_select && lp.has_cand_emit) {
            push_tpc(patch_select_scores_params(lp.cand_select_base, lp, s_act), w, wm);
            w  = ::ge::ChainBarrierMode::kWaitTpc;
            wm = post_mask;
            push_tpc(lp.cand_emit_base, w, wm);
        }
        if (lp.has_select && lp.has_emit) {
            push_tpc(patch_select_scores_params(lp.select_base, lp, s_act), w, wm);
            w  = ::ge::ChainBarrierMode::kWaitTpc;
            wm = post_mask;
            push_tpc(lp.emit_base, w, wm);
        }
        if (can_append_gpu_cand_probe(lp)) {
            const auto probe_t = ::ge::make_tpc_tensor_2d(
                cand_probe_hbm.dev_va, ::ge::kTpcDtInt32, kMmeIdxCandProbeRowInts, kMmeIdxCandProbeTpcs);
            const uint32_t tag = make_cand_probe_tag(lp.cand_out_va, lp.cand_out_mc, lp.cand_out_rows);
            ::ge::TpcLaunchParams cp{};
            cp.kernel_text_hbm_va = q2f8_va;
            cp.code_hash          = q2f8_hash;
            cp.small_vlm          = q2f8_sv;
            cp.grid_size[0]       = kMmeIdxCandProbeTpcs;
            cp.grid_size[1]       = 1u;
            cp.box_size[0]        = 1u;
            cp.box_size[1]        = 1u;
            cp.tensors            = {lp.cand_emit_base.tensors[0], lp.cand_emit_base.tensors[0],
                                     lp.cand_emit_base.tensors[5], probe_t, probe_t};
            cp.srfs               = {kMmeIdxQ2F8ModeCheckCand, lp.cand_out_mc, lp.cand_out_rows, tag, 0u, 0u, 0u};
            push_tpc(std::move(cp), w, wm);
        }
    }

    // Builds a hazard-free dual-bank SRAM ping-pong chain for a contiguous slice of S-tiles
    // `[t_begin, t_end)`. When `BANZ_DSV41_MME_IDX_EXPLICIT_SOB=1` (default), uses explicit
    // per-bank hardware SOB slots (`kChainOpExplicitSobSlots`) across `quant_q`, `gather_k[0..1]`,
    // `MME_dots[0..1]`, and `Reduce[0..1]` so:
    //   - `MME(t, rc -> dots[db])` waits ONLY for `gather_k(t)` (on `rc == 0`) and the prior
    //     `Reduce` on the SAME `dots[db]` (`mme_step - 2`), never stalling on `Reduce(mme_step - 1)`
    //     or `gather_k(t + 1)`!
    //   - `db = mme_step & 1` strictly alternates across both `rc` and S-tile boundaries so back-to-back
    //     MME ops always have disjoint SRAM write footprints and elide MME Engine Barriers.
    //   - `gather_k(t + 1 -> next_kb)` launches immediately after `MME(t, 0)` (overlapped with
    //     `MME(t, 0)` on TPC after `Reduce(t - 1, n_rc - 1)` completes on all 24 TPCs).
    void build_chunk_ops(const MmeIdxPlanIndex& pi, const MmeIdxLayerPlan& lp, uint32_t s_act, uint32_t r_real,
                         uint32_t n_rc, uint32_t bt_row, const std::vector<std::pair<uint32_t, uint32_t>>& stiles,
                         size_t t_begin, size_t t_end, bool include_quant_q,
                         std::vector<::ge::ChainOpSpec>& ops,
                         bool include_wproj = false, bool include_emit = false) const {
        const uint32_t r_pad       = n_rc * pi.r_tile;
        const uint32_t s_valid_max = (lp.use_cand == 0u) ? s_act : (lp.mb * lp.block_size);
        const size_t   n_tiles     = (t_end > t_begin) ? (t_end - t_begin) : 0u;
        ops.clear();
        ops.reserve((include_wproj ? 1u : 0u) + (include_quant_q ? 1u : 0u) +
                    n_tiles * (1u + 2u * size_t(n_rc)) + (include_emit ? post_ar_op_count(lp) : 0u));

        if (mme_idx_explicit_sob_on()) {
            static constexpr uint8_t  kSobTpcQuantQ   = 0u;
            static constexpr uint8_t  kSobTpcGatherK0 = 1u;
            static constexpr uint8_t  kSobTpcGatherK1 = 2u;
            static constexpr uint8_t  kSobTpcReduceD0 = 3u;
            static constexpr uint8_t  kSobTpcReduceD1 = 4u;
            static constexpr uint8_t  kSobTpcPostAr   = 5u;
            static constexpr uint8_t  kSobMmeWproj    = 0u;
            static constexpr uint8_t  kSobMmeD0       = 1u;
            static constexpr uint8_t  kSobMmeD1       = 2u;
            static constexpr uint32_t kMaskTpcQuantQ   = 1u << kSobTpcQuantQ;
            static constexpr uint32_t kMaskTpcGatherK0 = 1u << kSobTpcGatherK0;
            static constexpr uint32_t kMaskTpcGatherK1 = 1u << kSobTpcGatherK1;
            static constexpr uint32_t kMaskTpcReduceD0 = 1u << kSobTpcReduceD0;
            static constexpr uint32_t kMaskTpcReduceD1 = 1u << kSobTpcReduceD1;
            static constexpr uint32_t kMaskMmeWproj    = 1u << (::ge::ChainSyncConfig::kNumTpcSobs + kSobMmeWproj);
            static constexpr uint32_t kMaskMmeD0       = 1u << (::ge::ChainSyncConfig::kNumTpcSobs + kSobMmeD0);
            static constexpr uint32_t kMaskMmeD1       = 1u << (::ge::ChainSyncConfig::kNumTpcSobs + kSobMmeD1);

            if (include_wproj) {
                append_wproj_op(pi, lp, ops, true, kSobMmeWproj);
            }
            if (n_tiles == 0u) {
                if (include_quant_q) {
                    append_quant_q_op(lp, r_real, r_pad, ops,
                                      include_wproj ? ::ge::ChainBarrierMode::kWaitMme : ::ge::ChainBarrierMode::kNone,
                                      true, kSobTpcQuantQ, include_wproj ? kMaskMmeWproj : 0u);
                }
                if (include_emit) {
                    const uint32_t wm = include_quant_q ? kMaskTpcQuantQ : 0u;
                    append_post_ar_ops(lp, s_act,
                                       wm != 0u ? ::ge::ChainBarrierMode::kWaitTpc : ::ge::ChainBarrierMode::kNone,
                                       ops, true, kSobTpcPostAr, wm);
                }
                return;
            }

            // When `idx_wproj` is fused on MME, issue `gather_k(0)` on TPC FIRST (kNone) so it
            // overlaps in parallel with `idx_wproj` MME before `quant_q` waits on `kMaskMmeWproj`.
            if (include_wproj) {
                append_gather_k_op(lp, stiles[t_begin].first, stiles[t_begin].second, s_valid_max, bt_row, 0u,
                                   ::ge::ChainBarrierMode::kNone, ops, true, kSobTpcGatherK0, 0u);
                if (include_quant_q) {
                    append_quant_q_op(lp, r_real, r_pad, ops, ::ge::ChainBarrierMode::kWaitMme,
                                      true, kSobTpcQuantQ, kMaskMmeWproj);
                }
            } else {
                if (include_quant_q) {
                    append_quant_q_op(lp, r_real, r_pad, ops, ::ge::ChainBarrierMode::kNone,
                                      true, kSobTpcQuantQ, 0u);
                }
                append_gather_k_op(lp, stiles[t_begin].first, stiles[t_begin].second, s_valid_max, bt_row, 0u,
                                   ::ge::ChainBarrierMode::kNone, ops, true, kSobTpcGatherK0, 0u);
            }

            uint32_t mme_step        = 0u;
            bool     red_signaled[2] = {false, false};
            bool     prev_tile_all24 = true;

            for (size_t local_t = 0u; local_t < n_tiles; ++local_t) {
                const size_t   t             = t_begin + local_t;
                const uint32_t s0            = stiles[t].first;
                const uint32_t st_len        = stiles[t].second;
                const uint32_t kb            = static_cast<uint32_t>(local_t & 1u);
                const uint32_t next_kb       = kb ^ 1u;
                const bool     has_nx        = (t + 1u) < t_end;
                const bool     cur_red_all24 = (pi.r_tile * (st_len / 128u)) >= banz::kG2DefaultTpcCores;

                for (uint32_t rc = 0u; rc < n_rc; ++rc) {
                    const uint32_t db = mme_step & 1u;
                    uint32_t       mme_wait_mask = 0u;
                    if (rc == 0u) {
                        mme_wait_mask |= (kb == 0u) ? kMaskTpcGatherK0 : kMaskTpcGatherK1;
                        if (local_t == 0u && include_quant_q) mme_wait_mask |= kMaskTpcQuantQ;
                    }
                    if (red_signaled[db]) {
                        mme_wait_mask |= (db == 0u) ? kMaskTpcReduceD0 : kMaskTpcReduceD1;
                    }
                    const ::ge::ChainBarrierMode mme_wait =
                        (mme_wait_mask != 0u) ? ::ge::ChainBarrierMode::kWaitTpc : ::ge::ChainBarrierMode::kNone;
                    append_mme_dots_op(pi, lp, rc, st_len, kb, db, mme_wait, ops, true,
                                       (db == 0u) ? kSobMmeD0 : kSobMmeD1, mme_wait_mask);

                    // Prefetch next S-tile's keys into `next_kb` right after `MME(t, 0)` so gather_k(t+1)
                    // overlaps with `MME(t, 0)`. At `local_t == 0`, bank 1 is untouched; at `local_t >= 1`,
                    // all `Reduce(t-1, *)` (and therefore `MME(t-1, *)`) have already finished on `next_kb`.
                    if (rc == 0u && has_nx) {
                        uint32_t gk_wait_mask = 0u;
                        if (local_t > 0u && !prev_tile_all24) {
                            if (red_signaled[0]) gk_wait_mask |= kMaskTpcReduceD0;
                            if (red_signaled[1]) gk_wait_mask |= kMaskTpcReduceD1;
                        }
                        append_gather_k_op(lp, stiles[t + 1u].first, stiles[t + 1u].second, s_valid_max, bt_row,
                                           next_kb,
                                           (gk_wait_mask != 0u) ? ::ge::ChainBarrierMode::kWaitTpc
                                                                : ::ge::ChainBarrierMode::kNone,
                                           ops, true,
                                           (next_kb == 0u) ? kSobTpcGatherK0 : kSobTpcGatherK1, gk_wait_mask);
                    }

                    append_reduce_op(pi, lp, rc, r_real, r_pad, s0, st_len, s_act, kb, db,
                                     ::ge::ChainBarrierMode::kWaitMme, ops, true,
                                     (db == 0u) ? kSobTpcReduceD0 : kSobTpcReduceD1,
                                     (db == 0u) ? kMaskMmeD0 : kMaskMmeD1);
                    red_signaled[db] = true;
                    ++mme_step;
                }
                prev_tile_all24 = cur_red_all24;
            }
            if (include_emit) {
                const uint32_t wm = (red_signaled[0] ? kMaskTpcReduceD0 : 0u) |
                                    (red_signaled[1] ? kMaskTpcReduceD1 : 0u);
                append_post_ar_ops(lp, s_act,
                                   wm != 0u ? ::ge::ChainBarrierMode::kWaitTpc : ::ge::ChainBarrierMode::kNone,
                                   ops, true, kSobTpcPostAr, wm);
            }
            return;
        }

        if (include_wproj) {
            append_wproj_op(pi, lp, ops);
        }
        if (n_tiles == 0u) {
            if (include_quant_q) {
                append_quant_q_op(lp, r_real, r_pad, ops,
                                  include_wproj ? ::ge::ChainBarrierMode::kWaitMme : ::ge::ChainBarrierMode::kNone);
            }
            if (include_emit) {
                append_post_ar_ops(lp, s_act,
                                   ops.empty() ? ::ge::ChainBarrierMode::kNone : ::ge::ChainBarrierMode::kWaitTpc,
                                   ops);
            }
            return;
        }

        // Overlap gather_k(0) on TPC with fused idx_wproj on MME when both are present.
        if (include_wproj) {
            append_gather_k_op(lp, stiles[t_begin].first, stiles[t_begin].second, s_valid_max, bt_row, 0u,
                               ::ge::ChainBarrierMode::kNone, ops);
            if (include_quant_q) {
                append_quant_q_op(lp, r_real, r_pad, ops, ::ge::ChainBarrierMode::kWaitMme);
            }
        } else {
            if (include_quant_q) {
                append_quant_q_op(lp, r_real, r_pad, ops, ::ge::ChainBarrierMode::kNone);
            }
            append_gather_k_op(lp, stiles[t_begin].first, stiles[t_begin].second, s_valid_max, bt_row, 0u,
                               ::ge::ChainBarrierMode::kNone, ops);
        }

        for (size_t local_t = 0u; local_t < n_tiles; ++local_t) {
            const size_t   t      = t_begin + local_t;
            const uint32_t s0     = stiles[t].first;
            const uint32_t st_len = stiles[t].second;
            const uint32_t kb     = static_cast<uint32_t>(local_t & 1u);
            const bool     has_nx = (t + 1u) < t_end;
            const bool prefetch_after_r0 =
                has_nx && n_rc >= 2u && stiles[t + 1u].second >= 512u &&
                (pi.r_tile * (st_len / 128u)) >= 256u;

            for (uint32_t rc = 0u; rc < n_rc; ++rc) {
                const uint32_t db = (n_rc == 1u) ? kb : (rc & 1u);
                const ::ge::ChainBarrierMode mme_wait =
                    (rc == 0u || db == 0u) ? ::ge::ChainBarrierMode::kWaitTpc : ::ge::ChainBarrierMode::kNone;
                append_mme_dots_op(pi, lp, rc, st_len, kb, db, mme_wait, ops);
                append_reduce_op(pi, lp, rc, r_real, r_pad, s0, st_len, s_act, kb, db,
                                 ::ge::ChainBarrierMode::kWaitMme, ops);

                if (rc == 0u && prefetch_after_r0) {
                    const uint32_t next_kb = kb ^ 1u;
                    append_gather_k_op(lp, stiles[t + 1u].first, stiles[t + 1u].second, s_valid_max, bt_row, next_kb,
                                       ::ge::ChainBarrierMode::kNone, ops);
                }
            }
            if (has_nx && !prefetch_after_r0) {
                const uint32_t next_kb = kb ^ 1u;
                append_gather_k_op(lp, stiles[t + 1u].first, stiles[t + 1u].second, s_valid_max, bt_row, next_kb,
                                   ::ge::ChainBarrierMode::kNone, ops);
            }
        }
        if (include_emit) {
            append_post_ar_ops(lp, s_act, ::ge::ChainBarrierMode::kWaitTpc, ops);
        }
    }

    uint64_t chunk_chain_key(const MmeIdxPlanIndex& pi, int32_t lid, uint32_t s_act, uint32_t r_real,
                             uint32_t n_rc, uint32_t bt_row, size_t t_begin, size_t t_end,
                             bool include_quant_q, bool include_wproj = false,
                             bool include_emit = false) const noexcept {
        uint64_t k = 14695981039346656037ULL;
        k = mix(k, static_cast<uint64_t>(reinterpret_cast<uintptr_t>(&pi)));
        k = mix(k, static_cast<uint64_t>(static_cast<uint32_t>(lid)));
        k = mix(k, s_act);
        k = mix(k, r_real);
        k = mix(k, n_rc);
        k = mix(k, bt_row);
        k = mix(k, static_cast<uint64_t>(t_begin));
        k = mix(k, static_cast<uint64_t>(t_end));
        const uint64_t flags = (include_quant_q ? 1ULL : 0ULL) |
                               (include_wproj ? 2ULL : 0ULL) |
                               (include_emit ? 4ULL : 0ULL) |
                               (mme_idx_b2b_on() ? 8ULL : 0ULL) |
                               (mme_idx_explicit_sob_on() ? 16ULL : 0ULL) |
                               ((include_emit && mme_idx_cand_probe_gpu_on() && cand_probe_hbm.valid()) ? 32ULL : 0ULL);
        k = mix(k, flags);
        k = mix(k, pi.epoch);
        return k;
    }

    uint64_t post_ar_chain_key(const MmeIdxPlanIndex& pi, const MmeIdxLayerPlan& lp, uint32_t s_act) const noexcept {
        uint64_t k = 0x504F535441524958ULL; // "POSTARIX"
        k = mix(k, static_cast<uint64_t>(reinterpret_cast<uintptr_t>(&pi)));
        k = mix(k, static_cast<uint64_t>(static_cast<uint32_t>(lp.layer_idx)));
        k = mix(k, s_act);
        k = mix(k, can_append_gpu_cand_probe(lp) ? 1ULL : 0ULL);
        k = mix(k, pi.epoch);
        return k;
    }

    void evict_lru_if_needed(::ge::DirectScalCard& dev, uint64_t pinned_tick) {
        if (chains.size() < kMmeIdxMaxCachedChains) return;
        drain_async(dev);
        auto victim = chains.end();
        for (auto it = chains.begin(); it != chains.end(); ++it) {
            if (it->second.last_use > pinned_tick) continue;
            if (victim == chains.end() || it->second.last_use < victim->second.last_use) victim = it;
        }
        if (victim != chains.end()) {
            if (victim->second.ch.valid()) dev.free_prepared_chain(victim->second.ch);
            chains.erase(victim);
        }
    }

    const ::ge::PreparedChain* get_or_prepare_chunk_chain(
        ::ge::DirectScalCard& dev, const MmeIdxPlanIndex& pi, const MmeIdxLayerPlan& lp, uint32_t s_act,
        uint32_t r_real, uint32_t n_rc, uint32_t bt_row, const std::vector<std::pair<uint32_t, uint32_t>>& stiles,
        size_t t_begin, size_t t_end, bool include_quant_q, uint64_t pinned_tick, std::string* prep_err = nullptr,
        bool include_wproj = false, bool include_emit = false) {
        const uint64_t ck = chunk_chain_key(pi, lp.layer_idx, s_act, r_real, n_rc, bt_row, t_begin, t_end,
                                            include_quant_q, include_wproj, include_emit);
        if (const auto it = chains.find(ck); it != chains.end()) {
            it->second.last_use = ++use_tick;
            return &it->second.ch;
        }

        evict_lru_if_needed(dev, pinned_tick);

        std::vector<::ge::ChainOpSpec> ops;
        build_chunk_ops(pi, lp, s_act, r_real, n_rc, bt_row, stiles, t_begin, t_end, include_quant_q, ops,
                        include_wproj, include_emit);
        const ::ge::ChainBuildOptions opts = mme_idx_chain_opts();
        ::ge::PreparedChain ch{};
        std::string         pe;
        if (!dev.prepare_chain(ops, ch, opts, &pe)) {
            if (prep_err != nullptr) *prep_err = std::move(pe);
            return nullptr;
        }
        auto [it, _] = chains.emplace(ck, ChainEntry{std::move(ch), ++use_tick});
        return &it->second.ch;
    }

    void record_cand_emit_launch(::ge::DirectScalCard& dev, const MmeIdxLayerPlan& lp, bool launched_async) noexcept {
        if (!lp.has_cand_emit) return;
        if (launched_async) {
            cand_emit_cg_target = dev.last_async_chain_target();
            cand_emit_done      = false;
        } else {
            cand_emit_cg_target = 0ULL;
            cand_emit_done      = true;
        }
        if (can_append_gpu_cand_probe(lp)) {
            cand_probe_emitted = true;
            cand_probe_cand_va = lp.cand_out_va;
            cand_probe_mc      = lp.cand_out_mc;
            cand_probe_rows    = lp.cand_out_rows;
            cand_probe_tag     = make_cand_probe_tag(lp.cand_out_va, lp.cand_out_mc, lp.cand_out_rows);
        } else {
            cand_probe_emitted = false;
        }
    }

    const ::ge::PreparedChain* get_or_prepare_post_ar_chain(::ge::DirectScalCard& dev,
                                                            const MmeIdxPlanIndex& pi,
                                                            const MmeIdxLayerPlan& lp,
                                                            uint32_t s_act,
                                                            std::string* prep_err = nullptr) {
        const uint64_t ck = post_ar_chain_key(pi, lp, s_act);
        if (const auto it = chains.find(ck); it != chains.end()) {
            it->second.last_use = ++use_tick;
            return &it->second.ch;
        }

        evict_lru_if_needed(dev, use_tick);

        std::vector<::ge::ChainOpSpec> ops;
        ops.reserve(post_ar_op_count(lp));
        append_post_ar_ops(lp, s_act, ::ge::ChainBarrierMode::kNone, ops);
        if (ops.empty()) return nullptr;

        const ::ge::ChainBuildOptions opts = mme_idx_chain_opts();
        ::ge::PreparedChain ch{};
        std::string         pe;
        if (!dev.prepare_chain(ops, ch, opts, &pe)) {
            if (prep_err != nullptr) *prep_err = std::move(pe);
            return nullptr;
        }
        auto [it, _] = chains.emplace(ck, ChainEntry{std::move(ch), ++use_tick});
        return &it->second.ch;
    }

    // Executes fused post-AR `[idx_cand_select + idx_cand_emit +] idx_select + idx_emit` in ONE
    // cached async `PreparedChain` with zero mid-indexer host waits.
    bool run_post_ar_emit(::ge::DirectScalCard& dev, const MmeIdxPlanIndex& pi, int32_t lid, uint32_t s_act,
                          std::string* err, bool async_launch = true) {
        if (!pi.can_fuse_post_ar(lid)) return false;
        const auto lit = pi.layers.find(lid);
        if (lit == pi.layers.end()) return false;
        const MmeIdxLayerPlan& lp        = lit->second;
        const uint32_t         eff_s_act = (s_act == 0u) ? lp.full_slots : std::min(s_act, lp.full_slots);
        if (eff_s_act < 128u || (eff_s_act % 128u) != 0u) return false;

        std::string prep_err;
        if (const ::ge::PreparedChain* ch = get_or_prepare_post_ar_chain(dev, pi, lp, eff_s_act, &prep_err)) {
            if (async_launch && dev.has_async_chain()) {
                if (!dev.launch_chain_async(*ch, err)) return false;
                pending_async_idx = true;
                record_cand_emit_launch(dev, lp, true);
                return true;
            }
            if (!dev.launch_chain_sync(*ch, nullptr, err)) return false;
            pending_async_idx = false;
            record_cand_emit_launch(dev, lp, false);
            return true;
        }

        // Transient async fallback if prepare_chain slab is exhausted: still zero host sync when async_launch.
        std::vector<::ge::ChainOpSpec> ops;
        ops.reserve(post_ar_op_count(lp));
        append_post_ar_ops(lp, eff_s_act, ::ge::ChainBarrierMode::kNone, ops);
        if (ops.empty()) return false;
        const ::ge::ChainBuildOptions opts = mme_idx_chain_opts();
        if (async_launch && dev.has_async_chain()) {
            if (!dev.launch_temp_chain_async(ops, opts, err)) return false;
            pending_async_idx = true;
            record_cand_emit_launch(dev, lp, true);
            return true;
        }
        if (!dev.launch_temp_chain_sync(ops, opts, err)) return false;
        pending_async_idx = false;
        record_cand_emit_launch(dev, lp, false);
        return true;
    }

    static bool check_cand_prefix_uniform(const int32_t* base, uint32_t r_real, uint32_t mc_stride,
                                          uint32_t mc_check, uint32_t& ref_row_out) noexcept {
        if (base == nullptr || r_real == 0u || mc_stride == 0u || mc_check == 0u || mc_check > mc_stride) {
            return false;
        }
        auto scan_row_len = [mc_check](const int32_t* row_p, uint32_t& len_out) noexcept -> bool {
            uint32_t len = 0u;
            while (len < mc_check && row_p[len] >= 0) ++len;
            for (uint32_t g = len; g < mc_check; ++g) {
                if (row_p[g] >= 0) return false;
            }
            len_out = len;
            return true;
        };

        // Start from row (r_real - 1) so monotonic prefill chunks deterministically select
        // ref_row = r_real - 1, avoiding bt_row drift across PreparedChain keys.
        uint32_t ref_row = r_real - 1u;
        uint32_t ref_len = 0u;
        bool     ok      = scan_row_len(base + size_t(ref_row) * mc_stride, ref_len);
        for (uint32_t r = r_real - 1u; ok && r > 0u;) {
            --r;
            const int32_t* const row_p = base + size_t(r) * mc_stride;
            const int32_t* const ref_p = base + size_t(ref_row) * mc_stride;
            if (ref_len == 0u || row_p[ref_len - 1u] >= 0) {
                if (ref_len > 0u &&
                    std::memcmp(row_p, ref_p, size_t(ref_len) * sizeof(int32_t)) != 0) {
                    ok = false;
                    break;
                }
                uint32_t new_len = ref_len;
                while (new_len < mc_check && row_p[new_len] >= 0) ++new_len;
                for (uint32_t g = new_len; g < mc_check; ++g) {
                    if (row_p[g] >= 0) {
                        ok = false;
                        break;
                    }
                }
                if (ok && new_len > ref_len) {
                    ref_row = r;
                    ref_len = new_len;
                }
            } else {
                uint32_t g = 0u;
                while (g < ref_len && row_p[g] >= 0) {
                    if (row_p[g] != ref_p[g]) {
                        ok = false;
                        break;
                    }
                    ++g;
                }
                for (; ok && g < mc_check; ++g) {
                    if (row_p[g] >= 0) {
                        ok = false;
                        break;
                    }
                }
            }
        }
        ref_row_out = ref_row;
        return ok;
    }

    bool verify_uniform_rows(::ge::DirectScalCard& dev, const MmeIdxLayerPlan& lp, uint32_t eff_s_act,
                             uint32_t r_real, bool bt_uniform_hint, uint32_t& bt_row_out) {
        bt_row_out = 0u;
        // 1. Verify block_tables uniformity across active rows [0, r_real).
        if (lp.bt_rows > 1u && !bt_uniform_hint) {
            if (!have_row_slots || h_row_slots.size() < r_real) return false;
            const int32_t s0 = h_row_slots[0];
            if (s0 < 0) return false;
            for (uint32_t r = 1u; r < r_real; ++r) {
                if (h_row_slots[r] != s0) return false;
            }
        }
        // 2. For candidate-pruned layers (L24/28/32/36), verify prefix-compatible cand[] across
        //    active rows [0, r_real): every row's valid candidate prefix must match cand[:, ref_row],
        //    followed strictly by negative (-1) sentinels. Because gather_k fetches keys using
        //    cand[:, ref_row] while reduce masks each row r against its own cand[:, r] and causal
        //    reach, this is bit-exact for both uniform and growing-prefix prefill chunks, and fails
        //    closed to TPC idx_score_bf16 when rows hold distinct pruned candidate blocks.
        if (lp.use_cand != 0u) {
            if (!mme_idx_cand_on()) return false;
            if (lp.cand_rows > 1u) {
                if (lp.mc == 0u || lp.cand_va == 0ULL || r_real > lp.cand_rows ||
                    dev.scratch_host_ptr() == nullptr) {
                    return false;
                }
                const uint32_t mc_check = std::min<uint32_t>(lp.mc, eff_s_act >> 3u);
                if (mc_check == 0u) return false;

                // Per-step cache: L24/28/32/36 share the exact same read-only cand_va written by L20.
                uint64_t pkey = 14695981039346656037ULL;
                pkey = mix(pkey, lp.cand_va);
                pkey = mix(pkey, lp.mc);
                pkey = mix(pkey, r_real);
                pkey = mix(pkey, mc_check);
                if (const auto pit = step_cand_probe.find(pkey); pit != step_cand_probe.end()) {
                    if (!pit->second.ok) return false;
                    bt_row_out = pit->second.ref_row;
                    return true;
                }

                // Wait ONLY for the exact CG target that emitted `cand_va` (4 layers earlier on L20,
                // already completed -> 0 us wait!) instead of stalling on L24's latest in-flight compute!
                if (cand_emit_cg_target != 0ULL) {
                    std::string we;
                    if (!dev.wait_compute_cg(cand_emit_cg_target, 5000.0, &we)) return false;
                    cand_emit_cg_target = 0ULL;
                    cand_emit_done      = true;
                } else if (!cand_emit_done) {
                    drain_async(dev);
                }

                // Fast path: 6 KiB D2H readback of the 24-TPC on-device cand prefix-uniformity
                // verification appended to L20's post-AR emit chain (replaces 16 MiB D2H + CPU scan).
                std::string de;
                if (cand_probe_emitted && cand_probe_hbm.valid() &&
                    cand_probe_cand_va == lp.cand_va && cand_probe_mc == lp.mc &&
                    cand_probe_rows == lp.cand_rows && dev.scratch_dev_va() != 0ULL &&
                    static_cast<size_t>(dev.scratch_bytes()) >= kMmeIdxCandProbeBytes) {
                    if (dev.memcpy_d2h(dev.scratch_dev_va(), cand_probe_hbm.dev_va, kMmeIdxCandProbeBytes, nullptr, &de)) {
                        __atomic_thread_fence(__ATOMIC_ACQUIRE);
                        const auto* res = static_cast<const int32_t*>(dev.scratch_host_ptr());
                        bool all_gpu_ok = true;
                        for (uint32_t tid = 0u; tid < kMmeIdxCandProbeTpcs; ++tid) {
                            const int32_t* row = res + size_t(tid) * kMmeIdxCandProbeRowInts;
                            if (row[0] != static_cast<int32_t>(cand_probe_tag) || row[1] != 1 ||
                                row[2] != static_cast<int32_t>(r_real - 1u) ||
                                row[3] != static_cast<int32_t>(lp.mc)) {
                                all_gpu_ok = false;
                                break;
                            }
                        }
                        if (all_gpu_ok) {
                            const uint32_t ref_row = r_real - 1u;
                            step_cand_probe.emplace(pkey, CandProbeResult{true, ref_row});
                            bt_row_out = ref_row;
                            return true;
                        }
                    }
                }

                // Host fallback (used when L20 post-AR GPU probe was not emitted or saw a non-monotonic
                // prefix): stream rows directly into pinned scratch_host_ptr() with early mismatch exit
                // and zero 16 MiB heap allocation / host memcpy.
                const size_t row_bytes   = size_t(lp.mc) * sizeof(int32_t);
                const size_t check_bytes = size_t(mc_check) * sizeof(int32_t);
                const size_t total_ints  = size_t(lp.mc) * size_t(r_real);
                const size_t total_bytes = total_ints * sizeof(int32_t);
                uint32_t     ref_row     = 0u;
                bool         ok          = false;

                if (r_real == 1u && check_bytes <= static_cast<size_t>(dev.scratch_bytes()) &&
                    dev.scratch_dev_va() != 0ULL) {
                    if (!dev.memcpy_d2h(dev.scratch_dev_va(), lp.cand_va, check_bytes, nullptr, &de)) {
                        return false;
                    }
                    __atomic_thread_fence(__ATOMIC_ACQUIRE);
                    const auto* p0 = static_cast<const int32_t*>(dev.scratch_host_ptr());
                    ok = check_cand_prefix_uniform(p0, 1u, mc_check, mc_check, ref_row);
                } else if (total_bytes <= static_cast<size_t>(dev.scratch_bytes()) &&
                           dev.scratch_dev_va() != 0ULL) {
                    if (!dev.memcpy_d2h(dev.scratch_dev_va(), lp.cand_va, total_bytes, nullptr, &de)) {
                        return false;
                    }
                    __atomic_thread_fence(__ATOMIC_ACQUIRE);
                    const auto* probe_ptr = static_cast<const int32_t*>(dev.scratch_host_ptr());
                    ok = check_cand_prefix_uniform(probe_ptr, r_real, lp.mc, mc_check, ref_row);
                } else if (row_bytes <= static_cast<size_t>(dev.scratch_bytes()) &&
                           dev.scratch_dev_va() != 0ULL) {
                    auto scan_row_len = [mc_check](const int32_t* row_p, uint32_t& len_out) noexcept -> bool {
                        uint32_t len = 0u;
                        while (len < mc_check && row_p[len] >= 0) ++len;
                        for (uint32_t g = len; g < mc_check; ++g) {
                            if (row_p[g] >= 0) return false;
                        }
                        len_out = len;
                        return true;
                    };
                    ref_row = r_real - 1u;
                    const uint64_t ref_va = lp.cand_va + uint64_t(ref_row) * row_bytes;
                    if (!dev.memcpy_d2h(dev.scratch_dev_va(), ref_va, check_bytes, nullptr, &de)) {
                        return false;
                    }
                    __atomic_thread_fence(__ATOMIC_ACQUIRE);
                    h_cand_probe.resize(mc_check);
                    std::memcpy(h_cand_probe.data(), dev.scratch_host_ptr(), check_bytes);
                    uint32_t ref_len = 0u;
                    ok = scan_row_len(h_cand_probe.data(), ref_len);

                    const uint32_t chunk_rows = std::max<uint32_t>(
                        1u, static_cast<uint32_t>(static_cast<size_t>(dev.scratch_bytes()) / row_bytes));
                    uint32_t hi_r = r_real - 1u;
                    while (ok && hi_r > 0u) {
                        const uint32_t lo_r  = (hi_r > chunk_rows) ? (hi_r - chunk_rows) : 0u;
                        const uint32_t n_r   = hi_r - lo_r;
                        const size_t   bytes = size_t(n_r) * row_bytes;
                        const uint64_t src   = lp.cand_va + uint64_t(lo_r) * row_bytes;
                        if (!dev.memcpy_d2h(dev.scratch_dev_va(), src, bytes, nullptr, &de)) {
                            return false;
                        }
                        __atomic_thread_fence(__ATOMIC_ACQUIRE);
                        const auto* base = static_cast<const int32_t*>(dev.scratch_host_ptr());
                        for (uint32_t off_r = n_r; ok && off_r > 0u;) {
                            --off_r;
                            const uint32_t r = lo_r + off_r;
                            const int32_t* const row_p = base + size_t(off_r) * lp.mc;
                            const int32_t* const ref_p = h_cand_probe.data();
                            if (ref_len == 0u || row_p[ref_len - 1u] >= 0) {
                                if (ref_len > 0u &&
                                    std::memcmp(row_p, ref_p, size_t(ref_len) * sizeof(int32_t)) != 0) {
                                    ok = false;
                                    break;
                                }
                                uint32_t new_len = ref_len;
                                while (new_len < mc_check && row_p[new_len] >= 0) ++new_len;
                                for (uint32_t g = new_len; g < mc_check; ++g) {
                                    if (row_p[g] >= 0) {
                                        ok = false;
                                        break;
                                    }
                                }
                                if (ok && new_len > ref_len) {
                                    std::memcpy(h_cand_probe.data(), row_p, size_t(new_len) * sizeof(int32_t));
                                    ref_row = r;
                                    ref_len = new_len;
                                }
                            } else {
                                uint32_t g = 0u;
                                while (g < ref_len && row_p[g] >= 0) {
                                    if (row_p[g] != ref_p[g]) {
                                        ok = false;
                                        break;
                                    }
                                    ++g;
                                }
                                for (; ok && g < mc_check; ++g) {
                                    if (row_p[g] >= 0) {
                                        ok = false;
                                        break;
                                    }
                                }
                            }
                        }
                        hi_r = lo_r;
                    }
                } else {
                    h_cand_probe.resize(total_ints);
                    if (!CompactMoeCache::copy_d2h(dev, lp.cand_va, h_cand_probe.data(), total_bytes, &de)) {
                        return false;
                    }
                    ok = check_cand_prefix_uniform(h_cand_probe.data(), r_real, lp.mc, mc_check, ref_row);
                }

                step_cand_probe.emplace(pkey, CandProbeResult{ok, ref_row});
                if (!ok) return false;
                bt_row_out = ref_row;
            }
        }
        return true;
    }

    // Executes one indexer source layer via FP8_143 MME + SRAM ping-pong.
    // Returns true on success; returns false cleanly (fail-closed) when a layer is ineligible
    // (e.g. mixed-sequence heterogeneous block_tables, non-uniform cand[], or requested fused
    // `wproj`/`emit` unavailable) so the caller can fall back without aborting the step.
    bool run_layer(::ge::DirectScalCard& dev, const MmeIdxPlanIndex& pi, int32_t lid, uint32_t s_act,
                   uint32_t active_rows, std::string* err, bool async_launch = true,
                   bool bt_uniform_hint = false, bool fuse_wproj = false,
                   bool fuse_emit = false) {
        if (!pi.covers_layer(lid)) return false;
        if (fuse_wproj && !pi.can_fuse_wproj(lid)) return false;
        if (fuse_emit && !pi.can_fuse_post_ar(lid)) return false;
        const auto lit = pi.layers.find(lid);
        if (lit == pi.layers.end()) return false;
        const MmeIdxLayerPlan& lp = lit->second;

        const uint32_t eff_s_act = (s_act == 0u) ? lp.full_slots : std::min(s_act, lp.full_slots);
        const uint32_t r_real    = (active_rows == 0u) ? lp.rows : std::min(active_rows, lp.rows);
        if (eff_s_act < 128u || (eff_s_act % 128u) != 0u || r_real == 0u) return false;

        uint32_t bt_row = 0u;
        if (!verify_uniform_rows(dev, lp, eff_s_act, r_real, bt_uniform_hint, bt_row)) return false;

        const uint32_t n_rc  = (r_real + pi.r_tile - 1u) / pi.r_tile;
        const uint32_t r_pad = n_rc * pi.r_tile;
        if (uint64_t(kMmeIdxDim) * lp.heads_local * r_pad > sram_q_f8_cap ||
            uint64_t(lp.heads_local) * r_pad * sizeof(float) > sram_w_eff_cap) {
            return false;
        }

        std::vector<std::pair<uint32_t, uint32_t>> stiles;
        decompose_s_tiles(eff_s_act, pi.s_tile_cap, stiles);
        if (stiles.empty()) return false;

        // Decompose S-tiles into cached PreparedChain chunks of <= kMmeIdxMaxChunkOps ops so
        // arbitrary context lengths (e.g. 8K..128K+) run purely from cached PreparedChains
        // via batched async CCB submission with zero CPU ECB recompilation or per-tile sync.
        const size_t ops_per_tile = 1u + 2u * size_t(n_rc);
        const size_t emit_ops     = fuse_emit ? post_ar_op_count(lp) : 0u;
        std::vector<const ::ge::PreparedChain*> batch_ch;
        const uint64_t pinned_tick = use_tick;
        bool           all_cached  = true;
        std::string    prep_fail_err;

        for (size_t t_begin = 0u; t_begin < stiles.size();) {
            const bool   include_wproj = fuse_wproj && (t_begin == 0u);
            const bool   include_q     = (t_begin == 0u);
            const size_t fixed_ops     = (include_wproj ? 1u : 0u) + (include_q ? 1u : 0u) + emit_ops;
            const size_t avail_ops     = (kMmeIdxMaxChunkOps > fixed_ops) ? (kMmeIdxMaxChunkOps - fixed_ops) : 1u;
            const size_t max_tiles     = std::max<size_t>(1u, avail_ops / ops_per_tile);
            const size_t t_end         = std::min(stiles.size(), t_begin + max_tiles);
            const bool   include_emit  = fuse_emit && (t_end == stiles.size());

            const ::ge::PreparedChain* ch = get_or_prepare_chunk_chain(
                dev, pi, lp, eff_s_act, r_real, n_rc, bt_row, stiles, t_begin, t_end, include_q, pinned_tick,
                &prep_fail_err, include_wproj, include_emit);
            if (ch == nullptr) {
                all_cached = false;
                break;
            }
            batch_ch.push_back(ch);
            t_begin = t_end;
        }

        if (all_cached && !batch_ch.empty()) {
            if (batch_ch.size() == 1u) {
                if (async_launch && dev.has_async_chain()) {
                    if (!dev.launch_chain_async(*batch_ch[0], err)) return false;
                    pending_async_idx = true;
                    if (fuse_emit) record_cand_emit_launch(dev, lp, true);
                    return true;
                }
                if (!dev.launch_chain_sync(*batch_ch[0], nullptr, err)) return false;
                pending_async_idx = false;
                if (fuse_emit) record_cand_emit_launch(dev, lp, false);
                return true;
            }
            if (dev.has_async_chain()) {
                if (!dev.launch_chains_batch_async(batch_ch.data(), batch_ch.size(), err)) return false;
                if (async_launch) {
                    pending_async_idx = true;
                    if (fuse_emit) record_cand_emit_launch(dev, lp, true);
                    return true;
                }
                if (!dev.wait_chain(err, 5000.0)) return false;
                pending_async_idx = false;
                if (fuse_emit) record_cand_emit_launch(dev, lp, false);
                return true;
            }
            for (const ::ge::PreparedChain* ch : batch_ch) {
                if (!dev.launch_chain_sync(*ch, nullptr, err)) return false;
            }
            pending_async_idx = false;
            if (fuse_emit) record_cand_emit_launch(dev, lp, false);
            return true;
        }

        // Streaming transient fallback if prepare_chain failed (e.g. SCAL pool exhaustion):
        // reuses the full chunked explicit-SOB `build_chunk_ops` with compacted host_shared ring emission.
        const bool stream_async = dev.has_async_chain();
        if (pi.rank == 0u && !logged_temp_fallback) {
            logged_temp_fallback = true;
            std::fprintf(stderr,
                         "[WARN] dsv41 mme_idx: layer L%d (rows=%u, r_real=%u, s_act=%u, stiles=%zu) "
                         "fell back to transient %s (%s)\n",
                         lid, pi.rows, r_real, eff_s_act, stiles.size(),
                         stream_async ? "launch_temp_chain_async" : "launch_temp_chain_sync",
                         prep_fail_err.empty() ? "prepare_chain failed" : prep_fail_err.c_str());
        }
        if (!stream_async) {
            drain_async(dev);
        }
        const ::ge::ChainBuildOptions full_opts = mme_idx_chain_opts();
        auto submit_temp = [&](const std::vector<::ge::ChainOpSpec>& tmp_ops) -> bool {
            if (stream_async) {
                if (!dev.launch_temp_chain_async(tmp_ops, full_opts, err)) return false;
                pending_async_idx = true;
                return true;
            }
            if (!dev.launch_temp_chain_sync(tmp_ops, full_opts, err)) return false;
            pending_async_idx = false;
            return true;
        };

        std::vector<::ge::ChainOpSpec> ops;
        for (size_t t_begin = 0u; t_begin < stiles.size();) {
            const bool   include_wproj = fuse_wproj && (t_begin == 0u);
            const bool   include_q     = (t_begin == 0u);
            const size_t fixed_ops     = (include_wproj ? 1u : 0u) + (include_q ? 1u : 0u) + emit_ops;
            const size_t avail_ops     = (kMmeIdxMaxChunkOps > fixed_ops) ? (kMmeIdxMaxChunkOps - fixed_ops) : 1u;
            const size_t max_tiles     = std::max<size_t>(1u, avail_ops / ops_per_tile);
            const size_t t_end         = std::min(stiles.size(), t_begin + max_tiles);
            const bool   include_emit  = fuse_emit && (t_end == stiles.size());

            build_chunk_ops(pi, lp, eff_s_act, r_real, n_rc, bt_row, stiles, t_begin, t_end, include_q, ops,
                            include_wproj, include_emit);
            if (!submit_temp(ops)) return false;
            t_begin = t_end;
        }
        if (stream_async && !async_launch) {
            if (!dev.wait_chain(err, 5000.0)) return false;
            pending_async_idx = false;
            if (fuse_emit) record_cand_emit_launch(dev, lp, false);
        } else if (stream_async && fuse_emit) {
            record_cand_emit_launch(dev, lp, true);
        } else if (!stream_async && fuse_emit) {
            record_cand_emit_launch(dev, lp, false);
        }
        return true;
    }
};

} // namespace banz::dsv41
