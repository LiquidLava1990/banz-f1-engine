// SPDX-License-Identifier: Apache-2.0
#pragma once
// Fused DeepSeek V4.1 Shared-Expert Mid-Stage Hook (`tools/banz_dsv41_shared_mid_fused.hpp`).
//
// Controls:
//   - BANZ_DSV41_SHARED_MID_FUSED=1 (default ON; set "0" to opt out):
//       Fuses the three intermediate shared-expert TPC kernels between `dsv4_shared_up` FP8 MME
//       and `dsv4_shared_down` FP8 MME into ONE single-pass 24-TPC launch of
//       `banz_dsv4_shared_mid_f8.o`:
//         1. `dsv4_shared_up` post-MME FP8 rescale (`bf16_to_f8_row` Mode 1),
//         2. `moe_shared_act` (`banz_dsv4_swiglu_q32_bf16`, SwiGLU + clip + Q32 UE8M0 fake-quant),
//         3. `dsv4_shared_down` input FP8 quant (`bf16_to_f8_row` Mode 0)
//       eliminating -80 TPC launches & -80 barriers/step across 40 backbone layers (-6 on MTP)
//       and eliminating all intermediate `sh_gu` rescaled + `sh_act` HBM round-trips.
//
// Composability:
//   - Requires active `BANZ_DSV41_DENSE_FP8=1` (`DenseFp8Cache::ready`); fail-closed no-op when
//     dense FP8 is disabled (BF16 baseline stays 100% bit-exact).
//   - Composes cleanly with:
//       * `BANZ_DSV41_VMOE=1` & `BANZ_DSV41_VMOE_SHARED_OVERLAP=0`: fuses all 3 ops inline into
//         one 5-op segment `[up_quant, up_mme, shared_mid_f8, dn_mme, dn_rescale]`.
//       * `BANZ_DSV41_VMOE=1` & `BANZ_DSV41_VMOE_SHARED_OVERLAP=1`: preempts VMOE's deferred
//         `sh_up_rescale` on `dsv4_shared_up` with `shared_mid_f8` (`kWaitAll`), absorbs
//         `moe_shared_act` (0 ops), and emits `[dn_mme, dn_rescale]` on `dsv4_shared_down`.
//       * `BANZ_DSV41_VMOE=1` & `BANZ_DSV41_VMOE_SHARED_OVERLAP=2`: fail-closed per-layer skip
//         (VMOE Mode 2 already executes all shared ops inside its own base_ops).
//       * `BANZ_DSV41_COMPACT_MOE_MME=1`, `BANZ_DSV41_ROCE_KSOB_SPLIT_FFN=1`, and
//         `BANZ_STEP_FAMILY_TIMING=1` (lean synchronous `replace_fn` fallback).
//   - Call `load_elfs()` / `init()` BEFORE `vmoe.plan_for()` so `DirectScalCard::kernel_epoch()`
//     never advances after `PreparedChain`s are built.

#include "banz_dsv41_dense_fp8.hpp"
#include "banz_dsv41_vmoe.hpp"

#include "banz/dsv41_driver.hpp"
#include "banz/step_executor.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace banz::dsv41 {

inline constexpr const char* kSharedMidFusedKernelFile = "banz_dsv4_shared_mid_f8.o";
inline constexpr const char* kSharedMidFusedKernelName = "banz_dsv4_shared_mid_f8";
inline constexpr const char* kCombineTp4KernelFile     = "banz_dsv4_moe_combine_tp4_f32.o";
inline constexpr const char* kCombineTp4KernelName     = "banz_dsv4_moe_combine_tp4_f32";
inline constexpr const char* kSharedUpOpName           = "dsv4_shared_up";
inline constexpr const char* kSharedActOpName          = "moe_shared_act";
inline constexpr const char* kSharedDownOpName         = "dsv4_shared_down";
inline constexpr const char* kMoeCombineOpName         = "moe_combine";
inline constexpr const char* kMoeCombineSharedOpName   = "moe_combine_shared";
inline constexpr uint32_t    kSharedMidPreallocRows    = 2048u;

inline bool shared_mid_fused_on() noexcept {
    const char* v = std::getenv("BANZ_DSV41_SHARED_MID_FUSED");
    return v == nullptr || std::strcmp(v, "0") != 0;
}

// Opt-in Plan A: Schedule `shared_up -> shared_mid -> shared_down` asynchronously right after
// `moe_route` (`async_after`), hiding CompactMoE's host CG wait + PDMA D2H + CPU route/ECB build
// behind shared-expert device compute (`BANZ_DSV41_STEP_SHARED_OVERLAP=1`, default 0).
inline bool step_shared_overlap_on() noexcept {
    const char* v = std::getenv("BANZ_DSV41_STEP_SHARED_OVERLAP");
    return v != nullptr && std::strcmp(v, "1") == 0;
}

enum class SharedMidActionKind : uint8_t {
    kNone = 0u,
    kUpNoRescale,               // Mode 0 `dsv4_shared_up`: [up_quant, up_mme] (omits post-MME rescale)
    kMidFused,                  // Mode 0 `moe_shared_act`: [banz_dsv4_shared_mid_f8] (waits on prev_group)
    kMidFusedWaitAll,           // VMOE shared_overlap=1 `dsv4_shared_up`: [banz_dsv4_shared_mid_f8] (waits kWaitAll)
    kAbsorb,                    // Absorbed op (0 ops emitted)
    kDownNoQuant,               // Mode 0 & Mode 1 `dsv4_shared_down`: [dn_mme, dn_rescale] (omits input quant)
    kPrependSharedAndFoldComb,  // Plan B (overlap=0): on `moe_combine`, emit [shared_full_ops, moe_combine(mode=32)]
    kFoldCombineOnly,           // Plan A+B (overlap=1): on `moe_combine`, emit [moe_combine(mode=32)]
    kCombineSharedTp4Post,      // Plan B (non-DirectRX): on `moe_combine_shared`, emit [moe_combine_tp4(mode=2)]
};

struct SharedLayerBundle {
    bool                           valid       = false;
    bool                           use_tp4     = false;
    bool                           overlapped  = false;
    int32_t                        layer_idx   = -1;
    uint32_t                       inter       = 0u;
    uint32_t                       hidden      = 0u;
    uint32_t                       rows        = 0u;
    uint64_t                       sh_out_va   = 0ULL;
    uint64_t                       sh_rs_va    = 0ULL;
    uint64_t                       sh_cs_va    = 0ULL;
    std::vector<::ge::ChainOpSpec> full_ops; // [optional up_quant, up_mme, shared_mid_f8, dn_mme]
    mutable ::ge::PreparedChain    full_chain{};
};

struct SharedMidAction {
    SharedMidActionKind            kind         = SharedMidActionKind::kNone;
    int32_t                        layer_idx    = -1;
    uint64_t                       op_name_hash = 0ULL;
    uint64_t                       sig          = 0ULL;
    uint8_t                        last_group   = ::ge::kScalGroupTpc;
    std::vector<::ge::ChainOpSpec> ops;       // For kUpNoRescale / kDownNoQuant / kPrependSharedAndFoldComb
    ::ge::TpcLaunchParams          mid_tpc{}; // For kMidFused / kMidFusedWaitAll / kFoldCombineOnly / kCombineSharedTp4Post
    mutable ::ge::PreparedChain    replace_chain{};
};

struct SharedMidFusedPlanIndex {
    bool                         attempted               = false;
    bool                         usable                  = false;
    bool                         tp4_active              = false;
    bool                         overlap_active          = false;
    uint64_t                     epoch                   = 0ULL;
    uint64_t                     df8_epoch               = 0ULL;
    uint32_t                     rows                    = 0u;
    uint32_t                     mode0_layers            = 0u;
    uint32_t                     overlap1_layers         = 0u;
    uint32_t                     skip_up_quant_layers    = 0u;
    uint32_t                     tp4_layers              = 0u;
    uint32_t                     overlap_layers          = 0u;
    uint64_t                     disjoint_sh_out_va      = 0ULL;
    bool                         shdown_rescale_deferred = false;
    ::ge::DirectScalCard*        dev                     = nullptr;
    ::ge::ChainBuildOptions      chain_opts{};
    std::vector<SharedMidAction> actions;
    std::unordered_map<int32_t, SharedLayerBundle> layer_bundles;
    std::vector<uint8_t>                           overlap_layer_mask;

    const SharedLayerBundle* find_bundle(int32_t lid) const noexcept {
        const auto it = layer_bundles.find(lid);
        return (it != layer_bundles.end() && it->second.valid) ? &it->second : nullptr;
    }
};

namespace shared_mid_detail {

inline uint64_t mix_u64(uint64_t h, uint64_t v) noexcept {
    h ^= v;
    h *= 1099511628211ULL;
    return h;
}

inline uint64_t hash_str(std::string_view s) noexcept {
    uint64_t h = 14695981039346656037ULL;
    for (unsigned char c : s) {
        h ^= static_cast<uint64_t>(c);
        h *= 1099511628211ULL;
    }
    return h;
}

inline uint32_t ceil_div_u32(uint32_t a, uint32_t b) noexcept {
    return (b == 0u) ? 0u : (a + b - 1u) / b;
}

inline uint64_t block_va(const ::ge::BlockTpcTensor& t) noexcept {
    return (static_cast<uint64_t>(t.base_addr_high) << 32u) | static_cast<uint64_t>(t.base_addr_low);
}

inline ::ge::TpcTensorDataType block_dtype(const ::ge::BlockTpcTensor& t) noexcept {
    return static_cast<::ge::TpcTensorDataType>(t.tensor_config & 0xFu);
}

inline bool is_dense_2d(const ::ge::BlockTpcTensor& t, uint32_t d0, uint32_t d1) noexcept {
    if (t.dim_0_size != d0 || t.dim_1_size != d1) return false;
    if (t.dim_2_size > 1u || t.dim_3_size > 1u || t.dim_4_size > 1u) return false;
    if (t.dim_0_stride != 1u) return false;
    if (d1 > 1u && t.dim_1_stride != d0) return false;
    return true;
}

inline bool family_timing_on() noexcept {
    static const bool on = []() noexcept {
        const char* v = std::getenv("BANZ_STEP_FAMILY_TIMING");
        return v != nullptr && std::strcmp(v, "1") == 0;
    }();
    return on;
}

inline ::ge::ChainBarrierMode wait_for_prev_group(uint8_t prev_group) noexcept {
    if (prev_group == ::ge::kScalGroupMme) return ::ge::ChainBarrierMode::kWaitMme;
    if (prev_group == ::ge::kScalGroupTpc) return ::ge::ChainBarrierMode::kWaitTpc;
    if (prev_group != 0xFFu) return ::ge::ChainBarrierMode::kWaitAll;
    return ::ge::ChainBarrierMode::kNone;
}

inline uint64_t hash_tpc_launch(uint64_t tag, const ::ge::TpcLaunchParams& p) noexcept {
    uint64_t h = mix_u64(14695981039346656037ULL, tag);
    h = mix_u64(h, p.kernel_text_hbm_va);
    h = mix_u64(h, p.code_hash);
    h = mix_u64(h, p.small_vlm ? 1ULL : 0ULL);
    for (uint32_t d = 0u; d < 5u; ++d) {
        h = mix_u64(h, (static_cast<uint64_t>(p.grid_size[d]) << 32u) | static_cast<uint64_t>(p.box_size[d]));
    }
    h = mix_u64(h, static_cast<uint64_t>(p.tensors.size()));
    for (const ::ge::BlockTpcTensor& t : p.tensors) {
        h = mix_u64(h, block_va(t));
        h = mix_u64(h, static_cast<uint64_t>(t.tensor_config));
        h = mix_u64(h, (static_cast<uint64_t>(t.dim_0_size) << 32u) | static_cast<uint64_t>(t.dim_0_stride));
        h = mix_u64(h, (static_cast<uint64_t>(t.dim_1_size) << 32u) | static_cast<uint64_t>(t.dim_1_stride));
    }
    h = mix_u64(h, static_cast<uint64_t>(p.srfs.size()));
    for (uint32_t s : p.srfs) {
        h = mix_u64(h, static_cast<uint64_t>(s));
    }
    return h;
}

inline uint64_t hash_chain_ops(uint64_t h, const std::vector<::ge::ChainOpSpec>& ops) noexcept {
    h = mix_u64(h, static_cast<uint64_t>(ops.size()));
    for (const ::ge::ChainOpSpec& op : ops) {
        h = mix_u64(h, static_cast<uint64_t>(op.engine_group) |
                           (static_cast<uint64_t>(static_cast<uint8_t>(op.wait_before)) << 8u) |
                           (static_cast<uint64_t>(op.flags) << 16u));
        if (op.engine_group == ::ge::kScalGroupTpc) {
            h = hash_tpc_launch(h, op.tpc);
        } else if (op.engine_group == ::ge::kScalGroupMme) {
            h = mix_u64(h, static_cast<uint64_t>(reinterpret_cast<uintptr_t>(op.mme_tmpl)));
            h = mix_u64(h, op.mme_addr_a);
            h = mix_u64(h, op.mme_addr_b);
            h = mix_u64(h, op.mme_addr_c);
        }
    }
    return h;
}

inline void stamp_mme_b2b(::ge::ChainOpSpec& op,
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

inline void append_fp8_mme_ops(const DenseFp8Cache::WeightEntry& entry,
                               const DenseFp8Cache::DualMmeTemplates& tmpls,
                               bool use_dual_mme,
                               uint32_t rows,
                               uint64_t a_f8_va,
                               uint64_t c_bf16_va,
                               ::ge::ChainBarrierMode mme_wait,
                               std::vector<::ge::ChainOpSpec>& out) {
    const uint64_t a_bytes = uint64_t(rows) * uint64_t(entry.k);
    const uint64_t b_bytes = uint64_t(entry.n) * uint64_t(entry.k);
    const uint64_t c_bytes = uint64_t(rows) * uint64_t(entry.n) * sizeof(uint16_t);
    if (use_dual_mme && tmpls.has_dual_split) {
        const uint32_t half_n     = entry.n / 2u;
        const uint64_t b_half_off = uint64_t(half_n) * uint64_t(entry.k);
        const uint64_t c_half_off = uint64_t(half_n) * sizeof(uint16_t);

        ::ge::ChainOpSpec m0{};
        m0.engine_group = ::ge::kScalGroupMme;
        m0.wait_before  = mme_wait;
        m0.signal_after = true;
        m0.mme_tmpl     = &tmpls.dual_e0;
        m0.mme_addr_a   = a_f8_va;
        m0.mme_addr_b   = entry.weight_f8_va;
        m0.mme_addr_c   = c_bf16_va;
        stamp_mme_b2b(m0, a_f8_va, a_bytes,
                      entry.weight_f8_va, b_half_off,
                      c_bf16_va, (rows == 1u) ? c_half_off : c_bytes);
        out.push_back(std::move(m0));

        ::ge::ChainOpSpec m1{};
        m1.engine_group = ::ge::kScalGroupMme;
        m1.wait_before  = mme_wait;
        m1.signal_after = true;
        m1.flags        = static_cast<uint8_t>(m1.flags | ::ge::kChainOpSameGroupAsPrev);
        m1.mme_tmpl     = &tmpls.dual_e1;
        m1.mme_addr_a   = a_f8_va;
        m1.mme_addr_b   = entry.weight_f8_va + b_half_off;
        m1.mme_addr_c   = c_bf16_va + c_half_off;
        stamp_mme_b2b(m1, a_f8_va, a_bytes,
                      entry.weight_f8_va + b_half_off, b_bytes - b_half_off,
                      c_bf16_va + c_half_off, c_bytes - c_half_off);
        out.push_back(std::move(m1));
    } else {
        ::ge::ChainOpSpec mop{};
        mop.engine_group = ::ge::kScalGroupMme;
        mop.wait_before  = mme_wait;
        mop.signal_after = true;
        mop.mme_tmpl     = &tmpls.coop;
        mop.mme_addr_a   = a_f8_va;
        mop.mme_addr_b   = entry.weight_f8_va;
        mop.mme_addr_c   = c_bf16_va;
        stamp_mme_b2b(mop, a_f8_va, a_bytes,
                      entry.weight_f8_va, b_bytes,
                      c_bf16_va, c_bytes);
        out.push_back(std::move(mop));
    }
}

inline ::ge::TpcLaunchParams make_shared_mid_f8_params(uint64_t kernel_va,
                                                       uint64_t code_hash,
                                                       bool small_vlm,
                                                       uint64_t gate_up_bf16_va,
                                                       uint64_t in_row_scale_va,
                                                       uint64_t col_scale_va,
                                                       uint64_t out_f8_va,
                                                       uint64_t out_row_scale_va,
                                                       uint32_t inter,
                                                       uint32_t rows,
                                                       uint32_t limit_f32_bits,
                                                       uint32_t flags = 0u) {
    const uint32_t box0 = std::max(1u, ceil_div_u32(rows, ::banz::kG2DefaultTpcCores));
    ::ge::TpcLaunchParams p{};
    p.kernel_text_hbm_va = kernel_va;
    p.code_hash          = code_hash;
    p.small_vlm          = small_vlm;
    p.grid_size[0]       = rows;
    p.grid_size[1]       = 1u;
    p.grid_size[2]       = 1u;
    p.box_size[0]        = box0;
    p.box_size[1]        = 1u;
    p.box_size[2]        = 1u;
    p.tensors.reserve(5u);
    p.tensors.push_back(::ge::make_tpc_tensor_2d(gate_up_bf16_va, ::ge::kTpcDtBf16, 2u * inter, rows));
    p.tensors.push_back(::ge::make_tpc_tensor_2d(in_row_scale_va, ::ge::kTpcDtFp32, rows, 1u));
    p.tensors.push_back(::ge::make_tpc_tensor_2d(col_scale_va, ::ge::kTpcDtFp32, 2u * inter, 1u));
    p.tensors.push_back(::ge::make_tpc_tensor_2d(out_f8_va, ::ge::kTpcDtFp8_143, inter, rows));
    p.tensors.push_back(::ge::make_tpc_tensor_2d(out_row_scale_va, ::ge::kTpcDtFp32, rows, 1u));
    p.srfs = {limit_f32_bits, rows, inter, flags};
    return p;
}

inline const SharedMidAction* find_action(const SharedMidFusedPlanIndex& pi,
                                          const ::banz::OpDispatchRecord& rec) noexcept {
    if (rec.dispatch_idx >= pi.actions.size()) return nullptr;
    const SharedMidAction& act = pi.actions[rec.dispatch_idx];
    if (act.kind == SharedMidActionKind::kNone) return nullptr;
    if (act.layer_idx != rec.layer_idx) return nullptr;
    if (act.op_name_hash != hash_str(rec.op_name)) return nullptr;
    return &act;
}

inline ::ge::ChainBuildOptions default_chain_opts() noexcept {
    ::ge::ChainBuildOptions copts{};
    copts.in_chain_sob_reset           = true;
    copts.enable_qman_delta_compaction = false;
    copts.enable_qman_compaction       = true;
    const char* b2b = std::getenv("BANZ_CHAIN_MME_B2B");
    if (b2b != nullptr && b2b[0] == '1') {
        copts.enable_mme_b2b_no_eb = true;
    }
    return copts;
}

} // namespace shared_mid_detail

struct SharedMidFusedCache {
    RoceFp32Kernel kern{};
    bool           kern_borrowed  = false;
    uint64_t       kern_va        = 0ULL;
    uint64_t       kern_hash      = 0ULL;
    bool           kern_small_vlm = false;
    bool           kern_tried     = false;
    bool           kern_ready     = false;

    RoceFp32Kernel combine_tp4_kern{};
    bool           combine_tp4_borrowed  = false;
    uint64_t       combine_tp4_va        = 0ULL;
    uint64_t       combine_tp4_hash      = 0ULL;
    bool           combine_tp4_small_vlm = false;
    bool           combine_tp4_tried     = false;
    bool           combine_tp4_ready     = false;

    // Dedicated 256B-aligned output row_scale[T] HBM buffer strictly disjoint from
    // `DenseFp8Cache::scratch_row_scale_va` (input row_scale_up[T]) so TPCs reading
    // row_scale_up and writing row_scale_dn never false-share a cache line.
    ::ge::HbmAlloc out_row_scale_alloc{};
    uint64_t       out_row_scale_va    = 0ULL;
    uint64_t       out_row_scale_bytes = 0ULL;

    // Disjoint HBM buffers for Plan A (`STEP_SHARED_OVERLAP=1`) / Plan B (`STEP_SHARED_TP4=1`)
    // so `sh_gu` and `sh_out` never alias `topk_ids`/`topk_w`/`moe_gu`/`moe_rout` in the arena.
    ::ge::HbmAlloc shared_gu_alloc{};
    uint64_t       shared_gu_va    = 0ULL;
    uint64_t       shared_gu_bytes = 0ULL;
    ::ge::HbmAlloc shared_out_alloc{};
    uint64_t       shared_out_va    = 0ULL;
    uint64_t       shared_out_bytes = 0ULL;

    uint64_t                                              logged_rows_mask = 0ULL;
    std::unordered_map<uint64_t, SharedMidFusedPlanIndex> plans;

    static void free_plan_chains(::ge::DirectScalCard& dev, SharedMidFusedPlanIndex& pi) noexcept {
        if (dev.is_open()) {
            for (SharedMidAction& act : pi.actions) {
                if (act.replace_chain.valid()) {
                    dev.free_prepared_chain(act.replace_chain);
                }
            }
            for (auto& kv : pi.layer_bundles) {
                if (kv.second.full_chain.valid()) {
                    dev.free_prepared_chain(kv.second.full_chain);
                }
            }
        }
        pi.actions.clear();
        pi.layer_bundles.clear();
        pi.overlap_layer_mask.clear();
    }

    static void patch_moe_combine_tp4_fold(::ge::TpcLaunchParams& tp,
                                           const SharedLayerBundle& b,
                                           uint64_t comb_va,
                                           uint64_t comb_hash,
                                           bool comb_small_vlm) noexcept {
        if (tp.tensors.size() < 6u || tp.srfs.empty()) return;
        tp.kernel_text_hbm_va = comb_va;
        tp.code_hash          = comb_hash;
        tp.small_vlm          = comb_small_vlm;
        tp.tensors[4] = ::ge::make_tpc_tensor_2d(b.sh_out_va, ::ge::kTpcDtBf16, b.hidden, b.rows);
        tp.tensors[5] = ::ge::make_tpc_tensor_2d(b.sh_rs_va, ::ge::kTpcDtFp32, b.rows, 1u);
        ::ge::BlockTpcTensor t_cs = ::ge::make_tpc_tensor_2d(b.sh_cs_va, ::ge::kTpcDtFp32, b.hidden, 1u);
        if (tp.tensors.size() < 7u) {
            tp.tensors.push_back(t_cs);
        } else {
            tp.tensors[6] = t_cs;
        }
        while (tp.tensors.size() < 9u) {
            tp.tensors.push_back(t_cs);
        }
        tp.srfs[0] = 32u; // base_mode 0 | rescale_shared (32)
    }

    static void patch_moe_combine_shared_tp4_post(::ge::TpcLaunchParams& tp,
                                                  uint64_t comb_va,
                                                  uint64_t comb_hash,
                                                  bool comb_small_vlm) noexcept {
        if (tp.tensors.size() < 6u || tp.srfs.empty()) return;
        tp.kernel_text_hbm_va = comb_va;
        tp.code_hash          = comb_hash;
        tp.small_vlm          = comb_small_vlm;
        const uint32_t rx_bits = tp.srfs[0] & (16u | 64u);
        tp.srfs[0] = 2u | rx_bits; // mode=2 (post-AR cast), mode=18 (Direct-RX FP32), or mode=82 (Direct-RX BF16)
    }

    bool load_combine_tp4_elf(::ge::DirectScalCard& dev,
                              RankDriver& d,
                              const std::string& elfs_dir,
                              std::string* err = nullptr) {
        if (!dev.is_open()) return false;
        if (combine_tp4_ready && combine_tp4_va != 0ULL) return true;
        if (combine_tp4_tried) return false;
        combine_tp4_tried = true;
        if (const ::ge::TpcKernelSlot* slot = d.registry().find(kCombineTp4KernelName);
            slot != nullptr && slot->loaded && slot->hbm_va != 0ULL) {
            combine_tp4_borrowed  = true;
            combine_tp4_va        = slot->hbm_va;
            combine_tp4_hash      = (slot->code_hash != 0ULL) ? slot->code_hash : slot->fnv1a_hash;
            combine_tp4_small_vlm = slot->image.small_vlm;
            combine_tp4_ready     = true;
            return true;
        }
        std::string lerr;
        if (!load_roce_kernel_file(dev, elfs_dir, kCombineTp4KernelFile, combine_tp4_kern, lerr)) {
            if (err != nullptr) *err = std::string("shared_mid_fused: ") + lerr;
            return false;
        }
        combine_tp4_borrowed  = false;
        combine_tp4_va        = combine_tp4_kern.dev_va();
        combine_tp4_hash      = combine_tp4_kern.code_hash;
        combine_tp4_small_vlm = combine_tp4_kern.small_vlm;
        combine_tp4_ready     = true;
        return true;
    }

    bool ensure_disjoint_io(::ge::DirectScalCard& dev,
                            uint32_t rows,
                            uint32_t max_inter,
                            uint32_t max_hidden,
                            std::string* err = nullptr) {
        const uint64_t req_gu  = detail::align_up_256(uint64_t(rows) * uint64_t(2u * max_inter) * sizeof(uint16_t));
        const uint64_t req_out = detail::align_up_256(uint64_t(rows) * uint64_t(max_hidden) * sizeof(uint16_t));
        bool realloced = false;
        if (!shared_gu_alloc.valid() || shared_gu_bytes < req_gu) {
            if (shared_gu_alloc.valid() && dev.is_open()) dev.free_hbm(shared_gu_alloc);
            shared_gu_alloc = dev.alloc_hbm(req_gu, err);
            if (!shared_gu_alloc.valid()) {
                shared_gu_va    = 0ULL;
                shared_gu_bytes = 0ULL;
                return false;
            }
            shared_gu_va    = shared_gu_alloc.dev_va;
            shared_gu_bytes = req_gu;
            realloced       = true;
        }
        if (!shared_out_alloc.valid() || shared_out_bytes < req_out) {
            if (shared_out_alloc.valid() && dev.is_open()) dev.free_hbm(shared_out_alloc);
            shared_out_alloc = dev.alloc_hbm(req_out, err);
            if (!shared_out_alloc.valid()) {
                shared_out_va    = 0ULL;
                shared_out_bytes = 0ULL;
                return false;
            }
            shared_out_va    = shared_out_alloc.dev_va;
            shared_out_bytes = req_out;
            realloced        = true;
        }
        if (realloced && dev.is_open()) {
            for (auto& kv : plans) {
                free_plan_chains(dev, kv.second);
                kv.second.attempted = false;
            }
        }
        return true;
    }

    bool launch_layer_shared_async(::ge::DirectScalCard& dev,
                                   const SharedMidFusedPlanIndex& pi,
                                   int32_t layer_idx,
                                   std::string* err = nullptr) const {
        const SharedLayerBundle* b = pi.find_bundle(layer_idx);
        if (b == nullptr || b->full_ops.empty()) {
            if (err != nullptr) *err = "shared_mid_fused: missing overlap bundle for layer " + std::to_string(layer_idx);
            return false;
        }
        if (!b->full_chain.valid() || b->full_chain.kernel_epoch != dev.kernel_epoch()) {
            if (b->full_chain.valid()) {
                dev.free_prepared_chain(b->full_chain);
            }
            if (!dev.prepare_chain(b->full_ops, b->full_chain, pi.chain_opts, err)) {
                return false;
            }
        }
        if (!shared_mid_detail::family_timing_on() && dev.has_async_chain() && b->full_chain.in_chain_sob_reset) {
            return dev.launch_chain_async(b->full_chain, err);
        }
        return dev.launch_chain_sync(b->full_chain, nullptr, err, 10000.0);
    }

    // Call BEFORE `vmoe.plan_for()` (and before any `PreparedChain` compilation) so loading
    // `banz_dsv4_shared_mid_f8.o` never advances `dev.kernel_epoch()` after chains are prepared.
    bool load_elfs(::ge::DirectScalCard& dev,
                   RankDriver& d,
                   const std::string& elfs_dir,
                   std::string* err = nullptr) {
        if (!shared_mid_fused_on()) return false;
        if (!dev.is_open()) return false;
        if (kern_ready && kern_va != 0ULL) return true;
        if (kern_tried) return false;
        kern_tried = true;

        if (const ::ge::TpcKernelSlot* slot = d.registry().find(kSharedMidFusedKernelName);
            slot != nullptr && slot->loaded && slot->hbm_va != 0ULL) {
            kern_borrowed  = true;
            kern_va        = slot->hbm_va;
            kern_hash      = (slot->code_hash != 0ULL) ? slot->code_hash : slot->fnv1a_hash;
            kern_small_vlm = slot->image.small_vlm;
            kern_ready     = true;
            return true;
        }

        std::string lerr;
        if (!load_roce_kernel_file(dev, elfs_dir, kSharedMidFusedKernelFile, kern, lerr)) {
            if (err != nullptr) *err = std::string("shared_mid_fused: ") + lerr;
            return false;
        }
        kern_borrowed  = false;
        kern_va        = kern.dev_va();
        kern_hash      = kern.code_hash;
        kern_small_vlm = kern.small_vlm;
        kern_ready     = true;
        return true;
    }

    bool ensure_out_row_scale(::ge::DirectScalCard& dev, uint32_t rows, std::string* err = nullptr) {
        const uint32_t target_rows = std::max(rows, kSharedMidPreallocRows);
        const uint64_t req_bytes   = detail::align_up_256(uint64_t(target_rows) * sizeof(float));
        if (out_row_scale_alloc.valid() && out_row_scale_bytes >= req_bytes) {
            return true;
        }
        if (out_row_scale_alloc.valid() && dev.is_open()) {
            for (auto& kv : plans) {
                free_plan_chains(dev, kv.second);
                kv.second.attempted = false;
            }
            dev.free_hbm(out_row_scale_alloc);
        }
        out_row_scale_alloc = ::ge::HbmAlloc{};
        out_row_scale_va    = 0ULL;
        out_row_scale_bytes = 0ULL;

        out_row_scale_alloc = dev.alloc_hbm(req_bytes, err);
        if (!out_row_scale_alloc.valid()) {
            return false;
        }
        out_row_scale_va    = out_row_scale_alloc.dev_va;
        out_row_scale_bytes = req_bytes;
        return true;
    }

    // Boot-time / pre-plan initializer: preloads the ELF and pre-allocates the 8 KiB output
    // `row_scale_dn` HBM buffer BEFORE `vmoe.plan_for()` so `kernel_epoch` never goes stale.
    bool init(::ge::DirectScalCard& dev,
              RankDriver& d,
              const std::string& elfs_dir,
              uint32_t max_rows = kSharedMidPreallocRows,
              std::string* err = nullptr) {
        if (!load_elfs(dev, d, elfs_dir, err)) return false;
        if (step_shared_tp4_on()) {
            (void)load_combine_tp4_elf(dev, d, elfs_dir, nullptr);
        }
        return ensure_out_row_scale(dev, max_rows, err);
    }

    // Builds (or retrieves cached) fused shared-mid plan for `(driver, arena, bind_key, rows, df8, vmoe)`.
    // Returns nullptr if disabled, dense FP8 inactive, ELF unavailable, or zero valid layers matched.
    SharedMidFusedPlanIndex* plan_for(::ge::DirectScalCard& dev,
                                      RankDriver& d,
                                      uint64_t arena,
                                      const LiveStepBuffers& bufs,
                                      DenseFp8Cache* dense_fp8,
                                      const VmoePlanIndex* vmoe_pi,
                                      const std::string& elfs_dir,
                                      uint32_t rank,
                                      const std::unordered_map<int32_t, std::pair<uint64_t, uint64_t>>* ext_up_f8_by_layer = nullptr,
                                      bool want_shared_tp4 = false,
                                      bool want_shared_overlap = false,
                                      const uint8_t* overlap_layer_mask = nullptr,
                                      size_t overlap_layer_mask_len = 0u,
                                      bool defer_comb_direct_rx = false) {
        if (!shared_mid_fused_on()) return nullptr;
        if (!dev.is_open() || !dev.has_qman_chain_sync() || !bufs.tpc_params_cb || !bufs.mme_addrs_cb) {
            return nullptr;
        }
        if (d.traces_batch_diff()) return nullptr;
        if (dense_fp8 == nullptr || !dense_fp8->ready || !dense_fp8->kernels_ready) return nullptr;

        const uint32_t rows = d.rows();
        if (rows == 0u) return nullptr;

        std::string warn_err;
        if (!load_elfs(dev, d, elfs_dir, &warn_err)) {
            if (rank == 0u && !warn_err.empty()) {
                std::fprintf(stderr, "[WARN] %s (leaving shared-expert mid unfused)\n", warn_err.c_str());
            }
            return nullptr;
        }
        if (!ensure_out_row_scale(dev, rows, &warn_err)) {
            if (rank == 0u && !warn_err.empty()) {
                std::fprintf(stderr, "[WARN] shared_mid_fused: out_row_scale alloc failed: %s\n", warn_err.c_str());
            }
            return nullptr;
        }
        if (!dense_fp8->ensure_scratch(dev, rows, dense_fp8->max_k, &warn_err)) {
            if (rank == 0u && !warn_err.empty()) {
                std::fprintf(stderr, "[WARN] shared_mid_fused: dense_fp8 scratch failed: %s\n", warn_err.c_str());
            }
            return nullptr;
        }

        const bool     allow_dual   = dual_mme_on();
        const int      vmoe_ov_mode = (vmoe_pi != nullptr && vmoe_pi->usable) ? vmoe_pi->shared_overlap_mode : 0;
        const bool     vmoe_ov_fp8  = (vmoe_pi != nullptr && vmoe_pi->usable) ? vmoe_pi->shared_overlap_fp8 : false;
        const bool     eff_tp4      = want_shared_tp4 && dense_fp8->shared_tp4_ready &&
                                      !shared_mid_detail::family_timing_on() &&
                                      load_combine_tp4_elf(dev, d, elfs_dir, &warn_err) &&
                                      combine_tp4_va != 0ULL;
        const bool     eff_overlap  = want_shared_overlap && !shared_mid_detail::family_timing_on() &&
                                      overlap_layer_mask != nullptr && overlap_layer_mask_len > 0u;
        if (eff_tp4 || eff_overlap) {
            const uint32_t max_sh_inter  = eff_tp4 ? 576u : 2304u;
            const uint32_t max_sh_hidden = std::max<uint32_t>(5120u, dense_fp8->max_k);
            if (!ensure_disjoint_io(dev, rows, max_sh_inter, max_sh_hidden, &warn_err)) {
                if (rank == 0u && !warn_err.empty()) {
                    std::fprintf(stderr, "[WARN] shared_mid_fused: disjoint_io alloc failed: %s\n", warn_err.c_str());
                }
                return nullptr;
            }
        }
        const uint64_t df8_a_va     = dense_fp8->scratch_a_f8_va;
        const uint64_t df8_rs_va    = dense_fp8->scratch_row_scale_va;

        uint64_t key = 14695981039346656037ULL;
        key = shared_mid_detail::mix_u64(key, static_cast<uint64_t>(reinterpret_cast<uintptr_t>(&d)));
        key = shared_mid_detail::mix_u64(key, dense_fp8_fuse_shdown_combine_on() ? 1ULL : 0ULL);
        key = shared_mid_detail::mix_u64(key, arena);
        key = shared_mid_detail::mix_u64(key, bufs.tpc_bind_key);
        key = shared_mid_detail::mix_u64(key, static_cast<uint64_t>(rows));
        key = shared_mid_detail::mix_u64(key, static_cast<uint64_t>(rank));
        key = shared_mid_detail::mix_u64(key, df8_a_va);
        key = shared_mid_detail::mix_u64(key, df8_rs_va);
        key = shared_mid_detail::mix_u64(key, out_row_scale_va);
        key = shared_mid_detail::mix_u64(key, (eff_tp4 || eff_overlap) ? shared_gu_va : 0ULL);
        key = shared_mid_detail::mix_u64(key, (eff_tp4 || eff_overlap) ? shared_out_va : 0ULL);
        key = shared_mid_detail::mix_u64(key, static_cast<uint64_t>(allow_dual ? 1u : 0u) |
                                                  (static_cast<uint64_t>(vmoe_ov_mode & 0xFF) << 8u) |
                                                  (static_cast<uint64_t>(vmoe_ov_fp8 ? 1u : 0u) << 16u) |
                                                  (eff_tp4 ? (1ULL << 24u) : 0ULL) |
                                                  (eff_overlap ? (1ULL << 25u) : 0ULL) |
                                                  (defer_comb_direct_rx ? (1ULL << 26u) : 0ULL));
        if (eff_overlap && overlap_layer_mask != nullptr) {
            uint64_t om_sig = static_cast<uint64_t>(overlap_layer_mask_len);
            for (size_t li = 0u; li < overlap_layer_mask_len; ++li) {
                if (overlap_layer_mask[li] != 0u) om_sig = shared_mid_detail::mix_u64(om_sig, li + 1u);
            }
            key = shared_mid_detail::mix_u64(key, om_sig);
        }
        if (ext_up_f8_by_layer != nullptr && !ext_up_f8_by_layer->empty()) {
            uint64_t ext_sig = static_cast<uint64_t>(ext_up_f8_by_layer->size());
            for (const auto& kv : *ext_up_f8_by_layer) {
                ext_sig ^= shared_mid_detail::mix_u64(
                    shared_mid_detail::mix_u64(static_cast<uint64_t>(kv.first), kv.second.first),
                    kv.second.second);
            }
            key = shared_mid_detail::mix_u64(key, ext_sig);
        }

        SharedMidFusedPlanIndex& pi = plans[key];
        const uint64_t cur_epoch    = dev.kernel_epoch();
        if (pi.attempted && pi.epoch == cur_epoch && pi.df8_epoch == dense_fp8->epoch) {
            return pi.usable ? &pi : nullptr;
        }

        free_plan_chains(dev, pi);
        pi            = SharedMidFusedPlanIndex{};
        pi.attempted  = true;
        pi.epoch      = cur_epoch;
        pi.df8_epoch  = dense_fp8->epoch;
        pi.rows           = rows;
        pi.dev            = &dev;
        pi.chain_opts     = shared_mid_detail::default_chain_opts();
        pi.tp4_active     = false;
        pi.overlap_active = false;
        pi.disjoint_sh_out_va = (eff_tp4 || eff_overlap) ? shared_out_va : 0ULL;

        const auto& ops = d.trace().ops;
        if (ops.size() < 3u) return nullptr;

        uint32_t max_didx = 0u;
        int32_t  max_lid  = -1;
        for (const OpDispatchRecord& op : ops) {
            max_didx = std::max(max_didx, op.dispatch_idx);
            if (op.layer_idx > max_lid) max_lid = op.layer_idx;
        }
        pi.actions.resize(static_cast<size_t>(max_didx) + 1u);
        if (max_lid >= 0) {
            pi.overlap_layer_mask.assign(static_cast<size_t>(max_lid) + 1u, 0u);
        }

        // Index per-layer `moe_combine` and `moe_combine_shared` records for Plan B TP4 folding.
        std::unordered_map<int32_t, size_t> comb_pos_by_layer;
        std::unordered_map<int32_t, size_t> comb_sh_pos_by_layer;
        if (eff_tp4) {
            for (size_t oi = 0u; oi < ops.size(); ++oi) {
                if (ops[oi].op_kind != StepOpKind::TPC || ops[oi].layer_idx < 0) continue;
                if (ops[oi].op_name == kMoeCombineOpName) {
                    comb_pos_by_layer[ops[oi].layer_idx] = oi;
                } else if (ops[oi].op_name == kMoeCombineSharedOpName) {
                    comb_sh_pos_by_layer[ops[oi].layer_idx] = oi;
                }
            }
        }

        for (size_t i = 0u; i + 2u < ops.size(); ++i) {
            const OpDispatchRecord& r_up  = ops[i];
            const OpDispatchRecord& r_act = ops[i + 1u];
            const OpDispatchRecord& r_dn  = ops[i + 2u];

            if (r_up.op_kind != StepOpKind::MME || r_up.rmw_fused || r_up.op_name != kSharedUpOpName) continue;
            if (r_act.op_kind != StepOpKind::TPC || r_act.op_name != kSharedActOpName) continue;
            if (r_dn.op_kind != StepOpKind::MME || r_dn.rmw_fused || r_dn.op_name != kSharedDownOpName) continue;
            if (r_up.layer_idx < 0 || r_act.layer_idx != r_up.layer_idx || r_dn.layer_idx != r_up.layer_idx) continue;

            const int32_t lid = r_up.layer_idx;

            // Check per-layer VMOE shared-overlap state.
            int  layer_ov_mode = 0;
            bool layer_ov_fp8  = false;
            bool layer_ov_def  = false;
            if (vmoe_pi != nullptr && vmoe_pi->usable &&
                static_cast<size_t>(lid) < vmoe_pi->layer_plans.size() &&
                vmoe_pi->layer_plans[static_cast<size_t>(lid)] != nullptr) {
                const VmoeLayerPlan* lp = vmoe_pi->layer_plans[static_cast<size_t>(lid)];
                layer_ov_mode = lp->shared_overlap_mode;
                layer_ov_fp8  = lp->shared_uses_fp8;
                layer_ov_def  = lp->has_deferred_rescale;
            }
            // VMOE Mode 2 already executes rescale -> act -> dn_quant inside its own base_ops.
            if (layer_ov_mode >= 2) continue;
            // VMOE Mode 1 without FP8 deferred rescale: fail-closed leave untouched.
            if (layer_ov_mode == 1 && (!layer_ov_fp8 || !layer_ov_def)) continue;

            const DenseFp8Cache::WeightEntry* tp4_up = (eff_tp4 && layer_ov_mode == 0)
                                                           ? dense_fp8->find_shared_tp4(lid, kSharedUpOpName)
                                                           : nullptr;
            const DenseFp8Cache::WeightEntry* tp4_dn = (eff_tp4 && layer_ov_mode == 0)
                                                           ? dense_fp8->find_shared_tp4(lid, kSharedDownOpName)
                                                           : nullptr;
            const bool layer_use_tp4 = (tp4_up != nullptr && tp4_dn != nullptr &&
                                        comb_pos_by_layer.count(lid) != 0u &&
                                        comb_sh_pos_by_layer.count(lid) != 0u);
            const bool layer_use_overlap = eff_overlap && layer_ov_mode == 0 &&
                                           static_cast<size_t>(lid) < overlap_layer_mask_len &&
                                           overlap_layer_mask[static_cast<size_t>(lid)] != 0u;
            const bool use_disjoint = layer_use_tp4 || layer_use_overlap;

            const DenseFp8Cache::WeightEntry* up_entry = layer_use_tp4 ? tp4_up : dense_fp8->find(lid, kSharedUpOpName);
            const DenseFp8Cache::WeightEntry* dn_entry = layer_use_tp4 ? tp4_dn : dense_fp8->find(lid, kSharedDownOpName);
            if (up_entry == nullptr || dn_entry == nullptr) continue;
            if (dn_entry->k == 0u || (dn_entry->k % 32u) != 0u || up_entry->n != 2u * dn_entry->k) continue;

            const uint32_t inter     = dn_entry->k;
            const uint32_t up_rows   = (r_up.mme_shape.m > 0u) ? r_up.mme_shape.m : rows;
            const uint32_t dn_rows   = (r_dn.mme_shape.m > 0u) ? r_dn.mme_shape.m : rows;
            if (up_rows == 0u || up_rows != rows || dn_rows != rows || r_act.rows != rows) continue;

            const uint64_t need_a_up = uint64_t(rows) * uint64_t(up_entry->k);
            const uint64_t need_a_dn = uint64_t(rows) * uint64_t(dn_entry->k);
            const uint64_t need_s    = uint64_t(rows) * sizeof(float);
            if (dense_fp8->scratch_a_f8_bytes < std::max(need_a_up, need_a_dn) ||
                dense_fp8->scratch_scale_bytes < need_s ||
                out_row_scale_bytes < need_s) {
                continue;
            }
            if (use_disjoint) {
                const uint64_t need_gu  = uint64_t(rows) * uint64_t(2u * inter) * sizeof(uint16_t);
                const uint64_t need_out = uint64_t(rows) * uint64_t(dn_entry->n) * sizeof(uint16_t);
                if (shared_gu_va == 0ULL || shared_gu_bytes < need_gu ||
                    shared_out_va == 0ULL || shared_out_bytes < need_out) {
                    continue;
                }
            }

            // Bind MME A/C addresses for both shared_up and shared_down.
            uint64_t up_a_va = 0ULL, up_c_va = 0ULL;
            uint64_t dn_a_va = 0ULL, dn_c_va = 0ULL;
            std::string berr;
            if (!bufs.mme_addrs_cb(r_up, up_a_va, up_c_va, &berr) || up_a_va == 0ULL || up_c_va == 0ULL) continue;
            if (!bufs.mme_addrs_cb(r_dn, dn_a_va, dn_c_va, &berr) || dn_a_va == 0ULL || dn_c_va == 0ULL) continue;

            // Bind & strictly validate `moe_shared_act` (`banz_dsv4_swiglu_q32_bf16`).
            ::ge::TpcLaunchParams p_act{};
            p_act.kernel_text_hbm_va = kern_va;
            if (!bufs.tpc_params_cb(r_act, p_act, &berr)) continue;
            if (p_act.tensors.size() < 3u || p_act.srfs.size() < 2u) continue;

            const uint32_t limit_bits = p_act.srfs[0];
            const uint32_t use_weight = p_act.srfs[1];
            if (use_weight != 0u) continue;

            const ::ge::BlockTpcTensor& t_gu  = p_act.tensors[0];
            const ::ge::BlockTpcTensor& t_out = p_act.tensors[2];
            if (shared_mid_detail::block_dtype(t_gu) != ::ge::kTpcDtBf16 ||
                shared_mid_detail::block_dtype(t_out) != ::ge::kTpcDtBf16) {
                continue;
            }
            if (shared_mid_detail::block_va(t_gu) != up_c_va ||
                shared_mid_detail::block_va(t_out) != dn_a_va) {
                continue;
            }
            if (layer_use_tp4) {
                if (t_gu.dim_0_size < 2u * inter || t_gu.dim_1_size != rows ||
                    t_out.dim_0_size < inter || t_out.dim_1_size != rows) {
                    continue;
                }
            } else {
                if (!shared_mid_detail::is_dense_2d(t_gu, 2u * inter, rows) ||
                    !shared_mid_detail::is_dense_2d(t_out, inter, rows)) {
                    continue;
                }
            }

            const uint64_t eff_up_c_va = use_disjoint ? shared_gu_va : up_c_va;
            const uint64_t eff_dn_c_va = use_disjoint ? shared_out_va : dn_c_va;

            // Compile / fetch MME templates for shared_up (if Mode 0) and shared_down.
            const bool use_dual = allow_dual && (rows >= kDenseFp8DualMmeMinRows);
            const DenseFp8Cache::DualMmeTemplates* up_tmpls = nullptr;
            if (layer_ov_mode == 0) {
                up_tmpls = dense_fp8->get_or_compile_template(
                    rows, up_entry->k, up_entry->n, ::ge::MmeMemorySpace::HBM, use_dual, &berr);
                if (up_tmpls == nullptr) continue;
            }
            const DenseFp8Cache::DualMmeTemplates* dn_tmpls = dense_fp8->get_or_compile_template(
                rows, dn_entry->k, dn_entry->n, ::ge::MmeMemorySpace::HBM, use_dual, &berr);
            if (dn_tmpls == nullptr) continue;

            // Check if `mhc_post_mixer_scatter` (`mode=4`, T13 dual-FP8) already emitted pre-quantized
            // FP8_143 activations + FP32 row_scale for `dsv4_shared_up` on this layer.
            uint64_t up_f8_a_va  = df8_a_va;
            uint64_t up_f8_rs_va = df8_rs_va;
            bool     skip_up_q   = false;
            if (layer_ov_mode == 0 && ext_up_f8_by_layer != nullptr) {
                if (const auto eit = ext_up_f8_by_layer->find(lid);
                    eit != ext_up_f8_by_layer->end() &&
                    eit->second.first != 0ULL && eit->second.second != 0ULL) {
                    up_f8_a_va  = eit->second.first;
                    up_f8_rs_va = eit->second.second;
                    skip_up_q   = true;
                }
            }

            // Build fused mid TPC launch params (`sh_gu + row_scale_up + c_scale_up -> a_f8_dn + row_scale_dn`).
            const ::ge::TpcLaunchParams mid_tpc = shared_mid_detail::make_shared_mid_f8_params(
                kern_va, kern_hash, kern_small_vlm,
                eff_up_c_va, up_f8_rs_va, up_entry->c_scale_va,
                df8_a_va, out_row_scale_va,
                inter, rows, limit_bits, /*flags=*/0u);

            // Build `dsv4_shared_down` ops without input quant: [dn_mme, optional dn_rescale(out_row_scale_va)].
            const bool defer_dn_rescale = layer_use_tp4 || DenseFp8Cache::can_fuse_shdown_combine(d, lid);
            std::vector<::ge::ChainOpSpec> dn_ops;
            dn_ops.reserve(3u);
            shared_mid_detail::append_fp8_mme_ops(
                *dn_entry, *dn_tmpls, use_dual, rows, df8_a_va, eff_dn_c_va,
                ::ge::ChainBarrierMode::kWaitTpc, dn_ops);
            if (!defer_dn_rescale) {
                ::ge::ChainOpSpec rop{};
                rop.engine_group = ::ge::kScalGroupTpc;
                rop.wait_before  = ::ge::ChainBarrierMode::kWaitMme;
                rop.signal_after = true;
                rop.tpc          = build_f8_post_mme_rescale_launch(
                    dense_fp8->row_va, dense_fp8->row_hash, dense_fp8->row_small_vlm,
                    eff_dn_c_va, eff_dn_c_va, out_row_scale_va, dn_entry->c_scale_va,
                    dn_entry->n, rows, /*f32_in=*/false);
                dn_ops.push_back(std::move(rop));
            } else {
                pi.shdown_rescale_deferred = true;
            }

            SharedMidAction a_dn{};
            a_dn.kind         = SharedMidActionKind::kDownNoQuant;
            a_dn.layer_idx    = lid;
            a_dn.op_name_hash = shared_mid_detail::hash_str(r_dn.op_name);
            a_dn.last_group   = defer_dn_rescale ? ::ge::kScalGroupMme : ::ge::kScalGroupTpc;
            a_dn.sig          = shared_mid_detail::hash_chain_ops(
                shared_mid_detail::mix_u64(0x534D4944444E3031ULL, static_cast<uint64_t>(lid)), dn_ops);
            a_dn.ops          = std::move(dn_ops);

            if (layer_ov_mode == 0) {
                // Mode 0: `dsv4_shared_up` = [optional up_quant, up_mme], `moe_shared_act` = [shared_mid_f8].
                std::vector<::ge::ChainOpSpec> up_ops;
                up_ops.reserve(skip_up_q ? 2u : 3u);
                if (!skip_up_q) {
                    ::ge::ChainOpSpec qop{};
                    qop.engine_group = ::ge::kScalGroupTpc;
                    qop.wait_before  = ::ge::ChainBarrierMode::kNone;
                    qop.signal_after = true;
                    qop.tpc          = build_bf16_to_f8_row_launch(
                        dense_fp8->row_va, dense_fp8->row_hash, dense_fp8->row_small_vlm,
                        up_a_va, up_f8_a_va, up_f8_rs_va, up_entry->c_scale_va, up_entry->k, rows);
                    up_ops.push_back(std::move(qop));
                }
                shared_mid_detail::append_fp8_mme_ops(
                    *up_entry, *up_tmpls, use_dual, rows, up_f8_a_va, eff_up_c_va,
                    skip_up_q ? ::ge::ChainBarrierMode::kNone : ::ge::ChainBarrierMode::kWaitTpc, up_ops);

                if (layer_use_tp4 || layer_use_overlap) {
                    SharedLayerBundle bundle{};
                    bundle.valid      = true;
                    bundle.use_tp4    = layer_use_tp4;
                    bundle.overlapped = layer_use_overlap;
                    bundle.layer_idx  = lid;
                    bundle.inter      = inter;
                    bundle.hidden     = dn_entry->n;
                    bundle.rows       = rows;
                    bundle.sh_out_va  = eff_dn_c_va;
                    bundle.sh_rs_va   = out_row_scale_va;
                    bundle.sh_cs_va   = dn_entry->c_scale_va;
                    bundle.full_ops.reserve(up_ops.size() + 1u + a_dn.ops.size());
                    for (const auto& cop : up_ops) bundle.full_ops.push_back(cop);
                    {
                        ::ge::ChainOpSpec mop{};
                        mop.engine_group = ::ge::kScalGroupTpc;
                        mop.wait_before  = ::ge::ChainBarrierMode::kWaitMme;
                        mop.signal_after = true;
                        mop.tpc          = mid_tpc;
                        bundle.full_ops.push_back(std::move(mop));
                    }
                    for (const auto& cop : a_dn.ops) bundle.full_ops.push_back(cop);

                    bool tp4_comb_ok = !layer_use_tp4;
                    ::ge::TpcLaunchParams p_comb_fold{};
                    ::ge::TpcLaunchParams p_comb_post{};
                    const OpDispatchRecord* r_comb_ptr    = nullptr;
                    const OpDispatchRecord* r_comb_sh_ptr = nullptr;
                    if (layer_use_tp4) {
                        r_comb_ptr    = &ops[comb_pos_by_layer[lid]];
                        r_comb_sh_ptr = &ops[comb_sh_pos_by_layer[lid]];
                        p_comb_fold.kernel_text_hbm_va = combine_tp4_va;
                        p_comb_post.kernel_text_hbm_va = combine_tp4_va;
                        if (bufs.tpc_params_cb(*r_comb_ptr, p_comb_fold, &berr) &&
                            bufs.tpc_params_cb(*r_comb_sh_ptr, p_comb_post, &berr) &&
                            p_comb_fold.tensors.size() >= 6u && !p_comb_fold.srfs.empty() &&
                            p_comb_post.tensors.size() >= 6u && !p_comb_post.srfs.empty()) {
                            patch_moe_combine_tp4_fold(p_comb_fold, bundle, combine_tp4_va, combine_tp4_hash,
                                                       combine_tp4_small_vlm);
                            patch_moe_combine_shared_tp4_post(p_comb_post, combine_tp4_va, combine_tp4_hash,
                                                              combine_tp4_small_vlm);
                            tp4_comb_ok = true;
                        }
                    }

                    if (tp4_comb_ok) {
                        auto make_absorb = [&](const OpDispatchRecord& rec) {
                            SharedMidAction abs{};
                            abs.kind         = SharedMidActionKind::kAbsorb;
                            abs.layer_idx    = lid;
                            abs.op_name_hash = shared_mid_detail::hash_str(rec.op_name);
                            abs.sig          = shared_mid_detail::mix_u64(0x534D494441425332ULL,
                                                                          static_cast<uint64_t>(rec.dispatch_idx));
                            return abs;
                        };
                        pi.actions[r_up.dispatch_idx]  = make_absorb(r_up);
                        pi.actions[r_act.dispatch_idx] = make_absorb(r_act);
                        pi.actions[r_dn.dispatch_idx]  = make_absorb(r_dn);

                        if (layer_use_tp4) {
                            if (layer_use_overlap) {
                                SharedMidAction a_cf{};
                                a_cf.kind         = SharedMidActionKind::kFoldCombineOnly;
                                a_cf.layer_idx    = lid;
                                a_cf.op_name_hash = shared_mid_detail::hash_str(r_comb_ptr->op_name);
                                a_cf.last_group   = ::ge::kScalGroupTpc;
                                a_cf.mid_tpc      = std::move(p_comb_fold);
                                a_cf.sig          = shared_mid_detail::hash_tpc_launch(
                                    shared_mid_detail::mix_u64(0x534D494443463031ULL, static_cast<uint64_t>(lid)),
                                    a_cf.mid_tpc);
                                pi.actions[r_comb_ptr->dispatch_idx] = std::move(a_cf);
                            } else {
                                SharedMidAction a_pf{};
                                a_pf.kind         = SharedMidActionKind::kPrependSharedAndFoldComb;
                                a_pf.layer_idx    = lid;
                                a_pf.op_name_hash = shared_mid_detail::hash_str(r_comb_ptr->op_name);
                                a_pf.last_group   = ::ge::kScalGroupTpc;
                                a_pf.ops          = bundle.full_ops;
                                ::ge::ChainOpSpec cf_op{};
                                cf_op.engine_group = ::ge::kScalGroupTpc;
                                cf_op.wait_before  = (a_dn.last_group == ::ge::kScalGroupMme)
                                                         ? ::ge::ChainBarrierMode::kWaitMme
                                                         : ::ge::ChainBarrierMode::kWaitTpc;
                                cf_op.signal_after = true;
                                cf_op.tpc          = std::move(p_comb_fold);
                                a_pf.ops.push_back(std::move(cf_op));
                                a_pf.sig = shared_mid_detail::hash_chain_ops(
                                    shared_mid_detail::mix_u64(0x534D494450463031ULL, static_cast<uint64_t>(lid)),
                                    a_pf.ops);
                                pi.actions[r_comb_ptr->dispatch_idx] = std::move(a_pf);
                            }
                            if (!defer_comb_direct_rx) {
                                SharedMidAction a_cp{};
                                a_cp.kind         = SharedMidActionKind::kCombineSharedTp4Post;
                                a_cp.layer_idx    = lid;
                                a_cp.op_name_hash = shared_mid_detail::hash_str(r_comb_sh_ptr->op_name);
                                a_cp.last_group   = ::ge::kScalGroupTpc;
                                a_cp.mid_tpc      = std::move(p_comb_post);
                                a_cp.sig          = shared_mid_detail::hash_tpc_launch(
                                    shared_mid_detail::mix_u64(0x534D494443503031ULL, static_cast<uint64_t>(lid)),
                                    a_cp.mid_tpc);
                                pi.actions[r_comb_sh_ptr->dispatch_idx] = std::move(a_cp);
                            }
                            ++pi.tp4_layers;
                            pi.tp4_active = true;
                        }
                        if (layer_use_overlap && static_cast<size_t>(lid) < pi.overlap_layer_mask.size()) {
                            pi.overlap_layer_mask[static_cast<size_t>(lid)] = 1u;
                            ++pi.overlap_layers;
                            pi.overlap_active = true;
                        }
                        pi.layer_bundles[lid] = std::move(bundle);
                        ++pi.mode0_layers;
                        if (skip_up_q) ++pi.skip_up_quant_layers;
                        continue;
                    }
                }

                SharedMidAction a_up{};
                a_up.kind         = SharedMidActionKind::kUpNoRescale;
                a_up.layer_idx    = lid;
                a_up.op_name_hash = shared_mid_detail::hash_str(r_up.op_name);
                a_up.last_group   = ::ge::kScalGroupMme;
                a_up.sig          = shared_mid_detail::hash_chain_ops(
                    shared_mid_detail::mix_u64(0x534D494455503031ULL, static_cast<uint64_t>(lid)), up_ops);
                a_up.ops          = std::move(up_ops);

                SharedMidAction a_mid{};
                a_mid.kind         = SharedMidActionKind::kMidFused;
                a_mid.layer_idx    = lid;
                a_mid.op_name_hash = shared_mid_detail::hash_str(r_act.op_name);
                a_mid.last_group   = ::ge::kScalGroupTpc;
                a_mid.sig          = shared_mid_detail::hash_tpc_launch(
                    shared_mid_detail::mix_u64(0x534D49444D303031ULL, static_cast<uint64_t>(lid)), mid_tpc);
                a_mid.mid_tpc      = mid_tpc;

                pi.actions[r_up.dispatch_idx]  = std::move(a_up);
                pi.actions[r_act.dispatch_idx] = std::move(a_mid);
                pi.actions[r_dn.dispatch_idx]  = std::move(a_dn);
                ++pi.mode0_layers;
                if (skip_up_q) ++pi.skip_up_quant_layers;
            } else {
                // VMOE shared_overlap=1: preempt VMOE's deferred rescale on `dsv4_shared_up` with
                // `shared_mid_f8` (waiting kWaitAll), absorb `moe_shared_act` (0 ops).
                SharedMidAction a_mid{};
                a_mid.kind         = SharedMidActionKind::kMidFusedWaitAll;
                a_mid.layer_idx    = lid;
                a_mid.op_name_hash = shared_mid_detail::hash_str(r_up.op_name);
                a_mid.last_group   = ::ge::kScalGroupTpc;
                a_mid.sig          = shared_mid_detail::hash_tpc_launch(
                    shared_mid_detail::mix_u64(0x534D49444F563131ULL, static_cast<uint64_t>(lid)), mid_tpc);
                a_mid.mid_tpc      = mid_tpc;

                SharedMidAction a_abs{};
                a_abs.kind         = SharedMidActionKind::kAbsorb;
                a_abs.layer_idx    = lid;
                a_abs.op_name_hash = shared_mid_detail::hash_str(r_act.op_name);
                a_abs.sig          = shared_mid_detail::mix_u64(0x534D494441425331ULL,
                                                                static_cast<uint64_t>(r_act.dispatch_idx));

                pi.actions[r_up.dispatch_idx]  = std::move(a_mid);
                pi.actions[r_act.dispatch_idx] = std::move(a_abs);
                pi.actions[r_dn.dispatch_idx]  = std::move(a_dn);
                ++pi.overlap1_layers;
            }
        }

        const uint32_t total_layers = pi.mode0_layers + pi.overlap1_layers;
        pi.usable                   = (total_layers > 0u);
        const uint64_t row_bit      = (rows < 64u) ? (1ULL << rows) : (1ULL << 63u);
        if (pi.usable && (logged_rows_mask & row_bit) == 0ULL && rank == 0u) {
            logged_rows_mask |= row_bit;
            const uint32_t saved_launches = total_layers * 2u + pi.skip_up_quant_layers;
            std::fprintf(stderr,
                         "[INFO] dsv41 shared_mid_fused: active rows=%u mode0=%u overlap1=%u skip_up_q=%u "
                         "step_tp4=%u step_overlap=%u (-%u TPC launches & -%u barriers/step)\n",
                         rows, pi.mode0_layers, pi.overlap1_layers, pi.skip_up_quant_layers,
                         pi.tp4_layers, pi.overlap_layers, saved_launches, saved_launches);
        }
        return pi.usable ? &pi : nullptr;
    }

    // Installs inline chain expansion (ZERO chain breaks) plus non-chained / family-timing
    // `replace_fn` fallback. Checks our matched shared actions FIRST so VMOE shared_overlap=1
    // deferred rescale on `dsv4_shared_up` is cleanly preempted, while leaving all other ops
    // (including VMOE Mode 2 layers) 100% delegated to previously installed hooks.
    void install_hooks(LiveStepBuffers& bufs,
                       const SharedMidFusedPlanIndex& pi,
                       StepOpHooks& saved_hooks,
                       bool& wrapped_hooks) const {
        if (!pi.usable) return;
        if (!wrapped_hooks) {
            saved_hooks   = bufs.op_hooks;
            wrapped_hooks = true;
        }

        const SharedMidFusedPlanIndex* pi_ptr = &pi;
        auto orig_ep = std::move(bufs.op_hooks.expand_pred);
        auto orig_ef = std::move(bufs.op_hooks.expand_fn);
        auto orig_rp = std::move(bufs.op_hooks.replace_pred);
        auto orig_rf = std::move(bufs.op_hooks.replace_fn);

        bufs.op_hooks.expand_pred = [pi_ptr, orig_ep](const ::banz::OpDispatchRecord& rec) -> bool {
            if (shared_mid_detail::find_action(*pi_ptr, rec) != nullptr) return true;
            return orig_ep ? orig_ep(rec) : false;
        };

        bufs.op_hooks.expand_fn = [pi_ptr, orig_ep = std::move(orig_ep), orig_ef = std::move(orig_ef)](
                                      const ::banz::OpDispatchRecord& rec,
                                      uint8_t prev_group,
                                      std::vector<::ge::MmeDescriptorTemplate>& owned_tmpls,
                                      std::vector<::ge::ChainOpSpec>& out_ops,
                                      uint64_t& seg_sig,
                                      uint8_t& out_last_group,
                                      std::string* err) -> bool {
            const SharedMidAction* act = shared_mid_detail::find_action(*pi_ptr, rec);
            if (act == nullptr) {
                if (orig_ep && orig_ef && orig_ep(rec)) {
                    return orig_ef(rec, prev_group, owned_tmpls, out_ops, seg_sig, out_last_group, err);
                }
                if (err != nullptr) *err = "shared_mid_fused: unexpected op in expand_fn: " + rec.op_name;
                return false;
            }
            if (act->kind == SharedMidActionKind::kAbsorb) {
                out_last_group = prev_group;
                seg_sig        = shared_mid_detail::mix_u64(seg_sig, act->sig);
                return true;
            }
            const ::ge::ChainBarrierMode entry_wait =
                (act->kind == SharedMidActionKind::kMidFusedWaitAll)
                    ? ((prev_group == 0xFFu) ? ::ge::ChainBarrierMode::kNone : ::ge::ChainBarrierMode::kWaitAll)
                    : shared_mid_detail::wait_for_prev_group(prev_group);

            if (act->kind == SharedMidActionKind::kMidFused ||
                act->kind == SharedMidActionKind::kMidFusedWaitAll ||
                act->kind == SharedMidActionKind::kFoldCombineOnly ||
                act->kind == SharedMidActionKind::kCombineSharedTp4Post) {
                ::ge::ChainOpSpec top{};
                top.engine_group = ::ge::kScalGroupTpc;
                top.wait_before  = entry_wait;
                top.signal_after = true;
                top.tpc          = act->mid_tpc;
                out_ops.push_back(std::move(top));
            } else {
                // kUpNoRescale / kDownNoQuant / kPrependSharedAndFoldComb: copy prebuilt ops and stamp dynamic entry barrier.
                const size_t base_idx = out_ops.size();
                for (size_t k = 0u; k < act->ops.size(); ++k) {
                    ::ge::ChainOpSpec cop = act->ops[k];
                    if (k == 0u ||
                        (k == 1u && (cop.flags & ::ge::kChainOpSameGroupAsPrev) != 0u)) {
                        cop.wait_before = entry_wait;
                    }
                    out_ops.push_back(std::move(cop));
                }
                if (out_ops.size() == base_idx) {
                    if (err != nullptr) *err = "shared_mid_fused: empty op sequence for " + rec.op_name;
                    return false;
                }
            }

            out_last_group = act->last_group;
            seg_sig        = shared_mid_detail::mix_u64(seg_sig, act->sig);
            seg_sig        = shared_mid_detail::mix_u64(
                seg_sig, (static_cast<uint64_t>(static_cast<uint8_t>(entry_wait)) << 8u) |
                             static_cast<uint64_t>(prev_group));
            return true;
        };

        bufs.op_hooks.replace_pred = [pi_ptr, orig_rp](const ::banz::OpDispatchRecord& rec) -> bool {
            if (shared_mid_detail::find_action(*pi_ptr, rec) != nullptr) return true;
            return orig_rp ? orig_rp(rec) : false;
        };

        bufs.op_hooks.replace_fn = [pi_ptr, orig_rp = std::move(orig_rp), orig_rf = std::move(orig_rf)](
                                       const ::banz::OpDispatchRecord& rec, std::string* err) -> bool {
            const SharedMidAction* act = shared_mid_detail::find_action(*pi_ptr, rec);
            if (act == nullptr) {
                if (orig_rp && orig_rf && orig_rp(rec)) {
                    return orig_rf(rec, err);
                }
                if (err != nullptr) *err = "shared_mid_fused: unexpected op in replace_fn: " + rec.op_name;
                return false;
            }
            if (act->kind == SharedMidActionKind::kAbsorb) {
                return true;
            }
            if (pi_ptr->dev == nullptr || !pi_ptr->dev->is_open()) {
                if (err != nullptr) *err = "shared_mid_fused: device unavailable for non-chained launch";
                return false;
            }
            ::ge::DirectScalCard& dev = *pi_ptr->dev;
            if (act->kind == SharedMidActionKind::kMidFused ||
                act->kind == SharedMidActionKind::kMidFusedWaitAll ||
                act->kind == SharedMidActionKind::kFoldCombineOnly ||
                act->kind == SharedMidActionKind::kCombineSharedTp4Post) {
                if (!dev.has_qman_chain_sync() || shared_mid_detail::family_timing_on()) {
                    return dev.launch_tpc_sync(act->mid_tpc, nullptr, err);
                }
                if (!act->replace_chain.valid() || act->replace_chain.kernel_epoch != dev.kernel_epoch()) {
                    if (act->replace_chain.valid()) {
                        dev.free_prepared_chain(act->replace_chain);
                    }
                    ::ge::ChainOpSpec top{};
                    top.engine_group = ::ge::kScalGroupTpc;
                    top.wait_before  = ::ge::ChainBarrierMode::kNone;
                    top.signal_after = true;
                    top.tpc          = act->mid_tpc;
                    std::vector<::ge::ChainOpSpec> mops;
                    mops.push_back(std::move(top));
                    if (!dev.prepare_chain(mops, act->replace_chain, pi_ptr->chain_opts, err)) {
                        return false;
                    }
                }
                if (dev.has_async_chain() && act->replace_chain.in_chain_sob_reset) {
                    return dev.launch_chain_async(act->replace_chain, err);
                }
                return dev.launch_chain_sync(act->replace_chain, nullptr, err, 10000.0);
            }
            // kUpNoRescale / kDownNoQuant: lazily prepare and launch a standalone 2-op chain.
            if (!act->replace_chain.valid() || act->replace_chain.kernel_epoch != dev.kernel_epoch()) {
                if (act->replace_chain.valid()) {
                    dev.free_prepared_chain(act->replace_chain);
                }
                std::vector<::ge::ChainOpSpec> ops = act->ops;
                if (!ops.empty()) {
                    ops[0].wait_before = ::ge::ChainBarrierMode::kNone;
                    if (ops.size() > 1u && (ops[1].flags & ::ge::kChainOpSameGroupAsPrev) != 0u) {
                        ops[1].wait_before = ::ge::ChainBarrierMode::kNone;
                    }
                }
                if (!dev.prepare_chain(ops, act->replace_chain, pi_ptr->chain_opts, err)) {
                    return false;
                }
            }
            if (!shared_mid_detail::family_timing_on() && dev.has_async_chain() &&
                act->replace_chain.in_chain_sob_reset) {
                return dev.launch_chain_async(act->replace_chain, err);
            }
            return dev.launch_chain_sync(act->replace_chain, nullptr, err, 10000.0);
        };
    }

    void clear(::ge::DirectScalCard& dev) noexcept {
        for (auto& kv : plans) {
            free_plan_chains(dev, kv.second);
        }
        plans.clear();
        logged_rows_mask = 0ULL;
        if (dev.is_open()) {
            if (out_row_scale_alloc.valid()) {
                dev.free_hbm(out_row_scale_alloc);
            }
            if (shared_gu_alloc.valid()) {
                dev.free_hbm(shared_gu_alloc);
            }
            if (shared_out_alloc.valid()) {
                dev.free_hbm(shared_out_alloc);
            }
            if (!kern_borrowed && kern.text_alloc.valid()) {
                dev.free_hbm(kern.text_alloc);
            }
            if (!combine_tp4_borrowed && combine_tp4_kern.text_alloc.valid()) {
                dev.free_hbm(combine_tp4_kern.text_alloc);
            }
        }
        out_row_scale_alloc   = ::ge::HbmAlloc{};
        out_row_scale_va      = 0ULL;
        out_row_scale_bytes   = 0ULL;
        shared_gu_alloc       = ::ge::HbmAlloc{};
        shared_gu_va          = 0ULL;
        shared_gu_bytes       = 0ULL;
        shared_out_alloc      = ::ge::HbmAlloc{};
        shared_out_va         = 0ULL;
        shared_out_bytes      = 0ULL;
        kern                  = RoceFp32Kernel{};
        kern_borrowed         = false;
        kern_va               = 0ULL;
        kern_hash             = 0ULL;
        kern_small_vlm        = false;
        kern_tried            = false;
        kern_ready            = false;
        combine_tp4_kern      = RoceFp32Kernel{};
        combine_tp4_borrowed  = false;
        combine_tp4_va        = 0ULL;
        combine_tp4_hash      = 0ULL;
        combine_tp4_small_vlm = false;
        combine_tp4_tried     = false;
        combine_tp4_ready     = false;
    }
};

} // namespace banz::dsv41

namespace banz::dsv41_weights {
using ::banz::dsv41::SharedLayerBundle;
using ::banz::dsv41::SharedMidAction;
using ::banz::dsv41::SharedMidActionKind;
using ::banz::dsv41::SharedMidFusedCache;
using ::banz::dsv41::SharedMidFusedPlanIndex;
using ::banz::dsv41::kCombineTp4KernelFile;
using ::banz::dsv41::kCombineTp4KernelName;
using ::banz::dsv41::kSharedActOpName;
using ::banz::dsv41::kSharedDownOpName;
using ::banz::dsv41::kSharedMidFusedKernelFile;
using ::banz::dsv41::kSharedMidFusedKernelName;
using ::banz::dsv41::kSharedUpOpName;
using ::banz::dsv41::shared_mid_fused_on;
using ::banz::dsv41::step_shared_overlap_on;
} // namespace banz::dsv41_weights
