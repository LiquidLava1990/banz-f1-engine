// SPDX-License-Identifier: Apache-2.0
#pragma once
// Fused 3-in-1 mHC Pre Stage Driver for DeepSeek V4.1 (`tools/banz_dsv41_mhc_pre_fused.hpp`).
//
// Replaces every consecutive triple:
//   1. `mhc_pre_<stage>_collapse/banz_dsv4_hc_mixes_f32`
//   2. `mhc_pre_<stage>_collapse/mhc_sinkhorn_f32`
//   3. `mhc_pre_<stage>_collapse/banz_dsv4_hc_norm_q32_bf16` (flags == 7)
// on the same layer and stage (`attn` or `ffn`) with ONE in-chain TPC launch of
// `banz_dsv4_mhc_pre_fused_bf16.o` (-160 TPC launches/step across 40 layers x 2 stages,
// zero `mixes`/`ms` HBM round-trips, zero chain breaks, 0-ULP bit-exact parity).
//
// Controls:
//   - BANZ_DSV41_MHC_PRE_FUSED          : "1" (default when unset or != "0") enables fusion; "0" disables.
//   - BANZ_DSV41_MHC_PRE_FUSED_MIN_ROWS : Minimum launch row bucket (uint32, default 1, clamped [1..4096]).
//   - BANZ_DSV41_MHC_PRE_FUSED_MAX_ROWS : Maximum launch row bucket (uint32, default 128, clamped [1..4096]).
//                                         Leaves large prefill buckets (256..2048) free for `hc_mixes_mme`
//                                         unless explicitly raised for A/B testing.

#include "banz_dsv41_roce_fp32.hpp"

#include "banz/dsv41_driver.hpp"
#include "banz/step_executor.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace banz::dsv41 {

inline constexpr const char* kDsv41MhcPreFusedKernelFile = "banz_dsv4_mhc_pre_fused_bf16.o";
inline constexpr const char* kDsv41MhcPreFusedKernelName = "banz_dsv4_mhc_pre_fused_bf16";
inline constexpr uint32_t    kMhcPreFusedDefaultMinRows  = 1u;
inline constexpr uint32_t    kMhcPreFusedDefaultMaxRows  = 128u;
inline constexpr uint32_t    kMhcPreFusedMaxLimitRows    = 4096u;
inline constexpr uint32_t    kMhcPreFusedHcMult          = 4u;
inline constexpr uint32_t    kMhcPreFusedNumMixes        = 24u;

inline bool mhc_pre_fused_on() noexcept {
    const char* v = std::getenv("BANZ_DSV41_MHC_PRE_FUSED");
    return v != nullptr && std::strcmp(v, "1") == 0;
}

inline uint32_t mhc_pre_fused_min_rows() noexcept {
    const char* v = std::getenv("BANZ_DSV41_MHC_PRE_FUSED_MIN_ROWS");
    if (v != nullptr && v[0] >= '0' && v[0] <= '9') {
        char* end = nullptr;
        const unsigned long parsed = std::strtoul(v, &end, 10);
        if (end != v && *end == '\0') {
            if (parsed < 1ul) return 1u;
            if (parsed > kMhcPreFusedMaxLimitRows) return kMhcPreFusedMaxLimitRows;
            return static_cast<uint32_t>(parsed);
        }
    }
    return kMhcPreFusedDefaultMinRows;
}

inline uint32_t mhc_pre_fused_max_rows() noexcept {
    const char* v = std::getenv("BANZ_DSV41_MHC_PRE_FUSED_MAX_ROWS");
    if (v != nullptr && v[0] >= '0' && v[0] <= '9') {
        char* end = nullptr;
        const unsigned long parsed = std::strtoul(v, &end, 10);
        if (end != v && *end == '\0') {
            if (parsed < 1ul) return 1u;
            if (parsed > kMhcPreFusedMaxLimitRows) return kMhcPreFusedMaxLimitRows;
            return static_cast<uint32_t>(parsed);
        }
    }
    return kMhcPreFusedDefaultMaxRows;
}

struct MhcPreFusedEntry {
    int32_t               layer_idx      = -1;
    uint32_t              lead_dispatch  = 0u;
    uint32_t              sink_dispatch  = 0u;
    uint32_t              norm_dispatch  = 0u;
    uint64_t              sig            = 0ULL;
    ::ge::TpcLaunchParams tpc{};
};

struct MhcPreFusedPlanIndex {
    ::ge::DirectScalCard*        dev       = nullptr;
    bool                         attempted = false;
    bool                         usable    = false;
    uint32_t                     rows      = 0u;
    uint32_t                     dim       = 0u;
    uint32_t                     grid_x    = 0u;
    uint32_t                     box_x     = 0u;
    uint64_t                     epoch     = 0ULL;
    std::vector<MhcPreFusedEntry> entries;
    // Indexed by OpDispatchRecord::dispatch_idx:
    //   0 = untouched, 1 = lead op (emit fused kernel), 2 = absorbed op (emit 0 ops in-chain).
    std::vector<uint8_t>         role;
    std::vector<int32_t>         entry_idx;

    uint8_t role_for(const ::banz::OpDispatchRecord& rec) const noexcept {
        return rec.dispatch_idx < role.size() ? role[rec.dispatch_idx] : 0u;
    }

    const MhcPreFusedEntry* entry_for(const ::banz::OpDispatchRecord& rec) const noexcept {
        if (rec.dispatch_idx >= entry_idx.size()) return nullptr;
        const int32_t idx = entry_idx[rec.dispatch_idx];
        return (idx >= 0 && static_cast<size_t>(idx) < entries.size()) ? &entries[static_cast<size_t>(idx)] : nullptr;
    }
};

struct MhcPreFusedCache {
    struct KernelSlot {
        RoceFp32Kernel owned{};
        bool           borrowed  = false;
        bool           tried     = false;
        uint64_t       va        = 0ULL;
        uint64_t       code_hash = 0ULL;
        bool           small_vlm = false;

        bool valid() const noexcept { return va != 0ULL; }
    };

    KernelSlot                                          kern{};
    uint64_t                                            kern_epoch       = 0ULL;
    uint64_t                                            logged_rows_mask = 0ULL;
    std::unordered_map<uint64_t, MhcPreFusedPlanIndex>  plans;

    static void mix_sig(uint64_t& h, uint64_t v) noexcept {
        h ^= v;
        h *= 1099511628211ULL;
    }

    static ::ge::TpcTensorDataType tensor_dtype(const ::ge::BlockTpcTensor& t) noexcept {
        return static_cast<::ge::TpcTensorDataType>(t.tensor_config & 0xFu);
    }

    static uint64_t tensor_va(const ::ge::BlockTpcTensor& t) noexcept {
        return static_cast<uint64_t>(t.base_addr_low) | (static_cast<uint64_t>(t.base_addr_high) << 32u);
    }

    static bool match_mhc_pre_triple(std::string_view op0,
                                     std::string_view op1,
                                     std::string_view op2) noexcept {
        static constexpr std::string_view kAttnMix  = "mhc_pre_attn_collapse/banz_dsv4_hc_mixes_f32";
        static constexpr std::string_view kAttnSink = "mhc_pre_attn_collapse/mhc_sinkhorn_f32";
        static constexpr std::string_view kAttnNorm = "mhc_pre_attn_collapse/banz_dsv4_hc_norm_q32_bf16";
        static constexpr std::string_view kFfnMix   = "mhc_pre_ffn_collapse/banz_dsv4_hc_mixes_f32";
        static constexpr std::string_view kFfnSink  = "mhc_pre_ffn_collapse/mhc_sinkhorn_f32";
        static constexpr std::string_view kFfnNorm  = "mhc_pre_ffn_collapse/banz_dsv4_hc_norm_q32_bf16";
        return (op0 == kAttnMix && op1 == kAttnSink && op2 == kAttnNorm) ||
               (op0 == kFfnMix && op1 == kFfnSink && op2 == kFfnNorm);
    }

    static uint64_t compute_entry_sig(const ::ge::TpcLaunchParams& p) noexcept {
        uint64_t h = 0x4D48435052454655ULL; // "MHCPREFU"
        mix_sig(h, p.kernel_text_hbm_va);
        mix_sig(h, p.code_hash);
        mix_sig(h, p.small_vlm ? 1ULL : 0ULL);
        for (uint32_t g : p.grid_size) mix_sig(h, g);
        for (uint32_t b : p.box_size) mix_sig(h, b);
        for (const auto& t : p.tensors) {
            mix_sig(h, tensor_va(t));
            mix_sig(h, t.tensor_config);
            mix_sig(h, (uint64_t(t.dim_0_size) << 32u) | uint64_t(t.dim_1_size));
            mix_sig(h, (uint64_t(t.dim_2_size) << 32u) | uint64_t(t.dim_1_stride));
        }
        for (uint32_t s : p.srfs) mix_sig(h, s);
        return h;
    }

    bool ensure_kernel(::ge::DirectScalCard& dev,
                       RankDriver& d,
                       const std::string& elfs_dir,
                       std::string* err = nullptr) {
        const uint64_t cur_epoch = dev.kernel_epoch();
        if (kern_epoch != 0ULL && kern_epoch != cur_epoch) {
            if (dev.is_open() && !kern.borrowed && kern.owned.text_alloc.valid()) {
                dev.free_hbm(kern.owned.text_alloc);
            }
            kern       = KernelSlot{};
            kern_epoch = 0ULL;
            plans.clear();
        }
        if (kern.valid()) return true;
        if (kern.tried) return false;
        kern.tried = true;

        if (const ::ge::TpcKernelSlot* slot = d.executor().tpc_registry().find(kDsv41MhcPreFusedKernelName);
            slot != nullptr && slot->loaded && slot->hbm_va != 0ULL) {
            kern.borrowed  = true;
            kern.va        = slot->hbm_va;
            kern.code_hash = slot->code_hash != 0ULL ? slot->code_hash : slot->fnv1a_hash;
            kern.small_vlm = slot->image.small_vlm;
            kern_epoch     = cur_epoch;
            return true;
        }

        std::string load_err;
        if (!load_roce_kernel_file(dev, elfs_dir, kDsv41MhcPreFusedKernelFile, kern.owned, load_err)) {
            if (err != nullptr) *err = std::string("mhc_pre_fused: ") + load_err;
            return false;
        }
        kern.borrowed  = false;
        kern.va        = kern.owned.dev_va();
        kern.code_hash = kern.owned.code_hash;
        kern.small_vlm = kern.owned.small_vlm;
        kern_epoch     = cur_epoch;
        return true;
    }

    MhcPreFusedPlanIndex* plan_for(::ge::DirectScalCard& dev,
                                   RankDriver& d,
                                   uint64_t arena,
                                   const ::banz::LiveStepBuffers& bufs,
                                   const std::string& elfs_dir,
                                   uint32_t rank) {
        if (!mhc_pre_fused_on() || !dev.is_open() || !bufs.tpc_params_cb) return nullptr;
        if (d.graph().options().dspark_graph != ::ge::DsparkGraph::Backbone) return nullptr;

        const uint32_t rows = d.rows();
        const uint32_t min_rows = mhc_pre_fused_min_rows();
        const uint32_t max_rows = mhc_pre_fused_max_rows();
        if (rows == 0u || rows < min_rows || rows > max_rows) return nullptr;

        std::string warn_err;
        if (!ensure_kernel(dev, d, elfs_dir, &warn_err)) {
            if (rank == 0u && !warn_err.empty()) {
                std::fprintf(stderr, "[WARN] dsv41 mhc_pre_fused: %s (falling back to 3-op mhc_pre)\n",
                             warn_err.c_str());
            }
            return nullptr;
        }

        uint64_t pkey = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(&d));
        mix_sig(pkey, arena);
        const uint64_t cur_epoch = dev.kernel_epoch();

        auto& pi = plans[pkey];
        if (pi.attempted && pi.epoch == cur_epoch && pi.rows == rows) {
            return pi.usable ? &pi : nullptr;
        }

        pi           = MhcPreFusedPlanIndex{};
        pi.dev       = &dev;
        pi.attempted = true;
        pi.rows      = rows;
        pi.epoch     = cur_epoch;

        const auto& ops = d.trace().ops;
        if (ops.size() < 3u) return nullptr;

        uint32_t max_dispatch = 0u;
        for (const auto& op : ops) {
            if (op.dispatch_idx > max_dispatch) max_dispatch = op.dispatch_idx;
        }
        pi.role.assign(static_cast<size_t>(max_dispatch) + 1u, 0u);
        pi.entry_idx.assign(static_cast<size_t>(max_dispatch) + 1u, -1);

        const uint32_t hw_tpc = dev.chain_num_tpc();
        const uint32_t n_tpc  = (hw_tpc > 0u && hw_tpc <= ::banz::kG2DefaultTpcCores)
                                    ? hw_tpc
                                    : ::banz::kG2DefaultTpcCores;
        const uint32_t grid_x = rows;
        const uint32_t box_x  = std::max<uint32_t>(1u, (rows + n_tpc - 1u) / n_tpc);

        auto op_blocked = [&](const ::banz::OpDispatchRecord& rec) -> bool {
            if (bufs.op_hooks.skip && bufs.op_hooks.skip(rec)) return true;
            if (bufs.op_hooks.sync_after && bufs.op_hooks.sync_after(rec)) return true;
            if (bufs.op_hooks.async_after && bufs.op_hooks.async_after(rec)) return true;
            return false;
        };

        uint32_t model_dim = 0u;
        for (size_t i = 0u; i + 2u < ops.size();) {
            const ::banz::OpDispatchRecord& op0 = ops[i];
            const ::banz::OpDispatchRecord& op1 = ops[i + 1u];
            const ::banz::OpDispatchRecord& op2 = ops[i + 2u];
            if (op0.op_kind != ::banz::StepOpKind::TPC ||
                op1.op_kind != ::banz::StepOpKind::TPC ||
                op2.op_kind != ::banz::StepOpKind::TPC ||
                op0.layer_idx < 0 ||
                op0.layer_idx != op1.layer_idx ||
                op0.layer_idx != op2.layer_idx ||
                op0.rows != rows || op1.rows != rows || op2.rows != rows ||
                !match_mhc_pre_triple(op0.op_name, op1.op_name, op2.op_name) ||
                op_blocked(op0) || op_blocked(op1) || op_blocked(op2)) {
                ++i;
                continue;
            }

            ::ge::TpcLaunchParams p_mix{};
            ::ge::TpcLaunchParams p_sink{};
            ::ge::TpcLaunchParams p_norm{};
            p_mix.kernel_text_hbm_va  = kern.va;
            p_sink.kernel_text_hbm_va = kern.va;
            p_norm.kernel_text_hbm_va = kern.va;
            std::string berr;
            if (!bufs.tpc_params_cb(op0, p_mix, &berr) ||
                !bufs.tpc_params_cb(op1, p_sink, &berr) ||
                !bufs.tpc_params_cb(op2, p_norm, &berr)) {
                i += 3u;
                continue;
            }

            // Fail-closed tensor count, dtype, shape, VA, and SRF contract verification.
            if (p_mix.tensors.size() < 4u || p_sink.tensors.size() < 7u || p_norm.tensors.size() < 5u ||
                p_mix.srfs.empty() || p_sink.srfs.size() < 5u || p_norm.srfs.size() < 2u) {
                i += 3u;
                continue;
            }
            const uint32_t mix_flags  = p_mix.srfs[0];
            const int32_t  sink_iters = static_cast<int32_t>(p_sink.srfs[4]);
            const uint32_t norm_flags = p_norm.srfs[1];
            if ((mix_flags & 1u) == 0u || sink_iters < 1 || norm_flags != 7u) {
                i += 3u;
                continue;
            }

            const auto& t_mix_x   = p_mix.tensors[0];
            const auto& t_fn      = p_mix.tensors[1];
            const auto& t_mix_out = p_mix.tensors[2];
            const auto& t_ms_out  = p_mix.tensors[3];

            const auto& t_sk_mix  = p_sink.tensors[0];
            const auto& t_sk_ms   = p_sink.tensors[1];
            const auto& t_scale   = p_sink.tensors[2];
            const auto& t_base    = p_sink.tensors[3];
            const auto& t_pre_out = p_sink.tensors[4];
            const auto& t_pst_out = p_sink.tensors[5];
            const auto& t_cmb_out = p_sink.tensors[6];

            const auto& t_x       = p_norm.tensors[0];
            const auto& t_pre_in  = p_norm.tensors[1];
            const auto& t_weight  = p_norm.tensors[2];
            const auto& t_out     = p_norm.tensors[3];
            const auto& t_out_q   = p_norm.tensors[4];

            const uint32_t dim   = t_x.dim_0_size;
            const uint32_t width = kMhcPreFusedHcMult * dim;
            const bool dtypes_ok =
                tensor_dtype(t_x) == ::ge::kTpcDtBf16 &&
                tensor_dtype(t_mix_x) == ::ge::kTpcDtBf16 &&
                tensor_dtype(t_fn) == ::ge::kTpcDtFp32 &&
                tensor_dtype(t_mix_out) == ::ge::kTpcDtFp32 &&
                tensor_dtype(t_ms_out) == ::ge::kTpcDtFp32 &&
                tensor_dtype(t_sk_mix) == ::ge::kTpcDtFp32 &&
                tensor_dtype(t_sk_ms) == ::ge::kTpcDtFp32 &&
                tensor_dtype(t_scale) == ::ge::kTpcDtFp32 &&
                tensor_dtype(t_base) == ::ge::kTpcDtFp32 &&
                tensor_dtype(t_pre_in) == ::ge::kTpcDtFp32 &&
                tensor_dtype(t_weight) == ::ge::kTpcDtBf16 &&
                tensor_dtype(t_pre_out) == ::ge::kTpcDtFp32 &&
                tensor_dtype(t_pst_out) == ::ge::kTpcDtFp32 &&
                tensor_dtype(t_cmb_out) == ::ge::kTpcDtFp32 &&
                tensor_dtype(t_out) == ::ge::kTpcDtBf16 &&
                tensor_dtype(t_out_q) == ::ge::kTpcDtBf16;

            const bool shapes_ok =
                dim > 0u && (dim % 128u) == 0u &&
                t_x.dim_1_size == kMhcPreFusedHcMult && t_x.dim_2_size == rows &&
                t_mix_x.dim_0_size == width && t_mix_x.dim_1_size == rows &&
                t_fn.dim_0_size == width && t_fn.dim_1_size == kMhcPreFusedNumMixes &&
                t_mix_out.dim_0_size == rows && t_mix_out.dim_1_size == kMhcPreFusedNumMixes &&
                t_ms_out.dim_0_size == rows &&
                t_sk_mix.dim_0_size == rows && t_sk_mix.dim_1_size == kMhcPreFusedNumMixes &&
                t_sk_ms.dim_0_size == rows &&
                t_scale.dim_0_size >= 3u && t_base.dim_0_size >= kMhcPreFusedNumMixes &&
                t_pre_in.dim_0_size == rows && t_pre_in.dim_1_size == kMhcPreFusedHcMult &&
                t_weight.dim_0_size == dim &&
                t_pre_out.dim_0_size == rows && t_pre_out.dim_1_size == kMhcPreFusedHcMult &&
                t_pst_out.dim_0_size == rows && t_pst_out.dim_1_size == kMhcPreFusedHcMult &&
                t_cmb_out.dim_0_size == rows && t_cmb_out.dim_1_size == 16u &&
                t_out.dim_0_size == dim && t_out.dim_1_size == rows &&
                t_out_q.dim_0_size == dim && t_out_q.dim_1_size == rows;

            const uint64_t x_va       = tensor_va(t_x);
            const uint64_t pre_in_va  = tensor_va(t_pre_in);
            const uint64_t pre_out_va = tensor_va(t_pre_out);
            const bool vas_ok =
                x_va != 0ULL && x_va == tensor_va(t_mix_x) &&
                tensor_va(t_fn) != 0ULL &&
                tensor_va(t_mix_out) != 0ULL && tensor_va(t_mix_out) == tensor_va(t_sk_mix) &&
                tensor_va(t_ms_out) != 0ULL && tensor_va(t_ms_out) == tensor_va(t_sk_ms) &&
                tensor_va(t_scale) != 0ULL && tensor_va(t_base) != 0ULL &&
                pre_in_va != 0ULL && pre_out_va != 0ULL && pre_in_va != pre_out_va &&
                tensor_va(t_weight) != 0ULL &&
                tensor_va(t_pst_out) != 0ULL && tensor_va(t_cmb_out) != 0ULL &&
                tensor_va(t_out) != 0ULL && tensor_va(t_out_q) != 0ULL;

            if (!dtypes_ok || !shapes_ok || !vas_ok) {
                i += 3u;
                continue;
            }

            MhcPreFusedEntry entry{};
            entry.layer_idx     = op0.layer_idx;
            entry.lead_dispatch = op0.dispatch_idx;
            entry.sink_dispatch = op1.dispatch_idx;
            entry.norm_dispatch = op2.dispatch_idx;

            ::ge::TpcLaunchParams& tp = entry.tpc;
            tp.kernel_text_hbm_va = kern.va;
            tp.code_hash          = kern.code_hash;
            tp.small_vlm          = kern.small_vlm;
            tp.grid_size[0]       = grid_x;
            tp.grid_size[1]       = 1u;
            tp.grid_size[2]       = 1u;
            tp.box_size[0]        = box_x;
            tp.box_size[1]        = 1u;
            tp.box_size[2]        = 1u;
            tp.tensors.reserve(11u);
            tp.tensors.push_back(t_x);       // 0: x        BF16 [D, 4, T]
            tp.tensors.push_back(t_fn);      // 1: fn       F32  [4*D, 24]
            tp.tensors.push_back(t_scale);   // 2: scale    F32  [3]
            tp.tensors.push_back(t_base);    // 3: base     F32  [24]
            tp.tensors.push_back(t_pre_in);  // 4: pre_in   F32  [T, 4]
            tp.tensors.push_back(t_weight);  // 5: weight   BF16 [D]
            tp.tensors.push_back(t_pre_out); // 6: pre_out  F32  [T, 4]
            tp.tensors.push_back(t_pst_out); // 7: post_out F32  [T, 4]
            tp.tensors.push_back(t_cmb_out); // 8: comb_out F32  [T, 16]
            tp.tensors.push_back(t_out);     // 9: out      BF16 [D, T]
            tp.tensors.push_back(t_out_q);   // 10: out_q   BF16 [D, T]
            tp.srfs = {
                p_sink.srfs[0], // rms_eps
                p_sink.srfs[1], // hc_pre_eps
                p_sink.srfs[2], // hc_sinkhorn_eps
                p_sink.srfs[3], // post_mult
                p_sink.srfs[4], // sinkhorn_iters
                p_norm.srfs[0], // norm_eps
                norm_flags,     // flags (7)
            };
            entry.sig = compute_entry_sig(tp);

            const int32_t idx = static_cast<int32_t>(pi.entries.size());
            pi.entries.push_back(std::move(entry));
            pi.role[op0.dispatch_idx]      = 1u;
            pi.entry_idx[op0.dispatch_idx] = idx;
            pi.role[op1.dispatch_idx]      = 2u;
            pi.role[op2.dispatch_idx]      = 2u;
            model_dim                      = dim;
            i += 3u;
        }

        pi.dim    = model_dim;
        pi.grid_x = grid_x;
        pi.box_x  = box_x;
        pi.usable = !pi.entries.empty();

        const uint64_t row_bit = (rows < 64u) ? (1ULL << rows) : (1ULL << 63u);
        if (pi.usable && (logged_rows_mask & row_bit) == 0ULL && rank == 0u) {
            logged_rows_mask |= row_bit;
            std::fprintf(stderr,
                         "[INFO] dsv41 mhc_pre_fused: active on %zu stages (-%zu TPC launches/step, "
                         "rows=%u dim=%u grid=%u box=%u min_rows=%u max_rows=%u)\n",
                         pi.entries.size(), pi.entries.size() * 2u, rows, model_dim,
                         grid_x, box_x, min_rows, max_rows);
        }
        return pi.usable ? &pi : nullptr;
    }

    // Installs zero-chain-break inline expansion hooks (`expand_pred`/`expand_fn`) plus non-chained /
    // profiling fallback (`replace_pred`/`replace_fn`). Preserves any previously installed hooks.
    void install_hooks(::banz::LiveStepBuffers& bufs,
                       const MhcPreFusedPlanIndex& pi,
                       ::banz::StepOpHooks& saved_hooks,
                       bool& wrapped_hooks) const {
        if (!pi.usable || pi.dev == nullptr || !pi.dev->is_open()) return;
        if (!wrapped_hooks) {
            saved_hooks   = bufs.op_hooks;
            wrapped_hooks = true;
        }

        const MhcPreFusedPlanIndex* pi_ptr = &pi;
        auto orig_ep = std::move(bufs.op_hooks.expand_pred);
        auto orig_ef = std::move(bufs.op_hooks.expand_fn);
        auto orig_rp = std::move(bufs.op_hooks.replace_pred);
        auto orig_rf = std::move(bufs.op_hooks.replace_fn);

        bufs.op_hooks.expand_pred = [pi_ptr, orig_ep](const ::banz::OpDispatchRecord& rec) -> bool {
            if (orig_ep && orig_ep(rec)) return true;
            return pi_ptr->role_for(rec) != 0u;
        };

        bufs.op_hooks.expand_fn = [pi_ptr, orig_ep = std::move(orig_ep), orig_ef = std::move(orig_ef)](
                                      const ::banz::OpDispatchRecord& rec,
                                      uint8_t prev_group,
                                      std::vector<::ge::MmeDescriptorTemplate>& owned_tmpls,
                                      std::vector<::ge::ChainOpSpec>& out_ops,
                                      uint64_t& seg_sig,
                                      uint8_t& out_last_group,
                                      std::string* e) -> bool {
            if (orig_ep && orig_ef && orig_ep(rec)) {
                return orig_ef(rec, prev_group, owned_tmpls, out_ops, seg_sig, out_last_group, e);
            }
            const uint8_t role = pi_ptr->role_for(rec);
            if (role == 1u) {
                const MhcPreFusedEntry* entry = pi_ptr->entry_for(rec);
                if (entry == nullptr) {
                    if (e != nullptr) *e = "mhc_pre_fused: missing fused entry for " + rec.op_name;
                    return false;
                }
                ::ge::ChainBarrierMode entry_wait = ::ge::ChainBarrierMode::kNone;
                if (prev_group == ::ge::kScalGroupMme) {
                    entry_wait = ::ge::ChainBarrierMode::kWaitMme;
                } else if (prev_group == ::ge::kScalGroupTpc) {
                    entry_wait = ::ge::ChainBarrierMode::kWaitTpc;
                } else if (prev_group != 0xFFu) {
                    entry_wait = ::ge::ChainBarrierMode::kWaitAll;
                }
                ::ge::ChainOpSpec cop{};
                cop.engine_group = ::ge::kScalGroupTpc;
                cop.wait_before  = entry_wait;
                cop.signal_after = true;
                cop.tpc          = entry->tpc;
                out_ops.push_back(std::move(cop));
                out_last_group = ::ge::kScalGroupTpc;
                mix_sig(seg_sig, entry->sig);
                mix_sig(seg_sig, (uint64_t(static_cast<uint8_t>(entry_wait)) << 8u) | uint64_t(prev_group));
                return true;
            }
            if (role == 2u) {
                // Absorbed into the fused lead op without breaking the enclosing PreparedChain.
                out_last_group = prev_group;
                mix_sig(seg_sig, 0x4D48435046534B50ULL ^ uint64_t(rec.dispatch_idx));
                return true;
            }
            if (e != nullptr) *e = "mhc_pre_fused: unexpected op in expand_fn: " + rec.op_name;
            return false;
        };

        bufs.op_hooks.replace_pred = [pi_ptr, orig_rp](const ::banz::OpDispatchRecord& rec) -> bool {
            if (orig_rp && orig_rp(rec)) return true;
            return pi_ptr->role_for(rec) != 0u;
        };

        bufs.op_hooks.replace_fn = [pi_ptr, orig_rp = std::move(orig_rp), orig_rf = std::move(orig_rf)](
                                       const ::banz::OpDispatchRecord& rec, std::string* e) -> bool {
            if (orig_rp && orig_rf && orig_rp(rec)) {
                return orig_rf(rec, e);
            }
            const uint8_t role = pi_ptr->role_for(rec);
            if (role == 1u) {
                const MhcPreFusedEntry* entry = pi_ptr->entry_for(rec);
                if (entry == nullptr) {
                    if (e != nullptr) *e = "mhc_pre_fused: missing fused entry for " + rec.op_name;
                    return false;
                }
                return pi_ptr->dev->launch_tpc_sync(entry->tpc, nullptr, e);
            }
            if (role == 2u) {
                return true;
            }
            if (e != nullptr) *e = "mhc_pre_fused: unexpected op in replace_fn: " + rec.op_name;
            return false;
        };
    }

    void install_hooks(::ge::DirectScalCard& dev,
                       ::banz::LiveStepBuffers& bufs,
                       const MhcPreFusedPlanIndex& pi,
                       ::banz::StepOpHooks& saved_hooks,
                       bool& wrapped_hooks) const {
        (void)dev;
        install_hooks(bufs, pi, saved_hooks, wrapped_hooks);
    }

    void clear(::ge::DirectScalCard& dev) noexcept {
        plans.clear();
        if (dev.is_open() && !kern.borrowed && kern.owned.text_alloc.valid()) {
            dev.free_hbm(kern.owned.text_alloc);
        }
        kern             = KernelSlot{};
        kern_epoch       = 0ULL;
        logged_rows_mask = 0ULL;
    }
};

} // namespace banz::dsv41

namespace banz::dsv41_weights {
using ::banz::dsv41::MhcPreFusedCache;
using ::banz::dsv41::MhcPreFusedEntry;
using ::banz::dsv41::MhcPreFusedPlanIndex;
using ::banz::dsv41::kDsv41MhcPreFusedKernelFile;
using ::banz::dsv41::kDsv41MhcPreFusedKernelName;
using ::banz::dsv41::kMhcPreFusedDefaultMaxRows;
using ::banz::dsv41::kMhcPreFusedDefaultMinRows;
using ::banz::dsv41::kMhcPreFusedHcMult;
using ::banz::dsv41::kMhcPreFusedMaxLimitRows;
using ::banz::dsv41::kMhcPreFusedNumMixes;
using ::banz::dsv41::mhc_pre_fused_max_rows;
using ::banz::dsv41::mhc_pre_fused_min_rows;
using ::banz::dsv41::mhc_pre_fused_on;
} // namespace banz::dsv41_weights
