// SPDX-License-Identifier: Apache-2.0
#pragma once
// Fused DeepSeek V4.1 KV Prep + Inverse-RoPE-Quant Hook (`tools/banz_dsv41_kv_prep_fused.hpp`).
//
// Controls:
//   - BANZ_DSV41_KV_PREP_FUSED=1 (default ON; set "0" to opt out):
//       1. Mode 0: Fuses (mla_kv_norm, mla_kv_rope, mla_kv_act_quant) -> 1 in-chain launch of
//          `banz_dsv4_kv_prep_fused_bf16` (40x/step -> -80 TPC launches/step, 3x less HBM traffic).
//       2. Mode 1: Fuses (attn_o_rope_inverse, attn_o_act_quant) -> 1 in-chain launch of
//          `banz_dsv4_kv_prep_fused_bf16` (40x/step -> -40 TPC launches/step, eliminates 1 full
//          [512, 16, rows] BF16 read+write per layer = 1.28 GB/chunk at rows=2048).
//
// Zero chain breaks: primary ops expand inline to 1 TPC ChainOpSpec and absorbed ops expand inline
// to 0 ChainOpSpecs via `StepOpHooks::expand_pred`/`expand_fn` (leaving `StepOpHooks::skip` untouched
// so enclosing StepExecutor chain segments never split). Also installs a matching `replace_pred`/
// `replace_fn` fallback for non-chained/profiled execution (`BANZ_STEP_PROFILE_OPS=1`).
// Strict fail-closed validation per layer: any tensor/dtype/stride/SRF mismatch leaves that layer
// completely untouched.

#include "banz_dsv41_roce_fp32.hpp"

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

inline constexpr const char* kKvPrepFusedKernelFile = "banz_dsv4_kv_prep_fused_bf16.o";
inline constexpr const char* kKvPrepFusedKernelName = "banz_dsv4_kv_prep_fused_bf16";
inline constexpr const char* kKvPrepNormOpName      = "mla_kv_norm";
inline constexpr const char* kKvPrepRopeOpName      = "mla_kv_rope";
inline constexpr const char* kKvPrepQuantOpName     = "mla_kv_act_quant";
inline constexpr const char* kAttnORopeInvOpName    = "attn_o_rope_inverse";
inline constexpr const char* kAttnOQuantOpName      = "attn_o_act_quant";

inline bool kv_prep_fused_on() noexcept {
    const char* v = std::getenv("BANZ_DSV41_KV_PREP_FUSED");
    return v == nullptr || std::strcmp(v, "0") != 0;
}

enum class KvPrepActionKind : uint8_t {
    kNone = 0u,
    kMode0Emit,
    kMode1Emit,
    kAbsorb,
};

struct KvPrepAction {
    KvPrepActionKind      kind         = KvPrepActionKind::kNone;
    int32_t               layer_idx    = -1;
    uint64_t              op_name_hash = 0ULL;
    uint64_t              sig          = 0ULL;
    ::ge::TpcLaunchParams params{};
};

struct KvPrepFusedPlanIndex {
    bool                      attempted    = false;
    bool                      usable       = false;
    uint64_t                  epoch        = 0ULL;
    uint32_t                  rows         = 0u;
    uint32_t                  mode0_layers = 0u;
    uint32_t                  mode1_layers = 0u;
    ::ge::DirectScalCard*     dev          = nullptr;
    std::vector<KvPrepAction> actions;
};

namespace kv_prep_detail {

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

inline bool same_block_layout(const ::ge::BlockTpcTensor& a, const ::ge::BlockTpcTensor& b) noexcept {
    return block_va(a) == block_va(b) &&
           block_dtype(a) == block_dtype(b) &&
           a.dim_0_size == b.dim_0_size && a.dim_0_stride == b.dim_0_stride &&
           a.dim_1_size == b.dim_1_size && a.dim_1_stride == b.dim_1_stride &&
           a.dim_2_size == b.dim_2_size && a.dim_2_stride == b.dim_2_stride &&
           a.dim_3_size == b.dim_3_size && a.dim_3_stride == b.dim_3_stride &&
           a.dim_4_size == b.dim_4_size && a.dim_4_stride == b.dim_4_stride;
}

inline bool is_dense_1d_or_2d(const ::ge::BlockTpcTensor& t, uint32_t d0, uint32_t d1) noexcept {
    if (t.dim_0_size != d0 || t.dim_1_size != d1) return false;
    if (t.dim_2_size > 1u || t.dim_3_size > 1u || t.dim_4_size > 1u) return false;
    if (t.dim_0_stride != 1u) return false;
    if (d1 > 1u && t.dim_1_stride != d0) return false;
    return true;
}

inline bool is_dense_3d(const ::ge::BlockTpcTensor& t, uint32_t d0, uint32_t d1, uint32_t d2) noexcept {
    if (t.dim_0_size != d0 || t.dim_1_size != d1 || t.dim_2_size != d2) return false;
    if (t.dim_3_size > 1u || t.dim_4_size > 1u) return false;
    if (t.dim_0_stride != 1u) return false;
    if (d1 > 1u && t.dim_1_stride != d0) return false;
    if (d2 > 1u && t.dim_2_stride != d0 * d1) return false;
    return true;
}

inline bool is_dense_4d(const ::ge::BlockTpcTensor& t, uint32_t d0, uint32_t d1, uint32_t d2, uint32_t d3) noexcept {
    if (t.dim_0_size != d0 || t.dim_1_size != d1 || t.dim_2_size != d2 || t.dim_3_size != d3) return false;
    if (t.dim_4_size > 1u) return false;
    if (t.dim_0_stride != 1u) return false;
    if (d1 > 1u && t.dim_1_stride != d0) return false;
    if (d2 > 1u && t.dim_2_stride != d0 * d1) return false;
    if (d3 > 1u && t.dim_3_stride != d0 * d1 * d2) return false;
    return true;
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
        h = mix_u64(h, (static_cast<uint64_t>(t.dim_2_size) << 32u) | static_cast<uint64_t>(t.dim_2_stride));
        h = mix_u64(h, (static_cast<uint64_t>(t.dim_3_size) << 32u) | static_cast<uint64_t>(t.dim_3_stride));
    }
    h = mix_u64(h, static_cast<uint64_t>(p.srfs.size()));
    for (uint32_t s : p.srfs) {
        h = mix_u64(h, static_cast<uint64_t>(s));
    }
    return h;
}

inline const KvPrepAction* find_action(const KvPrepFusedPlanIndex& pi, const ::banz::OpDispatchRecord& rec) noexcept {
    if (rec.dispatch_idx >= pi.actions.size()) return nullptr;
    const KvPrepAction& act = pi.actions[rec.dispatch_idx];
    if (act.kind == KvPrepActionKind::kNone) return nullptr;
    if (act.layer_idx != rec.layer_idx) return nullptr;
    if (act.op_name_hash != hash_str(rec.op_name)) return nullptr;
    return &act;
}

inline ::ge::ChainBarrierMode wait_for_prev_group(uint8_t prev_group) noexcept {
    if (prev_group == ::ge::kScalGroupMme) return ::ge::ChainBarrierMode::kWaitMme;
    if (prev_group == ::ge::kScalGroupTpc) return ::ge::ChainBarrierMode::kWaitTpc;
    if (prev_group != 0xFFu) return ::ge::ChainBarrierMode::kWaitAll;
    return ::ge::ChainBarrierMode::kNone;
}

// Verifies no intervening op strictly between `pos_norm` and `pos_rope` reads or writes the `kv`
// buffer written by `mla_kv_norm` (used when index-source overlap defers `mla_kv_rope` +
// `mla_kv_act_quant` after `idx_score` inside the same layer).
inline bool split_kv_triple_safe(const act::ActivationPlan& aplan,
                                 size_t pos_norm,
                                 size_t pos_rope,
                                 size_t pos_q) noexcept {
    if (pos_norm + 1u == pos_rope && pos_rope + 1u == pos_q) return true;
    if (pos_norm >= pos_rope || pos_rope >= pos_q) return false;
    if (pos_q >= aplan.records.size()) return false;

    auto find_buf_idx = [&](size_t pos, std::string_view param) -> int32_t {
        for (const act::ParamBinding& pb : aplan.records[pos].params) {
            if (pb.param == param &&
                (pb.role == act::Role::In || pb.role == act::Role::Out || pb.role == act::Role::InOut)) {
                return static_cast<int32_t>(pb.buffer);
            }
        }
        return -1;
    };

    const int32_t kv_buf = find_buf_idx(pos_norm, "out");
    if (kv_buf < 0) return false;
    if (find_buf_idx(pos_rope, "input") != kv_buf || find_buf_idx(pos_rope, "output") != kv_buf) return false;
    if (find_buf_idx(pos_q, "input") != kv_buf || find_buf_idx(pos_q, "output") != kv_buf) return false;

    const uint32_t kv_u = static_cast<uint32_t>(kv_buf);
    for (size_t k = pos_norm + 1u; k < pos_q; ++k) {
        if (k == pos_rope) continue;
        for (const act::ParamBinding& pb : aplan.records[k].params) {
            if (pb.role == act::Role::Weight || pb.role == act::Role::External) continue;
            if (pb.buffer == kv_u) return false;
        }
    }
    return true;
}

} // namespace kv_prep_detail

struct KvPrepFusedCache {
    RoceFp32Kernel kern{};
    bool           kern_borrowed = false;
    uint64_t       kern_va       = 0ULL;
    uint64_t       kern_hash     = 0ULL;
    bool           kern_small_vlm = false;
    bool           kern_tried    = false;
    bool           kern_ready    = false;

    uint64_t                                          logged_rows_mask = 0ULL;
    std::unordered_map<uint64_t, KvPrepFusedPlanIndex> plans;

    bool ensure_kernel(::ge::DirectScalCard& dev,
                       RankDriver& d,
                       const std::string& elfs_dir,
                       std::string* err = nullptr) {
        if (kern_ready && kern_va != 0ULL) return true;
        if (kern_tried) return false;
        kern_tried = true;

        if (const ::ge::TpcKernelSlot* slot = d.registry().find(kKvPrepFusedKernelName);
            slot != nullptr && slot->loaded && slot->hbm_va != 0ULL) {
            kern_borrowed  = true;
            kern_va        = slot->hbm_va;
            kern_hash      = (slot->code_hash != 0ULL) ? slot->code_hash : slot->fnv1a_hash;
            kern_small_vlm = slot->image.small_vlm;
            kern_ready     = true;
            return true;
        }

        std::string lerr;
        if (!load_roce_kernel_file(dev, elfs_dir, kKvPrepFusedKernelFile, kern, lerr)) {
            if (err != nullptr) *err = std::string("kv_prep_fused: ") + lerr;
            return false;
        }
        kern_borrowed  = false;
        kern_va        = kern.dev_va();
        kern_hash      = kern.code_hash;
        kern_small_vlm = kern.small_vlm;
        kern_ready     = true;
        return true;
    }

    // Builds (or retrieves cached) fused plan index for one (driver, arena, bind_key, rows) tuple.
    // Returns nullptr if disabled, ELF unavailable, or zero valid layers matched (fail-closed).
    KvPrepFusedPlanIndex* plan_for(::ge::DirectScalCard& dev,
                                   RankDriver& d,
                                   uint64_t arena,
                                   const LiveStepBuffers& bufs,
                                   const std::string& elfs_dir,
                                   uint32_t rank) {
        if (!kv_prep_fused_on()) return nullptr;
        if (!dev.is_open() || !dev.has_qman_chain_sync() || !bufs.tpc_params_cb) return nullptr;
        if (d.traces_batch_diff()) return nullptr;

        const uint32_t rows = d.rows();
        if (rows == 0u) return nullptr;

        uint64_t key = 14695981039346656037ULL;
        key = kv_prep_detail::mix_u64(key, static_cast<uint64_t>(reinterpret_cast<uintptr_t>(&d)));
        key = kv_prep_detail::mix_u64(key, arena);
        key = kv_prep_detail::mix_u64(key, bufs.tpc_bind_key);
        key = kv_prep_detail::mix_u64(key, static_cast<uint64_t>(rows));
        key = kv_prep_detail::mix_u64(key, static_cast<uint64_t>(rank));

        KvPrepFusedPlanIndex& pi = plans[key];
        const uint64_t pre_epoch = dev.kernel_epoch();
        if (pi.attempted && pi.epoch == pre_epoch) {
            return pi.usable ? &pi : nullptr;
        }

        pi           = KvPrepFusedPlanIndex{};
        pi.attempted = true;
        pi.epoch     = pre_epoch;
        pi.rows      = rows;
        pi.dev       = &dev;

        std::string warn_err;
        if (!ensure_kernel(dev, d, elfs_dir, &warn_err)) {
            if (rank == 0u && !warn_err.empty()) {
                std::fprintf(stderr, "[WARN] %s (leaving KV prep & inverse RoPE unfused)\n", warn_err.c_str());
            }
            return nullptr;
        }
        pi.epoch = dev.kernel_epoch();

        const auto& ops   = d.trace().ops;
        const auto& aplan = d.activation_plan();
        if (ops.empty()) return nullptr;

        uint32_t max_didx = 0u;
        for (const OpDispatchRecord& op : ops) {
            max_didx = std::max(max_didx, op.dispatch_idx);
        }
        pi.actions.resize(static_cast<size_t>(max_didx) + 1u);

        auto try_bind = [&](const OpDispatchRecord& rec, ::ge::TpcLaunchParams& out) -> bool {
            out = ::ge::TpcLaunchParams{};
            out.kernel_text_hbm_va = kern_va;
            std::string berr;
            return bufs.tpc_params_cb(rec, out, &berr);
        };

        // Pass 1: Mode 0 — (mla_kv_norm, mla_kv_rope, mla_kv_act_quant) per layer.
        // Handles both consecutive triples (window / MTP layers) and split index-source layers
        // when activation-plan liveness proves zero intervening reads/writes on the `kv` buffer.
        for (size_t i = 0u; i < ops.size(); ++i) {
            const OpDispatchRecord& r_norm = ops[i];
            if (r_norm.op_kind != StepOpKind::TPC || r_norm.layer_idx < 0 || r_norm.op_name != kKvPrepNormOpName) {
                continue;
            }
            const int32_t lid = r_norm.layer_idx;
            size_t pos_rope = ops.size();
            size_t pos_q    = ops.size();
            if (i + 2u < ops.size() &&
                ops[i + 1u].layer_idx == lid && ops[i + 1u].op_kind == StepOpKind::TPC &&
                ops[i + 1u].op_name == kKvPrepRopeOpName &&
                ops[i + 2u].layer_idx == lid && ops[i + 2u].op_kind == StepOpKind::TPC &&
                ops[i + 2u].op_name == kKvPrepQuantOpName) {
                pos_rope = i + 1u;
                pos_q    = i + 2u;
            } else {
                for (size_t j = i + 1u; j + 1u < ops.size() && ops[j].layer_idx == lid; ++j) {
                    if (ops[j].op_kind == StepOpKind::TPC && ops[j].op_name == kKvPrepRopeOpName &&
                        ops[j + 1u].layer_idx == lid && ops[j + 1u].op_kind == StepOpKind::TPC &&
                        ops[j + 1u].op_name == kKvPrepQuantOpName) {
                        pos_rope = j;
                        pos_q    = j + 1u;
                        break;
                    }
                }
            }
            if (pos_rope >= ops.size() || pos_q >= ops.size()) continue;
            if (!kv_prep_detail::split_kv_triple_safe(aplan, i, pos_rope, pos_q)) continue;

            const OpDispatchRecord& r_rope = ops[pos_rope];
            const OpDispatchRecord& r_q    = ops[pos_q];
            if (r_norm.rows == 0u || r_rope.rows != r_norm.rows || r_q.rows != r_norm.rows) continue;

            ::ge::TpcLaunchParams p_norm{}, p_rope{}, p_q{};
            if (!try_bind(r_norm, p_norm) || !try_bind(r_rope, p_rope) || !try_bind(r_q, p_q)) continue;

            // Strict fail-closed validation of tensors, dtypes, dims, strides, and SRFs.
            if (p_norm.tensors.size() < 5u || p_norm.srfs.size() < 2u) continue;
            if (p_rope.tensors.size() < 4u || p_rope.srfs.size() < 3u) continue;
            if (p_q.tensors.size() < 2u || p_q.srfs.size() < 1u) continue;

            const uint32_t norm_flags = p_norm.srfs[1];
            const uint32_t rope_inv   = p_rope.srfs[0];
            const uint32_t rope_grp   = p_rope.srfs[1];
            const uint32_t rope_dim   = p_rope.srfs[2];
            const uint32_t q_sfmt     = p_q.srfs[0];
            if (norm_flags != 2u || rope_grp != 0u || rope_inv > 1u || q_sfmt != 0u) continue;

            const ::ge::BlockTpcTensor& tx    = p_norm.tensors[0];
            const ::ge::BlockTpcTensor& tw    = p_norm.tensors[2];
            const ::ge::BlockTpcTensor& tout  = p_norm.tensors[3];
            const ::ge::BlockTpcTensor& rin   = p_rope.tensors[0];
            const ::ge::BlockTpcTensor& rpos  = p_rope.tensors[1];
            const ::ge::BlockTpcTensor& rtbl  = p_rope.tensors[2];
            const ::ge::BlockTpcTensor& rout  = p_rope.tensors[3];
            const ::ge::BlockTpcTensor& qin   = p_q.tensors[0];
            const ::ge::BlockTpcTensor& qout  = p_q.tensors[1];

            if (kv_prep_detail::block_dtype(tx) != ::ge::kTpcDtBf16 ||
                kv_prep_detail::block_dtype(tw) != ::ge::kTpcDtBf16 ||
                kv_prep_detail::block_dtype(tout) != ::ge::kTpcDtBf16 ||
                kv_prep_detail::block_dtype(rin) != ::ge::kTpcDtBf16 ||
                kv_prep_detail::block_dtype(rout) != ::ge::kTpcDtBf16 ||
                kv_prep_detail::block_dtype(qin) != ::ge::kTpcDtBf16 ||
                kv_prep_detail::block_dtype(qout) != ::ge::kTpcDtBf16 ||
                kv_prep_detail::block_dtype(rpos) != ::ge::kTpcDtInt32 ||
                kv_prep_detail::block_dtype(rtbl) != ::ge::kTpcDtFp32) {
                continue;
            }

            const uint64_t x_va   = kv_prep_detail::block_va(tx);
            const uint64_t w_va   = kv_prep_detail::block_va(tw);
            const uint64_t kv_va  = kv_prep_detail::block_va(tout);
            const uint64_t pos_va = kv_prep_detail::block_va(rpos);
            const uint64_t tbl_va = kv_prep_detail::block_va(rtbl);
            if (x_va == 0ULL || w_va == 0ULL || kv_va == 0ULL || pos_va == 0ULL || tbl_va == 0ULL) continue;
            if (kv_prep_detail::block_va(rin) != kv_va || kv_prep_detail::block_va(rout) != kv_va ||
                kv_prep_detail::block_va(qin) != kv_va || kv_prep_detail::block_va(qout) != kv_va) {
                continue;
            }

            const uint32_t dim   = tw.dim_0_size;
            const uint32_t nrows = tout.dim_1_size;
            const uint32_t tbl_w = rtbl.dim_0_size;
            if (dim == 0u || (dim % 128u) != 0u || nrows == 0u || nrows != r_norm.rows) continue;
            if (tbl_w == 0u || (tbl_w % 128u) != 0u || tbl_w > dim || rope_dim > tbl_w || rtbl.dim_1_size == 0u) {
                continue;
            }
            if (rpos.dim_0_size != nrows) continue;

            // tx may be a column slice of qkv_a (dim_1_stride >= dim, e.g. 1792); tout/rin/qin are dense [dim, nrows].
            if (tx.dim_0_size != dim || tx.dim_1_size != nrows || tx.dim_0_stride != 1u ||
                (nrows > 1u && tx.dim_1_stride < dim) ||
                tx.dim_2_size > 1u || tx.dim_3_size > 1u || tx.dim_4_size > 1u) {
                continue;
            }
            if (tw.dim_0_stride != 1u || tw.dim_1_size > 1u) continue;
            if (!kv_prep_detail::is_dense_1d_or_2d(tout, dim, nrows)) continue;
            if (!kv_prep_detail::is_dense_4d(rin, dim, 1u, 1u, nrows) ||
                !kv_prep_detail::same_block_layout(rin, rout)) {
                continue;
            }
            if (!kv_prep_detail::is_dense_3d(qin, dim, 1u, nrows) ||
                !kv_prep_detail::same_block_layout(qin, qout)) {
                continue;
            }

            ::ge::TpcLaunchParams fused{};
            fused.kernel_text_hbm_va = kern_va;
            fused.code_hash          = kern_hash;
            fused.small_vlm          = kern_small_vlm;
            fused.grid_size[0]       = nrows;
            fused.grid_size[1]       = 1u;
            fused.grid_size[2]       = 1u;
            fused.box_size[0]        = std::max(1u, kv_prep_detail::ceil_div_u32(nrows, ::banz::kG2DefaultTpcCores));
            fused.box_size[1]        = 1u;
            fused.box_size[2]        = 1u;
            fused.tensors            = {tx, tw, rpos, rtbl, tout};
            fused.srfs               = {0u, p_norm.srfs[0], rope_inv, rope_dim};

            KvPrepAction a_emit{};
            a_emit.kind         = KvPrepActionKind::kMode0Emit;
            a_emit.layer_idx    = lid;
            a_emit.op_name_hash = kv_prep_detail::hash_str(r_norm.op_name);
            a_emit.sig          = kv_prep_detail::hash_tpc_launch(0x4B56505245504D30ULL, fused); // "KVPREPM0"
            a_emit.params       = std::move(fused);
            pi.actions[r_norm.dispatch_idx] = std::move(a_emit);

            KvPrepAction a_rope{};
            a_rope.kind         = KvPrepActionKind::kAbsorb;
            a_rope.layer_idx    = lid;
            a_rope.op_name_hash = kv_prep_detail::hash_str(r_rope.op_name);
            a_rope.sig          = kv_prep_detail::mix_u64(0x4B56504142535250ULL, static_cast<uint64_t>(r_rope.dispatch_idx));
            pi.actions[r_rope.dispatch_idx] = std::move(a_rope);

            KvPrepAction a_q{};
            a_q.kind         = KvPrepActionKind::kAbsorb;
            a_q.layer_idx    = lid;
            a_q.op_name_hash = kv_prep_detail::hash_str(r_q.op_name);
            a_q.sig          = kv_prep_detail::mix_u64(0x4B56504142535130ULL, static_cast<uint64_t>(r_q.dispatch_idx));
            pi.actions[r_q.dispatch_idx] = std::move(a_q);

            ++pi.mode0_layers;
        }

        // Pass 2: Mode 1 — consecutive (attn_o_rope_inverse, attn_o_act_quant) per layer.
        for (size_t i = 0u; i + 1u < ops.size(); ++i) {
            const OpDispatchRecord& r_rope = ops[i];
            const OpDispatchRecord& r_q    = ops[i + 1u];
            if (r_rope.op_kind != StepOpKind::TPC || r_q.op_kind != StepOpKind::TPC) continue;
            if (r_rope.layer_idx < 0 || r_q.layer_idx != r_rope.layer_idx) continue;
            if (r_rope.op_name != kAttnORopeInvOpName || r_q.op_name != kAttnOQuantOpName) continue;
            if (r_rope.rows == 0u || r_q.rows != r_rope.rows) continue;

            ::ge::TpcLaunchParams p_rope{}, p_q{};
            if (!try_bind(r_rope, p_rope) || !try_bind(r_q, p_q)) continue;

            if (p_rope.tensors.size() < 4u || p_rope.srfs.size() < 3u) continue;
            if (p_q.tensors.size() < 2u || p_q.srfs.size() < 1u) continue;

            const uint32_t rope_inv = p_rope.srfs[0];
            const uint32_t rope_grp = p_rope.srfs[1];
            const uint32_t rope_dim = p_rope.srfs[2];
            const uint32_t q_sfmt   = p_q.srfs[0];
            if (rope_grp != 0u || rope_inv > 1u || q_sfmt != 0u) continue;

            const ::ge::BlockTpcTensor& rin  = p_rope.tensors[0];
            const ::ge::BlockTpcTensor& rpos = p_rope.tensors[1];
            const ::ge::BlockTpcTensor& rtbl = p_rope.tensors[2];
            const ::ge::BlockTpcTensor& rout = p_rope.tensors[3];
            const ::ge::BlockTpcTensor& qin  = p_q.tensors[0];
            const ::ge::BlockTpcTensor& qout = p_q.tensors[1];

            if (kv_prep_detail::block_dtype(rin) != ::ge::kTpcDtBf16 ||
                kv_prep_detail::block_dtype(rout) != ::ge::kTpcDtBf16 ||
                kv_prep_detail::block_dtype(qin) != ::ge::kTpcDtBf16 ||
                kv_prep_detail::block_dtype(qout) != ::ge::kTpcDtBf16 ||
                kv_prep_detail::block_dtype(rpos) != ::ge::kTpcDtInt32 ||
                kv_prep_detail::block_dtype(rtbl) != ::ge::kTpcDtFp32) {
                continue;
            }

            const uint64_t in_va  = kv_prep_detail::block_va(rin);
            const uint64_t out_va = kv_prep_detail::block_va(rout);
            const uint64_t pos_va = kv_prep_detail::block_va(rpos);
            const uint64_t tbl_va = kv_prep_detail::block_va(rtbl);
            if (in_va == 0ULL || out_va == 0ULL || pos_va == 0ULL || tbl_va == 0ULL) continue;
            if (kv_prep_detail::block_va(qin) != out_va || kv_prep_detail::block_va(qout) != out_va) continue;

            const uint32_t width  = rin.dim_0_size;
            const uint32_t heads  = rin.dim_1_size;
            const uint32_t groups = rin.dim_2_size;
            const uint32_t nrows  = rin.dim_3_size;
            const uint32_t tbl_w  = rtbl.dim_0_size;
            if (width == 0u || (width % 128u) != 0u || heads == 0u || groups == 0u || nrows == 0u ||
                nrows != r_rope.rows) {
                continue;
            }
            if (tbl_w == 0u || (tbl_w % 128u) != 0u || tbl_w > width || rope_dim > tbl_w || rtbl.dim_1_size == 0u) {
                continue;
            }
            if (rpos.dim_0_size != nrows) continue;
            if (!kv_prep_detail::is_dense_4d(rin, width, heads, groups, nrows) ||
                !kv_prep_detail::is_dense_4d(rout, width, heads, groups, nrows)) {
                continue;
            }
            const uint64_t row_elems =
                static_cast<uint64_t>(width) * static_cast<uint64_t>(heads) * static_cast<uint64_t>(groups);
            const uint32_t q_d0 = qin.dim_0_size;
            const uint32_t q_d1 = qin.dim_1_size;
            if (row_elems == 0ULL || q_d0 == 0u || (q_d0 % 32u) != 0u || q_d1 == 0u) continue;
            if (static_cast<uint64_t>(q_d0) * static_cast<uint64_t>(q_d1) != row_elems) continue;
            if (!kv_prep_detail::is_dense_3d(qin, q_d0, q_d1, nrows) ||
                !kv_prep_detail::same_block_layout(qin, qout)) {
                continue;
            }

            // 1-wave 24-TPC schedule matching rule_rope_tail: loads cos/sin once per row across all heads.
            uint32_t bh = 1u;
            uint32_t br = 1u;
            uint32_t bg = 1u;
            const uint32_t n_tpc = ::banz::kG2DefaultTpcCores;
            if (nrows >= n_tpc) {
                bh = heads;
                br = kv_prep_detail::ceil_div_u32(nrows, n_tpc);
                bg = groups;
            } else if (static_cast<uint64_t>(nrows) * static_cast<uint64_t>(groups) >= n_tpc) {
                bh = heads;
                bg = kv_prep_detail::ceil_div_u32(groups, std::max(1u, n_tpc / nrows));
            } else {
                const uint32_t rg = nrows * groups;
                bh = kv_prep_detail::ceil_div_u32(heads, std::max(1u, n_tpc / std::max(1u, rg)));
            }

            // Weight tensor slot is unread in Mode 1; bind a valid 1D descriptor aliasing out_va.
            const ::ge::BlockTpcTensor dummy_w = ::ge::make_tpc_tensor_2d(out_va, ::ge::kTpcDtBf16, width, 1u);

            ::ge::TpcLaunchParams fused{};
            fused.kernel_text_hbm_va = kern_va;
            fused.code_hash          = kern_hash;
            fused.small_vlm          = kern_small_vlm;
            fused.grid_size[0]       = heads;
            fused.grid_size[1]       = nrows;
            fused.grid_size[2]       = groups;
            fused.box_size[0]        = bh;
            fused.box_size[1]        = br;
            fused.box_size[2]        = bg;
            fused.tensors            = {rin, dummy_w, rpos, rtbl, rout};
            fused.srfs               = {1u, 0u, rope_inv, rope_dim};

            const int32_t lid = r_rope.layer_idx;
            KvPrepAction a_emit{};
            a_emit.kind         = KvPrepActionKind::kMode1Emit;
            a_emit.layer_idx    = lid;
            a_emit.op_name_hash = kv_prep_detail::hash_str(r_rope.op_name);
            a_emit.sig          = kv_prep_detail::hash_tpc_launch(0x4B56505245504D31ULL, fused); // "KVPREPM1"
            a_emit.params       = std::move(fused);
            pi.actions[r_rope.dispatch_idx] = std::move(a_emit);

            KvPrepAction a_q{};
            a_q.kind         = KvPrepActionKind::kAbsorb;
            a_q.layer_idx    = lid;
            a_q.op_name_hash = kv_prep_detail::hash_str(r_q.op_name);
            a_q.sig          = kv_prep_detail::mix_u64(0x4B56504142535131ULL, static_cast<uint64_t>(r_q.dispatch_idx));
            pi.actions[r_q.dispatch_idx] = std::move(a_q);

            ++pi.mode1_layers;
        }

        pi.usable = (pi.mode0_layers > 0u || pi.mode1_layers > 0u);
        const uint64_t row_bit = (rows < 64u) ? (1ULL << rows) : (1ULL << 63u);
        if (pi.usable && (logged_rows_mask & row_bit) == 0ULL && rank == 0u) {
            logged_rows_mask |= row_bit;
            const uint32_t saved_launches = pi.mode0_layers * 2u + pi.mode1_layers;
            std::fprintf(stderr,
                         "[INFO] dsv41 kv_prep_fused: active rows=%u mode0=%u layers mode1=%u layers (-%u TPC launches/step)\n",
                         rows, pi.mode0_layers, pi.mode1_layers, saved_launches);
        }
        return pi.usable ? &pi : nullptr;
    }

    // Installs inline chain expansion (ZERO chain breaks) plus non-chained fallback hooks,
    // preserving any previously installed hooks in any registration order.
    void install_hooks(LiveStepBuffers& bufs,
                       const KvPrepFusedPlanIndex& pi,
                       StepOpHooks& saved_hooks,
                       bool& wrapped_hooks) const {
        if (!pi.usable) return;
        if (!wrapped_hooks) {
            saved_hooks   = bufs.op_hooks;
            wrapped_hooks = true;
        }

        const KvPrepFusedPlanIndex* pi_ptr = &pi;
        auto orig_ep = std::move(bufs.op_hooks.expand_pred);
        auto orig_ef = std::move(bufs.op_hooks.expand_fn);
        auto orig_rp = std::move(bufs.op_hooks.replace_pred);
        auto orig_rf = std::move(bufs.op_hooks.replace_fn);

        bufs.op_hooks.expand_pred = [pi_ptr, orig_ep](const ::banz::OpDispatchRecord& rec) -> bool {
            if (orig_ep && orig_ep(rec)) return true;
            return kv_prep_detail::find_action(*pi_ptr, rec) != nullptr;
        };

        bufs.op_hooks.expand_fn = [pi_ptr, orig_ep = std::move(orig_ep), orig_ef = std::move(orig_ef)](
                                      const ::banz::OpDispatchRecord& rec,
                                      uint8_t prev_group,
                                      std::vector<::ge::MmeDescriptorTemplate>& owned_tmpls,
                                      std::vector<::ge::ChainOpSpec>& out_ops,
                                      uint64_t& seg_sig,
                                      uint8_t& out_last_group,
                                      std::string* err) -> bool {
            if (orig_ep && orig_ef && orig_ep(rec)) {
                return orig_ef(rec, prev_group, owned_tmpls, out_ops, seg_sig, out_last_group, err);
            }
            const KvPrepAction* act = kv_prep_detail::find_action(*pi_ptr, rec);
            if (act == nullptr) {
                if (err != nullptr) *err = "kv_prep_fused: unexpected op in expand_fn: " + rec.op_name;
                return false;
            }
            if (act->kind == KvPrepActionKind::kAbsorb) {
                out_last_group = prev_group;
                seg_sig        = kv_prep_detail::mix_u64(seg_sig, act->sig);
                return true;
            }
            const ::ge::ChainBarrierMode entry_wait = kv_prep_detail::wait_for_prev_group(prev_group);
            ::ge::ChainOpSpec top{};
            top.engine_group = ::ge::kScalGroupTpc;
            top.wait_before  = entry_wait;
            top.signal_after = true;
            top.tpc          = act->params;
            out_ops.push_back(std::move(top));
            out_last_group = ::ge::kScalGroupTpc;
            seg_sig        = kv_prep_detail::mix_u64(seg_sig, act->sig);
            seg_sig        = kv_prep_detail::mix_u64(
                seg_sig, (static_cast<uint64_t>(static_cast<uint8_t>(entry_wait)) << 8u) |
                             static_cast<uint64_t>(prev_group));
            return true;
        };

        bufs.op_hooks.replace_pred = [pi_ptr, orig_rp](const ::banz::OpDispatchRecord& rec) -> bool {
            if (orig_rp && orig_rp(rec)) return true;
            return kv_prep_detail::find_action(*pi_ptr, rec) != nullptr;
        };

        bufs.op_hooks.replace_fn = [pi_ptr, orig_rp = std::move(orig_rp), orig_rf = std::move(orig_rf)](
                                       const ::banz::OpDispatchRecord& rec, std::string* err) -> bool {
            if (orig_rp && orig_rf && orig_rp(rec)) {
                return orig_rf(rec, err);
            }
            const KvPrepAction* act = kv_prep_detail::find_action(*pi_ptr, rec);
            if (act == nullptr) {
                if (err != nullptr) *err = "kv_prep_fused: unexpected op in replace_fn: " + rec.op_name;
                return false;
            }
            if (act->kind == KvPrepActionKind::kAbsorb) {
                return true;
            }
            if (pi_ptr->dev == nullptr || !pi_ptr->dev->is_open()) {
                if (err != nullptr) *err = "kv_prep_fused: device unavailable for non-chained launch";
                return false;
            }
            return pi_ptr->dev->launch_tpc_sync(act->params, nullptr, err);
        };
    }

    void clear(::ge::DirectScalCard& dev) noexcept {
        plans.clear();
        logged_rows_mask = 0ULL;
        if (dev.is_open() && !kern_borrowed && kern.text_alloc.valid()) {
            dev.free_hbm(kern.text_alloc);
        }
        kern           = RoceFp32Kernel{};
        kern_borrowed  = false;
        kern_va        = 0ULL;
        kern_hash      = 0ULL;
        kern_small_vlm = false;
        kern_tried     = false;
        kern_ready     = false;
    }
};

} // namespace banz::dsv41

namespace banz::dsv41_weights {
using ::banz::dsv41::KvPrepAction;
using ::banz::dsv41::KvPrepActionKind;
using ::banz::dsv41::KvPrepFusedCache;
using ::banz::dsv41::KvPrepFusedPlanIndex;
using ::banz::dsv41::kAttnOQuantOpName;
using ::banz::dsv41::kAttnORopeInvOpName;
using ::banz::dsv41::kKvPrepFusedKernelFile;
using ::banz::dsv41::kKvPrepFusedKernelName;
using ::banz::dsv41::kKvPrepNormOpName;
using ::banz::dsv41::kKvPrepQuantOpName;
using ::banz::dsv41::kKvPrepRopeOpName;
using ::banz::dsv41::kv_prep_fused_on;
} // namespace banz::dsv41_weights
