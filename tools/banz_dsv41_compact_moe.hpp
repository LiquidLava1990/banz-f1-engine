// SPDX-License-Identifier: Apache-2.0
#pragma once
// Opt-in fixed-bucket compact MoE MME path for DeepSeek V4.1 1214 large-row prefill chunks.
// Controlled by BANZ_DSV41_COMPACT_MOE_MME=1 (default off) and BANZ_DSV41_COMPACT_MOE_M (default 64).
//
// In dense prefill (rows=512, L=96 local experts), the standard path runs 96 * 512 = 49,152 rows
// through dsv4_moe_up, SwiGLU, and dsv4_moe_down even though only ~512 * 6 / 4 = 768 token-expert
// pairs are active per rank. This helper reads topk_ids and topk_w after moe_route (24 KiB D2H),
// packs each local expert's tokens into a fixed M_exp-row bucket (L * M_exp rows total, 8x-16x
// smaller than L * T), runs one cached static ping-pong PreparedChain per layer
// (gather -> w1/w3 MME(M_exp) -> SwiGLU(L*M_exp) -> w2 MME(M_exp)), and handles any rare expert
// with m_l > M_exp via exact chunked overflow launches into the tail of moe_rout before moe_combine.

#include "banz_dsv41_roce_fp32.hpp"

#include "banz/dsv41_driver.hpp"
#include "banz/native_mme_desc.hpp"
#include "banz/step_executor.hpp"

#include <algorithm>
#include <chrono>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

namespace banz::dsv41 {

inline constexpr const char* kCompactMoeGatherFile = "banz_moe_mme_ops_bf16.o";

inline bool compact_moe_mme_on() noexcept {
    static const bool on = []() noexcept {
        const char* v = std::getenv("BANZ_DSV41_COMPACT_MOE_MME");
        return v != nullptr && std::strcmp(v, "1") == 0;
    }();
    return on;
}

inline uint32_t compact_moe_bucket_m() noexcept {
    static const uint32_t m = []() noexcept -> uint32_t {
        const char* v = std::getenv("BANZ_DSV41_COMPACT_MOE_M");
        if (v == nullptr || v[0] == '\0') return 64u;
        const unsigned long parsed = std::strtoul(v, nullptr, 10);
        if (parsed == 16ul || parsed == 32ul || parsed == 64ul || parsed == 128ul || parsed == 192ul || parsed == 256ul || parsed == 512ul) {
            return static_cast<uint32_t>(parsed);
        }
        return 64u;
    }();
    return m;
}

struct CompactMoeLayerPlan {
    int32_t  layer_idx   = -1;
    uint32_t rows        = 0u;
    uint32_t hidden      = 0u;
    uint32_t inter       = 0u;
    uint32_t top_k       = 0u;
    uint32_t n_local     = 0u;
    uint32_t m_exp       = 0u;
    uint32_t cap         = 0u; // n_local * m_exp
    uint32_t max_ovf     = 0u; // extra rows available in moe_rout past cap

    uint64_t ffn_in_q8_va = 0ULL;
    uint64_t topk_ids_va  = 0ULL;
    uint64_t topk_w_va    = 0ULL;
    uint64_t route_w_va   = 0ULL;
    uint64_t slot_row_va  = 0ULL;
    uint64_t moe_gu_va    = 0ULL;
    uint64_t moe_act_va   = 0ULL;
    uint64_t moe_rout_va  = 0ULL;

    // Scratch slices carved out of the unused tail of dense moe_gu (disjoint from compact moe_rout).
    uint64_t x_bkt_va    = 0ULL;
    uint64_t ovf_x_va    = 0ULL;
    uint64_t ovf_gu_va   = 0ULL;
    uint64_t ovf_act_va  = 0ULL;
    uint64_t bkt_tok_va  = 0ULL;
    uint64_t ovf_tok_va  = 0ULL;
    uint64_t ovf_w_va    = 0ULL;
    uint64_t dummy_sc_va = 0ULL;

    // Cached static ping-pong chain for the layer's main L * m_exp buckets.
    ::ge::PreparedChain chain{};

    // Saved per-tile expand launches and SRAM bank VAs for rare m_l > m_exp overflow chunks.
    std::vector<std::vector<::ge::TpcLaunchParams>> up_expands;   // [2 * n_local]
    std::vector<uint64_t>                           up_bank_vas;  // [2 * n_local]
    std::vector<std::vector<::ge::TpcLaunchParams>> down_expands; // [n_local]
    std::vector<uint64_t>                           down_bank_vas;// [n_local]
};

struct CompactMoePlanIndex {
    bool                                              attempted = false;
    bool                                              usable    = false;
    bool                                              has_ovf32 = false;
    bool                                              has_ovf64 = false;
    uint32_t                                          rows      = 0u;
    uint32_t                                          m_exp     = 0u;
    uint32_t                                          n_local   = 0u;
    uint64_t                                          epoch     = 0ULL;
    ::ge::MmeDescriptorTemplate                       tmpl_up{};
    ::ge::MmeDescriptorTemplate                       tmpl_down{};
    ::ge::MmeDescriptorTemplate                       tmpl_up32{};
    ::ge::MmeDescriptorTemplate                       tmpl_down32{};
    ::ge::MmeDescriptorTemplate                       tmpl_up64{};
    ::ge::MmeDescriptorTemplate                       tmpl_down64{};
    std::unordered_map<int32_t, CompactMoeLayerPlan>  layers;
    std::array<uint8_t, 128>                          layer_mask{};

    const ::ge::MmeDescriptorTemplate* ovf_up_tmpl(uint32_t m) const noexcept {
        if (m == 32u && has_ovf32) return &tmpl_up32;
        if (m == 64u && has_ovf64) return &tmpl_up64;
        return &tmpl_up;
    }
    const ::ge::MmeDescriptorTemplate* ovf_dn_tmpl(uint32_t m) const noexcept {
        if (m == 32u && has_ovf32) return &tmpl_down32;
        if (m == 64u && has_ovf64) return &tmpl_down64;
        return &tmpl_down;
    }
};

struct CompactMoeCache {
    RoceFp32Kernel                                     gather_kernel{};
    bool                                               gather_borrowed = false;
    uint64_t                                           gather_va       = 0ULL;
    uint64_t                                           gather_hash     = 0ULL;
    bool                                               gather_small_vlm = false;
    bool                                               gather_tried    = false;
    bool                                               logged_active   = false;
    uint64_t                                           ovf_chunks_run  = 0ULL;
    std::unordered_map<uint64_t, CompactMoePlanIndex>  plans;

    // Reusable per-rank host packing buffers (owner thread only).
    std::vector<int32_t> h_topk_ids;
    std::vector<float>   h_topk_w;
    std::vector<int32_t> h_bkt_tok;
    std::vector<float>   h_bkt_w;
    std::vector<int32_t> h_slot_row;
    std::vector<uint32_t> h_counts;

    struct OvfEntry {
        uint32_t tk = 0u;
        int32_t  tok = -1;
        float    w = 0.0f;
    };
    struct OvfChunk {
        uint32_t             local_e  = 0u;
        uint32_t             row_base = 0u;
        uint32_t             m_rows   = 0u;
        uint32_t             ovf_off  = 0u;
        std::vector<int32_t> tok;
        std::vector<float>   w;
    };
    std::vector<std::vector<OvfEntry>> h_ovf_by_e;
    std::vector<OvfChunk>              h_ovf_chunks;
    std::vector<::ge::ChainOpSpec>     h_ovf_ops;

    static uint64_t mix(uint64_t h, uint64_t v) noexcept {
        return (h ^ v) * 1099511628211ULL;
    }

    static bool ranges_overlap(uint64_t a0, uint64_t a1, uint64_t b0, uint64_t b1) noexcept {
        return a0 < b1 && b0 < a1;
    }

    static bool parse_tile_index(const std::string& op_name, uint32_t& out) noexcept {
        const size_t pos = op_name.rfind("/t");
        if (pos == std::string::npos || pos + 2u >= op_name.size()) return false;
        const char* s = op_name.c_str() + pos + 2u;
        if (*s < '0' || *s > '9') return false;
        char* end = nullptr;
        const unsigned long v = std::strtoul(s, &end, 10);
        if (end == s || *end != '\0' || v > 0xFFFFFFFFul) return false;
        out = static_cast<uint32_t>(v);
        return true;
    }

    static bool parse_expand_tile_index(const std::string& op_name, uint32_t& out) noexcept {
        const size_t pos = op_name.rfind("/x");
        if (pos == std::string::npos || pos + 2u >= op_name.size()) return false;
        const char* s = op_name.c_str() + pos + 2u;
        if (*s < '0' || *s > '9') return false;
        char* end = nullptr;
        const unsigned long v = std::strtoul(s, &end, 10);
        if (end == s || (*end != '.' && *end != '\0') || v > 0xFFFFFFFFul) return false;
        out = static_cast<uint32_t>(v);
        return true;
    }

    static bool is_routed_skip_op(const std::string& name) noexcept {
        return name == "moe_slots" || name == "moe_act" ||
               name.rfind("dsv4_moe_up/", 0) == 0u || name.rfind("dsv4_moe_down/", 0) == 0u;
    }

    static ::ge::ChainBuildOptions default_chain_opts() noexcept {
        ::ge::ChainBuildOptions opts{};
        opts.in_chain_sob_reset           = true;
        static const bool cold_icache = []() noexcept {
            const char* v = std::getenv("BANZ_DSV41_COLD_ICACHE");
            return v != nullptr && v[0] == '1';
        }();
        opts.initial_cold_icache          = cold_icache;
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

    static ::ge::ChainBarrierMode pipe_barrier(TilePipe pipe_in, uint8_t bank, uint8_t prev_group,
                                               ::ge::ChainBarrierMode lead_wait, bool& same_group) noexcept {
        const bool piped = pipe_in != TilePipe::kOff && bank != 0u && prev_group != 0xFFu;
        const TilePipe pipe = piped ? pipe_in : TilePipe::kOff;
        same_group = false;
        switch (pipe) {
        case TilePipe::kExpandLead:
            return ::ge::ChainBarrierMode::kWaitMme;
        case TilePipe::kExpandSibling:
            same_group = true;
            return lead_wait;
        case TilePipe::kMmeSibling:
            same_group = true;
            return ::ge::ChainBarrierMode::kWaitTpc;
        case TilePipe::kMmeLead:
            return ::ge::ChainBarrierMode::kWaitTpc;
        default:
            break;
        }
        if (prev_group == ::ge::kScalGroupMme) return ::ge::ChainBarrierMode::kWaitMme;
        if (prev_group == ::ge::kScalGroupTpc) return ::ge::ChainBarrierMode::kWaitTpc;
        return ::ge::ChainBarrierMode::kNone;
    }

    static bool copy_d2h(::ge::DirectScalCard& dev, uint64_t src_va, void* dst, size_t bytes, std::string* err) {
        if (bytes == 0u) return true;
        const size_t cap = static_cast<size_t>(dev.scratch_bytes());
        uint8_t* out = static_cast<uint8_t*>(dst);
        for (size_t off = 0u; off < bytes; off += cap) {
            const size_t chunk = std::min(cap, bytes - off);
            if (!dev.memcpy_d2h(dev.scratch_dev_va(), src_va + off, chunk, nullptr, err)) return false;
            __atomic_thread_fence(__ATOMIC_ACQUIRE);
            std::memcpy(out + off, dev.scratch_host_ptr(), chunk);
        }
        return true;
    }

    static bool copy_h2d(::ge::DirectScalCard& dev, uint64_t dst_va, const void* src, size_t bytes, std::string* err) {
        if (bytes == 0u) return true;
        const size_t cap = static_cast<size_t>(dev.scratch_bytes());
        const uint8_t* in = static_cast<const uint8_t*>(src);
        for (size_t off = 0u; off < bytes; off += cap) {
            const size_t chunk = std::min(cap, bytes - off);
            std::memcpy(dev.scratch_host_ptr(), in + off, chunk);
            __atomic_thread_fence(__ATOMIC_RELEASE);
            if (!dev.memcpy_h2d(dst_va + off, dev.scratch_dev_va(), chunk, nullptr, err)) return false;
        }
        return true;
    }

    ::ge::TpcLaunchParams make_gather_params(uint64_t x_in_va, uint32_t rows, uint64_t tok_va, uint64_t x_bkt_va,
                                             uint64_t dummy_sc_va, uint32_t hidden, uint32_t m_tot) const {
        const uint32_t k_bytes = hidden * 2u;
        const uint32_t tpcs = std::min(std::max(1u, m_tot), banz::kG2DefaultTpcCores);
        const uint32_t box0 = std::max(1u, (m_tot + tpcs - 1u) / tpcs);
        ::ge::TpcLaunchParams p{};
        p.kernel_text_hbm_va = gather_va;
        p.code_hash          = gather_hash;
        p.small_vlm          = gather_small_vlm;
        p.grid_size[0]       = m_tot;
        p.grid_size[1]       = 1u;
        p.box_size[0]        = box0;
        p.box_size[1]        = 1u;
        p.tensors.reserve(6u);
        p.tensors.push_back(::ge::make_tpc_tensor_2d(x_in_va, ::ge::kTpcDtUint8, k_bytes, rows));
        p.tensors.push_back(::ge::make_tpc_tensor_2d(tok_va, ::ge::kTpcDtInt32, m_tot, 1u));
        p.tensors.push_back(::ge::make_tpc_tensor_2d(dummy_sc_va, ::ge::kTpcDtFp32, 1u, 1u));
        p.tensors.push_back(::ge::make_tpc_tensor_2d(x_bkt_va, ::ge::kTpcDtUint8, k_bytes, m_tot));
        p.tensors.push_back(::ge::make_tpc_tensor_2d(dummy_sc_va, ::ge::kTpcDtFp32, 1u, 1u));
        p.tensors.push_back(::ge::make_tpc_tensor_2d(dummy_sc_va, ::ge::kTpcDtFp32, 1u, 1u));
        // main(t0..t5, mode=0, dim0=k_bytes, dim1=m_tot, dim2=0, flags=4 [skip scales], fparam=0.0f)
        p.srfs = {0u, k_bytes, m_tot, 0u, 4u, 0u};
        return p;
    }

    static ::ge::TpcLaunchParams make_swiglu_params(const ::ge::TpcKernelSlot& slot, uint64_t gu_va, uint64_t w_va,
                                                    uint64_t act_va, uint32_t inter, uint32_t m_tot) {
        const uint32_t g0 = (inter + 127u) / 128u;
        const uint32_t d1 = std::min(std::max(1u, m_tot), banz::kG2DefaultTpcCores);
        const uint32_t d0 = std::max(1u, banz::kG2DefaultTpcCores / d1);
        ::ge::TpcLaunchParams p{};
        p.kernel_text_hbm_va = slot.hbm_va;
        p.code_hash          = slot.code_hash != 0ULL ? slot.code_hash : slot.fnv1a_hash;
        p.small_vlm          = slot.image.small_vlm;
        p.grid_size[0]       = g0;
        p.grid_size[1]       = m_tot;
        p.box_size[0]        = std::max(1u, (g0 + d0 - 1u) / d0);
        p.box_size[1]        = std::max(1u, (m_tot + d1 - 1u) / d1);
        p.tensors.reserve(3u);
        p.tensors.push_back(::ge::make_tpc_tensor_2d(gu_va, ::ge::kTpcDtBf16, 2u * inter, m_tot));
        p.tensors.push_back(::ge::make_tpc_tensor_2d(w_va, ::ge::kTpcDtFp32, m_tot, 1u));
        p.tensors.push_back(::ge::make_tpc_tensor_2d(act_va, ::ge::kTpcDtBf16, inter, m_tot));
        uint32_t limit_bits = 0u;
        const float limit = 10.0f;
        std::memcpy(&limit_bits, &limit, sizeof(limit_bits));
        p.srfs = {limit_bits, 1u};
        return p;
    }

    bool ensure_gather_kernel(::ge::DirectScalCard& dev, RankDriver& d, const std::string& elfs_dir,
                              std::string* err) {
        if (gather_va != 0ULL) return true;
        if (gather_tried) return false;
        gather_tried = true;
        if (const ::ge::TpcKernelSlot* slot = d.executor().tpc_registry().find("banz_moe_mme_ops_bf16")) {
            gather_borrowed  = true;
            gather_va        = slot->hbm_va;
            gather_hash      = slot->code_hash != 0ULL ? slot->code_hash : slot->fnv1a_hash;
            gather_small_vlm = slot->image.small_vlm;
            return true;
        }
        std::string load_err;
        if (!load_roce_kernel_file(dev, elfs_dir, kCompactMoeGatherFile, gather_kernel, load_err)) {
            if (err != nullptr) *err = "compact_moe: " + load_err;
            return false;
        }
        gather_borrowed  = false;
        gather_va        = gather_kernel.dev_va();
        gather_hash      = gather_kernel.code_hash;
        gather_small_vlm = gather_kernel.small_vlm;
        return true;
    }

    void free_plan_chains(::ge::DirectScalCard& dev, CompactMoePlanIndex& pi) noexcept {
        if (dev.is_open()) {
            for (auto& kv : pi.layers) {
                if (kv.second.chain.valid()) dev.free_prepared_chain(kv.second.chain);
            }
        }
        pi.layers.clear();
        pi.layer_mask.fill(0u);
        pi.usable = false;
    }

    void clear(::ge::DirectScalCard& dev) noexcept {
        for (auto& kv : plans) free_plan_chains(dev, kv.second);
        plans.clear();
        if (!gather_borrowed && gather_kernel.text_alloc.valid() && dev.is_open()) {
            dev.free_hbm(gather_kernel.text_alloc);
        }
        gather_kernel = RoceFp32Kernel{};
        gather_va     = 0ULL;
        gather_tried  = false;
    }

    CompactMoePlanIndex* plan_for(::ge::DirectScalCard& dev, RankDriver& d, uint64_t arena,
                                  const LiveStepBuffers& bufs, const std::string& elfs_dir, uint32_t rank,
                                  uint32_t world) {
        if (!dev.is_open() || dev.scratch_host_ptr() == nullptr || dev.scratch_bytes() < 65536u ||
            !dev.has_qman_chain_sync()) {
            return nullptr;
        }
        uint32_t rows = 0u;
        for (const OpDispatchRecord& op : d.trace().ops) {
            if (op.op_name == "moe_route") {
                rows = op.rows;
                break;
            }
        }
        if (rows < 256u) return nullptr;
        const uint32_t base_m = compact_moe_bucket_m();
        const uint32_t m_exp  = (rows <= 512u) ? std::min(base_m, 32u)
                                               : ((rows <= 1024u) ? std::min(base_m, 64u) : base_m);
        if (m_exp == 0u || m_exp >= rows) return nullptr;

        uint64_t key = 14695981039346656037ULL;
        key = mix(key, static_cast<uint64_t>(reinterpret_cast<uintptr_t>(&d)));
        key = mix(key, arena);
        key = mix(key, static_cast<uint64_t>(rows));
        key = mix(key, static_cast<uint64_t>(m_exp));

        const uint64_t cur_epoch = dev.kernel_epoch();
        CompactMoePlanIndex& pi = plans[key];
        if (pi.attempted && pi.epoch == cur_epoch) {
            return pi.usable ? &pi : nullptr;
        }
        free_plan_chains(dev, pi);
        pi.attempted = true;
        pi.epoch     = cur_epoch;
        pi.rows      = rows;
        pi.m_exp     = m_exp;

        const auto& spec = d.graph().spec();
        if (!spec.ffn.moe.enabled || spec.ffn.moe.n_routed_experts == 0u || world == 0u ||
            (spec.ffn.moe.n_routed_experts % world) != 0u) {
            return nullptr;
        }
        const uint32_t n_local = spec.ffn.moe.n_routed_experts / world;
        const uint32_t hidden  = spec.hidden_size;
        const uint32_t inter   = spec.ffn.moe.moe_intermediate_size;
        const uint32_t top_k   = spec.ffn.moe.num_experts_per_tok;
        if (n_local == 0u || hidden == 0u || ((hidden * 2u) & 255u) != 0u || inter == 0u || top_k == 0u) {
            return nullptr;
        }
        pi.n_local = n_local;

        std::string warn_err;
        if (!ensure_gather_kernel(dev, d, elfs_dir, &warn_err)) {
            if (rank == 0u) std::fprintf(stderr, "[WARN] %s (falling back to dense MoE)\n", warn_err.c_str());
            return nullptr;
        }
        const ::ge::TpcKernelSlot* swiglu_slot = d.executor().tpc_registry().find("banz_dsv4_swiglu_q32_bf16");
        if (swiglu_slot == nullptr || !bufs.tpc_params_cb) return nullptr;

        // Group dense routed MoE dispatch records by layer.
        struct LayerRecs {
            std::vector<const OpDispatchRecord*> up;
            std::vector<const OpDispatchRecord*> down;
        };
        std::unordered_map<int32_t, LayerRecs> by_layer;
        const OpDispatchRecord* sample_up_mme   = nullptr;
        const OpDispatchRecord* sample_down_mme = nullptr;
        for (const OpDispatchRecord& op : d.trace().ops) {
            if (op.layer_idx < 0 || static_cast<size_t>(op.layer_idx) >= pi.layer_mask.size()) continue;
            if (op.op_name.rfind("dsv4_moe_up/", 0) == 0u) {
                by_layer[op.layer_idx].up.push_back(&op);
                if (op.op_kind == StepOpKind::MME && sample_up_mme == nullptr) sample_up_mme = &op;
            } else if (op.op_name.rfind("dsv4_moe_down/", 0) == 0u) {
                by_layer[op.layer_idx].down.push_back(&op);
                if (op.op_kind == StepOpKind::MME && sample_down_mme == nullptr) sample_down_mme = &op;
            }
        }
        if (sample_up_mme == nullptr || sample_down_mme == nullptr || by_layer.empty()) return nullptr;

        ::ge::MmeShapeKey up_key = sample_up_mme->mme_shape;
        up_key.m            = m_exp;
        up_key.k            = hidden;
        up_key.n            = inter;
        up_key.batch        = 1u;
        up_key.a_row_stride = 0u;
        up_key.c_row_stride = 2u * inter;

        ::ge::MmeShapeKey dn_key = sample_down_mme->mme_shape;
        dn_key.m            = m_exp;
        dn_key.k            = inter;
        dn_key.n            = hidden;
        dn_key.batch        = 1u;
        dn_key.a_row_stride = 0u;
        dn_key.c_row_stride = 0u;

        auto up_tmpl = ::ge::synthesize_gaudi2_mme_template(up_key);
        auto dn_tmpl = ::ge::synthesize_gaudi2_mme_template(dn_key);
        if (!up_tmpl.has_value() || !dn_tmpl.has_value()) {
            if (rank == 0u) {
                std::fprintf(stderr, "[WARN] compact_moe: failed to synthesize MME templates for M_exp=%u\n", m_exp);
            }
            return nullptr;
        }
        pi.tmpl_up   = std::move(*up_tmpl);
        pi.tmpl_down = std::move(*dn_tmpl);
        if (m_exp > 32u) {
            ::ge::MmeShapeKey uk32 = up_key; uk32.m = 32u;
            ::ge::MmeShapeKey dk32 = dn_key; dk32.m = 32u;
            auto u32 = ::ge::synthesize_gaudi2_mme_template(uk32);
            auto d32 = ::ge::synthesize_gaudi2_mme_template(dk32);
            if (u32.has_value() && d32.has_value()) {
                pi.tmpl_up32   = std::move(*u32);
                pi.tmpl_down32 = std::move(*d32);
                pi.has_ovf32   = true;
            }
        }
        if (m_exp > 64u) {
            ::ge::MmeShapeKey uk64 = up_key; uk64.m = 64u;
            ::ge::MmeShapeKey dk64 = dn_key; dk64.m = 64u;
            auto u64 = ::ge::synthesize_gaudi2_mme_template(uk64);
            auto d64 = ::ge::synthesize_gaudi2_mme_template(dk64);
            if (u64.has_value() && d64.has_value()) {
                pi.tmpl_up64   = std::move(*u64);
                pi.tmpl_down64 = std::move(*d64);
                pi.has_ovf64   = true;
            }
        }

        const auto& aplan = d.activation_plan();
        const ::ge::ChainBuildOptions chain_opts = default_chain_opts();
        const uint32_t cap = n_local * m_exp;
        const uint32_t max_ovf = rows * top_k + n_local * m_exp; // worst case ceiling
        const uint64_t up_row_bytes   = uint64_t(2u * inter) * 2ULL;
        const uint64_t act_row_bytes  = uint64_t(inter) * 2ULL;
        const uint64_t h_row_bytes    = uint64_t(hidden) * 2ULL;
        const uint64_t need_gu_bytes  = uint64_t(cap) * up_row_bytes;
        const uint64_t need_act_bytes = uint64_t(cap) * act_row_bytes;
        const uint64_t max_ovf_rows   = (uint64_t(rows) * top_k / (m_exp + 1u) + 1u) * m_exp;
        const uint64_t need_rt_bytes  = (uint64_t(cap) + max_ovf_rows) * h_row_bytes;
        const uint64_t x_bkt_bytes    = detail::align_up_256(uint64_t(cap) * h_row_bytes);
        const uint64_t ovf_x_bytes    = detail::align_up_256(uint64_t(m_exp) * h_row_bytes);
        const uint64_t ovf_gu_bytes   = detail::align_up_256(uint64_t(m_exp) * up_row_bytes);
        const uint64_t ovf_act_bytes  = detail::align_up_256(uint64_t(m_exp) * act_row_bytes);
        const uint64_t bkt_tok_bytes  = detail::align_up_256(uint64_t(cap) * sizeof(int32_t));
        const uint64_t ovf_tok_bytes  = detail::align_up_256(uint64_t(cap) * sizeof(int32_t));
        const uint64_t ovf_w_bytes    = detail::align_up_256(uint64_t(cap) * sizeof(float));
        const uint64_t dummy_bytes    = 4096ULL;
        const uint64_t total_scratch  = x_bkt_bytes + ovf_x_bytes + ovf_gu_bytes + ovf_act_bytes +
                                        bkt_tok_bytes + ovf_tok_bytes + ovf_w_bytes + dummy_bytes;

        std::vector<int32_t> lids;
        lids.reserve(by_layer.size());
        for (const auto& kv : by_layer) lids.push_back(kv.first);
        std::sort(lids.begin(), lids.end());

        for (int32_t lid : lids) {
            const std::string pfx = "L" + std::to_string(lid) + ".";
            const act::PlannedBuffer* b_in   = aplan.find(pfx + "ffn_in_q8");
            const act::PlannedBuffer* b_ids  = aplan.find(pfx + "topk_ids");
            const act::PlannedBuffer* b_tw   = aplan.find(pfx + "topk_w");
            const act::PlannedBuffer* b_rw   = aplan.find(pfx + "route_w");
            const act::PlannedBuffer* b_sr   = aplan.find(pfx + "slot_row");
            const act::PlannedBuffer* b_gu   = aplan.find(pfx + "moe_gu");
            const act::PlannedBuffer* b_act  = aplan.find(pfx + "moe_act");
            const act::PlannedBuffer* b_rout = aplan.find(pfx + "moe_rout");
            if (!b_in || !b_ids || !b_tw || !b_rw || !b_sr || !b_gu || !b_act || !b_rout) continue;
            if (b_rw->bytes < uint64_t(cap) * sizeof(float)) continue;
            if (b_sr->bytes < uint64_t(rows) * top_k * sizeof(int32_t)) continue;
            if (b_ids->bytes < uint64_t(rows) * top_k * sizeof(int32_t)) continue;
            if (b_tw->bytes < uint64_t(rows) * top_k * sizeof(float)) continue;
            if (b_act->bytes < need_act_bytes || b_rout->bytes < need_rt_bytes) continue;

            const uint64_t gu_va   = arena + b_gu->offset;
            const uint64_t gu_end  = gu_va + b_gu->bytes;
            const uint64_t act_va  = arena + b_act->offset;
            const uint64_t rout_va = arena + b_rout->offset;

            // Place scratch inside the unused tail of moe_gu without overlapping compact moe_gu or moe_rout.
            uint64_t scr_base = detail::align_up_256(gu_va + need_gu_bytes + 4096ULL);
            if (ranges_overlap(scr_base, scr_base + total_scratch, rout_va, rout_va + need_rt_bytes)) {
                scr_base = detail::align_up_256(rout_va + need_rt_bytes + 4096ULL);
            }
            if (scr_base < gu_va + need_gu_bytes || scr_base + total_scratch > gu_end) {
                if (rank == 0u) {
                    std::fprintf(stderr, "[WARN] compact_moe: L%d scratch does not fit in moe_gu tail\n", lid);
                }
                free_plan_chains(dev, pi);
                return nullptr;
            }
            if (ranges_overlap(scr_base, scr_base + total_scratch, act_va, act_va + need_act_bytes) ||
                ranges_overlap(gu_va, gu_va + need_gu_bytes, act_va, act_va + need_act_bytes)) {
                free_plan_chains(dev, pi);
                return nullptr;
            }

            CompactMoeLayerPlan lp{};
            lp.layer_idx    = lid;
            lp.rows         = rows;
            lp.hidden       = hidden;
            lp.inter        = inter;
            lp.top_k        = top_k;
            lp.n_local      = n_local;
            lp.m_exp        = m_exp;
            lp.cap          = cap;
            lp.max_ovf      = std::min<uint32_t>(max_ovf, static_cast<uint32_t>(b_rout->bytes / h_row_bytes) - cap);
            lp.ffn_in_q8_va = arena + b_in->offset;
            lp.topk_ids_va  = arena + b_ids->offset;
            lp.topk_w_va    = arena + b_tw->offset;
            lp.route_w_va   = arena + b_rw->offset;
            lp.slot_row_va  = arena + b_sr->offset;
            lp.moe_gu_va    = gu_va;
            lp.moe_act_va   = act_va;
            lp.moe_rout_va  = rout_va;

            uint64_t cur = scr_base;
            lp.x_bkt_va    = cur; cur += x_bkt_bytes;
            lp.ovf_x_va    = cur; cur += ovf_x_bytes;
            lp.ovf_gu_va   = cur; cur += ovf_gu_bytes;
            lp.ovf_act_va  = cur; cur += ovf_act_bytes;
            lp.bkt_tok_va  = cur; cur += bkt_tok_bytes;
            lp.ovf_tok_va  = cur; cur += ovf_tok_bytes;
            lp.ovf_w_va    = cur; cur += ovf_w_bytes;
            lp.dummy_sc_va = cur;

            lp.up_expands.resize(2u * n_local);
            lp.up_bank_vas.assign(2u * n_local, 0ULL);
            lp.down_expands.resize(n_local);
            lp.down_bank_vas.assign(n_local, 0ULL);

            const LayerRecs& lr = by_layer.at(lid);
            std::vector<::ge::ChainOpSpec> ops;
            ops.reserve(lr.up.size() + lr.down.size() + 2u);
            uint8_t prev_group = 0xFFu;
            bool seen_mme = false;
            ::ge::ChainBarrierMode group_wait = ::ge::ChainBarrierMode::kNone;

            auto push_tpc = [&](const ::ge::TpcLaunchParams& params, TilePipe pipe, uint8_t bank) {
                ::ge::ChainOpSpec cop{};
                cop.engine_group = ::ge::kScalGroupTpc;
                bool same = false;
                ::ge::ChainBarrierMode w = pipe_barrier(pipe, bank, prev_group, group_wait, same);
                if (w == ::ge::ChainBarrierMode::kWaitMme && !seen_mme) w = ::ge::ChainBarrierMode::kNone;
                cop.wait_before = w;
                if (same) {
                    cop.flags = static_cast<uint8_t>(cop.flags | ::ge::kChainOpSameGroupAsPrev);
                } else {
                    group_wait = w;
                }
                cop.tpc = params;
                ops.push_back(std::move(cop));
                prev_group = ::ge::kScalGroupTpc;
            };

            auto push_mme = [&](const ::ge::MmeDescriptorTemplate* tmpl, uint64_t a, uint64_t b, uint64_t c,
                                TilePipe pipe, uint8_t bank) {
                ::ge::ChainOpSpec cop{};
                cop.engine_group = ::ge::kScalGroupMme;
                bool same = false;
                ::ge::ChainBarrierMode w = pipe_barrier(pipe, bank, prev_group, group_wait, same);
                cop.wait_before = w;
                if (same) {
                    cop.flags = static_cast<uint8_t>(cop.flags | ::ge::kChainOpSameGroupAsPrev);
                } else {
                    group_wait = w;
                }
                cop.mme_tmpl   = tmpl;
                cop.mme_addr_a = a;
                cop.mme_addr_b = b;
                cop.mme_addr_c = c;
                ops.push_back(std::move(cop));
                prev_group = ::ge::kScalGroupMme;
                seen_mme   = true;
            };

            // 1. Gather active tokens into fixed-bucket x_bkt [H, L * m_exp].
            push_tpc(make_gather_params(lp.ffn_in_q8_va, rows, lp.bkt_tok_va, lp.x_bkt_va, lp.dummy_sc_va, hidden, cap),
                     TilePipe::kOff, 0u);

            // 2. Ping-pong dsv4_moe_up (w1 and w3) with M_exp rows per expert.
            uint32_t up_mme_cnt = 0u;
            bool ok = true;
            for (const OpDispatchRecord* rec : lr.up) {
                if (rec->op_kind == StepOpKind::TPC) {
                    uint32_t ti = 0u;
                    if (!parse_expand_tile_index(rec->op_name, ti) || ti >= 2u * n_local) { ok = false; break; }
                    const ::ge::TpcKernelSlot* slot = d.executor().tpc_registry().find(rec->tpc_kernel_name);
                    if (slot == nullptr) { ok = false; break; }
                    ::ge::TpcLaunchParams params{};
                    params.kernel_text_hbm_va = slot->hbm_va;
                    params.small_vlm          = slot->image.small_vlm;
                    params.code_hash          = slot->code_hash != 0ULL ? slot->code_hash : slot->fnv1a_hash;
                    params.grid_size[0]       = rec->tpc_grid_x;
                    params.box_size[0]        = 1u;
                    if (!bufs.tpc_params_cb(*rec, params, &warn_err)) { ok = false; break; }
                    lp.up_expands[ti].push_back(params);
                    push_tpc(params, rec->tile_pipe, rec->tile_bank);
                } else if (rec->op_kind == StepOpKind::MME) {
                    uint32_t ti = 0u;
                    if (!parse_tile_index(rec->op_name, ti) || ti >= 2u * n_local) { ok = false; break; }
                    const auto wit = bufs.op_weight_vas.find(pfx + rec->op_name);
                    if (wit == bufs.op_weight_vas.end()) { ok = false; break; }
                    lp.up_bank_vas[ti] = wit->second;
                    const uint32_t l     = ti / 2u;
                    const bool     is_w3 = (ti & 1u) != 0u;
                    const uint64_t a_va  = lp.x_bkt_va + uint64_t(l) * m_exp * h_row_bytes;
                    const uint64_t c_va  = lp.moe_gu_va + uint64_t(l) * m_exp * up_row_bytes +
                                           (is_w3 ? uint64_t(inter) * 2ULL : 0ULL);
                    push_mme(&pi.tmpl_up, a_va, wit->second, c_va, rec->tile_pipe, rec->tile_bank);
                    ++up_mme_cnt;
                }
            }
            if (!ok || up_mme_cnt != 2u * n_local) {
                free_plan_chains(dev, pi);
                return nullptr;
            }

            // 3. Compact SwiGLU over L * m_exp rows (waits for all up MMEs).
            push_tpc(make_swiglu_params(*swiglu_slot, lp.moe_gu_va, lp.route_w_va, lp.moe_act_va, inter, cap),
                     TilePipe::kOff, 0u);

            // 4. Ping-pong dsv4_moe_down (w2) with M_exp rows per expert.
            uint32_t dn_mme_cnt = 0u;
            for (const OpDispatchRecord* rec : lr.down) {
                if (rec->op_kind == StepOpKind::TPC) {
                    uint32_t ti = 0u;
                    if (!parse_expand_tile_index(rec->op_name, ti) || ti >= n_local) { ok = false; break; }
                    const ::ge::TpcKernelSlot* slot = d.executor().tpc_registry().find(rec->tpc_kernel_name);
                    if (slot == nullptr) { ok = false; break; }
                    ::ge::TpcLaunchParams params{};
                    params.kernel_text_hbm_va = slot->hbm_va;
                    params.small_vlm          = slot->image.small_vlm;
                    params.code_hash          = slot->code_hash != 0ULL ? slot->code_hash : slot->fnv1a_hash;
                    params.grid_size[0]       = rec->tpc_grid_x;
                    params.box_size[0]        = 1u;
                    if (!bufs.tpc_params_cb(*rec, params, &warn_err)) { ok = false; break; }
                    lp.down_expands[ti].push_back(params);
                    push_tpc(params, rec->tile_pipe, rec->tile_bank);
                } else if (rec->op_kind == StepOpKind::MME) {
                    uint32_t ti = 0u;
                    if (!parse_tile_index(rec->op_name, ti) || ti >= n_local) { ok = false; break; }
                    const auto wit = bufs.op_weight_vas.find(pfx + rec->op_name);
                    if (wit == bufs.op_weight_vas.end()) { ok = false; break; }
                    lp.down_bank_vas[ti] = wit->second;
                    const uint64_t a_va = lp.moe_act_va + uint64_t(ti) * m_exp * act_row_bytes;
                    const uint64_t c_va = lp.moe_rout_va + uint64_t(ti) * m_exp * h_row_bytes;
                    push_mme(&pi.tmpl_down, a_va, wit->second, c_va, rec->tile_pipe, rec->tile_bank);
                    ++dn_mme_cnt;
                }
            }
            if (!ok || dn_mme_cnt != n_local) {
                free_plan_chains(dev, pi);
                return nullptr;
            }

            if (!dev.prepare_chain(ops, lp.chain, chain_opts, &warn_err)) {
                if (rank == 0u) {
                    std::fprintf(stderr, "[WARN] compact_moe: L%d prepare_chain failed: %s (falling back to dense)\n",
                                 lid, warn_err.c_str());
                }
                free_plan_chains(dev, pi);
                return nullptr;
            }
            pi.layer_mask[static_cast<size_t>(lid)] = 1u;
            pi.layers.emplace(lid, std::move(lp));
        }

        pi.usable = !pi.layers.empty();
        if (pi.usable && rank == 0u && !logged_active) {
            logged_active = true;
            std::fprintf(stderr,
                         "[INFO] dsv41 compact_moe_mme: enabled (rows=%u, M_exp=%u, L=%u, cap=%u vs dense=%u, layers=%zu)\n",
                         rows, m_exp, n_local, cap, rows * n_local, pi.layers.size());
        }
        return pi.usable ? &pi : nullptr;
    }

    bool run_layer(::ge::DirectScalCard& dev, RankDriver& d, const CompactMoePlanIndex& pi, int32_t lid,
                   uint32_t rank, uint32_t world, uint32_t active_rows, std::string* err) {
        static const bool prof_on = []() { const char* v = std::getenv("BANZ_DSV41_PROF_STEP"); return v && v[0] == '1'; }();
        static thread_local double p_d2h = 0, p_route = 0, p_h2d = 0, p_chain = 0, p_ovf = 0;
        static thread_local uint64_t p_ovf_n = 0;
        if (prof_on && rank == 0u && lid == 0) { p_d2h = p_route = p_h2d = p_chain = p_ovf = 0; p_ovf_n = 0; }
        auto pt0 = prof_on && rank == 0u ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        auto pms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
        const CompactMoeLayerPlan& lp = pi.layers.at(lid);
        const size_t n_tk = size_t(lp.rows) * size_t(lp.top_k);
        const uint32_t eff_rows = std::min(active_rows, lp.rows);
        const size_t n_eff_tk = size_t(eff_rows) * size_t(lp.top_k);
        const size_t ids_bytes = n_eff_tk * sizeof(int32_t);
        const size_t w_bytes   = n_eff_tk * sizeof(float);
        const size_t w_off     = (ids_bytes + 63u) & ~size_t(63u);
        auto reset_host_buffers = [&]() {
            if (h_bkt_tok.size() != lp.cap) h_bkt_tok.resize(lp.cap);
            if (h_bkt_w.size() != lp.cap) h_bkt_w.resize(lp.cap);
            if (h_slot_row.size() != n_tk) h_slot_row.resize(n_tk);
            if (h_counts.size() != lp.n_local) h_counts.resize(lp.n_local);
            std::memset(h_bkt_tok.data(), 0xFF, lp.cap * sizeof(int32_t));
            std::memset(h_bkt_w.data(), 0, lp.cap * sizeof(float));
            std::memset(h_slot_row.data(), 0xFF, n_tk * sizeof(int32_t));
            std::memset(h_counts.data(), 0, lp.n_local * sizeof(uint32_t));
            if (h_ovf_by_e.size() < lp.n_local) h_ovf_by_e.resize(lp.n_local);
        };
        const int32_t* topk_ids_ptr = nullptr;
        const float*   topk_w_ptr   = nullptr;
        if (dev.scratch_host_ptr() != nullptr && dev.scratch_dev_va() != 0ULL && w_off + w_bytes <= dev.scratch_bytes()) {
            uint64_t tgt = 0u;
            if (!dev.submit_pdma_async(::ge::kPdmaDev2Host, dev.scratch_dev_va(), lp.topk_ids_va, ids_bytes,
                                       &tgt, err) ||
                !dev.submit_pdma_async(::ge::kPdmaDev2Host, dev.scratch_dev_va() + w_off, lp.topk_w_va, w_bytes,
                                       &tgt, err)) {
                return false;
            }
            // Hide 144 KiB host buffer clearing under the in-flight D2H PDMA transfer.
            reset_host_buffers();
            if (!dev.wait_pdma_cg(::ge::kPdmaDev2Host, tgt, 5000.0, err)) return false;
            const auto* sb = static_cast<const uint8_t*>(dev.scratch_host_ptr());
            topk_ids_ptr   = reinterpret_cast<const int32_t*>(sb);
            topk_w_ptr     = reinterpret_cast<const float*>(sb + w_off);
        } else {
            reset_host_buffers();
            h_topk_ids.resize(n_eff_tk);
            h_topk_w.resize(n_eff_tk);
            if (!copy_d2h(dev, lp.topk_ids_va, h_topk_ids.data(), ids_bytes, err)) return false;
            if (!copy_d2h(dev, lp.topk_w_va, h_topk_w.data(), w_bytes, err)) return false;
            topk_ids_ptr = h_topk_ids.data();
            topk_w_ptr   = h_topk_w.data();
        }
        auto pt1 = prof_on && rank == 0u ? std::chrono::steady_clock::now() : pt0;
        if (prof_on && rank == 0u) p_d2h += pms(pt0, pt1);

        bool any_ovf = false;
        const bool pow2_world = (world > 0u) && ((world & (world - 1u)) == 0u);
        const uint32_t w_mask = world - 1u;
        const uint32_t w_shift = pow2_world ? static_cast<uint32_t>(__builtin_ctz(world)) : 0u;
        const uint32_t top_k = lp.top_k;
        const uint32_t m_exp = lp.m_exp;
        const uint32_t n_local = lp.n_local;
        int32_t* const bkt_tok_p = h_bkt_tok.data();
        float*   const bkt_w_p   = h_bkt_w.data();
        int32_t* const slot_row_p = h_slot_row.data();
        uint32_t* const counts_p  = h_counts.data();

        for (uint32_t tok = 0u; tok < eff_rows; ++tok) {
            const size_t base_tk = size_t(tok) * top_k;
            for (uint32_t k = 0u; k < top_k; ++k) {
                const size_t tk = base_tk + k;
                const int32_t eid = topk_ids_ptr[tk];
                if (eid < 0) continue;
                const uint32_t ueid = static_cast<uint32_t>(eid);
                const uint32_t rem = pow2_world ? (ueid & w_mask) : (ueid % world);
                if (rem != rank) continue;
                const uint32_t l = pow2_world ? (ueid >> w_shift) : (ueid / world);
                if (l >= n_local) continue;
                const uint32_t c = counts_p[l]++;
                const float w = topk_w_ptr[tk];
                if (c < m_exp) {
                    const uint32_t row = l * m_exp + c;
                    bkt_tok_p[row] = static_cast<int32_t>(tok);
                    bkt_w_p[row]   = w;
                    slot_row_p[tk] = static_cast<int32_t>(row);
                } else {
                    h_ovf_by_e[l].push_back({static_cast<uint32_t>(tk), static_cast<int32_t>(tok), w});
                    any_ovf = true;
                }
            }
        }

        const size_t b_tok  = lp.cap * sizeof(int32_t);
        const size_t b_w    = lp.cap * sizeof(float);
        const size_t b_sr   = n_tk * sizeof(int32_t);
        const size_t off_w  = (b_tok + 63u) & ~size_t(63u);
        const size_t off_sr = (off_w + b_w + 63u) & ~size_t(63u);
        const bool can_async_h2d = (dev.scratch_host_ptr() != nullptr && dev.scratch_dev_va() != 0ULL &&
                                    off_sr + b_sr <= dev.scratch_bytes());
        uint64_t h2d_tgt = 0u;
        if (can_async_h2d) {
            auto* sb = static_cast<uint8_t*>(dev.scratch_host_ptr());
            std::memcpy(sb, bkt_tok_p, b_tok);
            std::memcpy(sb + off_w, bkt_w_p, b_w);
            // Submit bkt_tok + route_w H2D early so they transfer in parallel with overflow packing.
            if (!dev.submit_pdma_async(::ge::kPdmaHost2Dev, lp.bkt_tok_va, dev.scratch_dev_va(), b_tok,
                                       &h2d_tgt, err) ||
                !dev.submit_pdma_async(::ge::kPdmaHost2Dev, lp.route_w_va, dev.scratch_dev_va() + off_w, b_w,
                                       &h2d_tgt, err)) {
                for (auto& v : h_ovf_by_e) v.clear();
                return false;
            }
        }

        size_t n_ovf_used = 0u;
        uint32_t ovf_rows_tot = 0u;
        if (any_ovf) {
            uint32_t cursor = lp.cap;
            for (uint32_t l = 0u; l < lp.n_local; ++l) {
                auto& vec = h_ovf_by_e[l];
                if (vec.empty()) continue;
                for (size_t off = 0u; off < vec.size(); off += lp.m_exp) {
                    const size_t cnt = std::min<size_t>(lp.m_exp, vec.size() - off);
                    const uint32_t m_rows = (cnt <= 32u && pi.has_ovf32)
                                                ? 32u
                                                : ((cnt <= 64u && pi.has_ovf64) ? 64u : lp.m_exp);
                    if (cursor + m_rows - lp.cap > lp.max_ovf) {
                        if (err != nullptr) *err = "compact_moe: overflow rows exceeded moe_rout tail";
                        for (auto& v : h_ovf_by_e) v.clear();
                        return false;
                    }
                    if (n_ovf_used >= h_ovf_chunks.size()) h_ovf_chunks.emplace_back();
                    OvfChunk& ch = h_ovf_chunks[n_ovf_used++];
                    ch.local_e  = l;
                    ch.row_base = cursor;
                    ch.m_rows   = m_rows;
                    ch.ovf_off  = ovf_rows_tot;
                    if (ch.tok.size() != m_rows) ch.tok.resize(m_rows);
                    if (ch.w.size() != m_rows) ch.w.resize(m_rows);
                    std::memset(ch.tok.data(), 0xFF, m_rows * sizeof(int32_t));
                    std::memset(ch.w.data(), 0, m_rows * sizeof(float));
                    for (size_t j = 0u; j < cnt; ++j) {
                        ch.tok[j] = vec[off + j].tok;
                        ch.w[j]   = vec[off + j].w;
                        slot_row_p[vec[off + j].tk] = static_cast<int32_t>(cursor + j);
                    }
                    cursor       += m_rows;
                    ovf_rows_tot += m_rows;
                }
                vec.clear();
            }
        }
        h_ovf_chunks.resize(n_ovf_used);

        auto pt2 = prof_on && rank == 0u ? std::chrono::steady_clock::now() : pt1;
        if (prof_on && rank == 0u) p_route += pms(pt1, pt2);
        uint64_t sr_tgt = 0u;
        bool sr_pending = false;
        if (can_async_h2d) {
            if (!dev.wait_pdma_cg(::ge::kPdmaHost2Dev, h2d_tgt, 5000.0, err)) {
                return false;
            }
            auto* sb = static_cast<uint8_t*>(dev.scratch_host_ptr());
            std::memcpy(sb + off_sr, slot_row_p, b_sr);
            if (!dev.submit_pdma_async(::ge::kPdmaHost2Dev, lp.slot_row_va, dev.scratch_dev_va() + off_sr, b_sr,
                                       &sr_tgt, err)) {
                return false;
            }
            sr_pending = true;
        } else {
            if (!copy_h2d(dev, lp.bkt_tok_va, bkt_tok_p, b_tok, err)) return false;
            if (!copy_h2d(dev, lp.route_w_va, bkt_w_p, b_w, err)) return false;
            if (!copy_h2d(dev, lp.slot_row_va, slot_row_p, b_sr, err)) return false;
        }

        auto pt3 = prof_on && rank == 0u ? std::chrono::steady_clock::now() : pt2;
        if (prof_on && rank == 0u) p_h2d += pms(pt2, pt3);
        static const bool async_main_chain = []() noexcept {
            const char* v = std::getenv("BANZ_DSV41_COMPACT_MOE_ASYNC");
            return v == nullptr || v[0] != '0';
        }();
        static const bool batch_ovf_on = []() noexcept {
            const char* v = std::getenv("BANZ_DSV41_BATCH_OVF");
            return v == nullptr || v[0] != '0';
        }();
        const bool can_async_main = async_main_chain && dev.has_async_chain();
        bool main_chain_inflight = false;
        if (can_async_main) {
            // Submit main chain asynchronously on force-ordered compute0 stream:
            // - if no overflow: StepExecutor's moe_combine follows in-order with 0 host wait!
            // - if overflow: host builds ovf_ops + packs h_bkt_tok/w while lp.chain runs on silicon!
            if (!dev.launch_chain_async(lp.chain, err)) return false;
            main_chain_inflight = !h_ovf_chunks.empty();
            if (sr_pending && !dev.wait_pdma_cg(::ge::kPdmaHost2Dev, sr_tgt, 5000.0, err)) return false;
        } else {
            if (sr_pending && !dev.wait_pdma_cg(::ge::kPdmaHost2Dev, sr_tgt, 5000.0, err)) return false;
            if (!dev.launch_chain_sync(lp.chain, nullptr, err, 5000.0)) return false;
        }
        auto pt4 = prof_on && rank == 0u ? std::chrono::steady_clock::now() : pt3;
        if (prof_on && rank == 0u) p_chain += pms(pt3, pt4);

        if (!h_ovf_chunks.empty()) {
            const ::ge::TpcKernelSlot* swiglu_slot = d.executor().tpc_registry().find("banz_dsv4_swiglu_q32_bf16");
            if (swiglu_slot == nullptr) {
                if (main_chain_inflight) { std::string we; (void)dev.wait_chain(&we, 5000.0); }
                if (err != nullptr) *err = "compact_moe: missing swiglu kernel for overflow";
                return false;
            }
            const uint64_t h_row_bytes   = uint64_t(lp.hidden) * 2ULL;
            const uint64_t up_row_bytes  = uint64_t(2u * lp.inter) * 2ULL;
            const uint64_t act_row_bytes = uint64_t(lp.inter) * 2ULL;
            const uint32_t n_ovf         = static_cast<uint32_t>(h_ovf_chunks.size());
            const uint32_t total_ovf     = ovf_rows_tot;

            // Fast zero-alloc single-chain batched overflow: dedicated ovf_tok_va/ovf_w_va are disjoint
            // from lp.chain's bkt_tok_va/route_w_va, so H2D + ECB compile + async submit all overlap
            // with lp.chain on silicon with ZERO host sync stalls!
            bool ran_batched_ovf = false;
            if (batch_ovf_on && total_ovf > 0u && total_ovf <= lp.cap) {
                for (uint32_t c = 0u; c < n_ovf; ++c) {
                    const OvfChunk& oc = h_ovf_chunks[c];
                    std::memcpy(h_bkt_tok.data() + oc.ovf_off, oc.tok.data(), oc.m_rows * sizeof(int32_t));
                    std::memcpy(h_bkt_w.data() + oc.ovf_off, oc.w.data(), oc.m_rows * sizeof(float));
                }

                // Kick disjoint ovf_tok/ovf_w H2D right now while lp.chain runs on silicon.
                const size_t ob_tok = total_ovf * sizeof(int32_t);
                const size_t ob_w   = total_ovf * sizeof(float);
                const size_t o_off  = (ob_tok + 63u) & ~size_t(63u);
                const bool use_scr_ovf = dev.scratch_host_ptr() != nullptr && dev.scratch_dev_va() != 0ULL &&
                                         o_off + ob_w <= dev.scratch_bytes();
                uint64_t ovf_h2d_tgt = 0u;
                if (use_scr_ovf) {
                    auto* sb = static_cast<uint8_t*>(dev.scratch_host_ptr());
                    std::memcpy(sb, h_bkt_tok.data(), ob_tok);
                    std::memcpy(sb + o_off, h_bkt_w.data(), ob_w);
                    if (!dev.submit_pdma_async(::ge::kPdmaHost2Dev, lp.ovf_tok_va, dev.scratch_dev_va(),
                                               ob_tok, &ovf_h2d_tgt, err) ||
                        !dev.submit_pdma_async(::ge::kPdmaHost2Dev, lp.ovf_w_va,
                                               dev.scratch_dev_va() + o_off, ob_w, &ovf_h2d_tgt, err)) {
                        return false;
                    }
                } else {
                    if (!copy_h2d(dev, lp.ovf_tok_va, h_bkt_tok.data(), ob_tok, err)) return false;
                    if (!copy_h2d(dev, lp.ovf_w_va, h_bkt_w.data(), ob_w, err)) return false;
                }

                h_ovf_ops.clear();
                if (h_ovf_ops.capacity() < size_t(n_ovf) * 8u + 4u) h_ovf_ops.reserve(size_t(n_ovf) * 8u + 4u);
                auto& ovf_ops = h_ovf_ops;
                uint8_t prev_grp = 0xFFu;
                bool seen_mme = false;
                ::ge::ChainBarrierMode group_wait = ::ge::ChainBarrierMode::kNone;
                static const bool ovf_pipe_on = []() noexcept {
                    const char* v = std::getenv("BANZ_DSV41_OVF_PIPE");
                    return v == nullptr || v[0] != '0';
                }();
                auto push_tpc = [&](const ::ge::TpcLaunchParams& p, TilePipe pipe, uint8_t bank) {
                    ::ge::ChainOpSpec cop{};
                    cop.engine_group = ::ge::kScalGroupTpc;
                    bool same = false;
                    ::ge::ChainBarrierMode w = pipe_barrier(pipe, bank, prev_grp, group_wait, same);
                    if (w == ::ge::ChainBarrierMode::kWaitMme && !seen_mme) w = ::ge::ChainBarrierMode::kNone;
                    cop.wait_before = w;
                    if (same) {
                        cop.flags = static_cast<uint8_t>(cop.flags | ::ge::kChainOpSameGroupAsPrev);
                    } else {
                        group_wait = w;
                    }
                    cop.tpc = p;
                    ovf_ops.push_back(std::move(cop));
                    prev_grp = ::ge::kScalGroupTpc;
                };
                auto push_mme = [&](const ::ge::MmeDescriptorTemplate* tmpl, uint64_t a, uint64_t b, uint64_t c,
                                    TilePipe pipe, uint8_t bank) {
                    ::ge::ChainOpSpec cop{};
                    cop.engine_group = ::ge::kScalGroupMme;
                    bool same = false;
                    ::ge::ChainBarrierMode w = pipe_barrier(pipe, bank, prev_grp, group_wait, same);
                    cop.wait_before = w;
                    if (same) {
                        cop.flags = static_cast<uint8_t>(cop.flags | ::ge::kChainOpSameGroupAsPrev);
                    } else {
                        group_wait = w;
                    }
                    cop.mme_tmpl   = tmpl;
                    cop.mme_addr_a = a;
                    cop.mme_addr_b = b;
                    cop.mme_addr_c = c;
                    ovf_ops.push_back(std::move(cop));
                    prev_grp = ::ge::kScalGroupMme;
                    seen_mme = true;
                };

                struct OvfTile {
                    const std::vector<::ge::TpcLaunchParams>* expands      = nullptr;
                    const ::ge::MmeDescriptorTemplate*        tmpl         = nullptr;
                    uint64_t                                  bank_va      = 0ULL;
                    uint64_t                                  orig_bank_va = 0ULL;
                    uint32_t                                  c_idx        = 0u;
                    uint32_t                                  c_end        = 0u;
                    bool                                      is_up        = false;
                    bool                                      is_w3        = false;
                };
                auto emit_x = [&](const OvfTile& t, TilePipe lead, uint8_t bank) {
                    const auto& exps = *t.expands;
                    const bool remap = (t.bank_va != 0ULL && t.orig_bank_va != 0ULL && t.bank_va != t.orig_bank_va);
                    for (size_t j = 0u; j < exps.size(); ++j) {
                        if (!remap) {
                            push_tpc(exps[j], j == 0u ? lead : TilePipe::kExpandSibling, bank);
                        } else {
                            ::ge::TpcLaunchParams p = exps[j];
                            for (::ge::BlockTpcTensor& bt : p.tensors) {
                                const uint64_t tva = uint64_t(bt.base_addr_low) | (uint64_t(bt.base_addr_high) << 32u);
                                if (tva == t.orig_bank_va) {
                                    bt.base_addr_low  = static_cast<uint32_t>(t.bank_va & 0xFFFFFFFFULL);
                                    bt.base_addr_high = static_cast<uint32_t>(t.bank_va >> 32u);
                                }
                            }
                            push_tpc(p, j == 0u ? lead : TilePipe::kExpandSibling, bank);
                        }
                    }
                };
                auto emit_t = [&](const OvfTile& t, TilePipe lead, uint8_t bank) {
                    for (uint32_t c = t.c_idx; c < t.c_end; ++c) {
                        const OvfChunk& oc = h_ovf_chunks[c];
                        const ::ge::MmeDescriptorTemplate* tmpl =
                            t.is_up ? pi.ovf_up_tmpl(oc.m_rows) : pi.ovf_dn_tmpl(oc.m_rows);
                        const uint64_t a_va = t.is_up
                            ? (lp.x_bkt_va + uint64_t(oc.ovf_off) * h_row_bytes)
                            : (lp.moe_act_va + uint64_t(oc.ovf_off) * act_row_bytes);
                        const uint64_t c_va = t.is_up
                            ? (lp.moe_gu_va + uint64_t(oc.ovf_off) * up_row_bytes +
                               (t.is_w3 ? uint64_t(lp.inter) * 2ULL : 0ULL))
                            : (lp.moe_rout_va + uint64_t(oc.row_base) * h_row_bytes);
                        push_mme(tmpl, a_va, t.bank_va, c_va,
                                 c == t.c_idx ? lead : TilePipe::kMmeSibling, bank);
                    }
                };
                auto emit_ovf_tiles = [&](const std::vector<OvfTile>& tiles) {
                    for (size_t s = 0u; s < tiles.size();) {
                        size_t e = s + 1u;
                        if (ovf_pipe_on && tiles[s].bank_va != 0ULL && !tiles[s].expands->empty()) {
                            while (e < tiles.size() && tiles[e].bank_va != 0ULL && !tiles[e].expands->empty() &&
                                   tiles[e].bank_va != tiles[e - 1u].bank_va) {
                                ++e;
                            }
                        }
                        const size_t n = e - s;
                        if (n < 2u) {
                            emit_x(tiles[s], TilePipe::kOff, 0u);
                            emit_t(tiles[s], TilePipe::kOff, 0u);
                        } else {
                            auto bank_of = [](size_t i) noexcept -> uint8_t {
                                return static_cast<uint8_t>((i & 1u) + 1u);
                            };
                            emit_x(tiles[s], TilePipe::kOff, bank_of(0u));
                            emit_x(tiles[s + 1u], TilePipe::kExpandLead, bank_of(1u));
                            for (size_t i = 0u; i < n; ++i) {
                                emit_t(tiles[s + i],
                                       i + 1u == n ? TilePipe::kMmeLead : TilePipe::kMmeSibling,
                                       bank_of(i));
                                if (i + 2u < n) {
                                    emit_x(tiles[s + i + 2u], TilePipe::kExpandLead, bank_of(i + 2u));
                                }
                            }
                        }
                        s = e;
                    }
                };

                // 1. Gather all overflow rows into dead `x_bkt_va` using disjoint `ovf_tok_va`.
                push_tpc(make_gather_params(lp.ffn_in_q8_va, lp.rows, lp.ovf_tok_va, lp.x_bkt_va,
                                            lp.dummy_sc_va, lp.hidden, total_ovf),
                         TilePipe::kOff, 0u);

                // 2. Up projections (w1, w3) grouped by consecutive chunks, ping-ponged across alternating SRAM banks.
                std::vector<OvfTile> up_tiles;
                up_tiles.reserve(size_t(n_ovf) * 2u);
                uint32_t c_idx = 0u;
                while (c_idx < n_ovf) {
                    const uint32_t e_id = h_ovf_chunks[c_idx].local_e;
                    uint32_t c_end = c_idx + 1u;
                    while (c_end < n_ovf && h_ovf_chunks[c_end].local_e == e_id) ++c_end;
                    const uint32_t t_w1 = e_id * 2u;
                    const uint32_t t_w3 = e_id * 2u + 1u;
                    up_tiles.push_back(OvfTile{&lp.up_expands[t_w1], &pi.tmpl_up, lp.up_bank_vas[t_w1],
                                               lp.up_bank_vas[t_w1], c_idx, c_end, true, false});
                    up_tiles.push_back(OvfTile{&lp.up_expands[t_w3], &pi.tmpl_up, lp.up_bank_vas[t_w3],
                                               lp.up_bank_vas[t_w3], c_idx, c_end, true, true});
                    c_idx = c_end;
                }
                emit_ovf_tiles(up_tiles);

                // 3. Single SwiGLU over all `total_ovf` rows using disjoint `ovf_w_va`.
                push_tpc(make_swiglu_params(*swiglu_slot, lp.moe_gu_va, lp.ovf_w_va, lp.moe_act_va,
                                            lp.inter, total_ovf),
                         TilePipe::kOff, 0u);

                // 4. Down projections (w2) grouped by expert, strictly ping-ponged across alternating SRAM banks.
                const uint64_t dn_b0 = !lp.down_bank_vas.empty() ? lp.down_bank_vas[0] : 0ULL;
                const uint64_t dn_b1 = lp.down_bank_vas.size() > 1u ? lp.down_bank_vas[1] : 0ULL;
                const bool can_ping_dn = (dn_b0 != 0ULL && dn_b1 != 0ULL && dn_b0 != dn_b1);
                std::vector<OvfTile> dn_tiles;
                dn_tiles.reserve(n_ovf);
                c_idx = 0u;
                while (c_idx < n_ovf) {
                    const uint32_t e_id = h_ovf_chunks[c_idx].local_e;
                    uint32_t c_end = c_idx + 1u;
                    while (c_end < n_ovf && h_ovf_chunks[c_end].local_e == e_id) ++c_end;
                    const uint32_t t_w2 = e_id;
                    const uint64_t orig_va = lp.down_bank_vas[t_w2];
                    const uint64_t want_va = (can_ping_dn && orig_va != 0ULL)
                                                 ? ((dn_tiles.size() & 1u) ? dn_b1 : dn_b0)
                                                 : orig_va;
                    dn_tiles.push_back(OvfTile{&lp.down_expands[t_w2], &pi.tmpl_down, want_va, orig_va,
                                               c_idx, c_end, false, false});
                    c_idx = c_end;
                }
                emit_ovf_tiles(dn_tiles);

                // Wait only for the tiny ovf_tok/ovf_w PDMA (never wait for lp.chain!), then enqueue
                // ovf_ops asynchronously right behind lp.chain on force-ordered compute0!
                if (use_scr_ovf && !dev.wait_pdma_cg(::ge::kPdmaHost2Dev, ovf_h2d_tgt, 5000.0, err)) {
                    return false;
                }
                auto ovf_opts = default_chain_opts();
                ovf_opts.enable_qman_delta_compaction = false;
                ovf_opts.enable_qman_compaction      = true;
                std::string batch_err;
                const bool ovf_ok = can_async_main
                                        ? dev.launch_temp_chain_async(ovf_ops, ovf_opts, &batch_err, 5000.0)
                                        : dev.launch_temp_chain_sync(ovf_ops, ovf_opts, &batch_err, 5000.0);
                if (ovf_ok) {
                    ovf_chunks_run += n_ovf;
                    ran_batched_ovf = true;
                    main_chain_inflight = false;
                } else if (dev.poisoned()) {
                    if (err != nullptr) *err = batch_err;
                    return false;
                }
            }

            if (!ran_batched_ovf) {
                if (main_chain_inflight) {
                    if (!dev.wait_chain(err, 5000.0)) return false;
                    main_chain_inflight = false;
                }
                for (const OvfChunk& ch : h_ovf_chunks) {
                    const uint32_t mr = ch.m_rows > 0u ? ch.m_rows : lp.m_exp;
                    const ::ge::MmeDescriptorTemplate& up_t = *pi.ovf_up_tmpl(mr);
                    const ::ge::MmeDescriptorTemplate& dn_t = *pi.ovf_dn_tmpl(mr);
                    if (!copy_h2d(dev, lp.ovf_tok_va, ch.tok.data(), mr * sizeof(int32_t), err)) return false;
                    if (!copy_h2d(dev, lp.ovf_w_va, ch.w.data(), mr * sizeof(float), err)) return false;
                    const uint32_t t_w1 = ch.local_e * 2u;
                    const uint32_t t_w3 = ch.local_e * 2u + 1u;
                    const uint32_t t_w2 = ch.local_e;
                    const auto gather_p = make_gather_params(lp.ffn_in_q8_va, lp.rows, lp.ovf_tok_va, lp.ovf_x_va,
                                                             lp.dummy_sc_va, lp.hidden, mr);
                    if (!dev.launch_tpc_sync(gather_p, nullptr, err)) return false;
                    for (const auto& ep : lp.up_expands[t_w1]) {
                        if (!dev.launch_tpc_sync(ep, nullptr, err)) return false;
                    }
                    if (!dev.launch_mme_sync(up_t, lp.ovf_x_va, lp.up_bank_vas[t_w1], lp.ovf_gu_va, nullptr, err)) {
                        return false;
                    }
                    for (const auto& ep : lp.up_expands[t_w3]) {
                        if (!dev.launch_tpc_sync(ep, nullptr, err)) return false;
                    }
                    if (!dev.launch_mme_sync(up_t, lp.ovf_x_va, lp.up_bank_vas[t_w3],
                                             lp.ovf_gu_va + uint64_t(lp.inter) * 2ULL, nullptr, err)) {
                        return false;
                    }
                    const auto swiglu_p = make_swiglu_params(*swiglu_slot, lp.ovf_gu_va, lp.ovf_w_va, lp.ovf_act_va,
                                                             lp.inter, mr);
                    if (!dev.launch_tpc_sync(swiglu_p, nullptr, err)) return false;
                    for (const auto& ep : lp.down_expands[t_w2]) {
                        if (!dev.launch_tpc_sync(ep, nullptr, err)) return false;
                    }
                    if (!dev.launch_mme_sync(dn_t, lp.ovf_act_va, lp.down_bank_vas[t_w2],
                                             lp.moe_rout_va + uint64_t(ch.row_base) * h_row_bytes, nullptr, err)) {
                        return false;
                    }
                    ++ovf_chunks_run;
                }
            }
        }
        if (prof_on && rank == 0u) {
            auto pt5 = std::chrono::steady_clock::now();
            p_ovf += pms(pt4, pt5);
            p_ovf_n += h_ovf_chunks.size();
            if (lid == 39) {
                std::fprintf(stderr, "[PROF_CM] rows=%u eff=%u d2h=%.1f route=%.1f h2d=%.1f chain=%.1f ovf=%.1f ovf_n=%llu tot=%.1f ms\n",
                             lp.rows, eff_rows, p_d2h, p_route, p_h2d, p_chain, p_ovf,
                             static_cast<unsigned long long>(p_ovf_n), p_d2h + p_route + p_h2d + p_chain + p_ovf);
            }
        }
        return true;
    }
};

} // namespace banz::dsv41


