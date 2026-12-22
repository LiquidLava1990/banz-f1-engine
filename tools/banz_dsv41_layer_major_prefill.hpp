// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: Layer-Major Multi-Chunk Prefill MoE Unpack-Once (`BANZ_DSV41_LAYER_MAJOR_PREFILL=1`).
//
// Standard chunked prefill runs all 40 layers on chunk 0, then all 40 layers on chunk 1..C-1,
// unpacking all 96 local MXFP4 routed experts C times per prompt (e.g. 4x on 8K cold prefill).
// Layer-Major prefill flips the outer loop to layer-major while preserving 100% bit-exact causality:
//   - Prologue (embedding_lookup): C chunks (descending so chunk 0 remains hot in arena)
//   - Per layer L = 0..39:
//       * Phase 1 (Engram + Attention + Indexer + mHC + Router): chunks c = 0..C-1 ascending
//         (bit-exact KV ring/tail/compressed causality and monotonic Engram state!)
//       * Phase 2 (CompactMoE): ONE multi-chunk Tight-M Dual-MME Quad-SRAM pass over all
//         C * chunk_rows tokens -> unpacks all 96 local experts ONCE per layer!
//       * Phase 3 (Combine + Shared Expert + FFN AR + mHC Post-FFN): chunks c = C-1..0 descending
//         (chunk C-1 starts hot in arena; chunk 0 ends hot in arena for layer L+1!)
//   - Epilogue (final_norm + lm_head): only chunks requesting logits/greedy/topk.
//
// Composes cleanly with Plan B (`BANZ_DSV41_STEP_SHARED_TP4=1`), MME Indexer, MME Attention,
// Dense FP8, RoCE kSob, and DSpark/MTP hidden taps. Default OFF (`=0`) for strict A/B gating.
#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

#include "banz/activation_plan.hpp"
#include "banz/hw_direct_scal.hpp"
#include "banz/step_executor.hpp"
#include "banz_dsv41_compact_moe.hpp"

namespace banz::dsv41 {

inline bool layer_major_prefill_on() noexcept {
    const char* v = std::getenv("BANZ_DSV41_LAYER_MAJOR_PREFILL");
    return v != nullptr && v[0] == '1' && v[1] == '\0';
}

inline uint32_t layer_major_max_chunks() noexcept {
    const char* v = std::getenv("BANZ_DSV41_LAYER_MAJOR_MAX_CHUNKS");
    if (v == nullptr || v[0] == '\0') return 4u;
    char* end = nullptr;
    const unsigned long long n = std::strtoull(v, &end, 10);
    if (end == v || *end != '\0') return 4u;
    return static_cast<uint32_t>(std::clamp<unsigned long long>(n, 2ull, 8ull));
}

inline bool layer_major_prof_on() noexcept {
    const char* v = std::getenv("BANZ_DSV41_PROF_STEP");
    return v != nullptr && v[0] == '1';
}

// ============================================================================
// Pure-CPU Op-Range & Chunk Planners (unit-tested independently of hardware)
// ============================================================================

struct LayerMajorLayerOps {
    int32_t layer_idx       = -1;
    size_t  begin_op        = 0u;
    size_t  moe_route_end   = 0u; // exclusive: [begin_op, moe_route_end) is Phase 1
    size_t  moe_combine_beg = 0u; // inclusive: [moe_combine_beg, end_op) is Phase 3
    size_t  end_op          = 0u;
};

struct LayerMajorOpSlices {
    bool                           valid            = false;
    size_t                         prologue_begin   = 0u;
    size_t                         prologue_end     = 0u;
    size_t                         epilogue_begin   = 0u;
    size_t                         epilogue_end     = 0u;
    std::vector<LayerMajorLayerOps> layers;
    std::string                    refusal_reason;
};

// Partitions a compiled backbone `StepExecTrace::ops` vector into Prologue, per-layer
// Phase 1 (`[begin, moe_route + 1)`) and Phase 3 (`[moe_combine, end)`), and Epilogue.
// Strictly fail-closed if any layer lacks `moe_route` / `moe_combine` or ops are non-contiguous.
inline LayerMajorOpSlices build_layer_major_op_slices(const std::vector<OpDispatchRecord>& ops) {
    LayerMajorOpSlices out{};
    if (ops.empty()) {
        out.refusal_reason = "empty op trace";
        return out;
    }

    size_t idx = 0u;
    out.prologue_begin = 0u;
    while (idx < ops.size() && ops[idx].layer_idx == -1) {
        ++idx;
    }
    out.prologue_end = idx;

    while (idx < ops.size() && ops[idx].layer_idx >= 0) {
        const int32_t lid = ops[idx].layer_idx;
        if (!out.layers.empty() && lid <= out.layers.back().layer_idx) {
            out.refusal_reason = "non-monotonic layer_idx at L" + std::to_string(lid);
            return out;
        }
        LayerMajorLayerOps lo{};
        lo.layer_idx = lid;
        lo.begin_op  = idx;
        size_t route_pos   = SIZE_MAX;
        size_t combine_pos = SIZE_MAX;
        while (idx < ops.size() && ops[idx].layer_idx == lid) {
            if (ops[idx].op_name == "moe_route") {
                if (route_pos != SIZE_MAX) {
                    out.refusal_reason = "duplicate moe_route at L" + std::to_string(lid);
                    return out;
                }
                route_pos = idx;
            } else if (ops[idx].op_name == "moe_combine") {
                if (combine_pos != SIZE_MAX) {
                    out.refusal_reason = "duplicate moe_combine at L" + std::to_string(lid);
                    return out;
                }
                combine_pos = idx;
            }
            ++idx;
        }
        lo.end_op = idx;
        if (route_pos == SIZE_MAX || combine_pos == SIZE_MAX || !(route_pos < combine_pos)) {
            out.refusal_reason = "missing or out-of-order moe_route/moe_combine at L" + std::to_string(lid);
            return out;
        }
        lo.moe_route_end   = route_pos + 1u;
        lo.moe_combine_beg = combine_pos;
        out.layers.push_back(lo);
    }

    out.epilogue_begin = idx;
    while (idx < ops.size() && ops[idx].layer_idx == -2) {
        ++idx;
    }
    out.epilogue_end = idx;
    if (idx != ops.size()) {
        out.refusal_reason = "unexpected trailing op with layer_idx=" + std::to_string(ops[idx].layer_idx);
        return out;
    }
    if (out.layers.empty()) {
        out.refusal_reason = "no transformer layers in op trace";
        return out;
    }
    out.valid = true;
    return out;
}

struct LayerMajorChunkRowDesc {
    uint32_t slot_id     = 0u;
    int32_t  pos         = -1;
    int32_t  rope_pos    = -1;
    uint32_t tree_meta   = 0u;
    bool     has_embed   = false;
    bool     want_logits = false;
    bool     want_tap    = false;
};

struct LayerMajorChunkPlan {
    bool                  eligible        = false;
    uint32_t              slot_id         = 0u;
    int32_t               first_pos       = 0;
    uint32_t              chunk_rows      = 0u;
    uint32_t              num_chunks      = 0u;
    uint32_t              covered_rows    = 0u; // rows executed via layer-major
    uint32_t              tail_rows       = 0u; // trailing rows <= chunk_rows/2 handed to standard step_batched
    std::vector<uint32_t> chunk_active_rows;    // [num_chunks], each in (0, chunk_rows]
    std::vector<uint8_t>  chunk_want_logits;    // [num_chunks]
    std::string           refusal_reason;
};

// Pure-CPU eligibility & chunk partition planner for Layer-Major prefill.
// Covers `C >= 2` chunks of `chunk_rows` on a single strictly monotonic slot.
// If the prompt has a trailing remainder `rem > chunk_rows / 2` (same padded bucket `chunk_rows`),
// the tail chunk is included directly; if `0 < rem <= chunk_rows / 2`, the full chunks run
// layer-major and the small tail hands off cleanly to standard `step_batched`.
inline LayerMajorChunkPlan plan_layer_major_chunks(const LayerMajorChunkRowDesc* rows,
                                                   size_t n_rows,
                                                   uint32_t chunk_rows,
                                                   uint32_t max_chunks,
                                                   uint32_t max_slots,
                                                   uint32_t padded_bucket) {
    LayerMajorChunkPlan out{};
    if (rows == nullptr || n_rows == 0u) {
        out.refusal_reason = "empty rows";
        return out;
    }
    if (chunk_rows < 256u || (chunk_rows & (chunk_rows - 1u)) != 0u) {
        out.refusal_reason = "chunk_rows must be power-of-2 >= 256";
        return out;
    }
    if (padded_bucket != 0u && padded_bucket != chunk_rows) {
        out.refusal_reason = "padded_bucket != chunk_rows";
        return out;
    }
    if (n_rows <= static_cast<size_t>(chunk_rows)) {
        out.refusal_reason = "n_rows <= chunk_rows (single chunk)";
        return out;
    }
    if (max_chunks < 2u) {
        out.refusal_reason = "max_chunks < 2";
        return out;
    }

    const uint32_t slot0 = rows[0].slot_id;
    const int32_t  pos0  = rows[0].pos;
    if (slot0 >= max_slots || pos0 < 0) {
        out.refusal_reason = "invalid initial slot_id or pos";
        return out;
    }
    for (size_t i = 0u; i < n_rows; ++i) {
        const auto& r = rows[i];
        if (r.slot_id != slot0) {
            out.refusal_reason = "multi-slot batch";
            return out;
        }
        if (r.pos != pos0 + static_cast<int32_t>(i)) {
            out.refusal_reason = "non-monotonic positions";
            return out;
        }
        if (r.tree_meta != 0u) {
            out.refusal_reason = "tree_meta active";
            return out;
        }
        if (r.has_embed) {
            out.refusal_reason = "vision embed present";
            return out;
        }
        if (r.rope_pos >= 0 && r.rope_pos != r.pos) {
            out.refusal_reason = "custom rope_pos active";
            return out;
        }
    }

    // Partition into up to `max_chunks` chunks of `chunk_rows`.
    const size_t full_chunks = n_rows / static_cast<size_t>(chunk_rows);
    const size_t rem         = n_rows % static_cast<size_t>(chunk_rows);
    uint32_t use_chunks = 0u;
    size_t   covered    = 0u;
    if (full_chunks >= max_chunks) {
        use_chunks = max_chunks;
        covered    = static_cast<size_t>(use_chunks) * static_cast<size_t>(chunk_rows);
    } else if (rem > static_cast<size_t>(chunk_rows) / 2u) {
        use_chunks = static_cast<uint32_t>(full_chunks + 1u);
        covered    = n_rows;
    } else if (full_chunks >= 2u) {
        use_chunks = static_cast<uint32_t>(full_chunks);
        covered    = full_chunks * static_cast<size_t>(chunk_rows);
    } else {
        // e.g. n_rows = 2200 -> 1 full chunk + 152 tail: too small for multi-chunk unpack-once
        out.refusal_reason = "fewer than 2 full-bucket chunks";
        return out;
    }

    // Fail-closed if any non-final covered chunk requests MTP hidden tap (only last chunk taps).
    const size_t last_chunk_beg = static_cast<size_t>(use_chunks - 1u) * static_cast<size_t>(chunk_rows);
    for (size_t i = 0u; i < last_chunk_beg; ++i) {
        if (rows[i].want_tap) {
            out.refusal_reason = "non-final chunk requests MTP tap";
            return out;
        }
    }

    out.eligible     = true;
    out.slot_id      = slot0;
    out.first_pos    = pos0;
    out.chunk_rows   = chunk_rows;
    out.num_chunks   = use_chunks;
    out.covered_rows = static_cast<uint32_t>(covered);
    out.tail_rows    = static_cast<uint32_t>(n_rows - covered);
    out.chunk_active_rows.resize(use_chunks, 0u);
    out.chunk_want_logits.resize(use_chunks, 0u);
    for (uint32_t c = 0u; c < use_chunks; ++c) {
        const size_t beg = static_cast<size_t>(c) * static_cast<size_t>(chunk_rows);
        const size_t end = std::min(covered, beg + static_cast<size_t>(chunk_rows));
        out.chunk_active_rows[c] = static_cast<uint32_t>(end - beg);
        for (size_t i = beg; i < end; ++i) {
            if (rows[i].want_logits) {
                out.chunk_want_logits[c] = 1u;
                break;
            }
        }
    }
    return out;
}

// ============================================================================
// Arena Buffer Layout Resolver for Layer-Major Prefill
// ============================================================================

struct LayerMajorLayerBufs {
    int32_t  layer_idx         = -1;
    uint64_t prev_hc_off       = 0ULL;
    uint64_t prev_ffn_pre_off  = 0ULL;
    uint64_t attn_hc_off       = 0ULL;
    uint64_t ffn_in_q8_off     = 0ULL;
    uint64_t ffn_post_off      = 0ULL;
    uint64_t ffn_comb_off      = 0ULL;
    uint64_t ffn_pre_off       = 0ULL;
    uint64_t topk_ids_off      = 0ULL;
    uint64_t topk_w_off        = 0ULL;
    uint64_t moe_y_off         = 0ULL;
    uint64_t hc_off            = 0ULL;
    uint64_t eg_rows_off       = 0ULL; // non-zero on Engram layers (L1, L14)
    uint64_t eg_rows_bytes     = 0ULL;
    bool     has_engram        = false;
};

struct LayerMajorBufferLayout {
    bool                             valid           = false;
    uint64_t                         step_hc_off     = 0ULL;
    uint64_t                         step_pre_off    = 0ULL;
    uint64_t                         hc_bytes        = 0ULL;
    uint64_t                         ffn_in_bytes    = 0ULL;
    uint64_t                         ffn_post_bytes  = 0ULL;
    uint64_t                         ffn_comb_bytes  = 0ULL;
    uint64_t                         ffn_pre_bytes   = 0ULL;
    uint64_t                         topk_ids_bytes  = 0ULL;
    uint64_t                         topk_w_bytes    = 0ULL;
    std::vector<LayerMajorLayerBufs> layers;
    std::string                      refusal_reason;
};

inline LayerMajorBufferLayout resolve_layer_major_buffers(const act::ActivationPlan& plan,
                                                          const std::vector<LayerMajorLayerOps>& layers) {
    LayerMajorBufferLayout out{};
    if (layers.empty()) {
        out.refusal_reason = "no layers";
        return out;
    }
    const act::PlannedBuffer* b_step_hc  = plan.find("step.hc");
    const act::PlannedBuffer* b_step_pre = plan.find("step.ffn_pre");
    if (b_step_hc == nullptr || b_step_pre == nullptr) {
        out.refusal_reason = "missing step.hc or step.ffn_pre";
        return out;
    }
    out.step_hc_off  = b_step_hc->offset;
    out.step_pre_off = b_step_pre->offset;
    out.hc_bytes     = b_step_hc->bytes;
    out.ffn_pre_bytes = b_step_pre->bytes;

    out.layers.reserve(layers.size());
    for (size_t i = 0u; i < layers.size(); ++i) {
        const int32_t lid = layers[i].layer_idx;
        const std::string pfx = "L" + std::to_string(lid) + ".";
        const act::PlannedBuffer* b_attn_hc  = plan.find(pfx + "attn_hc");
        const act::PlannedBuffer* b_ffn_in   = plan.find(pfx + "ffn_in_q8");
        const act::PlannedBuffer* b_ffn_post = plan.find(pfx + "ffn_post");
        const act::PlannedBuffer* b_ffn_comb = plan.find(pfx + "ffn_comb");
        const act::PlannedBuffer* b_ffn_pre  = plan.find(pfx + "ffn_pre");
        const act::PlannedBuffer* b_topk_ids = plan.find(pfx + "topk_ids");
        const act::PlannedBuffer* b_topk_w   = plan.find(pfx + "topk_w");
        const act::PlannedBuffer* b_moe_y    = plan.find(pfx + "moe_y");
        const act::PlannedBuffer* b_hc       = plan.find(pfx + "hc");
        if (!b_attn_hc || !b_ffn_in || !b_ffn_post || !b_ffn_comb || !b_ffn_pre ||
            !b_topk_ids || !b_topk_w || !b_moe_y || !b_hc) {
            out.refusal_reason = "missing required activation buffer at L" + std::to_string(lid);
            return out;
        }
        if (i == 0u) {
            out.ffn_in_bytes   = b_ffn_in->bytes;
            out.ffn_post_bytes = b_ffn_post->bytes;
            out.ffn_comb_bytes = b_ffn_comb->bytes;
            out.topk_ids_bytes = b_topk_ids->bytes;
            out.topk_w_bytes   = b_topk_w->bytes;
        }
        if (b_attn_hc->bytes != out.hc_bytes || b_hc->bytes != out.hc_bytes ||
            b_ffn_in->bytes != out.ffn_in_bytes || b_ffn_post->bytes != out.ffn_post_bytes ||
            b_ffn_comb->bytes != out.ffn_comb_bytes || b_ffn_pre->bytes != out.ffn_pre_bytes ||
            b_topk_ids->bytes != out.topk_ids_bytes || b_topk_w->bytes != out.topk_w_bytes) {
            out.refusal_reason = "inconsistent buffer size across layers at L" + std::to_string(lid);
            return out;
        }
        if ((out.hc_bytes % 256ULL) != 0ULL || (out.ffn_in_bytes % 256ULL) != 0ULL ||
            (out.ffn_post_bytes % 256ULL) != 0ULL || (out.ffn_comb_bytes % 256ULL) != 0ULL ||
            (out.ffn_pre_bytes % 256ULL) != 0ULL || (out.topk_ids_bytes % 256ULL) != 0ULL) {
            out.refusal_reason = "unaligned buffer size (< 256B multiple)";
            return out;
        }

        LayerMajorLayerBufs lb{};
        lb.layer_idx        = lid;
        lb.prev_hc_off      = (i == 0u) ? out.step_hc_off : out.layers[i - 1u].hc_off;
        lb.prev_ffn_pre_off = (i == 0u) ? out.step_pre_off : out.layers[i - 1u].ffn_pre_off;
        lb.attn_hc_off      = b_attn_hc->offset;
        lb.ffn_in_q8_off    = b_ffn_in->offset;
        lb.ffn_post_off     = b_ffn_post->offset;
        lb.ffn_comb_off     = b_ffn_comb->offset;
        lb.ffn_pre_off      = b_ffn_pre->offset;
        lb.topk_ids_off     = b_topk_ids->offset;
        lb.topk_w_off       = b_topk_w->offset;
        lb.moe_y_off        = b_moe_y->offset;
        lb.hc_off           = b_hc->offset;
        if (const act::PlannedBuffer* b_eg = plan.find(pfx + "eg_rows"); b_eg != nullptr && b_eg->bytes > 0u) {
            lb.has_engram    = true;
            lb.eg_rows_off   = b_eg->offset;
            lb.eg_rows_bytes = b_eg->bytes;
        }
        out.layers.push_back(lb);
    }

    out.valid = true;
    return out;
}

// ============================================================================
// Persistent Lazy HBM Slab & Fast 24-TPC Copy Engine
// ============================================================================

struct LayerMajorCopyJob {
    uint64_t dst_va = 0ULL;
    uint64_t src_va = 0ULL;
    uint64_t bytes  = 0ULL;
};

struct LayerMajorPrefillCache {
    ::ge::HbmAlloc slab{};
    uint64_t       slab_bytes      = 0ULL;
    uint32_t       max_chunks      = 0u;
    uint32_t       chunk_rows      = 0u;
    uint32_t       max_total_rows  = 0u;
    uint32_t       max_cap         = 0u;
    uint32_t       hidden          = 0u;
    uint32_t       inter           = 0u;
    uint32_t       top_k           = 0u;
    bool           has_tap_park    = false;

    // Multi-chunk CompactMoE scratch slices (disjoint 256B-aligned inside `slab`).
    uint64_t ffn_in_va        = 0ULL; // BF16 [max_total_rows, hidden]
    uint64_t x_bkt_va         = 0ULL; // BF16 [max_cap, hidden] (shares moe_gu_va in FP8 mode)
    uint64_t x_f8_va          = 0ULL; // FP8  [max_cap, hidden] (aliases act_f8_va & moe_act_va across mid barrier)
    uint64_t act_f8_va        = 0ULL;
    uint64_t moe_act_va       = 0ULL;
    uint64_t x_row_scale_va   = 0ULL; // FP32 [max_cap]
    uint64_t act_row_scale_va = 0ULL; // FP32 [max_cap]
    uint64_t moe_gu_va        = 0ULL; // BF16 [max_cap, 2*inter]
    uint64_t moe_rout_va      = 0ULL; // BF16 [max_cap, hidden]
    uint64_t bkt_tok_va       = 0ULL; // I32  [max_cap]
    uint64_t ovf_tok_va       = 0ULL; // bkt_tok_va + align_up_256(max_cap * 4)
    uint64_t ovf_w_va         = 0ULL; // ovf_tok_va + align_up_256(max_cap * 4)
    uint64_t route_w_va       = 0ULL; // == ovf_tok_va
    uint64_t slot_row_va      = 0ULL; // I32  [max_total_rows, top_k]
    uint64_t dummy_sc_va      = 0ULL; // FP32 [1]

    // Per-chunk parked activation buffers (`[max_chunks]`).
    std::vector<uint64_t> park_hc_va;
    std::vector<uint64_t> park_ffn_post_va;
    std::vector<uint64_t> park_ffn_comb_va;
    std::vector<uint64_t> park_ffn_pre_va;
    std::vector<uint64_t> park_topk_ids_va;
    std::array<uint64_t, 3> park_tap_hc_va{}; // L36, L37, L38 for chunk C-1 when tap_sink is set

    // Self-contained 24-TPC fast HBM copy (`banz_moe_mme_ops_bf16.o` Mode 0, flags=4).
    static constexpr uint32_t kCopyIotaCap = 8192u;
    uint64_t copy_iota_va    = 0ULL;
    uint64_t copy_kern_va    = 0ULL;
    uint64_t copy_kern_hash  = 0ULL;
    bool     copy_kern_svlm  = false;
    bool     logged_init     = false;

    // Persistent host staging for multi-chunk topk_ids / topk_w (zero per-layer mallocs).
    std::vector<int32_t> host_topk_ids;
    std::vector<float>   host_topk_w;

    // Cached OpSlices + BufferLayout per (driver*, arena).
    std::unordered_map<uint64_t, LayerMajorOpSlices>     slices_cache;
    std::unordered_map<uint64_t, LayerMajorBufferLayout> layout_cache;

    void free(::ge::DirectScalCard& dev) noexcept {
        if (slab.valid()) {
            dev.free_hbm(slab);
            slab = {};
        }
        slab_bytes      = 0ULL;
        max_chunks      = 0u;
        chunk_rows      = 0u;
        max_total_rows  = 0u;
        max_cap         = 0u;
        has_tap_park    = false;
        copy_iota_va    = 0ULL;
        copy_kern_va    = 0ULL;
        copy_kern_hash  = 0ULL;
        copy_kern_svlm  = false;
        park_hc_va.clear();
        park_ffn_post_va.clear();
        park_ffn_comb_va.clear();
        park_ffn_pre_va.clear();
        park_topk_ids_va.clear();
        park_tap_hc_va.fill(0ULL);
        slices_cache.clear();
        layout_cache.clear();
    }

    const LayerMajorOpSlices* get_op_slices(const RankDriver& d, uint64_t arena) {
        const uint64_t key = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(&d)) ^ (arena * 1099511628211ULL);
        if (const auto it = slices_cache.find(key); it != slices_cache.end()) {
            return it->second.valid ? &it->second : nullptr;
        }
        auto [ins, _] = slices_cache.emplace(key, build_layer_major_op_slices(d.trace().ops));
        return ins->second.valid ? &ins->second : nullptr;
    }

    const LayerMajorBufferLayout* get_buffer_layout(const RankDriver& d,
                                                    uint64_t arena,
                                                    const LayerMajorOpSlices& slices) {
        const uint64_t key = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(&d)) ^ (arena * 1099511628211ULL);
        if (const auto it = layout_cache.find(key); it != layout_cache.end()) {
            return it->second.valid ? &it->second : nullptr;
        }
        auto [ins, _] = layout_cache.emplace(key, resolve_layer_major_buffers(d.activation_plan(), slices.layers));
        return ins->second.valid ? &ins->second : nullptr;
    }

    bool ensure_ready(::ge::DirectScalCard& dev,
                      const CompactMoeCache& cm,
                      const LayerMajorBufferLayout& bl,
                      uint32_t want_chunks,
                      uint32_t want_chunk_rows,
                      uint32_t want_hidden,
                      uint32_t want_inter,
                      uint32_t want_top_k,
                      bool want_tap_park,
                      uint32_t rank,
                      std::string* err) {
        // Resolve 24-TPC copy kernel from CompactMoE's already-loaded `banz_moe_mme_ops_bf16.o`.
        if (copy_kern_va == 0ULL && cm.gather_va != 0ULL) {
            copy_kern_va   = cm.gather_va;
            copy_kern_hash = cm.gather_hash;
            copy_kern_svlm = cm.gather_small_vlm;
        }
        if (copy_kern_va == 0ULL) {
            if (err != nullptr) *err = "layer_major: banz_moe_mme_ops_bf16 kernel not loaded in CompactMoE";
            return false;
        }

        const uint32_t target_chunks = std::max(want_chunks, layer_major_max_chunks());
        if (slab.valid() && max_chunks >= target_chunks && chunk_rows == want_chunk_rows &&
            hidden == want_hidden && inter == want_inter && top_k == want_top_k &&
            (!want_tap_park || has_tap_park)) {
            return true;
        }

        if (slab.valid()) {
            dev.free_hbm(slab);
            slab = {};
        }

        const uint32_t total_rows = target_chunks * want_chunk_rows;
        // Budget Tight-M packed rows generously for C chunks (avg ~4096 routed/chunk + 96*128 pad ->
        // ~24K typical on C=4; 36864 gives >1.5x skew margin while keeping total slab ~1.3 GiB).
        const uint32_t cap_rows = std::max<uint32_t>(32768u, target_chunks * 9216u);

        const uint64_t ffn_in_b   = detail::align_up_256(uint64_t(total_rows) * want_hidden * 2ULL);
        const uint64_t x_f8_b     = detail::align_up_256(std::max<uint64_t>(
            uint64_t(cap_rows) * want_hidden,
            uint64_t(cap_rows) * want_inter * 2ULL)); // holds FP8 x_f8 OR FP8 act_f8 OR BF16 moe_act
        const uint64_t rs_b       = detail::align_up_256(uint64_t(cap_rows) * sizeof(float));
        const uint64_t gu_b       = detail::align_up_256(uint64_t(cap_rows) * (2ULL * want_inter) * 2ULL);
        const uint64_t rout_b     = detail::align_up_256(uint64_t(cap_rows) * want_hidden * 2ULL);
        const uint64_t cap_i32_b  = detail::align_up_256(uint64_t(cap_rows) * sizeof(int32_t));
        const uint64_t sr_b       = detail::align_up_256(uint64_t(total_rows) * want_top_k * sizeof(int32_t));
        const uint64_t iota_b     = detail::align_up_256(uint64_t(kCopyIotaCap) * sizeof(int32_t));
        const uint64_t dummy_b    = 256ULL;

        const uint64_t hc_b       = detail::align_up_256(bl.hc_bytes);
        const uint64_t post_b     = detail::align_up_256(bl.ffn_post_bytes);
        const uint64_t comb_b     = detail::align_up_256(bl.ffn_comb_bytes);
        const uint64_t pre_b      = detail::align_up_256(bl.ffn_pre_bytes);
        const uint64_t ids_b      = detail::align_up_256(bl.topk_ids_bytes);

        uint64_t total_b = 0ULL;
        auto reserve = [&](uint64_t sz) -> uint64_t {
            const uint64_t off = total_b;
            total_b += detail::align_up_256(sz);
            return off;
        };

        const uint64_t off_ffn_in  = reserve(ffn_in_b);
        const uint64_t off_x_f8    = reserve(x_f8_b);
        const uint64_t off_x_rs    = reserve(rs_b);
        const uint64_t off_act_rs  = reserve(rs_b);
        const uint64_t off_gu      = reserve(gu_b);
        const uint64_t off_rout    = reserve(rout_b);
        const uint64_t off_bkt_tok = reserve(cap_i32_b);
        const uint64_t off_ovf_tok = reserve(cap_i32_b);
        const uint64_t off_ovf_w   = reserve(cap_i32_b);
        const uint64_t off_sr      = reserve(sr_b);
        const uint64_t off_iota    = reserve(iota_b);
        const uint64_t off_dummy   = reserve(dummy_b);

        std::vector<uint64_t> off_phc(target_chunks), off_ppost(target_chunks), off_pcomb(target_chunks),
            off_ppre(target_chunks), off_pids(target_chunks);
        for (uint32_t c = 0u; c < target_chunks; ++c) {
            off_phc[c]   = reserve(hc_b);
            off_ppost[c] = reserve(post_b);
            off_pcomb[c] = reserve(comb_b);
            off_ppre[c]  = reserve(pre_b);
            off_pids[c]  = reserve(ids_b);
        }
        std::array<uint64_t, 3> off_tap{};
        if (want_tap_park) {
            for (size_t t = 0u; t < 3u; ++t) off_tap[t] = reserve(hc_b);
        }

        std::string aerr;
        slab = dev.alloc_hbm(total_b, &aerr);
        if (!slab.valid()) {
            if (err != nullptr) {
                *err = "layer_major: HBM slab alloc (" +
                       std::to_string(total_b / (1024ULL * 1024ULL)) + " MiB) failed: " + aerr;
            }
            return false;
        }

        const uint64_t base = slab.dev_va;
        slab_bytes          = total_b;
        max_chunks          = target_chunks;
        chunk_rows          = want_chunk_rows;
        max_total_rows      = total_rows;
        max_cap             = cap_rows;
        hidden              = want_hidden;
        inter               = want_inter;
        top_k               = want_top_k;
        has_tap_park        = want_tap_park;

        ffn_in_va        = base + off_ffn_in;
        x_f8_va          = base + off_x_f8;
        act_f8_va        = base + off_x_f8;
        moe_act_va       = base + off_x_f8;
        x_row_scale_va   = base + off_x_rs;
        act_row_scale_va = base + off_act_rs;
        moe_gu_va        = base + off_gu;
        x_bkt_va         = base + off_gu; // unused when fused_gather_f8 is on (FP8 mode)
        moe_rout_va      = base + off_rout;
        bkt_tok_va       = base + off_bkt_tok;
        ovf_tok_va       = base + off_ovf_tok;
        ovf_w_va         = base + off_ovf_w;
        route_w_va       = base + off_ovf_tok;
        slot_row_va      = base + off_sr;
        copy_iota_va     = base + off_iota;
        dummy_sc_va      = base + off_dummy;

        park_hc_va.resize(target_chunks);
        park_ffn_post_va.resize(target_chunks);
        park_ffn_comb_va.resize(target_chunks);
        park_ffn_pre_va.resize(target_chunks);
        park_topk_ids_va.resize(target_chunks);
        for (uint32_t c = 0u; c < target_chunks; ++c) {
            park_hc_va[c]       = base + off_phc[c];
            park_ffn_post_va[c] = base + off_ppost[c];
            park_ffn_comb_va[c] = base + off_pcomb[c];
            park_ffn_pre_va[c]  = base + off_ppre[c];
            park_topk_ids_va[c] = base + off_pids[c];
        }
        park_tap_hc_va.fill(0ULL);
        if (want_tap_park) {
            for (size_t t = 0u; t < 3u; ++t) park_tap_hc_va[t] = base + off_tap[t];
        }

        // Upload copy_iota [0 .. kCopyIotaCap - 1] + dummy_sc = 1.0f once.
        std::vector<int32_t> iota(kCopyIotaCap);
        for (uint32_t i = 0u; i < kCopyIotaCap; ++i) iota[i] = static_cast<int32_t>(i);
        const float one = 1.0f;
        if (dev.scratch_host_ptr() == nullptr || dev.scratch_dev_va() == 0ULL ||
            dev.scratch_bytes() < iota_b + 64ULL) {
            if (err != nullptr) *err = "layer_major: missing scratch buffer for iota init";
            free(dev);
            return false;
        }
        std::memcpy(dev.scratch_host_ptr(), iota.data(), iota.size() * sizeof(int32_t));
        __atomic_thread_fence(__ATOMIC_RELEASE);
        if (!dev.memcpy_h2d(copy_iota_va, dev.scratch_dev_va(), iota.size() * sizeof(int32_t), nullptr, err)) {
            free(dev);
            return false;
        }
        std::memcpy(dev.scratch_host_ptr(), &one, sizeof(one));
        __atomic_thread_fence(__ATOMIC_RELEASE);
        if (!dev.memcpy_h2d(dummy_sc_va, dev.scratch_dev_va(), sizeof(one), nullptr, err)) {
            free(dev);
            return false;
        }

        const size_t n_tk_max = size_t(total_rows) * size_t(want_top_k);
        host_topk_ids.resize(n_tk_max, -1);
        host_topk_w.resize(n_tk_max, 0.0f);

        if (!logged_init && rank == 0u) {
            logged_init = true;
            std::fprintf(stderr,
                         "[INFO] dsv41 layer_major_prefill: initialized (max_chunks=%u, chunk_rows=%u, "
                         "max_cap=%u, tap_park=%u, slab=%.1f MiB)\n",
                         max_chunks, chunk_rows, max_cap, has_tap_park ? 1u : 0u,
                         static_cast<double>(slab_bytes) / (1024.0 * 1024.0));
        }
        return true;
    }

    // Builds 24-TPC `banz_moe_mme_ops_bf16` Mode 0 (`flags=4`) copy op(s) into `ops` for one
    // 256B-aligned HBM-to-HBM transfer. Returns false only if `bytes` is not 256B-aligned.
    bool append_copy_ops(uint64_t dst_va,
                         uint64_t src_va,
                         uint64_t bytes,
                         bool first_wait_tpc,
                         std::vector<::ge::ChainOpSpec>& ops) const noexcept {
        if (bytes == 0ULL || dst_va == src_va) return true;
        if (copy_kern_va == 0ULL || copy_iota_va == 0ULL || dummy_sc_va == 0ULL ||
            (bytes % 256ULL) != 0ULL) {
            return false;
        }
        uint32_t row_b = 256u;
        if ((bytes % 10240ULL) == 0ULL) {
            row_b = 10240u;
        } else if ((bytes % 5120ULL) == 0ULL) {
            row_b = 5120u;
        } else if ((bytes % 4096ULL) == 0ULL) {
            row_b = 4096u;
        } else if ((bytes % 1024ULL) == 0ULL) {
            row_b = 1024u;
        }
        const uint64_t total_rows = bytes / uint64_t(row_b);
        uint64_t done_rows = 0ULL;
        while (done_rows < total_rows) {
            const uint32_t n_rows   = static_cast<uint32_t>(std::min<uint64_t>(total_rows - done_rows, kCopyIotaCap));
            const uint64_t byte_off = done_rows * uint64_t(row_b);
            const uint32_t tpcs     = std::min<uint32_t>(std::max<uint32_t>(1u, n_rows), kG2DefaultTpcCores);
            const uint32_t box0     = std::max<uint32_t>(1u, (n_rows + tpcs - 1u) / tpcs);

            ::ge::ChainOpSpec cop{};
            cop.engine_group = ::ge::kScalGroupTpc;
            cop.wait_before  = (ops.empty() && !first_wait_tpc) ? ::ge::ChainBarrierMode::kNone
                                                                : ::ge::ChainBarrierMode::kWaitTpc;
            cop.signal_after = true;
            cop.tpc.kernel_text_hbm_va = copy_kern_va;
            cop.tpc.code_hash          = copy_kern_hash;
            cop.tpc.small_vlm          = copy_kern_svlm;
            cop.tpc.grid_size[0]       = n_rows;
            cop.tpc.grid_size[1]       = 1u;
            cop.tpc.box_size[0]        = box0;
            cop.tpc.box_size[1]        = 1u;
            cop.tpc.tensors = {
                ::ge::make_tpc_tensor_2d(src_va + byte_off, ::ge::kTpcDtUint8, row_b, n_rows),
                ::ge::make_tpc_tensor_2d(copy_iota_va, ::ge::kTpcDtInt32, n_rows, 1u),
                ::ge::make_tpc_tensor_2d(dummy_sc_va, ::ge::kTpcDtFp32, 1u, 1u),
                ::ge::make_tpc_tensor_2d(dst_va + byte_off, ::ge::kTpcDtUint8, row_b, n_rows),
                ::ge::make_tpc_tensor_2d(dummy_sc_va, ::ge::kTpcDtFp32, 1u, 1u),
                ::ge::make_tpc_tensor_2d(dummy_sc_va, ::ge::kTpcDtFp32, 1u, 1u),
            };
            cop.tpc.srfs = {0u, row_b, n_rows, 0u, 4u, 0u};
            ops.push_back(std::move(cop));
            done_rows += n_rows;
        }
        return true;
    }

    // Executes a batch of disjoint 256B-aligned HBM copies as ONE compute0 chain (sync or async).
    bool copy_hbm_batch(::ge::DirectScalCard& dev,
                        const std::vector<LayerMajorCopyJob>& jobs,
                        bool async_launch,
                        std::string* err) const {
        std::vector<::ge::ChainOpSpec> ops;
        ops.reserve(jobs.size() + 2u);
        for (const auto& j : jobs) {
            if (j.bytes == 0ULL || j.dst_va == j.src_va) continue;
            if (!append_copy_ops(j.dst_va, j.src_va, j.bytes, /*first_wait_tpc=*/false, ops)) {
                if (err != nullptr) *err = "layer_major: copy_hbm_batch rejected unaligned copy";
                return false;
            }
        }
        if (ops.empty()) return true;
        ::ge::ChainBuildOptions opts{};
        opts.in_chain_sob_reset           = true;
        opts.enable_qman_delta_compaction = false;
        opts.enable_qman_compaction       = true;
        return (async_launch && dev.has_async_chain())
                   ? dev.launch_temp_chain_async(ops, opts, err, 5000.0)
                   : dev.launch_temp_chain_sync(ops, opts, err, 5000.0);
    }

    // Fills `MultiChunkMoeExecArgs` for chunk range `[chunk_beg, chunk_beg + chunk_cnt)`.
    MultiChunkMoeExecArgs make_mc_moe_args(uint32_t chunk_beg,
                                           uint32_t chunk_cnt,
                                           const uint32_t* chunk_active_rows,
                                           uint32_t* out_packed_rows,
                                           uint32_t* out_active_experts,
                                           bool force_sync_chain = false) const noexcept {
        MultiChunkMoeExecArgs a{};
        const uint64_t row_off    = uint64_t(chunk_beg) * uint64_t(chunk_rows);
        const size_t   tk_off     = static_cast<size_t>(row_off) * static_cast<size_t>(top_k);
        a.total_rows              = chunk_cnt * chunk_rows;
        a.cap                     = max_cap;
        a.num_chunks              = chunk_cnt;
        a.chunk_rows              = chunk_rows;
        a.chunk_active_rows       = chunk_active_rows + chunk_beg;
        a.host_topk_ids           = host_topk_ids.data() + tk_off;
        a.host_topk_w             = host_topk_w.data() + tk_off;
        a.ffn_in_q8_va            = ffn_in_va + row_off * uint64_t(hidden) * 2ULL;
        a.x_bkt_va                = x_bkt_va;
        a.x_f8_va                 = x_f8_va;
        a.act_f8_va               = act_f8_va;
        a.x_row_scale_va          = x_row_scale_va;
        a.act_row_scale_va        = act_row_scale_va;
        a.moe_gu_va               = moe_gu_va;
        a.moe_act_va              = moe_act_va;
        a.moe_rout_va             = moe_rout_va;
        a.bkt_tok_va              = bkt_tok_va;
        a.ovf_tok_va              = ovf_tok_va;
        a.ovf_w_va                = ovf_w_va;
        a.route_w_va              = route_w_va;
        a.slot_row_va             = slot_row_va + uint64_t(tk_off) * sizeof(int32_t);
        a.dummy_sc_va             = dummy_sc_va;
        a.out_packed_rows         = out_packed_rows;
        a.out_active_experts      = out_active_experts;
        a.force_sync_chain        = force_sync_chain;
        return a;
    }

    // Patches `moe_combine` (`banz_dsv4_moe_combine_f32` mode 0 OR `banz_dsv4_moe_combine_tp4_f32`
    // mode 32) tensor descriptors T0 (`route_out`) and T1 (`slot_row`) to read chunk `chunk_idx`'s
    // routed outputs directly from the Layer-Major MoE slab with ZERO `moe_rout` copy.
    static bool patch_moe_combine_for_chunk(::ge::TpcLaunchParams& p,
                                            uint64_t lm_moe_rout_va,
                                            uint32_t packed_rows,
                                            uint64_t lm_chunk_slot_row_va) noexcept {
        if (p.tensors.size() < 2u || lm_moe_rout_va == 0ULL || lm_chunk_slot_row_va == 0ULL) {
            return false;
        }
        const uint32_t rr = std::max<uint32_t>(1u, packed_rows);
        p.tensors[0].base_addr_low  = static_cast<uint32_t>(lm_moe_rout_va & 0xFFFFFFFFULL);
        p.tensors[0].base_addr_high = static_cast<uint32_t>(lm_moe_rout_va >> 32u);
        p.tensors[0].dim_1_size     = rr;
        p.tensors[1].base_addr_low  = static_cast<uint32_t>(lm_chunk_slot_row_va & 0xFFFFFFFFULL);
        p.tensors[1].base_addr_high = static_cast<uint32_t>(lm_chunk_slot_row_va >> 32u);
        return true;
    }
};

} // namespace banz::dsv41
