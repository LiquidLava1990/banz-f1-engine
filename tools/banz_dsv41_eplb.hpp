// SPDX-License-Identifier: Apache-2.0
#pragma once
// 4-Card EPLB (Expert-Parallelism Load Balancing) Hot-Expert Replica Engine for DeepSeek V4.1 1214 TP4.
//
// Controls (all fail-closed, default OFF so baseline TP4 routing stays 100% bit-exact when unset):
//   - BANZ_DSV41_EPLB=1                     : Enables hot-expert replication across TP4 ranks (default 0).
//   - BANZ_DSV41_EPLB_BUDGET_MIB=<N>        : Strict per-rank HBM replica budget in MiB (default 512 MiB,
//                                             capped at 4096 MiB; keeps > 7.5 GiB free HBM per card on TP4
//                                             with BANZ_DSV41_DENSE_FP8=1 + INPLACE=1).
//   - BANZ_DSV41_EPLB_MAX_REPLICAS_PER_LAYER: Max replica placements per MoE layer across all ranks (default 4).
//   - BANZ_DSV41_EPLB_HOT_RATIO=<F>         : Minimum load/mean ratio to qualify for replication (default 1.5).
//   - BANZ_DSV41_EPLB_MIN_TOKENS=<N>        : Minimum token-expert hits in a layer before replicating (default 256).
//
// Architecture:
//   1. Lock-free O(1) per-layer per-expert token-hit histogram tracker (`EplbController::record_routing`).
//   2. Deterministic greedy water-filling replica allocator (`EplbController::compute_replica_plan`) that
//      identifies hot global experts exceeding `hot_ratio * mean_load`, accounts exact MXFP4 packed weight
//      + UE8M0 scale HBM bytes (18,800,640 B = 17.93 MiB per single-layer expert on 5120x2304, or
//      18,849,280 B including optional FP8 PoT per-channel scale metadata), enforces the per-rank HBM cap,
//      and places replicas onto the least-loaded eligible rank in each layer.
//   3. Deterministic O(1) round-robin token-splitting router (`EplbReplicaPlan::route_with_replicas`) that
//      assigns every valid `(token, k)` pair to EXACTLY ONE hosting rank (primary or replica), preserving
//      exact TP4 ffn_allreduce sum semantics while reducing compact bucket overflow (`ovf_n`) and rank tail
//      imbalance.
//   4. Explicit HBM copy plan (`EplbCopyOp`) and WeightAddrs / DirectScalCard / CompactMoePlanIndex helpers.

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace banz::dsv41 {

inline constexpr uint32_t kEplbMaxWorld                 = 8u;
inline constexpr uint32_t kEplbDefaultWorld             = 4u;
inline constexpr uint32_t kEplbDefaultLayers            = 40u;
inline constexpr uint32_t kEplbDefaultExperts           = 384u;
inline constexpr uint32_t kEplbDefaultLocalExperts      = 96u;
inline constexpr uint32_t kEplbDefaultTopK              = 6u;
inline constexpr uint32_t kEplbDefaultHidden            = 5120u;
inline constexpr uint32_t kEplbDefaultInter             = 2304u;
inline constexpr uint32_t kEplbDefaultBucketM           = 128u;
inline constexpr uint32_t kEplbDefaultMaxReplicasLayer  = 4u;
inline constexpr uint64_t kEplbDefaultBudgetMiB         = 512ULL;
inline constexpr uint64_t kEplbMaxBudgetMiB             = 4096ULL;
inline constexpr double   kEplbDefaultHotRatio          = 1.5;
inline constexpr uint64_t kEplbDefaultMinLayerHits      = 256ULL;
inline constexpr uint32_t kEplbFastExpertStackCap       = 512u;
inline constexpr uint16_t kEplbInvalidSlot              = 0xFFFFu;

namespace eplb_detail {

inline constexpr uint64_t align_up_256(uint64_t v) noexcept {
    return (v + 255ULL) & ~255ULL;
}

inline bool parse_strict_u64(const char* raw, uint64_t& out) noexcept {
    if (raw == nullptr || raw[0] == '\0') return false;
    const size_t len = std::strlen(raw);
    if (std::strspn(raw, "0123456789") != len) return false;
    errno = 0;
    char* end = nullptr;
    const unsigned long long val = std::strtoull(raw, &end, 10);
    if (errno == ERANGE || end != raw + len) return false;
    out = static_cast<uint64_t>(val);
    return true;
}

inline bool parse_strict_double(const char* raw, double& out) noexcept {
    if (raw == nullptr || raw[0] == '\0') return false;
    errno = 0;
    char* end = nullptr;
    const double val = std::strtod(raw, &end);
    if (errno == ERANGE || end == raw || *end != '\0' || !std::isfinite(val)) return false;
    out = val;
    return true;
}

} // namespace eplb_detail

// Fail-closed opt-in gate: returns true strictly when BANZ_DSV41_EPLB=1.
inline bool eplb_enabled() noexcept {
    const char* v = std::getenv("BANZ_DSV41_EPLB");
    return v != nullptr && std::strcmp(v, "1") == 0;
}

// EPLB balances whole experts across the ranks of an EP pack (expert e on rank e % world). A TP-sharded MoE pack
// holds a 1 / world slice of every expert on every rank: each rank runs every pick, the load is equal by
// construction, and a replica would add an expert's slice to the all-reduce twice. So EPLB stays off there whatever
// BANZ_DSV41_EPLB says. `owner_world` is the world the picks are split over (1 on a TP-sharded pack).
inline bool eplb_applies(bool tp_sharded_moe, uint32_t owner_world) noexcept {
    return eplb_enabled() && !tp_sharded_moe && owner_world > 1u;
}

// Per-rank HBM budget in bytes from BANZ_DSV41_EPLB_BUDGET_MIB (default 512 MiB, fail-closed on bad input).
inline uint64_t eplb_budget_bytes() noexcept {
    const char* raw = std::getenv("BANZ_DSV41_EPLB_BUDGET_MIB");
    if (raw == nullptr || raw[0] == '\0') {
        return kEplbDefaultBudgetMiB << 20u;
    }
    uint64_t mib = 0ULL;
    if (!eplb_detail::parse_strict_u64(raw, mib)) {
        return 0ULL; // Fail-closed on malformed value.
    }
    if (mib > kEplbMaxBudgetMiB) {
        mib = kEplbMaxBudgetMiB;
    }
    return mib << 20u;
}

inline uint32_t eplb_max_replicas_per_layer() noexcept {
    const char* raw = std::getenv("BANZ_DSV41_EPLB_MAX_REPLICAS_PER_LAYER");
    if (raw == nullptr || raw[0] == '\0') return kEplbDefaultMaxReplicasLayer;
    uint64_t v = 0ULL;
    if (!eplb_detail::parse_strict_u64(raw, v)) return 0u;
    return static_cast<uint32_t>(std::min<uint64_t>(v, 64ULL));
}

inline double eplb_hot_ratio() noexcept {
    const char* raw = std::getenv("BANZ_DSV41_EPLB_HOT_RATIO");
    if (raw == nullptr || raw[0] == '\0') return kEplbDefaultHotRatio;
    double v = kEplbDefaultHotRatio;
    if (!eplb_detail::parse_strict_double(raw, v) || v < 1.0) return kEplbDefaultHotRatio;
    return v;
}

inline uint64_t eplb_min_layer_hits() noexcept {
    const char* raw = std::getenv("BANZ_DSV41_EPLB_MIN_TOKENS");
    if (raw == nullptr || raw[0] == '\0') return kEplbDefaultMinLayerHits;
    uint64_t v = 0ULL;
    if (!eplb_detail::parse_strict_u64(raw, v)) return kEplbDefaultMinLayerHits;
    return v;
}

// Primary TP4 ownership matching `dsv41_driver.hpp` (`owned_experts`) and `compact_moe.hpp` (`run_layer`).
inline constexpr uint32_t eplb_primary_rank(uint32_t expert_id, uint32_t world) noexcept {
    return world > 0u ? (expert_id % world) : 0u;
}

inline constexpr uint32_t eplb_primary_local_idx(uint32_t expert_id, uint32_t world) noexcept {
    return world > 0u ? (expert_id / world) : 0u;
}

// Canonical WeightAddrs::sources tensor names matching `dsv41_weights.cpp` (`expert_pieces`).
struct EplbExpertTensorNames {
    std::string w1_weight;
    std::string w1_scale;
    std::string w3_weight;
    std::string w3_scale;
    std::string w2_weight;
    std::string w2_scale;

    static EplbExpertTensorNames for_expert(uint32_t layer_idx, uint32_t expert_id) {
        const std::string pfx = "layers." + std::to_string(layer_idx) + ".ffn.experts." +
                                std::to_string(expert_id) + ".";
        EplbExpertTensorNames n;
        n.w1_weight = pfx + "w1.weight";
        n.w1_scale  = pfx + "w1.scale";
        n.w3_weight = pfx + "w3.weight";
        n.w3_scale  = pfx + "w3.scale";
        n.w2_weight = pfx + "w2.weight";
        n.w2_scale  = pfx + "w2.scale";
        return n;
    }
};

// Model geometry and exact MXFP4 single-layer expert HBM sizing.
struct EplbGeometry {
    uint32_t num_layers  = kEplbDefaultLayers;
    uint32_t num_experts = kEplbDefaultExperts;
    uint32_t world       = kEplbDefaultWorld;
    uint32_t n_local     = kEplbDefaultLocalExperts;
    uint32_t top_k       = kEplbDefaultTopK;
    uint32_t hidden      = kEplbDefaultHidden;
    uint32_t inter       = kEplbDefaultInter;
    uint32_t m_exp       = kEplbDefaultBucketM;
    bool     include_fp8_chan_scales = false; // Adds optional PoT FP8 c_code + c_scale bytes (~47.5 KiB).

    bool valid() const noexcept {
        return num_layers > 0u && num_experts > 0u && world > 0u && world <= kEplbMaxWorld &&
               n_local > 0u && n_local * world == num_experts && top_k > 0u &&
               hidden > 0u && (hidden % 32u) == 0u && inter > 0u && (inter % 32u) == 0u;
    }

    // MXFP4 E2M1 packed weights (2 nibbles/byte) and UE8M0 block-32 scales along K.
    uint64_t w1_weight_bytes() const noexcept { return uint64_t(inter) * uint64_t(hidden / 2u); }
    uint64_t w1_scale_bytes()  const noexcept { return uint64_t(inter) * uint64_t(hidden / 32u); }
    uint64_t w3_weight_bytes() const noexcept { return uint64_t(inter) * uint64_t(hidden / 2u); }
    uint64_t w3_scale_bytes()  const noexcept { return uint64_t(inter) * uint64_t(hidden / 32u); }
    uint64_t w2_weight_bytes() const noexcept { return uint64_t(hidden) * uint64_t(inter / 2u); }
    uint64_t w2_scale_bytes()  const noexcept { return uint64_t(hidden) * uint64_t(inter / 32u); }

    uint64_t expert_packed_bytes() const noexcept {
        return eplb_detail::align_up_256(w1_weight_bytes()) +
               eplb_detail::align_up_256(w3_weight_bytes()) +
               eplb_detail::align_up_256(w2_weight_bytes());
    }

    uint64_t expert_scale_bytes() const noexcept {
        return eplb_detail::align_up_256(w1_scale_bytes()) +
               eplb_detail::align_up_256(w3_scale_bytes()) +
               eplb_detail::align_up_256(w2_scale_bytes());
    }

    // Optional PoT FP8_143 per-channel metadata matching `MoeChanScaleTable` (`banz_dsv41_fp8_mme.hpp`).
    uint64_t expert_fp8_meta_bytes() const noexcept {
        const uint64_t up_code  = eplb_detail::align_up_256(inter) * 2ULL;
        const uint64_t dn_code  = eplb_detail::align_up_256(hidden);
        const uint64_t up_scale = eplb_detail::align_up_256(uint64_t(2u * inter) * sizeof(float));
        const uint64_t dn_scale = eplb_detail::align_up_256(uint64_t(hidden) * sizeof(float));
        return up_code + dn_code + up_scale + dn_scale;
    }

    // Exact HBM cost for one single-layer expert replica on a destination rank.
    // On DeepSeek-V4.1 1214 (H=5120, I=2304):
    //   packed_w = 17,694,720 B (16.875 MiB), scales = 1,105,920 B (1.055 MiB) -> 18,800,640 B (17.93 MiB).
    //   With FP8 meta (+48,640 B): 18,849,280 B (17.98 MiB).
    uint64_t expert_replica_bytes() const noexcept {
        const uint64_t raw = expert_packed_bytes() + expert_scale_bytes();
        return include_fp8_chan_scales ? (raw + expert_fp8_meta_bytes()) : raw;
    }

    template <typename RankDriverT>
    static EplbGeometry from_driver(const RankDriverT& driver, uint32_t m_exp_override = kEplbDefaultBucketM,
                                    bool with_fp8_meta = false) noexcept {
        const auto& spec = driver.graph().spec();
        EplbGeometry g{};
        g.num_layers  = std::max<uint32_t>(1u, spec.num_hidden_layers);
        g.world       = std::max<uint32_t>(1u, driver.graph().world_size());
        g.num_experts = spec.ffn.moe.n_routed_experts > 0u ? spec.ffn.moe.n_routed_experts : kEplbDefaultExperts;
        g.n_local     = g.num_experts / g.world;
        g.top_k       = spec.ffn.moe.num_experts_per_tok > 0u ? spec.ffn.moe.num_experts_per_tok : kEplbDefaultTopK;
        g.hidden      = spec.hidden_size > 0u ? spec.hidden_size : kEplbDefaultHidden;
        g.inter       = spec.ffn.moe.moe_intermediate_size > 0u ? spec.ffn.moe.moe_intermediate_size : kEplbDefaultInter;
        g.m_exp       = m_exp_override > 0u ? m_exp_override : kEplbDefaultBucketM;
        g.include_fp8_chan_scales = with_fp8_meta;
        return g;
    }

    template <typename CompactMoePlanIndexT>
    static EplbGeometry from_compact_plan(const CompactMoePlanIndexT& pi,
                                          uint32_t world = kEplbDefaultWorld,
                                          uint32_t num_layers = kEplbDefaultLayers) noexcept {
        EplbGeometry g{};
        g.num_layers  = num_layers;
        g.world       = world;
        g.n_local     = pi.n_local > 0u ? pi.n_local : kEplbDefaultLocalExperts;
        g.num_experts = g.n_local * g.world;
        g.m_exp       = pi.m_exp > 0u ? pi.m_exp : kEplbDefaultBucketM;
        g.include_fp8_chan_scales = pi.use_fp8;
        if (!pi.layers.empty()) {
            const auto& lp = pi.layers.begin()->second;
            if (lp.hidden > 0u) g.hidden = lp.hidden;
            if (lp.inter > 0u)  g.inter  = lp.inter;
            if (lp.top_k > 0u)  g.top_k  = lp.top_k;
        }
        return g;
    }
};

struct EplbConfig {
    EplbGeometry geom{};
    bool         enabled                = false; // Fail-closed unless BANZ_DSV41_EPLB=1 or explicitly enabled.
    uint64_t     budget_bytes_per_rank  = kEplbDefaultBudgetMiB << 20u;
    uint32_t     max_replicas_per_layer = kEplbDefaultMaxReplicasLayer;
    double       hot_ratio              = kEplbDefaultHotRatio;
    uint64_t     min_layer_hits         = kEplbDefaultMinLayerHits;

    static EplbConfig from_env(const EplbGeometry& g = EplbGeometry{}) noexcept {
        EplbConfig c{};
        c.geom                   = g;
        c.enabled                = eplb_enabled();
        c.budget_bytes_per_rank  = eplb_budget_bytes();
        c.max_replicas_per_layer = eplb_max_replicas_per_layer();
        c.hot_ratio              = eplb_hot_ratio();
        c.min_layer_hits         = eplb_min_layer_hits();
        return c;
    }
};

// One HBM weight + scale replication copy from a primary rank to a destination rank.
struct EplbCopyOp {
    uint32_t layer_idx      = 0u;
    uint32_t expert_id      = 0u;
    uint32_t src_rank       = 0u;
    uint32_t dst_rank       = 0u;
    uint32_t src_local_idx  = 0u; // expert_id / world (0 .. n_local - 1)
    uint32_t dst_local_slot = 0u; // n_local + replica_ordinal_in_layer_on_dst

    uint64_t w1_weight_bytes = 0ULL;
    uint64_t w1_scale_bytes  = 0ULL;
    uint64_t w3_weight_bytes = 0ULL;
    uint64_t w3_scale_bytes  = 0ULL;
    uint64_t w2_weight_bytes = 0ULL;
    uint64_t w2_scale_bytes  = 0ULL;
    uint64_t packed_w_bytes  = 0ULL; // Aligned sum of w1 + w3 + w2 packed MXFP4 weights.
    uint64_t scale_bytes     = 0ULL; // Aligned sum of w1 + w3 + w2 UE8M0 scales.
    uint64_t fp8_meta_bytes  = 0ULL; // Optional FP8 PoT per-channel metadata bytes.
    uint64_t total_bytes     = 0ULL; // Total destination HBM footprint for this replica.

    // Source HBM VAs on `src_rank` (populated from `WeightAddrs::sources`).
    uint64_t src_w1_weight_va = 0ULL;
    uint64_t src_w1_scale_va  = 0ULL;
    uint64_t src_w3_weight_va = 0ULL;
    uint64_t src_w3_scale_va  = 0ULL;
    uint64_t src_w2_weight_va = 0ULL;
    uint64_t src_w2_scale_va  = 0ULL;

    // Destination HBM VAs on `dst_rank` (populated by `allocate_rank_slab`).
    uint64_t dst_w1_weight_va = 0ULL;
    uint64_t dst_w1_scale_va  = 0ULL;
    uint64_t dst_w3_weight_va = 0ULL;
    uint64_t dst_w3_scale_va  = 0ULL;
    uint64_t dst_w2_weight_va = 0ULL;
    uint64_t dst_w2_scale_va  = 0ULL;
    uint64_t dst_fp8_meta_va  = 0ULL;

    bool has_src_vas() const noexcept {
        return src_w1_weight_va != 0ULL && src_w1_scale_va != 0ULL &&
               src_w3_weight_va != 0ULL && src_w3_scale_va != 0ULL &&
               src_w2_weight_va != 0ULL && src_w2_scale_va != 0ULL;
    }

    bool has_dst_vas() const noexcept {
        return dst_w1_weight_va != 0ULL && dst_w1_scale_va != 0ULL &&
               dst_w3_weight_va != 0ULL && dst_w3_scale_va != 0ULL &&
               dst_w2_weight_va != 0ULL && dst_w2_scale_va != 0ULL;
    }
};

// Exact 256B-aligned offsets inside `EplbCopyOp::dst_fp8_meta_va` matching `EplbGeometry::expert_fp8_meta_bytes()`.
// Keeps `w1` and `w3` FP32 `c_scale` strictly contiguous `[2 * inter]` at `up_scale_va` for single-launch rescale.
struct EplbFp8MetaOffsets {
    uint64_t w1_code_va  = 0ULL;
    uint64_t w3_code_va  = 0ULL;
    uint64_t w2_code_va  = 0ULL;
    uint64_t up_scale_va = 0ULL;
    uint64_t w2_scale_va = 0ULL;
    uint64_t total_bytes = 0ULL;

    static EplbFp8MetaOffsets from_base(uint64_t base_va, uint32_t hidden, uint32_t inter) noexcept {
        EplbFp8MetaOffsets o{};
        if (base_va == 0ULL || hidden == 0u || inter == 0u) return o;
        const uint64_t code_up  = eplb_detail::align_up_256(inter);
        const uint64_t code_dn  = eplb_detail::align_up_256(hidden);
        const uint64_t scale_up = eplb_detail::align_up_256(uint64_t(2u * inter) * sizeof(float));
        const uint64_t scale_dn = eplb_detail::align_up_256(uint64_t(hidden) * sizeof(float));
        uint64_t cur = base_va;
        o.w1_code_va  = cur; cur += code_up;
        o.w3_code_va  = cur; cur += code_up;
        o.w2_code_va  = cur; cur += code_dn;
        o.up_scale_va = cur; cur += scale_up;
        o.w2_scale_va = cur; cur += scale_dn;
        o.total_bytes = cur - base_va;
        return o;
    }
};

// Compact O(1) per-expert hosting descriptor used on the hot routing path.
struct EplbExpertRoute {
    uint8_t  num_hosts  = 1u; // 1 .. world
    uint8_t  host_mask  = 0u; // bit r set iff rank r hosts this expert
    std::array<uint8_t, kEplbMaxWorld>  host_ranks{}; // host_ranks[0] is always primary rank
    std::array<uint16_t, kEplbMaxWorld> host_slots{}; // local slot on each hosting rank
};

// Per-rank routing output for a single layer (useful for testing, diagnostics, and CompactMoe integration).
struct EplbRankRoutingResult {
    uint32_t              n_slots        = 0u; // n_local + layer replicas on this rank
    uint32_t              m_exp          = 0u;
    uint32_t              total_assigned = 0u;
    uint32_t              ovf_tokens     = 0u;
    uint32_t              ovf_chunks     = 0u;
    std::vector<uint32_t> slot_counts;  // [n_slots]
    std::vector<int32_t>  bkt_tok;      // [n_slots * m_exp], -1 for unused
    std::vector<float>    bkt_w;        // [n_slots * m_exp]
    std::vector<int32_t>  slot_row;     // [rows * top_k], -1 if not owned by this rank or overflowed

    struct OvfItem {
        uint32_t local_slot = 0u;
        uint32_t tk         = 0u;
        int32_t  tok        = -1;
        float    w          = 0.0f;
    };
    std::vector<OvfItem> ovf_items;
};

// Side-by-side overflow and rank-balance comparison between baseline TP4 and an EplbReplicaPlan.
struct EplbOverflowEstimate {
    uint32_t base_ovf_tokens      = 0u;
    uint32_t eplb_ovf_tokens      = 0u;
    uint32_t base_ovf_chunks      = 0u;
    uint32_t eplb_ovf_chunks      = 0u;
    uint32_t base_ovf_mme_rows    = 0u; // Rounded to compact_moe 32/64/m_exp overflow MME rows.
    uint32_t eplb_ovf_mme_rows    = 0u;
    uint32_t base_max_expert_load = 0u;
    uint32_t eplb_max_expert_load = 0u;
    uint32_t base_max_rank_tokens = 0u;
    uint32_t eplb_max_rank_tokens = 0u;
    double   base_imbalance_ratio = 1.0;
    double   eplb_imbalance_ratio = 1.0;
    std::array<uint32_t, kEplbMaxWorld> base_rank_tokens{};
    std::array<uint32_t, kEplbMaxWorld> eplb_rank_tokens{};
};

// Immutable snapshot of an EPLB replication plan across all layers and ranks.
// All 4 ranks share an identical plan (either computed identically from deterministic histograms or broadcast).
struct EplbReplicaPlan {
    EplbGeometry geom{};
    uint64_t     generation            = 0ULL;
    uint64_t     budget_bytes_per_rank = 0ULL;
    bool         active                = false;

    std::vector<EplbCopyOp>             copies;           // Ordered copy operations across all layers.
    std::vector<EplbExpertRoute>        routes;           // Flat [num_layers * num_experts] routing table.
    std::vector<uint8_t>                layer_has_rep;    // [num_layers]: 1 iff layer has >= 1 replica.
    std::vector<uint32_t>               layer_rep_count;  // [num_layers]: total replicas placed in layer.
    std::vector<uint16_t>               layer_rank_reps;  // [num_layers * world]: replicas hosted on (L, r).
    std::array<uint64_t, kEplbMaxWorld> rank_used_bytes{};
    std::array<uint32_t, kEplbMaxWorld> rank_replica_count{};

    void init_identity(const EplbGeometry& g, uint64_t budget_bytes, uint64_t gen = 0ULL) {
        geom                  = g;
        generation            = gen;
        budget_bytes_per_rank = budget_bytes;
        active                = false;
        copies.clear();
        rank_used_bytes.fill(0ULL);
        rank_replica_count.fill(0u);
        layer_has_rep.assign(g.num_layers, 0u);
        layer_rep_count.assign(g.num_layers, 0u);
        layer_rank_reps.assign(size_t(g.num_layers) * size_t(g.world), 0u);
        routes.resize(size_t(g.num_layers) * size_t(g.num_experts));
        for (uint32_t l = 0u; l < g.num_layers; ++l) {
            const size_t base = size_t(l) * size_t(g.num_experts);
            for (uint32_t e = 0u; e < g.num_experts; ++e) {
                const uint32_t pr = eplb_primary_rank(e, g.world);
                const uint32_t pl = eplb_primary_local_idx(e, g.world);
                EplbExpertRoute er{};
                er.num_hosts     = 1u;
                er.host_mask     = static_cast<uint8_t>(1u << pr);
                er.host_ranks[0] = static_cast<uint8_t>(pr);
                er.host_slots[0] = static_cast<uint16_t>(pl);
                routes[base + e] = er;
            }
        }
    }

    bool has_layer_replicas(uint32_t layer_idx) const noexcept {
        return active && layer_idx < layer_has_rep.size() && layer_has_rep[layer_idx] != 0u;
    }

    uint32_t replicas_on_rank(uint32_t layer_idx, uint32_t rank) const noexcept {
        if (!active || layer_idx >= geom.num_layers || rank >= geom.world) return 0u;
        return layer_rank_reps[size_t(layer_idx) * size_t(geom.world) + size_t(rank)];
    }

    uint32_t effective_local_slots(uint32_t layer_idx, uint32_t rank) const noexcept {
        return geom.n_local + replicas_on_rank(layer_idx, rank);
    }

    const EplbExpertRoute* layer_routes(uint32_t layer_idx) const noexcept {
        if (layer_idx >= geom.num_layers || routes.size() < size_t(geom.num_layers) * size_t(geom.num_experts)) {
            return nullptr;
        }
        return routes.data() + size_t(layer_idx) * size_t(geom.num_experts);
    }

    const EplbExpertRoute& route_entry(uint32_t layer_idx, uint32_t expert_id) const noexcept {
        return routes[size_t(layer_idx) * size_t(geom.num_experts) + size_t(expert_id)];
    }

    uint64_t total_used_bytes() const noexcept {
        uint64_t sum = 0ULL;
        for (uint32_t r = 0u; r < geom.world && r < kEplbMaxWorld; ++r) {
            sum += rank_used_bytes[r];
        }
        return sum;
    }

    uint64_t max_rank_used_bytes() const noexcept {
        uint64_t mx = 0ULL;
        for (uint32_t r = 0u; r < geom.world && r < kEplbMaxWorld; ++r) {
            mx = std::max(mx, rank_used_bytes[r]);
        }
        return mx;
    }

    // Lookup the EplbCopyOp backing a replica slot `(layer_idx, dst_rank, dst_local_slot)`.
    const EplbCopyOp* find_replica_slot(uint32_t layer_idx, uint32_t dst_rank,
                                        uint32_t dst_local_slot) const noexcept {
        for (const EplbCopyOp& op : copies) {
            if (op.layer_idx == layer_idx && op.dst_rank == dst_rank && op.dst_local_slot == dst_local_slot) {
                return &op;
            }
        }
        return nullptr;
    }

    // Deterministic O(1) per-(token, k) router with round-robin splitting across primary + replica ranks.
    //
    // Semantics & Conservation Guarantee:
    //   - Every valid `(tok, k)` with `0 <= topk_ids[tok * top_k + k] < num_experts` is assigned to
    //     EXACTLY ONE hosting rank in `route_entry(layer_idx, eid).host_ranks[0 .. num_hosts - 1]`.
    //   - All 4 TP4 ranks observe identical `topk_ids` and iterate `(tok, k)` in identical canonical order,
    //     so every rank computes the identical occurrence counter `occ` and agrees on the unique executing rank.
    //   - For each `(tok, k)` assigned to `rank`, invokes `on_local(tk, tok, eid, local_slot, weight)`.
    //   - When `!has_layer_replicas(layer_idx)`, executes the zero-overhead primary `eid % world` fast path.
    template <typename EmitLocalFn>
    void route_with_replicas(uint32_t layer_idx,
                             uint32_t rank,
                             const int32_t* topk_ids,
                             const float* topk_w,
                             uint32_t eff_rows,
                             uint32_t top_k,
                             EmitLocalFn&& on_local) const {
        if (topk_ids == nullptr || eff_rows == 0u || top_k == 0u || rank >= geom.world) return;

        const uint32_t world       = geom.world;
        const uint32_t num_experts = geom.num_experts;
        const uint32_t n_local     = geom.n_local;

        if (!has_layer_replicas(layer_idx)) {
            const bool     pow2_world = (world > 0u) && ((world & (world - 1u)) == 0u);
            const uint32_t w_mask     = world - 1u;
            const uint32_t w_shift    = pow2_world ? static_cast<uint32_t>(std::countr_zero(world)) : 0u;
            for (uint32_t tok = 0u; tok < eff_rows; ++tok) {
                const size_t base_tk = size_t(tok) * size_t(top_k);
                for (uint32_t k = 0u; k < top_k; ++k) {
                    const size_t  tk  = base_tk + size_t(k);
                    const int32_t eid = topk_ids[tk];
                    if (eid < 0) continue;
                    const uint32_t ueid = static_cast<uint32_t>(eid);
                    if (ueid >= num_experts) continue;
                    const uint32_t rem = pow2_world ? (ueid & w_mask) : (ueid % world);
                    if (rem != rank) continue;
                    const uint32_t l = pow2_world ? (ueid >> w_shift) : (ueid / world);
                    if (l >= n_local) continue;
                    const float w = topk_w != nullptr ? topk_w[tk] : 1.0f;
                    on_local(static_cast<uint32_t>(tk), tok, ueid, l, w);
                }
            }
            return;
        }

        const EplbExpertRoute* const lroutes = layer_routes(layer_idx);
        if (lroutes == nullptr) return;

        std::array<uint32_t, kEplbFastExpertStackCap> stack_seen{};
        std::vector<uint32_t>                         heap_seen;
        uint32_t* seen_ptr = nullptr;
        if (num_experts <= kEplbFastExpertStackCap) {
            std::memset(stack_seen.data(), 0, size_t(num_experts) * sizeof(uint32_t));
            seen_ptr = stack_seen.data();
        } else {
            heap_seen.assign(num_experts, 0u);
            seen_ptr = heap_seen.data();
        }

        for (uint32_t tok = 0u; tok < eff_rows; ++tok) {
            const size_t base_tk = size_t(tok) * size_t(top_k);
            for (uint32_t k = 0u; k < top_k; ++k) {
                const size_t  tk  = base_tk + size_t(k);
                const int32_t eid = topk_ids[tk];
                if (eid < 0) continue;
                const uint32_t ueid = static_cast<uint32_t>(eid);
                if (ueid >= num_experts) continue;

                const EplbExpertRoute& er = lroutes[ueid];
                uint32_t host_idx = 0u;
                if (er.num_hosts > 1u) {
                    const uint32_t occ = seen_ptr[ueid]++;
                    // Branch-friendly fast mod for common replica counts (2, 3, 4).
                    host_idx = (er.num_hosts == 2u) ? (occ & 1u)
                             : (er.num_hosts == 4u) ? (occ & 3u)
                                                    : (occ % er.num_hosts);
                }
                if (er.host_ranks[host_idx] != rank) continue;
                const uint32_t local_slot = er.host_slots[host_idx];
                const float    w          = topk_w != nullptr ? topk_w[tk] : 1.0f;
                on_local(static_cast<uint32_t>(tk), tok, ueid, local_slot, w);
            }
        }
    }

    // Overflow-spill deterministic O(1) router for fixed-bucket CompactMoE execution.
    //
    // Semantics & Zero-Waste Guarantee:
    //   - Primary rank (`host_ranks[0]`) absorbs the first `m_exp` occurrences (`occ < m_exp`) into its
    //     pre-paid static `lp.chain` bucket (`[0 .. m_exp - 1]`), so experts that do not exceed `m_exp`
    //     NEVER trigger extra replica launches on remote ranks.
    //   - Overflow occurrences (`occ >= m_exp`) spill round-robin onto replica ranks (`host_ranks[1 .. num_hosts - 1]`)
    //     for up to `(num_hosts - 1) * m_exp` tokens (keeping the primary rank overflow-free), and split
    //     round-robin across all `num_hosts` hosts beyond that.
    //   - Every valid `(tok, k)` executes on EXACTLY ONE rank deterministically across all TP ranks.
    template <typename EmitLocalFn>
    void route_overflow_with_replicas(uint32_t layer_idx,
                                      uint32_t rank,
                                      const int32_t* topk_ids,
                                      const float* topk_w,
                                      uint32_t eff_rows,
                                      uint32_t top_k,
                                      uint32_t m_exp,
                                      EmitLocalFn&& on_local) const {
        if (m_exp == 0u) {
            route_with_replicas(layer_idx, rank, topk_ids, topk_w, eff_rows, top_k,
                                std::forward<EmitLocalFn>(on_local));
            return;
        }
        if (topk_ids == nullptr || eff_rows == 0u || top_k == 0u || rank >= geom.world) return;

        if (!has_layer_replicas(layer_idx)) {
            route_with_replicas(layer_idx, rank, topk_ids, topk_w, eff_rows, top_k,
                                std::forward<EmitLocalFn>(on_local));
            return;
        }

        const uint32_t num_experts = geom.num_experts;
        const EplbExpertRoute* const lroutes = layer_routes(layer_idx);
        if (lroutes == nullptr) return;

        std::array<uint32_t, kEplbFastExpertStackCap> stack_seen{};
        std::vector<uint32_t>                         heap_seen;
        uint32_t* seen_ptr = nullptr;
        if (num_experts <= kEplbFastExpertStackCap) {
            std::memset(stack_seen.data(), 0, size_t(num_experts) * sizeof(uint32_t));
            seen_ptr = stack_seen.data();
        } else {
            heap_seen.assign(num_experts, 0u);
            seen_ptr = heap_seen.data();
        }

        for (uint32_t tok = 0u; tok < eff_rows; ++tok) {
            const size_t base_tk = size_t(tok) * size_t(top_k);
            for (uint32_t k = 0u; k < top_k; ++k) {
                const size_t  tk  = base_tk + size_t(k);
                const int32_t eid = topk_ids[tk];
                if (eid < 0) continue;
                const uint32_t ueid = static_cast<uint32_t>(eid);
                if (ueid >= num_experts) continue;

                const EplbExpertRoute& er = lroutes[ueid];
                uint32_t host_idx = 0u;
                if (er.num_hosts > 1u) {
                    const uint32_t occ = seen_ptr[ueid]++;
                    if (occ >= m_exp) {
                        const uint32_t ovf_idx  = occ - m_exp;
                        const uint32_t n_rep    = uint32_t(er.num_hosts) - 1u;
                        const uint32_t rep_cap  = n_rep * m_exp;
                        if (ovf_idx < rep_cap) {
                            host_idx = 1u + (n_rep == 1u ? 0u : (ovf_idx % n_rep));
                        } else {
                            const uint32_t rem_idx = ovf_idx - rep_cap;
                            host_idx = (er.num_hosts == 2u) ? (rem_idx & 1u)
                                     : (er.num_hosts == 4u) ? (rem_idx & 3u)
                                                            : (rem_idx % er.num_hosts);
                        }
                    }
                }
                if (er.host_ranks[host_idx] != rank) continue;
                const uint32_t local_slot = er.host_slots[host_idx];
                const float    w          = topk_w != nullptr ? topk_w[tk] : 1.0f;
                on_local(static_cast<uint32_t>(tk), tok, ueid, local_slot, w);
            }
        }
    }

    // Convenience helper packing directly into CompactMoe-compatible bucket + overflow structures.
    EplbRankRoutingResult pack_rank_buckets(uint32_t layer_idx,
                                            uint32_t rank,
                                            const int32_t* topk_ids,
                                            const float* topk_w,
                                            uint32_t rows,
                                            uint32_t eff_rows,
                                            uint32_t top_k,
                                            uint32_t m_exp) const {
        EplbRankRoutingResult out{};
        const uint32_t n_slots = effective_local_slots(layer_idx, rank);
        const uint32_t cap     = n_slots * m_exp;
        const size_t   n_tk    = size_t(rows) * size_t(top_k);

        out.n_slots = n_slots;
        out.m_exp   = m_exp;
        out.slot_counts.assign(n_slots, 0u);
        out.bkt_tok.assign(cap, -1);
        out.bkt_w.assign(cap, 0.0f);
        out.slot_row.assign(n_tk, -1);

        route_with_replicas(layer_idx, rank, topk_ids, topk_w, std::min(eff_rows, rows), top_k,
                            [&](uint32_t tk, uint32_t tok, uint32_t /*eid*/, uint32_t local_slot, float w) {
                                if (local_slot >= n_slots) return;
                                const uint32_t c = out.slot_counts[local_slot]++;
                                ++out.total_assigned;
                                if (c < m_exp) {
                                    const uint32_t row = local_slot * m_exp + c;
                                    out.bkt_tok[row] = static_cast<int32_t>(tok);
                                    out.bkt_w[row]   = w;
                                    out.slot_row[tk] = static_cast<int32_t>(row);
                                } else {
                                    out.ovf_items.push_back({local_slot, tk, static_cast<int32_t>(tok), w});
                                    ++out.ovf_tokens;
                                }
                            });

        for (uint32_t s = 0u; s < n_slots; ++s) {
            if (out.slot_counts[s] > m_exp && m_exp > 0u) {
                const uint32_t excess = out.slot_counts[s] - m_exp;
                out.ovf_chunks += (excess + m_exp - 1u) / m_exp;
            }
        }
        return out;
    }

    // Estimates baseline vs EPLB overflow tokens/chunks and rank balance on one layer's routing batch.
    EplbOverflowEstimate estimate_overflow(uint32_t layer_idx,
                                           const int32_t* topk_ids,
                                           uint32_t rows,
                                           uint32_t top_k,
                                           uint32_t m_exp = 0u) const {
        EplbOverflowEstimate est{};
        const uint32_t bucket = m_exp > 0u ? m_exp : geom.m_exp;
        if (topk_ids == nullptr || rows == 0u || top_k == 0u || bucket == 0u || layer_idx >= geom.num_layers) {
            return est;
        }

        const uint32_t world = geom.world;
        std::vector<uint32_t> base_exp_counts(geom.num_experts, 0u);
        uint64_t total_valid = 0ULL;

        const size_t n_tk = size_t(rows) * size_t(top_k);
        for (size_t i = 0u; i < n_tk; ++i) {
            const int32_t eid = topk_ids[i];
            if (eid < 0) continue;
            const uint32_t ueid = static_cast<uint32_t>(eid);
            if (ueid >= geom.num_experts) continue;
            ++base_exp_counts[ueid];
            ++est.base_rank_tokens[eplb_primary_rank(ueid, world)];
            ++total_valid;
        }

        auto accum_ovf = [&](uint32_t c, uint32_t& ovf_tok, uint32_t& ovf_chk, uint32_t& ovf_rows) noexcept {
            if (c <= bucket) return;
            uint32_t ex = c - bucket;
            ovf_tok += ex;
            while (ex > 0u) {
                const uint32_t take = std::min(bucket, ex);
                const uint32_t mr   = (take <= 32u && bucket >= 32u) ? 32u
                                    : ((take <= 64u && bucket >= 64u) ? 64u : bucket);
                ++ovf_chk;
                ovf_rows += mr;
                ex -= take;
            }
        };

        for (uint32_t e = 0u; e < geom.num_experts; ++e) {
            const uint32_t c = base_exp_counts[e];
            est.base_max_expert_load = std::max(est.base_max_expert_load, c);
            accum_ovf(c, est.base_ovf_tokens, est.base_ovf_chunks, est.base_ovf_mme_rows);
        }

        // Exact simulation of replicated routing across all ranks.
        for (uint32_t r = 0u; r < world; ++r) {
            const uint32_t n_slots = effective_local_slots(layer_idx, r);
            std::vector<uint32_t> slot_cnt(n_slots, 0u);
            uint32_t r_tot = 0u;
            route_with_replicas(layer_idx, r, topk_ids, nullptr, rows, top_k,
                                [&](uint32_t /*tk*/, uint32_t /*tok*/, uint32_t /*eid*/,
                                    uint32_t local_slot, float /*w*/) {
                                    if (local_slot < n_slots) {
                                        ++slot_cnt[local_slot];
                                        ++r_tot;
                                    }
                                });
            est.eplb_rank_tokens[r] = r_tot;
            for (uint32_t s = 0u; s < n_slots; ++s) {
                const uint32_t c = slot_cnt[s];
                est.eplb_max_expert_load = std::max(est.eplb_max_expert_load, c);
                accum_ovf(c, est.eplb_ovf_tokens, est.eplb_ovf_chunks, est.eplb_ovf_mme_rows);
            }
        }

        for (uint32_t r = 0u; r < world; ++r) {
            est.base_max_rank_tokens = std::max(est.base_max_rank_tokens, est.base_rank_tokens[r]);
            est.eplb_max_rank_tokens = std::max(est.eplb_max_rank_tokens, est.eplb_rank_tokens[r]);
        }
        const double mean_rank = total_valid > 0ULL ? (double(total_valid) / double(world)) : 1.0;
        est.base_imbalance_ratio = double(est.base_max_rank_tokens) / mean_rank;
        est.eplb_imbalance_ratio = double(est.eplb_max_rank_tokens) / mean_rank;
        return est;
    }

    // Bind source HBM VAs on `src_rank` from `WeightAddrs::sources` (e.g. `r.addrs`).
    template <typename WeightAddrsT>
    bool bind_source_vas(const WeightAddrsT& addrs, uint32_t src_rank, std::string* err = nullptr) {
        const auto lookup = [&](const std::string& name, uint64_t& va) -> bool {
            const auto it = addrs.sources.find(name);
            if (it == addrs.sources.end() || it->second == 0ULL) {
                if (err != nullptr) *err = "eplb: missing source weight VA for " + name;
                return false;
            }
            va = it->second;
            return true;
        };

        for (EplbCopyOp& op : copies) {
            if (op.src_rank != src_rank) continue;
            const EplbExpertTensorNames names = EplbExpertTensorNames::for_expert(op.layer_idx, op.expert_id);
            if (!lookup(names.w1_weight, op.src_w1_weight_va) ||
                !lookup(names.w1_scale,  op.src_w1_scale_va)  ||
                !lookup(names.w3_weight, op.src_w3_weight_va) ||
                !lookup(names.w3_scale,  op.src_w3_scale_va)  ||
                !lookup(names.w2_weight, op.src_w2_weight_va) ||
                !lookup(names.w2_scale,  op.src_w2_scale_va)) {
                return false;
            }
        }
        return true;
    }

    // Format a concise one-line summary for stderr/telemetry logging.
    std::string summary() const {
        char buf[320];
        uint32_t hot_layers = 0u;
        for (uint8_t h : layer_has_rep) {
            if (h != 0u) ++hot_layers;
        }
        std::snprintf(buf, sizeof(buf),
                      "eplb gen=%llu active=%u replicas=%zu layers=%u/%u max_rank_mib=%.2f/%.2f tot_mib=%.2f",
                      static_cast<unsigned long long>(generation),
                      active ? 1u : 0u,
                      copies.size(),
                      hot_layers,
                      geom.num_layers,
                      double(max_rank_used_bytes()) / double(1ULL << 20u),
                      double(budget_bytes_per_rank) / double(1ULL << 20u),
                      double(total_used_bytes()) / double(1ULL << 20u));
        return std::string(buf);
    }
};

// Per-rank HBM slab holding replicated hot-expert MXFP4 weights & UE8M0 scales on `dst_rank`.
// Templated on `HbmAllocT` / `DirectScalCardT` so it works identically with `::ge::DirectScalCard`
// and lightweight CPU unit-test device mocks without platform-specific header dependencies.
template <typename HbmAllocT>
struct EplbRankSlab {
    HbmAllocT alloc{};
    uint64_t  base_va     = 0ULL;
    uint64_t  alloc_bytes = 0ULL;
    uint64_t  generation  = 0ULL;
    uint32_t  rank        = 0u;
    uint32_t  replica_cnt = 0u;

    template <typename DirectScalCardT>
    void clear(DirectScalCardT& dev) noexcept {
        if (alloc.valid() && dev.is_open()) {
            dev.free_hbm(alloc);
        }
        alloc       = HbmAllocT{};
        base_va     = 0ULL;
        alloc_bytes = 0ULL;
        generation  = 0ULL;
        replica_cnt = 0u;
    }

    // Allocates one contiguous 256B-aligned HBM slab on `dst_rank` and populates `dst_*_va`
    // in every `EplbCopyOp` targeting `dst_rank`. Strictly enforces `plan.budget_bytes_per_rank`.
    template <typename DirectScalCardT>
    bool allocate_for_plan(DirectScalCardT& dev, EplbReplicaPlan& plan, uint32_t dst_rank,
                           std::string* err = nullptr) {
        clear(dev);
        rank = dst_rank;
        if (!plan.active || dst_rank >= plan.geom.world) return true;

        uint64_t need = 0ULL;
        uint32_t cnt  = 0u;
        for (const EplbCopyOp& op : plan.copies) {
            if (op.dst_rank != dst_rank) continue;
            need += eplb_detail::align_up_256(op.total_bytes);
            ++cnt;
        }
        if (need == 0ULL) {
            generation = plan.generation;
            return true;
        }
        if (need > plan.budget_bytes_per_rank) {
            if (err != nullptr) {
                *err = "eplb: dst rank " + std::to_string(dst_rank) + " slab (" + std::to_string(need) +
                       " B) exceeds budget (" + std::to_string(plan.budget_bytes_per_rank) + " B)";
            }
            return false;
        }
        alloc = dev.alloc_hbm(need, err);
        if (!alloc.valid()) {
            alloc = HbmAllocT{};
            return false;
        }
        base_va     = alloc.dev_va;
        alloc_bytes = need;
        generation  = plan.generation;
        replica_cnt = cnt;

        uint64_t cursor = base_va;
        for (EplbCopyOp& op : plan.copies) {
            if (op.dst_rank != dst_rank) continue;
            const uint64_t start = cursor;
            op.dst_w1_weight_va = cursor; cursor += eplb_detail::align_up_256(op.w1_weight_bytes);
            op.dst_w1_scale_va  = cursor; cursor += eplb_detail::align_up_256(op.w1_scale_bytes);
            op.dst_w3_weight_va = cursor; cursor += eplb_detail::align_up_256(op.w3_weight_bytes);
            op.dst_w3_scale_va  = cursor; cursor += eplb_detail::align_up_256(op.w3_scale_bytes);
            op.dst_w2_weight_va = cursor; cursor += eplb_detail::align_up_256(op.w2_weight_bytes);
            op.dst_w2_scale_va  = cursor; cursor += eplb_detail::align_up_256(op.w2_scale_bytes);
            if (op.fp8_meta_bytes > 0ULL) {
                op.dst_fp8_meta_va = cursor;
                cursor += eplb_detail::align_up_256(op.fp8_meta_bytes);
            } else {
                op.dst_fp8_meta_va = 0ULL;
            }
            const uint64_t end = start + eplb_detail::align_up_256(op.total_bytes);
            if (cursor > end) {
                clear(dev);
                if (err != nullptr) *err = "eplb: replica tensor layout overflowed slab slot";
                return false;
            }
            cursor = end;
        }
        return true;
    }
};

// Host-staged D2H + H2D transfer for a single EplbCopyOp (safe fallback when cross-card P2P is unused).
// Note: Call after `swizzle_routed_fp4_weights` so replicated packed weights inherit SWZ 0x100 layout.
template <typename DirectScalCardT>
inline bool eplb_execute_copy_op_staged(DirectScalCardT& src_dev,
                                        DirectScalCardT& dst_dev,
                                        const EplbCopyOp& op,
                                        std::vector<uint8_t>& host_buf,
                                        std::string* err = nullptr) {
    if (!op.has_src_vas() || !op.has_dst_vas()) {
        if (err != nullptr) *err = "eplb: copy op missing bound source or destination VAs";
        return false;
    }
    auto copy_one = [&](uint64_t src_va, uint64_t dst_va, uint64_t bytes) -> bool {
        if (bytes == 0ULL) return true;
        if (host_buf.size() < bytes) host_buf.resize(static_cast<size_t>(bytes));
        const size_t src_cap = static_cast<size_t>(src_dev.scratch_bytes());
        const size_t dst_cap = static_cast<size_t>(dst_dev.scratch_bytes());
        if (src_cap == 0u || dst_cap == 0u) {
            if (err != nullptr) *err = "eplb: zero PDMA scratch capacity";
            return false;
        }
        for (uint64_t off = 0ULL; off < bytes; off += src_cap) {
            const size_t chunk = static_cast<size_t>(std::min<uint64_t>(src_cap, bytes - off));
            if (!src_dev.memcpy_d2h(src_dev.scratch_dev_va(), src_va + off, chunk, nullptr, err)) return false;
            std::atomic_thread_fence(std::memory_order_acquire);
            std::memcpy(host_buf.data() + off, src_dev.scratch_host_ptr(), chunk);
        }
        for (uint64_t off = 0ULL; off < bytes; off += dst_cap) {
            const size_t chunk = static_cast<size_t>(std::min<uint64_t>(dst_cap, bytes - off));
            std::memcpy(dst_dev.scratch_host_ptr(), host_buf.data() + off, chunk);
            std::atomic_thread_fence(std::memory_order_release);
            if (!dst_dev.memcpy_h2d(dst_va + off, dst_dev.scratch_dev_va(), chunk, nullptr, err)) return false;
        }
        return true;
    };

    return copy_one(op.src_w1_weight_va, op.dst_w1_weight_va, op.w1_weight_bytes) &&
           copy_one(op.src_w1_scale_va,  op.dst_w1_scale_va,  op.w1_scale_bytes)  &&
           copy_one(op.src_w3_weight_va, op.dst_w3_weight_va, op.w3_weight_bytes) &&
           copy_one(op.src_w3_scale_va,  op.dst_w3_scale_va,  op.w3_scale_bytes)  &&
           copy_one(op.src_w2_weight_va, op.dst_w2_weight_va, op.w2_weight_bytes) &&
           copy_one(op.src_w2_scale_va,  op.dst_w2_scale_va,  op.w2_scale_bytes);
}

// Lock-free online histogram tracker + greedy water-filling hot-expert replica planner.
class EplbController {
public:
    explicit EplbController(const EplbConfig& cfg = EplbConfig::from_env()) {
        reset_config(cfg);
    }

    EplbController(const EplbController&)            = delete;
    EplbController& operator=(const EplbController&) = delete;

    void reset_config(const EplbConfig& cfg) {
        cfg_ = cfg;
        const size_t total_experts = size_t(cfg_.geom.num_layers) * size_t(cfg_.geom.num_experts);
        hits_        = std::make_unique<std::atomic<uint64_t>[]>(total_experts);
        layer_hits_  = std::make_unique<std::atomic<uint64_t>[]>(cfg_.geom.num_layers);
        layer_steps_ = std::make_unique<std::atomic<uint64_t>[]>(cfg_.geom.num_layers);
        reset_histogram();
        plan_generation_.store(0ULL, std::memory_order_relaxed);
    }

    const EplbConfig&   config()   const noexcept { return cfg_; }
    const EplbGeometry& geometry() const noexcept { return cfg_.geom; }
    bool                enabled()  const noexcept { return cfg_.enabled; }

    void set_enabled(bool on) noexcept { cfg_.enabled = on; }

    // Lock-free O(1)-per-entry online histogram update.
    // Safe to call from rank 0 on a shared controller OR identically from each rank on its own controller.
    void record_routing(uint32_t layer_idx,
                        const int32_t* topk_ids,
                        uint32_t rows,
                        uint32_t top_k) noexcept {
        if (topk_ids == nullptr || rows == 0u || top_k == 0u || layer_idx >= cfg_.geom.num_layers) {
            return;
        }
        const uint32_t num_experts = cfg_.geom.num_experts;
        const size_t   layer_base  = size_t(layer_idx) * size_t(num_experts);
        const size_t   n_tk        = size_t(rows) * size_t(top_k);
        uint64_t       valid_hits  = 0ULL;

        for (size_t i = 0u; i < n_tk; ++i) {
            const int32_t eid = topk_ids[i];
            if (eid < 0) continue;
            const uint32_t ueid = static_cast<uint32_t>(eid);
            if (ueid >= num_experts) continue;
            hits_[layer_base + ueid].fetch_add(1ULL, std::memory_order_relaxed);
            ++valid_hits;
        }
        if (valid_hits > 0ULL) {
            layer_hits_[layer_idx].fetch_add(valid_hits, std::memory_order_relaxed);
            layer_steps_[layer_idx].fetch_add(1ULL, std::memory_order_relaxed);
        }
    }

    uint64_t expert_hits(uint32_t layer_idx, uint32_t expert_id) const noexcept {
        if (layer_idx >= cfg_.geom.num_layers || expert_id >= cfg_.geom.num_experts) return 0ULL;
        return hits_[size_t(layer_idx) * size_t(cfg_.geom.num_experts) + size_t(expert_id)].load(
            std::memory_order_relaxed);
    }

    uint64_t layer_total_hits(uint32_t layer_idx) const noexcept {
        if (layer_idx >= cfg_.geom.num_layers) return 0ULL;
        return layer_hits_[layer_idx].load(std::memory_order_relaxed);
    }

    uint64_t layer_recorded_steps(uint32_t layer_idx) const noexcept {
        if (layer_idx >= cfg_.geom.num_layers) return 0ULL;
        return layer_steps_[layer_idx].load(std::memory_order_relaxed);
    }

    void reset_histogram() noexcept {
        const size_t total = size_t(cfg_.geom.num_layers) * size_t(cfg_.geom.num_experts);
        for (size_t i = 0u; i < total; ++i) {
            hits_[i].store(0ULL, std::memory_order_relaxed);
        }
        for (uint32_t l = 0u; l < cfg_.geom.num_layers; ++l) {
            layer_hits_[l].store(0ULL, std::memory_order_relaxed);
            layer_steps_[l].store(0ULL, std::memory_order_relaxed);
        }
    }

    // Halving EWMA decay (`hits >>= shift`) for adapting to workload shifts over long serving runs.
    void decay_histogram(uint32_t shift = 1u) noexcept {
        if (shift == 0u || shift >= 64u) return;
        const uint32_t num_experts = cfg_.geom.num_experts;
        for (uint32_t l = 0u; l < cfg_.geom.num_layers; ++l) {
            const size_t base = size_t(l) * size_t(num_experts);
            uint64_t lsum = 0ULL;
            for (uint32_t e = 0u; e < num_experts; ++e) {
                const uint64_t cur = hits_[base + e].load(std::memory_order_relaxed);
                const uint64_t dec = cur >> shift;
                hits_[base + e].store(dec, std::memory_order_relaxed);
                lsum += dec;
            }
            layer_hits_[l].store(lsum, std::memory_order_relaxed);
        }
    }

    // Convenience overload using configured budget and max_replicas_per_layer.
    EplbReplicaPlan compute_replica_plan() const {
        return compute_replica_plan(cfg_.max_replicas_per_layer, cfg_.budget_bytes_per_rank);
    }

    // Greedy water-filling replica allocator.
    //
    // Algorithm:
    //   1. Snapshot per-layer histograms and compute each layer's mean expert load `mean_L = total_L / E`.
    //   2. Initialize per-(layer, rank) effective load from primary expert ownership (`eid % world`).
    //   3. Repeatedly select the hottest eligible `(layer, expert)` whose current per-host load
    //      `h / copies` strictly exceeds `hot_ratio * mean_L`, maximizing marginal load reduction
    //      `delta_ratio = (h / mean_L) / (copies * (copies + 1))` (with deterministic tie-breaking).
    //   4. Place the replica on the eligible destination rank `dst` that:
    //        (a) does not yet host `(layer, expert)`,
    //        (b) has remaining HBM budget `rank_used_bytes[dst] + replica_bytes <= budget_bytes_per_rank`,
    //        (c) has minimum current effective load in `layer` (ties broken by fewer total replicas, then rank ID).
    //   5. Update effective loads across all hosting ranks of `(layer, expert)` and record the `EplbCopyOp`.
    EplbReplicaPlan compute_replica_plan(uint32_t max_replicas_per_layer,
                                         uint64_t budget_bytes_per_rank) const {
        const uint64_t gen = plan_generation_.fetch_add(1ULL, std::memory_order_relaxed) + 1ULL;
        EplbReplicaPlan plan{};
        const EplbGeometry& g = cfg_.geom;
        plan.init_identity(g, budget_bytes_per_rank, gen);

        if (!cfg_.enabled || !g.valid() || g.world <= 1u || max_replicas_per_layer == 0u) {
            return plan;
        }

        const uint64_t w1_wb   = g.w1_weight_bytes();
        const uint64_t w1_sb   = g.w1_scale_bytes();
        const uint64_t w3_wb   = g.w3_weight_bytes();
        const uint64_t w3_sb   = g.w3_scale_bytes();
        const uint64_t w2_wb   = g.w2_weight_bytes();
        const uint64_t w2_sb   = g.w2_scale_bytes();
        const uint64_t pack_b  = g.expert_packed_bytes();
        const uint64_t scale_b = g.expert_scale_bytes();
        const uint64_t fp8_b   = g.include_fp8_chan_scales ? g.expert_fp8_meta_bytes() : 0ULL;
        const uint64_t rep_b   = g.expert_replica_bytes();

        if (rep_b == 0ULL || budget_bytes_per_rank < rep_b) {
            return plan;
        }

        const uint32_t L = g.num_layers;
        const uint32_t E = g.num_experts;
        const uint32_t W = g.world;
        const double   hot_ratio = cfg_.hot_ratio >= 1.0 ? cfg_.hot_ratio : kEplbDefaultHotRatio;

        // Snapshot histograms & compute per-layer mean and initial per-(layer, rank) loads.
        std::vector<uint64_t> snap(size_t(L) * size_t(E), 0ULL);
        std::vector<double>   layer_mean(L, 0.0);
        std::vector<bool>     layer_eligible(L, false);
        std::vector<double>   rank_layer_load(size_t(L) * size_t(W), 0.0);

        for (uint32_t l = 0u; l < L; ++l) {
            const size_t base = size_t(l) * size_t(E);
            uint64_t lsum = 0ULL;
            for (uint32_t e = 0u; e < E; ++e) {
                const uint64_t h = hits_[base + e].load(std::memory_order_relaxed);
                snap[base + e] = h;
                lsum += h;
                const uint32_t pr = eplb_primary_rank(e, W);
                rank_layer_load[size_t(l) * size_t(W) + size_t(pr)] += double(h);
            }
            if (lsum >= cfg_.min_layer_hits && lsum > 0ULL) {
                layer_mean[l]     = double(lsum) / double(E);
                layer_eligible[l] = (layer_mean[l] > 0.0);
            }
        }

        // Pre-filter candidate list to only hot experts (`h > hot_ratio * mean_L`) so greedy steps are O(H).
        struct Candidate {
            uint32_t layer_idx = 0u;
            uint32_t expert_id = 0u;
            uint64_t hits      = 0ULL;
            double   mean      = 1.0;
        };
        std::vector<Candidate> cands;
        for (uint32_t l = 0u; l < L; ++l) {
            if (!layer_eligible[l]) continue;
            const size_t base = size_t(l) * size_t(E);
            const double thresh = hot_ratio * layer_mean[l];
            for (uint32_t e = 0u; e < E; ++e) {
                const uint64_t h = snap[base + e];
                if (double(h) > thresh) {
                    cands.push_back(Candidate{l, e, h, layer_mean[l]});
                }
            }
        }
        if (cands.empty()) {
            return plan;
        }

        // Greedy water-filling loop bounded strictly by per-rank HBM budget & max_replicas_per_layer.
        while (true) {
            int64_t  best_idx   = -1;
            uint32_t best_dst   = W;
            double   best_score = -1.0;
            uint64_t best_hits  = 0ULL;

            for (size_t i = 0u; i < cands.size(); ++i) {
                const Candidate& c = cands[i];
                if (plan.layer_rep_count[c.layer_idx] >= max_replicas_per_layer) continue;

                const EplbExpertRoute& er = plan.route_entry(c.layer_idx, c.expert_id);
                if (er.num_hosts >= W) continue;

                // Current per-replica load must still exceed `hot_ratio * mean`.
                const double cur_per_host = double(c.hits) / double(er.num_hosts);
                if (cur_per_host <= hot_ratio * c.mean) continue;

                // Find the least-loaded eligible destination rank within HBM budget.
                uint32_t chosen_dst     = W;
                double   chosen_load    = std::numeric_limits<double>::infinity();
                uint32_t chosen_rep_cnt = std::numeric_limits<uint32_t>::max();
                for (uint32_t r = 0u; r < W; ++r) {
                    if ((er.host_mask & static_cast<uint8_t>(1u << r)) != 0u) continue;
                    if (plan.rank_used_bytes[r] + rep_b > budget_bytes_per_rank) continue;
                    const double   rload = rank_layer_load[size_t(c.layer_idx) * size_t(W) + size_t(r)];
                    const uint32_t rcnt  = plan.rank_replica_count[r];
                    if (rload < chosen_load - 1e-9 ||
                        (std::fabs(rload - chosen_load) <= 1e-9 && rcnt < chosen_rep_cnt) ||
                        (std::fabs(rload - chosen_load) <= 1e-9 && rcnt == chosen_rep_cnt && r < chosen_dst)) {
                        chosen_dst     = r;
                        chosen_load    = rload;
                        chosen_rep_cnt = rcnt;
                    }
                }
                if (chosen_dst >= W) continue;

                // Water-filling marginal reduction in normalized per-host load:
                // (h / mean) * (1 / c - 1 / (c + 1)) = (h / mean) / (c * (c + 1)).
                const double k_cur = double(er.num_hosts);
                const double score = (double(c.hits) / c.mean) / (k_cur * (k_cur + 1.0));

                bool better = false;
                if (best_idx < 0) {
                    better = true;
                } else if (score > best_score + 1e-12) {
                    better = true;
                } else if (std::fabs(score - best_score) <= 1e-12) {
                    if (c.hits > best_hits) {
                        better = true;
                    } else if (c.hits == best_hits) {
                        const Candidate& prev = cands[static_cast<size_t>(best_idx)];
                        if (c.layer_idx < prev.layer_idx ||
                            (c.layer_idx == prev.layer_idx && c.expert_id < prev.expert_id)) {
                            better = true;
                        }
                    }
                }
                if (better) {
                    best_idx   = static_cast<int64_t>(i);
                    best_dst   = chosen_dst;
                    best_score = score;
                    best_hits  = c.hits;
                }
            }

            if (best_idx < 0 || best_dst >= W) break;

            const Candidate& win = cands[static_cast<size_t>(best_idx)];
            EplbExpertRoute& er = plan.routes[size_t(win.layer_idx) * size_t(E) + size_t(win.expert_id)];
            const uint32_t old_hosts = er.num_hosts;
            const uint32_t new_hosts = old_hosts + 1u;

            // Update per-(layer, rank) effective load model across existing + new hosting ranks.
            const double old_share = double(win.hits) / double(old_hosts);
            const double new_share = double(win.hits) / double(new_hosts);
            const double delta_off = old_share - new_share;
            const size_t rl_base   = size_t(win.layer_idx) * size_t(W);
            for (uint32_t hi = 0u; hi < old_hosts; ++hi) {
                const uint32_t hr = er.host_ranks[hi];
                rank_layer_load[rl_base + hr] = std::max(0.0, rank_layer_load[rl_base + hr] - delta_off);
            }
            rank_layer_load[rl_base + best_dst] += new_share;

            // Assign deterministic local replica slot on `best_dst`: `n_local + ordinal`.
            const size_t   lr_idx   = size_t(win.layer_idx) * size_t(W) + size_t(best_dst);
            const uint16_t rep_ord  = plan.layer_rank_reps[lr_idx]++;
            const uint32_t dst_slot = g.n_local + uint32_t(rep_ord);

            er.host_ranks[old_hosts] = static_cast<uint8_t>(best_dst);
            er.host_slots[old_hosts] = static_cast<uint16_t>(dst_slot);
            er.host_mask             = static_cast<uint8_t>(er.host_mask | static_cast<uint8_t>(1u << best_dst));
            er.num_hosts             = static_cast<uint8_t>(new_hosts);

            plan.layer_has_rep[win.layer_idx] = 1u;
            ++plan.layer_rep_count[win.layer_idx];
            plan.rank_used_bytes[best_dst] += rep_b;
            ++plan.rank_replica_count[best_dst];

            EplbCopyOp op{};
            op.layer_idx       = win.layer_idx;
            op.expert_id       = win.expert_id;
            op.src_rank        = eplb_primary_rank(win.expert_id, W);
            op.dst_rank        = best_dst;
            op.src_local_idx   = eplb_primary_local_idx(win.expert_id, W);
            op.dst_local_slot  = dst_slot;
            op.w1_weight_bytes = w1_wb;
            op.w1_scale_bytes  = w1_sb;
            op.w3_weight_bytes = w3_wb;
            op.w3_scale_bytes  = w3_sb;
            op.w2_weight_bytes = w2_wb;
            op.w2_scale_bytes  = w2_sb;
            op.packed_w_bytes  = pack_b;
            op.scale_bytes     = scale_b;
            op.fp8_meta_bytes  = fp8_b;
            op.total_bytes     = rep_b;
            plan.copies.push_back(op);
        }

        plan.active = !plan.copies.empty();
        return plan;
    }

private:
    EplbConfig                           cfg_{};
    std::unique_ptr<std::atomic<uint64_t>[]> hits_;
    std::unique_ptr<std::atomic<uint64_t>[]> layer_hits_;
    std::unique_ptr<std::atomic<uint64_t>[]> layer_steps_;
    mutable std::atomic<uint64_t>        plan_generation_{0ULL};
};

// Lightweight per-rank EPLB routing handle holding an immutable `EplbReplicaPlan` snapshot
// and overflow-offload telemetry for CompactMoE live routing.
class EplbRouter {
public:
    void reset() noexcept {
        plan_.reset();
        routed_layers_     = 0ULL;
        offloaded_tokens_  = 0ULL;
        rebalance_installs_ = 0ULL;
    }

    void install_plan(std::shared_ptr<const EplbReplicaPlan> plan) noexcept {
        plan_ = std::move(plan);
        if (plan_ && plan_->active) {
            ++rebalance_installs_;
        }
    }

    const std::shared_ptr<const EplbReplicaPlan>& plan() const noexcept { return plan_; }

    uint64_t generation() const noexcept { return plan_ ? plan_->generation : 0ULL; }

    bool active() const noexcept { return plan_ && plan_->active; }

    bool has_layer_replicas(uint32_t layer_idx) const noexcept {
        return plan_ && plan_->has_layer_replicas(layer_idx);
    }

    uint32_t replicas_on_rank(uint32_t layer_idx, uint32_t rank) const noexcept {
        return plan_ ? plan_->replicas_on_rank(layer_idx, rank) : 0u;
    }

    uint64_t routed_layers()      const noexcept { return routed_layers_; }
    uint64_t offloaded_tokens()   const noexcept { return offloaded_tokens_; }
    uint64_t rebalance_installs() const noexcept { return rebalance_installs_; }

    template <typename EmitLocalFn>
    void route_layer(uint32_t layer_idx,
                     uint32_t rank,
                     const int32_t* topk_ids,
                     const float* topk_w,
                     uint32_t eff_rows,
                     uint32_t top_k,
                     uint32_t m_exp,
                     EmitLocalFn&& on_local) {
        if (!plan_) return;
        ++routed_layers_;
        const uint32_t n_local = plan_->geom.n_local;
        plan_->route_overflow_with_replicas(
            layer_idx, rank, topk_ids, topk_w, eff_rows, top_k, m_exp,
            [&](uint32_t tk, uint32_t tok, uint32_t eid, uint32_t local_slot, float w) {
                if (local_slot >= n_local) {
                    ++offloaded_tokens_;
                }
                on_local(tk, tok, eid, local_slot, w);
            });
    }

private:
    std::shared_ptr<const EplbReplicaPlan> plan_;
    uint64_t                               routed_layers_      = 0ULL;
    uint64_t                               offloaded_tokens_   = 0ULL;
    uint64_t                               rebalance_installs_ = 0ULL;
};

} // namespace banz::dsv41
