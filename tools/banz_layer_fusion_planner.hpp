// SPDX-License-Identifier: Apache-2.0
// Banz F1: model-agnostic layer fusion planner + FP8 epilogue placement + 24-TPC grid sizing +
// barrier pruning + MoE engine selection + dequant elimination
// (`tools/banz_layer_fusion_planner.hpp`).
//
// Every pass consumes and produces `banz::hbmsched::ModelTrace`, matches on op ROLES (not model
// names), and reports, per rule, whether the fused kernel is wired, wired behind an OFF lever,
// built but unwired, busted on silicon, or missing. A new model gets every rule for free by
// emitting a trace with roles. Kernel status is sourced from kernels/src + tpc_kernels call-site
// counts in the two runners and the E2E_LEVER_LEDGER busted table (2026-12-12 snapshot).
#pragma once

#include "banz/hbm_stream_scheduler.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace banz::fusion {

using hbmsched::CostModel;
using hbmsched::Engine;
using hbmsched::ModelTrace;
using hbmsched::OpRecord;
using hbmsched::OpRole;

enum class KernelStatus : uint8_t {
    kWiredOn       = 0u, // Call sites in this runner, on at production defaults
    kWiredLeverOff = 1u, // Call sites in this runner behind a default-OFF lever
    kExistsUnwired = 2u, // ELF built, zero call sites in this runner
    kOtherRunner   = 3u, // Wired only in the other runner (portable, needs hook)
    kBusted        = 4u, // Silicon-proven regression: never apply
    kMissing       = 5u, // No kernel yet: build target
    kNotApplicable = 6u,
};

inline const char* status_name(KernelStatus s) noexcept {
    switch (s) {
        case KernelStatus::kWiredOn:       return "wired-on";
        case KernelStatus::kWiredLeverOff: return "wired-lever-off";
        case KernelStatus::kExistsUnwired: return "exists-unwired";
        case KernelStatus::kOtherRunner:   return "other-runner-only";
        case KernelStatus::kBusted:        return "busted";
        case KernelStatus::kMissing:       return "missing";
        case KernelStatus::kNotApplicable: return "n/a";
    }
    return "?";
}

// One pattern element: `role` repeated between min and max times (consecutive TPC ops).
struct RoleRep {
    OpRole   role;
    uint8_t  min = 1u;
    uint8_t  max = 1u;
};

struct FusionRule {
    std::string id;
    std::string plain_name;
    std::vector<RoleRep> pattern;
    std::string kernel;          // Existing ELF (kernels/src or tpc_kernels) or proposed name
    OpRole      out_role = OpRole::kOther;
    bool        tpc24 = true;    // Fused kernel spans 24 TPCs at B=1
    bool        fp8_epilogue = false;
    KernelStatus qwen4 = KernelStatus::kMissing;
    KernelStatus glm53 = KernelStatus::kMissing;
    std::string evidence;
};

inline KernelStatus status_for(const FusionRule& r, const std::string& runner) {
    if (runner == "qwen4") return r.qwen4;
    if (runner == "glm53") return r.glm53;
    // Generic new model: anything that exists anywhere is portable, busted stays busted.
    const KernelStatus best = std::min(r.qwen4, r.glm53);
    if (best == KernelStatus::kBusted) return KernelStatus::kBusted;
    if (best == KernelStatus::kMissing) return KernelStatus::kMissing;
    return KernelStatus::kOtherRunner;
}

// Rule catalog (priority order: longest / highest value first).
inline std::vector<FusionRule> default_rules() {
    using R = OpRole;
    using S = KernelStatus;
    std::vector<FusionRule> v;
    v.push_back({"F-KDA", "conv1d x3 + KDA recurrence + o-norm*sigmoid in one 24-TPC kernel",
                 {{R::kRecurrent, 2, 4}, {R::kNorm}}, "kernels/src/banz_glm53_kda_mega_bf16.c",
                 R::kRecurrent, true, false, S::kNotApplicable, S::kWiredLeverOff,
                 "g=2 call sites, kda_mega lever off (MEGA-08 / T2-02 step 7)"});
    v.push_back({"F-NRK", "head RMSNorm + RoPE + INT4 KV quant scatter (q and k)",
                 {{R::kRope, 1, 2}, {R::kKvCache, 1, 2}}, "kernels/src/banz_megafused_norm_rope_f8.c (M1)",
                 R::kRope, false, false, S::kExistsUnwired, S::kExistsUnwired,
                 "0 call sites in both runners (R57-10)"});
    v.push_back({"F-SKV", "INT4 KV dequant fused into split-KV decode attention",
                 {{R::kKvCache, 1, 18}, {R::kRope, 0, 1}, {R::kAttention}},
                 "kernels/src/banz_qwen4_splitkv_int4_bf16.c / banz_splitkv_int4_attn_bf16.c",
                 R::kAttention, true, false, S::kWiredLeverOff, S::kWiredLeverOff,
                 "q=4 (splitkv_int4_24tpc off), g=3 (splitkv_int4_inline off)"});
    v.push_back({"F-AGT", "attention output + sigmoid gate epilogue",
                 {{R::kAttention}, {R::kActivation}}, "banz_attn_gate_epilogue (proposed)",
                 R::kAttention, true, false, S::kMissing, S::kNotApplicable,
                 "Qwen4 QSA: attn -> sigmoid_mul (10/step)"});
    v.push_back({"F-ATR", "attention output FWHT folded into attention epilogue",
                 {{R::kAttention}, {R::kRope}}, "mla_dsa_attn_decode o-side FWHT epilogue (proposed)",
                 R::kAttention, true, false, S::kNotApplicable, S::kMissing,
                 "GLM MLA: attn -> o_abs FWHT (11/step)"});
    v.push_back({"F-FKV", "FWHT + INT4 KV quant scatter",
                 {{R::kRope}, {R::kKvCache}}, "turboquant_fwht + int4_kv_quant fused (R57-11, proposed)",
                 R::kKvCache, true, false, S::kNotApplicable, S::kMissing,
                 "R57-11 queued, no ELF"});
    v.push_back({"F-MLP", "routed expert gate_up + SwiGLU + down + combine (per-expert, fixed-order)",
                 {{R::kMoeGemm, 2, 2}, {R::kMoeScatter, 0, 1}}, "banz_prmoe_expert_mlp_f8 (proposed)",
                 R::kMoeGemm, true, true, S::kMissing, S::kMissing,
                 "gu needs only its own expert; combine stays deterministic"});
    v.push_back({"F-MHC", "mHC Sinkhorn + 4-stream collapse + RMSNorm -> FP8 (parallel mode)",
                 {{R::kHyperConn}, {R::kNorm}}, "kernels/src/banz_glm53_mhc_sink_norm_f8.c (parallel, W23-G10)",
                 R::kNorm, false, true, S::kNotApplicable, S::kWiredLeverOff,
                 "g=7; serial mode is BUST-18, parallel mode only"});
    v.push_back({"F-RNQ", "residual + RMSNorm -> FP8 (dual BF16 + FP8 out)",
                 {{R::kResidual}, {R::kNorm}, {R::kQuantFp8, 0, 1}}, "kernels/src/banz_megafused_norm_rope_f8.c (M0)",
                 R::kNorm, false, true, S::kExistsUnwired, S::kExistsUnwired,
                 "0 call sites (R57-10)"});
    v.push_back({"F-ACQ", "SwiGLU / activation + FP8 quant",
                 {{R::kActivation}, {R::kQuantFp8}}, "kernels/src/banz_swiglu_f8quant_bf16.c",
                 R::kActivation, false, true, S::kWiredOn, S::kWiredOn, "q=5 g=3"});
    v.push_back({"F-NRM", "norm/HC op chain (two adjacent norm or HC ops)",
                 {{R::kNorm}, {R::kNorm}}, "banz_qwen4_mega_post_f8 / banz_glm53_mhc_24tpc",
                 R::kNorm, true, true, S::kWiredLeverOff, S::kWiredLeverOff,
                 "mega_post_f8 off (MEGA-01), mhc_24tpc off"});
    v.push_back({"F-PLE", "PLE gate + norm chain",
                 {{R::kActivation}, {R::kNorm}}, "qwen4_ple_gate (extend mode)",
                 R::kActivation, false, false, S::kMissing, S::kNotApplicable, "layer 1 only"});
    v.push_back({"F-HCP", "HC pre-mix as one TPC FP8 GEMV (w_down+silu+w_up+gmean+w_inj)",
                 {}, "kernels/src/banz_qwen4_hc_pre_mix_t1_fp8.c",
                 R::kHyperConn, true, false, S::kBusted, S::kNotApplicable,
                 "BUST-36: +0.61 ms on silicon; listed so it is never re-proposed"});
    return v;
}

struct AppliedFusion {
    std::string  rule_id;
    std::string  kernel;
    KernelStatus status = KernelStatus::kMissing;
    uint32_t     matches = 0u;
    uint32_t     ops_removed = 0u;
    double       saved_us = 0.0; // Filled by rank_fusions (rule applied alone)
};

struct PassResult {
    ModelTrace                 trace;
    std::vector<AppliedFusion> applied;
    uint32_t                   ops_before = 0u;
    uint32_t                   ops_after = 0u;
    std::vector<std::string>   notes;
};

namespace detail {

inline bool breaks_run(const OpRecord& op) {
    // A non-sibling MME / op9 / AR / host op ends a TPC dataflow run; sibling MMEs do not.
    if (op.engine == Engine::kTpc) return false;
    if ((op.engine == Engine::kMme || op.engine == Engine::kOp9) && op.sibling_of_prev) return false;
    return true;
}

// Tries to match `rule` at TPC position list `tpc_idx[p..]`; returns consumed TPC count or 0.
inline size_t match_at(const std::vector<size_t>& tpc_idx, size_t p, const ModelTrace& t,
                       const FusionRule& rule) {
    if (rule.pattern.empty()) return 0u;
    size_t q = p;
    for (const auto& el : rule.pattern) {
        size_t cnt = 0u;
        while (q < tpc_idx.size() && cnt < el.max && t.ops[tpc_idx[q]].role == el.role &&
               t.ops[tpc_idx[q]].fused_from == 1u) {
            ++q;
            ++cnt;
        }
        if (cnt < el.min) return 0u;
    }
    const size_t n = q - p;
    return (n >= 2u) ? n : 0u;
}

inline OpRecord fuse_ops(const ModelTrace& t, const std::vector<size_t>& idx, const FusionRule& r) {
    OpRecord f = t.ops[idx.front()];
    f.name = r.kernel;
    f.role = r.out_role;
    f.fused_from = uint32_t(idx.size());
    double compute = 0.0, cmax = 0.0;
    uint64_t wb = 0u, ab = 0u;
    uint32_t boxes = 0u, units = 0u;
    bool fp8 = false;
    for (size_t k : idx) {
        const auto& o = t.ops[k];
        const double c = (o.compute_us > 0.0) ? o.compute_us : 1.04;
        compute += c;
        cmax = std::max(cmax, c);
        wb += o.weight_bytes;
        ab += o.act_bytes;
        boxes = std::max(boxes, o.tpc_boxes);
        units = std::max(units, o.parallel_units);
        fp8 = fp8 || o.fp8_out;
    }
    // Intermediates stay in registers/SLM: compute shrinks toward the longest stage.
    f.compute_us = std::max(cmax, 0.6 * compute);
    f.weight_bytes = wb;
    f.act_bytes = ab;
    f.tpc_boxes = r.tpc24 ? hbmsched::kNumTpc : boxes;
    f.parallel_units = r.tpc24 ? std::max(units, hbmsched::kNumTpc) : units;
    f.fp8_out = fp8 || r.fp8_epilogue;
    f.barrier_before = t.ops[idx.front()].barrier_before;
    f.sibling_of_prev = t.ops[idx.front()].sibling_of_prev;
    return f;
}

} // namespace detail

// Applies every rule whose status is allowed. `allow` is a bitmask over KernelStatus values.
inline constexpr uint32_t allow_bit(KernelStatus s) { return 1u << uint32_t(s); }
inline constexpr uint32_t kAllowExisting = allow_bit(KernelStatus::kWiredOn) |
                                           allow_bit(KernelStatus::kWiredLeverOff) |
                                           allow_bit(KernelStatus::kExistsUnwired) |
                                           allow_bit(KernelStatus::kOtherRunner);
inline constexpr uint32_t kAllowAll = kAllowExisting | allow_bit(KernelStatus::kMissing);

inline PassResult apply_fusions(const ModelTrace& in, const std::string& runner, uint32_t allow,
                                const std::vector<FusionRule>& rules = default_rules(),
                                const std::string& only_rule = std::string()) {
    PassResult res{};
    res.ops_before = uint32_t(in.ops.size());
    std::map<std::string, AppliedFusion> agg;
    ModelTrace cur = in;
    for (int iter = 0; iter < 4; ++iter) {
        bool changed = false;
        ModelTrace next = cur;
        next.ops.clear();
        size_t i = 0;
        while (i < cur.ops.size()) {
            // Gather the run: TPC ops in the same layer until a breaking op.
            if (cur.ops[i].engine != Engine::kTpc) { next.ops.push_back(cur.ops[i]); ++i; continue; }
            const uint32_t layer = cur.ops[i].layer;
            size_t j = i;
            std::vector<size_t> tpc_idx;
            while (j < cur.ops.size() && cur.ops[j].layer == layer && !detail::breaks_run(cur.ops[j])) {
                if (cur.ops[j].engine == Engine::kTpc) tpc_idx.push_back(j);
                ++j;
            }
            // Greedy rule matching over the TPC list.
            std::vector<bool> consumed(cur.ops.size(), false);
            std::map<size_t, OpRecord> replacement; // first index -> fused op
            size_t p = 0;
            while (p < tpc_idx.size()) {
                size_t best = 0u;
                const FusionRule* br = nullptr;
                for (const auto& r : rules) {
                    if (!only_rule.empty() && r.id != only_rule) continue;
                    const KernelStatus st = status_for(r, runner);
                    if ((allow & allow_bit(st)) == 0u) continue;
                    const size_t m = detail::match_at(tpc_idx, p, cur, r);
                    if (m > best) { best = m; br = &r; }
                }
                if (br) {
                    std::vector<size_t> idx(tpc_idx.begin() + long(p), tpc_idx.begin() + long(p + best));
                    replacement[idx.front()] = detail::fuse_ops(cur, idx, *br);
                    for (size_t k = 1; k < idx.size(); ++k) consumed[idx[k]] = true;
                    auto& a = agg[br->id];
                    a.rule_id = br->id;
                    a.kernel = br->kernel;
                    a.status = status_for(*br, runner);
                    ++a.matches;
                    a.ops_removed += uint32_t(best - 1u);
                    changed = true;
                    p += best;
                } else {
                    ++p;
                }
            }
            for (size_t k = i; k < j; ++k) {
                if (consumed[k]) continue;
                auto it = replacement.find(k);
                next.ops.push_back(it != replacement.end() ? it->second : cur.ops[k]);
            }
            i = j;
        }
        cur = std::move(next);
        if (!changed) break;
        // Fused ops carry fused_from > 1 and never re-fuse, so one more pass only picks leftovers.
    }
    res.trace = std::move(cur);
    res.ops_after = uint32_t(res.trace.ops.size());
    for (auto& kv : agg) res.applied.push_back(kv.second);
    return res;
}

// Ranks each rule by ms saved when applied alone on top of `in` (simulated with `cm`).
inline std::vector<AppliedFusion> rank_fusions(const ModelTrace& in, const std::string& runner,
                                               const CostModel& cm, uint32_t allow = kAllowAll) {
    std::vector<AppliedFusion> out;
    const double base = hbmsched::simulate(in, cm).step_us;
    for (const auto& r : default_rules()) {
        PassResult pr = apply_fusions(in, runner, allow, default_rules(), r.id);
        if (pr.applied.empty()) continue;
        AppliedFusion a = pr.applied.front();
        a.saved_us = base - hbmsched::simulate(pr.trace, cm).step_us;
        out.push_back(a);
    }
    std::sort(out.begin(), out.end(),
              [](const AppliedFusion& a, const AppliedFusion& b) { return a.saved_us > b.saved_us; });
    return out;
}

// Adjacent TPC role pairs that remain after fusion, separated by a barrier: candidates for
// new kernels. Ranked by count x (dispatch + barrier) saving.
struct MissingPair {
    std::string pair;
    uint32_t    count = 0u;
    double      est_saved_us = 0.0;
};

inline std::vector<MissingPair> find_missing_pairs(const ModelTrace& t, const CostModel& cm) {
    std::map<std::string, uint32_t> cnt;
    for (size_t i = 1; i < t.ops.size(); ++i) {
        const auto& a = t.ops[i - 1];
        const auto& b = t.ops[i];
        if (a.engine != Engine::kTpc || b.engine != Engine::kTpc) continue;
        if (a.layer != b.layer || b.sibling_of_prev || !b.barrier_before) continue;
        cnt[std::string(hbmsched::role_name(a.role)) + "+" + hbmsched::role_name(b.role)]++;
    }
    std::vector<MissingPair> v;
    for (auto& kv : cnt) {
        v.push_back({kv.first, kv.second,
                     double(kv.second) * (cm.tpc_dispatch_us + cm.barrier_us)});
    }
    std::sort(v.begin(), v.end(),
              [](const MissingPair& a, const MissingPair& b) { return a.est_saved_us > b.est_saved_us; });
    return v;
}

// --------------------------------------------------------------------------
// FP8 epilogue placement rule
// --------------------------------------------------------------------------
// A standalone FP8 quant op is folded into the nearest upstream TPC producer in the same layer
// when no non-sibling MME sits between them (the producer then emits BF16 + FP8 dual output).
// If the nearest upstream producer is an MME the quant stays (Gaudi 2 MME cannot emit the
// dynamic per-row FP8 scale), and the rule reports it as "kept: MME producer".
struct EpilogueReport {
    uint32_t folded = 0u;
    uint32_t folded_by_value_id = 0u; // Producer proven by matching value IDs (the rest used the walk heuristic)
    uint32_t kept_hidden = 0u;        // Sibling quant already overlapped behind an MME: folding gains nothing
    uint32_t kept_mme_producer = 0u;
    uint32_t kept_no_producer = 0u;
    std::vector<std::string> folded_into; // producer kernel names (needs FP8 epilogue variant)
};

inline ModelTrace place_fp8_epilogues(const ModelTrace& in, EpilogueReport* rep = nullptr,
                                      bool fold_hidden = false) {
    ModelTrace out = in;
    out.ops.clear();
    EpilogueReport r{};
    for (size_t i = 0; i < in.ops.size(); ++i) {
        const auto& op = in.ops[i];
        if (op.engine != Engine::kTpc || op.role != OpRole::kQuantFp8) { out.ops.push_back(op); continue; }
        if (op.sibling_of_prev && !fold_hidden) {
            // Off the critical path (runs beside sibling MMEs): moving it into a producer epilogue
            // would lengthen the producer instead of removing exposed time.
            ++r.kept_hidden;
            out.ops.push_back(op);
            continue;
        }
        // Preferred: resolve the quantized edge by value ID (internal F2: never by position).
        if (op.in_value != 0u) {
            long q = long(out.ops.size()) - 1;
            while (q >= 0 && out.ops[size_t(q)].out_value != op.in_value) --q;
            if (q < 0) { ++r.kept_no_producer; out.ops.push_back(op); continue; }
            auto& p = out.ops[size_t(q)];
            if (p.engine != Engine::kTpc) { ++r.kept_mme_producer; out.ops.push_back(op); continue; }
            p.fp8_out = true; // producer emits BF16 + FP8 (BF16 kept for its other consumers)
            p.compute_us = ((p.compute_us > 0.0) ? p.compute_us : 1.04) + 0.3;
            ++r.folded;
            ++r.folded_by_value_id;
            r.folded_into.push_back(p.name);
            continue;
        }
        // Fallback heuristic (no value IDs): walk back in `out` for the producer. A quant that is a
        // sibling of the preceding group is independent of that whole group (it reads the group's
        // input), so the walk skips it.
        long k = long(out.ops.size()) - 1;
        bool mme_between = false;
        bool independent = op.sibling_of_prev;
        long prod = -1;
        while (k >= 0 && out.ops[size_t(k)].layer == op.layer) {
            const auto& c = out.ops[size_t(k)];
            if (independent) {
                if (!c.sibling_of_prev) independent = false; // group head reached, skip it too
                --k;
                continue;
            }
            if (c.engine == Engine::kTpc && c.role != OpRole::kRouter && c.role != OpRole::kSampler) {
                prod = k;
                break;
            }
            if ((c.engine == Engine::kMme || c.engine == Engine::kOp9) && !c.sibling_of_prev) {
                mme_between = true;
                break;
            }
            --k;
        }
        if (prod >= 0 && !mme_between) {
            auto& p = out.ops[size_t(prod)];
            p.fp8_out = true;
            p.compute_us = ((p.compute_us > 0.0) ? p.compute_us : 1.04) + 0.3;
            ++r.folded;
            r.folded_into.push_back(p.name);
        } else if (prod >= 0 || mme_between) {
            ++r.kept_mme_producer;
            out.ops.push_back(op);
        } else {
            ++r.kept_no_producer;
            out.ops.push_back(op);
        }
    }
    // A removed op's successor inherits nothing: its own barrier still orders it after the producer.
    if (rep) *rep = r;
    return out;
}

// --------------------------------------------------------------------------
// 24-TPC grid sizing rule
// --------------------------------------------------------------------------
// new_boxes = min(24, parallel_units) when that saves more than `min_gain_us`; norms with fewer
// units than 24 are widened by redundant reduction (every TPC re-reduces the full row, which
// costs a few KB of extra reads at decode and needs no second op). Sequential 1-unit kernels
// (router top-k, Sinkhorn 4x4, sampler scans) keep their grid.
struct GridReport {
    uint32_t widened = 0u;
    uint32_t widened_redundant_reduce = 0u;
    uint32_t kept_sequential = 0u;
    double   est_saved_us = 0.0;
};

inline double tpc_busy_model(const OpRecord& op, const CostModel& cm) {
    const double compute = ((op.compute_us > 0.0) ? op.compute_us : cm.tpc_compute_default_us) *
                           cm.tpc_compute_batch_scale;
    const double boxes = double(std::clamp<uint32_t>(op.tpc_boxes, 1u, hbmsched::kNumTpc));
    const double w_rate = std::min(cm.tpc_weight_gbps_24, cm.tpc_weight_gbps_box * boxes);
    const double a_rate = cm.tpc_act_gbps * std::max(0.25, boxes / double(hbmsched::kNumTpc));
    const double stream = double(op.weight_bytes) / (w_rate * 1e3) + double(op.act_bytes) / (a_rate * 1e3);
    return std::max(compute, stream);
}

inline ModelTrace size_tpc_grids(const ModelTrace& in, const CostModel& cm, GridReport* rep = nullptr,
                                 double min_gain_us = 0.05) {
    ModelTrace out = in;
    GridReport r{};
    for (auto& op : out.ops) {
        if (op.engine != Engine::kTpc || op.tpc_boxes >= hbmsched::kNumTpc) continue;
        const bool sequential = (op.parallel_units <= 1u) || op.role == OpRole::kRouter ||
                                op.role == OpRole::kSampler;
        uint32_t target = std::min(hbmsched::kNumTpc, std::max(op.tpc_boxes, op.parallel_units));
        bool redundant = false;
        if (!sequential && op.role == OpRole::kNorm && target < hbmsched::kNumTpc) {
            target = hbmsched::kNumTpc;
            redundant = true;
        }
        if (sequential || target <= op.tpc_boxes) { ++r.kept_sequential; continue; }
        const double before = tpc_busy_model(op, cm);
        OpRecord w = op;
        // Compute part scales with the parallel fraction; streaming part with the box count.
        const double c0 = (op.compute_us > 0.0) ? op.compute_us : cm.tpc_compute_default_us;
        const double pf = cm.tpc_parallel_fraction;
        w.compute_us = c0 * ((1.0 - pf) + pf * double(op.tpc_boxes) / double(target));
        w.tpc_boxes = target;
        const double after = tpc_busy_model(w, cm);
        if (before - after < min_gain_us) { ++r.kept_sequential; continue; }
        r.est_saved_us += before - after;
        op = w;
        ++r.widened;
        if (redundant) ++r.widened_redundant_reduce;
    }
    if (rep) *rep = r;
    return out;
}

// --------------------------------------------------------------------------
// Barrier pruning rule
// --------------------------------------------------------------------------
// TPC -> TPC on identical 24-TPC partitions where the consumer is elementwise (activation, quant,
// residual, rope, KV scatter) needs only local per-engine ordering (NOP EB=1), not a cross-engine
// MON_ARM + FENCE (kChainOpSameTpcPartition in hw_direct_scal.hpp).
struct BarrierReport {
    uint32_t downgraded = 0u;
};

inline ModelTrace prune_barriers(const ModelTrace& in, BarrierReport* rep = nullptr) {
    ModelTrace out = in;
    BarrierReport r{};
    for (size_t i = 1; i < out.ops.size(); ++i) {
        auto& b = out.ops[i];
        const auto& a = out.ops[i - 1];
        if (a.engine != Engine::kTpc || b.engine != Engine::kTpc || !b.barrier_before) continue;
        if (a.tpc_boxes != hbmsched::kNumTpc || b.tpc_boxes != hbmsched::kNumTpc) continue;
        const bool elementwise = b.role == OpRole::kActivation || b.role == OpRole::kQuantFp8 ||
                                 b.role == OpRole::kResidual || b.role == OpRole::kRope ||
                                 b.role == OpRole::kKvCache || b.role == OpRole::kDequant;
        if (!elementwise) continue;
        b.local_fence_only = true;
        ++r.downgraded;
    }
    if (rep) *rep = r;
    return out;
}

// --------------------------------------------------------------------------
// Dequant elimination rule (FP8 MME direct)
// --------------------------------------------------------------------------
// A TPC FP8->BF16 weight dequant feeding a BF16 MME is replaced by an FP8 MME reading the FP8
// bytes straight from HBM (c2 per_nblk128 offline repack carries the block scales).
struct DequantReport {
    uint32_t removed = 0u;
    uint32_t unmatched = 0u;       // Dequants kept: no consumer MME with the same weight_id in the layer
    uint64_t hbm_bytes_saved = 0u; // BF16 HBM round trip avoided (dense d_gate_up style)
};

// Matches a dequant to its MME strictly by `weight_id` (never by position); unknown IDs keep both.
inline ModelTrace eliminate_dequant(const ModelTrace& in, DequantReport* rep = nullptr) {
    DequantReport r{};
    std::vector<bool> drop(in.ops.size(), false);
    std::vector<OpRecord> ops = in.ops;
    for (size_t i = 0; i < ops.size(); ++i) {
        const auto& d = ops[i];
        if (d.engine != Engine::kTpc || d.role != OpRole::kDequant) continue;
        size_t hit = SIZE_MAX;
        if (d.weight_id != 0u) {
            for (size_t j = i + 1; j < ops.size() && ops[j].layer == d.layer; ++j) {
                if (ops[j].engine == Engine::kMme && ops[j].weight_id == d.weight_id) { hit = j; break; }
            }
        }
        if (hit == SIZE_MAX) { ++r.unmatched; continue; }
        OpRecord& m = ops[hit];
        m.weight_bytes = d.weight_bytes; // FP8 bytes straight from HBM
        m.sram_native = false;
        r.hbm_bytes_saved += d.write_bytes;
        drop[i] = true;
        ++r.removed;
    }
    ModelTrace out = in;
    out.ops.clear();
    for (size_t i = 0; i < ops.size(); ++i) {
        if (!drop[i]) out.ops.push_back(ops[i]);
    }
    if (rep) *rep = r;
    return out;
}

// --------------------------------------------------------------------------
// MoE engine selection rule
// --------------------------------------------------------------------------
// Routed-expert GEMMs run on TPC f8mac (short-burst ~850 GB/s cap) at production defaults. When
// the MME path (op9 waves) is predicted faster, including its extra gather/scale/scatter TPC ops,
// the rule swaps engines. The op9 path is Lane A territory (tools/banz_wave_mme_moe.hpp).
struct MoeEngineReport {
    uint32_t layers_switched = 0u;
    uint32_t layers_kept = 0u;
    double   est_saved_us = 0.0;
};

inline ModelTrace select_moe_engine(const ModelTrace& in, const CostModel& cm,
                                    MoeEngineReport* rep = nullptr, double mme_gbps = 0.0) {
    ModelTrace out = in;
    out.ops.clear();
    MoeEngineReport r{};
    const double rate = (mme_gbps > 0.0) ? mme_gbps : cm.op9_gbps;
    const double tpc_op_us = cm.tpc_dispatch_us + cm.barrier_us;
    size_t i = 0;
    while (i < in.ops.size()) {
        const auto& op = in.ops[i];
        if (op.engine == Engine::kTpc && op.role == OpRole::kMoeGemm && i + 1 < in.ops.size()) {
            // Collect the consecutive routed-expert TPC GEMMs (gu, dn) allowing sibling MMEs between.
            std::vector<size_t> moe, sib;
            size_t j = i;
            while (j < in.ops.size() && in.ops[j].layer == op.layer &&
                   ((in.ops[j].engine == Engine::kTpc && in.ops[j].role == OpRole::kMoeGemm) ||
                    (in.ops[j].engine == Engine::kMme && in.ops[j].sibling_of_prev))) {
                if (in.ops[j].engine == Engine::kTpc) moe.push_back(j); else sib.push_back(j);
                ++j;
            }
            double tpc_us = 0.0, bytes = 0.0;
            for (size_t k : moe) {
                tpc_us += tpc_busy_model(in.ops[k], cm) + tpc_op_us;
                bytes += double(in.ops[k].weight_bytes);
            }
            // op9 path: gather/pack + gu wave + scale/swiglu + dn wave + scale/scatter, plus the four
            // extra TPC<->MME handoffs it introduces.
            const double mme_us = 2.0 * cm.op9_fix_us + bytes / (rate * 1e3) + 3.0 * (tpc_op_us + 1.04) +
                                  2.0 * cm.barrier_us + 4.0 * cm.handoff_us;
            if (moe.size() >= 2u && mme_us < tpc_us) {
                r.est_saved_us += tpc_us - mme_us;
                ++r.layers_switched;
                const auto& gu = in.ops[moe[0]];
                const auto& dn = in.ops[moe[1]];
                OpRecord g{}; g.name = "banz_moe_dedup_pack_f8"; g.engine = Engine::kTpc;
                g.role = OpRole::kMoeGather; g.layer = op.layer; g.tpc_boxes = 24; g.parallel_units = 24;
                g.barrier_before = true;
                out.ops.push_back(g);
                for (size_t k : sib) out.ops.push_back(in.ops[k]);
                OpRecord w1{}; w1.name = "op9.gate_up"; w1.engine = Engine::kOp9; w1.role = OpRole::kMoeGemm;
                w1.layer = op.layer; w1.weight_bytes = gu.weight_bytes; w1.weight_static = false;
                w1.barrier_before = true;
                out.ops.push_back(w1);
                OpRecord s{}; s.name = "banz_moe_gu_scale_swiglu_f8"; s.engine = Engine::kTpc;
                s.role = OpRole::kActivation; s.layer = op.layer; s.tpc_boxes = 24; s.parallel_units = 24;
                s.fp8_out = true; s.barrier_before = true;
                out.ops.push_back(s);
                OpRecord w2 = w1; w2.name = "op9.down"; w2.weight_bytes = dn.weight_bytes;
                out.ops.push_back(w2);
                OpRecord c{}; c.name = "banz_moe_dn_scale_scatter"; c.engine = Engine::kTpc;
                c.role = OpRole::kMoeScatter; c.layer = op.layer; c.tpc_boxes = 24; c.parallel_units = 24;
                c.barrier_before = true;
                out.ops.push_back(c);
                i = j;
                continue;
            }
            ++r.layers_kept;
            for (size_t k = i; k < j; ++k) out.ops.push_back(in.ops[k]);
            i = j;
            continue;
        }
        out.ops.push_back(op);
        ++i;
    }
    if (rep) *rep = r;
    return out;
}

// In-chain all-reduce (Lane B, kSob RoCE): replaces host FastArShm + host submit per AR.
inline ModelTrace inchain_allreduce(const ModelTrace& in, double inchain_ar_us) {
    ModelTrace out = in;
    for (auto& op : out.ops) {
        if (op.engine == Engine::kAllReduce) op.compute_us = inchain_ar_us;
    }
    return out;
}

// --------------------------------------------------------------------------
// Horizontal MME fusion rule (T1-02 design, Lane A pchain adapter)
// --------------------------------------------------------------------------
// Consecutive sibling static MME ops that read the same activation (the group head plus its
// `sibling_of_prev` MMEs) become one MME op over concatenated N (or one BGEMM for per-head
// slices). Saves one MME fixed cost per merged op and, inside the PreparedChain, one descriptor.
struct HorizontalMmeReport {
    uint32_t groups = 0u;
    uint32_t ops_removed = 0u;
};

inline ModelTrace fuse_horizontal_mme(const ModelTrace& in, HorizontalMmeReport* rep = nullptr) {
    ModelTrace out = in;
    out.ops.clear();
    HorizontalMmeReport r{};
    size_t i = 0;
    while (i < in.ops.size()) {
        const auto& head = in.ops[i];
        if (head.engine != Engine::kMme || head.sram_native || !head.weight_static) {
            out.ops.push_back(head);
            ++i;
            continue;
        }
        OpRecord merged = head;
        size_t j = i + 1;
        while (j < in.ops.size() && in.ops[j].engine == Engine::kMme && in.ops[j].sibling_of_prev &&
               !in.ops[j].sram_native && in.ops[j].weight_static && in.ops[j].layer == head.layer) {
            merged.weight_bytes += in.ops[j].weight_bytes;
            merged.act_bytes += in.ops[j].act_bytes;
            merged.fused_from += in.ops[j].fused_from;
            ++j;
        }
        if (j > i + 1) {
            merged.name = head.name + "+hfused";
            ++r.groups;
            r.ops_removed += uint32_t(j - i - 1);
        }
        out.ops.push_back(merged);
        i = j;
    }
    if (rep) *rep = r;
    return out;
}

// --------------------------------------------------------------------------
// Batch MoE on the matrix units inside one chain: option model (first-class design item)
// --------------------------------------------------------------------------
// Per-layer routed-expert time for B tokens (T=1 each) under four options. Calibrated against
// Lane A Round 2 silicon (Qwen4 step ms, TPC path 22.8 / 38.7 at B=16 / 32; fw_v1.2b op9 path
// 32.3 / 46.6): with TPC f8mac at ~1,000 GB/s and dedup bytes at the measured 8-expert MME rate
// (1,329 GB/s), the op9 path fits a ~309 us per-layer fixed cost (EB drains + slot bookkeeping)
// plus ~0.031 us per slot, with slots = routes (T x top_k, no dedup: "T=32 gives 256 slots").
struct MoeBatchModel {
    double experts = 256.0;
    double top_k = 8.0;
    double expert_bytes = 3.0 * 1048576.0; // gate_up + down FP8 per expert (per rank)
    double layers = 40.0;
    // TPC f8mac (today): short-burst cap.
    double tpc_gbps = 1000.0;
    double tpc_repack_gbps = 1600.0;       // (c2) expert-major long-burst repack, unproven band
    // op9 today (fitted) and fixed.
    double op9_gbps = 1329.0;
    double op9_layer_fix_us = 309.0;
    double op9_slot_us = 0.031;
    double op9_fixed_layer_fix_us = 20.0;  // (a) RMW-boundary EB only, one drain per GEMM
    // (b) fixed-capacity padded schedule, prebuilt per-expert descriptors, ARC selects active.
    double grouped_gbps = 2273.0;          // static grouped-MME image best measured
    double padded_layer_fix_us = 10.0;
    double padded_expert_us = 0.30;        // ARC select + NULL_DESC skip per active expert
    double padded_cap_rows = 8.0;          // capacity rows per expert descriptor
};

struct MoeBatchOptions {
    double unique_experts = 0.0;
    double routes = 0.0;
    double p_overflow = 0.0;     // Probability some expert exceeds padded_cap_rows in a layer
    double tpc_ms = 0.0;         // today
    double op9_today_ms = 0.0;
    double op9_fixed_ms = 0.0;   // (a)
    double padded_ms = 0.0;      // (b)
    double tpc_wide_ms = 0.0;    // (c) widened grid only (already 24 boxes at B>=16 -> same cap)
    double tpc_repack_ms = 0.0;  // (c2) widened + long-burst repack
};

inline double binom_tail_ge(double n, double p, int k) {
    // P(X >= k) for X ~ Binomial(n, p), small k.
    double term = std::pow(1.0 - p, n), cdf = 0.0;
    for (int i = 0; i < k; ++i) {
        cdf += term;
        term *= (n - double(i)) / double(i + 1) * p / (1.0 - p);
    }
    return std::max(0.0, 1.0 - cdf);
}

inline MoeBatchOptions moe_batch_options(uint32_t B, const MoeBatchModel& m = MoeBatchModel{}) {
    MoeBatchOptions o{};
    const double Bd = double(B);
    o.unique_experts = m.experts * (1.0 - std::pow(1.0 - m.top_k / m.experts, Bd));
    o.routes = Bd * m.top_k;
    const double bytes = o.unique_experts * m.expert_bytes;
    const double per_layer_tpc = bytes / (m.tpc_gbps * 1e3);
    o.tpc_ms = m.layers * per_layer_tpc / 1e3;
    o.tpc_wide_ms = o.tpc_ms;
    o.tpc_repack_ms = m.layers * bytes / (m.tpc_repack_gbps * 1e3) / 1e3;
    o.op9_today_ms = m.layers * (m.op9_layer_fix_us + 2.0 * o.routes * m.op9_slot_us +
                                 bytes / (m.op9_gbps * 1e3)) / 1e3;
    o.op9_fixed_ms = m.layers * (m.op9_fixed_layer_fix_us + 2.0 * o.unique_experts * m.op9_slot_us +
                                 bytes / (m.op9_gbps * 1e3)) / 1e3;
    // Overflow: a token count above capacity needs a second padded pass for that expert.
    const double p_tok = m.top_k / m.experts;
    const double p_one = binom_tail_ge(Bd, p_tok, int(m.padded_cap_rows) + 1);
    o.p_overflow = 1.0 - std::pow(1.0 - p_one, m.experts);
    const double extra = o.p_overflow * (m.expert_bytes / (m.grouped_gbps * 1e3) + m.padded_expert_us);
    o.padded_ms = m.layers * (m.padded_layer_fix_us + 2.0 * o.unique_experts * m.padded_expert_us +
                              bytes / (m.grouped_gbps * 1e3) + extra) / 1e3;
    return o;
}

} // namespace banz::fusion
