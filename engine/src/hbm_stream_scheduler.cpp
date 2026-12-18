// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: chain census, calibrated simulator, HBM-never-idle prefetch planner.
// See engine/include/banz/hbm_stream_scheduler.hpp and docs/E2E_80PCT_COMPILER_DESIGN.md.
#include "banz/hbm_stream_scheduler.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <set>

namespace banz::hbmsched {



const char* role_name(OpRole r) noexcept {
    switch (r) {
        case OpRole::kOther:      return "other";
        case OpRole::kNorm:       return "norm";
        case OpRole::kResidual:   return "residual";
        case OpRole::kQuantFp8:   return "fp8_quant";
        case OpRole::kDequant:    return "dequant";
        case OpRole::kActivation: return "activation";
        case OpRole::kRope:       return "rope";
        case OpRole::kAttention:  return "attention";
        case OpRole::kRecurrent:  return "recurrent";
        case OpRole::kRouter:     return "router";
        case OpRole::kMoeGather:  return "moe_gather";
        case OpRole::kMoeScatter: return "moe_scatter";
        case OpRole::kHyperConn:  return "hyper_conn";
        case OpRole::kKvCache:    return "kv_cache";
        case OpRole::kSampler:    return "sampler";
        case OpRole::kEmbed:      return "embed";
        case OpRole::kGemm:       return "gemm";
        case OpRole::kMoeGemm:    return "moe_gemm";
        case OpRole::kCollective: return "collective";
    }
    return "?";
}

namespace {

enum class EngClass : uint8_t { kTpc, kMme, kAr, kHost, kEdma };

EngClass eng_class(Engine e) noexcept {
    switch (e) {
        case Engine::kTpc:       return EngClass::kTpc;
        case Engine::kMme:
        case Engine::kOp9:       return EngClass::kMme;
        case Engine::kAllReduce: return EngClass::kAr;
        case Engine::kHost:      return EngClass::kHost;
        case Engine::kEdma:      return EngClass::kEdma;
    }
    return EngClass::kHost;
}

inline double us_for_bytes(double bytes, double gbps) noexcept {
    // 1 GB/s == 1e3 bytes/us
    return (gbps > 0.0) ? bytes / (gbps * 1e3) : 0.0;
}

// Fraction of HBM peak usable by all engines together.
constexpr double kHbmUsableFrac = 0.93;

struct Interval {
    double s = 0.0;
    double e = 0.0;
    double edma_rate_gbps = 0.0; // EDMA rate available during this interval
    bool   mme_hbm = false;      // MME streaming from HBM (EDMA spill costs the MME)
};

} // namespace

// --------------------------------------------------------------------------
// Census
// --------------------------------------------------------------------------

ChainCensus analyze_chain(const ModelTrace& trace, uint32_t ideal_ops_per_layer) {
    ChainCensus out{};
    out.model  = trace.model;
    out.config = trace.config;
    std::map<uint32_t, LayerCensus> by_layer;
    std::set<std::string> kernels;
    std::map<uint32_t, uint64_t> box_sum;
    EngClass head_cls = EngClass::kHost; // class of the last non-sibling op (dependency source)
    bool have_prev = false;
    uint32_t prev_layer = kNoLayer;

    auto accumulate = [&](LayerCensus& c, const OpRecord& op, bool switched) {
        if (op.engine == Engine::kEdma) return;
        ++c.ops;
        const EngClass cls = eng_class(op.engine);
        if (cls == EngClass::kTpc) {
            ++c.tpc_ops;
            if (op.tpc_boxes < kNumTpc) ++c.tpc_under_24;
        } else if (cls == EngClass::kMme) {
            ++c.mme_ops;
        } else {
            ++c.other_ops;
        }
        if (op.barrier_before) ++c.barriers;
        if (switched) ++c.engine_switches;
        if (op.role == OpRole::kQuantFp8) ++c.standalone_fp8;
        c.weight_bytes += op.weight_bytes;
        c.act_bytes    += op.act_bytes;
    };

    for (const auto& op : trace.ops) {
        if (op.engine == Engine::kEdma) continue;
        const EngClass cls = eng_class(op.engine);
        const bool switched = have_prev && !op.sibling_of_prev &&
                              ((cls == EngClass::kTpc && head_cls == EngClass::kMme) ||
                               (cls == EngClass::kMme && head_cls == EngClass::kTpc));
        auto& lc = by_layer[op.layer];
        lc.layer = op.layer;
        accumulate(lc, op, switched && prev_layer == op.layer);
        accumulate(out.total, op, switched);
        if (switched) ++out.tpc_mme_transitions;
        if (cls == EngClass::kTpc) {
            kernels.insert(op.name);
            box_sum[op.layer] += std::min(op.tpc_boxes, kNumTpc);
            box_sum[kNoLayer - 1u] += std::min(op.tpc_boxes, kNumTpc);
        }
        if (!op.sibling_of_prev) head_cls = cls;
        have_prev = true;
        prev_layer = op.layer;
    }

    auto finish = [&](LayerCensus& c, uint64_t boxes, bool is_total) {
        c.avg_tpc_boxes = c.tpc_ops ? double(boxes) / double(c.tpc_ops) : 0.0;
        c.bytes_per_op  = c.ops ? double(c.weight_bytes + c.act_bytes) / double(c.ops) : 0.0;
        const uint32_t layers = is_total ? std::max<uint32_t>(1u, trace.num_layers) : 1u;
        c.ideal_ops  = ideal_ops_per_layer * layers;
        c.excess_ops = int32_t(c.ops) - int32_t(c.ideal_ops);
    };

    for (auto& kv : by_layer) {
        if (kv.first == kNoLayer) continue;
        finish(kv.second, box_sum[kv.first], false);
        out.layers.push_back(kv.second);
    }
    if (auto it = by_layer.find(kNoLayer); it != by_layer.end()) {
        finish(it->second, box_sum[kNoLayer], false);
        it->second.ideal_ops = 2u; // final norm/lm_head + sampler
        it->second.excess_ops = int32_t(it->second.ops) - 2;
        out.layers.push_back(it->second);
    }
    out.total.layer = kNoLayer;
    finish(out.total, box_sum[kNoLayer - 1u], true);
    out.total.ideal_ops += 2u;
    out.total.excess_ops = int32_t(out.total.ops) - int32_t(out.total.ideal_ops);
    out.distinct_kernels = uint32_t(kernels.size());
    return out;
}

// --------------------------------------------------------------------------
// Simulator
// --------------------------------------------------------------------------

uint64_t ring_capacity(const SramBudget& b) noexcept {
    const uint64_t used = b.base_pin_bytes + b.op9_scratch_bytes + b.auto_sram_act_bytes;
    const uint64_t free_bytes = (b.sram_usable_bytes > used) ? (b.sram_usable_bytes - used) : 0ULL;
    const uint64_t cap = (b.ring_cap_bytes != 0ULL) ? std::min(b.ring_cap_bytes, free_bytes) : free_bytes;
    return cap & ~uint64_t(127u); // 128 B SRAM slice alignment
}

double prefetch_saving_us(const CostModel& cm, uint64_t bytes) noexcept {
    const double b = double(bytes);
    return (cm.mme_fix_hbm_us - cm.mme_fix_sram_us) +
           us_for_bytes(b, cm.mme_hbm_gbps) - us_for_bytes(b, cm.mme_sram_gbps) -
           cm.edma_wait_barrier_us;
}

namespace {

double tpc_busy_us(const OpRecord& op, const CostModel& cm) {
    const double compute = ((op.compute_us > 0.0) ? op.compute_us : cm.tpc_compute_default_us) *
                           cm.tpc_compute_batch_scale;
    const double boxes = double(std::clamp<uint32_t>(op.tpc_boxes, 1u, kNumTpc));
    // TPC weight streaming is short-burst bound (~850 GB/s at 24 TPCs, SILICON_EXOTIC_HUNT 4.2).
    const double w_rate = std::min(cm.tpc_weight_gbps_24, cm.tpc_weight_gbps_box * boxes);
    const double a_rate = cm.tpc_act_gbps * std::max(0.25, boxes / double(kNumTpc));
    const double stream = us_for_bytes(double(op.weight_bytes), w_rate) +
                          us_for_bytes(double(op.act_bytes), a_rate);
    return std::max(compute, stream);
}

// EDMA background engine state for one simulation.
struct EdmaSim {
    struct Chunk {
        uint32_t gate = kStepStart;
        double   bytes_left = 0.0;
        uint32_t item = 0u;
        bool     first_of_item = false;
    };
    std::vector<Chunk>  q;
    size_t              head = 0u;
    double              t = 0.0;           // EDMA engine time cursor
    bool                issued = false;    // Current chunk's issue latency paid
    std::vector<double> item_done;
    std::vector<size_t> item_last_chunk;

    // Advances the queue through known intervals up to `limit_t`, stopping at the first chunk whose
    // gate op has not completed yet (gate_end < 0) or after finishing chunk `stop_after_chunk`.
    // Returns HBM-MME-contended bytes moved inside the interval with index `track_iv` (if any).
    double advance(const std::vector<Interval>& ivs, const std::vector<double>& op_end,
                   double limit_t, const CostModel& cm, size_t stop_after_chunk,
                   size_t track_iv) {
        double tracked = 0.0;
        while (head < q.size()) {
            Chunk& c = q[head];
            double gate_t = 0.0;
            if (c.gate != kStepStart) {
                if (c.gate >= op_end.size() || op_end[c.gate] < 0.0) break; // gate not yet simulated
                gate_t = op_end[c.gate];
            }
            if (t < gate_t) { t = gate_t; issued = false; }
            if (!issued) { t += cm.edma_issue_us; issued = true; }
            // Integrate across intervals from t.
            while (c.bytes_left > 0.0 && t < limit_t) {
                // Find interval containing t (intervals are sorted, contiguous-ish).
                double rate = cm.edma_gbps;
                double seg_end = limit_t;
                size_t iv_idx = SIZE_MAX;
                for (size_t k = 0; k < ivs.size(); ++k) {
                    if (t >= ivs[k].s && t < ivs[k].e) {
                        rate = ivs[k].edma_rate_gbps;
                        seg_end = std::min(limit_t, ivs[k].e);
                        iv_idx = k;
                        break;
                    }
                    if (ivs[k].s > t) { seg_end = std::min(limit_t, ivs[k].s); break; }
                }
                if (rate <= 0.0) { t = seg_end; continue; }
                const double cap = (seg_end - t) * rate * 1e3;
                const double moved = std::min(cap, c.bytes_left);
                c.bytes_left -= moved;
                if (moved >= cap) t = seg_end; else t += moved / (rate * 1e3);
                if (iv_idx != SIZE_MAX && iv_idx == track_iv) tracked += moved;
                if (c.bytes_left <= 0.0) break;
            }
            if (c.bytes_left > 0.0) break; // hit limit
            item_done[c.item] = std::max(item_done[c.item], t);
            const size_t finished = head;
            ++head;
            issued = false;
            if (finished == stop_after_chunk) break;
        }
        return tracked;
    }
};

} // namespace

SimBreakdown simulate(const ModelTrace& trace, const CostModel& cm, const PrefetchPlan* plan,
                      std::vector<OpTiming>* timeline) {
    SimBreakdown br{};
    const size_t n = trace.ops.size();
    std::vector<double> op_end(n, -1.0);
    std::vector<OpTiming> tl(n);
    std::vector<Interval> ivs;
    ivs.reserve(n);

    // EDMA queue from the plan.
    EdmaSim edma{};
    std::vector<int32_t> consumer_item(n, -1);
    if (plan) {
        edma.item_done.assign(plan->items.size(), 0.0);
        edma.item_last_chunk.assign(plan->items.size(), 0u);
        for (size_t it = 0; it < plan->items.size(); ++it) {
            const auto& item = plan->items[it];
            if (item.mme_op_index < n) consumer_item[item.mme_op_index] = int32_t(it);
            for (size_t c = 0; c < item.chunks.size(); ++c) {
                EdmaSim::Chunk ch{};
                ch.gate = item.chunks[c].issue_after_op;
                ch.bytes_left = double(item.chunks[c].bytes);
                ch.item = uint32_t(it);
                ch.first_of_item = (c == 0);
                edma.q.push_back(ch);
            }
            edma.item_last_chunk[it] = edma.q.size() - 1u;
            br.prefetched_bytes += double(item.bytes);
        }
    }

    double frontier = 0.0;   // Max end time so far (dependency frontier)
    double prev_start = 0.0;
    EngClass prev_cls = EngClass::kHost;
    EngClass head_cls = EngClass::kHost; // class of the last non-sibling op (dependency source)
    bool have_prev = false;
    uint32_t group_tpc_boxes = 0u; // TPC boxes in flight in the current sibling group
    double active = 0.0;   // reads R
    double written = 0.0;  // writes W
    uint32_t counted_ops = 0u;

    for (size_t i = 0; i < n; ++i) {
        const OpRecord& op = trace.ops[i];
        if (op.engine == Engine::kEdma) { op_end[i] = frontier; continue; }
        ++counted_ops;
        {
            const uint64_t w = std::min(op.write_bytes, op.act_bytes);
            active += double((op.sram_native ? 0u : op.weight_bytes) + (op.act_bytes - w));
            written += double(w);
        }
        const EngClass cls = eng_class(op.engine);
        const uint32_t my_boxes = (cls == EngClass::kTpc) ? std::min(op.tpc_boxes, kNumTpc) : 0u;
        const bool tpc_pack = (cls == EngClass::kTpc && prev_cls == EngClass::kTpc &&
                               group_tpc_boxes + my_boxes <= kNumTpc);
        const bool overlap = have_prev && op.sibling_of_prev && (cls != prev_cls || tpc_pack);
        double ready = overlap ? prev_start : frontier;
        group_tpc_boxes = overlap ? group_tpc_boxes + my_boxes : my_boxes;

        double over = 0.0;
        const double bar_cost = op.local_fence_only ? cm.local_fence_us : cm.barrier_us;
        if (op.barrier_before && !overlap) { over += bar_cost; br.barrier_us += bar_cost; ++br.barriers; }
        else if (op.barrier_before) { ++br.barriers; } // overlapped wait: hidden behind the sibling
        if (have_prev && !overlap && !op.sibling_of_prev &&
            ((cls == EngClass::kTpc && head_cls == EngClass::kMme) ||
             (cls == EngClass::kMme && head_cls == EngClass::kTpc))) {
            over += cm.handoff_us; br.handoff_us += cm.handoff_us;
        }

        double busy = 0.0;
        bool mme_hbm = false;
        double edma_rate = cm.edma_gbps;
        double stall = 0.0;
        switch (op.engine) {
            case Engine::kTpc: {
                over += cm.tpc_dispatch_us; br.tpc_dispatch_us += cm.tpc_dispatch_us;
                busy = tpc_busy_us(op, cm);
                const double rate_used = (busy > 0.0) ? double(op.weight_bytes + op.act_bytes) / (busy * 1e3) : 0.0;
                edma_rate = std::min(cm.edma_gbps, std::max(0.0, kHbmUsableFrac * cm.hbm_peak_gbps - rate_used));
                br.tpc_compute_us += busy;
                break;
            }
            case Engine::kMme: {
                const int32_t item = consumer_item[i];
                const bool sram = op.weight_in_sram && item >= 0 && plan;
                if (op.sram_native) {
                    busy = cm.mme_fix_sram_us + us_for_bytes(double(op.weight_bytes), cm.mme_sram_gbps);
                    br.mme_fix_us += cm.mme_fix_sram_us;
                    br.mme_stream_us += busy - cm.mme_fix_sram_us;
                    edma_rate = cm.edma_gbps;
                } else if (sram) {
                    over += cm.edma_wait_barrier_us; br.barrier_us += cm.edma_wait_barrier_us;
                    busy = cm.mme_fix_sram_us + us_for_bytes(double(op.weight_bytes), cm.mme_sram_gbps);
                    br.mme_fix_us += cm.mme_fix_sram_us;
                    br.mme_stream_us += busy - cm.mme_fix_sram_us;
                    edma_rate = cm.edma_gbps; // HBM free while MME reads SRAM
                } else {
                    busy = cm.mme_fix_hbm_us + us_for_bytes(double(op.weight_bytes), cm.mme_hbm_gbps);
                    br.mme_fix_us += cm.mme_fix_hbm_us;
                    br.mme_stream_us += busy - cm.mme_fix_hbm_us;
                    mme_hbm = true;
                    edma_rate = cm.edma_contended_gbps;
                }
                busy += us_for_bytes(double(op.act_bytes), cm.tpc_act_gbps);
                break;
            }
            case Engine::kOp9:
                busy = cm.op9_fix_us + us_for_bytes(double(op.weight_bytes), cm.op9_gbps);
                br.op9_us += busy;
                mme_hbm = true;
                edma_rate = cm.edma_contended_gbps;
                break;
            case Engine::kAllReduce:
                busy = (op.compute_us > 0.0) ? op.compute_us : cm.allreduce_us;
                br.allreduce_us += busy;
                edma_rate = cm.edma_gbps;
                break;
            case Engine::kHost:
                busy = op.compute_us;
                br.host_us += busy;
                edma_rate = cm.edma_gbps;
                break;
            case Engine::kEdma:
                break;
        }

        double start = ready;
        // Advance EDMA up to this op's start (known intervals only).
        if (plan) edma.advance(ivs, op_end, start, cm, SIZE_MAX, SIZE_MAX);

        double body_start = start + over;
        if (op.engine == Engine::kMme && op.weight_in_sram && plan && consumer_item[i] >= 0) {
            const size_t item = size_t(consumer_item[i]);
            // Let the EDMA finish this item (runs at full rate: nothing else streams HBM meanwhile).
            Interval wait_iv{start, std::numeric_limits<double>::infinity(), cm.edma_gbps, false};
            std::vector<Interval> ext = ivs;
            ext.push_back(wait_iv);
            edma.advance(ext, op_end, std::numeric_limits<double>::infinity(), cm,
                         edma.item_last_chunk[item], SIZE_MAX);
            const double done = edma.item_done[item];
            if (done > body_start) { stall = done - body_start; body_start = done; }
            br.edma_stall_us += stall;
        }
        double end = body_start + busy;

        Interval iv{start, end, edma_rate, mme_hbm};
        ivs.push_back(iv);
        if (plan && mme_hbm) {
            // EDMA chunks spilling into an HBM MME stream share the crossbar: MME pays for them.
            const double moved = edma.advance(ivs, op_end, end, cm, SIZE_MAX, ivs.size() - 1u);
            const double penalty = us_for_bytes(moved, cm.hbm_peak_gbps * kHbmUsableFrac);
            end += penalty;
            ivs.back().e = end;
            br.edma_contention_us += penalty;
        }

        tl[i].start_us = start;
        tl[i].end_us   = end;
        tl[i].busy_us  = busy;
        tl[i].over_us  = over;
        tl[i].hbm_mme  = mme_hbm;
        op_end[i] = end;
        frontier = std::max(frontier, end);
        if (!overlap) prev_start = start;
        prev_cls = cls;
        if (!op.sibling_of_prev) head_cls = cls;
        have_prev = true;
    }

    br.ops = counted_ops;
    br.host_us += cm.host_us;
    double residual = cm.residual_us;
    if (cm.residual_per_op_frac > 0.0 && cm.residual_ref_ops > 0u) {
        residual *= (1.0 - cm.residual_per_op_frac) +
                    cm.residual_per_op_frac * double(counted_ops) / double(cm.residual_ref_ops);
    }
    br.residual_us = residual;
    br.step_us = frontier + cm.host_us + residual;
    br.active_bytes = (trace.e2e_active_bytes > 0.0) ? trace.e2e_active_bytes : active;
    br.write_bytes = written;
    br.bus_pct = (br.step_us > 0.0)
                     ? 100.0 * (br.active_bytes + written) / (br.step_us * cm.hbm_peak_gbps * 1e3)
                     : 0.0;
    br.e2e_pct = (br.step_us > 0.0)
                     ? 100.0 * br.active_bytes / (br.step_us * cm.hbm_peak_gbps * 1e3)
                     : 0.0;
    // act_us is informational: activation/state streaming share of TPC busy time.
    for (const auto& op : trace.ops) {
        if (op.engine == Engine::kTpc) br.act_us += us_for_bytes(double(op.act_bytes), cm.tpc_act_gbps);
    }
    if (timeline) *timeline = std::move(tl);
    return br;
}

double calibrate_residual(const ModelTrace& trace, CostModel& cm, double measured_step_us,
                          double residual_per_op_frac) {
    cm.residual_us = 0.0;
    cm.residual_per_op_frac = 0.0;
    cm.residual_ref_ops = 0u;
    const SimBreakdown base = simulate(trace, cm);
    cm.residual_us = measured_step_us - base.step_us;
    cm.residual_ref_ops = base.ops;
    cm.residual_per_op_frac = std::clamp(residual_per_op_frac, 0.0, 1.0);
    return cm.residual_us;
}

// --------------------------------------------------------------------------
// Prefetch planner
// --------------------------------------------------------------------------

PrefetchPlan plan_prefetch(const ModelTrace& in, const CostModel& cm, const PrefetchConfig& cfg,
                           ModelTrace& out_trace) {
    PrefetchPlan plan{};
    out_trace = in;
    for (auto& op : out_trace.ops) op.weight_in_sram = false;
    plan.ring_bytes = ring_capacity(cfg.budget);

    std::vector<OpTiming> tl;
    (void)simulate(out_trace, cm, nullptr, &tl);
    const size_t n = out_trace.ops.size();

    // Windows: maximal runs of ops that do not stream MME weights from HBM.
    struct Window {
        uint32_t first = 0u, last = 0u;
        uint32_t opener = kStepStart;
        double   cap_bytes = 0.0;
    };
    std::vector<Window> wins;
    {
        size_t i = 0;
        while (i < n) {
            const auto& op = out_trace.ops[i];
            const bool hbm = (op.engine == Engine::kMme && !op.sram_native) || op.engine == Engine::kOp9;
            if (hbm || op.engine == Engine::kEdma) { ++i; continue; }
            Window w{};
            w.first = uint32_t(i);
            w.opener = (i == 0) ? kStepStart : uint32_t(i - 1u);
            double cap = 0.0;
            bool issue_paid = false;
            while (i < n) {
                const auto& o = out_trace.ops[i];
                if ((o.engine == Engine::kMme && !o.sram_native) || o.engine == Engine::kOp9) break;
                const double dur = tl[i].end_us - tl[i].start_us;
                double rate = cm.edma_gbps;
                if (o.engine == Engine::kTpc && tl[i].busy_us > 0.0) {
                    const double used = double(o.weight_bytes + o.act_bytes) / (tl[i].busy_us * 1e3);
                    rate = std::min(cm.edma_gbps, std::max(0.0, kHbmUsableFrac * cm.hbm_peak_gbps - used));
                }
                double usable = dur * cm.edma_window_safety;
                if (!issue_paid) { usable -= cm.edma_issue_us; issue_paid = true; }
                cap += std::max(0.0, usable) * rate * 1e3;
                w.last = uint32_t(i);
                ++i;
            }
            w.cap_bytes = cap;
            wins.push_back(w);
        }
    }

    struct Live { uint64_t off = 0u, bytes = 0u; uint32_t release = 0u; };
    std::vector<Live> live;
    uint64_t ring_head = 0u;
    size_t win_cursor = 0u;

    for (size_t j = 0; j < n; ++j) {
        auto& op = out_trace.ops[j];
        if (op.engine != Engine::kMme || !op.weight_static || op.sram_native) continue;
        plan.prefetchable_bytes += op.weight_bytes;
        if (op.weight_bytes < cfg.min_op_bytes) continue;
        ++plan.candidate_ops;
        if (plan.ring_bytes == 0u || op.weight_bytes > plan.ring_bytes) { ++plan.rejected_ring_full; continue; }
        const double saving = prefetch_saving_us(cm, op.weight_bytes);
        if (saving <= 0.0) { ++plan.rejected_net_negative; continue; }

        // FIFO ring allocation with wrap.
        const uint64_t bytes = (op.weight_bytes + 127u) & ~uint64_t(127u);
        uint64_t off = ring_head;
        if (off + bytes > plan.ring_bytes) off = 0u;
        // Earliest gate: every overlapped live item must be released first.
        uint32_t min_gate = 0u;
        bool any_gate = false;
        for (const auto& l : live) {
            const bool overlap_addr = !(off + bytes <= l.off || l.off + l.bytes <= off);
            if (overlap_addr) { min_gate = std::max(min_gate, l.release); any_gate = true; }
        }
        if (any_gate && min_gate >= j) { ++plan.rejected_ring_full; continue; }

        // Collect window capacity strictly before j, from the cursor, honoring the gate.
        std::vector<PrefetchChunk> chunks;
        double need = double(op.weight_bytes);
        std::vector<std::pair<size_t, double>> take;
        for (size_t w = win_cursor; w < wins.size() && need > 0.0; ++w) {
            if (wins[w].last >= j) break;
            const bool gate_ok = !any_gate ||
                                 (wins[w].opener != kStepStart && wins[w].opener >= min_gate);
            if (!gate_ok || wins[w].cap_bytes <= 0.0) continue;
            const double t = std::min(need, wins[w].cap_bytes);
            take.emplace_back(w, t);
            need -= t;
        }
        if (need > 0.5) { ++plan.rejected_no_window; continue; }

        PrefetchItem item{};
        item.mme_op_index = uint32_t(j);
        item.release_after_op = uint32_t(j);
        item.bytes = op.weight_bytes;
        item.ring_offset = off;
        item.pred_saving_us = saving;
        uint64_t assigned = 0u;
        for (size_t k = 0; k < take.size(); ++k) {
            auto& w = wins[take[k].first];
            w.cap_bytes -= take[k].second;
            PrefetchChunk ch{};
            ch.issue_after_op = w.opener;
            ch.bytes = (k + 1u == take.size()) ? (op.weight_bytes - assigned)
                                               : uint64_t(std::floor(take[k].second));
            assigned += ch.bytes;
            item.chunks.push_back(ch);
            win_cursor = take[k].first;
        }
        op.weight_in_sram = true;
        plan.prefetched_bytes += item.bytes;
        plan.items.push_back(std::move(item));
        live.push_back({off, bytes, uint32_t(j)});
        ring_head = off + bytes;

        // Peak ring use: bytes of items whose live range covers op j.
        uint64_t use = 0u;
        for (const auto& it : plan.items) {
            const uint32_t first_gate = it.chunks.front().issue_after_op;
            const bool started = (first_gate == kStepStart) || first_gate <= j;
            if (started && it.release_after_op >= j) use += it.bytes;
        }
        plan.peak_ring_use = std::max(plan.peak_ring_use, use);
    }

    const SimBreakdown base = simulate(in, cm);
    const SimBreakdown with = simulate(out_trace, cm, &plan);
    plan.predicted_saving_us = base.step_us - with.step_us;
    return plan;
}

std::string verify_prefetch_plan(const PrefetchPlan& plan, const ModelTrace& out_trace) {
    const size_t n = out_trace.ops.size();
    int64_t last_gate = -1;
    for (size_t it = 0; it < plan.items.size(); ++it) {
        const auto& item = plan.items[it];
        if (item.mme_op_index >= n) return "item " + std::to_string(it) + ": consumer out of range";
        const auto& op = out_trace.ops[item.mme_op_index];
        if (op.engine != Engine::kMme || !op.weight_static)
            return "item " + std::to_string(it) + ": consumer is not a static MME op";
        if (!op.weight_in_sram) return "item " + std::to_string(it) + ": consumer not rewritten to SRAM";
        if (item.release_after_op < item.mme_op_index)
            return "item " + std::to_string(it) + ": released before its consumer";
        if (item.chunks.empty()) return "item " + std::to_string(it) + ": no chunks";
        uint64_t sum = 0u;
        for (const auto& ch : item.chunks) {
            const int64_t g = (ch.issue_after_op == kStepStart) ? -1 : int64_t(ch.issue_after_op);
            if (g >= int64_t(item.mme_op_index))
                return "item " + std::to_string(it) + ": chunk gated at/after consumer";
            if (g < last_gate) return "item " + std::to_string(it) + ": EDMA FIFO order violated";
            last_gate = g;
            sum += ch.bytes;
        }
        if (sum != item.bytes) return "item " + std::to_string(it) + ": chunk bytes != item bytes";
        if (item.ring_offset + item.bytes > plan.ring_bytes)
            return "item " + std::to_string(it) + ": exceeds ring";
        // Address reuse safety: any earlier item sharing addresses must be released before our first gate.
        const int64_t first_gate = (item.chunks.front().issue_after_op == kStepStart)
                                       ? -1 : int64_t(item.chunks.front().issue_after_op);
        for (size_t p = 0; p < it; ++p) {
            const auto& prev = plan.items[p];
            const uint64_t pb = (prev.bytes + 127u) & ~uint64_t(127u);
            const uint64_t cb = (item.bytes + 127u) & ~uint64_t(127u);
            const bool overlap_addr = !(item.ring_offset + cb <= prev.ring_offset ||
                                        prev.ring_offset + pb <= item.ring_offset);
            if (overlap_addr && first_gate < int64_t(prev.release_after_op))
                return "item " + std::to_string(it) + ": overwrites ring bytes of item " +
                       std::to_string(p) + " before release";
        }
    }
    return std::string();
}

} // namespace banz::hbmsched
