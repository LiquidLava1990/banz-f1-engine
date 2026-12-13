// SPDX-License-Identifier: Apache-2.0
// CPU tests: chain census, calibrated simulator, HBM-never-idle prefetch planner + verifier.
#include "banz/hbm_stream_scheduler.hpp"
#include "banz_model_op_templates.hpp"

#include <cmath>
#include <cstdio>
#include <string>

using namespace banz;
using hbmsched::Engine;
using hbmsched::ModelTrace;
using hbmsched::OpRecord;
using hbmsched::OpRole;

static int g_fail = 0;
static int g_pass = 0;
#define CHECK(cond)                                                                   \
    do {                                                                              \
        if (cond) { ++g_pass; }                                                       \
        else { ++g_fail; std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); } \
    } while (0)

static OpRecord tpc(uint32_t boxes, double compute_us, bool sibling = false) {
    OpRecord o{};
    o.name = "t";
    o.engine = Engine::kTpc;
    o.role = OpRole::kNorm;
    o.layer = 0;
    o.tpc_boxes = boxes;
    o.parallel_units = 24;
    o.compute_us = compute_us;
    o.sibling_of_prev = sibling;
    o.barrier_before = !sibling;
    return o;
}

static OpRecord mme(double bytes) {
    OpRecord o{};
    o.name = "m";
    o.engine = Engine::kMme;
    o.role = OpRole::kGemm;
    o.layer = 0;
    o.weight_bytes = uint64_t(bytes);
    o.weight_static = true;
    return o;
}

static void test_qwen4_census() {
    const ModelTrace t = optemplates::qwen4_decode_trace(1u);
    const auto cc = hbmsched::analyze_chain(t);
    CHECK(cc.total.mme_ops == 495u);           // matches silicon receipts (495 MME)
    CHECK(cc.total.tpc_ops == 564u);           // 563 + device sampler
    CHECK(cc.total.ops == 1059u);
    CHECK(cc.layers.size() == 41u);            // 40 layers + pre/post bucket
    // Layer 2 (GDN, l>=2): 12 TPC + 12 MME
    CHECK(cc.layers[2].tpc_ops == 12u && cc.layers[2].mme_ops == 12u);
    // Layer 3 (QSA): 19 TPC + 13 MME
    CHECK(cc.layers[3].tpc_ops == 19u && cc.layers[3].mme_ops == 13u);
    CHECK(cc.total.ideal_ops == 4u * 40u + 2u);
    CHECK(cc.total.excess_ops == int32_t(1059 - 162));
    // Active bytes ~5.1 GB weights + ~0.13 GB state.
    const double gb = double(cc.total.weight_bytes + cc.total.act_bytes) / 1e9;
    CHECK(gb > 4.9 && gb < 5.5);
    CHECK(cc.total.standalone_fp8 == 41u);
}

static void test_glm_census() {
    const ModelTrace t = optemplates::glm53_tp4_decode_trace(1u);
    const auto cc = hbmsched::analyze_chain(t);
    uint32_t ars = 0;
    for (const auto& op : t.ops) ars += (op.engine == Engine::kAllReduce) ? 1u : 0u;
    CHECK(ars == 90u);
    CHECK(cc.layers.size() == 46u);
    CHECK(cc.total.mme_ops > 500u);
    const double gb = double(cc.total.weight_bytes + cc.total.act_bytes) / 1e9;
    CHECK(gb > 3.0 && gb < 9.0);
}

static void test_calibration_reproduces_measured() {
    const ModelTrace t = optemplates::qwen4_decode_trace(1u);
    hbmsched::CostModel cm{};
    const double r = hbmsched::calibrate_residual(t, cm, 8030.0, 0.0);
    const auto s = hbmsched::simulate(t, cm);
    CHECK(std::fabs(s.step_us - 8030.0) < 1e-6);
    CHECK(std::isfinite(r));
    hbmsched::CostModel cm2{};
    hbmsched::calibrate_residual(t, cm2, 8030.0, 1.0);
    CHECK(std::fabs(hbmsched::simulate(t, cm2).step_us - 8030.0) < 1e-6);
    // Fewer ops with per-op residual -> residual shrinks proportionally.
    ModelTrace half = t;
    half.ops.resize(t.ops.size() / 2u);
    CHECK(std::fabs(hbmsched::simulate(half, cm2).residual_us) < std::fabs(cm2.residual_us));
}

static void test_tpc_sibling_packing() {
    hbmsched::CostModel cm{};
    cm.host_us = 0.0;
    ModelTrace a{}; a.ops = {tpc(8, 10.0), tpc(8, 10.0, true)};
    ModelTrace b{}; b.ops = {tpc(16, 10.0), tpc(16, 10.0, true)};
    const double ta = hbmsched::simulate(a, cm).step_us;
    const double tb = hbmsched::simulate(b, cm).step_us;
    CHECK(ta < tb); // 8+8 boxes run concurrently; 16+16 serialize
}

static ModelTrace window_trace(double tpc_us, double mme_bytes) {
    ModelTrace t{};
    t.ops.push_back(mme(0.5e6));        // opener (below min_op_bytes: never a candidate)
    t.ops.push_back(tpc(24, tpc_us));   // TPC-only window
    t.ops.push_back(mme(mme_bytes));    // consumer
    return t;
}

static void test_prefetch_basic() {
    hbmsched::CostModel cm{};
    hbmsched::PrefetchConfig pc{};
    ModelTrace out;
    // 100 us window x 1,048 GB/s x 0.8 = ~84 MB capacity; 25 MB consumer fits the ~33 MB ring.
    auto plan = hbmsched::plan_prefetch(window_trace(100.0, 25.0e6), cm, pc, out);
    CHECK(plan.items.size() == 1u);
    CHECK(hbmsched::verify_prefetch_plan(plan, out).empty());
    CHECK(out.ops[2].weight_in_sram);
    CHECK(plan.predicted_saving_us > 0.0);
    CHECK(!plan.items.empty() && plan.items[0].chunks.front().issue_after_op == 0u);
    // No window: consumer immediately after opener with a tiny TPC op -> rejected.
    ModelTrace out2;
    auto plan2 = hbmsched::plan_prefetch(window_trace(1.0, 25.0e6), cm, pc, out2);
    CHECK(plan2.items.empty());
    CHECK(plan2.rejected_no_window == 1u);
    // Tiny op below min bytes: never a candidate.
    ModelTrace out3;
    auto plan3 = hbmsched::plan_prefetch(window_trace(100.0, 0.5e6), cm, pc, out3);
    CHECK(plan3.candidate_ops == 0u);
    // Net-negative: huge EDMA wait barrier -> rejected by the net-positive rule.
    hbmsched::CostModel cm4 = cm;
    cm4.edma_wait_barrier_us = 1000.0;
    ModelTrace out4;
    auto plan4 = hbmsched::plan_prefetch(window_trace(100.0, 25.0e6), cm4, pc, out4);
    CHECK(plan4.items.empty() && plan4.rejected_net_negative == 1u);
}

static void test_prefetch_ring_bound() {
    hbmsched::CostModel cm{};
    hbmsched::PrefetchConfig pc{};
    pc.budget.ring_cap_bytes = 32ULL << 20;
    ModelTrace out;
    auto plan = hbmsched::plan_prefetch(window_trace(200.0, 40.0e6), cm, pc, out); // 40 MB > 32 MiB ring
    CHECK(plan.items.empty() && plan.rejected_ring_full == 1u);
    CHECK(hbmsched::ring_capacity(pc.budget) == (32ULL << 20));
    hbmsched::SramBudget full{};
    full.base_pin_bytes = 60000000ULL;
    CHECK(hbmsched::ring_capacity(full) == 0u);
}

static void test_prefetch_never_regresses_on_models() {
    for (uint32_t B : {1u, 8u, 16u, 32u}) {
        const ModelTrace t = optemplates::qwen4_decode_trace(B);
        hbmsched::CostModel cm{};
        cm.tpc_compute_batch_scale = optemplates::tpc_batch_scale(B);
        ModelTrace out;
        hbmsched::PrefetchConfig pc{};
        auto plan = hbmsched::plan_prefetch(t, cm, pc, out);
        CHECK(hbmsched::verify_prefetch_plan(plan, out).empty());
        CHECK(plan.predicted_saving_us >= -1e-6);
        CHECK(plan.peak_ring_use <= plan.ring_bytes);
        // Only static dense MME ops are ever rewritten.
        bool ok = true;
        for (const auto& op : out.ops) {
            if (op.weight_in_sram && (op.engine != Engine::kMme || !op.weight_static)) ok = false;
        }
        CHECK(ok);
    }
    const ModelTrace g = optemplates::glm53_tp4_decode_trace(1u);
    hbmsched::CostModel cm{};
    ModelTrace out;
    hbmsched::PrefetchConfig pc{};
    auto plan = hbmsched::plan_prefetch(g, cm, pc, out);
    CHECK(hbmsched::verify_prefetch_plan(plan, out).empty());
    CHECK(plan.predicted_saving_us >= -1e-6);
}

static void test_verifier_catches_violations() {
    ModelTrace t = window_trace(100.0, 50.0e6);
    t.ops[2].weight_in_sram = true;
    hbmsched::PrefetchPlan p{};
    p.ring_bytes = 64ULL << 20;
    hbmsched::PrefetchItem it{};
    it.mme_op_index = 2; it.release_after_op = 2; it.bytes = 50000000ULL; it.ring_offset = 0;
    it.chunks.push_back({0u, 50000000ULL});
    p.items.push_back(it);
    CHECK(hbmsched::verify_prefetch_plan(p, t).empty());
    auto bad = p; bad.items[0].chunks[0].issue_after_op = 2u;           // gated at consumer
    CHECK(!hbmsched::verify_prefetch_plan(bad, t).empty());
    bad = p; bad.items[0].ring_offset = 60ULL << 20;                     // ring overflow
    CHECK(!hbmsched::verify_prefetch_plan(bad, t).empty());
    bad = p; bad.items[0].chunks[0].bytes = 1u;                          // bytes mismatch
    CHECK(!hbmsched::verify_prefetch_plan(bad, t).empty());
    bad = p; bad.items[0].mme_op_index = 1u;                             // consumer is TPC
    CHECK(!hbmsched::verify_prefetch_plan(bad, t).empty());
    // Address reuse before release.
    ModelTrace t2{};
    t2.ops = {mme(4e6), tpc(24, 100.0), mme(20e6), tpc(24, 100.0), mme(20e6)};
    t2.ops[2].weight_in_sram = t2.ops[4].weight_in_sram = true;
    hbmsched::PrefetchPlan q{};
    q.ring_bytes = 64ULL << 20;
    hbmsched::PrefetchItem a{}; a.mme_op_index = 2; a.release_after_op = 2; a.bytes = 20000000; a.ring_offset = 0;
    a.chunks.push_back({0u, 20000000});
    hbmsched::PrefetchItem b = a; b.mme_op_index = 4; b.release_after_op = 4;
    b.chunks = {{1u, 20000000}};                                          // gated before item a's release (op 2)
    q.items = {a, b};
    CHECK(!hbmsched::verify_prefetch_plan(q, t2).empty());
    q.items[1].chunks[0].issue_after_op = 2u;                             // gated on release: OK
    CHECK(hbmsched::verify_prefetch_plan(q, t2).empty());
    q.items[1].chunks = {{2u, 10000000}, {1u, 10000000}};                 // FIFO order violated
    CHECK(!hbmsched::verify_prefetch_plan(q, t2).empty());
}

static void test_edma_spill_costs_mme() {
    // A chunk that cannot finish inside its window spills into the next HBM MME stream and
    // must slow that MME (shared crossbar), never come for free.
    hbmsched::CostModel cm{};
    cm.host_us = 0.0;
    ModelTrace t{};
    t.ops = {mme(4e6), tpc(24, 10.0), mme(100e6), tpc(24, 10.0), mme(30e6)};
    t.ops[4].weight_in_sram = true;
    hbmsched::PrefetchPlan p{};
    p.ring_bytes = 64ULL << 20;
    hbmsched::PrefetchItem it{};
    it.mme_op_index = 4; it.release_after_op = 4; it.bytes = 30000000; it.ring_offset = 0;
    it.chunks.push_back({0u, 30000000});
    p.items.push_back(it);
    const auto with = hbmsched::simulate(t, cm, &p);
    CHECK(with.edma_contention_us > 0.0);
}

int main() {
    test_qwen4_census();
    test_glm_census();
    test_calibration_reproduces_measured();
    test_tpc_sibling_packing();
    test_prefetch_basic();
    test_prefetch_ring_bound();
    test_prefetch_never_regresses_on_models();
    test_verifier_catches_violations();
    test_edma_spill_costs_mme();
    std::printf("test_banz_hbm_stream_scheduler: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
