// SPDX-License-Identifier: Apache-2.0
// CPU tests: role-based fusion planner, FP8 epilogue placement, 24-TPC grid sizing, barrier
// pruning, dequant elimination, MoE engine selection, batch MoE option model.
#include "banz/hbm_stream_scheduler.hpp"
#include "banz_chain_trace_export.hpp"
#include "banz_layer_fusion_planner.hpp"
#include "banz_model_op_templates.hpp"

#include <cmath>
#include <cstdio>
#include <sstream>
#include <string>

using namespace banz;
using fusion::KernelStatus;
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

static uint32_t count_name(const ModelTrace& t, const std::string& s) {
    uint32_t n = 0;
    for (const auto& op : t.ops) n += (op.name.find(s) != std::string::npos) ? 1u : 0u;
    return n;
}

static const fusion::AppliedFusion* find_rule(const fusion::PassResult& r, const std::string& id) {
    for (const auto& a : r.applied) if (a.rule_id == id) return &a;
    return nullptr;
}

static uint32_t sum_fused_from(const ModelTrace& t) {
    uint32_t n = 0;
    for (const auto& op : t.ops) n += op.fused_from;
    return n;
}

static void test_fusion_qwen4() {
    const ModelTrace t = optemplates::qwen4_decode_trace(1u);
    const auto ex = fusion::apply_fusions(t, "qwen4", fusion::kAllowExisting);
    // QSA head norm+rope+KV quant: banz_megafused_norm_rope_f8 M1 (built, 0 call sites) x10 layers.
    const auto* nrk = find_rule(ex, "F-NRK");
    CHECK(nrk != nullptr && nrk->matches == 10u && nrk->status == KernelStatus::kExistsUnwired);
    // Missing kernels are excluded from the existing-only pass.
    CHECK(find_rule(ex, "F-MLP") == nullptr);
    CHECK(find_rule(ex, "F-AGT") == nullptr);
    // Op conservation: every original op is accounted for by exactly one output op.
    CHECK(sum_fused_from(ex.trace) == uint32_t(t.ops.size()));
    CHECK(ex.ops_after < ex.ops_before);

    const auto all = fusion::apply_fusions(t, "qwen4", fusion::kAllowAll);
    const auto* mlp = find_rule(all, "F-MLP");
    CHECK(mlp != nullptr && mlp->matches == 40u && mlp->status == KernelStatus::kMissing);
    CHECK(sum_fused_from(all.trace) == uint32_t(t.ops.size()));
    CHECK(all.ops_after < ex.ops_after);
    // Busted rule (BUST-36, HC pre-mix TPC GEMV) is never applied.
    CHECK(find_rule(all, "F-HCP") == nullptr);
    // MME op count never changes under TPC fusion.
    const auto c0 = hbmsched::analyze_chain(t), c1 = hbmsched::analyze_chain(all.trace);
    CHECK(c0.total.mme_ops == c1.total.mme_ops);
}

static void test_fusion_glm() {
    const ModelTrace t = optemplates::glm53_tp4_decode_trace(1u);
    const auto ex = fusion::apply_fusions(t, "glm53", fusion::kAllowExisting);
    const auto* kda = find_rule(ex, "F-KDA");
    CHECK(kda != nullptr && kda->matches == 34u && kda->status == KernelStatus::kWiredLeverOff);
    const auto* mhc = find_rule(ex, "F-MHC");
    CHECK(mhc != nullptr && mhc->matches == 91u); // 90 sublayers + final head ms_post+norm
    CHECK(sum_fused_from(ex.trace) == uint32_t(t.ops.size()));
}

static void test_generic_model_gets_rules() {
    // A brand-new model with no runner: roles alone drive the plan; existing kernels are portable.
    ModelTrace t{};
    t.model = "new-model";
    t.num_layers = 1;
    auto mk = [](OpRole r, Engine e = Engine::kTpc) {
        OpRecord o{}; o.engine = e; o.role = r; o.layer = 0; o.tpc_boxes = 4; o.parallel_units = 24;
        o.name = hbmsched::role_name(r); return o;
    };
    t.ops = {mk(OpRole::kResidual), mk(OpRole::kNorm), mk(OpRole::kQuantFp8), mk(OpRole::kGemm, Engine::kMme),
             mk(OpRole::kRope), mk(OpRole::kKvCache), mk(OpRole::kAttention)};
    const auto r = fusion::apply_fusions(t, "", fusion::kAllowExisting);
    const auto* rnq = find_rule(r, "F-RNQ");
    CHECK(rnq != nullptr && rnq->status == KernelStatus::kOtherRunner && rnq->ops_removed == 2u);
    CHECK(r.ops_after == 4u);
}

static void test_epilogue_placement() {
    const ModelTrace t = optemplates::qwen4_decode_trace(1u);
    // Default: only exposed quants move; the 40 MoE input quants already hide beside sibling MMEs.
    fusion::EpilogueReport rep{};
    const ModelTrace o = fusion::place_fp8_epilogues(t, &rep);
    CHECK(rep.folded == 1u && rep.kept_hidden == 40u && rep.folded_by_value_id == 1u);
    CHECK(o.ops.size() == t.ops.size() - 1u);
    // Forced: every quant folds into its upstream TPC producer (hc_gmean), none blocked by an MME.
    fusion::EpilogueReport rep_all{};
    const ModelTrace o_all = fusion::place_fp8_epilogues(t, &rep_all, /*fold_hidden=*/true);
    CHECK(rep_all.folded == 41u); // 40 MoE input quants -> hc_gmean, 1 lm_head quant -> final hc_gmean
    CHECK(rep_all.folded_by_value_id == 41u); // every edge proven by value ID, none by position
    CHECK(rep_all.kept_mme_producer == 0u);
    CHECK(o_all.ops.size() == t.ops.size() - 41u);
    CHECK(hbmsched::analyze_chain(o_all).total.standalone_fp8 == 0u);
    hbmsched::CostModel cmx{};
    CHECK(hbmsched::simulate(o, cmx).step_us <= hbmsched::simulate(t, cmx).step_us + 1e-9);
    // MME producer: quant directly after a (non-sibling) MME stays standalone.
    ModelTrace m{};
    OpRecord g{}; g.engine = Engine::kMme; g.role = OpRole::kGemm; g.layer = 0; g.weight_bytes = 4u << 20;
    OpRecord q{}; q.engine = Engine::kTpc; q.role = OpRole::kQuantFp8; q.layer = 0;
    m.ops = {g, q};
    fusion::EpilogueReport r2{};
    const ModelTrace o2 = fusion::place_fp8_epilogues(m, &r2);
    CHECK(r2.folded == 0u && r2.kept_mme_producer == 1u && o2.ops.size() == 2u);
}

static void test_grid_sizing() {
    hbmsched::CostModel cm{};
    ModelTrace t{};
    OpRecord norm{}; norm.engine = Engine::kTpc; norm.role = OpRole::kNorm; norm.tpc_boxes = 4;
    norm.parallel_units = 4; norm.compute_us = 3.0;
    OpRecord router = norm; router.role = OpRole::kRouter; router.tpc_boxes = 1; router.parallel_units = 1;
    OpRecord moe = norm; moe.role = OpRole::kMoeGemm; moe.tpc_boxes = 8; moe.parallel_units = 24;
    moe.weight_bytes = 16u << 20; moe.compute_us = 2.0;
    t.ops = {norm, router, moe};
    fusion::GridReport rep{};
    const ModelTrace o = fusion::size_tpc_grids(t, cm, &rep);
    CHECK(o.ops[0].tpc_boxes == 24u);      // redundant-reduce widening
    CHECK(o.ops[1].tpc_boxes == 1u);       // sequential router kept
    CHECK(o.ops[2].tpc_boxes == 24u);      // weight-streaming MoE widened 8 -> 24
    CHECK(rep.widened == 2u && rep.widened_redundant_reduce == 1u);
    CHECK(rep.est_saved_us > 5.0);         // 16 MiB at 600 -> 850 GB/s saves ~8 us
    for (const auto& op : o.ops) CHECK(op.tpc_boxes <= 24u);
}

static void test_barrier_pruning() {
    ModelTrace t{};
    OpRecord a{}; a.engine = Engine::kTpc; a.role = OpRole::kNorm; a.tpc_boxes = 24;
    OpRecord b = a; b.role = OpRole::kActivation;
    OpRecord c = a; c.role = OpRole::kNorm;            // reduction consumer: keep barrier
    OpRecord d = a; d.role = OpRole::kQuantFp8; d.tpc_boxes = 4; // partition mismatch: keep
    t.ops = {a, b, c, d};
    fusion::BarrierReport rep{};
    const ModelTrace o = fusion::prune_barriers(t, &rep);
    CHECK(rep.downgraded == 1u);
    CHECK(o.ops[1].local_fence_only && !o.ops[2].local_fence_only && !o.ops[3].local_fence_only);
}

static void test_dequant_elimination_glm() {
    const ModelTrace t = optemplates::glm53_tp4_decode_trace(1u);
    fusion::DequantReport rep{};
    const ModelTrace o = fusion::eliminate_dequant(t, &rep);
    CHECK(rep.removed == 11u * 4u + 42u * 2u + 3u * 2u);
    CHECK(rep.unmatched == 0u);
    CHECK(rep.hbm_bytes_saved == 3ull * (48ull << 20)); // dense gate_up BF16 HBM copies avoided
    CHECK(count_name(o, "deq_") == 0u);
    bool sram_left = false;
    for (const auto& op : o.ops) sram_left = sram_left || op.sram_native;
    CHECK(!sram_left);
    // MLA o_proj now reads 16 MiB FP8 from HBM instead of 32 MiB BF16 from SRAM.
    for (const auto& op : o.ops) {
        if (op.name == "mla.o_proj") { CHECK(op.weight_bytes == (16ull << 20)); break; }
    }
    hbmsched::CostModel cm{};
    CHECK(hbmsched::simulate(o, cm).step_us < hbmsched::simulate(t, cm).step_us);
}

static void test_moe_engine_select() {
    hbmsched::CostModel cm{};
    cm.tpc_compute_batch_scale = optemplates::tpc_batch_scale(32u);
    const ModelTrace t = optemplates::qwen4_decode_trace(32u);
    fusion::MoeEngineReport rep{};
    const ModelTrace o = fusion::select_moe_engine(t, cm, &rep, 2273.0);
    CHECK(rep.layers_switched == 40u);
    CHECK(count_name(o, "op9.gate_up") == 40u);
    CHECK(hbmsched::simulate(o, cm).step_us < hbmsched::simulate(t, cm).step_us);
}

static void test_moe_batch_options() {
    // Calibration check: the op9-today fit must land near Lane A silicon (MoE delta vs TPC path):
    // step(op9) - step(TPC) = 32.3 - 22.8 = 9.5 ms at B=16, 46.6 - 38.7 = 7.9 ms at B=32.
    const auto o16 = fusion::moe_batch_options(16u);
    const auto o32 = fusion::moe_batch_options(32u);
    CHECK(std::fabs((o16.op9_today_ms - o16.tpc_ms) - 9.5) < 1.0);
    CHECK(std::fabs((o32.op9_today_ms - o32.tpc_ms) - 7.9) < 1.0);
    CHECK(o16.unique_experts > 95.0 && o16.unique_experts < 110.0);
    CHECK(o32.padded_ms < o32.op9_fixed_ms && o32.op9_fixed_ms < o32.tpc_ms);
    CHECK(o32.p_overflow >= 0.0 && o32.p_overflow < 0.5);
    CHECK(o16.tpc_wide_ms == o16.tpc_ms); // widening alone cannot beat the short-burst cap
}

static void test_trace_csv_roundtrip() {
    // A real runner dump (hook H1) round-trips into the same IR and the same census.
    const ModelTrace t = optemplates::qwen4_decode_trace(1u);
    std::stringstream ss;
    ss << "segment,index,engine,name,layer,boxes,weight_bytes,act_bytes,static,barrier,sibling\n";
    for (size_t i = 0; i < t.ops.size(); ++i) ss << chaintrace::to_csv_line(0u, uint32_t(i), t.ops[i]) << "\n";
    ModelTrace back{};
    uint32_t skipped = 99u;
    CHECK(chaintrace::load_chain_csv(ss, back, &skipped));
    CHECK(skipped == 0u);
    CHECK(back.ops.size() == t.ops.size());
    CHECK(back.num_layers == 40u);
    const auto a = hbmsched::analyze_chain(t), b = hbmsched::analyze_chain(back);
    CHECK(a.total.tpc_ops == b.total.tpc_ops && a.total.mme_ops == b.total.mme_ops);
    CHECK(a.total.barriers == b.total.barriers && a.total.weight_bytes == b.total.weight_bytes);
    hbmsched::CostModel cmr{};
    CHECK(std::fabs(hbmsched::simulate(t, cmr).write_bytes - hbmsched::simulate(back, cmr).write_bytes) < 1.0);
    // Role inference recovers the roles the planner needs from names alone.
    CHECK(chaintrace::infer_role("banz_int4_kv_quant_idx.k", Engine::kTpc) == OpRole::kKvCache);
    CHECK(chaintrace::infer_role("mla_dsa_attn_decode", Engine::kTpc) == OpRole::kAttention);
    CHECK(chaintrace::infer_role("banz_prmoe_f8mac_fast.down", Engine::kTpc) == OpRole::kMoeGemm);
    CHECK(chaintrace::infer_role("rms_norm_bf16", Engine::kTpc) == OpRole::kNorm);
    CHECK(chaintrace::infer_role("banz_decode_slim_swiglu_f8.f8q_lm", Engine::kTpc) == OpRole::kQuantFp8);
    // Fusion on the reloaded trace finds the same QSA norm+rope+KV opportunities.
    const auto r = fusion::apply_fusions(back, "qwen4", fusion::kAllowExisting);
    const auto* nrk = find_rule(r, "F-NRK");
    CHECK(nrk != nullptr && nrk->matches == 10u);
}

static void test_horizontal_mme() {
    // Qwen4: gdn qkvz+ab (30) + router+sh_gate_up (40) + qsa q+k+v (10 x 2) + ple key+value (1) = 91
    // removed MME ops, the T1-02 design count.
    const ModelTrace t = optemplates::qwen4_decode_trace(1u);
    fusion::HorizontalMmeReport rep{};
    const ModelTrace o = fusion::fuse_horizontal_mme(t, &rep);
    CHECK(rep.ops_removed == 91u);
    CHECK(hbmsched::analyze_chain(o).total.mme_ops == 495u - 91u);
    uint64_t w0 = 0, w1 = 0;
    for (const auto& op : t.ops) w0 += op.weight_bytes;
    for (const auto& op : o.ops) w1 += op.weight_bytes;
    CHECK(w0 == w1); // bytes conserved
    hbmsched::CostModel cm{};
    CHECK(hbmsched::simulate(o, cm).step_us < hbmsched::simulate(t, cm).step_us);
}

int main() {
    test_horizontal_mme();    test_trace_csv_roundtrip();
    test_fusion_qwen4();
    test_fusion_glm();
    test_generic_model_gets_rules();
    test_epilogue_placement();
    test_grid_sizing();
    test_barrier_pruning();
    test_dequant_elimination_glm();
    test_moe_engine_select();
    test_moe_batch_options();
    std::printf("test_banz_layer_fusion_planner: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
