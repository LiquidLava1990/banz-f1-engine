// SPDX-License-Identifier: Apache-2.0
// Banz F1: per-model decode op templates for the model-agnostic compiler passes
// (`tools/banz_model_op_templates.hpp`).
//
// These are CPU reconstructions of the PreparedChain op sequence the runners build at
// production wrap defaults, derived op by op from the runner sources:
//   Qwen4-35B-A3B TP1 : tools/banz_qwen4_runner.cpp:20423-21722 (deploy/qwen4_nodea_runner_wrap.sh)
//                       -> 495 MME + 564 TPC = 1,059 ops (silicon receipts: 1,058 = 563 + 495)
//   GLM-5.3-Flash TP4 : tools/banz_glm53_runner.cpp:24545-28050 (deploy/glm53_nodeb_runner_wrap.sh)
//                       -> 91 segments, 90 FastArShm all-reduces per rank
// A real dump from the runner (hook H1 in docs/E2E_80PCT_COMPILER_DESIGN.md) replaces these
// templates without touching any pass: every pass consumes only `hbmsched::ModelTrace`.
#pragma once

#include "banz/hbm_stream_scheduler.hpp"

#include <cmath>
#include <cstdint>
#include <string>

namespace banz::optemplates {

using hbmsched::Engine;
using hbmsched::ModelTrace;
using hbmsched::OpRecord;
using hbmsched::OpRole;

inline constexpr double kMiB = 1024.0 * 1024.0;

class TraceBuilder {
public:
    explicit TraceBuilder(ModelTrace& t) : t_(t) {}
    void layer(uint32_t l) { layer_ = l; }

    // Stable per-layer tensor / value ID from a name (FNV-1a), never 0.
    uint64_t id(const char* name) const {
        uint64_t h = 1469598103934665603ULL;
        for (const char* p = name; *p; ++p) { h ^= uint64_t(uint8_t(*p)); h *= 1099511628211ULL; }
        h ^= uint64_t(layer_) * 0x9E3779B97F4A7C15ULL;
        return h ? h : 1u;
    }

    // TPC op. `units` = independent work units the kernel could spread over (grid sizing input).
    OpRecord& tpc(const char* name, OpRole role, uint32_t boxes, uint32_t units,
                  double compute_us = 0.0, double w_bytes = 0.0, double a_bytes = 0.0,
                  bool barrier = true, bool sibling = false, bool fp8_out = false) {
        OpRecord op{};
        op.name = name;
        op.engine = Engine::kTpc;
        op.role = role;
        op.layer = layer_;
        op.tpc_boxes = boxes;
        op.parallel_units = units;
        op.compute_us = compute_us;
        op.weight_bytes = uint64_t(w_bytes);
        op.act_bytes = uint64_t(a_bytes);
        op.barrier_before = barrier;
        op.sibling_of_prev = sibling;
        op.fp8_out = fp8_out;
        t_.ops.push_back(op);
        return t_.ops.back();
    }

    // Static dense MME GEMM: M x K x N with `wbytes_per_elem` weight bytes per element.
    OpRecord& mme(const char* name, uint32_t m, uint32_t k, uint32_t n, double wbytes_per_elem,
                  bool barrier = true, bool sibling = false, bool sram_native = false,
                  OpRole role = OpRole::kGemm) {
        OpRecord op{};
        op.name = name;
        op.engine = Engine::kMme;
        op.role = role;
        op.layer = layer_;
        op.weight_bytes = uint64_t(double(k) * double(n) * wbytes_per_elem);
        op.act_bytes = uint64_t(double(m) * (double(k) + double(n)) * 2.0);
        op.write_bytes = uint64_t(double(m) * double(n) * 2.0); // output store
        op.weight_id = id(name);
        op.barrier_before = barrier;
        op.sibling_of_prev = sibling;
        op.sram_native = sram_native;
        op.weight_static = true;
        t_.ops.push_back(op);
        return t_.ops.back();
    }

    OpRecord& ar(double cost_us) {
        OpRecord op{};
        op.name = "all_reduce";
        op.engine = Engine::kAllReduce;
        op.role = OpRole::kCollective;
        op.layer = layer_;
        op.compute_us = cost_us;
        op.barrier_before = false;
        op.tpc_boxes = 0u;
        t_.ops.push_back(op);
        return t_.ops.back();
    }

    OpRecord& host(const char* name, double cost_us) {
        OpRecord op{};
        op.name = name;
        op.engine = Engine::kHost;
        op.role = OpRole::kSampler;
        op.layer = layer_;
        op.compute_us = cost_us;
        op.barrier_before = false;
        op.tpc_boxes = 0u;
        t_.ops.push_back(op);
        return t_.ops.back();
    }

private:
    ModelTrace& t_;
    uint32_t layer_ = hbmsched::kNoLayer;
};

// Expected unique experts touched by B tokens with top-k routing over E experts (uniform routing).
inline double expected_unique_experts(double E, double k, double B) {
    return E * (1.0 - std::pow(1.0 - k / E, B));
}

// TPC compute growth with batch at decode (forensic: ~5.4x at B=16, ~10.5x at B=32 vs B=1).
inline double tpc_batch_scale(uint32_t B) { return 1.0 + 0.3 * double(B - 1u); }

// --------------------------------------------------------------------------
// Qwen4-35B-A3B, TP1, decode T=1 per token, B users.
// --------------------------------------------------------------------------
inline ModelTrace qwen4_decode_trace(uint32_t B = 1u, uint32_t ctx_tokens = 1024u) {
    ModelTrace t{};
    t.model = "qwen4-35b-a3b";
    t.config = "tp1 decode b" + std::to_string(B);
    t.num_layers = 40u;
    t.batch = B;
    TraceBuilder b(t);
    const uint32_t M = B;
    const double Bd = double(B);
    const uint32_t moe_boxes = (B == 1u) ? 8u : 24u;
    // Routed experts: 256 experts, top-8, 2 MiB gate_up + 1 MiB down FP8 each.
    const double uniq = expected_unique_experts(256.0, 8.0, Bd);
    const double gu_bytes = uniq * 2.0 * 1048576.0;
    const double dn_bytes = uniq * 1.0 * 1048576.0;

    // Pre-chain.
    b.layer(hbmsched::kNoLayer);
    b.tpc("embedding_lookup_bf16", OpRole::kEmbed, 4, 24, 0.0, 0.0, 4096.0 * Bd, /*barrier=*/false);
    b.tpc("qwen4_hc_ops.repeat4", OpRole::kHyperConn, 16, 16);

    auto hc_pre = [&](bool with_norm, const char* out_name) {
        if (with_norm) b.tpc("qwen4_hc_ops.hc_norm", OpRole::kNorm, 4, 4);
        b.mme("hc.w_down", M, 8192, 256, 2.0);
        b.tpc("qwen4_hc_ops.hc_silu", OpRole::kActivation, 2, 24);
        b.mme("hc.w_up", M, 256, 8192, 2.0);
        b.tpc("qwen4_hc_ops.hc_gmean", OpRole::kHyperConn, 16, 24).out_value = b.id(out_name);
        b.mme("hc.w_inj", M, 8192, 4, 2.0, /*barrier=*/false, /*sibling=*/true);
    };
    auto moe_block = [&]() {
        b.tpc("qwen4_hc_post_norm_fused", OpRole::kNorm, 4, 4, 1.2);
        hc_pre(false, "x_moe");
        b.mme("moe.router_w", M, 2048, 256, 2.0);
        b.mme("moe.sh_gate_up", M, 2048, 1024, 2.0, false, true);
        b.tpc("banz_decode_slim_swiglu_f8.f8q_mixed", OpRole::kQuantFp8, 1, 16, 1.0, 0.0, 0.0, true, true, true)
            .in_value = b.id("x_moe");
        b.tpc("moe_router_topk_bf16", OpRole::kRouter, 1, 1, 3.0 * std::sqrt(Bd));
        b.tpc("swiglu_bf16.shared", OpRole::kActivation, 4, 24, 0.0, 0.0, 0.0, false, true);
        b.tpc("banz_prmoe_f8mac_gu_swiglu_fp8", OpRole::kMoeGemm, moe_boxes, 24, 2.0, gu_bytes, 0.0, true, false, true)
            .weight_static = false;
        b.mme("moe.sh_down", M, 512, 2048, 2.0, true, true);
        b.tpc("banz_prmoe_f8mac_fast.down", OpRole::kMoeGemm, 24, 24, 2.0, dn_bytes).weight_static = false;
        b.tpc("qwen4_hc_pre_fused.moe_epilogue", OpRole::kMoeScatter, 4, 24, 1.5);
    };

    for (uint32_t l = 0; l < 40u; ++l) {
        b.layer(l);
        const bool qsa = (l % 4u) == 3u;
        if (l == 1u) {
            b.mme("ple.key_proj", M, 2048, 8192, 2.0);
            b.mme("ple.value_proj", M, 2048, 2048, 2.0, false, true);
            b.tpc("qwen4_hc_ops.ple_nk", OpRole::kNorm, 4, 4);
            b.tpc("qwen4_hc_ops.ple_nq", OpRole::kNorm, 4, 4, 0.0, 0.0, 0.0, false, true);
            b.tpc("qwen4_ple_gate.gate", OpRole::kActivation, 4, 4);
            b.tpc("qwen4_hc_ops.ple_nc", OpRole::kNorm, 4, 4);
            b.tpc("qwen4_ple_conv1d_d3", OpRole::kRecurrent, 22, 64);
            b.tpc("qwen4_ple_gate.fuse", OpRole::kResidual, 22, 64);
        }
        hc_pre(l <= 1u, "x_attn");
        if (!qsa) {
            b.mme("gdn.qkvz", M, 2048, 12288, 2.0);
            b.mme("gdn.ab", M, 2048, 64, 2.0, false, true);
            // 5-in-1 megakernel: conv1d + SiLU + ab cast + recurrence + norm*sigmoid. FP32 state R/W.
            b.tpc("banz_qwen4_gdn_mega", OpRole::kRecurrent, 16, 32, 4.0 * std::sqrt(Bd), 0.0,
                  (126.0e6 / 30.0) * Bd).write_bytes = uint64_t((63.0e6 / 30.0) * Bd); // FP32 state rewrite
            b.mme("gdn.out", M, 4096, 2048, 2.0);
        } else {
            b.mme("qsa.q", M, 2048, 8192, 2.0);
            b.mme("qsa.k", M, 2048, 512, 2.0, false, true);
            b.mme("qsa.v", M, 2048, 512, 2.0, false, true);
            b.tpc("qwen4_hc_pre_fused.q_norm_rope", OpRole::kRope, 16, 32);
            b.tpc("qwen4_hc_pre_fused.k_norm_rope", OpRole::kRope, 2, 2, 0.0, 0.0, 0.0, false, true);
            b.tpc("banz_int4_kv_quant_idx.v", OpRole::kKvCache, 2, 2, 0.0, 0.0, 0.0, false, true);
            b.tpc("banz_int4_kv_quant_idx.k", OpRole::kKvCache, 2, 2);
            b.tpc("banz_int4_kv_dequant_idx.v", OpRole::kKvCache, 2, 2, 0.0, 0.0, 0.0, false, true);
            b.tpc("banz_int4_kv_dequant_idx.k", OpRole::kKvCache, 2, 2);
            b.tpc("mla_dsa_attn_decode", OpRole::kAttention, 4, 16, 4.0, 0.0,
                  double(ctx_tokens) * 1024.0 * Bd);
            b.tpc("sigmoid_mul_bf16.qsa_gate", OpRole::kActivation, 16, 32);
            b.mme("qsa.o", M, 4096, 2048, 2.0);
        }
        moe_block();
    }

    // Post-chain.
    b.layer(hbmsched::kNoLayer);
    b.mme("final_hc.w_down", M, 8192, 256, 2.0);
    b.tpc("qwen4_hc_ops.hc_silu", OpRole::kActivation, 2, 24);
    b.mme("final_hc.w_up", M, 256, 8192, 2.0);
    b.tpc("qwen4_hc_ops.hc_gmean", OpRole::kHyperConn, 16, 24).out_value = b.id("x_final");
    b.tpc("banz_decode_slim_swiglu_f8.f8q_lm", OpRole::kQuantFp8, 1, 16, 1.0, 0.0, 0.0, true, false, true)
        .in_value = b.id("x_final");
    b.mme("lm_head_fp8", M, 2048, 248320, 1.0);
    b.tpc("batched_sampler_penalty_bf16", OpRole::kSampler, 1, 24, 15.0 * std::sqrt(Bd));
    return t;
}

// --------------------------------------------------------------------------
// GLM-5.3-Flash, TP4 (per rank), decode T=1 per token, B users.
// --------------------------------------------------------------------------
inline ModelTrace glm53_tp4_decode_trace(uint32_t B = 1u, uint32_t nblk = 2u,
                                         double ar_us = 37.75) {
    ModelTrace t{};
    t.model = "glm-5.3-flash";
    t.config = "tp4 decode b" + std::to_string(B) + " (per rank)";
    t.num_layers = 45u;
    t.batch = B;
    TraceBuilder b(t);
    const uint32_t M = B;
    const double Bd = double(B);
    const uint32_t moe_gu_boxes = (B == 1u) ? 8u : 24u;
    const uint32_t moe_dn_boxes = (B == 1u) ? 16u : 24u;
    // 288 experts, top-8, per rank (TP-split) 4 MiB gate_up + 2 MiB down FP8.
    const double uniq = expected_unique_experts(288.0, 8.0, Bd);
    const double gu_bytes = uniq * 4.0 * kMiB;
    const double dn_bytes = uniq * 2.0 * kMiB;

    // mHC pre-sublayer: ms_post, hc_fn MME, Sinkhorn, collapse+norm+FP8.
    auto mhc_pre = [&](const char* fn_name) {
        b.tpc("mhc_ms_post.mode3", OpRole::kHyperConn, 1, 1, 1.2, 0.0, 0.0, /*barrier=*/false);
        b.mme(fn_name, M, 16384, 24, 2.0, true, false, false, OpRole::kHyperConn);
    };
    auto mhc_norm = [&]() {
        b.tpc("mhc_sinkhorn_f32", OpRole::kHyperConn, 1, 1, 3.0);
        b.tpc("banz_fused_norm_hc_f8", OpRole::kNorm, 1, 16, 2.0, 0.0, 0.0, true, false, true);
    };
    // FP8 -> BF16 weight dequant on TPC into SRAM scratch (read FP8 from HBM).
    auto deq = [&](const char* name, double fp8_bytes, bool sibling, const char* feeds) {
        b.tpc(name, OpRole::kDequant, 24, 24, 1.0, fp8_bytes, 0.0, true, sibling).weight_id = b.id(feeds);
    };

    b.layer(0u);
    b.tpc("embedding_lookup_bf16", OpRole::kEmbed, 8, 24, 0.0, 0.0, 8192.0 * Bd, false);
    b.tpc("qwen4_hc_ops.repeat4", OpRole::kHyperConn, 16, 16);
    b.tpc("mhc_ms_bf16", OpRole::kHyperConn, 1, 2);

    for (uint32_t l = 0; l < 45u; ++l) {
        b.layer(l);
        const bool mla = (l % 4u) == 3u;
        // ---- attention sublayer ----
        if (!mla) {
            mhc_pre("kda.hc_attn_fn");
            mhc_norm();
            b.mme("kda.q", M, 4096, 2048, 2.0);
            b.mme("kda.k", M, 4096, 2048, 2.0, false, true);
            b.mme("kda.v", M, 4096, 2048, 2.0, false, true);
            b.mme("kda.b", M, 4096, 16, 2.0, false, true);
            b.mme("kda.fa", M, 4096, 128, 2.0, false, true);
            b.mme("kda.ga", M, 4096, 128, 2.0, false, true);
            b.mme("kda.fb", M, 128, 2048, 2.0);
            b.mme("kda.gb", M, 128, 2048, 2.0, false, true);
            b.tpc("causal_conv1d.q", OpRole::kRecurrent, 16, 16, 0.0, 0.0, 0.0, true, true);
            b.tpc("causal_conv1d.k", OpRole::kRecurrent, 16, 16, 0.0, 0.0, 0.0, true, true);
            b.tpc("causal_conv1d.v", OpRole::kRecurrent, 16, 16, 0.0, 0.0, 0.0, true, true);
            b.tpc("banz_decode_slim_kda", OpRole::kRecurrent, 16, 32, 4.0 * std::sqrt(Bd), 0.0,
                  2.0e6 * Bd).write_bytes = uint64_t(1.0e6 * Bd); // FP32 state rewrite
            b.tpc("glm53_mhc_kda_fused.onorm_sigmul", OpRole::kNorm, 16, 32);
            b.mme("kda.o_proj", M, 2048, 4096, 2.0);
        } else {
            mhc_pre("mla.hc_attn_fn");
            deq("banz_moe_mme_ops.deq_q_a", 6.0 * kMiB, true, "mla.q_a");
            mhc_norm();
            b.mme("mla.q_a", M, 4096, 1536, 2.0, true, false, true);
            deq("banz_moe_mme_ops.deq_kv_a", 2.0 * kMiB, true, "mla.kv_a");
            b.tpc("rms_norm_bf16.q_a_ln", OpRole::kNorm, 1, 24);
            b.mme("mla.kv_a", M, 4096, 512, 2.0, true, true, true);
            deq("banz_moe_mme_ops.deq_q_b", 6.0 * kMiB, true, "mla.q_b");
            b.tpc("rms_norm_bf16.kv_a_ln", OpRole::kNorm, 1, 24);
            b.mme("mla.q_b", M, 1536, 4096, 2.0, true, true, true);
            b.tpc("turboquant_fwht.ckv", OpRole::kRope, 4, 4);
            b.tpc("glm53_mhc_kda_fused.kv_quant_scatter", OpRole::kKvCache, 1, 4);
            for (uint32_t k = 0; k < nblk; ++k) {
                b.tpc("banz_int4_kv_dequant", OpRole::kKvCache, 22, 24, 1.0, 0.0, 34.0 * 1024.0 * Bd,
                      k == 0u, k > 0u);
            }
            for (uint32_t h = 0; h < 16u; ++h) {
                b.mme("mla.q_abs", M, 256, 512, 2.0, h == 0u, true);
            }
            b.tpc("turboquant_fwht.q_abs", OpRole::kRope, 24, 32);
            b.tpc("mla_dsa_attn_decode", OpRole::kAttention, 16, 16, 4.0);
            b.tpc("turboquant_fwht.o_abs", OpRole::kRope, 24, 32);
            for (uint32_t h = 0; h < 16u; ++h) {
                b.mme("mla.o_abs", M, 512, 256, 2.0, h == 0u, h > 0u);
            }
            deq("banz_moe_mme_ops.deq_o", 16.0 * kMiB, true, "mla.o_proj");
            b.mme("mla.o_proj", M, 4096, 4096, 2.0, true, false, true);
        }
        b.ar(ar_us);
        // ---- FFN sublayer ----
        if (l < 3u) {
            mhc_pre("dense.hc_ffn_fn");
            // d_gate_up dequantized FP8 -> BF16 into HBM, then BF16 MME reads 48 MiB from HBM.
            {
                auto& d = b.tpc("banz_moe_mme_ops.deq_d_gate_up", OpRole::kDequant, 24, 24, 1.0, 24.0 * kMiB,
                                48.0 * kMiB, true, true);
                d.write_bytes = d.act_bytes; // BF16 copy written to HBM (G:26339-26355)
                d.weight_id = b.id("dense.gate_up");
            }
            mhc_norm();
            b.mme("dense.gate_up", M, 4096, 6144, 2.0);
            deq("banz_moe_mme_ops.deq_d_down", 12.0 * kMiB, true, "dense.down");
            b.tpc("swiglu_bf16.dense", OpRole::kActivation, 24, 24);
            b.mme("dense.down", M, 3072, 4096, 2.0, true, false, true);
        } else {
            mhc_pre("moe.hc_ffn_fn");
            mhc_norm();
            b.mme("moe.router_w", M, 4096, 288, 2.0);
            deq("banz_moe_mme_ops.deq_sh_gate_up", 4.0 * kMiB, true, "moe.sh_gate_up");
            b.tpc("moe_router_topk_bf16", OpRole::kRouter, 1, 1, 3.0 * std::sqrt(Bd));
            b.mme("moe.sh_gate_up", M, 4096, 1024, 2.0, true, true, true);
            deq("banz_moe_mme_ops.deq_sh_down", 2.0 * kMiB, true, "moe.sh_down");
            b.tpc("swiglu_bf16.shared", OpRole::kActivation, 4, 24);
            b.mme("moe.sh_down", M, 512, 4096, 2.0, true, false, true);
            b.tpc("banz_prmoe_f8mac_gu_swiglu_fp8", OpRole::kMoeGemm, moe_gu_boxes, 24, 2.0, gu_bytes,
                  0.0, true, true, true).weight_static = false;
            b.tpc("banz_prmoe_f8mac_fast.down_res", OpRole::kMoeGemm, moe_dn_boxes, 24, 2.0, dn_bytes)
                .weight_static = false;
        }
        if (l + 1u < 45u) b.ar(ar_us);
    }
    b.ar(ar_us); // last FFN sublayer AR (90 total)

    b.layer(hbmsched::kNoLayer);
    b.tpc("mhc_ms_post.mode0", OpRole::kHyperConn, 16, 32, 0.0, 0.0, 0.0, false);
    b.tpc("banz_fused_norm_hc_f8.final", OpRole::kNorm, 1, 16, 2.0);
    b.mme("lm_head", M, 4096, 38720, 2.0);
    b.host("host_argmax_merge", 30.0);
    return t;
}

} // namespace banz::optemplates
