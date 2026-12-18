// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: CPU-Only Verification Suite for `HybridAllReduce` & `StepExecutor`.
//
// Validates:
//   - HybridAllReduce TP1 bypass, TP2/TP4/TP8 512 KiB vs 513 KiB threshold routing,
//     Win #10 RoCE NIC / Win #13 PDMA H2D residual-fusion metadata,
//     parallel per-rank AVX-512 slice bit-exact BF16 parity across W={2,4,8},
//     R={1,8,16,32,64}, and NaN/Inf/subnormal safety.
//   - StepExecutor dry-run planning on real shipped `models/qwen4_35b_a3b.json` (TP1)
//     and `models/glm53_flash.json` (TP4) across Tier-1 2-layer, full 40/45-layer,
//     zero-reload `max_layers_override=2`, pure decode (R=1, R=9, zero 9->16 padding),
//     chunked prefill (512, 1024), mixed 15K chunk+decode piggyback (R=8+C=512),
//     and Dual-Step A/B overlap with disjoint ARC sync tags.
//   - Engram PDMA(L+1) lead prefetch ordering, MME RMW (0x03F0340Du) fusion,
//     b2b_no_fence chaining, Split-K activation, zero 25-WG TPC tail waves,
//     exact roofline summary math, and fail-closed live validation / AbortCoordinator.

#include "banz/direct_scal.hpp"
#include "banz/hybrid_allreduce.hpp"
#include "banz/step_executor.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <set>
#include <string>
#include <vector>

namespace {

int g_tests_passed = 0;
std::string g_models_dir;

#define REQUIRE(cond)                                                               \
    do {                                                                            \
        if (!(cond)) {                                                              \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);    \
            std::exit(1);                                                           \
        }                                                                           \
    } while (0)

#define REQUIRE_NEAR(actual, expected, tol)                                         \
    do {                                                                            \
        const double _a = static_cast<double>(actual);                              \
        const double _e = static_cast<double>(expected);                            \
        const double _t = static_cast<double>(tol);                                 \
        if (std::fabs(_a - _e) > _t) {                                              \
            std::fprintf(stderr,                                                    \
                         "FAIL %s:%d: %s = %.9f, expected %.9f (tol %.9f)\n",       \
                         __FILE__, __LINE__, #actual, _a, _e, _t);                  \
            std::exit(1);                                                           \
        }                                                                           \
    } while (0)

void pass(const char* name) {
    ++g_tests_passed;
    std::printf("[PASS %02d] %s\n", g_tests_passed, name);
}

std::string resolve_models_dir(int argc, char** argv) {
    if (argc > 1 && argv[1] != nullptr && argv[1][0] != '\0') {
        return std::string(argv[1]);
    }
    std::vector<std::string> candidates;
    if (const char* env_root = std::getenv("BANZ_REPO_ROOT"); env_root && env_root[0] != '\0') {
        candidates.push_back(std::string(env_root) + "/models");
    }
#ifdef BANZ_REPO_ROOT
    candidates.push_back(std::string(BANZ_REPO_ROOT) + "/models");
#endif
    candidates.push_back("models");
    candidates.push_back("../models");
    candidates.push_back("../../models");
    candidates.push_back("../../../models");
    std::error_code ec;
    for (const auto& c : candidates) {
        if (std::filesystem::exists(std::filesystem::path(c) / "qwen4_35b_a3b.json", ec) &&
            std::filesystem::exists(std::filesystem::path(c) / "glm53_flash.json", ec)) {
            return c;
        }
    }
    std::fprintf(stderr, "FAIL: Could not locate models directory containing qwen4_35b_a3b.json & glm53_flash.json\n");
    std::exit(1);
}

uint64_t splitmix64(uint64_t& state) noexcept {
    uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

ge::ModelGraphSpec load_model_spec(const std::string& filename) {
    ge::ModelGraphSpec spec{};
    std::string err;
    const std::string path = (std::filesystem::path(g_models_dir) / filename).string();
    if (!ge::ModelGraphSpec::load_file(path, spec, &err)) {
        std::fprintf(stderr, "FAIL loading %s: %s\n", path.c_str(), err.c_str());
        std::exit(1);
    }
    return spec;
}

ge::LayerGraph compile_graph(const ge::ModelGraphSpec& spec,
                             ge::TurboMode mode,
                             uint32_t world_size,
                             uint32_t batch_rows = 32u) {
    ge::CompileOptions opts = ge::CompileOptions::for_cpu_dry_run(world_size, 0u);
    opts.mode        = mode;
    opts.batch_rows  = batch_rows;
    opts.context_len = 4096u;
    ge::LayerGraph graph{};
    ge::CompileVerificationReport rep{};
    if (!ge::LayerGraph::compile(spec, opts, graph, &rep) || !rep.ok) {
        std::fprintf(stderr, "FAIL compiling %s (mode=%u, tp=%u):",
                     spec.model_id.c_str(), static_cast<unsigned>(mode), world_size);
        for (const auto& e : rep.errors) {
            std::fprintf(stderr, " [%s]", e.c_str());
        }
        std::fprintf(stderr, "\n");
        std::exit(1);
    }
    return graph;
}

// Checks Engram L+1 async prefetch invariants across an entire trace.
void verify_engram_prefetch_ordering(const banz::StepExecTrace& trace,
                                     const ge::ModelGraphSpec& spec) {
    REQUIRE(spec.engram.enabled);
    REQUIRE(!trace.executed_layer_ids.empty());

    std::set<int32_t> executed_set;
    for (uint32_t lid : trace.executed_layer_ids) {
        executed_set.insert(static_cast<int32_t>(lid));
    }

    // Track dispatch index of PDMA_ENGRAM targeting each layer, first compute op of each layer,
    // last op of each layer, and engram_gate_fuse of each layer.
    std::map<int32_t, uint32_t> pdma_idx_by_target;
    std::map<int32_t, int32_t>  pdma_layer_by_target;
    std::map<int32_t, uint32_t> first_compute_in_layer;
    std::map<int32_t, uint32_t> last_op_in_layer;
    std::map<int32_t, uint32_t> fuse_idx_in_layer;

    for (const auto& op : trace.ops) {
        if (op.layer_idx >= 0) {
            last_op_in_layer[op.layer_idx] = op.dispatch_idx;
            if ((op.op_kind == banz::StepOpKind::MME || op.op_kind == banz::StepOpKind::TPC) &&
                first_compute_in_layer.find(op.layer_idx) == first_compute_in_layer.end()) {
                first_compute_in_layer[op.layer_idx] = op.dispatch_idx;
            }
        }
        if (op.op_kind == banz::StepOpKind::PDMA_ENGRAM) {
            REQUIRE(op.async_prefetch);
            REQUIRE(op.target_layer_idx >= 0);
            // No dangling prefetch for unexecuted layers (e.g. when max_layers_override=2).
            REQUIRE(executed_set.count(op.target_layer_idx) == 1u);
            REQUIRE(pdma_idx_by_target.find(op.target_layer_idx) == pdma_idx_by_target.end());
            pdma_idx_by_target[op.target_layer_idx]   = op.dispatch_idx;
            pdma_layer_by_target[op.target_layer_idx] = op.layer_idx;
        }
        if (op.op_kind == banz::StepOpKind::TPC && op.tpc_kernel_name == spec.engram.fuse_kernel) {
            if (fuse_idx_in_layer.find(op.layer_idx) == fuse_idx_in_layer.end()) {
                fuse_idx_in_layer[op.layer_idx] = op.dispatch_idx;
            }
        }
    }

    // First executed layer prefetched in prologue (-1).
    const int32_t first_l = static_cast<int32_t>(trace.executed_layer_ids.front());
    if (spec.is_engram_layer(static_cast<uint32_t>(first_l))) {
        REQUIRE(pdma_idx_by_target.count(first_l) == 1u);
        REQUIRE(pdma_layer_by_target[first_l] == -1);
        REQUIRE(pdma_idx_by_target[first_l] < first_compute_in_layer[first_l]);
    }

    // Every subsequent executed Engram layer (L+1) prefetched inside layer L
    // BEFORE layer L's attention/recurrent/MoE compute AND BEFORE layer L ends!
    for (size_t i = 0u; i + 1u < trace.executed_layer_ids.size(); ++i) {
        const int32_t L      = static_cast<int32_t>(trace.executed_layer_ids[i]);
        const int32_t L_next = static_cast<int32_t>(trace.executed_layer_ids[i + 1u]);
        if (!spec.is_engram_layer(static_cast<uint32_t>(L_next))) {
            continue;
        }
        REQUIRE(pdma_idx_by_target.count(L_next) == 1u);
        REQUIRE(pdma_layer_by_target[L_next] == L);
        REQUIRE(pdma_idx_by_target[L_next] < first_compute_in_layer[L]);
        REQUIRE(pdma_idx_by_target[L_next] < last_op_in_layer[L]);
        REQUIRE(pdma_idx_by_target[L_next] < fuse_idx_in_layer[L_next]);
    }
}

// Verifies Dual-Step A/B interleaving & strictly disjoint per-lane ARC sync tags.
void verify_dual_step_ab_interleaving(const banz::StepExecTrace& trace) {
    REQUIRE(trace.dual_step_ab_active);
    REQUIRE(trace.lane_a_rows > 0u);
    REQUIRE(trace.lane_b_rows > 0u);
    REQUIRE(trace.lane_a_rows + trace.lane_b_rows == trace.total_rows);

    std::set<uint16_t> tags_a;
    std::set<uint16_t> tags_b;
    uint32_t lane_a_mme = 0u;
    uint32_t lane_b_mme = 0u;
    uint32_t lane_a_non_mme = 0u;
    uint32_t lane_b_non_mme = 0u;
    uint32_t cross_lane_mme_overlap_transitions = 0u;

    for (size_t i = 0u; i < trace.ops.size(); ++i) {
        const auto& op = trace.ops[i];
        if (op.layer_idx < 0) {
            continue;
        }
        REQUIRE(op.arc_sync_tag != 0u);
        if (op.microbatch_lane == 0u) {
            tags_a.insert(op.arc_sync_tag);
            if (op.op_kind == banz::StepOpKind::MME) ++lane_a_mme;
            else ++lane_a_non_mme;
        } else {
            REQUIRE(op.microbatch_lane == 1u);
            tags_b.insert(op.arc_sync_tag);
            if (op.op_kind == banz::StepOpKind::MME) ++lane_b_mme;
            else ++lane_b_non_mme;
        }

        if (i > 0u && trace.ops[i - 1u].layer_idx == op.layer_idx) {
            const auto& prev = trace.ops[i - 1u];
            const bool prev_is_mme = (prev.op_kind == banz::StepOpKind::MME);
            const bool curr_is_mme = (op.op_kind == banz::StepOpKind::MME);
            if (prev.microbatch_lane != op.microbatch_lane && prev_is_mme != curr_is_mme) {
                ++cross_lane_mme_overlap_transitions;
            }
        }
    }

    REQUIRE(lane_a_mme > 0u && lane_b_mme > 0u);
    REQUIRE(lane_a_non_mme > 0u && lane_b_non_mme > 0u);
    REQUIRE(!tags_a.empty() && !tags_b.empty());
    for (uint16_t t : tags_a) {
        REQUIRE(tags_b.count(t) == 0u);
    }
    // Every layer must interleave Lane A MME with Lane B TPC/EDMA/PDMA/AR (and vice versa).
    REQUIRE(cross_lane_mme_overlap_transitions >= trace.active_layers * 2u);
}

// ============================================================================
// Test 1-5: HybridAllReduce Policy, Thresholds, Metadata & Bit-Exact Parity
// ============================================================================

void test_hybrid_ar_tp1_bypass_and_validation() {
    banz::HybridAllReduce ar{};

    // TP1 bypass: 0 us instant no-op for decode and huge prefill alike.
    const auto d_dec = ar.plan(1u, 1u, 2048u);
    REQUIRE(d_dec.valid);
    REQUIRE(d_dec.route == banz::AllReduceRoute::BypassTp1);
    REQUIRE(d_dec.is_bypass);
    REQUIRE(!d_dec.uses_shm && !d_dec.uses_nic);
    REQUIRE_NEAR(d_dec.estimated_effective_us, 0.0, 1e-12);
    REQUIRE_NEAR(d_dec.estimated_serial_us, 0.0, 1e-12);
    REQUIRE(std::strcmp(banz::allreduce_route_name(d_dec.route), "BypassTp1") == 0);

    const auto d_pre = ar.plan(1u, 2048u, 4096u);
    REQUIRE(d_pre.valid && d_pre.is_bypass);
    REQUIRE_NEAR(d_pre.estimated_effective_us, 0.0, 1e-12);

    // Zero payload also bypasses cleanly.
    const auto d_zero = ar.plan(4u, 0u, 4096u);
    REQUIRE(d_zero.valid && d_zero.is_bypass);
    REQUIRE_NEAR(d_zero.estimated_effective_us, 0.0, 1e-12);

    // Invalid world sizes fail closed.
    for (uint32_t bad_w : {0u, 3u, 5u, 6u, 7u, 9u, 16u}) {
        const auto bad = ar.plan(bad_w, 8u, 4096u);
        REQUIRE(!bad.valid);
    }

    // Overflow guard on rows * hidden_dim * elem_bytes.
    uint64_t ov = 123ull;
    REQUIRE(!banz::HybridAllReduce::checked_bytes_per_rank(0xFFFFFFFFu, 0xFFFFFFFFu, 2u, ov));
    REQUIRE(ov == 0ull);
    REQUIRE(banz::HybridAllReduce::compute_bytes_per_rank(64u, 4096u, 2u) == 524288ull);

    // Host TP1 bypass: in-place no-op & out-of-place exact copy (including NaN payloads).
    std::vector<uint16_t> buf = {0x3F80u, 0xBF80u, 0x7FFFu, 0xFFFFu, 0x0000u, 0x8000u};
    std::vector<uint16_t> out(buf.size(), 0u);
    const uint16_t* ptrs[1] = {buf.data()};
    banz::AllReduceDecision dec{};
    REQUIRE(ar.execute_host_bf16(ptrs, 1u, 1u, static_cast<uint32_t>(buf.size()), out.data(), &dec));
    REQUIRE(dec.is_bypass);
    REQUIRE(out == buf);
    REQUIRE(ar.execute_host_bf16(ptrs, 1u, 1u, static_cast<uint32_t>(buf.size()), buf.data(), &dec));
    REQUIRE(buf[2] == 0x7FFFu && buf[3] == 0xFFFFu);

    pass("HybridAllReduce TP1 bypass (0 us), overflow & invalid world_size fail-closed");
}

void test_hybrid_ar_threshold_512k_vs_513k_and_metadata() {
    banz::HybridAllReduce ar{};

    for (uint32_t w : {2u, 4u, 8u}) {
        // Exact 512 KiB/rank (R=64, H=4096, BF16) -> FastArShmSplitHalf
        const auto d_512 = ar.plan(w, 64u, 4096u, 4096u, true);
        REQUIRE(d_512.valid);
        REQUIRE(d_512.bytes_per_rank == 512ull * 1024ull);
        REQUIRE(d_512.uses_shm && !d_512.uses_nic && !d_512.is_bypass);
        REQUIRE(d_512.route == banz::AllReduceRoute::FastArShmSplitHalf);
        REQUIRE(d_512.split_half_overlap);
        REQUIRE(d_512.parallel_rank_sliced);
        REQUIRE(d_512.split_half_overlap_fraction > 0.05 && d_512.split_half_overlap_fraction < 1.0);
        REQUIRE(d_512.estimated_effective_us < d_512.estimated_serial_us);
        // Silicon Win #13 metadata
        REQUIRE(d_512.pdma_h2d_residual.enabled);
        REQUIRE(d_512.pdma_h2d_residual.reduction_ind == 1u);
        REQUIRE(d_512.pdma_h2d_residual.reduction_op == banz::kPdmaReductionOpAdd);
        REQUIRE(d_512.pdma_h2d_residual.reduction_dtype == banz::kPdmaReductionDtypeBf16);
        REQUIRE(!d_512.nic_edma.enabled);

        // Verify PDMA header patching allows H2D and rejects D2H (Win #13 HW constraint).
        ge::SchedCmdPdmaBatchTransferHdr hdr{};
        REQUIRE(!d_512.pdma_h2d_residual.apply_to_pdma_hdr(hdr, ge::kPdmaDev2Host));
        REQUIRE(hdr.reduction_ind == 0u);
        REQUIRE(d_512.pdma_h2d_residual.apply_to_pdma_hdr(hdr, ge::kPdmaHost2Dev));
        REQUIRE(hdr.reduction_ind == 1u);
        REQUIRE(hdr.reduction_op == 0u);
        REQUIRE(hdr.reduction_dtype == 0x6u);

        // Exact 512 KiB via plan_for_bytes -> SHM
        const auto b_512 = ar.plan_for_bytes(w, 512ull * 1024ull, true);
        REQUIRE(b_512.valid && b_512.uses_shm && !b_512.uses_nic);

        // Exact 512 KiB + 2 B and 513 KiB -> 2.1 Tbps Scale-Up RoCE NIC
        const auto b_512p = ar.plan_for_bytes(w, 512ull * 1024ull + 2ull, true);
        REQUIRE(b_512p.valid && b_512p.uses_nic && !b_512p.uses_shm);
        REQUIRE(b_512p.route == banz::AllReduceRoute::ScaleUpNicHccl);

        const auto b_513 = ar.plan_for_bytes(w, 513ull * 1024ull, true);
        REQUIRE(b_513.valid && b_513.uses_nic && !b_513.uses_shm);
        REQUIRE(b_513.route == banz::AllReduceRoute::ScaleUpNicHccl);
        REQUIRE(!b_513.pdma_h2d_residual.enabled);
        // Silicon Win #10 metadata
        REQUIRE(b_513.nic_edma.enabled);
        REQUIRE(b_513.nic_edma.wide_accumulation);
        REQUIRE(b_513.nic_edma.nic_links == 21u);
        REQUIRE_NEAR(b_513.nic_edma.aggregate_tbps, 2.1, 1e-9);
        REQUIRE(b_513.nic_edma.network_edma_engines == 3u);
        REQUIRE(std::strcmp(b_513.nic_edma.edma_engine_name, "network_edma_0") == 0);
        REQUIRE(std::strcmp(b_513.nic_edma.transport_library, "libhcl.so") == 0);

        // R=65, H=4096 (520 KiB/rank) -> NIC
        const auto d_r65 = ar.plan(w, 65u, 4096u, 4096u, false);
        REQUIRE(d_r65.valid && d_r65.uses_nic && d_r65.bytes_per_rank == 532480ull);
    }

    // Custom threshold check (128 KiB/rank).
    banz::HybridAllReducePolicy custom{};
    custom.shm_max_bytes_per_rank = 128ull * 1024ull;
    custom.enable_split_half      = false;
    banz::HybridAllReduce ar_custom(custom);
    const auto d_128 = ar_custom.plan(4u, 16u, 4096u); // 128 KiB
    REQUIRE(d_128.valid && d_128.route == banz::AllReduceRoute::FastArShmSerial);
    const auto d_136 = ar_custom.plan(4u, 17u, 4096u); // 136 KiB
    REQUIRE(d_136.valid && d_136.route == banz::AllReduceRoute::ScaleUpNicHccl);

    // Fail-closed on host SHM execution when payload > threshold, null card, or missing HCCL.
    std::string err;
    uint16_t dummy = 0u;
    const uint16_t* dptrs[4] = {&dummy, &dummy, &dummy, &dummy};
    REQUIRE(!ar.execute_host_bf16(dptrs, 4u, 65u, 4096u, &dummy, nullptr, false, &err));
    REQUIRE(err.find("ScaleUpNicHccl") != std::string::npos);

    err.clear();
    REQUIRE(!ar.execute_live_shm_rank_bf16(
        nullptr, 4u, 0u, 8u, 4096u, 0x1000ull, 0x2000ull, 0x3000ull,
        dptrs, &dummy, {}, {}, false, nullptr, &err));
    REQUIRE(!err.empty());

    err.clear();
    REQUIRE(!ar.execute_live_nic_bf16(0x1000ull, 0x2000ull, 4096u, nullptr, &err));
    REQUIRE(!err.empty());

    pass("HybridAllReduce TP2/TP4/TP8 512 KiB vs 513 KiB switch + Win #10 & Win #13 metadata");
}

void test_hybrid_ar_rank_slice_partition_coverage() {
    const size_t sizes[] = {1u, 2u, 3u, 7u, 15u, 16u, 17u, 31u, 32u, 33u, 64u, 127u, 255u, 2048u, 4096u, 32771u, 262144u};
    for (uint32_t w : {1u, 2u, 4u, 8u}) {
        for (size_t n : sizes) {
            size_t cursor = 0u;
            for (uint32_t r = 0u; r < w; ++r) {
                const auto sl = banz::HybridAllReduce::compute_rank_slice(r, w, n);
                REQUIRE(sl.rank == r);
                REQUIRE(sl.begin_elem == cursor);
                REQUIRE(sl.end_elem >= sl.begin_elem);
                REQUIRE(sl.byte_offset(2u) == sl.begin_elem * 2u);
                REQUIRE(sl.byte_count(2u) == sl.count() * 2u);
                if (w > 1u && r + 1u < w && n >= static_cast<size_t>(w) * 32u) {
                    REQUIRE((sl.end_elem % 32u) == 0u); // 64B cache-line aligned split!
                }
                cursor = sl.end_elem;
            }
            REQUIRE(cursor == n);
        }
    }
    pass("HybridAllReduce rank slice exact partition coverage & 64B cache-line alignment");
}

void test_hybrid_ar_parallel_bf16_bit_exact_parity() {
    uint64_t rng = 0xB4A2F120261206ULL;
    const uint32_t worlds[] = {2u, 4u, 8u};
    const uint32_t rows_list[] = {1u, 8u, 16u, 32u, 64u};
    const uint32_t hiddens[] = {2048u, 4096u};

    for (uint32_t h : hiddens) {
        for (uint32_t w : worlds) {
            for (uint32_t r : rows_list) {
                const size_t numel = static_cast<size_t>(r) * static_cast<size_t>(h);
                std::vector<std::vector<uint16_t>> partials(w, std::vector<uint16_t>(numel));
                std::vector<const uint16_t*> ptrs(w, nullptr);

                for (uint32_t rk = 0u; rk < w; ++rk) {
                    ptrs[rk] = partials[rk].data();
                    for (size_t i = 0u; i < numel; ++i) {
                        const uint64_t v = splitmix64(rng);
                        // Mix finite normal BF16 values across broad magnitude range,
                        // rounding-tie edges, subnormals, and +/-0.
                        uint16_t b = 0u;
                        const uint64_t sel = v & 0xFFu;
                        if (sel == 0u) {
                            b = 0x0000u; // +0
                        } else if (sel == 1u) {
                            b = 0x8000u; // -0
                        } else if (sel == 2u) {
                            b = static_cast<uint16_t>(0x0001u | ((v >> 8) & 0x807Fu)); // subnormal
                        } else {
                            // Biased exponent in [115, 136] to stay finite & trigger RNE ties
                            const uint16_t sign = static_cast<uint16_t>((v >> 15) & 0x8000u);
                            const uint16_t exp  = static_cast<uint16_t>((115u + ((v >> 16) % 22u)) << 7);
                            const uint16_t mant = static_cast<uint16_t>((v >> 24) & 0x007Fu);
                            b = static_cast<uint16_t>(sign | exp | mant);
                        }
                        partials[rk][i] = b;
                    }
                }

                std::vector<uint16_t> ref(numel, 0u);
                std::vector<uint16_t> par_mt(numel, 0xBEEFu);
                std::vector<uint16_t> par_st(numel, 0xCAFEu);

                ge::FastArShmReducer::sum_bf16_n(ptrs.data(), w, numel, ref.data());
                REQUIRE(banz::HybridAllReduce::reduce_bf16_slice_parallel(
                    ptrs.data(), w, numel, par_mt.data(), true));
                REQUIRE(banz::HybridAllReduce::reduce_bf16_slice_parallel(
                    ptrs.data(), w, numel, par_st.data(), false));

                for (size_t i = 0u; i < numel; ++i) {
                    REQUIRE(par_mt[i] == ref[i]);
                    REQUIRE(par_st[i] == ref[i]);
                }
            }
        }
    }

    pass("HybridAllReduce bit-exact BF16 parity across W={2,4,8} x R={1,8,16,32,64} (H=2048 & H=4096)");
}

void test_hybrid_ar_nan_inf_and_tail_safety() {
    // Non-multiple-of-16 length (317) exercises both AVX-512 bulk and scalar tail across every rank.
    constexpr size_t kNumel = 317u;
    const uint16_t specials[] = {
        0x7FFFu, // max +qNaN (must NOT wrap to -0.0!)
        0xFFFFu, // max -qNaN (must NOT wrap to +0.0!)
        0x7FC0u, // canonical +qNaN
        0x7FC1u, // payload +qNaN
        0xFFC5u, // payload -qNaN
        0x7F81u, // +sNaN
        0xFF81u, // -sNaN
        0x7F80u, // +inf
        0xFF80u, // -inf
        0x0000u, // +0.0
        0x8000u, // -0.0
        0x3F80u, // +1.0
        0xBF80u, // -1.0
        0x0001u, // smallest +subnormal
        0x8001u, // smallest -subnormal
        0x7F7Fu, // max finite BF16
        0xFF7Fu, // min finite BF16
    };
    constexpr size_t kNumSpec = sizeof(specials) / sizeof(specials[0]);

    for (uint32_t w : {2u, 4u, 8u}) {
        std::vector<std::vector<uint16_t>> partials(w, std::vector<uint16_t>(kNumel, 0x3F80u));
        std::vector<const uint16_t*> ptrs(w, nullptr);
        for (uint32_t rk = 0u; rk < w; ++rk) {
            ptrs[rk] = partials[rk].data();
            for (size_t i = 0u; i < kNumel; ++i) {
                partials[rk][i] = specials[(i * 3u + rk * 5u) % kNumSpec];
            }
        }
        // Inject explicit +0x7FFF / 0xFFFF in rank 0 with +0.0 on peers across bulk & tail indices.
        for (size_t idx : {size_t{0u}, size_t{15u}, size_t{16u}, size_t{31u}, size_t{32u}, size_t{300u}, size_t{316u}}) {
            partials[0][idx] = (idx & 1u) ? 0xFFFFu : 0x7FFFu;
            for (uint32_t rk = 1u; rk < w; ++rk) {
                partials[rk][idx] = 0x0000u;
            }
        }
        // Inject +inf + (-inf) cancellation -> must yield NaN (exponent 0xFF, mantissa != 0).
        partials[0][50] = 0x7F80u;
        partials[1][50] = 0xFF80u;
        for (uint32_t rk = 2u; rk < w; ++rk) {
            partials[rk][50] = 0x0000u;
        }

        std::vector<uint16_t> ref(kNumel, 0u);
        std::vector<uint16_t> par(kNumel, 0u);
        ge::FastArShmReducer::sum_bf16_n(ptrs.data(), w, kNumel, ref.data());
        REQUIRE(banz::HybridAllReduce::reduce_bf16_slice_parallel(ptrs.data(), w, kNumel, par.data(), true));

        for (size_t i = 0u; i < kNumel; ++i) {
            REQUIRE(par[i] == ref[i]);
        }
        // Verify max-payload NaNs remain NaNs (zero wraparound to +/-0.0).
        for (size_t idx : {size_t{0u}, size_t{15u}, size_t{16u}, size_t{31u}, size_t{32u}, size_t{300u}, size_t{316u}}) {
            REQUIRE((par[idx] & 0x7F80u) == 0x7F80u);
            REQUIRE((par[idx] & 0x007Fu) != 0u);
        }
        // Verify inf - inf is NaN.
        REQUIRE((par[50] & 0x7F80u) == 0x7F80u);
        REQUIRE((par[50] & 0x007Fu) != 0u);
    }

    pass("HybridAllReduce NaN/sNaN/max-payload/Inf/subnormal bit-exact safety (AVX-512 + scalar tail)");
}

// ============================================================================
// Test 6-8: StepExecutor on Real `models/qwen4_35b_a3b.json` (TP1 + Engram + GDN + QSA + MTP)
// ============================================================================

void test_step_executor_qwen4_tier1_and_full_decode() {
    const auto spec = load_model_spec("qwen4_35b_a3b.json");
    REQUIRE(spec.model_id == "qwen4-35b-a3b");
    REQUIRE(spec.num_hidden_layers == 40u);
    REQUIRE(spec.engram.enabled);
    REQUIRE(spec.recurrent.kind == "GDN");
    REQUIRE(spec.residual.kind == "mHC");
    REQUIRE(spec.decode_loop.speculation.native_mtp_layers >= 1u);

    auto count_expected_engram = [&](const std::vector<uint32_t>& lids) -> uint32_t {
        uint32_t n = 0u;
        for (uint32_t l : lids) {
            if (spec.is_engram_layer(l)) ++n;
        }
        return n;
    };

    const auto graph_t1 = compile_graph(spec, ge::TurboMode::Tier1Synthetic2Layer, 1u, 16u);
    const auto graph_t3 = compile_graph(spec, ge::TurboMode::Tier3FullResident, 1u, 32u);
    REQUIRE(graph_t1.layers().size() == 2u);
    REQUIRE(graph_t3.layers().size() == 40u);

    ge::MmeDescriptorCache mme_cache;
    ge::TpcKernelRegistry tpc_reg;
    ge::SramArena sram(0x0000001000000000ULL);

    banz::StepExecConfig cfg{};
    cfg.world_size                   = 1u;
    cfg.rank                         = 0u;
    cfg.enable_b2b_no_fence          = false;
    cfg.enable_mme_rmw_residual      = true;
    cfg.enable_mme_fp8_out           = true;
    cfg.enable_sram_ping_pong        = true;
    cfg.enable_engram_async_prefetch = true;
    cfg.enable_dual_step_ab          = true;
    cfg.enable_layer_timing          = true;

    // Tier-1 2-layer decode R=1 (covers L0 -> PDMA_ENGRAM prefetch -> L1 PLE gate fuse!)
    {
        banz::StepExecutor exec(graph_t1, mme_cache, tpc_reg, sram, cfg);
        REQUIRE(exec.is_dry_run_mode());

        banz::StepRequest req{};
        req.step_id     = 1ull;
        req.decode_rows = 1u;
        req.num_draft_k = 0u;
        const auto tr = exec.compile_step_plan(req);
        REQUIRE(tr.ok && tr.dry_run && !tr.aborted);
        REQUIRE(tr.batch_mode == banz::StepBatchMode::PureDecode);
        REQUIRE(tr.active_layers == 2u);
        REQUIRE(tr.total_model_layers == 40u);
        REQUIRE(tr.total_rows == 1u && tr.decode_rows == 1u);
        REQUIRE(tr.count_ops(banz::StepOpKind::ALLREDUCE_SHM) == 0u);
        REQUIRE(tr.count_ops(banz::StepOpKind::ALLREDUCE_NIC) == 0u);
        REQUIRE(tr.count_ops(banz::StepOpKind::MTP_VERIFY) == 1u);
        const uint32_t exp_eng = count_expected_engram(tr.executed_layer_ids);
        REQUIRE(exp_eng >= 1u);
        REQUIRE(tr.count_ops(banz::StepOpKind::PDMA_ENGRAM) == exp_eng);
        REQUIRE(tr.count_ops(banz::StepOpKind::EDMA_SRAM) == 2u);
        REQUIRE(tr.count_split_k_ops() > 0u); // recurrent_out_proj K=4096, M=1 -> split_k=2
        REQUIRE(tr.all_tpc_grids_aligned_24());
        verify_engram_prefetch_ordering(tr, spec);
    }

    // Full 40-layer decode R=9 (STRICT non-padded rows: zero 9->16 padding!)
    {
        banz::StepExecutor exec(graph_t3, mme_cache, tpc_reg, sram, cfg);
        banz::StepRequest req{};
        req.step_id     = 2ull;
        req.decode_rows = 9u;
        req.num_draft_k = 3u;
        const auto tr = exec.execute_dry_run_step(req);
        REQUIRE(tr.ok);
        REQUIRE(tr.active_layers == 40u);
        REQUIRE(tr.total_model_layers == 40u);
        REQUIRE(tr.total_rows == 9u && !tr.dual_step_ab_active);
        REQUIRE(tr.count_ops(banz::StepOpKind::ALLREDUCE_SHM) == 0u);
        REQUIRE(tr.count_ops(banz::StepOpKind::ALLREDUCE_NIC) == 0u);
        const uint32_t exp_eng_40 = count_expected_engram(tr.executed_layer_ids);
        REQUIRE(exp_eng_40 >= 1u);
        REQUIRE(tr.count_ops(banz::StepOpKind::PDMA_ENGRAM) == exp_eng_40);
        REQUIRE(tr.count_ops(banz::StepOpKind::MTP_VERIFY) == 1u);
        REQUIRE(tr.all_tpc_grids_aligned_24());
        REQUIRE(!tr.layer_elapsed_us.empty());
        verify_engram_prefetch_ordering(tr, spec);

        uint32_t rmw_out_count = 0u;
        uint32_t split_k_out_count = 0u;
        uint32_t saw_qsa_sparse = 0u;
        uint32_t saw_gdn_recur = 0u;
        uint32_t saw_mhc_sinkhorn = 0u;
        for (const auto& op : tr.ops) {
            REQUIRE(!op.b2b_no_fence);
            if (op.op_kind == banz::StepOpKind::MME) {
                REQUIRE(op.rows == 9u);
                REQUIRE(op.mme_shape.m == 9u); // Strictly non-padded (never 16!)
                if (op.rmw_fused) {
                    REQUIRE(op.rmw_user_data == banz::kMmeRmwBf16AddUserData);
                    REQUIRE(!op.mme_fp8_out); // Gaudi 2 HW invariant: RMW is BF16, never FP8!
                }
                if (op.op_name == "attn_o_proj" || op.op_name == "recurrent_out_proj" ||
                    op.op_name == "moe_shared_down") {
                    REQUIRE(op.rmw_fused);
                    ++rmw_out_count;
                }
                if ((op.op_name == "recurrent_out_proj" || op.op_name == "attn_o_proj") &&
                    op.mme_shape.k >= 4096u) {
                    REQUIRE(op.split_k >= 2u);
                    ++split_k_out_count;
                }
            }
            if (op.tpc_kernel_name == "dsa_kpool_topk_bf16") ++saw_qsa_sparse;
            if (op.tpc_kernel_name == "gdn_recurrent") ++saw_gdn_recur;
            if (op.tpc_kernel_name == "mhc_sinkhorn_f32") ++saw_mhc_sinkhorn;
        }
        REQUIRE(rmw_out_count == 80u);      // 40 mixer out (Split-K RMW) + 40 shared_down (RMW)
        REQUIRE(split_k_out_count == 40u);  // 30 GDN (K=4096) + 10 QSA (16x256=4096)
        REQUIRE(saw_qsa_sparse == 10u);     // 10 sparse attention layers
        REQUIRE(saw_gdn_recur == 30u);      // 30 GDN recurrent layers
        REQUIRE(saw_mhc_sinkhorn == 80u);   // 40 layers x 2 mHC pre-collapses

        // Zero-reload 3-Tier override on the SAME 40-layer compiled resident graph!
        banz::StepRequest req_2l = req;
        req_2l.max_layers_override = 2u;
        const auto tr_2l = exec.execute_dry_run_step(req_2l);
        REQUIRE(tr_2l.ok);
        REQUIRE(tr_2l.active_layers == 2u);
        REQUIRE(tr_2l.total_model_layers == 40u);
        REQUIRE(tr_2l.executed_layer_ids.size() == 2u);
        REQUIRE(tr_2l.executed_layer_ids[0] == 0u && tr_2l.executed_layer_ids[1] == 1u);
        REQUIRE(tr_2l.count_ops(banz::StepOpKind::PDMA_ENGRAM) == count_expected_engram(tr_2l.executed_layer_ids));
        verify_engram_prefetch_ordering(tr_2l, spec);

        const auto rf = banz::StepExecutor::compute_roofline_summary(tr_2l);
        REQUIRE(rf.valid);
        REQUIRE_NEAR(rf.extrapolation_factor, 20.0, 1e-9);
        REQUIRE(rf.bottleneck_layer_idx == 0 || rf.bottleneck_layer_idx == 1);
    }

    // Verify Standard-residual (non-mHC) TP1 also fuses MME RMW directly on o_proj/out_proj even when M > 16!
    {
        ge::ModelGraphSpec std_spec = spec;
        std_spec.residual.kind = "Std";
        std_spec.residual.hc_mult = 1u;
        const auto std_graph = compile_graph(std_spec, ge::TurboMode::Tier3FullResident, 1u, 32u);
        banz::StepExecutor std_exec(std_graph, mme_cache, tpc_reg, sram, cfg);
        banz::StepRequest req{};
        req.decode_rows         = 32u; // M > 16 (no Split-K), verifies pure residual RMW fusion!
        req.allow_dual_step_ab  = false;
        req.max_layers_override = 4u;  // L0..2 GDN + L3 QSA attn_o_proj
        const auto tr = std_exec.compile_step_plan(req);
        REQUIRE(tr.ok);
        REQUIRE(tr.count_split_k_ops() == 0u);
        uint32_t pure_rmw = 0u;
        for (const auto& op : tr.ops) {
            if (op.op_name == "attn_o_proj" || op.op_name == "recurrent_out_proj" ||
                op.op_name == "moe_shared_down" || op.op_name == "moe_down") {
                REQUIRE(op.rmw_fused && op.rmw_user_data == banz::kMmeRmwBf16AddUserData);
                ++pure_rmw;
            }
        }
        REQUIRE(pure_rmw == 12u); // 4 layers x (out_proj/o_proj + moe_down + moe_shared_down)
    }

    // Compare async vs sync Engram prefetch latency (async hides PCIe H2D stall!).
    {
        banz::StepExecConfig cfg_sync = cfg;
        cfg_sync.enable_engram_async_prefetch = false;
        banz::StepExecutor exec_async(graph_t3, mme_cache, tpc_reg, sram, cfg);
        banz::StepExecutor exec_sync(graph_t3, mme_cache, tpc_reg, sram, cfg_sync);
        banz::StepRequest req{};
        req.decode_rows = 32u;
        req.allow_dual_step_ab = false;
        const auto ta = exec_async.compile_step_plan(req);
        const auto ts = exec_sync.compile_step_plan(req);
        REQUIRE(ta.ok && ts.ok);
        REQUIRE(ta.total_est_us < ts.total_est_us);
    }

    pass("StepExecutor Qwen4-35B-A3B TP1: Tier-1 2L, full 40L, zero-reload override, R=1/R=9 exact, mHC, Engram PLE, RMW & Split-K");
}

void test_step_executor_qwen4_prefill_piggyback_and_dual_ab() {
    const auto spec     = load_model_spec("qwen4_35b_a3b.json");
    const auto graph_t3 = compile_graph(spec, ge::TurboMode::Tier3FullResident, 1u, 32u);
    ge::MmeDescriptorCache mme_cache;
    ge::TpcKernelRegistry tpc_reg;
    ge::SramArena sram(0x0000001000000000ULL);

    banz::StepExecConfig cfg{};
    cfg.world_size = 1u;
    banz::StepExecutor exec(graph_t3, mme_cache, tpc_reg, sram, cfg);

    // Pure chunked prefill C=512 and C=1024 (unified single lane)
    for (uint32_t chunk : {512u, 1024u}) {
        banz::StepRequest req{};
        req.prefill_chunk_tokens = chunk;
        req.allow_dual_step_ab   = false;
        req.max_layers_override  = 4u; // includes L0..2 GDN + L3 SparseGQA
        const auto tr = exec.compile_step_plan(req);
        REQUIRE(tr.ok);
        REQUIRE(tr.batch_mode == banz::StepBatchMode::PurePrefill);
        REQUIRE(tr.total_rows == chunk);
        REQUIRE(tr.count_ops(banz::StepOpKind::MTP_VERIFY) == 0u);
        REQUIRE(tr.count_split_k_ops() == 0u); // M >> 16 => split_k == 1
        REQUIRE(tr.all_tpc_grids_aligned_24());
        uint32_t moe_down_rmw = 0u;
        for (const auto& op : tr.ops) {
            if (op.op_name == "moe_down") {
                REQUIRE(op.op_kind == banz::StepOpKind::MME);
                REQUIRE(op.rmw_fused && op.rmw_user_data == banz::kMmeRmwBf16AddUserData);
                ++moe_down_rmw;
            }
        }
        REQUIRE(moe_down_rmw == 4u);
    }

    // Mixed fused prefill+decode piggyback: R=8 + C=512 = ONE unified MME GEMM of M=520!
    {
        banz::StepRequest req{};
        req.decode_rows          = 8u;
        req.prefill_chunk_tokens = 512u;
        req.allow_dual_step_ab   = false;
        const auto tr = exec.compile_step_plan(req);
        REQUIRE(tr.ok);
        REQUIRE(tr.batch_mode == banz::StepBatchMode::MixedPiggyback);
        REQUIRE(tr.unified_piggyback_gemm);
        REQUIRE(!tr.dual_step_ab_active);
        REQUIRE(tr.total_rows == 520u);
        REQUIRE(tr.count_ops(banz::StepOpKind::MTP_VERIFY) == 1u);
        REQUIRE(tr.all_tpc_grids_aligned_24());
        verify_engram_prefetch_ordering(tr, spec);
        bool saw_520_gemm = false;
        for (const auto& op : tr.ops) {
            if (op.op_kind == banz::StepOpKind::MME && op.layer_idx >= 0 &&
                op.op_name != "moe_gate_up" && op.op_name != "moe_down") {
                REQUIRE(op.mme_shape.m == 520u);
                saw_520_gemm = true;
            }
        }
        REQUIRE(saw_520_gemm);
    }

    // Dual-Step A/B overlap on mixed R=8 + C=512 (full 40 layers)!
    {
        banz::StepRequest req{};
        req.decode_rows          = 8u;
        req.prefill_chunk_tokens = 512u;
        req.allow_dual_step_ab   = true;
        const auto tr = exec.compile_step_plan(req);
        REQUIRE(tr.ok);
        REQUIRE(tr.batch_mode == banz::StepBatchMode::MixedPiggyback);
        REQUIRE(tr.unified_piggyback_gemm);
        REQUIRE(tr.all_tpc_grids_aligned_24());
        verify_engram_prefetch_ordering(tr, spec);
        verify_dual_step_ab_interleaving(tr);
    }

    // Full 15K (15,360-token) chunked prefill schedule piggybacked onto continuous R=8 decode!
    {
        const auto sched = exec.compile_chunked_prefill_plans(8u, 15360u, 1024u, 16384u, 2u, true);
        REQUIRE(!sched.empty());
        uint32_t sum_prefill = 0u;
        for (const auto& step : sched) {
            REQUIRE(step.ok);
            REQUIRE(step.decode_rows == 8u);
            REQUIRE(step.batch_mode == banz::StepBatchMode::MixedPiggyback);
            REQUIRE(step.all_tpc_grids_aligned_24());
            sum_prefill += step.prefill_chunk_tokens;
        }
        REQUIRE(sum_prefill == 15360u);
    }

    pass("StepExecutor Qwen4-35B-A3B TP1: prefill 512/1024, unified R=8+C=512 piggyback, 15K schedule & Dual-Step A/B");
}

// ============================================================================
// Test 9-10: StepExecutor on Real `models/glm53_flash.json` (TP4 + KDA + MLA + DSA + mHC + MoE)
// ============================================================================

void test_step_executor_glm53_tier1_and_full_decode() {
    const auto spec = load_model_spec("glm53_flash.json");
    REQUIRE(spec.model_id == "glm-5.3-flash");
    REQUIRE(spec.num_hidden_layers == 45u);
    REQUIRE(spec.residual.kind == "mHC");
    REQUIRE(!spec.engram.enabled);

    const auto graph_t1 = compile_graph(spec, ge::TurboMode::Tier1Synthetic2Layer, 4u, 32u);
    const auto graph_t3 = compile_graph(spec, ge::TurboMode::Tier3FullResident, 4u, 32u);
    REQUIRE(graph_t1.layers().size() == 2u);
    REQUIRE(graph_t3.layers().size() == 45u);

    ge::MmeDescriptorCache mme_cache;
    ge::TpcKernelRegistry tpc_reg;
    ge::SramArena sram(0x0000001000000000ULL);

    banz::StepExecConfig cfg{};
    cfg.world_size = 4u;
    cfg.rank       = 1u;

    // Tier-1 2-layer decode R=1 (covers L0 KDA+Dense+mHC & L3 MLA+DSA+MoE+mHC!)
    {
        banz::StepExecutor exec(graph_t1, mme_cache, tpc_reg, sram, cfg);
        banz::StepRequest req{};
        req.decode_rows = 1u;
        req.num_draft_k = 7u;
        const auto tr = exec.compile_step_plan(req);
        REQUIRE(tr.ok);
        REQUIRE(tr.active_layers == 2u && tr.total_model_layers == 45u);
        REQUIRE(tr.world_size == 4u && tr.rank == 1u);
        REQUIRE(tr.total_rows == 1u);
        REQUIRE(tr.count_ops(banz::StepOpKind::PDMA_ENGRAM) == 0u);
        REQUIRE(tr.count_ops(banz::StepOpKind::ALLREDUCE_SHM) == 4u); // 2 layers x 2 AR/layer
        REQUIRE(tr.count_ops(banz::StepOpKind::ALLREDUCE_NIC) == 0u);
        REQUIRE(tr.count_ops(banz::StepOpKind::MTP_VERIFY) == 1u);
        REQUIRE(tr.count_split_k_ops() > 0u);
        REQUIRE(tr.all_tpc_grids_aligned_24());

        bool saw_mhc = false, saw_mla = false, saw_dsa = false, saw_kda = false;
        for (const auto& op : tr.ops) {
            if (op.tpc_kernel_name == "mhc_sinkhorn_f32") saw_mhc = true;
            if (op.tpc_kernel_name == "mla_dsa_attn_decode_bf16") saw_mla = true;
            if (op.tpc_kernel_name == "dsa_kpool_topk_bf16") saw_dsa = true;
            if (op.tpc_kernel_name == "kda_recurrent") saw_kda = true;
            if (op.op_name == "attn_o_proj") {
                REQUIRE(op.mme_shape.k == 4096u);
                REQUIRE(op.split_k == 2u);
                REQUIRE(op.rmw_fused && op.rmw_user_data == banz::kMmeRmwBf16AddUserData);
            }
        }
        REQUIRE(saw_mhc && saw_mla && saw_dsa && saw_kda);
    }

    // Full 45-layer decode R=9 (exact non-padded rows, 90 FastArShm ops, zero NIC ops!)
    {
        banz::StepExecutor exec(graph_t3, mme_cache, tpc_reg, sram, cfg);
        banz::StepRequest req{};
        req.decode_rows = 9u;
        const auto tr = exec.compile_step_plan(req);
        REQUIRE(tr.ok);
        REQUIRE(tr.active_layers == 45u && tr.total_model_layers == 45u);
        REQUIRE(tr.total_rows == 9u && !tr.dual_step_ab_active);
        REQUIRE(tr.count_ops(banz::StepOpKind::ALLREDUCE_SHM) == 90u); // 45 x 2
        REQUIRE(tr.count_ops(banz::StepOpKind::ALLREDUCE_NIC) == 0u);
        REQUIRE(tr.count_ops(banz::StepOpKind::PDMA_ENGRAM) == 0u);
        REQUIRE(tr.count_rmw_fused() >= 42u); // 42 MoE shared_down + Split-K K=4096 GEMMs
        REQUIRE(tr.count_split_k_ops() >= 45u);
        REQUIRE(tr.all_tpc_grids_aligned_24());
        for (const auto& op : tr.ops) {
            REQUIRE(!op.b2b_no_fence);
            if (op.op_kind == banz::StepOpKind::MME) {
                REQUIRE(op.mme_shape.m == 9u); // Zero 9->16 padding!
            }
        }

        // Dynamic AR threshold crossing on exact same compiled graph: R=64 (512 KiB) vs R=65 (520 KiB)!
        banz::StepRequest r64{};
        r64.decode_rows        = 64u;
        r64.allow_dual_step_ab = false;
        r64.max_layers_override = 2u;
        const auto tr64 = exec.compile_step_plan(r64);
        REQUIRE(tr64.ok);
        REQUIRE(tr64.count_ops(banz::StepOpKind::ALLREDUCE_SHM) == 4u);
        REQUIRE(tr64.count_ops(banz::StepOpKind::ALLREDUCE_NIC) == 0u);

        banz::StepRequest r65 = r64;
        r65.decode_rows = 65u;
        const auto tr65 = exec.compile_step_plan(r65);
        REQUIRE(tr65.ok);
        REQUIRE(tr65.count_ops(banz::StepOpKind::ALLREDUCE_SHM) == 0u);
        REQUIRE(tr65.count_ops(banz::StepOpKind::ALLREDUCE_NIC) == 4u);
        for (const auto& op : tr65.ops) {
            if (op.op_kind == banz::StepOpKind::ALLREDUCE_NIC) {
                REQUIRE(op.nic_wide_accum);
            }
        }

        const auto rf64 = banz::StepExecutor::compute_roofline_summary(tr64);
        REQUIRE(rf64.valid);
        REQUIRE_NEAR(rf64.extrapolation_factor, 22.5, 1e-9);
    }

    pass("StepExecutor GLM-5.3-Flash TP4: Tier-1 2L, full 45L, R=1/R=9 exact, Split-Half SHM->NIC boundary, mHC/KDA/MLA/DSA");
}

void test_step_executor_glm53_prefill_piggyback_and_dual_ab() {
    const auto spec     = load_model_spec("glm53_flash.json");
    const auto graph_t3 = compile_graph(spec, ge::TurboMode::Tier3FullResident, 4u, 32u);
    ge::MmeDescriptorCache mme_cache;
    ge::TpcKernelRegistry tpc_reg;
    ge::SramArena sram(0x0000001000000000ULL);

    banz::StepExecConfig cfg{};
    cfg.world_size = 4u;
    banz::StepExecutor exec(graph_t3, mme_cache, tpc_reg, sram, cfg);

    // Pure prefill C=512 and C=1024 -> 90 ALLREDUCE_NIC ops (45 layers x 2), zero SHM.
    for (uint32_t chunk : {512u, 1024u}) {
        banz::StepRequest req{};
        req.prefill_chunk_tokens = chunk;
        req.allow_dual_step_ab   = false;
        const auto tr = exec.compile_step_plan(req);
        REQUIRE(tr.ok);
        REQUIRE(tr.batch_mode == banz::StepBatchMode::PurePrefill);
        REQUIRE(tr.total_rows == chunk);
        REQUIRE(tr.count_ops(banz::StepOpKind::ALLREDUCE_SHM) == 0u);
        REQUIRE(tr.count_ops(banz::StepOpKind::ALLREDUCE_NIC) == 90u);
        REQUIRE(tr.count_ops(banz::StepOpKind::MTP_VERIFY) == 0u);
        REQUIRE(tr.all_tpc_grids_aligned_24());
    }

    // Mixed R=8 + C=512 (unified single lane M=520)
    {
        banz::StepRequest req{};
        req.decode_rows          = 8u;
        req.prefill_chunk_tokens = 512u;
        req.allow_dual_step_ab   = false;
        const auto tr = exec.compile_step_plan(req);
        REQUIRE(tr.ok);
        REQUIRE(tr.batch_mode == banz::StepBatchMode::MixedPiggyback);
        REQUIRE(tr.unified_piggyback_gemm);
        REQUIRE(tr.total_rows == 520u);
        REQUIRE(tr.count_ops(banz::StepOpKind::ALLREDUCE_NIC) == 90u);
        REQUIRE(tr.count_ops(banz::StepOpKind::MTP_VERIFY) == 1u);
        REQUIRE(tr.all_tpc_grids_aligned_24());
    }

    // Mixed R=8 + C=512 with Dual-Step A/B overlap across full 45 layers!
    {
        banz::StepRequest req{};
        req.decode_rows          = 8u;
        req.prefill_chunk_tokens = 512u;
        req.allow_dual_step_ab   = true;
        const auto tr = exec.compile_step_plan(req);
        REQUIRE(tr.ok);
        REQUIRE(tr.batch_mode == banz::StepBatchMode::MixedPiggyback);
        REQUIRE(tr.count_ops(banz::StepOpKind::ALLREDUCE_NIC) == 180u); // 45 layers x 2 AR x 2 lanes
        REQUIRE(tr.all_tpc_grids_aligned_24());
        verify_dual_step_ab_interleaving(tr);
    }

    // Full 15K chunked prefill schedule piggybacked onto continuous R=8 decode on TP4.
    {
        const auto sched = exec.compile_chunked_prefill_plans(8u, 15360u, 512u, 16384u, 4u, true);
        REQUIRE(sched.size() >= 30u);
        uint32_t sum_prefill = 0u;
        for (const auto& step : sched) {
            REQUIRE(step.ok);
            REQUIRE(step.decode_rows == 8u);
            REQUIRE(step.total_rows <= 512u);
            REQUIRE(step.all_tpc_grids_aligned_24());
            sum_prefill += step.prefill_chunk_tokens;
        }
        REQUIRE(sum_prefill == 15360u);
    }

    pass("StepExecutor GLM-5.3-Flash TP4: prefill 512/1024, mixed R=8+C=512 piggyback, 15K schedule & Dual-Step A/B");
}

// ============================================================================
// Test 11-13: 24-TPC Tail-Wave Elimination, Config Toggles, Roofline Math & Live Fail-Closed
// ============================================================================

// Kernel binders hand back each kernel's exact index space; aligning it to the 24-TPC grid would move the range past
// or short of the kernel's tensors (25 tiles align to 24 and drop one). Exact grids pass through, other callback grids
// still align, a binder refusal carries its reason, and without a callback nothing is bound: the launch is refused
// (Sol recheck g3: placeholder act_in / act_out tensors made a kernel read and write the wrong buffers).
void test_bind_tpc_launch_keeps_exact_binder_grids() {
    banz::OpDispatchRecord op{};
    op.rows = 3u;
    banz::LiveStepBuffers bufs{};
    bufs.act_in_va  = 0x10000ull;
    bufs.act_out_va = 0x20000ull;
    std::string err;

    ::ge::TpcLaunchParams unbound{};
    REQUIRE(!banz::StepExecutor::bind_tpc_launch(op, bufs, unbound, &err));
    REQUIRE(unbound.tensors.empty());
    REQUIRE(err.find("tpc_params_cb") != std::string::npos);

    bufs.tpc_params_cb = [](const banz::OpDispatchRecord&, ::ge::TpcLaunchParams& p, std::string*) {
        p.grid_size[0] = 25u;
        return true;
    };
    ::ge::TpcLaunchParams aligned{};
    REQUIRE(banz::StepExecutor::bind_tpc_launch(op, bufs, aligned, &err));
    REQUIRE(aligned.grid_size[0] == banz::StepExecutor::compute_aligned_tpc_grid(25u));
    REQUIRE(aligned.tensors.empty());

    bufs.tpc_params_exact_grid = true;
    ::ge::TpcLaunchParams exact{};
    REQUIRE(banz::StepExecutor::bind_tpc_launch(op, bufs, exact, &err));
    REQUIRE(exact.grid_size[0] == 25u);

    bufs.tpc_params_cb = [](const banz::OpDispatchRecord&, ::ge::TpcLaunchParams&, std::string* e) {
        if (e != nullptr) *e = "no binder rule for op";
        return false;
    };
    ::ge::TpcLaunchParams refused{};
    REQUIRE(!banz::StepExecutor::bind_tpc_launch(op, bufs, refused, &err));
    REQUIRE(err == "no binder rule for op");
    pass("bind_tpc_launch: exact binder grids kept, callback grids aligned, refusals named, no binder refused");
}

void test_zero_25wg_tpc_tail_waves_and_config_toggles() {
    REQUIRE(banz::StepExecutor::compute_aligned_tpc_grid(0u) == 0u);
    REQUIRE(banz::StepExecutor::compute_aligned_tpc_grid(1u) == 1u);
    REQUIRE(banz::StepExecutor::compute_aligned_tpc_grid(24u) == 24u);
    REQUIRE(banz::StepExecutor::compute_aligned_tpc_grid(25u) == 24u); // classic cliff folded!
    REQUIRE(banz::StepExecutor::compute_aligned_tpc_grid(36u) == 24u);
    REQUIRE(banz::StepExecutor::compute_aligned_tpc_grid(37u) == 48u);
    REQUIRE(banz::StepExecutor::compute_aligned_tpc_grid(49u) == 48u);

    const auto q_spec  = load_model_spec("qwen4_35b_a3b.json");
    const auto g_spec  = load_model_spec("glm53_flash.json");
    const auto q_graph = compile_graph(q_spec, ge::TurboMode::Tier1Synthetic2Layer, 1u, 32u);
    const auto g_graph = compile_graph(g_spec, ge::TurboMode::Tier1Synthetic2Layer, 4u, 32u);

    ge::MmeDescriptorCache mme_cache;
    ge::TpcKernelRegistry tpc_reg;
    ge::SramArena sram(0x0000001000000000ULL);

    banz::StepExecutor q_exec(q_graph, mme_cache, tpc_reg, sram);
    banz::StepExecutor g_exec(g_graph, mme_cache, tpc_reg, sram);

    for (uint32_t r : {25u, 26u, 36u, 37u, 48u, 49u, 73u}) {
        banz::StepRequest req{};
        req.decode_rows        = r;
        req.allow_dual_step_ab = false;

        const auto qt = q_exec.compile_step_plan(req);
        const auto gt = g_exec.compile_step_plan(req);
        REQUIRE(qt.ok && gt.ok);
        REQUIRE(qt.all_tpc_grids_aligned_24());
        REQUIRE(gt.all_tpc_grids_aligned_24());
        bool saw_folded_25 = false;
        for (const auto& op : qt.ops) {
            if (op.op_kind == banz::StepOpKind::TPC || op.op_kind == banz::StepOpKind::MTP_VERIFY) {
                REQUIRE(op.tpc_grid_x != 25u);
                REQUIRE(op.tpc_grid_x != 49u);
                if (r == 25u && op.tpc_raw_work_units == 25u && op.tpc_grid_x == 24u) {
                    saw_folded_25 = true;
                }
            }
        }
        if (r == 25u) {
            REQUIRE(saw_folded_25);
        }
    }

    // Verify disabling b2b_no_fence, rmw_residual, sram_ping_pong, and layer_timing.
    banz::StepExecConfig off_cfg{};
    off_cfg.enable_b2b_no_fence     = false;
    off_cfg.enable_mme_rmw_residual = false;
    off_cfg.enable_sram_ping_pong   = false;
    off_cfg.enable_layer_timing     = false;
    banz::StepExecutor off_exec(q_graph, mme_cache, tpc_reg, sram, off_cfg);
    banz::StepRequest req{};
    req.decode_rows = 9u;
    const auto tr = off_exec.execute_dry_run_step(req);
    REQUIRE(tr.ok);
    REQUIRE(tr.count_rmw_fused() == 0u);
    REQUIRE(tr.count_split_k_ops() == 0u);
    REQUIRE(tr.count_ops(banz::StepOpKind::EDMA_SRAM) == 0u);
    REQUIRE(tr.layer_elapsed_us.empty());
    for (const auto& op : tr.ops) {
        REQUIRE(!op.b2b_no_fence);
    }

    // Verify enabling HwFaultGated b2b_no_fence is rejected fail-closed.
    banz::StepExecConfig bad_b2b_cfg{};
    bad_b2b_cfg.enable_b2b_no_fence = true;
    banz::StepExecutor bad_b2b_exec(q_graph, mme_cache, tpc_reg, sram, bad_b2b_cfg);
    const auto bad_tr = bad_b2b_exec.compile_step_plan(req);
    REQUIRE(!bad_tr.ok);

    pass("Zero 25-WG TPC tail waves (25->24, 49->48) across R={25..73} & config toggle enforcement");
}

void test_roofline_summary_exact_math() {
    // 1) Memory-bound synthetic trace: exactly 100% of 2.45 TB/s and 50% of 865 TFLOPS in 1000 us.
    banz::StepExecTrace tr{};
    tr.ok                 = true;
    tr.active_layers      = 3u;
    tr.total_model_layers = 45u;
    tr.total_elapsed_us   = 1000.0;

    auto push_op = [&](int32_t layer, banz::StepOpKind kind, uint64_t bytes, double flops, double us) {
        banz::OpDispatchRecord r{};
        r.layer_idx     = layer;
        r.op_kind       = kind;
        r.est_hbm_bytes = bytes;
        r.est_flops     = flops;
        r.est_us        = us;
        r.elapsed_us    = us;
        tr.ops.push_back(r);
    };

    // Total bytes = 2.45e9 B over 1000 us -> 2.45 TB/s (100.0% of decode peak).
    // Total MME flops = 432.5e9 FLOP over 1000 us -> 432.5 TFLOPS (50.0% of FP8 peak).
    // Slowest layer = layer 2 (500 us).
    push_op(-1, banz::StepOpKind::TPC,  50000000ull,     1.0e9,  50.0);
    push_op( 0, banz::StepOpKind::MME, 600000000ull, 100.0e9, 200.0);
    push_op( 1, banz::StepOpKind::MME, 600000000ull, 100.0e9, 200.0);
    push_op( 2, banz::StepOpKind::MME,1150000000ull, 232.5e9, 500.0);
    push_op(-2, banz::StepOpKind::TPC,  50000000ull,     1.5e9,  50.0);

    const auto rf = banz::StepExecutor::compute_roofline_summary(tr);
    REQUIRE(rf.valid);
    REQUIRE(rf.total_hbm_bytes == 2450000000ull);
    REQUIRE_NEAR(rf.total_mme_flops, 432.5e9, 1e-3);
    REQUIRE_NEAR(rf.total_flops, 435.0e9, 1e-3);
    REQUIRE_NEAR(rf.effective_hbm_tbs, 2.45, 1e-9);
    REQUIRE_NEAR(rf.effective_mme_tflops, 432.5, 1e-9);
    REQUIRE_NEAR(rf.effective_total_tflops, 435.0, 1e-9);
    REQUIRE_NEAR(rf.pct_hbm_decode_peak, 100.0, 1e-9);
    REQUIRE_NEAR(rf.pct_mme_fp8_peak, 50.0, 1e-9);
    REQUIRE(rf.bottleneck_layer_idx == 2);
    REQUIRE_NEAR(rf.bottleneck_layer_us, 500.0, 1e-9);
    REQUIRE(rf.bottleneck_regime == "memory_bound");
    REQUIRE_NEAR(rf.extrapolation_factor, 15.0, 1e-9);
    // 100 us prologue+epilogue + 900 us * 15 = 13600 us
    REQUIRE_NEAR(rf.extrapolated_full_wall_us, 13600.0, 1e-6);
    REQUIRE(rf.per_layer.size() == 3u);
    REQUIRE_NEAR(rf.per_layer[2].effective_hbm_tbs, 2.30, 1e-9);
    REQUIRE_NEAR(rf.per_layer[2].effective_mme_tflops, 465.0, 1e-9);

    // Wall-time override halves throughput identically.
    const auto rf_half = banz::StepExecutor::compute_roofline_summary(tr, 2000.0);
    REQUIRE(rf_half.valid);
    REQUIRE_NEAR(rf_half.effective_hbm_tbs, 1.225, 1e-9);
    REQUIRE_NEAR(rf_half.effective_mme_tflops, 216.25, 1e-9);
    REQUIRE_NEAR(rf_half.pct_hbm_decode_peak, 50.0, 1e-9);
    REQUIRE_NEAR(rf_half.pct_mme_fp8_peak, 25.0, 1e-9);

    // 2) Compute-bound synthetic trace (80% FP8 MME vs 20% HBM).
    banz::StepExecTrace tc{};
    tc.active_layers = 1u;
    tc.total_model_layers = 1u;
    banz::OpDispatchRecord cm{};
    cm.layer_idx     = 0;
    cm.op_kind       = banz::StepOpKind::MME;
    cm.est_hbm_bytes = 490000000ull; // 0.49 TB/s = 20% of 2.45
    cm.est_flops     = 692.0e9;      // 692 TFLOPS = 80% of 865
    cm.elapsed_us    = 1000.0;
    tc.ops.push_back(cm);
    const auto rfc = banz::StepExecutor::compute_roofline_summary(tc);
    REQUIRE(rfc.valid);
    REQUIRE_NEAR(rfc.pct_hbm_decode_peak, 20.0, 1e-9);
    REQUIRE_NEAR(rfc.pct_mme_fp8_peak, 80.0, 1e-9);
    REQUIRE(rfc.bottleneck_regime == "compute_bound");

    // 3) Zero wall time fails cleanly.
    banz::StepExecTrace empty{};
    REQUIRE(!banz::StepExecutor::compute_roofline_summary(empty).valid);

    pass("StepExecutor compute_roofline_summary exact HBM TB/s, MME TFLOPS, peak %, bottleneck & extrapolation math");
}

void test_fail_closed_live_validation_and_abort_coordinator() {
    const auto spec  = load_model_spec("qwen4_35b_a3b.json");
    const auto graph = compile_graph(spec, ge::TurboMode::Tier1Synthetic2Layer, 1u, 16u);

    ge::MmeDescriptorCache mme_cache;
    ge::TpcKernelRegistry tpc_reg;
    ge::SramArena sram(0x0000001000000000ULL);
    ge::AbortCoordinator abort_coord;
    REQUIRE(abort_coord.init_in_process(0u));
    const uint64_t clean_epoch = abort_coord.current_epoch();

    banz::StepExecConfig cfg{};
    cfg.world_size = 1u;
    banz::StepExecutor exec(graph, mme_cache, tpc_reg, sram, cfg, nullptr, &abort_coord);

    banz::StepRequest req{};
    req.decode_rows          = 8u;
    req.enable_mtp_verify    = false; // canonical 25-kernel live readiness test
    req.expected_abort_epoch = clean_epoch;

    const auto plan = exec.compile_step_plan(req);
    REQUIRE(plan.ok);

    // 1) Empty buffers/cache/registry -> validate_live_readiness fails closed with clear errors.
    banz::LiveStepBuffers bufs{};
    std::vector<std::string> errs;
    REQUIRE(!exec.validate_live_readiness(plan, bufs, errs));
    REQUIRE(errs.size() >= 3u);

    // 2) Null DirectScalCard -> execute_live_step fails closed cleanly.
    const auto live_null = exec.execute_live_step(req, bufs);
    REQUIRE(!live_null.ok && !live_null.aborted && !live_null.dry_run);

    // 3) Closed (unopened) DirectScalCard -> fails closed without touching /dev/accel*!
    ge::DirectScalCard closed_card;
    exec.set_card(&closed_card);
    const auto live_closed = exec.execute_live_step(req, bufs);
    REQUIRE(!live_closed.ok && !live_closed.aborted);

    // 4) Populate all canonical + optional TPC kernels, all required MME templates, and all VAs -> ready!
    uint64_t k_va = 0x0000001800000000ULL;
    for (const char* kname : ge::kCanonicalTpcKernels) {
        ge::TpcKernelImage img{};
        img.name     = kname;
        img.raw_size = 256u;
        img.text_bytes.assign(256u, 0x90u);
        REQUIRE(tpc_reg.register_image(img, k_va));
        k_va += 512ull;
    }
    for (const char* kname : ge::kOptionalTpcKernels) {
        ge::TpcKernelImage img{};
        img.name     = kname;
        img.raw_size = 256u;
        img.text_bytes.assign(256u, 0x90u);
        REQUIRE(tpc_reg.register_image(img, k_va));
        k_va += 512ull;
    }
    uint64_t w_va = 0x0000002000000000ULL;
    for (const auto& op : plan.ops) {
        if (op.op_kind == banz::StepOpKind::MME) {
            ge::MmeDescriptorTemplate tmpl{};
            tmpl.key = op.mme_shape;
            mme_cache.insert(tmpl);
            const std::string key = (op.layer_idx >= 0)
                                        ? ("L" + std::to_string(op.layer_idx) + "." + op.op_name)
                                        : op.op_name;
            bufs.op_weight_vas[key] = w_va;
            w_va += 4096ull;
        }
    }
    bufs.act_in_va          = 0x0000003000000000ULL;
    bufs.act_out_va         = 0x0000003001000000ULL;
    bufs.residual_va        = 0x0000003002000000ULL;
    bufs.engram_host_dev_va = 0x0000004000000000ULL;
    bufs.engram_dst_hbm_va  = 0x0000003003000000ULL;

    // 4a) Every TPC kernel needs a binder before anything launches: no tpc_params_cb refuses, naming each kernel.
    REQUIRE(!exec.validate_live_readiness(plan, bufs, errs));
    const std::string unbound_head = "Unbound TPC kernel (set LiveStepBuffers::tpc_params_cb to a kernel binder): ";
    REQUIRE(!errs.empty() && std::all_of(errs.begin(), errs.end(), [&unbound_head](const std::string& e) {
        return e.rfind(unbound_head, 0) == 0u;
    }));
    bufs.tpc_params_cb = [](const banz::OpDispatchRecord&, ::ge::TpcLaunchParams&, std::string*) { return true; };

    REQUIRE(exec.validate_live_readiness(plan, bufs, errs));
    REQUIRE(errs.empty());

    // 5) Missing Engram VA fails closed immediately.
    bufs.engram_host_dev_va = 0ull;
    REQUIRE(!exec.validate_live_readiness(plan, bufs, errs));
    REQUIRE(!errs.empty());

    // 6) Tripped AbortCoordinator immediately aborts both dry-run and live dispatch!
    abort_coord.trigger_abort(2u, ge::kScalResetRequired, "SCAL_RESET_REQUIRED");
    const auto ab_dry = exec.execute_dry_run_step(req);
    REQUIRE(!ab_dry.ok && ab_dry.aborted);
    const auto ab_live = exec.execute_live_step(req, bufs);
    REQUIRE(!ab_live.ok && ab_live.aborted);

    // 7) Config world_size mismatch & rank out of bounds fail closed.
    banz::StepExecConfig bad_tp{};
    bad_tp.world_size = 4u; // graph is TP1
    banz::StepExecutor exec_bad_tp(graph, mme_cache, tpc_reg, sram, bad_tp);
    REQUIRE(!exec_bad_tp.compile_step_plan(req).ok);

    banz::StepExecConfig bad_rk{};
    bad_rk.world_size = 1u;
    bad_rk.rank       = 1u;
    banz::StepExecutor exec_bad_rk(graph, mme_cache, tpc_reg, sram, bad_rk);
    REQUIRE(!exec_bad_rk.compile_step_plan(req).ok);

    // 8) Zero total rows fails closed.
    banz::StepRequest zero_req{};
    REQUIRE(!exec.compile_step_plan(zero_req).ok);

    pass("StepExecutor fail-closed live preflight, missing buffers/kernels/shapes & AbortCoordinator epoch gate");
}

// Builds a minimal valid ELF64 relocatable `.o` containing `.text` and `.tpc_metadata`
// (version=0x14, specialFunctionUsed=small_vlm) for CPU-only `reload_from_dir` verification.
std::vector<uint8_t> make_synthetic_tpc_elf64(const std::vector<uint8_t>& text_payload,
                                              bool small_vlm) {
    #pragma pack(push, 1)
    struct Ehdr64 {
        uint8_t  e_ident[16];
        uint16_t e_type;
        uint16_t e_machine;
        uint32_t e_version;
        uint64_t e_entry;
        uint64_t e_phoff;
        uint64_t e_shoff;
        uint32_t e_flags;
        uint16_t e_ehsize;
        uint16_t e_phentsize;
        uint16_t e_phnum;
        uint16_t e_shentsize;
        uint16_t e_shnum;
        uint16_t e_shstrndx;
    };
    struct Shdr64 {
        uint32_t sh_name;
        uint32_t sh_type;
        uint64_t sh_flags;
        uint64_t sh_addr;
        uint64_t sh_offset;
        uint64_t sh_size;
        uint32_t sh_link;
        uint32_t sh_info;
        uint64_t sh_addralign;
        uint64_t sh_entsize;
    };
    #pragma pack(pop)

    const char shstr[] = "\0.shstrtab\0.text\0.tpc_metadata\0";
    const uint32_t off_shstr_name = 1u;
    const uint32_t off_text_name  = 11u;
    const uint32_t off_meta_name  = 17u;
    const size_t shstr_sz = sizeof(shstr);

    uint8_t meta[8] = {0x14u, 0x00u, 0x00u, 0x00u, static_cast<uint8_t>(small_vlm ? 1u : 0u), 0u, 0u, 0u};

    const uint64_t text_off  = sizeof(Ehdr64);
    const uint64_t meta_off  = text_off + text_payload.size();
    const uint64_t shstr_off = meta_off + sizeof(meta);
    const uint64_t shdr_off  = shstr_off + shstr_sz;

    std::vector<uint8_t> out(static_cast<size_t>(shdr_off + 4u * sizeof(Shdr64)), 0u);
    Ehdr64 eh{};
    eh.e_ident[0] = 0x7Fu;
    eh.e_ident[1] = 'E';
    eh.e_ident[2] = 'L';
    eh.e_ident[3] = 'F';
    eh.e_ident[4] = 2u; // ELF64
    eh.e_ident[5] = 1u; // little-endian
    eh.e_ident[6] = 1u;
    eh.e_type     = 1u; // ET_REL
    eh.e_machine  = 0x101u;
    eh.e_version  = 1u;
    eh.e_shoff    = shdr_off;
    eh.e_ehsize   = sizeof(Ehdr64);
    eh.e_shentsize = sizeof(Shdr64);
    eh.e_shnum    = 4u;
    eh.e_shstrndx = 3u;
    std::memcpy(out.data(), &eh, sizeof(eh));
    std::memcpy(out.data() + text_off, text_payload.data(), text_payload.size());
    std::memcpy(out.data() + meta_off, meta, sizeof(meta));
    std::memcpy(out.data() + shstr_off, shstr, shstr_sz);

    Shdr64 sh[4]{};
    sh[1].sh_name   = off_text_name;
    sh[1].sh_type   = 1u;
    sh[1].sh_offset = text_off;
    sh[1].sh_size   = text_payload.size();
    sh[2].sh_name   = off_meta_name;
    sh[2].sh_type   = 1u;
    sh[2].sh_offset = meta_off;
    sh[2].sh_size   = sizeof(meta);
    sh[3].sh_name   = off_shstr_name;
    sh[3].sh_type   = 3u;
    sh[3].sh_offset = shstr_off;
    sh[3].sh_size   = shstr_sz;
    std::memcpy(out.data() + shdr_off, sh, sizeof(sh));
    return out;
}

void test_repass_a_c_r1_r2_code_hash_icache_and_hotswap_guards() {
    // 1) EDMA SRAM ping-pong MUST default OFF (`kEdmaPingPongSiliconValidated == false`)
    //    in BOTH `TurboTuneParams` and `StepExecConfig`, and `validate_live_readiness` refuses `true`!
    REQUIRE(!ge::kEdmaPingPongSiliconValidated);
    ge::TurboTuneParams default_tune{};
    REQUIRE(!default_tune.enable_edma_sram_ping_pong);
    REQUIRE(!default_tune.b2b_exec_with_no_fence);
    REQUIRE(ge::AutoTuneSweepSpec{}.b2b_no_fence_candidates == std::vector<bool>{false});
    banz::StepExecConfig default_exec_cfg{};
    REQUIRE(!default_exec_cfg.enable_sram_ping_pong);
    REQUIRE(default_exec_cfg.use_prepared_launches);

    const auto spec  = load_model_spec("qwen4_35b_a3b.json");
    const auto graph = compile_graph(spec, ge::TurboMode::Tier1Synthetic2Layer, 1u, 16u);
    REQUIRE(graph.verification().sram.ping_pong_bytes == 0ull);
    // Live SRAM window size propagation into `LayerGraph::compile`.
    {
        auto unsafe = ge::CompileOptions::for_cpu_dry_run(1u, 0u);
        unsafe.tune.b2b_exec_with_no_fence = true;
        ge::LayerGraph rejected{};
        ge::CompileVerificationReport rep{};
        REQUIRE(!ge::LayerGraph::compile(spec, unsafe, rejected, &rep));
        REQUIRE(!rep.ok && !rep.errors.empty());
        REQUIRE(rep.errors.front().find("b2b_exec_with_no_fence") != std::string::npos);
    }
    {
        ge::CompileOptions custom_sram = ge::CompileOptions::for_cpu_dry_run(1u, 0u);
        custom_sram.mode            = ge::TurboMode::Tier1Synthetic2Layer;
        custom_sram.sram_size_bytes = 40ULL * 1024ULL * 1024ULL;
        ge::LayerGraph g_small{};
        ge::CompileVerificationReport rep{};
        REQUIRE(ge::LayerGraph::compile(spec, custom_sram, g_small, &rep) && rep.ok);
        REQUIRE(rep.sram.total_sram_bytes == 40ULL * 1024ULL * 1024ULL);
        REQUIRE(rep.sram.usable_sram_bytes == (40ULL * 1024ULL * 1024ULL) - ge::kSramReservedBottom);
    }

    ge::MmeDescriptorCache mme_cache;
    ge::TpcKernelRegistry tpc_reg;
    ge::SramArena sram(0x1000FFFFFD000000ULL);
    ge::AbortCoordinator ac;
    REQUIRE(ac.init_in_process(0u));
    ge::DirectScalCard card;

    banz::StepExecConfig pp_on_cfg{};
    pp_on_cfg.world_size            = 1u;
    pp_on_cfg.enable_sram_ping_pong = true;
    banz::StepExecutor pp_exec(graph, mme_cache, tpc_reg, sram, pp_on_cfg, &card, &ac);
    // StepExecutor attaches `AbortCoordinator` onto `DirectScalCard`.
    REQUIRE(card.abort_coordinator() == &ac);

    banz::StepRequest req{};
    req.decode_rows       = 4u;
    req.enable_mtp_verify = false;
    const auto pp_plan = pp_exec.compile_step_plan(req);
    REQUIRE(pp_plan.ok);
    REQUIRE(pp_plan.count_ops(banz::StepOpKind::EDMA_SRAM) >= 1u);
    banz::LiveStepBuffers dummy_bufs{};
    std::vector<std::string> errs;
    REQUIRE(!pp_exec.validate_live_readiness(pp_plan, dummy_bufs, errs));
    bool saw_edma_gate_err = false;
    for (const auto& e : errs) {
        if (e.find("kEdmaPingPongSiliconValidated") != std::string::npos) {
            saw_edma_gate_err = true;
        }
    }
    REQUIRE(saw_edma_gate_err);

    // 2) + code_hash mismatch rejection + cold/warm TPC static ECB selection + R4!
    ge::PreparedLaunch pl_tpc{};
    pl_tpc.exec_dev_va             = 0x0000005000001000ULL;
    pl_tpc.dyn_core_addr           = 0x00002000u;
    pl_tpc.static_chunks           = 1u; // cold (TPC_CMD = 0x0F)
    pl_tpc.warm_static_chunks      = 2u; // warm (TPC_CMD = 0x0E)
    pl_tpc.image_bytes             = 2048u;
    pl_tpc.engine_group            = ge::kScalGroupTpc;
    pl_tpc.has_cold_icache_variant = true;
    pl_tpc.kernel_epoch            = card.kernel_epoch();
    pl_tpc.code_hash               = 0x123456789ABCDEF0ULL;
    pl_tpc.tpc_kernel_va           = 0x0000006000000000ULL;

    std::string err;
    ge::CommandStreamBuilder ccb_bad_hash;
    REQUIRE(!card.enqueue_prepared(ccb_bad_hash, pl_tpc, &err, 0xDEADBEEF00000001ULL));
    REQUIRE(err.find("code_hash mismatch") != std::string::npos);

    // First (cold) enqueue: emits UPDATE_RECIPE_BASE_V2 + DISPATCH_ECB_V3 with static_chunks=1,
    // and updates `last_recipe_base0_tpc` and `last_tpc_isa_va`.
    ge::CommandStreamBuilder ccb_cold;
    REQUIRE(card.enqueue_prepared(ccb_cold, pl_tpc, &err, pl_tpc.code_hash));
    REQUIRE(card.last_recipe_base0_tpc() == pl_tpc.exec_dev_va);
    REQUIRE(card.last_tpc_isa_va() == pl_tpc.tpc_kernel_va);
    REQUIRE(ccb_cold.size() == 32u + 12u); // 32B UPDATE_RECIPE_BASE_V2 + 12B DISPATCH_ECB_V3
    ge::SchedCmdDispatchComputeEcbV3 cold_cmd{};
    std::memcpy(&cold_cmd, ccb_cold.bytes().data() + 32u, sizeof(cold_cmd));
    REQUIRE(cold_cmd.static_ecb_list_offset == 1u);

    // Second (warm) enqueue of same VA & kernel VA: skips UPDATE_RECIPE_BASE_V2 AND picks warm_static_chunks=2!
    ge::CommandStreamBuilder ccb_warm;
    REQUIRE(card.enqueue_prepared(ccb_warm, pl_tpc, &err, pl_tpc.code_hash));
    REQUIRE(ccb_warm.size() == 12u);
    ge::SchedCmdDispatchComputeEcbV3 warm_cmd{};
    std::memcpy(&warm_cmd, ccb_warm.bytes().data(), sizeof(warm_cmd));
    REQUIRE(warm_cmd.static_ecb_list_offset == 2u);

    // MME enqueue updates `last_recipe_base0_mme()` independently.
    ge::PreparedLaunch pl_mme{};
    pl_mme.exec_dev_va  = 0x0000005000009000ULL;
    pl_mme.dyn_core_addr = 0x00004000u;
    pl_mme.static_chunks = 1u;
    pl_mme.image_bytes   = 2048u;
    pl_mme.engine_group  = ge::kScalGroupMme;
    pl_mme.kernel_epoch  = card.kernel_epoch();
    pl_mme.code_hash     = 0xCAFEBABE11223344ULL;
    ge::CommandStreamBuilder ccb_mme;
    REQUIRE(card.enqueue_prepared(ccb_mme, pl_mme, &err, pl_mme.code_hash));
    REQUIRE(card.last_recipe_base0_mme() == pl_mme.exec_dev_va);

    // Warm-only TPC image (`has_cold_icache_variant = false`) rejected when cold (different kernel VA)!
    ge::PreparedLaunch pl_warm_only = pl_tpc;
    pl_warm_only.has_cold_icache_variant = false;
    pl_warm_only.tpc_kernel_va           = 0x0000006000004000ULL;
    ge::CommandStreamBuilder ccb_wo;
    REQUIRE(!card.enqueue_prepared(ccb_wo, pl_warm_only, &err));
    REQUIRE(err.find("cold") != std::string::npos);

    // 3) Hot-swap guard: `TpcKernelRegistry::reload_from_dir(..., &card)` stamps FNV-1a `code_hash`,
    //    parses `.tpc_metadata` `small_vlm`, AND calls `card.invalidate_tpc_icache()` bumping `kernel_epoch`!
    const uint64_t epoch_before = card.kernel_epoch();
    std::filesystem::path scratch_dir;
    if (const char* env_tmp = std::getenv("BANZ_TEST_SCRATCH_DIR");
        env_tmp != nullptr && env_tmp[0] != '\0') {
        scratch_dir = std::filesystem::path(env_tmp) / "w6_elf_hotswap";
    } else {
        scratch_dir = std::filesystem::current_path() / "w6_elf_hotswap";
    }
    std::error_code ec;
    std::filesystem::create_directories(scratch_dir, ec);
    const auto elf_path = scratch_dir / "rms_norm_bf16.o";
    const auto write_elf = [&](const std::vector<uint8_t>& text, bool svlm) {
        const auto bytes = make_synthetic_tpc_elf64(text, svlm);
        std::ofstream ofs(elf_path, std::ios::binary | std::ios::trunc);
        REQUIRE(ofs.good());
        ofs.write(reinterpret_cast<const char*>(bytes.data()),
                  static_cast<std::streamsize>(bytes.size()));
        REQUIRE(ofs.good());
    };
    write_elf({0x01u, 0x02u, 0x03u, 0x04u}, /*svlm=*/false);
    size_t reloaded = 0u;
    REQUIRE(tpc_reg.reload_from_dir(
        scratch_dir.string(), {"rms_norm_bf16"}, 0x0000001800000000ULL, &reloaded, &err, &card));
    REQUIRE(reloaded == 1u);
    REQUIRE(card.kernel_epoch() == epoch_before + 1ull);
    REQUIRE(card.last_tpc_isa_va() == 0ull);
    const auto* slot1 = tpc_reg.find("rms_norm_bf16");
    REQUIRE(slot1 != nullptr && slot1->loaded && slot1->code_hash != 0ull);
    REQUIRE(slot1->code_hash == slot1->fnv1a_hash);
    REQUIRE(slot1->code_hash == ge::TpcKernelRegistry::compute_code_hash(slot1->image));
    REQUIRE(!slot1->image.small_vlm);
    const uint64_t hash1 = slot1->code_hash;

    // Stale PreparedLaunch from `epoch_before` is now rejected!
    ge::CommandStreamBuilder ccb_stale;
    REQUIRE(!card.enqueue_prepared(ccb_stale, pl_tpc, &err));
    REQUIRE(err.find("kernel_epoch") != std::string::npos);

    // Reload changed bytes with `small_vlm=true` -> hash changes, `small_vlm=true`, epoch bumps again!
    write_elf({0x0Au, 0x0Bu, 0x0Cu, 0x0Du}, /*svlm=*/true);
    REQUIRE(tpc_reg.reload_from_dir(
        scratch_dir.string(), {"rms_norm_bf16"}, 0x0000001800000000ULL, &reloaded, &err, &card));
    REQUIRE(card.kernel_epoch() == epoch_before + 2ull);
    const auto* slot2 = tpc_reg.find("rms_norm_bf16");
    REQUIRE(slot2 != nullptr && slot2->code_hash != hash1 && slot2->image.small_vlm);
    std::filesystem::remove_all(scratch_dir, ec);

    // 4) stale owning `scal_` handle skipped safely in `free_prepared_launch`,
    //    and `mark_poisoned()` fails closed cleanly.
    ge::PreparedLaunch foreign{};
    foreign.hbm_scal_buf      = reinterpret_cast<void*>(0x1234u);
    foreign.owner_scal        = reinterpret_cast<void*>(0x5678u);
    foreign.owner_instance_id = 999999ull;
    foreign.exec_dev_va       = 0x000000500000A000ULL;
    foreign.image_bytes       = 512u;
    foreign.kernel_epoch      = card.kernel_epoch();
    ge::CommandStreamBuilder ccb_foreign;
    REQUIRE(!card.enqueue_prepared(ccb_foreign, foreign, &err));
    card.free_prepared_launch(foreign);
    REQUIRE(!foreign.valid());

    card.mark_poisoned();
    REQUIRE(card.poisoned());
    pl_tpc.kernel_epoch = card.kernel_epoch();
    ge::CommandStreamBuilder ccb_poison;
    REQUIRE(!card.enqueue_prepared(ccb_poison, pl_tpc, &err));
    REQUIRE(err.find("poisoned") != std::string::npos);

    // 5) Track C R3: `DirectScalRuntime::submit_step_v2` rejects `io.num_seqs`/`io.num_tokens` mismatch!
    GeEngineConfig rt_cfg{};
    rt_cfg.world_size       = 1u;
    rt_cfg.rank             = 0u;
    rt_cfg.max_batch_seqs   = 8u;
    rt_cfg.max_draft_k      = 3u;
    rt_cfg.kv_block_tokens  = 128u;
    rt_cfg.kv_hbm_blocks    = 16u;
    rt_cfg.kv_host_blocks   = 16u;
    rt_cfg.dry_run_cpu_only = 1u;
    ge::DirectScalRuntime rt(rt_cfg);
    REQUIRE(rt.init() == GE_OK);
    int32_t in_ids[2] = {10, 20};
    int32_t pos[2]    = {0, 1};
    uint32_t qsl[2]   = {0u, 2u};
    uint32_t clen[1]  = {2u};
    int32_t out_t[4]  = {-1, -1, -1, -1};
    uint32_t out_a[1] = {0u};
    GeStepBatch sb{};
    sb.step_id              = 1u;
    sb.num_prefill_prompts  = 1u;
    sb.total_prefill_tokens = 2u;
    GeTokenIo bad_io{};
    bad_io.input_ids       = in_ids;
    bad_io.positions       = pos;
    bad_io.query_start_loc = qsl;
    bad_io.context_lens    = clen;
    bad_io.out_token_ids   = out_t;
    bad_io.out_accepted    = out_a;
    bad_io.num_tokens      = 2u;
    bad_io.num_seqs        = 2u; // mismatch vs 0 + 1
    GeStepResult sr{};
    REQUIRE(rt.submit_step_v2(sb, bad_io, sr) == GE_ERR_INVALID_ARG);
    bad_io.num_seqs = 1u;
    REQUIRE(rt.submit_step_v2(sb, bad_io, sr) == GE_OK);
    REQUIRE(out_a[0] == 1u && out_t[0] >= 1);

    pass("Re-Pass A/C guards: R1 base+ISA tracking, warm/cold TPC ECB, R2 ping-pong default OFF, R4/R5, code_hash, hot-swap epoch, R3 v2 counts");
}

} // namespace

int main(int argc, char** argv) {
    g_models_dir = resolve_models_dir(argc, argv);
    std::printf("=== Banz F1 StepExecutor + HybridAllReduce CPU Test Suite ===\n");
    std::printf("Models dir: %s\n", g_models_dir.c_str());

    test_hybrid_ar_tp1_bypass_and_validation();
    test_hybrid_ar_threshold_512k_vs_513k_and_metadata();
    test_hybrid_ar_rank_slice_partition_coverage();
    test_hybrid_ar_parallel_bf16_bit_exact_parity();
    test_hybrid_ar_nan_inf_and_tail_safety();
    test_step_executor_qwen4_tier1_and_full_decode();
    test_step_executor_qwen4_prefill_piggyback_and_dual_ab();
    test_step_executor_glm53_tier1_and_full_decode();
    test_step_executor_glm53_prefill_piggyback_and_dual_ab();
    test_bind_tpc_launch_keeps_exact_binder_grids();
    test_zero_25wg_tpc_tail_waves_and_config_toggles();
    test_roofline_summary_exact_math();
    test_fail_closed_live_validation_and_abort_coordinator();
    test_repass_a_c_r1_r2_code_hash_icache_and_hotswap_guards();

    std::printf("=== ALL %d/13 TESTS PASSED (0 FAILURES) ===\n", g_tests_passed);
    return 0;
}
