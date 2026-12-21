// SPDX-License-Identifier: Apache-2.0
// Standalone CPU unit & parity test suite for the DeepSeek V4.1 1214 1-Layer Unbroken-Chain
// Direct-SCAL MTP Drafter (`tools/banz_dsv41_direct_mtp.hpp`):
//   1. Environment controls (`BANZ_DSV41_DIRECT_MTP`, `BANZ_DSV41_DIRECT_MTP_MAX_ROWS`) and
//      supported bucket routing (`{1, 2, 4, 5, 6, 8, 16, 24}`).
//   2. Fail-closed safety (`return false`, empty `err`) when disabled, unsupported bucket,
//      `world != 4`, missing weight/ELF VA, FP8 MLA template, or unsupported topology.
//   3. Strict `<= 47 MiB` SRAM layout math (256B-aligned, 0 overlaps across all 8 buckets).
//   4. Host-ECB in-place patching: 0 byte diffs vs freshly compiled chains across K = 5
//      autoregressive steps (preserving MME `delta_b`), and `< 1 us/step` patch timing.
//   5. Full 4-rank concurrent mock execution verifying `host_breaks == 0`, exact 1-layer op/ABI
//      counts, BF16 MLA invariant (`MME_ATTN_FP8=0`), Fast-AR (`R <= 8`) vs RoCE (`R >= 16`),
//      and exact cross-shard autoregressive draft token & hidden-tap handoff across K = 5 steps.

#include "../../tools/banz_dsv41_direct_mtp.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <thread>
#include <vector>

namespace {

int g_passed = 0;
int g_failed = 0;

#define CHECK(cond, msg)                                                                           \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));                 \
            ++g_failed;                                                                            \
            return;                                                                                \
        }                                                                                          \
    } while (0)

#define RUN_TEST(fn)                                                                               \
    do {                                                                                           \
        const int before_fail = g_failed;                                                          \
        fn();                                                                                      \
        if (g_failed == before_fail) {                                                             \
            ++g_passed;                                                                            \
            std::printf("PASS: %s\n", #fn);                                                        \
        }                                                                                          \
    } while (0)

using namespace banz::dsv41;
using namespace banz::dsv41::direct_mtp;

void set_test_env(const char* name, const char* value) {
#if defined(_WIN32)
    _putenv_s(name, value != nullptr ? value : "");
#else
    if (value == nullptr) {
        unsetenv(name);
    } else {
        setenv(name, value, 1);
    }
#endif
}

DirectMtpKernelBank make_synthetic_mtp_kernels() {
    DirectMtpKernelBank kb{};
    uint64_t va = 0x0000100030000000ULL;
    auto next_k = [&](bool small_vlm) {
        DirectDecodeKernelEntry e{};
        e.hbm_va    = va;
        e.code_hash = va ^ 0x5A5A5A5AA5A5A5A5ULL;
        e.small_vlm = small_vlm;
        va += 0x10000ULL;
        return e;
    };
    kb.embedding_lookup_bf16 = next_k(true);
    kb.hc_norm_q32_bf16      = next_k(false);
    kb.hc_fused_fp8          = next_k(false);
    kb.attn_glue_bf16        = next_k(true);
    kb.dq_pcie_send_bf16     = next_k(true);
    kb.mla_pv_oq_bf16        = next_k(true);
    kb.bf16_to_f8_row        = next_k(true);
    kb.shared_mid_f8         = next_k(true);
    kb.argmax_part_f32       = next_k(true);
    kb.argmax_finish_i32     = next_k(true);
    kb.router_f32            = next_k(false);
    kb.route_rmw_i32         = next_k(true);
    return kb;
}

::ge::MmeDescriptorTemplate make_mtp_mme_tmpl(uint32_t m, uint32_t k, uint32_t n,
                                              ::ge::MmeDType dt,
                                              ::ge::MmeDType out_dt = ::ge::MmeDType::BF16,
                                              int64_t delta_b = 0LL) {
    ::ge::MmeDescriptorTemplate t{};
    t.key.m         = m;
    t.key.k         = k;
    t.key.n         = n;
    t.key.dtype     = dt;
    t.key.out_dtype = out_dt;
    t.delta_b       = delta_b;
    t.dwords.fill(0x24680000u | (m & 0xFFFFu));
    return t;
}

DirectMtpMmeBank make_synthetic_mtp_mme(uint32_t rows, const DirectMtpDims& d = DirectMtpDims{}) {
    DirectMtpMmeBank mb{};
    mb.eh_proj          = make_mtp_mme_tmpl(rows, 2u * d.hidden_size, d.hidden_size, ::ge::MmeDType::FP8_143);
    mb.qkv_a            = make_mtp_mme_tmpl(rows, d.hidden_size, d.qa_kv_dim, ::ge::MmeDType::FP8_143);
    mb.q_b              = make_mtp_mme_tmpl(rows, d.q_lora_rank, d.qb_dim, ::ge::MmeDType::FP8_143);
    // Strictly BF16 per BANZ_DSV41_MME_ATTN_FP8=0; non-zero delta_b tests MME addend preservation.
    mb.mla_qk_w256_bf16 = make_mtp_mme_tmpl(rows * d.num_local_heads, d.head_dim, d.window_buf_cap,
                                            ::ge::MmeDType::BF16, ::ge::MmeDType::BF16, 4096LL);
    mb.mla_pv_w256_bf16 = make_mtp_mme_tmpl(rows * d.num_local_heads, d.window_buf_cap, d.head_dim,
                                            ::ge::MmeDType::BF16, ::ge::MmeDType::FP32, 8192LL);
    mb.o_a              = make_mtp_mme_tmpl(rows, d.o_group_in, d.o_lora_rank, ::ge::MmeDType::FP8_143);
    mb.o_b              = make_mtp_mme_tmpl(rows, d.wob_in, d.hidden_size, ::ge::MmeDType::FP8_143);
    mb.shared_up        = make_mtp_mme_tmpl(rows, d.hidden_size, 2u * d.shared_inter, ::ge::MmeDType::FP8_143);
    mb.shared_down      = make_mtp_mme_tmpl(rows, d.shared_inter, d.hidden_size, ::ge::MmeDType::FP8_143);
    mb.lm_head_bf16     = make_mtp_mme_tmpl(rows, d.hidden_size, d.vocab_local(),
                                            ::ge::MmeDType::BF16, ::ge::MmeDType::FP32);
    mb.router_bf16      = make_mtp_mme_tmpl(rows, d.hidden_size, d.num_routed_experts,
                                            ::ge::MmeDType::BF16, ::ge::MmeDType::FP32);
    return mb;
}

DirectMtpLayerWeights make_synthetic_mtp_weights() {
    DirectMtpLayerWeights w{};
    uint64_t va = 0x0000100200000000ULL;
    auto alloc = [&]() {
        const uint64_t cur = va;
        va += 0x100000ULL;
        return cur;
    };
    w.embed_table_va   = alloc();
    w.enorm_va         = alloc();
    w.hnorm_va         = alloc();
    w.eh_proj_w_va     = alloc();
    w.eh_proj_s_va     = alloc();
    w.attn_norm_va     = alloc();
    w.q_norm_va        = alloc();
    w.kv_norm_va       = alloc();
    w.attn_sink_va     = alloc();
    w.qkv_a_w_va       = alloc();
    w.qkv_a_s_va       = alloc();
    w.q_b_w_va         = alloc();
    w.q_b_s_va         = alloc();
    w.o_a_w_va         = alloc();
    w.o_a_s_va         = alloc();
    w.o_b_w_va         = alloc();
    w.o_b_s_va         = alloc();
    w.ffn_norm_va      = alloc();
    w.shared_up_w_va   = alloc();
    w.shared_up_s_va   = alloc();
    w.shared_down_w_va = alloc();
    w.shared_down_s_va = alloc();
    w.gate_weight_va   = alloc();
    w.gate_bias_va     = alloc();
    w.final_norm_va    = alloc();
    w.lm_head_w_va     = alloc();
    w.kv_ring          = 128u;
    w.kv_slots         = 1u;
    return w;
}

DirectMtpWorkspaceVas make_synthetic_mtp_workspace() {
    DirectMtpWorkspaceVas ws{};
    uint64_t va = 0x0000100900000000ULL;
    auto alloc = [&]() {
        const uint64_t cur = va;
        va += 0x100000ULL;
        return cur;
    };
    ws.x_res_va          = alloc();
    ws.pre_mix_va        = alloc();
    ws.one_post_va       = alloc();
    ws.id_comb_va        = alloc();
    ws.hc_ms_va          = alloc();
    ws.row_slots_va      = alloc();
    ws.rope_base_tab_va  = alloc();
    ws.win_mask_base_va  = alloc();
    ws.win_mask_stride   = 4096ULL;
    ws.sig_scratch_va    = alloc();
    ws.comm_tx_hbm_va    = alloc();
    ws.comm_rx_hbm_va    = alloc();
    for (uint32_t k = 0u; k < kDirectMtpMaxDraftSteps; ++k) {
        ws.draft_tap_slots_va[k] = alloc();
    }
    ws.topk_idx_va       = alloc();
    ws.topk_w_va         = alloc();
    ws.rmw_meta_va       = alloc();
    ws.rmw_w_va          = alloc();
    ws.dev_route_meta_va = alloc();
    ws.host_n_used_va    = alloc();
    return ws;
}

bool verify_mtp_chain_ops_abi(const std::vector<::ge::ChainOpSpec>& ops,
                              const DirectMtpKernelBank& kb) {
    auto check_abi = [&](uint64_t kva, size_t nt, size_t ns) -> bool {
        if (kva == kb.embedding_lookup_bf16.hbm_va) return nt == 3u && ns == 4u;
        if (kva == kb.hc_norm_q32_bf16.hbm_va)      return nt == 5u && ns == 2u;
        if (kva == kb.hc_fused_fp8.hbm_va)          return nt == 10u && ns == 5u;
        if (kva == kb.attn_glue_bf16.hbm_va)        return nt == 13u && ns == 4u;
        if (kva == kb.dq_pcie_send_bf16.hbm_va)     return nt == 8u && ns == 5u;
        if (kva == kb.mla_pv_oq_bf16.hbm_va)        return nt == 9u && ns == 2u;
        if (kva == kb.bf16_to_f8_row.hbm_va)        return nt == 4u && ns == 3u;
        if (kva == kb.shared_mid_f8.hbm_va)         return nt == 5u && ns == 4u;
        if (kva == kb.argmax_part_f32.hbm_va)       return nt == 4u && ns == 3u;
        if (kva == kb.argmax_finish_i32.hbm_va)     return nt == 4u && ns == 1u;
        if (kva == kb.router_f32.hbm_va)            return nt == 6u && ns == 5u;
        if (kva == kb.route_rmw_i32.hbm_va)         return nt == 8u && ns == 6u;
        return false;
    };
    for (const auto& op : ops) {
        if ((op.flags & ::ge::kChainOpExplicitSobSlots) == 0u) return false;
        if ((op.wait_sob_mask & ~0x00FFFFFFu) != 0u) return false;
        if (op.engine_group == ::ge::kScalGroupTpc) {
            if (op.signal_after && op.signal_sob_slot >= ::ge::ChainSyncConfig::kNumTpcSobs) return false;
            if (op.tpc.kernel_text_hbm_va == 0ULL || op.tpc.tensors.empty() || op.tpc.tensors.size() > 16u) return false;
            if (!check_abi(op.tpc.kernel_text_hbm_va, op.tpc.tensors.size(), op.tpc.srfs.size())) return false;
        } else if (op.engine_group == ::ge::kScalGroupMme) {
            if (op.signal_after && op.signal_sob_slot >= ::ge::ChainSyncConfig::kNumMmeSobs) return false;
            if (op.mme_tmpl == nullptr) return false;
        } else {
            return false;
        }
    }
    return true;
}

void replace_mtp_sentinels(std::vector<::ge::ChainOpSpec>& ops, const MtpEcbPatchValues& vals) {
    auto patch_va = [&](uint64_t& va) {
        MtpEcbPatchTag tag = MtpEcbPatchTag::kNone;
        int64_t addend     = 0LL;
        if (detail_mtp_ecb::match_va_sentinel(va, tag, addend)) {
            const size_t idx = static_cast<size_t>(tag);
            if (idx < MtpEcbPatchValues::kN && vals.has[idx]) {
                va = static_cast<uint64_t>(static_cast<int64_t>(vals.va[idx]) + addend);
            }
        }
    };
    for (auto& op : ops) {
        if (op.engine_group == ::ge::kScalGroupTpc) {
            for (auto& t : op.tpc.tensors) {
                uint64_t va = static_cast<uint64_t>(t.base_addr_low) |
                              (static_cast<uint64_t>(t.base_addr_high) << 32u);
                patch_va(va);
                t.base_addr_low  = static_cast<uint32_t>(va & 0xFFFFFFFFULL);
                t.base_addr_high = static_cast<uint32_t>(va >> 32u);
            }
            for (auto& s : op.tpc.srfs) {
                MtpEcbPatchTag tag = MtpEcbPatchTag::kNone;
                if (detail_mtp_ecb::match_srf_sentinel(s, tag)) {
                    const size_t idx = static_cast<size_t>(tag);
                    if (idx < MtpEcbPatchValues::kN && vals.has[idx]) s = vals.srf[idx];
                }
            }
        } else if (op.engine_group == ::ge::kScalGroupMme) {
            patch_va(op.mme_addr_a);
            patch_va(op.mme_addr_b);
            patch_va(op.mme_addr_c);
            patch_va(op.mme_addr_cout1);
        }
    }
}

// ============================================================================
// Test 1: Env Controls & Bucket Gating
// ============================================================================

void test_env_and_bucket_controls() {
    set_test_env("BANZ_DSV41_DIRECT_MTP", nullptr);
    set_test_env("BANZ_DSV41_DIRECT_MTP_MAX_ROWS", nullptr);

    CHECK(!direct_mtp_on(), "BANZ_DSV41_DIRECT_MTP must default OFF");
    CHECK(direct_mtp_max_rows() == 24u, "BANZ_DSV41_DIRECT_MTP_MAX_ROWS must default to 24");

    set_test_env("BANZ_DSV41_DIRECT_MTP", "0");
    CHECK(!direct_mtp_on(), "BANZ_DSV41_DIRECT_MTP=0 must stay OFF");
    set_test_env("BANZ_DSV41_DIRECT_MTP", "true");
    CHECK(!direct_mtp_on(), "BANZ_DSV41_DIRECT_MTP requires strict '1'");
    set_test_env("BANZ_DSV41_DIRECT_MTP", "1");
    CHECK(direct_mtp_on(), "BANZ_DSV41_DIRECT_MTP=1 must enable");

    set_test_env("BANZ_DSV41_DIRECT_MTP_MAX_ROWS", "0");
    CHECK(direct_mtp_max_rows() == 1u, "max_rows=0 must clamp to 1");
    set_test_env("BANZ_DSV41_DIRECT_MTP_MAX_ROWS", "99");
    CHECK(direct_mtp_max_rows() == 24u, "max_rows=99 must clamp to 24");
    set_test_env("BANZ_DSV41_DIRECT_MTP_MAX_ROWS", "8");
    CHECK(direct_mtp_max_rows() == 8u, "max_rows=8 must parse cleanly");
    set_test_env("BANZ_DSV41_DIRECT_MTP_MAX_ROWS", "-5");
    CHECK(direct_mtp_max_rows() == 24u, "negative max_rows must fall back to default 24");
    set_test_env("BANZ_DSV41_DIRECT_MTP_MAX_ROWS", "16xyz");
    CHECK(direct_mtp_max_rows() == 24u, "trailing garbage must fall back to default 24");

    const DirectMtpConfig cfg = DirectMtpConfig::from_env();
    CHECK(cfg.enabled && cfg.max_rows == 24u, "DirectMtpConfig::from_env mismatch");

    // Exact 8 supported buckets: {1, 2, 4, 5, 6, 8, 16, 24}
    for (uint32_t b : kDirectMtpSupportedBuckets) {
        CHECK(is_direct_mtp_bucket(b, 24u), "Expected supported MTP bucket");
        CHECK(direct_mtp_uses_fast_ar(b) == (b <= 8u), "Fast-AR threshold must be rows <= 8");
    }
    for (uint32_t bad : {0u, 3u, 7u, 9u, 12u, 15u, 20u, 25u, 32u}) {
        CHECK(!is_direct_mtp_bucket(bad, 24u), "Unexpected unsupported bucket accepted");
    }
    CHECK(select_direct_mtp_bucket(1u, 24u) == 1u, "select(1) -> 1");
    CHECK(select_direct_mtp_bucket(3u, 24u) == 4u, "select(3) -> 4");
    CHECK(select_direct_mtp_bucket(7u, 24u) == 8u, "select(7) -> 8");
    CHECK(select_direct_mtp_bucket(9u, 8u) == 0u, "select(9, max=8) -> 0");
    CHECK(select_direct_mtp_bucket(17u, 24u) == 24u, "select(17, max=24) -> 24");

    set_test_env("BANZ_DSV41_DIRECT_MTP", nullptr);
    set_test_env("BANZ_DSV41_DIRECT_MTP_MAX_ROWS", nullptr);
}

// ============================================================================
// Test 2: Fail-Closed Safety Checks
// ============================================================================

void test_fail_closed_safety() {
    auto fast_arena   = std::make_unique<DirectPcieFastArArena>();
    auto argmax_arena = std::make_unique<DirectMtpArgmaxArena>();
    const auto fast_ar = DirectPcieFastArHandle::bind_arena(*fast_arena, 0u, 0x0000200060000000ULL);
    const auto argmax  = DirectMtpArgmaxHandle::bind(*argmax_arena, 0u, 0x0000200070000000ULL);
    const auto backend = DirectDecodeBackend::make_cpu_mock();
    const auto kb      = make_synthetic_mtp_kernels();
    const auto weights = make_synthetic_mtp_weights();
    const auto ws      = make_synthetic_mtp_workspace();
    const auto mb6     = make_synthetic_mtp_mme(6u);
    const DirectMtpDims dims{};
    DirectMtpConfig cfg{};
    cfg.enabled  = true;
    cfg.max_rows = 24u;

    // 2A: Disabled by config -> cleanly declines (return false, empty err)
    {
        DirectMtpEngine eng;
        DirectMtpConfig off_cfg = cfg;
        off_cfg.enabled = false;
        std::string err = "stale";
        CHECK(!eng.init(off_cfg, dims, backend, kb, mb6, weights, ws, fast_ar, argmax, {}, {6u}, 0u, &err),
              "Disabled config must decline init");
        CHECK(err.empty(), "Clean decline must leave err empty");
        CHECK(!eng.ready(), "Disabled engine must not be ready");
    }

    // 2B: world != 4 -> cleanly declines (return false, empty err)
    {
        DirectMtpEngine eng;
        DirectMtpDims bad_dims = dims;
        bad_dims.world_size = 2u;
        std::string err = "stale";
        CHECK(!eng.init(cfg, bad_dims, backend, kb, mb6, weights, ws, fast_ar, argmax, {}, {6u}, 0u, &err),
              "world != 4 must decline");
        CHECK(err.empty(), "world != 4 decline must leave err empty");
    }

    // 2C: Unsupported bucket (rows=3 or rows > max_rows) -> cleanly declines
    {
        DirectMtpEngine eng;
        std::string err = "stale";
        CHECK(!eng.init(cfg, dims, backend, kb, mb6, weights, ws, fast_ar, argmax, {}, {3u}, 0u, &err),
              "Unsupported bucket 3 must decline");
        CHECK(err.empty(), "Unsupported bucket decline must leave err empty");
    }

    // 2D: Missing weight VA -> cleanly declines
    {
        DirectMtpEngine eng;
        DirectMtpLayerWeights bad_w = weights;
        bad_w.eh_proj_w_va = 0ULL;
        std::string err = "stale";
        CHECK(!eng.init(cfg, dims, backend, kb, mb6, bad_w, ws, fast_ar, argmax, {}, {6u}, 0u, &err),
              "Missing eh_proj_w_va must decline");
        CHECK(err.empty(), "Missing weight VA decline must leave err empty");
    }

    // 2E: Missing ELF VA -> cleanly declines
    {
        DirectMtpEngine eng;
        DirectMtpKernelBank bad_kb = kb;
        bad_kb.argmax_part_f32.hbm_va = 0ULL;
        std::string err = "stale";
        CHECK(!eng.init(cfg, dims, backend, bad_kb, mb6, weights, ws, fast_ar, argmax, {}, {6u}, 0u, &err),
              "Missing ELF VA must decline");
        CHECK(err.empty(), "Missing ELF VA decline must leave err empty");
    }

    // 2F: Violated BF16 MLA invariant (BANZ_DSV41_MME_ATTN_FP8=0) -> cleanly declines
    {
        DirectMtpEngine eng;
        DirectMtpMmeBank bad_mb = mb6;
        bad_mb.mla_qk_w256_bf16.key.dtype = ::ge::MmeDType::FP8_143;
        std::string err = "stale";
        CHECK(!eng.init(cfg, dims, backend, kb, bad_mb, weights, ws, fast_ar, argmax, {}, {6u}, 0u, &err),
              "FP8 mla_qk must fail closed");
        CHECK(err.empty(), "BF16 MLA decline must leave err empty");

        bad_mb = mb6;
        bad_mb.mla_pv_w256_bf16.key.dtype = ::ge::MmeDType::FP8_143;
        CHECK(!eng.init(cfg, dims, backend, kb, bad_mb, weights, ws, fast_ar, argmax, {}, {6u}, 0u, &err),
              "FP8 mla_pv must fail closed");
        CHECK(err.empty(), "BF16 MLA PV decline must leave err empty");
    }

    // 2G: Unsupported topology (num_mtp_layers != 1, or runtime req.unsupported_topology / K > 5)
    {
        DirectMtpEngine eng;
        DirectMtpDims bad_topo = dims;
        bad_topo.num_mtp_layers = 3u;
        std::string err = "stale";
        CHECK(!eng.init(cfg, bad_topo, backend, kb, mb6, weights, ws, fast_ar, argmax, {}, {6u}, 0u, &err),
              "num_mtp_layers != 1 must decline");
        CHECK(err.empty(), "Unsupported topology decline must leave err empty");
        // The live session reports the real 3-stage DSpark draft graph: fully bound kernels, weights and
        // workspace must still decline, and name the stage count, so a different network never drafts.
        CHECK(!eng.ready() && eng.last_decline_reason().find("3 stages") != std::string::npos,
              "a 3-stage draft graph must decline by topology and say so");

        // Now init cleanly on b=6 and verify runtime request fail-closed checks.
        CHECK(eng.init(cfg, dims, backend, kb, mb6, weights, ws, fast_ar, argmax, {}, {6u}, 0u, &err),
              "Valid b=6 init failed");
        DirectMtpDraftRequest req{};
        req.rows            = 6u;
        req.num_steps       = 6u; // > 5 -> must decline
        req.initial_seq_len = 16u;
        req.initial_tap_va  = 0x0000100A00000000ULL;
        req.win_kv_va       = 0x0000100B00000000ULL;
        req.initial_tokens.assign(6u, 42);
        req.initial_kv_pos.assign(6u, 15);
        DirectMtpDraftResult res{};
        err = "stale";
        CHECK(!eng.try_draft_k_steps(req, res, &err), "K=6 must decline");
        CHECK(err.empty(), "K=6 decline must leave err empty");

        req.num_steps            = 5u;
        req.unsupported_topology = true;
        err = "stale";
        CHECK(!eng.try_draft_k_steps(req, res, &err), "unsupported_topology must decline");
        CHECK(err.empty(), "unsupported_topology decline must leave err empty");

        req.unsupported_topology = false;
        req.rows                 = 8u; // not prepared
        err = "stale";
        CHECK(!eng.try_draft_k_steps(req, res, &err), "unprepared bucket must decline");
        CHECK(err.empty(), "unprepared bucket decline must leave err empty");
    }
}

// ============================================================================
// Test 3: SRAM Layout Math (<= 47 MiB, 256B-Aligned, 0 Overlaps Across All 8 Buckets)
// ============================================================================

void test_sram_layout_all_buckets() {
    const DirectMtpDims d{};
    const uint64_t sram_base = 0x1000FFFFFD000000ULL;

    for (uint32_t rows : kDirectMtpSupportedBuckets) {
        DirectMtpSramLayout S{};
        std::string err;
        CHECK(DirectMtpSramLayout::build(sram_base, kDirectMtpG2TotalSramBytes, rows, d, S,
                                         kDirectMtpArgmaxParts, &err),
              ("SRAM build failed for bucket " + std::to_string(rows) + ": " + err).c_str());
        CHECK(S.total_bytes > 0ULL && S.total_bytes <= kDirectMtpMaxSramBytes,
              "SRAM layout exceeded 47 MiB cap");
        CHECK((S.eh_embed_slice() & 255ULL) == 0ULL && (S.eh_tap_slice() & 255ULL) == 0ULL,
              "eh_embed_slice / eh_tap_slice must be 256B-aligned");
        CHECK(S.eh_tap_slice() == S.eh_embed_slice() + static_cast<uint64_t>(d.hidden_size) * 2ULL,
              "eh_tap_slice must be contiguous +H*2 after eh_embed_slice");

        for (size_t i = 0u; i < S.regions.size(); ++i) {
            const auto& a = S.regions[i];
            CHECK((a.addr & 255ULL) == 0ULL && (a.bytes & 255ULL) == 0ULL,
                  "All SRAM regions must be 256B-aligned");
            for (size_t j = i + 1u; j < S.regions.size(); ++j) {
                const auto& b = S.regions[j];
                const bool overlaps = (a.addr < b.addr + b.bytes) && (b.addr < a.addr + a.bytes);
                CHECK(!overlaps, "Overlapping SRAM regions detected");
            }
        }
    }

    // Verify tiny SRAM window fails cleanly.
    DirectMtpSramLayout bad_s{};
    std::string err;
    CHECK(!DirectMtpSramLayout::build(sram_base, 128ULL * 1024ULL, 1u, d, bad_s, 4u, &err),
          "Tiny SRAM window must fail");
    CHECK(!err.empty(), "Tiny SRAM window should report diagnostic");

    DirectMtpSramLayout s1{}, s24{};
    CHECK(DirectMtpSramLayout::build(sram_base, kDirectMtpG2TotalSramBytes, 1u, d, s1), "b=1 build");
    CHECK(DirectMtpSramLayout::build(sram_base, kDirectMtpG2TotalSramBytes, 24u, d, s24), "b=24 build");
    std::printf("  [info] DirectMtpSramLayout OK across all 8 buckets: R=1 %.2f MiB, R=24 %.2f MiB (<= 47.00 MiB)\n",
                static_cast<double>(s1.total_bytes) / (1024.0 * 1024.0),
                static_cast<double>(s24.total_bytes) / (1024.0 * 1024.0));
}

// ============================================================================
// Test 4: Host-ECB In-Place Patch 0-Byte Diffs & < 1 us Timing Across K = 5 Steps
// ============================================================================

void test_host_ecb_0diff_and_timing_k5() {
    const DirectMtpDims d{};
    const uint32_t rows = 6u;
    const auto kb = make_synthetic_mtp_kernels();
    const auto mb = make_synthetic_mtp_mme(rows, d);
    const auto w  = make_synthetic_mtp_weights();
    const auto ws = make_synthetic_mtp_workspace();

    DirectMtpSramLayout S{};
    std::string err;
    CHECK(DirectMtpSramLayout::build(0x1000FFFFFD000000ULL, kDirectMtpG2TotalSramBytes, rows, d, S, 4u, &err),
          err.c_str());

    const uint64_t comm_tx = 0x0000200080000000ULL;
    const uint64_t comm_rx = 0x0000200080100000ULL;

    const auto attn_ops = detail_mtp_dag::build_mtp_attn_chain_ops(rows, d, S, kb, mb, w, ws, comm_tx);
    const auto ffn_ops  = detail_mtp_dag::build_mtp_ffn_lm_chain_ops(rows, 0u, 4u, d, S, kb, mb, w, ws, comm_rx);

    CHECK(attn_ops.size() == kDirectMtpAttnChainOps, "attn_chain must have 20 ops");
    CHECK(ffn_ops.size() == kDirectMtpFfnLmChainOps, "ffn_lm_chain must have 9 ops");
    CHECK(verify_mtp_chain_ops_abi(attn_ops, kb), "attn_chain ABI verification failed");
    CHECK(verify_mtp_chain_ops_abi(ffn_ops, kb), "ffn_lm_chain ABI verification failed");

    ::ge::CompiledChainImages attn_img{}, ffn_img{};
    CHECK(detail_ecb::build_synthetic_chain_ecb(attn_ops, attn_img, &err), err.c_str());
    CHECK(detail_ecb::build_synthetic_chain_ecb(ffn_ops, ffn_img, &err), err.c_str());

    MtpEcbPatchTable attn_pt{}, ffn_pt{};
    CHECK(detail_mtp_ecb::scan_mtp_ecb_image_for_patches(
              attn_img.tpc_img, attn_img.tpc_stat_chunks, 0u, 24u, true, false, attn_pt.tpc_sites, &err),
          err.c_str());
    CHECK(detail_mtp_ecb::scan_mtp_ecb_image_for_patches(
              attn_img.mme_img, attn_img.mme_stat_chunks, 0u, 2u, true, true, attn_pt.mme_sites, &err),
          err.c_str());
    CHECK(detail_mtp_ecb::scan_mtp_ecb_image_for_patches(
              ffn_img.tpc_img, ffn_img.tpc_stat_chunks, 0u, 24u, true, false, ffn_pt.tpc_sites, &err),
          err.c_str());
    CHECK(detail_mtp_ecb::scan_mtp_ecb_image_for_patches(
              ffn_img.mme_img, ffn_img.mme_stat_chunks, 0u, 2u, true, true, ffn_pt.mme_sites, &err),
          err.c_str());

    CHECK(attn_pt.tpc_sites.size() >= 8u, "Expected >= 8 TPC patch sites in attn_chain");
    CHECK(attn_pt.mme_sites.size() == 2u, "Expected 2 MME patch sites (mla_qk + mla_pv win_kv) in attn_chain");
    CHECK(ffn_pt.tpc_sites.size() >= 10u, "Expected >= 10 TPC patch sites in ffn_lm_chain");

    // Verify 0 byte diffs across all K = 5 autoregressive steps against freshly compiled references.
    std::array<MtpEcbPatchValues, kDirectMtpMaxDraftSteps> step_vals{};
    for (uint32_t k = 0u; k < kDirectMtpMaxDraftSteps; ++k) {
        MtpEcbPatchValues& pv = step_vals[k];
        pv.set_va(MtpEcbPatchTag::kTokenIdsAddr, 0x0000200100000000ULL + k * 0x1000ULL);
        pv.set_va(MtpEcbPatchTag::kTapSrcAddr,
                  (k == 0u) ? 0x0000100B00000000ULL : ws.draft_tap_slots_va[k - 1u]);
        pv.set_va(MtpEcbPatchTag::kWinKvAddr, 0x0000100C00000000ULL + k * 0x20000ULL);
        pv.set_va(MtpEcbPatchTag::kKvPosAddr, 0x0000200100100000ULL + k * 0x1000ULL);
        pv.set_va(MtpEcbPatchTag::kWinMaskAddr, ws.mask_va_for_seq_len(64u + k));
        pv.set_va(MtpEcbPatchTag::kDraftOutTapAddr, ws.draft_tap_slots_va[k]);
        pv.set_va(MtpEcbPatchTag::kDraftOutMaxAddr, 0x0000200100200000ULL + k * 0x2000ULL);
        pv.set_va(MtpEcbPatchTag::kDraftOutIdxAddr, 0x0000200100210000ULL + k * 0x2000ULL);
        pv.set_va(MtpEcbPatchTag::kDraftOutNanAddr, 0x0000200100220000ULL + k * 0x2000ULL);
        pv.set_va(MtpEcbPatchTag::kDraftOutTokAddr, 0x0000200100230000ULL + k * 0x1000ULL);
        pv.set_srf(MtpEcbPatchTag::kKvPosSrf, 63u + k);
        pv.set_srf(MtpEcbPatchTag::kSeqLenSrf, 64u + k);

        size_t p_attn = 0u, p_ffn = 0u;
        CHECK(attn_pt.apply(attn_img.tpc_img.data(), attn_img.tpc_img.size(),
                            attn_img.mme_img.data(), attn_img.mme_img.size(), pv, &p_attn),
              "attn Host-ECB patch apply failed");
        CHECK(ffn_pt.apply(ffn_img.tpc_img.data(), ffn_img.tpc_img.size(),
                           ffn_img.mme_img.data(), ffn_img.mme_img.size(), pv, &p_ffn),
              "ffn_lm Host-ECB patch apply failed");
        CHECK(p_attn == attn_pt.total_sites() && p_ffn == ffn_pt.total_sites(),
              "All recorded patch sites must be patched on every step");

        auto attn_ref_ops = attn_ops;
        auto ffn_ref_ops  = ffn_ops;
        replace_mtp_sentinels(attn_ref_ops, pv);
        replace_mtp_sentinels(ffn_ref_ops, pv);
        ::ge::CompiledChainImages attn_ref{}, ffn_ref{};
        CHECK(detail_ecb::build_synthetic_chain_ecb(attn_ref_ops, attn_ref, &err), err.c_str());
        CHECK(detail_ecb::build_synthetic_chain_ecb(ffn_ref_ops, ffn_ref, &err), err.c_str());

        CHECK(attn_img.tpc_img == attn_ref.tpc_img, "attn TPC ECB must have 0 byte diffs vs fresh compile");
        CHECK(attn_img.mme_img == attn_ref.mme_img, "attn MME ECB must have 0 byte diffs (delta_b preserved!)");
        CHECK(ffn_img.tpc_img == ffn_ref.tpc_img, "ffn_lm TPC ECB must have 0 byte diffs vs fresh compile");
        CHECK(ffn_img.mme_img == ffn_ref.mme_img, "ffn_lm MME ECB must have 0 byte diffs vs fresh compile");
    }

    // Measure sustained Host-ECB in-place patch latency across K = 5 autoregressive steps.
    constexpr uint32_t kBenchRounds = 2000u; // 10,000 total draft step patches
    size_t sink_cnt = 0u;
    const auto t0 = std::chrono::steady_clock::now();
    for (uint32_t it = 0u; it < kBenchRounds; ++it) {
        for (uint32_t k = 0u; k < kDirectMtpMaxDraftSteps; ++k) {
            attn_pt.apply(attn_img.tpc_img.data(), attn_img.tpc_img.size(),
                          attn_img.mme_img.data(), attn_img.mme_img.size(), step_vals[k], &sink_cnt);
            ffn_pt.apply(ffn_img.tpc_img.data(), ffn_img.tpc_img.size(),
                         ffn_img.mme_img.data(), ffn_img.mme_img.size(), step_vals[k], &sink_cnt);
        }
    }
    const auto t1 = std::chrono::steady_clock::now();
    const double total_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
    const double us_per_step = total_us / static_cast<double>(kBenchRounds * kDirectMtpMaxDraftSteps);
    CHECK(sink_cnt == static_cast<size_t>(kBenchRounds * kDirectMtpMaxDraftSteps) *
                          (attn_pt.total_sites() + ffn_pt.total_sites()),
          "Patch site count mismatch in timing loop");
    CHECK(us_per_step < 1.0, "Host-ECB in-place patch exceeded 1.0 us/step ceiling");

    std::printf("  [info] Host-ECB K=5 0-diff parity OK: attn_sites=%zu, ffn_lm_sites=%zu, patch=%.3f us/step (< 1.0 us)\n",
                attn_pt.total_sites(), ffn_pt.total_sites(), us_per_step);
}

// ============================================================================
// Test 5: Full 4-Rank Mock Execution (Fast-AR b=1 & b=6, RoCE b=16, Routed-MoE b=4)
// ============================================================================

void run_4rank_draft_scenario(uint32_t rows, uint32_t num_steps, bool use_routed_moe) {
    const DirectMtpDims dims{};
    DirectMtpConfig cfg{};
    cfg.enabled        = true;
    cfg.max_rows       = 24u;
    cfg.use_routed_moe = use_routed_moe;

    auto fast_arena   = std::make_unique<DirectPcieFastArArena>();
    auto argmax_arena = std::make_unique<DirectMtpArgmaxArena>();
    const uint64_t fast_va   = 0x0000200050000000ULL;
    const uint64_t argmax_va = 0x0000200051000000ULL;

    const auto kb      = make_synthetic_mtp_kernels();
    const auto mb      = make_synthetic_mtp_mme(rows, dims);
    const auto weights = make_synthetic_mtp_weights();
    const auto ws      = make_synthetic_mtp_workspace();

    CHECK(mb.mla_bf16_invariant_ok(), "BF16 MLA invariant must hold");

    // Pre-compute deterministic expected winning draft tokens across all K steps and rows,
    // rotating the winning rank shard across ranks 0..3 and testing exact tie-breaking!
    std::array<std::vector<int32_t>, kDirectMtpMaxDraftSteps> expected_toks{};
    const uint32_t v_local = dims.vocab_local();
    for (uint32_t k = 0u; k < num_steps; ++k) {
        expected_toks[k].resize(rows);
        for (uint32_t row = 0u; row < rows; ++row) {
            const uint32_t win_rank = (k + row) % kDirectMtpWorldSize;
            const int32_t  local_id = static_cast<int32_t>(17u + k * 101u + row * 37u);
            // On step 1 row 0, create an exact logit tie between rank 1 and rank 2 -> lower global ID (rank 1) wins!
            if (k == 1u && row == 0u) {
                expected_toks[k][row] = static_cast<int32_t>(1u * v_local + 55u);
            } else {
                expected_toks[k][row] = static_cast<int32_t>(win_rank * v_local + static_cast<uint32_t>(local_id));
            }
        }
    }

    std::array<std::unique_ptr<DirectMtpEngine>, 4> engines;
    std::array<uint32_t, 4> ffn_step_counter = {0u, 0u, 0u, 0u};
    std::atomic<uint32_t> roce_calls_total{0u};

    for (uint32_t r = 0u; r < 4u; ++r) {
        engines[r] = std::make_unique<DirectMtpEngine>();
        const auto far = DirectPcieFastArHandle::bind_arena(*fast_arena, r, fast_va);
        const auto amh = DirectMtpArgmaxHandle::bind(*argmax_arena, r, argmax_va, cfg.argmax_parts);

        // Mock GPU chain execution: on ffn_lm_chain / lm_head_chain launch, populate this rank's
        // PCIe-mapped argmax shard partials matching the exact expected winning rank & tie rules.
        auto on_launch = [&, r](const ::ge::PreparedChain& ch, std::string*) -> bool {
            const bool is_lm_chain =
                (!use_routed_moe && ch.op_count == kDirectMtpFfnLmChainOps && ch.mme_op_count == kDirectMtpFfnLmMmeOps) ||
                (use_routed_moe && ch.op_count == kDirectMtpLmOnlyChainOps && ch.mme_op_count == 1u);
            if (is_lm_chain) {
                const uint32_t step = ffn_step_counter[r]++;
                for (uint32_t row = 0u; row < rows; ++row) {
                    for (uint32_t p = 0u; p < cfg.argmax_parts; ++p) {
                        const size_t idx = static_cast<size_t>(row) * cfg.argmax_parts + p;
                        argmax_arena->argmax_maxima[r][step][idx]  = -1.0f;
                        argmax_arena->argmax_indices[r][step][idx] = static_cast<int32_t>(r * v_local + p);
                        argmax_arena->argmax_nan_idx[r][step][idx] = std::numeric_limits<int32_t>::max();
                    }
                    const uint32_t win_rank = (step + row) % kDirectMtpWorldSize;
                    if (step == 1u && row == 0u) {
                        // Exact tie of 9.5f between rank 1 and rank 2 -> rank 1 must win!
                        if (r == 1u || r == 2u) {
                            const size_t idx = static_cast<size_t>(row) * cfg.argmax_parts + 2u;
                            argmax_arena->argmax_maxima[r][step][idx]  = 9.5f;
                            argmax_arena->argmax_indices[r][step][idx] = static_cast<int32_t>(r * v_local + 55u);
                        }
                    } else if (r == win_rank) {
                        const size_t idx = static_cast<size_t>(row) * cfg.argmax_parts + (step % cfg.argmax_parts);
                        argmax_arena->argmax_maxima[r][step][idx]  = 12.25f + static_cast<float>(step);
                        argmax_arena->argmax_indices[r][step][idx] = expected_toks[step][row];
                    }
                }
                std::atomic_thread_fence(std::memory_order_release);
            }
            return true;
        };

        DirectMtpRoceArFn roce_fn = [&](uint64_t, uint64_t, size_t, std::string*) -> bool {
            roce_calls_total.fetch_add(1u, std::memory_order_relaxed);
            return true;
        };

        auto backend = DirectDecodeBackend::make_cpu_mock(on_launch);
        std::string err;
        CHECK(engines[r]->init(cfg, dims, backend, kb, mb, weights, ws, far, amh, roce_fn, {rows}, r, &err),
              ("4-rank MTP init failed: " + engines[r]->last_decline_reason() + " " + err).c_str());

        const DirectMtpBucketState* bs = engines[r]->bucket_state(rows);
        CHECK(bs != nullptr && bs->ready, "Bucket state must be ready");
        CHECK(bs->attn_chain.op_count == kDirectMtpAttnChainOps, "attn_chain op count mismatch");
        CHECK(bs->attn_chain.tpc_op_count == kDirectMtpAttnTpcOps, "attn_chain TPC op count mismatch");
        CHECK(bs->attn_chain.mme_op_count == kDirectMtpAttnMmeOps, "attn_chain MME op count mismatch");
        if (!use_routed_moe) {
            CHECK(bs->ffn_lm_chain.op_count == kDirectMtpFfnLmChainOps, "ffn_lm_chain op count mismatch");
            CHECK(bs->ffn_lm_chain.tpc_op_count == kDirectMtpFfnLmTpcOps, "ffn_lm_chain TPC op count mismatch");
            CHECK(bs->ffn_lm_chain.mme_op_count == kDirectMtpFfnLmMmeOps, "ffn_lm_chain MME op count mismatch");
        } else {
            CHECK(bs->ffn_moe_chain.op_count == kDirectMtpFfnMoeChainOps, "ffn_moe_chain op count mismatch");
            CHECK(bs->lm_head_chain.op_count == kDirectMtpLmOnlyChainOps, "lm_head_chain op count mismatch");
        }
    }

    DirectMtpDraftRequest req{};
    req.rows            = rows;
    req.num_steps       = num_steps;
    req.initial_seq_len = 128u;
    req.initial_tap_va  = 0x0000100D00000000ULL;
    req.win_kv_va       = 0x0000100E00000000ULL;
    req.initial_tokens.resize(rows);
    req.initial_kv_pos.resize(rows);
    for (uint32_t row = 0u; row < rows; ++row) {
        req.initial_tokens[row] = static_cast<int32_t>(1000u + row);
        req.initial_kv_pos[row] = static_cast<int32_t>(127u + row);
    }

    std::array<DirectMtpDraftResult, 4> results{};
    std::atomic<uint32_t> failures{0u};
    std::array<std::thread, 4> threads;
    for (uint32_t r = 0u; r < 4u; ++r) {
        threads[r] = std::thread([&, r]() {
            std::string terr;
            if (!engines[r]->draft_k_steps(req, results[r], &terr)) {
                failures.fetch_add(1u, std::memory_order_relaxed);
            }
        });
    }
    for (auto& th : threads) th.join();
    CHECK(failures.load() == 0u, "4-rank concurrent draft_k_steps failed");

    const uint32_t chains_per_step = use_routed_moe ? 3u : 2u;
    const uint32_t ars_per_step    = use_routed_moe ? 2u : 1u;
    const uint32_t exp_tpc_per_step = use_routed_moe ? (kDirectMtpAttnTpcOps + 5u + 4u)
                                                     : (kDirectMtpAttnTpcOps + kDirectMtpFfnLmTpcOps);
    const uint32_t exp_mme_per_step = use_routed_moe ? (kDirectMtpAttnMmeOps + 3u + 1u)
                                                     : (kDirectMtpAttnMmeOps + kDirectMtpFfnLmMmeOps);

    for (uint32_t r = 0u; r < 4u; ++r) {
        const auto& res = results[r];
        CHECK(res.steps_executed == num_steps, "steps_executed mismatch");
        CHECK(res.host_breaks == 0u, "host_breaks must be strictly 0");
        CHECK(res.chains_launched == num_steps * chains_per_step, "chains_launched mismatch");
        CHECK(res.tpc_ops_executed == num_steps * exp_tpc_per_step, "tpc_ops_executed mismatch");
        CHECK(res.mme_ops_executed == num_steps * exp_mme_per_step, "mme_ops_executed mismatch");
        if (direct_mtp_uses_fast_ar(rows)) {
            CHECK(res.fast_ar_calls == num_steps * ars_per_step && res.roce_ar_calls == 0u,
                  "rows <= 8 must route strictly through Direct-PCIe Fast-AR");
        } else {
            CHECK(res.roce_ar_calls == num_steps * ars_per_step && res.fast_ar_calls == 0u,
                  "rows >= 16 must route strictly through RoCEv2 callback");
        }
        for (uint32_t k = 0u; k < num_steps; ++k) {
            CHECK(res.draft_tokens[k] == expected_toks[k], "Draft token sequence mismatch across ranks");
            CHECK(res.draft_tap_vas[k] == ws.draft_tap_slots_va[k], "Draft output tap VA mismatch");
        }
    }

    // Verify exact per-rank autoregressive token & kv_pos handoff in PCIe-mapped host slots!
    for (uint32_t r = 0u; r < 4u; ++r) {
        for (uint32_t row = 0u; row < rows; ++row) {
            CHECK(argmax_arena->token_slots[r][0][row] == req.initial_tokens[row], "step 0 anchor token mismatch");
            CHECK(argmax_arena->kv_pos_slots[r][0][row] == req.initial_kv_pos[row], "step 0 kv_pos mismatch");
            for (uint32_t k = 1u; k < num_steps; ++k) {
                CHECK(argmax_arena->token_slots[r][k][row] == expected_toks[k - 1u][row],
                      "Autoregressive token handoff step k-1 -> step k mismatch");
                CHECK(argmax_arena->kv_pos_slots[r][k][row] == req.initial_kv_pos[row] + static_cast<int32_t>(k),
                      "Autoregressive kv_pos advance mismatch");
            }
        }
    }
}

void test_4rank_argmax_nan_and_tie_semantics() {
    auto arena = std::make_unique<DirectMtpArgmaxArena>();
    const uint64_t va = 0x0000200052000000ULL;
    constexpr uint32_t kRows = 2u;
    constexpr uint32_t kParts = kDirectMtpArgmaxParts;

    // Row 0: rank 2 has NaN at id=70000, rank 1 has NaN at id=40000 -> lowest NaN id (40000) wins!
    // Row 1: rank 0 & rank 3 tie at 5.25f -> lower global vocab id (rank 0) wins!
    for (uint32_t r = 0u; r < 4u; ++r) {
        for (uint32_t row = 0u; row < kRows; ++row) {
            for (uint32_t p = 0u; p < kParts; ++p) {
                const size_t idx = static_cast<size_t>(row) * kParts + p;
                arena->argmax_maxima[r][0][idx]  = -10.0f;
                arena->argmax_indices[r][0][idx] = static_cast<int32_t>(r * 32320u + p);
                arena->argmax_nan_idx[r][0][idx] = std::numeric_limits<int32_t>::max();
            }
        }
    }
    arena->argmax_maxima[0][0][0]  = 99.0f;
    arena->argmax_indices[0][0][0] = 123;
    arena->argmax_nan_idx[2][0][1] = 70000;
    arena->argmax_nan_idx[1][0][2] = 40000;

    arena->argmax_maxima[3][0][kParts + 0]  = 5.25f;
    arena->argmax_indices[3][0][kParts + 0] = 98000;
    arena->argmax_maxima[0][0][kParts + 3]  = 5.25f;
    arena->argmax_indices[0][0][kParts + 3] = 512;

    std::array<std::array<int32_t, kRows>, 4> out{};
    std::atomic<uint32_t> fails{0u};
    std::array<std::thread, 4> threads;
    for (uint32_t r = 0u; r < 4u; ++r) {
        threads[r] = std::thread([&, r]() {
            auto h = DirectMtpArgmaxHandle::bind(*arena, r, va, kParts);
            std::string err;
            if (!h.merge_global_argmax(0u, kRows, out[r].data(), 50000000ULL, &err)) {
                fails.fetch_add(1u, std::memory_order_relaxed);
            }
        });
    }
    for (auto& th : threads) th.join();
    CHECK(fails.load() == 0u, "4-rank argmax NaN/tie merge failed");
    for (uint32_t r = 0u; r < 4u; ++r) {
        CHECK(out[r][0] == 40000, "Row 0 must pick lowest NaN vocab id");
        CHECK(out[r][1] == 512, "Row 1 must break tie in favor of lowest global vocab id");
    }
}

void test_4rank_mock_execution_and_handoff() {
    run_4rank_draft_scenario(/*rows=*/1u,  /*num_steps=*/5u, /*use_routed_moe=*/false);
    run_4rank_draft_scenario(/*rows=*/6u,  /*num_steps=*/5u, /*use_routed_moe=*/false);
    run_4rank_draft_scenario(/*rows=*/16u, /*num_steps=*/3u, /*use_routed_moe=*/false);
    run_4rank_draft_scenario(/*rows=*/4u,  /*num_steps=*/2u, /*use_routed_moe=*/true);
    test_4rank_argmax_nan_and_tie_semantics();
    std::printf("  [info] 4-rank mock execution OK: b=1(K=5), b=6(K=5), b=16(K=3 RoCE), b=4(K=2 routed-MoE), NaN/tie; host_breaks=0\n");
}

} // namespace

int main() {
    RUN_TEST(test_env_and_bucket_controls);
    RUN_TEST(test_fail_closed_safety);
    RUN_TEST(test_sram_layout_all_buckets);
    RUN_TEST(test_host_ecb_0diff_and_timing_k5);
    RUN_TEST(test_4rank_mock_execution_and_handoff);

    std::printf("\nSummary: %d passed, %d failed\n", g_passed, g_failed);
    return (g_failed == 0) ? 0 : 1;
}
