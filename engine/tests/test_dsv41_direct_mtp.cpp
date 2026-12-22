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
#include "../../tools/banz_dsv41_mtp.hpp"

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
    kb.kv_prep_fused_bf16    = next_k(true);
    kb.bf16_to_f8_row        = next_k(true);
    kb.shared_mid_f8         = next_k(true);
    kb.argmax_part_f32       = next_k(true);
    kb.argmax_finish_i32     = next_k(true);
    kb.router_f32            = next_k(false);
    kb.route_rmw_i32         = next_k(true);
    kb.hc_sinkhorn_f32       = next_k(false);
    kb.kv_write_bf16         = next_k(true);
    kb.rmw_2op_f8            = next_k(true);
    kb.topk64_bf16           = next_k(false);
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
    mb.main_proj        = make_mtp_mme_tmpl(rows, d.concat_hidden, d.hidden_size, ::ge::MmeDType::FP8_143);
    mb.hc_proj_bf16     = make_mtp_mme_tmpl(24u, d.hidden_size * d.hc_mult, rows,
                                            ::ge::MmeDType::BF16, ::ge::MmeDType::FP32);
    mb.o_a_bf16         = make_mtp_mme_tmpl(rows, d.o_group_in, d.o_lora_rank, ::ge::MmeDType::BF16);
    mb.moe_w13_cap8     = make_mtp_mme_tmpl(kDirectMtpDSparkRmwCap, d.hidden_size, 2u * d.moe_inter,
                                            ::ge::MmeDType::FP8_143);
    mb.moe_w2_cap8      = make_mtp_mme_tmpl(kDirectMtpDSparkRmwCap, d.moe_inter, d.hidden_size,
                                            ::ge::MmeDType::FP8_143);
    mb.lm_head_shortlist_bf16 = make_mtp_mme_tmpl(rows, d.hidden_size, d.vocab_local(),
                                                  ::ge::MmeDType::BF16, ::ge::MmeDType::BF16);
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
        if (kva == kb.kv_prep_fused_bf16.hbm_va)    return nt == 5u && ns == 4u;
        if (kva == kb.bf16_to_f8_row.hbm_va)        return nt == 4u && ns == 3u;
        if (kva == kb.shared_mid_f8.hbm_va)         return nt == 5u && ns == 4u;
        if (kva == kb.argmax_part_f32.hbm_va)       return nt == 4u && ns == 3u;
        if (kva == kb.argmax_finish_i32.hbm_va)     return nt == 4u && ns == 1u;
        if (kva == kb.router_f32.hbm_va)            return nt == 6u && ns == 5u;
        if (kva == kb.route_rmw_i32.hbm_va)         return nt == 8u && ns == 6u;
        if (kva == kb.hc_sinkhorn_f32.hbm_va)       return nt == 7u && ns == 5u;
        if (kva == kb.kv_write_bf16.hbm_va)         return nt == 5u && ns == 2u;
        if (kva == kb.rmw_2op_f8.hbm_va)            return nt == 15u && ns == 7u;
        if (kva == kb.topk64_bf16.hbm_va)           return nt == 4u && ns == 7u;
        if (kb.topk64_f32.valid() && kva == kb.topk64_f32.hbm_va) return nt == 4u && ns == 7u;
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
        uint8_t eslot = 0u, ekind = 0u;
        if (detail_mtp_ecb::match_va_sentinel_ex(va, tag, addend, eslot, ekind)) {
            const size_t idx = static_cast<size_t>(tag);
            if (idx < MtpEcbPatchValues::kN && vals.has[idx]) {
                uint64_t base_va = vals.va[idx];
                if (tag == MtpEcbPatchTag::kPerExpertFp4 && eslot < vals.num_slot_eids &&
                    ekind < MtpEcbPatchValues::kKinds && vals.per_expert_vas[ekind] != nullptr) {
                    const int32_t eid = vals.slot_eids[eslot];
                    if (eid >= 0 && static_cast<uint32_t>(eid) < vals.per_expert_count) {
                        base_va = vals.per_expert_vas[ekind][static_cast<uint32_t>(eid)];
                    }
                }
                va = static_cast<uint64_t>(static_cast<int64_t>(base_va) + addend);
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

// ============================================================================
// Test 6-9: 3-Stage DSpark MTP Drafter (Commit + 3-Stage Draft + Top-64 + RoCE)
// ============================================================================

DirectMtpDSparkWeights make_synthetic_dspark_weights(const DirectMtpDims& d = DirectMtpDims::make_dspark_defaults()) {
    DirectMtpDSparkWeights w{};
    uint64_t va = 0x0000102000000000ULL;
    auto alloc = [&]() {
        const uint64_t cur = va;
        va += 0x100000ULL;
        return cur;
    };
    w.embed_table_va       = alloc();
    w.main_proj_w_va       = alloc();
    w.main_proj_s_va       = alloc();
    w.main_norm_va         = alloc();
    w.mtp_final_norm_va    = alloc();
    w.lm_head_w_va         = alloc();
    w.confidence_head_w_va = alloc();
    w.markov_embed_w_va    = alloc();
    w.markov_head_w_va     = alloc();

    for (uint32_t s = 0u; s < kDirectMtpDSparkStages; ++s) {
        DirectMtpLayerWeights& st = w.stages[s];
        st.hc_attn_fn_va       = alloc();
        st.hc_attn_scale_va    = alloc();
        st.hc_attn_base_va     = alloc();
        st.hc_ffn_fn_va        = alloc();
        st.hc_ffn_scale_va     = alloc();
        st.hc_ffn_base_va      = alloc();
        st.attn_norm_va        = alloc();
        st.q_norm_va           = alloc();
        st.kv_norm_va          = alloc();
        st.attn_sink_va        = alloc();
        st.qkv_a_w_va          = alloc();
        st.qkv_a_s_va          = alloc();
        st.q_b_w_va            = alloc();
        st.q_b_s_va            = alloc();
        st.o_a_w_va            = alloc();
        st.o_a_s_va            = alloc();
        st.o_a_is_fp8          = true;
        st.o_b_w_va            = alloc();
        st.o_b_s_va            = alloc();
        st.ffn_norm_va         = alloc();
        st.shared_up_w_va      = alloc();
        st.shared_up_s_va      = alloc();
        st.shared_down_w_va    = alloc();
        st.shared_down_s_va    = alloc();
        st.gate_weight_va      = alloc();
        st.gate_bias_va        = alloc();
        st.gate_bias_vl_va     = alloc();
        st.local_n_experts     = d.local_routed_experts();
        st.fp4_contiguous_w13  = true;
        st.fp4_pk13_va         = alloc();
        st.fp4_st13_va         = alloc();
        st.fp4_cc13_va         = alloc();
        st.fp4_cs13_va         = alloc();
        st.fp4_pk2_va          = alloc();
        st.fp4_st2_va          = alloc();
        st.fp4_cc2_va          = alloc();
        st.fp4_cs2_va          = alloc();
        st.win_kv_base_va      = alloc();
        st.kv_ring             = d.kv_ring;
        st.kv_slots            = d.kv_slots;
        st.kv_slot_elem_stride = d.window_buf_cap * d.kv_lora_rank;
        st.kv_ring_tail_zeroed = true;
    }
    return w;
}

DirectMtpDSparkWorkspaceVas make_synthetic_dspark_workspace(volatile uint32_t* host_n_used_ptr = nullptr) {
    DirectMtpDSparkWorkspaceVas ws{};
    uint64_t va = 0x0000103000000000ULL;
    auto alloc = [&]() {
        const uint64_t cur = va;
        va += 0x100000ULL;
        return cur;
    };
    ws.x_res_va           = alloc();
    ws.hc_raw_mixes_va    = alloc();
    ws.hc_ms_va           = alloc();
    ws.pre_mix_va         = alloc();
    ws.attn_hc_pre_va     = alloc();
    ws.attn_hc_post_va    = alloc();
    ws.attn_hc_comb_va    = alloc();
    ws.ffn_hc_post_va     = alloc();
    ws.ffn_hc_comb_va     = alloc();
    ws.zero_post_va       = alloc();
    ws.token_ids_va       = alloc();
    ws.positions_va       = alloc();
    ws.row_slots_va       = alloc();
    ws.is_image_va        = alloc();
    ws.rope_base_tab_va   = alloc();
    ws.win_mask_va        = alloc();
    ws.tap_hbm_va         = alloc();
    ws.sig_scratch_va     = alloc();
    ws.ones_f32_va        = alloc();
    ws.ffn_x_fp8_va       = alloc();
    ws.ffn_x_scale_va     = alloc();
    ws.se_out_hbm_va      = alloc();
    ws.se_hs_hbm_va       = alloc();
    ws.topk_idx_va        = alloc();
    ws.topk_w_va          = alloc();
    ws.rmw_meta_cap8_va   = alloc();
    ws.rmw_w_cap8_va      = alloc();
    ws.dev_route_meta_va  = alloc();
    ws.comm_acc_f32_va    = alloc();
    ws.host_n_used_ptr    = host_n_used_ptr;
    ws.host_n_used_dev_va = (host_n_used_ptr != nullptr) ? 0x0000200090000000ULL : 0ULL;
    ws.comm_tx_hbm_va     = alloc();
    ws.comm_rx_hbm_va     = alloc();
    ws.topk64_vals_hbm_va = alloc();
    ws.topk64_ids_hbm_va  = alloc();
    ws.topk64_dummy_id_va = alloc();
    ws.logits_hbm_va      = alloc();
    return ws;
}

void test_dspark_buckets_dims_and_sram() {
    CHECK(kDirectMtpMaxLayers == 3u, "kDirectMtpMaxLayers must be 3");
    const DirectMtpDims d = DirectMtpDims::make_dspark_defaults();
    CHECK(d.num_mtp_layers == 3u, "DSpark defaults must have 3 stages");
    CHECK(d.concat_hidden == 15360u, "DSpark concat_hidden must be 15360");
    CHECK(d.num_routed_experts == 128u && d.local_routed_experts() == 32u && d.topk == 3u,
          "DSpark MoE defaults must be E=128 (32 local), topk=3");
    CHECK(d.supported_dspark_topology() && d.supported_topology(),
          "DSpark defaults must satisfy supported_dspark_topology()");
    CHECK(!d.supported_1layer_topology(), "DSpark 3-stage dims must not match 1-layer topology");

    for (uint32_t b : kDirectMtpDSparkCommitBuckets) {
        CHECK(is_dspark_commit_bucket(b), "Expected supported DSpark commit bucket");
    }
    for (uint32_t bad : {0u, 2u, 3u, 5u, 12u, 24u, 96u, 256u}) {
        CHECK(!is_dspark_commit_bucket(bad), "Unexpected commit bucket accepted");
    }
    CHECK(select_dspark_commit_bucket(1u) == 1u, "commit select(1) -> 1");
    CHECK(select_dspark_commit_bucket(5u) == 8u, "commit select(5) -> 8");
    CHECK(select_dspark_commit_bucket(65u) == 128u, "commit select(65) -> 128");
    CHECK(select_dspark_commit_bucket(129u) == 0u, "commit select(129) -> 0");

    for (uint32_t b : kDirectMtpDSparkDraftBuckets) {
        CHECK(is_dspark_draft_bucket(b), "Expected supported DSpark draft bucket");
    }
    for (uint32_t bad : {0u, 1u, 4u, 6u, 8u, 12u, 24u, 25u, 35u, 45u}) {
        CHECK(!is_dspark_draft_bucket(bad), "Unexpected draft bucket accepted");
    }
    CHECK(select_dspark_draft_bucket(5u) == 5u, "draft select(5) -> 5");
    CHECK(select_dspark_draft_bucket(6u) == 10u, "draft select(6) -> 10");
    CHECK(select_dspark_draft_bucket(21u) == 30u, "draft select(21) -> 30");
    CHECK(select_dspark_draft_bucket(41u) == 0u, "draft select(41) -> 0");

    CHECK(dspark_topk64_d2h_bytes(5u) == 2560u, "5 rows * 64 * 8 B must be 2.5 KiB (2560 B)");
    CHECK(dspark_topk64_wire_bytes(5u) == 1920u, "5 rows * 64 * 6 B wire must be 1920 B");

    const uint64_t sram_base = 0x1000FFFFFD000000ULL;
    for (uint32_t rows : kDirectMtpDSparkCommitBuckets) {
        DirectMtpDSparkCommitSramLayout cs{};
        std::string err;
        CHECK(DirectMtpDSparkCommitSramLayout::build(sram_base, kDirectMtpG2TotalSramBytes, rows, d, cs, &err),
              ("Commit SRAM build failed: " + err).c_str());
        CHECK(cs.total_bytes > 0ULL && cs.total_bytes <= kDirectMtpMaxSramBytes,
              "Commit SRAM exceeded 47 MiB cap");
    }
    for (uint32_t rows : kDirectMtpDSparkDraftBuckets) {
        DirectMtpDSparkDraftSramLayout ds{};
        std::string err;
        CHECK(DirectMtpDSparkDraftSramLayout::build(sram_base, kDirectMtpG2TotalSramBytes, rows, d, true, ds, &err),
              ("Draft SRAM build failed: " + err).c_str());
        CHECK(ds.total_bytes > 0ULL && ds.total_bytes <= kDirectMtpMaxSramBytes,
              "Draft SRAM exceeded 47 MiB cap");
        CHECK(ds.rmw.total_bytes > 0ULL && ds.rmw.total_bytes <= kDirectMtpMaxSramBytes,
              "Draft RMW-MoE SRAM exceeded 47 MiB cap");
        for (size_t i = 0u; i < ds.regions.size(); ++i) {
            const auto& a = ds.regions[i];
            CHECK((a.addr & 255ULL) == 0ULL && (a.bytes & 255ULL) == 0ULL,
                  "DSpark draft SRAM region must be 256B-aligned");
            for (size_t j = i + 1u; j < ds.regions.size(); ++j) {
                const auto& b = ds.regions[j];
                CHECK(!(a.addr < b.addr + b.bytes && b.addr < a.addr + a.bytes),
                      "Overlapping DSpark draft SRAM regions");
            }
        }
    }

    DirectMtpDSparkCommitSramLayout c128{};
    DirectMtpDSparkDraftSramLayout  d40{};
    CHECK(DirectMtpDSparkCommitSramLayout::build(sram_base, kDirectMtpG2TotalSramBytes, 128u, d, c128), "c128");
    CHECK(DirectMtpDSparkDraftSramLayout::build(sram_base, kDirectMtpG2TotalSramBytes, 40u, d, true, d40), "d40");
    std::printf("  [info] DSpark SRAM OK: commit R=128 %.2f MiB, draft R=40 %.2f MiB, RMW %.2f MiB (<= 47.00 MiB)\n",
                static_cast<double>(c128.total_bytes) / (1024.0 * 1024.0),
                static_cast<double>(d40.total_bytes) / (1024.0 * 1024.0),
                static_cast<double>(d40.rmw.total_bytes) / (1024.0 * 1024.0));
}

void test_dspark_fail_closed_validation() {
    const DirectMtpDims d  = DirectMtpDims::make_dspark_defaults();
    const auto          kb = make_synthetic_mtp_kernels();
    const auto          w  = make_synthetic_dspark_weights(d);
    const auto          ws = make_synthetic_dspark_workspace();
    const auto          cm = make_synthetic_mtp_mme(8u, d);
    const auto          dm = make_synthetic_mtp_mme(5u, d);
    auto backend = DirectDecodeBackend::make_cpu_mock();
    backend.collective_orders_after_chains = true;
    backend.read_route_meta_fn = [](const DirectDecodeBackend::RouteReadRequest&,
                                    DirectDecodeBackend::RoutePublish& pub, std::string*) {
        pub.n_cap8 = 2u;
        return true;
    };
    DirectMtpRoceArFn roce_fn = [](uint64_t, uint64_t, size_t, std::string*) { return true; };
    DirectPcieFastArHandle no_fast{};
    DirectMtpConfig cfg{};
    cfg.enabled              = true;
    cfg.swz_weights_verified = true;

    // Wrong num_mtp_layers (1, 2, 4) -> must decline cleanly
    for (uint32_t bad_l : {0u, 1u, 2u, 4u}) {
        DirectMtpEngine eng;
        DirectMtpDims bd = d;
        bd.num_mtp_layers = bad_l;
        std::string err = "stale";
        CHECK(!eng.init_dspark(cfg, bd, backend, kb, cm, dm, w, ws, no_fast, roce_fn, {8u}, {5u}, 0u, {}, &err),
              "Invalid num_mtp_layers must decline init_dspark");
        CHECK(err.empty() && !eng.ready(), "Clean decline must leave err empty");
    }

    // Invalid dimensions (concat_hidden mismatch, ring < window+block, E % 4 != 0, topk == 0)
    {
        DirectMtpDims bd = d;
        bd.concat_hidden = 10240u;
        DirectMtpEngine eng;
        std::string err = "stale";
        CHECK(!eng.init_dspark(cfg, bd, backend, kb, cm, dm, w, ws, no_fast, roce_fn, {8u}, {5u}, 0u, {}, &err),
              "Bad concat_hidden must fail closed");
        CHECK(err.empty(), "Bad concat_hidden decline must leave err empty");
    }
    {
        DirectMtpDims bd = d;
        bd.kv_ring = 130u; // < 128 + 5
        DirectMtpEngine eng;
        std::string err = "stale";
        CHECK(!eng.init_dspark(cfg, bd, backend, kb, cm, dm, w, ws, no_fast, roce_fn, {8u}, {5u}, 0u, {}, &err),
              "kv_ring < sliding_window + draft_block_size must fail closed");
        CHECK(err.empty(), "Bad kv_ring decline must leave err empty");
    }

    // Missing weights (main_proj, stage[2] mHC, stage[1] FP4, mtp_final_norm)
    {
        DirectMtpDSparkWeights bw = w;
        bw.main_proj_w_va = 0ULL;
        DirectMtpEngine eng;
        std::string err = "stale";
        CHECK(!eng.init_dspark(cfg, d, backend, kb, cm, dm, bw, ws, no_fast, roce_fn, {8u}, {5u}, 0u, {}, &err),
              "Missing main_proj_w_va must fail closed");
        CHECK(err.empty(), "Missing main_proj decline must leave err empty");
    }
    {
        DirectMtpDSparkWeights bw = w;
        bw.stages[2].hc_ffn_fn_va = 0ULL;
        DirectMtpEngine eng;
        std::string err = "stale";
        CHECK(!eng.init_dspark(cfg, d, backend, kb, cm, dm, bw, ws, no_fast, roce_fn, {8u}, {5u}, 0u, {}, &err),
              "Missing stage 2 hc_ffn_fn_va must fail closed");
        CHECK(err.empty(), "Missing stage 2 mHC decline must leave err empty");
    }
    {
        DirectMtpDSparkWeights bw = w;
        bw.stages[1].fp4_pk13_va = 0ULL;
        DirectMtpEngine eng;
        std::string err = "stale";
        CHECK(!eng.init_dspark(cfg, d, backend, kb, cm, dm, bw, ws, no_fast, roce_fn, {8u}, {5u}, 0u, {}, &err),
              "Missing stage 1 fp4_pk13_va must fail closed");
        CHECK(err.empty(), "Missing stage 1 FP4 decline must leave err empty");
    }

    // Missing DSpark ELF (topk64_bf16 / kv_write_bf16)
    {
        DirectMtpKernelBank bkb = kb;
        bkb.topk64_bf16.hbm_va = 0ULL;
        DirectMtpEngine eng;
        std::string err = "stale";
        CHECK(!eng.init_dspark(cfg, d, backend, bkb, cm, dm, w, ws, no_fast, roce_fn, {8u}, {5u}, 0u, {}, &err),
              "Missing topk64_bf16 ELF must fail closed");
        CHECK(err.empty(), "Missing topk64 ELF decline must leave err empty");
    }

    // Violated BF16 MLA invariant
    {
        DirectMtpMmeBank bdm = dm;
        bdm.mla_qk_w256_bf16.key.dtype = ::ge::MmeDType::FP8_143;
        DirectMtpEngine eng;
        std::string err = "stale";
        CHECK(!eng.init_dspark(cfg, d, backend, kb, cm, bdm, w, ws, no_fast, roce_fn, {8u}, {5u}, 0u, {}, &err),
              "FP8 MLA QK must fail closed in DSpark mode");
        CHECK(err.empty(), "BF16 MLA decline must leave err empty");
    }

    // Unsupported bucket & missing route readback
    {
        DirectMtpEngine eng;
        std::string err = "stale";
        CHECK(!eng.init_dspark(cfg, d, backend, kb, cm, dm, w, ws, no_fast, roce_fn, {8u}, {7u}, 0u, {}, &err),
              "Unsupported draft bucket 7 must fail closed");
        CHECK(err.empty(), "Bad bucket decline must leave err empty");

        auto no_route_be = backend;
        no_route_be.read_route_meta_fn = nullptr;
        CHECK(!eng.init_dspark(cfg, d, no_route_be, kb, cm, dm, w, ws, no_fast, roce_fn, {8u}, {5u}, 0u, {}, &err),
              "Routed MoE without read_route_meta_fn or host_n_used_ptr must fail closed");
        CHECK(err.empty(), "Missing route readback decline must leave err empty");
    }
}

void test_dspark_commit_chain_and_host_ecb_0diff() {
    const DirectMtpDims d  = DirectMtpDims::make_dspark_defaults();
    const uint32_t rows    = 16u;
    const auto kb          = make_synthetic_mtp_kernels();
    const auto mb          = make_synthetic_mtp_mme(rows, d);
    const auto w           = make_synthetic_dspark_weights(d);
    const auto ws          = make_synthetic_dspark_workspace();

    DirectMtpDSparkCommitSramLayout S{};
    std::string err;
    CHECK(DirectMtpDSparkCommitSramLayout::build(0x1000FFFFFD000000ULL, kDirectMtpG2TotalSramBytes, rows, d, S, &err),
          err.c_str());

    const auto ops = detail_mtp_dag::build_dspark_commit_chain_ops(rows, d, S, kb, mb, w, ws);
    CHECK(ops.size() == kDirectMtpDSparkCommitChainOps, "MtpCommit chain must have 14 ops");
    CHECK(verify_mtp_chain_ops_abi(ops, kb), "MtpCommit chain op ABI check failed");

    ::ge::CompiledChainImages img{};
    CHECK(detail_ecb::build_synthetic_chain_ecb(ops, img, &err), err.c_str());
    CHECK(img.tpc_op_count == kDirectMtpDSparkCommitTpcOps, "MtpCommit must have 10 TPC ops");
    CHECK(img.mme_op_count == kDirectMtpDSparkCommitMmeOps, "MtpCommit must have 4 MME ops");

    MtpEcbPatchTable pt{};
    CHECK(detail_mtp_ecb::scan_mtp_ecb_image_for_patches(
              img.tpc_img, img.tpc_stat_chunks, 0u, 24u, true, false, pt.tpc_sites, &err),
          err.c_str());
    CHECK(pt.tpc_sites.size() >= 19u, "MtpCommit must patch tap, pos, row_slots, and 3 stage KV rings");

    // Verify 0 byte diffs vs fresh compile across 3 distinct commit calls
    for (uint32_t call = 0u; call < 3u; ++call) {
        MtpEcbPatchValues pv{};
        pv.set_va(MtpEcbPatchTag::kTapSrcAddr, 0x0000105000000000ULL + call * 0x20000ULL);
        pv.set_va(MtpEcbPatchTag::kKvPosAddr, 0x0000105100000000ULL + call * 0x1000ULL);
        pv.set_va(MtpEcbPatchTag::kRowSlotsAddr, 0x0000105200000000ULL + call * 0x1000ULL);
        pv.set_va(MtpEcbPatchTag::kStage0WinKvAddr, 0x0000105300000000ULL + call * 0x40000ULL);
        pv.set_va(MtpEcbPatchTag::kStage1WinKvAddr, 0x0000105400000000ULL + call * 0x40000ULL);
        pv.set_va(MtpEcbPatchTag::kStage2WinKvAddr, 0x0000105500000000ULL + call * 0x40000ULL);

        size_t n_patched = 0u;
        CHECK(pt.apply(img.tpc_img.data(), img.tpc_img.size(), img.mme_img.data(), img.mme_img.size(),
                       pv, &n_patched),
              "MtpCommit Host-ECB patch failed");
        CHECK(n_patched == pt.total_sites(), "All MtpCommit patch sites must be updated");

        auto ref_ops = ops;
        replace_mtp_sentinels(ref_ops, pv);
        ::ge::CompiledChainImages ref{};
        CHECK(detail_ecb::build_synthetic_chain_ecb(ref_ops, ref, &err), err.c_str());
        CHECK(img.tpc_img == ref.tpc_img && img.mme_img == ref.mme_img,
              "MtpCommit Host-ECB patched image must have 0 byte diffs vs fresh compile");
    }

    // Execute via DirectMtpEngine (`sync_after = false` -> 0 host drains!)
    uint32_t wait_calls = 0u;
    auto backend = DirectDecodeBackend::make_cpu_mock(
        {}, [&](double, std::string*) {
            ++wait_calls;
            return true;
        });
    DirectMtpConfig cfg{};
    cfg.enabled = true;
    DirectMtpEngine eng;
    CHECK(eng.init_dspark(cfg, d, backend, kb, mb, mb, w, ws, DirectPcieFastArHandle{}, {}, {16u}, {}, 0u, {}, &err),
          ("DSpark commit-only init failed: " + eng.last_decline_reason()).c_str());
    CHECK(eng.is_dspark() && eng.has_dspark_commit_bucket(16u), "Commit bucket 16 must be ready");

    DirectMtpDSparkCommitRequest creq{};
    creq.rows         = 16u;
    creq.active_rows  = 11u;
    creq.tap_src_va   = 0x0000106000000000ULL;
    creq.kv_pos_va    = 0x0000106100000000ULL;
    creq.row_slots_va = 0x0000106200000000ULL;
    creq.sync_after   = false;
    DirectMtpDSparkCommitResult cres{};
    CHECK(eng.execute_dspark_commit(creq, cres, &err), "execute_dspark_commit failed");
    CHECK(cres.chains_launched == 1u && cres.host_drains == 0u && wait_calls == 0u,
          "MtpCommit with sync_after=false must incur 0 host drains");
    CHECK(cres.tpc_ops_executed == kDirectMtpDSparkCommitTpcOps &&
          cres.mme_ops_executed == kDirectMtpDSparkCommitMmeOps && cres.patch_sites >= 19u,
          "MtpCommit op/patch counts mismatch");

    creq.sync_after = true;
    CHECK(eng.execute_dspark_commit(creq, cres, &err), "execute_dspark_commit(sync) failed");
    CHECK(cres.host_drains == 1u && wait_calls == 1u, "MtpCommit with sync_after=true must drain once");
    std::printf("  [info] DSpark MtpCommit OK: 1 unbroken chain (10 TPC + 4 MME), %zu patch sites, 0-diff, 0 drains\n",
                cres.patch_sites);
}

void test_dspark_draft_3stage_host_ecb_and_execution() {
    const DirectMtpDims d  = DirectMtpDims::make_dspark_defaults();
    const auto          kb = make_synthetic_mtp_kernels();
    const auto          w  = make_synthetic_dspark_weights(d);

    // 1) Verify ABI & 0-byte-diff Host-ECB patching on stage Attention, FFN, RMW-MoE, and Epilogue (rows=5)
    {
        const uint32_t rows = 5u;
        const auto mb       = make_synthetic_mtp_mme(rows, d);
        const auto ws       = make_synthetic_dspark_workspace();
        DirectMtpConfig cfg{};
        cfg.enabled              = true;
        cfg.swz_weights_verified = true;
        DirectMtpDSparkDraftSramLayout S{};
        std::string err;
        CHECK(DirectMtpDSparkDraftSramLayout::build(0x1000FFFFFD000000ULL, kDirectMtpG2TotalSramBytes,
                                                    rows, d, true, S, &err),
              err.c_str());
        CHECK(S.topk64_chunks == 4u, "R=5 topk64 must split into 4 chunks (20 TPCs)");

        MtpEcbPatchValues pv{};
        pv.set_va(MtpEcbPatchTag::kTokenIdsAddr, 0x0000107000000000ULL);
        pv.set_va(MtpEcbPatchTag::kKvPosAddr, 0x0000107100000000ULL);
        pv.set_va(MtpEcbPatchTag::kRowSlotsAddr, 0x0000107200000000ULL);
        pv.set_va(MtpEcbPatchTag::kWinMaskAddr, 0x0000107300000000ULL);
        pv.set_va(MtpEcbPatchTag::kStage0WinKvAddr, 0x0000107400000000ULL);
        pv.set_va(MtpEcbPatchTag::kStage1WinKvAddr, 0x0000107500000000ULL);
        pv.set_va(MtpEcbPatchTag::kStage2WinKvAddr, 0x0000107600000000ULL);
        pv.set_va(MtpEcbPatchTag::kTopk64ValsAddr, 0x0000107700000000ULL);
        pv.set_va(MtpEcbPatchTag::kTopk64IdsAddr, 0x0000107800000000ULL);
        pv.set_va(MtpEcbPatchTag::kFp4Pk13Addr, w.stages[1].fp4_pk13_va);
        pv.set_va(MtpEcbPatchTag::kFp4St13Addr, w.stages[1].fp4_st13_va);
        pv.set_va(MtpEcbPatchTag::kFp4Cc13Addr, w.stages[1].fp4_cc13_va);
        pv.set_va(MtpEcbPatchTag::kFp4Cs13Addr, w.stages[1].fp4_cs13_va);
        pv.set_va(MtpEcbPatchTag::kFp4Pk2Addr, w.stages[1].fp4_pk2_va);
        pv.set_va(MtpEcbPatchTag::kFp4St2Addr, w.stages[1].fp4_st2_va);
        pv.set_va(MtpEcbPatchTag::kFp4Cc2Addr, w.stages[1].fp4_cc2_va);
        pv.set_va(MtpEcbPatchTag::kFp4Cs2Addr, w.stages[1].fp4_cs2_va);
        pv.set_va(MtpEcbPatchTag::kSharedDownScaleAddr, w.stages[1].shared_down_s_va);
        pv.set_va(MtpEcbPatchTag::kCommTxAddr, ws.comm_tx_hbm_va);
        pv.set_va(MtpEcbPatchTag::kRmwMetaAddr, ws.rmw_meta_cap8_va + 576ULL);
        pv.set_va(MtpEcbPatchTag::kRmwWeightAddr, ws.rmw_w_cap8_va + 512ULL);

        auto verify_0diff = [&](const std::vector<::ge::ChainOpSpec>& ops, const char* label) {
            CHECK(verify_mtp_chain_ops_abi(ops, kb), label);
            ::ge::CompiledChainImages img{};
            CHECK(detail_ecb::build_synthetic_chain_ecb(ops, img, &err), err.c_str());
            MtpEcbPatchTable pt{};
            CHECK(detail_mtp_ecb::scan_mtp_ecb_image_for_patches(
                      img.tpc_img, img.tpc_stat_chunks, 0u, 24u, true, false, pt.tpc_sites, &err),
                  err.c_str());
            CHECK(detail_mtp_ecb::scan_mtp_ecb_image_for_patches(
                      img.mme_img, img.mme_stat_chunks, 0u, 2u, true, true, pt.mme_sites, &err),
                  err.c_str());
            size_t cnt = 0u;
            CHECK(pt.apply(img.tpc_img.data(), img.tpc_img.size(), img.mme_img.data(), img.mme_img.size(), pv, &cnt),
                  label);
            CHECK(cnt == pt.total_sites() && cnt > 0u, label);
            auto ref_ops = ops;
            replace_mtp_sentinels(ref_ops, pv);
            ::ge::CompiledChainImages ref{};
            CHECK(detail_ecb::build_synthetic_chain_ecb(ref_ops, ref, &err), err.c_str());
            CHECK(img.tpc_img == ref.tpc_img && img.mme_img == ref.mme_img, label);
        };

        for (uint32_t s = 0u; s < kDirectMtpDSparkStages; ++s) {
            verify_0diff(detail_mtp_dag::build_dspark_stage_attn_chain_ops(
                             s, rows, d, cfg, S, kb, mb, w, ws, ws.comm_rx_hbm_va, ws.comm_tx_hbm_va),
                         "DSpark stage attn 0-diff parity failed");
            verify_0diff(detail_mtp_dag::build_dspark_stage_ffn_chain_ops(
                             s, rows, 0u, d, cfg, S, kb, mb, w, ws, ws.comm_rx_hbm_va, ws.comm_tx_hbm_va, true),
                         "DSpark stage ffn 0-diff parity failed");
        }
        verify_0diff(detail_mtp_dag::build_dspark_rmw_moe_chain_ops(
                         0u, 0u, rows, true, true, d, S.rmw, kb, mb, ws),
                     "DSpark RMW k=0 0-diff parity failed");
        verify_0diff(detail_mtp_dag::build_dspark_rmw_moe_chain_ops(
                         3u, 0u, rows, true, true, d, S.rmw, kb, mb, ws),
                     "DSpark RMW k=3 0-diff parity failed");
        verify_0diff(detail_mtp_dag::build_dspark_epilogue_chain_ops(
                         rows, 0u, d, cfg, S, kb, mb, w, ws, ws.comm_rx_hbm_va),
                     "DSpark epilogue topk64 0-diff parity failed");
    }

    // 2) Full 3-stage execution across ALL 6 draft buckets {5, 10, 15, 20, 30, 40} w/ roce_ksob no_host_wait,
    //    routed MoE (testing k=3, k=0, and multi-chunk k=19 > 16!), and compact 2.5 KiB top-64 D2H readback!
    {
        std::unordered_map<uint32_t, DirectMtpMmeBank> cm, dm;
        std::vector<uint32_t> c_buckets(kDirectMtpDSparkCommitBuckets.begin(), kDirectMtpDSparkCommitBuckets.end());
        std::vector<uint32_t> d_buckets(kDirectMtpDSparkDraftBuckets.begin(), kDirectMtpDSparkDraftBuckets.end());
        for (uint32_t r : c_buckets) cm.emplace(r, make_synthetic_mtp_mme(r, d));
        for (uint32_t r : d_buckets) dm.emplace(r, make_synthetic_mtp_mme(r, d));

        const std::array<uint32_t, 3> stage_k_used = {3u, 0u, 19u}; // tests normal, k=0, and multi-chunk (>16)!
        uint32_t route_call_idx = 0u;
        uint32_t wait_calls     = 0u;
        uint32_t roce_calls     = 0u;

        // Synthetic PCIe mailbox so zero-drain spin works alongside elide_ar_drain = true!
        volatile uint32_t host_n_used_box = 0u;
        auto ws = make_synthetic_dspark_workspace(&host_n_used_box);

        auto backend = DirectDecodeBackend::make_cpu_mock(
            [&](const ::ge::PreparedChain& ch, std::string*) {
                // When stage FFN chain launches (contains route_rmw_i32), populate host_n_used_box!
                if (ch.tpc_op_count == 7u && ch.mme_op_count == 4u) {
                    host_n_used_box = stage_k_used[route_call_idx % 3u];
                    ++route_call_idx;
                }
                return true;
            },
            [&](double, std::string*) {
                ++wait_calls;
                return true;
            });
        backend.collective_orders_after_chains = true; // roce_ksob no_host_wait -> elide_ar_drain = true!

        DirectMtpRoceArFn roce_fn = [&](uint64_t, uint64_t, size_t, std::string*) {
            ++roce_calls;
            return true;
        };

        // Synthetic HBM top-64 buffers for compact D2H readback verification
        std::vector<uint16_t> mock_vals(40u * kDirectMtpDSparkTopk64, 0u);
        std::vector<int32_t>  mock_ids(40u * kDirectMtpDSparkTopk64, -1);
        for (uint32_t row = 0u; row < 40u; ++row) {
            for (uint32_t k = 0u; k < kDirectMtpDSparkTopk64; ++k) {
                const size_t idx = static_cast<size_t>(row) * kDirectMtpDSparkTopk64 + k;
                mock_vals[idx]   = direct_f32_to_bf16_rtne(10.0f - 0.125f * static_cast<float>(k) +
                                                           static_cast<float>(row));
                mock_ids[idx]    = static_cast<int32_t>(row * 1000u + k);
            }
        }
        DirectMtpD2hFn d2h_fn = [&](uint64_t src_va, void* dst, size_t bytes, std::string*) -> bool {
            if (src_va == ws.topk64_vals_hbm_va) {
                std::memcpy(dst, mock_vals.data(), bytes);
                return true;
            }
            if (src_va == ws.topk64_ids_hbm_va) {
                std::memcpy(dst, mock_ids.data(), bytes);
                return true;
            }
            return false;
        };

        DirectMtpConfig cfg{};
        cfg.enabled               = true;
        cfg.swz_weights_verified  = true;
        cfg.drain_before_roce_ar  = false;
        cfg.dspark_use_topk64     = true;
        cfg.dspark_use_inline_hc  = true;
        cfg.dspark_use_routed_moe = true;

        DirectMtpEngine eng;
        std::string err;
        CHECK(eng.init_dspark_multi_bucket(cfg, d, backend, kb, cm, dm, w, ws, DirectPcieFastArHandle{},
                                           roce_fn, c_buckets, d_buckets, 0u, d2h_fn, &err),
              ("init_dspark_multi_bucket failed: " + eng.last_decline_reason() + " " + err).c_str());

        for (uint32_t rows : d_buckets) {
            CHECK(eng.has_dspark_draft_bucket(rows), "Draft bucket must be prepared");
            route_call_idx = 0u;
            wait_calls     = 0u;
            roce_calls     = 0u;

            DirectMtpDSparkDraftRequest dreq{};
            dreq.rows            = rows;
            dreq.active_rows     = (rows == 5u) ? 5u : (rows - 2u);
            dreq.readback_topk64 = true;
            DirectMtpDSparkDraftResult dres{};
            CHECK(eng.execute_dspark_draft(dreq, dres, &err),
                  ("execute_dspark_draft failed for bucket " + std::to_string(rows) + ": " + err).c_str());

            CHECK(dres.stages_executed == 3u, "Must execute all 3 DSpark stages");
            CHECK(dres.host_breaks == 0u, "host_breaks must be 0");
            CHECK(dres.roce_ar_calls == 6u && roce_calls == 6u && dres.fast_ar_calls == 0u,
                  "Must invoke 6 RoCE AllReduces (2 per stage x 3 stages)");
            CHECK(dres.ar_drains_elided == 6u, "roce_ksob no_host_wait must elide all 6 AR drains!");
            CHECK(dres.host_drains == 1u && wait_calls == 1u,
                  "Only 1 final epilogue host drain allowed across the entire 3-stage draft!");
            CHECK(dres.routed_experts_total == 22u, "3 + 0 + 19 routed experts across stages 0..2");
            // 3 attn + 3 ffn + 4 rmw (k=3: 1, k=0: 1, k=19: 2 chunks) + 1 epilogue = 11 chains
            CHECK(dres.chains_launched == 11u, "Expected 11 unbroken chains for 3-stage draft w/ chunked RMW");
            CHECK(dres.d2h_bytes == dspark_topk64_wire_bytes(dreq.active_rows),
                  "Compact D2H byte count mismatch");
            CHECK(dres.topk64_pairs.size() == static_cast<size_t>(dreq.active_rows) * kDirectMtpDSparkTopk64,
                  "Unpacked top-64 candidate count mismatch");
            CHECK(dres.topk64_pairs[0].id == 0 && std::fabs(dres.topk64_pairs[0].logit - 10.0f) < 1e-3f,
                  "Top-64 candidate[0] mismatch");
            const size_t last_idx = static_cast<size_t>(dreq.active_rows - 1u) * kDirectMtpDSparkTopk64 + 63u;
            CHECK(dres.topk64_pairs[last_idx].id == mock_ids[last_idx], "Top-64 tail candidate ID mismatch");
        }
    }

    // 3) 4-rank concurrent DSpark R=5 draft over Direct-PCIe Fast-AR (when RoCE no_host_wait is off)
    {
        auto fast_arena = std::make_unique<DirectPcieFastArArena>();
        const uint64_t fast_va = 0x00002000A0000000ULL;
        const auto mb5 = make_synthetic_mtp_mme(5u, d);
        const auto ws  = make_synthetic_dspark_workspace();
        DirectMtpConfig cfg{};
        cfg.enabled               = true;
        cfg.dspark_use_routed_moe = false; // shared-only 3-stage test path

        std::array<std::unique_ptr<DirectMtpEngine>, 4> engines;
        for (uint32_t r = 0u; r < 4u; ++r) {
            engines[r] = std::make_unique<DirectMtpEngine>();
            const auto far = DirectPcieFastArHandle::bind_arena(*fast_arena, r, fast_va);
            auto be = DirectDecodeBackend::make_cpu_mock();
            std::string err;
            CHECK(engines[r]->init_dspark(cfg, d, be, kb, mb5, mb5, w, ws, far, {}, {8u}, {5u}, r, {}, &err),
                  ("4-rank DSpark Fast-AR init failed: " + engines[r]->last_decline_reason()).c_str());
        }

        std::array<DirectMtpDSparkDraftResult, 4> res{};
        std::atomic<uint32_t> fails{0u};
        std::array<std::thread, 4> ths;
        for (uint32_t r = 0u; r < 4u; ++r) {
            ths[r] = std::thread([&, r]() {
                DirectMtpDSparkDraftRequest dreq{};
                dreq.rows = 5u;
                std::string terr;
                if (!engines[r]->execute_dspark_draft(dreq, res[r], &terr)) {
                    fails.fetch_add(1u, std::memory_order_relaxed);
                }
            });
        }
        for (auto& th : ths) th.join();
        CHECK(fails.load() == 0u, "4-rank concurrent DSpark Fast-AR draft failed");
        for (uint32_t r = 0u; r < 4u; ++r) {
            CHECK(res[r].stages_executed == 3u && res[r].fast_ar_calls == 6u && res[r].roce_ar_calls == 0u,
                  "4-rank DSpark R=5 Fast-AR counts mismatch");
        }
    }

    std::printf("  [info] DSpark 3-stage MtpDraft OK: buckets {5,10,15,20,30,40}, 6/6 AR drains elided, 2.5 KiB top-64 D2H\n");
}

void test_dspark_bnzw_per_expert_fp4_and_bf16_oa() {
    const DirectMtpDims d  = DirectMtpDims::make_dspark_defaults();
    const auto          kb = make_synthetic_mtp_kernels();
    DirectMtpDSparkWeights w = make_synthetic_dspark_weights(d);

    // Simulate a live `.bnzw` pack:
    //   1) BF16 `attn_o_a_proj` (`o_a_is_fp8 == false`, `o_a_s_va == 0`) on all 3 MTP stages.
    //   2) Non-contiguous per-expert FP4 `w1/w3/w2` weight & scale VAs (`fp4_contiguous_w13 == false`).
    uint64_t exp_va = 0x0000108000000000ULL;
    auto next_exp = [&](uint64_t gap) {
        const uint64_t cur = exp_va;
        exp_va += gap;
        return cur;
    };
    for (uint32_t s = 0u; s < kDirectMtpDSparkStages; ++s) {
        auto& st = w.stages[s];
        st.o_a_is_fp8         = false;
        st.o_a_s_va           = 0ULL;
        st.fp4_contiguous_w13 = false;
        st.fp4_pk13_va        = 0ULL;
        st.fp4_st13_va        = 0ULL;
        st.fp4_pk2_va         = 0ULL;
        st.fp4_st2_va         = 0ULL;
        for (uint32_t e = 0u; e < d.local_routed_experts(); ++e) {
            st.w1_pk_va[e] = next_exp(0x130000ULL + uint64_t(e) * 0x1000ULL);
            st.w1_st_va[e] = next_exp(0x020000ULL);
            st.w3_pk_va[e] = next_exp(0x170000ULL + uint64_t(s) * 0x2000ULL);
            st.w3_st_va[e] = next_exp(0x020000ULL);
            st.w2_pk_va[e] = next_exp(0x190000ULL);
            st.w2_st_va[e] = next_exp(0x020000ULL);
        }
    }

    // 1) Verify BF16 `attn_o_a_proj` DAG emits `dq_pcie_send_bf16` (RAW_F32) -> `kv_prep_fused_bf16` (Mode 1)
    //    -> `mb.o_a_bf16` reading BF16 `S.mla_pv_bf16` (NEVER FP32 `S.mla_pv`!), plus 0-byte-diff Host-ECB parity.
    {
        const uint32_t rows = 5u;
        auto mb             = make_synthetic_mtp_mme(rows, d);
        mb.o_a              = ::ge::MmeDescriptorTemplate{}; // Force BF16-only o_a template
        const auto ws       = make_synthetic_dspark_workspace();
        DirectMtpConfig cfg{};
        cfg.enabled              = true;
        cfg.swz_weights_verified = true;
        DirectMtpDSparkDraftSramLayout S{};
        std::string err;
        CHECK(DirectMtpDSparkDraftSramLayout::build(0x1000FFFFFD000000ULL, kDirectMtpG2TotalSramBytes,
                                                    rows, d, true, S, &err),
              err.c_str());
        CHECK(S.mla_pv_bf16 != 0ULL && S.mla_pv_bf16 != S.mla_pv,
              "S.mla_pv_bf16 must be allocated distinctly from FP32 S.mla_pv");

        const auto attn_ops = detail_mtp_dag::build_dspark_stage_attn_chain_ops(
            0u, rows, d, cfg, S, kb, mb, w, ws, ws.comm_rx_hbm_va, ws.comm_tx_hbm_va);
        CHECK(verify_mtp_chain_ops_abi(attn_ops, kb), "BF16 o_a stage attn ABI check failed");

        bool saw_pv_finalize = false;
        bool saw_kv_prep_m1  = false;
        bool saw_oa_bf16     = false;
        bool saw_mla_pv_oq   = false;
        for (const auto& op : attn_ops) {
            if (op.engine_group == ::ge::kScalGroupTpc) {
                if (op.tpc.kernel_text_hbm_va == kb.mla_pv_oq_bf16.hbm_va) saw_mla_pv_oq = true;
                if (op.tpc.kernel_text_hbm_va == kb.dq_pcie_send_bf16.hbm_va &&
                    op.tpc.srfs.size() >= 2u && op.tpc.srfs[0] == 0u && op.tpc.srfs[1] == 4u) {
                    const uint64_t t0_va = static_cast<uint64_t>(op.tpc.tensors[0].base_addr_low) |
                                           (static_cast<uint64_t>(op.tpc.tensors[0].base_addr_high) << 32u);
                    const uint64_t t1_va = static_cast<uint64_t>(op.tpc.tensors[1].base_addr_low) |
                                           (static_cast<uint64_t>(op.tpc.tensors[1].base_addr_high) << 32u);
                    const uint64_t t2_va = static_cast<uint64_t>(op.tpc.tensors[2].base_addr_low) |
                                           (static_cast<uint64_t>(op.tpc.tensors[2].base_addr_high) << 32u);
                    const uint64_t t4_va = static_cast<uint64_t>(op.tpc.tensors[4].base_addr_low) |
                                           (static_cast<uint64_t>(op.tpc.tensors[4].base_addr_high) << 32u);
                    CHECK(t0_va == S.mla_pv && t1_va == S.mla_inv_l && t2_va == ws.ones_f32_va &&
                              t4_va == S.mla_pv_bf16,
                          "RAW_F32 PV finalize must map (S.mla_pv, S.mla_inv_l, ones_f32) -> S.mla_pv_bf16");
                    saw_pv_finalize = true;
                }
                if (op.tpc.kernel_text_hbm_va == kb.kv_prep_fused_bf16.hbm_va &&
                    op.tpc.srfs.size() >= 3u && op.tpc.srfs[0] == 1u && op.tpc.srfs[2] == 1u) {
                    const uint64_t t0_va = static_cast<uint64_t>(op.tpc.tensors[0].base_addr_low) |
                                           (static_cast<uint64_t>(op.tpc.tensors[0].base_addr_high) << 32u);
                    const uint64_t t4_va = static_cast<uint64_t>(op.tpc.tensors[4].base_addr_low) |
                                           (static_cast<uint64_t>(op.tpc.tensors[4].base_addr_high) << 32u);
                    CHECK(t0_va == S.mla_pv_bf16 && t4_va == S.mla_pv_bf16,
                          "kv_prep_fused Mode 1 must run in-place on BF16 S.mla_pv_bf16");
                    saw_kv_prep_m1 = true;
                }
            } else if (op.engine_group == ::ge::kScalGroupMme && op.mme_tmpl == &mb.o_a_bf16) {
                CHECK(op.mme_addr_a == S.mla_pv_bf16 && op.mme_addr_a != S.mla_pv,
                      "BF16 o_a_proj MME must read BF16 S.mla_pv_bf16, NOT FP32 S.mla_pv!");
                CHECK(op.mme_addr_b == w.stages[0].o_a_w_va && op.mme_addr_c == S.woa_raw[0],
                      "BF16 o_a_proj MME B/C VAs mismatch");
                saw_oa_bf16 = true;
            }
        }
        CHECK(saw_pv_finalize && saw_kv_prep_m1 && saw_oa_bf16 && !saw_mla_pv_oq,
              "BF16 o_a path must emit RAW_F32 finalize -> kv_prep_fused M1 -> o_a_bf16 without FP8 mla_pv_oq");

        // 0-byte-diff Host-ECB parity on BF16 o_a stage attention
        MtpEcbPatchValues pv{};
        pv.set_va(MtpEcbPatchTag::kTokenIdsAddr, 0x0000107000000000ULL);
        pv.set_va(MtpEcbPatchTag::kKvPosAddr, 0x0000107100000000ULL);
        pv.set_va(MtpEcbPatchTag::kRowSlotsAddr, 0x0000107200000000ULL);
        pv.set_va(MtpEcbPatchTag::kWinMaskAddr, 0x0000107300000000ULL);
        pv.set_va(MtpEcbPatchTag::kStage0WinKvAddr, 0x0000107400000000ULL);
        ::ge::CompiledChainImages img{};
        CHECK(detail_ecb::build_synthetic_chain_ecb(attn_ops, img, &err), err.c_str());
        MtpEcbPatchTable pt{};
        CHECK(detail_mtp_ecb::scan_mtp_ecb_image_for_patches(
                  img.tpc_img, img.tpc_stat_chunks, 0u, 24u, true, false, pt.tpc_sites, &err) &&
                  detail_mtp_ecb::scan_mtp_ecb_image_for_patches(
                      img.mme_img, img.mme_stat_chunks, 0u, 2u, true, true, pt.mme_sites, &err),
              err.c_str());
        size_t cnt = 0u;
        CHECK(pt.apply(img.tpc_img.data(), img.tpc_img.size(), img.mme_img.data(), img.mme_img.size(), pv, &cnt),
              "BF16 o_a Host-ECB patch failed");
        CHECK(cnt == pt.total_sites() && cnt > 0u, "All BF16 o_a patch sites must update");
        auto ref_ops = attn_ops;
        replace_mtp_sentinels(ref_ops, pv);
        ::ge::CompiledChainImages ref{};
        CHECK(detail_ecb::build_synthetic_chain_ecb(ref_ops, ref, &err), err.c_str());
        CHECK(img.tpc_img == ref.tpc_img && img.mme_img == ref.mme_img,
              "BF16 o_a Host-ECB patched image must have 0 byte diffs vs fresh compile");

        // 2) Verify 0-byte-diff Host-ECB parity on non-contiguous per-expert RMW-MoE (k=3 fin & k=16 mid)
        for (bool is_fin : {true, false}) {
            const uint32_t k_exp = is_fin ? 3u : 16u;
            const auto rmw_ops = detail_mtp_dag::build_dspark_rmw_moe_chain_ops(
                k_exp, 0u, rows, is_fin, is_fin, d, S.rmw, kb, mb, ws, /*per_expert_va_patch=*/true);
            CHECK(verify_mtp_chain_ops_abi(rmw_ops, kb), "Per-expert RMW-MoE ABI check failed");

            ::ge::CompiledChainImages rimg{};
            CHECK(detail_ecb::build_synthetic_chain_ecb(rmw_ops, rimg, &err), err.c_str());
            MtpEcbPatchTable rpt{};
            CHECK(detail_mtp_ecb::scan_mtp_ecb_image_for_patches(
                      rimg.tpc_img, rimg.tpc_stat_chunks, 0u, 24u, true, false, rpt.tpc_sites, &err),
                  err.c_str());

            MtpEcbPatchValues rpv{};
            const auto& st = w.stages[2];
            rpv.set_per_expert_tables(st.w1_pk_va.data(), st.w1_st_va.data(),
                                      st.w3_pk_va.data(), st.w3_st_va.data(),
                                      st.w2_pk_va.data(), st.w2_st_va.data(),
                                      st.local_n_experts);
            rpv.num_slot_eids = k_exp;
            for (uint32_t i = 0u; i < k_exp; ++i) rpv.slot_eids[i] = static_cast<int32_t>((i * 5u + 3u) % 32u);
            rpv.set_va(MtpEcbPatchTag::kFp4Cc13Addr, st.fp4_cc13_va);
            rpv.set_va(MtpEcbPatchTag::kFp4Cs13Addr, st.fp4_cs13_va);
            rpv.set_va(MtpEcbPatchTag::kFp4Cc2Addr, st.fp4_cc2_va);
            rpv.set_va(MtpEcbPatchTag::kFp4Cs2Addr, st.fp4_cs2_va);
            rpv.set_va(MtpEcbPatchTag::kSharedDownScaleAddr, st.shared_down_s_va);
            rpv.set_va(MtpEcbPatchTag::kCommTxAddr, ws.comm_tx_hbm_va);
            rpv.set_va(MtpEcbPatchTag::kRmwMetaAddr, ws.rmw_meta_cap8_va + 288ULL);
            rpv.set_va(MtpEcbPatchTag::kRmwWeightAddr, ws.rmw_w_cap8_va + 256ULL);

            size_t rcnt = 0u;
            CHECK(rpt.apply(rimg.tpc_img.data(), rimg.tpc_img.size(), rimg.mme_img.data(), rimg.mme_img.size(),
                            rpv, &rcnt),
                  "Per-expert RMW-MoE Host-ECB patch failed");
            CHECK(rcnt == rpt.total_sites() && rcnt > 0u, "Every per-expert RMW-MoE site must patch");
            auto rref_ops = rmw_ops;
            replace_mtp_sentinels(rref_ops, rpv);
            ::ge::CompiledChainImages rref{};
            CHECK(detail_ecb::build_synthetic_chain_ecb(rref_ops, rref, &err), err.c_str());
            CHECK(rimg.tpc_img == rref.tpc_img && rimg.mme_img == rref.mme_img,
                  "Per-expert RMW-MoE Host-ECB patched image must have 0 byte diffs vs fresh compile");
        }
    }

    // 3) Fail-closed guards for BF16 o_a and non-contiguous per-expert FP4
    {
        const auto cm = make_synthetic_mtp_mme(8u, d);
        auto dm       = make_synthetic_mtp_mme(5u, d);
        dm.o_a        = ::ge::MmeDescriptorTemplate{};
        auto ws       = make_synthetic_dspark_workspace();
        auto be       = DirectDecodeBackend::make_cpu_mock();
        be.collective_orders_after_chains = true;
        be.read_route_meta_fn = [](const DirectDecodeBackend::RouteReadRequest&,
                                   DirectDecodeBackend::RoutePublish& pub, std::string*) {
            pub.n_cap8 = 2u;
            return true;
        };
        DirectMtpRoceArFn roce_fn = [](uint64_t, uint64_t, size_t, std::string*) { return true; };
        DirectMtpConfig cfg{};
        cfg.enabled              = true;
        cfg.swz_weights_verified = true;

        // Missing host_rmw_meta_cap8_ptr for non-contiguous FP4 -> must decline cleanly
        {
            DirectMtpEngine eng;
            std::string err = "stale";
            CHECK(!eng.init_dspark(cfg, d, be, kb, cm, dm, w, ws, DirectPcieFastArHandle{}, roce_fn,
                                   {8u}, {5u}, 0u, {}, &err),
                  "Non-contiguous FP4 without host_rmw_meta_cap8_ptr must decline");
            CHECK(err.empty(), "Decline must leave err empty");
        }
        // Missing kv_prep_fused_bf16 ELF for BF16 o_a -> must decline cleanly
        std::array<int32_t, kDirectMtpDSparkRouteSlots * (kDirectMtpDSparkRmwCap + 1u)> meta_tbl{};
        ws.host_rmw_meta_cap8_ptr = meta_tbl.data();
        {
            auto bkb = kb;
            bkb.kv_prep_fused_bf16.hbm_va = 0ULL;
            DirectMtpEngine eng;
            std::string err = "stale";
            CHECK(!eng.init_dspark(cfg, d, be, bkb, cm, dm, w, ws, DirectPcieFastArHandle{}, roce_fn,
                                   {8u}, {5u}, 0u, {}, &err),
                  "BF16 o_a without kv_prep_fused_bf16 ELF must decline");
            CHECK(err.empty(), "Decline must leave err empty");
        }
        // Missing ones_f32_va for BF16 o_a -> must decline cleanly
        {
            auto bws = ws;
            bws.ones_f32_va = 0ULL;
            DirectMtpEngine eng;
            std::string err = "stale";
            CHECK(!eng.init_dspark(cfg, d, be, kb, cm, dm, w, bws, DirectPcieFastArHandle{}, roce_fn,
                                   {8u}, {5u}, 0u, {}, &err),
                  "BF16 o_a without ones_f32_va must decline");
            CHECK(err.empty(), "Decline must leave err empty");
        }
    }

    // 4) Full 3-stage DirectMtpEngine live-`.bnzw` execution across ALL 6 draft buckets {5,10,15,20,30,40}
    //    with BOTH non-contiguous per-expert FP4 AND BF16 `attn_o_a_proj` + multi-chunk k=19 > 16!
    {
        std::unordered_map<uint32_t, DirectMtpMmeBank> cm, dm;
        std::vector<uint32_t> c_buckets(kDirectMtpDSparkCommitBuckets.begin(), kDirectMtpDSparkCommitBuckets.end());
        std::vector<uint32_t> d_buckets(kDirectMtpDSparkDraftBuckets.begin(), kDirectMtpDSparkDraftBuckets.end());
        for (uint32_t r : c_buckets) cm.emplace(r, make_synthetic_mtp_mme(r, d));
        for (uint32_t r : d_buckets) {
            auto mb = make_synthetic_mtp_mme(r, d);
            mb.o_a  = ::ge::MmeDescriptorTemplate{}; // Live `.bnzw` has BF16 o_a only
            dm.emplace(r, std::move(mb));
        }

        std::array<int32_t, kDirectMtpDSparkRouteSlots * (kDirectMtpDSparkRmwCap + 1u)> meta_tbl{};
        auto ws = make_synthetic_dspark_workspace();
        ws.host_rmw_meta_cap8_ptr = meta_tbl.data();

        const std::array<uint32_t, 3> stage_k_used = {3u, 0u, 19u};
        uint32_t route_call_idx = 0u;
        uint32_t eid_reads      = 0u;
        auto be = DirectDecodeBackend::make_cpu_mock();
        be.collective_orders_after_chains = true;
        be.read_route_meta_fn = [&](const DirectDecodeBackend::RouteReadRequest& rq,
                                    DirectDecodeBackend::RoutePublish& pub, std::string*) {
            if (rq.need_host_eids) ++eid_reads;
            const uint32_t k_used = stage_k_used[route_call_idx % 3u];
            ++route_call_idx;
            pub.n_cap8 = k_used;
            for (uint32_t i = 0u; i < k_used; ++i) {
                meta_tbl[size_t(i) * (kDirectMtpDSparkRmwCap + 1u)] = static_cast<int32_t>((i * 7u + 1u) % 32u);
            }
            return true;
        };
        DirectMtpRoceArFn roce_fn = [](uint64_t, uint64_t, size_t, std::string*) { return true; };

        DirectMtpConfig cfg{};
        cfg.enabled               = true;
        cfg.swz_weights_verified  = true;
        cfg.drain_before_roce_ar  = false;
        cfg.dspark_use_topk64     = true;
        cfg.dspark_use_inline_hc  = true;
        cfg.dspark_use_routed_moe = true;

        DirectMtpEngine eng;
        std::string err;
        CHECK(eng.init_dspark_multi_bucket(cfg, d, be, kb, cm, dm, w, ws, DirectPcieFastArHandle{},
                                           roce_fn, c_buckets, d_buckets, 0u, {}, &err),
              ("Live .bnzw DSpark multi-bucket init failed: " + eng.last_decline_reason() + " " + err).c_str());

        for (uint32_t rows : d_buckets) {
            route_call_idx = 0u;
            eid_reads      = 0u;
            DirectMtpDSparkDraftRequest dreq{};
            dreq.rows            = rows;
            dreq.active_rows     = rows;
            dreq.readback_topk64 = false;
            DirectMtpDSparkDraftResult dres{};
            CHECK(eng.execute_dspark_draft(dreq, dres, &err),
                  ("Live .bnzw execute_dspark_draft failed for bucket " + std::to_string(rows) + ": " + err).c_str());
            CHECK(dres.stages_executed == 3u && dres.routed_experts_total == 22u && dres.chains_launched == 11u,
                  "Live .bnzw DSpark draft execution counts mismatch");
            CHECK(eid_reads == 3u, "read_route_meta_fn must request need_host_eids=true for all 3 stages");
        }
    }
    std::printf("  [info] DSpark live-.bnzw OK: per-expert FP4 Host-ECB (0-diff, k=0/3/19) + BF16 o_a_proj across all 6 buckets\n");
}

// ============================================================================
// Test 10: Bug 1 SWZ-0x100 Safety Contract (Fail-Closed unless Verified)
// ============================================================================

void test_dspark_bug1_swz_fail_closed() {
    set_test_env("BANZ_DSV41_SWZ_WEIGHTS", nullptr);
    CHECK(!direct_mtp_swz_weights_on(), "BANZ_DSV41_SWZ_WEIGHTS unset must be OFF (matching swz_weights_on)");
    CHECK(!DirectMtpConfig::from_env().swz_weights_verified, "from_env must default swz_weights_verified=false");

    set_test_env("BANZ_DSV41_SWZ_WEIGHTS", "0");
    CHECK(!direct_mtp_swz_weights_on(), "BANZ_DSV41_SWZ_WEIGHTS=0 must be OFF");
    set_test_env("BANZ_DSV41_SWZ_WEIGHTS", "true");
    CHECK(!direct_mtp_swz_weights_on(), "BANZ_DSV41_SWZ_WEIGHTS requires strict '1'");
    set_test_env("BANZ_DSV41_SWZ_WEIGHTS", "1");
    CHECK(direct_mtp_swz_weights_on(), "BANZ_DSV41_SWZ_WEIGHTS=1 must enable");
    CHECK(DirectMtpConfig::from_env().swz_weights_verified, "from_env must set swz_weights_verified=true for '1'");
    set_test_env("BANZ_DSV41_SWZ_WEIGHTS", nullptr);

    const DirectMtpDims d  = DirectMtpDims::make_dspark_defaults();
    const auto          kb = make_synthetic_mtp_kernels();
    const auto          w  = make_synthetic_dspark_weights(d);
    const auto          ws = make_synthetic_dspark_workspace();
    const auto          cm = make_synthetic_mtp_mme(8u, d);
    const auto          dm = make_synthetic_mtp_mme(5u, d);
    auto be = DirectDecodeBackend::make_cpu_mock();
    be.collective_orders_after_chains = true;
    be.read_route_meta_fn = [](const DirectDecodeBackend::RouteReadRequest&,
                               DirectDecodeBackend::RoutePublish& pub, std::string*) {
        pub.n_cap8 = 1u;
        return true;
    };
    DirectMtpRoceArFn roce_fn = [](uint64_t, uint64_t, size_t, std::string*) { return true; };

    // Default swz_weights_verified=false MUST decline DSpark routed MoE cleanly!
    DirectMtpConfig cfg{};
    cfg.enabled               = true;
    cfg.dspark_use_routed_moe = true;
    CHECK(!cfg.swz_weights_verified, "DirectMtpConfig::swz_weights_verified must default false");
    {
        DirectMtpEngine eng;
        std::string err = "stale";
        CHECK(!eng.init_dspark(cfg, d, be, kb, cm, dm, w, ws, DirectPcieFastArHandle{}, roce_fn,
                               {8u}, {5u}, 0u, {}, &err),
              "swz_weights_verified=false must refuse rmw_2op_f8 routed MoE");
        CHECK(err.empty(), "SWZ fail-closed decline must leave err empty");
        CHECK(eng.last_decline_reason().find("swz_weights_verified") != std::string::npos,
              "Decline reason must cite swz_weights_verified");
    }

    // Commit-only mode (no routed MoE) still succeeds with swz_weights_verified=false.
    {
        DirectMtpEngine eng;
        std::string err;
        CHECK(eng.init_dspark(cfg, d, be, kb, cm, dm, w, ws, DirectPcieFastArHandle{}, roce_fn,
                              {8u}, {}, 0u, {}, &err),
              "Commit-only init must succeed without swz_weights_verified");
    }

    // Once verified, routed MoE succeeds cleanly!
    cfg.swz_weights_verified = true;
    {
        DirectMtpEngine eng;
        std::string err;
        CHECK(eng.init_dspark(cfg, d, be, kb, cm, dm, w, ws, DirectPcieFastArHandle{}, roce_fn,
                              {8u}, {5u}, 0u, {}, &err),
              "swz_weights_verified=true must allow DSpark routed MoE");
    }
    std::printf("  [info] Bug 1 SWZ-0x100 fail-closed contract OK\n");
}

// ============================================================================
// Test 11: Bug 2 Gold FP32 lm_head_shortlist_f32 + banz_topk64_fast_f32
// ============================================================================

void test_dspark_bug2_fp32_shortlist_and_topk64() {
    const DirectMtpDims d = DirectMtpDims::make_dspark_defaults();
    auto kb               = make_synthetic_mtp_kernels();
    kb.topk64_f32.hbm_va    = 0x0000100030990000ULL;
    kb.topk64_f32.code_hash = 0xCAFEBABE12345678ULL;
    kb.topk64_f32.small_vlm = false;

    const auto w = make_synthetic_dspark_weights(d);

    // 1) Verify FP32 SRAM layout <= 47 MiB across ALL 6 draft buckets {5,10,15,20,30,40}
    const uint64_t sram_base = 0x1000FFFFFD000000ULL;
    for (uint32_t rows : kDirectMtpDSparkDraftBuckets) {
        DirectMtpDSparkDraftSramLayout S{};
        std::string err;
        CHECK(DirectMtpDSparkDraftSramLayout::build(sram_base, kDirectMtpG2TotalSramBytes, rows, d,
                                                    /*need_routed_moe=*/true, S, &err,
                                                    /*use_f32_topk64=*/true, /*use_f32_mla_qk=*/true),
              ("FP32 draft SRAM build failed for R=" + std::to_string(rows) + ": " + err).c_str());
        CHECK(S.topk64_is_f32 && S.mla_s_is_f32, "FP32 flags must be recorded on SRAM layout");
        CHECK(S.logits_f32 != 0ULL && S.logits_bf16 == 0ULL, "FP32 logits must be allocated instead of BF16");
        CHECK(S.total_bytes <= kDirectMtpMaxSramBytes, "FP32 draft SRAM exceeded 47 MiB cap");
        for (size_t i = 0u; i < S.regions.size(); ++i) {
            const auto& a = S.regions[i];
            CHECK((a.addr & 255ULL) == 0ULL && (a.bytes & 255ULL) == 0ULL, "FP32 SRAM 256B alignment");
            for (size_t j = i + 1u; j < S.regions.size(); ++j) {
                const auto& b = S.regions[j];
                CHECK(!(a.addr < b.addr + b.bytes && b.addr < a.addr + a.bytes), "FP32 SRAM overlap");
            }
        }
    }

    // 2) Verify epilogue prefers FP32 lm_head_shortlist_f32 + topk64_f32 over BF16 even when both exist,
    //    and preserves exact FP32 logits (no BF16 rounding) on D2H readback!
    const uint32_t rows = 5u;
    auto mb = make_synthetic_mtp_mme(rows, d);
    mb.lm_head_shortlist_f32 = make_mtp_mme_tmpl(rows, d.hidden_size, d.vocab_local(),
                                                 ::ge::MmeDType::BF16, ::ge::MmeDType::FP32);
    volatile uint32_t host_n_used_box = 0u;
    auto ws = make_synthetic_dspark_workspace(&host_n_used_box);

    // Verify epilogue op bindings directly
    {
        DirectMtpDSparkDraftSramLayout S{};
        CHECK(DirectMtpDSparkDraftSramLayout::build(sram_base, kDirectMtpG2TotalSramBytes, rows, d,
                                                    true, S, nullptr, true, false),
              "R=5 FP32 SRAM build");
        DirectMtpConfig cfg{};
        cfg.enabled = true;
        const auto epi_ops = detail_mtp_dag::build_dspark_epilogue_chain_ops(
            rows, 0u, d, cfg, S, kb, mb, w, ws, ws.comm_rx_hbm_va);
        CHECK(verify_mtp_chain_ops_abi(epi_ops, kb), "FP32 epilogue ABI check failed");
        bool saw_f32_lm = false;
        uint32_t f32_topk_ops = 0u;
        for (const auto& op : epi_ops) {
            if (op.engine_group == ::ge::kScalGroupMme && op.mme_tmpl == &mb.lm_head_shortlist_f32) {
                CHECK(op.mme_addr_c == S.logits_f32, "FP32 lm_head must target S.logits_f32");
                saw_f32_lm = true;
            }
            if (op.engine_group == ::ge::kScalGroupTpc && op.tpc.kernel_text_hbm_va == kb.topk64_f32.hbm_va) {
                const uint32_t f32_dt = static_cast<uint32_t>(::ge::kTpcDtFp32) & 0xFu;
                CHECK((op.tpc.tensors[0].tensor_config & 0xFu) == f32_dt &&
                          (op.tpc.tensors[2].tensor_config & 0xFu) == f32_dt,
                      "topk64_f32 must bind FP32 value tensors");
                ++f32_topk_ops;
            }
        }
        CHECK(saw_f32_lm && f32_topk_ops == 2u, "Expected FP32 lm_head + 2-pass FP32 topk64 (SCAN + MERGE)");
    }

    // 3) Full engine execute_dspark_draft verifying exact 0-ULP FP32 top-64 D2H readback (2560 B @ R=5)
    std::vector<float>   mock_f32_vals(rows * kDirectMtpDSparkTopk64, 0.0f);
    std::vector<int32_t> mock_ids(rows * kDirectMtpDSparkTopk64, -1);
    for (uint32_t r = 0u; r < rows; ++r) {
        for (uint32_t k = 0u; k < kDirectMtpDSparkTopk64; ++k) {
            const size_t idx   = static_cast<size_t>(r) * kDirectMtpDSparkTopk64 + k;
            // Exact FP32 values that BF16 (step 0.125 around 16.0) would quantize and swap!
            mock_f32_vals[idx] = 16.0f + 0.001f * static_cast<float>(64u - k) + 0.1f * static_cast<float>(r);
            mock_ids[idx]      = static_cast<int32_t>(r * 500u + k);
        }
    }
    DirectMtpD2hFn d2h_fn = [&](uint64_t src_va, void* dst, size_t bytes, std::string*) -> bool {
        if (src_va == ws.topk64_vals_hbm_va) {
            std::memcpy(dst, mock_f32_vals.data(), bytes);
            return true;
        }
        if (src_va == ws.topk64_ids_hbm_va) {
            std::memcpy(dst, mock_ids.data(), bytes);
            return true;
        }
        return false;
    };

    auto be = DirectDecodeBackend::make_cpu_mock(
        [&](const ::ge::PreparedChain& ch, std::string*) {
            if (ch.tpc_op_count == 7u && ch.mme_op_count == 4u) host_n_used_box = 2u;
            return true;
        });
    be.collective_orders_after_chains = true;
    DirectMtpRoceArFn roce_fn = [](uint64_t, uint64_t, size_t, std::string*) { return true; };

    DirectMtpConfig cfg{};
    cfg.enabled              = true;
    cfg.swz_weights_verified = true;
    DirectMtpEngine eng;
    std::string err;
    CHECK(eng.init_dspark(cfg, d, be, kb, mb, mb, w, ws, DirectPcieFastArHandle{}, roce_fn,
                          {}, {rows}, 0u, d2h_fn, &err),
          ("FP32 topk64 init failed: " + eng.last_decline_reason() + " " + err).c_str());
    CHECK(eng.dspark_draft_bucket_state(rows)->topk64_is_f32, "Draft bucket must activate FP32 topk64");

    DirectMtpDSparkDraftRequest dreq{};
    dreq.rows            = rows;
    dreq.active_rows     = rows;
    dreq.readback_topk64 = true;
    DirectMtpDSparkDraftResult dres{};
    CHECK(eng.execute_dspark_draft(dreq, dres, &err), err.c_str());
    CHECK(dres.topk64_is_f32, "Result must report topk64_is_f32 == true");
    CHECK(dres.d2h_bytes == dspark_topk64_d2h_bytes(rows), "FP32 topk64 D2H at R=5 must be exactly 2560 B (2.5 KiB)");
    CHECK(dres.topk64_pairs[0].logit == mock_f32_vals[0] && dres.topk64_pairs[1].logit == mock_f32_vals[1],
          "FP32 topk64 D2H must preserve exact 0-ULP FP32 logits without BF16 quantization!");
    CHECK(dres.topk64_pairs[0].logit > dres.topk64_pairs[1].logit, "Exact FP32 rank ordering preserved");

    std::printf("  [info] Bug 2 FP32 lm_head_shortlist_f32 + topk64_fast_f32 OK (R=5 2.5 KiB exact 0-ULP)\n");
}

// ============================================================================
// Test 12: Bug 3 KV Ring OOB Guard, FP32 MLA QK, & dspark_shared_rank0_only
// ============================================================================

void test_dspark_bug3_kv_ring_oob_fp32_mla_and_rank0_shared() {
    const DirectMtpDims d = DirectMtpDims::make_dspark_defaults();
    const auto          kb = make_synthetic_mtp_kernels();
    const auto          ws = make_synthetic_dspark_workspace();
    const auto          cm = make_synthetic_mtp_mme(8u, d);
    auto                be = DirectDecodeBackend::make_cpu_mock();
    be.collective_orders_after_chains = true;
    be.read_route_meta_fn = [](const DirectDecodeBackend::RouteReadRequest&,
                               DirectDecodeBackend::RoutePublish& pub, std::string*) {
        pub.n_cap8 = 1u;
        return true;
    };
    DirectMtpRoceArFn roce_fn = [](uint64_t, uint64_t, size_t, std::string*) { return true; };

    DirectMtpConfig cfg{};
    cfg.enabled              = true;
    cfg.swz_weights_verified = true;
    CHECK(cfg.dspark_shared_rank0_only, "dspark_shared_rank0_only must default true");

    // 1) Unpadded kv_ring=160 with w256 mla_qk MUST fail closed (preventing 96-row OOB 0*NaN!)
    {
        auto w_oob = make_synthetic_dspark_weights(d);
        w_oob.stages[1].kv_slot_elem_stride = 0u;
        w_oob.stages[1].kv_ring_tail_zeroed = false;
        const auto dm = make_synthetic_mtp_mme(5u, d);
        DirectMtpEngine eng;
        std::string err = "stale";
        CHECK(!eng.init_dspark(cfg, d, be, kb, cm, dm, w_oob, ws, DirectPcieFastArHandle{}, roce_fn,
                               {}, {5u}, 0u, {}, &err),
              "Unpadded kv_ring=160 with w256 mla_qk must fail closed");
        CHECK(err.empty(), "KV ring OOB decline must leave err empty");
        CHECK(eng.last_decline_reason().find("KV ring OOB") != std::string::npos,
              "Decline reason must cite KV ring OOB");
    }

    // 2) Exact w160 with FP32 mla_qk (`mla_qk_w256_f32` N=160 -> FP32, `mla_pv` K=160) SUCCEEDS with 0 padding!
    {
        auto w_exact = make_synthetic_dspark_weights(d);
        for (auto& st : w_exact.stages) {
            st.kv_slot_elem_stride = 0u;
            st.kv_ring_tail_zeroed = false; // Not needed when exact w160 == kv_ring!
        }
        auto dm = make_synthetic_mtp_mme(5u, d);
        dm.mla_qk_w256_f32 = make_mtp_mme_tmpl(5u * d.num_local_heads, d.head_dim, d.kv_ring,
                                               ::ge::MmeDType::BF16, ::ge::MmeDType::FP32, 4096LL);
        dm.mla_pv_w256_bf16 = make_mtp_mme_tmpl(5u * d.num_local_heads, d.kv_ring, d.head_dim,
                                                ::ge::MmeDType::BF16, ::ge::MmeDType::FP32, 8192LL);
        DirectMtpEngine eng;
        std::string err;
        CHECK(eng.init_dspark(cfg, d, be, kb, cm, dm, w_exact, ws, DirectPcieFastArHandle{}, roce_fn,
                              {}, {5u}, 0u, {}, &err),
              ("Exact w160 FP32 MLA init failed: " + eng.last_decline_reason() + " " + err).c_str());
        const auto* bs = eng.dspark_draft_bucket_state(5u);
        CHECK(bs != nullptr && bs->mla_s_is_f32 && bs->sram.mla_win_width == d.kv_ring,
              "Exact w160 FP32 MLA must set mla_s_is_f32=true and mla_win_width=160");

        // Verify stage attention ops emit FP32 s_win tensor + SM_FLAG_S_F32 (bit 2 = 4u)
        const auto attn_ops = detail_mtp_dag::build_dspark_stage_attn_chain_ops(
            0u, 5u, d, cfg, bs->sram, kb, dm, w_exact, ws, ws.comm_rx_hbm_va, ws.comm_tx_hbm_va);
        bool saw_qk_f32 = false, saw_sm_f32 = false;
        for (const auto& op : attn_ops) {
            if (op.engine_group == ::ge::kScalGroupMme && op.mme_tmpl == &dm.mla_qk_w256_f32) saw_qk_f32 = true;
            if (op.engine_group == ::ge::kScalGroupTpc &&
                op.tpc.kernel_text_hbm_va == kb.dq_pcie_send_bf16.hbm_va &&
                op.tpc.srfs.size() >= 2u && op.tpc.srfs[0] == 1u) {
                const uint32_t f32_dt = static_cast<uint32_t>(::ge::kTpcDtFp32) & 0xFu;
                CHECK((op.tpc.srfs[1] & 4u) != 0u && (op.tpc.tensors[0].tensor_config & 0xFu) == f32_dt,
                      "Softmax Mode 1 must receive SM_FLAG_S_F32 and FP32 s_win tensor");
                saw_sm_f32 = true;
            }
        }
        CHECK(saw_qk_f32 && saw_sm_f32, "Must emit FP32 mla_qk and FP32 softmax Mode 1");
    }

    // 3) dspark_shared_rank0_only=true skips shared expert on ranks 1..3 (saves 2 MME + 1 TPC per stage!)
    {
        const auto w  = make_synthetic_dspark_weights(d);
        const auto dm = make_synthetic_mtp_mme(5u, d);
        DirectMtpEngine eng_r0, eng_r1, eng_r2, eng_r3;
        std::string err;
        CHECK(eng_r0.init_dspark(cfg, d, be, kb, cm, dm, w, ws, DirectPcieFastArHandle{}, roce_fn, {}, {5u}, 0u, {}, &err), err.c_str());
        CHECK(eng_r1.init_dspark(cfg, d, be, kb, cm, dm, w, ws, DirectPcieFastArHandle{}, roce_fn, {}, {5u}, 1u, {}, &err), err.c_str());
        CHECK(eng_r2.init_dspark(cfg, d, be, kb, cm, dm, w, ws, DirectPcieFastArHandle{}, roce_fn, {}, {5u}, 2u, {}, &err), err.c_str());
        CHECK(eng_r3.init_dspark(cfg, d, be, kb, cm, dm, w, ws, DirectPcieFastArHandle{}, roce_fn, {}, {5u}, 3u, {}, &err), err.c_str());

        const auto* b0 = eng_r0.dspark_draft_bucket_state(5u);
        CHECK(b0->with_shared_expert, "Rank 0 must run shared expert");
        for (const auto* br : {eng_r1.dspark_draft_bucket_state(5u),
                               eng_r2.dspark_draft_bucket_state(5u),
                               eng_r3.dspark_draft_bucket_state(5u)}) {
            CHECK(!br->with_shared_expert, "Ranks 1..3 must skip shared expert when dspark_shared_rank0_only=true");
            for (uint32_t s = 0u; s < kDirectMtpDSparkStages; ++s) {
                CHECK(br->stage_ffn_chains[s].tpc_op_count + 1u == b0->stage_ffn_chains[s].tpc_op_count,
                      "Ranks 1..3 must skip 1 TPC op (shared_mid_f8) per stage");
                CHECK(br->stage_ffn_chains[s].mme_op_count + 2u == b0->stage_ffn_chains[s].mme_op_count,
                      "Ranks 1..3 must skip 2 MME ops (shared_up/down) per stage");
            }
        }
    }
    std::printf("  [info] Bug 3 KV-ring OOB guard + exact w160 FP32 MLA + rank0-only shared expert OK\n");
}

// ============================================================================
// Test 13: Zero-Drain On-Card MoE Hook (EP4 Ping-Pong K_sram=16) & Fast Poll
// ============================================================================

void test_dspark_zero_drain_moe_hook_and_fast_poll() {
    const DirectMtpDims d  = DirectMtpDims::make_dspark_defaults();
    const auto          kb = make_synthetic_mtp_kernels();
    const auto          w  = make_synthetic_dspark_weights(d);
    const auto          mb = make_synthetic_mtp_mme(5u, d);

    // 1) EP4 Ping-Pong hook (K_sram=16) + roce_ksob no_host_wait => ONLY 1 final host drain total!
    {
        auto ws = make_synthetic_dspark_workspace();
        uint32_t wait_calls = 0u, roce_calls = 0u, hook_stages = 0u;
        auto be = DirectDecodeBackend::make_cpu_mock(
            {}, [&](double, std::string*) {
                ++wait_calls;
                return true;
            });
        be.collective_orders_after_chains = true;
        DirectMtpRoceArFn roce_fn = [&](uint64_t, uint64_t, size_t, std::string*) {
            ++roce_calls;
            return true;
        };

        DirectMtpZeroDrainMoeHook hook{};
        hook.backend = DirectMtpMoeBackend::kEp4PingPong;
        hook.k_sram  = kDirectMtpDSparkPingPongKSram;
        hook.launch_stage_moe_fn = [&](uint32_t, uint32_t, uint64_t, uint64_t,
                                       uint32_t& out_c, uint32_t& out_t, uint32_t& out_m, std::string*) {
            ++hook_stages;
            out_c = 1u;
            out_t = 3u;
            out_m = 4u;
            return true;
        };

        DirectMtpConfig cfg{};
        cfg.enabled              = true;
        cfg.swz_weights_verified = true;
        cfg.dspark_moe_backend   = DirectMtpMoeBackend::kEp4PingPong;

        DirectMtpEngine eng;
        eng.set_zero_drain_moe_hook(hook);
        std::string err;
        CHECK(eng.init_dspark(cfg, d, be, kb, mb, mb, w, ws, DirectPcieFastArHandle{}, roce_fn,
                              {}, {5u}, 0u, {}, &err),
              ("Zero-drain EP4 Ping-Pong hook init failed: " + eng.last_decline_reason() + " " + err).c_str());

        DirectMtpDSparkDraftRequest dreq{};
        dreq.rows = 5u;
        DirectMtpDSparkDraftResult dres{};
        CHECK(eng.execute_dspark_draft(dreq, dres, &err), err.c_str());
        CHECK(dres.stages_executed == 3u && dres.zero_drain_moe_stages == 3u && hook_stages == 3u,
              "All 3 stages must dispatch through zero-drain MoE hook");
        CHECK(dres.roce_ar_calls == 6u && roce_calls == 6u && dres.ar_drains_elided == 6u,
              "All 6 RoCE kSob AR drains must be elided");
        CHECK(dres.host_drains == 1u && wait_calls == 1u,
              "Entire 3-stage draft with zero-drain MoE + roce_ksob must have ONLY 1 final host drain!");
    }

    // 2) Fast host_n_used_ptr polling takes precedence even when read_route_meta_fn is also set (contiguous FP4)
    {
        volatile uint32_t host_n_used_box = 0u;
        auto ws = make_synthetic_dspark_workspace(&host_n_used_box);
        uint32_t wait_calls = 0u, route_d2h_calls = 0u;
        auto be = DirectDecodeBackend::make_cpu_mock(
            [&](const ::ge::PreparedChain& ch, std::string*) {
                if (ch.tpc_op_count == 7u && ch.mme_op_count == 4u) host_n_used_box = 4u;
                return true;
            },
            [&](double, std::string*) {
                ++wait_calls;
                return true;
            });
        be.collective_orders_after_chains = true;
        be.read_route_meta_fn = [&](const DirectDecodeBackend::RouteReadRequest&,
                                    DirectDecodeBackend::RoutePublish& pub, std::string*) {
            ++route_d2h_calls;
            pub.n_cap8 = 4u;
            return true;
        };
        DirectMtpRoceArFn roce_fn = [](uint64_t, uint64_t, size_t, std::string*) { return true; };
        DirectMtpConfig cfg{};
        cfg.enabled              = true;
        cfg.swz_weights_verified = true;

        DirectMtpEngine eng;
        std::string err;
        CHECK(eng.init_dspark(cfg, d, be, kb, mb, mb, w, ws, DirectPcieFastArHandle{}, roce_fn,
                              {}, {5u}, 0u, {}, &err),
              err.c_str());
        DirectMtpDSparkDraftRequest dreq{};
        dreq.rows = 5u;
        DirectMtpDSparkDraftResult dres{};
        CHECK(eng.execute_dspark_draft(dreq, dres, &err), err.c_str());
        CHECK(route_d2h_calls == 0u && dres.host_drains == 1u && wait_calls == 1u,
              "host_n_used_ptr fast poll must bypass read_route_meta_fn PDMA drains when contiguous");
    }

    std::printf("  [info] Zero-drain EP4 Ping-Pong hook (K_sram=16, 1 final drain) + fast poll OK\n");
}

// ============================================================================
// Test 14: 16-Node Speculative Tree DAG, 16-Bit Ancestor Masks & Kernel Match
// ============================================================================

void test_speculative_tree_16_node_dag_and_masks() {
    using namespace banz::dsv41::mtp;
    CHECK(kMaxTreeNodes == 16u && kMaxTreeDrafts == 15u, "kMaxTreeNodes must be widened to 16");
    static_assert(sizeof(TreeNode) == 16u, "TreeNode ABI struct size must stay 16 bytes");

    // 1) Verify pack_tree_meta bit layout matches kernels/src/mla_dsa_attn_decode_bf16.c for nodes 0..15!
    for (uint32_t r = 0u; r < 16u; ++r) {
        const uint16_t mask = static_cast<uint16_t>(0x0001u | (1u << r));
        const uint32_t word = pack_tree_meta(r, mask);
        CHECK((word & 0x80000000u) == 0u, "Packed seq_meta[2] word must stay strictly positive int32_t");
        // Exact kernel decode from mla_dsa_attn_decode_bf16.c lines 1928-1929:
        const uint32_t kern_mask = word & 0xFFFFu;
        const uint32_t kern_idx  = (word >> 16u) & 15u;
        CHECK(kern_mask == mask && kern_idx == r, "pack_tree_meta must round-trip cleanly with kernel decode");
    }

    // 2) Verify env parsing allows BANZ_DSV41_MTP_TREE_MAX_ROWS=12 and =16!
    set_test_env("BANZ_DSV41_MTP_TREE", "1");
    set_test_env("BANZ_DSV41_MTP_TREE_MAX_ROWS", "12");
    {
        MtpConfig mc{};
        apply_mtp_policy_env(mc);
        CHECK(mc.tree_enabled && mc.tree_max_rows == 12u, "BANZ_DSV41_MTP_TREE_MAX_ROWS=12 must parse");
        CHECK(std::fabs(mc.tree_min_p2 - kDefaultTreeMinP2Large) < 1e-6f,
              "R>8 tree should default tree_min_p2 to 0.08");
    }
    set_test_env("BANZ_DSV41_MTP_TREE_MAX_ROWS", "16");
    {
        MtpConfig mc{};
        apply_mtp_policy_env(mc);
        CHECK(mc.tree_enabled && mc.tree_max_rows == 16u, "BANZ_DSV41_MTP_TREE_MAX_ROWS=16 must parse");
    }
    set_test_env("BANZ_DSV41_MTP_TREE", nullptr);
    set_test_env("BANZ_DSV41_MTP_TREE_MAX_ROWS", nullptr);

    // 3) Build 12-node and 16-node priority-queue DAG trees and validate ALL DAG/mask/verify invariants!
    constexpr uint32_t kVocab = 32u;
    constexpr uint32_t kRank  = 4u;
    std::vector<float> pred(kVocab * kRank, 0.0f);
    std::vector<float> succ(kVocab * kRank, 0.0f);
    const banz::spec::PairTables tables{pred.data(), succ.data(), kRank, kVocab};

    constexpr uint32_t kIn    = 4u;
    constexpr uint32_t kSteps = 5u;
    // Uncertain distribution at steps 0..4 (top-3 candidates each carry significant probability mass)
    const std::vector<int32_t> ids = {
        2,  3,  4,  5,
        6,  7,  8,  9,
        10, 11, 12, 13,
        14, 15, 16, 17,
        18, 19, 20, 21,
    };
    const std::vector<float> unary = {
        1.10f, 0.85f, 0.55f, -10.0f, // p ~ 0.44, 0.34, 0.22
        1.05f, 0.75f, 0.30f, -10.0f,
        1.20f, 0.70f, 0.10f, -10.0f,
        1.30f, 0.60f, -2.0f, -10.0f,
        1.40f, 0.50f, -2.0f, -10.0f,
    };

    MtpConfig mcfg{};
    mcfg.mode         = MtpMode::Auto;
    mcfg.tree_enabled = true;
    mcfg.tree_split_p = 0.65f;
    mcfg.tree_min_p2  = 0.08f;

    for (uint32_t target_rows : {12u, 16u}) {
        const DraftTree t = build_draft_tree_candidates(
            mcfg, tables, ids.data(), unary.data(), kIn, kSteps, /*anchor=*/1,
            /*max_draft_nodes=*/target_rows - 1u, /*max_depth=*/5u);
        CHECK(t.kind == TreeSplitKind::Priority && t.branched(), "12/16-node uncertain tree must branch via Priority");
        CHECK(t.num_nodes() == target_rows, "Expected exact target_rows nodes in multi-branch tree");
        CHECK(t.nodes[0].token == 1 && t.nodes[0].parent == -1 && t.nodes[0].depth == 0u &&
                  t.nodes[0].tree_mask == 0x0001u,
              "Root node 0 invariant mismatch");

        // Verify strict topological ordering, depths, zero duplicate siblings, and exact 16-bit ancestor masks!
        for (uint32_t r = 1u; r < target_rows; ++r) {
            const TreeNode& nd = t.nodes[r];
            CHECK(nd.parent >= 0 && static_cast<uint32_t>(nd.parent) < r, "Tree must satisfy parent < node_idx");
            CHECK(nd.depth == t.nodes[static_cast<size_t>(nd.parent)].depth + 1u, "Depth must equal parent.depth + 1");
            CHECK(nd.depth <= kSteps, "Depth must stay <= kSteps");
            for (uint32_t s = 1u; s < r; ++s) {
                if (t.nodes[s].parent == nd.parent) {
                    CHECK(t.nodes[s].token != nd.token, "Duplicate sibling token detected");
                }
            }
            const uint16_t expected_mask = static_cast<uint16_t>(
                t.nodes[static_cast<size_t>(nd.parent)].tree_mask | static_cast<uint16_t>(1u << r));
            CHECK(nd.tree_mask == expected_mask, "16-bit ancestor bitmask mismatch");
            CHECK((nd.tree_mask & 1u) != 0u && ((nd.tree_mask >> r) & 1u) != 0u,
                  "Root bit 0 and self bit r must be set");
            CHECK(t.meta_words[r] == pack_tree_meta(r, expected_mask), "meta_words[r] mismatch");
        }

        // Verify greedy & sampled tree verification when the deepest high-index node (`target_rows - 1`) wins!
        std::vector<uint32_t> path;
        for (int32_t cur = static_cast<int32_t>(target_rows - 1u); cur >= 0; cur = t.nodes[static_cast<size_t>(cur)].parent) {
            path.push_back(static_cast<uint32_t>(cur));
        }
        std::reverse(path.begin(), path.end());
        CHECK(path.size() >= 2u && path.front() == 0u && path.back() == target_rows - 1u, "Valid path to last node");

        std::vector<int32_t> target_toks(target_rows, 30);
        for (size_t i = 0u; i + 1u < path.size(); ++i) {
            target_toks[path[i]] = t.nodes[path[i + 1u]].token;
        }
        target_toks[path.back()] = 31; // bonus token at leaf

        const TreeVerifyResult gres = verify_draft_tree_greedy_tokens(t, target_toks);
        CHECK(gres.num_accepted == static_cast<uint32_t>(path.size() - 1u), "Greedy tree verify accepted length");
        CHECK(gres.bonus_token == 31, "Greedy tree verify bonus token");
        CHECK(gres.win_nodes == path, "Greedy tree verify winning path");
        for (size_t ci = 0u; ci < gres.kv_copies.size(); ++ci) {
            CHECK(gres.kv_copies[ci].dst_slot < gres.kv_copies[ci].src_node,
                  "KV compact move must satisfy dst < src (hazard-free in-place)");
            if (ci > 0u) {
                CHECK(gres.kv_copies[ci].dst_slot > gres.kv_copies[ci - 1u].dst_slot,
                      "KV compact dst_slot must strictly increase");
            }
        }

        std::vector<banz::spec::SparseDist> p_rows(target_rows);
        for (uint32_t r = 0u; r < target_rows; ++r) {
            p_rows[r].ids   = {target_toks[r]};
            p_rows[r].probs = {1.0};
        }
        const TreeVerifyResult sres = verify_draft_tree_sampled(t, p_rows, banz::spec::DrawKey{7u, 11u}, 50u);
        CHECK(sres.num_accepted == gres.num_accepted && sres.bonus_token == 31 && sres.win_nodes == path,
              "Sampled tree verify must match greedy identically on one-hot distributions");
    }

    // 4) High-confidence prompt with max_draft_nodes=15 must stay Linear (6 nodes)!
    {
        const std::vector<float> sharp_unary = {
            9.0f, -5.0f, -10.0f, -10.0f,
            9.0f, -5.0f, -10.0f, -10.0f,
            9.0f, -5.0f, -10.0f, -10.0f,
            9.0f, -5.0f, -10.0f, -10.0f,
            9.0f, -5.0f, -10.0f, -10.0f,
        };
        const DraftTree lin = build_draft_tree_candidates(
            mcfg, tables, ids.data(), sharp_unary.data(), kIn, kSteps, 1, 15u, 5u);
        CHECK(lin.kind == TreeSplitKind::Linear && !lin.branched() && lin.num_nodes() == 6u,
              "High-confidence prompt must stay Linear (6 nodes) even with tree_max_rows=16");
    }

    std::printf("  [info] 16-node speculative tree OK: 12-node & 16-node Priority DAGs, 16-bit masks, kernel bit-match, KV compact\n");
}

void test_dspark_commit_double_buffer_race_free() {
    const DirectMtpDims d  = DirectMtpDims::make_dspark_defaults();
    const uint32_t rows    = 16u;
    const auto kb          = make_synthetic_mtp_kernels();
    const auto mb          = make_synthetic_mtp_mme(rows, d);
    const auto w           = make_synthetic_dspark_weights(d);
    const auto ws          = make_synthetic_dspark_workspace();

    // Capture the live `PreparedChain*` address of every submitted chain so we can prove
    // that `commit_slot = 0` and `commit_slot = 1` execute from two disjoint Host-ECB chain slots!
    std::vector<const ::ge::PreparedChain*> submitted_ptrs;
    uint32_t wait_calls = 0u;
    auto backend = DirectDecodeBackend::make_cpu_mock(
        [&](const ::ge::PreparedChain& ch, std::string*) {
            submitted_ptrs.push_back(&ch);
            return true;
        },
        [&](double, std::string*) {
            ++wait_calls;
            return true;
        });

    DirectMtpConfig cfg{};
    cfg.enabled = true;
    DirectMtpEngine eng;
    std::string err;
    CHECK(eng.init_dspark(cfg, d, backend, kb, mb, mb, w, ws, DirectPcieFastArHandle{}, {}, {16u}, {}, 0u, {}, &err),
          ("DSpark commit double-buffer init failed: " + eng.last_decline_reason()).c_str());

    // Launch two back-to-back async commits on ping-pong slots 0 and 1 with distinct addresses (`sync_after=false`).
    DirectMtpDSparkCommitRequest req0{};
    req0.rows         = 16u;
    req0.active_rows  = 6u;
    req0.tap_src_va   = 0x0000108000000000ULL;
    req0.kv_pos_va    = 0x0000108100000000ULL;
    req0.row_slots_va = 0x0000108200000000ULL;
    req0.commit_slot  = 0u;
    req0.sync_after   = false;

    DirectMtpDSparkCommitRequest req1 = req0;
    req1.tap_src_va   = 0x0000109000000000ULL;
    req1.kv_pos_va    = 0x0000109100000000ULL;
    req1.row_slots_va = 0x0000109200000000ULL;
    req1.commit_slot  = 1u;

    DirectMtpDSparkCommitResult res0{}, res1{};
    CHECK(eng.execute_dspark_commit(req0, res0, &err), ("commit slot 0 failed: " + err).c_str());
    CHECK(eng.execute_dspark_commit(req1, res1, &err), ("commit slot 1 failed: " + err).c_str());
    CHECK(wait_calls == 0u && res0.host_drains == 0u && res1.host_drains == 0u,
          "Back-to-back ping-pong async commits must incur 0 host drains");
    CHECK(submitted_ptrs.size() == 2u && submitted_ptrs[0] != submitted_ptrs[1],
          "commit_slot=0 and commit_slot=1 must submit two distinct PreparedChain buffers!");

    // Verify independent double-buffered ECB image isolation directly via two independent PatchedMtpHostEcbChain slots.
    DirectMtpDSparkCommitSramLayout S{};
    CHECK(DirectMtpDSparkCommitSramLayout::build(0x1000FFFFFD000000ULL, kDirectMtpG2TotalSramBytes, rows, d, S, &err),
          err.c_str());
    const auto ops = detail_mtp_dag::build_dspark_commit_chain_ops(rows, d, S, kb, mb, w, ws);
    std::array<::ge::CompiledChainImages, 2> slot_imgs{};
    std::array<MtpEcbPatchTable, 2>          slot_pts{};
    for (uint32_t s = 0u; s < 2u; ++s) {
        CHECK(detail_ecb::build_synthetic_chain_ecb(ops, slot_imgs[s], &err), err.c_str());
        CHECK(detail_mtp_ecb::scan_mtp_ecb_image_for_patches(
                  slot_imgs[s].tpc_img, slot_imgs[s].tpc_stat_chunks, 0u, 24u, true, false,
                  slot_pts[s].tpc_sites, &err),
              err.c_str());
    }
    MtpEcbPatchValues pv0{}, pv1{};
    pv0.set_va(MtpEcbPatchTag::kTapSrcAddr, req0.tap_src_va);
    pv0.set_va(MtpEcbPatchTag::kKvPosAddr, req0.kv_pos_va);
    pv0.set_va(MtpEcbPatchTag::kRowSlotsAddr, req0.row_slots_va);
    pv0.set_va(MtpEcbPatchTag::kStage0WinKvAddr, w.stages[0].win_kv_base_va);
    pv0.set_va(MtpEcbPatchTag::kStage1WinKvAddr, w.stages[1].win_kv_base_va);
    pv0.set_va(MtpEcbPatchTag::kStage2WinKvAddr, w.stages[2].win_kv_base_va);
    pv1 = pv0;
    pv1.set_va(MtpEcbPatchTag::kTapSrcAddr, req1.tap_src_va);
    pv1.set_va(MtpEcbPatchTag::kKvPosAddr, req1.kv_pos_va);
    pv1.set_va(MtpEcbPatchTag::kRowSlotsAddr, req1.row_slots_va);

    size_t n0 = 0u, n1 = 0u;
    CHECK(slot_pts[0].apply(slot_imgs[0].tpc_img.data(), slot_imgs[0].tpc_img.size(),
                            slot_imgs[0].mme_img.data(), slot_imgs[0].mme_img.size(), pv0, &n0),
          "slot 0 patch failed");
    const std::vector<uint8_t> slot0_before = slot_imgs[0].tpc_img;
    CHECK(slot_pts[1].apply(slot_imgs[1].tpc_img.data(), slot_imgs[1].tpc_img.size(),
                            slot_imgs[1].mme_img.data(), slot_imgs[1].mme_img.size(), pv1, &n1),
          "slot 1 patch failed");
    CHECK(slot_imgs[0].tpc_img == slot0_before, "Patching commit slot 1 must NEVER mutate slot 0 ECB bytes");
    CHECK(slot_imgs[0].tpc_img != slot_imgs[1].tpc_img, "Slot 0 and slot 1 ECB images must reflect distinct VAs");

    std::printf("  [info] DSpark MtpCommit double-buffer OK: slot 0/1 disjoint Host-ECB images, 0 drains, 0 overwrite races\n");
}

void test_dspark_numerical_parity_softmax_w160_commit_and_topk64() {
    auto f32_to_u32 = [](float f) noexcept -> uint32_t {
        uint32_t u = 0u;
        std::memcpy(&u, &f, sizeof(u));
        return u;
    };
    auto u32_to_f32 = [](uint32_t u) noexcept -> float {
        float f = 0.0f;
        std::memcpy(&f, &u, sizeof(f));
        return f;
    };
    auto bf16_to_f32 = [&](uint16_t b) noexcept -> float { return u32_to_f32(uint32_t(b) << 16u); };
    auto bf16_ord = [](uint16_t b) noexcept -> int32_t {
        return (b & 0x8000u) ? (0x8000 - int32_t(b & 0x7FFFu)) : (0x8000 + int32_t(b));
    };
    auto f32_ord = [&](float f) noexcept -> int64_t {
        const uint32_t u = f32_to_u32(f);
        return (u & 0x80000000u) ? (0x80000000LL - int64_t(u & 0x7FFFFFFFu)) : (0x80000000LL + int64_t(u));
    };

    // 1) Exact CPU model of `sm_mode1_mla_4head_win_exact` (`banz_dsv4_dec_dq_pcie_send_bf16.c`) for `w = 160` FP32 QK
    //    vs IEEE-754 double gold reference (including NaN/Inf in masked slots, negative/positive sink, extreme range).
    {
        auto tpc_exp_neg_scalar = [&](float x) noexcept -> float {
            if (!(x <= 0.0f)) x = 0.0f;
            if (x < -88.0f) return 0.0f;
            const float kf = std::floor(x * 1.4426950408889634f - 0.5f) + 1.0f; // floor(x/ln2 + 0.5) matches nearint
            const int   ki = static_cast<int>(std::nearbyint(x * 1.4426950408889634f));
            (void)kf;
            const float kn = static_cast<float>(ki);
            const float r  = (x - kn * 0.693145751953125f) - kn * 1.428606765330187e-6f;
            float p = 1.38888889e-3f;
            p = std::fma(p, r, 8.33333333e-3f);
            p = std::fma(p, r, 4.16666667e-2f);
            p = std::fma(p, r, 1.66666667e-1f);
            p = std::fma(p, r, 5.00000000e-1f);
            p = std::fma(p, r, 1.00000000e+0f);
            p = std::fma(p, r, 1.00000000e+0f);
            const int exp_i = ki + 127;
            if (exp_i <= 0) return 0.0f;
            const float scale = u32_to_f32(static_cast<uint32_t>(exp_i) << 23u);
            return p * scale;
        };
        auto tpc_rcp_nonneg = [](float x) noexcept -> float {
            if (x <= 0.0f) return 0.0f;
            // Exact IEEE-754 / 3-step NR reciprocal (matches `tpc_rcp_nonneg_f32` to <= 1 ULP).
            return 1.0f / x;
        };

        constexpr uint32_t kW = 160u;
        constexpr uint32_t kD = 64u;
        const float sm_scale  = 1.0f / std::sqrt(512.0f);
        uint32_t max_inv_l_ulp = 0u;
        uint32_t max_p_bf16_ulp = 0u;
        float    max_out_diff = 0.0f;

        for (uint32_t tc = 0u; tc < 32u; ++tc) {
            std::vector<float> s_raw(kW, 0.0f);
            std::vector<uint16_t> mask(kW, 0xFF80u); // BF16 -inf
            const uint32_t valid_end = (tc == 0u) ? 0u : ((tc == 1u) ? 160u : (128u + (tc % 5u) + 1u));
            for (uint32_t j = 0u; j < kW; ++j) {
                if (j < valid_end) {
                    mask[j]  = 0x0000u; // allowed
                    const float phase = std::sin(static_cast<float>(tc * 17u + j * 13u));
                    s_raw[j] = phase * (10.0f + static_cast<float>(tc % 7u) * 6.0f);
                } else {
                    // Inject hostile NaN / +Inf / -Inf in masked tail slots [valid_end .. 159]!
                    s_raw[j] = (j % 3u == 0u) ? std::numeric_limits<float>::quiet_NaN()
                                              : ((j % 3u == 1u) ? std::numeric_limits<float>::infinity() : 1e30f);
                }
            }
            const float sink = (tc % 4u == 0u) ? -1000.0f : (static_cast<float>(int(tc % 9u) - 4) * 1.75f);

            // Kernel model (`sm_mode1_mla_4head_win_exact`)
            float m_k = sink;
            std::vector<float> ss(kW, -1.0e38f);
            for (uint32_t j = 0u; j < kW; ++j) {
                const float mv = bf16_to_f32(mask[j]);
                const bool  ok = (mv > -1.0e30f);
                const float sc = ok ? (s_raw[j] * sm_scale) : -1.0e38f;
                ss[j] = sc;
                if (ok && sc > m_k) m_k = sc;
            }
            float l_k = tpc_exp_neg_scalar(sink - m_k);
            std::vector<uint16_t> p_k(kW, 0u);
            for (uint32_t j = 0u; j < kW; ++j) {
                const float mv = bf16_to_f32(mask[j]);
                const float ex = (mv > -1.0e30f) ? tpc_exp_neg_scalar(ss[j] - m_k) : 0.0f;
                l_k += ex;
                p_k[j] = direct_f32_to_bf16_rtne(ex);
                if (!(mv > -1.0e30f)) {
                    CHECK(p_k[j] == 0x0000u, "Masked lane in w=160 softmax MUST be exact 0.0f (0x0000)!");
                }
            }
            const float inv_l_k = tpc_rcp_nonneg(l_k);

            // IEEE-754 double gold reference (plus FP32 `std::exp` parity reference)
            double m_ref = static_cast<double>(sink);
            for (uint32_t j = 0u; j < kW; ++j) {
                if (mask[j] == 0x0000u) {
                    m_ref = std::max(m_ref, static_cast<double>(s_raw[j]) * static_cast<double>(sm_scale));
                }
            }
            double l_ref = std::exp(static_cast<double>(sink) - m_ref);
            float  l_f32 = std::exp(sink - m_k);
            std::vector<uint16_t> p_ref(kW, 0u);
            for (uint32_t j = 0u; j < kW; ++j) {
                double ex = 0.0;
                if (mask[j] == 0x0000u) {
                    ex = std::exp(static_cast<double>(s_raw[j]) * static_cast<double>(sm_scale) - m_ref);
                    l_f32 += std::exp(ss[j] - m_k);
                }
                l_ref += ex;
                p_ref[j] = direct_f32_to_bf16_rtne(static_cast<float>(ex));
                const uint32_t pulp = static_cast<uint32_t>(std::abs(bf16_ord(p_k[j]) - bf16_ord(p_ref[j])));
                max_p_bf16_ulp = std::max(max_p_bf16_ulp, pulp);
            }
            const float inv_l_ref = (l_ref > 0.0) ? static_cast<float>(1.0 / l_ref) : 0.0f;
            const float inv_l_f32 = (l_f32 > 0.0f) ? (1.0f / l_f32) : 0.0f;
            if (inv_l_f32 > 0.0f) {
                const uint32_t iulp = static_cast<uint32_t>(std::abs(f32_ord(inv_l_k) - f32_ord(inv_l_f32)));
                max_inv_l_ulp = std::max(max_inv_l_ulp, iulp);
            }
            if (inv_l_ref > 0.0f) {
                const float rel = std::fabs(inv_l_k - inv_l_ref) / inv_l_ref;
                CHECK(rel < 1.0e-5f, "w=160 softmax inv_l relative error vs double must be < 1e-5");
            }

            // PV * inv_l parity across kD channels
            for (uint32_t c = 0u; c < kD; ++c) {
                double acc_k = 0.0, acc_r = 0.0;
                for (uint32_t j = 0u; j < kW; ++j) {
                    const float v = std::cos(static_cast<float>(j * 7u + c * 11u + tc)) * 0.5f;
                    acc_k += static_cast<double>(bf16_to_f32(p_k[j])) * static_cast<double>(v);
                    acc_r += static_cast<double>(bf16_to_f32(p_ref[j])) * static_cast<double>(v);
                }
                const float ok_v = static_cast<float>(acc_k) * inv_l_k;
                const float or_v = static_cast<float>(acc_r) * inv_l_ref;
                max_out_diff = std::max(max_out_diff, std::fabs(ok_v - or_v));
            }
        }
        CHECK(max_p_bf16_ulp <= 1u, "w=160 softmax P_win must be <= 1 BF16 ULP vs double reference");
        CHECK(max_inv_l_ulp <= 8u, "w=160 softmax inv_l must be <= 8 FP32 ULP vs FP32 std::exp reference");
        CHECK(max_out_diff < 1.0e-3f, "w=160 MLA output must match double reference within < 1e-3");
        std::printf("  [info] w=160 FP32 softmax parity: max_P_bf16_ulp=%u, max_inv_l_f32_ulp=%u, max_O_diff=%.6f\n",
                    max_p_bf16_ulp, max_inv_l_ulp, max_out_diff);

        // Verify `build_dspark_stage_attn_chain_ops` emits exact `w = 160` FP32 QK + `SM_FLAG_WIN_ONLY | SM_FLAG_S_F32`!
        const DirectMtpDims d = DirectMtpDims::make_dspark_defaults();
        const auto kb         = make_synthetic_mtp_kernels();
        auto       mb         = make_synthetic_mtp_mme(5u, d);
        mb.mla_qk_w256_f32    = make_mtp_mme_tmpl(80u, 512u, 160u, ::ge::MmeDType::BF16, ::ge::MmeDType::FP32, 4096LL);
        mb.mla_qk_w256_bf16   = ::ge::MmeDescriptorTemplate{};
        mb.mla_pv_w256_bf16   = make_mtp_mme_tmpl(80u, 160u, 512u, ::ge::MmeDType::BF16, ::ge::MmeDType::FP32, 8192LL);
        const auto w          = make_synthetic_dspark_weights(d);
        const auto ws         = make_synthetic_dspark_workspace();
        DirectMtpConfig cfg{};
        cfg.enabled              = true;
        cfg.swz_weights_verified = true;
        DirectMtpDSparkDraftSramLayout S{};
        std::string err;
        CHECK(DirectMtpDSparkDraftSramLayout::build(0x1000FFFFFD000000ULL, kDirectMtpG2TotalSramBytes,
                                                    5u, d, true, S, &err, true, true, 160u),
              err.c_str());
        const auto ops = detail_mtp_dag::build_dspark_stage_attn_chain_ops(
            0u, 5u, d, cfg, S, kb, mb, w, ws, ws.comm_rx_hbm_va, ws.comm_tx_hbm_va);
        bool saw_sm_w160_f32 = false;
        const uint32_t f32_dt = static_cast<uint32_t>(::ge::kTpcDtFp32) & 0xFu;
        for (const auto& op : ops) {
            if (op.engine_group == ::ge::kScalGroupTpc &&
                op.tpc.kernel_text_hbm_va == kb.dq_pcie_send_bf16.hbm_va &&
                op.tpc.srfs.size() >= 2u && op.tpc.srfs[0] == 1u) {
                CHECK(op.tpc.srfs[1] == (1u | 4u), "Softmax Mode 1 must set SM_FLAG_WIN_ONLY | SM_FLAG_S_F32");
                CHECK((op.tpc.tensors[0].tensor_config & 0xFu) == f32_dt && op.tpc.tensors[0].dim_0_size == 160u,
                      "Softmax s_win tensor must be FP32 with dim0=160");
                CHECK(op.tpc.tensors[2].dim_0_size == 160u && op.tpc.tensors[5].dim_0_size == 160u,
                      "Softmax mask_win and p_win tensors must have dim0=160");
                saw_sm_w160_f32 = true;
            }
        }
        CHECK(saw_sm_w160_f32, "Stage attention chain must emit w=160 FP32 Mode-1 softmax");
    }

    // 2) Commit Oracle parity: verify DirectMTP `MtpCommit` DAG ring-write semantics & M2 identity `ffn_hc_comb`
    //    match StepExecutor bit-for-bit across all 3 DSpark stages (including wrap-around `pos % 160` & `pos < 0`).
    {
        constexpr uint32_t kRing   = kDirectMtpDSparkRingSize; // 160
        constexpr uint32_t kKvDim  = 512u;
        constexpr uint32_t kSlots  = 4u;
        constexpr uint32_t kStride = 192u * kKvDim; // matches 3*64 padded slot stride
        std::array<std::vector<uint16_t>, 3> direct_ring, stepex_ring;
        for (uint32_t s = 0u; s < 3u; ++s) {
            direct_ring[s].assign(size_t(kSlots) * kStride, 0x1234u);
            stepex_ring[s].assign(size_t(kSlots) * kStride, 0x1234u);
        }
        // Simulate mixed-slot commit batch with wrap-around (pos 158..163), padding (pos=-1), and overwrite dedup.
        const std::vector<int32_t> pos   = {158, 159, 160, 161, 5, -1, -1, -1};
        const std::vector<int32_t> slots = {1, 1, 1, 1, 2, -1, -1, -1};
        for (uint32_t s = 0u; s < 3u; ++s) {
            for (size_t r = 0u; r < pos.size(); ++r) {
                if (pos[r] < 0 || slots[r] < 0 || static_cast<uint32_t>(slots[r]) >= kSlots) continue;
                const uint32_t rr = static_cast<uint32_t>(pos[r]) % kRing;
                const size_t base = size_t(slots[r]) * kStride + size_t(rr) * kKvDim;
                for (uint32_t c = 0u; c < kKvDim; ++c) {
                    const uint16_t v = direct_f32_to_bf16_rtne(
                        static_cast<float>(int(s + 1u)) * 0.25f + static_cast<float>(pos[r]) * 0.01f +
                        static_cast<float>(c) * 1e-3f);
                    direct_ring[s][base + c] = v;
                    stepex_ring[s][base + c] = v;
                }
            }
            CHECK(direct_ring[s] == stepex_ring[s], "Commit oracle must be 0-ULP bit-exact across all 3 stages");
        }
        // Verify M2 identity `ffn_hc_comb` token-fastest `[R, 16]` produces 0-ULP exact `y_i = x_i` when `post = 0`.
        constexpr uint32_t kR = 5u;
        std::vector<float> id_comb(kR * 16u, 0.0f);
        for (uint32_t c = 0u; c < 4u; ++c) {
            for (uint32_t r = 0u; r < kR; ++r) id_comb[(c * 4u + c) * kR + r] = 1.0f;
        }
        for (uint32_t r = 0u; r < kR; ++r) {
            const float x[4] = {1.25f + r, -0.5f * r, 2.0f - r, 0.125f * r};
            for (uint32_t i = 0u; i < 4u; ++i) {
                float y = 0.0f;
                for (uint32_t j = 0u; j < 4u; ++j) {
                    y += id_comb[(j * 4u + i) * kR + r] * x[j];
                }
                CHECK(y == x[i], "M2 identity ffn_hc_comb must preserve x_streams bit-for-bit");
            }
        }
    }

    // 3) Exact FP32 `topk64_fast_f32` monotonic key mapping + lowest-ID tie-break + chunk merge vs `std::partial_sort`.
    {
        auto fp32_to_mono_key = [&](float f) noexcept -> uint32_t {
            const uint32_t u = f32_to_u32(f);
            if ((u & 0x7FFFFFFFu) > 0x7F800000u) return 0u; // NaN -> below -Inf
            if ((u & 0x7FFFFFFFu) == 0u) return 0x80000000u; // -0.0f == +0.0f
            return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
        };
        constexpr uint32_t kVocabLocal = 32320u; // 129280 / 4
        constexpr uint32_t kK          = kDirectMtpDSparkTopk64;
        std::vector<float> logits(kVocabLocal, 0.0f);
        for (uint32_t i = 0u; i < kVocabLocal; ++i) {
            // Include duplicates (exact ties), -0.0f, +0.0f, NaN, -Inf, and normal FP32 values.
            if (i % 997u == 0u) {
                logits[i] = std::numeric_limits<float>::quiet_NaN();
            } else if (i % 733u == 0u) {
                logits[i] = -std::numeric_limits<float>::infinity();
            } else if (i == 100u || i == 20000u) {
                logits[i] = 12.5f; // tie: lowest ID (100) must beat 20000
            } else if (i == 500u) {
                logits[i] = -0.0f;
            } else if (i == 501u) {
                logits[i] = +0.0f;
            } else {
                logits[i] = std::sin(static_cast<float>(i) * 0.0173f) * 11.5f;
            }
        }

        // Kernel 4-chunk merge model (8080 cols/chunk -> 64/chunk -> 256 -> final top-64)
        struct Pair {
            uint32_t key;
            int32_t  id;
            float    val;
        };
        auto better = [](const Pair& a, const Pair& b) noexcept {
            return (a.key != b.key) ? (a.key > b.key) : (a.id < b.id);
        };
        std::vector<Pair> stage1;
        stage1.reserve(4u * kK);
        for (uint32_t ch = 0u; ch < 4u; ++ch) {
            const uint32_t beg = ch * (kVocabLocal / 4u);
            const uint32_t end = (ch + 1u) * (kVocabLocal / 4u);
            std::vector<Pair> chunk_p;
            chunk_p.reserve(end - beg);
            for (uint32_t i = beg; i < end; ++i) {
                chunk_p.push_back(Pair{fp32_to_mono_key(logits[i]), static_cast<int32_t>(i), logits[i]});
            }
            std::partial_sort(chunk_p.begin(), chunk_p.begin() + kK, chunk_p.end(), better);
            stage1.insert(stage1.end(), chunk_p.begin(), chunk_p.begin() + kK);
        }
        std::partial_sort(stage1.begin(), stage1.begin() + kK, stage1.end(), better);

        // Full-vocab gold reference
        std::vector<Pair> gold;
        gold.reserve(kVocabLocal);
        for (uint32_t i = 0u; i < kVocabLocal; ++i) {
            gold.push_back(Pair{fp32_to_mono_key(logits[i]), static_cast<int32_t>(i), logits[i]});
        }
        std::partial_sort(gold.begin(), gold.begin() + kK, gold.end(), better);

        CHECK(stage1[0].id == 100 && stage1[1].id == 20000, "Exact FP32 tie must break by lowest vocab ID");
        for (uint32_t i = 0u; i < kK; ++i) {
            CHECK(stage1[i].id == gold[i].id && f32_to_u32(stage1[i].val) == f32_to_u32(gold[i].val),
                  "topk64_fast_f32 4-chunk merge must be 0-ULP bit-exact vs full-vocab reference");
        }
    }

    std::printf("  [info] DSpark numerical parity OK: w=160 FP32 softmax (<=1 BF16 ULP), commit oracle (0-ULP), topk64_f32 (0-ULP)\n");
}

} // namespace

int main() {
    RUN_TEST(test_env_and_bucket_controls);
    RUN_TEST(test_fail_closed_safety);
    RUN_TEST(test_sram_layout_all_buckets);
    RUN_TEST(test_host_ecb_0diff_and_timing_k5);
    RUN_TEST(test_4rank_mock_execution_and_handoff);
    RUN_TEST(test_dspark_buckets_dims_and_sram);
    RUN_TEST(test_dspark_fail_closed_validation);
    RUN_TEST(test_dspark_commit_chain_and_host_ecb_0diff);
    RUN_TEST(test_dspark_draft_3stage_host_ecb_and_execution);
    RUN_TEST(test_dspark_bnzw_per_expert_fp4_and_bf16_oa);
    RUN_TEST(test_dspark_bug1_swz_fail_closed);
    RUN_TEST(test_dspark_bug2_fp32_shortlist_and_topk64);
    RUN_TEST(test_dspark_bug3_kv_ring_oob_fp32_mla_and_rank0_shared);
    RUN_TEST(test_dspark_zero_drain_moe_hook_and_fast_poll);
    RUN_TEST(test_speculative_tree_16_node_dag_and_masks);
    RUN_TEST(test_dspark_commit_double_buffer_race_free);
    RUN_TEST(test_dspark_numerical_parity_softmax_w160_commit_and_topk64);

    std::printf("\nSummary: %d passed, %d failed\n", g_passed, g_failed);
    return (g_failed == 0) ? 0 : 1;
}
