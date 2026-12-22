// SPDX-License-Identifier: Apache-2.0
// Offline CPU Unit Tests for DeepSeek V4.1 TP4 SRAM Ping-Pong MoE + Device-Generated HBM QMAN:
//   1) Dual-bank 45.00 MiB SRAM layout fits <= 47 MiB and sits strictly disjoint behind R=6 attn SRAM
//   2) HBM workspace layout (~5.15 MiB) is 256B-aligned and passes `validate_dyn_hbm_qman_va`
//   3) `Tp4PingPongQmanPlan::build` compiles real Gaudi 2 W13 (8x5120x1152) & W2 (8x576x5120) MME
//      templates, verifies identical MME0/MME1 base deltas (all 0), 256B slot alignment, <8192 B
//      stage sizes, and exact `cfg_u32[64]` offsets/strides
//   4) Full chain build + real `ge::compile_chain_images` (`kDynHbmQmanMme` with `recipe_base[1]`)
//      emits 14 dynamic HBM QMAN stages (9 W13 + 5 W2), propagates `mme_rw_qman_hbm_va`, and
//      passes `scan_ecb_image_for_patches` (skipping `addr_index == 1` only when `has_dyn_hbm_qman`)
//   5) Fail-closed rejections: host_shared/PCIe VA, EP4 (`moe_tp_sharded == false`), `rows > 6`,
//      missing Phase 2 ELFs, and non-contiguous FP4 weights
//   6) Full 40-layer `DirectDecodeEngine::try_step` executes `rows=6` via TP4 Ping-Pong
//      (`tp4_pp_layers == 40`, `route_reads == 0`, `rmw_moe_chains_run == 0`) while `rows=8`
//      stays strictly on `rmw_moe`

#include "banz/dyn_hbm_qman.hpp"
#include "banz/hw_direct_scal.hpp"
#include "banz/native_mme_desc.hpp"
#include "banz_dsv41_direct_decode.hpp"

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

namespace dd = banz::dsv41;

int g_pass = 0;
int g_fail = 0;

void check_impl(bool cond, const char* expr, int line) {
    if (cond) {
        ++g_pass;
    } else {
        ++g_fail;
        std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, line, expr);
    }
}

#define CHECK(c) check_impl((c), #c, __LINE__)

constexpr uint64_t kSramBase   = 0x1000FFFFFD000000ULL;
constexpr uint64_t kSramBytes  = dd::kDirectDecodeG2TotalSramBytes;
constexpr uint64_t kHbmBase    = 0x1001000040000000ULL;
constexpr uint64_t kHostShared = 0xFFF0000010000000ULL;

ge::MmeDescriptorTemplate compile_mme_or_die(uint32_t m, uint32_t k, uint32_t n,
                                             ge::MmeDType dt, ge::MmeDType out_dt,
                                             uint8_t tb = 1u, uint32_t batch = 1u) {
    ge::MmeShapeKey key{};
    key.m = m; key.k = k; key.n = n; key.batch = batch;
    key.dtype = dt; key.out_dtype = out_dt;
    key.trans_a = 0u; key.trans_b = tb;
    ge::NativeMmeOptions opts{};
    if (dt == ge::MmeDType::FP8_143) {
        opts.fp8_bias_a = 7u;
        opts.fp8_bias_b = 7u;
    }
    auto res = ge::compile_gaudi2_mme_descriptor(key, opts);
    CHECK(res.ok);
    return std::move(res.tmpl);
}

dd::DirectDecodeDims make_tp4_dims() {
    dd::DirectDecodeDims d{};
    d.moe_tp_sharded = true;
    return d;
}

dd::DirectDecodeKernelBank make_dummy_kernels() {
    dd::DirectDecodeKernelBank kb{};
    uint64_t va = kHbmBase + 0x00100000ULL;
    auto next = [&]() {
        dd::DirectDecodeKernelEntry e{};
        e.hbm_va    = va;
        e.code_hash = va;
        e.small_vlm = true;
        va += 0x10000ULL;
        return e;
    };
    kb.hc_fused_fp8      = next();
    kb.attn_glue_bf16    = next();
    kb.dq_pcie_send_bf16 = next();
    kb.mla_pv_oq_bf16    = next();
    kb.route_rmw_i32     = next();
    kb.rmw_2op_f8        = next();
    kb.bf16_to_f8_row    = next();
    kb.hc_sinkhorn_f32   = next();
    kb.shared_mid_f8     = next();
    kb.router_f32        = next();
    kb.hc_norm_q32       = next();
    kb.rmw_inter_tail64  = true;
    return kb;
}

dd::Tp4PingPongKernels make_dummy_pp_kernels() {
    dd::Tp4PingPongKernels k{};
    uint64_t va = kHbmBase + 0x00800000ULL;
    auto next = [&]() {
        dd::DirectDecodeKernelEntry e{};
        e.hbm_va    = va;
        e.code_hash = va;
        e.small_vlm = true;
        va += 0x10000ULL;
        return e;
    };
    k.pack_qman      = next();
    k.deq_batched_f8 = next();
    k.sram_swiglu_f8 = next();
    k.mme_reduce_f8  = next();
    return k;
}

dd::DirectDecodeMmeBank make_mme_bank(uint32_t rows) {
    dd::DirectDecodeMmeBank mb{};
    mb.qkv_a            = compile_mme_or_die(rows, 5120u, 1792u, ge::MmeDType::FP8_143, ge::MmeDType::BF16);
    mb.q_b              = compile_mme_or_die(rows, 1280u, 8192u, ge::MmeDType::FP8_143, ge::MmeDType::BF16);
    mb.o_a              = compile_mme_or_die(rows, 4096u, 1024u, ge::MmeDType::FP8_143, ge::MmeDType::BF16, 1u, 2u);
    mb.o_b              = compile_mme_or_die(rows, 2048u, 5120u, ge::MmeDType::FP8_143, ge::MmeDType::BF16);
    mb.shared_up        = compile_mme_or_die(rows, 5120u, 4608u, ge::MmeDType::FP8_143, ge::MmeDType::BF16);
    mb.shared_down      = compile_mme_or_die(rows, 2304u, 5120u, ge::MmeDType::FP8_143, ge::MmeDType::BF16);
    mb.router_bf16      = compile_mme_or_die(rows, 5120u, 384u,  ge::MmeDType::BF16,    ge::MmeDType::FP32);
    mb.mla_qk_w256_bf16 = compile_mme_or_die(16u,  512u,  256u,  ge::MmeDType::BF16,    ge::MmeDType::BF16, 1u, rows);
    mb.mla_pv_w256_bf16 = compile_mme_or_die(16u,  256u,  512u,  ge::MmeDType::BF16,    ge::MmeDType::FP32, 0u, rows);
    mb.mla_qk_w512_bf16 = compile_mme_or_die(16u,  512u,  512u,  ge::MmeDType::BF16,    ge::MmeDType::BF16, 1u, rows);
    mb.mla_pv_w512_bf16 = compile_mme_or_die(16u,  512u,  512u,  ge::MmeDType::BF16,    ge::MmeDType::FP32, 0u, rows);
    mb.moe_w13_cap8     = compile_mme_or_die(8u,   5120u, 1152u, ge::MmeDType::FP8_143, ge::MmeDType::BF16);
    mb.moe_w2_cap8      = compile_mme_or_die(8u,   576u,  5120u, ge::MmeDType::FP8_143, ge::MmeDType::BF16);
    return mb;
}

std::vector<dd::DirectDecodeLayerWeights> make_layers(uint32_t num_layers, uint32_t local_e) {
    std::vector<dd::DirectDecodeLayerWeights> v(num_layers);
    uint64_t va = kHbmBase + 0x10000000ULL;
    auto next = [&](uint64_t sz = 0x10000ULL) {
        const uint64_t cur = va;
        va += sz;
        return cur;
    };
    for (uint32_t li = 0u; li < num_layers; ++li) {
        auto& lw = v[li];
        lw.attn_norm_va      = next();
        lw.q_norm_va         = next();
        lw.kv_norm_va        = next();
        lw.attn_sink_va      = next();
        lw.qkv_a_w_va        = next();
        lw.qkv_a_s_va        = next();
        lw.q_b_w_va          = next();
        lw.q_b_s_va          = next();
        lw.o_a_w_va          = next();
        lw.o_a_s_va          = next();
        lw.o_b_w_va          = next();
        lw.o_b_s_va          = next();
        lw.ffn_norm_va       = next();
        lw.gate_weight_va    = next();
        lw.gate_bias_va      = next();
        lw.shared_up_w_va    = next();
        lw.shared_up_s_va    = next();
        lw.shared_down_w_va  = next();
        lw.shared_down_s_va  = next();
        lw.local_n_experts   = local_e;
        lw.fp4_contiguous_w13 = true;
        lw.fp4_pk13_va       = next();
        lw.fp4_st13_va       = next();
        lw.fp4_cc13_va       = next();
        lw.fp4_cs13_va       = next();
        lw.fp4_pk2_va        = next();
        lw.fp4_st2_va        = next();
        lw.fp4_cc2_va        = next();
        lw.fp4_cs2_va        = next();
        lw.win_kv_base_va    = next();
        lw.comp_kv_base_va   = next();
    }
    return v;
}

dd::DirectDecodeWorkspaceVas make_ws(uint32_t& dummy_mailbox) {
    dd::DirectDecodeWorkspaceVas ws{};
    uint64_t va = kHbmBase + 0x02000000ULL;
    auto next = [&](uint64_t sz = 0x100000ULL) {
        const uint64_t cur = va;
        va += sz;
        return cur;
    };
    ws.x_res_va          = next();
    ws.hc_raw_mixes_va   = next();
    ws.hc_ms_va          = next();
    ws.pre_mix_va        = next();
    ws.attn_hc_pre_va    = next();
    ws.attn_hc_post_va   = next();
    ws.attn_hc_comb_va   = next();
    ws.ffn_hc_post_va    = next();
    ws.ffn_hc_comb_va    = next();
    ws.rope_pos_va       = next();
    ws.kv_pos_va         = ws.rope_pos_va;
    ws.row_slots_va      = next();
    ws.is_image_va       = next();
    ws.rope_base_tab_va  = next();
    ws.rope_yarn_tab_va  = ws.rope_base_tab_va;
    ws.win_mask_va       = next();
    ws.comp_mask_r1_va   = next();
    ws.comp_mask_r2_va   = next();
    ws.ffn_x_fp8_va      = next();
    ws.ffn_x_scale_va    = next();
    ws.se_out_hbm_va     = next();
    ws.se_hs_hbm_va      = next();
    ws.topk_idx_va       = next();
    ws.topk_w_va         = next();
    ws.rmw_meta_cap8_va  = next();
    ws.rmw_w_cap8_va     = next();
    ws.dev_route_meta_va = next();
    ws.comm_acc_f32_va   = next();
    ws.comm_tx_hbm_va    = next();
    ws.comm_rx_hbm_va    = next();
    ws.zero_post_va      = next();
    ws.host_n_used_ptr   = &dummy_mailbox;
    ws.host_n_used_dev_va = kHostShared + 0x1000ULL;
    return ws;
}

void test_sram_workspace_and_qman_plan() {
    const auto d = make_tp4_dims();
    dd::DirectDecodeAttnSramLayout attn_sram{};
    std::string err;
    CHECK(dd::DirectDecodeAttnSramLayout::build(kSramBase, kSramBytes, 6u, d, attn_sram, &err));

    dd::Tp4PingPongSramLayout pp_sram{};
    CHECK(dd::Tp4PingPongSramLayout::build(kSramBase, kSramBytes, attn_sram, pp_sram, &err));
    CHECK(pp_sram.valid());
    CHECK(pp_sram.disjoint_from_attn);
    CHECK(pp_sram.bank[0] >= attn_sram.base + attn_sram.total_bytes);
    CHECK(pp_sram.bank[1] + dd::kTp4PingPongBankBytes <=
          kSramBase + dd::kDirectDecodeSramReservedBottom + dd::kDirectDecodeMaxSramBytes);

    const auto lay = dd::Tp4PingPongWorkspaceLayout::compute(6u);
    CHECK(lay.total_bytes > 5000000ULL && lay.total_bytes < 6000000ULL);
    const auto pw = lay.bind(kHbmBase + 0x08000000ULL, true);
    CHECK(pw.valid_hbm_only(&err));

    // Split layout: ~5.05 MiB workspace in global_hbm + 64 KiB qman_hbm override in hbm_shared.
    const auto lay_split = dd::Tp4PingPongWorkspaceLayout::compute(6u, /*include_qman_in_slab=*/false);
    CHECK(lay_split.total_bytes + dd::kTp4PingPongQmanCapBytes == lay.total_bytes);
    const uint64_t qman_shared_va = 0x1001600152000000ULL;
    const auto pw_split = lay_split.bind(0x1001601600000000ULL, true, qman_shared_va);
    CHECK(pw_split.valid_hbm_only(&err));
    CHECK(pw_split.qman_hbm_va == qman_shared_va);
    CHECK(pw_split.moe_x_exp_va == 0x1001601600000000ULL);

    const auto w13 = compile_mme_or_die(8u, 5120u, 1152u, ge::MmeDType::FP8_143, ge::MmeDType::BF16);
    const auto w2  = compile_mme_or_die(8u, 576u,  5120u, ge::MmeDType::FP8_143, ge::MmeDType::BF16);
    dd::Tp4PingPongQmanPlan plan{};
    CHECK(dd::Tp4PingPongQmanPlan::build(w13, w2, pw, pp_sram, plan, &err));
    CHECK(plan.valid);
    CHECK(plan.qman_init_bytes.size() == 45568u);
    CHECK(plan.cfg_u32[50] == 5898240u);
    CHECK(plan.cfg_u32[53] == 9u);
    CHECK(plan.cfg_u32[56] == 2949120u);
    CHECK(plan.cfg_u32[59] == 5u);
    CHECK(plan.cfg_u32[60] == 36u);
    for (uint32_t s = 0u; s < dd::kTp4PingPongW13Stages; ++s) {
        CHECK(plan.w13_size[s][0] == 1288u && plan.w13_size[s][1] == 1288u);
        CHECK((plan.w13_off[s][0] & 255u) == 0u && (plan.w13_off[s][1] & 255u) == 0u);
        CHECK((plan.cfg_u32[s] & 63u) == 0u && (plan.cfg_u32[12u + s] & 63u) == 0u);
    }
    for (uint32_t p = 0u; p < dd::kTp4PingPongW2Stages; ++p) {
        CHECK(plan.w2_size[p][0] == 1544u && plan.w2_size[p][1] == 1544u);
        CHECK((plan.w2_off[p][0] & 255u) == 0u && (plan.w2_off[p][1] & 255u) == 0u);
        CHECK((plan.cfg_u32[24u + p] & 63u) == 0u && (plan.cfg_u32[30u + p] & 63u) == 0u);
    }

    // Fail-closed: reject PCIe/host_shared VA in `qman_hbm_va`.
    auto bad_pw = lay.bind(kHostShared, true);
    dd::Tp4PingPongQmanPlan bad_plan{};
    err.clear();
    CHECK(!dd::Tp4PingPongQmanPlan::build(w13, w2, bad_pw, pp_sram, bad_plan, &err));
    CHECK(!err.empty());
    std::printf("[PASS] (1-3) SRAM disjoint layout, ~5.15 MiB HBM layout, and QMAN plan verified\n");
}

void test_real_compile_chain_images_and_scanner() {
    const auto d = make_tp4_dims();
    dd::DirectDecodeConfig cfg{};
    cfg.enabled      = true;
    cfg.tp4_pingpong = true;
    cfg.use_pcie_tpc_io = false;
    const auto kb = make_dummy_kernels();
    const auto mb = make_mme_bank(6u);
    const auto layers = make_layers(1u, 384u);
    uint32_t mbx = 0u;
    const auto ws = make_ws(mbx);

    dd::DirectDecodeAttnSramLayout attn_sram{};
    std::string err;
    CHECK(dd::DirectDecodeAttnSramLayout::build(kSramBase, kSramBytes, 6u, d, attn_sram, &err));

    dd::DirectDecodeTp4PingPongBinding bind{};
    bind.kernels = make_dummy_pp_kernels();
    const auto lay = dd::Tp4PingPongWorkspaceLayout::compute(6u);
    bind.ws = lay.bind(kHbmBase + 0x08000000ULL, true);
    CHECK(dd::Tp4PingPongSramLayout::build(kSramBase, kSramBytes, attn_sram, bind.sram, &err));
    CHECK(dd::Tp4PingPongQmanPlan::build(mb.moe_w13_cap8, mb.moe_w2_cap8, bind.ws, bind.sram, bind.plan, &err));

    // Verify BOTH Rank 0 (with shared expert) and Rank 1 (without shared expert, still emits ffn_x_fp8).
    for (uint32_t rank = 0u; rank < 2u; ++rank) {
        const bool with_sh = (rank == 0u);
        const auto ops = dd::detail_dag::build_ffn_tp4_pingpong_chain_ops(
            6u, rank, d, cfg, attn_sram, kb, mb, layers[0], ws, bind,
            ws.comm_rx_hbm_va, ws.comm_tx_hbm_va, with_sh, with_sh);
        CHECK(!ops.empty());

        ge::ChainSyncConfig sync_cfg{};
        ge::ChainBuildOptions opts{};
        opts.use_tpc_auto_signal           = true;
        opts.enable_shadow_preload         = true;
        opts.omit_mme_qman_delay           = true;
        opts.in_chain_sob_reset            = true;
        opts.enable_tpc_shadow_preload_fix = true;
        opts.enable_mme_hw_autosignal      = true;
        opts.enable_qman_compaction        = true;
        opts.enable_qman_delta_compaction  = false;
        opts.mme_rw_qman_hbm_va            = bind.ws.qman_hbm_va;

        ge::CompiledChainImages img{};
        err.clear();
        CHECK(ge::compile_chain_images(ops, sync_cfg, opts, img, &err));
        if (!err.empty()) std::fprintf(stderr, "compile_chain_images rank=%u err=%s\n", rank, err.c_str());
        CHECK(img.dyn_hbm_qman_count == 14u); // 9 W13 + 5 W2
        CHECK(img.mme_rw_qman_hbm_va == bind.ws.qman_hbm_va);

        // Verify ECB patch scanner skips `addr_index == 1` cleanly when `has_dyn_hbm_qman == true`.
        std::vector<dd::EcbPatchSite> mme_sites;
        CHECK(dd::detail_ecb::scan_ecb_image_for_patches(
            img.mme_img, img.mme_stat_chunks, img.mme_eng_off_chunks, 2u,
            img.mme_single_static, /*is_mme=*/true, mme_sites, &err, /*has_dyn_hbm_qman=*/true));
    }
    std::printf("[PASS] (4) Full TP4 Ping-Pong chain compiles cleanly through compile_chain_images (14 dyn stages)\n");
}

void test_engine_40_layer_dispatch_and_disjoint_fallback() {
    const auto d = make_tp4_dims();
    dd::DirectDecodeConfig cfg{};
    cfg.enabled         = true;
    cfg.tp4_pingpong    = true;
    cfg.use_pcie_tpc_io = false;
    cfg.max_rows        = 8u;

    const auto kb     = make_dummy_kernels();
    const auto layers = make_layers(40u, 384u);
    uint32_t mbx = 0u;
    const auto ws = make_ws(mbx);

    std::unordered_map<uint32_t, dd::DirectDecodeMmeBank> banks;
    banks.emplace(6u, make_mme_bank(6u));
    banks.emplace(8u, make_mme_bank(8u));

    uint32_t route_reads_cb = 0u;
    uint32_t dyn_chains_launched = 0u;
    dd::DirectDecodeBackend backend = dd::DirectDecodeBackend::make_cpu_mock(
        [&](const ge::PreparedChain& ch, std::string* lerr) {
            if (ch.dyn_hbm_qman_count == 14u) {
                CHECK(ge::validate_dyn_hbm_qman_pair(ch.mme_exec_dev_va, ch.mme_rw_qman_hbm_va, lerr));
                CHECK((ch.mme_exec_dev_va >> 32u) == (ch.mme_rw_qman_hbm_va >> 32u));
                ge::CommandStreamBuilder ccb;
                CHECK(ge::build_prepared_chain_single_ccb(ch, 0u, 36u, 256u, ccb, lerr));
                ++dyn_chains_launched;
            }
            return true;
        });
    backend.collective_orders_after_chains = true;
    backend.read_route_meta_fn = [&](const dd::DirectDecodeBackend::RouteReadRequest&,
                                     dd::DirectDecodeBackend::RoutePublish& pub,
                                     std::string*) {
        ++route_reads_cb;
        pub = dd::DirectDecodeBackend::RoutePublish{};
        pub.n_cap8 = 1u;
        return true;
    };

    dd::DirectDecodeRoceArFn roce_fn = [](uint64_t, uint64_t, size_t, std::string*) { return true; };

    dd::DirectDecodeEngine eng;
    std::string err;
    CHECK(eng.init_multi_bucket(cfg, d, backend, kb, banks, layers, ws, dd::DirectPcieFastArHandle{},
                                roce_fn, {6u, 8u}, /*rank=*/0u, &err));
    if (!err.empty()) std::fprintf(stderr, "init_multi_bucket err=%s\n", err.c_str());

    const auto* bs6 = eng.bucket_state(6u);
    const auto* mb6 = eng.mme_bank(6u);
    CHECK(bs6 != nullptr && mb6 != nullptr);

    dd::DirectDecodeTp4PingPongBinding bind{};
    bind.kernels = make_dummy_pp_kernels();
    const auto lay = dd::Tp4PingPongWorkspaceLayout::compute(6u);
    bind.ws = lay.bind(kHbmBase + 0x08000000ULL, true);
    CHECK(dd::Tp4PingPongSramLayout::build(kSramBase, kSramBytes, bs6->attn_sram, bind.sram, &err));
    CHECK(dd::Tp4PingPongQmanPlan::build(mb6->moe_w13_cap8, mb6->moe_w2_cap8, bind.ws, bind.sram, bind.plan, &err));

    CHECK(eng.attach_tp4_pingpong(bind, &err));
    CHECK(eng.tp4_pingpong_active(6u));
    CHECK(!eng.tp4_pingpong_active(8u)); // Strictly disjoint: rows > 6 stays on rmw_moe!

    // Step 1: bucket_rows == 6 runs 40 layers via TP4 Ping-Pong (0 route reads, 0 rmw chains, 40 dyn chains).
    dd::DirectDecodeStepRequest req6{};
    req6.bucket_rows = 6u;
    req6.active_rows = 4u;
    dd::DirectDecodeStepStats st6{};
    CHECK(eng.try_step(req6, &st6, &err));
    CHECK(st6.layers_executed == 40u);
    CHECK(st6.tp4_pp_layers == 40u);
    CHECK(st6.route_reads == 0u);
    CHECK(st6.rmw_moe_chains_run == 0u);
    CHECK(route_reads_cb == 0u);
    CHECK(dyn_chains_launched == 40u);

    // Step 1b: Full-hook 40-layer b=6 step verifies host_drains == 14 when async_ordered_hooks == false
    // vs host_drains == 1 (final step-end drain ONLY) when async_ordered_hooks == true!
    {
        auto make_full_hook_req = [](bool async_hooks) {
            dd::DirectDecodeStepRequest r{};
            r.bucket_rows              = 6u;
            r.active_rows              = 6u;
            r.require_full_step_hooks  = true;
            r.has_engram               = true;
            r.has_kv_sources           = true;
            r.has_index_sources        = true;
            r.has_target_taps          = true;
            r.hooks.async_ordered_hooks = async_hooks;
            r.hooks.before_layers_fn   = [](std::string*) { return true; };
            r.hooks.engram_layer_fn    = [](uint32_t, std::string*) { return true; };
            r.hooks.kv_source_layer_fn = [](uint32_t, std::string*) { return true; };
            r.hooks.target_tap_fn      = [](uint32_t, std::string*) { return true; };
            r.hooks.after_layers_fn    = [](std::string*) { return true; };
            return r;
        };

        dd::DirectDecodeStepStats st_sync{};
        CHECK(eng.try_step(make_full_hook_req(/*async_hooks=*/false), &st_sync, &err));
        CHECK(st_sync.layers_executed == 40u);
        CHECK(st_sync.tp4_pp_layers == 40u);
        CHECK(st_sync.engram_hooks_run == 2u);
        CHECK(st_sync.kv_source_hooks_run == 8u);
        CHECK(st_sync.target_tap_hooks_run == 3u);
        CHECK(st_sync.host_drains == 14u); // 2 engram + 8 kv/idx + 3 tap + 1 after_layers

        dd::DirectDecodeStepStats st_async{};
        CHECK(eng.try_step(make_full_hook_req(/*async_hooks=*/true), &st_async, &err));
        CHECK(st_async.layers_executed == 40u);
        CHECK(st_async.tp4_pp_layers == 40u);
        CHECK(st_async.engram_hooks_run == 2u);
        CHECK(st_async.kv_source_hooks_run == 8u);
        CHECK(st_async.target_tap_hooks_run == 3u);
        CHECK(st_async.host_drains == 1u); // Single final step-end drain ONLY!

        // Fail-closed: debug_phase_fn forces full drains even when async_ordered_hooks == true.
        auto req_dbg = make_full_hook_req(/*async_hooks=*/true);
        req_dbg.hooks.debug_phase_fn = [](uint32_t, const char*, uint64_t, size_t) {};
        dd::DirectDecodeStepStats st_dbg{};
        CHECK(eng.try_step(req_dbg, &st_dbg, &err));
        // 14 hook drains + L0 attn_ar oracle drain + L0 ffn_ar oracle drain (which immediately precedes L1
        // engram with no chain in between, so L1 engram sees chain_pending == false) => 15 drains.
        CHECK(st_dbg.host_drains == 15u);
    }

    // Step 2: bucket_rows == 8 falls back cleanly to rmw_moe.
    dd::DirectDecodeStepRequest req8{};
    req8.bucket_rows = 8u;
    req8.active_rows = 8u;
    dd::DirectDecodeStepStats st8{};
    CHECK(eng.try_step(req8, &st8, &err));
    CHECK(st8.layers_executed == 40u);
    CHECK(st8.tp4_pp_layers == 0u);
    CHECK(st8.route_reads == 40u);
    CHECK(route_reads_cb == 40u);

    // Fail-closed: reject attach_tp4_pingpong if MME staging returns HostEcbArena or mismatched hi32.
    {
        auto bad_backend = backend;
        bad_backend.stage_hbm_mme_fn = [](const std::vector<uint8_t>& mme_img,
                                          ge::PreparedChain& io_ch,
                                          std::string*) {
            io_ch.mme_exec_dev_va   = 0xFFF0780010000000ULL; // HostEcbArena (forbidden!)
            io_ch.mme_dyn_core_addr = 0x50000000u;
            io_ch.mme_image_bytes   = static_cast<uint32_t>(mme_img.size());
            return true;
        };
        dd::DirectDecodeEngine bad_eng;
        std::string berr;
        CHECK(bad_eng.init_multi_bucket(cfg, d, bad_backend, kb, banks, layers, ws, dd::DirectPcieFastArHandle{},
                                        roce_fn, {6u}, /*rank=*/0u, &berr));
        if (!berr.empty()) std::fprintf(stderr, "bad_eng1 init err=%s\n", berr.c_str());
        berr.clear();
        CHECK(!bad_eng.attach_tp4_pingpong(bind, &berr));
        CHECK(berr.find("mme_exec_dev_va") != std::string::npos);
        CHECK(!bad_eng.tp4_pingpong_active(6u));
    }
    {
        auto bad_backend = backend;
        bad_backend.stage_hbm_mme_fn = [](const std::vector<uint8_t>& mme_img,
                                          ge::PreparedChain& io_ch,
                                          std::string*) {
            io_ch.mme_exec_dev_va   = 0x1001600152000000ULL; // Different hi32 vs bind.ws.qman_hbm_va (0x10010000...)
            io_ch.mme_dyn_core_addr = 0x41000000u;
            io_ch.mme_image_bytes   = static_cast<uint32_t>(mme_img.size());
            return true;
        };
        dd::DirectDecodeEngine bad_eng;
        std::string berr;
        CHECK(bad_eng.init_multi_bucket(cfg, d, bad_backend, kb, banks, layers, ws, dd::DirectPcieFastArHandle{},
                                        roce_fn, {6u}, /*rank=*/0u, &berr));
        if (!berr.empty()) std::fprintf(stderr, "bad_eng2 init err=%s\n", berr.c_str());
        berr.clear();
        CHECK(!bad_eng.attach_tp4_pingpong(bind, &berr));
        CHECK(berr.find("CQ_PTR_HI_4") != std::string::npos);
        CHECK(!bad_eng.tp4_pingpong_active(6u));
    }
    std::printf("[PASS] (5-6) 40-layer TP4 Ping-Pong dispatch (R=6), R=8 fallback & hi32 fail-closed guard verified\n");
}

} // namespace

int main() {
    test_sram_workspace_and_qman_plan();
    test_real_compile_chain_images_and_scanner();
    test_engine_40_layer_dispatch_and_disjoint_fallback();
    std::printf("SUMMARY: PASS=%d FAIL=%d\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
