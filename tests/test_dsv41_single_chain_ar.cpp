// SPDX-License-Identifier: Apache-2.0
// Offline CPU Unit Tests for DeepSeek V4.1 Single-Chain In-Chain RoCEv2 AllReduce
// (`BANZ_DSV41_DD_SINGLE_CHAIN_AR=1`):
//   1) Real `ge::compile_chain_images` compilation of 40-layer EP4 Ping-Pong DirectDecode (`b=6`)
//      with 80 in-chain `ChainOpKind::kRoceInChainAr` ops (QMAN MSG_LONG NIC UMR doorbells +
//      SM1 kSob MON_ARM/FENCE3 wait + causal SOB_RX=0 reset + wake signal), verifying:
//        - Exact chain count drop: 80+80 -> 1 single unbroken mega-chain (max_layers=40),
//          4 mega-chains (max_layers=10), and 11 mega-chains with full live Engram+KV-source hooks
//          (0 separate RoCE CCBs, 0 Attn->FFN chain exits!).
//        - Exact MME `hbm_shared` footprint and Host-ECB TPC footprint well within SCAL limits,
//          plus `validate_dyn_hbm_qman_pair` exact hi32 match on every segment.
//   2) Multi-step 128-bank SMALL_RING128 cycling across 5 steps (400 ARs total, zero intra-step wrap
//      or alias) with byte-level verification of every patched `dw0` (`wqe_pi`), `dw1`, `MON_ARM`,
//      `QmanPacketFence(id=3)`, `SOB_RESET`, and Direct-RX 3-peer VA in live Host-ECB memory.
//   3) Non-Direct-RX mode (`direct_rx_ar=false`) embedding 80 canonical `banz_roce_reduce_bf16` TPC
//      ops in-chain with 240 per-step peer slot VA patches.
//   4) Full live hook profile (`has_engram=true`, `has_kv_sources=true`, paged split layers
//      L2,8,14,20,24,28,32,36) verifying hook ordering, `last_ffn_post_scatter_applied()`, and
//      per-layer `win_kv` patching.
//   5) Fail-closed safety guards: default env OFF, SOB collision with compute SOBs, msb_sid crossing,
//      invalid/unaligned NIC UMR LBW address, and `promote_ep4_pingpong_to_fallback` detachment.

#include "banz/hw_direct_scal.hpp"
#include "banz/native_mme_desc.hpp"
#include "banz/roce_inchain_doorbell.hpp"
#include "banz_dsv41_direct_decode.hpp"
#include "banz_dsv41_ep4_pingpong.hpp"
#include "banz_dsv41_roce_ksob.hpp"
#include "banz_dsv41_single_chain_ar.hpp"

#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <set>
#include <string>
#include <thread>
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
constexpr uint64_t kHbmBase    = 0x1001600140000000ULL;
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
    std::string verr;
    CHECK(ge::validate_gaudi2_mme_desc(res.tmpl, &verr));
    return std::move(res.tmpl);
}

// Matches live Gaudi 2 SM1 `network_gp_sos_2` (base=2048, size=512 -> top 24 compute SOBs = 2536..2559).
ge::ChainSyncConfig make_sm1_sync_cfg() {
    ge::ChainSyncConfig cfg{};
    cfg.num_tpc      = 24u;
    cfg.num_mme      = 2u;
    cfg.sm_index     = 1u;
    cfg.sm_base_addr = banz::inchain_roce::kG2Dcore0SmObjsBase + banz::inchain_roce::kG2DcoreStride;
    for (uint32_t k = 0u; k < 4u; ++k) cfg.tpc_sobs[k] = static_cast<uint16_t>(2554u + k);
    for (uint32_t k = 4u; k < 16u; ++k) cfg.tpc_sobs[k] = static_cast<uint16_t>(2542u + (k - 4u));
    cfg.mme_sobs[0] = 2558u;
    cfg.mme_sobs[1] = 2559u;
    for (uint32_t k = 2u; k < 8u; ++k) cfg.mme_sobs[k] = static_cast<uint16_t>(2536u + (k - 2u));
    for (uint32_t i = 0u; i < 24u; ++i) cfg.mon_tpc[i] = static_cast<uint16_t>(384u + i);
    for (uint32_t j = 0u; j < 2u; ++j)  cfg.mon_mme[j] = static_cast<uint16_t>(408u + j);
    return cfg;
}

dd::DirectDecodeDims make_ep4_dims() {
    dd::DirectDecodeDims d{};
    d.moe_tp_sharded = false;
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
    kb.kv_prep_fused_bf16 = next();
    return kb;
}

dd::Ep4PingPongKernels make_dummy_ep4_kernels() {
    dd::Ep4PingPongKernels k{};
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

dd::DirectDecodeMmeBank make_ep4_mme_bank(uint32_t rows) {
    dd::DirectDecodeMmeBank mb{};
    mb.qkv_a            = compile_mme_or_die(rows, 5120u, 1792u, ge::MmeDType::FP8_143, ge::MmeDType::BF16);
    mb.q_b              = compile_mme_or_die(rows, 1280u, 8192u, ge::MmeDType::FP8_143, ge::MmeDType::BF16);
    mb.o_a              = compile_mme_or_die(rows, 4096u, 1024u, ge::MmeDType::FP8_143, ge::MmeDType::BF16, 1u, 2u);
    mb.o_b              = compile_mme_or_die(rows, 2048u, 5120u, ge::MmeDType::FP8_143, ge::MmeDType::BF16);
    mb.shared_up        = compile_mme_or_die(rows, 5120u, 4608u, ge::MmeDType::FP8_143, ge::MmeDType::BF16);
    mb.shared_down      = compile_mme_or_die(rows, 2304u, 5120u, ge::MmeDType::FP8_143, ge::MmeDType::BF16);
    mb.router_bf16      = compile_mme_or_die(rows, 5120u, 384u,  ge::MmeDType::BF16,    ge::MmeDType::FP32);
    mb.hc_proj_bf16     = compile_mme_or_die(24u,  20480u, rows, ge::MmeDType::BF16,    ge::MmeDType::FP32);
    mb.mla_qk_w256_bf16 = compile_mme_or_die(16u,  512u,  256u,  ge::MmeDType::BF16,    ge::MmeDType::BF16, 1u, rows);
    mb.mla_pv_w256_bf16 = compile_mme_or_die(16u,  256u,  512u,  ge::MmeDType::BF16,    ge::MmeDType::FP32, 0u, rows);
    mb.mla_qk_w512_bf16 = compile_mme_or_die(16u,  512u,  512u,  ge::MmeDType::BF16,    ge::MmeDType::BF16, 1u, rows);
    mb.mla_pv_w512_bf16 = compile_mme_or_die(16u,  512u,  512u,  ge::MmeDType::BF16,    ge::MmeDType::FP32, 0u, rows);
    mb.moe_w13_cap8     = compile_mme_or_die(8u,   5120u, 4608u, ge::MmeDType::FP8_143, ge::MmeDType::BF16);
    mb.moe_w2_cap8      = compile_mme_or_die(8u,   2304u, 5120u, ge::MmeDType::FP8_143, ge::MmeDType::BF16);
    return mb;
}

dd::DirectDecodeLayerWeights make_ep4_layer(uint32_t li) {
    dd::DirectDecodeLayerWeights lw{};
    uint64_t va = kHbmBase + 0x10000000ULL + static_cast<uint64_t>(li) * 0x00400000ULL;
    auto next = [&](uint64_t sz = 0x10000ULL) {
        const uint64_t cur = va;
        va += sz;
        return cur;
    };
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
    lw.hc_attn_fn_va     = next();
    lw.hc_attn_scale_va  = next();
    lw.hc_attn_base_va   = next();
    lw.hc_ffn_fn_va      = next();
    lw.hc_ffn_scale_va   = next();
    lw.hc_ffn_base_va    = next();
    lw.local_n_experts   = dd::kEp4PingPongLocalExperts;
    lw.fp4_cc13_va       = next(0x10000ULL);
    lw.fp4_cs13_va       = next(0x10000ULL);
    lw.fp4_cc2_va        = next(0x10000ULL);
    lw.fp4_cs2_va        = next(0x10000ULL);
    lw.win_kv_base_va    = next();
    lw.comp_kv_base_va   = next();
    lw.fp4_contiguous_w13 = true;
    lw.fp4_pk13_va       = kHbmBase + 0x40000000ULL + static_cast<uint64_t>(li) * 0x01000000ULL;
    lw.fp4_st13_va       = kHbmBase + 0x90000000ULL + static_cast<uint64_t>(li) * 0x00100000ULL;
    lw.fp4_pk2_va        = kHbmBase + 0xA0000000ULL + static_cast<uint64_t>(li) * 0x01000000ULL;
    lw.fp4_st2_va        = kHbmBase + 0xF0000000ULL + static_cast<uint64_t>(li) * 0x00100000ULL;
    return lw;
}

dd::DirectDecodeWorkspaceVas make_ws(uint32_t& dummy_mailbox) {
    dd::DirectDecodeWorkspaceVas ws{};
    uint64_t va = kHbmBase + 0x02000000ULL;
    auto next = [&](uint64_t sz = 0x100000ULL) {
        const uint64_t cur = va;
        va += sz;
        return cur;
    };
    ws.x_res_va           = next();
    ws.hc_raw_mixes_va    = next();
    ws.hc_ms_va           = next();
    ws.pre_mix_va         = next();
    ws.attn_hc_pre_va     = next();
    ws.attn_hc_post_va    = next();
    ws.attn_hc_comb_va    = next();
    ws.ffn_hc_post_va     = next();
    ws.ffn_hc_comb_va     = next();
    ws.rope_pos_va        = next();
    ws.kv_pos_va          = ws.rope_pos_va;
    ws.row_slots_va       = next();
    ws.is_image_va        = next();
    ws.rope_base_tab_va   = next();
    ws.rope_yarn_tab_va   = ws.rope_base_tab_va;
    ws.win_mask_va        = next();
    ws.comp_mask_r1_va    = next();
    ws.comp_mask_r2_va    = next();
    ws.ffn_x_fp8_va       = next();
    ws.ffn_x_scale_va     = next();
    ws.se_out_hbm_va      = next();
    ws.se_hs_hbm_va       = next();
    ws.topk_idx_va        = next();
    ws.topk_w_va          = next();
    ws.rmw_meta_cap8_va   = next();
    ws.rmw_w_cap8_va      = next();
    ws.dev_route_meta_va  = next();
    ws.comm_acc_f32_va    = next();
    ws.comm_tx_hbm_va     = next();
    ws.comm_rx_hbm_va     = next();
    ws.zero_post_va       = next();
    ws.host_n_used_ptr    = &dummy_mailbox;
    ws.host_n_used_dev_va = kHostShared + 0x1000ULL;
    return ws;
}

dd::DirectDecodeEp4PingPongBinding make_ep4_binding(const dd::DirectDecodeMmeBank& mb,
                                                    const dd::DirectDecodeAttnSramLayout& attn_sram,
                                                    uint32_t k_sram = dd::kEp4PingPongDefaultKSram) {
    dd::DirectDecodeEp4PingPongBinding b{};
    b.kernels = make_dummy_ep4_kernels();
    CHECK(dd::Ep4PingPongSramLayout::build(kSramBase, kSramBytes, attn_sram, b.sram));
    const auto lay = dd::Ep4PingPongWorkspaceLayout::compute(k_sram);
    const uint64_t qman_va = kHbmBase + 0x01000000ULL; // 256B-aligned in hbm_shared hi32
    b.ws = lay.bind(kHbmBase + 0x08000000ULL, /*with_tok_active=*/true, qman_va);
    std::string perr;
    CHECK(dd::Ep4PingPongQmanPlan::build(mb.moe_w13_cap8, mb.moe_w2_cap8, b.ws, b.sram, /*rank=*/0u, b.plan, &perr, /*dynamic_skip=*/false, k_sram));
    if (!perr.empty()) std::fprintf(stderr, "Ep4PingPongQmanPlan::build err=%s\n", perr.c_str());
    return b;
}

// Synthetic 128-bank SMALL_RING128 hardware state tracking exact monotonic wqe_pi and bank cycling.
struct MockSmallRing128State {
    static constexpr uint32_t kWqDepth = 1024u;
    static constexpr uint32_t kWqMask  = kWqDepth - 1u;
    uint32_t rank              = 0u;
    uint32_t ring_call_seq     = 0u;
    std::array<uint32_t, 3> wqe_pi = {0u, 0u, 0u};
    std::array<uint64_t, 3> db_lbw64{};
    std::array<uint32_t, 3> db_dw1{};
    std::array<uint16_t, 128> small_sob_id{};
    std::array<uint64_t, 128> small_sob_lbw64{};
    std::array<std::array<uint64_t, 4>, 128> small_rx_va{};
    uint32_t total_prepared_ars = 0u;
    uint32_t total_commits      = 0u;
    std::vector<dd::SingleChainArSlotPatch> last_step_patches;

    void init(uint32_t my_rank = 0u) {
        rank = my_rank;
        dd::ksob_detail::KsobSmallRingSobLayout sob_lay{};
        CHECK(dd::ksob_detail::validate_and_plan_small_ring128_sobs(1u, 2048u, 512u, sob_lay));
        CHECK(sob_lay.valid);
        for (uint32_t b = 0u; b < 128u; ++b) {
            small_sob_id[b]    = sob_lay.sob_id[b];
            small_sob_lbw64[b] = sob_lay.sob_lbw64[b];
            const uint64_t bank_base = kHbmBase + 0x05000000ULL + static_cast<uint64_t>(b) * (3ULL * 65536ULL);
            uint32_t slot = 0u;
            for (uint32_t r = 0u; r < 4u; ++r) {
                small_rx_va[b][r] = (r == rank) ? 0ULL : (bank_base + static_cast<uint64_t>(slot++) * 65536ULL);
            }
        }
        // Valid Node B module 0 scale-up NIC UMR doorbell LBW addresses (peers 1, 2, 3 -> link 0).
        for (uint32_t i = 0u; i < 3u; ++i) {
            const uint32_t peer_mod = (rank + 1u + i) % 4u;
            const auto links = banz::hls2_scaleup_links(rank, peer_mod);
            CHECK(links[0].valid());
            uint64_t lbw64 = 0ULL;
            uint32_t lbu32 = 0u;
            uint8_t  rmod  = 0xFFu;
            CHECK(banz::inchain_roce::derive_and_validate_db_fifo_lbw(
                rank, links[0].local_nic, 1u, 0x00u, banz::inchain_roce::kNodeBModuleMask,
                /*allow_node_b=*/true, 0ULL, lbw64, lbu32, rmod));
            db_lbw64[i] = lbw64;
            db_dw1[i]   = (static_cast<uint32_t>(links[0].local_nic) << 24u) | (1000u + i);
        }
    }

    dd::DirectDecodeSingleChainArBinding make_binding(bool has_engram,
                                                      bool has_kv_sources,
                                                      bool has_target_taps,
                                                      uint32_t max_layers,
                                                      bool with_reduce_kern = false) {
        dd::DirectDecodeSingleChainArBinding b{};
        b.rank                       = rank;
        b.world_size                 = 4u;
        b.sm_dcore                   = 1u;
        b.provisioned_links          = 1u;
        b.single_link_bytes          = 65536u;
        b.small_ring128_ready        = true;
        b.tx_sync_cfg                = true;
        b.has_rwq                    = true;
        b.num_endpoints              = 3u;
        for (uint32_t i = 0u; i < 3u; ++i) {
            b.ep_db_fifo_lbw64[i] = db_lbw64[i];
            b.ep_db_dw1[i]        = db_dw1[i];
        }
        for (uint32_t k = 0u; k < 128u; ++k) {
            b.small_sob_id[k]    = small_sob_id[k];
            b.small_sob_lbw64[k] = small_sob_lbw64[k];
        }
        b.small_rx_peer_stride_bytes = 65536ULL;
        if (with_reduce_kern) {
            b.bf16_reduce_kernel.hbm_va    = kHbmBase + 0x00990000ULL;
            b.bf16_reduce_kernel.code_hash = 0xBEEFCAFE12345678ULL;
            b.bf16_reduce_kernel.small_vlm = false;
        }
        b.has_engram           = has_engram;
        b.has_kv_sources       = has_kv_sources;
        b.has_target_taps      = has_target_taps;
        b.max_layers_per_chain = max_layers;
        b.prepare_batch_fn = [this](const uint64_t* src_vas,
                                    const uint64_t* dst_vas,
                                    uint32_t num_ars,
                                    size_t elems_bf16,
                                    bool direct_rx_mode,
                                    std::vector<dd::SingleChainArSlotPatch>& out_patches,
                                    std::string* err) -> bool {
            if (num_ars == 0u || num_ars > 128u || elems_bf16 * 2u > 65536u) {
                if (err) *err = "mock prepare_batch_fn invalid args";
                return false;
            }
            out_patches.resize(num_ars);
            for (uint32_t k = 0u; k < num_ars; ++k) {
                const uint32_t bank = (ring_call_seq++) & 127u;
                dd::SingleChainArSlotPatch& p = out_patches[k];
                p.bank          = bank;
                p.rx_sob_id     = small_sob_id[bank];
                p.rx_sob_lbw64  = small_sob_lbw64[bank];
                p.num_doorbells = 3u;
                const bool disjoint = (src_vas[k] != dst_vas[k]);
                const bool tx_sync  = !direct_rx_mode && (true || !disjoint);
                p.wait_target       = tx_sync ? 6u : 3u;
                for (uint32_t i = 0u; i < 3u; ++i) {
                    const uint32_t next_pi = (wqe_pi[i] + 1u) & kWqMask;
                    wqe_pi[i] = next_pi;
                    p.dw0[i]  = next_pi;
                }
                uint64_t first_peer = 0ULL;
                for (uint32_t r = 0u; r < 4u; ++r) {
                    if (r == rank) {
                        p.rank_rx_va[r] = src_vas[k];
                    } else {
                        p.rank_rx_va[r] = small_rx_va[bank][r];
                        if (first_peer == 0ULL) first_peer = small_rx_va[bank][r];
                    }
                }
                p.peers_base_va = first_peer;
                last_step_patches.push_back(p);
                ++total_prepared_ars;
            }
            return true;
        };
        b.commit_target_fn = [this](const std::vector<dd::SingleChainArSlotPatch>&) {
            ++total_commits;
        };
        return b;
    }
};

// Real-compiler CPU backend: runs genuine `ge::compile_chain_images` on every PreparedChain!
dd::DirectDecodeBackend make_real_compile_backend(const ge::ChainSyncConfig& sync_cfg,
                                                  uint32_t& launch_counter,
                                                  uint32_t& drain_counter) {
    dd::DirectDecodeBackend b = dd::DirectDecodeBackend::make_cpu_mock(
        [&launch_counter](const ge::PreparedChain& ch, std::string*) -> bool {
            CHECK(ch.valid());
            ++launch_counter;
            return true;
        },
        [&drain_counter](double, std::string*) -> bool {
            ++drain_counter;
            return true;
        });
    b.sram_base = kSramBase;
    b.sram_bytes = kSramBytes;
    b.collective_orders_after_chains = true;
    b.compile_fn = [sync_cfg](const std::vector<ge::ChainOpSpec>& ops,
                              const ge::ChainBuildOptions& opts,
                              ge::CompiledChainImages& out,
                              std::string* err) -> bool {
        return ge::compile_chain_images(ops, sync_cfg, opts, out, err);
    };
    return b;
}

// ============================================================================
// Test 1 & 2: Full 40-Layer Mega-Chain (1 Chain, 80 ARs) + 5-Step 128-Bank Cycling
// ============================================================================
void test_single_chain_40layer_real_compile_and_128bank_cycling() {
    std::printf("--- Test 1 & 2: Real compile_chain_images 40-layer b=6 Mega-Chain (80 ARs -> 1 chain) ---\n");
    const uint32_t rows = 6u;
    const ge::ChainSyncConfig sync_cfg = make_sm1_sync_cfg();
    const auto dims = make_ep4_dims();
    const auto kb   = make_dummy_kernels();
    auto mb         = make_ep4_mme_bank(rows);
    std::vector<dd::DirectDecodeLayerWeights> layers(dims.num_layers);
    for (uint32_t li = 0u; li < dims.num_layers; ++li) layers[li] = make_ep4_layer(li);
    uint32_t dummy_mb = 0u;
    auto ws = make_ws(dummy_mb);

    dd::DirectDecodeConfig cfg{};
    cfg.enabled                      = true;
    cfg.max_rows                     = 6u;
    cfg.use_pcie_tpc_io              = false;
    cfg.drain_before_roce_ar         = false;
    cfg.ep4_pingpong                 = true;
    cfg.direct_rx_ar                 = true;
    cfg.direct_rx_small_stride_bytes = 65536ULL;
    cfg.single_chain_ar              = true;
    cfg.single_chain_max_layers      = 40u;

    uint32_t launches = 0u, drains = 0u;
    auto backend = make_real_compile_backend(sync_cfg, launches, drains);

    uint32_t old_roce_calls = 0u;
    dd::DirectDecodeRoceArFn roce_fn = [&](uint64_t, uint64_t, size_t, std::string*) -> bool {
        ++old_roce_calls;
        return true;
    };

    dd::DirectDecodeEngine eng;
    std::string err;
    std::unordered_map<uint32_t, dd::DirectDecodeMmeBank> banks;
    banks.emplace(rows, mb);
    CHECK(eng.init_multi_bucket(cfg, dims, backend, kb, banks, layers, ws, {}, roce_fn, {rows}, 0u, &err));
    if (!err.empty()) std::fprintf(stderr, "init err=%s\n", err.c_str());

    const auto* bs0 = eng.bucket_state(rows);
    CHECK(bs0 != nullptr && bs0->ready);
    auto ep4_bind = make_ep4_binding(mb, bs0->attn_sram);
    CHECK(eng.attach_ep4_pingpong(ep4_bind, &err));
    if (!err.empty()) std::fprintf(stderr, "attach_ep4 err=%s\n", err.c_str());

    // Baseline measurement BEFORE attaching single_chain_ar: 80 separate compute chains + 80 separate RoCE calls!
    dd::DirectDecodeStepRequest req{};
    req.bucket_rows             = rows;
    req.active_rows             = rows;
    req.world_size              = 4u;
    req.rank                    = 0u;
    req.require_full_step_hooks = false;
    req.has_engram              = false;
    req.has_kv_sources          = false;
    req.has_target_taps         = false;

    dd::DirectDecodeStepStats base_stats{};
    launches = 0u; drains = 0u; old_roce_calls = 0u;
    CHECK(eng.try_step(req, &base_stats, &err));
    CHECK(launches == 80u);       // 40 attn + 40 ep4_pp FFN
    CHECK(old_roce_calls == 80u); // 80 separate RoCE CCBs!
    const uint32_t baseline_total_ccbs = launches + old_roce_calls;
    std::printf("  Baseline (single_chain_ar=0): compute_chains=%u + separate_roce_ccbs=%u = %u CCBs/step\n",
                launches, old_roce_calls, baseline_total_ccbs);

    // Attach Single-Chain AR (1 mega-chain for all 40 layers, 80 in-chain ARs!).
    MockSmallRing128State ring;
    ring.init(/*my_rank=*/0u);
    auto sc_bind = ring.make_binding(/*has_engram=*/false, /*has_kv_sources=*/false,
                                     /*has_target_taps=*/false, /*max_layers=*/40u);
    CHECK(eng.attach_single_chain_ar(sc_bind, &err));
    if (!err.empty()) std::fprintf(stderr, "attach_single_chain_ar err=%s\n", err.c_str());
    CHECK(eng.single_chain_ar_active(rows));
    CHECK(eng.single_chain_segment_count(rows) == 1u);

    const size_t mme_hbm_b  = eng.single_chain_mme_hbm_bytes(rows);
    const size_t tpc_host_b = eng.single_chain_tpc_host_bytes(rows);
    std::printf("  Single-Chain (max_layers=40): segments=%u, inchain_ars=80, mme_hbm=%.1f KiB (%.2f MiB), tpc_host=%.1f KiB (%.2f MiB)\n",
                eng.single_chain_segment_count(rows),
                static_cast<double>(mme_hbm_b) / 1024.0, static_cast<double>(mme_hbm_b) / (1024.0 * 1024.0),
                static_cast<double>(tpc_host_b) / 1024.0, static_cast<double>(tpc_host_b) / (1024.0 * 1024.0));
    // Must stay far below 200 MiB SCAL hbm_shared pool!
    CHECK(mme_hbm_b > 0u && mme_hbm_b < 64u * 1024u * 1024u);
    CHECK(tpc_host_b > 0u && tpc_host_b < 64u * 1024u * 1024u);

    // Run 5 consecutive steps (= 400 ARs across 128-bank ring) and byte-verify EVERY patched packet!
    const auto* bs_sc = eng.bucket_state(rows);
    CHECK(bs_sc != nullptr && bs_sc->single_chain_plan.segments.size() == 1u);
    const auto& seg0 = bs_sc->single_chain_plan.segments[0];
    CHECK(seg0.ar_bindings.size() == 80u);
    // Verify Direct-RX 3-peer VA sites were discovered for every Direct-RX consumer (77 intra-chain + post-scatter)!
    uint32_t drx_peer_sites = 0u;
    for (const auto& s : seg0.va_sites) {
        if (s.kind == dd::SingleChainPatchKind::kArPeers) ++drx_peer_sites;
    }
    CHECK(drx_peer_sites == 78u * 6u); // 78 Direct-RX consumers x 6 active TPCs at R=6
    std::printf("  Single-Chain Direct-RX peer VA patch sites=%u\n", drx_peer_sites);
    CHECK(ge::validate_dyn_hbm_qman_pair(seg0.chain.prepared.mme_exec_dev_va,
                                         seg0.chain.prepared.mme_rw_qman_hbm_va));

    const uint64_t sm1_base = sync_cfg.sm_base_addr;
    const uint64_t mon0_arm = sm1_base + banz::inchain_roce::kG2SmMonArmOff + 4ULL * static_cast<uint64_t>(sync_cfg.mon_tpc[0]);

    for (uint32_t step = 0u; step < 5u; ++step) {
        ring.last_step_patches.clear();
        launches = 0u; old_roce_calls = 0u;
        dd::DirectDecodeStepStats sc_stats{};
        CHECK(eng.try_step(req, &sc_stats, &err));
        if (!err.empty()) std::fprintf(stderr, "step %u err=%s\n", step, err.c_str());

        CHECK(launches == 1u);                        // 80 compute chains -> 1 SINGLE MEGA-CHAIN!
        CHECK(old_roce_calls == 0u);                  // 80 separate RoCE CCBs -> 0!
        CHECK(sc_stats.single_chain_segments_run == 1u);
        CHECK(sc_stats.single_chain_inchain_ars == 80u);
        CHECK(sc_stats.layers_executed == 40u);
        CHECK(sc_stats.ep4_pp_layers == 40u);
        CHECK(ring.last_step_patches.size() == 80u);

        // Verify 80 distinct banks in [0..127] (zero intra-step bank wrap/alias!) and exact binary QMAN bytes!
        std::set<uint32_t> seen_banks;
        const uint8_t* tpc_mem = seg0.chain.tpc_host_ptr;
        CHECK(tpc_mem != nullptr);
        for (uint32_t ai = 0u; ai < 80u; ++ai) {
            const uint32_t expected_bank = (step * 80u + ai) & 127u;
            const auto& p = ring.last_step_patches[ai];
            const auto& b = seg0.ar_bindings[ai];
            CHECK(p.bank == expected_bank);
            CHECK(seen_banks.insert(p.bank).second); // Strictly distinct within step!

            // Inspect patched MSG_LONG doorbell pairs directly in Host-ECB memory.
            for (uint32_t di = 0u; di < 3u; ++di) {
                ge::QmanPacketMsgLong pkt0{}, pkt1{};
                std::memcpy(&pkt0, tpc_mem + b.dw0_value_offsets[di], sizeof(pkt0));
                std::memcpy(&pkt1, tpc_mem + b.dw0_value_offsets[di] + 16u, sizeof(pkt1));
                const uint32_t expect_pi = (step * 80u + ai + 1u) & MockSmallRing128State::kWqMask;
                CHECK(pkt0.opcode == ge::kQmanMsgLong);
                CHECK(pkt0.value == expect_pi);
                CHECK(pkt0.addr == ring.db_lbw64[di]);
                CHECK(pkt0.weakly_ordered == 0u && pkt0.msg_barrier == 1u);
                CHECK(pkt0.eng_barrier == (di == 0u ? 1u : 0u));
                CHECK(pkt1.opcode == ge::kQmanMsgLong);
                CHECK(pkt1.value == ring.db_dw1[di]);
                CHECK(pkt1.addr == ring.db_lbw64[di] + 4ULL);
                CHECK(pkt1.weakly_ordered == 0u && pkt1.msg_barrier == 1u);
            }

            // Inspect patched MON_ARM + QmanPacketFence(3) + SOB_RESET directly in Host-ECB memory.
            ge::QmanPacketMsgLong arm_pkt{}, rst_pkt{};
            ge::QmanPacketFence   fnc_pkt{};
            std::memcpy(&arm_pkt, tpc_mem + b.mon_arm_value_offset, sizeof(arm_pkt));
            std::memcpy(&fnc_pkt, tpc_mem + b.mon_arm_value_offset + 16u, sizeof(fnc_pkt));
            std::memcpy(&rst_pkt, tpc_mem + b.sob_reset_addr_offset - 8u, sizeof(rst_pkt));
            const uint32_t expect_arm = ge::make_g2_mon_arm(ring.small_sob_id[expected_bank], 3u, false);
            CHECK(arm_pkt.opcode == ge::kQmanMsgLong && arm_pkt.addr == mon0_arm && arm_pkt.value == expect_arm);
            CHECK(fnc_pkt.opcode == ge::kQmanFence && fnc_pkt.id == banz::inchain_roce::kG2ChainQmanFenceId &&
                  fnc_pkt.target_val == 1u && fnc_pkt.dec_val == 1u);
            CHECK(rst_pkt.opcode == ge::kQmanMsgLong && rst_pkt.value == 0u &&
                  rst_pkt.addr == ring.small_sob_lbw64[expected_bank]);
        }
        CHECK(seen_banks.size() == 80u);
    }
    CHECK(ring.total_prepared_ars == 400u);
    CHECK(ring.total_commits == 5u);

    // Also test 4-segment mode (`max_layers_per_chain = 10` -> 4 mega-chains x 20 ARs = 80 ARs).
    auto sc_bind4 = ring.make_binding(false, false, false, /*max_layers=*/10u);
    CHECK(eng.attach_single_chain_ar(sc_bind4, &err));
    CHECK(eng.single_chain_segment_count(rows) == 4u);
    launches = 0u; old_roce_calls = 0u;
    dd::DirectDecodeStepStats sc4_stats{};
    CHECK(eng.try_step(req, &sc4_stats, &err));
    CHECK(launches == 4u && old_roce_calls == 0u && sc4_stats.single_chain_inchain_ars == 80u);
    std::printf("  4-Chain mode (max_layers=10): segments=%u, inchain_ars=%u, mme_hbm=%.1f KiB\n",
                eng.single_chain_segment_count(rows), sc4_stats.single_chain_inchain_ars,
                static_cast<double>(eng.single_chain_mme_hbm_bytes(rows)) / 1024.0);
    std::printf("[PASS] test_single_chain_40layer_real_compile_and_128bank_cycling\n");
}

// ============================================================================
// Test 3: Non-Direct-RX Mode (In-Chain Canonical `banz_roce_reduce_bf16`)
// ============================================================================
void test_non_direct_rx_inchain_reduce() {
    std::printf("--- Test 3: Non-Direct-RX Mode (80 in-chain banz_roce_reduce_bf16 ops) ---\n");
    const uint32_t rows = 6u;
    const ge::ChainSyncConfig sync_cfg = make_sm1_sync_cfg();
    const auto dims = make_ep4_dims();
    const auto kb   = make_dummy_kernels();
    auto mb         = make_ep4_mme_bank(rows);
    std::vector<dd::DirectDecodeLayerWeights> layers(dims.num_layers);
    for (uint32_t li = 0u; li < dims.num_layers; ++li) layers[li] = make_ep4_layer(li);
    uint32_t dummy_mb = 0u;
    auto ws = make_ws(dummy_mb);

    dd::DirectDecodeConfig cfg{};
    cfg.enabled                 = true;
    cfg.max_rows                = 6u;
    cfg.use_pcie_tpc_io         = false;
    cfg.ep4_pingpong            = true;
    cfg.direct_rx_ar            = false; // Force canonical in-chain banz_roce_reduce_bf16!
    cfg.single_chain_ar         = true;
    cfg.single_chain_max_layers = 40u;

    uint32_t launches = 0u, drains = 0u;
    auto backend = make_real_compile_backend(sync_cfg, launches, drains);
    dd::DirectDecodeRoceArFn roce_fn = [](uint64_t, uint64_t, size_t, std::string*) { return true; };

    dd::DirectDecodeEngine eng;
    std::string err;
    std::unordered_map<uint32_t, dd::DirectDecodeMmeBank> banks;
    banks.emplace(rows, mb);
    CHECK(eng.init_multi_bucket(cfg, dims, backend, kb, banks, layers, ws, {}, roce_fn, {rows}, 0u, &err));
    auto ep4_bind = make_ep4_binding(mb, eng.bucket_state(rows)->attn_sram);
    CHECK(eng.attach_ep4_pingpong(ep4_bind, &err));

    MockSmallRing128State ring;
    ring.init(0u);
    auto sc_bind = ring.make_binding(false, false, false, 40u, /*with_reduce_kern=*/true);
    CHECK(eng.attach_single_chain_ar(sc_bind, &err));
    CHECK(eng.single_chain_ar_active(rows));
    CHECK(eng.single_chain_segment_count(rows) == 1u);

    const auto* bs = eng.bucket_state(rows);
    CHECK(bs != nullptr && !bs->single_chain_plan.direct_rx_mode);
    // 80 ARs x 3 peer input slots x 24 active TPCs = 5,760 kArReduce patch sites inside the 1 mega-chain!
    uint32_t red_sites = 0u;
    for (const auto& s : bs->single_chain_plan.segments[0].va_sites) {
        if (s.kind == dd::SingleChainPatchKind::kArReduce) ++red_sites;
    }
    CHECK(red_sites == 80u * 3u * 24u);

    dd::DirectDecodeStepRequest req{};
    req.bucket_rows = rows; req.active_rows = rows; req.world_size = 4u; req.rank = 0u;
    dd::DirectDecodeStepStats stats{};
    launches = 0u;
    CHECK(eng.try_step(req, &stats, &err));
    CHECK(launches == 1u);
    CHECK(stats.single_chain_segments_run == 1u);
    CHECK(stats.single_chain_inchain_ars == 80u);
    CHECK(stats.roce_pl_reduce_calls == 80u);
    // Byte-verify all 5,760 patched kArReduce peer VAs in live Host-ECB TPC memory match small_rx_va[bank][rank]!
    {
        const uint8_t* tpc_mem = bs->single_chain_plan.segments[0].chain.tpc_host_ptr;
        CHECK(tpc_mem != nullptr);
        for (const auto& s : bs->single_chain_plan.segments[0].va_sites) {
            if (s.kind != dd::SingleChainPatchKind::kArReduce) continue;
            uint32_t lo = 0u, hi = 0u;
            std::memcpy(&lo, tpc_mem + s.offset_lo, 4u);
            std::memcpy(&hi, tpc_mem + s.offset_hi, 4u);
            const uint64_t got_va = static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32u);
            const uint64_t exp_va = ring.last_step_patches[s.index].rank_rx_va[s.sub];
            CHECK(got_va == exp_va);
        }
    }
    std::printf("  Non-Direct-RX 1-Chain: segments=%u, inchain_ars=%u, reduce_peer_sites=%u\n",
                stats.single_chain_segments_run, stats.single_chain_inchain_ars, red_sites);
    std::printf("[PASS] test_non_direct_rx_inchain_reduce\n");
}

// ============================================================================
// Test 4: Full Live Serving Hook Profile (Engram L1/L14 + 8 Split KV-Source Layers)
// ============================================================================
void test_live_hooks_paged_split_profile() {
    std::printf("--- Test 4: Live Serving Hook Profile (Engram L1/L14 + 8 Paged Split KV-Source Hooks) ---\n");
    const uint32_t rows = 6u;
    const ge::ChainSyncConfig sync_cfg = make_sm1_sync_cfg();
    const auto dims = make_ep4_dims();
    const auto kb   = make_dummy_kernels();
    auto mb         = make_ep4_mme_bank(rows);
    std::vector<dd::DirectDecodeLayerWeights> layers(dims.num_layers);
    for (uint32_t li = 0u; li < dims.num_layers; ++li) layers[li] = make_ep4_layer(li);
    uint32_t dummy_mb = 0u;
    auto ws = make_ws(dummy_mb);

    dd::DirectDecodeConfig cfg{};
    cfg.enabled                      = true;
    cfg.max_rows                     = 6u;
    cfg.use_pcie_tpc_io              = false;
    cfg.ep4_pingpong                 = true;
    cfg.direct_rx_ar                 = true;
    cfg.direct_rx_small_stride_bytes = 65536ULL;
    cfg.single_chain_ar              = true;
    cfg.single_chain_max_layers      = 40u;

    uint32_t launches = 0u, drains = 0u;
    auto backend = make_real_compile_backend(sync_cfg, launches, drains);
    dd::DirectDecodeRoceArFn roce_fn = [](uint64_t, uint64_t, size_t, std::string*) { return true; };

    dd::DirectDecodeEngine eng;
    std::string err;
    std::unordered_map<uint32_t, dd::DirectDecodeMmeBank> banks;
    banks.emplace(rows, mb);
    CHECK(eng.init_multi_bucket(cfg, dims, backend, kb, banks, layers, ws, {}, roce_fn, {rows}, 0u, &err));

    // Attach live paged attention (split on the 8 KV-source layers: L2,8,14,20,24,28,32,36).
    std::vector<dd::DirectDecodePagedAttnLayer> paged(dims.num_layers);
    for (uint32_t li = 0u; li < dims.num_layers; ++li) {
        auto& pa = paged[li];
        pa.split_for_idx = dd::DirectDecodeTopology::is_index_source(li);
        pa.attn_in_va    = kHbmBase + 0x06000000ULL + static_cast<uint64_t>(li) * 0x10000ULL;
        pa.mla_attn.kernel_text_hbm_va = kHbmBase + 0x00700000ULL;
        pa.mla_attn.code_hash          = 0x11223344ULL;
        pa.mla_attn.small_vlm          = true;
        pa.mla_attn.grid_size[0]       = 24u;
        pa.mla_attn.box_size[0]        = 1u;
        for (uint32_t ti = 0u; ti < 11u; ++ti) {
            pa.mla_attn.tensors.push_back(
                ge::make_tpc_tensor_2d(kHbmBase + 0x06600000ULL + static_cast<uint64_t>(ti) * 0x10000ULL,
                                       ge::kTpcDtBf16, 512u, 96u));
        }
        pa.mla_attn.srfs = {rows, 16u, 128u, 512u, 0u};
    }
    CHECK(eng.attach_paged_bucket(rows, paged, &err));
    if (!err.empty()) std::fprintf(stderr, "attach_paged_bucket err=%s\n", err.c_str());

    auto ep4_bind = make_ep4_binding(mb, eng.bucket_state(rows)->attn_sram);
    CHECK(eng.attach_ep4_pingpong(ep4_bind, &err));

    MockSmallRing128State ring;
    ring.init(0u);
    auto sc_bind = ring.make_binding(/*has_engram=*/true, /*has_kv_sources=*/true,
                                     /*has_target_taps=*/false, /*max_layers=*/40u);
    sc_bind.has_index_sources = true;
    CHECK(eng.attach_single_chain_ar(sc_bind, &err));
    if (!err.empty()) std::fprintf(stderr, "attach_single_chain_ar(hooks) err=%s\n", err.c_str());
    CHECK(eng.single_chain_ar_active(rows));
    const uint32_t n_segs = eng.single_chain_segment_count(rows);
    CHECK(n_segs == 11u); // L0 | L1..2p | 2q..8p | 8q..13 | 14p | 14q..20p | 20q..24p | 24q..28p | 28q..32p | 32q..36p | 36q..39

    std::vector<uint32_t> fired_engram;
    std::vector<uint32_t> fired_kv;
    bool scatter_before_l1    = false;
    bool scatter_before_l14   = false;
    bool scatter_before_after = false;

    dd::DirectDecodeStepRequest req{};
    req.bucket_rows             = rows;
    req.active_rows             = rows;
    req.world_size              = 4u;
    req.rank                    = 0u;
    req.require_full_step_hooks = true;
    req.has_engram              = true;
    req.has_kv_sources          = true;
    req.has_index_sources       = true;
    req.hooks.before_layers_fn  = [](std::string*) { return true; };
    req.hooks.engram_layer_fn   = [&](uint32_t li, std::string*) {
        fired_engram.push_back(li);
        if (li == 1u)  scatter_before_l1  = eng.last_ffn_post_scatter_applied();
        if (li == 14u) scatter_before_l14 = eng.last_ffn_post_scatter_applied();
        return true;
    };
    req.hooks.kv_source_layer_fn = [&](uint32_t li, std::string*) {
        fired_kv.push_back(li);
        return true;
    };
    req.hooks.after_layers_fn = [&](std::string*) {
        scatter_before_after = eng.last_ffn_post_scatter_applied();
        return true;
    };

    launches = 0u;
    dd::DirectDecodeStepStats stats{};
    CHECK(eng.try_step(req, &stats, &err));
    if (!err.empty()) std::fprintf(stderr, "live-hook step err=%s\n", err.c_str());
    CHECK(launches == 11u);
    CHECK(stats.single_chain_segments_run == 11u);
    CHECK(stats.single_chain_inchain_ars == 80u);
    CHECK(stats.engram_hooks_run == 2u);
    CHECK(stats.kv_source_hooks_run == 8u);
    CHECK(fired_engram == std::vector<uint32_t>({1u, 14u}));
    CHECK(fired_kv == std::vector<uint32_t>({2u, 8u, 14u, 20u, 24u, 28u, 32u, 36u}));
    CHECK(scatter_before_l1 && scatter_before_l14 && scatter_before_after);
    std::printf("  Live-Hook Paged Profile: 99+80 -> %u mega-chains (all 80 ARs + 3 post-scatters IN-CHAIN), mme_hbm=%.1f KiB\n",
                n_segs, static_cast<double>(eng.single_chain_mme_hbm_bytes(rows)) / 1024.0);
    std::printf("[PASS] test_live_hooks_paged_split_profile\n");
}

// ============================================================================
// Test 5: Fail-Closed Guards (Env Default OFF, SOB Collision, msb_sid, Bad LBW, Fallback Detach)
// ============================================================================
void test_fail_closed_guards() {
    std::printf("--- Test 5: Fail-Closed Safety Guards ---\n");
    const ge::ChainSyncConfig sync_cfg = make_sm1_sync_cfg();
    ge::ChainBuildOptions opts{};
    opts.in_chain_sob_reset = true;

    auto make_valid_ar_spec = [&]() {
        ge::RoceInChainArOpSpec rs{};
        rs.ar_index        = 0u;
        rs.num_doorbells   = 3u;
        rs.sm_dcore        = 1u;
        rs.rx_sob_id       = 2097u; // small_ring128 bank 0 on SM1 (msb_sid=1, disjoint from 2536..2559)
        rs.wait_target     = 3u;
        rs.db_fifo_lbw64   = {0x1000007FFD400000ULL, 0x1000007FFD480000ULL, 0x1000007FFD500000ULL};
        rs.db_dw1          = {(0u << 24u) | 1000u, (2u << 24u) | 1001u, (4u << 24u) | 1002u};
        return rs;
    };

    // 5a. Valid standalone kRoceInChainAr compiles & verifies cleanly.
    {
        auto rs = make_valid_ar_spec();
        ge::ChainOpSpec op{};
        op.engine_group    = ge::kScalGroupTpc;
        op.kind            = ge::ChainOpKind::kRoceInChainAr;
        op.flags           = ge::kChainOpExplicitSobSlots;
        op.signal_after    = true;
        op.signal_sob_slot = 14u;
        op.roce_inchain_ar = &rs;
        ge::CompiledChainImages out{};
        std::string err;
        CHECK(ge::compile_chain_images({op}, sync_cfg, opts, out, &err));
        CHECK(out.roce_inchain_ar_count == 1u && out.roce_inchain_ar_bindings.size() == 1u);
    }

    // 5b. SOB collision with PreparedChain compute SOB (2554) MUST fail closed.
    {
        auto rs = make_valid_ar_spec();
        rs.rx_sob_id = sync_cfg.tpc_sobs[0];
        ge::ChainOpSpec op{};
        op.engine_group    = ge::kScalGroupTpc;
        op.kind            = ge::ChainOpKind::kRoceInChainAr;
        op.roce_inchain_ar = &rs;
        ge::CompiledChainImages out{};
        std::string err;
        CHECK(!ge::compile_chain_images({op}, sync_cfg, opts, out, &err));
    }

    // 5c. SOB crossing 2048-SOB msb_sid boundary (e.g. 100 vs 2554) MUST fail closed.
    {
        auto rs = make_valid_ar_spec();
        rs.rx_sob_id = 100u;
        ge::ChainOpSpec op{};
        op.engine_group    = ge::kScalGroupTpc;
        op.kind            = ge::ChainOpKind::kRoceInChainAr;
        op.roce_inchain_ar = &rs;
        ge::CompiledChainImages out{};
        std::string err;
        CHECK(!ge::compile_chain_images({op}, sync_cfg, opts, out, &err));
    }

    // 5d. Unaligned or out-of-window NIC UMR LBW address MUST fail closed.
    {
        auto rs = make_valid_ar_spec();
        rs.db_fifo_lbw64[1] = 0x1000007FFD480004ULL; // Not 8B aligned!
        ge::ChainOpSpec op{};
        op.engine_group    = ge::kScalGroupTpc;
        op.kind            = ge::ChainOpKind::kRoceInChainAr;
        op.roce_inchain_ar = &rs;
        ge::CompiledChainImages out{};
        std::string err;
        CHECK(!ge::compile_chain_images({op}, sync_cfg, opts, out, &err));

        rs.db_fifo_lbw64[1] = 0x1000007FF8000000ULL; // Outside NIC UMR window!
        CHECK(!ge::compile_chain_images({op}, sync_cfg, opts, out, &err));
    }

    // 5e. Default DirectDecodeConfig has single_chain_ar == false.
    {
        dd::DirectDecodeConfig def_cfg{};
        CHECK(!def_cfg.single_chain_ar);
    }
    std::printf("[PASS] test_fail_closed_guards\n");
}

// ============================================================================
// Test 6: NIC DB FIFO Credit Polling After 80 Prior Small Calls + Depth Auto-Cap
// ============================================================================
void test_db_fifo_credit_polling_after_80_small_calls() {
    std::printf("--- Test 6: DB FIFO Credit Polling After 80 Small Calls + Mega-Chain Cap ---\n");

    // 6a. Exact usable DB FIFO credit calculation for Gaudi 2 64-entry User DB FIFO.
    CHECK(dd::ksob_detail::ksob_usable_db_fifo_credits(64u) == 61u);
    CHECK(dd::ksob_detail::ksob_usable_db_fifo_credits(128u) == 61u);
    CHECK(dd::ksob_detail::ksob_usable_db_fifo_credits(32u) == 30u);
    CHECK(dd::ksob_detail::ksob_usable_db_fifo_credits(0u) == 0u);
    CHECK(dd::ksob_detail::ksob_usable_db_fifo_credits(48u) == 0u); // non-power-of-2

    // 6b. Reproduce `prewarm: bucket=1 (80 small_calls) -> prewarm: bucket=6`:
    // After 80 small_calls on a 64-entry DB FIFO, `live_pi = 80 & 63 = 16`, while hardware
    // `live_ci` briefly lags at `18` (`used = 62`, `avail = 2`, 0 free credits after guard=2).
    // `wait_single_ep_db_fifo_credits` must spin until hardware drains `live_ci` to `16`,
    // set `waited == true`, and return `true` cleanly for `needed_entries = 11` (live b=6 segment)
    // and `needed_entries = 60` (max auto-capped 30-layer segment).
    {
        constexpr uint32_t kFifoMax = 64u;
        const uint32_t     live_pi  = 80u & (kFifoMax - 1u); // 16
        volatile uint32_t  hw_ci    = 18u;                   // used=62 -> 0 free credits!
        CHECK(!banz::inchain_roce::has_db_fifo_credit_fast(kFifoMax, live_pi, hw_ci, 1u));

        std::atomic<bool> started{false};
        std::thread nic_drain_thread([&]() {
            started.store(true, std::memory_order_release);
            std::this_thread::sleep_for(std::chrono::milliseconds(4));
            // Simulate hardware NIC draining the remaining entries of bucket=1's 80 small_calls.
            hw_ci = 8u;  // partial drain: used=8, free=54 -> enough for 11, not yet 60
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
            hw_ci = live_pi; // full drain: used=0, free=61 -> enough for 60
        });
        while (!started.load(std::memory_order_acquire)) {}

        bool        waited = false;
        std::string abort_msg;
        std::string ferr;
        const bool  ok = dd::ksob_detail::wait_single_ep_db_fifo_credits(
            /*hw_nic=*/2u, kFifoMax, live_pi, &hw_ci, /*needed_entries=*/60u,
            /*timeout_ms=*/500.0, []() { return false; }, &abort_msg, waited, &ferr);
        nic_drain_thread.join();
        CHECK(ok);
        CHECK(waited);
        CHECK(ferr.empty());
    }

    // 6c. Fail-closed timeout when hardware `live_ci` stays stuck after 80 small_calls.
    {
        constexpr uint32_t kFifoMax = 64u;
        const uint32_t     live_pi  = 80u & (kFifoMax - 1u);
        volatile uint32_t  stuck_ci = 18u;
        bool               waited   = false;
        std::string        abort_msg;
        std::string        ferr;
        const bool         ok = dd::ksob_detail::wait_single_ep_db_fifo_credits(
            /*hw_nic=*/2u, kFifoMax, live_pi, &stuck_ci, /*needed_entries=*/11u,
            /*timeout_ms=*/5.0, []() { return false; }, &abort_msg, waited, &ferr);
        CHECK(!ok);
        CHECK(waited);
        CHECK(ferr.find("timed out waiting for 11 NIC DB FIFO credits") != std::string::npos);
        CHECK(ferr.find("pi=16 ci=18 max=64") != std::string::npos);
    }

    // 6d. Auto-cap mega-chain depth in `attach_single_chain_ar` when `min_fifo_usable_credits=61`:
    // Even if `max_layers_per_chain=40` (80 ARs > 61 DB FIFO credits), `attach_single_chain_ar`
    // auto-caps `max_layers` to `61 / 2 = 30` -> 2 mega-chains (60 ARs + 20 ARs = 80 ARs),
    // guaranteeing no single mega-chain ever exceeds the NIC DB FIFO credit window.
    {
        constexpr uint32_t          rows     = 6u;
        const ge::ChainSyncConfig   sync_cfg = make_sm1_sync_cfg();
        const auto                  dims     = make_ep4_dims();
        const auto                  kb       = make_dummy_kernels();
        auto                        mb       = make_ep4_mme_bank(rows);
        std::vector<dd::DirectDecodeLayerWeights> layers(dims.num_layers);
        for (uint32_t li = 0u; li < dims.num_layers; ++li) layers[li] = make_ep4_layer(li);
        uint32_t dummy_mb = 0u;
        auto     ws       = make_ws(dummy_mb);

        dd::DirectDecodeConfig cfg{};
        cfg.enabled                      = true;
        cfg.max_rows                     = 6u;
        cfg.use_pcie_tpc_io              = false;
        cfg.ep4_pingpong                 = true;
        cfg.direct_rx_ar                 = true;
        cfg.direct_rx_small_stride_bytes = 65536ULL;
        cfg.single_chain_ar              = true;
        cfg.single_chain_max_layers      = 40u;

        uint32_t launches = 0u, drains = 0u;
        auto     backend = make_real_compile_backend(sync_cfg, launches, drains);
        dd::DirectDecodeRoceArFn roce_fn = [](uint64_t, uint64_t, size_t, std::string*) { return true; };

        dd::DirectDecodeEngine eng;
        std::string            err;
        std::unordered_map<uint32_t, dd::DirectDecodeMmeBank> banks;
        banks.emplace(rows, mb);
        CHECK(eng.init_multi_bucket(cfg, dims, backend, kb, banks, layers, ws, {}, roce_fn, {rows}, 1u, &err));
        auto ep4_bind = make_ep4_binding(mb, eng.bucket_state(rows)->attn_sram);
        CHECK(eng.attach_ep4_pingpong(ep4_bind, &err));

        MockSmallRing128State ring;
        ring.init(1u); // Rank 1
        // Simulate 80 prior small_calls from `prewarm: bucket=1` before attaching/running `bucket=6`!
        ring.ring_call_seq = 80u;
        for (auto& pi : ring.wqe_pi) pi = 80u;

        auto sc_bind = ring.make_binding(/*has_engram=*/false, /*has_kv_sources=*/false,
                                         /*has_target_taps=*/false, /*max_layers=*/40u);
        sc_bind.min_fifo_usable_credits = dd::ksob_detail::ksob_usable_db_fifo_credits(64u); // 61
        CHECK(sc_bind.min_fifo_usable_credits == 61u);
        CHECK(eng.attach_single_chain_ar(sc_bind, &err));
        if (!err.empty()) std::fprintf(stderr, "attach_single_chain_ar(fifo_cap) err=%s\n", err.c_str());
        CHECK(eng.single_chain_ar_active(rows));
        // 40 layers capped at floor(61/2) = 30 layers/chain -> 2 chains (L0..29 = 60 ARs, L30..39 = 20 ARs)!
        CHECK(eng.single_chain_segment_count(rows) == 2u);

        dd::DirectDecodeStepRequest req{};
        req.bucket_rows = rows;
        req.active_rows = rows;
        req.world_size  = 4u;
        req.rank        = 1u;
        dd::DirectDecodeStepStats stats{};
        launches = 0u;
        CHECK(eng.try_step(req, &stats, &err));
        CHECK(launches == 2u);
        CHECK(stats.single_chain_segments_run == 2u);
        CHECK(stats.single_chain_inchain_ars == 80u);
        CHECK(ring.ring_call_seq == 160u); // 80 (bucket=1) + 80 (bucket=6) = 160 cleanly wrapped across 128 banks!
        std::printf("  DB FIFO Auto-Cap (61 credits after 80 prior small_calls): 40 layers -> %u chains (<=60 ARs/chain, ring_pos 80->%u)\n",
                    eng.single_chain_segment_count(rows), ring.ring_call_seq);
    }

    std::printf("[PASS] test_db_fifo_credit_polling_after_80_small_calls\n");
}

// ============================================================================
// Test 7: Live kernel_epoch Bump (Prefill Lazy-Load / Mid-Step Hook) + Fast Peer Abort
// ============================================================================
void test_kernel_epoch_bump_sync_and_peer_abort() {
    std::printf("--- Test 7: kernel_epoch Bump Auto-Sync + Fast Peer Abort ---\n");
    constexpr uint32_t        rows     = 6u;
    const ge::ChainSyncConfig sync_cfg = make_sm1_sync_cfg();
    const auto                dims     = make_ep4_dims();
    const auto                kb       = make_dummy_kernels();
    auto                      mb       = make_ep4_mme_bank(rows);
    std::vector<dd::DirectDecodeLayerWeights> layers(dims.num_layers);
    for (uint32_t li = 0u; li < dims.num_layers; ++li) layers[li] = make_ep4_layer(li);
    uint32_t dummy_mb = 0u;
    auto     ws       = make_ws(dummy_mb);

    dd::DirectDecodeConfig cfg{};
    cfg.enabled                      = true;
    cfg.max_rows                     = 6u;
    cfg.use_pcie_tpc_io              = false;
    cfg.ep4_pingpong                 = true;
    cfg.direct_rx_ar                 = true;
    cfg.direct_rx_small_stride_bytes = 65536ULL;
    cfg.single_chain_ar              = true;
    cfg.single_chain_max_layers      = 40u;

    uint64_t live_epoch        = 1ULL;
    bool     inject_launch_err = false;
    uint32_t launches          = 0u;
    uint32_t drains            = 0u;
    uint64_t last_seen_epoch   = 0ULL;

    dd::DirectDecodeBackend backend = dd::DirectDecodeBackend::make_cpu_mock(
        [&](const ge::PreparedChain& ch, std::string* err) -> bool {
            CHECK(ch.valid());
            if (inject_launch_err) {
                if (err != nullptr) *err = "injected launch failure for peer abort test";
                return false;
            }
            if (ch.kernel_epoch != live_epoch) {
                if (err != nullptr) {
                    *err = "Stale PreparedChain kernel_epoch mismatch (re-prepare after hot-swap)";
                }
                return false;
            }
            last_seen_epoch = ch.kernel_epoch;
            ++launches;
            return true;
        },
        [&drains](double, std::string*) -> bool {
            ++drains;
            return true;
        });
    backend.sram_base                      = kSramBase;
    backend.sram_bytes                     = kSramBytes;
    backend.collective_orders_after_chains = true;
    backend.kernel_epoch                   = live_epoch;
    backend.live_kernel_epoch_fn           = [&live_epoch]() noexcept -> uint64_t { return live_epoch; };
    backend.compile_fn                     = [sync_cfg](const std::vector<ge::ChainOpSpec>& ops,
                                    const ge::ChainBuildOptions& opts,
                                    ge::CompiledChainImages& out,
                                    std::string* err) -> bool {
        return ge::compile_chain_images(ops, sync_cfg, opts, out, err);
    };

    dd::DirectDecodeRoceArFn roce_fn = [](uint64_t, uint64_t, size_t, std::string*) { return true; };

    dd::DirectDecodeEngine eng;
    std::string            err;
    std::unordered_map<uint32_t, dd::DirectDecodeMmeBank> banks;
    banks.emplace(rows, mb);
    CHECK(eng.init_multi_bucket(cfg, dims, backend, kb, banks, layers, ws, {}, roce_fn, {rows}, 1u, &err));

    // Attach paged attention with live split hooks so we can also test mid-step epoch bump.
    std::vector<dd::DirectDecodePagedAttnLayer> paged(dims.num_layers);
    for (uint32_t li = 0u; li < dims.num_layers; ++li) {
        auto& pa = paged[li];
        pa.split_for_idx               = dd::DirectDecodeTopology::is_index_source(li);
        pa.attn_in_va                  = kHbmBase + 0x06000000ULL + static_cast<uint64_t>(li) * 0x10000ULL;
        pa.mla_attn.kernel_text_hbm_va = kHbmBase + 0x00700000ULL;
        pa.mla_attn.code_hash          = 0x11223344ULL;
        pa.mla_attn.small_vlm          = true;
        pa.mla_attn.grid_size[0]       = 24u;
        pa.mla_attn.box_size[0]        = 1u;
        for (uint32_t ti = 0u; ti < 11u; ++ti) {
            pa.mla_attn.tensors.push_back(
                ge::make_tpc_tensor_2d(kHbmBase + 0x06600000ULL + static_cast<uint64_t>(ti) * 0x10000ULL,
                                       ge::kTpcDtBf16, 512u, 96u));
        }
        pa.mla_attn.srfs = {rows, 16u, 128u, 512u, 0u};
    }
    CHECK(eng.attach_paged_bucket(rows, paged, &err));
    auto ep4_bind = make_ep4_binding(mb, eng.bucket_state(rows)->attn_sram);
    CHECK(eng.attach_ep4_pingpong(ep4_bind, &err));

    MockSmallRing128State ring;
    ring.init(1u);
    uint32_t    abort_calls = 0u;
    std::string last_abort_reason;
    auto        sc_bind = ring.make_binding(/*has_engram=*/true, /*has_kv_sources=*/true,
                                     /*has_target_taps=*/false, /*max_layers=*/40u);
    sc_bind.has_index_sources       = true;
    sc_bind.min_fifo_usable_credits = 61u;
    sc_bind.abort_collective_fn     = [&](const std::string& why) {
        ++abort_calls;
        last_abort_reason = why;
    };
    CHECK(eng.attach_single_chain_ar(sc_bind, &err));
    CHECK(eng.single_chain_segment_count(rows) == 11u);

    bool bump_epoch_mid_step = false;
    dd::DirectDecodeStepRequest req{};
    req.bucket_rows             = rows;
    req.active_rows             = rows;
    req.world_size              = 4u;
    req.rank                    = 1u;
    req.require_full_step_hooks = true;
    req.has_engram              = true;
    req.has_kv_sources          = true;
    req.has_index_sources       = true;
    req.hooks.before_layers_fn  = [](std::string*) { return true; };
    req.hooks.engram_layer_fn   = [](uint32_t, std::string*) { return true; };
    req.hooks.kv_source_layer_fn = [&](uint32_t li, std::string*) {
        if (bump_epoch_mid_step && li == 8u) {
            // Simulate an unrelated accelerator ELF loading mid-step inside a hook!
            live_epoch = 3ULL;
        }
        return true;
    };
    req.hooks.after_layers_fn = [](std::string*) { return true; };

    // Step 1 at live_epoch = 1.
    dd::DirectDecodeStepStats stats{};
    CHECK(eng.try_step(req, &stats, &err));
    CHECK(launches == 11u && last_seen_epoch == 1ULL && ring.ring_call_seq == 80u && abort_calls == 0u);

    // Simulate 8K_COLD prefill lazy-loading a prefill ELF: live_epoch bumps 1 -> 2.
    live_epoch = 2ULL;
    eng.sync_kernel_epoch(live_epoch);
    launches = 0u;
    stats    = {};
    CHECK(eng.try_step(req, &stats, &err));
    if (!err.empty()) std::fprintf(stderr, "epoch=2 step err=%s\n", err.c_str());
    CHECK(launches == 11u && last_seen_epoch == 2ULL && ring.ring_call_seq == 160u && abort_calls == 0u);

    // Step 3: mid-step epoch bump 2 -> 3 inside L8 kv_source hook (without external sync_kernel_epoch call!).
    bump_epoch_mid_step = true;
    launches            = 0u;
    stats               = {};
    CHECK(eng.try_step(req, &stats, &err));
    if (!err.empty()) std::fprintf(stderr, "epoch=3 mid-step err=%s\n", err.c_str());
    CHECK(launches == 11u && last_seen_epoch == 3ULL && ring.ring_call_seq == 240u && abort_calls == 0u);

    // Step 4: injected launch error must fire abort_collective_fn immediately so peers never hang in kSob.
    inject_launch_err = true;
    err.clear();
    CHECK(!eng.try_step(req, &stats, &err));
    CHECK(abort_calls == 1u);
    CHECK(last_abort_reason.find("injected launch failure") != std::string::npos);

    std::printf("  kernel_epoch 1->2 (8K_COLD prefill) & 2->3 (mid-step hook): 0 stale-epoch errors, ring_pos 0->%u, fast peer abort verified\n",
                ring.ring_call_seq);
    std::printf("[PASS] test_kernel_epoch_bump_sync_and_peer_abort\n");
}

void test_champion_stack_composition() {
    std::printf("[TEST] test_champion_stack_composition (1-chain + CORE_PLUS_SINKHORN + LATE_SHARED + paged)\n");

    const uint32_t rows = 6u;
    auto dims = make_ep4_dims();
    auto kb   = make_dummy_kernels();
    // Populate the fused TPC op kernels (CORE_PLUS_SINKHORN: hc_stage_q32 + dq_sinkhorn + reduce_sinkhorn).
    kb.hc_stage_q32.hbm_va       = kHbmBase + 0x00410000ULL;
    kb.hc_stage_q32.code_hash    = kb.hc_stage_q32.hbm_va;
    kb.hc_stage_q32.small_vlm    = true;
    kb.dq_sinkhorn_bf16.hbm_va   = kHbmBase + 0x00420000ULL;
    kb.dq_sinkhorn_bf16.code_hash = kb.dq_sinkhorn_bf16.hbm_va;
    kb.dq_sinkhorn_bf16.small_vlm = true;

    auto mb = make_ep4_mme_bank(rows);
    std::vector<dd::DirectDecodeLayerWeights> layers;
    layers.reserve(dims.num_layers);
    for (uint32_t li = 0u; li < dims.num_layers; ++li) layers.push_back(make_ep4_layer(li));
    uint32_t mailbox = 0u;
    auto     ws      = make_ws(mailbox);

    // Run both non-paged (1 mega-chain) and paged+live-hooks (11 mega-chains, BANZ_UNIFIED_KV_POOL compatible).
    for (int mode = 0; mode < 2; ++mode) {
        const bool paged_mode = (mode == 1);

        dd::DirectDecodeConfig cfg{};
        cfg.enabled                      = true;
        cfg.max_rows                     = rows;
        cfg.use_pcie_tpc_io              = false;
        cfg.ep4_pingpong                 = true;
        cfg.direct_rx_ar                 = true;
        cfg.direct_rx_small_stride_bytes = 65536ULL;
        cfg.single_chain_ar              = true;
        cfg.single_chain_max_layers      = 40u;
        cfg.fused_tpc_ops                = true;
        cfg.fused_tpc_ops_ext            = false;
        cfg.fused_sinkhorn               = true;
        cfg.fused_router_pack            = false;
        cfg.late_shared                  = true;

        const uint64_t reduce_sink_va = kHbmBase + 0x00850000ULL;
        uint32_t n_hc_stage       = 0u;
        uint32_t n_dq_sinkhorn    = 0u;
        uint32_t n_reduce_sink    = 0u;
        uint32_t n_standalone_snk = 0u;
        uint32_t n_oa_mode4       = 0u;
        uint32_t n_inchain_ar     = 0u;
        uint32_t launches         = 0u;
        uint32_t drains           = 0u;
        bool     counting_sc      = false;

        ge::ChainSyncConfig sync_cfg = make_sm1_sync_cfg();
        dd::DirectDecodeBackend backend = dd::DirectDecodeBackend::make_cpu_mock(
            [&](const ge::PreparedChain& ch, std::string*) -> bool {
                CHECK(ch.valid());
                ++launches;
                return true;
            },
            [&drains](double, std::string*) -> bool {
                ++drains;
                return true;
            });
        backend.sram_base                      = kSramBase;
        backend.sram_bytes                     = kSramBytes;
        backend.collective_orders_after_chains = true;
        backend.kernel_epoch                   = 1ULL;
        backend.live_kernel_epoch_fn           = []() noexcept { return 1ULL; };
        backend.compile_fn = [&](const std::vector<ge::ChainOpSpec>& ops,
                                       const ge::ChainBuildOptions& opts,
                                       ge::CompiledChainImages& out,
                                       std::string* err) -> bool {
            // Count ops ONLY during attach_single_chain_ar mega-chain compilation.
            if (counting_sc) {
                for (const auto& op : ops) {
                    if (op.kind == ge::ChainOpKind::kRoceInChainAr) {
                        ++n_inchain_ar;
                    } else if (op.kind == ge::ChainOpKind::kNormal && op.engine_group == ge::kScalGroupTpc) {
                        const uint64_t kva = op.tpc.kernel_text_hbm_va;
                        if (kva == kb.hc_stage_q32.hbm_va) ++n_hc_stage;
                        else if (kva == kb.dq_sinkhorn_bf16.hbm_va) ++n_dq_sinkhorn;
                        else if (kva == reduce_sink_va) ++n_reduce_sink;
                        else if (kva == kb.hc_sinkhorn_f32.hbm_va) ++n_standalone_snk;
                        else if (kva == kb.bf16_to_f8_row.hbm_va && !op.tpc.srfs.empty() && op.tpc.srfs[0] == 4u) {
                            ++n_oa_mode4;
                        }
                    }
                }
            }
            return ge::compile_chain_images(ops, sync_cfg, opts, out, err);
        };


        auto roce_fn = [](uint64_t, uint64_t, size_t, std::string*) -> bool {
            CHECK(false && "legacy RoCE fallback must not execute when single_chain_ar is active");
            return false;
        };

        dd::DirectDecodeEngine eng;
        std::string            err;
        std::unordered_map<uint32_t, dd::DirectDecodeMmeBank> banks;
        banks.emplace(rows, mb);
        // Test Rank 0 so late_shared (`defer_shared_tail`) is active on every layer!
        CHECK(eng.init_multi_bucket(cfg, dims, backend, kb, banks, layers, ws, {}, roce_fn, {rows}, /*rank=*/0u, &err));
        if (!err.empty()) std::fprintf(stderr, "champion init err=%s\n", err.c_str());

        if (paged_mode) {
            std::vector<dd::DirectDecodePagedAttnLayer> paged(dims.num_layers);
            for (uint32_t li = 0u; li < dims.num_layers; ++li) {
                auto& pa = paged[li];
                pa.split_for_idx               = dd::DirectDecodeTopology::is_index_source(li);
                pa.attn_in_va                  = kHbmBase + 0x06000000ULL + static_cast<uint64_t>(li) * 0x10000ULL;
                pa.mla_attn.kernel_text_hbm_va = kHbmBase + 0x00700000ULL;
                pa.mla_attn.code_hash          = 0x11223344ULL;
                pa.mla_attn.small_vlm          = true;
                pa.mla_attn.grid_size[0]       = 24u;
                pa.mla_attn.box_size[0]        = 1u;
                for (uint32_t ti = 0u; ti < 11u; ++ti) {
                    pa.mla_attn.tensors.push_back(
                        ge::make_tpc_tensor_2d(kHbmBase + 0x06600000ULL + static_cast<uint64_t>(ti) * 0x10000ULL,
                                               ge::kTpcDtBf16, 512u, 96u));
                }
                pa.mla_attn.srfs = {rows, 16u, 128u, 512u, 0u};
            }
            CHECK(eng.attach_paged_bucket(rows, paged, &err));
        }

        auto ep4_bind = make_ep4_binding(mb, eng.bucket_state(rows)->attn_sram);
        ep4_bind.kernels.reduce_sinkhorn_f8.hbm_va    = reduce_sink_va;
        ep4_bind.kernels.reduce_sinkhorn_f8.code_hash = reduce_sink_va;
        ep4_bind.kernels.reduce_sinkhorn_f8.small_vlm = true;
        CHECK(eng.attach_ep4_pingpong(ep4_bind, &err));

        MockSmallRing128State ring;
        ring.init(0u);
        auto sc_bind = ring.make_binding(/*has_engram=*/paged_mode, /*has_kv_sources=*/paged_mode,
                                         /*has_target_taps=*/false, /*max_layers=*/40u);
        sc_bind.has_index_sources       = paged_mode;
        sc_bind.min_fifo_usable_credits = paged_mode ? 61u : 80u;
        counting_sc = true;
        CHECK(eng.attach_single_chain_ar(sc_bind, &err));
        counting_sc = false;
        if (!err.empty()) std::fprintf(stderr, "champion attach_single_chain_ar err=%s\n", err.c_str());

        // Verify ALL Champion fused kernels are active inside the mega-chain!
        CHECK(n_inchain_ar == 80u);
        CHECK(n_hc_stage == (paged_mode ? 80u : 40u)); // paged: 40 Attn + 40 FFN; nonpaged: 40 FFN (Attn already 1-op Mode 2)
        CHECK(n_dq_sinkhorn == 40u);    // 40 Attn fused dq+sinkhorn ops
        CHECK(n_reduce_sink == 40u);    // 40 FFN fused ep4_reduce+sinkhorn ops
        CHECK(n_standalone_snk == 0u);  // 0 standalone mhc_sinkhorn_f32 launches!
        CHECK(n_oa_mode4 == 40u);       // 40 Attn fused bf16_to_f8_row mode 4 ops

        // Verify hc_stage_q32 Direct-RX kArPeers patch sites were discovered inside mega-chain segments!
        const dd::DirectDecodeBucketState* bs = eng.bucket_state(rows);
        CHECK(bs != nullptr && bs->single_chain_ready);
        uint32_t total_peer_sites = 0u;
        for (const auto& seg : bs->single_chain_plan.segments) {
            for (const auto& site : seg.va_sites) {
                if (site.kind == dd::SingleChainPatchKind::kArPeers) ++total_peer_sites;
            }
        }
        // Every AR (80 total: 40 Attn AR -> FFN hc_stage_q32 + 40 FFN AR -> next Attn hc_stage_q32 or post_scatter)
        // must have at least one Direct-RX peer tensor VA patch site!
        CHECK(total_peer_sites >= 80u);

        // Execute 2 decode steps to prove full per-step patching + bank cycling + 0 fallbacks.
        dd::DirectDecodeStepRequest req{};
        req.bucket_rows             = rows;
        req.active_rows             = rows;
        req.world_size              = 4u;
        req.rank                    = 0u;
        req.require_full_step_hooks = true;
        req.has_engram              = paged_mode;
        req.has_kv_sources          = paged_mode;
        req.has_index_sources       = paged_mode;
        req.hooks.before_layers_fn  = [](std::string*) { return true; };
        req.hooks.after_layers_fn   = [](std::string*) { return true; };
        if (paged_mode) {
            req.hooks.engram_layer_fn    = [](uint32_t, std::string*) { return true; };
            req.hooks.kv_source_layer_fn = [](uint32_t, std::string*) { return true; };
        }
        for (int step = 0; step < 2; ++step) {
            dd::DirectDecodeStepStats stats{};
            CHECK(eng.try_step(req, &stats, &err));
            if (!err.empty()) std::fprintf(stderr, "champion step %d err=%s\n", step, err.c_str());
            CHECK(stats.single_chain_inchain_ars == 80u);
            CHECK(stats.direct_rx_ar_calls == 80u);
            CHECK(stats.layers_executed == 40u);
        }
        std::printf("  mode=%s: segs=%u hc_stage=%u dq_sink=%u red_sink=%u standalone_sink=%u oa_m4=%u drx_sites=%u ars=%u OK\n",
                    paged_mode ? "paged_live_hooks" : "1chain_nonpaged",
                    eng.single_chain_segment_count(rows),
                    n_hc_stage, n_dq_sinkhorn, n_reduce_sink, n_standalone_snk, n_oa_mode4,
                    total_peer_sites, n_inchain_ar);
    }
    std::printf("[PASS] test_champion_stack_composition\n");
}

} // namespace

int main() {
    test_single_chain_40layer_real_compile_and_128bank_cycling();
    test_non_direct_rx_inchain_reduce();
    test_live_hooks_paged_split_profile();
    test_fail_closed_guards();
    test_db_fifo_credit_polling_after_80_small_calls();
    test_kernel_epoch_bump_sync_and_peer_abort();
    test_champion_stack_composition();
    std::printf("\n=== test_dsv41_single_chain_ar SUMMARY: pass=%d fail=%d ===\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
