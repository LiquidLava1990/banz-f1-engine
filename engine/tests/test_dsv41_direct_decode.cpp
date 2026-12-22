// SPDX-License-Identifier: Apache-2.0
// Standalone CPU unit & parity test suite for the DeepSeek V4.1 1214 Native Unbroken-Chain
// Direct-SCAL Decode Engine (`tools/banz_dsv41_direct_decode.hpp`):
//   1. Environment controls (`BANZ_DSV41_DIRECT_DECODE`, `BANZ_DSV41_DIRECT_DECODE_MAX_ROWS`)
//      and supported row bucket routing (`{6, 8, 24, 48, 64, 72, 96}`).
//   2. Gaudi 2 SRAM layouts (`<= 47 MiB` non-overlapping, 256B-aligned, contiguous 4-slot 45 MiB
//      RMW-MoE bank invariant) across all supported buckets.
//   3. Host-ECB binary QMAN/ECB scanning & in-place patching (0 byte diffs vs freshly compiled
//      Attention & 16-expert 3-OP RMW-MoE chains, preserving MME per-engine VA deltas).
//   4. Zero-D2H/H2D Direct-PCIe Fast-AR 4-thread lock-free canonical rank-order BF16 RTNE parity
//      (`(((r0 + r1) + r2) + r3)`) across 80-call full-step stress and IEEE edge cases.
//   5. Full 40-layer `b=6` (Direct-PCIe Fast-AR) & `b=96` (RoCEv2 2-tier `cap=8`/`cap=32`) op and
//      explicit SOB barrier verification (`<= 16` ops/attn, `0` host breaks inside attn/MoE).
//   6. Fail-closed fallback verification when disabled or given unsupported inputs.

#include "../../tools/banz_dsv41_direct_decode.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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

struct SplitMix64 {
    uint64_t state;
    explicit SplitMix64(uint64_t seed) noexcept : state(seed) {}
    uint64_t next_u64() noexcept {
        uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30u)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27u)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31u);
    }
    uint16_t next_bf16(float scale = 4.0f) noexcept {
        const double u = static_cast<double>(next_u64() >> 11u) * (1.0 / 9007199254740992.0);
        const float  f = static_cast<float>((u * 2.0 - 1.0) * static_cast<double>(scale));
        return direct_f32_to_bf16_rtne(f);
    }
};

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

// The unfolded `ffn_prep` chain by its op counts: 11 ops with 4 MME on the rank that runs the shared expert
// (router, shared_up, hc_proj, shared_down), 8 ops with 2 MME on a rank that skips it (no RMW-MoE or attention
// chain has either shape).
bool is_ffn_prep_chain(const ::ge::PreparedChain& ch) {
    return (ch.op_count == 11u && ch.mme_op_count == 4u) || (ch.op_count == 8u && ch.mme_op_count == 2u);
}

DirectDecodeKernelBank make_synthetic_kernel_bank() {
    DirectDecodeKernelBank kb{};
    uint64_t va = 0x0000100020000000ULL;
    auto next_k = [&](bool small_vlm) {
        DirectDecodeKernelEntry e{};
        e.hbm_va    = va;
        e.code_hash = va ^ 0xA5A5A5A55A5A5A5AULL;
        e.small_vlm = small_vlm;
        va += 0x10000ULL;
        return e;
    };
    kb.hc_fused_fp8      = next_k(false);
    kb.attn_glue_bf16    = next_k(true);
    kb.dq_pcie_send_bf16 = next_k(true);
    kb.mla_pv_oq_bf16    = next_k(true);
    kb.route_rmw_i32     = next_k(true);
    kb.rmw_2op_f8        = next_k(true);
    kb.bf16_to_f8_row    = next_k(true);
    kb.hc_sinkhorn_f32   = next_k(true);
    kb.shared_mid_f8     = next_k(true);
    kb.router_f32        = next_k(false);
    kb.csa_pool_f32      = next_k(false);
    kb.kv_write_bf16     = next_k(false);
    kb.engram_gate_bf16  = next_k(false);
    return kb;
}

::ge::MmeDescriptorTemplate make_synthetic_mme_tmpl(uint32_t m, uint32_t k, uint32_t n,
                                                    ::ge::MmeDType dt, int64_t delta_b = 0LL) {
    ::ge::MmeDescriptorTemplate t{};
    t.key.m         = m;
    t.key.k         = k;
    t.key.n         = n;
    t.key.dtype     = dt;
    t.key.out_dtype = ::ge::MmeDType::BF16;
    t.delta_b       = delta_b;
    t.dwords.fill(0x12340000u | (m & 0xFFFFu));
    return t;
}

DirectDecodeMmeBank make_synthetic_mme_bank(uint32_t rows) {
    DirectDecodeMmeBank mb{};
    // Dense FP8_143 projections
    mb.qkv_a       = make_synthetic_mme_tmpl(rows, 5120u, 1792u, ::ge::MmeDType::FP8_143);
    mb.q_b         = make_synthetic_mme_tmpl(rows, 1280u, 8192u, ::ge::MmeDType::FP8_143);
    mb.o_a         = make_synthetic_mme_tmpl(rows, 4096u, 1024u, ::ge::MmeDType::FP8_143);
    mb.o_b         = make_synthetic_mme_tmpl(rows, 2048u, 5120u, ::ge::MmeDType::FP8_143);
    mb.shared_up   = make_synthetic_mme_tmpl(rows, 5120u, 4608u, ::ge::MmeDType::FP8_143);
    mb.shared_down = make_synthetic_mme_tmpl(rows, 2304u, 5120u, ::ge::MmeDType::FP8_143);
    // BF16 attention & auxiliary projections (strictly BF16 per BANZ_DSV41_MME_ATTN_FP8=0)
    mb.hc_proj_bf16     = make_synthetic_mme_tmpl(24u, 20480u, rows, ::ge::MmeDType::BF16);
    mb.router_bf16      = make_synthetic_mme_tmpl(rows, 5120u, 384u, ::ge::MmeDType::BF16);
    mb.mla_qk_w256_bf16 = make_synthetic_mme_tmpl(rows * 16u, 512u, 256u, ::ge::MmeDType::BF16, /*delta_b=*/4096LL);
    mb.mla_pv_w256_bf16 = make_synthetic_mme_tmpl(rows * 16u, 256u, 512u, ::ge::MmeDType::BF16, /*delta_b=*/8192LL);
    mb.mla_qk_w512_bf16 = make_synthetic_mme_tmpl(rows * 16u, 512u, 512u, ::ge::MmeDType::BF16, /*delta_b=*/4096LL);
    mb.mla_pv_w512_bf16 = make_synthetic_mme_tmpl(rows * 16u, 512u, 512u, ::ge::MmeDType::BF16, /*delta_b=*/8192LL);
    // Routed MoE FP8_143 (B in SRAM)
    mb.moe_w13_cap8  = make_synthetic_mme_tmpl(8u, 5120u, 4608u, ::ge::MmeDType::FP8_143);
    mb.moe_w2_cap8   = make_synthetic_mme_tmpl(8u, 2304u, 5120u, ::ge::MmeDType::FP8_143);
    mb.moe_w13_cap32 = make_synthetic_mme_tmpl(32u, 5120u, 4608u, ::ge::MmeDType::FP8_143);
    mb.moe_w2_cap32  = make_synthetic_mme_tmpl(32u, 2304u, 5120u, ::ge::MmeDType::FP8_143);
    return mb;
}

std::vector<DirectDecodeLayerWeights> make_synthetic_layers(uint32_t num_layers) {
    std::vector<DirectDecodeLayerWeights> layers(num_layers);
    uint64_t va = 0x0000100100000000ULL;
    auto alloc = [&]() {
        const uint64_t cur = va;
        va += 0x100000ULL; // 1 MiB spacing
        return cur;
    };
    for (uint32_t li = 0u; li < num_layers; ++li) {
        auto& w = layers[li];
        w.attn_norm_va      = alloc();
        w.q_norm_va         = alloc();
        w.kv_norm_va        = alloc();
        w.attn_sink_va      = alloc();
        w.qkv_a_w_va        = alloc();
        w.qkv_a_s_va        = alloc();
        w.q_b_w_va          = alloc();
        w.q_b_s_va          = alloc();
        w.o_a_w_va          = alloc();
        w.o_a_s_va          = alloc();
        w.o_b_w_va          = alloc();
        w.o_b_s_va          = alloc();
        w.hc_attn_fn_va     = alloc();
        w.hc_attn_scale_va  = alloc();
        w.hc_attn_base_va   = alloc();
        w.hc_ffn_fn_va      = alloc();
        w.hc_ffn_scale_va   = alloc();
        w.hc_ffn_base_va    = alloc();
        w.ffn_norm_va       = alloc();
        w.gate_weight_va    = alloc();
        w.gate_bias_va      = alloc();
        w.gate_bias_vl_va   = alloc();
        w.shared_up_w_va    = alloc();
        w.shared_up_s_va    = alloc();
        w.shared_down_w_va  = alloc();
        w.shared_down_s_va  = alloc();
        w.expert_start_idx  = 0u;
        w.local_n_experts   = 96u;
        w.fp4_pk13_va       = alloc();
        w.fp4_st13_va       = alloc();
        w.fp4_cc13_va       = alloc();
        w.fp4_cs13_va       = alloc();
        w.fp4_pk2_va        = alloc();
        w.fp4_st2_va        = alloc();
        w.fp4_cc2_va        = alloc();
        w.fp4_cs2_va        = alloc();
        w.kv_ring           = 128u;
        w.kv_slots          = 1u;
        w.win_kv_base_va    = alloc();
        w.comp_kv_base_va   = alloc();
        w.comp_kv_state_va  = alloc();
        w.comp_sc_state_va  = alloc();
    }
    return layers;
}

// Route ABI word a 2-tier capable `banz_dsv4_dec_route_rmw_i32` publishes behind its two tile counts.
volatile uint32_t g_route_abi_word = kDirectDecodeRouteAbiTwoTier;

DirectDecodeWorkspaceVas make_synthetic_workspace(volatile uint32_t* n_used_ptr,
                                                  volatile uint32_t* n_used_c32_ptr) {
    DirectDecodeWorkspaceVas ws{};
    uint64_t va = 0x0000100800000000ULL;
    auto alloc = [&]() {
        const uint64_t cur = va;
        va += 0x100000ULL;
        return cur;
    };
    ws.x_res_va            = alloc();
    ws.hc_raw_mixes_va     = alloc();
    ws.hc_ms_va            = alloc();
    ws.pre_mix_va          = alloc();
    ws.attn_hc_pre_va      = alloc();
    ws.attn_hc_post_va     = alloc();
    ws.attn_hc_comb_va     = alloc();
    ws.ffn_hc_post_va      = alloc();
    ws.ffn_hc_comb_va      = alloc();
    ws.rope_pos_va         = alloc();
    ws.kv_pos_va           = alloc();
    ws.row_slots_va        = alloc();
    ws.is_image_va         = alloc();
    ws.rope_base_tab_va    = alloc();
    ws.rope_yarn_tab_va    = alloc();
    ws.win_mask_va         = alloc();
    ws.comp_mask_r1_va     = alloc();
    ws.comp_mask_r2_va     = alloc();
    ws.ffn_x_fp8_va        = alloc();
    ws.ffn_x_scale_va      = alloc();
    ws.se_out_hbm_va       = alloc();
    ws.se_hs_hbm_va        = alloc();
    ws.topk_idx_va         = alloc();
    ws.topk_w_va           = alloc();
    ws.rmw_meta_cap8_va    = alloc();
    ws.rmw_w_cap8_va       = alloc();
    ws.rmw_meta_cap32_va   = alloc();
    ws.rmw_w_cap32_va      = alloc();
    ws.dev_route_meta_va   = alloc();
    ws.comm_acc_f32_va     = alloc();
    ws.comm_tx_hbm_va      = alloc();
    ws.comm_rx_hbm_va      = alloc();
    ws.host_n_used_ptr     = n_used_ptr;
    ws.host_n_used_dev_va  = 0x0000200000010000ULL;
    ws.host_n_used_c32_ptr = n_used_c32_ptr;
    ws.host_n_used_c32_va  = 0x0000200000010004ULL;
    ws.host_route_abi_ptr  = &g_route_abi_word;
    return ws;
}

// ============================================================================
// Test 1: Env Controls & Bucket Routing
// ============================================================================

void test_env_and_bucket_controls() {
    set_test_env("BANZ_DSV41_DIRECT_DECODE", nullptr);
    set_test_env("BANZ_DSV41_DIRECT_DECODE_MAX_ROWS", nullptr);
    CHECK(!direct_decode_on(), "BANZ_DSV41_DIRECT_DECODE must default OFF");
    CHECK(direct_decode_max_rows() == 96u, "BANZ_DSV41_DIRECT_DECODE_MAX_ROWS must default to 96");

    set_test_env("BANZ_DSV41_DIRECT_DECODE", "0");
    CHECK(!direct_decode_on(), "BANZ_DSV41_DIRECT_DECODE=0 must stay OFF");

    set_test_env("BANZ_DSV41_DIRECT_DECODE", "1");
    set_test_env("BANZ_DSV41_DIRECT_DECODE_MAX_ROWS", "48");
    const DirectDecodeConfig cfg = DirectDecodeConfig::from_env();
    CHECK(cfg.enabled, "BANZ_DSV41_DIRECT_DECODE=1 must enable");
    CHECK(cfg.max_rows == 48u, "max_rows must parse 48");

    set_test_env("BANZ_DSV41_DIRECT_DECODE_MAX_ROWS", "256");
    CHECK(direct_decode_max_rows() == 96u, "max_rows > 96 must clamp to 96");
    set_test_env("BANZ_DSV41_DIRECT_DECODE_MAX_ROWS", "2");
    CHECK(direct_decode_max_rows() == 6u, "max_rows < 6 must clamp to 6");
    set_test_env("BANZ_DSV41_DIRECT_DECODE_MAX_ROWS", "bad");
    CHECK(direct_decode_max_rows() == 96u, "invalid max_rows must default to 96");

    for (uint32_t b : {6u, 8u, 12u, 16u, 24u, 48u, 64u, 72u, 96u}) {
        CHECK(is_direct_decode_bucket(b, 96u), "supported bucket rejected");
    }
    for (uint32_t b : {0u, 1u, 2u, 4u, 32u, 128u}) {
        CHECK(!is_direct_decode_bucket(b, 96u), "unsupported bucket accepted");
    }
    CHECK(!is_direct_decode_bucket(64u, 48u), "bucket > max_rows must be rejected");
    CHECK(direct_decode_uses_fast_ar(6u), "b=6 must use Direct-PCIe Fast-AR");
    CHECK(direct_decode_uses_fast_ar(8u), "b=8 must use Direct-PCIe Fast-AR");
    CHECK(!direct_decode_uses_fast_ar(24u), "b=24 must use RoCEv2 collective");
    CHECK(!direct_decode_uses_fast_ar(96u), "b=96 must use RoCEv2 collective");

    set_test_env("BANZ_DSV41_DIRECT_DECODE", nullptr);
    set_test_env("BANZ_DSV41_DIRECT_DECODE_MAX_ROWS", nullptr);
}

// ============================================================================
// Test 2: Gaudi 2 SRAM Layouts (<= 47 MiB, Non-Overlapping, Contiguous w13)
// ============================================================================

void test_sram_layouts_under_47mib() {
    const DirectDecodeDims dims{};
    const uint64_t         sram_base = 0x1000FFFFFD000000ULL;
    const uint64_t         sram_size = kDirectDecodeG2TotalSramBytes; // 50,329,600 B
    std::string            err;

    for (uint32_t b : kDirectDecodeSupportedBuckets) {
        DirectDecodeAttnSramLayout attn{};
        CHECK(DirectDecodeAttnSramLayout::build(sram_base, sram_size, b, dims, attn, &err),
              ("Attn SRAM build failed: " + err).c_str());
        CHECK(attn.total_bytes <= kDirectDecodeMaxSramBytes, "Attn SRAM exceeded 47 MiB");
        CHECK(attn.base == sram_base + kDirectDecodeSramReservedBottom, "Attn SRAM base violated 256 KiB guard");
        CHECK(attn.base + attn.total_bytes <= sram_base + sram_size, "Attn SRAM exceeded hardware top");
    }

    for (uint32_t cap : {kDirectDecodeCapSmall, kDirectDecodeCapLarge}) {
        DirectDecodeRmwSramLayout rmw{};
        CHECK(DirectDecodeRmwSramLayout::build(sram_base, sram_size, cap, dims, rmw, &err),
              ("RMW-MoE SRAM build failed: " + err).c_str());
        CHECK(rmw.total_bytes <= kDirectDecodeMaxSramBytes, "RMW-MoE SRAM exceeded 47 MiB");
        CHECK(rmw.rmw_slot[1] == rmw.rmw_slot[0] + dims.rmw_matrix_bytes(),
              "rmw_slot[0..1] must be strictly contiguous for single-MME w13");
        CHECK(rmw.rmw_slot[2] == rmw.rmw_slot[1] + dims.rmw_matrix_bytes(),
              "rmw_slot[2] must follow rmw_slot[1]");
        CHECK(rmw.rmw_slot[3] == rmw.rmw_slot[2] + dims.rmw_matrix_bytes(),
              "rmw_slot[3] must follow rmw_slot[2]");
        // Check exact 45 MiB + 1.64 MiB <= 47 MiB at cap=32
        if (cap == kDirectDecodeCapLarge) {
            const double mib = static_cast<double>(rmw.total_bytes) / (1024.0 * 1024.0);
            CHECK(mib > 46.5 && mib < 46.8, "Expected ~46.64 MiB for 4-slot RMW-MoE cap=32 SRAM");
        }
    }

    // Fail-closed test: undersized SRAM window must be rejected cleanly.
    DirectDecodeRmwSramLayout small_rmw{};
    CHECK(!DirectDecodeRmwSramLayout::build(sram_base, 32ULL * 1024ULL * 1024ULL, kDirectDecodeCapLarge,
                                            dims, small_rmw, &err),
          "32 MiB SRAM window must fail closed for 45 MiB RMW-MoE");
}

// ============================================================================
// Test 3: Host-ECB Binary QMAN Patch Parity (0 Byte Diffs + Patch Latency)
// ============================================================================

void test_host_ecb_patch_zero_diffs() {
    const DirectDecodeDims dims{};
    DirectDecodeConfig     cfg{};
    cfg.enabled           = true;
    cfg.dual_tile_comp_kv = true; // Exercise both window + compressed MME KV VA patches!
    const auto kb         = make_synthetic_kernel_bank();
    const auto mb         = make_synthetic_mme_bank(6u);
    const auto layers     = make_synthetic_layers(2u);
    volatile uint32_t nu0 = 0u, nu1 = 0u;
    const auto ws         = make_synthetic_workspace(&nu0, &nu1);

    DirectDecodeAttnSramLayout attn_sram{};
    DirectDecodeRmwSramLayout  rmw_sram{};
    std::string                err;
    CHECK(DirectDecodeAttnSramLayout::build(0x1000FFFFFD000000ULL, kDirectDecodeG2TotalSramBytes, 6u, dims, attn_sram, &err),
          err.c_str());
    CHECK(DirectDecodeRmwSramLayout::build(0x1000FFFFFD000000ULL, kDirectDecodeG2TotalSramBytes, 8u, dims, rmw_sram, &err),
          err.c_str());

    // ---- 3A: Attention Chain Host-ECB Patch Parity (VA + MME delta_b) ----
    const uint64_t comm_rx = 0x0000200000100000ULL;
    const uint64_t comm_tx = 0x0000200000200000ULL;
    auto attn_ops_sent = detail_dag::build_attn_chain_ops(
        /*layer_id=*/2u, 6u, dims, cfg, attn_sram, kb, mb, layers[1], ws, comm_rx, comm_tx);

    ::ge::CompiledChainImages compiled_sent{};
    CHECK(detail_ecb::build_synthetic_chain_ecb(attn_ops_sent, compiled_sent, &err), err.c_str());

    EcbPatchTable attn_pt{};
    CHECK(detail_ecb::scan_ecb_image_for_patches(compiled_sent.tpc_img, compiled_sent.tpc_stat_chunks, 0u, 24u, true,
                                                 false, attn_pt.tpc_sites, &err), err.c_str());
    CHECK(detail_ecb::scan_ecb_image_for_patches(compiled_sent.mme_img, compiled_sent.mme_stat_chunks, 0u, 2u, true,
                                                 true, attn_pt.mme_sites, &err), err.c_str());
    CHECK(attn_pt.tpc_sites.size() == 2u, "Expected 2 TPC patch sites (win_kv in attn_glue M0, dst in dq_pcie_send M0)");
    CHECK(attn_pt.mme_sites.size() == 4u, "Expected 4 MME patch sites (qk_w256, qk_w512, pv_w256, pv_w512)");

    const uint64_t new_win_va  = 0x0000100912340000ULL;
    const uint64_t new_comp_va = 0x0000100956780000ULL;
    const uint64_t new_dst_va  = 0x0000200000900000ULL;

    EcbPatchValues attn_vals{};
    attn_vals.set_va(EcbPatchTag::kWinKvAddr, new_win_va);
    attn_vals.set_va(EcbPatchTag::kCompKvAddr, new_comp_va);
    attn_vals.set_va(EcbPatchTag::kFinDstAddr, new_dst_va);

    size_t patched_cnt = 0u;
    CHECK(attn_pt.apply(compiled_sent.tpc_img.data(), compiled_sent.tpc_img.size(),
                        compiled_sent.mme_img.data(), compiled_sent.mme_img.size(),
                        attn_vals, &patched_cnt),
          "Attention Host-ECB patch apply failed");
    CHECK(patched_cnt == attn_pt.total_sites(), "Every recorded Attention patch site must be applied");

    // Build ground-truth reference ops directly with concrete VAs & SRFs (replacing sentinels).
    auto replace_sentinels = [&](std::vector<::ge::ChainOpSpec>& ops, const EcbPatchValues& pv) {
        for (auto& op : ops) {
            if (op.engine_group == ::ge::kScalGroupTpc) {
                for (auto& t : op.tpc.tensors) {
                    const uint64_t va = static_cast<uint64_t>(t.base_addr_low) |
                                        (static_cast<uint64_t>(t.base_addr_high) << 32u);
                    EcbPatchTag tag = EcbPatchTag::kNone;
                    int64_t addend  = 0LL;
                    if (detail_ecb::match_va_sentinel(va, tag, addend) && pv.has[static_cast<size_t>(tag)]) {
                        const uint64_t nv = static_cast<uint64_t>(
                            static_cast<int64_t>(pv.va[static_cast<size_t>(tag)]) + addend);
                        t.base_addr_low  = static_cast<uint32_t>(nv & 0xFFFFFFFFULL);
                        t.base_addr_high = static_cast<uint32_t>(nv >> 32u);
                    }
                }
                for (auto& s : op.tpc.srfs) {
                    EcbPatchTag tag = EcbPatchTag::kNone;
                    if (detail_ecb::match_srf_sentinel(s, tag) && pv.has[static_cast<size_t>(tag)]) {
                        s = pv.srf[static_cast<size_t>(tag)];
                    }
                }
            } else if (op.engine_group == ::ge::kScalGroupMme) {
                auto patch_addr = [&](uint64_t& a) {
                    EcbPatchTag tag = EcbPatchTag::kNone;
                    int64_t addend  = 0LL;
                    if (detail_ecb::match_va_sentinel(a, tag, addend) && pv.has[static_cast<size_t>(tag)]) {
                        a = static_cast<uint64_t>(static_cast<int64_t>(pv.va[static_cast<size_t>(tag)]) + addend);
                    }
                };
                patch_addr(op.mme_addr_a);
                patch_addr(op.mme_addr_b);
                patch_addr(op.mme_addr_c);
                patch_addr(op.mme_addr_cout1);
            }
        }
    };

    auto attn_ops_ref = attn_ops_sent;
    replace_sentinels(attn_ops_ref, attn_vals);
    ::ge::CompiledChainImages compiled_ref{};
    CHECK(detail_ecb::build_synthetic_chain_ecb(attn_ops_ref, compiled_ref, &err), err.c_str());

    CHECK(compiled_sent.tpc_img == compiled_ref.tpc_img, "Attention patched TPC ECB must have 0 byte diffs vs fresh compile");
    CHECK(compiled_sent.mme_img == compiled_ref.mme_img, "Attention patched MME ECB must have 0 byte diffs vs fresh compile");

    // ---- 3B: 16-Expert RMW-MoE Chain Host-ECB Patch Parity (0 Byte Diffs + Latency) ----
    auto rmw_ops_sent = detail_dag::build_rmw_moe_chain_ops(
        /*k_exp=*/16u, kDirectDecodeCapSmall, kDirectDecodeMaxM8Slots, 0u, 6u,
        /*emit_final_bf16=*/true, /*use_3op=*/true, dims, rmw_sram, kb,
        &mb.moe_w13_cap8, &mb.moe_w2_cap8, ws);

    ::ge::CompiledChainImages rmw_sent{};
    CHECK(detail_ecb::build_synthetic_chain_ecb(rmw_ops_sent, rmw_sent, &err), err.c_str());

    EcbPatchTable rmw_pt{};
    CHECK(detail_ecb::scan_ecb_image_for_patches(rmw_sent.tpc_img, rmw_sent.tpc_stat_chunks, 0u, 24u, true,
                                                 false, rmw_pt.tpc_sites, &err), err.c_str());
    CHECK(rmw_pt.tpc_sites.size() > 150u, "Expected > 150 TPC VA patch sites across 16-expert RMW-MoE");

    EcbPatchValues rmw_vals{};
    rmw_vals.set_va(EcbPatchTag::kFp4Pk13Addr, layers[1].fp4_pk13_va);
    rmw_vals.set_va(EcbPatchTag::kFp4St13Addr, layers[1].fp4_st13_va);
    rmw_vals.set_va(EcbPatchTag::kFp4Cc13Addr, layers[1].fp4_cc13_va);
    rmw_vals.set_va(EcbPatchTag::kFp4Cs13Addr, layers[1].fp4_cs13_va);
    rmw_vals.set_va(EcbPatchTag::kFp4Pk2Addr, layers[1].fp4_pk2_va);
    rmw_vals.set_va(EcbPatchTag::kFp4St2Addr, layers[1].fp4_st2_va);
    rmw_vals.set_va(EcbPatchTag::kFp4Cc2Addr, layers[1].fp4_cc2_va);
    rmw_vals.set_va(EcbPatchTag::kFp4Cs2Addr, layers[1].fp4_cs2_va);
    rmw_vals.set_va(EcbPatchTag::kSharedDownScaleAddr, layers[1].shared_down_s_va);
    rmw_vals.set_va(EcbPatchTag::kRmwMetaAddr, ws.rmw_meta_cap8_va + 36ULL);
    rmw_vals.set_va(EcbPatchTag::kRmwWeightAddr, ws.rmw_w_cap8_va + 32ULL);
    rmw_vals.set_va(EcbPatchTag::kFinDstAddr, new_dst_va);

    const auto tp0 = std::chrono::steady_clock::now();
    size_t rmw_patched = 0u;
    CHECK(rmw_pt.apply(rmw_sent.tpc_img.data(), rmw_sent.tpc_img.size(), nullptr, 0u, rmw_vals, &rmw_patched),
          "RMW-MoE Host-ECB patch apply failed");
    const double rmw_patch_us =
        std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - tp0).count();
    CHECK(rmw_patched == rmw_pt.tpc_sites.size(), "Every RMW-MoE patch site must be applied");

    auto rmw_ops_ref = rmw_ops_sent;
    replace_sentinels(rmw_ops_ref, rmw_vals);
    ::ge::CompiledChainImages rmw_ref{};
    CHECK(detail_ecb::build_synthetic_chain_ecb(rmw_ops_ref, rmw_ref, &err), err.c_str());

    CHECK(rmw_sent.tpc_img == rmw_ref.tpc_img, "16-expert RMW-MoE patched TPC ECB must have 0 byte diffs");
    CHECK(rmw_sent.mme_img == rmw_ref.mme_img, "16-expert RMW-MoE MME ECB must have 0 byte diffs");

    // ---- 3C: Explicit SRF Sentinel Binary Patch Verification (0 Byte Diffs) ----
    {
        std::vector<::ge::ChainOpSpec> srf_ops = {
            detail_dag::make_tpc_op(
                kb.hc_fused_fp8,
                {dd_make_tpc_tensor_1d(ws.x_res_va, ::ge::kTpcDtBf16, 128u)},
                {make_ecb_sentinel_srf(EcbPatchTag::kKvPosSrf),
                 make_ecb_sentinel_srf(EcbPatchTag::kSeqLenSrf),
                 make_ecb_sentinel_srf(EcbPatchTag::kFinRowsSrf)},
                6u, 6u, 0u, -1),
        };
        ::ge::CompiledChainImages srf_sent{};
        CHECK(detail_ecb::build_synthetic_chain_ecb(srf_ops, srf_sent, &err), err.c_str());
        EcbPatchTable srf_pt{};
        CHECK(detail_ecb::scan_ecb_image_for_patches(srf_sent.tpc_img, srf_sent.tpc_stat_chunks, 0u, 24u, true,
                                                     false, srf_pt.tpc_sites, &err), err.c_str());
        CHECK(srf_pt.tpc_sites.size() == 3u, "Expected 3 SRF patch sites");
        EcbPatchValues sv{};
        sv.set_srf(EcbPatchTag::kKvPosSrf, 4097u);
        sv.set_srf(EcbPatchTag::kSeqLenSrf, 4098u);
        sv.set_srf(EcbPatchTag::kFinRowsSrf, (6u << 16u) | 8u);
        size_t sp_cnt = 0u;
        CHECK(srf_pt.apply(srf_sent.tpc_img.data(), srf_sent.tpc_img.size(), nullptr, 0u, sv, &sp_cnt) &&
                  sp_cnt == 3u,
              "SRF Host-ECB patch apply failed");
        auto srf_ref_ops = srf_ops;
        replace_sentinels(srf_ref_ops, sv);
        ::ge::CompiledChainImages srf_ref{};
        CHECK(detail_ecb::build_synthetic_chain_ecb(srf_ref_ops, srf_ref, &err), err.c_str());
        CHECK(srf_sent.tpc_img == srf_ref.tpc_img, "Patched SRF ECB must have 0 byte diffs");
    }

    // ---- 3D: Non-Contiguous Per-Expert .bnzw FP4 VA Host-ECB Patch Parity (0 Byte Diffs) ----
    {
        auto nc_layer = layers[1];
        nc_layer.fp4_contiguous_w13 = false;
        for (uint32_t e = 0u; e < 96u; ++e) {
            // Deliberately non-uniform, non-adjacent w1/w3/w2 addresses mimicking real .bnzw layout!
            const uint64_t b = 0x0000102000000000ULL + static_cast<uint64_t>(e) * 0x0000000001370000ULL;
            nc_layer.w1_pk_va[e] = b + 0x000000ULL;
            nc_layer.w1_st_va[e] = b + 0x600000ULL;
            nc_layer.w3_pk_va[e] = b + 0x700000ULL;
            nc_layer.w3_st_va[e] = b + 0xD00000ULL;
            nc_layer.w2_pk_va[e] = b + 0xE00000ULL;
            nc_layer.w2_st_va[e] = b + 0x1300000ULL;
        }
        auto nc_ops_sent = detail_dag::build_rmw_moe_chain_ops(
            /*k_exp=*/4u, kDirectDecodeCapSmall, kDirectDecodeMaxM8Slots, 0u, 6u,
            /*emit_final_bf16=*/true, /*use_3op=*/true, dims, rmw_sram, kb,
            &mb.moe_w13_cap8, &mb.moe_w2_cap8, ws, 0u, 0u, 0u, 0u,
            /*per_expert_va_patch=*/true, /*add_shared_in_epilogue=*/true);

        ::ge::CompiledChainImages nc_sent{};
        CHECK(detail_ecb::build_synthetic_chain_ecb(nc_ops_sent, nc_sent, &err), err.c_str());

        EcbPatchTable nc_pt{};
        CHECK(detail_ecb::scan_ecb_image_for_patches(nc_sent.tpc_img, nc_sent.tpc_stat_chunks, 0u, 24u, true,
                                                     false, nc_pt.tpc_sites, &err), err.c_str());
        size_t per_exp_sites = 0u;
        for (const auto& s : nc_pt.tpc_sites) {
            if (s.tag == EcbPatchTag::kPerExpertFp4) ++per_exp_sites;
        }
        // 4 experts * (w1_pk + w1_st + w3_pk + w3_st + w2_pk + w2_st) = 24 per-expert sites!
        CHECK(per_exp_sites == 24u, "Expected exactly 24 per-expert .bnzw FP4 VA patch sites for 4 experts");

        EcbPatchValues nc_vals{};
        nc_vals.set_per_expert_tables(nc_layer.w1_pk_va.data(), nc_layer.w1_st_va.data(),
                                      nc_layer.w3_pk_va.data(), nc_layer.w3_st_va.data(),
                                      nc_layer.w2_pk_va.data(), nc_layer.w2_st_va.data(), 96u);
        nc_vals.num_slot_eids = 4u;
        nc_vals.slot_eids[0]  = 3;
        nc_vals.slot_eids[1]  = 41;
        nc_vals.slot_eids[2]  = 72;
        nc_vals.slot_eids[3]  = 95;
        nc_vals.set_va(EcbPatchTag::kFp4Cc13Addr, nc_layer.fp4_cc13_va);
        nc_vals.set_va(EcbPatchTag::kFp4Cs13Addr, nc_layer.fp4_cs13_va);
        nc_vals.set_va(EcbPatchTag::kFp4Cc2Addr, nc_layer.fp4_cc2_va);
        nc_vals.set_va(EcbPatchTag::kFp4Cs2Addr, nc_layer.fp4_cs2_va);
        nc_vals.set_va(EcbPatchTag::kSharedDownScaleAddr, nc_layer.shared_down_s_va);
        nc_vals.set_va(EcbPatchTag::kRmwMetaAddr, ws.rmw_meta_cap8_va);
        nc_vals.set_va(EcbPatchTag::kRmwWeightAddr, ws.rmw_w_cap8_va);
        nc_vals.set_va(EcbPatchTag::kFinDstAddr, new_dst_va);

        size_t nc_patched = 0u;
        CHECK(nc_pt.apply(nc_sent.tpc_img.data(), nc_sent.tpc_img.size(), nullptr, 0u, nc_vals, &nc_patched),
              "Non-contiguous .bnzw FP4 Host-ECB patch apply failed");
        CHECK(nc_patched == nc_pt.tpc_sites.size(), "Every per-expert FP4 patch site must be applied");

        auto nc_ops_ref = nc_ops_sent;
        for (auto& op : nc_ops_ref) {
            if (op.engine_group != ::ge::kScalGroupTpc) continue;
            for (auto& t : op.tpc.tensors) {
                const uint64_t va = static_cast<uint64_t>(t.base_addr_low) |
                                    (static_cast<uint64_t>(t.base_addr_high) << 32u);
                EcbPatchTag tag = EcbPatchTag::kNone;
                int64_t addend = 0LL;
                uint8_t eslot = 0u;
                uint8_t ekind = 0u;
                if (detail_ecb::match_va_sentinel_ex(va, tag, addend, eslot, ekind)) {
                    uint64_t base_va = 0ULL;
                    if (tag == EcbPatchTag::kPerExpertFp4) {
                        CHECK(eslot < nc_vals.num_slot_eids && ekind < EcbPatchValues::kKinds,
                              "per-expert slot/kind out of range");
                        base_va = nc_vals.per_expert_vas[ekind][static_cast<uint32_t>(nc_vals.slot_eids[eslot])];
                    } else if (nc_vals.has[static_cast<size_t>(tag)]) {
                        base_va = nc_vals.va[static_cast<size_t>(tag)];
                    }
                    const uint64_t nv = static_cast<uint64_t>(static_cast<int64_t>(base_va) + addend);
                    t.base_addr_low  = static_cast<uint32_t>(nv & 0xFFFFFFFFULL);
                    t.base_addr_high = static_cast<uint32_t>(nv >> 32u);
                }
            }
        }
        ::ge::CompiledChainImages nc_ref{};
        CHECK(detail_ecb::build_synthetic_chain_ecb(nc_ops_ref, nc_ref, &err), err.c_str());
        CHECK(nc_sent.tpc_img == nc_ref.tpc_img,
              "Non-contiguous per-expert .bnzw FP4 patched TPC ECB must have 0 byte diffs");
    }

    std::printf("  [info] Host-ECB 0-diff parity OK: attn_sites=%zu, rmw16_sites=%zu (rmw16_patch=%.2f us)\n",
                attn_pt.total_sites(), rmw_pt.total_sites(), rmw_patch_us);
}

// ============================================================================
// Test 4: Zero-D2H/H2D Direct-PCIe Fast-AR 4-Thread Canonical Parity
// ============================================================================

void test_direct_pcie_fast_ar_4thread_parity() {
    auto arena = std::make_unique<DirectPcieFastArArena>();
    const uint64_t fake_dev_va = 0x0000200040000000ULL;

    // 4A: Direct canonical BF16 RTNE edge-case check (tie-to-even, -0.0, Inf, NaN, odd tail).
    constexpr size_t kEdgeN = 37u;
    std::array<std::vector<uint16_t>, 4> edge_in;
    for (size_t r = 0u; r < 4u; ++r) edge_in[r].resize(kEdgeN);
    SplitMix64 rng(0xD5741FA57A01ULL);
    for (size_t i = 0u; i < kEdgeN; ++i) {
        for (size_t r = 0u; r < 4u; ++r) edge_in[r][i] = rng.next_bf16(3.0f);
    }
    // Inject IEEE edge cases: NaN, +Inf, -0.0, tie-to-even boundary
    edge_in[0][0] = 0x7FC1u; // qNaN
    edge_in[1][1] = 0x7F80u; // +Inf
    edge_in[2][2] = 0x8000u; // -0.0
    edge_in[0][3] = 0x3F80u; // 1.0
    edge_in[1][3] = 0x3B80u; // 2^-8 (exact half-ULP tie at 1.0 + 2^-8)
    edge_in[2][3] = 0x0000u;
    edge_in[3][3] = 0x0000u;

    std::vector<uint16_t> edge_got(kEdgeN, 0u);
    direct_fast_ar_sum4_bf16_canonical(edge_in[0].data(), edge_in[1].data(),
                                       edge_in[2].data(), edge_in[3].data(),
                                       edge_got.data(), kEdgeN);
    for (size_t i = 0u; i < kEdgeN; ++i) {
        uint16_t exp = direct_f32_to_bf16_rtne(direct_bf16_to_f32(edge_in[0][i]) +
                                               direct_bf16_to_f32(edge_in[1][i]));
        exp = direct_f32_to_bf16_rtne(direct_bf16_to_f32(exp) + direct_bf16_to_f32(edge_in[2][i]));
        exp = direct_f32_to_bf16_rtne(direct_bf16_to_f32(exp) + direct_bf16_to_f32(edge_in[3][i]));
        CHECK(edge_got[i] == exp, "Canonical BF16 RTNE mismatch on edge case");
    }

    // 4B: 4-thread concurrent 80-AR stress at b=6 (30,720 BF16) and b=8 (40,960 BF16).
    const std::array<size_t, 2> test_sizes = {6u * 5120u, 8u * 5120u};
    for (size_t elems : test_sizes) {
        std::array<DirectPcieFastArHandle, 4> handles;
        for (uint32_t r = 0u; r < 4u; ++r) {
            handles[r] = DirectPcieFastArHandle::bind_arena(*arena, r, fake_dev_va);
            CHECK(handles[r].valid(), "DirectPcieFastArHandle must be valid");
        }
        // Reset sequence counters for fresh test wave
        for (uint32_t r = 0u; r < 4u; ++r) {
            arena->ready_seq[r].v.store(0ULL, std::memory_order_relaxed);
            arena->done_seq[r].v.store(0ULL, std::memory_order_relaxed);
        }
        arena->aborted.store(false, std::memory_order_relaxed);

        // Pre-populate rank partials for step 0 and verify 80 consecutive lock-free iterations.
        constexpr uint32_t kIters = 80u;
        std::vector<uint16_t> expected(elems, 0u);
        for (size_t i = 0u; i < elems; ++i) {
            for (uint32_t r = 0u; r < 4u; ++r) {
                arena->send_buf[r][i] = rng.next_bf16(2.0f);
            }
            uint16_t a = direct_f32_to_bf16_rtne(direct_bf16_to_f32(arena->send_buf[0][i]) +
                                                 direct_bf16_to_f32(arena->send_buf[1][i]));
            a = direct_f32_to_bf16_rtne(direct_bf16_to_f32(a) + direct_bf16_to_f32(arena->send_buf[2][i]));
            expected[i] = direct_f32_to_bf16_rtne(direct_bf16_to_f32(a) + direct_bf16_to_f32(arena->send_buf[3][i]));
        }

        std::atomic<uint32_t> thread_failures{0u};
        std::array<std::thread, 4> threads;
        for (uint32_t r = 0u; r < 4u; ++r) {
            threads[r] = std::thread([&, r]() {
                std::string terr;
                for (uint32_t it = 0u; it < kIters; ++it) {
                    if (!handles[r].allreduce_bf16(elems, 50000000ULL, &terr)) {
                        thread_failures.fetch_add(1u, std::memory_order_relaxed);
                        return;
                    }
                }
            });
        }
        for (auto& th : threads) th.join();
        CHECK(thread_failures.load() == 0u, "4-thread Direct-PCIe Fast-AR failed");
        for (size_t i = 0u; i < elems; ++i) {
            CHECK(arena->recv_buf[i] == expected[i], "4-thread Direct-PCIe Fast-AR 0-ULP mismatch");
        }
    }
}

// ============================================================================
// Test 5: Full 40-Layer b=6 & b=96 Op/Barrier Counts & Zero Host Breaks
// ============================================================================

void verify_chain_ops_valid(const std::vector<::ge::ChainOpSpec>& ops,
                            const DirectDecodeKernelBank& kb,
                            bool& ok_out) {
    ok_out = false;
    auto check_abi = [&](uint64_t kva, size_t nt, size_t ns) -> bool {
        if (kva == kb.hc_fused_fp8.hbm_va)      return nt == 10u && ns == 5u;
        if (kva == kb.attn_glue_bf16.hbm_va)    return nt == 13u && ns == 4u;
        if (kva == kb.dq_pcie_send_bf16.hbm_va) return nt == 8u && ns == 5u;
        if (kva == kb.mla_pv_oq_bf16.hbm_va)    return nt == 9u && ns == 2u;
        if (kva == kb.route_rmw_i32.hbm_va)     return (nt == 8u || nt == 11u) && ns == 6u;
        if (kva == kb.rmw_2op_f8.hbm_va)        return nt == 15u && ns == 7u;
        if (kva == kb.bf16_to_f8_row.hbm_va)    return nt == 4u && ns == 3u;
        if (kva == kb.hc_sinkhorn_f32.hbm_va)   return nt == 7u && ns == 5u;
        if (kva == kb.shared_mid_f8.hbm_va)     return nt == 5u && ns == 4u;
        if (kva == kb.router_f32.hbm_va)        return nt == 6u && ns == 5u;
        return false;
    };
    for (const auto& op : ops) {
        if ((op.flags & ::ge::kChainOpExplicitSobSlots) == 0u) return;
        if ((op.wait_sob_mask & ~0x00FFFFFFu) != 0u) return;
        if (op.engine_group == ::ge::kScalGroupTpc) {
            if (op.signal_after && op.signal_sob_slot >= ::ge::ChainSyncConfig::kNumTpcSobs) return;
            if (op.tpc.kernel_text_hbm_va == 0ULL || op.tpc.tensors.empty() || op.tpc.tensors.size() > 16u) return;
            if (!check_abi(op.tpc.kernel_text_hbm_va, op.tpc.tensors.size(), op.tpc.srfs.size())) return;
        } else if (op.engine_group == ::ge::kScalGroupMme) {
            if (op.signal_after && op.signal_sob_slot >= ::ge::ChainSyncConfig::kNumMmeSobs) return;
            if (op.mme_tmpl == nullptr) return;
        }
    }
    ok_out = true;
}

void test_b6_and_b96_chain_topology_and_execution() {
    const DirectDecodeDims dims{};
    DirectDecodeConfig     cfg{};
    cfg.enabled           = true;
    cfg.use_pcie_tpc_io   = true; // CPU mock explicitly tests legacy DirectPcieFastArArena path
    cfg.max_rows          = 96u;
    cfg.dual_tile_comp_kv = false; // Standard unified tile (<= 16 ops/attn on every layer)
    cfg.use_3op_rmw_moe   = true;

    const auto kb     = make_synthetic_kernel_bank();
    const auto layers = make_synthetic_layers(dims.num_layers);

    // ---- 5A: Verify b=6 (Direct-PCIe Fast-AR, 4 concurrent rank threads, 40 layers) ----
    {
        auto arena = std::make_unique<DirectPcieFastArArena>();
        const uint64_t arena_va = 0x0000200050000000ULL;
        const auto mb6 = make_synthetic_mme_bank(6u);
        // Verify proven silicon law: MME attention QK & PV strictly BF16 (BANZ_DSV41_MME_ATTN_FP8=0)
        CHECK(mb6.mla_qk_w256_bf16.key.dtype == ::ge::MmeDType::BF16, "mla_qk must be BF16");
        CHECK(mb6.mla_pv_w256_bf16.key.dtype == ::ge::MmeDType::BF16, "mla_pv must be BF16");

        std::array<std::unique_ptr<DirectDecodeEngine>, 4> engines;
        std::array<volatile uint32_t, 4> n_used_box = {0u, 0u, 0u, 0u};
        std::array<volatile uint32_t, 4> n_used_c32 = {0u, 0u, 0u, 0u};
        std::array<uint32_t, 4> layer_seq           = {0u, 0u, 0u, 0u};

        for (uint32_t r = 0u; r < 4u; ++r) {
            engines[r] = std::make_unique<DirectDecodeEngine>();
            const auto ws = make_synthetic_workspace(&n_used_box[r], &n_used_c32[r]);
            const auto far = DirectPcieFastArHandle::bind_arena(*arena, r, arena_va);
            // Simulate async TPC0 `banz_dsv4_dec_route_rmw_i32` writing `n_used` directly over PCIe on ffn_prep launch!
            // Mix n_used = 0 (zero-expert fallback), 1, 14 (typical b=6), and 28 (multi-chunk 22+6)!
            auto on_launch = [&, r](const ::ge::PreparedChain& ch, std::string*) -> bool {
                // `ffn_prep` has 11 ops (`tpc_op_count == 7` and `mme_op_count == 4`), 8 without the shared expert
                if (is_ffn_prep_chain(ch)) {
                    const uint32_t li = layer_seq[r]++;
                    uint32_t nu = 14u;
                    if (li == 0u) nu = 0u;
                    else if (li == 1u) nu = 1u;
                    else if (li == 2u) nu = 28u;
                    __atomic_store_n(&n_used_box[r], nu, __ATOMIC_RELEASE);
                }
                return true;
            };
            auto backend = DirectDecodeBackend::make_cpu_mock(on_launch);
            std::string err;
            CHECK(engines[r]->init(cfg, dims, backend, kb, mb6, layers, ws, far, {}, {6u}, &err, r),
                  ("b=6 init failed: " + err).c_str());

            // Verify op/barrier counts & exact kernel ABIs on every layer of b=6!
            const DirectDecodeBucketState* bs = engines[r]->bucket_state(6u);
            CHECK(bs != nullptr && bs->ready, "b=6 bucket must be ready");
            for (uint32_t li = 0u; li < dims.num_layers; ++li) {
                CHECK(bs->attn_chains[li].op_count <= kDirectDecodeMaxAttnOpsStandard,
                      "b=6 attn chain exceeded 16 ops");
                CHECK(bs->attn_chains[li].op_count >= 14u, "b=6 attn chain expected >= 14 ops");
                CHECK(bs->attn_chains[li].barrier_count > 0u, "b=6 attn chain must have hardware SOB barriers");
                const auto raw_ops = detail_dag::build_attn_chain_ops(
                    li, 6u, dims, cfg, bs->attn_sram, kb, mb6, layers[li], ws, far.recv_dev_va, far.send_dev_va);
                bool valid_ops = false;
                verify_chain_ops_valid(raw_ops, kb, valid_ops);
                CHECK(valid_ops, "b=6 attn ChainOpSpec explicit SOB slots or kernel ABI invalid");

                const auto prep_ops = detail_dag::build_ffn_prep_chain_ops(
                    li, 6u, r, dims, cfg, bs->attn_sram, kb, mb6, layers[li], ws, far.recv_dev_va);
                verify_chain_ops_valid(prep_ops, kb, valid_ops);
                CHECK(valid_ops, "b=6 ffn_prep ChainOpSpec explicit SOB slots or kernel ABI invalid");
            }
            const auto rmw_ops = detail_dag::build_rmw_moe_chain_ops(
                4u, kDirectDecodeCapSmall, kDirectDecodeMaxM8Slots, 0u, 6u,
                true, true, dims, bs->rmw_sram, kb, &mb6.moe_w13_cap8, &mb6.moe_w2_cap8, ws);
            bool valid_rmw = false;
            verify_chain_ops_valid(rmw_ops, kb, valid_rmw);
            CHECK(valid_rmw, "b=6 rmw_moe ChainOpSpec explicit SOB slots or kernel ABI invalid");
        }

        // Verify Rank 0 adds shared expert (flags & 32 == sh_rescale) while Ranks 1..3 skip it (flags & 16 == skip_shared)
        {
            const auto* bs0 = engines[0]->bucket_state(6u);
            const auto r0_ops = detail_dag::build_rmw_moe_chain_ops(
                2u, kDirectDecodeCapSmall, kDirectDecodeMaxM8Slots, 0u, 6u,
                true, true, dims, bs0->rmw_sram, kb, &mb6.moe_w13_cap8, &mb6.moe_w2_cap8,
                engines[0]->workspace(), 0u, 0u, 0u, 0u, false, /*add_shared_in_epilogue=*/true);
            const auto r1_ops = detail_dag::build_rmw_moe_chain_ops(
                2u, kDirectDecodeCapSmall, kDirectDecodeMaxM8Slots, 0u, 6u,
                true, true, dims, bs0->rmw_sram, kb, &mb6.moe_w13_cap8, &mb6.moe_w2_cap8,
                engines[0]->workspace(), 0u, 0u, 0u, 0u, false, /*add_shared_in_epilogue=*/false);
            CHECK((r0_ops.back().tpc.srfs[6] & 32u) != 0u && (r0_ops.back().tpc.srfs[6] & 16u) == 0u,
                  "Rank 0 RMW-MoE epilogue must set sh_rescale (32) and not skip_shared (16)");
            CHECK((r1_ops.back().tpc.srfs[6] & 16u) != 0u && (r1_ops.back().tpc.srfs[6] & 32u) == 0u,
                  "Rank 1..3 RMW-MoE epilogue must set skip_shared (16) and not sh_rescale (32)");
            // Also test sync_kernel_epoch propagation
            engines[0]->sync_kernel_epoch(77ULL);
            CHECK(engines[0]->bucket_state(6u)->attn_chains[0].prepared.kernel_epoch == 77ULL &&
                      engines[0]->bucket_state(6u)->ffn_prep_chains[0].prepared.kernel_epoch == 77ULL &&
                      engines[0]->bucket_state(6u)->rmw_cap8_final[1].prepared.kernel_epoch == 77ULL,
                  "sync_kernel_epoch must update all staged PreparedChains");
        }

        // Execute full 40-layer step across all 4 ranks concurrently (verifying Engram/KV-source/Target-Tap hooks)!
        std::array<DirectDecodeStepStats, 4> stats{};
        std::atomic<uint32_t> fails{0u};
        std::array<std::thread, 4> threads;
        for (uint32_t r = 0u; r < 4u; ++r) {
            threads[r] = std::thread([&, r]() {
                DirectDecodeStepRequest req{};
                req.bucket_rows            = 6u;
                req.active_rows            = 6u;
                req.world_size             = 4u;
                req.rank                   = r;
                req.kv_pos                 = 512u;
                req.seq_len                = 513u;
                req.kv_ring                = 128u;
                req.require_full_step_hooks = true;
                req.has_engram             = true;
                req.has_kv_sources         = true;
                req.has_target_taps        = true;
                req.hooks.before_layers_fn   = [](std::string*) { return true; };
                req.hooks.kv_source_layer_fn = [](uint32_t, std::string*) { return true; };
                req.hooks.engram_layer_fn    = [](uint32_t, std::string*) { return true; };
                req.hooks.target_tap_fn      = [](uint32_t, std::string*) { return true; };
                req.hooks.after_layers_fn    = [](std::string*) { return true; };
                std::string terr;
                if (!engines[r]->try_step(req, &stats[r], &terr)) {
                    std::fprintf(stderr, "b=6 rank %u try_step failed: %s\n", r, terr.c_str());
                    fails.fetch_add(1u, std::memory_order_relaxed);
                }
            });
        }
        for (auto& th : threads) th.join();
        CHECK(fails.load() == 0u, "b=6 4-rank 40-layer direct decode step failed");
        CHECK(stats[0].layers_executed == 40u, "b=6 must execute all 40 layers");
        CHECK(stats[0].attn_chains_run == 40u, "b=6 must run 40 unbroken attn chains");
        CHECK(stats[0].ffn_prep_chains_run == 40u, "b=6 must run 40 unbroken ffn_prep chains");
        CHECK(stats[0].rmw_moe_chains_run == 41u, "b=6 must run 41 RMW-MoE chains (L2 chunked 22+6, L0 zero-send)");
        CHECK(stats[0].fast_ar_calls == 80u, "b=6 must run 80 Direct-PCIe Fast-AR calls");
        CHECK(stats[0].roce_ksob_calls == 0u, "b=6 must run 0 RoCE calls");
        CHECK(stats[0].engram_hooks_run == 2u, "b=6 must run Engram hooks on L1 & L14");
        CHECK(stats[0].kv_source_hooks_run == 4u, "b=6 must run KV-source hooks on L2, L8, L14, L20");
        CHECK(stats[0].target_tap_hooks_run == 3u, "b=6 must run MTP target tap hooks on L37, L38, L39");
        CHECK(stats[0].host_breaks_in_attn == 0u, "b=6 must have 0 host breaks inside attention");
        CHECK(stats[0].host_breaks_in_moe == 0u, "b=6 must have 0 host breaks inside MoE");
        std::printf("  [info] b=6 40L OK: attn_ops=%u, fast_ar=%u, attn_patch=%.2f us/L, moe_patch=%.2f us/L\n",
                    engines[0]->bucket_state(6u)->attn_chains[0].op_count,
                    stats[0].fast_ar_calls,
                    stats[0].attn_patch_us / 40.0,
                    stats[0].moe_patch_us / 40.0);
    }

    // ---- 5B: Verify b=96 (900G RoceKsobCollective + 2-tier cap=8/cap=32 RMW-MoE, 40 layers) ----
    {
        const auto mb96 = make_synthetic_mme_bank(96u);
        volatile uint32_t n_used_c8 = 0u, n_used_c32 = 0u;
        const auto ws = make_synthetic_workspace(&n_used_c8, &n_used_c32);
        uint32_t roce_calls = 0u;
        auto roce_cb = [&](uint64_t src_va, uint64_t dst_va, size_t elems, std::string*) -> bool {
            if (src_va != ws.comm_tx_hbm_va || dst_va != ws.comm_rx_hbm_va || elems != 96u * 5120u) {
                return false;
            }
            ++roce_calls;
            return true;
        };
        auto on_launch = [&](const ::ge::PreparedChain& ch, std::string*) -> bool {
            if (is_ffn_prep_chain(ch)) {
                // 2-tier routing: 18 light experts (cap=8) + 4 heavy experts (cap=32)!
                __atomic_store_n(&g_route_abi_word, kDirectDecodeRouteAbiTwoTier, __ATOMIC_RELEASE);
                __atomic_store_n(&n_used_c32, 4u, __ATOMIC_RELEASE);
                __atomic_store_n(&n_used_c8, 18u, __ATOMIC_RELEASE);
            }
            return true;
        };
        auto backend = DirectDecodeBackend::make_cpu_mock(on_launch);
        DirectDecodeEngine eng;
        std::string err;
        CHECK(eng.init(cfg, dims, backend, kb, mb96, layers, ws, {}, roce_cb, {96u}, &err),
              ("b=96 init failed: " + err).c_str());

        const DirectDecodeBucketState* bs = eng.bucket_state(96u);
        CHECK(bs != nullptr && bs->ready, "b=96 bucket must be ready");
        CHECK(bs->rmw_cap32_final.size() == kDirectDecodeMaxExactKLarge + 1u,
              "b=96 must pre-compile cap=32 second tier chains");
        for (uint32_t li = 0u; li < dims.num_layers; ++li) {
            CHECK(bs->attn_chains[li].op_count <= kDirectDecodeMaxAttnOpsStandard,
                  "b=96 attn chain exceeded 16 ops");
        }

        DirectDecodeStepRequest req{};
        req.bucket_rows = 96u;
        req.active_rows = 96u;
        req.world_size  = 4u;
        req.rank        = 0u;
        req.kv_pos      = 2048u;
        req.seq_len     = 2049u;
        req.kv_ring     = 176u;
        DirectDecodeStepStats stats{};
        CHECK(eng.try_step(req, &stats, &err), ("b=96 try_step failed: " + err).c_str());
        CHECK(stats.layers_executed == 40u, "b=96 must execute all 40 layers");
        CHECK(stats.attn_chains_run == 40u, "b=96 must run 40 unbroken attn chains");
        CHECK(stats.ffn_prep_chains_run == 40u, "b=96 must run 40 unbroken ffn_prep chains");
        CHECK(stats.rmw_moe_chains_run == 80u, "b=96 2-tier (18 cap8 + 4 cap32) must run 2 chains/layer = 80");
        CHECK(stats.fast_ar_calls == 0u, "b=96 must run 0 Fast-AR calls");
        CHECK(stats.roce_ksob_calls == 80u && roce_calls == 80u, "b=96 must run 80 RoceKsob calls");
        CHECK(stats.host_breaks_in_attn == 0u && stats.host_breaks_in_moe == 0u,
              "b=96 must have 0 host breaks inside attn/MoE");
        std::printf("  [info] b=96 40L OK: attn_ops=%u, roce_ksob=%u, rmw_chains=%u (2-tier cap8+cap32)\n",
                    bs->attn_chains[0].op_count, stats.roce_ksob_calls, stats.rmw_moe_chains_run);
    }

    // ---- 5C: Non-Contiguous .bnzw 40-Layer Execution (reading local_eid from PCIe host_rmw_meta_cap8_ptr) ----
    {
        auto nc_layers = make_synthetic_layers(dims.num_layers);
        for (uint32_t li = 0u; li < dims.num_layers; ++li) {
            nc_layers[li].fp4_contiguous_w13 = false;
            for (uint32_t e = 0u; e < 96u; ++e) {
                const uint64_t b = 0x0000105000000000ULL +
                                   (static_cast<uint64_t>(li) * 100ULL + static_cast<uint64_t>(e)) * 0x0000000001100000ULL;
                nc_layers[li].w1_pk_va[e] = b + 0x000000ULL;
                nc_layers[li].w1_st_va[e] = b + 0x500000ULL;
                nc_layers[li].w3_pk_va[e] = b + 0x600000ULL;
                nc_layers[li].w3_st_va[e] = b + 0xB00000ULL;
                nc_layers[li].w2_pk_va[e] = b + 0xC00000ULL;
                nc_layers[li].w2_st_va[e] = b + 0x1080000ULL;
            }
        }
        auto arena = std::make_unique<DirectPcieFastArArena>();
        const auto mb6 = make_synthetic_mme_bank(6u);
        volatile uint32_t nu_c8 = 0u, nu_c32 = 0u;
        std::array<volatile int32_t, 96u * 9u> host_meta_c8{};
        auto ws = make_synthetic_workspace(&nu_c8, &nu_c32);
        ws.host_rmw_meta_cap8_ptr = host_meta_c8.data();
        const auto far = DirectPcieFastArHandle::bind_arena(*arena, 0u, 0x0000200070000000ULL);
        auto on_launch = [&](const ::ge::PreparedChain& ch, std::string*) -> bool {
            if (is_ffn_prep_chain(ch)) {
                for (uint32_t s = 0u; s < 6u; ++s) {
                    host_meta_c8[s * 9u] = static_cast<int32_t>((s * 13u + 5u) % 96u);
                }
                __atomic_store_n(&nu_c8, 6u, __ATOMIC_RELEASE);
            }
            return true;
        };
        auto backend = DirectDecodeBackend::make_cpu_mock(on_launch);
        DirectDecodeEngine eng;
        std::string err;
        CHECK(eng.init(cfg, dims, backend, kb, mb6, nc_layers, ws, far, {}, {6u}, &err, 0u),
              ("non-contiguous .bnzw init failed: " + err).c_str());
        CHECK(eng.bucket_state(6u)->use_per_expert_fp4, "Expected use_per_expert_fp4 == true for non-contiguous .bnzw");
        // Single-rank mock: pre-mark other 3 ranks' barriers so allreduce_bf16 completes cleanly.
        DirectDecodeStepRequest req{};
        req.bucket_rows      = 6u;
        req.active_rows      = 6u;
        req.world_size       = 4u;
        req.rank             = 0u;
        req.profile_timing   = true;
        req.has_index_sources = true;
        req.hooks.before_layers_fn   = [](std::string*) { return true; };
        req.hooks.engram_layer_fn    = [](uint32_t, std::string*) { return true; };
        req.hooks.kv_source_layer_fn = [](uint32_t, std::string*) { return true; };
        req.hooks.target_tap_fn      = [](uint32_t, std::string*) { return true; };
        req.hooks.after_layers_fn    = [](std::string*) { return true; };
        std::atomic<bool> stop_peers{false};
        std::array<std::thread, 3> peers;
        for (uint32_t pr = 1u; pr < 4u; ++pr) {
            peers[pr - 1u] = std::thread([&, pr]() {
                auto ph = DirectPcieFastArHandle::bind_arena(*arena, pr, 0x0000200070000000ULL);
                std::string perr;
                for (uint32_t ar = 0u; ar < 80u; ++ar) {
                    if (!ph.allreduce_bf16(6u * 5120u, 50000000ULL, &perr)) break;
                }
            });
        }
        DirectDecodeStepStats nc_stats{};
        const bool nc_ok = eng.try_step(req, &nc_stats, &err);
        stop_peers.store(true);
        for (auto& p : peers) p.join();
        CHECK(nc_ok, ("non-contiguous .bnzw 40L try_step failed: " + err).c_str());
        CHECK(nc_stats.layers_executed == 40u && nc_stats.kv_source_hooks_run == 8u &&
                  nc_stats.engram_hooks_run == 2u && nc_stats.target_tap_hooks_run == 3u,
              "non-contiguous .bnzw 40L hook counts mismatch (expected 8 index-source, 2 engram, 3 tap)");
    }
}

// ============================================================================
// Test 6: Fail-Closed Fallbacks (Disabled, Unsupported Buckets, MTP, Tree Meta)
// ============================================================================

void test_fail_closed_fallbacks() {
    const DirectDecodeDims dims{};
    const auto kb     = make_synthetic_kernel_bank();
    const auto mb     = make_synthetic_mme_bank(6u);
    const auto layers = make_synthetic_layers(dims.num_layers);
    volatile uint32_t nu0 = 0u, nu1 = 0u;
    const auto ws     = make_synthetic_workspace(&nu0, &nu1);
    auto arena        = std::make_unique<DirectPcieFastArArena>();
    const auto far    = DirectPcieFastArHandle::bind_arena(*arena, 0u, 0x0000200060000000ULL);
    auto backend      = DirectDecodeBackend::make_cpu_mock();

    // 6A: Disabled by config -> init succeeds as inactive, try_step cleanly declines (false + empty err).
    {
        DirectDecodeConfig off_cfg{};
        off_cfg.enabled = false;
        DirectDecodeEngine eng;
        std::string err;
        CHECK(eng.init(off_cfg, dims, backend, kb, mb, layers, ws, far, {}, {6u}, &err),
              "Disabled init must succeed cleanly");
        CHECK(!eng.ready(), "Disabled engine must report ready() == false");
        DirectDecodeStepRequest req{};
        req.bucket_rows = 6u;
        req.active_rows = 6u;
        CHECK(!eng.try_step(req, nullptr, &err) && err.empty(),
              "Disabled try_step must cleanly decline with empty err");
    }

    // 6B: Missing kernel ELF -> init fails closed cleanly.
    {
        DirectDecodeConfig on_cfg{};
        on_cfg.enabled = true;
        auto bad_kb = kb;
        bad_kb.rmw_2op_f8.hbm_va = 0ULL;
        DirectDecodeEngine eng;
        std::string err;
        CHECK(!eng.init(on_cfg, dims, backend, bad_kb, mb, layers, ws, far, {}, {6u}, &err),
              "Missing rmw_2op_f8 kernel must fail closed");
        CHECK(!eng.ready(), "Failed init must leave ready() == false");
    }

    // 6C: Active engine cleanly declines unsupported buckets, MTP, tree_meta, custom_rope, world != 4.
    {
        DirectDecodeConfig on_cfg{};
        on_cfg.enabled         = true;
        on_cfg.use_pcie_tpc_io = true; // CPU mock passes legacy far without roce_cb
        on_cfg.max_rows        = 48u;
        DirectDecodeEngine eng;
        std::string err;
        CHECK(eng.init(on_cfg, dims, backend, kb, mb, layers, ws, far, {}, {6u}, &err), err.c_str());

        auto check_declines = [&](DirectDecodeStepRequest req, const char* label) {
            std::string rerr;
            CHECK(!eng.try_step(req, nullptr, &rerr) && rerr.empty(), label);
        };
        DirectDecodeStepRequest base{};
        base.bucket_rows = 6u;
        base.active_rows = 6u;

        auto r1 = base; r1.bucket_rows = 1u; r1.active_rows = 1u;
        check_declines(r1, "rows=1 must decline");
        auto r2 = base; r2.bucket_rows = 16u; r2.active_rows = 16u;
        check_declines(r2, "rows=16 must decline");
        auto r3 = base; r3.bucket_rows = 64u; r3.active_rows = 64u;
        check_declines(r3, "rows=64 (> max_rows=48) must decline");
        auto r4 = base; r4.has_tree_meta = true;
        check_declines(r4, "tree_meta step without paged_attn must decline");
        auto r5 = base; r5.has_custom_rope_pos = true;
        CHECK(eng.can_handle_request(r5), "custom_rope_pos step with distinct kv_pos_va must be accepted");
        {
            auto ws_aliased = ws;
            ws_aliased.kv_pos_va = ws_aliased.rope_pos_va;
            DirectDecodeEngine eng_aliased;
            std::string aerr;
            CHECK(eng_aliased.init(on_cfg, dims, backend, kb, mb, layers, ws_aliased, far, {}, {6u}, &aerr),
                  aerr.c_str());
            CHECK(!eng_aliased.can_handle_request(r5),
                  "custom_rope_pos step with aliased kv_pos_va must fail closed");
        }
        auto r6 = base; r6.is_mtp_graph = true;
        check_declines(r6, "MTP graph step must decline");
        auto r7 = base; r7.world_size = 2u;
        check_declines(r7, "world_size != 4 must decline");
        auto r8 = base; r8.active_rows = 0u;
        check_declines(r8, "active_rows == 0 must decline");
        auto r9 = base; r9.active_rows = 7u;
        check_declines(r9, "active_rows > bucket_rows must decline");
        auto r10 = base; r10.require_full_step_hooks = true;
        check_declines(r10, "require_full_step_hooks without live callbacks must fail closed");
    }
}

// ============================================================================
// Test 7: mHC Pre-Mix Pairing + Per-32 act_quant Match the StepExecutor Routes
// ============================================================================

uint64_t tensor_va(const ::ge::BlockTpcTensor& t) {
    return (static_cast<uint64_t>(t.base_addr_high) << 32u) | static_cast<uint64_t>(t.base_addr_low);
}

// Index of the first TPC op of `kernel_va` (with SRF 0 == `mode` when `match_mode`); ops.size() when absent.
size_t find_tpc_op(const std::vector<::ge::ChainOpSpec>& ops, uint64_t kernel_va, bool match_mode, uint32_t mode) {
    for (size_t i = 0u; i < ops.size(); ++i) {
        const auto& op = ops[i];
        if (op.engine_group != ::ge::kScalGroupTpc || op.tpc.kernel_text_hbm_va != kernel_va) continue;
        if (!match_mode || (!op.tpc.srfs.empty() && op.tpc.srfs[0] == mode)) return i;
    }
    return ops.size();
}

// Index of the first MME op reading operand A at `addr_a`; ops.size() when absent.
size_t find_mme_op(const std::vector<::ge::ChainOpSpec>& ops, uint64_t addr_a) {
    for (size_t i = 0u; i < ops.size(); ++i) {
        if (ops[i].engine_group == ::ge::kScalGroupMme && ops[i].mme_addr_a == addr_a) return i;
    }
    return ops.size();
}

// The StepExecutor routes (activation_routes_dsv41.cpp): the attention collapse reads `prev.ffn_pre`, the FFN
// collapse reads this block's `attn_pre`, and every FP8 linear reads the per-32 UE8M0 fake-quantized stage input.
void test_mhc_pre_pairing_and_stage_input_q32() {
    const DirectDecodeDims dims{};
    DirectDecodeConfig     cfg{};
    cfg.enabled = true;
    auto kb     = make_synthetic_kernel_bank();
    kb.kv_prep_fused_bf16.hbm_va = 0x0000100020F00000ULL;
    const auto mb     = make_synthetic_mme_bank(6u);
    const auto layers = make_synthetic_layers(dims.num_layers);
    volatile uint32_t nu0 = 0u, nu1 = 0u;
    const auto ws = make_synthetic_workspace(&nu0, &nu1);
    DirectDecodeAttnSramLayout S{};
    std::string err;
    CHECK(DirectDecodeAttnSramLayout::build(0x1000FFFFFD000000ULL, kDirectDecodeG2TotalSramBytes, 6u, dims, S, &err),
          err.c_str());
    const uint64_t rx_va = ws.comm_rx_hbm_va, tx_va = ws.comm_tx_hbm_va;

    // ---- 7A: ffn_prep collapses with the attention pre and hands its own Sinkhorn pre forward ----
    {
        const auto ops = detail_dag::build_ffn_prep_chain_ops(5u, 6u, 0u, dims, cfg, S, kb, mb, layers[5], ws, rx_va);
        const size_t i_post = find_tpc_op(ops, kb.hc_fused_fp8.hbm_va, true, 0u);
        const size_t i_pre  = find_tpc_op(ops, kb.hc_fused_fp8.hbm_va, true, 1u);
        const size_t i_sink = find_tpc_op(ops, kb.hc_sinkhorn_f32.hbm_va, false, 0u);
        const size_t i_q32  = find_tpc_op(ops, kb.bf16_to_f8_row.hbm_va, true, 3u);
        const size_t i_up   = find_mme_op(ops, ws.ffn_x_fp8_va);
        CHECK(i_post < ops.size() && i_pre < ops.size() && i_sink < ops.size(), "ffn_prep must keep post, pre, Sinkhorn");
        CHECK(tensor_va(ops[i_pre].tpc.tensors[4]) == ws.attn_hc_pre_va,
              "FFN collapse must read this block's attention Sinkhorn pre");
        CHECK(tensor_va(ops[i_sink].tpc.tensors[4]) == ws.pre_mix_va,
              "FFN Sinkhorn pre must land in pre_mix_va (next attention collapse and final_norm)");
        CHECK(ops[i_pre].wait_sob_mask == detail_dag::tpc_sob_bit(ops[i_post].signal_sob_slot),
              "FFN collapse must wait on the post scatter only, not on its own Sinkhorn");
        CHECK(i_sink > i_pre && i_sink + 1u == ops.size() - 1u &&
                  ops.back().tpc.kernel_text_hbm_va == kb.route_rmw_i32.hbm_va,
              "FFN Sinkhorn must sit directly before the final route_rmw_i32 op");
        CHECK(i_q32 < ops.size() && i_up < ops.size(), "ffn_prep must fake-quantize ffn_in before shared_up");
        CHECK(tensor_va(ops[i_q32].tpc.tensors[0]) == S.x_norm &&
                  tensor_va(ops[i_q32].tpc.tensors[1]) == ws.ffn_x_fp8_va &&
                  tensor_va(ops[i_q32].tpc.tensors[2]) == ws.ffn_x_scale_va,
              "ffn_in act_quant must read x_norm and write ffn_x_fp8 + ffn_x_scale");
        CHECK(ops[i_up].wait_sob_mask == detail_dag::tpc_sob_bit(ops[i_q32].signal_sob_slot),
              "shared_up must wait on the ffn_in act_quant op");
    }

    // ---- 7B: paged attention collapses with the pre handed in by the block before ----
    DirectDecodePagedAttnLayer pa{};
    pa.mla_attn.kernel_text_hbm_va = 0x0000100020E00000ULL;
    pa.mla_attn.tensors.resize(11u);
    std::vector<::ge::ChainOpSpec> pre_ops, post_ops;
    {
        detail_dag::build_paged_attn_chain_ops(5u, 6u, dims, cfg, S, kb, mb, layers[5], ws, pa, rx_va, tx_va,
                                               pre_ops, post_ops);
        const size_t i_post = find_tpc_op(pre_ops, kb.hc_fused_fp8.hbm_va, true, 0u);
        const size_t i_pre  = find_tpc_op(pre_ops, kb.hc_fused_fp8.hbm_va, true, 1u);
        const size_t i_sink = find_tpc_op(pre_ops, kb.hc_sinkhorn_f32.hbm_va, false, 0u);
        const size_t i_q32  = find_tpc_op(pre_ops, kb.bf16_to_f8_row.hbm_va, true, 3u);
        const size_t i_qkv  = find_mme_op(pre_ops, S.x_fp8);
        CHECK(post_ops.empty() && i_post < pre_ops.size() && i_pre < pre_ops.size() && i_sink < pre_ops.size(),
              "unsplit paged attention must keep post, pre, Sinkhorn in one chain");
        CHECK(tensor_va(pre_ops[i_pre].tpc.tensors[4]) == ws.pre_mix_va,
              "attention collapse must read the pre handed in by the block before");
        CHECK(tensor_va(pre_ops[i_sink].tpc.tensors[4]) == ws.attn_hc_pre_va,
              "attention Sinkhorn pre must land in attn_hc_pre_va (this block's FFN collapse)");
        CHECK(pre_ops[i_pre].wait_sob_mask == detail_dag::tpc_sob_bit(pre_ops[i_post].signal_sob_slot),
              "attention collapse must wait on the post scatter only, not on its own Sinkhorn");
        CHECK(i_sink + 2u == pre_ops.size(), "attention Sinkhorn must sit directly before the final send op");
        CHECK(i_q32 < pre_ops.size() && i_qkv < pre_ops.size(), "paged attention must fake-quantize attn_in");
        CHECK(tensor_va(pre_ops[i_q32].tpc.tensors[0]) == S.x_norm &&
                  tensor_va(pre_ops[i_q32].tpc.tensors[1]) == S.x_fp8 &&
                  tensor_va(pre_ops[i_q32].tpc.tensors[2]) == S.x_scale,
              "attn_in act_quant must read x_norm and write x_fp8 + x_scale");
        CHECK(pre_ops[i_qkv].wait_sob_mask == detail_dag::tpc_sob_bit(pre_ops[i_q32].signal_sob_slot),
              "qkv_a must wait on the attn_in act_quant op");
    }

    // ---- 7C: split (index-source) layers run the Sinkhorn in the post chain with no cross-chain SOB wait ----
    {
        pa.split_for_idx = true;
        pa.attn_in_va    = 0x0000100900000000ULL;
        detail_dag::build_paged_attn_chain_ops(8u, 6u, dims, cfg, S, kb, mb, layers[8], ws, pa, rx_va, tx_va,
                                               pre_ops, post_ops);
        const size_t i_sink = find_tpc_op(post_ops, kb.hc_sinkhorn_f32.hbm_va, false, 0u);
        const size_t i_q32  = find_tpc_op(pre_ops, kb.bf16_to_f8_row.hbm_va, true, 3u);
        CHECK(find_tpc_op(pre_ops, kb.hc_sinkhorn_f32.hbm_va, false, 0u) == pre_ops.size() && i_sink < post_ops.size(),
              "split layers must run the attention Sinkhorn in the post chain");
        CHECK(post_ops[i_sink].wait_sob_mask == 0u, "post-chain Sinkhorn must not wait on a pre-chain SOB");
        CHECK(i_q32 < pre_ops.size() && tensor_va(pre_ops[i_q32].tpc.tensors[0]) == pa.attn_in_va,
              "split layers must fake-quantize the HBM attn_in rows");
    }

    // ---- 7D: the standard attention chain feeds qkv_a from the fake-quantized stage input too ----
    {
        const auto ops = detail_dag::build_attn_chain_ops(5u, 6u, dims, cfg, S, kb, mb, layers[5], ws, rx_va, tx_va);
        const size_t i_q32 = find_tpc_op(ops, kb.bf16_to_f8_row.hbm_va, true, 3u);
        const size_t i_qkv = find_mme_op(ops, S.x_fp8);
        CHECK(i_q32 < ops.size() && i_qkv < ops.size() && tensor_va(ops[i_q32].tpc.tensors[0]) == S.x_norm &&
                  ops[i_qkv].wait_sob_mask == detail_dag::tpc_sob_bit(ops[i_q32].signal_sob_slot),
              "standard attention must fake-quantize attn_in before qkv_a");
    }
}

// ============================================================================
// Test 8: Lossless 2-Tier Route Binding (cap=8 Tier A + cap=32 Tier B)
// ============================================================================

void test_two_tier_route_binding() {
    const DirectDecodeDims dims{};
    DirectDecodeConfig     cfg{};
    cfg.enabled = true;
    const auto kb     = make_synthetic_kernel_bank();
    const auto layers = make_synthetic_layers(dims.num_layers);
    volatile uint32_t nu0 = 0u, nu1 = 0u;
    const auto ws = make_synthetic_workspace(&nu0, &nu1);
    DirectDecodeAttnSramLayout S{};
    std::string err;
    CHECK(DirectDecodeAttnSramLayout::build(0x1000FFFFFD000000ULL, kDirectDecodeG2TotalSramBytes, 48u, dims, S, &err),
          err.c_str());

    // The proven b <= 8 route op stays the 8-tensor single cap=8 tier (flags 1|2|4), bit for bit.
    {
        const auto mb  = make_synthetic_mme_bank(6u);
        const auto ops = detail_dag::build_ffn_prep_chain_ops(3u, 6u, 1u, dims, cfg, S, kb, mb, layers[3], ws,
                                                              ws.comm_rx_hbm_va, /*write_host_n_used_pcie=*/false);
        const auto& route = ops.back();
        CHECK(route.tpc.kernel_text_hbm_va == kb.route_rmw_i32.hbm_va && route.tpc.tensors.size() == 8u,
              "single-tier route op must keep 8 tensors");
        CHECK(route.tpc.srfs[5] == 7u, "single-tier route flags must stay CHECK_POS | STRIDED_EP | LAYOUT_2D");
        CHECK(tensor_va(route.tpc.tensors[3]) == ws.rmw_meta_cap8_va &&
                  tensor_va(route.tpc.tensors[4]) == ws.rmw_meta_cap8_va + 4ULL &&
                  tensor_va(route.tpc.tensors[5]) == ws.rmw_w_cap8_va &&
                  route.tpc.tensors[4].dim_0_size == 8u && route.tpc.tensors[4].dim_1_stride == 9u,
              "single-tier route must alias the cap=8 [9, 96] table");
        CHECK(tensor_va(route.tpc.tensors[6]) == ws.dev_route_meta_va && route.tpc.tensors[6].dim_0_size == 1u &&
                  route.tpc.tensors[7].dim_0_size == 2u,
              "HBM-only route must publish to dev_route_meta, never to a PCIe host VA");
    }

    // b >= 24: tier A = cap=8 table, tier B = cap=32 table on tensors 8..10, flag 64, both counts published.
    {
        const auto mb  = make_synthetic_mme_bank(48u);
        const auto ops = detail_dag::build_ffn_prep_chain_ops(3u, 48u, 2u, dims, cfg, S, kb, mb, layers[3], ws,
                                                              ws.comm_rx_hbm_va, /*write_host_n_used_pcie=*/false,
                                                              /*two_tier_route=*/true);
        const auto& route = ops.back();
        CHECK(route.tpc.tensors.size() == 11u && route.tpc.srfs.size() == 6u, "2-tier route op must bind 11 tensors");
        CHECK(route.tpc.srfs[5] == (7u | kDirectDecodeRouteFlagTwoTier), "2-tier route must set ROUTE_FLAG_TWO_TIER");
        CHECK(route.tpc.srfs[0] == 48u && route.tpc.srfs[3] == 2u && route.tpc.srfs[4] == dims.world_size,
              "2-tier route SRFs must carry rows, rank, world");
        CHECK(tensor_va(route.tpc.tensors[3]) == ws.rmw_meta_cap8_va && route.tpc.tensors[4].dim_0_size == 8u,
              "tier A must stay the cap=8 table");
        CHECK(tensor_va(route.tpc.tensors[8]) == ws.rmw_meta_cap32_va &&
                  tensor_va(route.tpc.tensors[9]) == ws.rmw_meta_cap32_va + 4ULL &&
                  tensor_va(route.tpc.tensors[10]) == ws.rmw_w_cap32_va,
              "tier B must alias the cap=32 table");
        CHECK(route.tpc.tensors[8].dim_0_size == 3u && route.tpc.tensors[8].dim_1_stride == 33u &&
                  route.tpc.tensors[9].dim_0_size == 32u && route.tpc.tensors[9].dim_1_stride == 33u &&
                  route.tpc.tensors[9].dim_1_size == kDirectDecodeMaxM32Slots &&
                  route.tpc.tensors[10].dim_0_size == 32u,
              "tier B must be the [33, 96] meta + [32, 96] weight layout rmw_2op_f8 reads");
        CHECK(route.tpc.tensors[6].dim_0_size == 3u && route.tpc.tensors[7].dim_0_size == 3u,
              "2-tier route must publish {n_cap8, n_cap32, ABI tag}");
        bool valid_ops = false;
        verify_chain_ops_valid(ops, kb, valid_ops);
        CHECK(valid_ops, "2-tier ffn_prep ChainOpSpec explicit SOB slots or kernel ABI invalid");
    }

    // rows >= 24 without the cap=32 tier must fail closed at init instead of clamping or overflowing tiles.
    {
        auto mb = make_synthetic_mme_bank(24u);
        mb.moe_w13_cap32 = {};
        mb.moe_w2_cap32  = {};
        auto roce_cb = [](uint64_t, uint64_t, size_t, std::string*) { return true; };
        DirectDecodeEngine eng;
        std::string ierr;
        cfg.max_rows = 96u;
        CHECK(!eng.init(cfg, dims, DirectDecodeBackend::make_cpu_mock(), kb, mb, layers, ws, {}, roce_cb, {24u}, &ierr) &&
                  ierr.find("cap=32") != std::string::npos,
              "rows >= 24 without cap=32 templates must fail closed");
    }
}

// ============================================================================
// Test 9: Chunk Ring (Zero Mid-Layer Drains) + Proven-Warm Chain Entries
// ============================================================================

// Tracks Host-ECB images launched since the last point every earlier chain is known complete; launching
// one of them again would re-patch an image a pending launch still reads.
struct PendingImageLog {
    std::vector<uint64_t> pending;
    uint32_t              relaunched = 0u;
    uint32_t              waits      = 0u;

    void on_chain(const ::ge::PreparedChain& ch) {
        if (std::find(pending.begin(), pending.end(), ch.tpc_exec_dev_va) != pending.end()) ++relaunched;
        pending.push_back(ch.tpc_exec_dev_va);
    }
    void on_sync_point() { pending.clear(); }
};

// Shared synthetic model state of the ring and HBM-only tests (bound by address: never copy it).
struct EngineFixture {
    DirectDecodeDims                      dims{};
    DirectDecodeKernelBank                kb     = make_synthetic_kernel_bank();
    std::vector<DirectDecodeLayerWeights> layers = make_synthetic_layers(kDirectDecodeNumLayers);
    volatile uint32_t                     n_c8   = 0u;
    volatile uint32_t                     n_c32  = 0u;
    DirectDecodeWorkspaceVas              ws     = make_synthetic_workspace(&n_c8, &n_c32);
};

void check_b96_ring_layout(const DirectDecodeBucketState& bs, const DirectDecodeKernelBank& kb) {
    CHECK(bs.two_tier_route, "b=96 must route two tiers");
    CHECK(bs.rmw_cap8_ring.size() == 3u, "cap=8 ring must cover floor(96 / 22) = 4 full mid chunks");
    CHECK(bs.rmw_cap32_ring.size() == 6u, "cap=32 ring must cover floor((64 - 1) / 8) = 7 full mid chunks");
    for (const auto* ring : {&bs.rmw_cap8_ring, &bs.rmw_cap32_ring}) {
        for (const auto& ch : *ring) {
            CHECK(ch.valid && ch.warm_entry && ch.uniform_isa == kb.rmw_2op_f8.hbm_va,
                  "ring copies must be warm-entry chains that run only rmw_2op_f8 on every TPC");
        }
    }
    CHECK(!bs.rmw_cap8_mid[kDirectDecodeMaxExactKSmall].warm_entry && !bs.rmw_cap8_final[3].warm_entry &&
              !bs.attn_chains[0].warm_entry && !bs.ffn_prep_chains[0].warm_entry && !bs.zero_expert_send.warm_entry,
          "every chain that can follow another kernel must keep its cold I-cache entry");
    CHECK(bs.attn_chains[0].uniform_isa == 0ULL && bs.ffn_prep_chains[0].uniform_isa == 0ULL,
          "mixed-kernel chains must never report a uniform ISA");
    CHECK(bs.rmw_cap8_mid[kDirectDecodeMaxExactKSmall].uniform_isa == kb.rmw_2op_f8.hbm_va,
          "RMW-MoE chains run a single kernel on all 24 TPCs");
}

void test_rmw_chunk_ring_and_warm_entries() {
    EngineFixture      fx;
    DirectDecodeConfig cfg{};
    cfg.enabled         = true;
    cfg.use_pcie_tpc_io = true; // CPU mock writes legacy PCIe mailbox words directly
    cfg.max_rows        = 96u;
    const auto mb96 = make_synthetic_mme_bank(96u);

    PendingImageLog log;
    uint32_t route_c8 = 96u, route_c32 = 20u, route_abi = kDirectDecodeRouteAbiTwoTier;
    auto on_launch = [&](const ::ge::PreparedChain& ch, std::string*) -> bool {
        if (!is_ffn_prep_chain(ch)) {
            log.on_chain(ch);
            return true;
        }
        // The mailbox words are written by the force-ordered card behind every earlier chain. A route
        // kernel ELF from before the tier split never writes the ABI word (`route_abi == 0`).
        log.on_sync_point();
        if (route_abi != 0u) __atomic_store_n(&g_route_abi_word, route_abi, __ATOMIC_RELEASE);
        __atomic_store_n(&fx.n_c32, route_c32, __ATOMIC_RELEASE);
        __atomic_store_n(&fx.n_c8, route_c8, __ATOMIC_RELEASE);
        return true;
    };
    auto on_wait = [&](double, std::string*) -> bool {
        ++log.waits;
        log.on_sync_point();
        return true;
    };
    auto roce_cb = [](uint64_t, uint64_t, size_t, std::string*) { return true; };
    DirectDecodeEngine eng;
    std::string err;
    CHECK(eng.init(cfg, fx.dims, DirectDecodeBackend::make_cpu_mock(on_launch, on_wait), fx.kb, mb96, fx.layers,
                   fx.ws, {}, roce_cb, {96u}, &err),
          ("b=96 init failed: " + err).c_str());
    const DirectDecodeBucketState* bs = eng.bucket_state(96u);
    CHECK(bs != nullptr, "b=96 bucket must be ready");
    check_b96_ring_layout(*bs, fx.kb);

    DirectDecodeStepRequest req{};
    req.bucket_rows = 96u;
    req.active_rows = 96u;
    req.world_size  = 4u;

    // 96 cap=8 tiles (22+22+22+22+8, all mid) + 20 cap=32 tiles (8+8+4): 8 chains/layer, 4 of them warm.
    DirectDecodeStepStats stats{};
    CHECK(eng.try_step(req, &stats, &err), ("b=96 ring step failed: " + err).c_str());
    CHECK(stats.rmw_moe_chains_run == 8u * 40u, "96 + 20 tiles must run 8 RMW-MoE chains per layer");
    CHECK(stats.rmw_mid_drains == 0u, "a full ring must need zero mid-layer drains");
    CHECK(stats.warm_entry_chains == 4u * 40u, "3 cap=8 + 1 cap=32 ring chunks per layer must enter warm");
    CHECK(log.relaunched == 0u, "no Host-ECB image may be launched twice between sync points");
    CHECK(stats.host_drains == 80u && log.waits == 80u,
          "without a self-ordering collective every AllReduce is drained on the host (2 per layer)");

    // 96 cap=32 tiles need 11 full mid chunks but the ring holds 7: exactly one fallback drain per layer.
    route_c8  = 0u;
    route_c32 = 96u;
    log       = PendingImageLog{};
    CHECK(eng.try_step(req, &stats, &err), ("b=96 ring overflow step failed: " + err).c_str());
    CHECK(stats.rmw_moe_chains_run == 12u * 40u && stats.rmw_mid_drains == 40u,
          "ring overflow must fall back to one drain per layer");
    CHECK(log.relaunched == 0u, "the fallback drain must precede any image reuse");

    // A refused route launch (-3 tile overflow) and an out-of-range count are hard faults, never clamped.
    route_c8 = static_cast<uint32_t>(-3);
    CHECK(!eng.try_step(req, &stats, &err) && err.find("refused") != std::string::npos,
          "route_rmw_i32 -3 must fail the step with an error");
    CHECK(log.pending.empty(), "a failed step must drain the chains it launched before returning");
    route_c8  = 0u;
    route_c32 = kDirectDecodeMaxM32Slots + 1u;
    err.clear();
    CHECK(!eng.try_step(req, &stats, &err) && err.find("out-of-range") != std::string::npos,
          "tile counts beyond the table must fail the step with an error");

    // A route kernel ELF built before the tier split publishes no ABI tag: fail loudly, never mis-read
    // its `total_rows` word as a cap=32 tile count. The engine clears the word ahead of every launch, so
    // a tag left by an earlier launch of a newer ELF cannot vouch for it.
    route_c32 = 20u;
    route_abi = 0u;
    err.clear();
    CHECK(!eng.try_step(req, &stats, &err) && err.find("predates the 2-tier route") != std::string::npos,
          "a stale route kernel ELF must fail the step with a rebuild hint");
}

// Warm entries are only proven for default-placed ops that span every TPC engine with one kernel.
void test_warm_entry_proof_is_conservative() {
    const auto kb = make_synthetic_kernel_bank();
    const DirectDecodeDims dims{};
    volatile uint32_t nu0 = 0u, nu1 = 0u;
    const auto ws = make_synthetic_workspace(&nu0, &nu1);
    auto full_op = [&](const DirectDecodeKernelEntry& k, uint32_t grid) {
        return detail_dag::make_tpc_op(k, {dd_make_tpc_tensor_1d(ws.x_res_va, ::ge::kTpcDtBf16, 128u)}, {0u},
                                       grid, grid, 0u, -1);
    };
    std::vector<::ge::ChainOpSpec> ops = {full_op(kb.rmw_2op_f8, 24u), full_op(kb.rmw_2op_f8, 24u)};
    CHECK(detail_dag::chain_uniform_tpc_isa(ops, 24u) == kb.rmw_2op_f8.hbm_va,
          "one kernel on 24 boxes per op must be uniform");
    CHECK(detail_dag::chain_uniform_tpc_isa(ops, 25u) == 0ULL, "fewer boxes than engines leaves an engine out");

    auto mixed = ops;
    mixed.push_back(full_op(kb.router_f32, 24u));
    CHECK(detail_dag::chain_uniform_tpc_isa(mixed, 24u) == 0ULL, "a second kernel must break uniformity");
    auto narrow = ops;
    narrow.push_back(full_op(kb.rmw_2op_f8, 6u));
    CHECK(detail_dag::chain_uniform_tpc_isa(narrow, 24u) == 0ULL, "an op on 6 engines must break uniformity");
    auto pinned = ops;
    pinned[1].flags |= ::ge::kChainOpExplicitTpcStart;
    CHECK(detail_dag::chain_uniform_tpc_isa(pinned, 24u) == 0ULL, "a pinned start engine is not proven coverage");
    auto balanced = ops;
    balanced[0].row_balance = ::ge::TpcRowBalance::dcore_balanced(8u);
    CHECK(detail_dag::chain_uniform_tpc_isa(balanced, 24u) == 0ULL, "row-balanced ops are not proven coverage");

    // A layer with more local experts than the cap=8 tile table holds must fail closed at init.
    auto layers = make_synthetic_layers(dims.num_layers);
    layers[7].local_n_experts = kDirectDecodeMaxM8Slots + 1u;
    DirectDecodeConfig cfg{};
    cfg.enabled = true;
    auto arena = std::make_unique<DirectPcieFastArArena>();
    const auto far = DirectPcieFastArHandle::bind_arena(*arena, 0u, 0x0000200060000000ULL);
    DirectDecodeEngine eng;
    std::string err;
    CHECK(!eng.init(cfg, dims, DirectDecodeBackend::make_cpu_mock(), kb, make_synthetic_mme_bank(6u), layers, ws, far,
                    {}, {6u}, &err) &&
              err.find("local expert count") != std::string::npos,
          "more than 96 local experts must fail closed at init");
}

// ============================================================================
// Test 10: HBM-Only Route Read + Redundant AllReduce Drain Elision
// ============================================================================

struct HbmRouteCase {
    uint32_t rows;
    bool     self_ordering_collective;
    bool     force_drain;
    uint32_t want_drains; // Per step
};

void check_hbm_route_case(EngineFixture& fx, const HbmRouteCase& c) {
    DirectDecodeConfig cfg{};
    cfg.enabled              = true;
    cfg.max_rows             = 96u;
    cfg.use_pcie_tpc_io      = false; // HBM-only default: no TPC write to a PCIe host VA
    cfg.drain_before_roce_ar = c.force_drain;

    PendingImageLog log;
    uint32_t route_reads = 0u, roce_calls = 0u;
    bool     rq_ok       = true;
    auto backend = DirectDecodeBackend::make_cpu_mock(
        [&](const ::ge::PreparedChain& ch, std::string*) { log.on_chain(ch); return true; },
        [&](double, std::string*) { ++log.waits; log.on_sync_point(); return true; });
    backend.collective_orders_after_chains = c.self_ordering_collective;
    backend.read_route_meta_fn = [&](const DirectDecodeBackend::RouteReadRequest& rq,
                                     DirectDecodeBackend::RoutePublish& pub, std::string*) -> bool {
        // The route read must only run with nothing in flight (PDMA is not ordered against compute0).
        rq_ok = rq_ok && log.pending.empty() && !rq.need_host_eids &&
                rq.two_tier == (c.rows >= kDirectDecodeTwoTierMinRows);
        ++route_reads;
        pub.n_cap8  = rq.two_tier ? 50u : 9u;
        pub.n_cap32 = rq.two_tier ? 3u : 0u;
        pub.abi_tag = rq.two_tier ? kDirectDecodeRouteAbiTwoTier : 0u;
        return true;
    };
    auto roce_cb = [&](uint64_t, uint64_t, size_t, std::string*) { ++roce_calls; return true; };
    const auto mb = make_synthetic_mme_bank(c.rows);
    DirectDecodeEngine eng;
    std::string err;
    CHECK(eng.init(cfg, fx.dims, backend, fx.kb, mb, fx.layers, fx.ws, {}, roce_cb, {c.rows}, &err),
          ("HBM-only init failed: " + err).c_str());
    CHECK(!eng.uses_pcie_fast_ar(c.rows) && !eng.uses_pcie_route_mailbox(),
          "HBM-only mode must use neither PCIe Fast-AR nor the PCIe route mailbox");

    DirectDecodeStepRequest req{};
    req.bucket_rows = c.rows;
    req.active_rows = c.rows;
    req.world_size  = 4u;
    DirectDecodeStepStats stats{};
    CHECK(eng.try_step(req, &stats, &err), ("HBM-only try_step failed: " + err).c_str());
    CHECK(route_reads == 40u && rq_ok, "one drained HBM route read per layer with the bucket's route mode");
    CHECK(roce_calls == 80u && stats.fast_ar_calls == 0u, "HBM-only mode must run 80 RoCE AllReduces");
    CHECK(stats.host_drains == c.want_drains && log.waits == c.want_drains, "host drain count mismatch");
    CHECK(log.relaunched == 0u && log.pending.empty(),
          "no image relaunched while pending, and nothing left in flight at step end");
    // b=6: 9 tiles -> 1 chain; b=48: 50 cap=8 tiles (22+22+6 mid) + 3 cap=32 tiles (final) -> 4 chains.
    CHECK(stats.rmw_moe_chains_run == ((c.rows >= kDirectDecodeTwoTierMinRows) ? 160u : 40u),
          "RMW-MoE chain count mismatch");
    CHECK(stats.rmw_mid_drains == 0u, "no mid-layer drain expected");
}

// Hooks always run behind a full drain, even when AllReduce drains are elided.
void check_hooks_run_behind_drain(EngineFixture& fx) {
    DirectDecodeConfig cfg{};
    cfg.enabled         = true;
    cfg.use_pcie_tpc_io = false;
    PendingImageLog log;
    bool hooks_saw_idle = true;
    auto backend = DirectDecodeBackend::make_cpu_mock(
        [&](const ::ge::PreparedChain& ch, std::string*) { log.on_chain(ch); return true; },
        [&](double, std::string*) { log.on_sync_point(); return true; });
    backend.collective_orders_after_chains = true;
    backend.read_route_meta_fn = [](const DirectDecodeBackend::RouteReadRequest&,
                                    DirectDecodeBackend::RoutePublish& pub, std::string*) {
        pub.n_cap8 = 7u;
        return true;
    };
    auto roce_cb = [](uint64_t, uint64_t, size_t, std::string*) { return true; };
    const auto mb = make_synthetic_mme_bank(6u);
    DirectDecodeEngine eng;
    std::string err;
    CHECK(eng.init(cfg, fx.dims, backend, fx.kb, mb, fx.layers, fx.ws, {}, roce_cb, {6u}, &err), err.c_str());

    DirectDecodeStepRequest req{};
    req.bucket_rows       = 6u;
    req.active_rows       = 6u;
    req.world_size        = 4u;
    req.has_index_sources = true;
    auto idle_step  = [&](std::string*) { hooks_saw_idle = hooks_saw_idle && log.pending.empty(); return true; };
    auto idle_layer = [&](uint32_t, std::string*) { hooks_saw_idle = hooks_saw_idle && log.pending.empty(); return true; };
    req.hooks.before_layers_fn   = idle_step;
    req.hooks.engram_layer_fn    = idle_layer;
    req.hooks.kv_source_layer_fn = idle_layer;
    req.hooks.target_tap_fn      = idle_layer;
    req.hooks.after_layers_fn    = idle_step;
    DirectDecodeStepStats stats{};
    CHECK(eng.try_step(req, &stats, &err), ("hooked HBM-only try_step failed: " + err).c_str());
    CHECK(hooks_saw_idle, "every hook must run with no chain in flight");
    CHECK(stats.engram_hooks_run == 2u && stats.kv_source_hooks_run == 8u && stats.target_tap_hooks_run == 3u,
          "hook counts mismatch");
}

void test_hbm_route_read_and_drain_elision() {
    EngineFixture fx;
    // One drain per layer for the HBM route read is the floor; the step-end drain adds 1 when the last
    // RMW-MoE chain is still pending. Without a self-ordering collective (or with the opt-out) each
    // AllReduce adds one more.
    const HbmRouteCase cases[] = {
        {6u, true, false, 41u},
        {6u, false, false, 120u},
        {6u, true, true, 120u},
        {48u, true, false, 41u},
    };
    for (const HbmRouteCase& c : cases) check_hbm_route_case(fx, c);
    check_hooks_run_behind_drain(fx);
}

// ============================================================================
// Test 12: Shared Expert on Rank 0 Only (ranks 1..3 skip what their epilogue drops)
// ============================================================================

constexpr uint32_t kEpilogueSkipShared = 16u; // `skip_shared` of the Mode 2 epilogue
constexpr uint32_t kEpilogueAddShared  = 32u; // `sh_rescale`

size_t count_tpc_ops(const std::vector<::ge::ChainOpSpec>& ops, uint64_t kernel_va) {
    size_t n = 0u;
    for (const auto& op : ops) {
        if (op.engine_group == ::ge::kScalGroupTpc && op.tpc.kernel_text_hbm_va == kernel_va) ++n;
    }
    return n;
}

// What one rank contributes to the FFN AllReduce, driven by the chains it would actually run: the shared rows
// exist only when its `ffn_prep` chain computes them (NaN otherwise, so any read of them poisons the sum), and
// they are added only when its epilogue carries `sh_rescale`.
std::vector<uint16_t> rank_ffn_partial(const std::vector<::ge::ChainOpSpec>& prep_ops,
                                       const ::ge::ChainOpSpec& epilogue, const DirectDecodeWorkspaceVas& ws,
                                       const std::vector<float>& routed, const std::vector<float>& shared) {
    const bool computes_shared = find_mme_op(prep_ops, ws.ffn_x_fp8_va) < prep_ops.size();
    const bool adds_shared     = (epilogue.tpc.srfs[6] & kEpilogueAddShared) != 0u;
    std::vector<uint16_t> out(routed.size());
    for (size_t i = 0u; i < routed.size(); ++i) {
        const float sh = computes_shared ? shared[i] : std::numeric_limits<float>::quiet_NaN();
        out[i]         = direct_f32_to_bf16_rtne(adds_shared ? routed[i] + sh : routed[i]);
    }
    return out;
}

void check_shared_r0_chain_shapes(const EngineFixture& fx, const DirectDecodeConfig& cfg,
                                  const DirectDecodeAttnSramLayout& S, const DirectDecodeMmeBank& mb) {
    for (uint32_t rank = 0u; rank < 4u; ++rank) {
        const bool with_shared = (rank == 0u) || !cfg.shared_rank0_only;
        const auto ops = detail_dag::build_ffn_prep_chain_ops(3u, 6u, rank, fx.dims, cfg, S, fx.kb, mb, fx.layers[3],
                                                              fx.ws, fx.ws.comm_rx_hbm_va, false, false, with_shared);
        bool valid = false;
        verify_chain_ops_valid(ops, fx.kb, valid);
        CHECK(valid, "ffn_prep with or without the shared expert must keep every kernel ABI");
        const size_t n_mid  = count_tpc_ops(ops, fx.kb.shared_mid_f8.hbm_va);
        const bool   has_up = find_mme_op(ops, fx.ws.ffn_x_fp8_va) < ops.size();
        const bool   has_dn = find_mme_op(ops, S.se_hq) < ops.size();
        CHECK(has_up == with_shared && has_dn == with_shared && n_mid == (with_shared ? 1u : 0u),
              "shared_up, shared_mid and shared_down run exactly on the ranks that keep the shared expert");
        CHECK(ops.size() == (with_shared ? 11u : 8u), "the shared expert is exactly 3 of the 11 ffn_prep ops");
        CHECK(count_tpc_ops(ops, fx.kb.router_f32.hbm_va) == 1u &&
                  count_tpc_ops(ops, fx.kb.hc_sinkhorn_f32.hbm_va) == 1u &&
                  ops.back().tpc.kernel_text_hbm_va == fx.kb.route_rmw_i32.hbm_va && ops.back().tpc.srfs[3] == rank,
              "router, Sinkhorn and this rank's route stay on every rank");
    }
}

void test_shared_expert_rank0_only() {
    EngineFixture      fx;
    DirectDecodeConfig cfg{};
    cfg.enabled         = true;
    cfg.use_pcie_tpc_io = false;
    CHECK(cfg.shared_rank0_only, "shared-expert rank-0-only must default ON");
    set_test_env("BANZ_DSV41_DD_SHARED_R0_ONLY", "0");
    CHECK(!DirectDecodeConfig::from_env().shared_rank0_only, "BANZ_DSV41_DD_SHARED_R0_ONLY=0 must restore the old chain");
    set_test_env("BANZ_DSV41_DD_SHARED_R0_ONLY", nullptr);
    CHECK(DirectDecodeConfig::from_env().shared_rank0_only, "unset must keep rank-0-only on");

    const auto mb = make_synthetic_mme_bank(6u);
    DirectDecodeAttnSramLayout S{};
    DirectDecodeRmwSramLayout  R{};
    std::string err;
    CHECK(DirectDecodeAttnSramLayout::build(0x1000FFFFFD000000ULL, kDirectDecodeG2TotalSramBytes, 6u, fx.dims, S, &err) &&
              DirectDecodeRmwSramLayout::build(0x1000FFFFFD000000ULL, kDirectDecodeG2TotalSramBytes, 8u, fx.dims, R, &err),
          err.c_str());
    check_shared_r0_chain_shapes(fx, cfg, S, mb);
    DirectDecodeConfig cfg_all = cfg;
    cfg_all.shared_rank0_only  = false;
    check_shared_r0_chain_shapes(fx, cfg_all, S, mb);

    // Exact 4-rank parity: rank-0-only chains against the chains where every rank computes the shared expert.
    const size_t n = 6u * 5120u;
    SplitMix64   rng(0x5EEDF00DULL);
    std::vector<float>                shared(n);
    std::array<std::vector<float>, 4> routed;
    for (float& v : shared) v = direct_bf16_to_f32(rng.next_bf16(3.0f));
    for (auto& r : routed) {
        r.resize(n);
        for (float& v : r) v = direct_bf16_to_f32(rng.next_bf16(2.0f));
    }
    std::array<std::vector<uint16_t>, 4> part_r0, part_all;
    for (uint32_t rank = 0u; rank < 4u; ++rank) {
        const auto epi = detail_dag::build_zero_expert_send_ops(6u, fx.dims, R, fx.kb, fx.ws, rank == 0u);
        CHECK((epi[0].tpc.srfs[6] & (kEpilogueSkipShared | kEpilogueAddShared)) ==
                  (rank == 0u ? kEpilogueAddShared : kEpilogueSkipShared),
              "only rank 0's epilogue adds the shared expert");
        const auto prep_r0  = detail_dag::build_ffn_prep_chain_ops(0u, 6u, rank, fx.dims, cfg, S, fx.kb, mb, fx.layers[0],
                                                                   fx.ws, fx.ws.comm_rx_hbm_va, false, false, rank == 0u);
        const auto prep_all = detail_dag::build_ffn_prep_chain_ops(0u, 6u, rank, fx.dims, cfg, S, fx.kb, mb, fx.layers[0],
                                                                   fx.ws, fx.ws.comm_rx_hbm_va, false, false, true);
        part_r0[rank]  = rank_ffn_partial(prep_r0, epi[0], fx.ws, routed[rank], shared);
        part_all[rank] = rank_ffn_partial(prep_all, epi[0], fx.ws, routed[rank], shared);
    }
    std::vector<uint16_t> sum_r0(n), sum_all(n);
    direct_fast_ar_sum4_bf16_canonical(part_r0[0].data(), part_r0[1].data(), part_r0[2].data(), part_r0[3].data(),
                                       sum_r0.data(), n);
    direct_fast_ar_sum4_bf16_canonical(part_all[0].data(), part_all[1].data(), part_all[2].data(), part_all[3].data(),
                                       sum_all.data(), n);
    CHECK(sum_r0 == sum_all, "rank-0-only shared expert must give the bit-identical 4-rank FFN sum");
    for (uint32_t rank = 1u; rank < 4u; ++rank) {
        CHECK(part_r0[rank] == part_all[rank], "ranks 1..3 must send the same partial with or without the shared ops");
    }

    // Live path: each rank's engine stages the chain its rank needs and runs a full step on it.
    for (uint32_t rank = 0u; rank < 4u; ++rank) {
        uint32_t prep_launches = 0u;
        auto backend = DirectDecodeBackend::make_cpu_mock(
            [&](const ::ge::PreparedChain& ch, std::string*) {
                if (is_ffn_prep_chain(ch)) ++prep_launches;
                return true;
            });
        backend.read_route_meta_fn = [](const DirectDecodeBackend::RouteReadRequest&,
                                        DirectDecodeBackend::RoutePublish& pub, std::string*) {
            pub.n_cap8 = 5u;
            return true;
        };
        auto roce_cb = [](uint64_t, uint64_t, size_t, std::string*) { return true; };
        DirectDecodeEngine eng;
        CHECK(eng.init(cfg, fx.dims, backend, fx.kb, mb, fx.layers, fx.ws, {}, roce_cb, {6u}, &err, rank), err.c_str());
        const PatchedHostEcbChain& prep = eng.bucket_state(6u)->ffn_prep_chains[7];
        CHECK(prep.op_count == (rank == 0u ? 11u : 8u) && prep.mme_op_count == (rank == 0u ? 4u : 2u),
              "the staged ffn_prep chain must drop the shared expert on ranks 1..3 only");
        DirectDecodeStepRequest req{};
        req.bucket_rows = 6u;
        req.active_rows = 6u;
        req.world_size  = 4u;
        req.rank        = rank;
        DirectDecodeStepStats stats{};
        CHECK(eng.try_step(req, &stats, &err), ("shared-r0 try_step failed: " + err).c_str());
        CHECK(prep_launches == 40u && stats.ffn_prep_chains_run == 40u && stats.rmw_moe_chains_run == 40u,
              "all 40 layers must run the rank's ffn_prep chain and its RMW-MoE chain");
        CHECK(stats.route_reads == 40u && stats.n_used_min == 5u && stats.n_used_max == 5u && stats.n_used_sum == 200u,
              "the step must report its routed tile counts (min, max, sum over 40 layers)");
    }
}

// ============================================================================
// Test 13: Collapse + Norm + Per-32 FP8 Quant Folded Into One Launch
// ============================================================================

DirectDecodeKernelBank make_floor_cut_kernel_bank() {
    DirectDecodeKernelBank kb = make_synthetic_kernel_bank();
    kb.kv_prep_fused_bf16.hbm_va = 0x0000100020F00000ULL;
    kb.hc_norm_q32.hbm_va        = 0x0000100020F10000ULL;
    kb.hc_norm_q32.code_hash     = 0x00C0FFEE00C0FFEEULL;
    return kb;
}

// The folded collapse launch: 5 tensors, {eps, flags 11}, the codes tensor carrying the row scale as plane 1.
bool is_folded_norm_op(const ::ge::ChainOpSpec& op, const DirectDecodeDims& d, uint64_t pre_va, uint64_t norm_va,
                       uint64_t fp8_va, uint64_t scale_va) {
    const auto& t = op.tpc.tensors;
    return t.size() == 5u && op.tpc.srfs.size() == 2u && op.tpc.srfs[0] == dd_f32_bits(d.rms_norm_eps) &&
           op.tpc.srfs[1] == 11u && t[0].dim_1_size == d.hc_mult && tensor_va(t[1]) == pre_va &&
           tensor_va(t[3]) == norm_va && tensor_va(t[4]) == fp8_va && t[4].dim_2_size == 2u &&
           uint64_t(t[4].dim_2_stride) == scale_va - fp8_va &&
           (t[4].tensor_config & 0xFu) == static_cast<uint32_t>(::ge::kTpcDtFp8_143);
}

void test_stage_norm_q32_fold() {
    const DirectDecodeDims dims{};
    DirectDecodeConfig     cfg{};
    cfg.enabled = true;
    CHECK(cfg.attn_compact, "attention compaction must default ON");
    const auto kb     = make_floor_cut_kernel_bank();
    const auto mb     = make_synthetic_mme_bank(6u);
    const auto layers = make_synthetic_layers(dims.num_layers);
    volatile uint32_t nu0 = 0u, nu1 = 0u;
    const auto ws = make_synthetic_workspace(&nu0, &nu1);
    DirectDecodeAttnSramLayout S{};
    std::string err;
    CHECK(DirectDecodeAttnSramLayout::build(0x1000FFFFFD000000ULL, kDirectDecodeG2TotalSramBytes, 6u, dims, S, &err),
          err.c_str());
    CHECK(S.x_scale - S.x_fp8 == dd_align_up(6ULL * dims.hidden_size, 256ULL),
          "the SRAM row scale must sit one 256 B aligned code plane behind the codes (the StepExecutor's stride)");
    DirectDecodePagedAttnLayer pa{};
    pa.mla_attn.kernel_text_hbm_va = 0x0000100020E00000ULL;
    pa.mla_attn.tensors.resize(11u);

    // ---- Paged attention: one launch replaces `hc_fused` Mode 1 + `bf16_to_f8_row` Mode 3 ----
    std::vector<::ge::ChainOpSpec> pre, post, pre_old, post_old;
    detail_dag::build_paged_attn_chain_ops(5u, 6u, dims, cfg, S, kb, mb, layers[5], ws, pa, ws.comm_rx_hbm_va,
                                           ws.comm_tx_hbm_va, pre, post);
    DirectDecodeConfig cfg_off = cfg;
    cfg_off.attn_compact       = false;
    detail_dag::build_paged_attn_chain_ops(5u, 6u, dims, cfg_off, S, kb, mb, layers[5], ws, pa, ws.comm_rx_hbm_va,
                                           ws.comm_tx_hbm_va, pre_old, post_old);
    const size_t i_fold = find_tpc_op(pre, kb.hc_norm_q32.hbm_va, false, 0u);
    const size_t i_qkv  = find_mme_op(pre, S.x_fp8);
    CHECK(pre.size() + 1u == pre_old.size() && i_fold < pre.size() && i_qkv < pre.size(),
          "the fold must take exactly one op off the paged attention chain");
    CHECK(is_folded_norm_op(pre[i_fold], dims, ws.pre_mix_va, S.x_norm, S.x_fp8, S.x_scale),
          "the folded attention collapse must bind the StepExecutor's 5-tensor flags-11 launch");
    CHECK(find_tpc_op(pre, kb.hc_fused_fp8.hbm_va, true, 1u) == pre.size() &&
              find_tpc_op(pre, kb.bf16_to_f8_row.hbm_va, true, 3u) > i_qkv,
          "no separate collapse or stage input quant may remain ahead of qkv_a");
    CHECK(pre[i_qkv].wait_sob_mask == detail_dag::tpc_sob_bit(pre[i_fold].signal_sob_slot),
          "qkv_a must wait on the folded launch that wrote its codes");
    CHECK(find_tpc_op(pre_old, kb.hc_norm_q32.hbm_va, false, 0u) == pre_old.size() &&
              find_tpc_op(pre_old, kb.hc_fused_fp8.hbm_va, true, 1u) < pre_old.size(),
          "BANZ_DSV41_DD_ATTN_COMPACT=0 must keep the two-launch chain");

    // ---- ffn_prep: same fold, the codes in HBM ----
    const auto ffn     = detail_dag::build_ffn_prep_chain_ops(5u, 6u, 0u, dims, cfg, S, kb, mb, layers[5], ws,
                                                              ws.comm_rx_hbm_va);
    const auto ffn_old = detail_dag::build_ffn_prep_chain_ops(5u, 6u, 0u, dims, cfg_off, S, kb, mb, layers[5], ws,
                                                              ws.comm_rx_hbm_va);
    const size_t f_fold = find_tpc_op(ffn, kb.hc_norm_q32.hbm_va, false, 0u);
    const size_t f_up   = find_mme_op(ffn, ws.ffn_x_fp8_va);
    CHECK(ffn.size() + 1u == ffn_old.size() && f_fold < ffn.size() && f_up < ffn.size(),
          "the fold must take exactly one op off the ffn_prep chain");
    CHECK(is_folded_norm_op(ffn[f_fold], dims, ws.attn_hc_pre_va, S.x_norm, ws.ffn_x_fp8_va, ws.ffn_x_scale_va),
          "the folded FFN collapse must read the attention pre and write ffn_x_fp8 with ffn_x_scale as plane 1");
    CHECK(ffn[f_up].wait_sob_mask == detail_dag::tpc_sob_bit(ffn[f_fold].signal_sob_slot) &&
              find_tpc_op(ffn, kb.bf16_to_f8_row.hbm_va, true, 3u) == ffn.size(),
          "shared_up must wait on the folded launch, with no Mode 3 quant left");

    // ---- Fail closed to the two-launch chain: no kernel, or a row scale that cannot be plane 1 ----
    DirectDecodeKernelBank kb_none = kb;
    kb_none.hc_norm_q32            = DirectDecodeKernelEntry{};
    CHECK(detail_dag::build_ffn_prep_chain_ops(5u, 6u, 0u, dims, cfg, S, kb_none, mb, layers[5], ws, ws.comm_rx_hbm_va)
                  .size() == ffn_old.size(),
          "without the collapse ELF the chain must stay unfolded");
    DirectDecodeWorkspaceVas ws_bad = ws;
    ws_bad.ffn_x_scale_va           = ws.ffn_x_fp8_va - 0x1000ULL;
    CHECK(detail_dag::build_ffn_prep_chain_ops(5u, 6u, 0u, dims, cfg, S, kb, mb, layers[5], ws_bad, ws.comm_rx_hbm_va)
                  .size() == ffn_old.size(),
          "a row scale ahead of the codes must keep the chain unfolded");
    CHECK(!detail_dag::fp8_scale_planes_ok(0x1000ULL, 0x1000ULL + 30464ULL, 5120u, 6u) &&
              !detail_dag::fp8_scale_planes_ok(0x1000ULL, 0x1000ULL + 30800ULL, 5120u, 6u) &&
              !detail_dag::fp8_scale_planes_ok(0x1010ULL, 0x1010ULL + 30720ULL, 5120u, 6u) &&
              detail_dag::fp8_scale_planes_ok(0x10000ULL, 0x10000ULL + 30720ULL, 5120u, 6u),
          "plane 1 must start behind every code byte, 256 B aligned, from a 256 B aligned code base");
}

// ============================================================================
// Test 14: Inline On-Card Vector-MoE (EP4 inter 2304, TP4 inter 576): Zero Route Reads, Zero MoE Drains
// ============================================================================

DirectDecodeVmoeBinding make_vmoe_binding(const EngineFixture& fx, const DdVmoeLayout& lay) {
    DirectDecodeVmoeBinding b{};
    b.active_plan.hbm_va = 0x0000100020F20000ULL;
    b.vmoe_f8.hbm_va     = 0x0000100020F30000ULL;
    b.layout             = lay;
    b.scratch_va         = 0x0000100900000000ULL;
    b.scratch_bytes      = detail_dag::dd_vmoe_scratch_bytes(lay, detail_dag::kDdVmoeMaxRows, fx.dims.topk);
    b.layers.resize(fx.dims.num_layers);
    const uint32_t H = fx.dims.hidden_size;
    for (uint32_t li = 0u; li < fx.dims.num_layers; ++li) {
        if (lay.kind == DdVmoeLayoutKind::kEp4) {
            std::string werr;
            if (!detail_dag::build_vmoe_ep4_layer_weights(fx.layers[li], fx.dims, b.layers[li], &werr)) {
                b.layers.clear();
                return b;
            }
            continue;
        }
        // A TP4-sharded pack: every expert on every rank, [w1 | w3 | w2] packed back to back, one stride apart.
        const uint64_t base   = 0x0000100A00000000ULL + uint64_t(li) * 0x40000000ULL;
        const uint32_t up_m   = (H / 2u) * lay.inter, dn_m = (lay.inter / 2u) * H;
        const uint32_t stride = 2u * up_m + dn_m;
        b.layers[li].up_w  = dd_make_tpc_tensor_4d_strided(base, ::ge::kTpcDtUint8, H / 2u, lay.inter, 2u, lay.n_local,
                                                           H / 2u, up_m, stride);
        b.layers[li].dn_w  = dd_make_tpc_tensor_4d_strided(base + 2ULL * up_m, ::ge::kTpcDtUint8, lay.inter / 2u, H, 1u,
                                                           lay.n_local, lay.inter / 2u, dn_m, stride);
        const uint64_t sc     = base + 0x20000000ULL;
        const uint32_t up_s   = (H / 32u) * lay.inter, dn_s = (lay.inter / 32u) * H;
        const uint32_t sc_str = 2u * up_s + dn_s;
        b.layers[li].up_sc = dd_make_tpc_tensor_4d_strided(sc, ::ge::kTpcDtUint8, H / 32u, lay.inter, 2u, lay.n_local,
                                                           H / 32u, up_s, sc_str);
        b.layers[li].dn_sc = dd_make_tpc_tensor_4d_strided(sc + 2ULL * up_s, ::ge::kTpcDtUint8, lay.inter / 32u, H, 1u,
                                                           lay.n_local, lay.inter / 32u, dn_s, sc_str);
    }
    return b;
}

struct VmoeChainView {
    std::vector<const ::ge::ChainOpSpec*> plan, up, down;
    const ::ge::ChainOpSpec*              epilogue = nullptr;
    bool                                  has_route = false;
};

VmoeChainView view_vmoe_chain(const std::vector<::ge::ChainOpSpec>& ops, const DirectDecodeKernelBank& kb,
                              const DirectDecodeVmoeBinding& b) {
    VmoeChainView v{};
    for (const auto& op : ops) {
        if (op.engine_group != ::ge::kScalGroupTpc) continue;
        const uint64_t k = op.tpc.kernel_text_hbm_va;
        if (k == b.active_plan.hbm_va) v.plan.push_back(&op);
        if (k == b.vmoe_f8.hbm_va) (op.tpc.srfs[0] == 0u ? v.up : v.down).push_back(&op);
        if (k == kb.route_rmw_i32.hbm_va) v.has_route = true;
        if (k == kb.rmw_2op_f8.hbm_va) v.epilogue = &op;
    }
    return v;
}

// One layout's inline chain against the planner and Vector-MoE ELF ABIs, set by set.
void check_vmoe_chain_abi(const EngineFixture& fx, const DirectDecodeKernelBank& kb, const DirectDecodeAttnSramLayout& S,
                          const DirectDecodeVmoeBinding& b, const std::vector<::ge::ChainOpSpec>& ops, uint32_t rank,
                          uint32_t rows) {
    using namespace detail_dag;
    const DdVmoeLayout& lay = b.layout;
    const VmoeChainView v   = view_vmoe_chain(ops, kb, b);
    const uint32_t      G   = lay.groups();
    CHECK(!v.has_route && v.plan.size() == G && v.up.size() == G && v.down.size() == G && v.epilogue != nullptr &&
              v.epilogue == &ops.back(),
          "inline chain must be [stage, active_plan, vmoe_m0, vmoe_m1, epilogue] with no route op");
    const DdVmoeScratchLayout sl = DdVmoeScratchLayout::compute(rows, fx.dims.topk, lay.group_experts(), lay.inter);
    const uint32_t flat = (lay.inter / 32u) >= 4u ? (kDdVmoeFlagBalancedN | (24u << kDdVmoeWorkerShift)) : 0u;
    for (uint32_t g = 0u; g < G; ++g) {
        const auto& p = v.plan[g]->tpc;
        const uint32_t want_rank  = (lay.kind == DdVmoeLayoutKind::kTp4) ? g : rank;
        const uint32_t want_world = (lay.kind == DdVmoeLayoutKind::kTp4) ? G : 4u;
        CHECK(p.tensors.size() == 7u &&
                  p.srfs == (std::vector<uint32_t>{rows, fx.dims.topk, lay.group_experts(), want_rank, want_world}) &&
                  tensor_va(p.tensors[0]) == fx.ws.topk_idx_va && tensor_va(p.tensors[1]) == fx.ws.topk_w_va &&
                  p.tensors[4].dim_0_size == rows && p.tensors[4].dim_1_size == lay.group_experts() &&
                  p.tensors[6].dim_0_size == 64u && p.grid_size[0] == 1u,
              "active_plan must bind 7 tensors and {rows, top_k, n_local, rank, world}");
        const auto& u = v.up[g]->tpc;
        CHECK(u.tensors.size() == 12u &&
                  u.srfs == (std::vector<uint32_t>{0u, rows, kDdVmoeFlagQ32Act | kDdVmoeFlagMulWInMid |
                                                                  kDdVmoeFlagFp8Mac | flat,
                                                   dd_f32_bits(10.0f)}) &&
                  tensor_va(u.tensors[0]) == S.ffn_x_q32 && u.tensors[0].dim_0_size == 5120u &&
                  u.tensors[1].dim_0_size == 2560u && u.tensors[1].dim_1_size == lay.inter &&
                  u.tensors[1].dim_2_size == 2u && u.tensors[1].dim_3_size == lay.group_experts() &&
                  u.tensors[2].dim_0_size == 160u && u.tensors[8].dim_0_size == lay.inter &&
                  u.tensors[8].dim_1_stride == sl.mid_row_elems && u.tensors[8].dim_2_size == sl.max_ae,
              "vmoe Mode 0 must read the BF16 act_quant rows and the MXFP4 up window of its planner set");
        const auto& dn = v.down[g]->tpc;
        const uint32_t m1_flags = kDdVmoeFlagMulWInMid | kDdVmoeFlagFp8Mac | kDdVmoeFlagBalancedN |
                                  (24u << kDdVmoeWorkerShift) | kDdVmoeFlagM1SplitRem |
                                  (g > 0u ? kDdVmoeFlagAccumY : 0u);
        CHECK(dn.tensors.size() == 12u && dn.srfs == (std::vector<uint32_t>{1u, rows, m1_flags, dd_f32_bits(10.0f)}) &&
                  tensor_va(dn.tensors[0]) == tensor_va(u.tensors[8]) && dn.tensors[1].dim_0_size == lay.inter / 2u &&
                  dn.tensors[1].dim_1_size == 5120u && dn.tensors[1].dim_3_size == lay.group_experts() &&
                  tensor_va(dn.tensors[8]) == fx.ws.comm_acc_f32_va && dn.grid_size[0] == 24u,
              "vmoe Mode 1 must fold its set into the FP32 partial (ACCUM_Y on every set after the first)");
        CHECK(tensor_va(u.tensors[1]) == tensor_va(b.layers[0].up_w) + uint64_t(g) * b.layers[0].up_w.dim_3_stride &&
                  u.tensors[1].dim_3_stride == b.layers[0].up_w.dim_3_stride * G &&
                  tensor_va(dn.tensors[1]) == tensor_va(b.layers[0].dn_w) + uint64_t(g) * b.layers[0].dn_w.dim_3_stride,
              "planner set g must read the experts l % groups == g, one expert stride apart");
        CHECK(v.plan[g]->wait_sob_mask == tpc_sob_bit(kFfnT2_Topk) &&
                  v.up[g]->wait_sob_mask == (tpc_sob_bit(kDdVmoeT6_Plan) | tpc_sob_bit(kFfnT0_Norm)) &&
                  (v.down[g]->wait_sob_mask & tpc_sob_bit(kDdVmoeT7_Up)) != 0u,
              "plan waits the router's top-k, Mode 0 the plan and the act_quant rows, Mode 1 its Mode 0");
    }
    const bool rank0 = (rank == 0u);
    CHECK(v.epilogue->tpc.srfs[0] == 2u &&
              (v.epilogue->tpc.srfs[6] & (kEpilogueAddShared | kEpilogueSkipShared)) ==
                  (rank0 ? kEpilogueAddShared : kEpilogueSkipShared) &&
              tensor_va(v.epilogue->tpc.tensors[10]) == fx.ws.comm_tx_hbm_va &&
              tensor_va(v.epilogue->tpc.tensors[6]) == fx.layers[0].shared_down_s_va &&
              (v.epilogue->wait_sob_mask & tpc_sob_bit(kDdVmoeT8_Down)) != 0u &&
              ((v.epilogue->wait_sob_mask & mme_sob_bit(kFfnM3_SharedDn)) != 0u) == rank0,
          "the epilogue must send the partial after Mode 1 (and after shared_down on rank 0)");
}

// A full 40-layer step on the inline chains: no route read, no MoE chain, no host drain inside the FFN stage.
void check_vmoe_step(EngineFixture& fx, const DirectDecodeKernelBank& kb, const DdVmoeLayout& lay, uint32_t rank) {
    DirectDecodeConfig cfg{};
    cfg.enabled         = true;
    cfg.use_pcie_tpc_io = false;
    cfg.inline_vmoe     = true;
    PendingImageLog log;
    uint32_t route_reads = 0u, launches = 0u;
    auto backend = DirectDecodeBackend::make_cpu_mock(
        [&](const ::ge::PreparedChain& ch, std::string*) { ++launches; log.on_chain(ch); return true; },
        [&](double, std::string*) { ++log.waits; log.on_sync_point(); return true; });
    backend.collective_orders_after_chains = true;
    backend.read_route_meta_fn = [&](const DirectDecodeBackend::RouteReadRequest&,
                                     DirectDecodeBackend::RoutePublish& pub, std::string*) {
        ++route_reads;
        pub.n_cap8 = 9u;
        return true;
    };
    auto roce_cb = [](uint64_t, uint64_t, size_t, std::string*) { return true; };
    const auto mb = make_synthetic_mme_bank(6u);
    DirectDecodeEngine eng;
    std::string err;
    CHECK(eng.init(cfg, fx.dims, backend, kb, mb, fx.layers, fx.ws, {}, roce_cb, {6u}, &err, rank), err.c_str());
    DirectDecodeVmoeBinding b = make_vmoe_binding(fx, lay);
    b.f8_k_tail64             = (lay.kind == DdVmoeLayoutKind::kTp4);
    CHECK(eng.attach_vmoe(b, &err), ("attach_vmoe failed: " + err).c_str());
    CHECK(eng.vmoe_active(6u) && std::string(eng.vmoe_layout_name()) == lay.name(), "the 6 row bucket must switch over");
    const uint32_t stage_ops = (rank == 0u) ? 9u : 6u; // post, hc_proj, collapse, router, [shared x3], router_f32, Sinkhorn
    CHECK(eng.bucket_state(6u)->vmoe_chains[11].op_count == stage_ops + 3u * lay.groups() + 1u,
          "the staged inline chain must hold the stage, one plan/Mode 0/Mode 1 triple a set, and the epilogue");

    DirectDecodeStepRequest req{};
    req.bucket_rows = 6u;
    req.active_rows = 6u;
    req.world_size  = 4u;
    req.rank        = rank;
    DirectDecodeStepStats stats{};
    CHECK(eng.try_step(req, &stats, &err), ("inline vmoe try_step failed: " + err).c_str());
    CHECK(route_reads == 0u && stats.route_reads == 0u, "the inline Vector-MoE must read no route (zero route D2H)");
    CHECK(stats.vmoe_layers == 40u && stats.rmw_moe_chains_run == 0u && stats.ffn_prep_chains_run == 40u,
          "all 40 layers must run the one inline chain and no RMW-MoE chain");
    CHECK(launches == 80u, "a layer must be exactly 2 launches: its attention chain and its inline FFN chain");
    CHECK(stats.host_drains == 1u && log.waits == 1u,
          "the only host drain is the step end: none per layer, none inside the MoE");
    CHECK(log.relaunched == 0u && log.pending.empty(), "no image relaunched while pending, nothing left in flight");
}

void test_inline_vmoe_ep4_and_tp4() {
    using namespace detail_dag;
    EngineFixture fx;
    const auto    kb = make_floor_cut_kernel_bank();
    const auto    mb = make_synthetic_mme_bank(6u);
    DirectDecodeConfig cfg{};
    cfg.enabled         = true;
    cfg.use_pcie_tpc_io = false; // HBM-only default: no TPC write to a PCIe host VA
    CHECK(!cfg.inline_vmoe, "the inline Vector-MoE must default OFF until it is proven on silicon");
    set_test_env("BANZ_DSV41_DD_VMOE", "1");
    CHECK(DirectDecodeConfig::from_env().inline_vmoe, "BANZ_DSV41_DD_VMOE=1 must turn the inline Vector-MoE on");
    set_test_env("BANZ_DSV41_DD_VMOE", nullptr);

    // ---- The Vector-MoE ELF's launch guard, mirrored on the host ----
    CHECK(dd_vmoe_f8_accepts(5120u, 2304u, false, true) && dd_vmoe_f8_accepts(2304u, 5120u, true, true) &&
              dd_vmoe_f8_accepts(5120u, 576u, false, true),
          "EP4 both modes and the TP4 up projection pass the kernel guard");
    CHECK(!dd_vmoe_f8_accepts(576u, 5120u, true, true) && !dd_vmoe_f8_accepts(2304u, 5120u, true, false) &&
              !dd_vmoe_f8_accepts(8448u, 5120u, true, true),
          "K = 576, linear nibbles and K > 8192 are refused by the kernel guard");
    const DdVmoeLayout ep4 = DdVmoeLayout::ep4(fx.dims), tp4 = DdVmoeLayout::tp4(fx.dims);
    CHECK(ep4.n_local == 96u && ep4.inter == 2304u && ep4.groups() == 1u && tp4.n_local == 384u && tp4.inter == 576u &&
              tp4.groups() == 1u && tp4.group_experts() == 384u,
          "EP4 is one planner set of 96 experts x 2304, TP4 one single-launch set of 384 experts x 576");
    CHECK(dd_vmoe_layout_blocker(ep4, fx.dims, true, false) == nullptr &&
              dd_vmoe_layout_blocker(tp4, fx.dims, true, false) != nullptr &&
              dd_vmoe_layout_blocker(tp4, fx.dims, true, true) == nullptr &&
              dd_vmoe_layout_blocker(ep4, fx.dims, false, false) != nullptr,
          "EP4 runs on the ELF as built; TP4 needs the 64-wide K tail; linear nibbles never run");

    // ---- Chain ABI, both layouts, all 4 ranks ----
    DirectDecodeAttnSramLayout S{}, S_plain{};
    DirectDecodeRmwSramLayout  R{};
    std::string err;
    CHECK(DirectDecodeAttnSramLayout::build(0x1000FFFFFD000000ULL, kDirectDecodeG2TotalSramBytes, 6u, fx.dims, S, &err,
                                            /*with_ffn_x_q32=*/true) &&
              DirectDecodeAttnSramLayout::build(0x1000FFFFFD000000ULL, kDirectDecodeG2TotalSramBytes, 6u, fx.dims,
                                                S_plain, &err) &&
              DirectDecodeRmwSramLayout::build(0x1000FFFFFD000000ULL, kDirectDecodeG2TotalSramBytes, 8u, fx.dims, R, &err),
          err.c_str());
    // Only a bucket that runs the inline Vector-MoE pays for the act_quant rows; every other layout is unchanged.
    CHECK(S_plain.ffn_x_q32 == 0ULL && S.ffn_x_q32 != 0ULL && S.se_out_raw == S_plain.se_out_raw &&
              S.total_bytes == S_plain.total_bytes + dd_align_up(6ULL * 5120ULL * 2ULL, 256ULL),
          "the ffn_x_q32 region must be the only difference, and absent by default");
    CHECK(build_ffn_vmoe_chain_ops(6u, 0u, fx.dims, cfg, S_plain, R, kb, mb, fx.layers[0], fx.ws,
                                   make_vmoe_binding(fx, ep4), make_vmoe_binding(fx, ep4).layers[0],
                                   fx.ws.comm_rx_hbm_va, fx.ws.comm_tx_hbm_va, true, true, 24u)
              .empty(),
          "a layout without the region must not build an inline chain");
    for (const DdVmoeLayout& lay : {ep4, tp4}) {
        const DirectDecodeVmoeBinding b = make_vmoe_binding(fx, lay);
        CHECK(b.layers.size() == fx.dims.num_layers && b.layers[0].valid(), "synthetic expert windows must be uniform");
        for (uint32_t rank = 0u; rank < 4u; ++rank) {
            const auto ops = build_ffn_vmoe_chain_ops(6u, rank, fx.dims, cfg, S, R, kb, mb, fx.layers[0], fx.ws, b,
                                                      b.layers[0], fx.ws.comm_rx_hbm_va, fx.ws.comm_tx_hbm_va,
                                                      rank == 0u, rank == 0u, 24u);
            CHECK(!ops.empty(), "the inline chain must build when the collapse ELF is loaded");
            check_vmoe_chain_abi(fx, kb, S, b, ops, rank, 6u);
            // The stage hands the Vector-MoE its `ffn_in_q8` rows: dual BF16 + FP8 on rank 0, BF16 only elsewhere.
            const size_t i_n = find_tpc_op(ops, kb.hc_norm_q32.hbm_va, false, 0u);
            CHECK(i_n < ops.size() && tensor_va(ops[i_n].tpc.tensors[4]) == S.ffn_x_q32 &&
                      ops[i_n].tpc.srfs[1] == (rank == 0u ? 39u : 7u) &&
                      ops[i_n].tpc.tensors.size() == (rank == 0u ? 13u : 5u),
                  "the collapse must write BF16 act_quant rows (flags 4), plus the FP8 planes on T12 for rank 0");
        }
    }

    // ---- EP4 weight windows straight from the engine's expert VAs; a non-uniform pack is refused ----
    DirectDecodeVmoeLayerWeights w{};
    CHECK(build_vmoe_ep4_layer_weights(fx.layers[2], fx.dims, w, &err), err.c_str());
    CHECK(tensor_va(w.up_w) == fx.layers[2].fp4_pk13_va && w.up_w.dim_2_stride == 2560u * 2304u &&
              w.up_w.dim_3_stride == 2560u * 4608u && tensor_va(w.dn_w) == fx.layers[2].fp4_pk2_va &&
              w.dn_w.dim_3_stride == 1152u * 5120u && (w.up_w.tensor_config & (1u << 25u)) == 0u,
          "the EP4 up window is w1 | w3 of each expert, experts one pack stride apart, L0 caching on");
    DirectDecodeLayerWeights ragged = fx.layers[2];
    ragged.fp4_contiguous_w13       = false;
    for (uint32_t l = 0u; l < 96u; ++l) {
        const uint64_t base = 0x0000100B00000000ULL + uint64_t(l) * 0x4000000ULL + (l == 40u ? 0x100ULL : 0ULL);
        ragged.w1_pk_va[l] = base;
        ragged.w3_pk_va[l] = base + 0x1000000ULL;
        ragged.w1_st_va[l] = base + 0x2000000ULL;
        ragged.w3_st_va[l] = base + 0x2100000ULL;
        ragged.w2_pk_va[l] = base + 0x2200000ULL;
        ragged.w2_st_va[l] = base + 0x3000000ULL;
    }
    CHECK(!build_vmoe_ep4_layer_weights(ragged, fx.dims, w, &err) && err.find("non-uniform") != std::string::npos,
          "a pack whose experts are not one stride apart must be refused, never mis-indexed");

    // ---- Live engine steps: zero route reads and zero MoE drains on EP4 (2304) and TP4 (576) ----
    fx.kb = kb;
    for (uint32_t rank : {0u, 3u}) {
        check_vmoe_step(fx, kb, ep4, rank);
        check_vmoe_step(fx, kb, tp4, rank);
    }

    // ---- Fail closed: flag off, the ELF as built on TP4, a short scratch slab, no collapse ELF ----
    DirectDecodeConfig cfg_on = cfg;
    cfg_on.inline_vmoe        = true;
    auto roce_cb = [](uint64_t, uint64_t, size_t, std::string*) { return true; };
    const auto mb16 = make_synthetic_mme_bank(8u);
    auto try_attach = [&](const DirectDecodeConfig& c, const DirectDecodeKernelBank& k, DirectDecodeVmoeBinding b,
                          std::string& why) {
        DirectDecodeEngine eng;
        std::string ierr;
        if (!eng.init(c, fx.dims, DirectDecodeBackend::make_cpu_mock(), k, mb16, fx.layers, fx.ws, {}, roce_cb, {8u},
                      &ierr)) {
            why = "init: " + ierr;
            return false;
        }
        const bool ok = eng.attach_vmoe(b, &why);
        return ok && eng.vmoe_active(8u);
    };
    std::string why;
    CHECK(!try_attach(cfg, kb, make_vmoe_binding(fx, ep4), why) && why.find("off") != std::string::npos,
          "without BANZ_DSV41_DD_VMOE=1 the buckets must keep the RMW-MoE path");
    CHECK(!try_attach(cfg_on, kb, make_vmoe_binding(fx, tp4), why) && why.find("multiple of 256") != std::string::npos,
          "TP4 on the ELF as built must be refused with the kernel guard's reason");
    DirectDecodeVmoeBinding small = make_vmoe_binding(fx, ep4);
    small.scratch_bytes           = 4096ULL;
    CHECK(!try_attach(cfg_on, kb, small, why) && why.find("scratch") != std::string::npos,
          "a scratch slab too small for the bucket must be refused");
    CHECK(!try_attach(cfg_on, make_synthetic_kernel_bank(), make_vmoe_binding(fx, ep4), why) &&
              why.find("act_quant rows") != std::string::npos,
          "without the collapse ELF the stage cannot feed the Vector-MoE: refuse");
    CHECK(try_attach(cfg_on, kb, make_vmoe_binding(fx, ep4), why), ("EP4 attach on an 8 row bucket: " + why).c_str());

    // All or nothing: a slab that fits the 6 row bucket but not the 8 row one must leave neither on it
    // (the session frees the slab after a refusal).
    DirectDecodeEngine two;
    CHECK(two.init(cfg_on, fx.dims, DirectDecodeBackend::make_cpu_mock(), kb, mb16, fx.layers, fx.ws, {}, roce_cb,
                   {6u, 8u}, &err),
          err.c_str());
    DirectDecodeVmoeBinding fits6 = make_vmoe_binding(fx, ep4);
    fits6.scratch_bytes           = dd_vmoe_scratch_bytes(ep4, 6u, fx.dims.topk);
    CHECK(!two.attach_vmoe(fits6, &why) && why.find("8 row bucket") != std::string::npos && !two.vmoe_active(6u) &&
              !two.vmoe_active(8u),
          "a refused attach must leave every bucket on the RMW-MoE path");
    CHECK(two.attach_vmoe(make_vmoe_binding(fx, ep4), &why) && two.vmoe_active(6u) && two.vmoe_active(8u),
          ("a full-size slab must attach both buckets: " + why).c_str());
}

// ============================================================================
// Test 15: Spin-Then-Park Fan-Out Barrier (rapid and idle wakeups, no deadlock)
// ============================================================================

struct FanoutWork {
    uint32_t id   = 0u;
    bool     quit = false;
};

struct FanoutCrew {
    explicit FanoutCrew(uint32_t spin_us) : gate(4u, spin_us) {
        for (uint32_t i = 0u; i < 4u; ++i) {
            threads.emplace_back([this, i] { worker(i); });
        }
    }

    void worker(uint32_t i) {
        uint64_t   seen = 0u;
        FanoutWork w{};
        for (;;) {
            {
                std::unique_lock<std::mutex> lock(mu);
                gate.wait_work(lock, seen, w);
            }
            if (w.quit) return;
            if (w.id != last_id[i] + 1u) out_of_order.fetch_add(1u, std::memory_order_relaxed);
            last_id[i] = w.id;
            handled[i].fetch_add(1u, std::memory_order_relaxed);
            const std::lock_guard<std::mutex> lock(mu);
            gate.report_done();
        }
    }

    void run(uint32_t id) {
        std::unique_lock<std::mutex> lock(mu);
        gate.post(FanoutWork{id, false});
        gate.wait_all_done(lock);
    }

    void stop() {
        {
            const std::lock_guard<std::mutex> lock(mu);
            gate.post(FanoutWork{0u, true}, /*reset_done=*/false);
        }
        for (auto& t : threads) t.join();
    }

    std::mutex                           mu;
    FanoutBarrier<FanoutWork>            gate;
    std::array<uint32_t, 4>              last_id{};
    std::array<std::atomic<uint32_t>, 4> handled{};
    std::atomic<uint32_t>                out_of_order{0u};
    std::vector<std::thread>             threads;
};

// `rapid` back-to-back orders then `idle` orders spaced past the spin budget; false on a wrong count or order.
bool run_fanout_rounds(uint32_t spin_us, uint32_t rapid, uint32_t idle) {
    FanoutCrew crew(spin_us);
    uint32_t   id = 0u;
    for (uint32_t i = 0u; i < rapid; ++i) crew.run(++id);
    for (uint32_t i = 0u; i < idle; ++i) {
        std::this_thread::sleep_for(std::chrono::microseconds(4u * spin_us + 1500u));
        crew.run(++id);
    }
    crew.stop();
    bool ok = crew.out_of_order.load() == 0u;
    for (uint32_t i = 0u; i < 4u; ++i) ok = ok && crew.handled[i].load() == rapid + idle;
    return ok;
}

void test_fanout_spin_then_park() {
    CHECK(fanout_spin_us_parse(nullptr) == 200u && fanout_spin_us_parse("") == 200u &&
              fanout_spin_us_parse("abc") == 200u && fanout_spin_us_parse("150x") == 200u,
          "unset or malformed BANZ_DSV41_FANOUT_SPIN_US must give the 200 us default");
    CHECK(fanout_spin_us_parse("0") == 0u && fanout_spin_us_parse("300") == 300u &&
              fanout_spin_us_parse("999999") == kFanoutSpinMaxUs,
          "0 parks at once, a value is taken as is, and the budget is capped");
    set_test_env("BANZ_DSV41_FANOUT_SPIN_US", "275");
    CHECK(fanout_spin_us() == 275u, "the runner must read BANZ_DSV41_FANOUT_SPIN_US");
    set_test_env("BANZ_DSV41_FANOUT_SPIN_US", nullptr);

    // The spin itself: ready at once, never ready (bounded by the budget), and ready from another thread.
    CHECK(fanout_spin_until(0u, [] { return true; }) && !fanout_spin_until(0u, [] { return false; }),
          "a zero budget must poll exactly once");
    const auto t0 = std::chrono::steady_clock::now();
    CHECK(!fanout_spin_until(300u, [] { return false; }), "a spin that never turns ready must report it");
    const auto spun_us =
        std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - t0).count();
    CHECK(spun_us >= 300 && spun_us < 500000, "the spin must last its budget and then stop");
    std::atomic<bool> flag{false};
    std::thread setter([&] {
        std::this_thread::sleep_for(std::chrono::microseconds(200));
        flag.store(true, std::memory_order_release);
    });
    const bool caught = fanout_spin_until(kFanoutSpinMaxUs * 100u, [&] { return flag.load(std::memory_order_acquire); });
    setter.join();
    CHECK(caught, "a spin must see a flag another thread sets inside its budget");

    // The barrier under rapid and idle wakeups, at the default budget, with no spin at all, and at the cap.
    // A lost wakeup would hang a round forever, so the rounds run under a watchdog.
    std::atomic<int> result{-1};
    std::thread rounds([&] {
        const bool ok = run_fanout_rounds(kFanoutSpinDefaultUs, 3000u, 12u) && run_fanout_rounds(0u, 1500u, 6u) &&
                        run_fanout_rounds(kFanoutSpinMaxUs, 400u, 2u) && run_fanout_rounds(1u, 1500u, 6u);
        result.store(ok ? 1 : 0, std::memory_order_release);
    });
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(120);
    while (result.load(std::memory_order_acquire) < 0 && std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    if (result.load(std::memory_order_acquire) < 0) {
        std::fprintf(stderr, "FAIL: fan-out barrier deadlocked (a round never completed)\n");
        std::fflush(stderr);
        std::_Exit(1);
    }
    rounds.join();
    CHECK(result.load() == 1, "every worker must take every order exactly once, in order, rapid or idle");
}

// ============================================================================
// Test 15: Super-Boost #2 — Disjoint TPC Core Bands + Smart Cache-Inv Flags
// ============================================================================

void test_disjoint_tpc_cores_and_smart_cache_inv() {
    // 1. Env parsing defaults OFF (clean A/B) and turns ON when set to "1".
    set_test_env("BANZ_DSV41_DD_DISJOINT_TPC_CORES", nullptr);
    set_test_env("BANZ_DSV41_DD_SMART_CACHE_INV", nullptr);
    set_test_env("BANZ_DSV41_DD_EP4_PP_DYNAMIC_SKIP", nullptr);
    {
        const auto c = DirectDecodeConfig::from_env();
        CHECK(!c.disjoint_tpc_cores && !c.smart_cache_inv && !c.ep4_pp_dyn_skip,
              "Super-Boost #2/#4 flags must default OFF");
    }
    set_test_env("BANZ_DSV41_DD_DISJOINT_TPC_CORES", "1");
    set_test_env("BANZ_DSV41_DD_SMART_CACHE_INV", "1");
    set_test_env("BANZ_DSV41_DD_EP4_PP_DYNAMIC_SKIP", "1");
    {
        const auto c = DirectDecodeConfig::from_env();
        CHECK(c.disjoint_tpc_cores && c.smart_cache_inv && c.ep4_pp_dyn_skip,
              "Super-Boost #2/#4 flags must enable from env");
    }
    set_test_env("BANZ_DSV41_DD_DISJOINT_TPC_CORES", nullptr);
    set_test_env("BANZ_DSV41_DD_SMART_CACHE_INV", nullptr);
    set_test_env("BANZ_DSV41_DD_EP4_PP_DYNAMIC_SKIP", nullptr);

    auto op_tpc_mask = [](const ::ge::ChainOpSpec& op) -> uint32_t {
        if (op.engine_group != ::ge::kScalGroupTpc) return 0u;
        uint32_t boxes = 1u;
        for (int d = 0; d < 5; ++d) {
            const uint32_t g = op.tpc.grid_size[d];
            const uint32_t b = op.tpc.box_size[d];
            if (g <= 1u) continue;
            const uint32_t c = (b <= 1u) ? g : ((g - 1u) / b + 1u);
            boxes = std::min<uint32_t>(24u, boxes * c);
        }
        const uint32_t start = ((op.flags & ::ge::kChainOpExplicitTpcStart) != 0u) ? op.tpc_start_engine : 0u;
        uint32_t mask = 0u;
        for (uint32_t i = 0u; i < std::min<uint32_t>(boxes, 24u); ++i) {
            mask |= (1u << ((start + i) % 24u));
        }
        return mask;
    };
    auto find_op_by_isa = [](const std::vector<::ge::ChainOpSpec>& ops, uint64_t isa, size_t skip = 0u) -> int {
        size_t seen = 0u;
        for (size_t i = 0u; i < ops.size(); ++i) {
            if (ops[i].engine_group == ::ge::kScalGroupTpc && ops[i].tpc.kernel_text_hbm_va == isa) {
                if (seen == skip) return static_cast<int>(i);
                ++seen;
            }
        }
        return -1;
    };

    EngineFixture fx;
    const auto mb6 = make_synthetic_mme_bank(6u);
    DirectDecodeAttnSramLayout attn_sram{};
    std::string err;
    CHECK(DirectDecodeAttnSramLayout::build(0x1000FFFFFD000000ULL, kDirectDecodeG2TotalSramBytes, 6u,
                                            fx.dims, attn_sram, &err),
          ("attn SRAM layout failed: " + err).c_str());

    // 2. FFN-prep b=6: compare legacy pile-up (all on cores 0..5) vs disjoint core bands (0..5, 6..11, 12..17, 18, 19).
    DirectDecodeConfig cfg_off{};
    cfg_off.enabled = true;
    DirectDecodeConfig cfg_on = cfg_off;
    cfg_on.disjoint_tpc_cores = true;
    cfg_on.smart_cache_inv    = true;

    const auto ffn_off = detail_dag::build_ffn_prep_chain_ops(
        2u, 6u, 0u, fx.dims, cfg_off, attn_sram, fx.kb, mb6, fx.layers[2], fx.ws, fx.ws.comm_rx_hbm_va);
    const auto ffn_on = detail_dag::build_ffn_prep_chain_ops(
        2u, 6u, 0u, fx.dims, cfg_on, attn_sram, fx.kb, mb6, fx.layers[2], fx.ws, fx.ws.comm_rx_hbm_va);

    const int i_sh_off  = find_op_by_isa(ffn_off, fx.kb.shared_mid_f8.hbm_va);
    const int i_rt_off  = find_op_by_isa(ffn_off, fx.kb.router_f32.hbm_va);
    const int i_sk_off  = find_op_by_isa(ffn_off, fx.kb.hc_sinkhorn_f32.hbm_va);
    const int i_rm_off  = find_op_by_isa(ffn_off, fx.kb.route_rmw_i32.hbm_va);
    CHECK(i_sh_off >= 0 && i_rt_off >= 0 && i_sk_off >= 0 && i_rm_off >= 0, "legacy FFN ops missing");
    CHECK(op_tpc_mask(ffn_off[size_t(i_sh_off)]) == 0x00003Fu &&
              op_tpc_mask(ffn_off[size_t(i_rt_off)]) == 0x00003Fu &&
              op_tpc_mask(ffn_off[size_t(i_sk_off)]) == 0x000001u &&
              op_tpc_mask(ffn_off[size_t(i_rm_off)]) == 0x000001u,
          "legacy FFN must preserve core 0..5 placement when flag is OFF");

    const int i_sh_on = find_op_by_isa(ffn_on, fx.kb.shared_mid_f8.hbm_va);
    const int i_rt_on = find_op_by_isa(ffn_on, fx.kb.router_f32.hbm_va);
    const int i_sk_on = find_op_by_isa(ffn_on, fx.kb.hc_sinkhorn_f32.hbm_va);
    const int i_rm_on = find_op_by_isa(ffn_on, fx.kb.route_rmw_i32.hbm_va);
    CHECK(i_sh_on >= 0 && i_rt_on >= 0 && i_sk_on >= 0 && i_rm_on >= 0, "disjoint FFN ops missing");
    const uint32_t m_sh = op_tpc_mask(ffn_on[size_t(i_sh_on)]);
    const uint32_t m_rt = op_tpc_mask(ffn_on[size_t(i_rt_on)]);
    const uint32_t m_sk = op_tpc_mask(ffn_on[size_t(i_sk_on)]);
    const uint32_t m_rm = op_tpc_mask(ffn_on[size_t(i_rm_on)]);
    CHECK(m_sh == (0x3Fu << 6u),  "shared_mid_f8 must run on cores 6..11");
    CHECK(m_rt == (0x3Fu << 12u), "router_f32 must run on cores 12..17");
    CHECK(m_sk == (1u << 18u),    "mhc_sinkhorn_f32 must run on core 18");
    CHECK(m_rm == (1u << 19u),    "route_rmw_i32 set 0 must run on core 19");
    CHECK((m_sh & m_rt) == 0u && (m_sh & m_sk) == 0u && (m_sh & m_rm) == 0u &&
              (m_rt & m_sk) == 0u && (m_rt & m_rm) == 0u && (m_sk & m_rm) == 0u,
          "all 4 parallel FFN small-grid branches must have zero core collisions");

    // Smart cache-inv flag audit on FFN ops: router_f32 + mhc_sinkhorn skip D-cache; shared_mid_f8 keeps full inv.
    CHECK((ffn_on[size_t(i_rt_on)].flags & ::ge::kChainOpSkipDcacheInv) != 0u,
          "router_f32 must set kChainOpSkipDcacheInv when smart_cache_inv=1");
    CHECK((ffn_on[size_t(i_sk_on)].flags & ::ge::kChainOpSkipDcacheInv) != 0u,
          "mhc_sinkhorn must set kChainOpSkipDcacheInv when smart_cache_inv=1");
    CHECK((ffn_on[size_t(i_sh_on)].flags & (::ge::kChainOpSkipDcacheInv | ::ge::kChainOpSkipDltCacheInv)) == 0u,
          "shared_mid_f8 reads ffn_x_scale via scalar load and must keep full cache invalidation");
    CHECK((ffn_off[size_t(i_rt_off)].flags & (::ge::kChainOpSkipDcacheInv | ::ge::kChainOpSkipDltCacheInv)) == 0u,
          "smart_cache_inv=0 must leave all cache-inv skip flags clear");

    // 3. TP4 4-set route_rmw_i32 must fan out across cores 19, 20, 21, 22 with zero overlap.
    DirectDecodeDims dims_tp4 = fx.dims;
    dims_tp4.moe_tp_sharded = true;
    auto lw_tp4 = fx.layers[2];
    lw_tp4.local_n_experts = 384u;
    const auto ffn_tp4 = detail_dag::build_ffn_prep_chain_ops(
        2u, 6u, 0u, dims_tp4, cfg_on, attn_sram, fx.kb, mb6, lw_tp4, fx.ws, fx.ws.comm_rx_hbm_va);
    uint32_t route_union = 0u;
    for (uint32_t s = 0u; s < 4u; ++s) {
        const int idx = find_op_by_isa(ffn_tp4, fx.kb.route_rmw_i32.hbm_va, s);
        CHECK(idx >= 0, "TP4 route_rmw_i32 set missing");
        const uint32_t m = op_tpc_mask(ffn_tp4[size_t(idx)]);
        CHECK(m == (1u << (19u + s)), "TP4 route_rmw_i32 set s must pin to core 19+s");
        CHECK((route_union & m) == 0u, "TP4 route_rmw_i32 sets must not collide");
        route_union |= m;
    }

    // 4. Attention b=6: wob_quant on 0..5, attn_glue M0 + mla_pv_oq on 6..17, mhc_sinkhorn on 18 (zero overlap).
    const auto attn_on = detail_dag::build_attn_chain_ops(
        2u, 6u, fx.dims, cfg_on, attn_sram, fx.kb, mb6, fx.layers[2], fx.ws, fx.ws.comm_rx_hbm_va, fx.ws.comm_tx_hbm_va);
    const int i_ag0   = find_op_by_isa(attn_on, fx.kb.attn_glue_bf16.hbm_va, 0u);
    const int i_pvoq  = find_op_by_isa(attn_on, fx.kb.mla_pv_oq_bf16.hbm_va, 0u);
    const int i_wobq  = find_op_by_isa(attn_on, fx.kb.bf16_to_f8_row.hbm_va, 2u); // 0=normq, 1=woa_resc, 2=wob_quant
    const int i_ask   = find_op_by_isa(attn_on, fx.kb.hc_sinkhorn_f32.hbm_va, 0u);
    CHECK(i_ag0 >= 0 && i_pvoq >= 0 && i_wobq >= 0 && i_ask >= 0, "Attention ops missing");
    CHECK(op_tpc_mask(attn_on[size_t(i_ag0)]) == (0xFFFu << 6u),  "attn_glue M0 must run on cores 6..17");
    CHECK(op_tpc_mask(attn_on[size_t(i_pvoq)]) == (0xFFFu << 6u), "mla_pv_oq must run on cores 6..17");
    CHECK(op_tpc_mask(attn_on[size_t(i_wobq)]) == 0x00003Fu,      "wob_quant must run on cores 0..5");
    CHECK(op_tpc_mask(attn_on[size_t(i_ask)]) == (1u << 18u),     "attn mhc_sinkhorn must run on core 18");
    CHECK((op_tpc_mask(attn_on[size_t(i_wobq)]) & op_tpc_mask(attn_on[size_t(i_ask)])) == 0u,
          "wob_quant and attn mhc_sinkhorn must be on disjoint cores");

    // 5. Paged Attention b=6 Mode 1 (!oa_fp8): kv_prep_fused splits heads across 24 boxes (0-ULP exact).
    DirectDecodePagedAttnLayer pa{};
    pa.mla_attn.kernel_text_hbm_va = 0x1001600200000000ULL;
    pa.mla_attn.tensors.resize(11u);
    auto lw_bf16_oa = fx.layers[2];
    lw_bf16_oa.o_a_is_fp8 = false;
    std::vector<::ge::ChainOpSpec> pre_off, post_off, pre_on, post_on;
    detail_dag::build_paged_attn_chain_ops(2u, 6u, fx.dims, cfg_off, attn_sram, fx.kb, mb6, lw_bf16_oa, fx.ws, pa,
                                           fx.ws.comm_rx_hbm_va, fx.ws.comm_tx_hbm_va, pre_off, post_off);
    detail_dag::build_paged_attn_chain_ops(2u, 6u, fx.dims, cfg_on, attn_sram, fx.kb, mb6, lw_bf16_oa, fx.ws, pa,
                                           fx.ws.comm_rx_hbm_va, fx.ws.comm_tx_hbm_va, pre_on, post_on);
    const int i_kvp_off = find_op_by_isa(pre_off, fx.kb.kv_prep_fused_bf16.hbm_va);
    const int i_kvp_on  = find_op_by_isa(pre_on, fx.kb.kv_prep_fused_bf16.hbm_va);
    CHECK(i_kvp_off >= 0 && i_kvp_on >= 0, "kv_prep_fused missing");
    CHECK(op_tpc_mask(pre_off[size_t(i_kvp_off)]) == 0x000FFFu, "legacy Mode 1 kv_prep_fused uses 12 cores");
    CHECK(op_tpc_mask(pre_on[size_t(i_kvp_on)]) == 0xFFFFFFu,
          "disjoint_tpc_cores=1 Mode 1 kv_prep_fused must split heads across all 24 cores");

    // 6. Full DirectDecodeEngine init + step with BOTH flags ON across b=6 and b=8.
    for (uint32_t rows : {6u, 8u}) {
        const auto mb = make_synthetic_mme_bank(rows);
        auto backend = DirectDecodeBackend::make_cpu_mock();
        backend.read_route_meta_fn = [](const DirectDecodeBackend::RouteReadRequest&,
                                        DirectDecodeBackend::RoutePublish& pub, std::string*) {
            pub.n_cap8 = 9u;
            return true;
        };
        auto roce_cb = [](uint64_t, uint64_t, size_t, std::string*) { return true; };
        DirectDecodeEngine eng;
        CHECK(eng.init(cfg_on, fx.dims, backend, fx.kb, mb, fx.layers, fx.ws, {}, roce_cb, {rows}, &err),
              ("disjoint/smart_inv init failed: " + err).c_str());
        DirectDecodeStepRequest req{};
        req.bucket_rows = rows;
        req.active_rows = rows;
        req.world_size  = 4u;
        DirectDecodeStepStats stats{};
        CHECK(eng.try_step(req, &stats, &err), ("disjoint/smart_inv try_step failed: " + err).c_str());
        CHECK(stats.rmw_moe_chains_run == 40u, "expected 40 RMW-MoE chains with Super-Boost #2 flags ON");
    }
}

} // namespace

int main() {
    RUN_TEST(test_env_and_bucket_controls);
    RUN_TEST(test_sram_layouts_under_47mib);
    RUN_TEST(test_host_ecb_patch_zero_diffs);
    RUN_TEST(test_direct_pcie_fast_ar_4thread_parity);
    RUN_TEST(test_b6_and_b96_chain_topology_and_execution);
    RUN_TEST(test_fail_closed_fallbacks);
    RUN_TEST(test_mhc_pre_pairing_and_stage_input_q32);
    RUN_TEST(test_two_tier_route_binding);
    RUN_TEST(test_rmw_chunk_ring_and_warm_entries);
    RUN_TEST(test_warm_entry_proof_is_conservative);
    RUN_TEST(test_hbm_route_read_and_drain_elision);
    RUN_TEST(test_shared_expert_rank0_only);
    RUN_TEST(test_stage_norm_q32_fold);
    RUN_TEST(test_inline_vmoe_ep4_and_tp4);
    RUN_TEST(test_fanout_spin_then_park);
    RUN_TEST(test_disjoint_tpc_cores_and_smart_cache_inv);

    std::printf("\nSummary: %d passed, %d failed\n", g_passed, g_failed);
    return (g_failed == 0) ? 0 : 1;
}
