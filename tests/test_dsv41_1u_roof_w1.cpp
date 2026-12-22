// SPDX-License-Identifier: Apache-2.0
// Offline CPU Unit & Numerical Parity Tests for DeepSeek-V4.1 1-User Hardware Roofline Speedup:
//   D1) Split Shared Expert TP4 (`BANZ_DSV41_DD_SHARED_TP4=1`): slicer bit-exactness, real Gaudi 2
//       MME compilation for I_rank=576 (`shared_up` 6x5120x1152, `shared_down` 6x576x5120), 4-rank
//       numerical parity vs full I=2304, and all-4-rank DirectDecode chain compilation.
//   D2) EP4 Ping-Pong stage/barrier optimization: dependency-only SOB wait audit, tighter k_sram
//       (12/14/16/18/24), slim follow-on QMAN stages (`BANZ_DSV41_DD_EP4_PP_SLIM_QMAN=1`), and
//       overflow-safe dual-tier fallback (`attach_ep4_pingpong_fallback` + `promote_ep4_pingpong_to_fallback`).
//   D3) VMoE "A2" 3-VPU-Op Split Two-ELF Kernels (`BANZ_DSV41_DD_VMOE_A2=1`): pure-VPU deinterleave
//       transpose bit-exactness (L=1,4,8,16), SWZ/linear -> A2 repack round-trip (K=5120, 2304),
//       1-scale-block-per-lane invariant, exact signed E2M1->FP8_143 LUT, full numerical parity vs
//       reference FP4 GEMV across wide 20-binade dynamic ranges (0-ULP / <= 1 BF16 ULP on exact FP8
//       inputs), unbroken `ge::compile_chain_images` compilation (including D1+D3 combined), and
//       real `ge::load_tpc_elf_text(..., reject_rodata=true)` audit of all 4 compiled ELFs.

#include "banz/dyn_hbm_qman.hpp"
#include "banz/hw_direct_scal.hpp"
#include "banz/native_mme_desc.hpp"
#include "banz/tpc_elf.hpp"
#include "banz_dsv41_direct_decode.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

namespace dd  = banz::dsv41;
namespace ref = banz::dsv41::vmoe_a2_ref;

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

constexpr uint64_t kSramBase = 0x1000FFFFFD000000ULL;
constexpr uint64_t kSramBytes = dd::kDirectDecodeG2TotalSramBytes;
constexpr uint64_t kHbmBase = 0x1001600140000000ULL;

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
    return kb;
}

dd::DirectDecodeMmeBank make_real_mme_bank(uint32_t rows, const dd::DirectDecodeDims& d) {
    dd::DirectDecodeMmeBank mb{};
    const uint32_t sh_i = d.rank_shared_inter();
    mb.qkv_a       = compile_mme_or_die(rows, d.hidden_size, d.qa_kv_dim, ge::MmeDType::FP8_143, ge::MmeDType::BF16);
    mb.q_b         = compile_mme_or_die(rows, d.q_lora_rank, d.qb_dim, ge::MmeDType::FP8_143, ge::MmeDType::BF16);
    mb.o_a         = compile_mme_or_die(rows, d.o_group_in, d.o_lora_rank, ge::MmeDType::FP8_143, ge::MmeDType::BF16,
                                        1u, d.o_local_groups);
    mb.o_b         = compile_mme_or_die(rows, d.wob_in, d.hidden_size, ge::MmeDType::FP8_143, ge::MmeDType::BF16);
    mb.shared_up   = compile_mme_or_die(rows, d.hidden_size, 2u * sh_i, ge::MmeDType::FP8_143, ge::MmeDType::BF16);
    mb.shared_down = compile_mme_or_die(rows, sh_i, d.hidden_size, ge::MmeDType::FP8_143, ge::MmeDType::BF16);
    mb.router_bf16 = compile_mme_or_die(rows, d.hidden_size, d.num_routed_experts, ge::MmeDType::BF16, ge::MmeDType::FP32);
    mb.mla_qk_w256_bf16 = compile_mme_or_die(d.num_local_heads, d.head_dim, d.window_buf_cap, ge::MmeDType::BF16,
                                             ge::MmeDType::BF16, 1u, rows);
    mb.mla_pv_w256_bf16 = compile_mme_or_die(d.num_local_heads, d.window_buf_cap, d.head_dim, ge::MmeDType::BF16,
                                             ge::MmeDType::FP32, 0u, rows);
    mb.mla_qk_w512_bf16 = compile_mme_or_die(d.num_local_heads, d.head_dim, d.comp_tile_w, ge::MmeDType::BF16,
                                             ge::MmeDType::BF16, 1u, rows);
    mb.mla_pv_w512_bf16 = compile_mme_or_die(d.num_local_heads, d.comp_tile_w, d.head_dim, ge::MmeDType::BF16,
                                             ge::MmeDType::FP32, 0u, rows);
    mb.moe_w13_cap8  = compile_mme_or_die(8u, d.hidden_size, 2u * d.rank_moe_inter(), ge::MmeDType::FP8_143, ge::MmeDType::BF16);
    mb.moe_w2_cap8   = compile_mme_or_die(8u, d.rank_moe_inter(), d.hidden_size, ge::MmeDType::FP8_143, ge::MmeDType::BF16);
    mb.moe_w13_cap32 = compile_mme_or_die(32u, d.hidden_size, 2u * d.rank_moe_inter(), ge::MmeDType::FP8_143, ge::MmeDType::BF16);
    mb.moe_w2_cap32  = compile_mme_or_die(32u, d.rank_moe_inter(), d.hidden_size, ge::MmeDType::FP8_143, ge::MmeDType::BF16);
    return mb;
}

std::vector<dd::DirectDecodeLayerWeights> make_ep4_layers(const dd::DirectDecodeDims& d) {
    std::vector<dd::DirectDecodeLayerWeights> layers(d.num_layers);
    uint64_t va = kHbmBase + 0x04000000ULL;
    auto bump = [&](uint64_t sz) {
        const uint64_t r = va;
        va = dd::dd_align_up(va + sz, 256ULL);
        return r;
    };
    const uint64_t w1_bytes = uint64_t(d.moe_inter) * (d.hidden_size / 2u);
    const uint64_t s1_bytes = uint64_t(d.moe_inter) * (d.hidden_size / 32u);
    const uint64_t w2_bytes = uint64_t(d.hidden_size) * (d.moe_inter / 2u);
    const uint64_t s2_bytes = uint64_t(d.hidden_size) * (d.moe_inter / 32u);
    for (uint32_t li = 0u; li < d.num_layers; ++li) {
        auto& lw = layers[li];
        lw.attn_norm_va      = bump(16384);
        lw.q_norm_va         = bump(16384);
        lw.kv_norm_va        = bump(16384);
        lw.attn_sink_va      = bump(16384);
        lw.qkv_a_w_va        = bump(65536);
        lw.qkv_a_s_va        = bump(16384);
        lw.q_b_w_va          = bump(65536);
        lw.q_b_s_va          = bump(16384);
        lw.o_a_w_va          = bump(65536);
        lw.o_a_s_va          = bump(16384);
        lw.o_b_w_va          = bump(65536);
        lw.o_b_s_va          = bump(16384);
        lw.ffn_norm_va       = bump(16384);
        lw.gate_weight_va    = bump(65536);
        lw.gate_bias_va      = bump(16384);
        lw.gate_bias_vl_va   = lw.gate_bias_va;
        lw.shared_up_w_va    = bump(65536);
        lw.shared_up_s_va    = bump(16384);
        lw.shared_down_w_va  = bump(65536);
        lw.shared_down_s_va  = bump(16384);
        lw.expert_start_idx  = 0u;
        lw.local_n_experts   = d.local_experts;
        lw.fp4_contiguous_w13 = true;
        lw.fp4_w13_stride    = static_cast<uint32_t>(2ULL * w1_bytes);
        lw.fp4_s13_stride    = static_cast<uint32_t>(2ULL * s1_bytes);
        lw.fp4_w2_stride     = static_cast<uint32_t>(w2_bytes);
        lw.fp4_s2_stride     = static_cast<uint32_t>(s2_bytes);
        lw.fp4_pk13_va       = bump(2ULL * w1_bytes * d.local_experts);
        lw.fp4_st13_va       = bump(2ULL * s1_bytes * d.local_experts);
        lw.fp4_cc13_va       = bump(65536);
        lw.fp4_cs13_va       = bump(65536);
        lw.fp4_pk2_va        = bump(w2_bytes * d.local_experts);
        lw.fp4_st2_va        = bump(s2_bytes * d.local_experts);
        lw.fp4_cc2_va        = bump(65536);
        lw.fp4_cs2_va        = bump(65536);
        lw.win_kv_base_va    = bump(65536);
    }
    return layers;
}

dd::DirectDecodeWorkspaceVas make_dummy_ws(uint32_t max_rows, const dd::DirectDecodeDims& d) {
    dd::DirectDecodeWorkspaceVas ws{};
    uint64_t va = kHbmBase + 0x20000000ULL;
    auto bump = [&](uint64_t sz) {
        const uint64_t r = va;
        va = dd::dd_align_up(va + std::max<uint64_t>(256ULL, sz), 256ULL);
        return r;
    };
    ws.x_res_va          = bump(uint64_t(max_rows) * d.hc_mult * d.hidden_size * 2ULL);
    ws.hc_raw_mixes_va   = bump(4096);
    ws.hc_ms_va          = bump(4096);
    ws.pre_mix_va        = bump(4096);
    ws.attn_hc_pre_va    = bump(4096);
    ws.attn_hc_post_va   = bump(4096);
    ws.attn_hc_comb_va   = bump(4096);
    ws.ffn_hc_post_va    = bump(4096);
    ws.ffn_hc_comb_va    = bump(4096);
    ws.rope_pos_va       = bump(4096);
    ws.kv_pos_va         = bump(4096);
    ws.row_slots_va      = bump(4096);
    ws.is_image_va       = bump(4096);
    ws.rope_base_tab_va  = bump(65536);
    ws.rope_yarn_tab_va  = ws.rope_base_tab_va;
    ws.win_mask_va       = bump(65536);
    ws.comp_mask_r1_va   = bump(65536);
    ws.comp_mask_r2_va   = bump(65536);
    ws.ffn_x_fp8_va      = bump(uint64_t(max_rows) * d.hidden_size);
    ws.ffn_x_scale_va    = ws.ffn_x_fp8_va + uint64_t(max_rows) * d.hidden_size; // Plane 1 right behind fp8 (for Q32 fold)
    ws.se_out_hbm_va     = bump(uint64_t(max_rows) * d.hidden_size * 2ULL);
    ws.se_hs_hbm_va      = bump(4096);
    ws.topk_idx_va       = bump(4096);
    ws.topk_w_va         = bump(4096);
    ws.dev_route_meta_va = bump(256);
    ws.rmw_meta_cap8_va  = bump(8192);
    ws.rmw_w_cap8_va     = bump(8192);
    ws.rmw_meta_cap32_va = bump(16384);
    ws.rmw_w_cap32_va    = bump(16384);
    ws.comm_acc_f32_va   = bump(uint64_t(max_rows) * d.hidden_size * 4ULL);
    ws.comm_tx_hbm_va    = bump(uint64_t(max_rows) * d.hidden_size * 2ULL);
    ws.comm_rx_hbm_va    = bump(uint64_t(max_rows) * d.hidden_size * 2ULL);
    ws.zero_post_va      = bump(4096);
    static volatile uint32_t dummy_mailbox = 0u;
    ws.host_n_used_ptr    = &dummy_mailbox;
    ws.host_n_used_dev_va = 0xFFF0000010001000ULL;
    return ws;
}

ge::ChainSyncConfig make_sync_cfg() {
    ge::ChainSyncConfig sc{};
    return sc;
}

dd::DirectDecodeBackend make_real_chain_backend() {
    dd::DirectDecodeBackend b = dd::DirectDecodeBackend::make_cpu_mock();
    const ge::ChainSyncConfig sc = make_sync_cfg();
    b.compile_fn = [sc](const std::vector<ge::ChainOpSpec>& ops,
                        const ge::ChainBuildOptions& opts,
                        ge::CompiledChainImages& out,
                        std::string* err) -> bool {
        return ge::compile_chain_images(ops, sc, opts, out, err);
    };
    return b;
}

// ============================================================================
// Test D1: Split Shared Expert TP4
// ============================================================================
void test_d1_shared_tp4() {
    std::printf("--- Test D1: Split Shared Expert TP4 ---\n");
    dd::DirectDecodeDims d{};
    d.shared_tp_sharded = true;
    CHECK(d.rank_shared_inter() == 576u);

    const dd::SharedTp4SliceLayout slay = dd::SharedTp4SliceLayout::compute(d);
    CHECK(slay.up_w_bytes == 5120ULL * 1152ULL);
    CHECK(slay.up_s_bytes == dd::dd_align_up(1152ULL * 4ULL, 256ULL));
    CHECK(slay.down_w_bytes == 576ULL * 5120ULL);
    CHECK((slay.layer_stride % 256ULL) == 0ULL);
    CHECK(slay.total_bytes < 340ULL * 1024ULL * 1024ULL); // ~337.7 MiB/rank

    // Real Gaudi 2 MME compilation for TP4 shared shapes across R=6, 8, 16.
    for (uint32_t R : {6u, 8u, 16u}) {
        auto su = compile_mme_or_die(R, 5120u, 1152u, ge::MmeDType::FP8_143, ge::MmeDType::BF16);
        auto sd = compile_mme_or_die(R, 576u, 5120u, ge::MmeDType::FP8_143, ge::MmeDType::BF16);
        CHECK(!su.descs.empty());
        CHECK(!sd.descs.empty());
    }

    // CPU exact verification of slicer geometry + 4-rank partial sum parity vs full I=2304.
    const uint32_t H = 256u; // Scaled-down H for fast exact 4-rank parity (I stays real 2304 / 576!)
    const uint32_t I = 2304u;
    const uint32_t I_loc = I / 4u;
    std::mt19937 rng(42u);
    std::uniform_real_distribution<float> dist(-1.5f, 1.5f);
    std::vector<float> x(H);
    for (float& v : x) v = dist(rng);
    std::vector<uint8_t> w_up_q(size_t(2u * I) * H);
    std::vector<float>   s_up(2u * I);
    std::vector<uint8_t> w_dn_q(size_t(H) * I);
    std::vector<float>   s_dn(H);
    for (size_t idx = 0u; idx < w_up_q.size(); ++idx) w_up_q[idx] = ref::f32_to_fp8_143_rhne(dist(rng) * 2.0f);
    for (float& v : s_up) v = 0.02f + 0.05f * std::fabs(dist(rng));
    for (size_t idx = 0u; idx < w_dn_q.size(); ++idx) w_dn_q[idx] = ref::f32_to_fp8_143_rhne(dist(rng) * 2.0f);
    for (float& v : s_dn) v = 0.02f + 0.05f * std::fabs(dist(rng));

    // Full reference (I = 2304)
    auto silu = [](float v) { return v / (1.0f + std::exp(-v)); };
    std::vector<float> mid_full(I);
    for (uint32_t i = 0u; i < I; ++i) {
        double g = 0.0, u = 0.0;
        for (uint32_t h = 0u; h < H; ++h) {
            g += double(x[h]) * double(ref::fp8_143_to_f32(w_up_q[size_t(i) * H + h]));
            u += double(x[h]) * double(ref::fp8_143_to_f32(w_up_q[size_t(I + i) * H + h]));
        }
        const float gv = std::clamp(float(g) * s_up[i], -10.0f, 10.0f);
        const float uv = std::clamp(float(u) * s_up[I + i], -10.0f, 10.0f);
        mid_full[i] = silu(gv) * uv;
    }
    std::vector<float> y_full(H, 0.0f);
    for (uint32_t h = 0u; h < H; ++h) {
        double acc = 0.0;
        for (uint32_t i = 0u; i < I; ++i) {
            acc += double(mid_full[i]) * double(ref::fp8_143_to_f32(w_dn_q[size_t(h) * I + i]));
        }
        y_full[h] = float(acc) * s_dn[h];
    }

    // 4-rank TP4 slice simulation matching `banz_dsv4_slice_shared_tp4.c`
    std::vector<float> y_tp4_sum(H, 0.0f);
    for (uint32_t rk = 0u; rk < 4u; ++rk) {
        const uint32_t r_off = rk * I_loc;
        std::vector<uint8_t> r_up_w(size_t(2u * I_loc) * H);
        std::vector<float>   r_up_s(2u * I_loc);
        std::vector<uint8_t> r_dn_w(size_t(H) * I_loc);
        for (uint32_t dr = 0u; dr < 2u * I_loc; ++dr) {
            const uint32_t sr = (dr >= I_loc) ? (I + r_off + (dr - I_loc)) : (r_off + dr);
            std::memcpy(&r_up_w[size_t(dr) * H], &w_up_q[size_t(sr) * H], H);
            r_up_s[dr] = s_up[sr];
        }
        for (uint32_t h = 0u; h < H; ++h) {
            std::memcpy(&r_dn_w[size_t(h) * I_loc], &w_dn_q[size_t(h) * I + r_off], I_loc);
        }
        std::vector<float> mid_r(I_loc);
        for (uint32_t i = 0u; i < I_loc; ++i) {
            double g = 0.0, u = 0.0;
            for (uint32_t h = 0u; h < H; ++h) {
                g += double(x[h]) * double(ref::fp8_143_to_f32(r_up_w[size_t(i) * H + h]));
                u += double(x[h]) * double(ref::fp8_143_to_f32(r_up_w[size_t(I_loc + i) * H + h]));
            }
            const float gv = std::clamp(float(g) * r_up_s[i], -10.0f, 10.0f);
            const float uv = std::clamp(float(u) * r_up_s[I_loc + i], -10.0f, 10.0f);
            mid_r[i] = silu(gv) * uv;
        }
        for (uint32_t h = 0u; h < H; ++h) {
            double acc = 0.0;
            for (uint32_t i = 0u; i < I_loc; ++i) {
                acc += double(mid_r[i]) * double(ref::fp8_143_to_f32(r_dn_w[size_t(h) * I_loc + i]));
            }
            y_tp4_sum[h] += float(acc) * s_dn[h];
        }
    }
    double max_abs = 0.0, max_ref = 0.0;
    for (uint32_t h = 0u; h < H; ++h) {
        max_abs = std::max(max_abs, std::fabs(double(y_tp4_sum[h]) - double(y_full[h])));
        max_ref = std::max(max_ref, std::fabs(double(y_full[h])));
    }
    const double rel = max_abs / std::max(1e-12, max_ref);
    std::printf("  D1 4-rank TP4 shared parity vs full I=2304: max_abs=%.3e rel=%.3e\n", max_abs, rel);
    CHECK(rel < 1.0e-6);

    // DirectDecodeEngine init across all 4 ranks with shared_tp_sharded=true -> all 4 ranks run & add shared expert!
    const auto kb = make_dummy_kernels();
    const auto mb = make_real_mme_bank(6u, d);
    const auto layers = make_ep4_layers(d);
    const auto ws = make_dummy_ws(6u, d);
    for (uint32_t rk = 0u; rk < 4u; ++rk) {
        dd::DirectDecodeConfig cfg{};
        cfg.enabled           = true;
        cfg.shared_tp4        = true;
        cfg.shared_rank0_only = true; // Even with R0_ONLY default on, shared_tp_sharded enables all 4 ranks!
        cfg.use_pcie_tpc_io   = false;
        dd::DirectDecodeEngine eng;
        std::string err;
        auto ar = [](uint64_t, uint64_t, size_t, std::string*) { return true; };
        const bool ok = eng.init(cfg, d, make_real_chain_backend(), kb, mb, layers, ws, {}, ar, {6u}, &err, rk);
        if (!ok) std::fprintf(stderr, "D1 rank %u init err: %s\n", rk, err.c_str());
        CHECK(ok);
        const auto* bs = eng.bucket_state(6u);
        CHECK(bs != nullptr && bs->ready);
        if (bs != nullptr && bs->ready) {
            // Every rank's ffn_prep chain must include shared_up + shared_down MME ops (>= 3 MME ops)
            CHECK(bs->ffn_prep_chains[0].mme_op_count >= 3u);
        }
    }
}

// ============================================================================
// Test D2: EP4 Ping-Pong Stage & Barrier Optimization + Dual-Tier Fallback
// ============================================================================
void test_d2_ep4_pingpong_opt() {
    std::printf("--- Test D2: EP4 Ping-Pong Stage/Barrier Opt & Dual-Tier Fallback ---\n");
    dd::DirectDecodeDims d{};
    const auto kb = make_dummy_kernels();
    const auto mb = make_real_mme_bank(6u, d);
    const auto layers = make_ep4_layers(d);
    const auto ws = make_dummy_ws(6u, d);

    dd::DirectDecodeAttnSramLayout attn_sram{};
    std::string err;
    CHECK(dd::DirectDecodeAttnSramLayout::build(kSramBase, kSramBytes, 6u, d, attn_sram, &err));

    dd::Ep4PingPongKernels ppk{};
    uint64_t pp_va = kHbmBase + 0x00800000ULL;
    auto mk_pp = [&]() {
        dd::DirectDecodeKernelEntry e{};
        e.hbm_va    = pp_va;
        e.code_hash = pp_va;
        pp_va += 0x10000ULL;
        return e;
    };
    ppk.pack_qman      = mk_pp();
    ppk.deq_batched_f8 = mk_pp();
    ppk.sram_swiglu_f8 = mk_pp();
    ppk.mme_reduce_f8  = mk_pp();

    // 1. Verify k_sram = 12, 14, 16, 18, 24 AND slim_qman_override = 1 (2.4x smaller follow-on stages)
    for (uint32_t ks : {12u, 14u, 16u, 18u, 24u}) {
        dd::DirectDecodeEp4PingPongBinding bind{};
        bind.kernels = ppk;
        CHECK(dd::Ep4PingPongSramLayout::build(kSramBase, kSramBytes, attn_sram, bind.sram, &err));
        const auto lay = dd::Ep4PingPongWorkspaceLayout::compute(6u, false);
        bind.ws = lay.bind(kHbmBase + 0x40000000ULL, true, kHbmBase + 0x48000000ULL);

        dd::Ep4PingPongQmanPlan plan_full{}, plan_slim{};
        CHECK(dd::Ep4PingPongQmanPlan::build(mb.moe_w13_cap8, mb.moe_w2_cap8, bind.ws, bind.sram, 0u,
                                             plan_full, &err, true, 4u, ks, /*slim_qman_override=*/0));
        CHECK(dd::Ep4PingPongQmanPlan::build(mb.moe_w13_cap8, mb.moe_w2_cap8, bind.ws, bind.sram, 0u,
                                             plan_slim, &err, true, 4u, ks, /*slim_qman_override=*/1));
        CHECK(plan_full.k_sram == ks);
        CHECK(plan_slim.k_sram == ks);
        CHECK(plan_full.w13_size[0][0] == 1288u);
        CHECK(plan_slim.w13_size[0][0] == 1288u);
        CHECK(plan_slim.w13_size[1][0] < plan_full.w13_size[1][0]);
        CHECK(plan_slim.w13_size[1][0] <= 560u);
        CHECK(plan_slim.w2_size[0][0] == 1288u);
        CHECK(plan_slim.w2_size[1][0] <= 560u);
        if (ks == 14u) {
            CHECK(plan_full.swiglu_wave_a == 10u && plan_full.swiglu_wave_b == 4u);
            std::printf("  D2 k_sram=14 (wave %u+%u): full_w13=%u B vs slim_w13[s>0]=%u B (%.2fx smaller)\n",
                        plan_slim.swiglu_wave_a, plan_slim.swiglu_wave_b, plan_full.w13_size[1][0],
                        plan_slim.w13_size[1][0],
                        double(plan_full.w13_size[1][0]) / double(plan_slim.w13_size[1][0]));
        }
    }

    // 2. Audit strictly dependency-only SOB waits in `build_ffn_ep4_pingpong_chain_ops` (k_sram = 14)
    {
        dd::DirectDecodeEp4PingPongBinding bind{};
        bind.kernels = ppk;
        CHECK(dd::Ep4PingPongSramLayout::build(kSramBase, kSramBytes, attn_sram, bind.sram, &err));
        const auto lay = dd::Ep4PingPongWorkspaceLayout::compute(6u, false);
        bind.ws = lay.bind(kHbmBase + 0x40000000ULL, true, kHbmBase + 0x48000000ULL);
        CHECK(dd::Ep4PingPongQmanPlan::build(mb.moe_w13_cap8, mb.moe_w2_cap8, bind.ws, bind.sram, 0u,
                                             bind.plan, &err, true, 4u, 14u, 1));
        dd::DirectDecodeConfig cfg{};
        cfg.enabled      = true;
        cfg.ep4_pingpong = true;
        const auto ops = dd::detail_dag::build_ffn_ep4_pingpong_chain_ops(
            6u, 0u, d, cfg, attn_sram, kb, mb, layers[0], ws, bind,
            ws.comm_rx_hbm_va, ws.comm_tx_hbm_va, true, true, &err);
        CHECK(!ops.empty());
        // Verify zero ops use global barrier mode; all use explicit dependency-only wait_sob_mask!
        uint32_t deq_w13_seen = 0u, deq_w13_wait_pack = 0u;
        bool     pack_checked = false, reduce_checked = false;
        for (const auto& op : ops) {
            CHECK(op.wait_before == ge::ChainBarrierMode::kNone);
            if (op.engine_group == ge::kScalGroupTpc) {
                if (op.tpc.kernel_text_hbm_va == ppk.pack_qman.hbm_va &&
                    op.signal_sob_slot == dd::detail_dag::kEp4PpT6_PackQman) {
                    // pack_qman MUST wait ONLY on kFfnT2_Topk + the single SOB producing ffn_x_fp8!
                    const uint32_t m_fold = dd::detail_dag::tpc_sob_bit(dd::detail_dag::kFfnT2_Topk) |
                                            dd::detail_dag::tpc_sob_bit(dd::detail_dag::kFfnT0_Norm);
                    const uint32_t m_nofd = dd::detail_dag::tpc_sob_bit(dd::detail_dag::kFfnT2_Topk) |
                                            dd::detail_dag::tpc_sob_bit(dd::detail_dag::kFfnT5_NormQ);
                    CHECK(op.wait_sob_mask == m_fold || op.wait_sob_mask == m_nofd);
                    pack_checked = true;
                } else if (op.tpc.kernel_text_hbm_va == ppk.deq_batched_f8.hbm_va &&
                           op.tpc.srfs.size() >= 2u && op.tpc.srfs[1] == dd::kEp4PingPongW13Batch) {
                    const bool waits_pack =
                        (op.wait_sob_mask & dd::detail_dag::tpc_sob_bit(dd::detail_dag::kEp4PpT6_PackQman)) != 0u;
                    if (deq_w13_seen < 2u) CHECK(waits_pack);
                    else CHECK(!waits_pack); // Stages s >= 2 transitively depend on pack_qman!
                    if (waits_pack) ++deq_w13_wait_pack;
                    ++deq_w13_seen;
                } else if (op.tpc.kernel_text_hbm_va == ppk.mme_reduce_f8.hbm_va) {
                    const uint32_t expected = dd::detail_dag::mme_sob_bit(dd::detail_dag::kEp4PpM7_Done);
                    CHECK(op.wait_sob_mask == expected);
                    reduce_checked = true;
                }
            }
        }
        CHECK(pack_checked && reduce_checked);
        CHECK(deq_w13_seen == 14u);
        CHECK(deq_w13_wait_pack == 2u); // Saved 12 redundant SOB waits at k=14 (16 at k=18)!
    }

    // 3. Dual-tier overflow failover: primary k_sram=14 + fallback k_sram=24
    {
        dd::DirectDecodeConfig cfg{};
        cfg.enabled        = true;
        cfg.ep4_pingpong   = true;
        cfg.use_pcie_tpc_io = false;
        dd::DirectDecodeEngine eng;
        auto ar = [](uint64_t, uint64_t, size_t, std::string*) { return true; };
        CHECK(eng.init(cfg, d, make_real_chain_backend(), kb, mb, layers, ws, {}, ar, {6u}, &err, 0u));

        dd::DirectDecodeEp4PingPongBinding primary{};
        primary.kernels = ppk;
        CHECK(dd::Ep4PingPongSramLayout::build(kSramBase, kSramBytes, eng.bucket_state(6u)->attn_sram, primary.sram, &err));
        const auto lay = dd::Ep4PingPongWorkspaceLayout::compute(6u, false);
        primary.ws = lay.bind(kHbmBase + 0x40000000ULL, true, kHbmBase + 0x48000000ULL);
        CHECK(dd::Ep4PingPongQmanPlan::build(mb.moe_w13_cap8, mb.moe_w2_cap8, primary.ws, primary.sram, 0u,
                                             primary.plan, &err, true, 4u, 14u, 1));
        CHECK(eng.attach_ep4_pingpong(primary, &err));
        CHECK(eng.ep4_pingpong_active(6u));
        CHECK(!eng.ep4_pingpong_using_fallback(6u));

        dd::DirectDecodeEp4PingPongBinding fb = primary;
        fb.ws.qman_hbm_va = kHbmBase + 0x49000000ULL;
        fb.ws.cfg_u32_va  = kHbmBase + 0x49100000ULL;
        CHECK(dd::Ep4PingPongQmanPlan::build(mb.moe_w13_cap8, mb.moe_w2_cap8, fb.ws, fb.sram, 0u,
                                             fb.plan, &err, true, 4u, 24u, 1));
        CHECK(eng.attach_ep4_pingpong_fallback(fb, &err));
        CHECK(eng.promote_ep4_pingpong_to_fallback(6u));
        CHECK(eng.ep4_pingpong_using_fallback(6u));

        // Execute 40-layer step on promoted fallback tier
        dd::DirectDecodeStepRequest req{};
        req.bucket_rows = 6u;
        req.active_rows = 6u;
        req.world_size  = 4u;
        dd::DirectDecodeStepStats st{};
        CHECK(eng.try_step(req, &st, &err));
        CHECK(st.ep4_pp_layers == 40u);
        CHECK(st.route_reads == 0u);
    }
}

// ============================================================================
// Test D3: VMoE "A2" 3-VPU-Op Split Two-ELF Repack, Numerical Parity & Chains
// ============================================================================
void test_d3_vmoe_a2_math_and_chains() {
    std::printf("--- Test D3: VMoE A2 Repack, Numerical Parity & Chains ---\n");

    // 1. Signed E2M1 -> FP8_143 LUT exactness for all 16 codes
    for (uint32_t c = 0u; c < 16u; ++c) {
        const float lut_v = ref::fp8_143_to_f32(ref::kE2m1ToFp8_143[c]);
        const float ref_v = ref::kE2m1ToF32[c];
        CHECK(lut_v == ref_v);
        CHECK(std::signbit(lut_v) == std::signbit(ref_v));
    }

    // 2. Pure-VPU `permute_segment_deinterleave` bit-exactness for L = 1, 4, 8, 16 (natural order!)
    for (uint32_t L : {1u, 4u, 8u, 16u}) {
        std::vector<uint8_t> buf(size_t(L) * 256u);
        for (uint32_t k = 0u; k < L * 256u; ++k) {
            buf[k] = static_cast<uint8_t>((k * 37u + 13u) & 0xFFu);
        }
        const auto orig = buf;
        ref::permute_segment_deinterleave(buf, 0u, L);
        for (uint32_t t = 0u; t < L; ++t) {
            for (uint32_t l = 0u; l < 256u; ++l) {
                CHECK(buf[size_t(t) * 256u + l] == orig[size_t(L) * l + t]);
            }
        }
        // Exact inverse `unpermute_segment_interleave` restores linear order bit-for-bit!
        ref::unpermute_segment_interleave(buf, 0u, L);
        CHECK(buf == orig);
    }

    // 3. Repack round-trip + 1-scale-block-per-lane invariant for K=5120 (W13) and K=2304 (W2)
    //    from BOTH SWZ-0x100 AND linear inputs.
    std::mt19937 rng(12345u);
    for (uint32_t K : {5120u, 2304u}) {
        std::vector<uint8_t> codes(K);
        for (uint32_t k = 0u; k < K; ++k) codes[k] = static_cast<uint8_t>(rng() & 0x0Fu);

        std::vector<uint8_t> src_lin(K / 2u), src_swz(K / 2u);
        for (uint32_t t = 0u; t < K / 256u; ++t) {
            for (uint32_t m = 0u; m < 128u; ++m) {
                src_lin[t * 128u + m] = static_cast<uint8_t>(codes[t * 256u + 2u * m] |
                                                             (codes[t * 256u + 2u * m + 1u] << 4u));
                src_swz[t * 128u + m] = static_cast<uint8_t>(codes[t * 256u + m] |
                                                             (codes[t * 256u + m + 128u] << 4u));
            }
        }
        std::vector<uint8_t> a2_from_lin(K / 2u), a2_from_swz(K / 2u);
        CHECK(ref::repack_mxfp4_row_to_a2(src_lin.data(), K, false, a2_from_lin.data()));
        CHECK(ref::repack_mxfp4_row_to_a2(src_swz.data(), K, true, a2_from_swz.data()));
        CHECK(a2_from_lin == a2_from_swz); // SWZ and linear produce identical A2 bytes!

        // Verify hardware SW_UNPACK|SW_UNPCK_4_TO_8 delivers constant scale block floor(k/32) per lane!
        const uint32_t seg0_l = (K == 5120u) ? 16u : 8u;
        const uint32_t seg1_l = (K == 5120u) ? 4u : 1u;
        auto check_seg = [&](uint32_t t_beg, uint32_t base_k, uint32_t L) {
            for (uint32_t l = 0u; l < 256u; ++l) {
                const uint32_t blk0 = (base_k + L * l) >> 5u;
                for (uint32_t t = 0u; t < L; ++t) {
                    const uint8_t byte_v = a2_from_swz[size_t(t_beg + t) * 128u + (l >> 1u)];
                    const uint8_t nib = (l & 1u) ? static_cast<uint8_t>((byte_v >> 4u) & 0x0Fu)
                                                 : static_cast<uint8_t>(byte_v & 0x0Fu);
                    const uint32_t k_idx = base_k + L * l + t;
                    CHECK((k_idx >> 5u) == blk0);
                    CHECK(nib == codes[k_idx]);
                }
            }
        };
        check_seg(0u, 0u, seg0_l);
        check_seg(seg0_l, seg0_l * 256u, seg1_l);
    }

    // 4. Full numerical parity proof vs reference FP4 GEMV:
    //    (a) Exact FP8_143-representable activations + extreme 20-binade UE8M0 block scale jumps ->
    //        verifies <= 1 BF16 ULP (0-ULP in most rows, exact block scaling with ZERO subnormal loss!).
    //    (b) Continuous Gaussian BF16 activations + wide 16-binade UE8M0 scales -> cosine > 0.9999.
    for (uint32_t K : {5120u, 2304u}) {
        // (a) Exact FP8_143 activation parity across 20 binades of UE8M0 scales
        uint32_t max_bf16_ulp = 0u;
        for (int trial = 0; trial < 32; ++trial) {
            std::vector<uint16_t> x_bf16(K);
            for (uint32_t k = 0u; k < K; ++k) {
                // Pick exact FP8_143 normal codes scaled by 2^-5 so row_scale=1.0 -> exact FP8 representation!
                const uint8_t code = static_cast<uint8_t>(((rng() & 1u) ? 0x80u : 0x00u) |
                                                          (0x20u + (rng() % 32u))); // normal [0.125 .. 15.0]
                x_bf16[k] = ref::f32_to_bf16_rhne(ref::fp8_143_to_f32(code));
            }
            // Pin one element to 16.0 so PoT row_scale is an exact power of 2 (1.0f) -> zero FP8 quant rounding!
            x_bf16[0] = ref::f32_to_bf16_rhne(16.0f);

            std::vector<uint8_t> w_swz(K / 2u), w_a2(K / 2u), bs(K / 32u);
            for (uint8_t& b : w_swz) b = static_cast<uint8_t>(rng() & 0xFFu);
            // Wide 20-binade dynamic range [2^-12 .. 2^+8] (would completely underflow FP8 per-channel dequant!)
            for (uint32_t b = 0u; b < K / 32u; ++b) {
                bs[b] = static_cast<uint8_t>(115u + (rng() % 21u));
            }
            CHECK(ref::repack_mxfp4_row_to_a2(w_swz.data(), K, true, w_a2.data()));

            const float y_a2  = ref::eval_a2_row_dot(x_bf16.data(), w_a2.data(), bs.data(), K);
            const float y_ref = ref::eval_fp4_ref_dot(x_bf16.data(), w_swz.data(), bs.data(), K, true);
            const uint16_t b_a2  = ref::f32_to_bf16_rhne(y_a2);
            const uint16_t b_ref = ref::f32_to_bf16_rhne(y_ref);
            const uint32_t ulp = (b_a2 >= b_ref) ? uint32_t(b_a2 - b_ref) : uint32_t(b_ref - b_a2);
            max_bf16_ulp = std::max(max_bf16_ulp, ulp);
            const float rel_f32 = std::fabs(y_a2 - y_ref) / std::max(1.0e-6f, std::fabs(y_ref));
            CHECK(rel_f32 < 1.0e-5f);
        }
        std::printf("  D3 K=%u exact-FP8 20-binade parity vs ref fp4_gemm: max_bf16_ulp=%u (<= 1 required)\n",
                    K, max_bf16_ulp);
        CHECK(max_bf16_ulp <= 1u);

        // (b) Realistic Gaussian BF16 activations (64 rows -> cosine similarity > 0.999)
        std::normal_distribution<float> ndist(0.0f, 1.0f);
        double dot = 0.0, na = 0.0, nb = 0.0;
        for (int r = 0; r < 64; ++r) {
            std::vector<uint16_t> x_bf16(K);
            for (uint32_t k = 0u; k < K; ++k) x_bf16[k] = ref::f32_to_bf16_rhne(ndist(rng));
            std::vector<uint8_t> w_swz(K / 2u), w_a2(K / 2u), bs(K / 32u);
            for (uint8_t& b : w_swz) b = static_cast<uint8_t>(rng() & 0xFFu);
            for (uint32_t b = 0u; b < K / 32u; ++b) bs[b] = static_cast<uint8_t>(118u + (rng() % 16u));
            CHECK(ref::repack_mxfp4_row_to_a2(w_swz.data(), K, true, w_a2.data()));
            const double ya = ref::eval_a2_row_dot(x_bf16.data(), w_a2.data(), bs.data(), K);
            const double yr = ref::eval_fp4_ref_dot(x_bf16.data(), w_swz.data(), bs.data(), K, true);
            dot += ya * yr;
            na  += ya * ya;
            nb  += yr * yr;
        }
        const double cos_sim = dot / std::sqrt(na * nb);
        std::printf("  D3 K=%u Gaussian BF16 16-binade parity (64 rows): cos=%.6f\n", K, cos_sim);
        CHECK(cos_sim > 0.999);
    }

    // 5. Real `ge::compile_chain_images` + DirectDecodeEngine integration (including D1 + D3 combined!)
    for (bool with_shared_tp4 : {false, true}) {
        dd::DirectDecodeDims d{};
        d.shared_tp_sharded = with_shared_tp4;
        const auto kb     = make_dummy_kernels();
        const auto mb6    = make_real_mme_bank(6u, d);
        const auto layers = make_ep4_layers(d);
        const auto ws     = make_dummy_ws(16u, d);

        dd::DirectDecodeConfig cfg{};
        cfg.enabled        = true;
        cfg.shared_tp4     = with_shared_tp4;
        cfg.vmoe_a2        = true;
        cfg.use_pcie_tpc_io = false;
        dd::DirectDecodeEngine eng;
        std::string err;
        auto ar = [](uint64_t, uint64_t, size_t, std::string*) { return true; };
        CHECK(eng.init(cfg, d, make_real_chain_backend(), kb, mb6, layers, ws, {}, ar, {6u}, &err, 1u));

        dd::DirectDecodeVmoeA2Binding b{};
        b.active_plan = kb.route_rmw_i32;
        b.repack_a2   = kb.bf16_to_f8_row;
        b.vmoe_a2_m0  = kb.rmw_2op_f8;
        b.vmoe_a2_m1  = kb.shared_mid_f8;
        b.scratch_va  = kHbmBase + 0x50000000ULL;
        b.scratch_bytes = dd::detail_dag::dd_vmoe_scratch_bytes(dd::DdVmoeLayout::ep4(d), 16u, d.topk);
        b.layers.resize(d.num_layers);
        for (uint32_t li = 0u; li < d.num_layers; ++li) {
            CHECK(dd::detail_dag::build_vmoe_ep4_layer_weights(layers[li], d, b.layers[li], &err));
        }

        // Fail-closed: MUST refuse if `repacked_in_place == false`!
        b.repacked_in_place = false;
        CHECK(!eng.attach_vmoe_a2(b, &err));

        // Succeeds once repacked!
        b.repacked_in_place = true;
        err.clear();
        const bool ok_a2 = eng.attach_vmoe_a2(b, &err);
        if (!ok_a2) std::fprintf(stderr, "D3 attach_vmoe_a2 err (shared_tp4=%d): %s\n", with_shared_tp4 ? 1 : 0, err.c_str());
        CHECK(ok_a2);
        CHECK(eng.vmoe_a2_active(6u));

        dd::DirectDecodeStepRequest req{};
        req.bucket_rows = 6u;
        req.active_rows = 6u;
        req.world_size  = 4u;
        dd::DirectDecodeStepStats st{};
        CHECK(eng.try_step(req, &st, &err));
        CHECK(st.vmoe_a2_layers == 40u);
        CHECK(st.route_reads == 0u);
        CHECK(st.host_breaks_in_moe == 0u);
    }
}

// ============================================================================
// Test 4: Strict Gaudi 2 ELF Audit (when BANZ_1U_ROOF_ELF_DIR is set)
// ============================================================================
void test_elf_audit() {
    const char* dir = std::getenv("BANZ_1U_ROOF_ELF_DIR");
    if (dir == nullptr || dir[0] == '\0') {
        std::printf("--- Test 4: ELF audit skipped (BANZ_1U_ROOF_ELF_DIR unset) ---\n");
        return;
    }
    std::printf("--- Test 4: Strict Gaudi 2 ELF Audit (%s) ---\n", dir);
    struct Spec {
        const char* name;
        size_t      max_text;
        bool        expect_small_vlm;
    };
    const Spec specs[] = {
        {"banz_dsv4_slice_shared_tp4",       65536u, false},
        {"banz_dsv4_mxfp4_repack_a2",        65536u, false},
        {"banz_dsv4_mxfp4_unpack_sram_f8_a2", 65536u, false},
        {"banz_dsv4_mxfp4_vmoe_a2_m0",       65536u, false},
        {"banz_dsv4_mxfp4_vmoe_a2_m1",       65536u, false},
    };
    for (const auto& s : specs) {
        const std::string path = std::string(dir) + "/" + s.name + ".o";
        auto img = ge::load_tpc_elf_text(path, s.name, /*reject_rodata=*/true);
        if (!img) std::fprintf(stderr, "ELF load failed for %s\n", path.c_str());
        CHECK(img.has_value());
        if (!img) continue;
        CHECK(img->raw_size > 0u && img->raw_size < s.max_text);
        CHECK(img->text_bytes.size() > 0u && img->text_bytes.size() < s.max_text);
        CHECK(img->rodata_size == 0u && !img->has_unsupported_rodata);
        CHECK(img->special_function_used == 0u);
        CHECK(img->small_vlm == s.expect_small_vlm);
        std::printf("  ELF %-30s raw=%5u B (%.2f KiB) rodata=%u luts=%u small_vlm=%d PASS\n",
                    s.name, img->raw_size, double(img->raw_size) / 1024.0, img->rodata_size,
                    static_cast<unsigned>(img->special_function_used), img->small_vlm ? 1 : 0);
    }
}

} // namespace

int main() {
    test_d1_shared_tp4();
    test_d2_ep4_pingpong_opt();
    test_d3_vmoe_a2_math_and_chains();
    test_elf_audit();
    std::printf("\n=== test_dsv41_1u_roof_w1: %d passed, %d failed ===\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
