// SPDX-License-Identifier: Apache-2.0
// Standalone CPU unit & parity test suite for the Qwen4-35B-A3B Native Unbroken-Chain
// Direct-SCAL Decode Engine (`tools/banz_qwen4_direct_decode.hpp`):
//   1. Environment controls (`BANZ_QWEN4_DIRECT_DECODE`, `BANZ_QWEN4_DIRECT_DECODE_MAX_ROWS`),
//      bucket gating (`{1, 2, 4, 5, 6, 8, 16, 24, 32}`), and 40-layer hybrid topology checks.
//   2. Gaudi 2 SRAM residency layouts (`<= 47 MiB`, 256B-aligned, 0 overlaps across all 9 buckets).
//   3. Host-ECB binary QMAN/ECB scanning & in-place patching: 0 byte diffs vs freshly compiled
//      full 40-layer chains (preserving MME per-engine VA deltas + GDN ping-pong parity) AND
//      full 40-layer patch latency strictly `< 20 us`.
//   4. Full 40-layer hybrid topology (30 GDN + 10 QSA + Layer-1 PLE + 40 MoE + LM Head) chain
//      build & mock execution across `R in {1, 6, 16, 32}` (`chains_submitted == 1`, `host_breaks == 0`).
//   5. Fail-closed fallback verification when disabled, misconfigured, or given unsupported requests.

#include "../../tools/banz_qwen4_direct_decode.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unordered_map>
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

using namespace banz::qwen4;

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

Qwen4KernelBank make_synthetic_kernel_bank(bool include_optional = true) {
    Qwen4KernelBank kb{};
    uint64_t va = 0x0000100020000000ULL;
    auto next_k = [&](bool small_vlm) {
        Qwen4KernelEntry e{};
        e.hbm_va    = va;
        e.code_hash = va ^ 0x5A5A5A5AA5A5A5A5ULL;
        e.small_vlm = small_vlm;
        va += 0x10000ULL;
        return e;
    };
    kb.embedding_lookup       = next_k(false);
    kb.hc_ops                 = next_k(false);
    kb.mega_post_f8           = next_k(false);
    kb.gdn_mega_24tpc         = next_k(false);
    kb.megafused_norm_rope_f8 = next_k(false);
    kb.kv_quant_idx           = next_k(false);
    kb.splitkv_int4           = next_k(false);
    kb.sigmoid_mul            = next_k(false);
    kb.ple_gate               = next_k(false);
    kb.ple_conv1d_d3          = next_k(false);
    kb.router_topk_fast       = next_k(false);
    kb.slim_swiglu_f8         = next_k(false);
    kb.prmoe_gu_swiglu_fp8    = next_k(false);
    kb.prmoe_f8mac_fast       = next_k(false);
    if (include_optional) {
        kb.hc_pre_mix_t1_fp8  = next_k(false);
        kb.qsa_sparse_idx     = next_k(false);
    }
    return kb;
}

::ge::MmeDescriptorTemplate make_synthetic_mme_tmpl(uint32_t m, uint32_t k, uint32_t n,
                                                    ::ge::MmeDType dt = ::ge::MmeDType::BF16,
                                                    int64_t delta_a = 0LL,
                                                    int64_t delta_b = 0LL,
                                                    int64_t delta_c = 0LL) {
    ::ge::MmeDescriptorTemplate t{};
    t.key.m         = m;
    t.key.k         = k;
    t.key.n         = n;
    t.key.dtype     = dt;
    t.key.out_dtype = ::ge::MmeDType::BF16;
    t.delta_a       = delta_a;
    t.delta_b       = delta_b;
    t.delta_c       = delta_c;
    t.dwords.fill(0x24680000u | (m & 0xFFFFu));
    return t;
}

Qwen4MmeBank make_synthetic_mme_bank(uint32_t rows) {
    Qwen4MmeBank mb{};
    mb.hc_w_down     = make_synthetic_mme_tmpl(rows, 8192u, 256u);
    mb.hc_w_up       = make_synthetic_mme_tmpl(rows, 256u, 8192u);
    mb.hc_w_inj      = make_synthetic_mme_tmpl(rows, 8192u, 4u);
    // Stamp non-zero MME deltas on PLE & LM head to verify Host-ECB patch addend preservation!
    mb.ple_key       = make_synthetic_mme_tmpl(rows, 2048u, 8192u, ::ge::MmeDType::BF16, /*da=*/4096LL, 0LL, 0LL);
    mb.ple_val       = make_synthetic_mme_tmpl(rows, 2048u, 2048u, ::ge::MmeDType::BF16, /*da=*/-2048LL, 0LL, 0LL);
    mb.gdn_qkvz      = make_synthetic_mme_tmpl(rows, 2048u, 12288u);
    mb.gdn_ab        = make_synthetic_mme_tmpl(rows, 2048u, 64u);
    mb.gdn_out       = make_synthetic_mme_tmpl(rows, 4096u, 2048u);
    mb.qsa_q         = make_synthetic_mme_tmpl(rows, 2048u, 8192u);
    mb.qsa_kv        = make_synthetic_mme_tmpl(rows, 2048u, 512u);
    mb.qsa_o         = make_synthetic_mme_tmpl(rows, 4096u, 2048u);
    mb.qsa_qkv_fused = make_synthetic_mme_tmpl(rows, 2048u, 9216u);
    mb.qsa_idx_qk    = make_synthetic_mme_tmpl(rows, 2048u, 640u);
    mb.router        = make_synthetic_mme_tmpl(rows, 2048u, 256u);
    mb.sh_gate_up    = make_synthetic_mme_tmpl(rows, 2048u, 1024u);
    mb.sh_down       = make_synthetic_mme_tmpl(rows, 512u, 2048u);
    mb.lm_head       = make_synthetic_mme_tmpl(rows, 2048u, 248320u, ::ge::MmeDType::BF16, 0LL, 0LL, /*dc=*/8192LL);
    return mb;
}

std::vector<Qwen4LayerWeights> make_synthetic_layers(bool include_t1_fp8 = true) {
    std::vector<Qwen4LayerWeights> layers(kQwen4DirectNumLayers);
    uint64_t va = 0x0000100100000000ULL;
    auto alloc = [&]() {
        const uint64_t cur = va;
        va += 0x100000ULL; // 1 MiB spacing
        return cur;
    };
    auto fill_hc = [&](Qwen4HcWeights& hc) {
        hc.hc_norm = alloc();
        hc.w_down  = alloc();
        hc.w_up    = alloc();
        hc.w_inj   = alloc();
        if (include_t1_fp8) {
            hc.w_down_f8    = alloc();
            hc.w_down_f8_sc = alloc();
            hc.w_up_f8_i4   = alloc();
            hc.w_up_f8_sc   = alloc();
            hc.w_inj_kfast  = alloc();
        }
    };
    for (uint32_t li = 0u; li < kQwen4DirectNumLayers; ++li) {
        Qwen4LayerWeights& lw = layers[li];
        fill_hc(lw.attn_hc);
        fill_hc(lw.mlp_hc);
        lw.is_qsa = Qwen4Topology::is_qsa_layer(li);
        if (!lw.is_qsa) {
            lw.gdn_qkvz_va         = alloc();
            lw.gdn_ab_va           = alloc();
            lw.gdn_conv_w_va       = alloc();
            lw.gdn_a_log_va        = alloc();
            lw.gdn_dt_bias_va      = alloc();
            lw.gdn_norm_va         = alloc();
            lw.gdn_out_va          = alloc();
            lw.gdn_conv_state_a_va = alloc();
            lw.gdn_conv_state_b_va = alloc();
            lw.gdn_ssm_state_va    = alloc();
        } else {
            lw.qsa_q_va           = alloc();
            lw.qsa_k_va           = alloc();
            lw.qsa_v_va           = alloc();
            lw.qsa_qkv_fused_va   = alloc();
            lw.qsa_q_norm_va      = alloc();
            lw.qsa_k_norm_va      = alloc();
            lw.qsa_o_va           = alloc();
            lw.qsa_k_int4_va      = alloc();
            lw.qsa_k_scale_va     = alloc();
            lw.qsa_v_int4_va      = alloc();
            lw.qsa_v_scale_va     = alloc();
            lw.qsa_idx_qk_proj_va = alloc();
            lw.qsa_idx_q_ln_va    = alloc();
            lw.qsa_idx_k_ln_va    = alloc();
            lw.qsa_idx_k_ring_va  = alloc();
            lw.qsa_idx_k_pool_va  = alloc();
        }
        lw.router_w_va       = alloc();
        lw.sh_gate_up_va     = alloc();
        lw.sh_down_va        = alloc();
        lw.sh_expert_gate_va = alloc();
        lw.w_gate_up_f8_va   = alloc();
        lw.s_gate_up_f32_va  = alloc();
        lw.w_down_f8_va      = alloc();
        lw.s_down_f32_va     = alloc();
    }
    return layers;
}

Qwen4WorkspaceVas make_synthetic_workspace() {
    Qwen4WorkspaceVas ws{};
    uint64_t va = 0x0000101000000000ULL;
    auto alloc = [&]() {
        const uint64_t cur = va;
        va += 0x200000ULL;
        return cur;
    };
    ws.embed_tokens_va      = alloc();
    ws.lm_head_w_va         = alloc();
    ws.final_hc.hc_norm     = alloc();
    ws.final_hc.w_down      = alloc();
    ws.final_hc.w_up        = alloc();
    ws.final_hc.w_down_f8   = alloc();
    ws.final_hc.w_down_f8_sc = alloc();
    ws.final_hc.w_up_f8_i4  = alloc();
    ws.final_hc.w_up_f8_sc  = alloc();
    ws.ple_w.key_proj       = alloc();
    ws.ple_w.value_proj     = alloc();
    ws.ple_w.norm_key       = alloc();
    ws.ple_w.norm_query     = alloc();
    ws.ple_w.norm_conv      = alloc();
    ws.ple_w.conv_t         = alloc();
    ws.rope_table_va        = alloc();
    ws.ple_conv_state_va    = alloc();
    ws.token_ids_va         = alloc();
    ws.ple_emb_va           = alloc();
    ws.positions_va         = alloc();
    ws.seq_lens_va          = alloc();
    ws.slot_ids_va          = alloc();
    ws.gdn_query_start_va   = alloc();
    ws.gdn_cache_idx_va     = alloc();
    ws.gdn_has_init_va      = alloc();
    ws.gdn_cow_dummy_va     = alloc();
    ws.route_tok_const_va   = alloc();
    ws.logits_dst_va        = alloc();
    ws.dummy_va             = alloc();
    ws.qsa_idx_scores_va    = alloc();
    ws.qsa_idx_gt_bits_va   = alloc();
    ws.qsa_idx_eq_bits_va   = alloc();
    ws.qsa_idx_tau_meta_va  = alloc();
    return ws;
}

// Replaces every sentinel VA & SRF inside a `ChainOpSpec` vector with concrete step values so we
// can freshly compile a reference ECB and assert 0 byte diffs against Host-ECB in-place patching!
void substitute_sentinels_in_ops(std::vector<::ge::ChainOpSpec>& ops, const Qwen4PatchValues& pv) {
    auto resolve_va_inplace = [&](uint64_t& va) {
        Qwen4PatchTag tag = Qwen4PatchTag::kNone;
        uint16_t layer    = kQwen4DirectGlobalPatchLayer;
        int64_t addend    = 0LL;
        if (detail_ecb::match_va_sentinel(va, tag, layer, addend)) {
            uint64_t real_va = 0ULL;
            if (pv.resolve_va(tag, layer, real_va)) {
                va = static_cast<uint64_t>(static_cast<int64_t>(real_va) + addend);
            }
        }
    };
    for (::ge::ChainOpSpec& op : ops) {
        if (op.engine_group == ::ge::kScalGroupTpc) {
            for (::ge::BlockTpcTensor& t : op.tpc.tensors) {
                uint64_t va = static_cast<uint64_t>(t.base_addr_low) |
                              (static_cast<uint64_t>(t.base_addr_high) << 32u);
                resolve_va_inplace(va);
                t.base_addr_low  = static_cast<uint32_t>(va & 0xFFFFFFFFULL);
                t.base_addr_high = static_cast<uint32_t>(va >> 32u);
            }
            for (uint32_t& srf : op.tpc.srfs) {
                Qwen4PatchTag tag = Qwen4PatchTag::kNone;
                uint16_t layer    = kQwen4DirectGlobalPatchLayer;
                if (detail_ecb::match_srf_sentinel(srf, tag, layer)) {
                    uint32_t real_srf = 0u;
                    if (pv.resolve_srf(tag, real_srf)) {
                        srf = real_srf;
                    }
                }
            }
        } else if (op.engine_group == ::ge::kScalGroupMme) {
            resolve_va_inplace(op.mme_addr_a);
            resolve_va_inplace(op.mme_addr_b);
            resolve_va_inplace(op.mme_addr_c);
            resolve_va_inplace(op.mme_addr_cout1);
        }
    }
}

// ============================================================================
// Test 1: Env Var Gating, Bucket Support & 40-Layer Hybrid Topology
// ============================================================================
void test_env_buckets_and_topology() {
    set_test_env("BANZ_QWEN4_DIRECT_DECODE", nullptr);
    set_test_env("BANZ_QWEN4_DIRECT_DECODE_MAX_ROWS", nullptr);
    CHECK(!qwen4_direct_decode_on(), "Default BANZ_QWEN4_DIRECT_DECODE must be OFF");
    CHECK(qwen4_direct_decode_max_rows() == 32u, "Default MAX_ROWS must be 32");

    set_test_env("BANZ_QWEN4_DIRECT_DECODE", "0");
    CHECK(!qwen4_direct_decode_on(), "BANZ_QWEN4_DIRECT_DECODE=0 must stay OFF");
    set_test_env("BANZ_QWEN4_DIRECT_DECODE", "true");
    CHECK(!qwen4_direct_decode_on(), "Non-'1' value must stay fail-closed OFF");
    set_test_env("BANZ_QWEN4_DIRECT_DECODE", "1");
    CHECK(qwen4_direct_decode_on(), "BANZ_QWEN4_DIRECT_DECODE=1 must enable");

    set_test_env("BANZ_QWEN4_DIRECT_DECODE_MAX_ROWS", "0");
    CHECK(qwen4_direct_decode_max_rows() == 1u, "MAX_ROWS=0 must clamp to 1");
    set_test_env("BANZ_QWEN4_DIRECT_DECODE_MAX_ROWS", "8");
    CHECK(qwen4_direct_decode_max_rows() == 8u, "MAX_ROWS=8 must parse to 8");
    set_test_env("BANZ_QWEN4_DIRECT_DECODE_MAX_ROWS", "128");
    CHECK(qwen4_direct_decode_max_rows() == 32u, "MAX_ROWS=128 must clamp to 32");
    set_test_env("BANZ_QWEN4_DIRECT_DECODE_MAX_ROWS", "notanumber");
    CHECK(qwen4_direct_decode_max_rows() == 32u, "Malformed MAX_ROWS must fall back to 32");

    const Qwen4DirectConfig cfg = Qwen4DirectConfig::from_env();
    CHECK(cfg.enabled && cfg.max_rows == 32u, "from_env must match active env vars");

    // Verify exact supported bucket set {1, 2, 4, 5, 6, 8, 12, 16, 24, 32}
    for (uint32_t b : kQwen4DirectSupportedBuckets) {
        CHECK(is_qwen4_direct_bucket(b, 32u), "Supported bucket must pass");
    }
    for (uint32_t bad : {0u, 3u, 7u, 9u, 10u, 11u, 13u, 15u, 20u, 31u, 33u, 48u, 64u}) {
        CHECK(!is_qwen4_direct_bucket(bad, 32u), "Unsupported bucket must fail closed");
    }
    CHECK(is_qwen4_direct_bucket(8u, 8u) && !is_qwen4_direct_bucket(16u, 8u), "max_rows cap must bound buckets");

    // Verify real 40-layer Qwen4-35B-A3B hybrid schedule: 30 GDN + 10 QSA + Layer-1 PLE
    uint32_t n_gdn = 0u, n_qsa = 0u;
    const std::array<uint32_t, 10> expected_qsa = {3u, 7u, 11u, 15u, 19u, 23u, 27u, 31u, 35u, 39u};
    for (uint32_t l = 0u; l < kQwen4DirectNumLayers; ++l) {
        const bool is_q = Qwen4Topology::is_qsa_layer(l);
        if (is_q) {
            CHECK(expected_qsa[n_qsa] == l, "QSA layer index must match qwen4_35b_a3b.json");
            CHECK(Qwen4Topology::qsa_layer_index(l) == n_qsa, "qsa_layer_index mismatch");
            ++n_qsa;
        } else {
            CHECK(Qwen4Topology::gdn_layer_index(l) == n_gdn, "gdn_layer_index mismatch");
            ++n_gdn;
        }
        CHECK(Qwen4Topology::is_ple_layer(l) == (l == 1u), "Only Layer 1 is PLE");
        CHECK(Qwen4Topology::can_fuse_next_norm(l) == (l != 0u), "Layer 0 must not fuse L1 norm before PLE");
    }
    CHECK(n_gdn == 30u && n_qsa == 10u, "Qwen4-35B-A3B must have 30 GDN + 10 QSA layers");

    set_test_env("BANZ_QWEN4_DIRECT_DECODE", nullptr);
    set_test_env("BANZ_QWEN4_DIRECT_DECODE_MAX_ROWS", nullptr);
}

// ============================================================================
// Test 2: <= 47 MiB SRAM Residency Across ALL 9 Buckets (0 Overlaps, 256B Align)
// ============================================================================
void test_sram_layouts_all_buckets() {
    const Qwen4DirectDims dims{};
    constexpr uint64_t kSramBase = 0x1000FFFFFD000000ULL;

    for (uint32_t rows : kQwen4DirectSupportedBuckets) {
        Qwen4DirectSramLayout sram{};
        std::string err;
        const bool ok = Qwen4DirectSramLayout::build(kSramBase, kQwen4DirectG2TotalSramBytes, rows, dims, sram, &err);
        CHECK(ok, ("SRAM layout build failed: " + err).c_str());
        CHECK(sram.validate(&err), ("SRAM layout validate failed: " + err).c_str());
        CHECK(sram.total_bytes <= kQwen4DirectMaxSramBytes, "SRAM usage must stay strictly <= 47 MiB");
        CHECK(sram.base >= kSramBase + kQwen4DirectSramReservedBot, "SRAM must respect 256 KiB bottom guard");
        CHECK((sram.base & 255ULL) == 0ULL, "SRAM base must be 256B aligned");
        CHECK(sram.regions.size() >= 45u, "Expected full Qwen4 SRAM region map");

        // Double-check pairwise non-overlap and 256B alignment independently
        for (size_t i = 0u; i < sram.regions.size(); ++i) {
            const auto& a = sram.regions[i];
            CHECK((a.addr & 255ULL) == 0ULL && a.bytes >= 256ULL, "Region must be 256B aligned and non-empty");
            for (size_t j = i + 1u; j < sram.regions.size(); ++j) {
                const auto& b = sram.regions[j];
                const bool overlap = (a.addr < b.addr + b.bytes) && (b.addr < a.addr + a.bytes);
                CHECK(!overlap, "SRAM regions must be pairwise non-overlapping");
            }
        }
        // Verify MoE double-buffered banks are distinct
        CHECK(sram.moe_w13_bank[0] != 0ULL && sram.moe_w13_bank[1] != 0ULL &&
              sram.moe_w13_bank[0] != sram.moe_w13_bank[1], "MoE w13 banks must be double-buffered");
        CHECK(sram.moe_w2_bank[0] != 0ULL && sram.moe_w2_bank[1] != 0ULL &&
              sram.moe_w2_bank[0] != sram.moe_w2_bank[1], "MoE w2 banks must be double-buffered");
    }

    // Fail-closed: tiny SRAM window must reject cleanly
    {
        Qwen4DirectSramLayout bad{};
        std::string err;
        CHECK(!Qwen4DirectSramLayout::build(kSramBase, 16ULL * 1024ULL * 1024ULL, 32u, dims, bad, &err),
              "Undersized SRAM window must fail closed");
        CHECK(!err.empty(), "Overflow must emit diagnostic message");
    }
}

// ============================================================================
// Test 3: Host-ECB Patching 0-Byte-Diff Parity vs Fresh Compile + < 20 us Timing
// ============================================================================
void test_host_ecb_patching_parity_and_speed() {
    const Qwen4DirectDims dims{};
    const auto kb     = make_synthetic_kernel_bank(true);
    const auto layers = make_synthetic_layers(true);
    const auto ws     = make_synthetic_workspace();

    for (uint32_t rows : {1u, 16u}) {
        Qwen4DirectConfig cfg{};
        cfg.enabled               = true;
        cfg.max_rows              = 32u;
        cfg.use_hc_pre_mix_t1_fp8 = true;
        cfg.use_qsa_sparse_idx    = (rows == 16u);

        const Qwen4MmeBank mb = make_synthetic_mme_bank(rows);
        std::unordered_map<uint32_t, Qwen4MmeBank> mb_map{{rows, mb}};

        Qwen4DirectDecodeEngine engine;
        std::string err;
        const bool init_ok = engine.init(cfg, dims, Qwen4DirectBackend::make_cpu_mock(),
                                         kb, mb_map, layers, ws, {rows}, &err);
        CHECK(init_ok, ("Engine init failed: " + err).c_str());
        const Qwen4DirectBucketState* bs = engine.bucket_state(rows);
        CHECK(bs != nullptr && bs->ready, "Bucket state must be ready");
        CHECK(bs->full_chain.patches.total_sites() >= 150u,
              "Full 40-layer Qwen4 chain must record >= 150 dynamic VA/SRF patch sites");
        CHECK(!bs->full_chain.patches.mme_sites.empty(),
              "MME image must record dynamic PLE/LM-head patch sites");

        // Test BOTH gdn_conv_parity=0 and gdn_conv_parity=1 against freshly compiled reference!
        for (uint32_t parity = 0u; parity < 2u; ++parity) {
            Qwen4StepRequest req{};
            req.bucket_rows       = rows;
            req.active_rows       = rows;
            req.kv_pos            = 127u + parity;
            req.seq_len           = 128u + parity;
            req.ring_offset       = 65536u;
            req.gdn_conv_parity   = parity;
            req.qsa_k_sparse      = (rows == 16u) ? 2048u : 0u;
            req.has_initial_state = true;
            req.token_ids_va      = 0x0000102000010000ULL + parity * 0x1000ULL;
            req.ple_emb_va        = 0x0000102000020000ULL + parity * 0x1000ULL;
            req.positions_va      = 0x0000102000030000ULL + parity * 0x1000ULL;
            req.seq_lens_va       = 0x0000102000040000ULL + parity * 0x1000ULL;
            req.slot_ids_va       = 0x0000102000050000ULL + parity * 0x1000ULL;
            req.gdn_cache_idx_va  = 0x0000102000060000ULL + parity * 0x1000ULL;
            req.gdn_has_init_va   = 0x0000102000070000ULL + parity * 0x1000ULL;
            req.logits_dst_va     = 0x0000102000080000ULL + parity * 0x1000ULL;

            Qwen4StepStats stats{};
            CHECK(engine.try_step(req, &stats, &err), ("try_step failed: " + err).c_str());
            if (parity == 0u) {
                CHECK(stats.total_patches == bs->full_chain.patches.total_sites(),
                      "Every recorded patch site must be patched on initial step");
            } else {
                CHECK(stats.total_patches > 0u && stats.total_patches <= bs->full_chain.patches.total_sites(),
                      "Delta-ECB patch must update changed sites on subsequent step");
            }

            // Freshly build & compile reference ops with concrete VAs + SRFs substituted pre-compile
            auto ref_ops = detail_dag::build_full_decode_chain_ops(
                rows, dims, cfg, bs->sram, kb, mb, layers, ws);
            const Qwen4PatchValues pv = engine.build_step_patch_values(req);
            substitute_sentinels_in_ops(ref_ops, pv);

            ::ge::CompiledChainImages ref_img{};
            CHECK(detail_ecb::build_synthetic_chain_ecb(ref_ops, ref_img, &err),
                  ("Reference ECB compile failed: " + err).c_str());

            CHECK(ref_img.tpc_img.size() == bs->full_chain.tpc_bytes(), "TPC ECB byte size mismatch");
            CHECK(ref_img.mme_img.size() == bs->full_chain.mme_bytes(), "MME ECB byte size mismatch");

            size_t tpc_diffs = 0u;
            for (size_t i = 0u; i < ref_img.tpc_img.size(); ++i) {
                if (ref_img.tpc_img[i] != bs->full_chain.tpc_host_ptr[i]) ++tpc_diffs;
            }
            size_t mme_diffs = 0u;
            for (size_t i = 0u; i < ref_img.mme_img.size(); ++i) {
                if (ref_img.mme_img[i] != bs->full_chain.mme_host_ptr[i]) ++mme_diffs;
            }
            CHECK(tpc_diffs == 0u, "Patched TPC Host-ECB must have 0 byte diffs vs fresh compile");
            CHECK(mme_diffs == 0u, "Patched MME Host-ECB must have 0 byte diffs vs fresh compile");
        }

        // Benchmark 200 full 40-layer in-place Host-ECB patches: must stay strictly < 20 us!
        Qwen4StepRequest bench_req{};
        bench_req.bucket_rows       = rows;
        bench_req.active_rows       = rows;
        bench_req.kv_pos            = 511u;
        bench_req.seq_len           = 512u;
        bench_req.has_initial_state = true;
        const Qwen4PatchValues bench_pv = engine.build_step_patch_values(bench_req);

        // Warmup
        auto* mut_bs = const_cast<Qwen4DirectBucketState*>(bs);
        for (int w = 0; w < 20; ++w) {
            CHECK(mut_bs->full_chain.patch(bench_pv), "Warmup patch failed");
        }
        constexpr int kIters = 200;
        const auto t0 = std::chrono::steady_clock::now();
        for (int it = 0; it < kIters; ++it) {
            CHECK(mut_bs->full_chain.patch(bench_pv), "Benchmark patch failed");
        }
        const double total_us = std::chrono::duration<double, std::micro>(
            std::chrono::steady_clock::now() - t0).count();
        const double avg_us = total_us / static_cast<double>(kIters);
        std::printf("  [BENCH] Qwen4 40L Host-ECB patch (R=%u, %zu sites): %.2f us/step\n",
                    rows, bs->full_chain.patches.total_sites(), avg_us);
        CHECK(avg_us < 20.0, "Full 40-layer Host-ECB patch must run in < 20 us");
    }
}

// ============================================================================
// Test 4: Full 40-Layer Hybrid Topology Chain & Mock Execution (`host_breaks == 0`)
// ============================================================================
void test_full_40layer_chain_and_mock_execution() {
    const Qwen4DirectDims dims{};
    const auto kb     = make_synthetic_kernel_bank(true);
    const auto layers = make_synthetic_layers(true);
    const auto ws     = make_synthetic_workspace();

    const std::vector<uint32_t> test_buckets(kQwen4DirectSupportedBuckets.begin(),
                                             kQwen4DirectSupportedBuckets.end());
    std::unordered_map<uint32_t, Qwen4MmeBank> mb_map;
    for (uint32_t r : test_buckets) {
        mb_map.emplace(r, make_synthetic_mme_bank(r));
    }

    uint32_t mock_launch_count = 0u;
    uint32_t last_launch_ops   = 0u;
    auto backend = Qwen4DirectBackend::make_cpu_mock(
        [&](const ::ge::PreparedChain& ch, double timeout_ms, std::string*) -> bool {
            if (!ch.valid() || timeout_ms <= 0.0) return false;
            ++mock_launch_count;
            last_launch_ops = ch.op_count;
            return true;
        });

    Qwen4DirectConfig cfg{};
    cfg.enabled               = true;
    cfg.max_rows              = 32u;
    cfg.use_hc_pre_mix_t1_fp8 = true;

    Qwen4DirectDecodeEngine engine;
    std::string err;
    CHECK(engine.init(cfg, dims, backend, kb, mb_map, layers, ws, test_buckets, &err),
          ("Multi-bucket init failed: " + err).c_str());

    for (uint32_t rows : test_buckets) {
        // Inspect the raw DAG directly for explicit 24-SOB invariants and SOB wrap safety
        const auto* bs = engine.bucket_state(rows);
        CHECK(bs != nullptr && bs->ready, "Prepared bucket must be ready");
        const auto ops = detail_dag::build_full_decode_chain_ops(
            rows, dims, cfg, bs->sram, kb, mb_map.at(rows), layers, ws);

        std::array<uint32_t, 16> tpc_sob_hits{};
        std::array<uint32_t, 8>  mme_sob_hits{};
        uint32_t gdn_ops = 0u, skv_ops = 0u, ple_conv_ops = 0u, moe_gu_ops = 0u, moe_sum_ops = 0u;
        uint32_t lm_ops = 0u, fused_qkv_ops = 0u;

        for (const auto& op : ops) {
            CHECK((op.flags & ::ge::kChainOpExplicitSobSlots) != 0u,
                  "Every op must use explicit 24-SOB slots");
            CHECK(op.wait_before == ::ge::ChainBarrierMode::kNone,
                  "Explicit SOB ops must not emit legacy global barriers");
            if (op.engine_group == ::ge::kScalGroupTpc) {
                if (op.signal_after) {
                    CHECK(op.signal_sob_slot < 16u, "TPC SOB slot must be in [0..15]");
                    ++tpc_sob_hits[op.signal_sob_slot];
                }
                if (op.tpc.kernel_text_hbm_va == kb.gdn_mega_24tpc.hbm_va) ++gdn_ops;
                if (op.tpc.kernel_text_hbm_va == kb.splitkv_int4.hbm_va) ++skv_ops;
                if (op.tpc.kernel_text_hbm_va == kb.ple_conv1d_d3.hbm_va) ++ple_conv_ops;
                if (op.tpc.kernel_text_hbm_va == kb.prmoe_gu_swiglu_fp8.hbm_va) ++moe_gu_ops;
                if (op.tpc.kernel_text_hbm_va == kb.hc_ops.hbm_va && !op.tpc.srfs.empty() &&
                    op.tpc.srfs[0] == 6u) {
                    ++moe_sum_ops;
                }
            } else if (op.engine_group == ::ge::kScalGroupMme) {
                if (op.signal_after) {
                    CHECK(op.signal_sob_slot < 8u, "MME SOB slot must be in [0..7]");
                    ++mme_sob_hits[op.signal_sob_slot];
                }
                if (op.mme_tmpl == &mb_map.at(rows).lm_head) ++lm_ops;
                if (op.mme_tmpl == &mb_map.at(rows).qsa_qkv_fused) ++fused_qkv_ops;
            }
        }
        CHECK(gdn_ops == 30u, "Chain must emit exactly 30 GDN megakernel ops");
        CHECK(ple_conv_ops == 1u, "Chain must emit exactly 1 Layer-1 PLE conv1d op");
        CHECK(moe_gu_ops == 40u, "Chain must emit exactly 40 routed MoE gate+up ops");
        CHECK(lm_ops == 1u, "Chain must emit exactly 1 final LM head MME op");
        CHECK(fused_qkv_ops == ((rows == 1u) ? 10u : 0u),
              "R=1 must fuse Q+K+V across all 10 QSA layers (saving 20 MME launches)");
        const uint32_t expected_skv = (Qwen4Topology::choose_splitkv_splits(rows) > 1u) ? 20u : 10u;
        CHECK(skv_ops == expected_skv, "QSA Split-KV op count must match 10 layers x (1 or 2 passes)");
        CHECK(moe_sum_ops == ((rows > 16u) ? 40u : 0u),
              "R > 16 must emit 40 moe_weighted_sum ops; R <= 16 fuses sum inside prmoe_f8mac_fast");

        // Verify hardware 15-bit SOB counter headroom (max 24 TPCs/op * hits << 32767)
        for (uint32_t h : tpc_sob_hits) {
            CHECK(h * 24u < 32767u, "TPC SOB counter must stay well below 15-bit wrap limit");
        }
        for (uint32_t h : mme_sob_hits) {
            CHECK(h * 2u < 32767u, "MME SOB counter must stay well below 15-bit wrap limit");
        }

        // Run mock decode step and verify 1 unbroken submission and 0 host breaks
        mock_launch_count = 0u;
        Qwen4StepRequest req{};
        req.bucket_rows       = rows;
        req.active_rows       = rows;
        req.kv_pos            = 63u;
        req.seq_len           = 64u;
        req.gdn_conv_parity   = 1u;
        req.has_initial_state = true;

        Qwen4StepStats stats{};
        CHECK(engine.try_step(req, &stats, &err), ("Mock try_step failed: " + err).c_str());
        CHECK(mock_launch_count == 1u, "Entire 40-layer step must launch as ONE unbroken chain");
        CHECK(stats.chains_submitted == 1u, "chains_submitted must be 1");
        CHECK(stats.host_breaks == 0u, "host_breaks across all 40 layers + LM head must be 0");
        CHECK(stats.layers_executed == 40u, "Must execute all 40 layers");
        CHECK(stats.gdn_layers_executed == 30u && stats.qsa_layers_executed == 10u,
              "Must record 30 GDN + 10 QSA layers");
        CHECK(stats.op_count == last_launch_ops && stats.op_count == ops.size(),
              "Compiled op count must match built DAG");
    }
}

// ============================================================================
// Test 5: Fail-Closed Safety (Disabled, Bad Buckets, Missing Assets, HW Fault)
// ============================================================================
void test_fail_closed_safety() {
    const Qwen4DirectDims dims{};
    const auto kb     = make_synthetic_kernel_bank(true);
    const auto layers = make_synthetic_layers(true);
    const auto ws     = make_synthetic_workspace();
    const std::unordered_map<uint32_t, Qwen4MmeBank> mb_map{{1u, make_synthetic_mme_bank(1u)}};

    // 1. Disabled config stays inactive; try_step declines with empty err
    {
        Qwen4DirectConfig cfg{};
        cfg.enabled = false;
        Qwen4DirectDecodeEngine eng;
        std::string err;
        CHECK(eng.init(cfg, dims, Qwen4DirectBackend::make_cpu_mock(), kb, mb_map, layers, ws, {1u}, &err),
              "Disabled init should succeed cleanly as inactive");
        CHECK(!eng.ready(), "Disabled engine must not report ready()");

        Qwen4StepRequest req{};
        req.bucket_rows = 1u;
        req.active_rows = 1u;
        req.kv_pos      = 0u;
        req.seq_len     = 1u;
        CHECK(!eng.try_step(req, nullptr, &err), "Disabled try_step must decline");
        CHECK(err.empty(), "Clean decline must leave err empty for silent fallback");
    }

    // 2. Missing kernel VA fails init cleanly
    {
        auto bad_kb = kb;
        bad_kb.gdn_mega_24tpc.hbm_va = 0ULL;
        Qwen4DirectConfig cfg{};
        cfg.enabled = true;
        Qwen4DirectDecodeEngine eng;
        std::string err;
        CHECK(!eng.init(cfg, dims, Qwen4DirectBackend::make_cpu_mock(), bad_kb, mb_map, layers, ws, {1u}, &err),
              "Missing kernel ELF VA must fail closed");
        CHECK(!err.empty(), "Missing kernel init failure must populate err");
    }

    // 3. Corrupted layer topology (is_qsa flipped on layer 0) fails init cleanly
    {
        auto bad_layers = layers;
        bad_layers[0].is_qsa = true;
        Qwen4DirectConfig cfg{};
        cfg.enabled = true;
        Qwen4DirectDecodeEngine eng;
        std::string err;
        CHECK(!eng.init(cfg, dims, Qwen4DirectBackend::make_cpu_mock(), kb, mb_map, bad_layers, ws, {1u}, &err),
              "Mismatched layer topology must fail closed");
        CHECK(!err.empty(), "Topology mismatch must populate err");
    }

    // 4. Enabled engine declines unsupported buckets & exotic modes with empty err
    {
        Qwen4DirectConfig cfg{};
        cfg.enabled  = true;
        cfg.max_rows = 16u;
        Qwen4DirectDecodeEngine eng;
        std::string err;
        CHECK(eng.init(cfg, dims, Qwen4DirectBackend::make_cpu_mock(), kb, mb_map, layers, ws, {1u}, &err),
              ("Enabled init failed: " + err).c_str());

        auto check_decline = [&](const Qwen4StepRequest& r, const char* label) {
            std::string e;
            const bool ok = eng.try_step(r, nullptr, &e);
            CHECK(!ok && e.empty(), label);
        };

        Qwen4StepRequest base{};
        base.bucket_rows = 1u;
        base.active_rows = 1u;
        base.kv_pos      = 10u;
        base.seq_len     = 11u;

        { auto r = base; r.bucket_rows = 3u;  check_decline(r, "Unsupported bucket R=3 must decline cleanly"); }
        { auto r = base; r.bucket_rows = 8u;  check_decline(r, "Unprepared bucket R=8 must decline cleanly"); }
        { auto r = base; r.bucket_rows = 32u; check_decline(r, "Bucket > max_rows must decline cleanly"); }
        { auto r = base; r.active_rows = 0u;  check_decline(r, "active_rows=0 must decline cleanly"); }
        { auto r = base; r.active_rows = 2u;  check_decline(r, "active_rows > bucket_rows must decline cleanly"); }
        { auto r = base; r.kv_pos = 11u;      check_decline(r, "kv_pos >= seq_len must decline cleanly"); }
        { auto r = base; r.seq_len = 0u;      check_decline(r, "seq_len=0 must decline cleanly"); }
        { auto r = base; r.is_spec_verify = true;       check_decline(r, "Spec verify must decline cleanly"); }
        { auto r = base; r.has_steering = true;         check_decline(r, "Steering must decline cleanly"); }
        { auto r = base; r.has_dummy_slots = true;      check_decline(r, "Dummy slots must decline cleanly"); }
        { auto r = base; r.use_fwht_kv = true;          check_decline(r, "FWHT KV must decline cleanly"); }
        { auto r = base; r.requires_host_sparse = true; check_decline(r, "Host sparse idx must decline cleanly"); }
    }

    // 5. Real hardware launch fault propagates non-empty err
    {
        Qwen4DirectConfig cfg{};
        cfg.enabled = true;
        auto failing_backend = Qwen4DirectBackend::make_cpu_mock(
            [](const ::ge::PreparedChain&, double, std::string* e) -> bool {
                if (e != nullptr) *e = "simulated SCAL timeout";
                return false;
            });
        Qwen4DirectDecodeEngine eng;
        std::string err;
        CHECK(eng.init(cfg, dims, failing_backend, kb, mb_map, layers, ws, {1u}, &err),
              "Init with failing launch mock should succeed");
        Qwen4StepRequest req{};
        req.bucket_rows = 1u;
        req.active_rows = 1u;
        req.kv_pos      = 0u;
        req.seq_len     = 1u;
        CHECK(!eng.try_step(req, nullptr, &err), "Launch fault must return false");
        CHECK(!err.empty(), "Real launch fault must return non-empty err");
    }
}

} // namespace

int main() {
    RUN_TEST(test_env_buckets_and_topology);
    RUN_TEST(test_sram_layouts_all_buckets);
    RUN_TEST(test_host_ecb_patching_parity_and_speed);
    RUN_TEST(test_full_40layer_chain_and_mock_execution);
    RUN_TEST(test_fail_closed_safety);

    std::printf("\nSummary: %d passed, %d failed\n", g_passed, g_failed);
    return (g_failed == 0) ? 0 : 1;
}
