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
#include "banz/row_sampler.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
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

// Helper for Tests 6 & 7: synthetic fused-spec kernel bank, MME bank, and workspace with
// all callbacks (tap ingest, DF2 draft, greedy sampler, row sampler, penalties, FP8 post-scale).
struct SyntheticFusedSpecFixture {
    Qwen4DirectDims dims{};
    Qwen4KernelBank kb{};
    std::vector<Qwen4LayerWeights> layers{};
    Qwen4WorkspaceVas ws{};
    uint64_t k_greedy_va   = 0x000010002F010000ULL;
    uint64_t k_post_sc_va  = 0x000010002F020000ULL;
    uint64_t k_pen_va      = 0x000010002F030000ULL;
    uint64_t k_rowsamp_va  = 0x000010002F040000ULL;
    uint64_t k_top64_va    = 0x000010002F090000ULL;
    uint64_t k_candsamp_va = 0x000010002F0A0000ULL;
    uint64_t k_ctx_norm_va = 0x000010002F050000ULL;
    uint64_t k_ctx_st_va   = 0x000010002F060000ULL;
    uint64_t k_ctx_ps_va   = 0x000010002F070000ULL;
    uint64_t k_df2_va      = 0x000010002F080000ULL;
    bool last_draft_per_slot = false;
    uint32_t ctx_per_slot_calls = 0u;

    static ::ge::TpcLaunchParams make_dummy_tpc(uint64_t kernel_va, uint32_t srf_count, uint32_t tag_srf) {
        ::ge::TpcLaunchParams p{};
        p.kernel_text_hbm_va = kernel_va;
        p.code_hash          = kernel_va ^ 0xA5A5A5A5ULL;
        p.tensors.push_back(q4_make_tpc_tensor_1d(0x0000103000000000ULL, ::ge::kTpcDtBf16, 128u));
        p.srfs.assign(srf_count, tag_srf);
        p.grid_size[0] = 1u;
        p.box_size[0]  = 1u;
        return p;
    }

    SyntheticFusedSpecFixture(bool enable_fp8_lm = false) {
        dims.max_batch            = 8u;
        dims.max_seq              = 65536u;
        dims.cow_stride           = 16u;
        dims.gdn_conv_total_slots = 48u;
        kb = make_synthetic_kernel_bank(true);
        kb.spec_accept_i32.hbm_va    = 0x000010002E010000ULL;
        kb.spec_accept_i32.code_hash = 0x11111111ULL;
        kb.ple_commit_bf16.hbm_va    = 0x000010002E020000ULL;
        kb.ple_commit_bf16.code_hash = 0x22222222ULL;

        layers = make_synthetic_layers(true);
        ws     = make_synthetic_workspace();
        uint64_t va = 0x0000104000000000ULL;
        auto alloc = [&]() {
            const uint64_t cur = va;
            va += 0x100000ULL;
            return cur;
        };
        ws.ple_save_va           = alloc();
        ws.conv_table_va         = alloc();
        ws.ssm_table_va          = alloc();
        ws.tap_va                = alloc();
        ws.tap_weight            = alloc();
        ws.tap_projected         = alloc();
        ws.tap_normalized        = alloc();
        ws.samp_tok_va           = alloc();
        ws.fused_spec_ctrl_va    = alloc();
        ws.fused_spec_out_va     = alloc();
        ws.fused_spec_cow_out_va = alloc();
        ws.df2_meta_va           = alloc();
        ws.df2_blk_pos_va        = alloc();
        ws.df2_blk_ids_va        = alloc();
        ws.df2_bonus_va          = alloc();
        ws.df2_cur_pos_va        = alloc();
        ws.df2_next_ids_va       = alloc();
        if (enable_fp8_lm) {
            ws.lm_head_w_f8_va = alloc();
            ws.lm_head_x_sc_va = alloc();
        }
        for (auto& c : ws.context) {
            c.key       = alloc();
            c.value     = alloc();
            c.key_out   = alloc();
            c.value_out = alloc();
        }
        ws.context_norm = [this](uint32_t rows) {
            return make_dummy_tpc(k_ctx_norm_va, 2u, rows);
        };
        ws.context_store = [this](uint32_t layer_i, uint32_t rows, bool) {
            return std::vector<::ge::TpcLaunchParams>{make_dummy_tpc(k_ctx_st_va, 2u, layer_i * 16u + rows)};
        };
        ws.context_store_per_slot = [this](uint32_t layer_i, uint32_t rows, bool) {
            ++ctx_per_slot_calls;
            return std::vector<::ge::TpcLaunchParams>{make_dummy_tpc(k_ctx_ps_va, 2u, layer_i * 16u + rows)};
        };
        ws.greedy_sampler = [this](uint32_t rows) {
            return make_dummy_tpc(k_greedy_va, 11u, rows);
        };
        ws.lm_head_fp8_post_scale = [this](uint32_t rows) {
            return make_dummy_tpc(k_post_sc_va, 4u, rows);
        };
        ws.sampled_penalties = [this](uint32_t rows) {
            return make_dummy_tpc(k_pen_va, 4u, rows);
        };
        ws.row_sampler = [this](uint32_t rows) {
            return make_dummy_tpc(k_rowsamp_va, 4u, rows);
        };
        ws.row_cand_ids_va = 0x0000102000200000ULL;
        ws.row_top64 = [this](uint32_t rows, ::ge::TpcLaunchParams& scan, ::ge::TpcLaunchParams& merge) {
            if (rows > 12u) return false;
            scan  = make_dummy_tpc(k_top64_va, 6u, rows);
            merge = make_dummy_tpc(k_top64_va, 5u, rows | 0x100u);
            return true;
        };
        ws.cand_sampler = [this](uint32_t rows) {
            return make_dummy_tpc(k_candsamp_va, 4u, rows);
        };
        ws.fused_df2_draft_emitter_ex =
            [this](std::vector<::ge::ChainOpSpec>& ops, detail_dag::SobTracker& sob,
                   uint32_t wait_acc, uint32_t wait_ple, uint32_t blk, bool per_slot_ring) -> bool {
                last_draft_per_slot = per_slot_ring;
                const int32_t t_df2 = sob.alloc_tpc();
                auto op = detail_dag::make_tpc_op_1d({}, {}, {}, 1u, 1u, wait_acc | wait_ple, t_df2);
                op.tpc = make_dummy_tpc(k_df2_va, 2u, (blk << 1u) | (per_slot_ring ? 1u : 0u));
                ops.push_back(std::move(op));
                return true;
            };
    }

    Qwen4MmeBank make_mme(uint32_t rows, bool enable_fp8_lm = false) const {
        Qwen4MmeBank mb = make_synthetic_mme_bank(rows);
        mb.tap_projection = make_synthetic_mme_tmpl(rows, 10240u, 2048u);
        if (enable_fp8_lm) {
            mb.lm_head_f8 = make_synthetic_mme_tmpl(rows, 2048u, 248320u, ::ge::MmeDType::FP8_143);
        }
        return mb;
    }

    Qwen4StepRequest make_fused_req(uint32_t blk, uint32_t slot, uint32_t seq_len, uint32_t qsa_k_sparse,
                                    bool greedy, bool row_sampled, bool sampled_penalties,
                                    bool df2_ring_per_slot, bool row_top64 = false) const {
        Qwen4StepRequest req{};
        req.bucket_rows         = blk;
        req.active_rows         = blk;
        req.tokens_per_sequence = blk;
        req.first_slot          = slot;
        req.conv_slot           = slot;
        req.unified_conv        = true;
        req.capture_taps        = true;
        req.ingest_taps         = true;
        req.greedy              = greedy;
        req.row_sampled         = row_sampled;
        req.sampled_penalties   = sampled_penalties;
        req.row_top64           = row_top64;
        req.df2_ring_per_slot   = df2_ring_per_slot;
        req.fused_spec          = true;
        req.is_spec_verify      = true;
        req.seq_len             = seq_len;
        req.kv_pos              = seq_len - 1u;
        req.ring_offset         = dims.max_seq;
        req.has_initial_state   = true;
        req.qsa_k_sparse        = qsa_k_sparse;
        req.index_only          = (qsa_k_sparse == 0u && seq_len <= 2048u && seq_len > 1024u);
        req.slot_ids_va         = ws.slot_ids_va;
        req.logits_dst_va       = ws.logits_dst_va;
        return req;
    }
};

// ============================================================================
// Test 6: Any-Slot (`slot != 0`) & Long-Context Fused Spec Eligibility +
//         Per-Slot Buffer Indexing + Host-ECB 0-Byte-Diff Parity (0 -> 1 -> 2)
// ============================================================================
void test_fused_spec_any_slot_and_long_context() {
    constexpr uint32_t kBlk = 8u;
    SyntheticFusedSpecFixture fx(/*enable_fp8_lm=*/false);

    Qwen4DirectConfig cfg{};
    cfg.enabled               = true;
    cfg.max_rows              = 16u;
    cfg.use_hc_pre_mix_t1_fp8 = true;
    cfg.use_qsa_sparse_idx    = true;
    cfg.fused_spec            = true;

    std::unordered_map<uint32_t, Qwen4MmeBank> mb_map{{kBlk, fx.make_mme(kBlk, false)}};

    uint32_t launches = 0u;
    auto backend = Qwen4DirectBackend::make_cpu_mock(
        [&](const ::ge::PreparedChain& ch, double timeout_ms, std::string*) -> bool {
            if (!ch.valid() || timeout_ms <= 0.0) return false;
            ++launches;
            return true;
        });

    Qwen4DirectDecodeEngine engine;
    std::string err;
    CHECK(engine.init(cfg, fx.dims, backend, fx.kb, mb_map, fx.layers, fx.ws, {kBlk}, &err),
          ("Fused spec engine init failed: " + err).c_str());
    CHECK(engine.supports_fused_spec(kBlk), "supports_fused_spec(8) must be true");

    // Verify eligibility across slots {0, 1, 2, 7} at short, index-only (1800), and long-ctx (65536).
    for (uint32_t slot : {0u, 1u, 2u, 7u}) {
        const auto r_short = fx.make_fused_req(kBlk, slot, 512u, 0u, true, false, false, slot != 0u);
        const auto r_idx   = fx.make_fused_req(kBlk, slot, 1800u, 0u, true, false, false, slot != 0u);
        const auto r_long  = fx.make_fused_req(kBlk, slot, 65536u, 2048u, true, false, false, slot != 0u);
        CHECK(engine.can_handle_request(r_short), "Fused spec must accept short ctx on any slot");
        CHECK(engine.can_handle_request(r_idx), "Fused spec must accept index_only on any slot");
        CHECK(engine.can_handle_request(r_long), "Fused spec must accept 64K long ctx sparse on any slot");

        // Verify per-slot patch values are strictly distinct & exact (zero cross-slot aliasing!).
        const Qwen4PatchValues pv = engine.build_step_patch_values(r_long);
        uint64_t ple_va = 0ULL, conv_tab_va = 0ULL;
        CHECK(pv.resolve_va(Qwen4PatchTag::kPleStateAddr, kQwen4DirectGlobalPatchLayer, ple_va),
              "kPleStateAddr must resolve");
        CHECK(ple_va == fx.ws.ple_conv_state_va +
                            static_cast<uint64_t>(slot) * fx.dims.ple_conv_slots * fx.dims.hidden4 * sizeof(uint16_t),
              "kPleStateAddr must offset by slot");
        CHECK(pv.resolve_va(Qwen4PatchTag::kConvTableAddr, kQwen4DirectGlobalPatchLayer, conv_tab_va),
              "kConvTableAddr must resolve");
        CHECK(conv_tab_va == fx.ws.conv_table_va + static_cast<uint64_t>(slot) * fx.dims.cow_stride * sizeof(int32_t),
              "kConvTableAddr must offset by slot");

        const uint64_t expected_k_ring_off = static_cast<uint64_t>(slot) * 4ULL * 128ULL * sizeof(uint16_t);
        const uint64_t max_pools           = (fx.dims.max_seq + 3u) / 4u;
        const uint64_t expected_k_pool_off = static_cast<uint64_t>(slot) * max_pools * 128ULL * sizeof(uint16_t);
        for (uint32_t li = 0u; li < kQwen4DirectNumLayers; ++li) {
            if (!fx.layers[li].is_qsa) continue;
            uint64_t k_ring_va = 0ULL, k_pool_va = 0ULL, k_cache_va = 0ULL, v_cache_va = 0ULL;
            CHECK(pv.resolve_va(Qwen4PatchTag::kQsaIdxKRingAddr, static_cast<uint16_t>(li), k_ring_va),
                  "kQsaIdxKRingAddr must resolve for every QSA layer");
            CHECK(pv.resolve_va(Qwen4PatchTag::kQsaIdxKPoolAddr, static_cast<uint16_t>(li), k_pool_va),
                  "kQsaIdxKPoolAddr must resolve for every QSA layer");
            CHECK(pv.resolve_va(Qwen4PatchTag::kQsaKCacheAddr, static_cast<uint16_t>(li), k_cache_va),
                  "kQsaKCacheAddr must resolve for every QSA layer");
            CHECK(pv.resolve_va(Qwen4PatchTag::kQsaVCacheAddr, static_cast<uint16_t>(li), v_cache_va),
                  "kQsaVCacheAddr must resolve for every QSA layer");
            CHECK(k_ring_va == fx.layers[li].qsa_idx_k_ring_va + expected_k_ring_off,
                  "kQsaIdxKRingAddr must offset cleanly by slot");
            CHECK(k_pool_va == fx.layers[li].qsa_idx_k_pool_va + expected_k_pool_off,
                  "kQsaIdxKPoolAddr must offset cleanly by slot");
            const uint64_t packed_off =
                static_cast<uint64_t>(slot) * fx.dims.max_seq * (fx.dims.qsa_kv_dim / 2u);
            CHECK(k_cache_va == fx.layers[li].qsa_k_int4_va + packed_off,
                  "kQsaKCacheAddr must offset cleanly by slot");
            CHECK(v_cache_va == fx.layers[li].qsa_v_int4_va + packed_off,
                  "kQsaVCacheAddr must offset cleanly by slot");
        }
    }

    // Verify greedy slot-0 keeps legacy chain_key (bit 15 clear), while df2_ring_per_slot sets bit 15.
    const auto r_s0 = fx.make_fused_req(kBlk, 0u, 65536u, 2048u, true, false, false, false);
    const auto r_s1 = fx.make_fused_req(kBlk, 1u, 65536u, 2048u, true, false, false, true);
    const auto r_s2 = fx.make_fused_req(kBlk, 2u, 65536u, 2048u, true, false, false, true);
    CHECK((r_s0.chain_key() & (1u << 15u)) == 0u, "Slot-0 greedy chain_key must keep bit 15 clear");
    CHECK((r_s1.chain_key() & (1u << 15u)) != 0u, "Per-slot DF2 ring must set chain_key bit 15");
    CHECK(r_s1.chain_key() == r_s2.chain_key(), "Slots 1 and 2 must share one cached ECB chain via Host-ECB patching");

    // Execute 0 -> 1 -> 2 -> 0 transitions and verify 1 chain launch & 0 host breaks every time.
    const uint32_t prev_ctx_ps = fx.ctx_per_slot_calls;
    for (const auto& req : {r_s0, r_s1, r_s2, r_s0}) {
        launches = 0u;
        Qwen4StepStats st{};
        CHECK(engine.try_step(req, &st, &err), ("Any-slot fused try_step failed: " + err).c_str());
        CHECK(launches == 1u && st.chains_submitted == 1u && st.host_breaks == 0u && st.fused_spec,
              "Any-slot long-context fused spec must execute in 1 unbroken chain");
    }
    CHECK(fx.ctx_per_slot_calls > prev_ctx_ps, "Per-slot DF2 ring chain must invoke context_store_per_slot");

    // Verify Host-ECB 0-byte-diff parity when patching QSA indexer k_ring/k_pool across slots 1 -> 2!
    const auto* bs_base = engine.bucket_state(kBlk);
    CHECK(bs_base != nullptr, "Bucket 8 SRAM state must exist");
    auto ops_tpl = detail_dag::build_full_decode_chain_ops(
        kBlk, fx.dims, cfg, bs_base->sram, fx.kb, mb_map.at(kBlk), fx.layers, fx.ws, r_s1);
    CHECK(!ops_tpl.empty(), "Long-context per-slot fused DAG must build cleanly");

    ::ge::CompiledChainImages tpl_img{};
    CHECK(detail_ecb::build_synthetic_chain_ecb(ops_tpl, tpl_img, &err),
          ("Template synthetic ECB compile failed: " + err).c_str());
    Qwen4PatchTable ptab{};
    CHECK(detail_ecb::scan_ecb_image_for_patches(tpl_img.tpc_img, tpl_img.tpc_stat_chunks, tpl_img.tpc_eng_off_chunks,
                                                 24u, tpl_img.tpc_single_static, false, ptab.tpc_sites, &err),
          ("Scan TPC patch sites failed: " + err).c_str());
    CHECK(detail_ecb::scan_ecb_image_for_patches(tpl_img.mme_img, tpl_img.mme_stat_chunks, tpl_img.mme_eng_off_chunks,
                                                 2u, tpl_img.mme_single_static, true, ptab.mme_sites, &err),
          ("Scan MME patch sites failed: " + err).c_str());
    size_t k_ring_sites = 0u, k_pool_sites = 0u;
    for (const auto& s : ptab.tpc_sites) {
        if (s.tag == Qwen4PatchTag::kQsaIdxKRingAddr) ++k_ring_sites;
        if (s.tag == Qwen4PatchTag::kQsaIdxKPoolAddr) ++k_pool_sites;
    }
    CHECK(k_ring_sites >= 10u && k_pool_sites >= 10u,
          "All 10 QSA layers must record kQsaIdxKRingAddr and kQsaIdxKPoolAddr Host-ECB patch sites");

    for (uint32_t slot : {1u, 2u, 7u}) {
        const auto req = fx.make_fused_req(kBlk, slot, 65536u, 2048u, true, false, false, true);
        const Qwen4PatchValues pv = engine.build_step_patch_values(req);
        std::vector<uint8_t> patched_tpc = tpl_img.tpc_img;
        std::vector<uint8_t> patched_mme = tpl_img.mme_img;
        CHECK(ptab.apply(patched_tpc.data(), patched_tpc.size(), patched_mme.data(), patched_mme.size(), pv),
              "In-place per-slot ECB patch must succeed");

        auto ref_ops = detail_dag::build_full_decode_chain_ops(
            kBlk, fx.dims, cfg, bs_base->sram, fx.kb, mb_map.at(kBlk), fx.layers, fx.ws, r_s1);
        substitute_sentinels_in_ops(ref_ops, pv);
        ::ge::CompiledChainImages ref_img{};
        CHECK(detail_ecb::build_synthetic_chain_ecb(ref_ops, ref_img, &err),
              ("Reference per-slot ECB compile failed: " + err).c_str());
        CHECK(patched_tpc == ref_img.tpc_img, "Patched per-slot TPC ECB must have 0 byte diffs vs fresh compile");
        CHECK(patched_mme == ref_img.mme_img, "Patched per-slot MME ECB must have 0 byte diffs vs fresh compile");
    }
}

// ============================================================================
// Test 7: Non-Greedy Sampled (`temp > 0, top_p < 1`, + Penalties, + FP8 LM Head)
//         Fused Spec Eligibility, DAG Ordering, Fail-Closed Guards & Exact Math
// ============================================================================
void test_fused_spec_non_greedy_sampled_chain_and_math() {
    constexpr uint32_t kBlk = 8u;

    // Part A: DAG ordering, chain_key separation, and fail-closed guards (both BF16 and FP8 LM head).
    for (bool fp8_lm : {false, true}) {
        SyntheticFusedSpecFixture fx(fp8_lm);
        Qwen4DirectConfig cfg{};
        cfg.enabled               = true;
        cfg.max_rows              = 16u;
        cfg.use_hc_pre_mix_t1_fp8 = true;
        cfg.use_qsa_sparse_idx    = true;
        cfg.fused_spec            = true;

        std::unordered_map<uint32_t, Qwen4MmeBank> mb_map{{kBlk, fx.make_mme(kBlk, fp8_lm)}};
        Qwen4DirectDecodeEngine engine;
        std::string err;
        CHECK(engine.init(cfg, fx.dims, Qwen4DirectBackend::make_cpu_mock(),
                          fx.kb, mb_map, fx.layers, fx.ws, {kBlk}, &err),
              ("Sampled fused spec init failed: " + err).c_str());
        CHECK(engine.supports_fused_spec_sampled(kBlk, false),
              "supports_fused_spec_sampled(8, false) must be true");
        CHECK(engine.supports_fused_spec_sampled(kBlk, true),
              "supports_fused_spec_sampled(8, true) must be true");

        const auto r_greedy   = fx.make_fused_req(kBlk, 0u, 512u, 0u, true, false, false, false);
        const auto r_samp     = fx.make_fused_req(kBlk, 1u, 512u, 0u, false, true, false, true);
        const auto r_samp_pen = fx.make_fused_req(kBlk, 2u, 65536u, 2048u, false, true, true, true);

        CHECK(engine.can_handle_request(r_greedy), "Greedy fused spec must remain accepted");
        CHECK(engine.can_handle_request(r_samp), "Non-greedy sampled fused spec on slot 1 must be accepted");
        CHECK(engine.can_handle_request(r_samp_pen),
              "Non-greedy sampled + penalties fused spec on slot 2 @ 64K must be accepted");

        // Distinct chain_keys (bits 30 and 31) while keeping greedy bits 30..31 == 0.
        CHECK((r_greedy.chain_key() & ((1u << 30u) | (1u << 31u))) == 0u,
              "Greedy chain_key must leave sampled bits 30..31 clear");
        CHECK((r_samp.chain_key() & (1u << 30u)) != 0u && (r_samp.chain_key() & (1u << 31u)) == 0u,
              "Sampled chain_key must set bit 30 only");
        CHECK((r_samp_pen.chain_key() & ((1u << 30u) | (1u << 31u))) == ((1u << 30u) | (1u << 31u)),
              "Sampled+penalties chain_key must set bits 30 and 31");

        // Fail-closed invalid combinations must decline cleanly with empty err.
        {
            auto bad1 = r_samp;
            bad1.row_sampled = false; // non-greedy without row_sampled
            CHECK(!engine.can_handle_request(bad1), "Non-greedy fused_spec without row_sampled must decline");
            auto bad2 = r_greedy;
            bad2.row_sampled = true;  // both greedy and row_sampled
            CHECK(!engine.can_handle_request(bad2), "greedy + row_sampled together must decline");
            auto bad3 = r_samp;
            bad3.sampled_penalties = true;
            bad3.row_sampled = false;
            CHECK(!engine.can_handle_request(bad3), "sampled_penalties without row_sampled must decline");
        }

        // Verify exact DAG op ordering in the sampled+penalties chain:
        // LM head -> [post_scale if FP8] -> penalties -> row_sampler -> spec_accept -> ple_commit -> df2_draft
        const auto* bs = engine.bucket_state(kBlk);
        CHECK(bs != nullptr, "Bucket state must exist");
        const auto ops = detail_dag::build_full_decode_chain_ops(
            kBlk, fx.dims, cfg, bs->sram, fx.kb, mb_map.at(kBlk), fx.layers, fx.ws, r_samp_pen);
        CHECK(!ops.empty(), "Sampled+penalties fused DAG must build cleanly");

        int idx_lm = -1, idx_sc = -1, idx_pen = -1, idx_rs = -1, idx_acc = -1, idx_ple = -1, idx_df2 = -1;
        int greedy_hits = 0;
        for (int i = 0; i < static_cast<int>(ops.size()); ++i) {
            const auto& op = ops[static_cast<size_t>(i)];
            if (op.engine_group == ::ge::kScalGroupMme &&
                (op.mme_tmpl == &mb_map.at(kBlk).lm_head || op.mme_tmpl == &mb_map.at(kBlk).lm_head_f8)) {
                idx_lm = i;
            } else if (op.engine_group == ::ge::kScalGroupTpc) {
                const uint64_t kva = op.tpc.kernel_text_hbm_va;
                if (kva == fx.k_greedy_va) ++greedy_hits;
                if (kva == fx.k_post_sc_va) idx_sc = i;
                if (kva == fx.k_pen_va) idx_pen = i;
                if (kva == fx.k_rowsamp_va) idx_rs = i;
                if (kva == fx.kb.spec_accept_i32.hbm_va) idx_acc = i;
                if (kva == fx.kb.ple_commit_bf16.hbm_va) idx_ple = i;
                if (kva == fx.k_df2_va) idx_df2 = i;
            }
        }
        CHECK(greedy_hits == 0, "Sampled fused chain must NOT emit greedy_sampler");
        CHECK(idx_lm >= 0 && idx_pen > idx_lm && idx_rs > idx_pen &&
                  idx_acc > idx_rs && idx_ple > idx_acc && idx_df2 > idx_ple,
              "Sampled fused DAG must order LM -> penalties -> row_sampler -> spec_accept -> ple_commit -> df2_draft");
        if (fp8_lm) {
            CHECK(idx_sc > idx_lm && idx_sc < idx_pen,
                  "FP8 LM head sampled chain must run post-scale strictly between LM head and penalties");
        } else {
            CHECK(idx_sc == -1, "BF16 LM head sampled chain must NOT emit FP8 post-scale");
        }

        // Mock execute all 3 variants in 1 unbroken chain with 0 host breaks.
        for (const auto& req : {r_greedy, r_samp, r_samp_pen}) {
            Qwen4StepStats st{};
            CHECK(engine.try_step(req, &st, &err), ("Sampled fused try_step failed: " + err).c_str());
            CHECK(st.chains_submitted == 1u && st.host_breaks == 0u && st.fused_spec,
                  "Each fused spec mode must run in 1 unbroken chain");
        }
    }

    // Fail-closed when required sampled callback is missing (e.g., FP8 LM head without post-scale).
    {
        SyntheticFusedSpecFixture fx(/*enable_fp8_lm=*/true);
        fx.ws.lm_head_fp8_post_scale = nullptr;
        Qwen4DirectConfig cfg{};
        cfg.enabled = true;
        cfg.max_rows = 16u;
        cfg.fused_spec = true;
        std::unordered_map<uint32_t, Qwen4MmeBank> mb_map{{kBlk, fx.make_mme(kBlk, true)}};
        Qwen4DirectDecodeEngine engine;
        std::string err;
        CHECK(engine.init(cfg, fx.dims, Qwen4DirectBackend::make_cpu_mock(),
                          fx.kb, mb_map, fx.layers, fx.ws, {kBlk}, &err),
              "Init without post_scale must still succeed for greedy");
        CHECK(engine.supports_fused_spec(kBlk), "Greedy fused spec must still be supported");
        CHECK(!engine.supports_fused_spec_sampled(kBlk, false),
              "FP8 LM head without post-scale callback must fail closed for sampled fused spec");
    }

    // Part B: Mathematical correctness of coupled speculative verify sampling, acceptance, and penalties.
    {
        // 1. Per-row seed progression matches `emitted + r` (identical to evaluate_sampled_verify_block).
        banz::rows::RowSetting rs{};
        rs.inv_temp = 1.0f / 0.6f;
        rs.top_k    = 40;
        rs.top_p    = 0.95f;
        rs.min_p    = 0.0f;
        rs.seed     = 0x123456789ABCDEF0ULL;
        const uint64_t emitted_base = 17ULL;
        std::array<banz::rows::RowWords, kBlk> words{};
        for (uint32_t r = 0u; r < kBlk; ++r) {
            words[r] = banz::rows::pack_row(rs, emitted_base + r, 0u);
            if (r > 0u) {
                CHECK(words[r][4] != words[r - 1u][4] || words[r][5] != words[r - 1u][5],
                      "Adjacent verify rows must carry distinct step seeds");
            }
            CHECK(words[r][6] == 0, "Single-lane verify rows must set noise_row = 0");
        }

        // 2. Coupled speculative verify acceptance rule (exact match between banz::rows::accepted_rows
        //    and on-device spec_accept_i32 semantics: full match, partial mismatch, EOS stop, NaN -1 stop).
        auto is_eos = [](int32_t t) noexcept { return t == 151645 || t == 151643; };
        const std::array<int32_t, kBlk> drafts = {100, 101, 102, 103, 104, 105, 106, 107};
        {
            const std::array<int32_t, kBlk> full_match = {101, 102, 103, 104, 105, 106, 107, 999};
            CHECK(banz::rows::accepted_rows(drafts.data(), full_match.data(), kBlk, is_eos) == kBlk,
                  "Full draft match must accept all 8 tokens including bonus");
        }
        {
            const std::array<int32_t, kBlk> partial = {101, 102, 103, 777, 105, 106, 107, 999};
            CHECK(banz::rows::accepted_rows(drafts.data(), partial.data(), kBlk, is_eos) == 4u,
                  "Mismatch at row 3 must accept exactly 4 tokens (3 matched + 1 replacement)");
        }
        {
            const std::array<int32_t, kBlk> eos_mid = {101, 102, 151645, 104, 105, 106, 107, 999};
            CHECK(banz::rows::accepted_rows(drafts.data(), eos_mid.data(), kBlk, is_eos) == 3u,
                  "EOS at row 2 must stop immediately at 3 tokens");
        }
        {
            const std::array<int32_t, kBlk> nan_mid = {101, -1, 103, 104, 105, 106, 107, 999};
            CHECK(banz::rows::accepted_rows(drafts.data(), nan_mid.data(), kBlk, is_eos) == 2u,
                  "Invalid/NaN (-1) at row 1 must halt acceptance cleanly");
        }

        // 3. Empirical target-distribution fidelity check for temperature=0.7, top_p=0.9 (with penalties):
        //    Draws from banz::rows::sample_candidates must match exact softmax-after-top_p distribution
        //    with zero NaNs and tight L1 error across 4000 independent nonces.
        //    Pass 6 candidates with top_k=5 (< 6) so the 6th candidate proves no boundary tie outside top_k.
        const std::array<int32_t, 6> cand_ids = {10, 20, 30, 40, 50, 60};
        const std::array<float, 6> raw_logits = {4.0f, 3.3f, 2.7f, 1.5f, -3.0f, -10.0f};
        // Apply repetition_penalty=1.2 + presence_penalty=0.5 to token 10 (simulating sequential prefix count=1)
        std::array<uint16_t, 6> cand_bf16{};
        std::array<float, 6> adj_logits{};
        for (size_t i = 0u; i < 6u; ++i) {
            float x = raw_logits[i];
            if (cand_ids[i] == 10) {
                x = (x > 0.0f) ? (x / 1.2f) : (x * 1.2f);
                x -= 0.5f;
            }
            cand_bf16[i]  = banz::rows::bf16_bits(x);
            adj_logits[i] = banz::rows::bf16_to_f32(cand_bf16[i]);
        }

        banz::rows::RowSetting eval_rs{};
        eval_rs.inv_temp = 1.0f / 0.7f;
        eval_rs.top_k    = 5;
        eval_rs.top_p    = 0.90f;
        eval_rs.min_p    = 0.0f;
        eval_rs.seed     = 42ULL;

        // Exact reference probabilities after top_k=5, temp=0.7 & nucleus top_p=0.90
        std::array<double, 5> z{};
        double zmax = -1e30;
        for (size_t i = 0u; i < 5u; ++i) {
            z[i] = static_cast<double>(adj_logits[i]) * static_cast<double>(eval_rs.inv_temp);
            zmax = std::max(zmax, z[i]);
        }
        std::array<size_t, 5> order = {0u, 1u, 2u, 3u, 4u};
        std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return z[a] > z[b]; });
        double total_w = 0.0;
        std::array<double, 5> w{};
        for (size_t i = 0u; i < 5u; ++i) {
            w[i] = std::exp(z[i] - zmax);
            total_w += w[i];
        }
        double cum = 0.0;
        size_t keep_n = 0u;
        for (size_t k = 0u; k < 5u; ++k) {
            cum += w[order[k]] / total_w;
            ++keep_n;
            if (cum >= static_cast<double>(eval_rs.top_p)) break;
        }
        std::array<double, 5> ref_p{};
        double kept_w = 0.0;
        for (size_t k = 0u; k < keep_n; ++k) kept_w += w[order[k]];
        for (size_t k = 0u; k < keep_n; ++k) ref_p[order[k]] = w[order[k]] / kept_w;

        auto splitmix64 = [](uint64_t x) noexcept {
            x += 0x9E3779B97F4A7C15ULL;
            x = (x ^ (x >> 30u)) * 0xBF58476D1CE4E5B9ULL;
            x = (x ^ (x >> 27u)) * 0x94D049BB133111EBULL;
            return x ^ (x >> 31u);
        };
        struct DrawRes {
            int32_t tok = -1;
            double prob = 0.0;
            double logprob = 0.0;
            bool score_nan = false;
        };
        constexpr uint32_t kTrials = 4000u;
        std::array<uint32_t, 5> hist{};
        for (uint32_t t = 0u; t < kTrials; ++t) {
            bool spill = false;
            const auto rw = banz::rows::pack_row(eval_rs, t, 0u);
            const auto dr = banz::rows::sample_candidates<DrawRes>(
                cand_bf16.data(), cand_ids.data(), 6u, rw, splitmix64, spill);
            CHECK(!spill && !dr.score_nan && dr.tok >= 0 && std::isfinite(dr.prob) && dr.prob > 0.0,
                  "Sampled draw must be finite, non-NaN, and non-spilling");
            bool matched = false;
            for (size_t i = 0u; i < 5u; ++i) {
                if (cand_ids[i] == dr.tok) {
                    ++hist[i];
                    matched = true;
                    // Tail tokens outside nucleus must have probability 0 and never be drawn!
                    CHECK(ref_p[i] > 0.0, "Token outside top_p nucleus must never be drawn");
                    CHECK(std::abs(dr.prob - ref_p[i]) < 1e-4, "Reported draw probability must match exact nucleus prob");
                    break;
                }
            }
            CHECK(matched, "Drawn token must belong to candidate vocabulary");
        }
        double l1_err = 0.0;
        for (size_t i = 0u; i < 5u; ++i) {
            l1_err += std::abs(static_cast<double>(hist[i]) / static_cast<double>(kTrials) - ref_p[i]);
        }
        CHECK(l1_err < 0.06, "Empirical sampled distribution must closely match target nucleus distribution");
    }
}

void test_fused_spec_top64_chain_and_oracle() {
    // 1. Chain builder: row_top64=true inserts Top-64 scan -> merge -> cand_sampler -> spec_accept(cand_mapped=1).
    constexpr uint32_t kBlk = 8u;
    SyntheticFusedSpecFixture fx(/*enable_fp8_lm=*/false);
    Qwen4DirectConfig cfg{};
    cfg.enabled               = true;
    cfg.max_rows              = 16u;
    cfg.use_hc_pre_mix_t1_fp8 = true;
    cfg.use_qsa_sparse_idx    = true;
    cfg.fused_spec            = true;
    std::unordered_map<uint32_t, Qwen4MmeBank> mb_map{{kBlk, fx.make_mme(kBlk, false)}};
    uint32_t launches = 0u;
    auto backend = Qwen4DirectBackend::make_cpu_mock(
        [&](const ::ge::PreparedChain& ch, double timeout_ms, std::string*) -> bool {
            if (!ch.valid() || timeout_ms <= 0.0) return false;
            ++launches;
            return true;
        });

    Qwen4DirectDecodeEngine eng;
    std::string err;
    CHECK(eng.init(cfg, fx.dims, backend, fx.kb, mb_map, fx.layers, fx.ws, {kBlk}, &err),
          ("Top-64 fused spec engine init failed: " + err).c_str());
    CHECK(kQwen4FusedSpecAbiVersion == 2u, "Fused spec ABI version must be 2 for candidate mapping");
    CHECK(eng.supports_fused_spec_sampled(kBlk, true, true), "Top-64 sampled fused spec must be supported");

    const auto req_full  = fx.make_fused_req(kBlk, 1u, 1024u, 0u, false, true, true, true, false);
    const auto req_top64 = fx.make_fused_req(kBlk, 1u, 1024u, 0u, false, true, true, true, true);
    const auto req_grdy  = fx.make_fused_req(kBlk, 1u, 1024u, 0u, true,  false, false, true, false);
    CHECK(req_top64.chain_key() != req_full.chain_key(), "row_top64 must produce a distinct chain_key (bit 14)");
    CHECK(req_top64.chain_key() != req_grdy.chain_key(), "row_top64 must not collide with greedy chain_key");
    CHECK(eng.can_handle_request(req_top64), "can_handle_request must accept valid row_top64 request");

    auto bad_t64 = req_grdy;
    bad_t64.row_top64 = true;
    CHECK(!eng.can_handle_request(bad_t64), "Greedy request with row_top64 must fail closed");

    // Fail-closed: missing row_cand_ids_va must reject row_top64 while keeping full row_sampler working.
    SyntheticFusedSpecFixture fx_no_t64(/*enable_fp8_lm=*/false);
    fx_no_t64.ws.row_cand_ids_va = 0ULL;
    Qwen4DirectDecodeEngine eng_no_t64;
    CHECK(eng_no_t64.init(cfg, fx_no_t64.dims, backend, fx_no_t64.kb, mb_map, fx_no_t64.layers, fx_no_t64.ws, {kBlk}, &err),
          "Engine without row_cand_ids_va should still initialize");
    CHECK(!eng_no_t64.supports_fused_spec_sampled(kBlk, false, true), "Missing row_cand_ids_va must reject top64");
    CHECK(eng_no_t64.supports_fused_spec_sampled(kBlk, false, false), "Full row_sampler must remain supported");
    CHECK(!eng_no_t64.can_handle_request(req_top64), "can_handle_request must reject top64 without cand_ids VA");

    // Build and inspect Top-64 chain ops + execute via try_step().
    Qwen4StepStats st_t64{};
    CHECK(eng.try_step(req_top64, &st_t64, &err), ("Top-64 sampled fused step failed: " + err).c_str());
    CHECK(st_t64.tpc_op_count > 0u && launches >= 1u, "Top-64 sampled fused step must launch direct chain");
    const auto* bs_t64 = eng.bucket_state(req_top64.chain_key());
    CHECK(bs_t64 != nullptr, "Top-64 chain must be cached under its chain_key");
    const auto* bs_base = eng.bucket_state(kBlk);
    CHECK(bs_base != nullptr, "Base bucket state must exist");
    if (bs_base) {
        auto built_t64 = detail_dag::build_full_decode_chain_ops(
            kBlk, fx.dims, cfg, bs_base->sram, fx.kb, mb_map.at(kBlk), fx.layers, fx.ws, req_top64);
        int top64_ops = 0, cand_ops = 0, full_row_ops = 0, acc_ops = 0;
        int idx_pen = -1, idx_t64_first = -1, idx_t64_last = -1, idx_cand = -1, idx_acc = -1;
        for (int i = 0; i < static_cast<int>(built_t64.size()); ++i) {
            const auto& op = built_t64[static_cast<size_t>(i)];
            if (op.engine_group != ::ge::kScalGroupTpc) continue;
            if (op.tpc.kernel_text_hbm_va == fx.k_pen_va) idx_pen = i;
            if (op.tpc.kernel_text_hbm_va == fx.k_top64_va) {
                if (idx_t64_first < 0) idx_t64_first = i;
                idx_t64_last = i;
                ++top64_ops;
            }
            if (op.tpc.kernel_text_hbm_va == fx.k_candsamp_va) { idx_cand = i; ++cand_ops; }
            if (op.tpc.kernel_text_hbm_va == fx.k_rowsamp_va) ++full_row_ops;
            if (op.tpc.kernel_text_hbm_va == fx.kb.spec_accept_i32.hbm_va) {
                idx_acc = i;
                ++acc_ops;
                CHECK(op.tpc.tensors.size() == 11u, "spec_accept ABI v2 must pass 11 tensors (cand_ids at index 10)");
                CHECK(op.tpc.srfs.size() == 2u && op.tpc.srfs[1] == 1u,
                      "spec_accept must set cand_mapped=1 when row_top64=true");
                const uint64_t t10_va =
                    uint64_t(op.tpc.tensors[10].base_addr_low) | (uint64_t(op.tpc.tensors[10].base_addr_high) << 32u);
                CHECK(t10_va == fx.ws.row_cand_ids_va && op.tpc.tensors[10].dim_0_size == 64u &&
                          op.tpc.tensors[10].dim_1_size == kBlk,
                      "spec_accept tensor 10 must point to row_cand_ids_va [64, tokens]");
            }
        }
        CHECK(top64_ops == 2, "Top-64 chain must emit exactly 2 ops (scan + merge)");
        CHECK(cand_ops == 1 && full_row_ops == 0, "Top-64 chain must call cand_sampler, not full row_sampler");
        CHECK(acc_ops == 1, "Top-64 chain must emit exactly 1 spec_accept op");
        CHECK(idx_pen >= 0 && idx_t64_first > idx_pen && idx_cand > idx_t64_last && idx_acc > idx_cand,
              "Top-64 chain must order penalties -> scan -> merge -> cand_sampler -> spec_accept");
    }

    // Greedy chain must pass cand_mapped=0 and dummy tensor 10.
    if (bs_base) {
        auto built_grdy = detail_dag::build_full_decode_chain_ops(
            kBlk, fx.dims, cfg, bs_base->sram, fx.kb, mb_map.at(kBlk), fx.layers, fx.ws, req_grdy);
        int acc_ops = 0;
        for (const auto& op : built_grdy) {
            if (op.engine_group == ::ge::kScalGroupTpc &&
                op.tpc.kernel_text_hbm_va == fx.kb.spec_accept_i32.hbm_va) {
                ++acc_ops;
                CHECK(op.tpc.tensors.size() == 11u && op.tpc.srfs.size() == 2u && op.tpc.srfs[1] == 0u,
                      "Greedy spec_accept must set cand_mapped=0");
            }
        }
        CHECK(acc_ops == 1, "Greedy chain must emit 1 spec_accept op");
    }

    // 2. Host oracle: 4,096 draws from a 64-candidate row with top_k=12, top_p=0.9, chi-square z < 5.
    {
        auto f2bf16 = [](float f) -> uint16_t {
            uint32_t u = 0u;
            std::memcpy(&u, &f, 4u);
            return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16u) & 1u)) >> 16u);
        };
        auto bf16_2f = [](uint16_t b) -> float {
            const uint32_t u = static_cast<uint32_t>(b) << 16u;
            float f = 0.0f;
            std::memcpy(&f, &u, 4u);
            return f;
        };
        constexpr uint32_t kCand = 64u;
        std::array<uint16_t, kCand> cvals{};
        std::array<int32_t, kCand> cids{};
        std::array<int32_t, kCand> ranks{};
        for (uint32_t i = 0u; i < kCand; ++i) {
            cvals[i] = f2bf16(4.0f - 0.18f * static_cast<float>(i));
            cids[i]  = static_cast<int32_t>(10000u + i * 37u);
            ranks[i] = static_cast<int32_t>(i);
        }
        banz::rows::RowSetting rs{};
        rs.inv_temp = 1.0f / 0.8f;
        rs.top_k    = 12;
        rs.top_p    = 0.9f;
        rs.min_p    = 0.0f;
        rs.seed     = 0x9E3779B97F4A7C15ULL;
        rs.seeded   = true;

        std::array<double, kCand> exps{};
        const double max_s = static_cast<double>(bf16_2f(cvals[0])) * static_cast<double>(rs.inv_temp);
        double sum_k = 0.0;
        for (uint32_t i = 0u; i < 12u; ++i) {
            exps[i] = std::exp(static_cast<double>(bf16_2f(cvals[i])) * static_cast<double>(rs.inv_temp) - max_s);
            sum_k += exps[i];
        }
        uint32_t keep_n = 0u;
        double cum = 0.0;
        for (uint32_t i = 0u; i < 12u; ++i) {
            cum += exps[i] / sum_k;
            ++keep_n;
            if (cum >= static_cast<double>(rs.top_p)) break;
        }
        double keep_sum = 0.0;
        for (uint32_t i = 0u; i < keep_n; ++i) keep_sum += exps[i];
        std::array<double, kCand> ref_p{};
        for (uint32_t i = 0u; i < keep_n; ++i) ref_p[i] = exps[i] / keep_sum;

        auto splitmix64 = [](uint64_t x) -> uint64_t {
            x += 0x9E3779B97F4A7C15ULL;
            x = (x ^ (x >> 30u)) * 0xBF58476D1CE4E5B9ULL;
            x = (x ^ (x >> 27u)) * 0x94D049BB133111EBULL;
            return x ^ (x >> 31u);
        };
        struct DrawRes { int32_t tok = -1; double prob = 0.0; double logprob = 0.0; bool score_nan = false; };
        constexpr uint32_t kDraws = 4096u;
        std::array<uint32_t, kCand> counts{};
        for (uint32_t t = 0u; t < kDraws; ++t) {
            bool spill = false;
            const auto rw = banz::rows::pack_row(rs, t, 0u);
            const auto dr = banz::rows::sample_candidates<DrawRes>(
                cvals.data(), ranks.data(), kCand, rw, splitmix64, spill);
            CHECK(!spill && !dr.score_nan && dr.tok >= 0 && dr.tok < int32_t(kCand),
                  "Top-64 draw rank must be valid and non-spilling");
            const uint32_t rk = static_cast<uint32_t>(dr.tok);
            const int32_t mapped_id = cids[rk];
            CHECK(mapped_id == static_cast<int32_t>(10000u + rk * 37u), "Rank-to-vocab mapping must match");
            CHECK(rk < keep_n && ref_p[rk] > 0.0, "No draw may fall outside the kept top_k/top_p set");
            ++counts[rk];
        }
        double chi2 = 0.0;
        for (uint32_t i = 0u; i < keep_n; ++i) {
            const double exp_c = ref_p[i] * static_cast<double>(kDraws);
            const double diff = static_cast<double>(counts[i]) - exp_c;
            chi2 += (diff * diff) / exp_c;
        }
        const double df = static_cast<double>(keep_n - 1u);
        const double z = (chi2 - df) / std::sqrt(2.0 * df);
        CHECK(z < 5.0, "Top-64 4096-draw chi-square z-score must be < 5");
    }
}

void test_df2_topk16_wavefront_host_twin() {
    auto t16_key_u16 = [](uint16_t bits) -> uint16_t {
        const uint16_t abs_b = static_cast<uint16_t>(bits & 0x7FFFu);
        if (abs_b > 0x7F80u || bits == 0xFF80u) return 0x0000u;
        const uint16_t canon = (bits == 0x8000u) ? 0x0000u : bits;
        return (canon > 0x7FFFu) ? static_cast<uint16_t>(canon ^ 0xFFFFu)
                                 : static_cast<uint16_t>(canon ^ 0x8000u);
    };
    auto run_wavefront_twin = [&](const std::vector<uint16_t>& row,
                                  std::array<int32_t, 16>& out_ids,
                                  std::array<uint16_t, 16>& out_scs) {
        std::array<std::array<uint32_t, 64>, 16> a{};
        const uint32_t n_blk = static_cast<uint32_t>(row.size() >> 7u);
        uint32_t inv = 0xFFFFu;
        auto cx = [](uint32_t& t, uint32_t& x) {
            const uint32_t hi = std::max(t, x);
            x = std::min(t, x);
            t = hi;
        };
        for (uint32_t bi = 0u; bi < n_blk; ++bi) {
            for (uint32_t lane = 0u; lane < 64u; ++lane) {
                const uint32_t k1 = t16_key_u16(row[bi * 128u + lane]);
                const uint32_t k2 = t16_key_u16(row[bi * 128u + 64u + lane]);
                uint32_t x = (k1 == 0u) ? 0u : ((k1 << 16u) | (inv - lane));
                uint32_t y = (k2 == 0u) ? 0u : ((k2 << 16u) | ((inv - 64u) - lane));
                cx(a[0][lane], x);
                for (uint32_t lv = 1u; lv < 15u; ++lv) {
                    cx(a[lv][lane], x);
                    cx(a[lv - 1u][lane], y);
                }
                a[15][lane] = std::max(a[15][lane], x);
                cx(a[14][lane], y);
                a[15][lane] = std::max(a[15][lane], y);
            }
            inv -= 128u;
        }
        auto sort_desc = [&](std::array<std::array<uint32_t, 64>, 16>& g) {
            for (int st = 8; st >= 1; st >>= 1) {
                for (int j = 0; j < 16; ++j) {
                    if ((j & st) != 0) continue;
                    for (uint32_t lane = 0u; lane < 64u; ++lane) {
                        const uint32_t u = g[j][lane], v = g[j + st][lane];
                        g[j][lane]      = std::max(u, v);
                        g[j + st][lane] = std::min(u, v);
                    }
                }
            }
        };
        for (uint32_t st = 32u; st >= 1u; st >>= 1u) {
            auto prev = a;
            for (int j = 0; j < 8; ++j) {
                for (uint32_t lane = 0u; lane < 64u; ++lane) {
                    const uint32_t p = prev[j][lane];
                    const uint32_t q = prev[15 - j][lane];
                    a[j][lane]      = std::max(p, prev[15 - j][lane ^ st]);
                    a[15 - j][lane] = std::max(q, prev[j][lane ^ st]);
                }
            }
            sort_desc(a);
        }
        for (uint32_t j = 0u; j < 16u; ++j) {
            const uint32_t o = a[j][j];
            const uint32_t key = o >> 16u;
            const uint32_t loc = 0xFFFFu - (o & 0xFFFFu);
            const uint16_t bits = (key == 0u) ? 0xFF80u
                                              : static_cast<uint16_t>((key >= 0x8000u) ? (key ^ 0x8000u)
                                                                                       : ((key ^ 0xFFFFu) & 0xFFFFu));
            out_ids[j] = (key == 0u) ? -1 : static_cast<int32_t>(loc);
            out_scs[j] = bits;
        }
    };
    auto run_bruteforce = [&](const std::vector<uint16_t>& row,
                              std::array<int32_t, 16>& out_ids,
                              std::array<uint16_t, 16>& out_scs) {
        std::vector<std::pair<uint16_t, int32_t>> items;
        items.reserve(row.size());
        for (size_t i = 0u; i < row.size(); ++i) {
            const uint16_t k = t16_key_u16(row[i]);
            if (k != 0u) items.push_back({k, static_cast<int32_t>(i)});
        }
        std::sort(items.begin(), items.end(), [](const auto& x, const auto& y) {
            return (x.first != y.first) ? (x.first > y.first) : (x.second < y.second);
        });
        for (size_t j = 0u; j < 16u; ++j) {
            if (j < items.size()) {
                const uint16_t k = items[j].first;
                out_ids[j] = items[j].second;
                out_scs[j] = static_cast<uint16_t>((k >= 0x8000u) ? (k ^ 0x8000u) : ((k ^ 0xFFFFu) & 0xFFFFu));
            } else {
                out_ids[j] = -1;
                out_scs[j] = 0xFF80u;
            }
        }
    };

    auto verify_case = [&](const char* name, const std::vector<uint16_t>& row) {
        std::array<int32_t, 16> got_ids{}, ref_ids{};
        std::array<uint16_t, 16> got_scs{}, ref_scs{};
        run_wavefront_twin(row, got_ids, got_scs);
        run_bruteforce(row, ref_ids, ref_scs);
        CHECK(got_ids == ref_ids && got_scs == ref_scs, name);
    };

    {
        std::vector<uint16_t> r(4096u, 0xC100u);
        for (uint32_t w = 0u; w < 16u; ++w) r[w * 128u + 0u] = static_cast<uint16_t>(0x4100u + w);
        verify_case("Top16 wavefront must match brute force when all 16 winners sit in lane 0", r);
    }
    {
        std::vector<uint16_t> r(512u, 0x8000u);
        for (size_t i = 0u; i < r.size(); i += 2u) r[i] = 0x0000u;
        verify_case("Top16 wavefront must break +0.0/-0.0 ties by lowest local id", r);
    }
    {
        std::vector<uint16_t> r(512u, 0x7FC0u);
        r[17]  = 0xFF80u;
        r[3]   = 0xBF80u;
        r[199] = 0x3F80u;
        r[200] = 0x7F80u;
        r[411] = 0xFF7Fu;
        r[511] = 0xC000u;
        verify_case("Top16 wavefront must drop NaN/-Inf and preserve +Inf/-max_finite", r);
    }
    {
        std::vector<uint16_t> r(32768u);
        uint32_t s = 0x12345678u;
        for (size_t i = 0u; i < r.size(); ++i) {
            s = s * 1664525u + 1013904223u;
            const uint16_t b = static_cast<uint16_t>((s >> 16u) & 0xFFFFu);
            r[i] = (i % 97u == 0u) ? 0x4200u : b;
        }
        verify_case("Top16 wavefront must match brute force on full 32768-element shard with ties/NaNs", r);
    }
}

} // namespace

int main() {
    RUN_TEST(test_env_buckets_and_topology);
    RUN_TEST(test_sram_layouts_all_buckets);
    RUN_TEST(test_host_ecb_patching_parity_and_speed);
    RUN_TEST(test_full_40layer_chain_and_mock_execution);
    RUN_TEST(test_fail_closed_safety);
    RUN_TEST(test_fused_spec_any_slot_and_long_context);
    RUN_TEST(test_fused_spec_non_greedy_sampled_chain_and_math);
    RUN_TEST(test_fused_spec_top64_chain_and_oracle);
    RUN_TEST(test_df2_topk16_wavefront_host_twin);

    std::printf("\nSummary: %d passed, %d failed\n", g_passed, g_failed);
    return (g_failed == 0) ? 0 : 1;
}
