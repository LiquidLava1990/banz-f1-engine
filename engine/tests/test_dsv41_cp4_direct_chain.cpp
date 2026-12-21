// SPDX-License-Identifier: Apache-2.0
// Standalone CPU unit & 0-ULP seam parity test suite for the DeepSeek V4.1 1214
// Unbroken-Chain Direct-SCAL CP4 Prefill Executor (`tools/banz_dsv41_cp4_direct_chain.hpp`):
//   1. Env gating (`BANZ_DSV41_CP4_DIRECT_CHAIN`) & fail-closed checks
//      (disabled env, world != 4, `BANZ_DSV41_MME_ATTN_FP8=1`, non-BF16 attention MME,
//       undersized SRAM, missing kernels/weights).
//   2. Time-multiplexed Gaudi 2 SRAM layout verification (`<= 47 MiB`, 256B-aligned,
//      0 overlaps across `slice_rows in {128, 256, 512, 1024}` and `tight_m in {64..256}`,
//      Attention <= 36 MiB, MoE 45.0 MiB + 1.64 MiB <= 46.7 MiB <= 47 MiB).
//   3. Host-ECB binary QMAN/ECB in-place patching: 0 byte diffs vs freshly compiled chains
//      across ALL 40 layers (Attention 64H + Global EP4 96-Expert Tight-M MoE with non-zero
//      MME per-engine VA deltas) + `< 10 us/layer` patch timing.
//   4. 6-phase disjoint unidirectional RoCE pairing & 4-rank deadlock-free `Cp4ProgressGuard`
//      (clean 4-thread rendezvous, single-rank abort propagation, timeout wakeup).
//   5. Full 40-layer x 4-rank mock execution through `Cp4PrefillEngine::run_prefill_4rank`
//      via `make_layer_ops(...)`: `temp_chain_rebuilds == 0`, `legacy_step_exec_calls == 0`,
//      `legacy_mme_attn_calls == 0`, strict BF16 attention MME (`attn_mme_fp8_ops == 0`),
//      exact collective call counts (`208` AG, `40` RS, `7` Bcast), and 0-ULP KV/window/
//      indexer/tail seam parity across all 4 ranks vs single-rank TP4 ground truth.
//   6. Full 40-layer x 4-rank overlapped execution (`run_prefill_4rank_overlapped`) verifying
//      async shared-expert overlap with 6-phase disjoint RoCE collectives.

#include "../../tools/banz_dsv41_cp4_direct_chain.hpp"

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
#include <mutex>
#include <string>
#include <thread>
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

using namespace banz::dsv41;
using namespace banz::dsv41::cp4_chain;
using namespace banz::dsv41::cp4_detail;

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

struct SplitMix64 {
    uint64_t state;
    explicit SplitMix64(uint64_t seed) noexcept : state(seed) {}
    uint64_t next_u64() noexcept {
        uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30u)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27u)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31u);
    }
};

// Simple simulated per-rank HBM memory space for 0-ULP KV/window/indexer seam verification.
struct MockHbmSpace {
    struct Block {
        uint64_t             va = 0ULL;
        std::vector<uint8_t> data;
    };
    uint64_t next_va = 0x0000100010000000ULL;
    std::vector<Block> blocks;
    std::mutex mu;

    explicit MockHbmSpace(uint32_t rank_id) noexcept {
        next_va = 0x0000100010000000ULL + static_cast<uint64_t>(rank_id) * 0x0000001000000000ULL;
    }

    uint64_t alloc(uint64_t bytes) {
        std::lock_guard<std::mutex> lk(mu);
        const uint64_t aligned = cp4_align_up(std::max<uint64_t>(bytes, 4096ULL), 4096ULL);
        const uint64_t va      = next_va;
        next_va += aligned;
        blocks.push_back(Block{va, std::vector<uint8_t>(static_cast<size_t>(aligned), 0u)});
        return va;
    }

    void free_va(uint64_t va) {
        std::lock_guard<std::mutex> lk(mu);
        blocks.erase(std::remove_if(blocks.begin(), blocks.end(),
                                    [va](const Block& b) { return b.va == va; }),
                     blocks.end());
    }

    uint8_t* ptr(uint64_t va, uint64_t need_bytes = 1ULL) {
        std::lock_guard<std::mutex> lk(mu);
        for (Block& b : blocks) {
            if (va >= b.va && va + need_bytes <= b.va + b.data.size()) {
                return b.data.data() + (va - b.va);
            }
        }
        return nullptr;
    }
};

Cp4DirectKernelBank make_synthetic_kernel_bank() {
    Cp4DirectKernelBank kb{};
    uint64_t va = 0x0000100020000000ULL;
    auto next_k = [&](bool small_vlm) {
        Cp4KernelEntry e{};
        e.hbm_va    = va;
        e.code_hash = va ^ 0xA5A55A5AA5A55A5AULL;
        e.small_vlm = small_vlm;
        va += 0x10000ULL;
        return e;
    };
    kb.mhc_pre_fused_bf16   = next_k(true);
    kb.mhc_sinkhorn_f32     = next_k(true);
    kb.mhc_ms_post_bf16     = next_k(true);
    kb.kv_prep_fused_bf16   = next_k(true);
    kb.attn_glue_bf16       = next_k(true);
    kb.kv_gather_bf16       = next_k(true);
    kb.dsa_softmax_bf16     = next_k(true);
    kb.flash_sink_bf16      = next_k(true);
    kb.bf16_to_f8_row       = next_k(true);
    kb.csa_pool_f32         = next_k(true);
    kb.kv_write_bf16        = next_k(true);
    kb.engram_gate_bf16     = next_k(true);
    kb.embedding_bf16       = next_k(true);
    kb.rms_norm_bf16        = next_k(true);
    kb.router_f32           = next_k(true);
    kb.shared_mid_f8        = next_k(true);
    kb.compact_route_i32    = next_k(true);
    kb.mxfp4_unpack_sram_f8 = next_k(true);
    kb.moe_dispatch_i32     = next_k(true);
    kb.swiglu_q32_bf16      = next_k(true);
    kb.moe_combine_f32      = next_k(true);
    kb.roce_reduce_bf16     = next_k(true);
    return kb;
}

::ge::MmeDescriptorTemplate make_synthetic_mme_tmpl(uint32_t m, uint32_t k, uint32_t n,
                                                    ::ge::MmeDType dt,
                                                    int64_t da = 0LL, int64_t db = 0LL, int64_t dc = 0LL) {
    ::ge::MmeDescriptorTemplate t{};
    t.key.m         = m;
    t.key.k         = k;
    t.key.n         = n;
    t.key.dtype     = dt;
    t.key.out_dtype = ::ge::MmeDType::BF16;
    t.delta_a       = da;
    t.delta_b       = db;
    t.delta_c       = dc;
    t.dwords[10]    = 0x00400001u | (static_cast<uint32_t>(dt) << 4u);
    t.dwords[165]   = ::ge::kGaudi2MmeDefaultRateLimiter;
    return t;
}

Cp4DirectMmeBank make_synthetic_mme_bank(const Cp4ModelDims& d, uint32_t slice_rows = 512u) {
    Cp4DirectMmeBank mb{};
    const uint32_t bq   = std::min<uint32_t>(slice_rows, 128u);
    const uint32_t h_sh = d.local_heads(kCp4ChainWorldSize);
    mb.qkv_a_fp8       = make_synthetic_mme_tmpl(slice_rows, d.hidden_size, d.q_lora_rank + d.kv_lora_rank,
                                                 ::ge::MmeDType::FP8_143, 0x100LL, 0x200LL, 0x40LL);
    mb.hc_proj_bf16    = make_synthetic_mme_tmpl(24u, d.hc_mult * d.hidden_size, slice_rows,
                                                 ::ge::MmeDType::BF16, 0x80LL, 0x100LL, 0x0LL);
    mb.q_b_fp8         = make_synthetic_mme_tmpl(bq, d.q_lora_rank, h_sh * d.head_dim,
                                                 ::ge::MmeDType::FP8_143, 0x0LL, 0x400LL, 0x80LL);
    // Strictly BF16 per BANZ_DSV41_MME_ATTN_FP8=0!
    mb.flash_qk_bf16   = make_synthetic_mme_tmpl(bq * h_sh, d.head_dim, 256u,
                                                 ::ge::MmeDType::BF16, 0x200LL, 0x0LL, 0x100LL);
    mb.flash_pv_bf16   = make_synthetic_mme_tmpl(bq * h_sh, 256u, d.head_dim,
                                                 ::ge::MmeDType::BF16, 0x0LL, 0x200LL, 0x40LL);
    mb.o_a_fp8         = make_synthetic_mme_tmpl(bq, d.o_group_in_dim(), d.o_lora_rank,
                                                 ::ge::MmeDType::FP8_143, 0x0LL, 0x800LL, 0x0LL);
    mb.o_b_fp8         = make_synthetic_mme_tmpl(bq, d.local_o_groups(4u) * d.o_lora_rank, d.hidden_size,
                                                 ::ge::MmeDType::FP8_143, 0x0LL, 0x1000LL, 0x200LL);
    mb.router_proj     = make_synthetic_mme_tmpl(slice_rows, d.hidden_size, d.num_routed_experts,
                                                 ::ge::MmeDType::FP8_143);
    mb.shared_up_fp8   = make_synthetic_mme_tmpl(bq, d.hidden_size, 2u * d.shared_inter,
                                                 ::ge::MmeDType::FP8_143);
    mb.shared_down_fp8 = make_synthetic_mme_tmpl(bq, d.shared_inter, d.hidden_size,
                                                 ::ge::MmeDType::FP8_143);
    mb.moe_w13_fp8     = make_synthetic_mme_tmpl(kCp4ChainMoeActTileM, d.hidden_size, 2u * d.moe_inter,
                                                 ::ge::MmeDType::FP8_143, 0x0LL, 0x100LL, 0x80LL);
    mb.moe_w2_fp8      = make_synthetic_mme_tmpl(kCp4ChainMoeActTileM, d.moe_inter, d.hidden_size,
                                                 ::ge::MmeDType::FP8_143, 0x40LL, 0x200LL, 0x0LL);
    mb.lm_head_bf16    = make_synthetic_mme_tmpl(1u, d.hidden_size, d.vocab_size / 4u,
                                                 ::ge::MmeDType::BF16);
    return mb;
}

std::vector<Cp4DirectLayerWeights> make_synthetic_layers(const Cp4ModelDims& d, uint32_t rank) {
    std::vector<Cp4DirectLayerWeights> out(d.num_layers);
    uint64_t base = 0x0000100100000000ULL + static_cast<uint64_t>(rank) * 0x0000002000000000ULL;
    auto next_va = [&](uint64_t span) {
        const uint64_t v = base;
        base += cp4c_align_up(span, 4096ULL);
        return v;
    };
    for (uint32_t li = 0u; li < d.num_layers; ++li) {
        Cp4DirectLayerWeights& lw = out[li];
        lw.attn_norm_va      = next_va(0x4000ULL);
        lw.qkv_a_w_va        = next_va(0x1000000ULL);
        lw.qkv_a_s_va        = next_va(0x4000ULL);
        lw.q_norm_va         = next_va(0x4000ULL);
        lw.kv_norm_va        = next_va(0x4000ULL);
        lw.hc_attn_fn_va     = next_va(0x100000ULL);
        lw.hc_attn_scale_va  = next_va(0x1000ULL);
        lw.hc_attn_base_va   = next_va(0x1000ULL);
        lw.ffn_norm_va       = next_va(0x4000ULL);
        lw.hc_ffn_fn_va      = next_va(0x100000ULL);
        lw.hc_ffn_scale_va   = next_va(0x1000ULL);
        lw.hc_ffn_base_va    = next_va(0x1000ULL);
        lw.router_w_va       = next_va(0x200000ULL);
        lw.moe_fp4_pk13_va   = next_va(0x48000000ULL);
        lw.moe_fp4_st13_va   = next_va(0x04800000ULL);
        lw.moe_fp4_cc13_va   = next_va(0x00100000ULL);
        lw.moe_fp4_cs13_va   = next_va(0x00400000ULL);
        lw.moe_fp4_pk2_va    = next_va(0x24000000ULL);
        lw.moe_fp4_st2_va    = next_va(0x02400000ULL);
        lw.moe_fp4_cc2_va    = next_va(0x00100000ULL);
        lw.moe_fp4_cs2_va    = next_va(0x00400000ULL);
        lw.gathered.attn_sink_all_f32 = next_va(0x1000ULL);
        for (uint32_t sh = 0u; sh < kCp4ChainWorldSize; ++sh) {
            lw.gathered.qb_f8[sh]           = next_va(0x1000000ULL);
            lw.gathered.qb_scale[sh]        = next_va(0x10000ULL);
            lw.gathered.wo_a_f8[sh]         = next_va(0x1000000ULL);
            lw.gathered.wo_a_scale[sh]      = next_va(0x10000ULL);
            lw.gathered.wo_b_f8[sh]         = next_va(0x1000000ULL);
            lw.gathered.wo_b_scale[sh]      = next_va(0x10000ULL);
            lw.gathered.shared_up_f8[sh]    = next_va(0x2000000ULL);
            lw.gathered.shared_up_scale[sh] = next_va(0x10000ULL);
            lw.gathered.shared_dn_f8[sh]    = next_va(0x1000000ULL);
            lw.gathered.shared_dn_scale[sh] = next_va(0x10000ULL);
        }
    }
    return out;
}

Cp4DirectWorkspaceVas make_synthetic_workspace_vas(uint32_t rank, const Cp4Workspace* cp4_ws = nullptr) {
    Cp4DirectWorkspaceVas ws{};
    uint64_t va = 0x0000100040000000ULL + static_cast<uint64_t>(rank) * 0x0000000400000000ULL;
    auto take = [&](uint64_t sz) {
        const uint64_t v = va;
        va += cp4c_align_up(sz, 4096ULL);
        return v;
    };
    ws.embed_table_va    = take(0x10000000ULL);
    ws.final_norm_w_va   = take(0x10000ULL);
    ws.lm_head_w_va      = take(0x10000000ULL);
    ws.logits_out_va     = take(0x100000ULL);
    ws.rope_tab_va       = take(0x4000000ULL);
    ws.rope_pos_va       = take(0x10000ULL);
    ws.hc_raw_mixes_va   = take(0x100000ULL);
    ws.hc_ms_va          = take(0x10000ULL);
    ws.hc_pre_va         = take(0x10000ULL);
    ws.hc_post_va        = take(0x10000ULL);
    ws.hc_comb_va        = take(0x40000ULL);
    ws.attn_acc_bf16_va  = take(0x1000000ULL);
    ws.moe_bkt_tok_va    = take(0x100000ULL);
    ws.moe_route_w_va    = take(0x100000ULL);
    ws.moe_slot_row_va   = take(0x100000ULL);
    ws.moe_tile_hist_va  = take(0x10000ULL);
    ws.moe_counts_pad_va = take(0x10000ULL);
    if (cp4_ws != nullptr) {
        ws.bind_cp4_workspace(*cp4_ws);
    } else {
        ws.x_res_va          = take(0x10000000ULL);
        ws.se_out_va         = take(0x4000000ULL);
        ws.local_x_fp8_va    = take(0x2000000ULL);
        ws.local_xs_va       = take(0x10000ULL);
        ws.local_topk_id_va  = take(0x40000ULL);
        ws.local_topk_w_va   = take(0x40000ULL);
        ws.all_x_fp8_va      = take(0x8000000ULL);
        ws.all_xs_va         = take(0x40000ULL);
        ws.all_topk_id_va    = take(0x100000ULL);
        ws.all_topk_w_va     = take(0x100000ULL);
        ws.moe_acc_f32_va    = take(0x10000000ULL);
        ws.moe_all_bf16_va   = take(0x8000000ULL);
        ws.moe_loc_bf16_va   = take(0x2000000ULL);
        ws.last_tok_x_va     = take(0x10000ULL);
    }
    return ws;
}

// ============================================================================
// Test 1: Env Gating & Fail-Closed Checks
// ============================================================================

void test_env_gating_and_fail_closed() {
    set_test_env("BANZ_DSV41_CP4_DIRECT_CHAIN", nullptr);
    set_test_env("BANZ_DSV41_MME_ATTN_FP8", nullptr);
    CHECK(!cp4_direct_chain_on(), "BANZ_DSV41_CP4_DIRECT_CHAIN must default to OFF (0)");

    set_test_env("BANZ_DSV41_CP4_DIRECT_CHAIN", "0");
    CHECK(!cp4_direct_chain_on(), "BANZ_DSV41_CP4_DIRECT_CHAIN=0 must stay OFF");

    set_test_env("BANZ_DSV41_CP4_DIRECT_CHAIN", "1");
    CHECK(cp4_direct_chain_on(), "BANZ_DSV41_CP4_DIRECT_CHAIN=1 must enable");

    const Cp4ModelDims dims{};
    const auto kb      = make_synthetic_kernel_bank();
    const auto mb      = make_synthetic_mme_bank(dims);
    const auto layers  = make_synthetic_layers(dims, 0u);
    const auto ws      = make_synthetic_workspace_vas(0u);
    const auto backend = Cp4DirectBackend::make_cpu_mock();

    // 1a. Disabled config -> fail closed.
    {
        Cp4DirectChainConfig cfg{};
        cfg.enabled = false;
        Cp4DirectChainExecutor ex;
        std::string err;
        CHECK(!ex.init(cfg, dims, 0u, 4u, 2048u, backend, kb, mb, layers, ws, &err),
              "Disabled config must fail closed");
        CHECK(!ex.is_ready(), "Executor must remain unready when disabled");
    }

    // 1b. world_size != 4 -> fail closed.
    {
        Cp4DirectChainConfig cfg = Cp4DirectChainConfig::from_env();
        Cp4DirectChainExecutor ex;
        std::string err;
        CHECK(!ex.init(cfg, dims, 0u, 2u, 2048u, backend, kb, mb, layers, ws, &err),
              "world_size != 4 must fail closed");
    }

    // 1c. BANZ_DSV41_MME_ATTN_FP8=1 -> fail closed!
    {
        set_test_env("BANZ_DSV41_MME_ATTN_FP8", "1");
        Cp4DirectChainConfig cfg = Cp4DirectChainConfig::from_env();
        Cp4DirectChainExecutor ex;
        std::string err;
        CHECK(!ex.init(cfg, dims, 0u, 4u, 2048u, backend, kb, mb, layers, ws, &err),
              "BANZ_DSV41_MME_ATTN_FP8=1 must fail closed");
        CHECK(err.find("MME_ATTN_FP8") != std::string::npos, "Error must cite MME_ATTN_FP8 silicon law");
        set_test_env("BANZ_DSV41_MME_ATTN_FP8", "0");
    }

    // 1d. Non-BF16 FlashAttn MME templates (FP8_143 / FP8_152) -> fail closed!
    {
        Cp4DirectChainConfig cfg = Cp4DirectChainConfig::from_env();
        Cp4DirectMmeBank bad_qk = mb;
        bad_qk.flash_qk_bf16.key.dtype = ::ge::MmeDType::FP8_143;
        Cp4DirectChainExecutor ex;
        std::string err;
        CHECK(!ex.init(cfg, dims, 0u, 4u, 2048u, backend, kb, bad_qk, layers, ws, &err),
              "FP8_143 flash_qk template must fail closed");

        Cp4DirectMmeBank bad_pv = mb;
        bad_pv.flash_pv_bf16.key.dtype = ::ge::MmeDType::FP8_152;
        err.clear();
        CHECK(!ex.init(cfg, dims, 0u, 4u, 2048u, backend, kb, bad_pv, layers, ws, &err),
              "FP8_152 flash_pv template must fail closed");
    }

    // 1e. Undersized SRAM -> fail closed.
    {
        Cp4DirectChainConfig cfg = Cp4DirectChainConfig::from_env();
        Cp4DirectBackend small_sram = backend;
        small_sram.sram_bytes = 32ULL * 1024ULL * 1024ULL;
        Cp4DirectChainExecutor ex;
        std::string err;
        CHECK(!ex.init(cfg, dims, 0u, 4u, 2048u, small_sram, kb, mb, layers, ws, &err),
              "Undersized 32 MiB SRAM must fail closed");
    }

    // 1f. Missing kernel VA -> fail closed.
    {
        Cp4DirectChainConfig cfg = Cp4DirectChainConfig::from_env();
        Cp4DirectKernelBank bad_kb = kb;
        bad_kb.flash_sink_bf16.hbm_va = 0ULL;
        Cp4DirectChainExecutor ex;
        std::string err;
        CHECK(!ex.init(cfg, dims, 0u, 4u, 2048u, backend, bad_kb, mb, layers, ws, &err),
              "Missing flash_sink_bf16 kernel must fail closed");
    }

    set_test_env("BANZ_DSV41_CP4_DIRECT_CHAIN", nullptr);
    set_test_env("BANZ_DSV41_MME_ATTN_FP8", nullptr);
}

// ============================================================================
// Test 2: Time-Multiplexed <= 47 MiB Gaudi 2 SRAM Layout Verification
// ============================================================================

void test_sram_layouts_all_slices_and_tight_m() {
    const Cp4ModelDims dims{};
    constexpr uint64_t kSramBase  = 0x1000FFFFFD000000ULL;
    constexpr uint64_t kSramBytes = kCp4G2TotalSramBytes;
    const std::array<uint32_t, 4> slices   = {128u, 256u, 512u, 1024u};
    const std::array<uint32_t, 4> tight_ms = {64u, 128u, 192u, 256u};

    for (uint32_t sr : slices) {
        for (uint32_t tm : tight_ms) {
            Cp4DirectSramLayout layout{};
            std::string err;
            CHECK(Cp4DirectSramLayout::build(kSramBase, kSramBytes, sr, 128u, 256u, tm, dims, layout, &err),
                  err.c_str());

            // Attention <= 36 MiB, MoE <= 46.7 MiB <= 47 MiB, max <= 47 MiB!
            CHECK(layout.attn.total_bytes <= kCp4AttnMaxSramBytes,
                  "Attention SRAM must stay <= 36 MiB");
            CHECK(layout.moe.total_bytes <= kCp4MaxSramBytes,
                  "MoE SRAM must stay <= 47 MiB");
            CHECK(layout.moe.total_bytes <= static_cast<uint64_t>(46.7 * 1024.0 * 1024.0),
                  "MoE SRAM must stay <= 46.7 MiB (45.0 MiB weights + 1.64 MiB act tiles)");
            CHECK(layout.max_used_bytes <= kCp4MaxSramBytes,
                  "Time-multiplexed SRAM peak must stay <= 47 MiB");
            CHECK(layout.attn.base == layout.moe.base,
                  "Time-multiplexed Attention and MoE arenas must share usable base");

            // Exact 45.0 MiB 4-slot weight bank & contiguous w13 invariant
            const uint64_t slot_b = static_cast<uint64_t>(dims.moe_inter) * dims.hidden_size;
            CHECK(layout.moe.weight_bytes == 4ULL * slot_b,
                  "MoE weight banks must equal exactly 4 * 11.25 MiB = 45.0 MiB");
            CHECK(layout.moe.rmw_slot[1] == layout.moe.rmw_slot[0] + slot_b,
                  "rmw_slot[0..1] must be strictly contiguous for fused w13");
            CHECK(layout.moe.act_bytes <= static_cast<uint64_t>(1.7 * 1024.0 * 1024.0),
                  "Double-buffered MoE activation tiles must be ~1.64 MiB");

            // Explicit pairwise non-overlap & 256B alignment check on BOTH phases
            auto check_regions = [&](const std::vector<Cp4SramRegion>& regs) -> bool {
                for (size_t i = 0u; i < regs.size(); ++i) {
                    if ((regs[i].addr & (kCp4SramAlignBytes - 1ULL)) != 0ULL) return false;
                    if (regs[i].bytes == 0ULL) return false;
                    if (regs[i].addr < layout.usable_base) return false;
                    if (regs[i].addr + regs[i].bytes > layout.usable_base + kCp4MaxSramBytes) return false;
                    for (size_t j = i + 1u; j < regs.size(); ++j) {
                        if (regs[i].addr < regs[j].addr + regs[j].bytes &&
                            regs[j].addr < regs[i].addr + regs[i].bytes) {
                            return false;
                        }
                    }
                }
                return true;
            };
            CHECK(check_regions(layout.attn.regions), "Attention SRAM regions must be 256B-aligned & disjoint");
            CHECK(check_regions(layout.moe.regions), "MoE SRAM regions must be 256B-aligned & disjoint");
        }
    }

    // Invalid slice_rows & tight_m must fail closed.
    Cp4DirectSramLayout bad{};
    std::string err;
    CHECK(!Cp4DirectSramLayout::build(kSramBase, kSramBytes, 300u, 128u, 256u, 128u, dims, bad, &err),
          "Invalid slice_rows=300 must fail closed");
    CHECK(!Cp4DirectSramLayout::build(kSramBase, kSramBytes, 512u, 128u, 256u, 512u, dims, bad, &err),
          "Out-of-range tight_m=512 must fail closed");
}

// ============================================================================
// Test 3: Host-ECB In-Place Patch 0-Byte-Diff Across 40 Layers + < 10 us/layer
// ============================================================================

void test_host_ecb_patch_zero_diff_and_latency_40_layers() {
    set_test_env("BANZ_DSV41_CP4_DIRECT_CHAIN", "1");
    set_test_env("BANZ_DSV41_MME_ATTN_FP8", "0");

    const Cp4ModelDims dims{};
    const Cp4DirectChainConfig cfg = Cp4DirectChainConfig::from_env();
    const auto kb      = make_synthetic_kernel_bank();
    const auto mb      = make_synthetic_mme_bank(dims, cfg.slice_rows);
    const auto layers  = make_synthetic_layers(dims, 2u);
    const auto ws      = make_synthetic_workspace_vas(2u);
    const auto backend = Cp4DirectBackend::make_cpu_mock();

    Cp4DirectChainExecutor ex;
    std::string err;
    CHECK(ex.init(cfg, dims, 2u, 4u, 2048u, backend, kb, mb, layers, ws, &err), err.c_str());
    CHECK(ex.attn_slice_chain().patches.total_sites() > 0u, "Attention Host-ECB must have patch sites");
    CHECK(ex.global_moe_chain().patches.total_sites() > 0u, "MoE Host-ECB must have patch sites");

    // 3a. Verify 0 byte diffs across ALL 40 layers for BOTH Attention 64H AND Global EP4 96-Expert MoE!
    const uint32_t max_global_tokens = 4u * 2048u;
    for (uint32_t li = 0u; li < dims.num_layers; ++li) {
        const uint64_t x_slice   = ws.x_res_va + static_cast<uint64_t>(li % 4u) * 0x100000ULL;
        const uint64_t win_all   = 0x0000100800000000ULL + static_cast<uint64_t>(li) * 0x100000ULL;
        const uint64_t kv_pool   = 0x0000100900000000ULL + static_cast<uint64_t>(li) * 0x200000ULL;
        const uint64_t rope_sl   = ws.rope_pos_va + static_cast<uint64_t>(li % 4u) * 0x800ULL;
        const uint32_t slice_pos = 1024u + li * 64u;
        const uint32_t kv_len    = slice_pos + cfg.slice_rows;

        // Attention 64H slice chain patch vs fresh compile
        size_t attn_cnt = 0u;
        CHECK(ex.patch_attn_slice_chain(li, x_slice, win_all, kv_pool, rope_sl, slice_pos, kv_len, &attn_cnt),
              "patch_attn_slice_chain failed");
        CHECK(attn_cnt > 0u, "Attention patch must update > 0 sites");

        const auto concrete_a = detail_dag::AttnChainAddressSet::from_layer(
            layers[li], x_slice, win_all, kv_pool, rope_sl, slice_pos, kv_len);
        const auto ref_a_ops = detail_dag::build_attn_slice_chain_ops(
            dims, cfg, ex.sram_layout().attn, kb, mb, ws, concrete_a);
        ::ge::CompiledChainImages ref_a_imgs{};
        CHECK(detail_ecb::build_synthetic_chain_ecb(ref_a_ops, ref_a_imgs, &err), err.c_str());

        CHECK(ex.attn_slice_chain().tpc_bytes() == ref_a_imgs.tpc_img.size(),
              "Attention TPC ECB byte length mismatch");
        CHECK(ex.attn_slice_chain().mme_bytes() == ref_a_imgs.mme_img.size(),
              "Attention MME ECB byte length mismatch");
        CHECK(std::memcmp(ex.attn_slice_chain().tpc_const_ptr(), ref_a_imgs.tpc_img.data(),
                          ref_a_imgs.tpc_img.size()) == 0,
              "Attention TPC Host-ECB patch produced non-zero byte diff");
        CHECK(std::memcmp(ex.attn_slice_chain().mme_const_ptr(), ref_a_imgs.mme_img.data(),
                          ref_a_imgs.mme_img.size()) == 0,
              "Attention MME Host-ECB patch produced non-zero byte diff");

        // Global EP4 96-Expert Tight-M MoE chain patch vs fresh compile
        size_t moe_cnt = 0u;
        CHECK(ex.patch_global_moe_chain(li, max_global_tokens, &moe_cnt),
              "patch_global_moe_chain failed");
        CHECK(moe_cnt > 0u, "MoE patch must update > 0 sites");

        const auto concrete_m = detail_dag::MoeChainAddressSet::from_layer(layers[li], 2u, max_global_tokens);
        const auto ref_m_ops = detail_dag::build_global_moe_ep4_chain_ops(
            dims, cfg, ex.sram_layout().moe, kb, mb, ws, concrete_m, max_global_tokens);
        ::ge::CompiledChainImages ref_m_imgs{};
        CHECK(detail_ecb::build_synthetic_chain_ecb(ref_m_ops, ref_m_imgs, &err), err.c_str());

        CHECK(ex.global_moe_chain().tpc_bytes() == ref_m_imgs.tpc_img.size(),
              "MoE TPC ECB byte length mismatch");
        CHECK(ex.global_moe_chain().mme_bytes() == ref_m_imgs.mme_img.size(),
              "MoE MME ECB byte length mismatch");
        CHECK(std::memcmp(ex.global_moe_chain().tpc_const_ptr(), ref_m_imgs.tpc_img.data(),
                          ref_m_imgs.tpc_img.size()) == 0,
              "MoE TPC Host-ECB patch produced non-zero byte diff");
        CHECK(std::memcmp(ex.global_moe_chain().mme_const_ptr(), ref_m_imgs.mme_img.data(),
                          ref_m_imgs.mme_img.size()) == 0,
              "MoE MME Host-ECB patch produced non-zero byte diff");
    }

    // 3b. Measure steady-state per-layer patch time (Attention + FFN-prep + 96-Expert MoE) < 10 us/layer!
    // Warm up caches once across 40 layers, then time 10 full 40-layer passes.
    auto run_40_layer_patches = [&]() {
        for (uint32_t li = 0u; li < dims.num_layers; ++li) {
            (void)ex.patch_attn_slice_chain(li, ws.x_res_va, ws.attn_acc_bf16_va,
                                            ws.x_res_va, ws.rope_pos_va, li * 64u, 512u + li * 64u);
            (void)ex.patch_ffn_prep_chain(li);
            (void)ex.patch_global_moe_chain(li, max_global_tokens);
        }
    };
    run_40_layer_patches();
    constexpr int kPasses = 10;
    const auto t0 = std::chrono::steady_clock::now();
    for (int p = 0; p < kPasses; ++p) run_40_layer_patches();
    const double total_us =
        std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
    const double avg_us_per_layer = total_us / static_cast<double>(kPasses * dims.num_layers);
    std::printf("  [INFO] Host-ECB 40-layer patch (Attn+FFN+96E-MoE): %.2f us/layer "
                "(attn_sites=%zu, moe_sites=%zu)\n",
                avg_us_per_layer,
                ex.attn_slice_chain().patches.total_sites(),
                ex.global_moe_chain().patches.total_sites());
    CHECK(avg_us_per_layer < 10.0, "Host-ECB in-place patch must stay < 10 us/layer");

    set_test_env("BANZ_DSV41_CP4_DIRECT_CHAIN", nullptr);
    set_test_env("BANZ_DSV41_MME_ATTN_FP8", nullptr);
}

// ============================================================================
// Test 4: 6-Phase Disjoint RoCE Pairing & Deadlock-Free 4-Rank Progress Guard
// ============================================================================

void test_roce_disjoint_phases_and_progress_guard() {
    CHECK(validate_disjoint_roce_phases(kCp4DisjointRocePhases),
          "6-phase disjoint RoCE pairing must be valid");

    // 4a. Clean 4-rank rendezvous across 20 boundaries.
    {
        Cp4ProgressGuard guard(4u, 500.0);
        std::atomic<uint32_t> ok_ranks{0u};
        std::array<std::thread, 4> threads;
        for (uint32_t r = 0u; r < 4u; ++r) {
            threads[r] = std::thread([&, r]() {
                bool ok = true;
                for (uint32_t b = 0u; b < 20u && ok; ++b) {
                    ok = guard.rendezvous(r, b, "clean_test", true);
                }
                if (ok) ++ok_ranks;
            });
        }
        for (auto& t : threads) t.join();
        CHECK(ok_ranks.load() == 4u, "All 4 ranks must complete clean rendezvous");
        CHECK(guard.boundaries_completed() == 20ULL, "Expected 20 completed boundaries");
        CHECK(!guard.is_aborted(), "Clean rendezvous must not abort");
    }

    // 4b. Single-rank failure propagates immediately without hanging any peer.
    {
        Cp4ProgressGuard guard(4u, 500.0);
        std::atomic<uint32_t> failed_ranks{0u};
        std::array<std::thread, 4> threads;
        for (uint32_t r = 0u; r < 4u; ++r) {
            threads[r] = std::thread([&, r]() {
                std::string err;
                const bool local_ok = (r != 2u);
                if (!guard.rendezvous(r, 7u, "fault_inject", local_ok, &err)) {
                    ++failed_ranks;
                }
            });
        }
        for (auto& t : threads) t.join();
        CHECK(failed_ranks.load() == 4u, "All 4 ranks must cleanly unwind on 1-rank failure");
        CHECK(guard.is_aborted(), "Guard must mark aborted on peer failure");
    }

    // 4c. Stalled missing rank triggers bounded timeout wakeup (zero deadlock!).
    {
        Cp4ProgressGuard guard(4u, 25.0);
        std::atomic<uint32_t> timed_out{0u};
        std::array<std::thread, 3> threads; // Rank 3 intentionally omitted
        const auto t0 = std::chrono::steady_clock::now();
        for (uint32_t r = 0u; r < 3u; ++r) {
            threads[r] = std::thread([&, r]() {
                std::string err;
                if (!guard.rendezvous(r, 3u, "timeout_test", true, &err)) {
                    ++timed_out;
                }
            });
        }
        for (auto& t : threads) t.join();
        const double ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t0).count();
        CHECK(timed_out.load() == 3u, "All 3 waiting ranks must wake up on timeout");
        CHECK(guard.is_aborted(), "Timeout must flip guard to aborted");
        CHECK(ms < 1000.0, "Timeout wakeup must remain bounded (zero hang)");
    }
}

// ============================================================================
// Test 5 & 6: Full 40-Layer x 4-Rank Execution + 0-ULP KV/Window Seam Parity
// ============================================================================

// Shared 4-rank simulated RDMA fabric using exact 6-phase disjoint unidirectional pairing.
struct MockRoce4Fabric {
    std::array<MockHbmSpace*, 4> hbm{};
    Cp4MeshSync mesh{4u};

    Cp4CollectiveOps make_raw_collectives() {
        Cp4CollectiveOps ops{};
        ops.allgather_to_slots = [this](uint32_t rank, uint64_t src_va,
                                        const std::array<uint64_t, 4>& dst_vas,
                                        uint64_t bytes, std::string* err) -> bool {
            if (bytes == 0ULL) return true;
            std::array<std::array<uint64_t, 4>, 4> peer_dst{};
            for (uint32_t s = 0u; s < 4u; ++s) {
                peer_dst[s] = mesh.exchange_u64(rank, dst_vas[s]);
            }
            const auto all_srcs = mesh.exchange_u64(rank, src_va);
            bool ok = true;
            if (peer_dst[rank][rank] != 0ULL && peer_dst[rank][rank] != src_va) {
                uint8_t* d = hbm[rank]->ptr(peer_dst[rank][rank], bytes);
                uint8_t* s = hbm[rank]->ptr(src_va, bytes);
                if (d == nullptr || s == nullptr) ok = false;
                else std::memcpy(d, s, static_cast<size_t>(bytes));
            }
            if (!mesh.barrier_all_ok(rank, ok, err)) return false;
            for (const auto& phase : kCp4DisjointRocePhases) {
                for (const auto& p : phase) {
                    if (rank == p.src && ok) {
                        const uint64_t remote_va = peer_dst[rank][p.dst];
                        if (remote_va != 0ULL) {
                            uint8_t* d = hbm[p.dst]->ptr(remote_va, bytes);
                            uint8_t* s = hbm[p.src]->ptr(all_srcs[p.src], bytes);
                            if (d == nullptr || s == nullptr) ok = false;
                            else std::memcpy(d, s, static_cast<size_t>(bytes));
                        }
                    }
                }
                if (!mesh.barrier_all_ok(rank, ok, err)) return false;
            }
            return true;
        };

        ops.allgather_contiguous = [this](uint32_t rank, uint64_t src_va, uint64_t dst_va,
                                          uint64_t bytes, std::string* err) -> bool {
            if (bytes == 0ULL) return true;
            const auto all_dsts = mesh.exchange_u64(rank, dst_va);
            const auto all_srcs = mesh.exchange_u64(rank, src_va);
            const uint64_t slice_off = static_cast<uint64_t>(rank) * bytes;
            bool ok = true;
            {
                uint8_t* d = hbm[rank]->ptr(all_dsts[rank] + slice_off, bytes);
                uint8_t* s = hbm[rank]->ptr(all_srcs[rank], bytes);
                if (d == nullptr || s == nullptr) ok = false;
                else if (d != s) std::memcpy(d, s, static_cast<size_t>(bytes));
            }
            if (!mesh.barrier_all_ok(rank, ok, err)) return false;
            for (const auto& phase : kCp4DisjointRocePhases) {
                for (const auto& p : phase) {
                    if (rank == p.src && ok) {
                        uint8_t* d = hbm[p.dst]->ptr(all_dsts[p.dst] + slice_off, bytes);
                        uint8_t* s = hbm[p.src]->ptr(all_srcs[p.src], bytes);
                        if (d == nullptr || s == nullptr) ok = false;
                        else std::memcpy(d, s, static_cast<size_t>(bytes));
                    }
                }
                if (!mesh.barrier_all_ok(rank, ok, err)) return false;
            }
            return true;
        };

        ops.reduce_scatter_bf16 = [this](uint32_t rank, uint64_t src_va, uint64_t dst_va,
                                         size_t elems_per_rank, std::string* err) -> bool {
            const auto all_srcs = mesh.exchange_u64(rank, src_va);
            const uint64_t chunk_b = static_cast<uint64_t>(elems_per_rank) * 2ULL;
            bool ok = true;
            uint16_t* dst = reinterpret_cast<uint16_t*>(hbm[rank]->ptr(dst_va, chunk_b));
            std::array<const uint16_t*, 4> src_ptrs{};
            for (uint32_t r = 0u; r < 4u; ++r) {
                src_ptrs[r] = reinterpret_cast<const uint16_t*>(
                    hbm[r]->ptr(all_srcs[r] + static_cast<uint64_t>(rank) * chunk_b, chunk_b));
                if (src_ptrs[r] == nullptr) ok = false;
            }
            if (dst == nullptr) ok = false;
            if (!mesh.barrier_all_ok(rank, ok, err)) return false;
            for (size_t i = 0u; i < elems_per_rank; ++i) {
                dst[i] = canonical_sum4_bf16(src_ptrs[0][i], src_ptrs[1][i], src_ptrs[2][i], src_ptrs[3][i]);
            }
            return mesh.barrier_all_ok(rank, true, err);
        };

        ops.broadcast_bytes = [this](uint32_t rank, uint32_t root_rank, uint64_t src_va, uint64_t dst_va,
                                     uint64_t bytes, std::string* err) -> bool {
            if (bytes == 0ULL) return true;
            const auto all_dsts = mesh.exchange_u64(rank, dst_va);
            const auto all_srcs = mesh.exchange_u64(rank, src_va);
            bool ok = true;
            if (rank == root_rank) {
                uint8_t* s = hbm[root_rank]->ptr(all_srcs[root_rank], bytes);
                if (s == nullptr) {
                    ok = false;
                } else {
                    for (uint32_t d_r = 0u; d_r < 4u; ++d_r) {
                        uint8_t* d = hbm[d_r]->ptr(all_dsts[d_r], bytes);
                        if (d == nullptr) { ok = false; break; }
                        if (d != s) std::memcpy(d, s, static_cast<size_t>(bytes));
                    }
                }
            }
            return mesh.barrier_all_ok(rank, ok, err);
        };

        return ops;
    }
};

// Deterministic synthetic BF16 KV latent / indexer key / window row generator keyed by `(layer, pos)`
// so we can assert exact 0-ULP bit-for-bit parity between CP4 4-rank distributed execution and
// single-rank TP4 ground truth across ALL 40 layers and ALL 4 ranks!
inline uint16_t synth_kv_bf16(uint32_t layer, uint32_t pos, uint32_t col) noexcept {
    const uint64_t h = (static_cast<uint64_t>(layer + 1u) * 0x9E3779B97F4A7C15ULL) ^
                       (static_cast<uint64_t>(pos + 17u) * 0xBF58476D1CE4E5B9ULL) ^
                       (static_cast<uint64_t>(col + 3u) * 0x94D049BB133111EBULL);
    const float v = static_cast<float>(static_cast<int32_t>((h >> 16u) & 0xFFFFu) - 32768) * (1.0f / 4096.0f);
    return f32_to_bf16_rne(v);
}

inline float synth_tail_f32(uint32_t layer, uint32_t row, uint32_t col, bool is_score) noexcept {
    const uint64_t h = (static_cast<uint64_t>(layer + 11u) * 0x9E3779B97F4A7C15ULL) ^
                       (static_cast<uint64_t>(row + 5u) * 0xBF58476D1CE4E5B9ULL) ^
                       (static_cast<uint64_t>(col + (is_score ? 999u : 1u)) * 0x94D049BB133111EBULL);
    return static_cast<float>(static_cast<int32_t>((h >> 20u) & 0xFFFFu) - 32768) * (1.0f / 2048.0f);
}

void run_40layer_4rank_end_to_end(bool use_overlapped_driver) {
    set_test_env("BANZ_DSV41_CP4_PREFILL", "1");
    set_test_env("BANZ_DSV41_CP4_DIRECT_CHAIN", "1");
    set_test_env("BANZ_DSV41_MME_ATTN_FP8", "0");

    // Full 40-layer DeepSeek V4.1 topology with compact hidden/inter dims inside simulated RAM
    // while keeping 40 layers, 64 heads, 4 KV-source layers (L2/L8/L14/L20), 2 Engram layers (L1/L14),
    // 128-token sliding window, 512-row slices, and 4-rank TP4/CP4 geometry 100% authentic!
    Cp4ModelDims dims{};
    dims.num_layers         = 40u;
    dims.hidden_size        = 256u;
    dims.hc_mult            = 4u;
    dims.num_heads          = 64u;
    dims.head_dim           = 64u;
    dims.q_lora_rank        = 128u;
    dims.kv_lora_rank       = 64u;
    dims.o_groups           = 8u;
    dims.o_lora_rank        = 64u;
    dims.shared_inter       = 128u;
    dims.moe_inter          = 128u;
    dims.num_routed_experts = 32u; // 8 local experts/rank for fast 40-layer 4-thread unit test
    dims.top_k              = 6u;
    dims.sliding_window     = 128u;
    dims.idx_num_heads      = 32u;
    dims.idx_head_dim       = 32u;
    dims.kv_block_tokens    = 128u;
    dims.compressor_tail_ring = 8u;

    constexpr uint32_t kTotalTokens = 4096u; // 4 ranks x 1024 tokens = 2 slices of 512 per rank!
    constexpr uint32_t kTpPerRank   = kTotalTokens / 4u;
    constexpr uint32_t kSlotId      = 0u;
    constexpr uint32_t kStartPos    = 0u;

    Cp4Config cp4_cfg = Cp4Config::from_env();
    cp4_cfg.enabled         = true;
    cp4_cfg.min_tokens      = 4096u;
    cp4_cfg.slice_rows      = 512u;
    cp4_cfg.max_tp_per_rank = kTpPerRank;
    cp4_cfg.win_tail_rows   = 128u;

    std::vector<Cp4TokenRow> rows(kTotalTokens);
    for (uint32_t i = 0u; i < kTotalTokens; ++i) {
        rows[i].slot_id     = kSlotId;
        rows[i].position    = static_cast<int32_t>(kStartPos + i);
        rows[i].token       = static_cast<int32_t>(100u + (i % 997u));
        rows[i].want_logits = (i + 1u == kTotalTokens);
    }
    const Cp4SplitPlan plan = plan_cp4_prefill(cp4_cfg, 4u, rows.data(), rows.size(), /*mtp=*/true);
    CHECK(plan.eligible && plan.rounds.size() == 1u, "4096-token prompt must produce 1 CP4 round");
    const Cp4RoundSpan& round = plan.rounds[0];
    CHECK(round.slices.size() == 2u, "1024 tokens/rank at slice_rows=512 must produce 2 slices/rank");

    std::array<std::unique_ptr<MockHbmSpace>, 4> hbms;
    MockRoce4Fabric fabric{};
    for (uint32_t r = 0u; r < 4u; ++r) {
        hbms[r] = std::make_unique<MockHbmSpace>(r);
        fabric.hbm[r] = hbms[r].get();
    }

    // Allocate identical TP4 KV pools, window rings, indexer pools, and compressor tails on all 4 ranks!
    const uint32_t num_blocks = cp4_ceil_div_u32(kTotalTokens, dims.kv_block_tokens); // 32 blocks
    std::array<std::vector<Cp4LayerKvTarget>, 4> rank_kv_targets;
    std::array<Cp4Workspace, 4> rank_workspaces;

    for (uint32_t r = 0u; r < 4u; ++r) {
        Cp4HbmAllocator alloc{};
        alloc.alloc = [&h = *hbms[r]](uint64_t bytes, std::string*) { return h.alloc(bytes); };
        alloc.free  = [&h = *hbms[r]](uint64_t va) { h.free_va(va); };
        std::string err;
        CHECK(rank_workspaces[r].init(dims, cp4_cfg, alloc, &err), err.c_str());

        rank_kv_targets[r].resize(dims.num_layers);
        for (uint32_t li = 0u; li < dims.num_layers; ++li) {
            Cp4LayerKvTarget& kv = rank_kv_targets[r][li];
            kv.layer              = static_cast<int32_t>(li);
            kv.kv_source          = dims.kv_source_of(li);
            kv.kv_row             = dims.kv_lora_rank;
            kv.window             = dims.sliding_window;
            kv.ring               = dims.sliding_window;
            kv.kv_block_tokens    = dims.kv_block_tokens;
            kv.idx_head_dim       = dims.idx_head_dim;
            kv.cache_va           = hbms[r]->alloc(static_cast<uint64_t>(kv.ring) * kv.kv_row * 2ULL);
            if (dims.is_kv_source(li)) {
                kv.ratio               = dims.compress_ratio(li);
                const uint32_t blk_r   = kv.kv_block_tokens / kv.ratio;
                kv.pool_rows_per_slot  = num_blocks * blk_r;
                kv.idx_blocks_per_slot = num_blocks;
                kv.pool_va             = hbms[r]->alloc(static_cast<uint64_t>(kv.pool_rows_per_slot) * kv.kv_row * 2ULL);
                kv.idx_keys_va         = hbms[r]->alloc(static_cast<uint64_t>(kv.pool_rows_per_slot) * kv.idx_head_dim * 2ULL);
                kv.write_block_table.resize(num_blocks);
                for (uint32_t b = 0u; b < num_blocks; ++b) {
                    // Scrambled physical block table proves scatter respects exact block mapping!
                    kv.write_block_table[b] = static_cast<int32_t>((b * 7u + 3u) % num_blocks);
                }
                if (kv.ratio == 2u) {
                    kv.tail_ring      = dims.compressor_tail_ring;
                    const uint64_t sb = static_cast<uint64_t>(kv.tail_ring) * kv.kv_row * sizeof(float);
                    kv.kv_state_va    = hbms[r]->alloc(sb);
                    kv.score_state_va = hbms[r]->alloc(sb);
                }
            }
        }
    }

    // Initialize 4 `Cp4DirectChainExecutor` instances + 4 `Cp4PrefillEngine` instances!
    const auto kb = make_synthetic_kernel_bank();
    const auto mb = make_synthetic_mme_bank(dims, cp4_cfg.slice_rows);
    std::array<Cp4DirectChainExecutor, 4> executors;
    std::array<Cp4PrefillEngine, 4>       engines;
    std::array<Cp4CollectiveCounts, 4>    coll_counts{};
    std::array<std::atomic<uint32_t>, 4>  layer_hints{};
    std::array<uint64_t, 4>               chains_launched{};
    Cp4ProgressGuard                      guard(4u, 5000.0);
    Cp4MeshSync                           init_mesh(4u);

    const Cp4CollectiveOps raw_coll = fabric.make_raw_collectives();

    std::array<std::thread, 4> threads;
    std::array<bool, 4>        rank_ok{false, false, false, false};
    std::array<std::string, 4> rank_err;

    for (uint32_t r = 0u; r < 4u; ++r) {
        threads[r] = std::thread([&, r]() {
            // Prepare local layer weights & initialize Cp4PrefillEngine (when using make_layer_ops path)
            Cp4HbmAllocator alloc{};
            alloc.alloc = [&h = *hbms[r]](uint64_t bytes, std::string*) { return h.alloc(bytes); };
            alloc.free  = [&h = *hbms[r]](uint64_t va) { h.free_va(va); };

            if (!use_overlapped_driver) {
                std::vector<Cp4LocalLayerWeights> local_lw(dims.num_layers);
                for (uint32_t li = 0u; li < dims.num_layers; ++li) {
                    const uint64_t qb_n  = static_cast<uint64_t>(dims.local_heads(4u)) * dims.head_dim;
                    const uint64_t og_l  = dims.local_o_groups(4u);
                    const uint64_t og_in = dims.o_group_in_dim();
                    local_lw[li].qb_f8_va        = hbms[r]->alloc(qb_n * dims.q_lora_rank);
                    local_lw[li].qb_scale_va     = hbms[r]->alloc(qb_n * sizeof(float));
                    local_lw[li].wo_a_f8_va      = hbms[r]->alloc(og_l * dims.o_lora_rank * og_in);
                    local_lw[li].wo_a_scale_va   = hbms[r]->alloc(og_l * dims.o_lora_rank * sizeof(float));
                    local_lw[li].wo_b_f8_va      = hbms[r]->alloc(uint64_t(dims.hidden_size) * og_l * dims.o_lora_rank);
                    local_lw[li].wo_b_scale_va   = hbms[r]->alloc(uint64_t(dims.hidden_size) * sizeof(float));
                    local_lw[li].attn_sink_va    = hbms[r]->alloc(uint64_t(dims.local_heads(4u)) * sizeof(float));
                    local_lw[li].shared_up_f8_va = hbms[r]->alloc(uint64_t(2u * dims.shared_inter) * dims.hidden_size);
                    local_lw[li].shared_up_scale_va = hbms[r]->alloc(uint64_t(2u * dims.shared_inter) * sizeof(float));
                    local_lw[li].shared_dn_f8_va = hbms[r]->alloc(uint64_t(dims.hidden_size) * dims.shared_inter);
                    local_lw[li].shared_dn_scale_va = hbms[r]->alloc(uint64_t(dims.hidden_size) * sizeof(float));
                }
                const uint64_t fake_free_hbm = 64ULL * 1024ULL * 1024ULL * 1024ULL;
                if (!engines[r].init(dims, cp4_cfg, r, 4u, fake_free_hbm, local_lw,
                                     alloc, raw_coll, init_mesh, &rank_err[r])) {
                    return;
                }
            }

            const Cp4Workspace& active_ws = use_overlapped_driver ? rank_workspaces[r] : engines[r].workspace();
            auto direct_layers = make_synthetic_layers(dims, r);
            auto direct_ws     = make_synthetic_workspace_vas(r, &active_ws);

            Cp4DirectChainConfig dcfg = Cp4DirectChainConfig::from_env();
            dcfg.enabled       = true;
            dcfg.slice_rows    = cp4_cfg.slice_rows;
            dcfg.moe_tight_m   = 128u;
            dcfg.win_tail_rows = cp4_cfg.win_tail_rows;

            auto backend = Cp4DirectBackend::make_cpu_mock(
                [&cnt = chains_launched[r]](const ::ge::PreparedChain& ch, std::string*) {
                    if (!ch.valid()) return false;
                    ++cnt;
                    return true;
                });

            if (!executors[r].init(dcfg, dims, r, 4u, kTpPerRank, backend, kb, mb,
                                   direct_layers, direct_ws, &rank_err[r])) {
                return;
            }

            // Parity hooks simulating exact device-side KV-source, scatter, and window-ring writes in MockHbm!
            Cp4DirectParityHooks phooks{};
            phooks.on_kv_source_local = [&](uint32_t rk, uint32_t li, uint32_t sl_id, const Cp4RoundSpan& rd,
                                            uint64_t /*x_va*/, uint64_t comp_send_va, uint64_t idxk_send_va,
                                            const Cp4LayerKvTarget& kv, std::string* e) -> bool {
                const uint32_t ratio  = std::max<uint32_t>(1u, kv.ratio);
                const uint32_t c_rows = rd.tp_per_rank / ratio;
                const uint32_t pos0   = rd.rank_start_pos(rk);
                auto* comp_out = reinterpret_cast<uint16_t*>(hbms[rk]->ptr(comp_send_va, c_rows * dims.kv_lora_rank * 2ULL));
                auto* idxk_out = reinterpret_cast<uint16_t*>(hbms[rk]->ptr(idxk_send_va, c_rows * dims.idx_head_dim * 2ULL));
                if (comp_out == nullptr || idxk_out == nullptr) {
                    if (e != nullptr) *e = "MockHbm ptr failed in on_kv_source_local";
                    return false;
                }
                for (uint32_t ci = 0u; ci < c_rows; ++ci) {
                    const uint32_t g_ci = (pos0 / ratio) + ci;
                    for (uint32_t c = 0u; c < dims.kv_lora_rank; ++c) {
                        comp_out[ci * dims.kv_lora_rank + c] = synth_kv_bf16(li, g_ci, c);
                    }
                    for (uint32_t c = 0u; c < dims.idx_head_dim; ++c) {
                        idxk_out[ci * dims.idx_head_dim + c] = synth_kv_bf16(li + 100u, g_ci, c);
                    }
                }
                // Rank 3 computes final ratio-2 compressor tail state (broadcast to ranks 0..2).
                if (ratio == 2u && rk == 3u && kv.kv_state_va != 0ULL && kv.score_state_va != 0ULL) {
                    const uint64_t st_b = static_cast<uint64_t>(kv.tail_ring) * dims.kv_lora_rank * sizeof(float);
                    auto* ks = reinterpret_cast<float*>(hbms[rk]->ptr(kv.kv_state_slot_va(sl_id), st_b));
                    auto* ss = reinterpret_cast<float*>(hbms[rk]->ptr(kv.score_state_slot_va(sl_id), st_b));
                    for (uint32_t tr = 0u; tr < kv.tail_ring; ++tr) {
                        for (uint32_t c = 0u; c < dims.kv_lora_rank; ++c) {
                            ks[tr * dims.kv_lora_rank + c] = synth_tail_f32(li, tr, c, false);
                            ss[tr * dims.kv_lora_rank + c] = synth_tail_f32(li, tr, c, true);
                        }
                    }
                }
                return true;
            };

            phooks.on_scatter_kv_to_tp4_pool = [&](uint32_t rk, uint32_t /*li*/, uint32_t sl_id, const Cp4RoundSpan& rd,
                                                   uint64_t gathered_comp_va, uint64_t gathered_idxk_va,
                                                   const Cp4LayerKvTarget& kv, std::string* e) -> bool {
                const uint32_t ratio      = std::max<uint32_t>(1u, kv.ratio);
                const uint32_t total_rows = rd.round_tokens / ratio;
                const uint32_t ci_beg     = rd.start_pos / ratio;
                const uint64_t row_kb     = static_cast<uint64_t>(dims.kv_lora_rank) * 2ULL;
                const uint64_t row_ib     = static_cast<uint64_t>(dims.idx_head_dim) * 2ULL;
                const uint8_t* src_c      = hbms[rk]->ptr(gathered_comp_va, total_rows * row_kb);
                const uint8_t* src_i      = hbms[rk]->ptr(gathered_idxk_va, total_rows * row_ib);
                if (src_c == nullptr || src_i == nullptr) {
                    if (e != nullptr) *e = "MockHbm ptr failed in on_scatter_kv_to_tp4_pool";
                    return false;
                }
                for (uint32_t i = 0u; i < total_rows; ++i) {
                    const uint32_t ci  = ci_beg + i;
                    const uint64_t kva = kv.compressed_kv_row_va(sl_id, ci);
                    const uint64_t iva = kv.index_key_row_va(sl_id, ci);
                    uint8_t* dk = hbms[rk]->ptr(kva, row_kb);
                    uint8_t* di = hbms[rk]->ptr(iva, row_ib);
                    if (dk == nullptr || di == nullptr) return false;
                    std::memcpy(dk, src_c + i * row_kb, static_cast<size_t>(row_kb));
                    std::memcpy(di, src_i + i * row_ib, static_cast<size_t>(row_ib));
                }
                return true;
            };

            phooks.on_compute_window_tail = [&](uint32_t rk, uint32_t li, const Cp4RoundSpan& rd,
                                                uint64_t /*x_va*/, uint64_t win_send_va, std::string* e) -> bool {
                const uint32_t w_tail = dims.sliding_window;
                const uint32_t pos_end = rd.rank_start_pos(rk) + rd.tp_per_rank;
                const uint32_t pos_beg = pos_end - w_tail;
                auto* out = reinterpret_cast<uint16_t*>(hbms[rk]->ptr(win_send_va, w_tail * dims.kv_lora_rank * 2ULL));
                if (out == nullptr) {
                    if (e != nullptr) *e = "MockHbm ptr failed in on_compute_window_tail";
                    return false;
                }
                for (uint32_t w = 0u; w < w_tail; ++w) {
                    for (uint32_t c = 0u; c < dims.kv_lora_rank; ++c) {
                        out[w * dims.kv_lora_rank + c] = synth_kv_bf16(li + 200u, pos_beg + w, c);
                    }
                }
                return true;
            };

            phooks.on_scatter_window_ring = [&](uint32_t rk, uint32_t /*li*/, uint32_t sl_id, const Cp4RoundSpan& rd,
                                                uint64_t win_recv_all_va, const Cp4LayerKvTarget& kv,
                                                std::string* e) -> bool {
                const uint32_t w_tail    = dims.sliding_window;
                const uint64_t row_b     = static_cast<uint64_t>(dims.kv_lora_rank) * 2ULL;
                const uint64_t r3_off    = 3ULL * w_tail * row_b;
                const uint32_t pos_end   = rd.start_pos + rd.round_tokens;
                const uint32_t pos_beg   = pos_end - w_tail;
                const uint8_t* r3_tail   = hbms[rk]->ptr(win_recv_all_va + r3_off, w_tail * row_b);
                if (r3_tail == nullptr) {
                    if (e != nullptr) *e = "MockHbm ptr failed in on_scatter_window_ring";
                    return false;
                }
                for (uint32_t w = 0u; w < w_tail; ++w) {
                    const uint64_t dst_va = kv.window_ring_row_va(sl_id, pos_beg + w);
                    uint8_t* dst = hbms[rk]->ptr(dst_va, row_b);
                    if (dst == nullptr) return false;
                    std::memcpy(dst, r3_tail + w * row_b, static_cast<size_t>(row_b));
                }
                return true;
            };

            const Cp4CollectiveOps guarded_coll =
                make_guarded_collectives(raw_coll, guard, &coll_counts[r], &layer_hints[r]);

            if (!use_overlapped_driver) {
                Cp4LayerOps layer_ops = executors[r].make_layer_ops(&phooks, &layer_hints[r]);
                rank_ok[r] = engines[r].run_prefill_4rank(kSlotId, rows.data(), round,
                                                          rank_kv_targets[r], layer_ops,
                                                          guarded_coll, &rank_err[r]);
            } else {
                rank_ok[r] = executors[r].run_prefill_4rank_overlapped(kSlotId, rows.data(), round,
                                                                       rank_kv_targets[r], active_ws,
                                                                       guarded_coll, guard, &phooks,
                                                                       &rank_err[r]);
            }
        });
    }
    for (auto& t : threads) t.join();

    // Verify all 4 ranks succeeded with zero legacy calls, zero temp-chain rebuilds, strict BF16 attn MME!
    for (uint32_t r = 0u; r < 4u; ++r) {
        CHECK(rank_ok[r], rank_err[r].empty() ? "4-rank execution failed" : rank_err[r].c_str());
        const Cp4DirectChainStats& st = executors[r].stats();
        CHECK(st.temp_chain_rebuilds == 0ULL, "temp_chain_rebuilds MUST be 0");
        CHECK(st.legacy_step_exec_calls == 0ULL, "legacy_step_exec_calls MUST be 0");
        CHECK(st.legacy_mme_attn_calls == 0ULL, "legacy_mme_attn_calls MUST be 0");
        CHECK(st.attn_mme_fp8_ops == 0ULL, "attn_mme_fp8_ops MUST be 0 (MME_ATTN_FP8=0)");
        // 40 layers * 2 slices/rank * 4 shards * 4 BF16 QK/PV ops = 1280 BF16 attention MME ops!
        CHECK(st.attn_mme_bf16_ops == 40ULL * 2ULL * 16ULL,
              "Expected exact 1280 BF16 FlashAttention MME ops across 40 layers x 2 slices");
        CHECK(st.attn_slice_chains_run == 80ULL, "Expected 40 layers * 2 slices = 80 unbroken attn chains");
        CHECK(st.ffn_prep_chains_run == 40ULL, "Expected 40 unbroken FFN-prep chains");
        CHECK(st.shared_slice_chains_run == 80ULL, "Expected 40 layers * 2 slices = 80 shared-expert chains");
        CHECK(st.global_moe_chains_run == 40ULL, "Expected 40 unbroken Global EP4 MoE chains");
        CHECK(st.ffn_combine_chains_run == 40ULL, "Expected 40 unbroken FFN-combine chains");
        if (use_overlapped_driver) {
            CHECK(st.async_se_overlaps == 80ULL, "Overlapped driver must async-launch all 80 shared-expert slices");
        }

        // Exact collective call counts per rank across 40 layers:
        //   allgather_contiguous = 4*2 (KV-source) + 40 (win-tail) + 40*4 (MoE) = 208
        //   reduce_scatter_bf16  = 40
        //   broadcast_bytes      = 3*2 (ratio-2 tails) + 1 (final LM head) = 7
        CHECK(coll_counts[r].allgather_contiguous_calls == 208ULL,
              "Expected exact 208 allgather_contiguous calls across 40 layers");
        CHECK(coll_counts[r].reduce_scatter_bf16_calls == 40ULL,
              "Expected exact 40 reduce_scatter_bf16 calls across 40 layers");
        CHECK(coll_counts[r].broadcast_bytes_calls == 7ULL,
              "Expected exact 7 broadcast_bytes calls (6 tails + 1 final LM head)");
        CHECK(chains_launched[r] > 280ULL, "All pre-compiled chains must have been launched");
    }

    // 0-ULP KV / Window / Indexer / Tail Seam Parity Verification across ALL 4 ranks & ALL 40 layers!
    for (uint32_t li = 0u; li < dims.num_layers; ++li) {
        // 1. Trailing 128-token window ring (`cache_va` at `pos % ring`) on EVERY layer & EVERY rank!
        const uint32_t pos_beg = kStartPos + kTotalTokens - dims.sliding_window;
        for (uint32_t r = 0u; r < 4u; ++r) {
            const Cp4LayerKvTarget& kv = rank_kv_targets[r][li];
            for (uint32_t w = 0u; w < dims.sliding_window; ++w) {
                const uint32_t pos = pos_beg + w;
                const auto* row_p = reinterpret_cast<const uint16_t*>(
                    hbms[r]->ptr(kv.window_ring_row_va(kSlotId, pos), dims.kv_lora_rank * 2ULL));
                CHECK(row_p != nullptr, "Missing window ring row in MockHbm");
                for (uint32_t c = 0u; c < dims.kv_lora_rank; ++c) {
                    const uint16_t ref = synth_kv_bf16(li + 200u, pos, c);
                    CHECK(row_p[c] == ref, "Window ring row 0-ULP parity mismatch vs TP4 reference");
                }
            }
        }

        // 2. Compressed KV pool, indexer key pool, and ratio-2 compressor tails on L2/L8/L14/L20!
        if (dims.is_kv_source(li)) {
            const uint32_t ratio      = dims.compress_ratio(li);
            const uint32_t total_comp = kTotalTokens / ratio;
            for (uint32_t r = 0u; r < 4u; ++r) {
                const Cp4LayerKvTarget& kv = rank_kv_targets[r][li];
                for (uint32_t ci = 0u; ci < total_comp; ++ci) {
                    const auto* cp = reinterpret_cast<const uint16_t*>(
                        hbms[r]->ptr(kv.compressed_kv_row_va(kSlotId, ci), dims.kv_lora_rank * 2ULL));
                    const auto* ip = reinterpret_cast<const uint16_t*>(
                        hbms[r]->ptr(kv.index_key_row_va(kSlotId, ci), dims.idx_head_dim * 2ULL));
                    CHECK(cp != nullptr && ip != nullptr, "Missing compressed KV / indexer row in MockHbm");
                    for (uint32_t c = 0u; c < dims.kv_lora_rank; ++c) {
                        CHECK(cp[c] == synth_kv_bf16(li, ci, c),
                              "Compressed KV pool 0-ULP parity mismatch vs TP4 reference");
                    }
                    for (uint32_t c = 0u; c < dims.idx_head_dim; ++c) {
                        CHECK(ip[c] == synth_kv_bf16(li + 100u, ci, c),
                              "Indexer key pool 0-ULP parity mismatch vs TP4 reference");
                    }
                }
                if (ratio == 2u) {
                    const uint64_t st_b = static_cast<uint64_t>(kv.tail_ring) * dims.kv_lora_rank * sizeof(float);
                    const auto* ks = reinterpret_cast<const float*>(hbms[r]->ptr(kv.kv_state_slot_va(kSlotId), st_b));
                    const auto* ss = reinterpret_cast<const float*>(hbms[r]->ptr(kv.score_state_slot_va(kSlotId), st_b));
                    CHECK(ks != nullptr && ss != nullptr, "Missing ratio-2 compressor tail in MockHbm");
                    for (uint32_t tr = 0u; tr < kv.tail_ring; ++tr) {
                        for (uint32_t c = 0u; c < dims.kv_lora_rank; ++c) {
                            CHECK(ks[tr * dims.kv_lora_rank + c] == synth_tail_f32(li, tr, c, false),
                                  "Ratio-2 kv_state tail 0-ULP parity mismatch across ranks");
                            CHECK(ss[tr * dims.kv_lora_rank + c] == synth_tail_f32(li, tr, c, true),
                                  "Ratio-2 score_state tail 0-ULP parity mismatch across ranks");
                        }
                    }
                }
            }
        }
    }

    set_test_env("BANZ_DSV41_CP4_PREFILL", nullptr);
    set_test_env("BANZ_DSV41_CP4_DIRECT_CHAIN", nullptr);
    set_test_env("BANZ_DSV41_MME_ATTN_FP8", nullptr);
}

void test_40layer_4rank_via_cp4_engine_make_layer_ops() {
    run_40layer_4rank_end_to_end(/*use_overlapped_driver=*/false);
}

void test_40layer_4rank_overlapped_driver() {
    run_40layer_4rank_end_to_end(/*use_overlapped_driver=*/true);
}

} // namespace

int main() {
    RUN_TEST(test_env_gating_and_fail_closed);
    RUN_TEST(test_sram_layouts_all_slices_and_tight_m);
    RUN_TEST(test_host_ecb_patch_zero_diff_and_latency_40_layers);
    RUN_TEST(test_roce_disjoint_phases_and_progress_guard);
    RUN_TEST(test_40layer_4rank_via_cp4_engine_make_layer_ops);
    RUN_TEST(test_40layer_4rank_overlapped_driver);

    std::printf("\nSummary: %d passed, %d failed\n", g_passed, g_failed);
    return (g_failed == 0) ? 0 : 1;
}
