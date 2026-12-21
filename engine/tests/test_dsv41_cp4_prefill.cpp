// SPDX-License-Identifier: Apache-2.0
// Standalone CPU unit & 0-ULP numeric parity test suite for the DeepSeek V4.1
// 4-Way Context-Parallel (CP4) Prefill Engine (`tools/banz_dsv41_cp4_prefill.hpp`):
//   1. Environment controls & config validation (`BANZ_DSV41_CP4_*`).
//   2. Exact shard partitioning & < 256-token TP4 remainder handoff
//      (`8,103`, `8,236`, `4,096`, `16,384`, `20,000`, odd `start_pos`, plus all decline rules).
//   3. HBM footprint math (`Cp4WeightBank <= 3.5 GiB`, KV seam `< 40 MiB`) & fail-closed
//      fallback on `world != 4`, tight HBM, and asymmetric 1-rank allocation failure.
//   4. 4-thread distributed CP4 simulation (Startup FP8 3-peer Weight AllGather + local-shard
//      zero-copy alias, KV-source & window-tail AllGather -> TP4 KV/index pool scatter,
//      causal 64-head MLA attention with zero mixer AllReduce, 1x Global EP4 MoE + canonical
//      rank-order BF16 ReduceScatter, local unsharded Shared Expert, final-token LM head
//      broadcast, and trailing MTP hidden taps) vs single-rank reference -> 0-ULP BIT-EXACT!
//   5. Exact CP4 + TP4 remainder handoff (`N = 300 = 256 + 44` and odd `start_pos = 1` lead)
//      proving TP4 decode/tail resumes directly on CP4-written KV pools with 0-ULP parity!

#include "../../tools/banz_dsv41_cp4_prefill.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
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
using namespace banz::dsv41::cp4_detail;

// Deterministic fast PRNG for reproducible test weights & inputs.
struct SplitMix64 {
    uint64_t state;
    explicit SplitMix64(uint64_t seed) noexcept : state(seed) {}
    uint64_t next_u64() noexcept {
        uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30u)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27u)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31u);
    }
    float next_signed(float scale = 1.0f) noexcept {
        const double u = static_cast<double>(next_u64() >> 11u) * (1.0 / 9007199254740992.0);
        return static_cast<float>((u * 2.0 - 1.0) * static_cast<double>(scale));
    }
};

// ============================================================================
// Test 1: Env Defaults & Config Validation
// ============================================================================

void test_env_defaults_and_config() {
    const Cp4Config cfg = Cp4Config::from_env();
    // Unless caller explicitly exported BANZ_DSV41_CP4_PREFILL=1, default is OFF (fail-closed).
    const char* raw_on = std::getenv("BANZ_DSV41_CP4_PREFILL");
    if (raw_on == nullptr || std::strcmp(raw_on, "1") != 0) {
        CHECK(!cfg.enabled, "BANZ_DSV41_CP4_PREFILL defaults to 0 (off)");
    }
    if (std::getenv("BANZ_DSV41_CP4_MIN_TOKENS") == nullptr) {
        CHECK(cfg.min_tokens == 4096u, "BANZ_DSV41_CP4_MIN_TOKENS defaults to 4096");
    }
    if (std::getenv("BANZ_DSV41_CP4_SLICE_ROWS") == nullptr) {
        CHECK(cfg.slice_rows == 512u, "BANZ_DSV41_CP4_SLICE_ROWS defaults to 512");
    }
    CHECK(cfg.shared_weights_replicated, "banz-f1 TP4 packs replicate shared experts");
    CHECK(cfg.attn_oa_fp8, "attn_o_a_proj gathers in FP8_143 for <= 3.32 GiB bank");
}

// ============================================================================
// Test 2: Exact Shard Partitioning & Remainder Handoff
// ============================================================================

std::vector<Cp4TokenRow> make_prompt_rows(uint32_t slot_id, int32_t start_pos, size_t n_tokens,
                                          bool want_last_logits = true) {
    std::vector<Cp4TokenRow> rows(n_tokens);
    for (size_t i = 0u; i < n_tokens; ++i) {
        rows[i].slot_id     = slot_id;
        rows[i].position    = start_pos + static_cast<int32_t>(i);
        rows[i].token       = static_cast<int32_t>(100u + (i * 17u) % 997u);
        rows[i].want_logits = want_last_logits && (i + 1u == n_tokens);
    }
    return rows;
}

void test_shard_partitioning_exact_lengths() {
    Cp4Config cfg{};
    cfg.enabled         = true;
    cfg.min_tokens      = 4096u;
    cfg.slice_rows      = 512u;
    cfg.max_tp_per_rank = 4096u; // Support up to 16,384 tokens/round

    // 1. PF_8K exact length 8,103 -> 7,936 CP4 (4 x 1,984) + 167 TP4 tail (< 256).
    {
        auto rows = make_prompt_rows(0u, 0, 8103u);
        const Cp4SplitPlan p = plan_cp4_prefill(cfg, 4u, rows.data(), rows.size());
        CHECK(p.eligible, "8,103 tokens must be eligible for CP4");
        CHECK(p.leading_tp4_count == 0u, "even start_pos needs 0 lead tokens");
        CHECK(p.total_cp4_tokens == 7936u, "8,103 -> 7,936 CP4 tokens");
        CHECK(p.trailing_tp4_count == 167u, "8,103 -> 167 trailing TP4 tokens (< 256)");
        CHECK(p.trailing_tp4_count < 256u, "remainder strictly < 256");
        CHECK(p.trailing_tp4_start_idx == 7936u, "tail begins right after CP4 tokens");
        CHECK(p.rounds.size() == 1u, "1 CP4 round covers 7,936 tokens");
        CHECK(p.rounds[0].tp_per_rank == 1984u, "Tp = 7936 / 4 = 1984 (exact multiple of 64)");
        CHECK(p.rounds[0].tp_padded == 2048u, "Tp padded to multiple of 128 = 2048");
        CHECK(!p.rounds[0].compute_logits_on_last, "tail > 0 -> TP4 tail computes final logits");
        CHECK(p.rounds[0].slices.size() == 4u, "1984 -> 512 + 512 + 512 + 448");
        CHECK(p.rounds[0].slices[3].real_rows == 448u, "last slice real_rows = 448");
        CHECK(p.leading_tp4_count + p.total_cp4_tokens + p.trailing_tp4_count == 8103u, "exact coverage");
    }

    // 2. PF_8K exact length 8,236 -> 8,192 CP4 (4 x 2,048) + 44 TP4 tail (< 256).
    {
        auto rows = make_prompt_rows(2u, 0, 8236u);
        const Cp4SplitPlan p = plan_cp4_prefill(cfg, 4u, rows.data(), rows.size());
        CHECK(p.eligible, "8,236 tokens must be eligible for CP4");
        CHECK(p.slot_id == 2u, "preserves slot_id");
        CHECK(p.total_cp4_tokens == 8192u, "8,236 -> 8,192 CP4 tokens");
        CHECK(p.trailing_tp4_count == 44u, "8,236 -> 44 trailing TP4 tokens (< 256)");
        CHECK(p.rounds.size() == 1u, "1 CP4 round covers 8,192 tokens");
        CHECK(p.rounds[0].tp_per_rank == 2048u, "Tp = 2048");
        CHECK(p.rounds[0].tp_padded == 2048u, "Tp_padded = 2048");
        CHECK(p.rounds[0].slices.size() == 4u, "4 slices of 512");
        CHECK(!p.rounds[0].compute_logits_on_last, "TP4 tail computes final logits");
        CHECK(p.leading_tp4_count + p.total_cp4_tokens + p.trailing_tp4_count == 8236u, "exact coverage");
    }

    // 3. Exact 4,096 tokens -> 4,096 CP4 (4 x 1,024) + 0 tail, CP4 computes final logits!
    {
        auto rows = make_prompt_rows(0u, 0, 4096u, true);
        const Cp4SplitPlan p = plan_cp4_prefill(cfg, 4u, rows.data(), rows.size(), /*mtp=*/true);
        CHECK(p.eligible, "4,096 tokens must be eligible");
        CHECK(p.total_cp4_tokens == 4096u, "all 4,096 in CP4");
        CHECK(p.trailing_tp4_count == 0u, "0 remainder");
        CHECK(p.rounds.size() == 1u && p.rounds[0].tp_per_rank == 1024u, "Tp = 1024");
        CHECK(p.rounds[0].compute_logits_on_last, "exact 4K triggers CP4 final-token lm_head");
        CHECK(p.rounds[0].capture_mtp_taps, "exact 4K with MTP captures trailing taps");
    }

    // 4. Exact 16,384 tokens -> 16,384 CP4 (4 x 4,096) + 0 tail.
    {
        auto rows = make_prompt_rows(0u, 0, 16384u, true);
        const Cp4SplitPlan p = plan_cp4_prefill(cfg, 4u, rows.data(), rows.size());
        CHECK(p.eligible, "16,384 tokens must be eligible");
        CHECK(p.rounds.size() == 1u && p.rounds[0].tp_per_rank == 4096u, "1 round of 4 x 4096");
        CHECK(p.rounds[0].slices.size() == 8u, "8 slices of 512");
        CHECK(p.trailing_tp4_count == 0u && p.rounds[0].compute_logits_on_last, "exact 16K");
    }

    // 5. Multi-round 20,000 tokens -> 16,384 + 3,584 + 32 TP4 tail.
    {
        auto rows = make_prompt_rows(0u, 0, 20000u, true);
        const Cp4SplitPlan p = plan_cp4_prefill(cfg, 4u, rows.data(), rows.size());
        CHECK(p.eligible, "20,000 tokens must be eligible");
        CHECK(p.rounds.size() == 2u, "2 CP4 rounds");
        CHECK(p.rounds[0].round_tokens == 16384u && p.rounds[0].start_pos == 0u, "round 0 = 16,384");
        CHECK(p.rounds[1].round_tokens == 3584u && p.rounds[1].start_pos == 16384u, "round 1 = 3,584");
        CHECK(p.trailing_tp4_count == 32u && p.trailing_tp4_start_idx == 19968u, "32-tok tail");
        CHECK(!p.rounds[0].compute_logits_on_last && !p.rounds[1].compute_logits_on_last, "tail owns logits");
    }

    // 6. Odd start_pos = 1,025 (e.g. prefix cache hit of 1,025 tokens) -> 1 lead + 7,936 CP4 + 166 tail.
    {
        auto rows = make_prompt_rows(1u, 1025, 8103u, true);
        const Cp4SplitPlan p = plan_cp4_prefill(cfg, 4u, rows.data(), rows.size());
        CHECK(p.eligible, "odd start_pos peels 1 leading token and stays eligible");
        CHECK(p.leading_tp4_count == 1u && p.leading_tp4_start_idx == 0u, "1-tok odd lead");
        CHECK(p.rounds[0].start_pos == 1026u, "CP4 round begins on even ratio-2 boundary 1026");
        CHECK(p.total_cp4_tokens == 7936u && p.trailing_tp4_count == 166u, "exact coverage");
        CHECK(p.leading_tp4_count + p.total_cp4_tokens + p.trailing_tp4_count == 8103u, "sum matches");
    }

    // 7. Fail-closed decline rules.
    {
        auto rows = make_prompt_rows(0u, 0, 8192u);
        Cp4Config off_cfg = cfg;
        off_cfg.enabled = false;
        CHECK(!plan_cp4_prefill(off_cfg, 4u, rows.data(), rows.size()).eligible, "disabled declines");
        CHECK(!plan_cp4_prefill(cfg, 2u, rows.data(), rows.size()).eligible, "TP2 declines");
        CHECK(!plan_cp4_prefill(cfg, 8u, rows.data(), rows.size()).eligible, "TP8 declines");

        auto short_rows = make_prompt_rows(0u, 0, 2048u);
        CHECK(!plan_cp4_prefill(cfg, 4u, short_rows.data(), short_rows.size()).eligible, "< min_tokens declines");

        auto multi_slot = make_prompt_rows(0u, 0, 4096u);
        multi_slot[2048].slot_id = 1u;
        CHECK(!plan_cp4_prefill(cfg, 4u, multi_slot.data(), multi_slot.size()).eligible, "multi-slot declines");

        auto gap_pos = make_prompt_rows(0u, 0, 4096u);
        gap_pos[1000].position += 5;
        CHECK(!plan_cp4_prefill(cfg, 4u, gap_pos.data(), gap_pos.size()).eligible, "non-contiguous declines");

        auto mid_logits = make_prompt_rows(0u, 0, 4096u);
        mid_logits[500].want_logits = true;
        CHECK(!plan_cp4_prefill(cfg, 4u, mid_logits.data(), mid_logits.size()).eligible, "mid-prompt logits declines");

        auto tree_rows = make_prompt_rows(0u, 0, 4096u);
        tree_rows[10].tree_meta = 0x101u;
        CHECK(!plan_cp4_prefill(cfg, 4u, tree_rows.data(), tree_rows.size()).eligible, "tree_meta declines");
    }
}

// ============================================================================
// Test 3: Exact HBM Footprint Math & Fail-Closed Fallback
// ============================================================================

void test_hbm_budget_and_fail_closed() {
    const Cp4ModelDims dims{}; // Full 40-layer DeepSeek V4.1 1214
    Cp4Config cfg{};
    cfg.enabled                  = true;
    cfg.max_tp_per_rank          = 2048u; // 8K round (4 x 2048)
    cfg.win_tail_rows            = 176u;
    cfg.hbm_safety_margin_bytes  = 1536ULL * 1024ULL * 1024ULL; // 1.50 GiB margin
    cfg.shared_weights_replicated = true;
    cfg.attn_oa_fp8              = true;

    // 1. Typical 94 GiB card after 74.1 GiB packed weights + 5 GiB KV + 2.74 GiB DenseFp8 + 1.5 GiB HotFP8
    //    -> ~10.66 GiB free HBM!
    constexpr uint64_t kTypicalFreeHbm = 10660ULL * 1024ULL * 1024ULL;
    const Cp4HbmBudgetReport rep = Cp4WeightBank::estimate_hbm_footprint(dims, cfg, 4u, kTypicalFreeHbm);
    CHECK(rep.fits, "CP4 must fit comfortably in 10.66 GiB free HBM");
    CHECK(rep.total_weight_bank_bytes <= kCp4MaxWeightBankTarget,
          "Cp4WeightBank must be <= 3.50 GiB/rank (actual ~3.32 GiB)");
    CHECK(rep.shared_up_peer_bytes == 0ULL && rep.shared_down_peer_bytes == 0ULL,
          "replicated shared expert adds 0 B weight duplication");
    CHECK(rep.kv_seam_wire_bytes_per_rank < 40ULL * 1024ULL * 1024ULL,
          "total KV-source + window-tail seam wire traffic across 40 layers < 40 MiB/rank");

    std::printf("  [HBM] Cp4WeightBank=%.2f MiB (%.3f GiB) | Act+MoE(8K)=%.2f MiB | Total=%.3f GiB | KV-Seam=%.2f MiB\n",
                double(rep.total_weight_bank_bytes) / double(1ULL << 20u),
                double(rep.total_weight_bank_bytes) / double(1ULL << 30u),
                double(rep.total_activation_bytes) / double(1ULL << 20u),
                double(rep.total_cp4_hbm_bytes) / double(1ULL << 30u),
                double(rep.kv_seam_wire_bytes_per_rank) / double(1ULL << 20u));

    // 2. Tight HBM (< total + safety_margin) MUST fail closed!
    const Cp4HbmBudgetReport tight =
        Cp4WeightBank::estimate_hbm_footprint(dims, cfg, 4u, 4096ULL * 1024ULL * 1024ULL);
    CHECK(!tight.fits, "4.0 GiB free HBM with 1.5 GiB safety margin must fail closed");

    // 3. world != 4 MUST fail closed!
    CHECK(!Cp4WeightBank::estimate_hbm_footprint(dims, cfg, 1u, kTypicalFreeHbm).fits, "TP1 fails closed");
    CHECK(!Cp4WeightBank::estimate_hbm_footprint(dims, cfg, 2u, kTypicalFreeHbm).fits, "TP2 fails closed");
    CHECK(!Cp4WeightBank::estimate_hbm_footprint(dims, cfg, 8u, kTypicalFreeHbm).fits, "TP8 fails closed");

    // 4. Asymmetric 1-rank allocation failure in 4-thread init -> ALL 4 ranks fail closed cleanly, 0 leaked!
    Cp4ModelDims small_dims{};
    small_dims.num_layers          = 2u;
    small_dims.hidden_size         = 64u;
    small_dims.num_heads           = 16u;
    small_dims.head_dim            = 8u;
    small_dims.q_lora_rank         = 16u;
    small_dims.kv_lora_rank        = 8u;
    small_dims.o_groups            = 8u;
    small_dims.o_lora_rank         = 8u;
    small_dims.shared_inter        = 32u;
    small_dims.moe_inter           = 32u;
    small_dims.num_routed_experts  = 16u;
    small_dims.top_k               = 4u;
    small_dims.idx_num_heads       = 8u;
    small_dims.idx_head_dim        = 8u;
    small_dims.kv_source_layers    = {};
    small_dims.index_source_layers = {};

    Cp4Config small_cfg = cfg;
    small_cfg.max_tp_per_rank         = 64u;
    small_cfg.hbm_safety_margin_bytes = 0ULL;

    Cp4MeshSync mesh(4u);
    std::atomic<int> live_allocs{0};
    std::array<bool, 4> init_ok{};
    std::array<std::thread, 4> thrs;
    for (uint32_t r = 0u; r < 4u; ++r) {
        thrs[r] = std::thread([&, r]() {
            Cp4PrefillEngine eng;
            std::vector<Cp4LocalLayerWeights> lw(small_dims.num_layers);
            Cp4HbmAllocator alloc{};
            alloc.alloc = [&live_allocs, r](uint64_t bytes, std::string* err) -> uint64_t {
                if (r == 2u) {
                    if (err) *err = "simulated OOM on rank 2";
                    return 0ULL;
                }
                auto* mem = new uint8_t[bytes]();
                live_allocs.fetch_add(1);
                return reinterpret_cast<uint64_t>(mem);
            };
            alloc.free = [&live_allocs](uint64_t va) {
                if (va != 0ULL) {
                    delete[] reinterpret_cast<uint8_t*>(va);
                    live_allocs.fetch_sub(1);
                }
            };
            Cp4CollectiveOps dummy_coll{};
            dummy_coll.allgather_to_slots = [](uint32_t, uint64_t, const std::array<uint64_t, 4>&, uint64_t,
                                               std::string*) { return true; };
            dummy_coll.allgather_contiguous = [](uint32_t, uint64_t, uint64_t, uint64_t, std::string*) {
                return true;
            };
            std::string err;
            init_ok[r] = eng.init(small_dims, small_cfg, r, 4u, 1ULL << 30u, lw, alloc, dummy_coll, mesh, &err);
            // Uninitialized engine must return kFallbackTp4 with zero side effects.
            auto rows = make_prompt_rows(0u, 0, 256u);
            Cp4LayerOps empty_ops{};
            const Cp4RunStatus st = eng.try_run(rows.data(), rows.size(), false, 1024u, {}, empty_ops, dummy_coll,
                                                nullptr, &err);
            if (st != Cp4RunStatus::kFallbackTp4) init_ok[r] = true; // Trigger failure below
        });
    }
    for (auto& t : thrs) t.join();
    for (uint32_t r = 0u; r < 4u; ++r) {
        CHECK(!init_ok[r], "all 4 ranks must unanimously fail closed when rank 2 OOMs");
    }
    CHECK(live_allocs.load() == 0, "0 HBM slabs leaked after unanimous fail-closed abort");
}

// ============================================================================
// Simulated 4-Rank Distributed Hardware Environment + Single-Rank Reference
// ============================================================================

struct SimLayerModel {
    // Replicated weights (same on every rank)
    std::vector<uint8_t>  qkv_a_f8;    // [q_lora + kv_lora, H]
    std::vector<float>    qkv_a_s;     // [q_lora + kv_lora]
    std::vector<uint8_t>  comp_kv_f8;  // [kv_lora, H] (KV-source layers)
    std::vector<float>    comp_kv_s;   // [kv_lora]
    std::vector<uint8_t>  idx_wk_f8;   // [idx_hd, H] (KV-source layers)
    std::vector<float>    idx_wk_s;    // [idx_hd]
    std::vector<float>    router_w;    // [n_routed, H] FP32
    std::vector<uint8_t>  sh_up_f8;    // [2 * shared_inter, H] (replicated)
    std::vector<float>    sh_up_s;     // [2 * shared_inter]
    std::vector<uint8_t>  sh_dn_f8;    // [H, shared_inter] (replicated)
    std::vector<float>    sh_dn_s;     // [H]

    // TP-sharded attention weights (4 shards: rank r owns shard r at boot)
    std::array<std::vector<uint8_t>, 4> qb_f8;      // [local_h * hd, q_lora]
    std::array<std::vector<float>, 4>   qb_s;       // [local_h * hd]
    std::array<std::vector<uint8_t>, 4> wo_a_f8;    // [local_g * o_lora, o_group_in]
    std::array<std::vector<float>, 4>   wo_a_s;     // [local_g * o_lora]
    std::array<std::vector<uint8_t>, 4> wo_b_f8;    // [H, local_g * o_lora]
    std::array<std::vector<float>, 4>   wo_b_s;     // [H]
    std::array<std::vector<float>, 4>   attn_sink;  // [local_h]
    std::array<std::vector<uint8_t>, 4> idx_qb_f8;  // [local_idx_h * idx_hd, q_lora]
    std::array<std::vector<float>, 4>   idx_qb_s;   // [local_idx_h * idx_hd]
    std::array<std::vector<uint16_t>, 4> idx_wproj; // [local_idx_h, H]

    // EP4 routed expert weights (expert e lives on rank e % 4 as local expert e / 4)
    std::vector<std::vector<uint8_t>> exp_up_f8; // [n_routed][2 * moe_inter * H]
    std::vector<std::vector<float>>   exp_up_s;  // [n_routed][2 * moe_inter]
    std::vector<std::vector<uint8_t>> exp_dn_f8; // [n_routed][H * moe_inter]
    std::vector<std::vector<float>>   exp_dn_s;  // [n_routed][H]
};

struct SimModel {
    Cp4ModelDims               dims;
    std::vector<uint16_t>      embed_bf16;   // [vocab_size, H]
    std::vector<SimLayerModel> layers;
    std::array<std::vector<float>, 4> lm_head_w; // Vocab-sharded [vocab/4, H] FP32
};

void fill_fp8_matrix(SplitMix64& rng, uint32_t n_rows, uint32_t k_cols, float amp,
                     std::vector<uint8_t>& out_f8, std::vector<float>& out_s) {
    out_f8.resize(size_t(n_rows) * k_cols);
    out_s.resize(n_rows);
    for (uint32_t r = 0u; r < n_rows; ++r) {
        std::vector<uint16_t> tmp(k_cols);
        for (uint32_t c = 0u; c < k_cols; ++c) {
            tmp[c] = f32_to_bf16_rne(rng.next_signed(amp));
        }
        quantize_row_bf16_to_fp8_pot(tmp.data(), k_cols, out_f8.data() + size_t(r) * k_cols, out_s[r]);
    }
}

SimModel build_sim_model() {
    SimModel m{};
    auto& d = m.dims;
    d.num_layers           = 4u;
    d.hidden_size          = 32u;
    d.hc_mult              = 1u; // Stream count 1 for crisp exact verification
    d.num_heads            = 16u; // 4 heads/rank -> 16 heads total across 4 shards
    d.head_dim             = 8u;
    d.q_lora_rank          = 16u;
    d.kv_lora_rank         = 8u;
    d.o_groups             = 8u;  // 2 groups/rank -> 8 groups total
    d.o_lora_rank          = 8u;
    d.shared_inter         = 16u;
    d.moe_inter            = 16u;
    d.num_routed_experts   = 16u; // 4 local experts/rank
    d.top_k                = 4u;
    d.sliding_window       = 8u;
    d.sparse_topk          = 16u;
    d.idx_num_heads        = 8u;
    d.idx_head_dim         = 8u;
    d.kv_block_tokens      = 16u; // Ratio-2 block = 8 rows, Ratio-1 block = 16 rows
    d.compressor_tail_ring = 4u;
    d.vocab_size           = 64u; // 16 vocab rows/rank
    d.kv_source_layers     = {2u, 3u};
    d.kv_source_ratios     = {2u, 1u};
    d.index_source_layers  = {2u, 3u};
    d.engram_layers        = {};
    d.mtp_tap_layers       = {1u, 2u, 3u};

    SplitMix64 rng(0xC0FFEE4242ULL);
    m.embed_bf16.resize(size_t(d.vocab_size) * d.hidden_size);
    for (auto& v : m.embed_bf16) v = f32_to_bf16_rne(rng.next_signed(0.5f));

    m.layers.resize(d.num_layers);
    const uint32_t loc_h     = d.local_heads(4u);
    const uint32_t loc_g     = d.local_o_groups(4u);
    const uint32_t g_in      = d.o_group_in_dim();
    const uint32_t loc_idx_h = d.local_idx_heads(4u);

    for (uint32_t li = 0u; li < d.num_layers; ++li) {
        auto& L = m.layers[li];
        fill_fp8_matrix(rng, d.q_lora_rank + d.kv_lora_rank, d.hidden_size, 0.25f, L.qkv_a_f8, L.qkv_a_s);
        fill_fp8_matrix(rng, d.kv_lora_rank, d.hidden_size, 0.25f, L.comp_kv_f8, L.comp_kv_s);
        fill_fp8_matrix(rng, d.idx_head_dim, d.hidden_size, 0.25f, L.idx_wk_f8, L.idx_wk_s);
        L.router_w.resize(size_t(d.num_routed_experts) * d.hidden_size);
        for (auto& v : L.router_w) v = rng.next_signed(0.25f);
        fill_fp8_matrix(rng, 2u * d.shared_inter, d.hidden_size, 0.25f, L.sh_up_f8, L.sh_up_s);
        fill_fp8_matrix(rng, d.hidden_size, d.shared_inter, 0.25f, L.sh_dn_f8, L.sh_dn_s);

        for (uint32_t sh = 0u; sh < 4u; ++sh) {
            fill_fp8_matrix(rng, loc_h * d.head_dim, d.q_lora_rank, 0.25f, L.qb_f8[sh], L.qb_s[sh]);
            fill_fp8_matrix(rng, loc_g * d.o_lora_rank, g_in, 0.25f, L.wo_a_f8[sh], L.wo_a_s[sh]);
            fill_fp8_matrix(rng, d.hidden_size, loc_g * d.o_lora_rank, 0.25f, L.wo_b_f8[sh], L.wo_b_s[sh]);
            L.attn_sink[sh].resize(loc_h);
            for (auto& v : L.attn_sink[sh]) v = rng.next_signed(0.5f);
            fill_fp8_matrix(rng, loc_idx_h * d.idx_head_dim, d.q_lora_rank, 0.25f, L.idx_qb_f8[sh], L.idx_qb_s[sh]);
            L.idx_wproj[sh].resize(size_t(loc_idx_h) * d.hidden_size);
            for (auto& v : L.idx_wproj[sh]) v = f32_to_bf16_rne(rng.next_signed(0.25f));
        }

        L.exp_up_f8.resize(d.num_routed_experts);
        L.exp_up_s.resize(d.num_routed_experts);
        L.exp_dn_f8.resize(d.num_routed_experts);
        L.exp_dn_s.resize(d.num_routed_experts);
        for (uint32_t e = 0u; e < d.num_routed_experts; ++e) {
            fill_fp8_matrix(rng, 2u * d.moe_inter, d.hidden_size, 0.25f, L.exp_up_f8[e], L.exp_up_s[e]);
            fill_fp8_matrix(rng, d.hidden_size, d.moe_inter, 0.25f, L.exp_dn_f8[e], L.exp_dn_s[e]);
        }
    }
    for (uint32_t sh = 0u; sh < 4u; ++sh) {
        m.lm_head_w[sh].resize(size_t(d.vocab_size / 4u) * d.hidden_size);
        for (auto& v : m.lm_head_w[sh]) v = rng.next_signed(0.25f);
    }
    return m;
}

// FP8_143 x FP8_143 -> FP32 dot product with row_scale * col_scale -> BF16 RNE.
inline uint16_t fp8_dot_bf16(const uint8_t* a_f8, float a_s, const uint8_t* b_f8, float b_s, uint32_t k) noexcept {
    float acc = 0.0f;
    for (uint32_t i = 0u; i < k; ++i) {
        acc += fp8_143_to_f32(a_f8[i]) * fp8_143_to_f32(b_f8[i]);
    }
    return f32_to_bf16_rne((acc * b_s) * a_s);
}

inline float fp8_dot_f32(const uint8_t* a_f8, float a_s, const uint8_t* b_f8, float b_s, uint32_t k) noexcept {
    float acc = 0.0f;
    for (uint32_t i = 0u; i < k; ++i) {
        acc += fp8_143_to_f32(a_f8[i]) * fp8_143_to_f32(b_f8[i]);
    }
    return (acc * b_s) * a_s;
}

// Per-rank simulated KV/Indexer pool (matching exact banz-f1 `DenseKvVa` / `IndexerVa` layout!).
struct SimKvState {
    uint32_t                      pool_rows_per_slot = 0u;
    std::vector<uint16_t>         kv_pool;    // Single paged pool shared by all layers (BF16)
    std::vector<std::vector<uint16_t>> idx_pools; // Per KV-source layer index key pool (BF16)
    std::vector<std::vector<float>>    kv_states; // Compressor kv_state per KV-source layer
    std::vector<std::vector<float>>    sc_states; // Compressor score_state per KV-source layer
    std::vector<Cp4LayerKvTarget> targets;

    void init(const Cp4ModelDims& d, uint32_t max_pos, uint32_t ring_rows, bool permute_l2 = true) {
        targets.resize(d.num_layers);
        const uint32_t max_blocks_r2 = cp4_ceil_div_u32(cp4_ceil_div_u32(max_pos, 2u), d.kv_block_tokens / 2u);
        const uint32_t max_blocks_r1 = cp4_ceil_div_u32(max_pos, d.kv_block_tokens);

        // Lay out each layer's window ring + each KV-source's compressed blocks into one paged pool.
        uint32_t row_cursor = 0u;
        std::vector<uint32_t> ring_row(d.num_layers, 0u);
        std::vector<std::vector<int32_t>> write_tbl(d.num_layers);
        for (uint32_t li = 0u; li < d.num_layers; ++li) {
            row_cursor   = cp4_align_up_u32(row_cursor, d.kv_block_tokens);
            ring_row[li] = row_cursor;
            row_cursor  += cp4_align_up_u32(ring_rows, d.kv_block_tokens);

            if (d.is_kv_source(li)) {
                const uint32_t ratio = (li == 2u) ? 2u : 1u;
                const uint32_t blk_r = d.kv_block_tokens / ratio;
                const uint32_t n_blk = (ratio == 2u) ? max_blocks_r2 : max_blocks_r1;
                row_cursor = cp4_align_up_u32(row_cursor, blk_r);
                const uint32_t base_blk = row_cursor / blk_r;
                write_tbl[li].resize(n_blk);
                for (uint32_t b = 0u; b < n_blk; ++b) {
                    // Permute L2's block table (reversed) to verify non-contiguous paged scatter!
                    const uint32_t pb = (permute_l2 && li == 2u) ? (base_blk + (n_blk - 1u - b)) : (base_blk + b);
                    write_tbl[li][b] = static_cast<int32_t>(pb);
                }
                row_cursor += n_blk * blk_r;
            }
        }
        pool_rows_per_slot = cp4_align_up_u32(row_cursor, d.kv_block_tokens);
        kv_pool.assign(size_t(pool_rows_per_slot) * d.kv_lora_rank, 0u);
        idx_pools.resize(d.num_layers);
        kv_states.resize(d.num_layers);
        sc_states.resize(d.num_layers);

        const uint64_t pool_va = reinterpret_cast<uint64_t>(kv_pool.data());
        for (uint32_t li = 0u; li < d.num_layers; ++li) {
            auto& t = targets[li];
            t.layer              = static_cast<int32_t>(li);
            t.kv_source          = d.kv_source_of(li);
            t.kv_row             = d.kv_lora_rank;
            t.window             = d.sliding_window;
            t.ring               = ring_rows;
            t.ratio              = d.is_kv_source(li) ? ((li == 2u) ? 2u : 1u) : 0u;
            t.read_ratio         = (t.kv_source >= 0) ? ((t.kv_source == 2) ? 2u : 1u) : 0u;
            t.pool_rows_per_slot = pool_rows_per_slot;
            t.kv_block_tokens    = d.kv_block_tokens;
            t.pool_va            = pool_va;
            t.cache_va           = pool_va + uint64_t(ring_row[li]) * d.kv_lora_rank * 2ULL;
            t.write_block_table  = (t.kv_source >= 0) ? write_tbl[static_cast<size_t>(t.kv_source)] : std::vector<int32_t>{};
            t.idx_head_dim       = d.idx_head_dim;

            if (d.is_kv_source(li)) {
                const uint32_t blk_r = d.kv_block_tokens / t.ratio;
                const uint32_t n_blk = static_cast<uint32_t>(write_tbl[li].size());
                t.idx_blocks_per_slot = n_blk;
                idx_pools[li].assign(size_t(n_blk) * blk_r * d.idx_head_dim, 0u);
                t.idx_keys_va = reinterpret_cast<uint64_t>(idx_pools[li].data());
                if (t.ratio == 2u) {
                    t.tail_ring = d.compressor_tail_ring;
                    kv_states[li].assign(size_t(t.tail_ring) * d.kv_lora_rank, 0.0f);
                    sc_states[li].assign(size_t(t.tail_ring) * d.kv_lora_rank, -1.0e9f);
                    t.kv_state_va    = reinterpret_cast<uint64_t>(kv_states[li].data());
                    t.score_state_va = reinterpret_cast<uint64_t>(sc_states[li].data());
                }
            }
        }
    }
};

// Shared math helper: compute 1 token's KV projection + compressed KV (ratio 1 or 2) + attention + FFN.
void run_single_token_layer_math(const SimModel& m,
                                 uint32_t li,
                                 uint32_t pos,
                                 uint32_t slot_id,
                                 const uint8_t* const qb_f8[4],
                                 const float* const qb_s[4],
                                 const uint8_t* const woa_f8[4],
                                 const float* const woa_s[4],
                                 const uint8_t* const wob_f8[4],
                                 const float* const wob_s[4],
                                 const float* attn_sink_all,
                                 const Cp4LayerKvTarget& kv_t,
                                 const uint16_t* win_kv_history_override, // Optional linear window buffer
                                 uint32_t win_hist_start_pos,
                                 uint16_t* x_tok_bf16) {
    const auto& d = m.dims;
    const auto& L = m.layers[li];

    // 1. Quantize x -> FP8_143 for qkv_a
    std::vector<uint8_t> x_f8(d.hidden_size);
    float x_s = 1.0f;
    quantize_row_bf16_to_fp8_pot(x_tok_bf16, d.hidden_size, x_f8.data(), x_s);

    // 2. qkv_a -> q_lora[16] + kv_latent[8]
    std::vector<uint16_t> q_lora_bf16(d.q_lora_rank);
    std::vector<uint16_t> kv_lat_bf16(d.kv_lora_rank);
    for (uint32_t i = 0u; i < d.q_lora_rank; ++i) {
        q_lora_bf16[i] = fp8_dot_bf16(x_f8.data(), x_s, L.qkv_a_f8.data() + size_t(i) * d.hidden_size, L.qkv_a_s[i], d.hidden_size);
    }
    for (uint32_t i = 0u; i < d.kv_lora_rank; ++i) {
        const uint32_t row = d.q_lora_rank + i;
        kv_lat_bf16[i] = fp8_dot_bf16(x_f8.data(), x_s, L.qkv_a_f8.data() + size_t(row) * d.hidden_size, L.qkv_a_s[row], d.hidden_size);
    }

    // 3. q_b across all 4 shards -> Q[num_heads, head_dim]
    std::vector<uint8_t> ql_f8(d.q_lora_rank);
    float ql_s = 1.0f;
    quantize_row_bf16_to_fp8_pot(q_lora_bf16.data(), d.q_lora_rank, ql_f8.data(), ql_s);

    const uint32_t loc_h = d.local_heads(4u);
    std::vector<uint16_t> q_all(size_t(d.num_heads) * d.head_dim);
    for (uint32_t sh = 0u; sh < 4u; ++sh) {
        for (uint32_t h = 0u; h < loc_h; ++h) {
            for (uint32_t hd = 0u; hd < d.head_dim; ++hd) {
                const uint32_t r = h * d.head_dim + hd;
                const uint32_t gh = sh * loc_h + h;
                q_all[size_t(gh) * d.head_dim + hd] =
                    fp8_dot_bf16(ql_f8.data(), ql_s, qb_f8[sh] + size_t(r) * d.q_lora_rank, qb_s[sh][r], d.q_lora_rank);
            }
        }
    }

    // 4. Causal 64-head MLA attention over [window: max(0, pos - window + 1) .. pos] + [compressed: 0 .. (pos+1)/ratio - 1]
    const uint32_t w_beg = (pos + 1u > d.sliding_window) ? (pos + 1u - d.sliding_window) : 0u;
    const uint32_t w_cnt = pos - w_beg + 1u;
    const uint32_t ratio = kv_t.read_ratio;
    const uint32_t c_cnt = (ratio > 0u) ? ((pos + 1u) / ratio) : 0u;
    const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(d.head_dim));

    std::vector<uint16_t> o_all(size_t(d.num_heads) * d.head_dim, 0u);
    for (uint32_t h = 0u; h < d.num_heads; ++h) {
        const uint16_t* qh = q_all.data() + size_t(h) * d.head_dim;
        std::vector<float> scores;
        scores.reserve(w_cnt + c_cnt + 1u);
        std::vector<const uint16_t*> kptrs;
        kptrs.reserve(w_cnt + c_cnt);

        for (uint32_t kp = w_beg; kp <= pos; ++kp) {
            const uint16_t* krow = nullptr;
            if (win_kv_history_override != nullptr) {
                krow = win_kv_history_override + size_t(kp - win_hist_start_pos) * d.kv_lora_rank;
            } else {
                krow = reinterpret_cast<const uint16_t*>(kv_t.window_ring_row_va(slot_id, kp));
            }
            float s = 0.0f;
            for (uint32_t j = 0u; j < d.head_dim; ++j) s += bf16_to_f32(qh[j]) * bf16_to_f32(krow[j]);
            scores.push_back(s * inv_sqrt_d);
            kptrs.push_back(krow);
        }
        // Compressed KV rows from the standard TP4 paged pool (identical on every rank!).
        Cp4LayerKvTarget src_view = kv_t;
        src_view.ratio = ratio;
        for (uint32_t ci = 0u; ci < c_cnt; ++ci) {
            const uint16_t* crow = reinterpret_cast<const uint16_t*>(src_view.compressed_kv_row_va(slot_id, ci));
            float s = 0.0f;
            for (uint32_t j = 0u; j < d.head_dim; ++j) s += bf16_to_f32(qh[j]) * bf16_to_f32(crow[j]);
            scores.push_back(s * inv_sqrt_d);
            kptrs.push_back(crow);
        }

        // Softmax with learned attention sink `attn_sink_all[h]`.
        float max_s = attn_sink_all[h];
        for (float s : scores) max_s = std::max(max_s, s);
        float denom = std::exp(attn_sink_all[h] - max_s);
        std::vector<float> probs(scores.size());
        for (size_t i = 0u; i < scores.size(); ++i) {
            probs[i] = std::exp(scores[i] - max_s);
            denom += probs[i];
        }
        for (uint32_t j = 0u; j < d.head_dim; ++j) {
            float acc = 0.0f;
            for (size_t i = 0u; i < kptrs.size(); ++i) {
                acc += (probs[i] / denom) * bf16_to_f32(kptrs[i][j]);
            }
            o_all[size_t(h) * d.head_dim + j] = f32_to_bf16_rne(acc);
        }
    }

    // 5. 4-shard attn_o_a (8 groups) -> 4-shard attn_o_b -> canonical rank-order sum -> residual add.
    const uint32_t loc_g = d.local_o_groups(4u);
    const uint32_t g_in  = d.o_group_in_dim();
    std::array<std::vector<uint16_t>, 4> attn_sh_out;
    for (uint32_t sh = 0u; sh < 4u; ++sh) {
        std::vector<uint16_t> oa_out(size_t(loc_g) * d.o_lora_rank);
        for (uint32_t g = 0u; g < loc_g; ++g) {
            const uint32_t gg = sh * loc_g + g;
            std::vector<uint8_t> og_f8(g_in);
            float og_s = 1.0f;
            quantize_row_bf16_to_fp8_pot(o_all.data() + size_t(gg) * g_in, g_in, og_f8.data(), og_s);
            for (uint32_t r = 0u; r < d.o_lora_rank; ++r) {
                const uint32_t wr = g * d.o_lora_rank + r;
                oa_out[wr] = fp8_dot_bf16(og_f8.data(), og_s, woa_f8[sh] + size_t(wr) * g_in, woa_s[sh][wr], g_in);
            }
        }
        std::vector<uint8_t> ob_in_f8(size_t(loc_g) * d.o_lora_rank);
        float ob_in_s = 1.0f;
        quantize_row_bf16_to_fp8_pot(oa_out.data(), loc_g * d.o_lora_rank, ob_in_f8.data(), ob_in_s);
        attn_sh_out[sh].resize(d.hidden_size);
        for (uint32_t h = 0u; h < d.hidden_size; ++h) {
            attn_sh_out[sh][h] = fp8_dot_bf16(ob_in_f8.data(), ob_in_s,
                                              wob_f8[sh] + size_t(h) * (loc_g * d.o_lora_rank),
                                              wob_s[sh][h], loc_g * d.o_lora_rank);
        }
    }
    for (uint32_t h = 0u; h < d.hidden_size; ++h) {
        const uint16_t sum_attn = canonical_sum4_bf16(attn_sh_out[0][h], attn_sh_out[1][h],
                                                      attn_sh_out[2][h], attn_sh_out[3][h]);
        x_tok_bf16[h] = f32_to_bf16_rne(bf16_to_f32(x_tok_bf16[h]) + bf16_to_f32(sum_attn));
    }
}

void route_token_topk(const SimModel& m, uint32_t li, const uint16_t* x_bf16,
                      int32_t* out_ids, float* out_w) {
    const auto& d = m.dims;
    const auto& L = m.layers[li];
    std::vector<std::pair<float, int32_t>> scored(d.num_routed_experts);
    for (uint32_t e = 0u; e < d.num_routed_experts; ++e) {
        float s = 0.0f;
        for (uint32_t h = 0u; h < d.hidden_size; ++h) {
            s += bf16_to_f32(x_bf16[h]) * L.router_w[size_t(e) * d.hidden_size + h];
        }
        // Positive score via softplus-like mapping
        const float prob = 1.0f / (1.0f + std::exp(-s));
        scored[e] = {prob, static_cast<int32_t>(e)};
    }
    std::sort(scored.begin(), scored.end(), [](const auto& a, const auto& b) {
        return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
    });
    float sum = 0.0f;
    for (uint32_t k = 0u; k < d.top_k; ++k) sum += scored[k].first;
    const float inv = (sum > 0.0f) ? (1.5f / sum) : 0.0f;
    for (uint32_t k = 0u; k < d.top_k; ++k) {
        out_ids[k] = scored[k].second;
        out_w[k]   = scored[k].first * inv;
    }
}

void run_shared_expert_token(const SimModel& m, uint32_t li,
                             const uint8_t* x_f8, float x_s,
                             uint16_t* out_bf16) {
    const auto& d = m.dims;
    const auto& L = m.layers[li];
    std::vector<uint16_t> mid_bf16(d.shared_inter);
    for (uint32_t i = 0u; i < d.shared_inter; ++i) {
        const float g = fp8_dot_f32(x_f8, x_s, L.sh_up_f8.data() + size_t(i) * d.hidden_size, L.sh_up_s[i], d.hidden_size);
        const float u = fp8_dot_f32(x_f8, x_s, L.sh_up_f8.data() + size_t(d.shared_inter + i) * d.hidden_size,
                                    L.sh_up_s[d.shared_inter + i], d.hidden_size);
        mid_bf16[i] = f32_to_bf16_rne(clamped_swiglu(g, u));
    }
    std::vector<uint8_t> m_f8(d.shared_inter);
    float m_s = 1.0f;
    quantize_row_bf16_to_fp8_pot(mid_bf16.data(), d.shared_inter, m_f8.data(), m_s);
    for (uint32_t h = 0u; h < d.hidden_size; ++h) {
        out_bf16[h] = fp8_dot_bf16(m_f8.data(), m_s, L.sh_dn_f8.data() + size_t(h) * d.shared_inter, L.sh_dn_s[h], d.shared_inter);
    }
}

// Computes partial routed MoE contribution for ONE rank `owner_rank` (experts `e % 4 == owner_rank`) on 1 token.
void run_rank_routed_moe_token(const SimModel& m, uint32_t li, uint32_t owner_rank,
                               const uint8_t* x_f8, float x_s,
                               const int32_t* topk_ids, const float* topk_w,
                               uint16_t* partial_out_bf16) {
    const auto& d = m.dims;
    const auto& L = m.layers[li];
    std::vector<float> acc(d.hidden_size, 0.0f);
    for (uint32_t k = 0u; k < d.top_k; ++k) {
        const int32_t eid = topk_ids[k];
        if (eid < 0 || static_cast<uint32_t>(eid) % 4u != owner_rank) continue;
        const uint32_t e = static_cast<uint32_t>(eid);
        const float w = topk_w[k];
        std::vector<uint16_t> mid_bf16(d.moe_inter);
        for (uint32_t i = 0u; i < d.moe_inter; ++i) {
            const float g = fp8_dot_f32(x_f8, x_s, L.exp_up_f8[e].data() + size_t(i) * d.hidden_size, L.exp_up_s[e][i], d.hidden_size);
            const float u = fp8_dot_f32(x_f8, x_s, L.exp_up_f8[e].data() + size_t(d.moe_inter + i) * d.hidden_size,
                                        L.exp_up_s[e][d.moe_inter + i], d.hidden_size);
            mid_bf16[i] = f32_to_bf16_rne(clamped_swiglu(g, u));
        }
        std::vector<uint8_t> m_f8(d.moe_inter);
        float m_s = 1.0f;
        quantize_row_bf16_to_fp8_pot(mid_bf16.data(), d.moe_inter, m_f8.data(), m_s);
        for (uint32_t h = 0u; h < d.hidden_size; ++h) {
            const float y = fp8_dot_f32(m_f8.data(), m_s, L.exp_dn_f8[e].data() + size_t(h) * d.moe_inter,
                                        L.exp_dn_s[e][h], d.moe_inter);
            acc[h] += w * y;
        }
    }
    for (uint32_t h = 0u; h < d.hidden_size; ++h) {
        partial_out_bf16[h] = f32_to_bf16_rne(acc[h]);
    }
}

// Compute compressed KV & indexer K for one token (or ratio-2 pair [pos-1, pos]).
void compute_kv_source_rows_range(const SimModel& m,
                                  uint32_t li,
                                  const uint16_t* x_seq_bf16, // [n_tok, H]
                                  uint32_t start_pos,
                                  uint32_t n_tok,
                                  uint32_t ratio,
                                  uint16_t* out_comp_bf16, // [n_comp, kv_dim]
                                  uint16_t* out_idxk_bf16, // [n_comp, idx_dim]
                                  float* kv_state_opt,     // [tail_ring, kv_dim]
                                  float* sc_state_opt,     // [tail_ring, kv_dim]
                                  uint32_t tail_ring) {
    const auto& d = m.dims;
    const auto& L = m.layers[li];
    const uint32_t kv_d = d.kv_lora_rank;
    const uint32_t ix_d = d.idx_head_dim;

    for (uint32_t t = 0u; t < n_tok; ++t) {
        const uint32_t pos = start_pos + t;
        const uint16_t* xt = x_seq_bf16 + size_t(t) * d.hidden_size;
        std::vector<uint8_t> xf8(d.hidden_size);
        float xs = 1.0f;
        quantize_row_bf16_to_fp8_pot(xt, d.hidden_size, xf8.data(), xs);

        std::vector<float> kv_f32(kv_d);
        for (uint32_t j = 0u; j < kv_d; ++j) {
            kv_f32[j] = fp8_dot_f32(xf8.data(), xs, L.comp_kv_f8.data() + size_t(j) * d.hidden_size, L.comp_kv_s[j], d.hidden_size);
        }
        std::vector<uint16_t> idx_k(ix_d);
        for (uint32_t j = 0u; j < ix_d; ++j) {
            idx_k[j] = fp8_dot_bf16(xf8.data(), xs, L.idx_wk_f8.data() + size_t(j) * d.hidden_size, L.idx_wk_s[j], d.hidden_size);
        }

        if (ratio == 1u) {
            for (uint32_t j = 0u; j < kv_d; ++j) out_comp_bf16[size_t(t) * kv_d + j] = f32_to_bf16_rne(kv_f32[j]);
            std::memcpy(out_idxk_bf16 + size_t(t) * ix_d, idx_k.data(), size_t(ix_d) * 2u);
        } else {
            // Ratio-2 pooling using persistent ring state (pos % tail_ring), completing on odd pos!
            const uint32_t s_cur = pos % tail_ring;
            for (uint32_t j = 0u; j < kv_d; ++j) {
                kv_state_opt[size_t(s_cur) * kv_d + j] = kv_f32[j];
                sc_state_opt[size_t(s_cur) * kv_d + j] = kv_f32[j] * 0.5f;
            }
            if ((pos & 1u) == 1u) {
                const uint32_t s_prev = (pos - 1u) % tail_ring;
                const uint32_t ci_loc = (pos / 2u) - (start_pos / 2u);
                for (uint32_t j = 0u; j < kv_d; ++j) {
                    const float avg = 0.5f * (kv_state_opt[size_t(s_prev) * kv_d + j] +
                                              kv_state_opt[size_t(s_cur) * kv_d + j]);
                    out_comp_bf16[size_t(ci_loc) * kv_d + j] = f32_to_bf16_rne(avg);
                }
                std::memcpy(out_idxk_bf16 + size_t(ci_loc) * ix_d, idx_k.data(), size_t(ix_d) * 2u);
            }
        }
    }
}

struct RefRunOutput {
    std::vector<uint16_t>                 final_x_bf16; // [N, H]
    SimKvState                            kv_state;
    std::vector<float>                    last_logits;  // [vocab_size]
    std::array<std::vector<uint16_t>, 3>  mtp_taps;     // Trailing window taps for L1, L2, L3
};

// Monolithic single-rank sequential reference over `rows[0..N)` starting from `kv_state` (supports chunked TP4 too!).
void run_sequential_tp4_subrange(const SimModel& m,
                                 const Cp4TokenRow* rows,
                                 size_t n_rows,
                                 SimKvState& kv_state,
                                 std::vector<uint16_t>& out_x_bf16,
                                 std::vector<float>* out_last_logits,
                                 std::array<std::vector<uint16_t>, 3>* out_mtp_taps,
                                 uint32_t mtp_ring_rows) {
    const auto& d = m.dims;
    out_x_bf16.resize(n_rows * d.hidden_size);
    for (size_t i = 0u; i < n_rows; ++i) {
        const uint32_t tok = static_cast<uint32_t>(rows[i].token) % d.vocab_size;
        std::memcpy(out_x_bf16.data() + i * d.hidden_size,
                    m.embed_bf16.data() + size_t(tok) * d.hidden_size,
                    size_t(d.hidden_size) * 2u);
    }

    for (uint32_t li = 0u; li < d.num_layers; ++li) {
        const auto& L = m.layers[li];
        const Cp4LayerKvTarget& kv_t = kv_state.targets[li];

        // Capture MTP taps before layer L1/L2/L3 if requested
        if (out_mtp_taps != nullptr && d.is_mtp_tap_layer(li)) {
            const uint32_t ti = li - d.mtp_tap_layers[0];
            const size_t keep = std::min<size_t>(n_rows, mtp_ring_rows);
            (*out_mtp_taps)[ti].resize(keep * d.hidden_size);
            std::memcpy((*out_mtp_taps)[ti].data(),
                        out_x_bf16.data() + (n_rows - keep) * d.hidden_size,
                        keep * d.hidden_size * 2u);
        }

        // Write KV-source compressed rows + window ring rows for this chunk
        if (d.is_kv_source(li)) {
            const uint32_t ratio = kv_t.ratio;
            const uint32_t start_pos = static_cast<uint32_t>(rows[0].position);
            // Compute per-token directly into pool & tail state
            for (size_t i = 0u; i < n_rows; ++i) {
                const uint32_t pos = start_pos + static_cast<uint32_t>(i);
                const uint16_t* xt = out_x_bf16.data() + i * d.hidden_size;
                std::vector<uint8_t> xf8(d.hidden_size);
                float xs = 1.0f;
                quantize_row_bf16_to_fp8_pot(xt, d.hidden_size, xf8.data(), xs);

                std::vector<float> kv_f32(d.kv_lora_rank);
                for (uint32_t j = 0u; j < d.kv_lora_rank; ++j) {
                    kv_f32[j] = fp8_dot_f32(xf8.data(), xs, L.comp_kv_f8.data() + size_t(j) * d.hidden_size, L.comp_kv_s[j], d.hidden_size);
                }
                std::vector<uint16_t> idx_k(d.idx_head_dim);
                for (uint32_t j = 0u; j < d.idx_head_dim; ++j) {
                    idx_k[j] = fp8_dot_bf16(xf8.data(), xs, L.idx_wk_f8.data() + size_t(j) * d.hidden_size, L.idx_wk_s[j], d.hidden_size);
                }
                if (ratio == 1u) {
                    auto* dst_c = reinterpret_cast<uint16_t*>(kv_t.compressed_kv_row_va(rows[i].slot_id, pos));
                    for (uint32_t j = 0u; j < d.kv_lora_rank; ++j) dst_c[j] = f32_to_bf16_rne(kv_f32[j]);
                    auto* dst_i = reinterpret_cast<uint16_t*>(kv_t.index_key_row_va(rows[i].slot_id, pos));
                    std::memcpy(dst_i, idx_k.data(), size_t(d.idx_head_dim) * 2u);
                } else {
                    const uint32_t s_cur = pos % kv_t.tail_ring;
                    auto* ks = reinterpret_cast<float*>(kv_t.kv_state_slot_va(rows[i].slot_id));
                    auto* ss = reinterpret_cast<float*>(kv_t.score_state_slot_va(rows[i].slot_id));
                    for (uint32_t j = 0u; j < d.kv_lora_rank; ++j) {
                        ks[size_t(s_cur) * d.kv_lora_rank + j] = kv_f32[j];
                        ss[size_t(s_cur) * d.kv_lora_rank + j] = kv_f32[j] * 0.5f;
                    }
                    if ((pos & 1u) == 1u) {
                        const uint32_t s_prev = (pos - 1u) % kv_t.tail_ring;
                        const uint32_t ci = pos / 2u;
                        auto* dst_c = reinterpret_cast<uint16_t*>(kv_t.compressed_kv_row_va(rows[i].slot_id, ci));
                        for (uint32_t j = 0u; j < d.kv_lora_rank; ++j) {
                            const float avg = 0.5f * (ks[size_t(s_prev) * d.kv_lora_rank + j] +
                                                      ks[size_t(s_cur) * d.kv_lora_rank + j]);
                            dst_c[j] = f32_to_bf16_rne(avg);
                        }
                        auto* dst_i = reinterpret_cast<uint16_t*>(kv_t.index_key_row_va(rows[i].slot_id, ci));
                        std::memcpy(dst_i, idx_k.data(), size_t(d.idx_head_dim) * 2u);
                    }
                }
            }
        }

        // Gather shard pointers
        const uint8_t* qb_f8[4]{};
        const float*   qb_s[4]{};
        const uint8_t* woa_f8[4]{};
        const float*   woa_s[4]{};
        const uint8_t* wob_f8[4]{};
        const float*   wob_s[4]{};
        std::vector<float> sink_all(d.num_heads);
        const uint32_t loc_h = d.local_heads(4u);
        for (uint32_t sh = 0u; sh < 4u; ++sh) {
            qb_f8[sh]  = L.qb_f8[sh].data();
            qb_s[sh]   = L.qb_s[sh].data();
            woa_f8[sh] = L.wo_a_f8[sh].data();
            woa_s[sh]  = L.wo_a_s[sh].data();
            wob_f8[sh] = L.wo_b_f8[sh].data();
            wob_s[sh]  = L.wo_b_s[sh].data();
            std::memcpy(sink_all.data() + size_t(sh) * loc_h, L.attn_sink[sh].data(), size_t(loc_h) * sizeof(float));
        }

        // Write window KV into ring row-by-row (exact sequential causality!) & run attention + MoE + Shared Expert.
        for (size_t i = 0u; i < n_rows; ++i) {
            const uint32_t pos = static_cast<uint32_t>(rows[i].position);
            uint16_t* xt = out_x_bf16.data() + i * d.hidden_size;

            // Window KV write to ring at pos % ring
            std::vector<uint8_t> xf8(d.hidden_size);
            float xs = 1.0f;
            quantize_row_bf16_to_fp8_pot(xt, d.hidden_size, xf8.data(), xs);
            auto* dst_win = reinterpret_cast<uint16_t*>(kv_t.window_ring_row_va(rows[i].slot_id, pos));
            for (uint32_t j = 0u; j < d.kv_lora_rank; ++j) {
                const uint32_t row = d.q_lora_rank + j;
                dst_win[j] = fp8_dot_bf16(xf8.data(), xs, L.qkv_a_f8.data() + size_t(row) * d.hidden_size, L.qkv_a_s[row], d.hidden_size);
            }

            // Attention
            run_single_token_layer_math(m, li, pos, rows[i].slot_id,
                                        qb_f8, qb_s, woa_f8, woa_s, wob_f8, wob_s,
                                        sink_all.data(), kv_t, nullptr, 0u, xt);

            // FFN: Route + Shared Expert + 4-rank Routed MoE with canonical rank-order sum!
            std::vector<uint8_t> ffn_f8(d.hidden_size);
            float ffn_s = 1.0f;
            quantize_row_bf16_to_fp8_pot(xt, d.hidden_size, ffn_f8.data(), ffn_s);
            std::vector<int32_t> tids(d.top_k);
            std::vector<float>   tw(d.top_k);
            route_token_topk(m, li, xt, tids.data(), tw.data());

            std::vector<uint16_t> se_out(d.hidden_size);
            run_shared_expert_token(m, li, ffn_f8.data(), ffn_s, se_out.data());

            std::array<std::vector<uint16_t>, 4> moe_p;
            for (uint32_t rk = 0u; rk < 4u; ++rk) {
                moe_p[rk].resize(d.hidden_size);
                run_rank_routed_moe_token(m, li, rk, ffn_f8.data(), ffn_s, tids.data(), tw.data(), moe_p[rk].data());
            }
            for (uint32_t h = 0u; h < d.hidden_size; ++h) {
                const uint16_t moe_sum = canonical_sum4_bf16(moe_p[0][h], moe_p[1][h], moe_p[2][h], moe_p[3][h]);
                const float tot = bf16_to_f32(xt[h]) + bf16_to_f32(moe_sum) + bf16_to_f32(se_out[h]);
                xt[h] = f32_to_bf16_rne(tot);
            }
        }
    }

    if (out_last_logits != nullptr && n_rows > 0u) {
        out_last_logits->resize(d.vocab_size);
        const uint16_t* last_x = out_x_bf16.data() + (n_rows - 1u) * d.hidden_size;
        const uint32_t v_sh = d.vocab_size / 4u;
        for (uint32_t sh = 0u; sh < 4u; ++sh) {
            for (uint32_t v = 0u; v < v_sh; ++v) {
                float acc = 0.0f;
                for (uint32_t h = 0u; h < d.hidden_size; ++h) {
                    acc += bf16_to_f32(last_x[h]) * m.lm_head_w[sh][size_t(v) * d.hidden_size + h];
                }
                (*out_last_logits)[size_t(sh) * v_sh + v] = acc;
            }
        }
    }
}

// ============================================================================
// Tests 4 & 5: 4-Thread Distributed CP4 + Remainder Handoff -> 0-ULP Bit-Exact
// ============================================================================

struct CpuSimCollective {
    Cp4MeshSync mesh{4u};

    Cp4CollectiveOps make_ops() {
        Cp4CollectiveOps c{};

        c.allgather_to_slots = [this](uint32_t my_rank,
                                      uint64_t local_src_va,
                                      const std::array<uint64_t, 4>& dst_vas,
                                      uint64_t bytes_per_rank,
                                      std::string* err) -> bool {
            const auto all_srcs = mesh.exchange_u64(my_rank, local_src_va);
            for (uint32_t sh = 0u; sh < 4u; ++sh) {
                if (dst_vas[sh] != 0ULL && dst_vas[sh] != all_srcs[sh]) {
                    std::memcpy(reinterpret_cast<void*>(dst_vas[sh]),
                                reinterpret_cast<const void*>(all_srcs[sh]),
                                static_cast<size_t>(bytes_per_rank));
                }
            }
            return mesh.barrier_all_ok(my_rank, true, err);
        };

        c.allgather_contiguous = [this](uint32_t my_rank,
                                        uint64_t local_src_va,
                                        uint64_t dst_va,
                                        uint64_t bytes_per_rank,
                                        std::string* err) -> bool {
            const auto all_srcs = mesh.exchange_u64(my_rank, local_src_va);
            auto* dst = reinterpret_cast<uint8_t*>(dst_va);
            for (uint32_t r = 0u; r < 4u; ++r) {
                std::memcpy(dst + size_t(r) * static_cast<size_t>(bytes_per_rank),
                            reinterpret_cast<const void*>(all_srcs[r]),
                            static_cast<size_t>(bytes_per_rank));
            }
            return mesh.barrier_all_ok(my_rank, true, err);
        };

        c.reduce_scatter_bf16 = [this](uint32_t my_rank,
                                       uint64_t local_src_va,
                                       uint64_t local_dst_va,
                                       size_t elems_per_rank,
                                       std::string* err) -> bool {
            const auto all_srcs = mesh.exchange_u64(my_rank, local_src_va);
            auto* dst = reinterpret_cast<uint16_t*>(local_dst_va);
            const size_t shard_off = size_t(my_rank) * elems_per_rank;
            const auto* s0 = reinterpret_cast<const uint16_t*>(all_srcs[0]) + shard_off;
            const auto* s1 = reinterpret_cast<const uint16_t*>(all_srcs[1]) + shard_off;
            const auto* s2 = reinterpret_cast<const uint16_t*>(all_srcs[2]) + shard_off;
            const auto* s3 = reinterpret_cast<const uint16_t*>(all_srcs[3]) + shard_off;
            for (size_t i = 0u; i < elems_per_rank; ++i) {
                dst[i] = canonical_sum4_bf16(s0[i], s1[i], s2[i], s3[i]);
            }
            return mesh.barrier_all_ok(my_rank, true, err);
        };

        c.broadcast_bytes = [this](uint32_t my_rank,
                                   uint32_t root_rank,
                                   uint64_t src_va,
                                   uint64_t dst_va,
                                   uint64_t bytes,
                                   std::string* err) -> bool {
            const auto all_srcs = mesh.exchange_u64(my_rank, src_va);
            const uint64_t root_src = all_srcs[root_rank];
            if (dst_va != root_src) {
                std::memcpy(reinterpret_cast<void*>(dst_va),
                            reinterpret_cast<const void*>(root_src),
                            static_cast<size_t>(bytes));
            }
            return mesh.barrier_all_ok(my_rank, true, err);
        };
        return c;
    }
};

void run_cp4_vs_ref_parity_case(const char* label,
                                int32_t start_pos,
                                size_t n_tokens,
                                uint32_t expected_lead,
                                uint32_t expected_cp4,
                                uint32_t expected_tail) {
    const SimModel m = build_sim_model();
    const auto& d = m.dims;
    const uint32_t max_pos   = static_cast<uint32_t>(start_pos) + static_cast<uint32_t>(n_tokens) + 32u;
    const uint32_t ring_rows = 32u; // >= sliding_window(8) + mtp_ring(16)
    const uint32_t mtp_ring  = 16u;

    auto rows = make_prompt_rows(0u, start_pos, n_tokens, /*want_last_logits=*/true);

    // 1. Run monolithic single-rank reference!
    RefRunOutput ref{};
    ref.kv_state.init(d, max_pos, ring_rows, /*permute_l2=*/true);
    // If start_pos > 0, seed position 0 identically in both reference and all 4 CP4 ranks (simulating cached prefix).
    std::vector<Cp4TokenRow> prefix_rows;
    if (start_pos > 0) {
        prefix_rows = make_prompt_rows(0u, 0, static_cast<size_t>(start_pos), false);
        std::vector<uint16_t> dummy_x;
        run_sequential_tp4_subrange(m, prefix_rows.data(), prefix_rows.size(), ref.kv_state, dummy_x, nullptr, nullptr, mtp_ring);
    }
    run_sequential_tp4_subrange(m, rows.data(), rows.size(), ref.kv_state, ref.final_x_bf16,
                                &ref.last_logits, &ref.mtp_taps, mtp_ring);

    // 2. Run 4-thread distributed CP4 engine!
    Cp4Config cfg{};
    cfg.enabled                   = true;
    cfg.min_tokens                = 256u;
    cfg.slice_rows                = 128u;
    cfg.max_tp_per_rank           = 256u;
    cfg.win_tail_rows             = 16u; // >= sliding_window(8)
    cfg.hbm_safety_margin_bytes   = 0ULL;
    cfg.shared_weights_replicated = true;
    cfg.attn_oa_fp8               = true;

    CpuSimCollective sim_coll;
    std::array<SimKvState, 4>                     rank_kv;
    std::array<std::vector<uint16_t>, 4>          rank_x_out;
    std::array<std::vector<float>, 4>             rank_logits_shard;
    std::array<std::array<std::vector<uint16_t>, 3>, 4> rank_mtp_taps;
    std::array<Cp4RunStatus, 4>                   rank_status{};
    std::array<Cp4StepStats, 4>                   rank_stats{};
    std::array<std::string, 4>                    rank_err;
    std::atomic<int>                              live_allocs{0};

    std::array<std::thread, 4> thrs;
    for (uint32_t r = 0u; r < 4u; ++r) {
        thrs[r] = std::thread([&, r]() {
            rank_kv[r].init(d, max_pos, ring_rows, /*permute_l2=*/true);
            if (!prefix_rows.empty()) {
                std::vector<uint16_t> dummy_x;
                run_sequential_tp4_subrange(m, prefix_rows.data(), prefix_rows.size(), rank_kv[r], dummy_x, nullptr, nullptr, mtp_ring);
            }

            // Bind rank r's local weights (only shard r for TP-sharded attention!)
            std::vector<Cp4LocalLayerWeights> local_w(d.num_layers);
            for (uint32_t li = 0u; li < d.num_layers; ++li) {
                const auto& L = m.layers[li];
                auto& lw = local_w[li];
                lw.qb_f8_va           = reinterpret_cast<uint64_t>(L.qb_f8[r].data());
                lw.qb_scale_va        = reinterpret_cast<uint64_t>(L.qb_s[r].data());
                lw.wo_a_f8_va         = reinterpret_cast<uint64_t>(L.wo_a_f8[r].data());
                lw.wo_a_scale_va      = reinterpret_cast<uint64_t>(L.wo_a_s[r].data());
                lw.wo_b_f8_va         = reinterpret_cast<uint64_t>(L.wo_b_f8[r].data());
                lw.wo_b_scale_va      = reinterpret_cast<uint64_t>(L.wo_b_s[r].data());
                lw.attn_sink_va       = reinterpret_cast<uint64_t>(L.attn_sink[r].data());
                lw.shared_up_f8_va    = reinterpret_cast<uint64_t>(L.sh_up_f8.data());
                lw.shared_up_scale_va = reinterpret_cast<uint64_t>(L.sh_up_s.data());
                lw.shared_dn_f8_va    = reinterpret_cast<uint64_t>(L.sh_dn_f8.data());
                lw.shared_dn_scale_va = reinterpret_cast<uint64_t>(L.sh_dn_s.data());
                if (d.is_index_source(li)) {
                    lw.idx_wq_b_f8_va    = reinterpret_cast<uint64_t>(L.idx_qb_f8[r].data());
                    lw.idx_wq_b_scale_va = reinterpret_cast<uint64_t>(L.idx_qb_s[r].data());
                    lw.idx_wproj_bf16_va = reinterpret_cast<uint64_t>(L.idx_wproj[r].data());
                }
            }

            Cp4HbmAllocator alloc{};
            alloc.alloc = [&live_allocs](uint64_t bytes, std::string*) -> uint64_t {
                auto* p = new uint8_t[bytes]();
                live_allocs.fetch_add(1);
                return reinterpret_cast<uint64_t>(p);
            };
            alloc.free = [&live_allocs](uint64_t va) {
                if (va != 0ULL) {
                    delete[] reinterpret_cast<uint8_t*>(va);
                    live_allocs.fetch_sub(1);
                }
            };

            Cp4CollectiveOps coll = sim_coll.make_ops();
            Cp4PrefillEngine eng;
            if (!eng.init(d, cfg, r, 4u, 1ULL << 30u, local_w, alloc, coll, sim_coll.mesh, &rank_err[r])) {
                rank_status[r] = Cp4RunStatus::kError;
                return;
            }

            // Verify zero-copy local-shard aliasing in Cp4WeightBank!
            for (uint32_t li = 0u; li < d.num_layers; ++li) {
                if (eng.weight_bank().layers[li].qb_f8[r] != local_w[li].qb_f8_va ||
                    eng.weight_bank().layers[li].wo_a_f8[r] != local_w[li].wo_a_f8_va ||
                    eng.weight_bank().layers[li].wo_b_f8[r] != local_w[li].wo_b_f8_va) {
                    rank_err[r] = "local shard was not zero-copy aliased!";
                    rank_status[r] = Cp4RunStatus::kError;
                    eng.shutdown(&alloc);
                    return;
                }
            }

            // Wire exact CP4 layer execution ops matching Gaudi 2 semantics.
            Cp4LayerOps ops{};

            ops.run_embed = [&](uint32_t, const int32_t* local_toks, uint32_t tp, uint32_t,
                                uint64_t x_res_va, std::string*) -> bool {
                auto* dst = reinterpret_cast<uint16_t*>(x_res_va);
                for (uint32_t i = 0u; i < tp; ++i) {
                    const uint32_t tok = static_cast<uint32_t>(local_toks[i]) % d.vocab_size;
                    std::memcpy(dst + size_t(i) * d.hidden_size,
                                m.embed_bf16.data() + size_t(tok) * d.hidden_size,
                                size_t(d.hidden_size) * 2u);
                }
                return true;
            };

            ops.run_kv_source_local = [&](uint32_t rk, uint32_t li, uint32_t slot_id, const Cp4RoundSpan& round,
                                          uint64_t x_res_va, uint64_t comp_send_va, uint64_t idxk_send_va,
                                          const Cp4LayerKvTarget& kv_t, std::string*) -> bool {
                compute_kv_source_rows_range(m, li,
                                             reinterpret_cast<const uint16_t*>(x_res_va),
                                             round.rank_start_pos(rk),
                                             round.tp_per_rank,
                                             kv_t.ratio,
                                             reinterpret_cast<uint16_t*>(comp_send_va),
                                             reinterpret_cast<uint16_t*>(idxk_send_va),
                                             reinterpret_cast<float*>(kv_t.kv_state_slot_va(slot_id)),
                                             reinterpret_cast<float*>(kv_t.score_state_slot_va(slot_id)),
                                             kv_t.tail_ring);
                return true;
            };

            ops.scatter_kv_to_tp4_pool = [&](uint32_t, uint32_t, uint32_t slot_id, const Cp4RoundSpan& round,
                                             uint64_t gathered_comp_va, uint64_t gathered_idxk_va,
                                             const Cp4LayerKvTarget& kv_t, std::string*) -> bool {
                const uint32_t total_comp = round.round_tokens / kv_t.ratio;
                const uint32_t ci_base    = round.start_pos / kv_t.ratio;
                const auto* src_c = reinterpret_cast<const uint16_t*>(gathered_comp_va);
                const auto* src_i = reinterpret_cast<const uint16_t*>(gathered_idxk_va);
                for (uint32_t k = 0u; k < total_comp; ++k) {
                    const uint32_t ci = ci_base + k;
                    std::memcpy(reinterpret_cast<void*>(kv_t.compressed_kv_row_va(slot_id, ci)),
                                src_c + size_t(k) * d.kv_lora_rank,
                                size_t(d.kv_lora_rank) * 2u);
                    std::memcpy(reinterpret_cast<void*>(kv_t.index_key_row_va(slot_id, ci)),
                                src_i + size_t(k) * d.idx_head_dim,
                                size_t(d.idx_head_dim) * 2u);
                }
                return true;
            };

            ops.compute_window_tail = [&](uint32_t, uint32_t li, const Cp4RoundSpan& round,
                                          uint64_t x_res_va, uint64_t win_send_va, std::string*) -> bool {
                const auto& L = m.layers[li];
                const uint32_t tp = round.tp_per_rank;
                const uint32_t wt = std::min<uint32_t>(tp, std::max<uint32_t>(cfg.win_tail_rows, d.sliding_window));
                const auto* x_all = reinterpret_cast<const uint16_t*>(x_res_va);
                auto* dst = reinterpret_cast<uint16_t*>(win_send_va);
                for (uint32_t k = 0u; k < wt; ++k) {
                    const uint32_t idx = (tp - wt) + k;
                    std::vector<uint8_t> xf8(d.hidden_size);
                    float xs = 1.0f;
                    quantize_row_bf16_to_fp8_pot(x_all + size_t(idx) * d.hidden_size, d.hidden_size, xf8.data(), xs);
                    for (uint32_t j = 0u; j < d.kv_lora_rank; ++j) {
                        const uint32_t row = d.q_lora_rank + j;
                        dst[size_t(k) * d.kv_lora_rank + j] =
                            fp8_dot_bf16(xf8.data(), xs, L.qkv_a_f8.data() + size_t(row) * d.hidden_size, L.qkv_a_s[row], d.hidden_size);
                    }
                }
                return true;
            };

            ops.scatter_window_ring = [&](uint32_t, uint32_t, uint32_t slot_id, const Cp4RoundSpan& round,
                                          uint64_t win_recv_all_va, const Cp4LayerKvTarget& kv_t, std::string*) -> bool {
                // Scatter rank 3's final `wt` window rows directly into this rank's standard TP4 window ring!
                // (Wait: if ring_rows > wt, also copy prior ranks' tail rows so even a wider ring stays identical!)
                const uint32_t tp = round.tp_per_rank;
                const uint32_t wt = std::min<uint32_t>(tp, std::max<uint32_t>(cfg.win_tail_rows, d.sliding_window));
                const uint32_t end_pos = round.start_pos + round.round_tokens;
                const auto* recv_r3 = reinterpret_cast<const uint16_t*>(win_recv_all_va) +
                                      size_t(3u) * wt * d.kv_lora_rank;
                // Write the last `min(wt, kv_t.ring)` positions (covers full sliding_window + MTP ring!).
                const uint32_t keep = std::min<uint32_t>(wt, kv_t.ring);
                for (uint32_t k = 0u; k < keep; ++k) {
                    const uint32_t p = end_pos - keep + k;
                    std::memcpy(reinterpret_cast<void*>(kv_t.window_ring_row_va(slot_id, p)),
                                recv_r3 + size_t(wt - keep + k) * d.kv_lora_rank,
                                size_t(d.kv_lora_rank) * 2u);
                }
                return true;
            };

            ops.capture_mtp_tap = [&](uint32_t rk, uint32_t li, const Cp4RoundSpan& round,
                                      uint64_t x_res_va, std::string*) -> bool {
                if (rk != 3u) return true;
                const uint32_t ti = li - d.mtp_tap_layers[0];
                const uint32_t keep = std::min<uint32_t>(round.tp_per_rank, mtp_ring);
                rank_mtp_taps[rk][ti].resize(size_t(keep) * d.hidden_size);
                std::memcpy(rank_mtp_taps[rk][ti].data(),
                            reinterpret_cast<const uint16_t*>(x_res_va) + size_t(round.tp_per_rank - keep) * d.hidden_size,
                            size_t(keep) * d.hidden_size * 2u);
                return true;
            };

            ops.run_attn_64h_local = [&](uint32_t rk, uint32_t li, uint32_t slot_id, const Cp4RoundSpan& round,
                                         const Cp4LayerWeightView& cw, const Cp4LayerKvTarget& kv_t,
                                         uint64_t win_recv_all_va, uint64_t x_res_va, std::string*) -> bool {
                const auto& L = m.layers[li];
                const uint32_t tp       = round.tp_per_rank;
                const uint32_t my_start = round.rank_start_pos(rk);
                const uint32_t wt       = std::min<uint32_t>(tp, std::max<uint32_t>(cfg.win_tail_rows, d.sliding_window));
                const uint32_t prefix_n = std::min<uint32_t>(my_start, d.sliding_window);
                const uint32_t lin_base = my_start - prefix_n;

                // Build linear local window buffer [prefix_n (from rank-1 or prior ring) | tp local KV rows].
                std::vector<uint16_t> win_lin(size_t(prefix_n + tp) * d.kv_lora_rank, 0u);
                if (prefix_n > 0u) {
                    if (rk == 0u) {
                        // Read prior prefix from standard TP4 window ring before round.start_pos!
                        for (uint32_t k = 0u; k < prefix_n; ++k) {
                            const uint32_t p = lin_base + k;
                            std::memcpy(win_lin.data() + size_t(k) * d.kv_lora_rank,
                                        reinterpret_cast<const void*>(kv_t.window_ring_row_va(slot_id, p)),
                                        size_t(d.kv_lora_rank) * 2u);
                        }
                    } else {
                        // Read rank-1's trailing `prefix_n` window rows from AllGathered `win_recv_all_va`!
                        const auto* prev_r = reinterpret_cast<const uint16_t*>(win_recv_all_va) +
                                             size_t(rk - 1u) * wt * d.kv_lora_rank;
                        std::memcpy(win_lin.data(),
                                    prev_r + size_t(wt - prefix_n) * d.kv_lora_rank,
                                    size_t(prefix_n) * d.kv_lora_rank * 2u);
                    }
                }

                // Compute local KV rows for [0..tp) BEFORE mutating x_res
                auto* x_all = reinterpret_cast<uint16_t*>(x_res_va);
                for (uint32_t i = 0u; i < tp; ++i) {
                    std::vector<uint8_t> xf8(d.hidden_size);
                    float xs = 1.0f;
                    quantize_row_bf16_to_fp8_pot(x_all + size_t(i) * d.hidden_size, d.hidden_size, xf8.data(), xs);
                    for (uint32_t j = 0u; j < d.kv_lora_rank; ++j) {
                        const uint32_t row = d.q_lora_rank + j;
                        win_lin[size_t(prefix_n + i) * d.kv_lora_rank + j] =
                            fp8_dot_bf16(xf8.data(), xs, L.qkv_a_f8.data() + size_t(row) * d.hidden_size, L.qkv_a_s[row], d.hidden_size);
                    }
                }

                // Read ALL 4 gathered shards from `Cp4WeightBank` (sh==rk is zero-copy aliased!).
                const uint8_t* qb_f8[4]{};
                const float*   qb_s[4]{};
                const uint8_t* woa_f8[4]{};
                const float*   woa_s[4]{};
                const uint8_t* wob_f8[4]{};
                const float*   wob_s[4]{};
                for (uint32_t sh = 0u; sh < 4u; ++sh) {
                    qb_f8[sh]  = reinterpret_cast<const uint8_t*>(cw.qb_f8[sh]);
                    qb_s[sh]   = reinterpret_cast<const float*>(cw.qb_scale[sh]);
                    woa_f8[sh] = reinterpret_cast<const uint8_t*>(cw.wo_a_f8[sh]);
                    woa_s[sh]  = reinterpret_cast<const float*>(cw.wo_a_scale[sh]);
                    wob_f8[sh] = reinterpret_cast<const uint8_t*>(cw.wo_b_f8[sh]);
                    wob_s[sh]  = reinterpret_cast<const float*>(cw.wo_b_scale[sh]);
                }
                const auto* sink_all = reinterpret_cast<const float*>(cw.attn_sink_all_f32);

                // Run 100% rank-local 64-head causal attention (ZERO mixer_allreduce!).
                for (const Cp4SliceSpan& sl : round.slices) {
                    for (uint32_t r_off = 0u; r_off < sl.real_rows; ++r_off) {
                        const uint32_t idx = sl.local_offset + r_off;
                        run_single_token_layer_math(m, li, my_start + idx, slot_id,
                                                    qb_f8, qb_s, woa_f8, woa_s, wob_f8, wob_s,
                                                    sink_all, kv_t, win_lin.data(), lin_base,
                                                    x_all + size_t(idx) * d.hidden_size);
                    }
                }
                return true;
            };

            ops.run_ffn_prep_and_route = [&](uint32_t, uint32_t li, const Cp4RoundSpan& round,
                                             uint64_t x_res_va, uint64_t local_x_fp8_va, uint64_t local_xs_va,
                                             uint64_t local_topk_ids_va, uint64_t local_topk_w_va, std::string*) -> bool {
                const auto* x_all = reinterpret_cast<const uint16_t*>(x_res_va);
                auto* dst_f8 = reinterpret_cast<uint8_t*>(local_x_fp8_va);
                auto* dst_s  = reinterpret_cast<float*>(local_xs_va);
                auto* dst_id = reinterpret_cast<int32_t*>(local_topk_ids_va);
                auto* dst_w  = reinterpret_cast<float*>(local_topk_w_va);
                for (uint32_t i = 0u; i < round.tp_per_rank; ++i) {
                    const uint16_t* xt = x_all + size_t(i) * d.hidden_size;
                    quantize_row_bf16_to_fp8_pot(xt, d.hidden_size, dst_f8 + size_t(i) * d.hidden_size, dst_s[i]);
                    route_token_topk(m, li, xt, dst_id + size_t(i) * d.top_k, dst_w + size_t(i) * d.top_k);
                }
                return true;
            };

            ops.run_shared_expert_slices = [&](uint32_t, uint32_t li, const Cp4RoundSpan& round,
                                               uint32_t slice_beg, uint32_t slice_end, const Cp4LayerWeightView&,
                                               uint64_t local_x_fp8_va, uint64_t local_xs_va, uint64_t se_out_va,
                                               std::string*) -> bool {
                const auto* xf8 = reinterpret_cast<const uint8_t*>(local_x_fp8_va);
                const auto* xs  = reinterpret_cast<const float*>(local_xs_va);
                auto* se_dst    = reinterpret_cast<uint16_t*>(se_out_va);
                for (uint32_t sl = slice_beg; sl < slice_end && sl < round.slices.size(); ++sl) {
                    const auto& sp = round.slices[sl];
                    for (uint32_t r_off = 0u; r_off < sp.real_rows; ++r_off) {
                        const uint32_t i = sp.local_offset + r_off;
                        run_shared_expert_token(m, li, xf8 + size_t(i) * d.hidden_size, xs[i],
                                                se_dst + size_t(i) * d.hidden_size);
                    }
                }
                return true;
            };

            ops.run_global_moe_local_experts = [&](uint32_t rk, uint32_t li, const Cp4RoundSpan& round,
                                                   uint64_t all_x_fp8_va, uint64_t all_xs_va,
                                                   uint64_t all_topk_ids_va, uint64_t all_topk_w_va,
                                                   uint64_t moe_all_bf16_va, std::string*) -> bool {
                const auto* xf8  = reinterpret_cast<const uint8_t*>(all_x_fp8_va);
                const auto* xs   = reinterpret_cast<const float*>(all_xs_va);
                const auto* tids = reinterpret_cast<const int32_t*>(all_topk_ids_va);
                const auto* tw   = reinterpret_cast<const float*>(all_topk_w_va);
                auto* dst        = reinterpret_cast<uint16_t*>(moe_all_bf16_va);
                for (uint32_t g = 0u; g < round.round_tokens; ++g) {
                    run_rank_routed_moe_token(m, li, rk, xf8 + size_t(g) * d.hidden_size, xs[g],
                                              tids + size_t(g) * d.top_k, tw + size_t(g) * d.top_k,
                                              dst + size_t(g) * d.hidden_size);
                }
                return true;
            };

            ops.run_ffn_combine_post = [&](uint32_t, uint32_t, const Cp4RoundSpan& round,
                                           uint64_t moe_local_bf16_va, uint64_t se_out_va, uint64_t x_res_va,
                                           std::string*) -> bool {
                const auto* moe = reinterpret_cast<const uint16_t*>(moe_local_bf16_va);
                const auto* se  = reinterpret_cast<const uint16_t*>(se_out_va);
                auto* x         = reinterpret_cast<uint16_t*>(x_res_va);
                const size_t n  = size_t(round.tp_per_rank) * d.hidden_size;
                for (size_t i = 0u; i < n; ++i) {
                    x[i] = f32_to_bf16_rne(bf16_to_f32(x[i]) + bf16_to_f32(moe[i]) + bf16_to_f32(se[i]));
                }
                return true;
            };

            ops.run_final_lm_head = [&](uint32_t rk, const Cp4RoundSpan&, uint64_t last_token_x_va,
                                        std::string*) -> bool {
                const auto* lx = reinterpret_cast<const uint16_t*>(last_token_x_va);
                const uint32_t v_sh = d.vocab_size / 4u;
                rank_logits_shard[rk].resize(v_sh);
                for (uint32_t v = 0u; v < v_sh; ++v) {
                    float acc = 0.0f;
                    for (uint32_t h = 0u; h < d.hidden_size; ++h) {
                        acc += bf16_to_f32(lx[h]) * m.lm_head_w[rk][size_t(v) * d.hidden_size + h];
                    }
                    rank_logits_shard[rk][v] = acc;
                }
                return true;
            };

            // TP4 fallback subrange callback (handles optional odd lead & <256 trailing tail!).
            std::vector<uint16_t> tp4_lead_x, tp4_tail_x;
            auto tp4_subrange = [&](uint32_t s_idx, uint32_t cnt, std::string*) -> bool {
                const bool is_tail = (s_idx + cnt == n_tokens);
                std::vector<float> full_logits;
                std::vector<uint16_t>& dst_x = is_tail ? tp4_tail_x : tp4_lead_x;
                run_sequential_tp4_subrange(m, rows.data() + s_idx, cnt, rank_kv[r], dst_x,
                                            is_tail ? &full_logits : nullptr, nullptr, mtp_ring);
                if (is_tail) {
                    const uint32_t v_sh = d.vocab_size / 4u;
                    rank_logits_shard[r].assign(full_logits.begin() + size_t(r) * v_sh,
                                                full_logits.begin() + size_t(r + 1u) * v_sh);
                }
                return true;
            };

            rank_status[r] = eng.try_run(rows.data(), rows.size(), /*mtp=*/true, max_pos,
                                         rank_kv[r].targets, ops, coll, tp4_subrange, &rank_err[r]);
            rank_stats[r] = eng.stats();

            // Copy rank r's final CP4 hidden output for bit-exact verification.
            const uint32_t tp = expected_cp4 / 4u;
            rank_x_out[r].resize(size_t(tp) * d.hidden_size);
            std::memcpy(rank_x_out[r].data(),
                        reinterpret_cast<const void*>(eng.workspace().x_res_va),
                        size_t(tp) * d.hidden_size * 2u);
            if (!tp4_tail_x.empty() && r == 3u) {
                rank_x_out[r].insert(rank_x_out[r].end(), tp4_tail_x.begin(), tp4_tail_x.end());
            }
            if (!tp4_lead_x.empty() && r == 0u) {
                rank_x_out[r].insert(rank_x_out[r].begin(), tp4_lead_x.begin(), tp4_lead_x.end());
            }

            eng.shutdown(&alloc);
        });
    }
    for (auto& t : thrs) t.join();

    // Verify all 4 ranks succeeded with zero HBM leaks!
    CHECK(live_allocs.load() == 0, "0 HBM slabs leaked after shutdown");
    for (uint32_t r = 0u; r < 4u; ++r) {
        if (rank_status[r] != Cp4RunStatus::kHandled) {
            std::fprintf(stderr, "  rank %u err: %s\n", r, rank_err[r].c_str());
        }
        CHECK(rank_status[r] == Cp4RunStatus::kHandled, "all 4 ranks must complete CP4 cleanly");
        CHECK(rank_stats[r].tp4_lead_tokens == expected_lead, "lead token count matches");
        CHECK(rank_stats[r].cp4_tokens_processed == expected_cp4, "CP4 token count matches");
        CHECK(rank_stats[r].tp4_tail_tokens == expected_tail, "tail token count matches");
    }

    // 1. Reassemble hidden outputs across the 4 ranks and verify 0-ULP BIT-EXACT vs single-rank reference!
    std::vector<uint16_t> cp4_full_x;
    cp4_full_x.reserve(ref.final_x_bf16.size());
    for (uint32_t r = 0u; r < 4u; ++r) {
        cp4_full_x.insert(cp4_full_x.end(), rank_x_out[r].begin(), rank_x_out[r].end());
    }
    CHECK(cp4_full_x.size() == ref.final_x_bf16.size(), "reassembled hidden state size matches reference");
    size_t x_bit_diffs = 0u;
    for (size_t i = 0u; i < cp4_full_x.size(); ++i) {
        if (cp4_full_x[i] != ref.final_x_bf16[i]) ++x_bit_diffs;
    }
    CHECK(x_bit_diffs == 0u, "CP4 hidden states must be 0-ULP BIT-EXACT vs single-rank reference");

    // 2. Verify EVERY rank's standard TP4 KV pool (compressed blocks + trailing window ring) & index key pool
    //    are 0-ULP BIT-EXACT against BOTH each other AND single-rank reference!
    const uint32_t end_pos = static_cast<uint32_t>(start_pos) + static_cast<uint32_t>(n_tokens);
    for (uint32_t r = 0u; r < 4u; ++r) {
        for (uint32_t li = 0u; li < d.num_layers; ++li) {
            // Check trailing `sliding_window` rows in standard TP4 window ring (exact decode read set!).
            const uint32_t w_beg = (end_pos > d.sliding_window) ? (end_pos - d.sliding_window) : 0u;
            for (uint32_t p = w_beg; p < end_pos; ++p) {
                const auto* got = reinterpret_cast<const uint16_t*>(rank_kv[r].targets[li].window_ring_row_va(0u, p));
                const auto* exp = reinterpret_cast<const uint16_t*>(ref.kv_state.targets[li].window_ring_row_va(0u, p));
                CHECK(std::memcmp(got, exp, size_t(d.kv_lora_rank) * 2u) == 0,
                      "window ring row must be 0-ULP bit-identical on every rank");
            }
            // Check ALL compressed KV blocks (both permuted L2 & contiguous L3!) & ALL index key rows!
            if (d.is_kv_source(li)) {
                const uint32_t ratio = rank_kv[r].targets[li].ratio;
                const uint32_t n_comp = end_pos / ratio;
                for (uint32_t ci = 0u; ci < n_comp; ++ci) {
                    const auto* got_c = reinterpret_cast<const uint16_t*>(rank_kv[r].targets[li].compressed_kv_row_va(0u, ci));
                    const auto* exp_c = reinterpret_cast<const uint16_t*>(ref.kv_state.targets[li].compressed_kv_row_va(0u, ci));
                    CHECK(std::memcmp(got_c, exp_c, size_t(d.kv_lora_rank) * 2u) == 0,
                          "compressed KV row in TP4 paged pool must be 0-ULP bit-identical on every rank");

                    const auto* got_i = reinterpret_cast<const uint16_t*>(rank_kv[r].targets[li].index_key_row_va(0u, ci));
                    const auto* exp_i = reinterpret_cast<const uint16_t*>(ref.kv_state.targets[li].index_key_row_va(0u, ci));
                    CHECK(std::memcmp(got_i, exp_i, size_t(d.idx_head_dim) * 2u) == 0,
                          "indexer key row in TP4 pool must be 0-ULP bit-identical on every rank");
                }
                if (ratio == 2u) {
                    CHECK(rank_kv[r].kv_states[li] == ref.kv_state.kv_states[li],
                          "ratio-2 compressor kv_state must be bit-identical on every rank");
                    CHECK(rank_kv[r].sc_states[li] == ref.kv_state.sc_states[li],
                          "ratio-2 compressor score_state must be bit-identical on every rank");
                }
            }
        }
    }

    // 3. Verify final-token vocab-sharded logits & argmax are 0-ULP BIT-EXACT!
    std::vector<float> cp4_logits;
    for (uint32_t r = 0u; r < 4u; ++r) {
        cp4_logits.insert(cp4_logits.end(), rank_logits_shard[r].begin(), rank_logits_shard[r].end());
    }
    CHECK(cp4_logits.size() == ref.last_logits.size(), "vocab logits size matches");
    for (size_t v = 0u; v < cp4_logits.size(); ++v) {
        uint32_t a = 0u, b = 0u;
        std::memcpy(&a, &cp4_logits[v], 4u);
        std::memcpy(&b, &ref.last_logits[v], 4u);
        CHECK(a == b, "final-token logits must be 0-ULP BIT-EXACT");
    }

    // 4. When exact CP4 (no tail), verify trailing MTP hidden taps on rank 3 are 0-ULP BIT-EXACT!
    if (expected_tail == 0u) {
        for (uint32_t ti = 0u; ti < 3u; ++ti) {
            CHECK(rank_mtp_taps[3][ti] == ref.mtp_taps[ti], "trailing MTP hidden taps must be 0-ULP BIT-EXACT");
        }
    }

    std::printf("  [PARITY %s] N=%zu (lead=%u, cp4=%u, tail=%u): x_diffs=0, kv_pool=BIT-EXACT, idx_pool=BIT-EXACT, logits=BIT-EXACT!\n",
                label, n_tokens, expected_lead, expected_cp4, expected_tail);
}

void test_cp4_4rank_exact_multiple_bit_exact() {
    run_cp4_vs_ref_parity_case("EXACT_256", /*start_pos=*/0, /*n_tokens=*/256u,
                               /*lead=*/0u, /*cp4=*/256u, /*tail=*/0u);
}

void test_cp4_plus_tp4_remainder_handoff_bit_exact() {
    // Mirrors PF_8K 8,236 = 8,192 CP4 + 44 TP4 tail!
    run_cp4_vs_ref_parity_case("CP4_256_PLUS_44_TAIL", /*start_pos=*/0, /*n_tokens=*/300u,
                               /*lead=*/0u, /*cp4=*/256u, /*tail=*/44u);
}

void test_cp4_odd_prefix_lead_plus_tail_bit_exact() {
    // Mirrors prefix-cache hit ending on odd position + CP4 + trailing TP4 tail!
    run_cp4_vs_ref_parity_case("ODD_START_1_LEAD_256_CP4_44_TAIL", /*start_pos=*/1, /*n_tokens=*/301u,
                               /*lead=*/1u, /*cp4=*/256u, /*tail=*/44u);
}

// Exercises the `make_roce_cp4_collectives` template adapter end-to-end across 4 threads
// (matching `banz::RoceOrShmCollective`'s `rdma_write_striped`, `roce_peer_rx_va`, `rx_slot_bytes`).
void test_roce_collective_adapter_4rank() {
    constexpr size_t kSlotBytes = 256u; // Small slot to force multi-chunk ReduceScatter!
    struct MockRoce {
        size_t slot_bytes = 256u;
        std::array<std::array<std::vector<uint8_t>, 4>, 4> rx_slots;
        std::atomic<uint64_t> rdma_writes{0ULL};

        explicit MockRoce(size_t sb) : slot_bytes(sb) {
            for (auto& row : rx_slots) {
                for (auto& buf : row) buf.assign(slot_bytes, 0u);
            }
        }
        size_t rx_slot_bytes() const noexcept { return slot_bytes; }
        uint64_t roce_peer_rx_va(uint32_t dst_rank, uint32_t src_rank) const noexcept {
            return reinterpret_cast<uint64_t>(rx_slots[dst_rank][src_rank].data());
        }
        bool rdma_write_striped(uint32_t, uint32_t, uint64_t src_va, uint64_t dst_va,
                                uint32_t bytes, uint16_t, double, std::string*) {
            std::memcpy(reinterpret_cast<void*>(dst_va), reinterpret_cast<const void*>(src_va), bytes);
            rdma_writes.fetch_add(1ULL, std::memory_order_relaxed);
            return true;
        }
    };

    MockRoce roce(kSlotBytes);
    Cp4MeshSync mesh(4u);
    auto local_copy = [](uint32_t, uint64_t dst_va, uint64_t src_va, uint64_t bytes, std::string*) -> bool {
        std::memcpy(reinterpret_cast<void*>(dst_va), reinterpret_cast<const void*>(src_va), static_cast<size_t>(bytes));
        return true;
    };
    auto reduce4 = [](uint32_t, const std::array<uint64_t, 4>& slots, uint64_t dst_va, size_t elems, std::string*) -> bool {
        auto* dst = reinterpret_cast<uint16_t*>(dst_va);
        const auto* s0 = reinterpret_cast<const uint16_t*>(slots[0]);
        const auto* s1 = reinterpret_cast<const uint16_t*>(slots[1]);
        const auto* s2 = reinterpret_cast<const uint16_t*>(slots[2]);
        const auto* s3 = reinterpret_cast<const uint16_t*>(slots[3]);
        for (size_t i = 0u; i < elems; ++i) dst[i] = canonical_sum4_bf16(s0[i], s1[i], s2[i], s3[i]);
        return true;
    };
    Cp4CollectiveOps coll = make_roce_cp4_collectives(roce, mesh, local_copy, reduce4);

    constexpr size_t kElemsPerRank = 300u; // 600 B > 256 B rx_slot_bytes -> 3 chunks!
    std::array<std::vector<uint16_t>, 4> rs_in, rs_out, ag_in, ag_out, bcast_out;
    std::array<bool, 4> ok{};
    for (uint32_t r = 0u; r < 4u; ++r) {
        rs_in[r].resize(4u * kElemsPerRank);
        rs_out[r].assign(kElemsPerRank, 0u);
        ag_in[r].resize(64u);
        ag_out[r].assign(4u * 64u, 0u);
        bcast_out[r].assign(32u, 0u);
        for (size_t i = 0u; i < rs_in[r].size(); ++i) {
            rs_in[r][i] = f32_to_bf16_rne(static_cast<float>(r + 1u) * 0.125f + static_cast<float>(i % 17u) * 0.0625f);
        }
        for (size_t i = 0u; i < 64u; ++i) {
            ag_in[r][i] = static_cast<uint16_t>(r * 1000u + i);
        }
    }

    std::array<std::thread, 4> thrs;
    for (uint32_t r = 0u; r < 4u; ++r) {
        thrs[r] = std::thread([&, r]() {
            std::string err;
            bool good = coll.allgather_contiguous(r, reinterpret_cast<uint64_t>(ag_in[r].data()),
                                                  reinterpret_cast<uint64_t>(ag_out[r].data()),
                                                  ag_in[r].size() * 2u, &err);
            good = good && coll.reduce_scatter_bf16(r, reinterpret_cast<uint64_t>(rs_in[r].data()),
                                                    reinterpret_cast<uint64_t>(rs_out[r].data()),
                                                    kElemsPerRank, &err);
            good = good && coll.broadcast_bytes(r, 3u, reinterpret_cast<uint64_t>(ag_in[r].data()),
                                                reinterpret_cast<uint64_t>(bcast_out[r].data()), 32u * 2u, &err);
            ok[r] = good;
        });
    }
    for (auto& t : thrs) t.join();

    for (uint32_t r = 0u; r < 4u; ++r) {
        CHECK(ok[r], "RoCE adapter collectives must succeed on all 4 ranks");
        for (uint32_t src = 0u; src < 4u; ++src) {
            for (size_t i = 0u; i < 64u; ++i) {
                CHECK(ag_out[r][size_t(src) * 64u + i] == static_cast<uint16_t>(src * 1000u + i),
                      "allgather_contiguous matches source shard");
            }
        }
        for (size_t i = 0u; i < kElemsPerRank; ++i) {
            const size_t idx = size_t(r) * kElemsPerRank + i;
            const uint16_t exp = canonical_sum4_bf16(rs_in[0][idx], rs_in[1][idx], rs_in[2][idx], rs_in[3][idx]);
            CHECK(rs_out[r][i] == exp, "multi-chunk reduce_scatter_bf16 is 0-ULP bit-exact");
        }
        for (size_t i = 0u; i < 32u; ++i) {
            CHECK(bcast_out[r][i] == static_cast<uint16_t>(3000u + i), "broadcast_bytes from root=3 matches");
        }
    }
    CHECK(roce.rdma_writes.load() > 0ULL, "adapter exercised rdma_write_striped");
}

// ============================================================================
// Indexer score plan of the first two index-source layers (L2, L8) at 8K, all 4 ranks
// ============================================================================

void set_cp4_env(const char* name, const char* value) {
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

// The 8K round's score launch as the session binds it: rank r holds positions [r * 2048, (r + 1) * 2048).
Cp4IndexScoreInputs score_inputs_8k(const Cp4ModelDims& d, uint32_t li, uint32_t rank, uint32_t full_slots,
                                    uint64_t pool_va) {
    Cp4IndexScoreInputs in{};
    in.pos_beg           = rank * 2048u;
    in.tp_per_rank       = 2048u;
    in.bucket_rows       = 2048u;
    in.ratio             = d.compress_ratio(li);
    in.use_cand          = false; // L2 and L8 sit ahead of the candidate source (L20)
    in.cand_blocks       = 2048u;
    in.full_slots        = full_slots;
    in.pool_base_va      = pool_va;
    in.pool_cap_bytes    = uint64_t(kCp4WorldSize) * 2048u * d.hidden_size * sizeof(float);
    in.key_rows_per_slot = (8192u / d.kv_block_tokens) * (d.kv_block_tokens / in.ratio); // 64 blocks of 64 rows
    return in;
}

void test_index_score_plan_l2_l8_all_ranks() {
    const Cp4ModelDims d{};
    CHECK(d.is_index_source(2u) && d.is_index_source(8u) && d.is_kv_source(2u) && d.is_kv_source(8u) &&
              d.compress_ratio(2u) == 2u && d.compress_ratio(8u) == 2u && d.kv_pool_index(2u) == 0 &&
              d.kv_pool_index(8u) == 1,
          "L2 and L8 are both ratio 2 KV and index sources, on KV pools 0 and 1");

    const uint64_t pool_va     = 0x0000100300000000ULL;
    const uint32_t want_comp[] = {1024u, 2048u, 3072u, 4096u};
    const uint32_t want_sact[] = {1024u, 2048u, 4096u, 4096u};
    for (uint32_t li : {2u, 8u}) {
        for (uint32_t rank = 0u; rank < kCp4WorldSize; ++rank) {
            const Cp4IndexScorePlan p = plan_cp4_index_scores(score_inputs_8k(d, li, rank, 4096u, pool_va));
            CHECK(p.ok, p.why.c_str());
            CHECK(p.max_comp == want_comp[rank] && p.need_slots == want_comp[rank] && p.s_act == want_sact[rank],
                  "a rank's score slots are its causal reach at ratio 2, rounded up to 128 * 2^k");
            const uint64_t plane = uint64_t(want_sact[rank]) * 2048u * 2u;
            CHECK(p.shard_bytes == plane && p.slot_va[0] == pool_va && p.slot_va[1] == pool_va + plane &&
                      p.slot_va[2] == pool_va + 2u * plane && p.slot_va[3] == pool_va + 3u * plane,
                  "the 4 head-shard score planes [s_act, 2048] BF16 sit back to back in the scratch pool");
            CHECK(p.slot_va[3] + plane <= pool_va + score_inputs_8k(d, li, rank, 4096u, pool_va).pool_cap_bytes,
                  "the last plane ends inside the pool");
            CHECK(p.grid0 == want_sact[rank] / 128u && p.grid1 == 2048u && p.box0 == p.grid0 && p.box1 == 86u,
                  "index space {S / 128, R}: 24 row boxes of 86 rows, every tile of a row in one box");
        }
    }
    // Ranks 2 and 3 launch d6 = (4096, 2048) on both layers: the plan is the same, byte for byte.
    for (uint32_t rank : {2u, 3u}) {
        const Cp4IndexScorePlan l2 = plan_cp4_index_scores(score_inputs_8k(d, 2u, rank, 4096u, pool_va));
        const Cp4IndexScorePlan l8 = plan_cp4_index_scores(score_inputs_8k(d, 8u, rank, 4096u, pool_va));
        CHECK(l2.ok && l8.ok && l2.s_act == 4096u && l8.s_act == l2.s_act && l8.slot_va == l2.slot_va &&
                  l8.shard_bytes == l2.shard_bytes && l8.grid0 == 32u && l8.box0 == l2.box0 && l8.box1 == l2.box1,
              "L8's s_act = 4096 score launch must be planned exactly as L2's");
    }

    // A larger compiled reach (longer context) keeps the trimmed plan; a candidate layer scores its blocks.
    const Cp4IndexScorePlan wide = plan_cp4_index_scores(score_inputs_8k(d, 8u, 3u, 65536u, pool_va));
    CHECK(wide.ok && wide.s_act == 4096u, "a 131K-context bucket still launches only the 4096 slots the rank reaches");
    Cp4IndexScoreInputs cand = score_inputs_8k(d, 8u, 3u, 16384u, pool_va);
    cand.use_cand            = true;
    cand.cand_blocks         = 256u;
    const Cp4IndexScorePlan cp = plan_cp4_index_scores(cand);
    CHECK(cp.ok && cp.need_slots == 2048u && cp.s_act == 2048u, "candidates cap the slots at 8 * blocks");

    // Refusals: never a silent clamp the kernel would answer by skipping rows.
    Cp4IndexScoreInputs bad = score_inputs_8k(d, 8u, 3u, 2048u, pool_va);
    CHECK(!plan_cp4_index_scores(bad).ok && plan_cp4_index_scores(bad).why.find("score slots") != std::string::npos,
          "a reach past the bucket's compiled slots must be refused");
    bad                   = score_inputs_8k(d, 8u, 3u, 4096u, pool_va);
    bad.key_rows_per_slot = 2048u;
    CHECK(!plan_cp4_index_scores(bad).ok && plan_cp4_index_scores(bad).why.find("key pool") != std::string::npos,
          "a reach past the index key pool must be refused");
    bad                = score_inputs_8k(d, 8u, 3u, 4096u, pool_va);
    bad.pool_cap_bytes = 4ULL * 4096u * 2048u * 2u - 1u;
    CHECK(!plan_cp4_index_scores(bad).ok && plan_cp4_index_scores(bad).why.find("scratch pool") != std::string::npos,
          "4 planes one byte over the pool must be refused");
    bad            = score_inputs_8k(d, 8u, 3u, 4000u, pool_va);
    CHECK(!plan_cp4_index_scores(bad).ok, "score slots off the 128 grid must be refused");
    bad             = score_inputs_8k(d, 8u, 3u, 4096u, pool_va);
    bad.bucket_rows = 1024u;
    CHECK(!plan_cp4_index_scores(bad).ok, "a bucket smaller than the rank's rows must be refused");

    // The pools the plan's rows are scattered into: L8's index keys and compressed KV land at the row's own VA.
    Cp4LayerKvTarget kv{};
    kv.ratio               = 2u;
    kv.kv_block_tokens     = d.kv_block_tokens;
    kv.pool_rows_per_slot  = 8192u;
    kv.pool_va             = 0x0000100400000000ULL;
    kv.idx_keys_va         = 0x0000100500000000ULL;
    kv.idx_blocks_per_slot = 64u;
    kv.write_block_table.resize(64u);
    for (uint32_t b = 0u; b < 64u; ++b) kv.write_block_table[b] = static_cast<int32_t>(200u + b);
    CHECK(kv.index_key_row_va(0u, 4095u) == kv.idx_keys_va + 4095ULL * 128u * 2u &&
              kv.index_key_row_va(1u, 0u) == kv.idx_keys_va + 4096ULL * 128u * 2u,
          "index key row ci of a slot sits at ci rows of 128 BF16 into that slot's 64 x 64 row pool");
    CHECK(kv.compressed_kv_row_va(0u, 4095u) == kv.pool_va + ((200ULL + 63u) * 64u + 63u) * 512u * 2u &&
              kv.compressed_kv_row_va(0u, 4096u) == 0ULL,
          "compressed row 4095 is the last row of logical block 63; row 4096 has no block");

    // Trace controls: off by default, one layer at a time, and no chain change unless the split is asked for.
    CHECK(cp4_trace_layer_parse(nullptr) == -1 && cp4_trace_layer_parse("") == -1 && cp4_trace_layer_parse("x8") == -1 &&
              cp4_trace_layer_parse("8") == 8 && cp4_trace_layer_parse("2") == 2 && cp4_trace_layer_parse("8x") == -1,
          "BANZ_DSV41_CP4_TRACE_LAYER names one layer, anything else traces none");
    set_cp4_env("BANZ_DSV41_CP4_TRACE_LAYER", nullptr);
    set_cp4_env("BANZ_DSV41_CP4_TRACE_SPLIT", nullptr);
    CHECK(cp4_trace_layer() == -1 && !cp4_trace_split_on(), "no layer is traced or split by default (L8 included)");
    set_cp4_env("BANZ_DSV41_CP4_TRACE_LAYER", "8");
    set_cp4_env("BANZ_DSV41_CP4_TRACE_SPLIT", "1");
    CHECK(cp4_trace_layer() == 8 && cp4_trace_split_on(), "the trace layer and the split are opt-in");
    set_cp4_env("BANZ_DSV41_CP4_TRACE_LAYER", nullptr);
    set_cp4_env("BANZ_DSV41_CP4_TRACE_SPLIT", nullptr);
}

// ============================================================================
// Routed expert unpack overlapped with the MME (`BANZ_DSV41_CP4_OVERLAP_UNPACK`)
// ============================================================================

// One launch of a projection phase as the chain compiler orders it.
struct PhaseOp {
    bool     is_mme     = false;
    bool     same_group = false; // `kChainOpSameGroupAsPrev`: waits its group's entry snapshot
    Cp4Wait  wait       = Cp4Wait::kNone;
    uint32_t expert     = 0u;
    double   start      = 0.0, end = 0.0;
};

// The phase's op list for `n` experts of `mme_groups` barrier groups each (a multi-chunk expert has several).
std::vector<PhaseOp> build_phase(uint32_t n, bool overlapped, uint32_t mme_groups) {
    std::vector<PhaseOp> ops;
    ops.push_back(PhaseOp{false, false, Cp4Wait::kNone, UINT32_MAX}); // The gather ahead of the phase
    cp4_emit_expert_phase(
        n, overlapped,
        [&](uint32_t g, Cp4UnpackBarrier b) { ops.push_back(PhaseOp{false, b.same_group, b.wait, g}); },
        [&](uint32_t g) { ops.push_back(PhaseOp{true, false, Cp4Wait::kTpc, g}); },
        [&](uint32_t g) {
            for (uint32_t c = 1u; c < mme_groups; ++c) ops.push_back(PhaseOp{true, false, Cp4Wait::kMme, g});
        });
    return ops;
}

// Runs the list under the chain compiler's rules: an engine group runs its launches in list order, and a
// launch waits every earlier launch of the kind it names, counted at its barrier group's entry (the launch
// itself, or the nearest launch ahead of it that is not a same-group sibling).
double run_phase(std::vector<PhaseOp>& ops, double unpack_t, double mme_t) {
    double free_tpc = 0.0, free_mme = 0.0;
    size_t entry    = 0u;
    for (size_t i = 0u; i < ops.size(); ++i) {
        PhaseOp& op = ops[i];
        if (!op.same_group) entry = i;
        double ready = 0.0;
        for (size_t j = 0u; j < entry; ++j) {
            const bool named = (op.wait == Cp4Wait::kTpc && !ops[j].is_mme) || (op.wait == Cp4Wait::kMme && ops[j].is_mme);
            if (named) ready = std::max(ready, ops[j].end);
        }
        double& free_at = op.is_mme ? free_mme : free_tpc;
        op.start        = std::max(ready, free_at);
        op.end          = op.start + (op.is_mme ? mme_t : unpack_t);
        free_at         = op.end;
    }
    return std::max(free_tpc, free_mme);
}

// No GEMM may start before its expert's unpack ended, and no unpack may rewrite a slot before the last GEMM
// of the expert that used the slot before it ended.
bool phase_is_safe(const std::vector<PhaseOp>& ops, uint32_t n, uint32_t slots) {
    std::vector<double> unpack_start(n, -1.0), unpack_end(n, -1.0), mme_first(n, 1e300), mme_last(n, -1.0);
    for (const PhaseOp& op : ops) {
        if (op.expert == UINT32_MAX) continue;
        if (op.is_mme) {
            mme_first[op.expert] = std::min(mme_first[op.expert], op.start);
            mme_last[op.expert]  = std::max(mme_last[op.expert], op.end);
        } else {
            unpack_start[op.expert] = op.start;
            unpack_end[op.expert]   = op.end;
        }
    }
    for (uint32_t g = 0u; g < n; ++g) {
        if (unpack_end[g] < 0.0 || mme_last[g] < 0.0 || mme_first[g] < unpack_end[g]) return false;
        if (g >= slots && unpack_start[g] < mme_last[g - slots]) return false;
    }
    return true;
}

void test_overlapped_expert_unpack_schedule() {
    set_cp4_env("BANZ_DSV41_CP4_OVERLAP_UNPACK", nullptr);
    CHECK(cp4_overlap_unpack_on(), "the overlapped unpack must default ON");
    set_cp4_env("BANZ_DSV41_CP4_OVERLAP_UNPACK", "0");
    CHECK(!cp4_overlap_unpack_on(), "BANZ_DSV41_CP4_OVERLAP_UNPACK=0 must restore the serial order");
    set_cp4_env("BANZ_DSV41_CP4_OVERLAP_UNPACK", nullptr);
    CHECK(cp4_unpack_overlaps(true, 2u) && cp4_unpack_overlaps(true, 4u) && !cp4_unpack_overlaps(true, 1u) &&
              !cp4_unpack_overlaps(false, 4u),
          "the unpack only runs under the MME when experts alternate between at least 2 SRAM slots");

    // The serial order is the launch order before the flag existed: U(g) waits the MME for every g > 0.
    std::vector<PhaseOp> serial = build_phase(4u, false, 1u);
    CHECK(serial.size() == 9u && !serial[1].is_mme && serial[1].wait == Cp4Wait::kTpc && serial[2].is_mme &&
              !serial[3].is_mme && serial[3].wait == Cp4Wait::kMme && !serial[3].same_group,
          "serial: gather, U0 (waits TPC), M0, U1 (waits MME), M1, ...");
    // Overlapped: U(g + 1) rides in M(g)'s barrier group and waits the MME ops ahead of that group.
    std::vector<PhaseOp> over = build_phase(4u, true, 1u);
    CHECK(over.size() == 9u && !over[1].is_mme && over[1].expert == 0u && over[2].is_mme && over[2].expert == 0u &&
              !over[3].is_mme && over[3].expert == 1u && over[3].same_group && over[3].wait == Cp4Wait::kMme &&
              over[4].is_mme && over[4].expert == 1u && over[4].wait == Cp4Wait::kTpc && over.back().is_mme,
          "overlapped: gather, U0, M0, U1 (sibling of M0), M1, U2 (sibling of M1), ...");

    // 96 routed experts, unpack and GEMM of equal length: the serial phase takes their sum per expert, the
    // overlapped phase their maximum. Safe on 2 slots (up pair, plain down) and 4 (quad down), one or two
    // GEMM barrier groups an expert, and whichever of the two is the longer.
    struct Case { uint32_t slots, groups; double unpack_t, mme_t; };
    const Case cases[] = {{2u, 1u, 1.0, 1.0}, {2u, 1u, 1.0, 0.4}, {2u, 1u, 0.4, 1.0},
                          {2u, 2u, 1.0, 0.6}, {4u, 1u, 1.0, 1.0}, {4u, 3u, 0.3, 0.5}};
    for (const Case& c : cases) {
        std::vector<PhaseOp> s = build_phase(96u, false, c.groups);
        std::vector<PhaseOp> o = build_phase(96u, true, c.groups);
        const double t_serial  = run_phase(s, c.unpack_t, c.mme_t);
        const double t_over    = run_phase(o, c.unpack_t, c.mme_t);
        CHECK(phase_is_safe(s, 96u, 1u), "the serial order must be safe even on a single SRAM slot");
        CHECK(phase_is_safe(o, 96u, c.slots), "no overlapped unpack may rewrite a slot a pending GEMM still reads");
        const double per_expert = std::max(c.unpack_t, c.mme_t * c.groups);
        CHECK(t_over <= 1.0 + 96.0 * per_expert + c.unpack_t + c.mme_t * c.groups &&
                  t_serial >= 96.0 * (c.unpack_t + c.mme_t * c.groups) && t_over < t_serial,
              "the overlapped phase must cost about the longer of unpack and GEMM per expert, not their sum");
    }
    std::vector<PhaseOp> eq = build_phase(96u, true, 1u);
    CHECK(std::abs(run_phase(eq, 1.0, 1.0) - 98.0) < 1e-9, "96 experts at 1 + 1: gather, then 97 units (serial: 193)");

    // One slot can never overlap: the session then asks for the serial order, which stays safe.
    std::vector<PhaseOp> one = build_phase(8u, cp4_unpack_overlaps(true, 1u), 1u);
    run_phase(one, 1.0, 1.0);
    CHECK(phase_is_safe(one, 8u, 1u), "a single-slot phase must fall back to the serial order");
    std::vector<PhaseOp> wrong = build_phase(8u, true, 1u);
    run_phase(wrong, 1.0, 1.0);
    CHECK(!phase_is_safe(wrong, 8u, 1u), "the overlapped order on one slot is exactly what the slot guard rules out");
}

} // namespace

int main() {
    RUN_TEST(test_env_defaults_and_config);
    RUN_TEST(test_shard_partitioning_exact_lengths);
    RUN_TEST(test_hbm_budget_and_fail_closed);
    RUN_TEST(test_cp4_4rank_exact_multiple_bit_exact);
    RUN_TEST(test_cp4_plus_tp4_remainder_handoff_bit_exact);
    RUN_TEST(test_cp4_odd_prefix_lead_plus_tail_bit_exact);
    RUN_TEST(test_roce_collective_adapter_4rank);
    RUN_TEST(test_index_score_plan_l2_l8_all_ranks);
    RUN_TEST(test_overlapped_expert_unpack_schedule);

    std::printf("\n=== test_dsv41_cp4_prefill: %d passed, %d failed ===\n", g_passed, g_failed);
    return (g_failed == 0) ? 0 : 1;
}
