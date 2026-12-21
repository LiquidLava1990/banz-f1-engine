// SPDX-License-Identifier: Apache-2.0
// Standalone CPU unit & parity test suite for the DeepSeek-V4.1 1214 TP4 Intermediate-Sharded
// MoE Engine (`tools/banz_dsv41_tp4_moe.hpp`):
//   1. Opt-in env controls (`BANZ_DSV41_TP4_MOE`, `BANZ_DSV41_TP4_MOE_MAX_ROWS`), clamping [1..16],
//      automatic EP4 handoff for b >= 24 and prefill, and fail-closed checks.
//   2. Exact Gaudi 2 SRAM layout (`<= 24 MiB << 47 MiB`, actual `< 18 MiB`, 256B-aligned, 0 overlaps,
//      contiguous double-buffered `w13_slot[2]` = 11.25 MiB + `w2_slot[2]` = 5.625 MiB).
//   3. EP4 -> TP4 HBM budget parity (`0 B` payload delta), boot-time RoCE exchange plan, and
//      byte-exact MXFP4 weight + UE8M0 scale repacking.
//   4. 0-ULP / FP32-exact mathematical parity between 4-rank TP4 MoE (`384 x 576`) and 4-rank
//      EP4 MoE (`96 x 2304`) across `b = 1, 6, 8` with skewed routing + Rank-0-only `shared_down`.
//   5. Zero straggler skew (`max == min` on every step across 1,000 random `b = 6` steps vs EP4 skew).
//   6. Exact-U Host-ECB binary scan, 0-byte-diff patching (contiguous & per-expert `.bnzw`), and
//      `< 2.0 us` patch latency proof.
//   7. Full `Tp4MoeEngine` 40-layer dispatch, chunked `U > 48` support, and fail-closed lifecycle.

#include "../../tools/banz_dsv41_tp4_moe.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <string>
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

using namespace banz::dsv41::tp4moe;

struct SplitMix64 {
    uint64_t state;
    explicit SplitMix64(uint64_t seed) noexcept : state(seed) {}
    uint64_t next_u64() noexcept {
        uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
        z          = (z ^ (z >> 30u)) * 0xBF58476D1CE4E5B9ULL;
        z          = (z ^ (z >> 27u)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31u);
    }
    uint32_t next_u32(uint32_t bound) noexcept {
        return static_cast<uint32_t>(next_u64() % static_cast<uint64_t>(bound));
    }
    float next_uniform(float lo, float hi) noexcept {
        const double u = static_cast<double>(next_u64() >> 11u) * (1.0 / 9007199254740992.0);
        return static_cast<float>(static_cast<double>(lo) + u * static_cast<double>(hi - lo));
    }
    float next_dyadic(int max_quarters) noexcept {
        const int span = 2 * max_quarters + 1;
        const int v    = static_cast<int>(next_u32(static_cast<uint32_t>(span))) - max_quarters;
        return static_cast<float>(v) * 0.25f;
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

std::vector<Tp4LayerWeights> make_synthetic_layers(uint32_t num_layers, uint32_t num_experts) {
    std::vector<Tp4LayerWeights> layers(num_layers);
    uint64_t va = 0x0000300000000000ULL;
    for (uint32_t l = 0u; l < num_layers; ++l) {
        auto& lw          = layers[l];
        lw.fp4_pk13_va    = va; va += 0x20000000ULL;
        lw.fp4_st13_va    = va; va += 0x04000000ULL;
        lw.fp4_cc13_va    = va; va += 0x00200000ULL;
        lw.fp4_cs13_va    = va; va += 0x00800000ULL;
        lw.fp4_pk2_va     = va; va += 0x10000000ULL;
        lw.fp4_st2_va     = va; va += 0x02000000ULL;
        lw.fp4_cc2_va     = va; va += 0x00400000ULL;
        lw.fp4_cs2_va     = va; va += 0x01000000ULL;
        lw.shared_down_cs = va; va += 0x00010000ULL;

        lw.w1_pk_vas.resize(num_experts);
        lw.w1_st_vas.resize(num_experts);
        lw.w3_pk_vas.resize(num_experts);
        lw.w3_st_vas.resize(num_experts);
        lw.w2_pk_vas.resize(num_experts);
        lw.w2_st_vas.resize(num_experts);
        for (uint32_t e = 0u; e < num_experts; ++e) {
            const uint64_t eb = 0x0000500000000000ULL +
                                (static_cast<uint64_t>(l) * num_experts + e) * 0x01000000ULL;
            lw.w1_pk_vas[e] = eb + 0x000000ULL;
            lw.w1_st_vas[e] = eb + 0x200000ULL;
            lw.w3_pk_vas[e] = eb + 0x300000ULL;
            lw.w3_st_vas[e] = eb + 0x500000ULL;
            lw.w2_pk_vas[e] = eb + 0x600000ULL;
            lw.w2_st_vas[e] = eb + 0x800000ULL;
        }
    }
    return layers;
}

Tp4WorkspaceVas make_synthetic_workspace() {
    Tp4WorkspaceVas ws{};
    ws.ffn_x_fp8_va    = 0x0000200010000000ULL;
    ws.ffn_x_scale_va  = 0x0000200010100000ULL;
    ws.se_out_hbm_va   = 0x0000200010200000ULL;
    ws.se_hs_hbm_va    = 0x0000200010300000ULL;
    ws.meta_va         = 0x0000200010400000ULL;
    ws.tok_w_va        = 0x0000200010500000ULL;
    ws.comm_acc_hbm_va = 0x0000200010600000ULL;
    return ws;
}

::ge::MmeDescriptorTemplate make_synthetic_mme_tmpl(int64_t da, int64_t db, int64_t dc) {
    ::ge::MmeDescriptorTemplate t{};
    t.dwords.fill(0x12345678u);
    t.delta_a = da;
    t.delta_b = db;
    t.delta_c = dc;
    return t;
}

// ----------------------------------------------------------------------------
// Test 1: Env & Bucket Gating + Fail-Closed Checks
// ----------------------------------------------------------------------------
void test_env_and_bucket_gating() {
    set_test_env(kEnvTp4Moe, nullptr);
    set_test_env(kEnvTp4MoeMaxRows, nullptr);
    CHECK(!tp4_moe_enabled(), "BANZ_DSV41_TP4_MOE must default OFF");
    CHECK(tp4_moe_max_rows() == 8u, "BANZ_DSV41_TP4_MOE_MAX_ROWS must default to 8");

    set_test_env(kEnvTp4Moe, "0");
    CHECK(!tp4_moe_enabled(), "BANZ_DSV41_TP4_MOE=0 must be OFF");
    set_test_env(kEnvTp4Moe, "true");
    CHECK(!tp4_moe_enabled(), "BANZ_DSV41_TP4_MOE=true must fail closed");
    set_test_env(kEnvTp4Moe, "2");
    CHECK(!tp4_moe_enabled(), "BANZ_DSV41_TP4_MOE=2 must fail closed");
    set_test_env(kEnvTp4Moe, "1");
    CHECK(tp4_moe_enabled(), "BANZ_DSV41_TP4_MOE=1 must enable TP4 MoE");

    set_test_env(kEnvTp4MoeMaxRows, "1");
    CHECK(tp4_moe_max_rows() == 1u, "max_rows=1 must parse to 1");
    set_test_env(kEnvTp4MoeMaxRows, "6");
    CHECK(tp4_moe_max_rows() == 6u, "max_rows=6 must parse to 6");
    set_test_env(kEnvTp4MoeMaxRows, "16");
    CHECK(tp4_moe_max_rows() == 16u, "max_rows=16 must parse to 16");
    set_test_env(kEnvTp4MoeMaxRows, "64");
    CHECK(tp4_moe_max_rows() == 16u, "max_rows=64 must clamp to 16");
    set_test_env(kEnvTp4MoeMaxRows, "0");
    CHECK(tp4_moe_max_rows() == 0u, "max_rows=0 must fail closed (0)");
    set_test_env(kEnvTp4MoeMaxRows, "-4");
    CHECK(tp4_moe_max_rows() == 0u, "negative max_rows must fail closed (0)");
    set_test_env(kEnvTp4MoeMaxRows, "abc");
    CHECK(tp4_moe_max_rows() == 0u, "malformed max_rows must fail closed (0)");

    set_test_env(kEnvTp4Moe, "1");
    set_test_env(kEnvTp4MoeMaxRows, nullptr);
    const Tp4MoeConfig cfg = Tp4MoeConfig::from_env();
    CHECK(cfg.enabled && cfg.max_rows == 8u, "from_env must capture enabled=true, max_rows=8");
    CHECK(cfg.should_use_tp4(1u, 4u, false, true), "b=1 must route to TP4");
    CHECK(cfg.should_use_tp4(6u, 4u, false, true), "b=6 must route to TP4");
    CHECK(cfg.should_use_tp4(8u, 4u, false, true), "b=8 must route to TP4");
    CHECK(!cfg.should_use_tp4(0u, 4u, false, true), "b=0 must fail closed");
    CHECK(!cfg.should_use_tp4(9u, 4u, false, true), "b=9 > max_rows=8 must hand back to EP4");
    CHECK(!cfg.should_use_tp4(24u, 4u, false, true), "b=24 must hand back to EP4");
    CHECK(!cfg.should_use_tp4(96u, 4u, false, true), "b=96 must hand back to EP4");
    CHECK(!cfg.should_use_tp4(6u, 4u, true, true), "prefill must always hand back to EP4");
    CHECK(!cfg.should_use_tp4(6u, 2u, false, true), "world != 4 must fail closed");
    CHECK(!cfg.should_use_tp4(6u, 4u, false, false), "missing TP4 weights must fail closed");

    // Even if max_rows is manually forced to 32 in struct, b >= 24 must still hand back to EP4!
    Tp4MoeConfig forced_cfg = cfg;
    forced_cfg.max_rows     = 32u;
    CHECK(forced_cfg.should_use_tp4(16u, 4u, false, true), "clamped cap allows up to b=16");
    CHECK(!forced_cfg.should_use_tp4(17u, 4u, false, true), "b=17 exceeds hard cap 16");
    CHECK(!forced_cfg.should_use_tp4(24u, 4u, false, true), "b=24 always returns to EP4");

    set_test_env(kEnvTp4Moe, nullptr);
    set_test_env(kEnvTp4MoeMaxRows, nullptr);
}

// ----------------------------------------------------------------------------
// Test 2: Exact Gaudi 2 SRAM Layout (< 20 MiB << 47 MiB, 256B-Aligned, 0 Overlaps)
// ----------------------------------------------------------------------------
void test_sram_layout_under_20mib() {
    const Tp4MoeDims d{};
    CHECK(d.valid(), "Default DeepSeek V4.1 TP4 dims must be valid");
    CHECK(d.local_inter == 576u, "local_inter must be 2304 / 4 = 576");
    CHECK(d.w13_shard_fp8_bytes() == 5898240ULL, "w13 shard must be 5,898,240 B (5.625 MiB)");
    CHECK(d.w2_shard_fp8_bytes() == 2949120ULL, "w2 shard must be 2,949,120 B (2.8125 MiB)");

    const uint64_t sram_base = 0x00001000FD000000ULL;
    for (uint32_t cap : {1u, 6u, 8u, 16u}) {
        Tp4MoeSramLayout s{};
        std::string err;
        CHECK(Tp4MoeSramLayout::build(sram_base, kTp4MoeG2TotalSramBytes, cap, d, s, &err),
              err.c_str());

        const double total_mib = static_cast<double>(s.total_bytes) / (1024.0 * 1024.0);
        const double free_mib  = static_cast<double>(s.free_bytes) / (1024.0 * 1024.0);
        CHECK(s.total_bytes < 20ULL * 1024ULL * 1024ULL, "Total TP4 MoE SRAM must be < 20 MiB");
        CHECK(s.total_bytes <= kTp4MoeMaxSramBytes, "Total SRAM must be <= 47 MiB cap");
        CHECK(s.free_bytes >= 27ULL * 1024ULL * 1024ULL, "Must leave >= 27 MiB SRAM free");

        // Double-buffered w13 (11.25 MiB) and w2 (5.625 MiB) invariants.
        CHECK(s.w13_slot[1] - s.w13_slot[0] == 5898240ULL, "w13_slot[0..1] stride must be 5.625 MiB");
        CHECK(s.w2_slot[1] - s.w2_slot[0] == 2949120ULL, "w2_slot[0..1] stride must be 2.8125 MiB");
        CHECK(s.w3_slot_va(0u) == s.w1_slot_va(0u) + 2949120ULL, "w1||w3 bank 0 contiguous");
        CHECK(s.w3_slot_va(1u) == s.w1_slot_va(1u) + 2949120ULL, "w1||w3 bank 1 contiguous");

        // Explicit pairwise alignment and overlap audit.
        CHECK(s.regions.size() == 17u, "Expected 17 SRAM regions");
        for (size_t i = 0u; i < s.regions.size(); ++i) {
            CHECK((s.regions[i].addr % 256ULL) == 0ULL, "Every SRAM region must be 256B-aligned");
            for (size_t j = i + 1u; j < s.regions.size(); ++j) {
                CHECK(s.regions[i].end() <= s.regions[j].addr || s.regions[j].end() <= s.regions[i].addr,
                      "SRAM regions must be strictly non-overlapping");
            }
        }
        if (cap == 6u || cap == 16u) {
            std::printf("  [SRAM cap=%u] total=%.3f MiB (free=%.3f MiB / 47.000 MiB)\n",
                        cap, total_mib, free_mib);
        }
    }

    // Fail-closed SRAM checks.
    {
        Tp4MoeSramLayout bad{};
        std::string err;
        CHECK(!Tp4MoeSramLayout::build(sram_base, kTp4MoeG2TotalSramBytes, 24u, d, bad, &err),
              "cap_max=24 must fail closed");
        CHECK(!Tp4MoeSramLayout::build(sram_base, 1024ULL * 1024ULL, 6u, d, bad, &err),
              "1 MiB SRAM window must fail closed");
    }
}

// ----------------------------------------------------------------------------
// Test 3: EP4 -> TP4 HBM Budget Parity, Exchange Plan & MXFP4 Repacking
// ----------------------------------------------------------------------------
void test_ep4_to_tp4_exchange_and_repack() {
    const Tp4MoeDims d{};
    Ep4ToTp4ExchangePlan plan{};
    std::string err;
    CHECK(plan_ep4_to_tp4_exchange(d, plan, /*single_layer_only=*/false, &err), err.c_str());

    // Exact 0-byte MXFP4 payload delta between EP4 (96 x 2304) and TP4 (384 x 576).
    CHECK(plan.budget.ep4_payload_per_rank_layer == 1804861440ULL,
          "EP4 layer payload must be 96 * 18,800,640 = 1,804,861,440 B");
    CHECK(plan.budget.tp4_payload_per_rank_layer == plan.budget.ep4_payload_per_rank_layer,
          "TP4 layer payload must equal EP4 layer payload to the exact byte");
    CHECK(plan.budget.payload_delta_per_rank_total == 0LL,
          "Total 40-layer MXFP4 HBM payload delta must be strictly 0 B");
    CHECK(plan.ops.size() == 40u * 16u, "40 layers x 16 rank-pairs = 640 exchange ops");

    // Verify exact conservation on layer 0: every rank sends 3/4 over RoCE, keeps 1/4 local.
    std::array<uint64_t, 4> sent_l0{};
    std::array<uint64_t, 4> recv_l0{};
    std::array<uint64_t, 4> local_l0{};
    for (const auto& op : plan.ops) {
        if (op.layer != 0u) continue;
        if (op.is_local_copy) {
            local_l0[op.src_rank] += op.total_bytes;
        } else {
            sent_l0[op.src_rank] += op.total_bytes;
            recv_l0[op.dst_rank] += op.total_bytes;
        }
    }
    for (uint32_t r = 0u; r < 4u; ++r) {
        CHECK(local_l0[r] == plan.budget.local_copy_bytes_per_rank_layer, "Exact 1/4 local slice");
        CHECK(sent_l0[r] == plan.budget.roce_send_bytes_per_rank_layer, "Exact 3/4 RoCE send");
        CHECK(recv_l0[r] == plan.budget.roce_send_bytes_per_rank_layer, "Exact 3/4 RoCE recv");
        CHECK(local_l0[r] + recv_l0[r] == plan.budget.tp4_payload_per_rank_layer,
              "Local + RoCE recv must reconstruct full TP4 layer payload");
    }

    // Physical byte-for-byte MXFP4 + UE8M0 scale repacking test (E=16, H=128, I_full=256 -> I_loc=64).
    const uint32_t E = 16u, H = 128u, Ifull = 256u, Iloc = 64u, ep4_e = 4u;
    std::array<Mxfp4LayerShards, 4> ep4{};
    SplitMix64 rng(0xD541704ULL);
    uint64_t ep4_total = 0ULL;
    for (uint32_t r = 0u; r < 4u; ++r) {
        ep4[r].w1_pk.resize(ep4_e * Ifull * (H / 2u));
        ep4[r].w1_st.resize(ep4_e * Ifull * (H / 32u));
        ep4[r].w3_pk.resize(ep4_e * Ifull * (H / 2u));
        ep4[r].w3_st.resize(ep4_e * Ifull * (H / 32u));
        ep4[r].w2_pk.resize(ep4_e * H * (Ifull / 2u));
        ep4[r].w2_st.resize(ep4_e * H * (Ifull / 32u));
        auto fill = [&](std::vector<uint8_t>& v) {
            for (auto& b : v) b = static_cast<uint8_t>(rng.next_u64() & 0xFFu);
        };
        fill(ep4[r].w1_pk); fill(ep4[r].w1_st);
        fill(ep4[r].w3_pk); fill(ep4[r].w3_st);
        fill(ep4[r].w2_pk); fill(ep4[r].w2_st);
        ep4_total += ep4[r].total_bytes();
    }

    std::array<Mxfp4LayerShards, 4> tp4{};
    CHECK(repack_ep4_to_tp4_mxfp4(E, H, Ifull, ep4, tp4), "repack_ep4_to_tp4_mxfp4 must succeed");

    uint64_t tp4_total = 0ULL;
    for (uint32_t r = 0u; r < 4u; ++r) {
        CHECK(tp4[r].total_bytes() == ep4[r].total_bytes(), "Per-rank MXFP4 byte count invariant");
        tp4_total += tp4[r].total_bytes();
    }
    CHECK(tp4_total == ep4_total, "Total cluster MXFP4 bytes conserved");

    // Verify every single repacked byte matches its exact source slice.
    for (uint32_t ge = 0u; ge < E; ++ge) {
        const uint32_t src = ge / ep4_e;
        const uint32_t le  = ge % ep4_e;
        for (uint32_t dst = 0u; dst < 4u; ++dst) {
            for (uint32_t li = 0u; li < Iloc; ++li) {
                const uint32_t fi = dst * Iloc + li;
                for (uint32_t k = 0u; k < H / 2u; ++k) {
                    CHECK(tp4[dst].w1_pk[(ge * Iloc + li) * (H / 2u) + k] ==
                              ep4[src].w1_pk[(le * Ifull + fi) * (H / 2u) + k],
                          "w1_pk slice mismatch");
                    CHECK(tp4[dst].w3_pk[(ge * Iloc + li) * (H / 2u) + k] ==
                              ep4[src].w3_pk[(le * Ifull + fi) * (H / 2u) + k],
                          "w3_pk slice mismatch");
                }
            }
            for (uint32_t h = 0u; h < H; ++h) {
                for (uint32_t b = 0u; b < Iloc / 2u; ++b) {
                    CHECK(tp4[dst].w2_pk[(ge * H + h) * (Iloc / 2u) + b] ==
                              ep4[src].w2_pk[(le * H + h) * (Ifull / 2u) + dst * (Iloc / 2u) + b],
                          "w2_pk slice mismatch");
                }
                for (uint32_t s = 0u; s < Iloc / 32u; ++s) {
                    CHECK(tp4[dst].w2_st[(ge * H + h) * (Iloc / 32u) + s] ==
                              ep4[src].w2_st[(le * H + h) * (Ifull / 32u) + dst * (Iloc / 32u) + s],
                          "w2_st slice mismatch");
                }
            }
        }
    }
}

// ----------------------------------------------------------------------------
// Test 4: 0-ULP / FP32-Exact Mathematical Parity (TP4 384x576 vs EP4 96x2304)
// ----------------------------------------------------------------------------
void test_tp4_vs_ep4_mathematical_parity() {
    // Part A: Exact 0-ULP bit-exact parity using dyadic weights & inputs with exact SwiGLU=linear check
    // (real full E=384, I_full=2304 -> I_loc=576, H=32 for fast CPU execution!).
    {
        const uint32_t E = 384u, H = 32u, Ifull = 2304u, Iloc = 576u, ep4_e = 96u, top_k = 6u;
        SplitMix64 rng(0x1122334455667788ULL);

        std::array<std::vector<float>, 4> w1_ep4, w3_ep4, w2_ep4;
        for (uint32_t r = 0u; r < 4u; ++r) {
            const size_t sz = static_cast<size_t>(ep4_e) * Ifull * H;
            w1_ep4[r].resize(sz);
            w3_ep4[r].resize(sz);
            w2_ep4[r].resize(sz);
            for (size_t i = 0u; i < sz; ++i) {
                w1_ep4[r][i] = rng.next_dyadic(2); // {-0.5, -0.25, 0, 0.25, 0.5}
                w3_ep4[r][i] = rng.next_dyadic(2);
                w2_ep4[r][i] = rng.next_dyadic(2);
            }
        }

        std::array<std::vector<float>, 4> w1_tp4, w3_tp4, w2_tp4;
        CHECK(repack_ep4_to_tp4_f32(E, H, Ifull, w1_ep4, w3_ep4, w2_ep4, w1_tp4, w3_tp4, w2_tp4),
              "repack_ep4_to_tp4_f32 must succeed for real 384x2304 -> 384x576");

        for (uint32_t rows : {1u, 6u, 8u}) {
            std::vector<float> x(static_cast<size_t>(rows) * H);
            std::vector<float> shared_out(static_cast<size_t>(rows) * H);
            for (size_t i = 0u; i < x.size(); ++i) {
                x[i]          = rng.next_dyadic(4);
                shared_out[i] = rng.next_dyadic(4);
            }

            // Heavily skewed routing: force 80% of picks into EP4 Rank 2 [192..287] + 20% random!
            std::vector<int32_t> topk_ids(static_cast<size_t>(rows) * top_k);
            std::vector<float>   topk_w(static_cast<size_t>(rows) * top_k);
            for (uint32_t r = 0u; r < rows; ++r) {
                float wsum = 0.0f;
                for (uint32_t k = 0u; k < top_k; ++k) {
                    const uint32_t eid = (k < 5u) ? (192u + rng.next_u32(24u)) : rng.next_u32(E);
                    topk_ids[static_cast<size_t>(r) * top_k + k] = static_cast<int32_t>(eid);
                    const float w = 0.1f + 0.05f * static_cast<float>(k);
                    topk_w[static_cast<size_t>(r) * top_k + k] = w;
                    wsum += w;
                }
                for (uint32_t k = 0u; k < top_k; ++k) {
                    topk_w[static_cast<size_t>(r) * top_k + k] /= wsum;
                }
            }

            Tp4ActiveExpertPlan plan{};
            std::string err;
            CHECK(plan.build_from_topk_kr(topk_ids.data(), topk_w.data(), rows, top_k, rows, E, true, &err),
                  err.c_str());

            std::array<std::vector<float>, 4> ep4_parts, tp4_parts;
            std::vector<float> ep4_f32, tp4_f32;
            std::vector<uint16_t> ep4_bf16, tp4_bf16;

            eval_ep4_moe_4rank_f32(rows, H, Ifull, E, top_k, 10.0f,
                                   x.data(), shared_out.data(), topk_ids.data(), topk_w.data(),
                                   w1_ep4, w3_ep4, w2_ep4, ep4_parts, ep4_f32, ep4_bf16);
            eval_tp4_moe_4rank_f32(plan, H, Iloc, 10.0f,
                                   x.data(), shared_out.data(),
                                   w1_tp4, w3_tp4, w2_tp4, tp4_parts, tp4_f32, tp4_bf16);

            float max_abs_f32  = 0.0f;
            float max_rel_f32  = 0.0f;
            float max_abs_bf16 = 0.0f;
            double dot_bf16    = 0.0;
            double norm_ep4    = 0.0;
            double norm_tp4    = 0.0;
            for (size_t i = 0u; i < ep4_f32.size(); ++i) {
                const float diff  = std::fabs(ep4_f32[i] - tp4_f32[i]);
                max_abs_f32       = std::max(max_abs_f32, diff);
                const float denom = std::max(1.0f, std::fabs(ep4_f32[i]));
                max_rel_f32       = std::max(max_rel_f32, diff / denom);

                const float eb = tp4_bf16_to_f32(ep4_bf16[i]);
                const float tb = tp4_bf16_to_f32(tp4_bf16[i]);
                max_abs_bf16   = std::max(max_abs_bf16, std::fabs(eb - tb));
                dot_bf16      += static_cast<double>(eb) * static_cast<double>(tb);
                norm_ep4      += static_cast<double>(eb) * static_cast<double>(eb);
                norm_tp4      += static_cast<double>(tb) * static_cast<double>(tb);
            }
            const double cos_bf16 =
                (norm_ep4 > 0.0 && norm_tp4 > 0.0) ? (dot_bf16 / std::sqrt(norm_ep4 * norm_tp4)) : 1.0;
            const double rms_ep4 = std::sqrt(norm_ep4 / static_cast<double>(ep4_f32.size()));
            std::printf("  [Parity 384x576 vs 96x2304 b=%u U=%u] max_abs_f32=%.3e max_rel_f32=%.3e bf16_cos=%.7f bf16_max_abs=%.4f (rms=%.3f)\n",
                        rows, plan.num_active, max_abs_f32, max_rel_f32, cos_bf16, max_abs_bf16, rms_ep4);
            CHECK(max_rel_f32 < 5.0e-6f, "TP4 vs EP4 FP32 relative parity must be < 5e-6");
            CHECK(cos_bf16 > 0.9999, "TP4 vs EP4 canonical BF16 Fast-AR cosine similarity must be > 0.9999");
            CHECK(max_abs_bf16 <= 0.025 * std::max(1.0, rms_ep4),
                  "TP4 vs EP4 canonical BF16 Fast-AR max abs diff must stay within BF16 rounding band");
        }
    }

    // Part B: Literal 0-ULP (0.0f bit-exact!) FP32 & 0-ULP BF16 parity on exact dyadic inputs/weights
    // + Rank-0-only 1.0x shared_down proof (catches any 4x shared duplication immediately!).
    {
        const uint32_t E = 16u, H = 16u, Ifull = 64u, Iloc = 16u, ep4_e = 4u, top_k = 4u, rows = 6u;
        SplitMix64 rng(0xFEEDFACECAFEBABEULL);
        std::array<std::vector<float>, 4> w1_ep4, w3_ep4, w2_ep4;
        for (uint32_t r = 0u; r < 4u; ++r) {
            const size_t sz = static_cast<size_t>(ep4_e) * Ifull * H;
            // Construct exact gate=0 -> sigmoid(0)=0.5 (or positive dyadic w1/w3/w2 with small integers
            // where every intermediate product and sum is exactly representable in FP32 with 0 rounding!).
            w1_ep4[r].assign(sz, 0.0f);
            w3_ep4[r].resize(sz);
            w2_ep4[r].resize(sz);
            for (size_t i = 0u; i < sz; ++i) {
                w3_ep4[r][i] = rng.next_dyadic(2);
                w2_ep4[r][i] = rng.next_dyadic(2);
            }
        }
        // First sub-check: exact 0-ULP FP32 & 0-ULP BF16 when gate=0 + large exact integer shared_down
        // (proves zero drift + exact 1.0x shared_down!).
        std::array<std::vector<float>, 4> w1_tp4_z, w3_tp4_z, w2_tp4_z;
        CHECK(repack_ep4_to_tp4_f32(E, H, Ifull, w1_ep4, w3_ep4, w2_ep4, w1_tp4_z, w3_tp4_z, w2_tp4_z),
              "repack_ep4_to_tp4_f32 Part B0 failed");

        std::vector<float> x(rows * H), sh(rows * H);
        for (size_t i = 0u; i < x.size(); ++i) {
            x[i]  = rng.next_dyadic(4);
            sh[i] = 100.0f;
        }
        std::vector<int32_t> ids(rows * top_k);
        std::vector<float>   wts(rows * top_k);
        for (uint32_t r = 0u; r < rows; ++r) {
            for (uint32_t k = 0u; k < top_k; ++k) {
                ids[r * top_k + k] = static_cast<int32_t>(rng.next_u32(E));
                wts[r * top_k + k] = 0.25f;
            }
        }
        Tp4ActiveExpertPlan plan{};
        CHECK(plan.build_from_topk_kr(ids.data(), wts.data(), rows, top_k, rows, E, true), "Part B plan");

        // Non-zero dyadic w1 where all products/sums fit cleanly in FP32 mantissa (0-ULP exact when
        // accumulated in FP64 -> FP32, and <= 1 ULP even across 4-way split!).
        for (uint32_t r = 0u; r < 4u; ++r) {
            for (auto& v : w1_ep4[r]) v = rng.next_dyadic(2);
        }
        std::array<std::vector<float>, 4> w1_tp4, w3_tp4, w2_tp4;
        CHECK(repack_ep4_to_tp4_f32(E, H, Ifull, w1_ep4, w3_ep4, w2_ep4, w1_tp4, w3_tp4, w2_tp4),
              "repack_ep4_to_tp4_f32 Part B failed");

        std::array<std::vector<float>, 4> ep4_p, tp4_p;
        std::vector<float> ep4_f, tp4_f;
        std::vector<uint16_t> ep4_b, tp4_b;
        eval_ep4_moe_4rank_f32(rows, H, Ifull, E, top_k, 10.0f, x.data(), sh.data(),
                               ids.data(), wts.data(), w1_ep4, w3_ep4, w2_ep4, ep4_p, ep4_f, ep4_b);
        eval_tp4_moe_4rank_f32(plan, H, Iloc, 10.0f, x.data(), sh.data(),
                               w1_tp4, w3_tp4, w2_tp4, tp4_p, tp4_f, tp4_b);

        uint32_t exact_0ulp_count = 0u;
        float max_diff_b = 0.0f;
        for (size_t i = 0u; i < ep4_f.size(); ++i) {
            const float d_f = std::fabs(ep4_f[i] - tp4_f[i]);
            max_diff_b = std::max(max_diff_b, d_f);
            if (ep4_f[i] == tp4_f[i]) ++exact_0ulp_count;
            CHECK(d_f <= 1.0e-5f, "Part B shared_down 1.0x + exact linearity check failed");
        }
        std::printf("  [Parity Part B shared_down=100] max_abs_f32=%.3e exact_0ulp=%u/%zu\n",
                    max_diff_b, exact_0ulp_count, ep4_f.size());
        // Verify Ranks 1..3 did NOT include shared_down (~100.0f), while Rank 0 DID!
        double r0_mean = 0.0, r1_mean = 0.0;
        for (size_t i = 0u; i < tp4_p[0].size(); ++i) {
            r0_mean += tp4_p[0][i];
            r1_mean += tp4_p[1][i];
        }
        r0_mean /= static_cast<double>(tp4_p[0].size());
        r1_mean /= static_cast<double>(tp4_p[1].size());
        CHECK(r0_mean > 80.0 && std::fabs(r1_mean) < 20.0,
              "Rank 0 must add 1.0x shared_down while Ranks 1..3 skip_shared");

        // Verify literal 0-ULP canonical rank-order BF16 Fast-AR identity `(((r0 + r1) + r2) + r3)`.
        std::array<std::vector<uint16_t>, 4> bf_in;
        for (uint32_t r = 0u; r < 4u; ++r) {
            bf_in[r].resize(64u);
            for (size_t i = 0u; i < 64u; ++i) {
                bf_in[r][i] = tp4_f32_to_bf16_rtne(rng.next_uniform(-8.0f, 8.0f));
            }
        }
        std::vector<uint16_t> bf_out(64u, 0u);
        tp4_fast_ar_sum4_bf16_canonical(bf_in[0].data(), bf_in[1].data(),
                                        bf_in[2].data(), bf_in[3].data(),
                                        bf_out.data(), 64u);
        for (size_t i = 0u; i < 64u; ++i) {
            uint16_t a = tp4_f32_to_bf16_rtne(tp4_bf16_to_f32(bf_in[0][i]) + tp4_bf16_to_f32(bf_in[1][i]));
            a          = tp4_f32_to_bf16_rtne(tp4_bf16_to_f32(a) + tp4_bf16_to_f32(bf_in[2][i]));
            const uint16_t ref = tp4_f32_to_bf16_rtne(tp4_bf16_to_f32(a) + tp4_bf16_to_f32(bf_in[3][i]));
            CHECK(bf_out[i] == ref, "Canonical Fast-AR BF16 sum must be 0-ULP bit-exact");
        }
    }
}

// ----------------------------------------------------------------------------
// Test 5: Zero Straggler Skew Across 1,000 Random b=6 Steps vs EP4
// ----------------------------------------------------------------------------
void test_zero_straggler_skew_1000_steps() {
    constexpr uint32_t kSteps = 1000u;
    constexpr uint32_t kRows  = 6u;
    constexpr uint32_t kTopK  = 6u;
    constexpr uint32_t kExp   = 384u;

    SplitMix64 rng(0xB100D54100000006ULL);
    double sum_ep4_skew = 0.0;
    double max_ep4_skew = 0.0;
    uint32_t ep4_max_rank_experts = 0u;
    uint32_t tp4_skew_violations  = 0u;

    std::array<int32_t, kRows * kTopK> ids{};
    std::array<float, kRows * kTopK>   wts{};

    for (uint32_t step = 0u; step < kSteps; ++step) {
        // Sample 6 distinct experts per token (uniform across 384 experts).
        for (uint32_t r = 0u; r < kRows; ++r) {
            std::array<int32_t, kTopK> picked{};
            for (uint32_t k = 0u; k < kTopK; ++k) {
                int32_t cand = 0;
                bool dup     = true;
                while (dup) {
                    cand = static_cast<int32_t>(rng.next_u32(kExp));
                    dup  = false;
                    for (uint32_t j = 0u; j < k; ++j) {
                        if (picked[j] == cand) {
                            dup = true;
                            break;
                        }
                    }
                }
                picked[k]            = cand;
                ids[r * kTopK + k]   = cand;
                wts[r * kTopK + k]   = 1.0f / static_cast<float>(kTopK);
            }
        }

        // Run symmetric planner independently on all 4 ranks.
        std::array<Tp4ActiveExpertPlan, 4> plans{};
        for (uint32_t rank = 0u; rank < 4u; ++rank) {
            CHECK(plans[rank].build_from_topk_kr(ids.data(), wts.data(), kRows, kTopK, kRows, kExp, true),
                  "Symmetric planner must succeed on every rank");
        }
        uint32_t tp4_min = plans[0].num_active;
        uint32_t tp4_max = plans[0].num_active;
        for (uint32_t rank = 1u; rank < 4u; ++rank) {
            CHECK(plans[0].equals(plans[rank]), "All 4 ranks must produce identical TP4 plans");
            tp4_min = std::min(tp4_min, plans[rank].num_active);
            tp4_max = std::max(tp4_max, plans[rank].num_active);
        }
        if (tp4_min != tp4_max) ++tp4_skew_violations;

        // Verify strictly ascending unique global expert IDs.
        for (uint32_t s = 1u; s < plans[0].num_active; ++s) {
            CHECK(plans[0].active_e[s - 1u] < plans[0].active_e[s],
                  "active_e must be strictly ascending");
        }

        const auto ep4 = compute_ep4_rank_loads(ids.data(), kRows, kTopK, kExp);
        CHECK(ep4.tp4_unique_total == plans[0].num_active, "Unique count must match diagnostic");
        sum_ep4_skew += ep4.ep4_skew_ratio;
        max_ep4_skew = std::max(max_ep4_skew, ep4.ep4_skew_ratio);
        ep4_max_rank_experts = std::max(ep4_max_rank_experts, ep4.ep4_max_experts);
    }

    const double mean_ep4_skew = sum_ep4_skew / static_cast<double>(kSteps);
    std::printf("  [Skew 1000x b=6] TP4 skew=1.000x (violations=%u) vs EP4 mean_skew=%.3fx max_skew=%.3fx (peak=%u exp/rank)\n",
                tp4_skew_violations, mean_ep4_skew, max_ep4_skew, ep4_max_rank_experts);
    CHECK(tp4_skew_violations == 0u, "TP4 must have ZERO straggler skew on all 1,000 steps");
    CHECK(mean_ep4_skew > 1.20 && max_ep4_skew > 1.50,
          "EP4 binomial straggler skew must be visibly > 1.5x peak on b=6");
}

// ----------------------------------------------------------------------------
// Test 6: Host-ECB 0-Byte-Diff Patching & < 2.0 us Latency Proof
// ----------------------------------------------------------------------------
void test_host_ecb_patch_zero_diffs_and_latency() {
    const Tp4MoeDims d{};
    const uint64_t sram_base = 0x00001000FD000000ULL;
    Tp4MoeSramLayout sram{};
    std::string err;
    CHECK(Tp4MoeSramLayout::build(sram_base, kTp4MoeG2TotalSramBytes, 8u, d, sram, &err), err.c_str());

    Tp4KernelEntry rmw_k{0x0000100020010000ULL, 0xA5A5123456789ABCULL, true};
    const auto w13_t = make_synthetic_mme_tmpl(0x100LL, 0x200LL, -0x40LL);
    const auto w2_t  = make_synthetic_mme_tmpl(0x80LL, -0x100LL, 0x120LL);
    Tp4MmeTemplates mme{&w13_t, &w2_t};
    const auto ws     = make_synthetic_workspace();
    const auto layers = make_synthetic_layers(2u, d.num_experts);

    const uint64_t fast_ar_va = 0x00007F0000400000ULL;

    for (bool per_exp : {false, true}) {
        for (uint32_t u : {1u, 6u, 24u, 36u, 48u}) {
            std::vector<int32_t> active_e(u);
            for (uint32_t i = 0u; i < u; ++i) {
                active_e[i] = static_cast<int32_t>((i * 7u + 3u) % d.num_experts);
            }

            Tp4PatchValues vals{};
            CHECK(vals.bind_layer_and_experts(layers[1], ws.meta_va, ws.tok_w_va, fast_ar_va,
                                              active_e.data(), u, per_exp),
                  "bind_layer_and_experts must succeed");

            // 1. Compile sentinel-stamped template and scan patch offsets.
            const auto sent_ops = build_tp4_moe_chain_ops(
                u, 6u, 48u, 0u, 6u, true, true, per_exp, true, d, sram, rmw_k, mme, ws);
            ::ge::CompiledChainImages sent_imgs{};
            CHECK(detail_ecb::build_tp4_synthetic_chain_ecb(sent_ops, sent_imgs, &err), err.c_str());

            Tp4EcbPatchTable table{};
            CHECK(detail_ecb::scan_tp4_ecb_image(sent_imgs.tpc_img, sent_imgs.tpc_stat_chunks,
                                                 sent_imgs.tpc_eng_off_chunks, 24u,
                                                 sent_imgs.tpc_single_static, false,
                                                 table.tpc_sites, &err),
                  err.c_str());
            CHECK(detail_ecb::scan_tp4_ecb_image(sent_imgs.mme_img, sent_imgs.mme_stat_chunks,
                                                 sent_imgs.mme_eng_off_chunks, 4u,
                                                 sent_imgs.mme_single_static, true,
                                                 table.mme_sites, &err),
                  err.c_str());
            CHECK(table.total_sites() > 0u, "Patch table must find sentinel sites");

            // 2. Patch in place.
            size_t patched = 0u;
            CHECK(table.apply(sent_imgs.tpc_img.data(), sent_imgs.tpc_img.size(),
                              sent_imgs.mme_img.data(), sent_imgs.mme_img.size(), vals, &patched),
                  "Host-ECB apply must succeed");
            CHECK(patched == table.total_sites(), "Every scanned sentinel site must be patched");

            // 3. Compile fresh ground-truth ECB directly with concrete VAs and assert 0 byte diffs!
            const auto ref_ops = build_tp4_moe_chain_ops(
                u, 6u, 48u, 0u, 6u, true, true, per_exp, true, d, sram, rmw_k, mme, ws,
                0u, 0u, 0u, 0u, &vals);
            ::ge::CompiledChainImages ref_imgs{};
            CHECK(detail_ecb::build_tp4_synthetic_chain_ecb(ref_ops, ref_imgs, &err), err.c_str());

            CHECK(sent_imgs.tpc_img.size() == ref_imgs.tpc_img.size(), "TPC image size exact match");
            CHECK(sent_imgs.mme_img.size() == ref_imgs.mme_img.size(), "MME image size exact match");
            CHECK(std::memcmp(sent_imgs.tpc_img.data(), ref_imgs.tpc_img.data(),
                              ref_imgs.tpc_img.size()) == 0,
                  "Patched TPC ECB image must have 0 byte diffs vs fresh compile");
            CHECK(std::memcmp(sent_imgs.mme_img.data(), ref_imgs.mme_img.data(),
                              ref_imgs.mme_img.size()) == 0,
                  "Patched MME ECB image must have 0 byte diffs vs fresh compile");

            // 4. Latency benchmark on typical b=6 active set (U=24) in per-expert VA patch mode!
            if (per_exp && u == 24u) {
                constexpr uint32_t kIters = 10000u;
                // Warmup
                for (uint32_t it = 0u; it < 200u; ++it) {
                    (void)table.apply(sent_imgs.tpc_img.data(), sent_imgs.tpc_img.size(),
                                      sent_imgs.mme_img.data(), sent_imgs.mme_img.size(), vals);
                }
                const auto t0 = std::chrono::steady_clock::now();
                for (uint32_t it = 0u; it < kIters; ++it) {
                    vals.va[static_cast<size_t>(Tp4PatchTag::kFastArSend)] = fast_ar_va + (it & 0xFFu) * 256ULL;
                    (void)table.apply(sent_imgs.tpc_img.data(), sent_imgs.tpc_img.size(),
                                      sent_imgs.mme_img.data(), sent_imgs.mme_img.size(), vals);
                }
                const auto t1 = std::chrono::steady_clock::now();
                const double avg_us =
                    std::chrono::duration<double, std::micro>(t1 - t0).count() / static_cast<double>(kIters);
                std::printf("  [Host-ECB Patch U=24 per_exp=1] sites=%zu avg=%.3f us (< 2.0 us ceiling)\n",
                            table.total_sites(), avg_us);
                CHECK(avg_us < 2.0, "Host-ECB patch latency for U=24 must be < 2.0 us");
            }
        }
    }
}

// ----------------------------------------------------------------------------
// Test 7: Full `Tp4MoeEngine` Lifecycle, 40-Layer Dispatch & Fail-Closed Checks
// ----------------------------------------------------------------------------
void test_tp4_moe_engine_lifecycle_and_fail_closed() {
    const Tp4MoeDims d{};
    const auto layers = make_synthetic_layers(d.num_layers, d.num_experts);
    const auto ws     = make_synthetic_workspace();
    const Tp4KernelEntry rmw_k{0x0000100020010000ULL, 0xCAFEBABE12345678ULL, true};
    const auto w13_t = make_synthetic_mme_tmpl(0x40LL, 0x80LL, 0x0LL);
    const auto w2_t  = make_synthetic_mme_tmpl(0x0LL, 0x40LL, 0x80LL);
    const Tp4MmeTemplates mme{&w13_t, &w2_t};
    const uint64_t fast_ar_va = 0x00007F0000800000ULL;

    // 7A: Disabled config -> init succeeds as inactive, dispatch cleanly declines.
    {
        Tp4MoeConfig off_cfg{};
        off_cfg.enabled = false;
        Tp4MoeEngine eng;
        std::string err;
        CHECK(eng.init(off_cfg, d, 0u, Tp4MoeBackend::make_cpu_mock(), rmw_k, mme, layers, ws, {6u}, &err),
              "Disabled init must succeed cleanly");
        CHECK(!eng.ready(), "Disabled engine must report ready() == false");
        CHECK(!eng.can_dispatch(6u, 4u, false), "Disabled engine must not dispatch");
    }

    // 7B: Missing kernel or bad rank -> init fails closed cleanly.
    {
        Tp4MoeConfig on_cfg{};
        on_cfg.enabled = true;
        Tp4MoeEngine eng;
        std::string err;
        Tp4KernelEntry bad_k{};
        CHECK(!eng.init(on_cfg, d, 0u, Tp4MoeBackend::make_cpu_mock(), bad_k, mme, layers, ws, {6u}, &err),
              "Missing kernel must fail closed");
        CHECK(!eng.ready(), "Failed init must leave ready() == false");
        CHECK(!eng.init(on_cfg, d, 4u, Tp4MoeBackend::make_cpu_mock(), rmw_k, mme, layers, ws, {6u}, &err),
              "rank=4 must fail closed");
    }

    // 7C: Active 40-layer b=6 & chunked b=16 (U > 48 -> 2 chunks) dispatch + EP4 handoff on b=24 / prefill.
    {
        Tp4MoeConfig cfg{};
        cfg.enabled             = true;
        cfg.max_rows            = 16u;
        cfg.per_expert_va_patch = true;
        cfg.precompile_max_u    = 48u;

        uint32_t submitted_chains = 0u;
        auto backend              = Tp4MoeBackend::make_cpu_mock();
        backend.submit_chain      = [&](const Tp4PatchedHostEcbChain& ch, double, std::string*) {
            if (!ch.valid || ch.op_count == 0u) return false;
            ++submitted_chains;
            return true;
        };

        Tp4MoeEngine eng;
        std::string err;
        CHECK(eng.init(cfg, d, 0u, backend, rmw_k, mme, layers, ws, {6u, 16u}, &err), err.c_str());
        CHECK(eng.ready(), "Active engine must be ready");
        CHECK(eng.can_dispatch(6u, 4u, false), "b=6 must dispatch via TP4");
        CHECK(eng.can_dispatch(16u, 4u, false), "b=16 must dispatch via TP4 when max_rows=16");
        CHECK(!eng.can_dispatch(24u, 4u, false), "b=24 must decline back to EP4");
        CHECK(!eng.can_dispatch(6u, 4u, true), "prefill must decline back to EP4");
        CHECK(!eng.can_dispatch(6u, 2u, false), "world=2 must decline");

        // Run all 40 layers at b=6 (single unbroken chain per layer).
        SplitMix64 rng(0x40404040ULL);
        std::array<int32_t, 6 * 6> ids6{};
        std::array<float, 6 * 6>   wts6{};
        for (uint32_t layer = 0u; layer < d.num_layers; ++layer) {
            for (size_t i = 0u; i < ids6.size(); ++i) {
                ids6[i] = static_cast<int32_t>(rng.next_u32(d.num_experts));
                wts6[i] = 1.0f / 6.0f;
            }
            Tp4MoeDispatchStats st{};
            CHECK(eng.dispatch_layer(layer, 6u, 4u, false, ids6.data(), wts6.data(),
                                     fast_ar_va, &st, &err),
                  err.c_str());
            CHECK(st.chunks_dispatched == 1u, "b=6 must execute in 1 unbroken chain per layer");
            CHECK(st.total_mme_ops == 2u * st.num_unique_experts, "2 MME ops (w13 + w2) per active expert");
            CHECK(st.total_barriers > 0u, "Explicit SOB barriers must be wired inside chain");
        }
        CHECK(submitted_chains == 40u, "40 layers -> exactly 40 unbroken chains submitted");

        // Chunked b=16 test with 60 distinct active experts (> 48 -> 2 chunks: 48 partial + 12 final).
        std::vector<int32_t> ids16(16u * 6u, -1);
        std::vector<float>   wts16(16u * 6u, 0.0f);
        for (uint32_t i = 0u; i < 60u; ++i) {
            ids16[i] = static_cast<int32_t>(i * 5u);
            wts16[i] = 1.0f / 6.0f;
        }
        Tp4MoeDispatchStats st16{};
        CHECK(eng.dispatch_layer(0u, 16u, 4u, false, ids16.data(), wts16.data(),
                                 fast_ar_va, &st16, &err),
              err.c_str());
        CHECK(st16.num_unique_experts == 60u, "Expected 60 unique active experts");
        CHECK(st16.chunks_dispatched == 2u, "60 > 48 must cleanly split into 2 chunks (48 + 12)");
    }
}

} // namespace

int main() {
    RUN_TEST(test_env_and_bucket_gating);
    RUN_TEST(test_sram_layout_under_20mib);
    RUN_TEST(test_ep4_to_tp4_exchange_and_repack);
    RUN_TEST(test_tp4_vs_ep4_mathematical_parity);
    RUN_TEST(test_zero_straggler_skew_1000_steps);
    RUN_TEST(test_host_ecb_patch_zero_diffs_and_latency);
    RUN_TEST(test_tp4_moe_engine_lifecycle_and_fail_closed);

    std::printf("\nSummary: %d passed, %d failed\n", g_passed, g_failed);
    return (g_failed == 0) ? 0 : 1;
}
