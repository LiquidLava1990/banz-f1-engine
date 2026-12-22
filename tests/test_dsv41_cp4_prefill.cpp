// SPDX-License-Identifier: Apache-2.0
// Dedicated CPU unit & contract test suite for DeepSeek V4.1 CP4 8K Cold Prefill:
//   1. Full 40-layer L0..L39 (including L8 at s_act=4096, T=8192) across all 4 ranks verifying
//      symmetric collective counts, in-bounds indexer/KV offsets, tight-512 rounding, and
//      immediate deadlock-free mesh abort with zero null-VA writes on a Layer 8 rank-2 fault.
//   2. Multi-slot (slot_id > 0) KV/window/index/tail stride parity vs dsv41_views.cpp +
//      canary isolation across adjacent slots + fail-closed bounds checks.
//   3. Full 8K macro-chunk (4 x 2048 = 8192 tokens, unclamped from 2048 total) & Zig-Zag
//      load-balanced causal interval partitioning (1.00x causal balance vs 7.00x contiguous skew).
//   4. Unbroken CP4 Direct-Chain (`BANZ_DSV41_CP4_DIRECT_CHAIN=1`) Host-ECB compilation and
//      4-rank overlapped 40-layer execution at T=8192 with Cp4ProgressGuard symmetry.

#include "banz_dsv41_cp4_direct_chain.hpp"
#include "banz_dsv41_cp4_prefill.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <thread>
#include <unordered_set>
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
        const int before = g_failed;                                                               \
        fn();                                                                                      \
        if (g_failed == before) {                                                                  \
            ++g_passed;                                                                            \
            std::printf("PASS: %s\n", #fn);                                                        \
        }                                                                                          \
    } while (0)

using namespace banz::dsv41;
using namespace banz::dsv41::cp4_chain;

std::vector<Cp4TokenRow> make_rows(uint32_t slot_id, int32_t start_pos, uint32_t count, bool want_logits = true) {
    std::vector<Cp4TokenRow> rows(count);
    for (uint32_t i = 0u; i < count; ++i) {
        rows[i].slot_id     = slot_id;
        rows[i].position    = start_pos + static_cast<int32_t>(i);
        rows[i].token       = static_cast<int32_t>(300u + (i * 13u) % 4096u);
        rows[i].want_logits = want_logits && (i + 1u == count);
    }
    return rows;
}

// Lightweight virtual-VA allocator for full-40-layer 8K topology tests (no gigabyte host allocations).
struct FakeVaAllocator {
    std::atomic<uint64_t> next_va{0x0000100200000000ULL};
    std::atomic<int>      live{0};

    Cp4HbmAllocator make() {
        Cp4HbmAllocator a{};
        a.alloc = [this](uint64_t bytes, std::string*) -> uint64_t {
            const uint64_t aligned = cp4_align_up(std::max<uint64_t>(bytes, 4096ULL), 4096ULL);
            const uint64_t va      = next_va.fetch_add(aligned, std::memory_order_relaxed);
            live.fetch_add(1, std::memory_order_relaxed);
            return va;
        };
        a.free = [this](uint64_t va) {
            if (va != 0ULL) live.fetch_sub(1, std::memory_order_relaxed);
        };
        return a;
    }
};

// Mock RoCE collective recording every RDMA write and enforcing non-zero VA invariants.
struct MockRoceMesh {
    size_t                                 slot_bytes = 65536u;
    std::array<std::array<uint64_t, 4>, 4> rx_vas{};
    std::atomic<uint64_t>                  rdma_writes{0ULL};
    std::atomic<uint64_t>                  null_va_violations{0ULL};

    MockRoceMesh() {
        uint64_t va = 0x0000100800000000ULL;
        for (uint32_t d = 0u; d < 4u; ++d) {
            for (uint32_t s = 0u; s < 4u; ++s) {
                rx_vas[d][s] = va;
                va += 1048576ULL;
            }
        }
    }
    size_t   rx_slot_bytes() const noexcept { return slot_bytes; }
    uint64_t roce_peer_rx_va(uint32_t dst_rank, uint32_t src_rank) const noexcept { return rx_vas[dst_rank][src_rank]; }
    bool     rdma_write_striped(uint32_t, uint32_t, uint64_t src_va, uint64_t dst_va,
                                uint32_t bytes, uint16_t, double, std::string* err) {
        if (src_va == 0ULL || dst_va == 0ULL || dst_va < 0x100000000ULL || bytes == 0u) {
            null_va_violations.fetch_add(1ULL, std::memory_order_relaxed);
            if (err != nullptr) *err = "MockRoceMesh: invalid or low VA in rdma_write_striped";
            return false;
        }
        rdma_writes.fetch_add(1ULL, std::memory_order_relaxed);
        return true;
    }
};

std::vector<Cp4LayerKvTarget> make_dsv41_kv_targets_40l(const Cp4ModelDims& d,
                                                        uint32_t max_slots,
                                                        uint32_t max_context_tokens) {
    std::vector<Cp4LayerKvTarget> targets(d.num_layers);
    const uint32_t ring_rows = d.sliding_window + kCp4DefaultMaxTp; // 128 + 2048 = 2176
    const uint32_t ring_blk  = cp4_align_up_u32(ring_rows, d.kv_block_tokens); // 2176
    // Layout matching dsv41_views.cpp: 40 rings + 4 compressed KV source regions per slot.
    uint32_t cur_row = 0u;
    std::vector<uint32_t> ring_at(d.num_layers, 0u);
    std::vector<uint32_t> comp_at(d.num_layers, 0u);
    std::vector<uint32_t> comp_rows(d.num_layers, 0u);
    for (uint32_t li = 0u; li < d.num_layers; ++li) {
        ring_at[li] = cur_row;
        cur_row += ring_blk;
        if (d.is_kv_source(li)) {
            const uint32_t r    = d.compress_ratio(li);
            const uint32_t b_r  = d.kv_block_tokens / r;
            const uint32_t nblk = cp4_ceil_div_u32(max_context_tokens / r, b_r);
            comp_at[li]         = cur_row;
            comp_rows[li]       = nblk * b_r;
            cur_row += cp4_align_up_u32(comp_rows[li], d.kv_block_tokens);
        }
    }
    const uint32_t pool_rows_per_slot = cur_row;
    const uint64_t pool_va            = 0x0000100400000000ULL;
    const uint64_t idx_base_va        = 0x0000100500000000ULL;
    const uint64_t tail_base_va       = 0x0000100600000000ULL;

    for (uint32_t li = 0u; li < d.num_layers; ++li) {
        Cp4LayerKvTarget& kv   = targets[li];
        kv.layer               = static_cast<int32_t>(li);
        kv.kv_source           = d.kv_source_of(li);
        kv.kv_row              = d.kv_lora_rank;
        kv.window              = d.sliding_window;
        kv.ring                = ring_rows;
        kv.ratio               = d.is_kv_source(li) ? d.compress_ratio(li) : 0u;
        kv.read_ratio          = d.compress_ratio(li);
        kv.pool_rows_per_slot  = pool_rows_per_slot;
        kv.kv_block_tokens     = d.kv_block_tokens;
        kv.pool_va             = pool_va;
        kv.cache_va            = pool_va + uint64_t(ring_at[li]) * d.kv_lora_rank * 2ULL;
        kv.max_slots           = max_slots;
        if (kv.ratio > 0u) {
            const uint32_t b_r  = d.kv_block_tokens / kv.ratio;
            const uint32_t nblk = comp_rows[li] / b_r;
            kv.write_block_table.resize(nblk);
            for (uint32_t b = 0u; b < nblk; ++b) {
                kv.write_block_table[b] = static_cast<int32_t>(comp_at[li] / b_r + b);
            }
            if (kv.ratio == 2u) {
                kv.tail_ring      = d.compressor_tail_ring;
                kv.kv_state_va    = tail_base_va + uint64_t(li) * 0x00100000ULL;
                kv.score_state_va = tail_base_va + uint64_t(li) * 0x00100000ULL + 0x00080000ULL;
            }
        }
        // Populate index key pool metadata on ALL 8 index-source layers (L2, L8, L14, L20, L24, L28, L32, L36).
        if (d.is_index_source(li)) {
            const int32_t  ksrc = d.kv_source_of(li);
            const uint32_t kr   = d.compress_ratio(static_cast<uint32_t>(ksrc));
            const uint32_t b_r  = d.kv_block_tokens / kr;
            kv.idx_key_source      = ksrc;
            kv.idx_ratio           = kr;
            kv.idx_head_dim        = d.idx_head_dim;
            kv.idx_blocks_per_slot = cp4_ceil_div_u32(max_context_tokens / kr, b_r);
            kv.idx_keys_va         = idx_base_va + uint64_t(ksrc) * 0x04000000ULL;
        }
    }
    return targets;
}

// ============================================================================
// Test 1: Full L0..L39 (including L8 s_act=4096, T=8192) across all 4 ranks
//         + symmetric collective count + immediate deadlock-free abort on fault
// ============================================================================

void test_l0_to_l39_l8_sact4096_all_4_ranks_symmetric_collectives() {
    const Cp4ModelDims d{}; // Full 40-layer DeepSeek V4.1 1214
    Cp4Config cfg{};
    cfg.enabled         = true;
    cfg.min_tokens      = 4096u;
    cfg.slice_rows      = 512u;
    cfg.max_tp_per_rank = 2048u; // Full 8K macro-chunk: 4 x 2048 = 8192 tokens

    const uint32_t max_slots   = 8u;
    const uint32_t max_context = 16384u;
    const auto kv_targets      = make_dsv41_kv_targets_40l(d, max_slots, max_context);
    const auto rows            = make_rows(/*slot_id=*/2u, /*start_pos=*/0, /*count=*/8192u, /*want_logits=*/true);

    const Cp4SplitPlan plan = plan_cp4_prefill(cfg, kCp4WorldSize, rows.data(), rows.size(), /*mtp=*/true, max_context);
    CHECK(plan.eligible, "8192-token prompt must be eligible for CP4");
    CHECK(plan.rounds.size() == 1u, "8192 tokens must run as ONE full 8K macro-chunk round (4 x 2048)");
    CHECK(plan.rounds[0].tp_per_rank == 2048u && plan.rounds[0].round_tokens == 8192u, "Tp=2048, round=8192");
    CHECK(plan.slot_id == 2u, "slot_id=2 preserved");

    // 1a. Verify ALL 8 index-source layers (L2, L8, L14, L20, L24, L28, L32, L36) across ALL 4 ranks!
    const uint64_t pool_va  = 0x0000100300000000ULL;
    const uint64_t pool_cap = std::max<uint64_t>(uint64_t(8192u) * d.hidden_size * sizeof(float),
                                                 uint64_t(kCp4WorldSize) * 16384ULL * 2048ULL * sizeof(uint16_t));
    for (uint32_t li : d.index_source_layers) {
        const Cp4LayerKvTarget& kv = kv_targets[li];
        const bool use_cand        = (li > 20u);
        const uint32_t ratio       = d.compress_ratio(li);
        const uint32_t full_slots  = use_cand ? 16384u : (max_context / ratio);
        CHECK(kv.index_key_rows_per_slot() == max_context / ratio,
              "every index-source layer (including L24..L36) must report exact index key rows per slot");
        for (uint32_t rank = 0u; rank < kCp4WorldSize; ++rank) {
            Cp4IndexScoreInputs in{};
            in.pos_beg           = plan.rounds[0].rank_start_pos(rank);
            in.tp_per_rank       = 2048u;
            in.bucket_rows       = 2048u;
            in.ratio             = ratio;
            in.use_cand          = use_cand;
            in.cand_blocks       = 2048u;
            in.full_slots        = full_slots;
            in.pool_base_va      = pool_va;
            in.pool_cap_bytes    = pool_cap;
            in.key_rows_per_slot = kv.index_key_rows_per_slot();
            in.tpc_cores         = 24u;

            const Cp4IndexScorePlan sp = plan_cp4_index_scores(in);
            CHECK(sp.ok, sp.why.c_str());
            CHECK(sp.slot_va[3] + sp.shard_bytes <= pool_va + pool_cap, "4 score planes stay in-bounds");
            CHECK(sp.grid0 == sp.s_act / 128u && sp.grid1 == 2048u && sp.box1 == 86u, "24-TPC score grid valid");
            // Explicitly verify Layer 8 (s_act=4096 on ranks 2 & 3, in-bounds index keys on all 4 ranks).
            if (li == 8u) {
                if (rank == 0u) CHECK(sp.s_act == 1024u && sp.max_comp == 1024u, "L8 rank 0 s_act=1024");
                if (rank == 1u) CHECK(sp.s_act == 2048u && sp.max_comp == 2048u, "L8 rank 1 s_act=2048");
                if (rank == 2u) CHECK(sp.s_act == 4096u && sp.max_comp == 3072u, "L8 rank 2 s_act=4096");
                if (rank == 3u) CHECK(sp.s_act == 4096u && sp.max_comp == 4096u, "L8 rank 3 s_act=4096");
                // Tight 512-slot mode saves 25% on rank 2 (3072 instead of 4096).
                in.tight_512_slots = true;
                const Cp4IndexScorePlan tight = plan_cp4_index_scores(in);
                CHECK(tight.ok, tight.why.c_str());
                if (rank == 2u) CHECK(tight.s_act == 3072u, "L8 rank 2 tight-512 s_act=3072 (-25% vs 4096)");
                if (rank == 3u) CHECK(tight.s_act == 4096u, "L8 rank 3 tight-512 s_act=4096");
            }
            // Verify every compressed index key up to max_comp - 1 resolves in-bounds for slot_id=2.
            CHECK(kv.index_key_row_va(2u, sp.max_comp - 1u) != 0ULL, "last reachable index key VA must be non-zero");
        }
    }

    // 1b. Run all 40 layers across 4 real threads using make_roce_cp4_collectives and verify exact collective symmetry!
    MockRoceMesh roce;
    Cp4MeshSync  mesh(kCp4WorldSize, /*timeout_ms=*/5000ULL);
    FakeVaAllocator va_alloc;
    auto alloc = va_alloc.make();

    std::array<Cp4PrefillEngine, 4> engines;
    std::array<bool, 4>             run_ok{};
    std::array<std::string, 4>      run_err;
    std::array<uint32_t, 4>         l8_seen{};
    std::atomic<uint64_t>           local_copy_bad_va{0ULL};

    auto run_4rank = [&](bool inject_l8_rank2_fault) {
        run_ok.fill(false);
        l8_seen.fill(0u);
        for (auto& s : run_err) s.clear();
        mesh.reset_abort();
        roce.null_va_violations.store(0ULL);
        local_copy_bad_va.store(0ULL);

        std::array<std::thread, 4> thrs;
        for (uint32_t r = 0u; r < kCp4WorldSize; ++r) {
            thrs[r] = std::thread([&, r]() {
                auto local_copy = [&](uint32_t, uint64_t dst_va, uint64_t src_va, uint64_t bytes, std::string* e) {
                    if (dst_va == 0ULL || src_va == 0ULL || dst_va < 0x100000000ULL || bytes == 0ULL) {
                        local_copy_bad_va.fetch_add(1ULL, std::memory_order_relaxed);
                        if (e != nullptr) *e = "bad local_copy VA";
                        return false;
                    }
                    return true;
                };
                auto reduce4 = [](uint32_t, const std::array<uint64_t, 4>& slots, uint64_t dst_va, size_t, std::string*) {
                    return dst_va != 0ULL && slots[0] != 0ULL && slots[1] != 0ULL && slots[2] != 0ULL && slots[3] != 0ULL;
                };
                Cp4CollectiveOps coll = make_roce_cp4_collectives(roce, mesh, local_copy, reduce4, 5000.0);

                std::vector<Cp4LocalLayerWeights> lw(d.num_layers);
                for (uint32_t li = 0u; li < d.num_layers; ++li) {
                    const uint64_t base      = 0x0000100100000000ULL + (uint64_t(r) * 64ULL + li) * 0x00100000ULL;
                    lw[li].qb_f8_va          = base + 0x1000ULL;
                    lw[li].qb_scale_va       = base + 0x2000ULL;
                    lw[li].wo_a_f8_va        = base + 0x3000ULL;
                    lw[li].wo_a_scale_va     = base + 0x4000ULL;
                    lw[li].wo_b_f8_va        = base + 0x5000ULL;
                    lw[li].wo_b_scale_va     = base + 0x6000ULL;
                    lw[li].attn_sink_va      = base + 0x7000ULL;
                    lw[li].shared_up_f8_va   = base + 0x8000ULL;
                    lw[li].shared_up_scale_va = base + 0x9000ULL;
                    lw[li].shared_dn_f8_va   = base + 0xA000ULL;
                    lw[li].shared_dn_scale_va = base + 0xB000ULL;
                    if (d.is_index_source(li)) {
                        lw[li].idx_wq_b_f8_va    = base + 0xC000ULL;
                        lw[li].idx_wq_b_scale_va = base + 0xD000ULL;
                        lw[li].idx_wproj_bf16_va = base + 0xE000ULL;
                    }
                }
                if (!engines[r].is_ready()) {
                    const uint64_t free_hbm = 16ULL * 1024ULL * 1024ULL * 1024ULL;
                    if (!engines[r].init(d, cfg, r, kCp4WorldSize, free_hbm, lw, alloc, coll, mesh, &run_err[r])) {
                        return;
                    }
                }

                Cp4LayerOps ops{};
                ops.run_embed = [](uint32_t, const int32_t*, uint32_t, uint32_t, uint64_t, std::string*) { return true; };
                ops.run_engram = [](uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint64_t, std::string*) {
                    return true;
                };
                ops.run_kv_source_local = [](uint32_t, uint32_t, uint32_t, const Cp4RoundSpan&, uint64_t, uint64_t,
                                             uint64_t, const Cp4LayerKvTarget&, std::string*) { return true; };
                ops.scatter_kv_to_tp4_pool = [](uint32_t, uint32_t, uint32_t slot_id, const Cp4RoundSpan& rd, uint64_t,
                                                uint64_t, const Cp4LayerKvTarget& kv, std::string* e) {
                    const uint32_t total_comp = rd.round_tokens / std::max<uint32_t>(1u, kv.ratio);
                    if (kv.compressed_kv_row_va(slot_id, total_comp - 1u) == 0ULL ||
                        kv.index_key_row_va(slot_id, total_comp - 1u) == 0ULL) {
                        if (e != nullptr) *e = "scatter_kv_to_tp4_pool: out-of-bounds KV/index VA";
                        return false;
                    }
                    return true;
                };
                ops.compute_window_tail = [](uint32_t, uint32_t, const Cp4RoundSpan&, uint64_t, uint64_t,
                                             std::string*) { return true; };
                ops.scatter_window_ring = [](uint32_t, uint32_t, uint32_t slot_id, const Cp4RoundSpan& rd, uint64_t,
                                             const Cp4LayerKvTarget& kv, std::string* e) {
                    const uint32_t last_pos = rd.start_pos + rd.round_tokens - 1u;
                    if (kv.window_ring_row_va(slot_id, last_pos) == 0ULL) {
                        if (e != nullptr) *e = "scatter_window_ring: null ring VA";
                        return false;
                    }
                    return true;
                };
                ops.run_attn_64h_local = [&, r, inject_l8_rank2_fault](
                                             uint32_t, uint32_t li, uint32_t, const Cp4RoundSpan& rd,
                                             const Cp4LayerWeightView&, const Cp4LayerKvTarget& kv,
                                             uint64_t, uint64_t, std::string* e) {
                    if (li == 8u) {
                        l8_seen[r] = 1u;
                        Cp4IndexScoreInputs in{};
                        in.pos_beg           = rd.rank_start_pos(r);
                        in.tp_per_rank       = rd.tp_per_rank;
                        in.bucket_rows       = rd.tp_per_rank;
                        in.ratio             = 2u;
                        in.full_slots        = max_context / 2u;
                        in.pool_base_va      = engines[r].workspace().moe_acc_f32_va;
                        in.pool_cap_bytes    = engines[r].workspace().moe_acc_f32_bytes;
                        in.key_rows_per_slot = kv.index_key_rows_per_slot();
                        const Cp4IndexScorePlan sp = plan_cp4_index_scores(in);
                        if (!sp.ok) {
                            if (e != nullptr) *e = sp.why;
                            return false;
                        }
                        if (inject_l8_rank2_fault && r == 2u) {
                            if (e != nullptr) *e = "injected L8 rank 2 s=0 idx_score fault at s_act=4096";
                            return false;
                        }
                    }
                    return true;
                };
                ops.run_ffn_prep_and_route = [](uint32_t, uint32_t, const Cp4RoundSpan&, uint64_t, uint64_t, uint64_t,
                                                uint64_t, uint64_t, std::string*) { return true; };
                ops.run_shared_expert_slices = [](uint32_t, uint32_t, const Cp4RoundSpan&, uint32_t, uint32_t,
                                                  const Cp4LayerWeightView&, uint64_t, uint64_t, uint64_t,
                                                  std::string*) { return true; };
                ops.run_global_moe_local_experts = [](uint32_t, uint32_t, const Cp4RoundSpan&, uint64_t, uint64_t,
                                                      uint64_t, uint64_t, uint64_t, std::string*) { return true; };
                ops.run_ffn_combine_post = [](uint32_t, uint32_t, const Cp4RoundSpan&, uint64_t, uint64_t, uint64_t,
                                              std::string*) { return true; };
                ops.capture_mtp_tap = [](uint32_t, uint32_t, const Cp4RoundSpan&, uint64_t, std::string*) {
                    return true;
                };
                ops.run_final_lm_head = [](uint32_t, const Cp4RoundSpan&, uint64_t, std::string*) { return true; };

                run_ok[r] = engines[r].run_prefill_4rank(plan.slot_id, rows.data(), plan.rounds[0], kv_targets, ops,
                                                         coll, &run_err[r]);
            });
        }
        for (auto& t : thrs) t.join();
    };

    // Normal full 40-layer 8K run: ALL 4 ranks pass with IDENTICAL collective counts!
    run_4rank(/*inject_l8_rank2_fault=*/false);
    // Expected collectives over 40 layers:
    //   - ag: 4 KV-source * 2 (comp + idxk) + 40 win_tail + 40 * 4 MoE = 8 + 40 + 160 = 208
    //   - rs: 40 layers = 40
    //   - bcast: 3 ratio-2 KV-sources (L2, L8, L14) * 2 (kv_state + score_state) + 1 final_lm_head = 7
    for (uint32_t r = 0u; r < kCp4WorldSize; ++r) {
        CHECK(run_ok[r], run_err[r].c_str());
        CHECK(l8_seen[r] == 1u, "all 4 ranks executed Layer 8");
        CHECK(engines[r].stats().collective_ag_calls == 208ULL, "symmetric allgather count = 208 on all 4 ranks");
        CHECK(engines[r].stats().collective_rs_calls == 40ULL, "symmetric reduce_scatter count = 40 on all 4 ranks");
        CHECK(engines[r].stats().collective_bcast_calls == 7ULL, "symmetric broadcast count = 7 on all 4 ranks");
    }
    CHECK(roce.null_va_violations.load() == 0ULL && local_copy_bad_va.load() == 0ULL,
          "zero invalid/null VA operations across all 40 layers");

    // Injected Layer 8 rank-2 fault: peers MUST wake immediately (< 1000 ms, NOT 5000 ms timeout) with 0 null-VA writes!
    const auto t0 = std::chrono::steady_clock::now();
    run_4rank(/*inject_l8_rank2_fault=*/true);
    const double fail_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    CHECK(fail_ms < 1000.0, "L8 rank-2 fault must wake peer ranks immediately via mesh abort (no barrier hang)");
    for (uint32_t r = 0u; r < kCp4WorldSize; ++r) {
        CHECK(!run_ok[r], "all 4 ranks must fail cleanly when rank 2 faults at L8");
    }
    CHECK(roce.null_va_violations.load() == 0ULL && local_copy_bad_va.load() == 0ULL,
          "zero null-VA local_copy or RDMA writes after mesh abort");

    // Recovery after reset_abort(): next 40-layer 8K round must succeed cleanly!
    run_4rank(/*inject_l8_rank2_fault=*/false);
    for (uint32_t r = 0u; r < kCp4WorldSize; ++r) {
        CHECK(run_ok[r], "mesh recovers cleanly after reset_abort()");
        engines[r].shutdown(&alloc);
    }
    CHECK(va_alloc.live.load() == 0, "0 leaked HBM slabs after shutdown");
}

// ============================================================================
// Test 2: Multi-Slot KV / Window / Indexer / Tail Stride Parity & Isolation
// ============================================================================

void test_multislot_kv_stride_parity_and_bounds() {
    constexpr uint32_t kSlots       = 8u;
    constexpr uint32_t kKvRow       = 512u;
    constexpr uint32_t kIdxDim      = 128u;
    constexpr uint32_t kRing        = 2176u;
    constexpr uint32_t kBlockToks   = 128u;
    constexpr uint32_t kRatio       = 2u;
    constexpr uint32_t kBlkRows     = kBlockToks / kRatio; // 64
    constexpr uint32_t kCompBlocks   = 64u;     // 4096 compressed rows -> 8192 tokens
    constexpr uint32_t kPoolRowsSlot = 16384u;  // Multiple of 128 & 64

    // Verify per_slot_pool_rows reverses dw::page_slots scaling (`slots * r.pool.rows -> r.pool.rows`).
    CHECK(Cp4LayerKvTarget::per_slot_pool_rows(kPoolRowsSlot * kSlots, kSlots) == kPoolRowsSlot,
          "per_slot_pool_rows normalizes page_slots-scaled pool_rows");
    CHECK(Cp4LayerKvTarget::per_slot_pool_rows(kPoolRowsSlot, 1u) == kPoolRowsSlot,
          "per_slot_pool_rows preserves single-slot pool_rows");

    // Backing host buffers representing multi-slot HBM slabs with canary sentinel 0xBEEF.
    constexpr uint32_t kTestSlots   = 5u;
    constexpr uint32_t kSmallPoolR  = 512u; // 256 ring rows + 4 compressed blocks (256 rows) per slot
    constexpr uint32_t kSmallRing   = 256u;
    constexpr uint32_t kSmallKvRow  = 16u;
    constexpr uint32_t kSmallIdxDim = 8u;
    constexpr uint32_t kSmallIdxBlk = 4u;   // 4 * 64 = 256 compressed index key rows per slot
    constexpr uint32_t kSmallTailR  = 36u;

    std::vector<uint16_t> pool_mem(size_t(kTestSlots) * kSmallPoolR * kSmallKvRow, 0xBEEFu);
    std::vector<uint16_t> idx_mem(size_t(kTestSlots) * kSmallIdxBlk * kBlkRows * kSmallIdxDim, 0xBEEFu);
    std::vector<float>    ks_mem(size_t(kTestSlots) * kSmallTailR * kSmallKvRow, -99.0f);
    std::vector<float>    ss_mem(size_t(kTestSlots) * kSmallTailR * kSmallKvRow, -88.0f);

    Cp4LayerKvTarget kv{};
    kv.layer               = 8;
    kv.kv_source           = 8;
    kv.kv_row              = kSmallKvRow;
    kv.window              = 128u;
    kv.ring                = kSmallRing;
    kv.ratio               = kRatio;
    kv.read_ratio          = kRatio;
    kv.pool_rows_per_slot  = kSmallPoolR;
    kv.kv_block_tokens     = kBlockToks;
    kv.pool_va             = reinterpret_cast<uint64_t>(pool_mem.data());
    kv.cache_va            = kv.pool_va; // Ring at row 0 of each slot
    kv.write_block_table   = {4, 5, 6, 7}; // Compressed blocks at rows [256..512) of slot 0
    kv.idx_head_dim        = kSmallIdxDim;
    kv.idx_blocks_per_slot = kSmallIdxBlk;
    kv.idx_keys_va         = reinterpret_cast<uint64_t>(idx_mem.data());
    kv.idx_key_source      = 8;
    kv.idx_ratio           = kRatio;
    kv.tail_ring           = kSmallTailR;
    kv.kv_state_va         = reinterpret_cast<uint64_t>(ks_mem.data());
    kv.score_state_va      = reinterpret_cast<uint64_t>(ss_mem.data());
    kv.max_slots           = kTestSlots;

    // 2a. Exact address formula parity vs dsv41_views.cpp for every slot_id in [0 .. kTestSlots - 1].
    for (uint32_t sl = 0u; sl < kTestSlots; ++sl) {
        const uint64_t slot_pool_off = uint64_t(sl) * kSmallPoolR * kSmallKvRow * 2ULL;
        CHECK(kv.slot_pool_base_va(sl) == kv.pool_va + slot_pool_off, "slot_pool_base_va matches slot stride");
        for (uint32_t pos : {0u, 127u, 255u, 511u, 1023u}) {
            const uint64_t exp_win = kv.cache_va + slot_pool_off + uint64_t(pos % kSmallRing) * kSmallKvRow * 2ULL;
            CHECK(kv.window_ring_row_va(sl, pos) == exp_win, "window_ring_row_va matches dsv41_views::ring_view");
        }
        for (uint32_t ci : {0u, 63u, 64u, 191u, 255u}) {
            const uint32_t lb     = ci / kBlkRows;
            const uint32_t in_blk = ci % kBlkRows;
            const uint64_t pblk   = uint64_t(kv.write_block_table[lb]) + uint64_t(sl) * (kSmallPoolR / kBlkRows);
            const uint64_t exp_c  = kv.pool_va + (pblk * kBlkRows + in_blk) * kSmallKvRow * 2ULL;
            CHECK(kv.compressed_kv_row_va(sl, ci) == exp_c, "compressed_kv_row_va matches dsv41_views::slot_table");

            const uint64_t idx_slot_rows = uint64_t(kSmallIdxBlk) * kBlkRows;
            const uint64_t exp_i         = kv.idx_keys_va + (uint64_t(sl) * idx_slot_rows + ci) * kSmallIdxDim * 2ULL;
            CHECK(kv.index_key_row_va(sl, ci) == exp_i, "index_key_row_va matches dsv41_views::key_slot_table");
        }
        const uint64_t tail_off = uint64_t(sl) * kSmallTailR * kSmallKvRow * sizeof(float);
        CHECK(kv.kv_state_slot_va(sl) == kv.kv_state_va + tail_off, "kv_state_slot_va matches provide_tails");
        CHECK(kv.score_state_slot_va(sl) == kv.score_state_va + tail_off, "score_state_slot_va matches provide_tails");
    }

    // 2b. Write exclusively into slot_id = 3 and verify ZERO corruption of canary bytes in slots 0, 1, 2, 4!
    constexpr uint32_t kTargetSlot = 3u;
    for (uint32_t p = 0u; p < kSmallRing; ++p) {
        auto* dst = reinterpret_cast<uint16_t*>(kv.window_ring_row_va(kTargetSlot, p));
        for (uint32_t j = 0u; j < kSmallKvRow; ++j) dst[j] = static_cast<uint16_t>(0x3000u + p);
    }
    for (uint32_t ci = 0u; ci < kSmallIdxBlk * kBlkRows; ++ci) {
        auto* c_dst = reinterpret_cast<uint16_t*>(kv.compressed_kv_row_va(kTargetSlot, ci));
        for (uint32_t j = 0u; j < kSmallKvRow; ++j) c_dst[j] = static_cast<uint16_t>(0x4000u + ci);
        auto* i_dst = reinterpret_cast<uint16_t*>(kv.index_key_row_va(kTargetSlot, ci));
        for (uint32_t j = 0u; j < kSmallIdxDim; ++j) i_dst[j] = static_cast<uint16_t>(0x5000u + ci);
    }
    auto* ks3 = reinterpret_cast<float*>(kv.kv_state_slot_va(kTargetSlot));
    auto* ss3 = reinterpret_cast<float*>(kv.score_state_slot_va(kTargetSlot));
    for (uint32_t i = 0u; i < kSmallTailR * kSmallKvRow; ++i) {
        ks3[i] = 3.25f;
        ss3[i] = 3.75f;
    }

    for (uint32_t sl = 0u; sl < kTestSlots; ++sl) {
        if (sl == kTargetSlot) continue;
        const size_t p_beg = size_t(sl) * kSmallPoolR * kSmallKvRow;
        for (size_t i = 0u; i < size_t(kSmallPoolR) * kSmallKvRow; ++i) {
            CHECK(pool_mem[p_beg + i] == 0xBEEFu, "neighboring KV/window slot must remain 100% untouched");
        }
        const size_t i_beg = size_t(sl) * kSmallIdxBlk * kBlkRows * kSmallIdxDim;
        for (size_t i = 0u; i < size_t(kSmallIdxBlk) * kBlkRows * kSmallIdxDim; ++i) {
            CHECK(idx_mem[i_beg + i] == 0xBEEFu, "neighboring index-key slot must remain 100% untouched");
        }
        const size_t t_beg = size_t(sl) * kSmallTailR * kSmallKvRow;
        for (size_t i = 0u; i < size_t(kSmallTailR) * kSmallKvRow; ++i) {
            CHECK(ks_mem[t_beg + i] == -99.0f && ss_mem[t_beg + i] == -88.0f,
                  "neighboring compressor tail slot must remain 100% untouched");
        }
    }

    // 2c. Fail-closed bounds checks (preventing cross-slot overflow and slot-0 aliasing!).
    CHECK(kv.index_key_row_va(0u, kSmallIdxBlk * kBlkRows) == 0ULL,
          "comp_idx == slot_rows must fail closed instead of overflowing into slot 1");
    CHECK(kv.window_ring_row_va(kTestSlots, 0u) == 0ULL, "slot_id >= max_slots must fail closed (window)");
    CHECK(kv.compressed_kv_row_va(kTestSlots, 0u) == 0ULL, "slot_id >= max_slots must fail closed (compressed KV)");
    CHECK(kv.index_key_row_va(kTestSlots, 0u) == 0ULL, "slot_id >= max_slots must fail closed (index keys)");
    CHECK(kv.kv_state_slot_va(kTestSlots) == 0ULL && kv.score_state_slot_va(kTestSlots) == 0ULL,
          "slot_id >= max_slots must fail closed (compressor tails)");

    Cp4LayerKvTarget bad_stride = kv;
    bad_stride.pool_rows_per_slot = 0u;
    CHECK(bad_stride.window_ring_row_va(1u, 0u) == 0ULL, "slot_id > 0 with pool_rows_per_slot == 0 must fail closed");
    CHECK(bad_stride.compressed_kv_row_va(1u, 0u) == 0ULL, "slot_id > 0 with pool_rows_per_slot == 0 must fail closed");
    CHECK(bad_stride.slot_pool_base_va(1u) == 0ULL, "slot_pool_base_va with pool_rows_per_slot == 0 must fail closed");

    bad_stride.pool_rows_per_slot = kSmallPoolR + 17u; // Not a multiple of block_rows=64
    CHECK(bad_stride.compressed_kv_row_va(1u, 0u) == 0ULL,
          "misaligned pool_rows_per_slot % block_rows != 0 must fail closed for slot_id > 0");

    bad_stride = kv;
    bad_stride.tail_ring = 0u;
    CHECK(bad_stride.kv_state_slot_va(1u) == 0ULL && bad_stride.score_state_slot_va(1u) == 0ULL,
          "slot_id > 0 with tail_ring == 0 must fail closed instead of aliasing slot 0");

    // 2d. Non-KV-source indexer layer (L24..L36) inheriting L20 (ratio=1) via idx_ratio.
    Cp4LayerKvTarget l24{};
    l24.layer               = 24;
    l24.kv_source           = 20;
    l24.ratio               = 0u; // Not a KV-source layer
    l24.idx_key_source      = 20;
    l24.idx_ratio           = 1u;
    l24.kv_block_tokens     = kBlockToks;
    l24.idx_head_dim        = kIdxDim;
    l24.idx_blocks_per_slot = kCompBlocks; // 64 * 128 = 8192 rows/slot
    l24.idx_keys_va         = 0x0000100700000000ULL;
    l24.max_slots           = kSlots;
    CHECK(l24.index_key_rows_per_slot() == 8192u, "L24 inherits exact 8192 index key rows/slot from L20");
    CHECK(l24.index_key_row_va(3u, 8191u) == l24.idx_keys_va + (3ULL * 8192ULL + 8191ULL) * kIdxDim * 2ULL,
          "L24 multi-slot index key VA matches L20 pool");
    CHECK(l24.index_key_row_va(3u, 8192u) == 0ULL, "L24 out-of-bounds comp_idx fails closed");
    (void)kKvRow;
    (void)kRing;
}

// ============================================================================
// Test 3: Full 8K Macro-Chunk (Unclamped) & Zig-Zag Load-Balanced Assignment
// ============================================================================

void test_full_8k_macro_chunk_and_zigzag_causal_balance() {
    // Verify Zig-Zag defaults safely OFF in Cp4Config and from_env() when env is unset.
    if (std::getenv("BANZ_DSV41_CP4_ZIGZAG") == nullptr) {
        CHECK(!Cp4Config{}.zigzag_causal && !Cp4Config::from_env().zigzag_causal,
              "BANZ_DSV41_CP4_ZIGZAG must default to false (kContiguous)");
    }
    // Full 8K macro-chunk: max_bucket=2048, ring=2176 (128+2048) -> Tp=2048 (4 x 2048 = 8192 tokens/round!).
    CHECK(resolve_cp4_max_tp_per_rank(2048u, 2048u, 2176u, 128u) == 2048u,
          "full 8K macro-chunk resolves to Tp=2048/rank (8192 total)");
    CHECK(resolve_cp4_max_tp_per_rank(2048u, 2048u, 640u, 128u) == 512u,
          "small ring (128+512) safely clamps Tp to 512 without wrapping window");
    CHECK(resolve_cp4_max_tp_per_rank(2048u, 2048u, 128u, 128u) == 0u,
          "ring with zero headroom fails closed");

    Cp4Config cfg{};
    cfg.enabled         = true;
    cfg.min_tokens      = 4096u;
    cfg.slice_rows      = 512u;
    cfg.max_tp_per_rank = 2048u;
    cfg.zigzag_causal   = true;

    const auto rows = make_rows(/*slot_id=*/1u, /*start_pos=*/0, /*count=*/8192u, /*want_logits=*/true);
    const Cp4SplitPlan plan = plan_cp4_prefill(cfg, kCp4WorldSize, rows.data(), rows.size(), /*mtp=*/true);
    CHECK(plan.eligible && plan.rounds.size() == 1u, "8192 tokens -> 1 Zig-Zag CP4 round");

    const Cp4RoundSpan& rd = plan.rounds[0];
    CHECK(rd.is_zigzag() && rd.interval_count() == 2u, "Zig-Zag active with 2 balanced halves per rank");
    CHECK(rd.last_token_owner_rank() == 0u && rd.tail_owner_rank() == 0u,
          "Rank 0 owns chunk 7 [7168..8192) -> final token & compressor tail owner");

    // Verify 100% disjoint, gap-free coverage of [0 .. 8192) and exact 1.00x causal load balance!
    std::vector<uint8_t> covered(8192u, 0u);
    for (uint32_t r = 0u; r < kCp4WorldSize; ++r) {
        const Cp4TokenInterval h0 = rd.rank_interval(r, 0u);
        const Cp4TokenInterval h1 = rd.rank_interval(r, 1u);
        CHECK(h0.count == 1024u && h1.count == 1024u, "each half is 1024 tokens (even, multiple of 64)");
        CHECK(h0.chunk_id == r && h1.chunk_id == (7u - r), "rank r owns {chunk r, chunk 7-r}");
        CHECK(rd.chunk_owner_rank(h0.chunk_id) == r && rd.chunk_local_half(h0.chunk_id) == 0u, "chunk_owner_rank h0");
        CHECK(rd.chunk_owner_rank(h1.chunk_id) == r && rd.chunk_local_half(h1.chunk_id) == 1u, "chunk_owner_rank h1");
        CHECK(std::abs(rd.rank_avg_causal_len(r) - 4096.5) < 1e-9,
              "Zig-Zag must balance average causal length to exact 4096.5 on ALL 4 ranks (1.00x skew!)");
        for (uint32_t j = 0u; j < rd.tp_per_rank; ++j) {
            const uint32_t gpos = rd.local_to_global_pos(r, j);
            const uint32_t bidx = rd.local_to_batch_idx(r, j);
            CHECK(gpos < 8192u && bidx == gpos && covered[gpos] == 0u, "every global token owned exactly once");
            covered[gpos] = 1u;
        }
    }
    for (uint8_t c : covered) CHECK(c == 1u, "all 8192 tokens covered with zero gaps");

    // Compare contiguous skew: rank 3 avg causal length (7168.5) is ~7.0x rank 0 (1024.5).
    Cp4Config contig_cfg = cfg;
    contig_cfg.zigzag_causal = false;
    const Cp4SplitPlan cplan = plan_cp4_prefill(contig_cfg, kCp4WorldSize, rows.data(), rows.size());
    CHECK(!cplan.rounds[0].is_zigzag() && cplan.rounds[0].last_token_owner_rank() == 3u, "contiguous defaults to rank 3");
    CHECK(cplan.rounds[0].rank_avg_causal_len(3u) / cplan.rounds[0].rank_avg_causal_len(0u) > 6.9,
          "contiguous shows ~7x rank-3 causal skew that Zig-Zag eliminates");

    // Verify Zig-Zag index score planning across all 4 ranks at L8 (ratio=2).
    const uint64_t pool_va  = 0x0000100300000000ULL;
    const uint64_t pool_cap = uint64_t(kCp4WorldSize) * 16384ULL * 2048ULL * sizeof(uint16_t);
    for (uint32_t r = 0u; r < kCp4WorldSize; ++r) {
        Cp4IndexScoreInputs in{};
        in.pos_beg               = rd.rank_start_pos(r);
        in.tp_per_rank           = rd.tp_per_rank;
        in.bucket_rows           = rd.tp_per_rank;
        in.ratio                 = 2u;
        in.full_slots            = 8192u;
        in.pool_base_va          = pool_va;
        in.pool_cap_bytes        = pool_cap;
        in.key_rows_per_slot     = 8192u;
        in.tight_512_slots       = true;
        in.max_pos_excl_override = rd.rank_max_pos_excl(r);
        const Cp4IndexScorePlan sp = plan_cp4_index_scores(in);
        CHECK(sp.ok, sp.why.c_str());
        CHECK(sp.max_comp == rd.rank_max_pos_excl(r) / 2u, "Zig-Zag max_comp matches chunk (7-r) end");
    }
}

// ============================================================================
// Test 4: Unbroken CP4 Direct-Chain Compilation & 4-Rank 40-Layer Execution
// ============================================================================

void test_unbroken_cp4_direct_chain_compile_and_multislot_l8() {
    Cp4DirectChainConfig dcfg{};
    dcfg.enabled                 = true;
    dcfg.slice_rows              = 512u;
    dcfg.moe_tight_m             = 128u;
    dcfg.enforce_bf16_attn_mme   = true;
    dcfg.overlap_shared_with_roce = true;
    dcfg.collective_timeout_ms   = 5000.0;

    const Cp4ModelDims dims{};
    const auto kv_targets = make_dsv41_kv_targets_40l(dims, /*max_slots=*/8u, /*max_context=*/16384u);
    const auto rows       = make_rows(/*slot_id=*/2u, /*start_pos=*/0, /*count=*/8192u, /*want_logits=*/true);
    Cp4Config cp4_cfg{};
    cp4_cfg.enabled         = true;
    cp4_cfg.max_tp_per_rank = 2048u;
    const Cp4SplitPlan plan = plan_cp4_prefill(cp4_cfg, kCp4WorldSize, rows.data(), rows.size(), /*mtp=*/true, 16384u);
    CHECK(plan.eligible && plan.rounds.size() == 1u, "8K macro-chunk ready for direct-chain");

    // Use Cp4DirectBackend::make_cpu_mock() so real Host-ECB QMAN descriptors + sentinel VA/SRF patch tables compile!
    auto make_mock_kernels = []() -> Cp4DirectKernelBank {
        Cp4DirectKernelBank kb{};
        uint64_t va = 0x0000100900000000ULL;
        auto mk = [&va]() {
            Cp4KernelEntry k{};
            k.hbm_va    = va;
            k.code_hash = va ^ 0xA5A5A5A5ULL;
            va += 65536ULL;
            return k;
        };
        kb.mhc_pre_fused_bf16   = mk();
        kb.mhc_sinkhorn_f32     = mk();
        kb.mhc_ms_post_bf16     = mk();
        kb.kv_prep_fused_bf16   = mk();
        kb.attn_glue_bf16       = mk();
        kb.kv_gather_bf16       = mk();
        kb.dsa_softmax_bf16     = mk();
        kb.flash_sink_bf16      = mk();
        kb.bf16_to_f8_row       = mk();
        kb.csa_pool_f32         = mk();
        kb.kv_write_bf16        = mk();
        kb.engram_gate_bf16     = mk();
        kb.embedding_bf16       = mk();
        kb.rms_norm_bf16        = mk();
        kb.router_f32           = mk();
        kb.shared_mid_f8        = mk();
        kb.compact_route_i32    = mk();
        kb.mxfp4_unpack_sram_f8 = mk();
        kb.moe_dispatch_i32     = mk();
        kb.swiglu_q32_bf16      = mk();
        kb.moe_combine_f32      = mk();
        kb.roce_reduce_bf16     = mk();
        return kb;
    };

    auto make_mock_mme = []() -> Cp4DirectMmeBank {
        Cp4DirectMmeBank mb{};
        auto mk_tmpl = [](::ge::MmeDType dt, uint32_t m, uint32_t k, uint32_t n) {
            ::ge::MmeDescriptorTemplate t{};
            t.key.dtype     = dt;
            t.key.out_dtype = ::ge::MmeDType::BF16;
            t.key.m         = m;
            t.key.k         = k;
            t.key.n         = n;
            t.dwords.fill(1u);
            t.descs.resize(1u);
            return t;
        };
        mb.qkv_a_fp8       = mk_tmpl(::ge::MmeDType::FP8_143, 512u, 5120u, 1792u);
        mb.hc_proj_bf16    = mk_tmpl(::ge::MmeDType::BF16, 512u, 5120u, 24u);
        mb.q_b_fp8         = mk_tmpl(::ge::MmeDType::FP8_143, 512u, 1280u, 8192u);
        mb.flash_qk_bf16   = mk_tmpl(::ge::MmeDType::BF16, 128u, 512u, 256u);
        mb.flash_pv_bf16   = mk_tmpl(::ge::MmeDType::BF16, 128u, 256u, 512u);
        mb.o_a_fp8         = mk_tmpl(::ge::MmeDType::FP8_143, 512u, 4096u, 1024u);
        mb.o_b_fp8         = mk_tmpl(::ge::MmeDType::FP8_143, 512u, 2048u, 5120u);
        mb.router_proj     = mk_tmpl(::ge::MmeDType::BF16, 2048u, 5120u, 384u);
        mb.shared_up_fp8   = mk_tmpl(::ge::MmeDType::FP8_143, 512u, 5120u, 4608u);
        mb.shared_down_fp8 = mk_tmpl(::ge::MmeDType::FP8_143, 512u, 2304u, 5120u);
        mb.moe_w13_fp8     = mk_tmpl(::ge::MmeDType::FP8_143, 128u, 5120u, 4608u);
        mb.moe_w2_fp8      = mk_tmpl(::ge::MmeDType::FP8_143, 128u, 2304u, 5120u);
        mb.lm_head_bf16    = mk_tmpl(::ge::MmeDType::BF16, 1u, 5120u, 32320u);
        return mb;
    };

    std::vector<Cp4DirectLayerWeights> layer_w(dims.num_layers);
    for (uint32_t li = 0u; li < dims.num_layers; ++li) {
        const uint64_t b           = 0x0000100A00000000ULL + uint64_t(li) * 0x01000000ULL;
        layer_w[li].attn_norm_va   = b + 0x04000ULL;
        layer_w[li].qkv_a_w_va     = b + 0x10000ULL;
        layer_w[li].qkv_a_s_va     = b + 0x20000ULL;
        layer_w[li].q_norm_va      = b + 0x24000ULL;
        layer_w[li].kv_norm_va     = b + 0x28000ULL;
        layer_w[li].hc_attn_fn_va  = b + 0x2C000ULL;
        layer_w[li].hc_attn_scale_va = b + 0x2D000ULL;
        layer_w[li].hc_attn_base_va  = b + 0x2E000ULL;
        layer_w[li].ffn_norm_va    = b + 0x2F000ULL;
        layer_w[li].hc_ffn_fn_va   = b + 0x30000ULL;
        layer_w[li].hc_ffn_scale_va = b + 0x31000ULL;
        layer_w[li].hc_ffn_base_va = b + 0x32000ULL;
        layer_w[li].router_w_va    = b + 0x34000ULL;
        layer_w[li].moe_fp4_pk13_va = b + 0x40000ULL;
        layer_w[li].moe_fp4_st13_va = b + 0x44000ULL;
        layer_w[li].moe_fp4_cc13_va = b + 0x48000ULL;
        layer_w[li].moe_fp4_cs13_va = b + 0x4C000ULL;
        layer_w[li].moe_fp4_pk2_va  = b + 0x50000ULL;
        layer_w[li].moe_fp4_st2_va  = b + 0x54000ULL;
        layer_w[li].moe_fp4_cc2_va  = b + 0x58000ULL;
        layer_w[li].moe_fp4_cs2_va  = b + 0x5C000ULL;
        for (uint32_t sh = 0u; sh < kCp4WorldSize; ++sh) {
            layer_w[li].gathered.qb_f8[sh]           = b + 0x100000ULL + sh * 0x10000ULL;
            layer_w[li].gathered.qb_scale[sh]        = b + 0x140000ULL + sh * 0x1000ULL;
            layer_w[li].gathered.wo_a_f8[sh]         = b + 0x180000ULL + sh * 0x10000ULL;
            layer_w[li].gathered.wo_a_scale[sh]      = b + 0x1C0000ULL + sh * 0x1000ULL;
            layer_w[li].gathered.wo_b_f8[sh]         = b + 0x200000ULL + sh * 0x10000ULL;
            layer_w[li].gathered.wo_b_scale[sh]      = b + 0x240000ULL + sh * 0x1000ULL;
            layer_w[li].gathered.shared_up_f8[sh]    = b + 0x280000ULL;
            layer_w[li].gathered.shared_up_scale[sh] = b + 0x290000ULL;
            layer_w[li].gathered.shared_dn_f8[sh]    = b + 0x2A0000ULL;
            layer_w[li].gathered.shared_dn_scale[sh] = b + 0x2B0000ULL;
        }
        layer_w[li].gathered.attn_sink_all_f32 = b + 0x2C0000ULL;
    }

    Cp4Workspace ws{};
    ws.max_tp_per_rank   = 2048u;
    ws.x_res_va          = 0x0000100B00000000ULL;
    ws.se_out_va         = 0x0000100B10000000ULL;
    ws.win_send_va       = 0x0000100B12000000ULL;
    ws.win_recv_all_va   = 0x0000100B13000000ULL;
    ws.comp_send_va      = 0x0000100B13400000ULL;
    ws.comp_all_va       = 0x0000100B13800000ULL;
    ws.idxk_send_va      = 0x0000100B13C00000ULL;
    ws.idxk_all_va       = 0x0000100B13E00000ULL;
    ws.local_x_fp8_va    = 0x0000100B14000000ULL;
    ws.local_xs_va       = 0x0000100B15000000ULL;
    ws.local_topk_id_va  = 0x0000100B16000000ULL;
    ws.local_topk_w_va   = 0x0000100B17000000ULL;
    ws.all_x_fp8_va      = 0x0000100B18000000ULL;
    ws.all_xs_va         = 0x0000100B20000000ULL;
    ws.all_topk_id_va    = 0x0000100B21000000ULL;
    ws.all_topk_w_va     = 0x0000100B22000000ULL;
    ws.moe_acc_f32_va    = 0x0000100B23000000ULL;
    ws.moe_acc_f32_bytes = 256ULL * 1024ULL * 1024ULL;
    ws.moe_all_bf16_va   = 0x0000100B34000000ULL;
    ws.moe_loc_bf16_va   = 0x0000100B40000000ULL;
    ws.last_tok_x_va     = 0x0000100B42000000ULL;

    Cp4DirectWorkspaceVas dws{};
    dws.bind_cp4_workspace(ws);
    dws.embed_table_va    = 0x0000100B50000000ULL;
    dws.final_norm_w_va   = 0x0000100B51000000ULL;
    dws.lm_head_w_va      = 0x0000100B52000000ULL;
    dws.logits_out_va     = 0x0000100B53000000ULL;
    dws.rope_tab_va       = 0x0000100B54000000ULL;
    dws.rope_pos_va       = 0x0000100B55000000ULL;
    dws.hc_raw_mixes_va   = 0x0000100B56000000ULL;
    dws.hc_ms_va          = 0x0000100B57000000ULL;
    dws.hc_pre_va         = 0x0000100B58000000ULL;
    dws.hc_post_va        = 0x0000100B59000000ULL;
    dws.hc_comb_va        = 0x0000100B5A000000ULL;
    dws.attn_acc_bf16_va  = 0x0000100B5B000000ULL;
    dws.moe_bkt_tok_va    = 0x0000100B5C000000ULL;
    dws.moe_route_w_va    = 0x0000100B5D000000ULL;
    dws.moe_slot_row_va   = 0x0000100B5E000000ULL;
    dws.moe_tile_hist_va  = 0x0000100B5F000000ULL;
    dws.moe_counts_pad_va = 0x0000100B60000000ULL;

    MockRoceMesh roce;
    Cp4MeshSync  mesh(kCp4WorldSize, 5000ULL);
    Cp4ProgressGuard guard(kCp4WorldSize, 5000.0);

    std::array<Cp4DirectChainExecutor, 4> execs;
    std::array<Cp4CollectiveCounts, 4>    counts{};
    std::array<bool, 4>                   ok{};
    std::array<std::string, 4>            errs;

    for (uint32_t r = 0u; r < kCp4WorldSize; ++r) {
        std::string ierr;
        const bool ready = execs[r].init(dcfg, dims, r, kCp4WorldSize, 2048u,
                                         Cp4DirectBackend::make_cpu_mock(), make_mock_kernels(), make_mock_mme(),
                                         layer_w, dws, &ierr);
        CHECK(ready, ierr.c_str());
        CHECK(execs[r].sram_layout().max_used_bytes <= kCp4MaxSramBytes &&
                  execs[r].sram_layout().attn.total_bytes <= kCp4AttnMaxSramBytes,
              "CP4 Direct-Chain SRAM layout fits strictly under 47 MiB total / 36 MiB attn caps");
    }

    std::array<std::thread, 4> thrs;
    for (uint32_t r = 0u; r < kCp4WorldSize; ++r) {
        thrs[r] = std::thread([&, r]() {
            auto local_copy = [](uint32_t, uint64_t dst_va, uint64_t src_va, uint64_t, std::string*) {
                return dst_va != 0ULL && src_va != 0ULL;
            };
            auto reduce4 = [](uint32_t, const std::array<uint64_t, 4>&, uint64_t dst_va, size_t, std::string*) {
                return dst_va != 0ULL;
            };
            Cp4CollectiveOps raw_coll = make_roce_cp4_collectives(roce, mesh, local_copy, reduce4, 5000.0);
            Cp4CollectiveOps guarded  = make_guarded_collectives(raw_coll, guard, &counts[r], nullptr);
            ok[r] = execs[r].run_prefill_4rank_overlapped(plan.slot_id, rows.data(), plan.rounds[0],
                                                           kv_targets, ws, guarded, guard, nullptr, &errs[r]);
        });
    }
    for (auto& t : thrs) t.join();

    CHECK(!guard.is_aborted(), "Cp4ProgressGuard must complete 40 layers with zero aborts");
    for (uint32_t r = 0u; r < kCp4WorldSize; ++r) {
        CHECK(ok[r], errs[r].c_str());
        CHECK(counts[r].allgather_contiguous_calls == counts[0].allgather_contiguous_calls &&
                  counts[r].allgather_contiguous_calls == 208ULL,
              "Direct-Chain symmetric allgather count = 208 across all 4 ranks");
        CHECK(counts[r].reduce_scatter_bf16_calls == 40ULL, "Direct-Chain symmetric reduce_scatter count = 40");
        CHECK(counts[r].broadcast_bytes_calls == 7ULL, "Direct-Chain symmetric broadcast count = 7");
        CHECK(execs[r].stats().attn_slice_chains_run == 160ULL, "40 layers x 4 slices = 160 unbroken attn chains");
        CHECK(execs[r].stats().global_moe_chains_run == 40ULL, "40 unbroken global MoE chains");
        execs[r].shutdown();
    }
}

} // namespace

int main() {
    RUN_TEST(test_l0_to_l39_l8_sact4096_all_4_ranks_symmetric_collectives);
    RUN_TEST(test_multislot_kv_stride_parity_and_bounds);
    RUN_TEST(test_full_8k_macro_chunk_and_zigzag_causal_balance);
    RUN_TEST(test_unbroken_cp4_direct_chain_compile_and_multislot_l8);

    std::printf("\n=== tests/test_dsv41_cp4_prefill: %d passed, %d failed ===\n", g_passed, g_failed);
    return (g_failed == 0) ? 0 : 1;
}
