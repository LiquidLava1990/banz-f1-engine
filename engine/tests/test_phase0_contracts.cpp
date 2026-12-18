#include "banz/c_abi.h"
#include "banz/contracts.hpp"
#include "banz/fast_ar_shm.hpp"
#include "banz/hw_direct_scal.hpp"
#include "banz/kv_int4.hpp"
#include "banz/mme_cache.hpp"
#include "banz/scal_packets.hpp"
#include "banz/sram_arena.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#define REQUIRE(cond) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        std::exit(1); \
    } \
} while (0)

static void test_sram_arena() {
    ge::SramArena arena(0x1000000000ULL);
    REQUIRE(arena.usable_base() == 0x1000000000ULL + ge::kSramReservedBottom);
    auto a1 = arena.alloc(1000);
    REQUIRE(a1.has_value() && (*a1 % ge::kSramAlignBytes) == 0);
    const uint64_t mark = arena.checkpoint();
    auto a2 = arena.alloc(44ULL * 1024 * 1024);
    REQUIRE(a2.has_value());
    REQUIRE(!arena.alloc(8ULL * 1024 * 1024).has_value());
    arena.rewind(mark);
    REQUIRE(arena.checkpoint() == mark);
    std::printf("[PASS] SramArena 64KiB guard, 128B align, 44MiB Rolling-SRAM, rewind\n");
}

static void test_fast_ar_shm_tp4_and_tp8() {
    REQUIRE(ge::FastArShmReducer::eligible(4, 32, 4096));
    REQUIRE(ge::FastArShmReducer::eligible(8, 64, 4096));
    REQUIRE(!ge::FastArShmReducer::eligible(8, 128, 4096));

    const uint32_t W = 8;
    const size_t N = 64 * 256;
    std::vector<std::vector<uint16_t>> ranks(W, std::vector<uint16_t>(N));
    std::vector<const uint16_t*> ptrs(W);
    for (uint32_t r = 0; r < W; ++r) {
        for (size_t i = 0; i < N; ++i) {
            float v = static_cast<float>((static_cast<int>(i % 19) - 9)) * 0.25f + static_cast<float>(r) * 0.125f;
            ranks[r][i] = ge::FastArShmReducer::f32_to_bf16_rne(v);
        }
        ptrs[r] = ranks[r].data();
    }
    std::vector<uint16_t> out(N, 0);
    ge::FastArShmReducer::sum_bf16_n(ptrs.data(), W, N, out.data());

    for (size_t i = 0; i < N; ++i) {
        float ref = 0.0f;
        for (uint32_t r = 0; r < W; ++r) ref += ge::FastArShmReducer::bf16_to_f32(ranks[r][i]);
        REQUIRE(out[i] == ge::FastArShmReducer::f32_to_bf16_rne(ref));
    }
    std::printf("[PASS] FastArShmReducer TP4/TP8 bit-exact BF16 N-rank reduction (W=8, N=%zu)\n", N);
}

static void test_int4_kv_and_preempt_swap() {
    const size_t N = 576;
    std::vector<float> src(N), rec(N);
    for (size_t i = 0; i < N; ++i) src[i] = std::sin(static_cast<float>(i) * 0.13f) * 2.5f;
    ge::QuantInt4Block blk;
    ge::quantize_int4_symmetric(src.data(), N, 32, blk);
    ge::dequantize_int4_symmetric(blk, N, 32, rec.data());

    double dot = 0.0, n1 = 0.0, n2 = 0.0;
    for (size_t i = 0; i < N; ++i) {
        dot += src[i] * rec[i];
        n1 += src[i] * src[i];
        n2 += rec[i] * rec[i];
    }
    const double cos_sim = dot / (std::sqrt(n1) * std::sqrt(n2));
    REQUIRE(cos_sim > 0.99);

    // Outlier-spiked vector test: verify TurboQuant FWHT beats plain symmetric INT4 on heavy outliers!
    std::vector<float> spiky(512), rec_plain(512), rec_tq(512);
    for (size_t i = 0; i < 512; ++i) spiky[i] = std::sin(static_cast<float>(i) * 0.21f) * 0.4f;
    spiky[7] = 18.0f;
    spiky[193] = -22.0f;
    ge::QuantInt4Block blk_p, blk_tq;
    ge::quantize_int4_symmetric(spiky.data(), 512, 64, blk_p);
    ge::dequantize_int4_symmetric(blk_p, 512, 64, rec_plain.data());
    ge::quantize_turboquant_fwht(spiky.data(), 512, 64, blk_tq);
    ge::dequantize_turboquant_fwht(blk_tq, 512, 64, rec_tq.data());
    double mse_plain = 0.0, mse_tq = 0.0;
    for (size_t i = 0; i < 512; ++i) {
        mse_plain += (spiky[i] - rec_plain[i]) * (spiky[i] - rec_plain[i]);
        mse_tq    += (spiky[i] - rec_tq[i])    * (spiky[i] - rec_tq[i]);
    }
    REQUIRE(mse_tq < mse_plain);

    ge::PagedInt4KvPool pool(2, 4, 8, true);
    uint32_t h0 = 0, h1 = 0, h2 = 0;
    bool sw = false;
    uint64_t evicted = 0;
    REQUIRE(pool.alloc_or_touch(100, 0, &h0, &sw, &evicted) && !sw);
    REQUIRE(pool.is_owned_for_gather(100, 7));
    REQUIRE(pool.alloc_or_touch(101, 0, &h1, &sw, &evicted) && !sw);
    REQUIRE(pool.alloc_or_touch(102, 0, &h2, &sw, &evicted) && !sw && evicted == 100);
    REQUIRE(pool.tier_of(100) == ge::KvTier::HostRam);
    REQUIRE(pool.alloc_or_touch(100, 0, &h0, &sw, &evicted) && sw && evicted == 101);
    REQUIRE(pool.swap_out_count() == 2 && pool.swap_in_count() == 1);
    std::printf("[PASS] PagedInt4KvPool + TurboQuant FWHT (cos=%.5f, outlier MSE %.3f -> %.3f, TP8 lane_or, swap)\n",
                cos_sim, mse_plain / 512.0, mse_tq / 512.0);
}

static void test_scal_packets_and_mme_cache() {
    ge::CommandStreamBuilder ccb;
    const uint8_t groups[2] = {0, 1};
    ccb.emit_update_recipe_base0(0x1000200000ULL, groups, 2);
    ccb.emit_dispatch_ecb_v3(0, 512, 1, true, true);
    ge::SchedPdmaTransferParams xfer{4096, 0x20000000ULL, 0x1001000000ULL};
    ccb.emit_pdma_batch(2, ge::kPdmaHost2Dev, &xfer, 1, true, 0, 1);
    ccb.emit_fence_wait(ge::kChainFenceId, 1);
    ccb.pad_to_256();
    REQUIRE((ccb.size() % ge::kCcbAlignBytes) == 0);

    ge::SchedCmdUpdateRecipeBaseV2Hdr hdr{};
    std::memcpy(&hdr, ccb.bytes().data(), sizeof(hdr));
    REQUIRE(hdr.opcode == ge::kOpUpdateRecipeBaseV2);
    REQUIRE(hdr.recipe_base_index0 == 0u); // Clean-device PMMU safety

    ge::MmeDescriptorTemplate tmpl{};
    tmpl.key = ge::MmeShapeKey{64, 4096, 4096, ge::MmeDType::BF16, 0, 1};
    tmpl.a_addr_lo_idx = 10;
    tmpl.b_addr_lo_idx = 20;
    tmpl.c_addr_lo_idx = 30;
    tmpl.sob_addr_idx  = 170;
    tmpl.dwords[0] = 0xCAFEBABEu;

    ge::MmeDescriptorCache cache;
    cache.insert(tmpl);
    const std::string tmp_path = "mme_test.bzf1";
    REQUIRE(cache.save_binary(tmp_path));
    ge::MmeDescriptorCache loaded;
    REQUIRE(loaded.load_binary(tmp_path));
    std::remove(tmp_path.c_str());
    auto hit = loaded.lookup(tmpl.key);
    REQUIRE(hit.has_value() && hit->dwords[0] == 0xCAFEBABEu);

    std::array<uint32_t, ge::kGaudi2MmeDescDwords> patched{};
    hit->patch_into(0x1000000040ULL, 0x1000000080ULL, 0x10000000C0ULL, 0xF00D1234u, patched);
    REQUIRE(patched[10] == 0x00000040u && patched[11] == 0x00000010u);
    REQUIRE(patched[20] == 0x00000080u && patched[21] == 0x00000010u);
    REQUIRE(patched[30] == 0x000000C0u && patched[31] == 0x00000010u);
    REQUIRE(patched[170] == 0xF00D1234u);
    std::printf("[PASS] Direct-SCAL ARC packets (256B CCB, base0=0, PDMA, FENCE63) + MME 182-dw cache\n");
}

static void test_async_c_abi_and_adaptive_k() {
    // Reject non-power-of-two TP (e.g. TP3) and TP8 without lane_or
    GeEngineConfig bad_tp{};
    bad_tp.world_size = 3;
    bad_tp.rank = 0;
    bad_tp.kv_block_tokens = 128;
    bad_tp.dry_run_cpu_only = 1;
    GeEngine* bad = nullptr;
    REQUIRE(ge_engine_create(&bad_tp, &bad) == GE_ERR_INVALID_ARG);

    GeEngineConfig bad_cfg{};
    bad_cfg.world_size = 8;
    bad_cfg.rank = 0;
    bad_cfg.kv_block_tokens = 128;
    bad_cfg.tp8_lane_or_kv = 0;
    bad_cfg.dry_run_cpu_only = 1;
    REQUIRE(ge_engine_create(&bad_cfg, &bad) == GE_ERR_INVALID_ARG);

    // Verify TP1 (zero collectives) and TP2 (2-rank FastArShm) both initialize and schedule cleanly
    for (const uint32_t tp : {1u, 2u, 4u}) {
        GeEngineConfig c{};
        c.world_size = tp;
        c.rank = 0;
        c.max_batch_seqs = 16;
        c.max_draft_k = 15;
        c.kv_block_tokens = 128;
        c.kv_hbm_blocks = 64;
        c.kv_host_blocks = 128;
        c.kv_dim_per_token = 576;
        c.kv_group_size = 32;
        c.drafter_kind = GE_DRAFTER_DSPINE;
        c.enable_async_depth2 = 1;
        c.dry_run_cpu_only = 1;
        GeEngine* e = nullptr;
        REQUIRE(ge_engine_create(&c, &e) == GE_OK);
        REQUIRE(ge_select_draft_k(e, 1) == 15);
        GeStepBatch b{};
        b.step_id = tp;
        b.flight_slot = 0;
        b.num_decode_seqs = 4;
        b.draft_k = ge_select_draft_k(e, 4);
        GeStepResult r{};
        REQUIRE(ge_engine_submit_step(e, &b, &r) == GE_OK);
        REQUIRE(r.used_fast_ar_shm == (tp == 1u ? 0u : 1u));
        REQUIRE(ge_engine_wait_flight(e, 0) == GE_OK);
        ge_engine_destroy(e);
    }

    GeEngineConfig cfg{};
    cfg.world_size = 8;
    cfg.rank = 0;
    cfg.max_batch_seqs = 32;
    cfg.max_draft_k = 15;
    cfg.kv_block_tokens = 128;
    cfg.kv_hbm_blocks = 128;
    cfg.kv_host_blocks = 256;
    cfg.kv_dim_per_token = 576;
    cfg.kv_group_size = 32;
    cfg.drafter_kind = GE_DRAFTER_DSPINE;
    cfg.enable_async_depth2 = 1;
    cfg.enable_cp_prefill = 1;
    cfg.tp8_lane_or_kv = 1;
    cfg.dry_run_cpu_only = 1;

    GeEngine* eng = nullptr;
    REQUIRE(ge_engine_create(&cfg, &eng) == GE_OK);
    REQUIRE(ge_select_draft_k(eng, 1) == 15);
    REQUIRE(ge_select_draft_k(eng, 8) == 7);
    REQUIRE(ge_select_draft_k(eng, 16) == 7);
    REQUIRE(ge_select_draft_k(eng, 32) == 1);
    REQUIRE(ge_select_draft_k(eng, 48) == 0);

    uint32_t seqs[16] = {0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15};
    uint32_t cow_slots[16] = {0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15};
    GeStepBatch batch{};
    batch.step_id = 42;
    batch.flight_slot = 0;
    batch.num_decode_seqs = 16;
    batch.num_prefill_prompts = 0;
    batch.draft_k = 3;
    batch.seq_ids = seqs;
    batch.active_state_slots = cow_slots;

    GeStepResult res{};
    REQUIRE(ge_engine_submit_step(eng, &batch, &res) == GE_OK);
    REQUIRE(res.total_rows_executed == 64);
    REQUIRE(res.used_fast_ar_shm == 1);
    REQUIRE(res.used_rmw_sram_moe == 1);
    REQUIRE(ge_engine_wait_flight(eng, 0) == GE_OK);

    cow_slots[0] = 16;
    REQUIRE(ge_engine_submit_step(eng, &batch, &res) == GE_ERR_STATE);

    ge_engine_destroy(eng);
    std::printf("[PASS] C ABI Depth-2 Async + Adaptive K(B) C16 TP8 + (1+K) CoW guard (%s)\n", ge_engine_version());
}

// DirectScalCard::open asks is_module_allowed before it touches libhl-thunk or /dev/accel. Module 6 (the owner's
// trading card) is refused there whatever the allow list or BANZ_ALLOW_MODULE_6 says; nothing here opens a card.
static void test_module_6_is_never_allowed() {
    std::string why;
    ::setenv("BANZ_ALLOW_MODULE_6", "1", 1);
    REQUIRE(!ge::DirectScalCard::is_module_allowed(6u, nullptr, &why));
    REQUIRE(why.find("Module 6") != std::string::npos);
    REQUIRE(!ge::DirectScalCard::is_module_allowed(6u, "4,5,6,7", &why));
    REQUIRE(!ge::DirectScalCard::is_module_allowed(6u, "0,1,2,3,4,5,6,7", &why));
    ::unsetenv("BANZ_ALLOW_MODULE_6");
    REQUIRE(!ge::DirectScalCard::is_module_allowed(6u, nullptr, &why));
    REQUIRE(!ge::DirectScalCard::is_module_allowed(6u, "6", &why));
    REQUIRE(ge::DirectScalCard::is_module_allowed(5u, "4,5,6,7", &why));
    REQUIRE(ge::DirectScalCard::is_module_allowed(7u, " 4, 7 ", &why));
    REQUIRE(!ge::DirectScalCard::is_module_allowed(1u, "4,5,7", &why));
    REQUIRE(!ge::DirectScalCard::is_module_allowed(4u, "", &why));
    REQUIRE(!ge::DirectScalCard::is_module_allowed(4u, "+4,0x4,4a", &why));
}

int main() {
    test_module_6_is_never_allowed();
    test_sram_arena();
    test_fast_ar_shm_tp4_and_tp8();
    test_int4_kv_and_preempt_swap();
    test_scal_packets_and_mme_cache();
    test_async_c_abi_and_adaptive_k();
    std::printf("ALL BANZ F1 PHASE 0B CONTRACTS PASSED\n");
    return 0;
}
