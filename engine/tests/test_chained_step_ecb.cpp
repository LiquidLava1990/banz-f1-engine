// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: CPU-Only Verification Suite for `chained_step_ecb` (Post-internal-Vet Hardened).
//
// Covers:
//   1. Unified T1/T3 extended prefill chunker (64..16384, tier caps, mixed-step cap, pad-up, snap=0 >16384).
//   2. Full 40-layer Qwen4 single-doorbell ChainedStepImage + live 8B-aligned delta patching + P2-6 dup check.
//   3. Full 45-layer GLM-5.3 single-doorbell ChainedStepImage + P1-T1-5 ownership gen & SO-set preservation.
//   4. P0-1 cross-engine DAG dependency hardware virtual-SOB enforcement.
//   5. P0-2 QMAN-packet-aware 13-bit static descriptor splitting (straddling WREG_BULK, oversized, unknown op).
//   6. P1-T1-1 double-buffered flight slots, default b2b=false, aligned 64b writes, P2-7 even SRF64 rule.
//   7. P1-T1-2 explicit SCAL ARC address window binding & mismatch rejection.
//   8. P1-T1-4 anti-stale kernel_epoch > 0 & per-op non-zero kernel_code_hash enforcement.
//   9. P1-T1-8 DualStreamSobAllocator silicon gate, 32-signal TPC units, SO-set-release reset, 40L A/B DAG.
//  10. P1-T1-9/10 + P2-5 EightEdmaTransferPlan exact 1x disjoint coverage (incl. 768 B), dry_run_only, SOB!=0.
//  11. MME dual-output (Cout0+Cout1) + TPC config/RMW + P1-T1-11 configure_tpc_two_boxes guards.
//  12. P2-1 static desc `reserved` bit gate & P2-4 explicit/auto wd_ctxt_id back-to-back guard.
//  13. P1-T1-3 + P2-3 malformed-image integrity verifier hardening (div0, OOB, u32 wrap, SCHED_DMA_V2).

#include "banz/chained_step_ecb.hpp"
#include "banz/hw_direct_scal.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <set>
#include <string>
#include <vector>

namespace {

int g_tests_passed = 0;

#define REQUIRE(cond)                                                               \
    do {                                                                            \
        if (!(cond)) {                                                              \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);    \
            std::exit(1);                                                           \
        }                                                                           \
    } while (0)

#define RUN_TEST(fn)                                                                \
    do {                                                                            \
        fn();                                                                       \
        ++g_tests_passed;                                                           \
        std::printf("[PASS] %s\n", #fn);                                            \
    } while (0)

constexpr uint64_t kTestHbmBase   = 0x1001000000000000ULL;
constexpr uint64_t kTestSramBase  = 0x1000FFFFFD020000ULL;
constexpr uint32_t kTestArcBase   = 0x00200000u;
constexpr uint64_t kTestWinBytes  = 64ULL * 1024ULL * 1024ULL;
constexpr uint32_t kTestNicSobLsb = 0x04100100u;
constexpr uint64_t kKernHashBase  = 0xBEEF0000CAFE0001ULL;

banz::ChainedStepBuildConfig make_bound_cfg(uint64_t epoch = 1ULL,
                                            uint64_t offset_in_win = 0ULL,
                                            uint8_t flight_slots = 1u,
                                            uint8_t slot_idx = 0u,
                                            bool b2b = false) {
    banz::ChainedStepBuildConfig cfg{};
    cfg.bind_scal_window(kTestHbmBase + 0x01000000ULL, kTestArcBase, kTestWinBytes, offset_in_win);
    cfg.kernel_epoch           = epoch;
    cfg.recipe_base_gen        = 100ULL + slot_idx;
    cfg.flight_slot_count      = flight_slots;
    cfg.flight_slot_index      = slot_idx;
    cfg.b2b_exec_with_no_fence = b2b;
    return cfg;
}

::ge::EdmaWdCtxt make_equal_linear_edma_wd(uint64_t src_va, uint64_t dst_va, uint32_t bytes_div_640) {
    banz::EightEdmaConfig cfg{};
    cfg.src_va                      = src_va;
    cfg.dst_va                      = dst_va;
    cfg.total_bytes                 = bytes_div_640;
    cfg.world_size                  = 1u;
    cfg.hcl_scaleup_nic_active      = true;
    cfg.require_equal_compute_boxes = true;
    banz::EightEdmaTransferPlan plan{};
    REQUIRE(banz::EightEdmaTransferPlan::build(cfg, plan));
    REQUIRE(plan.uses_shared_compute_wd_ctxt);
    return plan.compute_wd_ctxt;
}

void append_qman_msg_long(std::vector<uint8_t>& out, uint64_t addr, uint32_t value) {
    const uint32_t hdr[2] = {value, 0x03000000u}; // opcode 0x03 = PACKET_MSG_LONG (16 B)
    const auto* hp = reinterpret_cast<const uint8_t*>(hdr);
    out.insert(out.end(), hp, hp + sizeof(hdr));
    const auto* ap = reinterpret_cast<const uint8_t*>(&addr);
    out.insert(out.end(), ap, ap + sizeof(addr));
}

void append_qman_fence(std::vector<uint8_t>& out) {
    const uint32_t pkt[2] = {0x00010001u, 0x08000000u}; // opcode 0x08 = PACKET_FENCE (8 B)
    const auto* p = reinterpret_cast<const uint8_t*>(pkt);
    out.insert(out.end(), p, p + sizeof(pkt));
}

void append_qman_lin_dma(std::vector<uint8_t>& out, uint32_t tsize, uint64_t src, uint64_t dst) {
    const uint32_t hdr[2] = {tsize, 0x09000001u}; // opcode 0x09 = PACKET_LIN_DMA (24 B)
    const auto* hp = reinterpret_cast<const uint8_t*>(hdr);
    out.insert(out.end(), hp, hp + sizeof(hdr));
    const auto* sp = reinterpret_cast<const uint8_t*>(&src);
    out.insert(out.end(), sp, sp + sizeof(src));
    const auto* dp = reinterpret_cast<const uint8_t*>(&dst);
    out.insert(out.end(), dp, dp + sizeof(dst));
}

void append_qman_nop(std::vector<uint8_t>& out, bool swtc = false) {
    const uint32_t pkt[2] = {0u, swtc ? 0xEA000000u : 0xAA000000u}; // opcode 0x0A = PACKET_NOP (8 B)
    const auto* p = reinterpret_cast<const uint8_t*>(pkt);
    out.insert(out.end(), p, p + sizeof(pkt));
}

size_t count_diff_bytes(const std::vector<uint8_t>& a, const std::vector<uint8_t>& b) {
    REQUIRE(a.size() == b.size());
    size_t diff = 0u;
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i] != b[i]) ++diff;
    }
    return diff;
}

// ----------------------------------------------------------------------------
// Test 1: Unified T1/T3 Prefill Chunk Buckets (P1-T1-6, P1-T1-7, P1-X1)
// ----------------------------------------------------------------------------
void test_unified_prefill_chunk_buckets() {
    using namespace banz;
    const std::array<uint32_t, 10> expected = {{
        64u, 128u, 256u, 512u, 1024u, 1536u, 2048u, 4096u, 8192u, 16384u
    }};
    REQUIRE(kExtendedPrefillRidgeBuckets == expected);
    REQUIRE(kPracticalMaxContextTokens == 524288u);

    // P1-T1-7: snap_extended_prefill_bucket NEVER clamps down!
    REQUIRE(snap_extended_prefill_bucket(0u) == 0u);
    REQUIRE(snap_extended_prefill_bucket(1u) == 64u);
    REQUIRE(snap_extended_prefill_bucket(64u) == 64u);
    REQUIRE(snap_extended_prefill_bucket(1000u) == 1024u);
    REQUIRE(snap_extended_prefill_bucket(1025u) == 1536u);
    REQUIRE(snap_extended_prefill_bucket(16384u) == 16384u);
    REQUIRE(snap_extended_prefill_bucket(16385u) == 0u);
    REQUIRE(snap_extended_prefill_bucket(500000u) == 0u);

    // Shared T1/T3 decode concurrency tier caps
    REQUIRE(prefill_decode_tier_cap(0u) == 16384u);
    REQUIRE(prefill_decode_tier_cap(1u) == 2048u);
    REQUIRE(prefill_decode_tier_cap(4u) == 2048u);
    REQUIRE(prefill_decode_tier_cap(5u) == 1024u);
    REQUIRE(prefill_decode_tier_cap(8u) == 1024u);
    REQUIRE(prefill_decode_tier_cap(9u) == 512u);
    REQUIRE(prefill_decode_tier_cap(16u) == 512u);
    REQUIRE(prefill_decode_tier_cap(17u) == 256u);
    REQUIRE(prefill_decode_tier_cap(64u) == 256u);

    // max_chunk_with_decode further clamps decode tiers (0 = no extra override)
    REQUIRE(select_adaptive_chunk_size(65536u, 4u, 0u, 16384u) == 2048u);
    REQUIRE(select_adaptive_chunk_size(65536u, 4u, 1024u, 16384u) == 1024u);
    REQUIRE(select_adaptive_chunk_size(65536u, 12u, 1024u, 16384u) == 512u);

    // internal vet P1-T3-1 exact mixed-step cap examples: bucket MUST NEVER exceed free budget!
    {
        const auto c = select_adaptive_chunk(2000u, 32u, 0u, 16384u, /*max_mixed=*/732u);
        REQUIRE(!c.deferred && c.actual_tokens == 256u && c.bucket_tokens == 256u && c.pad_tokens == 0u);
        REQUIRE(32u + c.bucket_tokens <= 732u);

        const auto c2 = select_adaptive_chunk(2000u, 4u, 0u, 16384u, /*max_mixed=*/732u);
        REQUIRE(!c2.deferred && c2.actual_tokens == 512u && c2.bucket_tokens == 512u && c2.pad_tokens == 0u);
        REQUIRE(4u + c2.bucket_tokens <= 732u); // Was 1024 overflow bug if padded past cap!

        const auto c3 = select_adaptive_chunk(500u, 4u, 0u, 16384u, /*max_mixed=*/732u);
        REQUIRE(!c3.deferred && c3.actual_tokens == 500u && c3.bucket_tokens == 512u && c3.pad_tokens == 12u);
        REQUIRE(4u + c3.bucket_tokens <= 732u);

        // Free budget < 64 defers cleanly (ZERO unbucketed 1..63 shapes!)
        const auto c_def = select_adaptive_chunk(500u, 100u, 0u, 16384u, /*max_mixed=*/150u);
        REQUIRE(c_def.deferred && c_def.actual_tokens == 0u && c_def.bucket_tokens == 0u);
        REQUIRE(select_adaptive_chunk_size(500u, 100u, 0u, 16384u, 150u) == 0u);
        REQUIRE(plan_streaming_prefill_chunks(500u, 100u, 0u, 16384u, 150u).empty());
    }

    // internal vet P1-T1-6: 1000 tokens -> 1 single 1024 bucket (NOT 5 launches!), 19 -> 64 bucket!
    {
        const auto c1000 = select_adaptive_chunk(1000u, 0u);
        REQUIRE(c1000.actual_tokens == 1000u && c1000.bucket_tokens == 1024u && c1000.pad_tokens == 24u);

        const auto c19 = select_adaptive_chunk(19u, 0u);
        REQUIRE(c19.actual_tokens == 19u && c19.bucket_tokens == 64u && c19.pad_tokens == 45u);

        const auto c130k = plan_streaming_prefill_chunks(130000u, 0u);
        REQUIRE(c130k.size() == 8u); // 7*16384 + 1*(15312 padded to 16384) - NOT 15 chunks!
        REQUIRE(c130k.back().actual_tokens == 15312u && c130k.back().bucket_tokens == 16384u);
    }

    // Drain 32K, 130K, 512K, 1M, and odd tails - EVERY emitted bucket is strictly in ladder!
    const std::set<uint32_t> bucket_set(expected.begin(), expected.end());
    for (uint32_t total : {1u, 19u, 63u, 1000u, 32768u, 133120u, 524288u, 524288u + 37u,
                           1048576u, 1048576u + 1619u}) {
        for (uint32_t dec_rows : {0u, 4u, 8u, 16u, 32u}) {
            const auto plan = plan_streaming_prefill_chunks(total, dec_rows);
            uint64_t sum = 0ull;
            for (const auto& c : plan) {
                REQUIRE(!c.deferred);
                REQUIRE(bucket_set.count(c.bucket_tokens) == 1u); // ZERO unbucketed shapes!
                REQUIRE(c.actual_tokens > 0u && c.actual_tokens <= c.bucket_tokens);
                REQUIRE(c.pad_tokens == c.bucket_tokens - c.actual_tokens);
                REQUIRE(c.bucket_tokens <= prefill_decode_tier_cap(dec_rows));
                sum += c.actual_tokens;
            }
            REQUIRE(sum == total);
        }
    }
    REQUIRE(plan_streaming_prefill_chunks(524288u, 0u).size() == 32u);
    REQUIRE(plan_streaming_prefill_chunks(1048576u, 0u).size() == 64u);
}

// ----------------------------------------------------------------------------
// Test 2: Full 40-Layer Qwen4 Single-Doorbell Chain + Live 8B Delta Patching
// ----------------------------------------------------------------------------
void test_qwen4_40_layer_single_doorbell_chain() {
    using namespace banz;

    auto cfg = make_bound_cfg(/*epoch=*/7ULL, /*offset=*/0ULL, /*slots=*/2u, /*idx=*/0u, /*b2b=*/true);
    cfg.comp_group_index        = 3u;
    cfg.emit_update_recipe_base = true;
    cfg.model_tag               = "qwen4-35b-a3b";

    ChainedStepBuilder builder(cfg);
    DualStreamSobAllocator sobs;
    std::vector<uint64_t> expected_hashes;
    uint32_t expected_patches = 0u;

    // Prologue embedding (TokenIds + Positions)
    ChainedTpcOpSpec emb{};
    emb.layer_idx        = -1;
    emb.kernel_text_va   = kTestHbmBase + 0x1000ULL;
    emb.kernel_code_hash = kKernHashBase + 1u;
    emb.sig_inc_value    = 4u; // 24 TPCs * 4 = 96 = 3 * 32 exact!
    emb.tensors.push_back(::ge::make_tpc_tensor_2d(kTestHbmBase + 0x10000ULL, ::ge::kTpcDtInt32, 32u, 1u));
    emb.tensors.push_back(::ge::make_tpc_tensor_2d(kTestHbmBase + 0x20000ULL, ::ge::kTpcDtInt32, 32u, 1u));
    emb.tensors.push_back(::ge::make_tpc_tensor_2d(kTestHbmBase + 0x30000ULL, ::ge::kTpcDtBf16, 2048u, 32u));
    emb.tensor_patch_kinds = {PatchKind::TokenIds, PatchKind::Positions, std::nullopt};
    auto prev_op = builder.add_tpc_op(emb);
    REQUIRE(prev_op.has_value());
    expected_hashes.push_back(emb.kernel_code_hash);
    expected_patches += 2u;
    auto last_tpc_tok = sobs.alloc_tpc_signal_for_engines(0u, 24u, 4u);
    REQUIRE(last_tpc_tok.has_value() && last_tpc_tok->threshold == 3u);

    for (uint32_t l = 0u; l < 40u; ++l) {
        // Equal 5-EDMA linear prefetch (5 * 65536 = 327,680 B exact, 0 overlap)
        ChainedEdmaOpSpec edma{};
        edma.layer_idx = static_cast<int32_t>(l);
        edma.wd_ctxt   = make_equal_linear_edma_wd(kTestHbmBase + 0x10000000ULL + l * 0x100000ULL,
                                                   kTestSramBase + (l % 2u) * 0x1200000ULL,
                                                   5u * 65536u);
        if (l == 0u) {
            edma.patch_src_va = PatchKind::CustomTensor; // Aligned to 0 mod 8 via wd_align_4_mod_8!
            edma.patch_tag    = 77u;
            ++expected_patches;
        }
        const auto edma_op = builder.add_edma_op(edma);
        REQUIRE(edma_op.has_value());
        auto edma_tok = sobs.alloc_edma_signal(0u, 1u);
        REQUIRE(edma_tok.has_value());

        // QKV MME depends on BOTH prior TPC AND EDMA (with real virtual-SOB waits!)
        ChainedMmeOpSpec qkv{};
        qkv.layer_idx              = static_cast<int32_t>(l);
        qkv.wait_vsob_bitmap       = ::ge::kVirtSobBitTpc | ::ge::kVirtSobBitEdma;
        qkv.wait_vsob_ids.tpc_raw  = last_tpc_tok->raw_vsob;
        qkv.wait_vsob_ids.edma_raw = edma_tok->raw_vsob;
        qkv.deps                   = {*prev_op, *edma_op};
        qkv.addr_a                 = kTestHbmBase + 0x30000ULL;
        qkv.addr_b                 = kTestSramBase + (l % 2u) * 0x1200000ULL;
        qkv.addr_cout0             = kTestSramBase + 0x02400000ULL;
        if (l == 0u) {
            qkv.enable_dual_output = true;
            qkv.addr_cout1         = kTestHbmBase + 0x05000000ULL;
        }
        const auto qkv_op = builder.add_mme_op(qkv);
        REQUIRE(qkv_op.has_value());
        auto mme_tok = sobs.alloc_mme_signal(0u, 1u);
        REQUIRE(mme_tok.has_value());

        ChainedTpcOpSpec mixer{};
        mixer.layer_idx             = static_cast<int32_t>(l);
        mixer.wait_vsob_bitmap      = ::ge::kVirtSobBitMme;
        mixer.wait_vsob_ids.mme_raw = mme_tok->raw_vsob;
        mixer.deps                  = {*qkv_op};
        mixer.kernel_text_va        = kTestHbmBase + 0x2000ULL;
        mixer.kernel_code_hash      = kKernHashBase + 2u;
        mixer.sig_inc_value         = 4u;
        mixer.tensors.push_back(::ge::make_tpc_tensor_2d(kTestHbmBase + 0x40000ULL, ::ge::kTpcDtInt32, 128u, 32u));
        mixer.srfs = {100u, 0u, 32u, 2048u};
        if ((l % 4u) == 3u) {
            mixer.tensor_patch_kinds = {PatchKind::KvBlockTable};
            mixer.srf64_patches      = {{0u, PatchKind::KvCursor}}; // Even index 0 -> 8B aligned!
            expected_patches += 2u;
        }
        prev_op = builder.add_tpc_op(mixer);
        REQUIRE(prev_op.has_value());
        expected_hashes.push_back(mixer.kernel_code_hash);
        last_tpc_tok = sobs.alloc_tpc_signal_for_engines(0u, 24u, 4u);
        REQUIRE(last_tpc_tok.has_value());

        if (l == 1u || l == 15u) {
            ChainedTpcOpSpec eng{};
            eng.layer_idx        = static_cast<int32_t>(l);
            eng.deps             = {*prev_op}; // Same engine group (TPC->TPC)
            eng.kernel_text_va   = kTestHbmBase + 0x3000ULL;
            eng.kernel_code_hash = kKernHashBase + 3u;
            eng.sig_inc_value    = 4u;
            eng.tensors.push_back(::ge::make_tpc_tensor_2d(kTestHbmBase + 0x50000ULL, ::ge::kTpcDtBf16, 2048u, 32u));
            eng.tensor_patch_kinds = {PatchKind::EngramRow};
            prev_op = builder.add_tpc_op(eng);
            REQUIRE(prev_op.has_value());
            expected_hashes.push_back(eng.kernel_code_hash);
            last_tpc_tok = sobs.alloc_tpc_signal_for_engines(0u, 24u, 4u);
            REQUIRE(last_tpc_tok.has_value());
            ++expected_patches;
        }

        ChainedMmeOpSpec down{};
        down.layer_idx             = static_cast<int32_t>(l);
        down.wait_vsob_bitmap      = ::ge::kVirtSobBitTpc;
        down.wait_vsob_ids.tpc_raw = last_tpc_tok->raw_vsob;
        down.deps                  = {*prev_op};
        down.addr_a                = kTestHbmBase + 0x60000ULL;
        down.addr_b                = kTestHbmBase + 0x20000000ULL + l * 0x100000ULL;
        down.addr_cout0            = kTestHbmBase + 0x30000ULL;
        down.enable_rmw_bf16_add   = true;
        const auto down_op = builder.add_mme_op(down);
        REQUIRE(down_op.has_value());
        auto down_tok = sobs.alloc_mme_signal(0u, 1u);
        REQUIRE(down_tok.has_value());

        ChainedTpcOpSpec norm{};
        norm.layer_idx             = static_cast<int32_t>(l);
        norm.wait_vsob_bitmap      = ::ge::kVirtSobBitMme;
        norm.wait_vsob_ids.mme_raw = down_tok->raw_vsob;
        norm.deps                  = {*down_op};
        norm.kernel_text_va        = kTestHbmBase + 0x4000ULL;
        norm.kernel_code_hash      = kKernHashBase + 4u;
        norm.sig_inc_value         = 4u;
        norm.tensors.push_back(::ge::make_tpc_tensor_2d(kTestHbmBase + 0x30000ULL, ::ge::kTpcDtBf16, 2048u, 32u));
        prev_op = builder.add_tpc_op(norm);
        REQUIRE(prev_op.has_value());
        expected_hashes.push_back(norm.kernel_code_hash);
        last_tpc_tok = sobs.alloc_tpc_signal_for_engines(0u, 24u, 4u);
        REQUIRE(last_tpc_tok.has_value());
    }

    ChainedMmeOpSpec lm{};
    lm.layer_idx             = -2;
    lm.wait_vsob_bitmap      = ::ge::kVirtSobBitTpc;
    lm.wait_vsob_ids.tpc_raw = last_tpc_tok->raw_vsob;
    lm.deps                  = {*prev_op};
    lm.addr_a                = kTestHbmBase + 0x30000ULL;
    lm.addr_b                = kTestHbmBase + 0x40000000ULL;
    lm.addr_cout0            = kTestHbmBase + 0x50000000ULL;
    lm.patch_cout0           = PatchKind::OutputLogits;
    const auto lm_op = builder.add_mme_op(lm);
    REQUIRE(lm_op.has_value());
    auto lm_tok = sobs.alloc_mme_signal(0u, 1u);
    REQUIRE(lm_tok.has_value());
    ++expected_patches;

    ChainedTpcOpSpec mtp{};
    mtp.layer_idx             = -2;
    mtp.wait_vsob_bitmap      = ::ge::kVirtSobBitMme;
    mtp.wait_vsob_ids.mme_raw = lm_tok->raw_vsob;
    mtp.deps                  = {*lm_op};
    mtp.kernel_text_va        = kTestHbmBase + 0x5000ULL;
    mtp.kernel_code_hash      = kKernHashBase + 5u;
    mtp.tensors.push_back(::ge::make_tpc_tensor_2d(kTestHbmBase + 0x50000000ULL, ::ge::kTpcDtBf16, 32768u, 1u));
    REQUIRE(builder.add_mtp_verify_op(mtp).has_value());
    expected_hashes.push_back(mtp.kernel_code_hash);

    ChainedStepImage img{};
    std::string err;
    REQUIRE(builder.finalize(img, &err));
    REQUIRE(img.layer_count == 40u && img.ccb_submission_count == 1u);
    REQUIRE(img.barrier_target_value == 31u);
    REQUIRE(img.total_ops == 205u && img.patch_slots.size() == expected_patches);
    REQUIRE(img.referenced_kernel_count == img.tpc_ops + img.mtp_verify_ops);
    REQUIRE(verify_ecb_image_integrity(img, &err));
    REQUIRE(img.validate_epoch_and_hashes(7ULL, expected_hashes.data(), expected_hashes.size()));

    // Gate D2: Verify dual-output MME op (l==0 qkv, op_index 2) defaulted to 0x03FF (NO 0x6000 alias!)
    {
        REQUIRE(img.op_records[2].dual_output_mme);
        ::ge::MmeWdCtxt qkv_wd{};
        std::memcpy(&qkv_wd, img.hbm_image.data() + img.op_records[2].wd_ctxt_image_offset, sizeof(qkv_wd));
        REQUIRE(qkv_wd.mme_commit_reg == 0x000003FFu);
        REQUIRE(qkv_wd.mme_commit_reg == kMmeCmdDualOutCommit);
    }

    // Every single patch slot (including EDMA src_va & TPC even SRF64) MUST be 8B aligned!
    for (const auto& s : img.patch_slots) {
        REQUIRE((s.byte_offset % 8u) == 0u);
    }

    const std::vector<uint8_t> before = img.hbm_image;
    const std::array<StepPatchUpdate, 7> updates = {{
        {PatchKind::TokenIds,     0u, false, kPatchAnyLayer, kPatchAnyTag, kTestHbmBase + 0x910000ULL, false},
        {PatchKind::Positions,    0u, false, kPatchAnyLayer, kPatchAnyTag, kTestHbmBase + 0x920000ULL, false},
        {PatchKind::KvBlockTable, 0u, false, kPatchAnyLayer, kPatchAnyTag, kTestHbmBase + 0x930000ULL, false},
        {PatchKind::KvCursor,     0u, false, kPatchAnyLayer, kPatchAnyTag, 0x1234ULL,                  false},
        {PatchKind::EngramRow,    0u, false, 1,              kPatchAnyTag, kTestHbmBase + 0x940000ULL, false},
        {PatchKind::EngramRow,    0u, false, 15,             kPatchAnyTag, kTestHbmBase + 0x950000ULL, false},
        {PatchKind::OutputLogits, 0u, false, kPatchAnyLayer, kPatchAnyTag, kTestHbmBase + 0x960000ULL, false},
    }};
    uint32_t wp = 0u;
    REQUIRE(apply_step_patches(img, std::span<const StepPatchUpdate>(updates), &wp, &err));
    REQUIRE(wp == 25u);
    REQUIRE(std::memcmp(before.data(), img.hbm_image.data(), img.payload_offset) == 0);
    const size_t diff = count_diff_bytes(before, img.hbm_image);
    REQUIRE(diff > 0u && diff <= 25u * 8u);

    // P2-6: Duplicate updates hitting the SAME patch slot in one batch MUST fail closed with 0 mutations!
    const std::vector<uint8_t> snap = img.hbm_image;
    const StepPatchUpdate dup_batch[2] = {
        {PatchKind::EngramRow, 0u, false, kPatchAnyLayer, kPatchAnyTag, kTestHbmBase + 0xAA0000ULL, false},
        {PatchKind::EngramRow, 0u, false, 1,              kPatchAnyTag, kTestHbmBase + 0xBB0000ULL, false},
    };
    REQUIRE(!apply_step_patches(img, dup_batch, 2u, &wp, &err));
    REQUIRE(wp == 0u && img.hbm_image == snap);

    // Atomic rollback on null VA
    const StepPatchUpdate null_batch[2] = {
        {PatchKind::TokenIds,  0u, false, kPatchAnyLayer, kPatchAnyTag, kTestHbmBase + 0xCC0000ULL, false},
        {PatchKind::Positions, 0u, false, kPatchAnyLayer, kPatchAnyTag, 0ULL, false},
    };
    REQUIRE(!apply_step_patches(img, null_batch, 2u, &wp, &err));
    REQUIRE(img.hbm_image == snap);

    // Zero-copy live mapped buffer patch leaves `img.hbm_image` untouched
    alignas(16) std::vector<uint8_t> mapped = img.hbm_image;
    const StepPatchUpdate zcur{PatchKind::KvCursor, 0u, false, kPatchAnyLayer, kPatchAnyTag, 0ULL, true};
    REQUIRE(apply_step_patches_to_buffer(img, mapped.data(), mapped.size(), &zcur, 1u, &wp));
    REQUIRE(wp == 10u);
    REQUIRE(img.hbm_image == snap);

    // Full DAG check on Qwen4 40L passes with 0 unsynced cross-engine edges!
    const auto dag = verify_dual_stream_dag(img);
    REQUIRE(dag.valid && dag.acyclic && dag.unsynced_cross_engine_edges == 0u);
    std::printf("  Qwen4 40L: ops=%u image=%zu B ccb=%zu B patches=%zu barrier=%u\n",
                img.total_ops, img.hbm_image.size(), img.ccb_bytes.size(),
                img.patch_slots.size(), img.barrier_target_value);
}

// ----------------------------------------------------------------------------
// Test 3: Full 45-Layer GLM-5.3 + P1-T1-5 Steady-State CCB Ownership & SO Flags
// ----------------------------------------------------------------------------
void test_glm53_45_layer_and_steady_state_ownership() {
    using namespace banz;

    auto cfg = make_bound_cfg(/*epoch=*/42ULL);
    cfg.comp_group_index  = 1u;
    cfg.cmpt_stream_index = 2u;
    cfg.allocate_so_set   = true;
    cfg.release_so_set    = false; // Non-default flag MUST be preserved in steady-state CCB!
    cfg.recipe_base_gen   = 777ULL;
    cfg.model_tag         = "glm-5.3-flash";

    ChainedStepBuilder builder(cfg);
    DualStreamSobAllocator sobs;

    ChainedTpcOpSpec emb{};
    emb.layer_idx        = -1;
    emb.kernel_text_va   = kTestHbmBase + 0x1000ULL;
    emb.kernel_code_hash = kKernHashBase + 10u;
    emb.tensors.push_back(::ge::make_tpc_tensor_2d(kTestHbmBase + 0x10000ULL, ::ge::kTpcDtInt32, 64u, 1u));
    emb.tensor_patch_kinds = {PatchKind::TokenIds};
    auto prev = builder.add_tpc_op(emb);
    REQUIRE(prev.has_value());
    auto tpc_tok = sobs.alloc_tpc_signal_for_engines(0u, 24u, 4u);
    REQUIRE(tpc_tok.has_value());

    for (uint32_t l = 0u; l < 45u; ++l) {
        ChainedMmeOpSpec proj{};
        proj.layer_idx             = static_cast<int32_t>(l);
        proj.wait_vsob_bitmap      = ::ge::kVirtSobBitTpc;
        proj.wait_vsob_ids.tpc_raw = tpc_tok->raw_vsob;
        proj.deps                  = {*prev};
        proj.addr_a = kTestHbmBase + 0x30000ULL; proj.addr_b = kTestHbmBase + 0x30000000ULL; proj.addr_cout0 = kTestHbmBase + 0x40000ULL;
        const auto p_op = builder.add_mme_op(proj);
        REQUIRE(p_op.has_value());
        auto mme_tok = sobs.alloc_mme_signal(0u, 1u);

        ChainedTpcOpSpec attn{};
        attn.layer_idx             = static_cast<int32_t>(l);
        attn.wait_vsob_bitmap      = ::ge::kVirtSobBitMme;
        attn.wait_vsob_ids.mme_raw = mme_tok->raw_vsob;
        attn.deps                  = {*p_op};
        attn.kernel_text_va        = kTestHbmBase + 0x6000ULL;
        attn.kernel_code_hash      = kKernHashBase + 11u;
        attn.tensors.push_back(::ge::make_tpc_tensor_2d(kTestHbmBase + 0x70000ULL, ::ge::kTpcDtInt32, 256u, 64u));
        attn.srfs = {0u, 0u, 64u};
        attn.tensor_patch_kinds = {PatchKind::KvBlockTable};
        attn.srf64_patches      = {{0u, PatchKind::KvCursor}};
        prev = builder.add_tpc_op(attn);
        REQUIRE(prev.has_value());
        tpc_tok = sobs.alloc_tpc_signal_for_engines(0u, 24u, 4u);

        ChainedMmeOpSpec ffn{};
        ffn.layer_idx             = static_cast<int32_t>(l);
        ffn.wait_vsob_bitmap      = ::ge::kVirtSobBitTpc;
        ffn.wait_vsob_ids.tpc_raw = tpc_tok->raw_vsob;
        ffn.deps                  = {*prev};
        ffn.addr_a = kTestHbmBase + 0x40000ULL; ffn.addr_b = kTestHbmBase + 0x50000000ULL; ffn.addr_cout0 = kTestHbmBase + 0x30000ULL;
        ffn.enable_rmw_bf16_add   = true;
        const auto f_op = builder.add_mme_op(ffn);
        REQUIRE(f_op.has_value());
        mme_tok = sobs.alloc_mme_signal(0u, 1u);

        ChainedTpcOpSpec mhc{};
        mhc.layer_idx             = static_cast<int32_t>(l);
        mhc.wait_vsob_bitmap      = ::ge::kVirtSobBitMme;
        mhc.wait_vsob_ids.mme_raw = mme_tok->raw_vsob;
        mhc.deps                  = {*f_op};
        mhc.kernel_text_va        = kTestHbmBase + 0x7000ULL;
        mhc.kernel_code_hash      = kKernHashBase + 12u;
        mhc.tensors.push_back(::ge::make_tpc_tensor_2d(kTestHbmBase + 0x30000ULL, ::ge::kTpcDtBf16, 4096u, 64u));
        prev = builder.add_tpc_op(mhc);
        REQUIRE(prev.has_value());
        tpc_tok = sobs.alloc_tpc_signal_for_engines(0u, 24u, 4u);
    }

    ChainedMmeOpSpec lm{};
    lm.layer_idx             = -2;
    lm.wait_vsob_bitmap      = ::ge::kVirtSobBitTpc;
    lm.wait_vsob_ids.tpc_raw = tpc_tok->raw_vsob;
    lm.deps                  = {*prev};
    lm.addr_a = kTestHbmBase + 0x30000ULL; lm.addr_b = kTestHbmBase + 0x60000000ULL; lm.addr_cout0 = kTestHbmBase + 0x70000000ULL;
    lm.patch_cout0           = PatchKind::OutputLogits;
    const auto lm_op = builder.add_mme_op(lm);
    REQUIRE(lm_op.has_value());
    auto lm_tok = sobs.alloc_mme_signal(0u, 1u);

    ChainedTpcOpSpec mtp{};
    mtp.layer_idx             = -2;
    mtp.wait_vsob_bitmap      = ::ge::kVirtSobBitMme;
    mtp.wait_vsob_ids.mme_raw = lm_tok->raw_vsob;
    mtp.deps                  = {*lm_op};
    mtp.kernel_text_va        = kTestHbmBase + 0x8000ULL;
    mtp.kernel_code_hash      = kKernHashBase + 13u;
    REQUIRE(builder.add_mtp_verify_op(mtp).has_value());

    ChainedStepImage img{};
    std::string err;
    REQUIRE(builder.finalize(img, &err));
    REQUIRE(img.layer_count == 45u && img.barrier_target_value == 26u);
    REQUIRE(img.allocate_so_set && !img.release_so_set);
    REQUIRE(verify_ecb_image_integrity(img, &err));

    // P1-T1-5: Steady-state CCB FAILS on mismatched/zero recipe_base_gen!
    std::vector<uint8_t> steady;
    REQUIRE(!img.build_steady_state_ccb(steady, 777ULL, 999ULL, false, &err));
    REQUIRE(!img.build_steady_state_ccb(steady, 0ULL, 0ULL, false, &err));
    REQUIRE(!img.build_steady_state_ccb(steady, 555ULL, 555ULL, false, &err));

    // Matching generation succeeds AND preserves allocate_so_set=1, rel_so_set=0!
    REQUIRE(img.build_steady_state_ccb(steady, 777ULL, 777ULL, false, &err));
    ::ge::SchedCmdAllocBarrierV2 ab{};
    std::memcpy(&ab, steady.data(), sizeof(ab));
    REQUIRE(ab.opcode == ::ge::kOpAllocBarrierV2);
    REQUIRE(ab.allocate_so_set == 1u && ab.rel_so_set == 0u);

    // RecipeBaseTracker auto-relatches on first use and after foreign recipe invalidation!
    RecipeBaseTracker tracker{};
    bool emitted = false;
    REQUIRE(img.build_ccb_with_tracker(steady, tracker, &emitted, &err));
    REQUIRE(emitted);
    REQUIRE(img.build_ccb_with_tracker(steady, tracker, &emitted, &err));
    REQUIRE(!emitted); // Now steady-state!
    tracker.latch(888ULL, kTestHbmBase + 0x99990000ULL); // Foreign recipe overwrote recipe_base[0]
    REQUIRE(img.build_ccb_with_tracker(steady, tracker, &emitted, &err));
    REQUIRE(emitted); // Automatically re-emitted UPDATE_RECIPE_BASE_V2!

    std::printf("  GLM-5.3 45L: ops=%u image=%zu B patches=%zu barrier=%u\n",
                img.total_ops, img.hbm_image.size(), img.patch_slots.size(), img.barrier_target_value);
}

// ----------------------------------------------------------------------------
// Test 4: P0-1 Cross-Engine DAG Dependency Virtual-SOB Enforcement
// ----------------------------------------------------------------------------
void test_p0_1_cross_engine_vsob_enforcement() {
    using namespace banz;
    std::string err;

    // 1. Unsynced TPC -> MME dep (wait_vsob_bitmap == 0) MUST fail finalize()!
    {
        ChainedStepBuilder b(make_bound_cfg());
        ChainedTpcOpSpec t{}; t.kernel_text_va = kTestHbmBase + 0x1000; t.kernel_code_hash = 11u;
        const auto tid = b.add_tpc_op(t);
        ChainedMmeOpSpec m{}; m.addr_a = kTestHbmBase; m.addr_b = kTestHbmBase + 0x1000; m.addr_cout0 = kTestHbmBase + 0x2000;
        m.deps = {*tid};
        m.wait_vsob_bitmap = 0u; // MISSING kVirtSobBitTpc!
        REQUIRE(b.add_mme_op(m).has_value());
        ChainedStepImage img{};
        REQUIRE(!b.finalize(img, &err));
    }

    // 2. TPC -> MME with bitmap set BUT threshold == 0 MUST fail finalize()!
    {
        ChainedStepBuilder b(make_bound_cfg());
        ChainedTpcOpSpec t{}; t.kernel_text_va = kTestHbmBase + 0x1000; t.kernel_code_hash = 11u;
        const auto tid = b.add_tpc_op(t);
        ChainedMmeOpSpec m{}; m.addr_a = kTestHbmBase; m.addr_b = kTestHbmBase + 0x1000; m.addr_cout0 = kTestHbmBase + 0x2000;
        m.deps = {*tid};
        m.wait_vsob_bitmap = ::ge::kVirtSobBitTpc;
        m.wait_vsob_ids.tpc_raw = ::ge::pack_tpc_virt_sob(0u, /*threshold=*/0u);
        REQUIRE(b.add_mme_op(m).has_value());
        ChainedStepImage img{};
        REQUIRE(!b.finalize(img, &err));
    }

    // 3. Unsynced EDMA -> MME dep fails finalize()!
    {
        ChainedStepBuilder b(make_bound_cfg());
        ChainedEdmaOpSpec e{}; e.wd_ctxt = make_equal_linear_edma_wd(kTestHbmBase, kTestSramBase, 640u);
        const auto eid = b.add_edma_op(e);
        ChainedMmeOpSpec m{}; m.addr_a = kTestHbmBase; m.addr_b = kTestSramBase; m.addr_cout0 = kTestHbmBase + 0x2000;
        m.deps = {*eid};
        m.wait_vsob_bitmap = ::ge::kVirtSobBitTpc; // Wrong bit! Needs EDMA (0x04)!
        m.wait_vsob_ids.tpc_raw = ::ge::pack_tpc_virt_sob(0u, 1u);
        REQUIRE(b.add_mme_op(m).has_value());
        ChainedStepImage img{};
        REQUIRE(!b.finalize(img, &err));
    }

    // 4. Same-engine-group TPC -> MTP_VERIFY without vSOB succeeds!
    {
        ChainedStepBuilder b(make_bound_cfg());
        ChainedTpcOpSpec t{}; t.kernel_text_va = kTestHbmBase + 0x1000; t.kernel_code_hash = 11u;
        const auto tid = b.add_tpc_op(t);
        ChainedTpcOpSpec v{}; v.kernel_text_va = kTestHbmBase + 0x2000; v.kernel_code_hash = 22u;
        v.deps = {*tid};
        REQUIRE(b.add_mtp_verify_op(v).has_value());
        ChainedStepImage img{};
        REQUIRE(b.finalize(img, &err));
        const auto rpt = verify_dual_stream_dag(img);
        REQUIRE(rpt.valid && rpt.unsynced_cross_engine_edges == 0u);
    }

    // 5. verify_dual_stream_dag directly reports `unsynced_cross_engine_edges == 1`!
    {
        std::vector<DualStreamDagNode> nodes = {
            {0u, 0, 0u, DagEngineClass::TPC, 0u, {}, {}, false},
            {1u, 0, 0u, DagEngineClass::MME, 0u, {}, {0u}, false},
        };
        const auto rpt = verify_dual_stream_dag(nodes);
        REQUIRE(!rpt.valid && rpt.acyclic && rpt.unsynced_cross_engine_edges == 1u);
    }

    // 6. Dangling / self dependency fails finalize()!
    {
        ChainedStepBuilder b(make_bound_cfg());
        ChainedTpcOpSpec t{}; t.kernel_text_va = kTestHbmBase + 0x1000; t.kernel_code_hash = 11u;
        t.deps = {0u}; // self-dep
        REQUIRE(b.add_tpc_op(t).has_value());
        ChainedStepImage img{};
        REQUIRE(!b.finalize(img, &err));
    }
}

// ----------------------------------------------------------------------------
// Test 5: P0-2 QMAN-Packet-Aware 13-bit Static Descriptor Splitting
// ----------------------------------------------------------------------------
void test_p0_2_qman_packet_aware_splitting() {
    using namespace banz;
    std::string err;

    // 1. Exact max single WREG_BULK (size64 = 1022 -> 8 + 8176 = 8184 B <= 8191 B) -> 1 chunk!
    {
        std::vector<uint64_t> data(1022u, 0x123456789ABCDEF0ULL);
        std::vector<uint8_t> pkt;
        ::ge::append_qman_wreg_bulk(pkt, 0xB008u, data.data(), 1022u, true);
        REQUIRE(pkt.size() == 8184u);
        std::vector<QmanStaticChunk> chunks;
        REQUIRE(split_qman_static_payload(pkt.data(), pkt.size(), chunks, &err));
        REQUIRE(chunks.size() == 1u && chunks[0].offset == 0u && chunks[0].size == 8184u && chunks[0].packet_count == 1u);
    }

    // 2. WREG_BULK straddling 8184 B! 12 x 704 B (87 QW MME body) = 8448 B.
    //    Old byte splitter would cut at 8184 B INSIDE packet #12!
    //    Packet-aware walker MUST cut cleanly at 11 * 704 = 7744 B, leaving 704 B!
    {
        std::vector<uint64_t> body(87u, 0xA5A5A5A5A5A5A5A5ULL);
        std::vector<uint8_t> pkt;
        for (int i = 0; i < 12; ++i) {
            ::ge::append_qman_wreg_bulk(pkt, 0xB028u, body.data(), 87u, i == 11);
        }
        REQUIRE(pkt.size() == 12u * 704u); // 8448 B

        ChainedStepBuilder b(make_bound_cfg());
        ChainedTpcOpSpec op{};
        op.kernel_code_hash  = kKernHashBase + 50u;
        op.raw_qman_override = pkt;
        op.raw_patches.push_back(PendingPatch{11u * 704u + 8u, PatchKind::CustomTensor, 3u});
        REQUIRE(b.add_tpc_op(op).has_value());

        ChainedStepImage img{};
        REQUIRE(b.finalize(img, &err));
        REQUIRE(verify_ecb_image_integrity(img, &err));
        REQUIRE(img.op_records[0].static_desc_chunks == 2u);
        REQUIRE(img.static_desc_split_count == 1u);
        REQUIRE(img.max_static_desc_bytes_seen == 7744u);

        const uint8_t* se = img.hbm_image.data() + img.groups[1].static_offset;
        ::ge::EngCmdStaticDescV2 c0{}, c1{};
        std::memcpy(&c0, se + 4u, sizeof(c0));
        std::memcpy(&c1, se + 12u, sizeof(c1));
        REQUIRE(c0.size == 7744u && c0.yield == 0u);
        REQUIRE(c1.size == 704u  && c1.yield == 1u);
        REQUIRE(c1.addr_offset == c0.addr_offset + 7744u);

        // Corrupting c0.size to 8184 (cutting packet #12 in half!) is CAUGHT by verifier!
        auto bad = img;
        c0.size = 8184u;
        c1.addr_offset = c0.addr_offset + 8184u;
        c1.size = 264u;
        std::memcpy(bad.hbm_image.data() + bad.groups[1].static_offset + 4u, &c0, sizeof(c0));
        std::memcpy(bad.hbm_image.data() + bad.groups[1].static_offset + 12u, &c1, sizeof(c1));
        bad.max_static_desc_bytes_seen = 8184u;
        REQUIRE(!verify_ecb_image_integrity(bad, &err));
    }

    // 3. Mixed multi-packet 20+ KiB blob (WREG_32, WREG_BULK, MSG_LONG, FENCE, LIN_DMA, NOP)
    {
        std::vector<uint8_t> pkt;
        std::vector<uint64_t> q(64u, 0x42ULL); // 8 + 512 = 520 B WREG_BULK
        for (int i = 0; i < 40; ++i) {
            ::ge::append_qman_wreg32(pkt, 0xB004u, 0x3FFu, false); // 8 B
            append_qman_msg_long(pkt, kTestHbmBase, 1u);           // 16 B
            append_qman_fence(pkt);                                // 8 B
            append_qman_lin_dma(pkt, 128u, kTestHbmBase, kTestSramBase); // 24 B
            ::ge::append_qman_wreg_bulk(pkt, 0xB008u, q.data(), 64u, false); // 520 B
        }
        append_qman_nop(pkt, true); // 8 B -> total = 40*576 + 8 = 23048 B
        std::vector<QmanStaticChunk> chunks;
        REQUIRE(split_qman_static_payload(pkt.data(), pkt.size(), chunks, &err));
        REQUIRE(chunks.size() == 3u);
        uint32_t covered = 0u;
        for (const auto& ch : chunks) {
            REQUIRE(ch.offset == covered && ch.size <= kMaxStaticDescBytes && (ch.size % 8u) == 0u);
            covered += ch.size;
        }
        REQUIRE(covered == pkt.size());
    }

    // 4. Negative: oversized single WREG_BULK (size64 = 1023 -> 8192 B > 8191 B) REJECTED!
    {
        std::vector<uint64_t> big(1023u, 0ULL);
        std::vector<uint8_t> pkt;
        ::ge::append_qman_wreg_bulk(pkt, 0xB008u, big.data(), 1023u, true);
        REQUIRE(pkt.size() == 8192u);
        std::vector<QmanStaticChunk> chunks;
        REQUIRE(!split_qman_static_payload(pkt.data(), pkt.size(), chunks, &err));

        ChainedStepBuilder b(make_bound_cfg());
        ChainedTpcOpSpec op{}; op.kernel_code_hash = 99u; op.raw_qman_override = pkt;
        REQUIRE(b.add_tpc_op(op).has_value());
        ChainedStepImage img{};
        REQUIRE(!b.finalize(img, &err));
    }

    // 5. Negative: unknown opcode (0x00 and 0x1F), truncated body, non-8B length REJECTED!
    {
        std::vector<QmanStaticChunk> chunks;
        const uint32_t bad_op0[2]  = {0u, 0x00000000u};
        const uint32_t bad_op1f[2] = {0u, 0x1F000000u};
        REQUIRE(!split_qman_static_payload(reinterpret_cast<const uint8_t*>(bad_op0), 8u, chunks, &err));
        REQUIRE(!split_qman_static_payload(reinterpret_cast<const uint8_t*>(bad_op1f), 8u, chunks, &err));

        const uint32_t trunc_bulk[2] = {10u, 0x02000000u}; // Claims 8 + 80 = 88 B, only 8 B supplied!
        REQUIRE(!split_qman_static_payload(reinterpret_cast<const uint8_t*>(trunc_bulk), 8u, chunks, &err));

        const uint8_t unaligned[12] = {};
        REQUIRE(!split_qman_static_payload(unaligned, 12u, chunks, &err));
    }
}

// ----------------------------------------------------------------------------
// Test 6: P1-T1-1 Double-Buffered Flight Slots & Alignment (+ P2-7)
// ----------------------------------------------------------------------------
void test_p1_t1_1_double_buffered_flight_slots_and_alignment() {
    using namespace banz;
    std::string err;

    // Default b2b_exec_with_no_fence MUST be false!
    ChainedStepBuildConfig def{};
    REQUIRE(!def.b2b_exec_with_no_fence);

    // Single-buffered image with b2b_exec_with_no_fence=true MUST fail closed!
    {
        auto cfg = make_bound_cfg(1ULL, 0ULL, /*slots=*/1u, /*idx=*/0u, /*b2b=*/true);
        ChainedStepBuilder b(cfg);
        ChainedTpcOpSpec t{}; t.kernel_text_va = kTestHbmBase + 0x1000; t.kernel_code_hash = 5u;
        REQUIRE(b.add_tpc_op(t).has_value());
        ChainedStepImage img{};
        REQUIRE(!b.finalize(img, &err));
    }

    auto build_slot = [&](uint8_t idx, uint64_t off) {
        auto cfg = make_bound_cfg(5ULL, off, /*slots=*/2u, idx, /*b2b=*/true);
        ChainedStepBuilder b(cfg);
        ChainedTpcOpSpec t{};
        t.kernel_text_va   = kTestHbmBase + 0x1000;
        t.kernel_code_hash = 55u;
        t.tensors.push_back(::ge::make_tpc_tensor_2d(kTestHbmBase + 0x2000, ::ge::kTpcDtInt32, 32u, 1u));
        t.tensor_patch_kinds = {PatchKind::TokenIds};
        REQUIRE(b.add_tpc_op(t).has_value());
        ChainedStepImage img{};
        REQUIRE(b.finalize(img, &err));
        return img;
    };

    // Overlapping HBM/ARC ranges rejected!
    {
        DoubleBufferedStepImage db;
        REQUIRE(!db.init(build_slot(0u, 0ULL), build_slot(1u, 256ULL), &err));
    }

    // Disjoint flight slots 0 & 1 succeed; patching in-flight slot refused!
    {
        DoubleBufferedStepImage db;
        REQUIRE(db.init(build_slot(0u, 0ULL), build_slot(1u, 1024ULL * 1024ULL), &err));
        const StepPatchUpdate u{PatchKind::TokenIds, 0u, false, kPatchAnyLayer, kPatchAnyTag,
                                kTestHbmBase + 0x777000ULL, false};
        REQUIRE(db.patch_idle_slot(0u, std::span<const StepPatchUpdate>(&u, 1u), nullptr, &err));
        REQUIRE(db.mark_submitted(0u, /*step_id=*/10ULL));
        REQUIRE(db.is_in_flight(0u) && !db.is_in_flight(1u));
        // Slot 0 in-flight -> refused; slot 1 idle -> allowed!
        REQUIRE(!db.patch_idle_slot(0u, std::span<const StepPatchUpdate>(&u, 1u), nullptr, &err));
        REQUIRE(db.patch_idle_slot(1u, std::span<const StepPatchUpdate>(&u, 1u), nullptr, &err));
        REQUIRE(db.mark_completed(0u));
        REQUIRE(db.patch_idle_slot(0u, std::span<const StepPatchUpdate>(&u, 1u), nullptr, &err));

        // Unaligned host mapped buffer pointer refused!
        std::vector<uint8_t> buf(db.slot_image(0u)->hbm_image.size() + 16u, 0u);
        uint8_t* unaligned_ptr = buf.data() + ((reinterpret_cast<uintptr_t>(buf.data()) % 8u == 0u) ? 4u : 0u);
        REQUIRE(!apply_step_patches_to_buffer(*db.slot_image(0u), unaligned_ptr,
                                              db.slot_image(0u)->hbm_image.size(), &u, 1u, nullptr, &err));
    }

    // P2-7: Odd SRF64 index rejected!
    {
        ChainedStepBuilder b(make_bound_cfg());
        ChainedTpcOpSpec t{}; t.kernel_text_va = kTestHbmBase + 0x1000; t.kernel_code_hash = 5u;
        t.srfs = {1u, 2u, 3u, 4u};
        t.srf64_patches = {{1u, PatchKind::KvCursor}}; // ODD!
        REQUIRE(!b.add_tpc_op(t).has_value());
    }

    // Simultaneous EDMA src+dst patch on same EdmaWdCtxt rejected (4 mod 8 stride in 68B edma_tensor_t)
    {
        ChainedStepBuilder b(make_bound_cfg());
        ChainedEdmaOpSpec e{};
        e.wd_ctxt = make_equal_linear_edma_wd(kTestHbmBase, kTestSramBase, 640u);
        e.patch_src_va = PatchKind::CustomTensor;
        e.patch_dst_va = PatchKind::CustomTensor;
        REQUIRE(!b.add_edma_op(e).has_value());
    }
}

// ----------------------------------------------------------------------------
// Test 7: P1-T1-2 Explicit SCAL ARC Address Window Mapping
// ----------------------------------------------------------------------------
void test_p1_t1_2_scal_arc_window_mapping() {
    using namespace banz;
    std::string err;

    // Default config (no window bound, base==0) MUST fail finalize()!
    {
        ChainedStepBuildConfig cfg{};
        cfg.kernel_epoch = 1ULL;
        REQUIRE(cfg.recipe_base_dev_va == 0ULL && cfg.dynamic_ecb_core_base == 0u);
        ChainedStepBuilder b(cfg);
        ChainedTpcOpSpec t{}; t.kernel_text_va = kTestHbmBase + 0x1000; t.kernel_code_hash = 1u;
        REQUIRE(b.add_tpc_op(t).has_value());
        ChainedStepImage img{};
        REQUIRE(!b.finalize(img, &err));
    }

    // Mismatched dynamic_ecb_core_base vs arc_window MUST fail!
    {
        auto cfg = make_bound_cfg(1ULL, 0x1000ULL);
        cfg.dynamic_ecb_core_base += 0x200u; // Skewed by 512 B!
        ChainedStepBuilder b(cfg);
        ChainedTpcOpSpec t{}; t.kernel_text_va = kTestHbmBase + 0x1000; t.kernel_code_hash = 1u;
        REQUIRE(b.add_tpc_op(t).has_value());
        ChainedStepImage img{};
        REQUIRE(!b.finalize(img, &err));
    }

    // Image overflowing small arc_window MUST fail!
    {
        ChainedStepBuildConfig cfg{};
        cfg.bind_scal_window(kTestHbmBase, kTestArcBase, /*too tiny=*/512ULL, 0ULL);
        cfg.kernel_epoch = 1ULL;
        ChainedStepBuilder b(cfg);
        ChainedTpcOpSpec t{}; t.kernel_text_va = kTestHbmBase + 0x1000; t.kernel_code_hash = 1u;
        REQUIRE(b.add_tpc_op(t).has_value());
        ChainedStepImage img{};
        REQUIRE(!b.finalize(img, &err));
    }
}

// ----------------------------------------------------------------------------
// Test 8: P1-T1-4 Anti-Stale Epoch & Per-Op Kernel Code Hash Guards
// ----------------------------------------------------------------------------
void test_p1_t1_4_anti_stale_epoch_and_hashes() {
    using namespace banz;
    std::string err;

    // 1. kernel_epoch == 0 rejected in finalize()!
    {
        ChainedStepBuilder b(make_bound_cfg(/*epoch=*/0ULL));
        ChainedTpcOpSpec t{}; t.kernel_text_va = kTestHbmBase + 0x1000; t.kernel_code_hash = 123u;
        REQUIRE(b.add_tpc_op(t).has_value());
        ChainedStepImage img{};
        REQUIRE(!b.finalize(img, &err));
    }

    // 2. TPC & MTP_VERIFY without kernel_code_hash rejected!
    {
        ChainedStepBuilder b(make_bound_cfg(1ULL));
        ChainedTpcOpSpec t{}; t.kernel_text_va = kTestHbmBase + 0x1000; t.kernel_code_hash = 0ULL;
        REQUIRE(!b.add_tpc_op(t).has_value());

        ChainedStepBuilder b2(make_bound_cfg(1ULL));
        REQUIRE(!b2.add_mtp_verify_op(t).has_value());
    }

    // 3. Single-bit flip, epoch drift, reorder, count mismatch, zero epoch/hash all rejected!
    std::vector<uint8_t> k0 = {1,2,3,4,5,6,7,8};
    std::vector<uint8_t> k1 = {9,10,11,12,13,14,15,16};
    const uint64_t h0 = fnv1a_64(k0.data(), k0.size());
    const uint64_t h1 = fnv1a_64(k1.data(), k1.size());

    ChainedStepBuilder b(make_bound_cfg(100ULL));
    ChainedTpcOpSpec t0{}; t0.kernel_text_va = kTestHbmBase + 0x1000; t0.kernel_code_hash = h0;
    ChainedTpcOpSpec t1{}; t1.kernel_text_va = kTestHbmBase + 0x2000; t1.kernel_code_hash = h1;
    REQUIRE(b.add_tpc_op(t0).has_value() && b.add_tpc_op(t1).has_value());
    ChainedStepImage img{};
    REQUIRE(b.finalize(img, &err));

    const uint64_t good[2] = {h0, h1};
    const uint64_t comb = combine_kernel_code_hashes(good, 2u);
    REQUIRE(img.validate_epoch_and_hashes(100ULL, comb));
    REQUIRE(img.validate_epoch_and_hashes(100ULL, good, 2u));
    REQUIRE(!img.validate_epoch_and_hashes(0ULL, comb));
    REQUIRE(!img.validate_epoch_and_hashes(101ULL, comb));
    REQUIRE(!img.validate_epoch_and_hashes(100ULL, 0ULL));
    k1[2] ^= 0x01u;
    const uint64_t mut[2] = {h0, fnv1a_64(k1.data(), k1.size())};
    REQUIRE(!img.validate_epoch_and_hashes(100ULL, mut, 2u));
    const uint64_t rev[2] = {h1, h0};
    REQUIRE(!img.validate_epoch_and_hashes(100ULL, rev, 2u));
    REQUIRE(!img.validate_epoch_and_hashes(100ULL, good, 1u));
}

// ----------------------------------------------------------------------------
// Test 9: P1-T1-8 DualStreamSobAllocator Gate, 32-Signal Units & 40L A/B DAG
// ----------------------------------------------------------------------------
void test_dual_stream_ab_and_gates() {
    using namespace banz;

    // Gate MUST be false until live 2-card/silicon test verifies producer signal parity!
    static_assert(!kDualStreamSobSiliconValidated, "kDualStreamSobSiliconValidated must be false");
    static_assert(!DualStreamSobAllocator::can_dispatch_live_dual_stream(), "must be gated off");

    // Exact 32-signal TPC threshold unit checks
    REQUIRE(!compute_tpc_vsob_threshold_units(24u, 1u).has_value());  // 24 < 32 (internal vet!)
    REQUIRE(!compute_tpc_vsob_threshold_units(24u, 2u).has_value());  // 48 % 32 != 0
    REQUIRE(!compute_tpc_vsob_threshold_units(0u, 32u).has_value());  // 0
    REQUIRE(compute_tpc_vsob_threshold_units(16u, 2u) == 1u);         // 32 / 32 = 1
    REQUIRE(compute_tpc_vsob_threshold_units(24u, 4u) == 3u);         // 96 / 32 = 3
    REQUIRE(compute_tpc_vsob_threshold_units(24u, 8u) == 6u);         // 192 / 32 = 6
    REQUIRE(!compute_tpc_vsob_threshold_units(32u, 1024u).has_value()); // > 1023 max

    DualStreamSobAllocator alloc(128u, 64u);
    REQUIRE(!alloc.alloc_tpc_signal_for_engines(0u, 24u, 1u).has_value());
    const auto t_first = alloc.alloc_tpc_signal_for_engines(0u, 24u, 4u);
    REQUIRE(t_first.has_value() && t_first->threshold == 3u);

    // reset(false) MUST refuse without zeroing threshold!
    REQUIRE(!alloc.reset(/*so_set_released=*/false));
    const auto t_second = alloc.alloc_tpc_signal_for_engines(0u, 24u, 4u);
    REQUIRE(t_second.has_value() && t_second->threshold == 6u);
    REQUIRE(alloc.reset(/*so_set_released=*/true));

    // Full 40L A/B interleaved chain (all cross-engine edges synced with exact 32-signal units)
    ChainedStepBuilder builder(make_bound_cfg(10ULL));
    std::vector<DualStreamDagNode> sys_dag;
    uint32_t nid = 0u;
    std::optional<uint32_t> prev_op[2], prev_dag[2];
    std::optional<StreamSobToken> prev_tpc[2];

    for (uint32_t l = 0u; l < 40u; ++l) {
        for (uint8_t lane = 0u; lane < 2u; ++lane) {
            auto edma_tok = alloc.alloc_edma_signal(lane, 1u);
            ChainedEdmaOpSpec edma{};
            edma.layer_idx = static_cast<int32_t>(l);
            edma.lane_id   = lane;
            edma.wd_ctxt   = make_equal_linear_edma_wd(kTestHbmBase + 0x10000ULL * (l * 2u + lane + 1u),
                                                       kTestSramBase + lane * 0x1000000ULL,
                                                       5u * 4096u);
            if (prev_op[lane].has_value()) {
                edma.deps.push_back(*prev_op[lane]);
                edma.wait_vsob_bitmap      = ::ge::kVirtSobBitTpc;
                edma.wait_vsob_ids.tpc_raw = prev_tpc[lane]->raw_vsob;
            }
            const auto eo = builder.add_edma_op(edma);
            REQUIRE(eo.has_value());
            DualStreamDagNode de{nid++, static_cast<int32_t>(l), lane, DagEngineClass::EDMA,
                                 edma.wait_vsob_bitmap, edma.wait_vsob_ids, {}, false};
            if (prev_dag[lane].has_value()) de.deps.push_back(*prev_dag[lane]);
            sys_dag.push_back(de);

            ChainedMmeOpSpec mme{};
            mme.layer_idx              = static_cast<int32_t>(l);
            mme.lane_id                = lane;
            mme.wait_vsob_bitmap       = ::ge::kVirtSobBitEdma;
            mme.wait_vsob_ids.edma_raw = edma_tok->raw_vsob;
            mme.deps                   = {*eo};
            mme.addr_a = kTestHbmBase + 0x10000ULL; mme.addr_b = kTestSramBase; mme.addr_cout0 = kTestHbmBase + 0x80000ULL;
            const auto mo = builder.add_mme_op(mme);
            REQUIRE(mo.has_value());
            auto mme_tok = alloc.alloc_mme_signal(lane, 1u);
            DualStreamDagNode dm{nid++, static_cast<int32_t>(l), lane, DagEngineClass::MME,
                                 mme.wait_vsob_bitmap, mme.wait_vsob_ids, {de.node_id}, false};
            sys_dag.push_back(dm);

            ChainedTpcOpSpec tpc{};
            tpc.layer_idx             = static_cast<int32_t>(l);
            tpc.lane_id               = lane;
            tpc.wait_vsob_bitmap      = ::ge::kVirtSobBitMme;
            tpc.wait_vsob_ids.mme_raw = mme_tok->raw_vsob;
            tpc.deps                  = {*mo};
            tpc.kernel_text_va        = kTestHbmBase + 0x2000ULL;
            tpc.kernel_code_hash      = kKernHashBase + 20u;
            tpc.sig_inc_value         = 4u;
            const auto to = builder.add_tpc_op(tpc);
            REQUIRE(to.has_value());
            auto tpc_tok = alloc.alloc_tpc_signal_for_engines(lane, 24u, 4u);
            DualStreamDagNode dt{nid++, static_cast<int32_t>(l), lane, DagEngineClass::TPC,
                                 tpc.wait_vsob_bitmap, tpc.wait_vsob_ids, {dm.node_id}, false};
            sys_dag.push_back(dt);

            DualStreamDagNode dp{nid++, static_cast<int32_t>(l), lane, DagEngineClass::PDMA, 0u, {}, {dt.node_id}, false};
            DualStreamDagNode da{nid++, static_cast<int32_t>(l), lane, DagEngineClass::ALLREDUCE, 0u, {}, {dp.node_id}, false};
            sys_dag.push_back(dp);
            sys_dag.push_back(da);

            prev_op[lane]  = *to;
            prev_dag[lane] = da.node_id;
            prev_tpc[lane] = *tpc_tok;
        }
    }

    REQUIRE(alloc.are_streams_strictly_disjoint());
    ChainedStepImage img{};
    std::string err;
    REQUIRE(builder.finalize(img, &err));
    REQUIRE(verify_ecb_image_integrity(img, &err));

    const auto r_img = verify_dual_stream_dag(img);
    REQUIRE(r_img.valid && r_img.acyclic && r_img.sobs_strictly_disjoint);
    REQUIRE(r_img.unsynced_cross_engine_edges == 0u && r_img.false_cross_stream_edges == 0u);
    REQUIRE(r_img.concurrent_mme_a_vs_other_b == 40u && r_img.concurrent_mme_b_vs_other_a == 40u);

    const auto r_sys = verify_dual_stream_dag(sys_dag);
    REQUIRE(r_sys.valid && r_sys.concurrent_mme_a_vs_other_b == 40u && r_sys.concurrent_mme_b_vs_other_a == 40u);

    // Negative: false cross-stream edge (node 16 is L1 lane 1 MME -> add L0 lane 0 EDMA 0)
    auto bad_cross = sys_dag;
    REQUIRE(bad_cross[0].lane_id == 0u && bad_cross[16].lane_id == 1u);
    bad_cross[16].deps.push_back(bad_cross[0].node_id);
    const auto rc = verify_dual_stream_dag(bad_cross);
    REQUIRE(!rc.valid && rc.false_cross_stream_edges == 1u);
    bad_cross[16].explicit_sync_barrier = true;
    REQUIRE(verify_dual_stream_dag(bad_cross).valid);

    // Negative: cycle & wrong parity
    std::vector<DualStreamDagNode> cyc = {
        {0u, 0, 0u, DagEngineClass::TPC, 0u, {}, {1u}, false},
        {1u, 0, 0u, DagEngineClass::TPC, 0u, {}, {0u}, false},
    };
    REQUIRE(!verify_dual_stream_dag(cyc).acyclic);

    std::vector<DualStreamDagNode> par = {
        {0u, 0, 0u, DagEngineClass::MME, ::ge::kVirtSobBitTpc,
         ::ge::VirtSobIds{::ge::pack_tpc_virt_sob(3u, 1u), 0u, 0u, 0u, 0u}, {}, false},
    };
    REQUIRE(verify_dual_stream_dag(par).invalid_vsob_parity_nodes == 1u);
}

// ----------------------------------------------------------------------------
// Test 10: P1-T1-9/10 + P2-5 EightEdmaTransferPlan Exact 1x Disjoint Coverage
// ----------------------------------------------------------------------------
void test_eight_edma_reclaim_zero_overlap_and_gates() {
    using namespace banz;
    static_assert(!kEightEdmaSiliconValidated, "kEightEdmaSiliconValidated must be false");

    auto assert_exact_1x_coverage = [](const EightEdmaTransferPlan& p, uint64_t src_base, uint64_t dst_base) {
        const uint64_t total = p.total_bytes;
        const size_t nchunks = static_cast<size_t>(total / 128ull);
        // Track exact per-128B-chunk hit count across actual hardware WD / NIC contexts!
        std::vector<uint8_t> cov(nchunks, 0u);
        auto mark = [&](uint64_t off_bytes, uint64_t sz_bytes) {
            REQUIRE((off_bytes % 128ull) == 0ull && (sz_bytes % 128ull) == 0ull);
            REQUIRE(off_bytes + sz_bytes <= total);
            const size_t c0 = static_cast<size_t>(off_bytes / 128ull);
            const size_t cn = static_cast<size_t>(sz_bytes / 128ull);
            for (size_t i = 0; i < cn; ++i) {
                cov[c0 + i] = static_cast<uint8_t>(cov[c0 + i] + 1u);
            }
        };

        if (p.uses_shared_compute_wd_ctxt) {
            REQUIRE(!p.uses_per_engine_compute_wd_ctxts);
            REQUIRE(p.compute_wd_ctxt.dma_commit_reg == 0x80000001u);
            const uint64_t box = p.compute_wd_ctxt.dst_tensor.box_size[0];
            REQUIRE(box > 0ull);
            for (uint32_t e = 0u; e < 5u; ++e) {
                REQUIRE(p.compute_wd_ctxt.src_tensor.box_offset[e] == p.compute_wd_ctxt.dst_tensor.box_offset[e]);
                mark(p.compute_wd_ctxt.dst_tensor.box_offset[e], box);
            }
        } else {
            REQUIRE(p.uses_per_engine_compute_wd_ctxts);
            // Shared WD context MUST be zeroed so no caller can dispatch overlapping boxes!
            REQUIRE(p.compute_wd_ctxt.dma_commit_reg == 0u && p.compute_wd_ctxt.dst_tensor.box_size[0] == 0u);
            for (uint32_t e = 0u; e < 5u; ++e) {
                const auto& pw = p.per_engine_wd_ctxts[e];
                if (p.size[e] == 0ull) {
                    REQUIRE(pw.dma_commit_reg == 0u);
                } else {
                    REQUIRE(pw.dma_commit_reg == 0x80000001u);
                    REQUIRE(pw.src_tensor.addr_offset == src_base + p.offset[e]);
                    REQUIRE(pw.dst_tensor.addr_offset == dst_base + p.offset[e]);
                    REQUIRE(pw.dst_tensor.box_size[0] == p.size[e]);
                    mark(pw.dst_tensor.addr_offset - dst_base, pw.dst_tensor.box_size[0]);
                }
            }
        }

        for (uint32_t i = 0u; i < 3u; ++i) {
            if (p.size[5u + i] == 0ull) continue;
            const auto& nc = p.nic_lin_ops[i];
            REQUIRE(nc.opcode == kNicEdmaCmdLinOpsV3Opcode);
            REQUIRE(nc.transfer_size == p.size[5u + i]);
            const uint64_t dst = static_cast<uint64_t>(nc.dst_addr_lo) |
                                 (static_cast<uint64_t>(nc.dst_addr_hi) << 32u);
            mark(dst - dst_base, nc.transfer_size);
        }

        // EVERY single 128B chunk in [0, total_bytes) covered by EXACTLY 1 engine (0 overlap, 0 gap)!
        for (size_t i = 0; i < nchunks; ++i) {
            REQUIRE(cov[i] == 1u);
        }
        REQUIRE(p.offset[7] + p.size[7] == total);
    };

    // Test 768 B (internal vet P1-T1-9 exact counterexample!) + all 15 sizes in BOTH 5-EDMA & 8-EDMA!
    const uint64_t sizes[] = {
        128ULL, 384ULL, 640ULL, 768ULL, 896ULL, 1024ULL, 1152ULL,
        13ULL * 128ULL, 97ULL * 128ULL, 1009ULL * 128ULL,
        4ULL * 1024ULL * 1024ULL,
        18ULL * 1024ULL * 1024ULL - 896ULL,
        18ULL * 1024ULL * 1024ULL - 384ULL,
        18ULL * 1024ULL * 1024ULL - 128ULL,
        18ULL * 1024ULL * 1024ULL,
        147451ULL * 128ULL,
    };
    for (uint64_t bytes : sizes) {
        // 5-EDMA mode (default live-safe gated fallback)
        EightEdmaConfig c5{};
        c5.src_va = kTestHbmBase; c5.dst_va = kTestSramBase; c5.total_bytes = bytes; c5.world_size = 1u;
        EightEdmaTransferPlan p5{};
        REQUIRE(EightEdmaTransferPlan::build(c5, p5));
        REQUIRE(p5.active_engines == 5u && p5.gated_by_silicon_flag && !p5.dry_run_only);
        REQUIRE(p5.dma_commit_reg == 0x80000001u);
        if (bytes == 768ULL) {
            REQUIRE(!p5.uses_shared_compute_wd_ctxt && p5.uses_per_engine_compute_wd_ctxts);
        }
        if (bytes == 640ULL) {
            REQUIRE(p5.uses_shared_compute_wd_ctxt && !p5.uses_per_engine_compute_wd_ctxts);
        }
        assert_exact_1x_coverage(p5, c5.src_va, c5.dst_va);

        // 8-EDMA dry-run planning mode
        EightEdmaConfig c8 = c5;
        c8.allow_unvalidated_dry_run = true;
        c8.nic_sob_addr_lsb          = kTestNicSobLsb;
        EightEdmaTransferPlan p8{};
        REQUIRE(EightEdmaTransferPlan::build(c8, p8));
        REQUIRE(p8.active_engines == 8u);
        REQUIRE(p8.dry_run_only && !p8.live_dispatchable && !p8.can_dispatch_live_8_edma());
        REQUIRE(std::fabs(p8.parallelism_speedup() - 1.6) < 1e-9);
        assert_exact_1x_coverage(p8, c8.src_va, c8.dst_va);
    }

    // require_equal_compute_boxes rejects 768 B (6 chunks % 5 != 0)
    {
        EightEdmaConfig c{};
        c.src_va = kTestHbmBase; c.dst_va = kTestSramBase; c.total_bytes = 768ULL;
        c.require_equal_compute_boxes = true;
        EightEdmaTransferPlan p{};
        REQUIRE(!EightEdmaTransferPlan::build(c, p));
    }

    // P1-T1-10: Reject nic_sob_addr_lsb == 0!
    {
        EightEdmaConfig c{};
        c.src_va = kTestHbmBase; c.dst_va = kTestSramBase; c.total_bytes = 4096ULL;
        c.allow_unvalidated_dry_run = true;
        c.nic_sob_addr_lsb = 0u;
        EightEdmaTransferPlan p{};
        REQUIRE(!EightEdmaTransferPlan::build(c, p));

        ArcCmdNicEdmaLinOpsV3 nic{};
        REQUIRE(!encode_nic_edma_lin_ops_v3(kTestHbmBase, kTestSramBase, 256u, 0u, nic));
        REQUIRE(!encode_nic_edma_lin_ops_v3(kTestHbmBase, kTestSramBase, 256u, 0x80000000u, nic));
        REQUIRE(!encode_nic_edma_lin_ops_v3(0x2000000000000000ULL, kTestSramBase, 256u, kTestNicSobLsb, nic));
    }

    // 5-EDMA fallback when HCL NIC is active
    {
        EightEdmaConfig c{};
        c.src_va = kTestHbmBase; c.dst_va = kTestSramBase; c.total_bytes = 4096ULL;
        c.world_size = 4u; c.using_fast_ar_shm = true; c.hcl_scaleup_nic_active = true;
        c.allow_unvalidated_dry_run = true; c.nic_sob_addr_lsb = kTestNicSobLsb;
        EightEdmaTransferPlan p{};
        REQUIRE(EightEdmaTransferPlan::build(c, p) && p.active_engines == 5u && !p.dry_run_only);
    }

    // P2-5: Reject Gaudi-1 bit 3 (0x8) on BOTH linear AND non-linear (tensor/transpose) EDMA ops!
    {
        ChainedStepBuilder b1(make_bound_cfg());
        ChainedEdmaOpSpec lin{}; lin.wd_ctxt.dma_op = ::ge::kEdmaOpMemcpyLinear; lin.wd_ctxt.dma_commit_reg = 0x09u;
        REQUIRE(!b1.add_edma_op(lin).has_value());

        ChainedStepBuilder b2(make_bound_cfg());
        ChainedEdmaOpSpec ten{}; ten.wd_ctxt.dma_op = ::ge::kEdmaOpMemcpyTensor; ten.wd_ctxt.dma_commit_reg = 0x09u;
        REQUIRE(!b2.add_edma_op(ten).has_value());

        ChainedStepBuilder b3(make_bound_cfg());
        ChainedEdmaOpSpec ok_ten{}; ok_ten.wd_ctxt.dma_op = ::ge::kEdmaOpMemcpyTensor; ok_ten.wd_ctxt.dma_commit_reg = 0x01u;
        REQUIRE(b3.add_edma_op(ok_ten).has_value());
    }
}

// ----------------------------------------------------------------------------
// Test 11: MME Dual-Output + TPC Config/RMW + P1-T1-11 two_boxes Guards
// ----------------------------------------------------------------------------
void test_mme_dual_output_and_tpc_helpers() {
    using namespace banz;

    std::array<uint32_t, ::ge::kGaudi2MmeDescDwords> dw{};
    dw[10] = 0x00050123u;
    uint32_t cmd = ::ge::kMmeCommitAllMask;
    constexpr uint64_t kC0 = 0x1000FFFFFD100000ULL;
    constexpr uint64_t kC1 = 0x100123456789AB00ULL;

    // Gate D2 live silicon proof (Module 5): default alias_agu_out1_from_agu0 == false -> 0x03FF (NOT 0x63FF!).
    static_assert(kMmeCmdDualOutCommit == 0x000003FFu, "kMmeCmdDualOutCommit must be 0x03FF per Gate D2");
    REQUIRE(!ChainedMmeOpSpec{}.alias_agu_out1);

    REQUIRE(enable_mme_dual_output(dw, cmd, kC0, kC1));
    REQUIRE((dw[10] & 0x00C00000u) == 0x00C00000u && (dw[10] & 0x00050123u) == 0x00050123u);
    REQUIRE(dw[0] == static_cast<uint32_t>(kC1) && dw[1] == static_cast<uint32_t>(kC1 >> 32u));
    REQUIRE(dw[2] == static_cast<uint32_t>(kC0) && dw[3] == static_cast<uint32_t>(kC0 >> 32u));
    REQUIRE(cmd == 0x000003FFu && is_mme_dual_output_valid(dw, cmd));

    // Stale 0x63FF / 0x23FF / 0x43FF alias bits rejected by is_mme_dual_output_valid and cleared by default helper!
    REQUIRE(!is_mme_dual_output_valid(dw, 0x000063FFu));
    REQUIRE(!is_mme_dual_output_valid(dw, 0x000023FFu));
    REQUIRE(!is_mme_dual_output_valid(dw, 0x000043FFu));
    uint32_t stale_cmd = 0x000063FFu;
    REQUIRE(enable_mme_dual_output(dw, stale_cmd, kC0, kC1));
    REQUIRE(stale_cmd == 0x000003FFu && is_mme_dual_output_valid(dw, stale_cmd));

    // Explicit alias opt-in sets 0x63FF (only accepted with allow_agu_alias=true).
    uint32_t alias_cmd = ::ge::kMmeCommitAllMask;
    REQUIRE(enable_mme_dual_output(dw, alias_cmd, kC0, kC1, /*alias_agu_out1_from_agu0=*/true));
    REQUIRE(alias_cmd == 0x000063FFu);
    REQUIRE(!is_mme_dual_output_valid(dw, alias_cmd));
    REQUIRE(is_mme_dual_output_valid(dw, alias_cmd, /*allow_agu_alias=*/true));

    auto copy = dw;
    REQUIRE(!enable_mme_dual_output(dw, cmd, kC0, 0ULL) && dw == copy);
    REQUIRE(!enable_mme_dual_output(dw, cmd, 0ULL, kC1) && dw == copy);

    // internal W7 P1-1: Pre-set storeEn1 descriptor & explicit 0x63FF/0x23FF/0x43FF rejected in
    // add_mme_op, finalize(), AND verify_ecb_image_integrity()!
    {
        std::string err;
        auto make_preset_mme = [&](uint32_t commit_val, bool enable_flag, bool alias_flag) {
            ChainedMmeOpSpec m{};
            m.addr_a             = kTestHbmBase + 0x10000ULL;
            m.addr_b             = kTestHbmBase + 0x20000ULL;
            m.addr_cout0         = kC0;
            m.addr_cout1         = kC1;
            m.enable_dual_output = enable_flag;
            m.alias_agu_out1     = alias_flag;
            m.mme_commit_reg     = commit_val;
            if (!enable_flag) {
                m.desc_dwords[kMmeDescHeaderLowIdx] = kMmeHeaderStoreEn0Bit | kMmeHeaderStoreEn1Bit;
            }
            return m;
        };

        // 1. Pre-set dual-output descriptor (enable_dual_output=false) with 0x63FF / 0x23FF / 0x43FF rejected!
        for (uint32_t bad_cmd : {0x000063FFu, 0x000023FFu, 0x000043FFu, 0x0000007Fu}) {
            ChainedStepBuilder b(make_bound_cfg(111ULL));
            REQUIRE(!b.add_mme_op(make_preset_mme(bad_cmd, /*enable_flag=*/false, /*alias_flag=*/false)).has_value());
        }

        // 2. enable_dual_output=true with alias_agu_out1=false and explicit 0x63FF rejected!
        {
            ChainedStepBuilder b(make_bound_cfg(112ULL));
            REQUIRE(!b.add_mme_op(make_preset_mme(0x000063FFu, /*enable_flag=*/true, /*alias_flag=*/false)).has_value());
        }

        // 3. enable_dual_output=true with alias_agu_out1=true (0x63FF) rejected by finalize() Gate D2!
        {
            ChainedStepBuilder b(make_bound_cfg(113ULL));
            REQUIRE(b.add_mme_op(make_preset_mme(::ge::kMmeCommitAllMask, /*enable_flag=*/true, /*alias_flag=*/true)).has_value());
            ChainedStepImage img{};
            REQUIRE(!b.finalize(img, &err));
        }

        // 4. Pre-set dual-output descriptor with safe 0x03FF succeeds end-to-end; tampering
        //    either MmeWdCtxt::mme_commit_reg OR static QMAN WREG_32 0xB004 to 0x63FF is caught
        //    by verify_ecb_image_integrity() (even if rec.dual_output_mme is cleared!).
        ChainedStepBuilder b(make_bound_cfg(114ULL));
        REQUIRE(b.add_mme_op(make_preset_mme(0x000003FFu, /*enable_flag=*/false, /*alias_flag=*/false)).has_value());
        ChainedStepImage good{};
        REQUIRE(b.finalize(good, &err));
        REQUIRE(good.op_records.size() == 1u && good.op_records[0].dual_output_mme);
        REQUIRE(verify_ecb_image_integrity(good, &err));

        // Tamper MmeWdCtxt::mme_commit_reg -> 0x63FF
        {
            auto bad = good;
            ::ge::MmeWdCtxt mwd{};
            const size_t woff = bad.op_records[0].wd_ctxt_image_offset;
            std::memcpy(&mwd, bad.hbm_image.data() + woff, sizeof(mwd));
            mwd.mme_commit_reg = 0x000063FFu;
            std::memcpy(bad.hbm_image.data() + woff, &mwd, sizeof(mwd));
            REQUIRE(!verify_ecb_image_integrity(bad, &err));
            // Also rejected if dual_output_mme metadata flag is spoofed false!
            bad.op_records[0].dual_output_mme = false;
            REQUIRE(!verify_ecb_image_integrity(bad, &err));
        }

        // Tamper static QMAN WREG_32 kRegMmeCtrlLoCmd (offset 752 in 768B payload) -> 0x63FF
        {
            auto bad = good;
            const size_t cmd_off = bad.op_records[0].payload_image_offset + 752u;
            const uint32_t bad_val = 0x000063FFu;
            std::memcpy(bad.hbm_image.data() + cmd_off, &bad_val, sizeof(bad_val));
            REQUIRE(!verify_ecb_image_integrity(bad, &err));
        }
    }

    auto t = ::ge::make_tpc_tensor_2d(kTestHbmBase, ::ge::kTpcDtBf16, 1024u, 32u, false);
    set_tpc_tensor_dup_oob(t, true);
    set_tpc_tensor_prefetch_disable(t, true);
    set_tpc_tensor_l0_bypass(t, true);
    REQUIRE(set_tpc_tensor_rmw(t, TpcRmwOp::Max0Add, true));
    REQUIRE((t.tensor_config & 0x07E80000u) == (0x01000000u | 0x02000000u | 0x04000000u | 0x00080000u | (4u << 21u)));
    static_assert(make_tpc_st_tnsr_rmw_sel(TpcRmwOp::Max0Add) == 0x1C0u);

    // P1-T1-11: configure_tpc_two_boxes strictly requires num_engines==24, q>=1, shuffle<24!
    ::ge::TpcWdCtxt wd{};
    wd.shuffle_index = 5u;
    REQUIRE(configure_tpc_two_boxes(wd, 0u, 48u, 24u) && wd.enable_two_boxes == 0u && wd.box_size[0] == 2u);
    REQUIRE(configure_tpc_two_boxes(wd, 1u, 25u, 24u) && wd.enable_two_boxes == 1u &&
            wd.two_box_tpc_index == 1u && wd.box_size[1] == 2u && wd.shuffle_index == 5u);
    REQUIRE(configure_tpc_two_boxes(wd, 0u, 24u, 24u) && wd.enable_two_boxes == 0u && wd.box_size[0] == 1u);
    REQUIRE(!configure_tpc_two_boxes(wd, 0u, 23u, 24u));  // q == 0 rejected!
    REQUIRE(!configure_tpc_two_boxes(wd, 0u, 9u, 24u));   // q == 0 rejected!
    REQUIRE(!configure_tpc_two_boxes(wd, 0u, 100u, 32u)); // num_engines != 24 rejected!
    REQUIRE(!configure_tpc_two_boxes(wd, 0u, 100u, 255u));
    wd.shuffle_index = 24u;
    REQUIRE(!configure_tpc_two_boxes(wd, 0u, 48u, 24u));  // shuffle >= 24 rejected!
    wd.shuffle_index = 0u;
    wd.box_size[0] = 1u;
    REQUIRE(!set_tpc_two_boxes(wd, 0u, 1u));              // Decrementing box_size 1 -> 0 rejected!
}

// ----------------------------------------------------------------------------
// Test 12: P2-1 Static Reserved Bit Gate & P2-4 Explicit/Auto wd_ctxt_id Guard
// ----------------------------------------------------------------------------
void test_p2_1_and_p2_4_guards() {
    using namespace banz;
    std::string err;

    // P2-1: default reserved == 0 (Intel spec); opt-in sets reserved == 1 on yield == 1
    for (bool opt_in : {false, true}) {
        auto cfg = make_bound_cfg();
        cfg.emit_synapse_1242_static_reserved_bit = opt_in;
        ChainedStepBuilder b(cfg);
        ChainedTpcOpSpec t{}; t.kernel_text_va = kTestHbmBase + 0x1000; t.kernel_code_hash = 7u;
        REQUIRE(b.add_tpc_op(t).has_value());
        ChainedStepImage img{};
        REQUIRE(b.finalize(img, &err));
        ::ge::EngCmdStaticDescV2 cmd{};
        std::memcpy(&cmd, img.hbm_image.data() + img.groups[1].static_offset + 4u, sizeof(cmd));
        REQUIRE(cmd.yield == 1u && cmd.reserved == (opt_in ? 1u : 0u));
    }

    // P2-4: Mixing explicit & auto wd_ctxt_id never reuses slot back-to-back!
    {
        ChainedStepBuilder b(make_bound_cfg());
        ChainedTpcOpSpec t{}; t.kernel_text_va = kTestHbmBase + 0x1000; t.kernel_code_hash = 7u;
        t.wd_ctxt_id = 3u;
        REQUIRE(b.add_tpc_op(t).has_value());
        t.wd_ctxt_id = kAutoWdCtxtId;
        REQUIRE(b.add_tpc_op(t).has_value()); // Must advance to 4 (not 0 or 3!)
        ChainedStepImage img{};
        REQUIRE(b.finalize(img, &err));
        REQUIRE(img.op_records[0].wd_ctxt_id == 3u && img.op_records[1].wd_ctxt_id == 4u);

        // Explicit back-to-back same slot rejected!
        ChainedStepBuilder b2(make_bound_cfg());
        t.wd_ctxt_id = 2u;
        REQUIRE(b2.add_tpc_op(t).has_value());
        REQUIRE(!b2.add_tpc_op(t).has_value());
    }
}

// ----------------------------------------------------------------------------
// Test 13: P1-T1-3 + P2-3 Malformed-Image Integrity Verifier Hardening
// ----------------------------------------------------------------------------
void test_p1_t1_3_malformed_image_hardening() {
    using namespace banz;
    std::string err;

    ChainedStepBuilder b(make_bound_cfg(9ULL));
    ChainedTpcOpSpec op{};
    op.kernel_text_va   = kTestHbmBase + 0x1000ULL;
    op.kernel_code_hash = 99u;
    op.tensors.push_back(::ge::make_tpc_tensor_2d(kTestHbmBase + 0x2000ULL, ::ge::kTpcDtBf16, 64u, 1u));
    op.tensor_patch_kinds = {PatchKind::TokenIds};
    REQUIRE(b.add_tpc_op(op).has_value());

    ChainedStepImage good{};
    REQUIRE(b.finalize(good, &err));
    REQUIRE(verify_ecb_image_integrity(good, &err));

    // 1. ccb_command_alignment == 0 (was div-by-zero!), 12 (non-pow2), 512 (>256)
    for (uint32_t bad_align : {0u, 2u, 12u, 512u}) {
        auto bad = good;
        bad.ccb_command_alignment = bad_align;
        REQUIRE(!verify_ecb_image_integrity(bad, &err));
    }

    // 2. Truncated UPDATE_RECIPE_BASE_V2 at pos = size - 4 with align = 4 (was 4B OOB read!)
    {
        auto bad = good;
        bad.ccb_command_alignment = 4u;
        bad.ccb_bytes.assign(256u, 0u);
        // Fill bytes [0..251] with single 4B NOPs (opcode=5, padding_count=0)
        for (size_t off = 0u; off < 252u; off += 4u) {
            const uint32_t nop_word = ::ge::kOpNop;
            std::memcpy(bad.ccb_bytes.data() + off, &nop_word, 4u);
        }
        const uint32_t trunc_urb = ::ge::kOpUpdateRecipeBaseV2; // Only 4 B remain before EOF!
        std::memcpy(bad.ccb_bytes.data() + 252u, &trunc_urb, 4u);
        REQUIRE(!verify_ecb_image_integrity(bad, &err));
    }

    // 3. 32-bit unsigned wrap on group offsets
    {
        auto bad = good;
        bad.groups[1].dyn_offset = 0xFFFFFF00u;
        bad.groups[1].dyn_bytes  = 0x200u;
        REQUIRE(!verify_ecb_image_integrity(bad, &err));
    }

    // 4. P2-3: Static descriptor addr_offset < payload_offset (pointing into ECB opcodes!)
    {
        auto bad = good;
        const uint32_t off = bad.groups[1].static_offset + 4u;
        ::ge::EngCmdStaticDescV2 cmd{};
        std::memcpy(&cmd, bad.hbm_image.data() + off, sizeof(cmd));
        cmd.addr_offset = 0u;
        std::memcpy(bad.hbm_image.data() + off, &cmd, sizeof(cmd));
        REQUIRE(!verify_ecb_image_integrity(bad, &err));
    }

    // 5. P2-3: kEcbSchedDmaV2 with size==0 OR addr_index!=0 OR addr_offset<payload_offset rejected!
    {
        auto inject_dmav2 = [&](uint8_t sz, uint8_t aidx, uint32_t aoff) {
            auto bad = good;
            const uint32_t off = bad.groups[1].dyn_offset + 4u + 8u + 4u; // Overwrite tail NOP
            ::ge::EngCmdSchedDmaV2 d2{};
            d2.cmd_type    = ::ge::kEcbSchedDmaV2;
            d2.size        = sz;
            d2.addr_index  = aidx;
            d2.addr_offset = aoff;
            std::memcpy(bad.hbm_image.data() + off, &d2, sizeof(d2));
            ::ge::EngCmdNop tail{};
            tail.cmd_type = ::ge::kEcbNop;
            tail.padding  = static_cast<uint32_t>((256u - (off - bad.groups[1].dyn_offset + 8u)) / 4u - 1u);
            std::memcpy(bad.hbm_image.data() + off + 8u, &tail, sizeof(tail));
            return verify_ecb_image_integrity(bad, &err);
        };
        REQUIRE(!inject_dmav2(0u, 0u, good.payload_offset));  // size == 0
        REQUIRE(!inject_dmav2(64u, 3u, good.payload_offset)); // addr_index == 3
        REQUIRE(!inject_dmav2(64u, 0u, 0u));                  // addr_offset < payload_offset
        REQUIRE(inject_dmav2(64u, 0u, good.payload_offset));  // valid!
    }

    // 6. Unaligned patch slot (4 mod 8) rejected by BOTH verifier and apply_step_patches!
    {
        auto bad = good;
        bad.patch_slots[0].byte_offset += 4u;
        REQUIRE(!verify_ecb_image_integrity(bad, &err));
        const StepPatchUpdate up{PatchKind::TokenIds, 0u, false, kPatchAnyLayer, kPatchAnyTag,
                                 kTestHbmBase + 0x9990ULL, false};
        REQUIRE(!apply_step_patches(bad, &up, 1u, nullptr, &err));
    }

    // 7. Tampered allocate_so_set metadata & arc_window & epoch==0 rejected!
    {
        auto bad = good; bad.release_so_set = !bad.release_so_set;
        REQUIRE(!verify_ecb_image_integrity(bad, &err));
        bad = good; bad.arc_window.window_bytes = 256u;
        REQUIRE(!verify_ecb_image_integrity(bad, &err));
        bad = good; bad.kernel_epoch = 0ULL;
        REQUIRE(!verify_ecb_image_integrity(bad, &err));
        bad = good; bad.b2b_exec_with_no_fence = true; bad.flight_slot_count = 1u;
        REQUIRE(!verify_ecb_image_integrity(bad, &err));
    }
}

// ----------------------------------------------------------------------------
// Test 14: internal Delta Re-Vet N-2 Cross-Engine Producer Ordinal Wait Check
// ----------------------------------------------------------------------------
void test_n2_cross_engine_producer_ordinal_wait_check() {
    using namespace banz;
    static_assert(!kEightEdmaSiliconValidated, "kEightEdmaSiliconValidated must remain false");
    static_assert(!kDualStreamSobSiliconValidated, "kDualStreamSobSiliconValidated must remain false");
    std::string err;

    // 1. TPC op 0 (ord 1) + TPC op 1 (ord 2) -> MME op 2 waiting thresh=1 (< 2) MUST be rejected!
    {
        ChainedStepBuilder b(make_bound_cfg());
        ChainedTpcOpSpec t{}; t.kernel_text_va = kTestHbmBase + 0x1000; t.kernel_code_hash = 11u;
        REQUIRE(b.add_tpc_op(t).has_value()); // ord 1
        const auto t1 = b.add_tpc_op(t);      // ord 2
        REQUIRE(t1.has_value());
        ChainedMmeOpSpec m{}; m.addr_a = kTestHbmBase; m.addr_b = kTestHbmBase + 0x1000; m.addr_cout0 = kTestHbmBase + 0x2000;
        m.deps = {*t1};
        m.wait_vsob_bitmap = ::ge::kVirtSobBitTpc;
        m.wait_vsob_ids.tpc_raw = ::ge::pack_tpc_virt_sob(0u, /*threshold=*/1u); // 1 < 2!
        REQUIRE(b.add_mme_op(m).has_value());
        ChainedStepImage img{};
        REQUIRE(!b.finalize(img, &err));
        REQUIRE(err.find("N-2") != std::string::npos || err.find("Under-threshold") != std::string::npos);
    }

    // 2. Same chain with thresh=2 passes finalize, integrity, and DAG; tampering thresh 2->1 fails BOTH!
    {
        ChainedStepBuilder b(make_bound_cfg());
        ChainedTpcOpSpec t{}; t.kernel_text_va = kTestHbmBase + 0x1000; t.kernel_code_hash = 11u;
        REQUIRE(b.add_tpc_op(t).has_value()); // ord 1
        // Failed op (hash==0) must NOT advance ordinal cursor!
        ChainedTpcOpSpec bad_t = t; bad_t.kernel_code_hash = 0u;
        REQUIRE(!b.add_tpc_op(bad_t).has_value());
        // Reset cleanly without last_error_, verify ordinal=2 works.
        b.reset(make_bound_cfg());
        REQUIRE(b.add_tpc_op(t).has_value()); // ord 1
        const auto t1 = b.add_tpc_op(t);      // ord 2
        REQUIRE(t1.has_value());
        ChainedMmeOpSpec m{}; m.addr_a = kTestHbmBase; m.addr_b = kTestHbmBase + 0x1000; m.addr_cout0 = kTestHbmBase + 0x2000;
        m.deps = {*t1};
        m.wait_vsob_bitmap = ::ge::kVirtSobBitTpc;
        m.wait_vsob_ids.tpc_raw = ::ge::pack_tpc_virt_sob(0u, /*threshold=*/2u);
        REQUIRE(b.add_mme_op(m).has_value());
        ChainedStepImage img{};
        REQUIRE(b.finalize(img, &err));
        REQUIRE(img.op_records[0].prod_signal_ordinal == 1u);
        REQUIRE(img.op_records[1].prod_signal_ordinal == 2u);
        REQUIRE(verify_ecb_image_integrity(img, &err));
        const auto ok_dag = verify_dual_stream_dag(img);
        REQUIRE(ok_dag.valid && ok_dag.under_threshold_cross_engine_edges == 0u);

        // Tamper consumer wait threshold 2 -> 1
        auto bad_wait = img;
        bad_wait.op_records[2].wait_vsob_ids.tpc_raw = ::ge::pack_tpc_virt_sob(0u, 1u);
        REQUIRE(!verify_ecb_image_integrity(bad_wait, &err));
        const auto bad_dag = verify_dual_stream_dag(bad_wait);
        REQUIRE(!bad_dag.valid && bad_dag.unsynced_cross_engine_edges == 1u &&
                bad_dag.under_threshold_cross_engine_edges == 1u);

        // Tamper producer ordinal 2 -> 1 (bypass attempt) rejected by integrity verifier!
        auto bad_ord = img;
        bad_ord.op_records[1].prod_signal_ordinal = 1u;
        bad_ord.op_records[1].prod_sob_threshold  = 1u;
        REQUIRE(!verify_ecb_image_integrity(bad_ord, &err));
    }

    // 3. Exact TPC 32-signal unit tracking: sig_inc_value=4 (24*4/32 = 3 units/op -> ord 3, 6).
    //    Waiting thresh=3 on 2nd TPC op (ord 6) MUST be rejected; thresh=6 passes!
    {
        ChainedStepBuilder b(make_bound_cfg());
        ChainedTpcOpSpec t{}; t.kernel_text_va = kTestHbmBase + 0x1000; t.kernel_code_hash = 11u; t.sig_inc_value = 4u;
        REQUIRE(b.add_tpc_op(t).has_value()); // 3 units
        const auto t1 = b.add_tpc_op(t);      // 6 units
        ChainedMmeOpSpec m{}; m.addr_a = kTestHbmBase; m.addr_b = kTestHbmBase + 0x1000; m.addr_cout0 = kTestHbmBase + 0x2000;
        m.deps = {*t1};
        m.wait_vsob_bitmap = ::ge::kVirtSobBitTpc;
        m.wait_vsob_ids.tpc_raw = ::ge::pack_tpc_virt_sob(0u, 3u); // Stale op-0 threshold!
        REQUIRE(b.add_mme_op(m).has_value());
        ChainedStepImage img{};
        REQUIRE(!b.finalize(img, &err));

        ChainedStepBuilder b_ok(make_bound_cfg());
        REQUIRE(b_ok.add_tpc_op(t).has_value());
        const auto t1_ok = b_ok.add_tpc_op(t);
        m.deps = {*t1_ok};
        m.wait_vsob_ids.tpc_raw = ::ge::pack_tpc_virt_sob(0u, 6u);
        REQUIRE(b_ok.add_mme_op(m).has_value());
        REQUIRE(b_ok.finalize(img, &err));
        REQUIRE(img.op_records[1].prod_signal_ordinal == 6u);
    }

    // 4. MME -> TPC and EDMA -> MME under-threshold (1 < 2) rejected!
    {
        ChainedStepBuilder b(make_bound_cfg());
        ChainedMmeOpSpec m{}; m.addr_a = kTestHbmBase; m.addr_b = kTestHbmBase + 0x1000; m.addr_cout0 = kTestHbmBase + 0x2000;
        REQUIRE(b.add_mme_op(m).has_value()); // ord 1
        const auto m1 = b.add_mme_op(m);      // ord 2
        ChainedTpcOpSpec t{}; t.kernel_text_va = kTestHbmBase + 0x1000; t.kernel_code_hash = 22u;
        t.deps = {*m1};
        t.wait_vsob_bitmap = ::ge::kVirtSobBitMme;
        t.wait_vsob_ids.mme_raw = ::ge::pack_mme_virt_sob(/*threshold=*/1u, 0u); // 1 < 2!
        REQUIRE(b.add_tpc_op(t).has_value());
        ChainedStepImage img{};
        REQUIRE(!b.finalize(img, &err));
    }
    {
        ChainedStepBuilder b(make_bound_cfg());
        ChainedEdmaOpSpec e{}; e.wd_ctxt = make_equal_linear_edma_wd(kTestHbmBase, kTestSramBase, 640u);
        REQUIRE(b.add_edma_op(e).has_value()); // ord 1
        const auto e1 = b.add_edma_op(e);      // ord 2
        ChainedMmeOpSpec m{}; m.addr_a = kTestHbmBase; m.addr_b = kTestSramBase; m.addr_cout0 = kTestHbmBase + 0x2000;
        m.deps = {*e1};
        m.wait_vsob_bitmap = ::ge::kVirtSobBitEdma;
        m.wait_vsob_ids.edma_raw = ::ge::pack_edma_virt_sob(/*threshold=*/1u, 0u); // 1 < 2!
        REQUIRE(b.add_mme_op(m).has_value());
        ChainedStepImage img{};
        REQUIRE(!b.finalize(img, &err));
    }

    // 5. Raw verify_dual_stream_dag(nodes) catches 1 < 2 automatically (even with default ordinal=0)!
    {
        std::vector<DualStreamDagNode> nodes = {
            {0u, 0, 0u, DagEngineClass::TPC, 0u, {}, {}, false},
            {1u, 0, 0u, DagEngineClass::TPC, 0u, {}, {0u}, false},
            {2u, 0, 0u, DagEngineClass::MME, ::ge::kVirtSobBitTpc,
             ::ge::VirtSobIds{::ge::pack_tpc_virt_sob(0u, 1u), 0u, 0u, 0u, 0u}, {1u}, false},
        };
        const auto r_bad = verify_dual_stream_dag(nodes);
        REQUIRE(!r_bad.valid && r_bad.acyclic &&
                r_bad.unsynced_cross_engine_edges == 1u &&
                r_bad.under_threshold_cross_engine_edges == 1u);

        nodes[2].wait_vsob_ids.tpc_raw = ::ge::pack_tpc_virt_sob(0u, 2u);
        const auto r_ok = verify_dual_stream_dag(nodes);
        REQUIRE(r_ok.valid && r_ok.unsynced_cross_engine_edges == 0u &&
                r_ok.under_threshold_cross_engine_edges == 0u);
    }
}

} // namespace

static void test_route_balance() {
    for (uint32_t x : {4u, 8u}) {
        const uint32_t height = x == 4 ? 43 : 86;
        for (uint8_t lane = 0; lane < 24; ++lane) {
            for (uint32_t first = 0; first < 24; ++first) {
                ge::TpcRowBalance plan{lane, static_cast<uint8_t>(x == 4 ? 44 : 89)};
                std::array<uint32_t, 8> next{};
                for (uint32_t i = 0; i < 24; ++i) {
                    uint32_t base = (i / x) * height;
                    uint32_t count = std::min(height, 256u - base);
                    const bool changed = plan.slice(x, 256, height, 24, first, i, base, count);
                    REQUIRE(changed == ((first + i) % x == lane % x));
                    if ((first + i) % 24 == lane) REQUIRE(count == (x == 4 ? 36u : 78u));
                    REQUIRE(base == next[i % x] && count > 0);
                    next[i % x] += count;
                }
                for (uint32_t col = 0; col < x; ++col) REQUIRE(next[col] == 256);
            }
        }
    }
    uint32_t base = 9, count = 7;
    ge::TpcRowBalance off{}, invalid{21, 60};
    REQUIRE(!off.slice(4, 256, 43, 24, 0, 1, base, count));
    REQUIRE(!invalid.slice(4, 256, 43, 24, 0, 1, base, count));
    REQUIRE(!invalid.slice(4, 128, 43, 24, 0, 1, base, count));
    REQUIRE(base == 9 && count == 7);
}

int main() {
    RUN_TEST(test_route_balance);
    RUN_TEST(test_unified_prefill_chunk_buckets);
    RUN_TEST(test_qwen4_40_layer_single_doorbell_chain);
    RUN_TEST(test_glm53_45_layer_and_steady_state_ownership);
    RUN_TEST(test_p0_1_cross_engine_vsob_enforcement);
    RUN_TEST(test_p0_2_qman_packet_aware_splitting);
    RUN_TEST(test_p1_t1_1_double_buffered_flight_slots_and_alignment);
    RUN_TEST(test_p1_t1_2_scal_arc_window_mapping);
    RUN_TEST(test_p1_t1_4_anti_stale_epoch_and_hashes);
    RUN_TEST(test_dual_stream_ab_and_gates);
    RUN_TEST(test_eight_edma_reclaim_zero_overlap_and_gates);
    RUN_TEST(test_mme_dual_output_and_tpc_helpers);
    RUN_TEST(test_p2_1_and_p2_4_guards);
    RUN_TEST(test_p1_t1_3_malformed_image_hardening);
    RUN_TEST(test_n2_cross_engine_producer_ordinal_wait_check);
    std::printf("\nALL %d chained_step_ecb TESTS PASSED (0 failures)!\n", g_tests_passed);
    return 0;
}
