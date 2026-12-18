// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: CPU Unit Tests for Item #16 (On-Card Dynamic Wave MME FP8 MoE Core).
//
// Verifies:
//   1. Startup-pinned expert address tables (Qwen4 E=256, GLM-5.3 E=288, Unified Runner arbitrary E)
//   2. Real synthesized Gaudi 2 MME descriptors (`native_mme_desc.hpp`) + Wave ECB scanning across
//      MME0..MME3 (2 master/slave pairs) for Qwen4 (`U=8,16,40`) and GLM-5.3 (`U=8,32,64`),
//      both full 3-WregBulk and compact `delta_addr_only` modes
//   3. Active slot `BASE_ADDR_B` lo/hi bit-exact patching (incl. 64-bit delta carry) + skipped slot
//      (`eid=-1`) hardware `NULL_DESC` (bit 15 = 0x8000) toggle + re-activation on next token
//   4. Out-of-bounds expert ID & corrupt patch record fail-closed handling (zero HBM corruption!)
//   5. `ChainOpSpec` / `TpcLaunchParams` construction + parallel FP8 scale-address patching
//   6. `WaveMmeMoeTimingModel` theoretical vs measured validation for Qwen4 & GLM-5.3
//   7. Direct ELF32 verification of `banz_patch_mme_ecb.o` (`rodata=0`, `text<64KiB`, `meta4=0x00`,
//      plus assembly check for `VRF_SPILLS=0`, `LUT_OPS=0`, and `st_g l0cs`)

#include "banz_wave_mme_moe.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <string>
#include <unordered_set>
#include <vector>

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const char* msg) {
    if (cond) {
        ++g_pass;
    } else {
        std::fprintf(stderr, "  [FAIL] %s\n", msg);
        ++g_fail;
    }
}

uint32_t read_u32(const uint8_t* p) noexcept {
    uint32_t v = 0u;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

uint16_t read_u16(const uint8_t* p) noexcept {
    uint16_t v = 0u;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

uint64_t read_u64_dw_pair(const std::vector<uint8_t>& buf, uint32_t off_lo_dw, uint32_t off_hi_dw) noexcept {
    const uint64_t lo = read_u32(buf.data() + static_cast<size_t>(off_lo_dw) * 4u);
    const uint64_t hi = read_u32(buf.data() + static_cast<size_t>(off_hi_dw) * 4u);
    return lo | (hi << 32);
}

// Verifies that NO byte outside the declared patch dword offsets was modified.
bool verify_only_patched_dwords_changed(
    const std::vector<uint8_t>& before,
    const std::vector<uint8_t>& after,
    const banz_wave_mme::WaveMmeEcbPlan& plan) {
    if (before.size() != after.size()) return false;
    std::unordered_set<uint32_t> allowed_dw;
    allowed_dw.reserve(plan.entries.size() * 3u);
    for (const auto& e : plan.entries) {
        allowed_dw.insert(e.off_b_lo_dw);
        allowed_dw.insert(e.off_b_hi_dw);
        allowed_dw.insert(e.off_cmd_dw);
    }
    const size_t n_dw = before.size() / 4u;
    for (size_t d = 0u; d < n_dw; ++d) {
        if (allowed_dw.count(static_cast<uint32_t>(d)) != 0u) continue;
        if (std::memcmp(before.data() + d * 4u, after.data() + d * 4u, 4u) != 0) {
            return false;
        }
    }
    return true;
}

// Test 1: Startup-pinned expert address tables (Qwen4 E=256, GLM-5.3 E=288, Unified Runner).
void test_pinned_expert_tables() {
    std::printf("[TEST 1] Startup-pinned expert address tables...\n");

    // Qwen4-35B-A3B: E=256, H=2048, EF=512 -> gate_up FP8 = 2 MiB/expert.
    banz_wave_mme::PinnedExpertAddrTable qwen4_tbl{};
    std::string err;
    constexpr uint64_t kQwen4Base   = 0x100080000000ULL;
    constexpr uint64_t kQwen4Stride = 2ULL * 1024ULL * 1024ULL;
    check(banz_wave_mme::build_pinned_expert_table(kQwen4Base, kQwen4Stride, 256u, qwen4_tbl, &err),
          "build_pinned_expert_table Qwen4 E=256");
    check(qwen4_tbl.valid() && qwen4_tbl.num_experts == 256u && qwen4_tbl.lo_hi_dwords.size() == 512u,
          "Qwen4 table dimensions");
    check(qwen4_tbl.lookup_va(0u) == kQwen4Base, "Qwen4 expert 0 VA exact");
    check(qwen4_tbl.lookup_va(137u) == kQwen4Base + 137ULL * kQwen4Stride, "Qwen4 expert 137 VA exact");
    check(qwen4_tbl.lookup_va(255u) == kQwen4Base + 255ULL * kQwen4Stride, "Qwen4 expert 255 VA exact");
    check(qwen4_tbl.lookup_va(256u) == 0ULL, "Qwen4 expert 256 OOB returns 0");

    // GLM-5.3-Flash TP4: E=288, H=4096, EF=512 -> gate_up FP8 = 4 MiB/expert.
    banz_wave_mme::PinnedExpertAddrTable glm_tbl{};
    constexpr uint64_t kGlmBase   = 0x1001FFE00000ULL; // Deliberately crosses 32-bit boundary!
    constexpr uint64_t kGlmStride = 4ULL * 1024ULL * 1024ULL;
    check(banz_wave_mme::build_pinned_expert_table(kGlmBase, kGlmStride, 288u, glm_tbl, &err),
          "build_pinned_expert_table GLM-5.3 E=288");
    check(glm_tbl.lookup_va(0u) == kGlmBase, "GLM-5.3 expert 0 VA exact");
    check(glm_tbl.lookup_va(1u) == kGlmBase + kGlmStride, "GLM-5.3 expert 1 VA crosses 4 GiB boundary");
    check(glm_tbl.lookup_va(287u) == kGlmBase + 287ULL * kGlmStride, "GLM-5.3 expert 287 VA exact");

    // Explicit non-uniform table (Unified Runner sharded/split buffers).
    std::vector<uint64_t> custom_vas = {0x100200000000ULL, 0x100210004000ULL, 0x100300008000ULL};
    banz_wave_mme::PinnedExpertAddrTable exp_tbl{};
    check(banz_wave_mme::build_pinned_expert_table_explicit(custom_vas, exp_tbl, &err),
          "build_pinned_expert_table_explicit valid");
    check(exp_tbl.lookup_va(2u) == 0x100300008000ULL, "explicit table VA exact");

    // Fail-closed invalid inputs.
    banz_wave_mme::PinnedExpertAddrTable bad{};
    check(!banz_wave_mme::build_pinned_expert_table(0ULL, 4096ULL, 256u, bad, &err), "reject zero base VA");
    check(!banz_wave_mme::build_pinned_expert_table(kQwen4Base, 0ULL, 256u, bad, &err), "reject zero stride");
    check(!banz_wave_mme::build_pinned_expert_table(kQwen4Base, 3ULL, 256u, bad, &err), "reject unaligned stride");
    check(!banz_wave_mme::build_pinned_expert_table(kQwen4Base, 4096ULL, 0u, bad, &err), "reject num_experts=0");
    check(!banz_wave_mme::build_pinned_expert_table(0xFFFFFFFFFFFFF000ULL, 4096ULL, 4u, bad, &err),
          "reject 64-bit VA overflow");
    std::vector<uint64_t> bad_vas = {0x100000ULL, 0ULL};
    check(!banz_wave_mme::build_pinned_expert_table_explicit(bad_vas, bad, &err), "reject zero VA in explicit list");
}

// Helper: synthesize real Gaudi 2 MME descriptor, build wave ECB for `U` slots, scan, patch 2 tokens.
void run_model_wave_roundtrip(const char* label,
                              const ge::MmeShapeKey& key,
                              uint32_t num_experts,
                              uint64_t layer_base_va,
                              uint64_t expert_stride,
                              uint32_t wave_slots,
                              bool delta_addr_only) {
    auto res = ge::compile_gaudi2_mme_descriptor(key);
    check(res.ok, label);
    std::string verr;
    check(ge::validate_gaudi2_mme_desc(res.tmpl, &verr), "validate synthesized native Gaudi 2 MME desc");

    banz_wave_mme::PinnedExpertAddrTable tbl{};
    check(banz_wave_mme::build_pinned_expert_table(layer_base_va, expert_stride, num_experts, tbl, &verr),
          "build pinned expert table for wave");

    std::vector<banz_wave_mme::WaveMmeSlotBuffers> sbufs(wave_slots);
    for (uint32_t s = 0u; s < wave_slots; ++s) {
        sbufs[s].addr_a = 0x100010000000ULL + static_cast<uint64_t>(s) * 0x20000ULL;
        sbufs[s].addr_c = 0x100020000000ULL + static_cast<uint64_t>(s) * 0x40000ULL;
    }

    banz_moe_mme::BatchedMmeBuildOpts bopts{};
    bopts.omit_qman_delay      = true;
    bopts.inter_op_eng_barrier = false;
    bopts.delta_addr_only      = delta_addr_only;

    std::vector<uint8_t> ecb_orig;
    banz_wave_mme::WaveMmeEcbPlan plan{};
    const bool built = banz_wave_mme::build_wave_mme_ecb_image(
        res.tmpl, sbufs, tbl.lookup_va(0u), bopts, ecb_orig, plan, &verr);
    if (!built) {
        std::fprintf(stderr, "  build_wave_mme_ecb_image(%s, U=%u, delta=%d) err: %s\n",
                     label, wave_slots, delta_addr_only ? 1 : 0, verr.c_str());
    }
    check(built, "build_wave_mme_ecb_image + scan + validate");
    check(plan.valid(), "WaveMmeEcbPlan valid");
    check(plan.num_slots == wave_slots, "plan.num_slots matches U");
    check(plan.activations_per_slot_eng0 > 0u && plan.activations_per_slot_eng1 > 0u,
          "both MME master/slave pairs (engine 0 and engine 1) covered");

    // In non-delta mode every entry must ALSO locate header_lo (0xB030); in delta mode only slot 0 does.
    size_t hdr_found = 0u;
    for (const auto& e : plan.entries) {
        if (e.off_hdr_lo_dw != banz_wave_mme::kPatchSkipOffset) ++hdr_found;
    }
    if (!delta_addr_only) {
        check(hdr_found == plan.entries.size(), "full WregBulk locates header_lo on every descriptor");
    } else {
        check(hdr_found >= 2u, "delta_addr_only locates initial header_lo on both MME engines");
    }

    // Token 0: mix of active experts and skipped slots (-1).
    std::vector<int32_t> tok0_ids(wave_slots, -1);
    for (uint32_t s = 0u; s < wave_slots; ++s) {
        if ((s % 3u) != 2u) {
            tok0_ids[s] = static_cast<int32_t>((s * 37u + 11u) % num_experts);
        } else {
            tok0_ids[s] = -1; // Skipped/empty slot!
        }
    }

    std::vector<uint8_t> ecb_live = ecb_orig;
    banz_wave_mme::emulate_patch_mme_ecb_cpu(
        tok0_ids.data(), wave_slots,
        tbl.lo_hi_dwords.data(), num_experts,
        plan.records.data(), static_cast<uint32_t>(plan.records.size()),
        ecb_live.data(), plan.ecb_num_dwords);

    check(verify_only_patched_dwords_changed(ecb_orig, ecb_live, plan),
          "Token 0 patching modifies ONLY declared B-addr and CMD dwords");

    bool tok0_ok = true;
    for (const auto& e : plan.entries) {
        const int32_t eid = tok0_ids[e.slot_idx];
        const uint32_t cmd = read_u32(ecb_live.data() + static_cast<size_t>(e.off_cmd_dw) * 4u);
        const uint64_t bva = read_u64_dw_pair(ecb_live, e.off_b_lo_dw, e.off_b_hi_dw);
        if (eid >= 0) {
            const uint64_t exp_va = tbl.lookup_va(static_cast<uint32_t>(eid)) + static_cast<uint64_t>(e.delta_b);
            if (bva != exp_va || cmd != e.active_cmd_dw || (cmd & banz_wave_mme::kMmeCmdNullDescBit) != 0u) {
                tok0_ok = false;
            }
        } else {
            // Skipped slot: hardware NULL_DESC set (0x83FF), baseAddrB untouched at safe fallback VA!
            if (cmd != e.null_cmd_dw || (cmd & banz_wave_mme::kMmeCmdNullDescBit) == 0u ||
                bva != e.initial_base_b_va) {
                tok0_ok = false;
            }
        }
    }
    check(tok0_ok, "Token 0 bit-exact BASE_ADDR_B + NULL_DESC verification across all MME engines");

    // Token 1: flip skipped slots -> active (re-activation!) and active slots -> skipped (-1).
    std::vector<int32_t> tok1_ids(wave_slots, -1);
    for (uint32_t s = 0u; s < wave_slots; ++s) {
        if (tok0_ids[s] < 0) {
            tok1_ids[s] = static_cast<int32_t>((s * 53u + 7u) % num_experts);
        } else if ((s % 2u) == 0u) {
            tok1_ids[s] = -1;
        } else {
            tok1_ids[s] = static_cast<int32_t>((num_experts - 1u) - (s % num_experts));
        }
    }
    const std::vector<uint8_t> ecb_after_tok0 = ecb_live;
    banz_wave_mme::emulate_patch_mme_ecb_cpu(
        tok1_ids.data(), wave_slots,
        tbl.lo_hi_dwords.data(), num_experts,
        plan.records.data(), static_cast<uint32_t>(plan.records.size()),
        ecb_live.data(), plan.ecb_num_dwords);

    check(verify_only_patched_dwords_changed(ecb_orig, ecb_live, plan),
          "Token 1 re-activation modifies ONLY declared B-addr and CMD dwords");

    bool tok1_ok = true;
    for (const auto& e : plan.entries) {
        const int32_t eid = tok1_ids[e.slot_idx];
        const uint32_t cmd = read_u32(ecb_live.data() + static_cast<size_t>(e.off_cmd_dw) * 4u);
        const uint64_t bva = read_u64_dw_pair(ecb_live, e.off_b_lo_dw, e.off_b_hi_dw);
        if (eid >= 0) {
            const uint64_t exp_va = tbl.lookup_va(static_cast<uint32_t>(eid)) + static_cast<uint64_t>(e.delta_b);
            if (bva != exp_va || cmd != e.active_cmd_dw) tok1_ok = false;
        } else {
            const uint64_t prev_va = read_u64_dw_pair(ecb_after_tok0, e.off_b_lo_dw, e.off_b_hi_dw);
            if (cmd != e.null_cmd_dw || bva != prev_va) tok1_ok = false;
        }
    }
    check(tok1_ok, "Token 1 re-activation of previously NULL_DESC slots + new skips bit-exact");
}

// Test 2 & 3: Real synthesized Qwen4 (E=256, U=8..40) and GLM-5.3 (E=288, U=8..64) waves.
void test_qwen4_and_glm53_waves() {
    std::printf("[TEST 2] Qwen4 (E=256, U=8..40) synthesized MME wave ECB scanning & patching...\n");
    const ge::MmeShapeKey qwen4_gu{32u, 2048u, 1024u, ge::MmeDType::FP8_143, 0u, 0u, ge::MmeDType::BF16, 1u};
    const ge::MmeShapeKey qwen4_dn{32u,  512u, 2048u, ge::MmeDType::FP8_143, 0u, 0u, ge::MmeDType::BF16, 1u};
    run_model_wave_roundtrip("Qwen4 gate_up U=8 full",   qwen4_gu, 256u, 0x100080000000ULL, 2ULL << 20,  8u, false);
    run_model_wave_roundtrip("Qwen4 gate_up U=16 delta", qwen4_gu, 256u, 0x100080000000ULL, 2ULL << 20, 16u, true);
    run_model_wave_roundtrip("Qwen4 down U=40 full",     qwen4_dn, 256u, 0x1000C0000000ULL, 1ULL << 20, 40u, false);
    run_model_wave_roundtrip("Qwen4 gate_up U=40 delta", qwen4_gu, 256u, 0x100080000000ULL, 2ULL << 20, 40u, true);

    std::printf("[TEST 3] GLM-5.3 TP4 (E=288, U=8..64) synthesized MME wave ECB scanning & patching...\n");
    const ge::MmeShapeKey glm_gu{32u, 4096u, 1024u, ge::MmeDType::FP8_143, 0u, 0u, ge::MmeDType::BF16, 1u};
    const ge::MmeShapeKey glm_dn{32u,  512u, 4096u, ge::MmeDType::FP8_143, 0u, 0u, ge::MmeDType::BF16, 1u};
    run_model_wave_roundtrip("GLM-5.3 gate_up U=8 full",   glm_gu, 288u, 0x100100000000ULL, 4ULL << 20,  8u, false);
    run_model_wave_roundtrip("GLM-5.3 down U=32 full",     glm_dn, 288u, 0x100180000000ULL, 2ULL << 20, 32u, false);
    run_model_wave_roundtrip("GLM-5.3 gate_up U=64 full",  glm_gu, 288u, 0x100100000000ULL, 4ULL << 20, 64u, false);
    run_model_wave_roundtrip("GLM-5.3 gate_up U=64 delta", glm_gu, 288u, 0x100100000000ULL, 4ULL << 20, 64u, true);
}

// Test 4: 64-bit delta carry + Out-of-bounds expert IDs & corrupt plan fail-closed handling.
void test_oob_and_carry_fail_closed() {
    std::printf("[TEST 4] 64-bit delta carry & fail-closed OOB handling...\n");

    const ge::MmeShapeKey key{16u, 2048u, 1024u, ge::MmeDType::FP8_143, 0u, 0u, ge::MmeDType::BF16, 1u};
    auto res = ge::compile_gaudi2_mme_descriptor(key);
    check(res.ok, "synthesize MME desc for OOB/carry test");

    // Deliberately inject non-zero `delta_b` on engine 1 to test 32->64-bit carry propagation!
    constexpr int64_t kCarryDelta = 0x2000;
    for (auto& ed : res.tmpl.descs) {
        if (ed.engine_id == 1u) ed.delta_b = kCarryDelta;
    }

    // Expert 0 sits at 0x1000FFFFF000ULL so adding +0x2000 MUST carry into high dword -> 0x100100001000ULL!
    std::vector<uint64_t> vas = {
        0x1000FFFFF000ULL,
        0x100100100000ULL,
        0x100100200000ULL,
        0x100100300000ULL,
    };
    banz_wave_mme::PinnedExpertAddrTable tbl{};
    std::string err;
    check(banz_wave_mme::build_pinned_expert_table_explicit(vas, tbl, &err), "explicit carry VA table");

    constexpr uint32_t U = 8u;
    std::vector<banz_wave_mme::WaveMmeSlotBuffers> sbufs(U);
    for (uint32_t s = 0u; s < U; ++s) {
        sbufs[s].addr_a = 0x100001000000ULL + static_cast<uint64_t>(s) * 0x10000ULL;
        sbufs[s].addr_c = 0x100002000000ULL + static_cast<uint64_t>(s) * 0x10000ULL;
    }
    std::vector<uint8_t> ecb_orig;
    banz_wave_mme::WaveMmeEcbPlan plan{};
    check(banz_wave_mme::build_wave_mme_ecb_image(
              res.tmpl, sbufs, vas[0], banz_moe_mme::BatchedMmeBuildOpts{}, ecb_orig, plan, &err),
          "build carry/OOB wave ECB");

    // Slots: 0 = valid expert 0 (tests carry!), 1 = valid expert 3, 2..7 = ALL nasty OOB values!
    const std::array<int32_t, U> nasty_ids = {
        0,
        3,
        -1,
        -2,
        std::numeric_limits<int32_t>::min(),
        4,   // == num_experts (exact upper boundary OOB!)
        288, // >> num_experts
        std::numeric_limits<int32_t>::max(),
    };

    // Surround ECB buffer with 64B guard canaries to prove zero buffer overrun!
    constexpr size_t kCanaryBytes = 64u;
    std::vector<uint8_t> guarded(kCanaryBytes + ecb_orig.size() + kCanaryBytes, 0xA5u);
    std::memcpy(guarded.data() + kCanaryBytes, ecb_orig.data(), ecb_orig.size());

    banz_wave_mme::emulate_patch_mme_ecb_cpu(
        nasty_ids.data(), U,
        tbl.lo_hi_dwords.data(), tbl.num_experts,
        plan.records.data(), static_cast<uint32_t>(plan.records.size()),
        guarded.data() + kCanaryBytes, plan.ecb_num_dwords);

    bool canaries_intact = true;
    for (size_t i = 0u; i < kCanaryBytes; ++i) {
        if (guarded[i] != 0xA5u || guarded[kCanaryBytes + ecb_orig.size() + i] != 0xA5u) {
            canaries_intact = false;
        }
    }
    check(canaries_intact, "guard canaries untouched on OOB expert IDs");

    std::vector<uint8_t> ecb_live(guarded.begin() + kCanaryBytes,
                                  guarded.begin() + kCanaryBytes + ecb_orig.size());
    bool carry_and_oob_ok = true;
    for (const auto& e : plan.entries) {
        const uint32_t cmd = read_u32(ecb_live.data() + static_cast<size_t>(e.off_cmd_dw) * 4u);
        const uint64_t bva = read_u64_dw_pair(ecb_live, e.off_b_lo_dw, e.off_b_hi_dw);
        if (e.slot_idx == 0u) {
            const uint64_t expected = (e.engine_id == 1u) ? 0x100100001000ULL : 0x1000FFFFF000ULL;
            if (bva != expected || cmd != e.active_cmd_dw) carry_and_oob_ok = false;
        } else if (e.slot_idx == 1u) {
            const uint64_t expected = vas[3] + static_cast<uint64_t>(e.delta_b);
            if (bva != expected || cmd != e.active_cmd_dw) carry_and_oob_ok = false;
        } else {
            // Every OOB slot MUST be set to NULL_DESC and preserve safe initial_base_b_va!
            if (cmd != e.null_cmd_dw || bva != e.initial_base_b_va) carry_and_oob_ok = false;
        }
    }
    check(carry_and_oob_ok, "64-bit carry exact AND all OOB expert IDs fail-closed to NULL_DESC");

    // Corrupt patch records (OOB slot_idx and OOB ecb dword offsets) must NEVER crash or overrun canaries!
    std::vector<banz_wave_mme::WaveMmePatchRecord> corrupt_recs = {
        {999u, 0u, 1u, plan.entries[0].off_cmd_dw, 0x03FFu, 0x83FFu, 0u, 0u}, // OOB slot_idx -> NULL_DESC
        {0u, plan.ecb_num_dwords + 10u, plan.ecb_num_dwords + 11u, plan.ecb_num_dwords + 12u, 0x03FFu, 0x83FFu, 0u, 0u},
    };
    banz_wave_mme::emulate_patch_mme_ecb_cpu(
        nasty_ids.data(), U,
        tbl.lo_hi_dwords.data(), tbl.num_experts,
        corrupt_recs.data(), static_cast<uint32_t>(corrupt_recs.size()),
        guarded.data() + kCanaryBytes, plan.ecb_num_dwords);
    bool corrupt_safe = true;
    for (size_t i = 0u; i < kCanaryBytes; ++i) {
        if (guarded[i] != 0xA5u || guarded[kCanaryBytes + ecb_orig.size() + i] != 0xA5u) corrupt_safe = false;
    }
    const uint32_t slot0_after_corrupt =
        read_u32(guarded.data() + kCanaryBytes + static_cast<size_t>(plan.entries[0].off_cmd_dw) * 4u);
    check(corrupt_safe && slot0_after_corrupt == 0x83FFu,
          "corrupt patch record OOB slot_idx fails closed to NULL_DESC with zero buffer overrun");

    // Validator fail-closed tests.
    {
        auto bad_plan = plan;
        bad_plan.entries[1].off_b_lo_dw = bad_plan.entries[0].off_b_lo_dw;
        bad_plan.records[1].off_b_lo_dw = bad_plan.entries[0].off_b_lo_dw;
        check(!banz_wave_mme::validate_wave_mme_ecb_plan(ecb_orig, bad_plan, &err),
              "validator rejects colliding patch offsets");
    }
    {
        auto bad_plan = plan;
        bad_plan.entries[0].active_cmd_dw = 0x63FFu;
        bad_plan.entries[0].null_cmd_dw   = 0xE3FFu;
        bad_plan.records[0].active_ctrl_dw = 0x63FFu;
        bad_plan.records[0].null_ctrl_dw   = 0xE3FFu;
        check(!banz_wave_mme::validate_wave_mme_ecb_plan(ecb_orig, bad_plan, &err),
              "validator rejects forbidden Gate D2 0x6000 AGU alias bits");
    }
    {
        auto bad_plan = plan;
        bad_plan.entries[0].off_cmd_dw = bad_plan.ecb_num_dwords;
        bad_plan.records[0].off_ctrl_dw = bad_plan.ecb_num_dwords;
        check(!banz_wave_mme::validate_wave_mme_ecb_plan(ecb_orig, bad_plan, &err),
              "validator rejects OOB off_cmd_dw");
    }
}

// Test 5: ChainOpSpec / TpcLaunchParams construction + parallel FP8 scale-address patching.
void test_chain_op_and_scale_patching() {
    std::printf("[TEST 5] ChainOpSpec / TpcLaunchParams & FP8 scale-address patching...\n");

    banz_wave_mme::WavePatchLaunchConfig cfg{};
    cfg.kernel_text_hbm_va = 0x100000100000ULL;
    cfg.kernel_code_hash   = 0xCAFEBABE12345678ULL;
    cfg.small_vlm          = false;
    cfg.expert_ids_va      = 0x100000200000ULL;
    cfg.expert_addr_tbl_va = 0x100000300000ULL;
    cfg.patch_records_va   = 0x100000400000ULL;
    cfg.ecb_buf_va         = 0x100000500000ULL;
    cfg.num_patches        = 128u; // e.g. U=64 x 2 MME engine pairs
    cfg.num_slots          = 64u;
    cfg.num_experts        = 288u;
    cfg.ecb_num_dwords     = 65536u;

    ge::ChainOpSpec patch_op{};
    std::string err;
    check(banz_wave_mme::build_patch_mme_ecb_op(cfg, patch_op, &err), "build_patch_mme_ecb_op valid");
    check(patch_op.engine_group == ge::kScalGroupTpc, "patch op engine_group == kScalGroupTpc");
    check(patch_op.wait_before == ge::ChainBarrierMode::kWaitTpc && patch_op.signal_after,
          "patch op barrier defaults");
    check(patch_op.tpc.tensors.size() == 4u && patch_op.tpc.srfs.size() == 4u,
          "patch op exact 4-tensor / 4-SRF ABI");
    check(!patch_op.tpc.small_vlm, "patch op small_vlm == false");
    check((patch_op.tpc.tensors[3].tensor_config & (1u << 25)) != 0u,
          "ecb_buf tensor sets L0CD cache bypass bit 25");
    check(patch_op.tpc.grid_size[0] == cfg.num_patches,
          "P0-1: grid_size[0] == cfg.num_patches (total elements, NOT tpcs!)");
    check(patch_op.tpc.box_size[0] == 6u,
          "P0-1: box_size[0] == ceil(128 / 24) == 6 elements per TPC box");
    check(((patch_op.tpc.grid_size[0] + patch_op.tpc.box_size[0] - 1u) / patch_op.tpc.box_size[0]) == 22u,
          "P0-1: ceil(grid_size[0] / box_size[0]) dispatches 22 TPC boxes covering all 128 patches");
    check(patch_op.tpc.srfs[0] == 128u && patch_op.tpc.srfs[1] == 64u &&
          patch_op.tpc.srfs[2] == 288u && patch_op.tpc.srfs[3] == 65536u,
          "SRF values exact");

    // P0-1 explicit num_tpcs test: 64 patches across 4 TPCs -> grid_size[0]=64, box_size[0]=16.
    {
        auto cfg4 = cfg;
        cfg4.num_patches = 64u;
        cfg4.num_tpcs    = 4u;
        ge::TpcLaunchParams tp4{};
        check(banz_wave_mme::build_patch_mme_ecb_tpc_params(cfg4, tp4, &err), "P0-1 64 patches / 4 TPCs");
        check(tp4.grid_size[0] == 64u && tp4.box_size[0] == 16u,
              "P0-1: 64 patches / 4 TPCs sets grid_size[0]=64, box_size[0]=16");
    }

    // P1-7 + internal P2-2 Scheduler-ARC-level barrier enforcement between TPC patcher and MME ECB dispatch.
    check(!banz_wave_mme::validate_patch_mme_dispatch_barrier(
              patch_op, banz_wave_mme::WaveMmeDispatchBarrier::kNoneUnsafe, &err),
          "P1-7: reject unsafe MME dispatch without Scheduler-ARC barrier");
    check(!banz_wave_mme::validate_patch_mme_dispatch_barrier(
              patch_op, banz_wave_mme::WaveMmeDispatchBarrier::kSchedArcAllocBarrierV2, &err),
          "P2-2: reject non-blocking ALLOC_BARRIER_V2 before MME ECB dispatch");
    check(banz_wave_mme::validate_patch_mme_dispatch_barrier(
              patch_op, banz_wave_mme::WaveMmeDispatchBarrier::kSeparateCcbDispatch, &err),
          "P1-7: accept separate CCB dispatch before MME ECB dispatch");
    check(banz_wave_mme::validate_patch_mme_dispatch_barrier(
              patch_op, banz_wave_mme::WaveMmeDispatchBarrier::kSingleCcbSchedFence, &err),
          "P1-7: accept Path A kSingleCcbSchedFence (sm=1 MON + SCHED_FENCE_WAIT) before MME ECB dispatch");
    {
        auto nosig_cfg = cfg;
        nosig_cfg.signal_after = false;
        ge::ChainOpSpec nosig_op{};
        check(!banz_wave_mme::build_patch_mme_ecb_op(nosig_cfg, nosig_op, &err),
              "P1-7: build_patch_mme_ecb_op rejects signal_after=false");
    }

    // Fail-closed small_vlm=true rejection.
    auto bad_cfg = cfg;
    bad_cfg.small_vlm = true;
    ge::ChainOpSpec bad_op{};
    check(!banz_wave_mme::build_patch_mme_ecb_op(bad_cfg, bad_op, &err),
          "reject small_vlm=true for LUT-free kernel");

    // Companion FP8 per-expert scale-address patching (runs in parallel via kChainOpSameGroupAsPrev).
    std::vector<banz_wave_mme::WaveMmePatchRecord> sc_recs;
    check(banz_wave_mme::build_scale_addr_patch_records(8u, 0u, 2u, sc_recs, &err),
          "build_scale_addr_patch_records valid");
    check(sc_recs.size() == 8u && sc_recs[0].off_ctrl_dw == banz_wave_mme::kPatchSkipOffset,
          "scale patch records skip ctrl dword");

    ge::ChainOpSpec scale_op{};
    check(banz_wave_mme::build_patch_scale_addrs_op(
              cfg, 0x100000600000ULL, 0x100000700000ULL, 0x100000800000ULL, 8u, 16u, scale_op, &err),
          "build_patch_scale_addrs_op valid");
    check((scale_op.flags & ge::kChainOpSameGroupAsPrev) != 0u,
          "scale patch op sets kChainOpSameGroupAsPrev for parallel TPC execution");
    check(scale_op.tpc.grid_size[0] == 8u && scale_op.tpc.box_size[0] == 1u,
          "P0-1: scale_op sets grid_size[0] == num_scale_patches (8) across 8 TPCs (box_size=1)");

    // P2 regressions: WREG_32 +2 dword spacing, unaligned stat_off/addr_off rejection,
    // and RMW BF16 ADD slot-0 compaction invariants.
    {
        const ge::MmeShapeKey key{16u, 2048u, 1024u, ge::MmeDType::FP8_143, 0u, 0u, ge::MmeDType::BF16, 1u};
        auto res = ge::compile_gaudi2_mme_descriptor(key);
        check(res.ok, "P2: compile desc for RMW/alignment tests");
        std::vector<banz_wave_mme::WaveMmeSlotBuffers> rmw_bad(4u);
        for (uint32_t s = 0u; s < 4u; ++s) {
            rmw_bad[s].addr_a = 0x100010000000ULL + static_cast<uint64_t>(s) * 0x10000ULL;
            rmw_bad[s].addr_c = 0x100020000000ULL;
            rmw_bad[s].rmw_bf16_add = true; // Slot 0 rmw=true MUST be rejected!
        }
        std::vector<uint8_t> ecb_tmp;
        banz_wave_mme::WaveMmeEcbPlan plan_tmp{};
        check(!banz_wave_mme::build_wave_mme_ecb_image(
                  res.tmpl, rmw_bad, 0x100080000000ULL, banz_moe_mme::BatchedMmeBuildOpts{},
                  ecb_tmp, plan_tmp, &err),
              "P2: build_wave_mme_ecb_image rejects rmw_bf16_add=true on slot 0");

        rmw_bad[0].rmw_bf16_add = false;
        check(banz_wave_mme::build_wave_mme_ecb_image(
                  res.tmpl, rmw_bad, 0x100080000000ULL, banz_moe_mme::BatchedMmeBuildOpts{},
                  ecb_tmp, plan_tmp, &err),
              "P2: build_wave_mme_ecb_image accepts slot0 overwrite + slots 1..3 rmw");
        check(plan_tmp.rmw_bf16_add_enabled, "P2: plan.rmw_bf16_add_enabled latched true");

        const std::array<int32_t, 4> compacted = {5, 19, -1, -1};
        const std::array<int32_t, 4> hole_slot0 = {-1, 5, 19, -1};
        const std::array<int32_t, 4> hole_mid   = {5, -1, 19, -1};
        check(banz_wave_mme::validate_wave_expert_ids_for_rmw(compacted.data(), 4u, 256u, true, &err),
              "P2: RMW compaction accepts contiguous active experts from slot 0");
        check(!banz_wave_mme::validate_wave_expert_ids_for_rmw(hole_slot0.data(), 4u, 256u, true, &err),
              "P2: RMW compaction rejects skipped slot 0 with active later slot");
        check(!banz_wave_mme::validate_wave_expert_ids_for_rmw(hole_mid.data(), 4u, 256u, true, &err),
              "P2: RMW compaction rejects hole between active experts");
        check(banz_wave_mme::validate_wave_expert_ids_for_rmw(hole_slot0.data(), 4u, 256u, false, &err),
              "P2: non-RMW mode allows sparse skipped slots");

        // Unaligned stat_off rejected fail-closed.
        auto bad_stat_plan = plan_tmp;
        bad_stat_plan.stat_off = 2u;
        check(!banz_wave_mme::validate_wave_mme_ecb_plan(ecb_tmp, bad_stat_plan, &err),
              "P2: validator rejects non-4B-aligned stat_off");
        banz_wave_mme::WaveMmeEcbPlan scan_bad{};
        check(!banz_wave_mme::scan_mme_ecb_wave(
                  ecb_tmp, plan_tmp.dyn_off, plan_tmp.stat_off + 2u, plan_tmp.eng_offset_chunks,
                  4u, scan_bad, &err),
              "P2: scanner rejects non-4B-aligned stat_off");

        // Allow +2 dword spacing between off_b_lo_dw and off_b_hi_dw (WREG_32 pair), reject +3!
        auto ecb_ext = ecb_tmp;
        const uint32_t free_dw = plan_tmp.ecb_num_dwords;
        ecb_ext.resize(ecb_ext.size() + 16u, 0u);
        auto wreg32_plan = plan_tmp;
        wreg32_plan.ecb_image_bytes = static_cast<uint32_t>(ecb_ext.size());
        wreg32_plan.ecb_num_dwords  = static_cast<uint32_t>(ecb_ext.size() / 4u);
        wreg32_plan.entries[0].off_b_lo_dw = free_dw;
        wreg32_plan.entries[0].off_b_hi_dw = free_dw + 2u;
        wreg32_plan.records[0].off_b_lo_dw = free_dw;
        wreg32_plan.records[0].off_b_hi_dw = free_dw + 2u;
        check(banz_wave_mme::validate_wave_mme_ecb_plan(ecb_ext, wreg32_plan, &err),
              "P2: validator allows off_b_hi_dw == off_b_lo_dw + 2 (WREG_32 pair)");
        wreg32_plan.entries[0].off_b_hi_dw = free_dw + 3u;
        wreg32_plan.records[0].off_b_hi_dw = free_dw + 3u;
        check(!banz_wave_mme::validate_wave_mme_ecb_plan(ecb_ext, wreg32_plan, &err),
              "P2: validator rejects off_b_hi_dw == off_b_lo_dw + 3");
    }

    // Emulate scale-table patching round-trip!
    banz_wave_mme::PinnedExpertAddrTable sc_tbl{};
    check(banz_wave_mme::build_pinned_expert_table(0x100500000000ULL, 4096ULL, 288u, sc_tbl, &err),
          "build pinned FP8 scale VA table");
    std::vector<uint8_t> dst_scale_vas(8u * 8u, 0u);
    for (uint32_t s = 0u; s < 8u; ++s) {
        const uint64_t fallback = sc_tbl.lookup_va(0u);
        std::memcpy(dst_scale_vas.data() + static_cast<size_t>(s) * 8u, &fallback, 8u);
    }
    const std::array<int32_t, 8> ids = {5, 19, -1, 287, 300, 0, 144, -7};
    banz_wave_mme::emulate_patch_mme_ecb_cpu(
        ids.data(), 8u, sc_tbl.lo_hi_dwords.data(), 288u,
        sc_recs.data(), static_cast<uint32_t>(sc_recs.size()),
        dst_scale_vas.data(), 16u);
    check(read_u64_dw_pair(dst_scale_vas, 0u, 1u) == sc_tbl.lookup_va(5u), "scale slot 0 patched exact");
    check(read_u64_dw_pair(dst_scale_vas, 4u, 5u) == sc_tbl.lookup_va(0u), "skipped scale slot preserves safe VA");
    check(read_u64_dw_pair(dst_scale_vas, 6u, 7u) == sc_tbl.lookup_va(287u), "scale slot 3 (e=287) patched exact");
    check(read_u64_dw_pair(dst_scale_vas, 8u, 9u) == sc_tbl.lookup_va(0u), "OOB scale slot preserves safe VA");
}

// Test 6: WaveMmeMoeTimingModel for Qwen4 and GLM-5.3.
void test_timing_model() {
    std::printf("[TEST 6] WaveMmeMoeTimingModel (Qwen4 & GLM-5.3 TP4)...\n");

    const banz_wave_mme::WaveMmeMoeTimingModel qwen4(banz_wave_mme::WaveMoeModelSpec::qwen4_35b_tp1());
    const banz_wave_mme::WaveMmeMoeTimingModel glm53(banz_wave_mme::WaveMoeModelSpec::glm53_flash_tp4());

    // Exact weight bytes: Qwen4 = 3*512*2048 = 3,145,728 B + scales (8*16*4 + 16*4*4 = 768 B) = 3,146,496 B.
    check(qwen4.model().expert_total_bytes() == 3145728ULL + 768ULL, "Qwen4 per-expert FP8+scale bytes exact");
    // GLM-5.3 TP4 = 3*512*4096 = 6,291,456 B + scales (8*32*4 + 32*4*4 = 1,536 B) = 6,292,992 B.
    check(glm53.model().expert_total_bytes() == 6291456ULL + 1536ULL, "GLM-5.3 per-expert FP8+scale bytes exact");

    // Coupon collector sanity: B=1 -> exactly K=8 unique experts; B=8 -> < 64 due to collisions.
    check(std::fabs(qwen4.expected_unique_experts(1u) - 8.0) < 1e-9, "Qwen4 B=1 expected_unique == 8.0");
    check(std::fabs(glm53.expected_unique_experts(1u) - 8.0) < 1e-9, "GLM-5.3 B=1 expected_unique == 8.0");
    const double q_u8 = qwen4.expected_unique_experts(8u);
    const double g_u8 = glm53.expected_unique_experts(8u);
    check(q_u8 > 50.0 && q_u8 < 64.0, "Qwen4 B=8 expected unique experts in (50, 64)");
    check(g_u8 > q_u8 && g_u8 < 64.0, "GLM-5.3 E=288 has slightly more unique experts than Qwen4 E=256 at B=8");

    const auto q_b1  = qwen4.estimate_layer(1u, 8u);
    const auto g_b1  = glm53.estimate_layer(1u, 8u);
    const auto g_b8  = glm53.estimate_layer(8u, 64u);
    check(q_b1.host_bypass_saved_us > 80.0, "on-card TPC patch saves >80 us/layer vs legacy host round-trip");
    check(g_b1.total_layer_us > q_b1.total_layer_us, "GLM-5.3 H=4096 layer floor > Qwen4 H=2048");
    check(g_b8.expected_skipped_slots > 0.0 && g_b8.null_skip_overhead_us < 1.0,
          "GLM-5.3 B=8 U=64 skipped NULL_DESC overhead < 1 us/layer");

    const auto cmp = glm53.compare_measured(8u, 64u, g_b8.total_layer_us * 1.15);
    check(cmp.achieved_hbm_gbps > 1000.0 && cmp.model_efficiency_pct > 80.0 && cmp.speedup_vs_legacy_host > 1.0,
          "compare_measured computes consistent HBM BW, efficiency, and speedup");

    std::printf("  [MODEL] Qwen4 B=1 U=8:  layer=%.2f us, 40L=%.2f ms (saves %.1f us/L vs host)\n",
                q_b1.total_layer_us, qwen4.estimate_model_moe_ms(1u, 8u), q_b1.host_bypass_saved_us);
    std::printf("  [MODEL] GLM53 B=1 U=8:  layer=%.2f us, 42L=%.2f ms (saves %.1f us/L vs host)\n",
                g_b1.total_layer_us, glm53.estimate_model_moe_ms(1u, 8u), g_b1.host_bypass_saved_us);
    std::printf("  [MODEL] GLM53 B=8 U=64: E_act=%.1f, layer=%.2f us, 42L=%.2f ms\n",
                g_b8.expected_active_experts, g_b8.total_layer_us, glm53.estimate_model_moe_ms(8u, 64u));
}

// Test 7: Direct ELF32 verification of compiled `banz_patch_mme_ecb.o` + `.s` spill/LUT audit.
void test_tpc_elf_verification(const std::string& elf_path, const std::string& asm_path) {
    std::printf("[TEST 7] Direct TPC ELF verification (%s)...\n", elf_path.c_str());

    std::ifstream ifs(elf_path, std::ios::binary | std::ios::ate);
    check(ifs.is_open(), "open compiled banz_patch_mme_ecb.o");
    if (!ifs.is_open()) return;
    const size_t fsz = static_cast<size_t>(ifs.tellg());
    ifs.seekg(0);
    std::vector<uint8_t> elf(fsz);
    ifs.read(reinterpret_cast<char*>(elf.data()), static_cast<std::streamsize>(fsz));
    check(fsz >= 52u && elf[0] == 0x7Fu && elf[1] == 'E' && elf[2] == 'L' && elf[3] == 'F' && elf[4] == 1u,
          "valid ELF32 header");

    const uint32_t e_shoff     = read_u32(elf.data() + 32u);
    const uint16_t e_shentsize = read_u16(elf.data() + 46u);
    const uint16_t e_shnum     = read_u16(elf.data() + 48u);
    const uint16_t e_shstrndx  = read_u16(elf.data() + 50u);
    check(e_shoff > 0u && e_shentsize >= 40u && e_shnum > 0u && e_shstrndx < e_shnum,
          "valid ELF32 section table");

    const size_t str_sh_off = static_cast<size_t>(e_shoff) + static_cast<size_t>(e_shstrndx) * e_shentsize;
    const uint32_t shstr_off = read_u32(elf.data() + str_sh_off + 16u);
    const uint32_t shstr_sz  = read_u32(elf.data() + str_sh_off + 20u);

    uint32_t text_sz   = 0u;
    uint32_t rodata_sz = 0u;
    bool     has_meta  = false;
    uint8_t  meta4     = 0xFFu;

    for (uint16_t i = 0u; i < e_shnum; ++i) {
        const size_t sh = static_cast<size_t>(e_shoff) + static_cast<size_t>(i) * e_shentsize;
        const uint32_t name_off = read_u32(elf.data() + sh + 0u);
        const uint32_t sec_off  = read_u32(elf.data() + sh + 16u);
        const uint32_t sec_sz   = read_u32(elf.data() + sh + 20u);
        if (name_off >= shstr_sz || shstr_off + name_off >= fsz) continue;
        const char* sname = reinterpret_cast<const char*>(elf.data() + shstr_off + name_off);
        if (std::strcmp(sname, ".text") == 0) {
            text_sz = sec_sz;
        } else if (std::strcmp(sname, ".rodata") == 0) {
            rodata_sz = sec_sz;
        } else if (std::strcmp(sname, ".tpc_metadata") == 0 && sec_sz >= 5u && sec_off + 5u <= fsz) {
            has_meta = true;
            meta4 = elf[sec_off + 4u];
        }
    }

    check(rodata_sz == 0u, "ELF .rodata == 0 bytes");
    check(text_sz > 0u && text_sz < 65536u, "ELF .text > 0 and < 64 KiB");
    check(has_meta && meta4 == 0x00u, "ELF .tpc_metadata[4] == 0x00 (LUT-free)");

    uint32_t lut_ops = 0u;
    uint32_t vrf_spills = 0u;
    uint32_t st_g_total = 0u;
    uint32_t st_g_l0cs  = 0u;
    std::ifstream afs(asm_path);
    check(afs.is_open(), "open compiled banz_patch_mme_ecb.s for instruction audit");
    if (afs.is_open()) {
        std::string line;
        while (std::getline(afs, line)) {
            if (line.find("lookup_1c") != std::string::npos ||
                line.find("lookup_2c") != std::string::npos ||
                line.find("calc_fp_special") != std::string::npos) {
                ++lut_ops;
            }
            if (line.find("st_l_v") != std::string::npos ||
                line.find("ld_l_v") != std::string::npos ||
                ((line.find("st_l ") != std::string::npos || line.find("ld_l ") != std::string::npos) &&
                 line.find("mmio") == std::string::npos)) {
                ++vrf_spills;
            }
            if (line.find("st_g") != std::string::npos) {
                ++st_g_total;
                if (line.find("l0cs") != std::string::npos || line.find("L0CS") != std::string::npos) {
                    ++st_g_l0cs;
                }
            }
        }
        check(lut_ops == 0u, "ASM LUT_OPS == 0");
        check(vrf_spills == 0u, "ASM VRF_SPILLS == 0");
        check(st_g_total > 0u && st_g_l0cs == st_g_total, "ASM all st_g stores use L0CS uncached bypass");
    }

    std::printf("  [ELF] text=%u B (<65536), rodata=%u B, meta4=0x%02x, LUT_OPS=%u, VRF_SPILLS=%u, st_g_l0cs=%u/%u\n",
                text_sz, rodata_sz, static_cast<unsigned>(meta4), lut_ops, vrf_spills, st_g_l0cs, st_g_total);
}

// Test 7: Path A (`kSingleCcbSchedFence`) single-CCB packet layout, signaling TPC ECB audit,
// 40L/42L multi-layer monotonic SOB target & fence_id safety, mid-chain reset (zero wraparound),
// fail-closed guards, and `kSeparateCcbDispatch` backwards compatibility.
void test_path_a_single_ccb_sched_fence() {
    std::printf("[TEST 8] Path A Single-CCB SCHED_FENCE_WAIT + CrossStreamSobHandle & 40L/42L chaining...\n");

    std::string err;

    // 1) CrossStreamSobHandle wire-compatible conversion & P1-2/W17 disjoint fence_id (61/62 != 63) check.
    check(banz_wave_mme::kDefaultWaveFenceId == 62u &&
              banz_wave_mme::kDefaultWaveFenceId != static_cast<uint8_t>(ge::kChainFenceId),
          "P1-2: kDefaultWaveFenceId == 62 (strictly disjoint from CrossStreamSobHandle fence_id=63)");
    check(banz_wave_mme::kEmbeddedCompute1WaveFenceId == 61u &&
              banz_wave_mme::kEmbeddedCompute1WaveFenceId != banz_wave_mme::kDefaultWaveFenceId &&
              banz_wave_mme::kEmbeddedCompute1WaveFenceId != static_cast<uint8_t>(ge::kChainFenceId),
          "W17 P2-1: kEmbeddedCompute1WaveFenceId == 61 (disjoint from compute0=62 and CrossStream=63)");
    struct MockCrossStreamSobHandle {
        bool     ready         = true;
        uint32_t sm_index      = 1u;
        uint64_t sm_base_addr  = 0x1000007FFC300000ULL; // Gaudi 2 SM1 base
        uint16_t sob_id        = 1284u;
        uint16_t mon_id        = 324u;
        uint64_t sched_dccm_mq = 0x1000007FF9004000ULL; // compute0 scheduler DCCM MQ
        uint8_t  fence_id      = banz_wave_mme::kDefaultWaveFenceId; // 62
    };
    const MockCrossStreamSobHandle mock_cross{};
    const auto fence = banz_wave_mme::WaveSchedFenceHandle::from_cross_stream_handle(mock_cross);
    check(fence.valid(), "WaveSchedFenceHandle converted from CrossStreamSobHandle is valid");
    check(fence.fence_id == 62u, "default fence_id == 62 (disjoint from kChainFenceId=63)");
    check(fence.sob_addr64() == (0x1000007FFC300000ULL + 4ULL * 1284u), "sob_addr64 exact");
    check(fence.sob_lbu_addr() == static_cast<uint32_t>((0x1000007FFC300000ULL + 4ULL * 1284u) & 0xFFFFFFFFULL),
          "sob_lbu_addr exact");

    // 2) Signaling TPC patch ECB builder: verify exact active_tpcs count AND QMAN MSG_LONG(eb=1,mb=1,swtc=1).
    banz_wave_mme::WavePatchLaunchConfig pcfg{};
    pcfg.kernel_text_hbm_va = 0x100000100000ULL;
    pcfg.kernel_code_hash   = 0x123456789ABCDEF0ULL;
    pcfg.expert_ids_va      = 0x100000200000ULL;
    pcfg.expert_addr_tbl_va = 0x100000300000ULL;
    pcfg.patch_records_va   = 0x100000400000ULL;
    pcfg.ecb_buf_va         = 0x100000500000ULL;
    pcfg.num_patches        = 16u; // U=8 x 2 MME engine pairs -> 16 active TPCs, 8 idle TPCs!
    pcfg.num_slots          = 8u;
    pcfg.num_experts        = 256u;
    pcfg.ecb_num_dwords     = 8192u;

    ge::TpcLaunchParams patch_tp{};
    check(banz_wave_mme::build_patch_mme_ecb_tpc_params(pcfg, patch_tp, &err),
          "build_patch_mme_ecb_tpc_params for U=8 (16 patches)");

    std::vector<uint8_t> sig_tpc_img;
    banz_wave_mme::WavePatchTpcEcbMeta sig_meta{};
    constexpr uint32_t kFakeOwnedSinkSobLbw = 0xFC107FC0u; // Owned compute_gp_sos sink (not 0xFC107FE0)
    check(banz_wave_mme::build_patch_mme_ecb_signaling_image(
              patch_tp, fence.sob_addr64(), kFakeOwnedSinkSobLbw, 24u, /*invalidate_icache=*/false,
              sig_tpc_img, sig_meta, &err),
          "build_patch_mme_ecb_signaling_image succeeds for 16 patches on 24 TPCs");
    check(sig_meta.active_tpcs == 16u && sig_meta.total_boxes == 16u && sig_meta.num_tpc_engines == 24u,
          "signaling TPC image reports exact active_tpcs=16 (8 idle TPCs do NOT signal)");
    check(!sig_tpc_img.empty() && (sig_tpc_img.size() % ge::kEcbChunkBytes) == 0u,
          "signaling TPC ECB image is 256B aligned");

    // Inspect raw Static ECB of the signaling TPC image: verify exactly 16 QmanPacketMsgLong
    // writing `make_g2_sob_inc(1)` to `fence.sob_addr64()` with `eng_barrier=1, msg_barrier=1, swtc=1`!
    {
        uint32_t msg_long_signals = 0u;
        uint32_t idle_nop_swtc    = 0u;
        const size_t stat_end = sig_meta.stat_off +
                                static_cast<size_t>(read_u32(sig_tpc_img.data() + sig_meta.stat_off) >> 8);
        check(stat_end <= sig_tpc_img.size(), "signaling TPC static ECB list_size in bounds");
        size_t pos = sig_meta.stat_off + 4u;
        while (pos + 4u <= stat_end) {
            const uint32_t cw = read_u32(sig_tpc_img.data() + pos);
            const uint32_t ct = cw & 0xFu;
            if (ct == ge::kEcbNop) {
                pos += 4u + static_cast<size_t>((cw >> 16) & 0xFFFFu) * 4u;
                continue;
            }
            if (ct == ge::kEcbStaticDescV2) {
                ge::EngCmdStaticDescV2 sd{};
                std::memcpy(&sd, sig_tpc_img.data() + pos, sizeof(sd));
                pos += sizeof(sd);
                if (sd.cpu_index < 24u) {
                    const size_t qend = static_cast<size_t>(sd.addr_offset) + sd.size;
                    size_t qp = sd.addr_offset;
                    while (qp + 8u <= qend) {
                        const uint32_t hi = read_u32(sig_tpc_img.data() + qp + 4u);
                        const uint32_t qop = (hi >> 24) & 0x1Fu;
                        if (qop == ge::kQmanWreg32) {
                            qp += 8u;
                        } else if (qop == ge::kQmanWregBulk) {
                            const uint32_t sz64 = read_u32(sig_tpc_img.data() + qp) & 0xFFFFu;
                            qp += 8u + static_cast<size_t>(sz64) * 8u;
                        } else if (qop == ge::kQmanMsgLong) {
                            ge::QmanPacketMsgLong ml{};
                            std::memcpy(&ml, sig_tpc_img.data() + qp, sizeof(ml));
                            if (ml.addr == fence.sob_addr64() &&
                                ml.value == ge::make_g2_sob_inc(1u) &&
                                ml.eng_barrier == 1u && ml.msg_barrier == 1u && ml.swtc == 1u) {
                                ++msg_long_signals;
                            }
                            qp += 16u;
                        } else if (qop == ge::kQmanNop) {
                            const bool swtc = ((hi >> 30) & 1u) != 0u;
                            const bool eb   = ((hi >> 29) & 1u) != 0u;
                            if (swtc && !eb) ++idle_nop_swtc;
                            qp += 8u;
                        } else {
                            break;
                        }
                    }
                }
            } else {
                break;
            }
        }
        check(msg_long_signals == 16u,
              "signaling TPC Static ECB has EXACTLY 16 QMAN_MSG_LONG(eb=1,mb=1,swtc=1,sob+1) on active TPCs");
        check(idle_nop_swtc == 8u,
              "signaling TPC Static ECB has EXACTLY 8 idle QMAN_NOP(swtc=1) on unused TPCs");
    }

    // Fail-closed: reject forbidden long-monitor-WA SOB 0xFC107FE0 as sink OR signal SOB.
    {
        std::vector<uint8_t> bad_img;
        banz_wave_mme::WavePatchTpcEcbMeta bad_meta{};
        check(!banz_wave_mme::build_patch_mme_ecb_signaling_image(
                  patch_tp, fence.sob_addr64(), banz_wave_mme::kForbiddenLongMonWaSobLbw, 24u, false,
                  bad_img, bad_meta, &err),
              "reject forbidden 0xFC107FE0 as tpc_sink_sob_lbw");
        check(!banz_wave_mme::build_patch_mme_ecb_signaling_image(
                  patch_tp, 0x1000007FFC107FE0ULL, kFakeOwnedSinkSobLbw, 24u, false,
                  bad_img, bad_meta, &err),
              "reject forbidden 0xFC107FE0 as signal_sob_addr64");
    }

    // 3) Single-stage (1-wave) Path A CCB exact packet layout check.
    banz_wave_mme::WaveSingleCcbConfig ccfg{};
    ccfg.cg_index           = 0u;
    ccfg.barrier_target_all = 33u; // e.g. 24 TPC + 4 MME + 2 EDMA + 2 ROT + 1 force_order
    ccfg.cmd_align          = 256u;

    auto make_stage = [&](uint32_t idx, uint32_t active_tpcs, bool is_dn) {
        banz_wave_mme::WaveSingleCcbStage st{};
        st.patch_tpc.exec_dev_va   = 0x100010000000ULL + static_cast<uint64_t>(idx) * 0x10000ULL;
        st.patch_tpc.dyn_core_addr = 0x00100000u + idx * 0x2000u;
        st.patch_tpc.static_chunks = 1u;
        st.patch_active_tpcs       = active_tpcs;
        st.wave_mme.exec_dev_va    = 0x100020000000ULL + static_cast<uint64_t>(idx) * 0x40000ULL;
        st.wave_mme.dyn_core_addr  = 0x00400000u + idx * 0x4000u;
        st.wave_mme.static_chunks  = 2u;
        st.wave_mme.single_static  = false;
        st.layer_index             = idx / 2u;
        st.is_down_wave            = is_dn;
        return st;
    };

    {
        std::vector<banz_wave_mme::WaveSingleCcbStage> one_stage = {make_stage(0u, 16u, false)};
        std::vector<std::vector<uint8_t>> ccbs;
        banz_wave_mme::WaveSingleCcbBuildReport brep{};
        check(banz_wave_mme::build_wave_mme_dispatch_ccbs(
                  banz_wave_mme::WaveMmeDispatchMode::kSingleCcbSchedFence,
                  ccfg, &fence, one_stage, ccbs, &brep, &err),
              "build_wave_mme_dispatch_ccbs(kSingleCcbSchedFence, 1 stage)");
        check(ccbs.size() == 1u && brep.num_stages == 1u && brep.total_sob_increments == 16u &&
              brep.peak_sob_target == 16u && brep.tail_sob_reset && brep.mid_chain_sob_resets == 0u,
              "1-stage Path A emits exactly 1 CCB with target=16 and tail SOB reset");

        banz_wave_mme::WaveSingleCcbVerifyReport vrep{};
        check(banz_wave_mme::verify_wave_mme_single_ccb_packets(ccbs[0], fence, 1u, &vrep, &err),
              "verify_wave_mme_single_ccb_packets proves exact TPC->MON_ARM->FENCE_WAIT->MME order");
        check(vrep.alloc_barriers == 1u && vrep.dispatch_barriers == 1u &&
              vrep.tpc_dispatches == 1u && vrep.mme_dispatches == 1u &&
              vrep.mon_arms == 1u && vrep.fence_waits == 1u &&
              vrep.tail_reset_seen && vrep.decoded_arm_targets.size() == 1u &&
              vrep.decoded_arm_targets[0] == 16u,
              "1-stage decoded CCB counters & MON_ARM target==16 exact");
    }

    // 4) Multi-layer 40L Qwen4 (80 waves: GU+DN) AND 42L GLM-5.3 (84 waves) inside ONE compute0 CCB!
    {
        constexpr uint32_t kQwen40LWaves = 80u;
        std::vector<banz_wave_mme::WaveSingleCcbStage> q40;
        q40.reserve(kQwen40LWaves);
        for (uint32_t w = 0u; w < kQwen40LWaves; ++w) {
            q40.push_back(make_stage(w, (w % 2u == 0u) ? 24u : 16u, (w % 2u) == 1u));
        }
        std::vector<uint8_t> ccb40;
        banz_wave_mme::WaveSingleCcbBuildReport brep40{};
        check(banz_wave_mme::build_wave_mme_single_ccb(ccfg, fence, q40, ccb40, &brep40, &err),
              "build 40L Qwen4 (80 waves: GU+DN) inside ONE compute0 CCB");
        check(ccb40.size() <= banz_wave_mme::kDefaultCompute0MaxCcbBytes,
              "40L single CCB fits comfortably inside 64 KiB compute0 CCB ring");
        check(brep40.peak_sob_target == 1600u && brep40.mid_chain_sob_resets == 0u && brep40.tail_sob_reset,
              "40L monotonic SOB target reaches 40*(24+16)=1600 (<< 32767) with tail reset");

        banz_wave_mme::WaveSingleCcbVerifyReport vrep40{};
        check(banz_wave_mme::verify_wave_mme_single_ccb_packets(ccb40, fence, kQwen40LWaves, &vrep40, &err),
              "40L single CCB passes strict packet-by-packet decoder verification");
        bool strict_mono_40 = (vrep40.decoded_arm_targets.size() == kQwen40LWaves);
        for (uint32_t w = 1u; strict_mono_40 && w < kQwen40LWaves; ++w) {
            if (vrep40.decoded_arm_targets[w] <= vrep40.decoded_arm_targets[w - 1u]) {
                strict_mono_40 = false;
            }
        }
        check(strict_mono_40 && vrep40.decoded_arm_targets.back() == 1600u && vrep40.tail_reset_seen,
              "40L all 80 MON_ARM targets strictly monotonic 24..1600 with zero wraparound");
        std::printf("  [40L Qwen4 Single-CCB] stages=%u, ccb_bytes=%u (%.1f%% of 64KiB), peak_sob=%u, mid_resets=%u\n",
                    brep40.num_stages, brep40.total_ccb_bytes,
                    100.0 * static_cast<double>(brep40.total_ccb_bytes) / 65536.0,
                    static_cast<unsigned>(brep40.peak_sob_target), brep40.mid_chain_sob_resets);
    }

    {
        constexpr uint32_t kGlm42LWaves = 84u;
        std::vector<banz_wave_mme::WaveSingleCcbStage> g42;
        g42.reserve(kGlm42LWaves);
        for (uint32_t w = 0u; w < kGlm42LWaves; ++w) {
            g42.push_back(make_stage(w, 24u, (w % 2u) == 1u));
        }
        std::vector<uint8_t> ccb42;
        banz_wave_mme::WaveSingleCcbBuildReport brep42{};
        check(banz_wave_mme::build_wave_mme_single_ccb(ccfg, fence, g42, ccb42, &brep42, &err),
              "build 42L GLM-5.3 (84 waves: GU+DN) inside ONE compute0 CCB");
        banz_wave_mme::WaveSingleCcbVerifyReport vrep42{};
        check(banz_wave_mme::verify_wave_mme_single_ccb_packets(ccb42, fence, kGlm42LWaves, &vrep42, &err),
              "42L single CCB passes strict packet-by-packet decoder verification");
        check(brep42.peak_sob_target == 84u * 24u && vrep42.decoded_arm_targets.back() == 2016u,
              "42L monotonic SOB target reaches 84*24=2016 (<< 32767)");
        std::printf("  [42L GLM-5.3 Single-CCB] stages=%u, ccb_bytes=%u (%.1f%% of 64KiB), peak_sob=%u, mid_resets=%u\n",
                    brep42.num_stages, brep42.total_ccb_bytes,
                    100.0 * static_cast<double>(brep42.total_ccb_bytes) / 65536.0,
                    static_cast<unsigned>(brep42.peak_sob_target), brep42.mid_chain_sob_resets);
    }

    // 5) Automatic race-free mid-chain SOB reset (anti-wraparound stress test with low cap=100!).
    {
        auto wrap_cfg = ccfg;
        wrap_cfg.max_safe_sob_target = 100u; // Forces reset every 4 stages of 24 TPCs (96 -> reset -> 24)!
        std::vector<banz_wave_mme::WaveSingleCcbStage> w12;
        for (uint32_t w = 0u; w < 12u; ++w) w12.push_back(make_stage(w, 24u, (w % 2u) == 1u));
        std::vector<uint8_t> ccb_wrap;
        banz_wave_mme::WaveSingleCcbBuildReport brep_w{};
        check(banz_wave_mme::build_wave_mme_single_ccb(wrap_cfg, fence, w12, ccb_wrap, &brep_w, &err),
              "mid-chain anti-wraparound SOB reset CCB builds cleanly");
        check(brep_w.mid_chain_sob_resets == 2u && brep_w.peak_sob_target == 96u,
              "12 stages x 24 TPCs with cap=100 triggers exactly 2 race-free mid-chain resets (peak=96)");
        banz_wave_mme::WaveSingleCcbVerifyReport vrep_w{};
        check(banz_wave_mme::verify_wave_mme_single_ccb_packets(ccb_wrap, fence, 12u, &vrep_w, &err),
              "packet decoder verifies all mid-chain resets occur strictly post-FENCE_WAIT");
        check(vrep_w.head_reset_seen && vrep_w.mid_chain_resets == 2u && vrep_w.tail_reset_seen && vrep_w.sob_resets == 4u,
              "decoded 1 head + 2 mid-chain + 1 tail SOB resets (zero wraparound, zero deadlock)");
    }

    // 6) Fail-closed guards: aliased in-flight MME ECB VA, invalid fence, out-of-range active_tpcs,
    //    AND packet decoder catches P1-7 regression (DISPATCH_MME before FENCE_WAIT)!
    {
        std::vector<banz_wave_mme::WaveSingleCcbStage> alias_stages = {
            make_stage(0u, 16u, false),
            make_stage(1u, 16u, true),
        };
        alias_stages[1].wave_mme.exec_dev_va = alias_stages[0].wave_mme.exec_dev_va;
        std::vector<uint8_t> tmp;
        check(!banz_wave_mme::build_wave_mme_single_ccb(ccfg, fence, alias_stages, tmp, nullptr, &err),
              "fail-closed: reject aliased wave_mme exec_dev_va across stages in one CCB");

        auto bad_fence = fence;
        bad_fence.ready = false;
        std::vector<banz_wave_mme::WaveSingleCcbStage> one = {make_stage(0u, 16u, false)};
        check(!banz_wave_mme::build_wave_mme_single_ccb(ccfg, bad_fence, one, tmp, nullptr, &err),
              "fail-closed: reject uninitialized WaveSchedFenceHandle");

        one[0].patch_active_tpcs = 0u;
        check(!banz_wave_mme::build_wave_mme_single_ccb(ccfg, fence, one, tmp, nullptr, &err),
              "fail-closed: reject patch_active_tpcs == 0 (would deadlock FENCE_WAIT)");
        one[0].patch_active_tpcs = 25u;
        check(!banz_wave_mme::build_wave_mme_single_ccb(ccfg, fence, one, tmp, nullptr, &err),
              "fail-closed: reject patch_active_tpcs > 24");

        // Negative P1-7 check: CCB with DISPATCH_TPC immediately followed by DISPATCH_MME (no FENCE_WAIT) MUST FAIL!
        ge::CommandStreamBuilder bad_ccb;
        bad_ccb.set_command_alignment(256u);
        const uint8_t all_grps[4] = {ge::kScalGroupMme, ge::kScalGroupTpc, ge::kScalGroupEdma, ge::kScalGroupRtr};
        bad_ccb.emit_alloc_barrier_v2(0u, 33u, all_grps, 4u, true, true, 1u);
        bad_ccb.emit_dispatch_ecb_v3(ge::kScalGroupTpc, 0x100000u, 1u, true, true, 0u);
        bad_ccb.emit_dispatch_ecb_v3(ge::kScalGroupMme, 0x400000u, 1u, true, true, 0u); // P1-7 violation!
        bad_ccb.emit_dispatch_barrier(all_grps, 4u);
        bad_ccb.pad_to_256();
        check(!banz_wave_mme::verify_wave_mme_single_ccb_packets(bad_ccb.bytes(), fence, 1u, nullptr, &err),
              "packet decoder rejects P1-7 violation (DISPATCH_MME before MON_ARM + FENCE_WAIT)");
    }

    // 7) Strict backwards compatibility: `kSeparateCcbDispatch` emits 2 independent CCBs per stage.
    {
        std::vector<banz_wave_mme::WaveSingleCcbStage> two_stages = {
            make_stage(0u, 16u, false),
            make_stage(1u, 16u, true),
        };
        std::vector<std::vector<uint8_t>> sep_ccbs;
        check(banz_wave_mme::build_wave_mme_dispatch_ccbs(
                  banz_wave_mme::WaveMmeDispatchMode::kSeparateCcbDispatch,
                  ccfg, /*fence=*/nullptr, two_stages, sep_ccbs, nullptr, &err),
              "kSeparateCcbDispatch works cleanly with fence=nullptr (full backwards compat)");
        check(sep_ccbs.size() == 4u &&
              (sep_ccbs[0].size() % 256u) == 0u && (sep_ccbs[1].size() % 256u) == 0u &&
              (sep_ccbs[2].size() % 256u) == 0u && (sep_ccbs[3].size() % 256u) == 0u,
              "kSeparateCcbDispatch emits exact 2*N = 4 256B-aligned CCBs");
    }
}

// Test 9: Model-agnostic `WaveOp9CtrlArena` (ABI v2 `0x40` B & ABI v3 `0x50` B) across
// 40L Qwen4 (E=256, K=8, T=8), 42L GLM-5.3 (E=256, K=8, T=16), and 61L DeepSeek (E=256, K=8, T=1).
void test_wave_op9_ctrl_arena_models() {
    std::printf("[TEST 9] Model-agnostic WaveOp9CtrlArena (Qwen4 40L, GLM-5.3 42L, DeepSeek 61L, ABI v2 & v3)...\n");

    check(sizeof(banz_wave_mme::BanzMoeCtrlBlockV2) == 0x40u, "BanzMoeCtrlBlockV2 == 0x40 B (64 B)");
    check(sizeof(banz_wave_mme::BanzMoeCtrlBlockV3) == 0x50u, "BanzMoeCtrlBlockV3 == 0x50 B (80 B)");
    check(sizeof(banz_wave_mme::BanzMoeCtrlBlockV4) == 0x60u, "BanzMoeCtrlBlockV4 == 0x60 B (96 B)");
    check(sizeof(banz_wave_mme::BanzEngCmdMoeExec)  == 8u,    "BanzEngCmdMoeExec == 8 B");

    auto exercise_model = [&](const char* name,
                              uint32_t num_layers,
                              uint32_t num_experts,
                              uint32_t top_k,
                              uint32_t tokens,
                              banz_wave_mme::WaveOp9AbiVersion abi,
                              uint32_t ring_depth,
                              uint16_t test_sob_id) {
        std::string err;
        banz_wave_mme::WaveOp9ArenaConfig cfg{};
        cfg.num_layers           = num_layers;
        cfg.num_experts          = num_experts;
        cfg.top_k                = top_k;
        cfg.max_tokens           = tokens;
        cfg.waves_per_layer      = 2u;
        cfg.acts_per_wave        = 1u;
        cfg.topk_ring_depth      = ring_depth;
        cfg.abi_version          = abi;
        cfg.arena_base_core_addr = 0x41000000u;
        cfg.arena_base_dev_va    = 0x100041000000ULL;
        cfg.ctrl_flags           = banz_wave_mme::kBanzMoeCtrlFlagTelem;

        banz_wave_mme::WaveOp9CtrlArena arena;
        check(arena.init(cfg, &err), name);
        check(arena.initialized() && arena.num_slots() == top_k * tokens, "arena num_slots == K * T");
        check((arena.total_bytes() % 256u) == 0u, "arena total_bytes is 256B-aligned");

        // Verify per-layer s_topk_ids_shared[L] slices are strictly disjoint (zero WAR hazards!)
        std::unordered_set<uint32_t> seen_topk_ca;
        std::unordered_set<uint32_t> seen_tbl_ca;
        std::unordered_set<uint32_t> seen_ctrl_ca;
        bool ranges_ok = true;
        for (uint32_t l = 0u; l < num_layers; ++l) {
            for (uint32_t r = 0u; r < ring_depth; ++r) {
                const uint32_t ca = arena.topk_ids_core_addr(l, r);
                if (!seen_topk_ca.insert(ca).second || (ca & 7u) != 0u) ranges_ok = false;
            }
            for (uint32_t w = 0u; w < 2u; ++w) {
                banz_wave_mme::PinnedExpertAddrTable tbl{};
                const uint64_t base_va = 0x100080000000ULL +
                                         (static_cast<uint64_t>(l) * 2ULL + w) * (1ULL << 29);
                const uint64_t stride  = (w == 0u) ? (2ULL << 20) : (1ULL << 20);
                if (!banz_wave_mme::build_pinned_expert_table(base_va, stride, num_experts, tbl, &err)) {
                    ranges_ok = false;
                }
                const int64_t db0 = 0;
                const int64_t db1 = (w == 0u) ? 0x1000 : -0x800;
                if (!arena.set_layer_expert_table(l, w, tbl, db0, db1, 0u, &err)) {
                    ranges_ok = false;
                }
                const uint16_t tgt = static_cast<uint16_t>((l * 2u + w + 1u) * 24u);
                if (!arena.patch_sob_target(l, w, /*dcore=*/1u, test_sob_id, tgt, /*wait_sob=*/true, &err)) {
                    ranges_ok = false;
                }
                const uint32_t tca = arena.expert_table_core_addr(l, w);
                const uint32_t cca = arena.ctrl_core_addr(l, w, 0u);
                if (!seen_tbl_ca.insert(tca).second || !seen_ctrl_ca.insert(cca).second) ranges_ok = false;

                const auto& c3 = arena.ctrl_v3(l, w, 0u);
                const uint64_t exp_min = (w == 0u) ? base_va : (base_va - 0x800ULL);
                const uint64_t exp_max = (w == 0u)
                                             ? (base_va + static_cast<uint64_t>(num_experts - 1u) * stride + 0x1000ULL)
                                             : (base_va + static_cast<uint64_t>(num_experts - 1u) * stride);
                if (c3.b_min_va != exp_min || c3.b_max_va != exp_max) ranges_ok = false;
                if (abi == banz_wave_mme::WaveOp9AbiVersion::kV2FwV1 && arena.wave_epoch(l, w) != 0u) {
                    ranges_ok = false;
                }
                if (abi == banz_wave_mme::WaveOp9AbiVersion::kV3FwV1_1 &&
                    arena.wave_epoch(l, w) != static_cast<uint8_t>(c3.wave_nonce & 0xFFu)) {
                    ranges_ok = false;
                }
                if (abi == banz_wave_mme::WaveOp9AbiVersion::kV4FwV1_2) {
                    const auto& c4 = arena.ctrl_v4(l, w, 0u);
                    if (c4.abi_version != 4u || c4.struct_size != 0x60u ||
                        c4.b_base_va != base_va || c4.expert_stride != stride ||
                        c4.b_min_va != exp_min || c4.b_max_va != exp_max ||
                        arena.wave_epoch(l, w) != static_cast<uint8_t>(c4.wave_nonce & 0xFFu)) {
                        ranges_ok = false;
                    }
                }
            }
        }
        check(ranges_ok, "all per-layer topk/table/ctrl slots disjoint with exact [b_min_va, b_max_va] & wave_epoch");
        check(arena.validate_all(&err), "arena.validate_all() passes across every layer & wave");

        std::printf("  [ARENA] %s (L=%u, E=%u, K=%u, T=%u, U=%u, ABI=v%u): total=%u B\n",
                    name, num_layers, num_experts, top_k, tokens, arena.num_slots(),
                    static_cast<unsigned>(abi), arena.total_bytes());
    };

    exercise_model("Qwen4-35B-A3B ABI v4",  40u, 256u, 8u,  8u, banz_wave_mme::WaveOp9AbiVersion::kV4FwV1_2, 1u, 2554u);
    exercise_model("Qwen4-35B-A3B ABI v3",  40u, 256u, 8u,  8u, banz_wave_mme::WaveOp9AbiVersion::kV3FwV1_1, 1u, 2554u);
    exercise_model("Qwen4-35B-A3B ABI v2",  40u, 256u, 8u,  8u, banz_wave_mme::WaveOp9AbiVersion::kV2FwV1,   1u,  512u);
    exercise_model("GLM-5.3 42L ABI v4",    42u, 256u, 8u, 16u, banz_wave_mme::WaveOp9AbiVersion::kV4FwV1_2, 1u, 2554u);
    exercise_model("GLM-5.3 42L ABI v3",    42u, 256u, 8u, 16u, banz_wave_mme::WaveOp9AbiVersion::kV3FwV1_1, 1u, 2554u);
    exercise_model("DeepSeek 61L ABI v3",   61u, 256u, 8u,  1u, banz_wave_mme::WaveOp9AbiVersion::kV3FwV1_1, 2u, 2554u);

    // Fail-closed checks for ABI v2 vs ABI v3 bounds.
    {
        std::string err;
        banz_wave_mme::WaveOp9ArenaConfig v2_cfg{};
        v2_cfg.num_layers  = 4u;
        v2_cfg.num_experts = 256u;
        v2_cfg.top_k       = 8u;
        v2_cfg.max_tokens  = 4u;
        v2_cfg.abi_version = banz_wave_mme::WaveOp9AbiVersion::kV2FwV1;
        banz_wave_mme::WaveOp9CtrlArena a2;
        check(a2.init(v2_cfg, &err), "init ABI v2 arena for fail-closed test");
        check(!a2.patch_sob_target(0u, 0u, 1u, 2554u, 24u, true, &err),
              "ABI v2 rejects sob_id=2554 (> 1023 fw_v1 limit)");
        check(a2.patch_sob_target(0u, 0u, 1u, 1023u, 24u, true, &err),
              "ABI v2 accepts sob_id=1023 (exact upper limit)");

        // ABI v3 rejects validate_all() before b_min_va/b_max_va are populated (internal P2-10!).
        auto v3_cfg = v2_cfg;
        v3_cfg.abi_version = banz_wave_mme::WaveOp9AbiVersion::kV3FwV1_1;
        banz_wave_mme::WaveOp9CtrlArena a3;
        check(a3.init(v3_cfg, &err), "init ABI v3 arena for P2-10 bounds test");
        check(!a3.validate_all(&err), "ABI v3 rejects unpopulated b_min_va/b_max_va == 0 (internal P2-10)");

        // ABI v4 (`fw_v1.2`) uniform-stride detection, non-uniform fallback, and fail-closed validator tests.
        {
            auto v4_cfg = v3_cfg;
            v4_cfg.num_layers  = 2u;
            v4_cfg.num_experts = 4u;
            v4_cfg.abi_version = banz_wave_mme::WaveOp9AbiVersion::kV4FwV1_2;
            v4_cfg.ctrl_flags  = banz_wave_mme::kBanzMoeCtrlFlagBoundsCheck; // Unknown in fw_v1.2!
            banz_wave_mme::WaveOp9CtrlArena a4_bad_flags;
            check(!a4_bad_flags.init(v4_cfg, &err),
                  "ABI v4 rejects unknown ctrl_flags bit 1 (fw_v1.2 only allows kBanzMoeCtrlFlagTelem)");

            v4_cfg.ctrl_flags = banz_wave_mme::kBanzMoeCtrlFlagTelem;
            banz_wave_mme::WaveOp9CtrlArena a4;
            check(a4.init(v4_cfg, &err), "init ABI v4 arena");
            check(!a4.validate_all(&err), "ABI v4 rejects unpopulated b_min_va/b_max_va == 0");

            // Layer 0 wave 0: uniform explicit table -> auto-detects stride mode (b_base_va, expert_stride != 0)!
            banz_wave_mme::PinnedExpertAddrTable uni_tbl{};
            std::vector<uint64_t> uni_vas = {0x100100000000ULL, 0x100100200000ULL, 0x100100400000ULL, 0x100100600000ULL};
            check(banz_wave_mme::build_pinned_expert_table_explicit(uni_vas, uni_tbl, &err) &&
                  a4.set_layer_expert_table(0u, 0u, uni_tbl, 0, 0x1000, 0u, &err),
                  "ABI v4 set_layer_expert_table uniform explicit table");
            const auto& c4_uni = a4.ctrl_v4(0u, 0u, 0u);
            check(c4_uni.abi_version == 4u && c4_uni.struct_size == 0x60u &&
                  c4_uni.b_base_va == 0x100100000000ULL && c4_uni.expert_stride == 0x200000ULL &&
                  c4_uni.b_min_va == 0x100100000000ULL && c4_uni.b_max_va == 0x100100601000ULL,
                  "ABI v4 programmatically detects uniform positive stride even from explicit VA list");

            // Layer 0 wave 1: non-uniform table -> cleanly falls back to legacy table mode (b_base_va=0, expert_stride=0)!
            banz_wave_mme::PinnedExpertAddrTable nonuni_tbl{};
            std::vector<uint64_t> nonuni_vas = {0x100200000000ULL, 0x100200200000ULL, 0x100200500000ULL, 0x100200700000ULL};
            check(banz_wave_mme::build_pinned_expert_table_explicit(nonuni_vas, nonuni_tbl, &err) &&
                  a4.set_layer_expert_table(0u, 1u, nonuni_tbl, 0, 0, 0u, &err),
                  "ABI v4 set_layer_expert_table non-uniform table");
            const auto& c4_nonuni = a4.ctrl_v4(0u, 1u, 0u);
            check(c4_nonuni.b_base_va == 0ULL && c4_nonuni.expert_stride == 0ULL &&
                  c4_nonuni.b_min_va == 0x100200000000ULL && c4_nonuni.b_max_va == 0x100200700000ULL,
                  "ABI v4 falls back to legacy table mode (b_base_va=0, expert_stride=0) on non-uniform VAs");

            // Populate layer 1 so validate_all() passes across both stride and legacy waves!
            check(a4.set_layer_expert_table(1u, 0u, uni_tbl, 0, 0, 0u, &err) &&
                  a4.set_layer_expert_table(1u, 1u, nonuni_tbl, 0, 0, 0u, &err) &&
                  a4.validate_all(&err),
                  "ABI v4 arena validate_all() passes with mixed stride + legacy table waves");

            // Direct validate_moe_ctrl_block_v4 fail-closed negative tests matching fw_v1.2/banz_moe_handler.c:
            const uint32_t ca0 = a4.ctrl_core_addr(0u, 0u, 0u);
            auto bad_stride_zero_base = c4_uni;
            bad_stride_zero_base.b_base_va = 0ULL;
            check(!banz_wave_mme::validate_moe_ctrl_block_v4(bad_stride_zero_base, ca0, &err),
                  "validate_moe_ctrl_block_v4 rejects expert_stride!=0 with b_base_va==0");

            auto bad_tbl_nonzero_base = c4_nonuni;
            bad_tbl_nonzero_base.b_base_va = 0x100200000000ULL;
            check(!banz_wave_mme::validate_moe_ctrl_block_v4(bad_tbl_nonzero_base, a4.ctrl_core_addr(0u, 1u, 0u), &err),
                  "validate_moe_ctrl_block_v4 rejects expert_stride==0 with b_base_va!=0");

            auto bad_stride_ovf = c4_uni;
            bad_stride_ovf.b_base_va = 0xFFFFFFFFFFFFFF00ULL;
            bad_stride_ovf.b_min_va  = 0xFFFFFFFFFFFFFF00ULL;
            bad_stride_ovf.b_max_va  = 0xFFFFFFFFFFFFFFFFULL;
            check(!banz_wave_mme::validate_moe_ctrl_block_v4(bad_stride_ovf, ca0, &err),
                  "validate_moe_ctrl_block_v4 rejects 64-bit stride overflow");

            auto bad_stride_oob = c4_uni;
            bad_stride_oob.b_max_va = c4_uni.b_max_va - 1ULL;
            check(!banz_wave_mme::validate_moe_ctrl_block_v4(bad_stride_oob, ca0, &err),
                  "validate_moe_ctrl_block_v4 rejects stride endpoint outside [b_min_va, b_max_va]");

            // Stride mode with expert_tbl_core_addr=0 is accepted by fw_v1.2 and validate_moe_ctrl_block_v4!
            auto stride_notbl = c4_uni;
            stride_notbl.expert_tbl_core_addr = 0u;
            check(banz_wave_mme::validate_moe_ctrl_block_v4(stride_notbl, ca0, &err),
                  "validate_moe_ctrl_block_v4 accepts expert_stride!=0 with expert_tbl_core_addr==0 (matches fw_v1.2)");
        }

        // Reject U = K * T > 256.
        auto bad_u = v3_cfg;
        bad_u.top_k = 16u;
        bad_u.max_tokens = 32u; // 512 > 256
        banz_wave_mme::WaveOp9CtrlArena a_bad;
        check(!a_bad.init(bad_u, &err), "reject top_k * max_tokens > 256");

        // Reject arena_base_core_addr outside [0x40000000, 0x7FFFFFFF].
        auto bad_ca = v3_cfg;
        bad_ca.arena_base_core_addr = 0x3FFF0000u;
        check(!a_bad.init(bad_ca, &err), "reject arena_base_core_addr < 0x40000000");
    }
}

// Test 10: `build_static_op9_wave_image` + `verify_static_op9_wave_image`, 15-bit SOB wrap math,
// LBW SOB address encoding, single_static vs multi-chunk 256B alignment, ABI v2 vs v3 epoch.
void test_static_op9_wave_image_and_wrap_math() {
    std::printf("[TEST 10] build_static_op9_wave_image + verify_static_op9_wave_image & 15-bit SOB wrap math...\n");

    // 1) Exact Gaudi 2 SM1 LBW SOB address & 15-bit wrap-safe predicate across wrap & mid-chain reset.
    check(banz_wave_mme::gaudi2_arc_lbw_sob_addr(1u, 2554u) == (0xF4100000u + (1u << 21) + (2554u << 2)),
          "SM1 (dcore=1) LBW SOB 2554 address exact");
    check(banz_wave_mme::gaudi2_arc_lbw_sob_addr(0u, 0u) == 0xF4100000u, "SM0 SOB 0 base exact");
    check(banz_wave_mme::wrap_sob_target_15b(0x7FFFu) == 0x7FFFu, "15-bit max target 32767 exact");
    check(banz_wave_mme::wrap_sob_target_15b(0x8000u) == 0x0000u, "15-bit wrap 32768 -> 0 exact");
    check(banz_wave_mme::wrap_sob_target_15b(0x8018u) == 0x0018u, "15-bit wrap 32792 -> 24 exact");
    check(!banz_wave_mme::sob_reached_wrap_safe(0x7FF0u, 0x0010u), "wrap-safe: 0x7FF0 has NOT reached 0x0010");
    check(banz_wave_mme::sob_reached_wrap_safe(0x0010u, 0x0010u),  "wrap-safe: 0x0010 reached 0x0010");
    check(banz_wave_mme::sob_reached_wrap_safe(0x0020u, 0x7FF0u),  "wrap-safe: 0x0020 passed 0x7FF0 across wrap");
    check(!banz_wave_mme::sob_reached_wrap_safe(0x0000u, 24u),     "post-reset SOB=0 has NOT reached target=24");
    check(banz_wave_mme::sob_reached_wrap_safe(24u, 24u),          "post-reset SOB=24 reached target=24");

    // 2) Synthesize real Qwen4 gate_up MME descriptor and test U=8 (single_static=true) & U=32 (multi-chunk).
    const ge::MmeShapeKey key{8u, 2048u, 1024u, ge::MmeDType::FP8_143, 0u, 0u, ge::MmeDType::BF16, 1u};
    auto res = ge::compile_gaudi2_mme_descriptor(key);
    check(res.ok, "synthesize MME desc for static op9 wave image");

    auto run_static_op9_case = [&](const char* label,
                                   uint32_t num_slots,
                                   banz_wave_mme::WaveOp9AbiVersion abi,
                                   uint8_t epoch,
                                   uint64_t fallback_b,
                                   bool rmw_slots,
                                   bool expect_single_static) {
        std::vector<banz_wave_mme::WaveMmeSlotBuffers> sbufs(num_slots);
        for (uint32_t s = 0u; s < num_slots; ++s) {
            sbufs[s].addr_a       = 0x100010000000ULL + static_cast<uint64_t>(s) * 0x10000ULL;
            sbufs[s].addr_c       = rmw_slots ? 0x100020000000ULL
                                              : (0x100020000000ULL + static_cast<uint64_t>(s) * 0x20000ULL);
            sbufs[s].rmw_bf16_add = rmw_slots && (s > 0u);
        }
        banz_wave_mme::StaticOp9WaveBuildOpts opts{};
        opts.abi_version          = abi;
        opts.ctrl_core_addr       = 0x41004000u;
        opts.wave_epoch           = epoch;
        opts.fallback_b_va        = fallback_b;
        opts.wait_sob_on_slot0    = true;
        opts.inter_eb_non_last    = true;
        opts.emit_yield_swtc_last = true;
        opts.omit_qman_delay      = true;

        std::vector<uint8_t> img;
        banz_wave_mme::StaticOp9WaveImageMeta meta{};
        std::string err;
        const bool ok = banz_wave_mme::build_static_op9_wave_image(res.tmpl, sbufs, opts, img, meta, &err);
        if (!ok) {
            std::fprintf(stderr, "  build_static_op9_wave_image(%s) err: %s\n", label, err.c_str());
        }
        check(ok, label);
        check(meta.single_static == expect_single_static, "out_meta.single_static exact");
        check(meta.single_static == (meta.eng_offset_chunks == 1u), "single_static == (stat_chunks == 1)");
        check(meta.op9_cmds_per_eng == num_slots, "op9_cmds_per_eng == num_slots");
        check(banz_wave_mme::verify_static_op9_wave_image(img, meta, sbufs, opts, &err),
              "verify_static_op9_wave_image passes byte-for-byte");

        // Negative tests on first case: verifier MUST reject corrupted Dynamic NOP, injected SWTC, bad single_static.
        if (num_slots == 8u && abi == banz_wave_mme::WaveOp9AbiVersion::kV3FwV1_1) {
            auto bad_meta = meta;
            bad_meta.single_static = !meta.single_static;
            check(!banz_wave_mme::verify_static_op9_wave_image(img, bad_meta, sbufs, opts, &err),
                  "verifier rejects wrong single_static flag");

            auto bad_dyn = img;
            ge::EngCmdNop bad_nop{};
            std::memcpy(&bad_nop, bad_dyn.data() + 4u, sizeof(bad_nop));
            bad_nop.yield = 1u;
            std::memcpy(bad_dyn.data() + 4u, &bad_nop, sizeof(bad_nop));
            check(!banz_wave_mme::verify_static_op9_wave_image(bad_dyn, meta, sbufs, opts, &err),
                  "verifier rejects Dynamic NOP yield=1");

            // Corrupt slot 0 op9 to have SWTC=1 mid-wave!
            auto bad_swtc = img;
            const size_t slot0_op9_off = meta.stat_off + 4u + sizeof(ge::EngCmdStaticDescV2);
            uint32_t w0 = read_u32(bad_swtc.data() + slot0_op9_off);
            w0 |= banz_wave_mme::kBanzMoeW0SwtcBit;
            std::memcpy(bad_swtc.data() + slot0_op9_off, &w0, sizeof(w0));
            check(!banz_wave_mme::verify_static_op9_wave_image(bad_swtc, meta, sbufs, opts, &err),
                  "verifier rejects mid-wave SWTC=1 on slot 0 op9");

            // Corrupt slot 0 STATIC_DESC_V2 payload to overwrite 0xB008 reg offset with forbidden 0xB004!
            auto bad_b004 = img;
            ge::EngCmdStaticDescV2 sd0{};
            std::memcpy(&sd0, bad_b004.data() + meta.stat_off + 4u, sizeof(sd0));
            uint32_t qw1 = read_u32(bad_b004.data() + sd0.addr_offset + 4u);
            qw1 = (qw1 & ~(0xFFFFu << 8)) | (static_cast<uint32_t>(ge::kRegMmeCtrlLoCmd) << 8);
            std::memcpy(bad_b004.data() + sd0.addr_offset + 4u, &qw1, sizeof(qw1));
            check(!banz_wave_mme::verify_static_op9_wave_image(bad_b004, meta, sbufs, opts, &err),
                  "verifier rejects forbidden 0xB004 write inside STATIC_DESC_V2");
        }
    };

    run_static_op9_case("Static op9 U=8 ABI v4 epoch=0xB4 skip-B",  8u, banz_wave_mme::WaveOp9AbiVersion::kV4FwV1_2, 0xB4u, 0ULL,             false, true);
    run_static_op9_case("Static op9 U=8 ABI v3 epoch=0xA7 skip-B",  8u, banz_wave_mme::WaveOp9AbiVersion::kV3FwV1_1, 0xA7u, 0ULL,             false, true);
    run_static_op9_case("Static op9 U=8 ABI v2 epoch=0 RMW",        8u, banz_wave_mme::WaveOp9AbiVersion::kV2FwV1,   0x00u, 0x100080000000ULL, true,  true);
    run_static_op9_case("Static op9 U=32 ABI v3 multi-chunk",      32u, banz_wave_mme::WaveOp9AbiVersion::kV3FwV1_1, 0x3Cu, 0ULL,             false, false);
    run_static_op9_case("Static op9 U=64 ABI v3 multi-chunk RMW",  64u, banz_wave_mme::WaveOp9AbiVersion::kV3FwV1_1, 0xF1u, 0x100090000000ULL, true,  false);

    // Reject non-zero wave_epoch under ABI v2.
    {
        std::vector<banz_wave_mme::WaveMmeSlotBuffers> sbufs(4u);
        for (uint32_t s = 0u; s < 4u; ++s) {
            sbufs[s].addr_a = 0x100010000000ULL + s * 0x10000ULL;
            sbufs[s].addr_c = 0x100020000000ULL + s * 0x10000ULL;
        }
        banz_wave_mme::StaticOp9WaveBuildOpts bad_v2{};
        bad_v2.abi_version    = banz_wave_mme::WaveOp9AbiVersion::kV2FwV1;
        bad_v2.ctrl_core_addr = 0x41004000u;
        bad_v2.wave_epoch     = 7u; // Forbidden in ABI v2!
        std::vector<uint8_t> tmp_img;
        banz_wave_mme::StaticOp9WaveImageMeta tmp_meta{};
        std::string err;
        check(!banz_wave_mme::build_static_op9_wave_image(res.tmpl, sbufs, bad_v2, tmp_img, tmp_meta, &err),
              "build_static_op9_wave_image rejects non-zero wave_epoch under ABI v2");
    }
}

// Test 11: Full 40-layer synthetic `PreparedChain` with `ChainOpKind::kWaveMmeOp9` confirming
// `outer_bar == 1`, `fences == 0`, `pchains == 1`, `ccb_bytes == 256`, monotonically tracked
// `sm=1` SOB targets, TPC SOB slot rollover handling, and fail-closed verification.
void test_prepared_chain_40l_wave_mme_op9() {
    std::printf("[TEST 11] PreparedChain 40L synthetic chain with ChainOpKind::kWaveMmeOp9 (outer_bar=1, fences=0, 256B CCB)...\n");

    std::string err;
    constexpr uint32_t kNumLayers  = 40u;
    constexpr uint32_t kNumExperts = 256u;
    constexpr uint32_t kTopK       = 8u;
    constexpr uint32_t kTokens     = 1u;
    constexpr uint32_t kWaveSlots  = kTopK * kTokens;

    // 1) Synthesize real MME descriptors for dense QKV, MoE gate_up, and MoE down.
    auto res_qkv = ge::compile_gaudi2_mme_descriptor(
        ge::MmeShapeKey{8u, 2048u, 2048u, ge::MmeDType::FP8_143, 0u, 0u, ge::MmeDType::BF16, 1u});
    auto res_gu  = ge::compile_gaudi2_mme_descriptor(
        ge::MmeShapeKey{8u, 2048u, 1024u, ge::MmeDType::FP8_143, 0u, 0u, ge::MmeDType::BF16, 1u});
    auto res_dn  = ge::compile_gaudi2_mme_descriptor(
        ge::MmeShapeKey{8u,  512u, 2048u, ge::MmeDType::FP8_143, 0u, 0u, ge::MmeDType::BF16, 1u});
    check(res_qkv.ok && res_gu.ok && res_dn.ok, "synthesize QKV/GU/DN Gaudi 2 MME descriptors");

    // 2) Initialize 40L WaveOp9CtrlArena (ABI v3, SM1 SOB 2554..2559).
    banz_wave_mme::WaveOp9ArenaConfig acfg{};
    acfg.num_layers           = kNumLayers;
    acfg.num_experts          = kNumExperts;
    acfg.top_k                = kTopK;
    acfg.max_tokens           = kTokens;
    acfg.waves_per_layer      = 2u;
    acfg.abi_version          = banz_wave_mme::WaveOp9AbiVersion::kV3FwV1_1;
    acfg.arena_base_core_addr = 0x41000000u;
    acfg.arena_base_dev_va    = 0x100041000000ULL;

    banz_wave_mme::WaveOp9CtrlArena arena;
    check(arena.init(acfg, &err), "init 40L Qwen4 WaveOp9CtrlArena");
    for (uint32_t l = 0u; l < kNumLayers; ++l) {
        for (uint32_t w = 0u; w < 2u; ++w) {
            banz_wave_mme::PinnedExpertAddrTable tbl{};
            const uint64_t base_va = 0x100080000000ULL + (static_cast<uint64_t>(l) * 2ULL + w) * (1ULL << 29);
            const uint64_t stride  = (w == 0u) ? (2ULL << 20) : (1ULL << 20);
            check(banz_wave_mme::build_pinned_expert_table(base_va, stride, kNumExperts, tbl, &err) &&
                  arena.set_layer_expert_table(l, w, tbl, 0, 0, 0u, &err),
                  "populate 40L expert table");
        }
    }

    // 3) Build 40-layer synthetic ChainOpSpec vector:
    //    Per layer L: normal MME (QKV) -> TPC (router) -> TPC (gather_f8) -> kWaveMmeOp9 (GU)
    //                 -> TPC (gu_scale+swiglu) -> kWaveMmeOp9 (DN) -> TPC (dn_scale+scatter)
    //    Plus tail TPC (final norm/sampler).
    auto make_synth_tpc = [](uint64_t kern_va, uint64_t in_va, uint64_t out_va, uint32_t n_boxes,
                             ge::ChainBarrierMode wait_mode) {
        ge::ChainOpSpec op{};
        op.engine_group          = ge::kScalGroupTpc;
        op.kind                  = ge::ChainOpKind::kNormal;
        op.wait_before           = wait_mode;
        op.signal_after          = true;
        op.tpc.kernel_text_hbm_va = kern_va;
        op.tpc.tensors           = {
            ge::make_tpc_tensor_2d(in_va,  ge::kTpcDtBf16, 2048u, 1u),
            ge::make_tpc_tensor_2d(out_va, ge::kTpcDtBf16, 2048u, 1u),
        };
        op.tpc.grid_size[0] = n_boxes;
        op.tpc.box_size[0]  = 1u;
        return op;
    };

    std::vector<ge::WaveMmeOp9ChainSpec> wave_specs(kNumLayers * 2u);
    std::vector<ge::ChainOpSpec> ops;
    ops.reserve(kNumLayers * 7u + 1u);

    for (uint32_t l = 0u; l < kNumLayers; ++l) {
        // Normal dense MME (QKV)
        ge::ChainOpSpec qkv{};
        qkv.engine_group = ge::kScalGroupMme;
        qkv.kind         = ge::ChainOpKind::kNormal;
        qkv.wait_before  = (l == 0u) ? ge::ChainBarrierMode::kNone : ge::ChainBarrierMode::kWaitTpc;
        qkv.signal_after = true;
        qkv.mme_tmpl     = &res_qkv.tmpl;
        qkv.mme_addr_a   = 0x100001000000ULL;
        qkv.mme_addr_b   = 0x100002000000ULL + static_cast<uint64_t>(l) * 0x400000ULL;
        qkv.mme_addr_c   = 0x100003000000ULL;
        ops.push_back(qkv);

        // Router (1 TPC writing per-layer s_topk_ids_shared[L]) + Gather (8 TPCs)
        ops.push_back(make_synth_tpc(0x100000100000ULL, 0x100003000000ULL, arena.topk_ids_dev_va(l, 0u),
                                     1u, ge::ChainBarrierMode::kWaitMme));
        ops.push_back(make_synth_tpc(0x100000110000ULL, arena.topk_ids_dev_va(l, 0u), 0x100004000000ULL,
                                     8u, ge::ChainBarrierMode::kWaitTpc));

        // GU Wave MME via `ChainOpKind::kWaveMmeOp9` (waits on sm=1 TPC SOB directly in MME ARC!)
        auto& gu_spec = wave_specs[l * 2u + 0u];
        gu_spec.mme_tmpl       = &res_gu.tmpl;
        gu_spec.fallback_b_va  = 0ULL; // Skip 0xB020/0xB024!
        gu_spec.ctrl_core_addr = arena.ctrl_core_addr(l, 0u);
        gu_spec.wave_epoch     = arena.wave_epoch(l, 0u);
        gu_spec.abi_version    = 3u;
        gu_spec.patch_ctrl_sob = arena.make_sob_patch_callback(l, 0u);
        gu_spec.slot_bufs.resize(kWaveSlots);
        for (uint32_t s = 0u; s < kWaveSlots; ++s) {
            gu_spec.slot_bufs[s].addr_a = 0x100004000000ULL + static_cast<uint64_t>(s) * 0x4000ULL;
            gu_spec.slot_bufs[s].addr_c = 0x100005000000ULL + static_cast<uint64_t>(s) * 0x4000ULL;
        }
        ge::ChainOpSpec gu_op{};
        gu_op.engine_group = ge::kScalGroupMme;
        gu_op.kind         = ge::ChainOpKind::kWaveMmeOp9;
        gu_op.wait_before  = ge::ChainBarrierMode::kWaitTpc;
        gu_op.signal_after = true;
        gu_op.wave_op9     = &gu_spec;
        ops.push_back(gu_op);

        // Mid-MoE TPC (gu_scale + swiglu, 16 TPCs waiting on GU MME SOB!)
        ops.push_back(make_synth_tpc(0x100000120000ULL, 0x100005000000ULL, 0x100006000000ULL,
                                     16u, ge::ChainBarrierMode::kWaitMme));

        // DN Wave MME via `ChainOpKind::kWaveMmeOp9`
        auto& dn_spec = wave_specs[l * 2u + 1u];
        dn_spec.mme_tmpl       = &res_dn.tmpl;
        dn_spec.fallback_b_va  = 0ULL;
        dn_spec.ctrl_core_addr = arena.ctrl_core_addr(l, 1u);
        dn_spec.wave_epoch     = arena.wave_epoch(l, 1u);
        dn_spec.abi_version    = 3u;
        dn_spec.patch_ctrl_sob = arena.make_sob_patch_callback(l, 1u);
        dn_spec.slot_bufs.resize(kWaveSlots);
        for (uint32_t s = 0u; s < kWaveSlots; ++s) {
            dn_spec.slot_bufs[s].addr_a = 0x100006000000ULL + static_cast<uint64_t>(s) * 0x2000ULL;
            dn_spec.slot_bufs[s].addr_c = 0x100007000000ULL + static_cast<uint64_t>(s) * 0x4000ULL;
        }
        ge::ChainOpSpec dn_op{};
        dn_op.engine_group = ge::kScalGroupMme;
        dn_op.kind         = ge::ChainOpKind::kWaveMmeOp9;
        dn_op.wait_before  = ge::ChainBarrierMode::kWaitTpc;
        dn_op.signal_after = true;
        dn_op.wave_op9     = &dn_spec;
        ops.push_back(dn_op);

        // Post-MoE TPC (dn_scale + scatter, 16 TPCs waiting on DN MME SOB!)
        ops.push_back(make_synth_tpc(0x100000130000ULL, 0x100007000000ULL, 0x100001000000ULL,
                                     16u, ge::ChainBarrierMode::kWaitMme));
    }
    // Final tail TPC (sampler)
    ops.push_back(make_synth_tpc(0x100000140000ULL, 0x100001000000ULL, 0x100008000000ULL,
                                 1u, ge::ChainBarrierMode::kWaitTpc));

    // 4) Compile the entire 40-layer chain via production `ge::compile_chain_images`!
    ge::ChainSyncConfig sync_cfg{}; // Default SM1 (`dcore=1`, SOBs 2554..2559, 24 TPC, 2 MME)
    ge::ChainBuildOptions build_opts{};
    build_opts.in_chain_sob_reset = true;

    ge::CompiledChainImages compiled{};
    const bool ok_compile = ge::compile_chain_images(ops, sync_cfg, build_opts, compiled, &err);
    if (!ok_compile) {
        std::fprintf(stderr, "  compile_chain_images 40L err: %s\n", err.c_str());
    }
    check(ok_compile, "compile_chain_images succeeds for full 40L synthetic chain with 80 kWaveMmeOp9 waves");
    check(compiled.op_count == kNumLayers * 7u + 1u, "40L total op_count == 281");
    check(compiled.wave_op9_count == 80u, "40L wave_op9_count == 80 (40 GU + 40 DN)");
    check(compiled.mme_op_count == 120u, "40L mme_op_count == 120 (40 QKV + 80 op9)");
    check(compiled.tpc_op_count == 161u, "40L tpc_op_count == 161");
    check(compiled.wave_op9_bindings.size() == 80u, "80 compiled op9 SOB bindings recorded");
    check(compiled.tpc_sob_rollovers == 0u, "40L fits inside single SM1 TPC SOB (no rollover needed)");

    // Verify exact monotonic sm=1 TPC SOB targets stamped into WaveOp9CtrlArena!
    // Per layer TPC increments: router(1) + gather(8) = 9 before GU; swiglu(16) before DN; scatter(16) after DN = 41/layer!
    bool sob_mono_ok = true;
    uint16_t prev_tgt = 0u;
    for (uint32_t l = 0u; l < kNumLayers; ++l) {
        const uint16_t exp_gu = static_cast<uint16_t>(l * 41u + 9u);
        const uint16_t exp_dn = static_cast<uint16_t>(l * 41u + 25u);
        const auto& b_gu = compiled.wave_op9_bindings[l * 2u + 0u];
        const auto& b_dn = compiled.wave_op9_bindings[l * 2u + 1u];
        const auto& c_gu = arena.ctrl_v3(l, 0u);
        const auto& c_dn = arena.ctrl_v3(l, 1u);
        if (!b_gu.wait_sob || b_gu.sob_dcore != 1u || b_gu.sob_id != 2554u || b_gu.sob_target != exp_gu ||
            c_gu.wait_sob != 1u || c_gu.sob_dcore != 1u || c_gu.sob_id != 2554u || c_gu.sob_target != exp_gu ||
            b_gu.sob_target <= prev_tgt) {
            sob_mono_ok = false;
        }
        prev_tgt = b_gu.sob_target;
        if (!b_dn.wait_sob || b_dn.sob_dcore != 1u || b_dn.sob_id != 2554u || b_dn.sob_target != exp_dn ||
            c_dn.wait_sob != 1u || c_dn.sob_dcore != 1u || c_dn.sob_id != 2554u || c_dn.sob_target != exp_dn ||
            b_dn.sob_target <= prev_tgt) {
            sob_mono_ok = false;
        }
        prev_tgt = b_dn.sob_target;
    }
    check(sob_mono_ok, "all 80 op9 SM1 SOB targets strictly monotonic (9, 25, 50, 66, ..., 1624) & stamped into arena");
    check(arena.validate_all(&err), "40L WaveOp9CtrlArena passes validate_all() after PreparedChain stamping");

    // 5) Construct PreparedChain handle and build its SINGLE Compute Scheduler CCB -> verify 256 B, outer_bar=1, fences=0!
    ge::PreparedChain pchain{};
    pchain.tpc_exec_dev_va    = 0x100050000000ULL;
    pchain.tpc_dyn_core_addr  = 0x50000000u;
    pchain.tpc_stat_chunks    = compiled.tpc_stat_chunks;
    pchain.tpc_eng_off_chunks = compiled.tpc_eng_off_chunks;
    pchain.tpc_image_bytes    = static_cast<uint32_t>(compiled.tpc_img.size());
    pchain.tpc_single_static  = compiled.tpc_single_static;
    pchain.mme_exec_dev_va    = 0x100060000000ULL;
    pchain.mme_dyn_core_addr  = 0x60000000u;
    pchain.mme_stat_chunks    = compiled.mme_stat_chunks;
    pchain.mme_eng_off_chunks = compiled.mme_eng_off_chunks;
    pchain.mme_image_bytes    = static_cast<uint32_t>(compiled.mme_img.size());
    pchain.mme_single_static  = compiled.mme_single_static;
    pchain.op_count           = compiled.op_count;
    pchain.tpc_op_count       = compiled.tpc_op_count;
    pchain.mme_op_count       = compiled.mme_op_count;
    pchain.wave_op9_count     = compiled.wave_op9_count;
    pchain.barrier_count      = compiled.barrier_count;
    pchain.in_chain_sob_reset = compiled.in_chain_sob_reset;
    pchain.used_sobs          = compiled.used_sobs;

    ge::CommandStreamBuilder ccb;
    check(ge::build_prepared_chain_single_ccb(pchain, /*cg_index=*/0u, /*target_all=*/36u, 256u, ccb, &err),
          "build_prepared_chain_single_ccb succeeds for 40L kWaveMmeOp9 chain");

    // Decode the 256B CCB packet-by-packet to PROVE outer_bar==1, fences==0, pchains==1, ccb_bytes==256!
    const auto& ccb_bytes = ccb.bytes();
    uint32_t alloc_bars = 0u, disp_bars = 0u, fences = 0u, tpc_disps = 0u, mme_disps = 0u, upd_bases = 0u;
    size_t pos = 0u;
    bool ccb_decode_ok = true;
    while (pos < ccb_bytes.size()) {
        const uint32_t w0 = read_u32(ccb_bytes.data() + pos);
        const uint32_t op = w0 & 0x1Fu;
        if (op == ge::kOpAllocBarrierV2) {
            ++alloc_bars;
            pos += sizeof(ge::SchedCmdAllocBarrierV2);
        } else if (op == ge::kOpDispatchBarrier) {
            ++disp_bars;
            pos += sizeof(ge::SchedCmdDispatchBarrier);
        } else if (op == ge::kOpUpdateRecipeBaseV2) {
            ge::SchedCmdUpdateRecipeBaseV2Hdr h{};
            std::memcpy(&h, ccb_bytes.data() + pos, sizeof(h));
            ++upd_bases;
            pos += sizeof(h) + static_cast<size_t>(h.num_recipe_addrs) * sizeof(uint64_t);
        } else if (op == ge::kOpDispatchComputeEcbListV3) {
            ge::SchedCmdDispatchComputeEcbV3 d{};
            std::memcpy(&d, ccb_bytes.data() + pos, sizeof(d));
            if (d.engine_group_type == ge::kScalGroupTpc) ++tpc_disps;
            else if (d.engine_group_type == ge::kScalGroupMme) ++mme_disps;
            else ccb_decode_ok = false;
            pos += sizeof(d);
        } else if (op == ge::kOpFenceWait) {
            ++fences;
            pos += sizeof(ge::SchedCmdFenceWait);
        } else if (op == ge::kOpNop) {
            ge::SchedCmdNop n{};
            std::memcpy(&n, ccb_bytes.data() + pos, sizeof(n));
            pos += static_cast<size_t>(n.padding_count + 1u) * 4u;
        } else {
            ccb_decode_ok = false;
            break;
        }
    }
    check(ccb_decode_ok && pos == ccb_bytes.size(), "40L PreparedChain CCB decodes cleanly");
    check(ccb_bytes.size() == 256u, "40L PreparedChain ccb_bytes == 256 B");
    check(alloc_bars == 1u && disp_bars == 1u, "40L PreparedChain outer_bar == 1");
    check(fences == 0u, "40L PreparedChain fences == 0");
    check(tpc_disps == 1u && mme_disps == 1u && upd_bases == 2u, "40L PreparedChain pchains == 1 (1 TPC + 1 MME)");

    // 6) Stress-test safe drained TPC SOB rollover (> 32,700 TPC SOB increments):
    //    Paces slot 0 in < 0x4000 strides (14400 -> 28800 -> 32688) and causally retires each op9
    //    with a kWaitMme TPC barrier before the next batch so neither under-run (P1-3) nor overrun
    //    (P1-4) violates the 15-bit half-ring predicate; confirms op9 switches from tpc_sobs[0] (2554)
    //    to tpc_sobs[1] (2555) cleanly!
    {
        ge::WaveMmeOp9ChainSpec roll_w{};
        roll_w.mme_tmpl       = &res_gu.tmpl;
        roll_w.ctrl_core_addr = 0x41008000u;
        roll_w.wave_epoch     = 0x55u;
        roll_w.abi_version    = 3u;
        roll_w.slot_bufs.resize(4u);
        for (uint32_t s = 0u; s < 4u; ++s) {
            roll_w.slot_bufs[s].addr_a = 0x100004000000ULL + s * 0x4000ULL;
            roll_w.slot_bufs[s].addr_c = 0x100005000000ULL + s * 0x4000ULL;
        }
        ge::ChainOpSpec rw_op{};
        rw_op.engine_group = ge::kScalGroupMme;
        rw_op.kind         = ge::ChainOpKind::kWaveMmeOp9;
        rw_op.wait_before  = ge::ChainBarrierMode::kWaitTpc;
        rw_op.signal_after = true;
        rw_op.wave_op9     = &roll_w;

        // 600*24=14400 -> op9 -> (kWaitMme) +600*24=28800 -> op9 -> (kWaitMme) +162*24=32688 -> op9 -> (kWaitMme) +1*24 rolls to slot 1 (24) -> op9!
        std::vector<ge::ChainOpSpec> roll_ops;
        roll_ops.reserve(1370u);
        const uint32_t batch_counts[4] = {600u, 600u, 162u, 1u};
        for (uint32_t bi = 0u; bi < 4u; ++bi) {
            for (uint32_t i = 0u; i < batch_counts[bi]; ++i) {
                const auto wait_mode = (bi > 0u && i == 0u) ? ge::ChainBarrierMode::kWaitMme
                                                            : ge::ChainBarrierMode::kNone;
                roll_ops.push_back(make_synth_tpc(0x100000100000ULL, 0x100001000000ULL, 0x100002000000ULL,
                                                  24u, wait_mode));
            }
            roll_ops.push_back(rw_op);
        }

        ge::CompiledChainImages roll_comp{};
        check(ge::compile_chain_images(roll_ops, sync_cfg, build_opts, roll_comp, &err),
              "compile_chain_images handles safely-drained >32700 TPC SOB rollover with kWaveMmeOp9");
        check(roll_comp.tpc_sob_rollovers == 1u && roll_comp.wave_op9_bindings.size() == 4u,
              "recorded exact 1 TPC SOB rollover across 4 paced op9 waves");
        check(roll_comp.wave_op9_bindings[0].sob_id == 2554u && roll_comp.wave_op9_bindings[0].sob_target == 14400u &&
              roll_comp.wave_op9_bindings[1].sob_id == 2554u && roll_comp.wave_op9_bindings[1].sob_target == 28800u &&
              roll_comp.wave_op9_bindings[2].sob_id == 2554u && roll_comp.wave_op9_bindings[2].sob_target == 32688u &&
              roll_comp.wave_op9_bindings[3].sob_id == 2555u && roll_comp.wave_op9_bindings[3].sob_target == 24u,
              "paced op9 waves drain slot 0 (14400->28800->32688) then cleanly target rolled-over SM1 SOB 2555 target 24");
    }

    // 7) Fail-closed engine checks: ABI v2 sob_id > 1023 rejected, ABI v2 sob_id <= 1023 accepted,
    //    injected mid-chain op9 SWTC=1 rejected by verify_chain_mme_op9_ecb_image!
    {
        ge::WaveMmeOp9ChainSpec v2_spec = wave_specs[0];
        v2_spec.abi_version    = 2u;
        v2_spec.wave_epoch     = 0u;
        v2_spec.patch_ctrl_sob = {};
        ge::ChainOpSpec t0 = make_synth_tpc(0x100000100000ULL, 0x100001000000ULL, 0x100002000000ULL,
                                            8u, ge::ChainBarrierMode::kNone);
        ge::ChainOpSpec m0{};
        m0.engine_group = ge::kScalGroupMme;
        m0.kind         = ge::ChainOpKind::kWaveMmeOp9;
        m0.wait_before  = ge::ChainBarrierMode::kWaitTpc;
        m0.signal_after = true;
        m0.wave_op9     = &v2_spec;

        ge::CompiledChainImages tmp_c{};
        check(!ge::compile_chain_images({t0, m0}, sync_cfg, build_opts, tmp_c, &err),
              "compile_chain_images ABI v2 rejects SM1 sob_id=2554 (> 1023)");

        ge::ChainSyncConfig v2_sync = sync_cfg;
        v2_sync.tpc_sobs[0] = 512u;
        v2_sync.tpc_sobs[1] = 513u;
        v2_sync.tpc_sobs[2] = 514u;
        v2_sync.tpc_sobs[3] = 515u;
        v2_sync.mme_sobs[0] = 516u;
        v2_sync.mme_sobs[1] = 517u;
        check(ge::compile_chain_images({t0, m0}, v2_sync, build_opts, tmp_c, &err),
              "compile_chain_images ABI v2 accepts sob_id=512 (<= 1023)");

        // Corrupt an op9 inside compiled 40L mme_img to have SWTC=1 -> verifier MUST reject!
        auto bad_mme = compiled.mme_img;
        const size_t eng0_base = static_cast<size_t>(compiled.mme_stat_chunks) * ge::kEcbChunkBytes;
        const size_t eng0_end  = eng0_base + static_cast<size_t>(compiled.mme_eng_off_chunks) * ge::kEcbChunkBytes;
        bool patched_one_op9 = false;
        size_t p = eng0_base + 4u;
        while (p < eng0_end) {
            const uint32_t w = read_u32(bad_mme.data() + p);
            const uint32_t op = w & 0xFu;
            if (op == ge::kEcbNop) {
                ge::EngCmdNop n{};
                std::memcpy(&n, bad_mme.data() + p, sizeof(n));
                p += 4u + static_cast<size_t>(n.padding) * 4u;
            } else if (op == ge::kEcbStaticDescV2) {
                p += sizeof(ge::EngCmdStaticDescV2);
            } else if (op == ge::kEcbCmdBanzMoeExec) {
                const uint32_t bad_w = w | ge::kBanzMoeW0SwtcBit;
                std::memcpy(bad_mme.data() + p, &bad_w, sizeof(bad_w));
                patched_one_op9 = true;
                break;
            } else {
                break;
            }
        }
        check(patched_one_op9 &&
              !ge::verify_chain_mme_op9_ecb_image(bad_mme, compiled.mme_stat_chunks,
                                                  compiled.mme_eng_off_chunks, 2u, 640u, 3u, &err),
              "verify_chain_mme_op9_ecb_image rejects injected mid-chain op9 SWTC=1");

        // Verify ABI v4 (`fw_v1.2`) compiles cleanly through compile_chain_images & verify_chain_mme_op9_ecb_image!
        ge::WaveMmeOp9ChainSpec v4_spec = wave_specs[0];
        v4_spec.abi_version    = 4u;
        v4_spec.wave_epoch     = 0x77u;
        v4_spec.patch_ctrl_sob = {};
        ge::ChainOpSpec m4 = m0;
        m4.wave_op9 = &v4_spec;
        check(ge::compile_chain_images({t0, m4}, sync_cfg, build_opts, tmp_c, &err) &&
              tmp_c.wave_op9_bindings.size() == 1u &&
              tmp_c.wave_op9_bindings[0].abi_version == 4u &&
              ge::verify_chain_mme_op9_ecb_image(tmp_c.mme_img, tmp_c.mme_stat_chunks,
                                                 tmp_c.mme_eng_off_chunks, 2u, kWaveSlots, 4u, &err),
              "compile_chain_images + verify_chain_mme_op9_ecb_image PASS for ABI v4 (fw_v1.2)");
    }

    std::printf("  [40L PreparedChain+op9] outer_bar=%u, fences=%u, ccb=%zu B, mme_img=%zu B (eng_chunks=%u), tpc_img=%zu B, op9_waves=%u\n",
                alloc_bars, fences, ccb_bytes.size(),
                compiled.mme_img.size(), static_cast<unsigned>(compiled.mme_eng_off_chunks),
                compiled.tpc_img.size(), compiled.wave_op9_count);
}

// Test 12: internal W19_CHAIN_OP9 Audit P1-1, P1-2, P1-3, P1-4 (+ P2-1/P2-2/P2-5) regression suite.
void test_prepared_chain_op9_p1_regressions() {
    std::printf("[TEST 12] internal P1-1..P1-4 regression tests (arc_waited, multi-SOB rollover, half-ring under/overrun & QMAN fence)...\n");

    std::string err;
    auto res_sh = ge::compile_gaudi2_mme_descriptor(
        ge::MmeShapeKey{8u, 2048u, 2048u, ge::MmeDType::FP8_143, 0u, 0u, ge::MmeDType::BF16, 1u});
    auto res_gu = ge::compile_gaudi2_mme_descriptor(
        ge::MmeShapeKey{8u, 2048u, 1024u, ge::MmeDType::FP8_143, 0u, 0u, ge::MmeDType::BF16, 1u});
    check(res_sh.ok && res_gu.ok, "P1-regress: synthesize normal MME & op9 MME descriptors");

    auto make_tpc = [](uint32_t n_boxes, ge::ChainBarrierMode wait_mode = ge::ChainBarrierMode::kNone) {
        ge::ChainOpSpec op{};
        op.engine_group           = ge::kScalGroupTpc;
        op.kind                   = ge::ChainOpKind::kNormal;
        op.wait_before            = wait_mode;
        op.signal_after           = true;
        op.tpc.kernel_text_hbm_va = 0x100000100000ULL;
        op.tpc.tensors            = {
            ge::make_tpc_tensor_2d(0x100001000000ULL, ge::kTpcDtBf16, 2048u, 1u),
            ge::make_tpc_tensor_2d(0x100002000000ULL, ge::kTpcDtBf16, 2048u, 1u),
        };
        op.tpc.grid_size[0] = n_boxes;
        op.tpc.box_size[0]  = 1u;
        return op;
    };

    auto make_op9_spec = [&](uint32_t ctrl_ca, uint32_t num_slots, uint8_t abi_ver,
                             ge::WaveOp9SobPatchFn cb = {}) {
        ge::WaveMmeOp9ChainSpec sp{};
        sp.mme_tmpl       = &res_gu.tmpl;
        sp.ctrl_core_addr = ctrl_ca;
        sp.wave_epoch     = (abi_ver == 2u) ? 0u : 0x33u;
        sp.abi_version    = abi_ver;
        sp.patch_ctrl_sob = std::move(cb);
        sp.slot_bufs.resize(num_slots);
        for (uint32_t s = 0u; s < num_slots; ++s) {
            sp.slot_bufs[s].addr_a = 0x100004000000ULL + static_cast<uint64_t>(s) * 0x4000ULL;
            sp.slot_bufs[s].addr_c = 0x100005000000ULL + static_cast<uint64_t>(s) * 0x4000ULL;
        }
        return sp;
    };

    auto make_op9_op = [](const ge::WaveMmeOp9ChainSpec* sp,
                          ge::ChainBarrierMode wait_mode = ge::ChainBarrierMode::kWaitTpc) {
        ge::ChainOpSpec op{};
        op.engine_group = ge::kScalGroupMme;
        op.kind         = ge::ChainOpKind::kWaveMmeOp9;
        op.wait_before  = wait_mode;
        op.signal_after = true;
        op.wave_op9     = sp;
        return op;
    };

    const ge::ChainSyncConfig sync_cfg{};
    ge::ChainBuildOptions build_opts{};
    build_opts.in_chain_sob_reset = true;

    // -------------------------------------------------------------------------
    // Regression P1-1: router (TPC) -> sh_gate_up (kNormal MME, kWaitAll) -> op9 (kWaveMmeOp9, kWaitTpc)
    // Normal MME QMAN-fences slot 0 (advancing mme_waited), but Engine ARC has NOT waited yet!
    // op9 MUST still emit wait_sob=1 targeting router's TPC SOB (both in ctrl block and ECB word0).
    // -------------------------------------------------------------------------
    {
        banz_wave_mme::WaveOp9ArenaConfig acfg{};
        acfg.num_layers           = 1u;
        acfg.num_experts          = 64u;
        acfg.top_k                = 4u;
        acfg.max_tokens           = 1u;
        acfg.waves_per_layer      = 1u;
        acfg.abi_version          = banz_wave_mme::WaveOp9AbiVersion::kV3FwV1_1;
        acfg.arena_base_core_addr = 0x41000000u;
        acfg.arena_base_dev_va    = 0x100041000000ULL;
        banz_wave_mme::WaveOp9CtrlArena arena;
        check(arena.init(acfg, &err), "P1-1: init arena");
        banz_wave_mme::PinnedExpertAddrTable tbl{};
        check(banz_wave_mme::build_pinned_expert_table(0x100080000000ULL, 1ULL << 20, 64u, tbl, &err) &&
              arena.set_layer_expert_table(0u, 0u, tbl, 0, 0, 0u, &err),
              "P1-1: populate expert table");

        ge::ChainOpSpec router = make_tpc(5u, ge::ChainBarrierMode::kNone);
        ge::ChainOpSpec sh_gate_up{};
        sh_gate_up.engine_group = ge::kScalGroupMme;
        sh_gate_up.kind         = ge::ChainOpKind::kNormal;
        sh_gate_up.wait_before  = ge::ChainBarrierMode::kWaitAll;
        sh_gate_up.signal_after = true;
        sh_gate_up.mme_tmpl     = &res_sh.tmpl;
        sh_gate_up.mme_addr_a   = 0x100001000000ULL;
        sh_gate_up.mme_addr_b   = 0x100002000000ULL;
        sh_gate_up.mme_addr_c   = 0x100003000000ULL;

        auto gu_spec = make_op9_spec(arena.ctrl_core_addr(0u, 0u), 4u, 3u, arena.make_sob_patch_callback(0u, 0u));
        gu_spec.wave_epoch = arena.wave_epoch(0u, 0u);
        ge::ChainOpSpec gu_op = make_op9_op(&gu_spec, ge::ChainBarrierMode::kWaitTpc);

        ge::CompiledChainImages comp{};
        check(ge::compile_chain_images({router, sh_gate_up, gu_op}, sync_cfg, build_opts, comp, &err),
              "P1-1: router -> normal MME (sh_gate_up) -> op9 compiles cleanly");
        check(comp.wave_op9_bindings.size() == 1u &&
              comp.wave_op9_bindings[0].wait_sob &&
              comp.wave_op9_bindings[0].sob_dcore == 1u &&
              comp.wave_op9_bindings[0].sob_id == 2554u &&
              comp.wave_op9_bindings[0].sob_target == 5u,
              "P1-1: op9 binding retains wait_sob=1 with sob_target == router_tpc_target (5) after normal MME");
        const auto& c = arena.ctrl_v3(0u, 0u);
        check(c.wait_sob == 1u && c.sob_dcore == 1u && c.sob_id == 2554u && c.sob_target == 5u,
              "P1-1: ctrl block stamped with wait_sob=1, sob_id=2554, sob_target=5");

        // Verify op9 slot-0 word0 carries kBanzMoeW0WaitSobBit on BOTH MME engines (0 and 1).
        bool ecb_wait_sob_ok = true;
        for (uint32_t e = 0u; e < 2u; ++e) {
            const size_t base = (static_cast<size_t>(comp.mme_stat_chunks) +
                                 static_cast<size_t>(e) * comp.mme_eng_off_chunks) * ge::kEcbChunkBytes;
            const size_t end  = base + static_cast<size_t>(comp.mme_eng_off_chunks) * ge::kEcbChunkBytes;
            uint32_t op9_idx = 0u;
            size_t p = base + 4u;
            while (p < end) {
                const uint32_t w = read_u32(comp.mme_img.data() + p);
                const uint32_t op = w & 0xFu;
                if (op == ge::kEcbNop) {
                    ge::EngCmdNop n{};
                    std::memcpy(&n, comp.mme_img.data() + p, sizeof(n));
                    p += 4u + static_cast<size_t>(n.padding) * 4u;
                } else if (op == ge::kEcbStaticDescV2) {
                    p += sizeof(ge::EngCmdStaticDescV2);
                } else if (op == ge::kEcbCmdBanzMoeExec) {
                    const bool has_ws = (w & ge::kBanzMoeW0WaitSobBit) != 0u;
                    if (op9_idx == 0u && !has_ws) ecb_wait_sob_ok = false;
                    if (op9_idx > 0u && has_ws) ecb_wait_sob_ok = false;
                    ++op9_idx;
                    p += 8u;
                } else {
                    ecb_wait_sob_ok = false;
                    break;
                }
            }
            if (op9_idx != 4u) ecb_wait_sob_ok = false;
        }
        check(ecb_wait_sob_ok, "P1-1: compiled MME Static ECB has WAIT_SOB=1 on slot 0 (and 0 on slots 1..3) on both engines");
    }

    // -------------------------------------------------------------------------
    // Regression P1-2: Multi-slot TPC SOB rollover ahead of arc_waited MUST fail closed.
    // Tests both (a) raw 1363x24 rollover (slot0=32688, slot1=24) and
    //            (b) paced slot0=28800 -> +162x24 (delta0=3888<0x4000) + 1x24 on slot1 (delta1=24<0x4000) -> op9
    // so P1-2 is proven independently of P1-3! Also verifies fail-atomicity (arena callback not invoked).
    // -------------------------------------------------------------------------
    {
        bool cb_called = false;
        auto raw_spec = make_op9_spec(0x41008000u, 4u, 3u, [&](uint8_t, uint16_t, uint16_t, bool) {
            cb_called = true;
            return true;
        });
        std::vector<ge::ChainOpSpec> raw_roll;
        raw_roll.reserve(1365u);
        for (uint32_t i = 0u; i < 1363u; ++i) raw_roll.push_back(make_tpc(24u));
        raw_roll.push_back(make_op9_op(&raw_spec));

        ge::CompiledChainImages tmp{};
        std::string rerr;
        check(!ge::compile_chain_images(raw_roll, sync_cfg, build_opts, tmp, &rerr),
              "P1-2: unsynchronized 1363x24 TPC SOB rollover (>1 pending ARC slot) fails closed");
        check(!cb_called, "P1-2: fail-closed rollover does not invoke patch_ctrl_sob callback (fail-atomic)");

        // Pure P1-2 trigger: both slot deltas strictly < 0x4000 (delta0=3888, delta1=24) and earlier op9s
        // causally retired by kWaitMme, yet 2 slots are pending for ARC on the final op9!
        bool cb2_called = false;
        auto pure_spec = make_op9_spec(0x41008080u, 4u, 3u, [&](uint8_t, uint16_t, uint16_t, bool) {
            cb2_called = true;
            return true;
        });
        std::vector<ge::ChainOpSpec> pure_roll;
        pure_roll.reserve(1370u);
        for (uint32_t i = 0u; i < 600u; ++i) pure_roll.push_back(make_tpc(24u)); // slot 0 = 14400
        pure_roll.push_back(make_op9_op(&pure_spec));                             // arc_waited[0] = 14400
        for (uint32_t i = 0u; i < 600u; ++i) {
            pure_roll.push_back(make_tpc(24u, (i == 0u) ? ge::ChainBarrierMode::kWaitMme : ge::ChainBarrierMode::kNone));
        }                                                                         // slot 0 = 28800 (op9 #1 retired)
        pure_roll.push_back(make_op9_op(&pure_spec));                             // arc_waited[0] = 28800
        for (uint32_t i = 0u; i < 162u; ++i) {
            pure_roll.push_back(make_tpc(24u, (i == 0u) ? ge::ChainBarrierMode::kWaitMme : ge::ChainBarrierMode::kNone));
        }                                                                         // slot 0 = 32688 (delta=3888, op9 #2 retired)
        pure_roll.push_back(make_tpc(24u));                                       // rolls over -> slot 1 = 24
        pure_roll.push_back(make_op9_op(&pure_spec));                             // 2 slots pending for ARC!

        check(!ge::compile_chain_images(pure_roll, sync_cfg, build_opts, tmp, &rerr) &&
                  rerr.find("multi-SOB rollover") != std::string::npos,
              "P1-2: pure 2-slot rollover (delta0=3888<0x4000, delta1=24<0x4000) fails closed on P1-2");
        check(!cb2_called, "P1-2: earlier op9 callbacks stay uninvoked when later op9 fails closed (fail-atomic)");
    }

    // -------------------------------------------------------------------------
    // Regression P1-3:
    //   (a) 15-bit half-ring distance guard: (tpc_count - arc_waited) >= 0x4000 (16,384) MUST fail closed
    //       (including exact 16,384, 32,688 single-slot, and second-wait delta 16,384); 16,383 MUST pass!
    //   (b) Normal valid op9 chain MUST retain QMAN MON_ARM + FENCE3 on the firmware-waited TPC slot!
    // -------------------------------------------------------------------------
    {
        auto hr_spec = make_op9_spec(0x41009000u, 4u, 3u);
        ge::CompiledChainImages tmp{};
        std::string herr;

        // Exact 0x4000 = 16,384 (682 * 24 + 16 = 16,384) on single slot 0 -> MUST fail closed!
        std::vector<ge::ChainOpSpec> eq_16384;
        eq_16384.reserve(685u);
        for (uint32_t i = 0u; i < 682u; ++i) eq_16384.push_back(make_tpc(24u));
        eq_16384.push_back(make_tpc(16u));
        eq_16384.push_back(make_op9_op(&hr_spec));
        check(!ge::compile_chain_images(eq_16384, sync_cfg, build_opts, tmp, &herr),
              "P1-3: exact 16,384 (0x4000) TPC signals on slot 0 before op9 fails closed");

        // Exact 0x3FFF = 16,383 (682 * 24 + 15 = 16,383) on single slot 0 -> MUST succeed!
        std::vector<ge::ChainOpSpec> ok_16383;
        ok_16383.reserve(685u);
        for (uint32_t i = 0u; i < 682u; ++i) ok_16383.push_back(make_tpc(24u));
        ok_16383.push_back(make_tpc(15u));
        ok_16383.push_back(make_op9_op(&hr_spec));
        check(ge::compile_chain_images(ok_16383, sync_cfg, build_opts, tmp, &herr) &&
              tmp.wave_op9_bindings.size() == 1u &&
              tmp.wave_op9_bindings[0].sob_target == 16383u,
              "P1-3: exact 16,383 (0x3FFF) TPC signals on slot 0 before op9 succeeds");

        // internal exact trigger: 1362 * 24 = 32,688 on slot 0 (no rollover) -> MUST fail closed!
        std::vector<ge::ChainOpSpec> hit_32688;
        hit_32688.reserve(1364u);
        for (uint32_t i = 0u; i < 1362u; ++i) hit_32688.push_back(make_tpc(24u));
        hit_32688.push_back(make_op9_op(&hr_spec));
        check(!ge::compile_chain_images(hit_32688, sync_cfg, build_opts, tmp, &herr),
              "P1-3: 32,688 (1362x24) single-slot TPC signals before op9 fails closed");

        // Second-wait delta >= 0x4000: op9 #1 at 240 (retired by kWaitMme so P1-4 does not fire),
        // then +16,384 -> 16,624 at op9 #2 -> MUST fail closed on P1-3 wait delta!
        std::vector<ge::ChainOpSpec> delta2_16384;
        delta2_16384.reserve(700u);
        for (uint32_t i = 0u; i < 10u; ++i) delta2_16384.push_back(make_tpc(24u)); // 240
        delta2_16384.push_back(make_op9_op(&hr_spec));                             // arc_waited[0] = 240
        for (uint32_t i = 0u; i < 682u; ++i) {
            delta2_16384.push_back(make_tpc(24u, (i == 0u) ? ge::ChainBarrierMode::kWaitMme : ge::ChainBarrierMode::kNone));
        }
        delta2_16384.push_back(make_tpc(16u));                                     // +16384 -> 16624
        delta2_16384.push_back(make_op9_op(&hr_spec));                             // delta = 16384 >= 0x4000
        check(!ge::compile_chain_images(delta2_16384, sync_cfg, build_opts, tmp, &herr) &&
                  herr.find("wait delta") != std::string::npos,
              "P1-3: second op9 with (tpc_count - arc_waited) == 0x4000 fails closed on P1-3");

        // Verify QMAN MON_ARM + FENCE3 is RETAINED on the firmware-waited TPC slot before op9!
        ge::CompiledChainImages qman_comp{};
        ge::ChainOpSpec t8 = make_tpc(8u, ge::ChainBarrierMode::kNone);
        ge::ChainOpSpec m_op9 = make_op9_op(&hr_spec, ge::ChainBarrierMode::kWaitTpc);
        check(ge::compile_chain_images({t8, m_op9}, sync_cfg, build_opts, qman_comp, &herr),
              "P1-3: valid 8-TPC -> op9 chain compiles cleanly");
        check(qman_comp.wave_op9_bindings.size() == 1u &&
              qman_comp.wave_op9_bindings[0].wait_sob &&
              qman_comp.wave_op9_bindings[0].sob_id == 2554u &&
              qman_comp.wave_op9_bindings[0].sob_target == 8u,
              "P1-3: valid chain has op9 wait_sob=1 on SOB 2554 target 8");

        const uint32_t exp_arm_val = ge::make_g2_mon_arm(2554u, 8u, /*equal_mode=*/false);
        bool both_eng_have_qman_fence = true;
        for (uint32_t e = 0u; e < 2u; ++e) {
            const uint64_t exp_mon_arm_addr =
                sync_cfg.sm_base_addr + 0x0E000ULL + 4ULL * static_cast<uint64_t>(sync_cfg.mon_mme[e]);
            const size_t base = (static_cast<size_t>(qman_comp.mme_stat_chunks) +
                                 static_cast<size_t>(e) * qman_comp.mme_eng_off_chunks) * ge::kEcbChunkBytes;
            const size_t end  = base + static_cast<size_t>(qman_comp.mme_eng_off_chunks) * ge::kEcbChunkBytes;
            bool saw_mon_arm_fence3_before_op9 = false;
            bool saw_first_op9_wait_sob = false;
            size_t p = base + 4u;
            while (p < end) {
                const uint32_t w = read_u32(qman_comp.mme_img.data() + p);
                const uint32_t op = w & 0xFu;
                if (op == ge::kEcbNop) {
                    ge::EngCmdNop n{};
                    std::memcpy(&n, qman_comp.mme_img.data() + p, sizeof(n));
                    p += 4u + static_cast<size_t>(n.padding) * 4u;
                } else if (op == ge::kEcbStaticDescV2) {
                    ge::EngCmdStaticDescV2 sd{};
                    std::memcpy(&sd, qman_comp.mme_img.data() + p, sizeof(sd));
                    const uint8_t* qb = qman_comp.mme_img.data() + sd.addr_offset;
                    size_t qp = 0u;
                    bool prev_was_expected_mon_arm = false;
                    while (qp < sd.size) {
                        const uint32_t qw0 = read_u32(qb + qp);
                        const uint32_t qw1 = read_u32(qb + qp + 4u);
                        const uint32_t qop = (qw1 >> 24) & 0x1Fu;
                        size_t qlen = 8u;
                        if (qop == ge::kQmanMsgLong) {
                            ge::QmanPacketMsgLong ml{};
                            std::memcpy(&ml, qb + qp, sizeof(ml));
                            prev_was_expected_mon_arm =
                                (ml.addr == exp_mon_arm_addr && ml.value == exp_arm_val);
                            qlen = 16u;
                        } else if (qop == ge::kQmanFence) {
                            ge::QmanPacketFence fn{};
                            std::memcpy(&fn, qb + qp, sizeof(fn));
                            if (prev_was_expected_mon_arm && fn.id == 3u && fn.target_val == 1u && fn.dec_val == 1u) {
                                saw_mon_arm_fence3_before_op9 = true;
                            }
                            prev_was_expected_mon_arm = false;
                            qlen = 8u;
                        } else if (qop == ge::kQmanWregBulk) {
                            prev_was_expected_mon_arm = false;
                            qlen = 8u + static_cast<size_t>(qw0 & 0xFFFFu) * 8u;
                        } else {
                            prev_was_expected_mon_arm = false;
                            qlen = 8u;
                        }
                        qp += qlen;
                    }
                    p += sizeof(ge::EngCmdStaticDescV2);
                } else if (op == ge::kEcbCmdBanzMoeExec) {
                    saw_first_op9_wait_sob = (w & ge::kBanzMoeW0WaitSobBit) != 0u;
                    break; // Check completed BEFORE first op9!
                } else {
                    break;
                }
            }
            if (!saw_mon_arm_fence3_before_op9 || !saw_first_op9_wait_sob) {
                both_eng_have_qman_fence = false;
            }
        }
        check(both_eng_have_qman_fence,
              "P1-3: both MME engines retain QMAN MON_ARM(2554,8)+FENCE3 before op9 alongside ARC WAIT_SOB=1");
    }

    // -------------------------------------------------------------------------
    // Regression P1-4: Overrun side of 15-bit half-ring `((hw - target) & 0x7FFF) < 0x4000`.
    // If TPC ops after op9 advance the SAME SOB slot by >= 0x4000 (16,384) without waiting on MME,
    // a late MME ARC polling `target` can observe `hw - target >= 0x4000` and deadlock forever.
    // -------------------------------------------------------------------------
    {
        ge::CompiledChainImages tmp{};
        std::string oerr;

        // (a) internal exact negative trigger: 24-TPC -> op9 (target=24) -> 683 x 24-TPC (kNone)
        //     Overrun = 683 * 24 = 16,392 >= 0x4000 -> MUST fail closed (and fail-atomic: no callback)!
        bool ov_cb_called = false;
        auto ov_spec = make_op9_spec(0x41009800u, 4u, 3u, [&](uint8_t, uint16_t, uint16_t, bool) {
            ov_cb_called = true;
            return true;
        });
        std::vector<ge::ChainOpSpec> overrun_683;
        overrun_683.reserve(686u);
        overrun_683.push_back(make_tpc(24u, ge::ChainBarrierMode::kNone));
        overrun_683.push_back(make_op9_op(&ov_spec, ge::ChainBarrierMode::kWaitTpc));
        for (uint32_t i = 0u; i < 683u; ++i) {
            overrun_683.push_back(make_tpc(24u, ge::ChainBarrierMode::kNone));
        }
        check(!ge::compile_chain_images(overrun_683, sync_cfg, build_opts, tmp, &oerr) &&
                  oerr.find("overruns unretired") != std::string::npos,
              "P1-4: 24-TPC -> op9(24) -> 683x24 kNone TPC (overrun=16392 >= 0x4000) fails closed");
        check(!ov_cb_called, "P1-4: overrun fail-closed does not invoke patch_ctrl_sob callback (fail-atomic)");

        // (b) Exact boundary checks: overrun == 16,384 (0x4000) fails closed; 16,383 (0x3FFF) passes!
        std::vector<ge::ChainOpSpec> ov_eq_16384;
        ov_eq_16384.reserve(686u);
        ov_eq_16384.push_back(make_tpc(24u, ge::ChainBarrierMode::kNone));
        ov_eq_16384.push_back(make_op9_op(&ov_spec, ge::ChainBarrierMode::kWaitTpc));
        for (uint32_t i = 0u; i < 682u; ++i) ov_eq_16384.push_back(make_tpc(24u, ge::ChainBarrierMode::kNone));
        ov_eq_16384.push_back(make_tpc(16u, ge::ChainBarrierMode::kNone)); // 682*24 + 16 = 16,384
        check(!ge::compile_chain_images(ov_eq_16384, sync_cfg, build_opts, tmp, &oerr) &&
                  oerr.find("overruns unretired") != std::string::npos,
              "P1-4: exact 0x4000 (16,384) overrun past unretired op9 fails closed");

        auto ov_ok_spec = make_op9_spec(0x41009880u, 4u, 3u);
        std::vector<ge::ChainOpSpec> ov_ok_16383;
        ov_ok_16383.reserve(686u);
        ov_ok_16383.push_back(make_tpc(24u, ge::ChainBarrierMode::kNone));
        ov_ok_16383.push_back(make_op9_op(&ov_ok_spec, ge::ChainBarrierMode::kWaitTpc));
        for (uint32_t i = 0u; i < 682u; ++i) ov_ok_16383.push_back(make_tpc(24u, ge::ChainBarrierMode::kNone));
        ov_ok_16383.push_back(make_tpc(15u, ge::ChainBarrierMode::kNone)); // 682*24 + 15 = 16,383
        check(ge::compile_chain_images(ov_ok_16383, sync_cfg, build_opts, tmp, &oerr) &&
                  tmp.wave_op9_bindings.size() == 1u &&
                  tmp.wave_op9_bindings[0].sob_target == 24u,
              "P1-4: exact 0x3FFF (16,383) overrun past unretired op9 succeeds");

        // (c) Positive counterpart: inserting ONE 24-TPC op waiting on MME right after op9 retires op9
        //     and allows the exact same 683 x 24-TPC (kNone) ops to PASS!
        uint16_t retired_cb_tgt = 0u;
        auto ret_spec = make_op9_spec(0x41009900u, 4u, 3u, [&](uint8_t, uint16_t, uint16_t tgt, bool ws) {
            if (ws) retired_cb_tgt = tgt;
            return true;
        });
        std::vector<ge::ChainOpSpec> retired_683_mme;
        retired_683_mme.reserve(687u);
        retired_683_mme.push_back(make_tpc(24u, ge::ChainBarrierMode::kNone));
        retired_683_mme.push_back(make_op9_op(&ret_spec, ge::ChainBarrierMode::kWaitTpc));
        retired_683_mme.push_back(make_tpc(24u, ge::ChainBarrierMode::kWaitMme)); // causally retires op9!
        for (uint32_t i = 0u; i < 683u; ++i) {
            retired_683_mme.push_back(make_tpc(24u, ge::ChainBarrierMode::kNone));
        }
        check(ge::compile_chain_images(retired_683_mme, sync_cfg, build_opts, tmp, &oerr) &&
                  retired_cb_tgt == 24u,
              "P1-4: inserting ONE 24-TPC kWaitMme op right after op9 allows 683x24 kNone TPC ops to PASS");

        // Also confirm kWaitAll retires op9 identically.
        retired_683_mme[2] = make_tpc(24u, ge::ChainBarrierMode::kWaitAll);
        check(ge::compile_chain_images(retired_683_mme, sync_cfg, build_opts, tmp, &oerr),
              "P1-4: inserting ONE 24-TPC kWaitAll op right after op9 allows 683x24 kNone TPC ops to PASS");

        // (d) Per-engine soundness: a 1-TPC kWaitMme op only retires TPC 0; TPCs 1..23 remain unretired
        //     and 713 x 24-TPC kNone ops (713 * 23 = 16,399 >= 0x4000 unretired signals) MUST fail closed!
        std::vector<ge::ChainOpSpec> partial_ret_fail;
        partial_ret_fail.reserve(718u);
        partial_ret_fail.push_back(make_tpc(24u, ge::ChainBarrierMode::kNone));
        partial_ret_fail.push_back(make_op9_op(&ov_ok_spec, ge::ChainBarrierMode::kWaitTpc));
        partial_ret_fail.push_back(make_tpc(1u, ge::ChainBarrierMode::kWaitMme)); // only TPC 0 waits on MME!
        for (uint32_t i = 0u; i < 713u; ++i) {
            partial_ret_fail.push_back(make_tpc(24u, ge::ChainBarrierMode::kNone));
        }
        check(!ge::compile_chain_images(partial_ret_fail, sync_cfg, build_opts, tmp, &oerr) &&
                  oerr.find("overruns unretired") != std::string::npos,
              "P1-4: partial 1-TPC kWaitMme leaves TPCs 1..23 unretired and fails closed at 713x23=16399 >= 0x4000");
    }

    // -------------------------------------------------------------------------
    // Bonus P2-1 & P2-5 checks:
    //   P2-1: ABI v2 op9 with wait_sob=false passes sob_id=0 so SM1 pool succeeds.
    //   P2-5: Mismatched sm_base_addr vs sm_index fails closed for kWaveMmeOp9.
    // -------------------------------------------------------------------------
    {
        uint16_t cb_sob_id = 0xFFFFu;
        bool cb_wait = true;
        auto v2_nowait = make_op9_spec(0x4100A000u, 4u, 2u, [&](uint8_t, uint16_t sid, uint16_t, bool ws) {
            cb_sob_id = sid;
            cb_wait   = ws;
            return sid <= ge::kBanzArcMaxSobIdV2;
        });
        ge::CompiledChainImages tmp{};
        std::string perr;
        check(ge::compile_chain_images({make_op9_op(&v2_nowait, ge::ChainBarrierMode::kNone)},
                                       sync_cfg, build_opts, tmp, &perr) &&
              !cb_wait && cb_sob_id == 0u,
              "P2-1: ABI v2 op9 with no wait passes sob_id=0 and succeeds on SM1 pool");

        ge::ChainSyncConfig bad_sm = sync_cfg;
        bad_sm.sm_base_addr = 0x1000007FFC100000ULL; // SM0 base with sm_index=1!
        auto v3_sp = make_op9_spec(0x4100A080u, 4u, 3u);
        check(!ge::compile_chain_images({make_tpc(4u), make_op9_op(&v3_sp)}, bad_sm, build_opts, tmp, &perr),
              "P2-5: mismatched sm_base_addr vs sm_index fails closed for kWaveMmeOp9");
    }
}

} // namespace

int main(int argc, char** argv) {
    const std::string elf_path = (argc > 1) ? argv[1]
        : "/mnt/data2/Deletable Test/gemini/w13_r2_c45/banz_patch_mme_ecb.o";
    const std::string asm_path = (argc > 2) ? argv[2]
        : "/mnt/data2/Deletable Test/gemini/w13_r2_c45/banz_patch_mme_ecb.s";

    test_pinned_expert_tables();
    test_qwen4_and_glm53_waves();
    test_oob_and_carry_fail_closed();
    test_chain_op_and_scale_patching();
    test_timing_model();
    test_tpc_elf_verification(elf_path, asm_path);
    test_path_a_single_ccb_sched_fence();
    test_wave_op9_ctrl_arena_models();
    test_static_op9_wave_image_and_wrap_math();
    test_prepared_chain_40l_wave_mme_op9();
    test_prepared_chain_op9_p1_regressions();

    std::printf("\n=== test_banz_wave_mme_moe: PASS=%d FAIL=%d ===\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
