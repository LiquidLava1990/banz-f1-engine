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

    // P1-7 Scheduler-ARC-level barrier enforcement between TPC patcher and MME ECB dispatch.
    check(!banz_wave_mme::validate_patch_mme_dispatch_barrier(
              patch_op, banz_wave_mme::WaveMmeDispatchBarrier::kNoneUnsafe, &err),
          "P1-7: reject unsafe MME dispatch without Scheduler-ARC barrier");
    check(banz_wave_mme::validate_patch_mme_dispatch_barrier(
              patch_op, banz_wave_mme::WaveMmeDispatchBarrier::kSchedArcAllocBarrierV2, &err),
          "P1-7: accept ALLOC_BARRIER_V2 + DISPATCH_BARRIER before MME ECB dispatch");
    check(banz_wave_mme::validate_patch_mme_dispatch_barrier(
              patch_op, banz_wave_mme::WaveMmeDispatchBarrier::kSeparateCcbDispatch, &err),
          "P1-7: accept separate CCB dispatch before MME ECB dispatch");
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

} // namespace

int main(int argc, char** argv) {
    const std::string elf_path = (argc > 1) ? argv[1]
        : "/var/tmp/banz-scratch/default/w13_wave_mme/banz_patch_mme_ecb.o";
    const std::string asm_path = (argc > 2) ? argv[2]
        : "/var/tmp/banz-scratch/default/w13_wave_mme/banz_patch_mme_ecb.s";

    test_pinned_expert_tables();
    test_qwen4_and_glm53_waves();
    test_oob_and_carry_fail_closed();
    test_chain_op_and_scale_patching();
    test_timing_model();
    test_tpc_elf_verification(elf_path, asm_path);

    std::printf("\n=== test_banz_wave_mme_moe: PASS=%d FAIL=%d ===\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
