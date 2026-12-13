// SPDX-License-Identifier: Apache-2.0
// W16-F: Standalone Card 5 Silicon Probe for Path A (Zero-Firmware Single-CCB Wave MME FP8 MoE)
//        using `WaveMmeDispatchMode::kSingleCcbSchedFence` (`sm=1` MON_ARM -> `sched_dccm_mq`
//        + `SCHED_COMPUTE_ARC_CMD_FENCE_WAIT(63, 1)`).
//
// Exercises on Gaudi 2 Card 5 (`--module 5`, HARD-REFUSES Module 6 / Card 6):
//   1. Sub-probe P1: Exact P1-7 Torture Test inside ONE `compute0` CCB:
//      - Explicitly poisons LIVE HBM MME ECB bytes on slots 0..3 (static chunk 0, P1-7 prefetch
//        window) AND slots 4..7 (wrong expert VA + inverted NULL_DESC bit) BEFORE every token.
//      - Executes Token 1 (6 active + 2 NULL_DESC) -> Token 2 (swap + reactivate slots 2,5 + skip 1,4,7)
//        -> Token 3 (all 8 active) each in ONE single `compute0` CCB with ZERO host ECB rebuild.
//      - Proves active slots cos_sim >= 0.9999 & NaN == 0 AND NULL_DESC (0x83FF) sentinel 16384/16384 intact.
//   2. Sub-probe P2: Item #18 MME RMW BF16 ADD (`0x03F0340D`) inside ONE `compute0` CCB:
//      - Poisons live RMW ECB slots 0..7 pre-patch, executes 8-active and 5-active+3-NULL_DESC waves
//        in ONE CCB, verifies 16384/16384 bit-exact BF16 RNE match vs sequential hardware single-slot oracle.
//   3. Sub-probe P3: Direct A/B Timing Comparison (`kSeparateCcbDispatch` vs `kSingleCcbSchedFence`)
//      across BOTH `1L` (2 waves: GU+DN) AND full-model `40L` Qwen4 (80 waves in ONE CCB) /
//      `42L` GLM-5.3 (84 waves in ONE CCB) for `T = {1, 8, 16, 32}`!
//
// SAFETY:
//   - Hard-refuses module 6 (`accel2` / production `ai-trading-hpu-factory`).
//   - Strict 2000 ms watchdog timeout on every `wait_compute_cg`.
//   - Runs byte-level `verify_wave_mme_single_ccb_packets()` pre-flight BEFORE submitting ANY CCB!

#include "banz/chained_step_ecb.hpp"
#include "banz/hw_direct_scal.hpp"
#include "banz/mme_cache.hpp"
#include "banz/native_mme_desc.hpp"
#include "banz/scal_packets.hpp"
#include "banz/tpc_elf.hpp"

#include "banz_fp4_weight_path.hpp"
#include "banz_moe_mme_dispatch.hpp"
#include "banz_wave_mme_moe.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace {

constexpr uint32_t kDefaultTargetModuleId = 5u;
constexpr uint32_t kForbiddenProdModuleId = 6u; // NEVER touch Card 6 (accel2 / ai-trading-hpu-factory)!
constexpr double   kWatchdogTimeoutMs     = 2000.0;

const std::string kDefaultPatchElfPath =
    "/mnt/data2/Deletable Test/gemini/w13_r2_c45/banz_patch_mme_ecb.o";

inline uint16_t f32_to_bf16_rne(float f) noexcept {
    uint32_t u = 0u;
    std::memcpy(&u, &f, sizeof(u));
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

inline float bf16_to_f32(uint16_t b) noexcept {
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

// Deterministic clean normal Gaudi 2 fp8_143 (bias=7) code generator (zero NaN/Inf/subnormal).
inline uint8_t make_clean_fp8_143(uint32_t seed) noexcept {
    const uint32_t h = seed * 2654435761u;
    const uint8_t sign = static_cast<uint8_t>(((h >> 31) & 1u) << 7);
    const uint8_t exp  = static_cast<uint8_t>(3u + ((h >> 24) & 3u)); // 3..6
    const uint8_t mant = static_cast<uint8_t>((h >> 16) & 7u);        // 0..7
    return static_cast<uint8_t>(sign | (exp << 3) | mant);
}

inline double percentile(std::vector<double> v, double q) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    const double idx = q * static_cast<double>(v.size() - 1u);
    const size_t lo  = static_cast<size_t>(std::floor(idx));
    const size_t hi  = std::min(v.size() - 1u, lo + 1u);
    const double t   = idx - static_cast<double>(lo);
    return v[lo] * (1.0 - t) + v[hi] * t;
}

struct AccStats {
    size_t total      = 0u;
    size_t exact_bf16 = 0u;
    size_t n_nan      = 0u;
    float  max_abs    = 0.0f;
    double cos_sim    = 0.0;
};

AccStats compare_bf16_vs_f32(const uint16_t* got, const float* ref, size_t n) {
    AccStats st{};
    st.total = n;
    double dot = 0.0, ng = 0.0, nr = 0.0;
    for (size_t i = 0u; i < n; ++i) {
        const float g = bf16_to_f32(got[i]);
        const float r = ref[i];
        if (!std::isfinite(g)) {
            ++st.n_nan;
            continue;
        }
        if (got[i] == f32_to_bf16_rne(r)) ++st.exact_bf16;
        const float d = std::fabs(g - r);
        if (d > st.max_abs) st.max_abs = d;
        dot += static_cast<double>(g) * static_cast<double>(r);
        ng  += static_cast<double>(g) * static_cast<double>(g);
        nr  += static_cast<double>(r) * static_cast<double>(r);
    }
    st.cos_sim = (ng > 0.0 && nr > 0.0) ? (dot / (std::sqrt(ng) * std::sqrt(nr))) : 0.0;
    return st;
}

AccStats compare_bf16_vs_bf16(const uint16_t* got, const uint16_t* ref, size_t n) {
    AccStats st{};
    st.total = n;
    double dot = 0.0, ng = 0.0, nr = 0.0;
    for (size_t i = 0u; i < n; ++i) {
        const float g = bf16_to_f32(got[i]);
        const float r = bf16_to_f32(ref[i]);
        if (!std::isfinite(g)) {
            ++st.n_nan;
            continue;
        }
        if (got[i] == ref[i]) ++st.exact_bf16;
        const float d = std::fabs(g - r);
        if (d > st.max_abs) st.max_abs = d;
        dot += static_cast<double>(g) * static_cast<double>(r);
        ng  += static_cast<double>(g) * static_cast<double>(g);
        nr  += static_cast<double>(r) * static_cast<double>(r);
    }
    st.cos_sim = (ng > 0.0 && nr > 0.0) ? (dot / (std::sqrt(ng) * std::sqrt(nr))) : 0.0;
    return st;
}

bool upload_to_hbm(ge::DirectScalCard& card, uint64_t dst_va, const void* src, size_t bytes, std::string* err) {
    const size_t cap = static_cast<size_t>(card.scratch_bytes());
    if (cap == 0u || !card.scratch_host_ptr()) {
        if (err) *err = "card scratch unavailable";
        return false;
    }
    const auto* p = static_cast<const uint8_t*>(src);
    size_t off = 0u;
    while (off < bytes) {
        const size_t chunk = std::min(bytes - off, cap);
        std::memcpy(card.scratch_host_ptr(), p + off, chunk);
        __atomic_thread_fence(__ATOMIC_RELEASE);
        if (!card.memcpy_h2d(dst_va + off, card.scratch_dev_va(), chunk, nullptr, err)) {
            return false;
        }
        off += chunk;
    }
    return true;
}

bool download_from_dev(ge::DirectScalCard& card, void* dst, uint64_t src_va, size_t bytes, std::string* err) {
    const size_t cap = static_cast<size_t>(card.scratch_bytes());
    if (cap == 0u || !card.scratch_host_ptr()) {
        if (err) *err = "card scratch unavailable";
        return false;
    }
    auto* p = static_cast<uint8_t*>(dst);
    size_t off = 0u;
    while (off < bytes) {
        const size_t chunk = std::min(bytes - off, cap);
        if (!card.memcpy_d2h(card.scratch_dev_va(), src_va + off, chunk, nullptr, err)) {
            return false;
        }
        __atomic_thread_fence(__ATOMIC_ACQUIRE);
        std::memcpy(p + off, card.scratch_host_ptr(), chunk);
        off += chunk;
    }
    return true;
}

// Helper: builds & uploads a signaling TPC patch StaticEcbImage (`banz_patch_mme_ecb.o` -> `sob_patch += active_tpcs`).
bool build_and_upload_sig_patch_ecb(
    ge::DirectScalCard& card,
    const banz_moe_mme::ScalPoolHelper& pools,
    const banz_wave_mme::WavePatchLaunchConfig& pcfg,
    const banz_wave_mme::WaveSchedFenceHandle& fence,
    bool invalidate_icache,
    banz_moe_mme::StaticEcbImage& out_img,
    banz_wave_mme::WavePatchTpcEcbMeta& out_meta,
    std::string* err) {
    ge::TpcLaunchParams tp{};
    if (!banz_wave_mme::build_patch_mme_ecb_tpc_params(pcfg, tp, err)) return false;
    std::vector<uint8_t> raw_img;
    if (!banz_wave_mme::build_patch_mme_ecb_signaling_image(
            tp, fence.sob_addr64(), card.tpc_sink_sob_lbw(), card.tpc_completions(),
            invalidate_icache, raw_img, out_meta, err)) {
        return false;
    }
    return pools.upload_image(card, raw_img, ge::kScalGroupTpc,
                              out_meta.dyn_off, out_meta.stat_off,
                              out_meta.eng_offset_chunks, out_meta.single_static,
                              /*prefer_hbm=*/true, out_img, err);
}

// Poison LIVE HBM MME ECB bytes BEFORE single-CCB launch to prove P1-7 coherency!
// For every active target slot (eids[s] >= 0): writes WRONG expert VA (`(eid + 1) % E`) AND sets NULL_DESC (0x83FF).
// For every skipped target slot (eids[s] < 0): writes WRONG expert VA (`expert[0]`) AND clears NULL_DESC (0x03FF).
// If MME QMAN CP prefetches even a single dword pre-patch on slots 0..3 OR 4..7, verification FAILS IMMEDIATELY!
bool poison_live_mme_ecb_for_p1_7(
    ge::DirectScalCard& card,
    const std::vector<uint8_t>& clean_ecb_bytes,
    const banz_wave_mme::WaveMmeEcbPlan& plan,
    const banz_wave_mme::PinnedExpertAddrTable& exp_tbl,
    const int32_t* upcoming_eids,
    uint32_t num_slots,
    uint64_t live_ecb_hbm_va,
    std::string* err) {
    std::vector<uint8_t> poisoned = clean_ecb_bytes;
    for (const auto& e : plan.entries) {
        const int32_t upcoming = (e.slot_idx < num_slots) ? upcoming_eids[e.slot_idx] : -1;
        const uint32_t wrong_eid = (upcoming >= 0)
                                       ? ((static_cast<uint32_t>(upcoming) + 1u) % exp_tbl.num_experts)
                                       : 0u;
        const uint64_t wrong_va = exp_tbl.lookup_va(wrong_eid) + static_cast<uint64_t>(e.delta_b);
        const uint32_t wrong_lo = static_cast<uint32_t>(wrong_va & 0xFFFFFFFFULL);
        const uint32_t wrong_hi = static_cast<uint32_t>(wrong_va >> 32);
        // Invert NULL_DESC bit relative to what the upcoming token expects!
        const uint32_t inverted_cmd = (upcoming >= 0) ? e.null_cmd_dw : e.active_cmd_dw;
        banz_wave_mme::detail::write_u32_le(poisoned.data() + static_cast<size_t>(e.off_b_lo_dw) * 4u, wrong_lo);
        banz_wave_mme::detail::write_u32_le(poisoned.data() + static_cast<size_t>(e.off_b_hi_dw) * 4u, wrong_hi);
        banz_wave_mme::detail::write_u32_le(poisoned.data() + static_cast<size_t>(e.off_cmd_dw) * 4u, inverted_cmd);
    }
    return upload_to_hbm(card, live_ecb_hbm_va, poisoned.data(), poisoned.size(), err);
}

bool run_ccb_list_sync(ge::DirectScalCard& card,
                       const std::vector<std::vector<uint8_t>>& ccbs,
                       bool sync_every_ccb,
                       double* out_total_us,
                       std::string* err) {
    const auto t0 = std::chrono::steady_clock::now();
    uint64_t last_tgt = 0ULL;
    for (const auto& pkt : ccbs) {
        if (!card.submit_compute_ccb(pkt, &last_tgt, nullptr, err)) return false;
        if (sync_every_ccb) {
            if (!card.wait_compute_cg(last_tgt, kWatchdogTimeoutMs, err)) return false;
        }
    }
    if (!sync_every_ccb && !ccbs.empty()) {
        if (!card.wait_compute_cg(last_tgt, kWatchdogTimeoutMs, err)) return false;
    }
    const auto t1 = std::chrono::steady_clock::now();
    if (out_total_us) *out_total_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
    return true;
}

} // namespace

int main(int argc, char** argv) {
    uint32_t module_id = kDefaultTargetModuleId;
    std::string patch_elf_path = kDefaultPatchElfPath;
    bool skip_bench = false;

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--module") == 0 && i + 1 < argc) {
            module_id = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
        } else if (std::strcmp(argv[i], "--patch-elf") == 0 && i + 1 < argc) {
            patch_elf_path = argv[++i];
        } else if (std::strcmp(argv[i], "--skip-bench") == 0) {
            skip_bench = true;
        } else if (std::strcmp(argv[i], "--help") == 0 || std::strcmp(argv[i], "-h") == 0) {
            std::printf("Usage: %s [--module 5] [--patch-elf /path/to/banz_patch_mme_ecb.o] [--skip-bench]\n", argv[0]);
            return 0;
        }
    }

    if (module_id == kForbiddenProdModuleId) {
        const char* raw_m6 = std::getenv("BANZ_ALLOW_MODULE_6");
        if (!raw_m6 || std::strcmp(raw_m6, "1") != 0) {
            std::fprintf(stderr, "[SAFETY ABORT] Refusing to touch Module 6 (Card 6 / ai-trading-hpu-factory); set BANZ_ALLOW_MODULE_6=1 to override!\n");
            return 2;
        }
    }

    std::printf("==========================================================================\n");
    std::printf("W16-F PATH A SILICON PROBE: Single-CCB Wave MME FP8 MoE (Module %u)\n", module_id);
    std::printf("  Mechanism: DISPATCH_TPC -> sm=1 MON_ARM -> SCHED_FENCE_WAIT(%u,1) -> MME\n",
                static_cast<unsigned>(banz_wave_mme::kDefaultWaveFenceId));
    std::printf("==========================================================================\n");
    std::fflush(stdout);

    ge::DirectScalCard card;
    std::string err;
    if (!card.open(module_id, &err)) {
        std::fprintf(stderr, "[FAIL] card.open(%u): %s\n", module_id, err.c_str());
        return 1;
    }
    banz_moe_mme::ScalPoolHelper pools;
    if (!pools.init(card, &err)) {
        std::fprintf(stderr, "[FAIL] pools.init: %s\n", err.c_str());
        return 1;
    }

    // Initialize `sm=1` Scheduler ARC fence handle targeting `compute0` (`fence_id=63`, `slot_offset=4`).
    banz_wave_mme::WaveSchedFenceHandle fence{};
    if (!banz_wave_mme::init_compute0_wave_fence_handle(
            card, fence, banz_wave_mme::kDefaultWaveFenceSlotOffset,
            banz_wave_mme::kDefaultWaveFenceId, /*emit_initial_sob_reset=*/true, &err)) {
        std::fprintf(stderr, "[FAIL] init_compute0_wave_fence_handle: %s\n", err.c_str());
        return 1;
    }
    std::printf("[PASS] compute0 WaveSchedFenceHandle ready: sm=%u sob=%u (lbu=0x%08x) mon=%u sched_mq=0x%llx fence=%u\n",
                fence.sm_index, static_cast<unsigned>(fence.sob_id), fence.sob_lbu_addr(),
                static_cast<unsigned>(fence.mon_id),
                static_cast<unsigned long long>(fence.sched_dccm_mq),
                static_cast<unsigned>(fence.fence_id));

    // Load `banz_patch_mme_ecb.o` and upload `.text` to HBM.
    auto patch_elf = ge::load_tpc_elf_text(patch_elf_path, "banz_patch_mme_ecb", /*reject_rodata=*/true);
    if (!patch_elf.has_value() || patch_elf->small_vlm || patch_elf->rodata_size != 0u) {
        std::fprintf(stderr, "[FAIL] load_tpc_elf_text(%s) failed or invalid metadata\n", patch_elf_path.c_str());
        return 1;
    }
    const uint64_t patch_code_hash = banz::fnv1a_64(patch_elf->text_bytes.data(), patch_elf->text_bytes.size());
    auto hbm_patch_code = card.alloc_hbm(patch_elf->text_bytes.size(), &err);
    if (!hbm_patch_code.valid() ||
        !upload_to_hbm(card, hbm_patch_code.dev_va, patch_elf->text_bytes.data(), patch_elf->text_bytes.size(), &err)) {
        std::fprintf(stderr, "[FAIL] upload banz_patch_mme_ecb.o: %s\n", err.c_str());
        return 1;
    }
    std::printf("[PASS] Loaded banz_patch_mme_ecb.o (raw=%u B, padded=%zu B, small_vlm=0, rodata=0 B)\n",
                patch_elf->raw_size, patch_elf->text_bytes.size());

    // ========================================================================
    // SUB-PROBE P1: Exact P1-7 Torture Test (Token 1 -> 2 -> 3, Poisoned Pre-Patch
    //               Slots 0..3 & 4..7, NULL_DESC 0x83FF Sentinel Intact) in ONE CCB!
    // ========================================================================
    std::printf("\n--- Sub-probe P1: P1-7 Torture Test (Poisoned Slots 0..3 & 4..7, ONE compute0 CCB) ---\n");
    constexpr uint32_t kE = 16u;
    constexpr uint32_t kU = 8u;
    constexpr uint32_t kM = 32u;
    constexpr uint32_t kK = 2048u;
    constexpr uint32_t kN = 512u;
    constexpr uint64_t kExpertBytes = static_cast<uint64_t>(kN) * kK; // 1 MiB/expert

    auto hbm_experts = card.alloc_hbm(kExpertBytes * kE, &err);
    auto hbm_a_slots = card.alloc_hbm(static_cast<uint64_t>(kU) * kM * kK, &err);
    auto hbm_c_slots = card.alloc_hbm(static_cast<uint64_t>(kU) * kM * kN * 2u, &err);
    auto hbm_c_rmw   = card.alloc_hbm(static_cast<uint64_t>(kM) * kN * 2u, &err);
    if (!hbm_experts.valid() || !hbm_a_slots.valid() || !hbm_c_slots.valid() || !hbm_c_rmw.valid()) {
        std::fprintf(stderr, "[FAIL] alloc_hbm P1/P2 tensors: %s\n", err.c_str());
        return 1;
    }

    std::vector<std::vector<uint8_t>> exp_fp8(kE, std::vector<uint8_t>(kExpertBytes));
    std::vector<std::vector<float>>   exp_f32(kE, std::vector<float>(kExpertBytes));
    for (uint32_t e = 0u; e < kE; ++e) {
        for (size_t i = 0u; i < kExpertBytes; ++i) {
            const uint8_t c = make_clean_fp8_143(static_cast<uint32_t>(i * 3u + e * 1000003u + 17u));
            exp_fp8[e][i] = c;
            exp_f32[e][i] = banz_fp4::fp8_143_to_f32(c);
        }
        if (!upload_to_hbm(card, hbm_experts.dev_va + e * kExpertBytes, exp_fp8[e].data(), kExpertBytes, &err)) {
            std::fprintf(stderr, "[FAIL] upload expert %u: %s\n", e, err.c_str());
            return 1;
        }
    }

    std::vector<std::vector<uint8_t>> slot_a_fp8(kU, std::vector<uint8_t>(static_cast<size_t>(kM) * kK));
    std::vector<std::vector<float>>   slot_a_f32(kU, std::vector<float>(static_cast<size_t>(kM) * kK));
    for (uint32_t s = 0u; s < kU; ++s) {
        for (size_t i = 0u; i < static_cast<size_t>(kM) * kK; ++i) {
            const uint8_t c = make_clean_fp8_143(static_cast<uint32_t>(i * 5u + s * 99991u + 31u));
            slot_a_fp8[s][i] = c;
            slot_a_f32[s][i] = banz_fp4::fp8_143_to_f32(c);
        }
        if (!upload_to_hbm(card, hbm_a_slots.dev_va + static_cast<uint64_t>(s) * kM * kK,
                           slot_a_fp8[s].data(), slot_a_fp8[s].size(), &err)) {
            std::fprintf(stderr, "[FAIL] upload slot A %u: %s\n", s, err.c_str());
            return 1;
        }
    }

    banz_wave_mme::PinnedExpertAddrTable exp_tbl{};
    if (!banz_wave_mme::build_pinned_expert_table(hbm_experts.dev_va, kExpertBytes, kE, exp_tbl, &err)) {
        std::fprintf(stderr, "[FAIL] build_pinned_expert_table: %s\n", err.c_str());
        return 1;
    }
    auto hbm_exp_tbl = card.alloc_hbm(exp_tbl.lo_hi_dwords.size() * 4u, &err);
    auto hbm_eids    = card.alloc_hbm(kU * 4u, &err);
    if (!hbm_exp_tbl.valid() || !hbm_eids.valid() ||
        !upload_to_hbm(card, hbm_exp_tbl.dev_va, exp_tbl.lo_hi_dwords.data(), exp_tbl.lo_hi_dwords.size() * 4u, &err)) {
        std::fprintf(stderr, "[FAIL] upload exp_tbl: %s\n", err.c_str());
        return 1;
    }

    const ge::MmeShapeKey shape_key{kM, kK, kN, ge::MmeDType::FP8_143, 0u, 1u, ge::MmeDType::BF16, 1u};
    const auto comp = ge::compile_gaudi2_mme_descriptor(shape_key);
    if (!comp.ok || !ge::validate_gaudi2_mme_desc(comp.tmpl, &err)) {
        std::fprintf(stderr, "[FAIL] compile native FP8 MME desc: %s\n", err.c_str());
        return 1;
    }

    auto cpu_gemm_ref = [&](uint32_t slot, uint32_t eid) -> std::vector<float> {
        std::vector<float> out(static_cast<size_t>(kM) * kN, 0.0f);
        const float* A = slot_a_f32[slot].data();
        const float* B = exp_f32[eid].data();
        for (uint32_t m = 0u; m < kM; ++m) {
            for (uint32_t n = 0u; n < kN; ++n) {
                float acc = 0.0f;
                for (uint32_t k = 0u; k < kK; ++k) acc += A[m * kK + k] * B[n * kK + k];
                out[m * kN + n] = acc;
            }
        }
        return out;
    };

    std::vector<banz_wave_mme::WaveMmeSlotBuffers> sbufs(kU);
    for (uint32_t s = 0u; s < kU; ++s) {
        sbufs[s].addr_a = hbm_a_slots.dev_va + static_cast<uint64_t>(s) * kM * kK;
        sbufs[s].addr_c = hbm_c_slots.dev_va + static_cast<uint64_t>(s) * kM * kN * 2u;
    }
    banz_moe_mme::BatchedMmeBuildOpts bopts{};
    bopts.omit_qman_delay      = true;
    bopts.inter_op_eng_barrier = false;
    bopts.delta_addr_only      = false;

    std::vector<uint8_t> wave_ecb_bytes;
    banz_wave_mme::WaveMmeEcbPlan wave_plan{};
    if (!banz_wave_mme::build_wave_mme_ecb_image(comp.tmpl, sbufs, exp_tbl.lookup_va(0u), bopts,
                                                 wave_ecb_bytes, wave_plan, &err)) {
        std::fprintf(stderr, "[FAIL] build_wave_mme_ecb_image: %s\n", err.c_str());
        return 1;
    }
    banz_moe_mme::StaticEcbImage wave_img{};
    if (!pools.upload_image(card, wave_ecb_bytes, ge::kScalGroupMme, wave_plan.dyn_off, wave_plan.stat_off,
                            wave_plan.eng_offset_chunks, wave_plan.single_static, /*prefer_hbm=*/true,
                            wave_img, &err)) {
        std::fprintf(stderr, "[FAIL] upload wave_img: %s\n", err.c_str());
        return 1;
    }
    auto hbm_patch_recs = card.alloc_hbm(wave_plan.records.size() * sizeof(banz_wave_mme::WaveMmePatchRecord), &err);
    if (!hbm_patch_recs.valid() ||
        !upload_to_hbm(card, hbm_patch_recs.dev_va, wave_plan.records.data(),
                       wave_plan.records.size() * sizeof(banz_wave_mme::WaveMmePatchRecord), &err)) {
        std::fprintf(stderr, "[FAIL] upload patch_records: %s\n", err.c_str());
        return 1;
    }

    banz_wave_mme::WavePatchLaunchConfig pcfg{};
    pcfg.kernel_text_hbm_va = hbm_patch_code.dev_va;
    pcfg.kernel_code_hash   = patch_code_hash;
    pcfg.expert_ids_va      = hbm_eids.dev_va;
    pcfg.expert_addr_tbl_va = hbm_exp_tbl.dev_va;
    pcfg.patch_records_va   = hbm_patch_recs.dev_va;
    pcfg.ecb_buf_va         = wave_img.exec_dev_va;
    pcfg.num_patches        = static_cast<uint32_t>(wave_plan.records.size());
    pcfg.num_slots          = kU;
    pcfg.num_experts        = kE;
    pcfg.ecb_num_dwords     = wave_plan.ecb_num_dwords;

    banz_moe_mme::StaticEcbImage sig_patch_img{};
    banz_wave_mme::WavePatchTpcEcbMeta sig_patch_meta{};
    if (!build_and_upload_sig_patch_ecb(card, pools, pcfg, fence, /*invalidate_icache=*/true,
                                        sig_patch_img, sig_patch_meta, &err)) {
        std::fprintf(stderr, "[FAIL] build_and_upload_sig_patch_ecb(P1): %s\n", err.c_str());
        return 1;
    }

    const auto ccb_cfg = banz_wave_mme::WaveSingleCcbConfig::from_card(card);
    banz_wave_mme::WaveSingleCcbStage p1_stage{};
    p1_stage.patch_tpc         = banz_wave_mme::WaveEcbDispatchRef::from_static_ecb(sig_patch_img);
    p1_stage.patch_active_tpcs = sig_patch_meta.active_tpcs;
    p1_stage.wave_mme          = banz_wave_mme::WaveEcbDispatchRef::from_static_ecb(wave_img);

    std::vector<std::vector<uint8_t>> p1_single_ccbs;
    banz_wave_mme::WaveSingleCcbBuildReport p1_brep{};
    banz_wave_mme::WaveSingleCcbVerifyReport p1_vrep{};
    if (!banz_wave_mme::build_wave_mme_dispatch_ccbs(
            banz_wave_mme::WaveMmeDispatchMode::kSingleCcbSchedFence,
            ccb_cfg, &fence, {p1_stage}, p1_single_ccbs, &p1_brep, &err) ||
        !banz_wave_mme::verify_wave_mme_single_ccb_packets(p1_single_ccbs[0], fence, 1u, &p1_vrep, &err)) {
        std::fprintf(stderr, "[FAIL] build/verify P1 single CCB: %s\n", err.c_str());
        return 1;
    }
    std::printf("[INFO] P1 Single-CCB verified pre-flight: %u B, active_tpcs=%u, target=%u, tail_reset=%d\n",
                p1_brep.total_ccb_bytes, sig_patch_meta.active_tpcs,
                static_cast<unsigned>(p1_brep.peak_sob_target), p1_brep.tail_sob_reset ? 1 : 0);

    constexpr uint16_t kSentinelBf16 = 0x4228u; // 42.0f
    std::vector<uint16_t> c_sentinel(static_cast<size_t>(kU) * kM * kN, kSentinelBf16);
    std::vector<uint16_t> c_got(static_cast<size_t>(kU) * kM * kN, 0u);

    auto run_p1_token = [&](const char* tok_name, const std::array<int32_t, kU>& eids, bool poison_ecb) -> bool {
        if (poison_ecb) {
            if (!poison_live_mme_ecb_for_p1_7(card, wave_ecb_bytes, wave_plan, exp_tbl,
                                              eids.data(), kU, wave_img.exec_dev_va, &err)) {
                std::fprintf(stderr, "[FAIL] %s poison_live_mme_ecb: %s\n", tok_name, err.c_str());
                return false;
            }
        }
        if (!upload_to_hbm(card, hbm_eids.dev_va, eids.data(), eids.size() * 4u, &err) ||
            !upload_to_hbm(card, hbm_c_slots.dev_va, c_sentinel.data(), c_sentinel.size() * 2u, &err)) {
            std::fprintf(stderr, "[FAIL] %s upload eids/sentinel: %s\n", tok_name, err.c_str());
            return false;
        }
        double us = 0.0;
        if (!run_ccb_list_sync(card, p1_single_ccbs, /*sync_every_ccb=*/true, &us, &err)) {
            std::fprintf(stderr, "[FAIL] %s single-CCB launch: %s\n", tok_name, err.c_str());
            return false;
        }
        if (!download_from_dev(card, c_got.data(), hbm_c_slots.dev_va, c_got.size() * 2u, &err)) {
            std::fprintf(stderr, "[FAIL] %s D2H C: %s\n", tok_name, err.c_str());
            return false;
        }
        bool ok = true;
        int lo_act_ok = 0, lo_act_tot = 0, hi_act_ok = 0, hi_act_tot = 0;
        int skip_ok = 0, skip_tot = 0;
        double min_cos = 1.0;
        float worst_max = 0.0f;
        for (uint32_t s = 0u; s < kU; ++s) {
            const uint16_t* got_s = c_got.data() + static_cast<size_t>(s) * kM * kN;
            if (eids[s] >= 0) {
                if (s < 4u) ++lo_act_tot; else ++hi_act_tot;
                const auto ref_s = cpu_gemm_ref(s, static_cast<uint32_t>(eids[s]));
                const AccStats st = compare_bf16_vs_f32(got_s, ref_s.data(), ref_s.size());
                min_cos = std::min(min_cos, st.cos_sim);
                worst_max = std::max(worst_max, st.max_abs);
                if (st.n_nan == 0u && st.cos_sim >= 0.9999) {
                    if (s < 4u) ++lo_act_ok; else ++hi_act_ok;
                } else {
                    ok = false;
                    std::fprintf(stderr, "  [FAIL] %s slot %u (eid=%d): cos=%.6f max=%.4f nan=%zu\n",
                                 tok_name, s, eids[s], st.cos_sim, st.max_abs, st.n_nan);
                }
            } else {
                ++skip_tot;
                size_t untouched = 0u;
                for (size_t i = 0u; i < static_cast<size_t>(kM) * kN; ++i) {
                    if (got_s[i] == kSentinelBf16) ++untouched;
                }
                if (untouched == static_cast<size_t>(kM) * kN) {
                    ++skip_ok;
                } else {
                    ok = false;
                    std::fprintf(stderr, "  [FAIL] %s NULL_DESC slot %u modified! untouched=%zu/%u\n",
                                 tok_name, s, untouched, kM * kN);
                }
            }
        }
        std::printf("[%s] %s (poison=%d, 1 CCB): slots0..3=%d/%d slots4..7=%d/%d (min_cos=%.6f, max=%.4f) | NULL_DESC=%d/%d | %.2f us\n",
                    ok ? "PASS" : "FAIL", tok_name, poison_ecb ? 1 : 0,
                    lo_act_ok, lo_act_tot, hi_act_ok, hi_act_tot,
                    min_cos, worst_max, skip_ok, skip_tot, us);
        std::fflush(stdout);
        return ok;
    };

    const std::array<int32_t, kU> tok1_ids = {3, 7, -1, 12, 0, -1, 15, 5};
    const std::array<int32_t, kU> tok2_ids = {14, -1, 9, 1, -1, 11, 2, -1};
    const std::array<int32_t, kU> tok3_ids = {8, 4, 13, 6, 10, 2, 0, 15};
    if (!run_p1_token("Token1_Poisoned_SingleCcb", tok1_ids, /*poison_ecb=*/true)) return 1;
    if (!run_p1_token("Token2_SwapReactivate_Poisoned_SingleCcb", tok2_ids, /*poison_ecb=*/true)) return 1;
    if (!run_p1_token("Token3_All8Active_Poisoned_SingleCcb", tok3_ids, /*poison_ecb=*/true)) return 1;
    // Also verify consecutive zero-poison back-to-back swap without host ECB touch (pure runtime path).
    if (!run_p1_token("Token4_ZeroHostEcbTouch_Swap_SingleCcb", tok1_ids, /*poison_ecb=*/false)) return 1;

    // ========================================================================
    // SUB-PROBE P2: Item #18 MME RMW BF16 ADD (0x03F0340D) inside ONE CCB!
    // ========================================================================
    std::printf("\n--- Sub-probe P2: MME RMW BF16 ADD (0x03F0340D) Poisoned Pre-Patch in ONE CCB ---\n");
    auto run_single_slot_hw = [&](uint32_t slot, uint32_t eid, std::vector<uint16_t>& out_bf16) -> bool {
        out_bf16.assign(static_cast<size_t>(kM) * kN, 0u);
        if (!card.launch_mme_sync(comp.tmpl,
                                  hbm_a_slots.dev_va + static_cast<uint64_t>(slot) * kM * kK,
                                  hbm_experts.dev_va + static_cast<uint64_t>(eid) * kExpertBytes,
                                  hbm_c_rmw.dev_va, nullptr, &err)) {
            return false;
        }
        return download_from_dev(card, out_bf16.data(), hbm_c_rmw.dev_va, out_bf16.size() * 2u, &err);
    };

    std::vector<banz_wave_mme::WaveMmeSlotBuffers> rmw_sbufs(kU);
    for (uint32_t s = 0u; s < kU; ++s) {
        rmw_sbufs[s].addr_a       = hbm_a_slots.dev_va + static_cast<uint64_t>(s) * kM * kK;
        rmw_sbufs[s].addr_c       = hbm_c_rmw.dev_va;
        rmw_sbufs[s].rmw_bf16_add = (s > 0u);
    }
    banz_moe_mme::BatchedMmeBuildOpts rmw_opts{};
    rmw_opts.omit_qman_delay      = true;
    rmw_opts.inter_op_eng_barrier = true;
    rmw_opts.delta_addr_only      = false;

    std::vector<uint8_t> rmw_ecb_bytes;
    banz_wave_mme::WaveMmeEcbPlan rmw_plan{};
    if (!banz_wave_mme::build_wave_mme_ecb_image(comp.tmpl, rmw_sbufs, exp_tbl.lookup_va(0u), rmw_opts,
                                                 rmw_ecb_bytes, rmw_plan, &err)) {
        std::fprintf(stderr, "[FAIL] build RMW wave ECB: %s\n", err.c_str());
        return 1;
    }
    banz_moe_mme::StaticEcbImage rmw_img{};
    if (!pools.upload_image(card, rmw_ecb_bytes, ge::kScalGroupMme, rmw_plan.dyn_off, rmw_plan.stat_off,
                            rmw_plan.eng_offset_chunks, rmw_plan.single_static, true, rmw_img, &err)) {
        std::fprintf(stderr, "[FAIL] upload rmw_img: %s\n", err.c_str());
        return 1;
    }
    auto hbm_rmw_recs = card.alloc_hbm(rmw_plan.records.size() * sizeof(banz_wave_mme::WaveMmePatchRecord), &err);
    if (!hbm_rmw_recs.valid() ||
        !upload_to_hbm(card, hbm_rmw_recs.dev_va, rmw_plan.records.data(),
                       rmw_plan.records.size() * sizeof(banz_wave_mme::WaveMmePatchRecord), &err)) {
        std::fprintf(stderr, "[FAIL] upload rmw_recs: %s\n", err.c_str());
        return 1;
    }

    banz_wave_mme::WavePatchLaunchConfig rmw_pcfg = pcfg;
    rmw_pcfg.patch_records_va = hbm_rmw_recs.dev_va;
    rmw_pcfg.ecb_buf_va       = rmw_img.exec_dev_va;
    rmw_pcfg.num_patches      = static_cast<uint32_t>(rmw_plan.records.size());
    rmw_pcfg.ecb_num_dwords   = rmw_plan.ecb_num_dwords;

    banz_moe_mme::StaticEcbImage rmw_sig_patch_img{};
    banz_wave_mme::WavePatchTpcEcbMeta rmw_sig_meta{};
    if (!build_and_upload_sig_patch_ecb(card, pools, rmw_pcfg, fence, /*invalidate_icache=*/false,
                                        rmw_sig_patch_img, rmw_sig_meta, &err)) {
        std::fprintf(stderr, "[FAIL] build_and_upload_sig_patch_ecb(RMW): %s\n", err.c_str());
        return 1;
    }
    banz_wave_mme::WaveSingleCcbStage rmw_stage{};
    rmw_stage.patch_tpc         = banz_wave_mme::WaveEcbDispatchRef::from_static_ecb(rmw_sig_patch_img);
    rmw_stage.patch_active_tpcs = rmw_sig_meta.active_tpcs;
    rmw_stage.wave_mme          = banz_wave_mme::WaveEcbDispatchRef::from_static_ecb(rmw_img);

    std::vector<std::vector<uint8_t>> rmw_single_ccbs;
    if (!banz_wave_mme::build_wave_mme_dispatch_ccbs(
            banz_wave_mme::WaveMmeDispatchMode::kSingleCcbSchedFence,
            ccb_cfg, &fence, {rmw_stage}, rmw_single_ccbs, nullptr, &err) ||
        !banz_wave_mme::verify_wave_mme_single_ccb_packets(rmw_single_ccbs[0], fence, 1u, nullptr, &err)) {
        std::fprintf(stderr, "[FAIL] build/verify RMW single CCB: %s\n", err.c_str());
        return 1;
    }

    auto verify_rmw_case = [&](const char* label, const std::array<int32_t, kU>& ids) -> bool {
        if (!banz_wave_mme::validate_wave_expert_ids_for_rmw(ids.data(), kU, kE, rmw_plan.rmw_bf16_add_enabled, &err)) {
            std::fprintf(stderr, "[FAIL] %s RMW compaction check: %s\n", label, err.c_str());
            return false;
        }
        std::vector<uint16_t> oracle(static_cast<size_t>(kM) * kN, 0u);
        std::vector<uint16_t> part;
        for (uint32_t s = 0u; s < kU; ++s) {
            if (ids[s] < 0) continue;
            if (!run_single_slot_hw(s, static_cast<uint32_t>(ids[s]), part)) {
                std::fprintf(stderr, "[FAIL] %s single-slot hw ref s=%u: %s\n", label, s, err.c_str());
                return false;
            }
            if (s == 0u) {
                oracle = part;
            } else {
                for (size_t i = 0u; i < oracle.size(); ++i) {
                    oracle[i] = f32_to_bf16_rne(bf16_to_f32(oracle[i]) + bf16_to_f32(part[i]));
                }
            }
        }
        // Poison RMW HBM output AND poison RMW live ECB slots 0..7!
        std::vector<uint16_t> rmw_sentinel(static_cast<size_t>(kM) * kN, kSentinelBf16);
        if (!poison_live_mme_ecb_for_p1_7(card, rmw_ecb_bytes, rmw_plan, exp_tbl,
                                          ids.data(), kU, rmw_img.exec_dev_va, &err) ||
            !upload_to_hbm(card, hbm_c_rmw.dev_va, rmw_sentinel.data(), rmw_sentinel.size() * 2u, &err) ||
            !upload_to_hbm(card, hbm_eids.dev_va, ids.data(), ids.size() * 4u, &err)) {
            std::fprintf(stderr, "[FAIL] %s poison/upload: %s\n", label, err.c_str());
            return false;
        }
        double us = 0.0;
        if (!run_ccb_list_sync(card, rmw_single_ccbs, /*sync_every_ccb=*/true, &us, &err)) {
            std::fprintf(stderr, "[FAIL] %s single-CCB RMW launch: %s\n", label, err.c_str());
            return false;
        }
        std::vector<uint16_t> got(static_cast<size_t>(kM) * kN, 0u);
        if (!download_from_dev(card, got.data(), hbm_c_rmw.dev_va, got.size() * 2u, &err)) {
            std::fprintf(stderr, "[FAIL] %s D2H RMW: %s\n", label, err.c_str());
            return false;
        }
        const AccStats st = compare_bf16_vs_bf16(got.data(), oracle.data(), oracle.size());
        const bool ok = (st.exact_bf16 == st.total && st.n_nan == 0u);
        std::printf("[%s] %s (1 CCB, poisoned): bit_exact=%zu/%zu (max_abs=%.6f, cos=%.6f) | %.2f us\n",
                    ok ? "PASS" : "FAIL", label, st.exact_bf16, st.total, st.max_abs, st.cos_sim, us);
        std::fflush(stdout);
        return ok;
    };

    if (!verify_rmw_case("RMW_BF16_ADD_8Active_SingleCcb", {7, 2, 13, 0, 10, 5, 14, 3})) return 1;
    if (!verify_rmw_case("RMW_BF16_ADD_5Active_3NullDesc_SingleCcb", {4, 11, 1, 9, 15, -1, -1, -1})) return 1;

    // Free P1/P2 pool images & HBM buffers before running full-model benchmark.
    pools.free_image(wave_img);
    pools.free_image(sig_patch_img);
    pools.free_image(rmw_img);
    pools.free_image(rmw_sig_patch_img);
    card.free_hbm(hbm_patch_recs);
    card.free_hbm(hbm_rmw_recs);
    card.free_hbm(hbm_experts);
    card.free_hbm(hbm_a_slots);
    card.free_hbm(hbm_c_slots);
    card.free_hbm(hbm_c_rmw);
    card.free_hbm(hbm_exp_tbl);
    card.free_hbm(hbm_eids);

    // ========================================================================
    // SUB-PROBE P3: Direct A/B Timing Comparison:
    //   `kSeparateCcbDispatch` vs `kSingleCcbSchedFence` across 1L AND 40L Qwen4 / 42L GLM-5.3
    //   for `T = {1, 8, 16, 32}`!
    // ========================================================================
    if (!skip_bench) {
        std::printf("\n--- Sub-probe P3: kSeparateCcbDispatch vs kSingleCcbSchedFence (1L & 40L/42L, T=1,8,16,32) ---\n");
        std::printf("%-18s %2s %3s %3s | %10s %10s %7s | %10s %10s %7s | %7s\n",
                    "Model", "T", "U", "Act",
                    "1L_Sep(us)", "1L_PthA", "1L_Spd",
                    "All_Sep(ms)", "All_PthA", "All_Spd", "CCB_KB");
        std::printf("--------------------------------------------------------------------------------------------------------\n");
        std::fflush(stdout);

        const std::array<banz_wave_mme::WaveMoeModelSpec, 2> models = {
            banz_wave_mme::WaveMoeModelSpec::qwen4_35b_tp1(),
            banz_wave_mme::WaveMoeModelSpec::glm53_flash_tp4(),
        };
        const std::array<uint32_t, 4> ts = {1u, 8u, 16u, 32u};

        for (const auto& mspec : models) {
            const uint32_t H  = mspec.hidden_size;
            const uint32_t EF = mspec.expert_inter_size;
            const uint32_t E  = mspec.num_experts;
            const uint32_t L  = mspec.num_moe_layers;
            const uint64_t gu_stride = 2ULL * EF * H;
            const uint64_t dn_stride = 1ULL * H * EF;

            constexpr uint32_t kMaxBenchU = 176u;
            constexpr uint32_t kBenchM    = 8u;
            auto hbm_gu_pool = card.alloc_hbm(gu_stride * E, &err);
            auto hbm_dn_pool = card.alloc_hbm(dn_stride * E, &err);
            auto hbm_x       = card.alloc_hbm(static_cast<uint64_t>(kMaxBenchU) * kBenchM * H, &err);
            auto hbm_gu      = card.alloc_hbm(static_cast<uint64_t>(kMaxBenchU) * kBenchM * (2u * EF) * 2u, &err);
            auto hbm_m       = card.alloc_hbm(static_cast<uint64_t>(kMaxBenchU) * kBenchM * EF, &err);
            auto hbm_dn      = card.alloc_hbm(static_cast<uint64_t>(kMaxBenchU) * kBenchM * H * 2u, &err);
            auto hbm_b_eids  = card.alloc_hbm(kMaxBenchU * 4u, &err);

            banz_wave_mme::PinnedExpertAddrTable gu_tbl{}, dn_tbl{};
            if (!banz_wave_mme::build_pinned_expert_table(hbm_gu_pool.dev_va, gu_stride, E, gu_tbl, &err) ||
                !banz_wave_mme::build_pinned_expert_table(hbm_dn_pool.dev_va, dn_stride, E, dn_tbl, &err)) {
                std::fprintf(stderr, "[FAIL] P3 build_pinned_expert_table %s: %s\n", mspec.name, err.c_str());
                return 1;
            }
            auto hbm_gu_tbl = card.alloc_hbm(gu_tbl.lo_hi_dwords.size() * 4u, &err);
            auto hbm_dn_tbl = card.alloc_hbm(dn_tbl.lo_hi_dwords.size() * 4u, &err);
            if (!hbm_gu_pool.valid() || !hbm_dn_pool.valid() || !hbm_x.valid() || !hbm_gu.valid() ||
                !hbm_m.valid() || !hbm_dn.valid() || !hbm_b_eids.valid() ||
                !hbm_gu_tbl.valid() || !hbm_dn_tbl.valid() ||
                !upload_to_hbm(card, hbm_gu_tbl.dev_va, gu_tbl.lo_hi_dwords.data(), gu_tbl.lo_hi_dwords.size() * 4u, &err) ||
                !upload_to_hbm(card, hbm_dn_tbl.dev_va, dn_tbl.lo_hi_dwords.data(), dn_tbl.lo_hi_dwords.size() * 4u, &err)) {
                std::fprintf(stderr, "[FAIL] P3 alloc/upload %s: %s\n", mspec.name, err.c_str());
                return 1;
            }

            const auto gu_comp = ge::compile_gaudi2_mme_descriptor(
                ge::MmeShapeKey{kBenchM, H, 2u * EF, ge::MmeDType::FP8_143, 0u, 1u, ge::MmeDType::BF16, 1u});
            const auto dn_comp = ge::compile_gaudi2_mme_descriptor(
                ge::MmeShapeKey{kBenchM, EF, H, ge::MmeDType::FP8_143, 0u, 1u, ge::MmeDType::BF16, 1u});
            if (!gu_comp.ok || !dn_comp.ok) {
                std::fprintf(stderr, "[FAIL] P3 native MME compile %s\n", mspec.name);
                return 1;
            }

            banz_wave_mme::WaveMmeMoeTimingModel tmodel(mspec);

            for (uint32_t T : ts) {
                const uint32_t exp_act = std::min<uint32_t>(
                    E, static_cast<uint32_t>(std::llround(tmodel.expected_unique_experts(T))));
                const uint32_t U = std::min<uint32_t>(kMaxBenchU, ((exp_act + 7u) / 8u) * 8u);
                const uint32_t act = std::min(exp_act, U);

                std::vector<banz_wave_mme::WaveMmeSlotBuffers> gu_slots(U), dn_slots(U);
                for (uint32_t s = 0u; s < U; ++s) {
                    gu_slots[s].addr_a = hbm_x.dev_va  + static_cast<uint64_t>(s) * kBenchM * H;
                    gu_slots[s].addr_c = hbm_gu.dev_va + static_cast<uint64_t>(s) * kBenchM * (2u * EF) * 2u;
                    dn_slots[s].addr_a = hbm_m.dev_va  + static_cast<uint64_t>(s) * kBenchM * EF;
                    dn_slots[s].addr_c = hbm_dn.dev_va + static_cast<uint64_t>(s) * kBenchM * H * 2u;
                }
                banz_moe_mme::BatchedMmeBuildOpts bo{};
                bo.omit_qman_delay      = true;
                bo.inter_op_eng_barrier = false;
                bo.delta_addr_only      = false;

                std::vector<uint8_t> gu_bytes, dn_bytes;
                banz_wave_mme::WaveMmeEcbPlan gu_plan{}, dn_plan{};
                if (!banz_wave_mme::build_wave_mme_ecb_image(gu_comp.tmpl, gu_slots, gu_tbl.lookup_va(0u), bo,
                                                             gu_bytes, gu_plan, &err) ||
                    !banz_wave_mme::build_wave_mme_ecb_image(dn_comp.tmpl, dn_slots, dn_tbl.lookup_va(0u), bo,
                                                             dn_bytes, dn_plan, &err)) {
                    std::fprintf(stderr, "[FAIL] P3 build wave ECB %s T=%u: %s\n", mspec.name, T, err.c_str());
                    return 1;
                }

                auto hbm_gu_recs = card.alloc_hbm(gu_plan.records.size() * sizeof(banz_wave_mme::WaveMmePatchRecord), &err);
                auto hbm_dn_recs = card.alloc_hbm(dn_plan.records.size() * sizeof(banz_wave_mme::WaveMmePatchRecord), &err);
                if (!hbm_gu_recs.valid() || !hbm_dn_recs.valid() ||
                    !upload_to_hbm(card, hbm_gu_recs.dev_va, gu_plan.records.data(),
                                   gu_plan.records.size() * sizeof(banz_wave_mme::WaveMmePatchRecord), &err) ||
                    !upload_to_hbm(card, hbm_dn_recs.dev_va, dn_plan.records.data(),
                                   dn_plan.records.size() * sizeof(banz_wave_mme::WaveMmePatchRecord), &err)) {
                    std::fprintf(stderr, "[FAIL] P3 upload patch recs %s T=%u: %s\n", mspec.name, T, err.c_str());
                    return 1;
                }

                std::vector<int32_t> eids(U, -1);
                for (uint32_t s = 0u; s < act; ++s) {
                    eids[s] = static_cast<int32_t>((s * 37u + 5u) % E);
                }
                if (!upload_to_hbm(card, hbm_b_eids.dev_va, eids.data(), U * 4u, &err)) {
                    std::fprintf(stderr, "[FAIL] P3 upload eids %s T=%u: %s\n", mspec.name, T, err.c_str());
                    return 1;
                }

                // Allocate `L` disjoint (GU, DN) wave ECB images + signaling TPC patch ECB images so ALL
                // `2*L` stages execute inside ONE single `compute0` CCB with ZERO in-flight ECB aliasing!
                std::vector<banz_moe_mme::StaticEcbImage> gu_imgs(L), dn_imgs(L);
                std::vector<banz_moe_mme::StaticEcbImage> gu_pat_imgs(L), dn_pat_imgs(L);
                std::vector<banz_wave_mme::WaveSingleCcbStage> all_stages;
                all_stages.reserve(static_cast<size_t>(L) * 2u);

                for (uint32_t l = 0u; l < L; ++l) {
                    if (!pools.upload_image(card, gu_bytes, ge::kScalGroupMme, gu_plan.dyn_off, gu_plan.stat_off,
                                            gu_plan.eng_offset_chunks, gu_plan.single_static, true, gu_imgs[l], &err) ||
                        !pools.upload_image(card, dn_bytes, ge::kScalGroupMme, dn_plan.dyn_off, dn_plan.stat_off,
                                            dn_plan.eng_offset_chunks, dn_plan.single_static, true, dn_imgs[l], &err)) {
                        std::fprintf(stderr, "[FAIL] P3 upload layer %u wave ECB %s T=%u: %s\n",
                                     l, mspec.name, T, err.c_str());
                        return 1;
                    }

                    banz_wave_mme::WavePatchLaunchConfig gu_pc{};
                    gu_pc.kernel_text_hbm_va = hbm_patch_code.dev_va;
                    gu_pc.kernel_code_hash   = patch_code_hash;
                    gu_pc.expert_ids_va      = hbm_b_eids.dev_va;
                    gu_pc.expert_addr_tbl_va = hbm_gu_tbl.dev_va;
                    gu_pc.patch_records_va   = hbm_gu_recs.dev_va;
                    gu_pc.ecb_buf_va         = gu_imgs[l].exec_dev_va;
                    gu_pc.num_patches        = static_cast<uint32_t>(gu_plan.records.size());
                    gu_pc.num_slots          = U;
                    gu_pc.num_experts        = E;
                    gu_pc.ecb_num_dwords     = gu_plan.ecb_num_dwords;

                    banz_wave_mme::WavePatchLaunchConfig dn_pc = gu_pc;
                    dn_pc.expert_addr_tbl_va = hbm_dn_tbl.dev_va;
                    dn_pc.patch_records_va   = hbm_dn_recs.dev_va;
                    dn_pc.ecb_buf_va         = dn_imgs[l].exec_dev_va;
                    dn_pc.num_patches        = static_cast<uint32_t>(dn_plan.records.size());
                    dn_pc.ecb_num_dwords     = dn_plan.ecb_num_dwords;

                    banz_wave_mme::WavePatchTpcEcbMeta gu_pm{}, dn_pm{};
                    if (!build_and_upload_sig_patch_ecb(card, pools, gu_pc, fence, false, gu_pat_imgs[l], gu_pm, &err) ||
                        !build_and_upload_sig_patch_ecb(card, pools, dn_pc, fence, false, dn_pat_imgs[l], dn_pm, &err)) {
                        std::fprintf(stderr, "[FAIL] P3 upload layer %u patch ECB %s T=%u: %s\n",
                                     l, mspec.name, T, err.c_str());
                        return 1;
                    }

                    banz_wave_mme::WaveSingleCcbStage st_gu{};
                    st_gu.patch_tpc         = banz_wave_mme::WaveEcbDispatchRef::from_static_ecb(gu_pat_imgs[l]);
                    st_gu.patch_active_tpcs = gu_pm.active_tpcs;
                    st_gu.wave_mme          = banz_wave_mme::WaveEcbDispatchRef::from_static_ecb(gu_imgs[l]);
                    st_gu.layer_index       = l;
                    st_gu.is_down_wave      = false;

                    banz_wave_mme::WaveSingleCcbStage st_dn{};
                    st_dn.patch_tpc         = banz_wave_mme::WaveEcbDispatchRef::from_static_ecb(dn_pat_imgs[l]);
                    st_dn.patch_active_tpcs = dn_pm.active_tpcs;
                    st_dn.wave_mme          = banz_wave_mme::WaveEcbDispatchRef::from_static_ecb(dn_imgs[l]);
                    st_dn.layer_index       = l;
                    st_dn.is_down_wave      = true;

                    all_stages.push_back(st_gu);
                    all_stages.push_back(st_dn);
                }

                // Build 1L (2 stages) AND AllL (2*L stages) CCBs for BOTH modes!
                std::vector<banz_wave_mme::WaveSingleCcbStage> one_layer_stages = {all_stages[0], all_stages[1]};
                std::vector<std::vector<uint8_t>> sep_1l, path_a_1l, sep_all, path_a_all;
                banz_wave_mme::WaveSingleCcbBuildReport brep_all{};
                if (!banz_wave_mme::build_wave_mme_dispatch_ccbs(
                        banz_wave_mme::WaveMmeDispatchMode::kSeparateCcbDispatch,
                        ccb_cfg, nullptr, one_layer_stages, sep_1l, nullptr, &err) ||
                    !banz_wave_mme::build_wave_mme_dispatch_ccbs(
                        banz_wave_mme::WaveMmeDispatchMode::kSingleCcbSchedFence,
                        ccb_cfg, &fence, one_layer_stages, path_a_1l, nullptr, &err) ||
                    !banz_wave_mme::build_wave_mme_dispatch_ccbs(
                        banz_wave_mme::WaveMmeDispatchMode::kSeparateCcbDispatch,
                        ccb_cfg, nullptr, all_stages, sep_all, nullptr, &err) ||
                    !banz_wave_mme::build_wave_mme_dispatch_ccbs(
                        banz_wave_mme::WaveMmeDispatchMode::kSingleCcbSchedFence,
                        ccb_cfg, &fence, all_stages, path_a_all, &brep_all, &err)) {
                    std::fprintf(stderr, "[FAIL] P3 build dispatch CCBs %s T=%u: %s\n", mspec.name, T, err.c_str());
                    return 1;
                }
                if (!banz_wave_mme::verify_wave_mme_single_ccb_packets(path_a_1l[0], fence, 2u, nullptr, &err) ||
                    !banz_wave_mme::verify_wave_mme_single_ccb_packets(path_a_all[0], fence, 2u * L, nullptr, &err)) {
                    std::fprintf(stderr, "[FAIL] P3 pre-flight verify %s T=%u: %s\n", mspec.name, T, err.c_str());
                    return 1;
                }

                // Warmup + benchmark 1L (20 iters) and AllL (10 iters).
                // Note: `sep_1l` / `sep_all` use `sync_every_ccb=true` (safe P1-7 separate-CCB wait);
                // `path_a_1l` / `path_a_all` are ALREADY ONE single CCB (zero mid-waits!).
                for (int w = 0; w < 3; ++w) {
                    if (!run_ccb_list_sync(card, sep_1l, true, nullptr, &err) ||
                        !run_ccb_list_sync(card, path_a_1l, true, nullptr, &err) ||
                        !run_ccb_list_sync(card, sep_all, true, nullptr, &err) ||
                        !run_ccb_list_sync(card, path_a_all, true, nullptr, &err)) {
                        std::fprintf(stderr, "[FAIL] P3 warmup %s T=%u: %s\n", mspec.name, T, err.c_str());
                        return 1;
                    }
                }
                std::vector<double> v_1l_sep, v_1l_pa, v_all_sep, v_all_pa;
                v_1l_sep.reserve(20); v_1l_pa.reserve(20);
                for (int it = 0; it < 20; ++it) {
                    double us_s = 0.0, us_a = 0.0;
                    if (!run_ccb_list_sync(card, sep_1l, true, &us_s, &err) ||
                        !run_ccb_list_sync(card, path_a_1l, true, &us_a, &err)) {
                        std::fprintf(stderr, "[FAIL] P3 1L bench %s T=%u: %s\n", mspec.name, T, err.c_str());
                        return 1;
                    }
                    v_1l_sep.push_back(us_s);
                    v_1l_pa.push_back(us_a);
                }
                v_all_sep.reserve(10); v_all_pa.reserve(10);
                for (int it = 0; it < 10; ++it) {
                    double us_s = 0.0, us_a = 0.0;
                    if (!run_ccb_list_sync(card, sep_all, true, &us_s, &err) ||
                        !run_ccb_list_sync(card, path_a_all, true, &us_a, &err)) {
                        std::fprintf(stderr, "[FAIL] P3 AllL bench %s T=%u: %s\n", mspec.name, T, err.c_str());
                        return 1;
                    }
                    v_all_sep.push_back(us_s / 1000.0);
                    v_all_pa.push_back(us_a / 1000.0);
                }

                const double p50_1l_sep  = percentile(v_1l_sep, 0.50);
                const double p50_1l_pa   = percentile(v_1l_pa, 0.50);
                const double p50_all_sep = percentile(v_all_sep, 0.50);
                const double p50_all_pa  = percentile(v_all_pa, 0.50);
                std::printf("%-18s %2u %3u %3u | %10.2f %10.2f %6.2fx | %10.3f %10.3f %6.2fx | %6.1fK\n",
                            mspec.name, T, U, act,
                            p50_1l_sep, p50_1l_pa, (p50_1l_pa > 0.0 ? p50_1l_sep / p50_1l_pa : 0.0),
                            p50_all_sep, p50_all_pa, (p50_all_pa > 0.0 ? p50_all_sep / p50_all_pa : 0.0),
                            static_cast<double>(brep_all.total_ccb_bytes) / 1024.0);
                std::fflush(stdout);

                for (uint32_t l = 0u; l < L; ++l) {
                    pools.free_image(gu_imgs[l]);
                    pools.free_image(dn_imgs[l]);
                    pools.free_image(gu_pat_imgs[l]);
                    pools.free_image(dn_pat_imgs[l]);
                }
                card.free_hbm(hbm_gu_recs);
                card.free_hbm(hbm_dn_recs);
            }

            card.free_hbm(hbm_gu_pool);
            card.free_hbm(hbm_dn_pool);
            card.free_hbm(hbm_x);
            card.free_hbm(hbm_gu);
            card.free_hbm(hbm_m);
            card.free_hbm(hbm_dn);
            card.free_hbm(hbm_b_eids);
            card.free_hbm(hbm_gu_tbl);
            card.free_hbm(hbm_dn_tbl);
        }
    }

    card.free_hbm(hbm_patch_code);
    card.close();
    std::printf("\n[W16-F PATH A PROBE SUMMARY] ALL_PASS\n");
    return 0;
}
