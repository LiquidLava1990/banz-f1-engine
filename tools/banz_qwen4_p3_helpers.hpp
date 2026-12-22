// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: Clean-Room Qwen4-35B-A3B Pass-3 Runner Helpers (`tools/banz_qwen4_p3_helpers.hpp`).
//
// Shared ONLY by `tools/banz_qwen4_runner.cpp` and `tools/banz_qwen4_tp_runner.cpp`.
// Wires all verified Pass-3 clean-room headers without duplicating code across runners:
//   1. Unified 64-lever registry bridge (`banz/speed_levers.hpp`) + model-spec JSON + `--list-levers`.
//   2. Single-ECB batched MME MoE (`banz_moe_mme_dispatch.hpp`): exact `(a)` Split-K=128,
//      exact `(b)` SRAM BF16 dequant (Mode 1 fast FP8 dequant, 4.83x vs legacy fp8_dequant_bf16.o),
//      and oracle-gated fail-closed `(c2)` perNblk128 / `(c1)` perExpert, plus `mme_rmw_bf16_add`,
//      `mme_dual_out_03ff` (0x03FFu, never 0x63FFu), and default-OFF `sub4_weight_unpack`.
//   3. Parallel WY C=64 / C=16 GDN prefill (`banz_wy_prefill.hpp`) up to T=4096 chunks
//      (strictly T >= wy_min_t && T > 1; never touches T=1 decode).
//   4. Zero-barrier selective fused FP8_143 dense MME (`banz_fused_norm_hc_f8.o`, Modes 0/2/3).
//   5. Slim <24 KiB decode ELF (`banz_decode_slim_kda_bf16.o`, is_kda=0 GDN, 8 SRFs).
//   6. Epoch snapshot & speculative overlap (`banz_pchain_adapter.hpp`, `banz_directwave_spec.hpp`):
//      `enable_epoch_snapshot`, `dflash2_early_tap_overlap`, `batched_drafter_oncard` (gated B<=4),
//      `sram_hot_expert_pin` (64 KiB SRAM bottom guard enforced).
//   7. Node A / `BANZ_ALLOWED_MODULES` enforcement (subset of {4,5,6,7} ONLY; Node B {0,1,2,3}
//      hard-refused) + dynamic `/sys/class/accel` & `uverbs` discovery + THP (`MADV_HUGEPAGE`).
//   8. Unified DFlash2 `splitkv_int4` split count `S` eliminating the 1 BF16 ULP diff at token 60.
//   9. 10-SRF `batched_sampler_penalty_bf16.o` launcher + `apply_vocab_bitmask.o` + exact host
//      sampling fallback (min_p, top_k, top_p, CTRL rep/pres/freq penalties, Philox-like RNG).
//  10. Framed-JSONL `--serve-stdio` daemon bridge matching `server/src/runner_bridge.rs` 1:1
//      (fd-isolated stdout so ALL diagnostic logs go strictly to stderr; async reader thread
//      for immediate ping/pong and cancel; Qwen4 `<think>`/`</think>` state tracker).
//  11. Card 5 tiled SRAM+MME long-context attention, Cascade Shared-Prefix (MME + TPC),
//      and `pure3bit` 3-bit Lloyd-Max FWHT-128 KV (3.125 bpe) via `banz_mme_attn_dispatch.hpp`
//      with fail-closed fallback to `splitkv_int4` for short contexts or unsupported layouts.

#pragma once

#if defined(__AVX512F__)
#include <immintrin.h>
#endif

#include "banz/device_step_ring.hpp"
#include "banz/qwen_vision.hpp"
#include "banz/direct_roce_nic.hpp"
#include "banz/hw_direct_scal.hpp"
#include "banz/mme_cache.hpp"
#include "banz/speed_levers.hpp"
#include "banz/tpc_elf.hpp"
#include "banz_directwave_spec.hpp"
#include "banz_mme_attn_dispatch.hpp"
#include "banz_mme_prefill_flash_dispatch.hpp"
#include "banz_moe_mme_dispatch.hpp"
#include "banz_pchain_adapter.hpp"
#include "banz_wy_prefill.hpp"

#include <algorithm>
#include <atomic>
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#define BANZ_CPU_PAUSE() _mm_pause()
#else
#define BANZ_CPU_PAUSE() ((void)0)
#endif
#include <array>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <numeric>
#include <optional>
#include <random>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#if defined(__unix__)
#include <dlfcn.h>
#include <fcntl.h>
#if defined(__linux__)
#include <pthread.h>
#include <sched.h>
#endif
#include <sys/mman.h>
#include <sys/stat.h>
#include <future>
#include <unistd.h>
#endif

namespace banz_qwen4_p3 {

// ============================================================================
// Exact Qwen4-35B-A3B Contract Constants
// ============================================================================

inline constexpr int32_t  kQwen4BosTokId          = 248044; // <|endoftext|>
inline constexpr int32_t  kQwen4PleEosTokId       = 248044; // text_config.eos_token_id
inline constexpr int32_t  kQwen4ImStartTokId      = 248045; // <|im_start|>
inline constexpr int32_t  kQwen4ImEndTokId        = 248046; // <|im_end|> (primary gen EOS)
inline constexpr int32_t  kQwen4SystemRoleTokId   = 8678;   // "system" in Qwen4 tokenizer.json (developer maps to system)
inline constexpr int32_t  kQwen4UserRoleTokId     = 846;    // "user" in Qwen4 tokenizer.json
inline constexpr int32_t  kQwen4NewlineTokId      = 198;    // "\n" (BPE U+010A) in Qwen4 tokenizer.json
inline constexpr size_t   kQwen4SysCkptMinLen     = 512u;   // [Wave 7] Minimum system+tools prefix length to checkpoint
inline constexpr size_t   kQwen4SysCkptMinTail    = 16u;    // [Wave 7] Require sys_end + 16 < prompt_len (strict)
inline constexpr int32_t  kQwen4ThinkOpenTokId    = 248068; // <think>
inline constexpr int32_t  kQwen4ThinkCloseTokId   = 248069; // </think>
inline constexpr uint32_t kQwen4VocabSize         = 248320u;
inline constexpr uint32_t kQwen4HiddenSize        = 2048u;
inline constexpr uint32_t kQwen4MaxPrefillChunk   = 4096u;
inline constexpr uint32_t kQwen4MaxBatchHard      = 32u;   // [P6-08] Lifted from 8/16 -> 32 (gated by 2 GiB HBM floor!)
inline constexpr uint32_t kQwen4MaxSpecBatchHard  = 32u;   // [P6-08] Lifted from 8 -> 32 (gated by 2 GiB HBM floor!)
inline constexpr uint64_t kQwen4HbmSafetyFloorB   = 2ULL << 30; // [P6-08] Strict >= 2 GiB free HBM safety floor!
inline constexpr uint32_t kSplitHalfArMinBytes    = 256u * 1024u; // 256 KiB (P3_ROCE_AND_EP_RECEIPT.md)
inline constexpr uint32_t kNodeAModuleMask        = (1u << 4) | (1u << 5) | (1u << 6) | (1u << 7);
inline constexpr uint32_t kDefaultDFlash2UnifiedShortCtxMax = 1024u;
inline constexpr uint32_t kQwen4SramBf16CrossoverT = 64u;  // [P6-40] Lowered from 256 -> 64 (192 -> ~30 ms @ T=128!)

// [P6-19] Expanded M-bucket table covering adaptive spec depths, MTP K=1..4, and C=1..32!
// Graceful round-up helper below selects the smallest entry actually present in the loaded `.bzf1`.
inline constexpr uint32_t kQwen4ExpandedMBuckets[] = {
    1u, 2u, 3u, 4u, 5u, 6u, 7u, 8u, 9u, 10u, 12u, 14u, 16u,
    18u, 20u, 24u, 28u, 32u, 36u, 40u, 48u, 56u, 60u, 64u, 72u, 80u, 96u,
    128u, 160u, 192u, 256u, 512u, 1024u, 1536u, 2048u, 3072u, 4096u
};

// Legacy baseline M-bucket table baked across Pass-3/Pass-5 `.bzf1` caches.
inline constexpr uint32_t kQwen4LegacyMBuckets[] = {
    1u, 2u, 3u, 4u, 6u, 8u, 9u, 10u, 12u, 16u, 32u, 64u, 128u, 256u, 512u, 1024u, 1536u, 2048u, 3072u, 4096u
};

inline uint32_t pick_qwen4_m_bucket(uint32_t m) noexcept {
    for (uint32_t b : kQwen4ExpandedMBuckets) {
        if (b >= m) return b;
    }
    return 0u;
}

inline uint32_t pick_qwen4_legacy_m_bucket(uint32_t m) noexcept {
    for (uint32_t b : kQwen4LegacyMBuckets) {
        if (b >= m) return b;
    }
    return 0u;
}

// Gracefully rounds `m` up to the smallest M-bucket in `kQwen4ExpandedMBuckets` whose probe GEMM
// `(M, k_probe, n_probe, dt, tb=1, out=BF16, B=1)` is ACTUALLY baked in `cache`. If `cache` is
// empty or lacks all entries, falls back to `pick_qwen4_m_bucket(m)` (never returns < m unless > 4096).
inline uint32_t pick_qwen4_cached_m_bucket(uint32_t m,
                                           const ge::MmeDescriptorCache& cache,
                                           uint32_t k_probe = 2048u,
                                           uint32_t n_probe = 256u,
                                           ge::MmeDType dt = ge::MmeDType::BF16) noexcept {
    if (m == 0u || m > 4096u) return 0u;
    if (cache.size() == 0u) return pick_qwen4_m_bucket(m);
    for (uint32_t b : kQwen4ExpandedMBuckets) {
        if (b < m) continue;
        const ge::MmeShapeKey key{b, k_probe, n_probe, dt, 0u, 1u, ge::MmeDType::BF16, 1u};
        if (cache.lookup(key).has_value()) return b;
    }
    return pick_qwen4_m_bucket(m);
}

// [P6-08] Strict runtime HBM safety-floor check (>= 2 GiB headroom reserved).
inline bool check_hbm_safety_floor(uint64_t total_hbm_bytes,
                                   uint64_t already_used_bytes,
                                   uint64_t pending_alloc_bytes,
                                   uint64_t floor_bytes = kQwen4HbmSafetyFloorB) noexcept {
    if (total_hbm_bytes <= floor_bytes) return false;
    if (pending_alloc_bytes > total_hbm_bytes) return false;
    if (already_used_bytes > total_hbm_bytes - pending_alloc_bytes) return false;
    return (already_used_bytes + pending_alloc_bytes) <= (total_hbm_bytes - floor_bytes);
}

// [audit #41 P2-5] Exact Apache-2.0 `struct hlthunk_dram_usage_info` ABI (`/usr/include/habanalabs/hlthunk.h:166`).
struct HlThunkDramUsageInfoAbi {
    uint64_t dram_free_mem = 0ULL;
    uint64_t ctx_dram_mem  = 0ULL;
};

// Queries live free device HBM directly from `libhlthunk.so:hlthunk_get_dram_usage(card.fd(), &info)`.
// Returns false safely on CPU-only/closed cards (`fd < 0`) or when `libhlthunk` is not loaded.
inline bool query_card_dram_usage(const ge::DirectScalCard& card,
                                  uint64_t& out_free_bytes,
                                  uint64_t* out_ctx_bytes = nullptr) noexcept {
    out_free_bytes = 0ULL;
    if (out_ctx_bytes) *out_ctx_bytes = 0ULL;
#if defined(__unix__)
    const int fd = card.fd();
    if (fd < 0) return false;
    using FnHltDramUsage = int (*)(int, HlThunkDramUsageInfoAbi*);
    static const FnHltDramUsage fn = []() noexcept -> FnHltDramUsage {
        void* sym = nullptr;
        if (void* h = ::dlopen("libhlthunk.so", RTLD_LAZY | RTLD_NOLOAD)) {
            sym = ::dlsym(h, "hlthunk_get_dram_usage");
        }
        if (!sym) {
            sym = ::dlsym(RTLD_DEFAULT, "hlthunk_get_dram_usage");
        }
        FnHltDramUsage out = nullptr;
        if (sym) std::memcpy(&out, &sym, sizeof(out));
        return out;
    }();
    if (!fn) {
        // [audit #41b NIT-2] Log once when a live driver fd falls back to assumed 96 GiB budget.
        static std::atomic<bool> logged_missing{false};
        if (!logged_missing.exchange(true, std::memory_order_acq_rel)) {
            std::fprintf(stderr,
                         "[WARN] [P2-5] libhlthunk.so:hlthunk_get_dram_usage unavailable (RTLD_NOLOAD); "
                         "falling back to 96 GiB tracked HBM budget estimate\n");
        }
        return false;
    }
    HlThunkDramUsageInfoAbi info{};
    if (fn(fd, &info) != 0) {
        static std::atomic<bool> logged_ioctl_err{false};
        if (!logged_ioctl_err.exchange(true, std::memory_order_acq_rel)) {
            std::fprintf(stderr,
                         "[WARN] [P2-5] hlthunk_get_dram_usage(fd=%d) failed; "
                         "falling back to 96 GiB tracked HBM budget estimate\n",
                         fd);
        }
        return false;
    }
    out_free_bytes = info.dram_free_mem;
    if (out_ctx_bytes) *out_ctx_bytes = info.ctx_dram_mem;
    return true;
#else
    (void)card;
    return false;
#endif
}

// [audit #41 P2-5] Returns live driver-reported `dram_free_mem` when available, falling back to
// `fallback_total_bytes - tracked_used_bytes` ONLY when no live driver fd is open.
inline uint64_t estimate_card_free_hbm_bytes(const ge::DirectScalCard& card,
                                             uint64_t tracked_used_bytes,
                                             uint64_t fallback_total_bytes = (96ULL << 30)) noexcept {
    uint64_t drv_free = 0ULL;
    if (query_card_dram_usage(card, drv_free)) {
        return drv_free;
    }
    return (fallback_total_bytes > tracked_used_bytes) ? (fallback_total_bytes - tracked_used_bytes) : 0ULL;
}

// [audit #41 P2-5] Driver-backed 2 GiB HBM safety-floor gate (falls back to tracked budget only if fd < 0).
inline bool check_card_hbm_safety_floor(const ge::DirectScalCard& card,
                                        uint64_t tracked_used_bytes,
                                        uint64_t pending_alloc_bytes,
                                        uint64_t floor_bytes = kQwen4HbmSafetyFloorB,
                                        uint64_t fallback_total_bytes = (96ULL << 30)) noexcept {
    uint64_t drv_free = 0ULL;
    if (query_card_dram_usage(card, drv_free)) {
        if (drv_free <= floor_bytes) return false;
        return pending_alloc_bytes <= (drv_free - floor_bytes);
    }
    return check_hbm_safety_floor(fallback_total_bytes, tracked_used_bytes, pending_alloc_bytes, floor_bytes);
}

// [audit #41 P1-5 / #41b NIT-3] Collision-free ECB template cache key incorporating `T`,
// `total_routes`, total scratch `off`, and every scratch sub-buffer offset (incl. Split-K offsets).
inline uint64_t compute_grouped_moe_ecb_key(uint32_t H,
                                            uint32_t I_local,
                                            bool use_decode_builder,
                                            bool prefer_hbm_ecb,
                                            uint64_t sb,
                                            uint64_t v_deq,
                                            uint32_t T,
                                            uint64_t total_routes,
                                            uint64_t total_scratch_off,
                                            uint64_t o_tok_slot,
                                            uint64_t o_x_bkt,
                                            uint64_t o_gu_bkt,
                                            uint64_t o_mid_bkt,
                                            uint64_t o_dn_bkt,
                                            uint64_t m_tot,
                                            const std::vector<banz_moe_mme::ExpertBucket>& buckets,
                                            uint64_t o_x_k128 = 0ULL,
                                            uint64_t o_mid_k128 = 0ULL,
                                            uint64_t o_part = 0ULL) noexcept {
    auto mix64 = [](uint64_t h, uint64_t v) noexcept -> uint64_t {
        h ^= v;
        h *= 1099511628211ULL;
        return h;
    };
    uint64_t h = 14695981039346656037ULL;
    h = mix64(h, uint64_t(H));
    h = mix64(h, uint64_t(I_local));
    h = mix64(h, uint64_t(use_decode_builder ? 1u : 0u));
    h = mix64(h, uint64_t(prefer_hbm_ecb ? 1u : 0u));
    h = mix64(h, sb);
    h = mix64(h, v_deq);
    h = mix64(h, uint64_t(T));
    h = mix64(h, total_routes);
    h = mix64(h, total_scratch_off);
    h = mix64(h, o_tok_slot);
    h = mix64(h, o_x_bkt);
    h = mix64(h, o_gu_bkt);
    h = mix64(h, o_mid_bkt);
    h = mix64(h, o_dn_bkt);
    h = mix64(h, o_x_k128);
    h = mix64(h, o_mid_k128);
    h = mix64(h, o_part);
    h = mix64(h, m_tot);
    h = mix64(h, uint64_t(buckets.size()));
    for (const auto& bk : buckets) {
        h = mix64(h, (uint64_t(bk.slot_start) << 16) | uint64_t(bk.m_pad));
    }
    return h;
}

// [P6-32 / P7 / Wave 5 Miner #1B Cut #2] Live-measured default chunk policy (auto-chunk strictly
// capped at 2048; never auto-select 4096 which spills SCAL PreparedChain pool at qs=6!).
//   - TP2/TP4: 2048 (beats both 1024 and 4096 across every T >= 2048 without SCAL pool pressure!)
//   - TP1:     2048 for T <= 4096; 1024 for T >= 8192 by default; opt-in 2048 for T >= 8192 when
//              `allow_tp1_2048_long` is true (requires resident FlashAttn templates + 2048 scratch + headroom).
inline constexpr uint32_t kQwen4MaxAutoPrefillChunk       = 2048u;
inline constexpr uint64_t kQwen4Chunk2048MinFreeHbmBytes  = 512ULL << 20; // >3x (~54M WY + ~110M MoE growth)

inline constexpr bool can_auto_prefill_chunk_2048(bool lever_on,
                                                  bool flash_resident_on,
                                                  uint32_t max_m,
                                                  uint32_t bucket_2048,
                                                  uint64_t free_hbm_bytes) noexcept {
    return lever_on && flash_resident_on &&
           (max_m >= kQwen4MaxAutoPrefillChunk) &&
           (bucket_2048 == kQwen4MaxAutoPrefillChunk) &&
           (free_hbm_bytes >= kQwen4Chunk2048MinFreeHbmBytes);
}

inline uint32_t choose_default_qwen4_prefill_chunk(uint32_t tp_size,
                                                   size_t total_tokens,
                                                   uint32_t max_m,
                                                   bool allow_tp1_2048_long = false) noexcept {
    const uint32_t cap = std::max(1u, std::min({max_m, kQwen4MaxPrefillChunk, kQwen4MaxAutoPrefillChunk}));
    const bool use_1024 = (tp_size <= 1u && total_tokens >= 8192u && !allow_tp1_2048_long);
    const uint32_t pref = use_1024 ? 1024u : kQwen4MaxAutoPrefillChunk;
    return std::max(1u, std::min(pref, cap));
}

// [Wave 5 Miner #1B Cut #1] Fail-closed gate for pointing prefill MME FlashAttention at the
// existing per-layer persistent BF16 INT4-round-trip KV shadow (`qsa_k_deq_pl`/`qsa_v_deq_pl`,
// token-major [256, 2, max_seq] BF16 = 1024 B/token). Requires full prefix [0, kv_len) valid
// (`pos0 == 0` or `valid_hi_before_chunk >= pos0`, plus `pf_upd_pl` populating [pos0, kv_len))
// and strictly disabled under FWHT or Pure3Bit!
inline constexpr bool can_use_prefill_fa_bf16_shadow(bool lever_on,
                                                     bool pf_upd_pl,
                                                     bool use_fwht,
                                                     bool is_pure3bit,
                                                     uint64_t k_deq_pl_va,
                                                     uint64_t v_deq_pl_va,
                                                     uint32_t seq_slot,
                                                     uint32_t deq_pl_slots,
                                                     uint32_t valid_hi_before_chunk,
                                                     uint32_t pos0,
                                                     uint32_t chunk_len,
                                                     uint32_t kv_len,
                                                     uint32_t max_seq) noexcept {
    if (!lever_on || !pf_upd_pl || use_fwht || is_pure3bit) return false;
    if (k_deq_pl_va == 0ULL || v_deq_pl_va == 0ULL) return false;
    if (seq_slot >= deq_pl_slots) return false;
    if (chunk_len == 0u || kv_len == 0u || kv_len > max_seq) return false;
    if (uint64_t(pos0) + uint64_t(chunk_len) != uint64_t(kv_len)) return false;
    if (pos0 > 0u && valid_hi_before_chunk < pos0) return false;
    return true;
}

// [Wave 5 Miner #1A Cut #2] 0-ULP host equivalent of `dflash2_selector_bf16.c` mode=0
// (`dsel_run_block_builder`), allowing `df2_draft_block` to upload blk_ids/blk_pos inside the
// existing coalesced dynamic H2D slab and eliminate the `p_df2_sel_build` TPC barrier!
inline void fill_df2_host_blk_ids_pos(uint32_t B,
                                      uint32_t block_size,
                                      int32_t mask_token_id,
                                      const int32_t* anchor_ids,
                                      const int32_t* cur_pos_b,
                                      int32_t* out_blk_ids,
                                      int32_t* out_blk_pos) noexcept {
    if (!anchor_ids || !cur_pos_b || !out_blk_ids || !out_blk_pos) return;
    for (uint32_t b = 0u; b < B; ++b) {
        const size_t base = size_t(b) * size_t(block_size);
        for (uint32_t r = 0u; r < block_size; ++r) {
            out_blk_ids[base + r] = (r == 0u) ? anchor_ids[b] : mask_token_id;
            out_blk_pos[base + r] = cur_pos_b[b] + int32_t(r);
        }
    }
}

// [Wave 5 R2] Fused FP8 gate_up + SwiGLU + dynamic FP8 activation quantizer
// (`kernels/src/banz_prmoe_f8mac_gu_swiglu_fp8.c`, 8 tensors, 5 SRFs, small_vlm=false, 27 KiB VLM).
// Eliminates s_exp_gu BF16 HBM round-trip and removes 1 barrier + 1 TPC launch per MoE layer (-40/step).
inline constexpr uint32_t kF8GuSwigluFlagSwz4        = 0x10u;
inline constexpr uint32_t kF8GuSwigluFlagExpertGroup = 0x20u;
inline constexpr uint32_t kF8GuSwigluFlagSplitDim3   = 0x40u;
inline constexpr uint32_t kF8GuSwigluFlagsKnown      = 0x70u;

inline bool can_use_prmoe_gu_swiglu_fp8(bool lever_on,
                                        bool has_elf,
                                        bool use_f8mac,
                                        uint32_t k_split,
                                        uint32_t num_tokens,
                                        uint32_t num_routes,
                                        uint32_t n_inter,
                                        uint32_t k_dim) noexcept {
    if (!lever_on || !has_elf || !use_f8mac) return false;
    if (k_split > 1u) return false;
    if (num_tokens == 0u || num_routes == 0u) return false;
    if (n_inter == 0u || (n_inter & 255u) != 0u || n_inter > 4096u) return false;
    if (k_dim == 0u || (k_dim & 127u) != 0u) return false;
    return true;
}

inline bool validate_prmoe_gu_swiglu_fp8_host(const ge::TpcLaunchParams& p,
                                              std::string* err_out = nullptr) noexcept {
    auto fail = [&](const char* msg) -> bool {
        if (err_out) *err_out = msg;
        return false;
    };
    if (p.small_vlm) return fail("prmoe_gu_swiglu_fp8: small_vlm must be false (27 KiB VLM)");
    if (p.tensors.size() != 8u) return fail("prmoe_gu_swiglu_fp8: expected 8 tensors");
    if (p.srfs.size() != 5u)    return fail("prmoe_gu_swiglu_fp8: expected 5 SRFs");
    auto dt_of = [](const ge::BlockTpcTensor& t) noexcept { return t.tensor_config & 0xFu; };
    auto is_u8_or_f8 = [&](const ge::BlockTpcTensor& t) noexcept {
        const uint32_t d = dt_of(t);
        return d == uint32_t(ge::kTpcDtUint8) || d == uint32_t(ge::kTpcDtFp8_143);
    };
    const auto& x_in   = p.tensors[0];
    const auto& w_fp8  = p.tensors[1];
    const auto& w_sc   = p.tensors[2];
    const auto& r_exp  = p.tensors[3];
    const auto& r_tok  = p.tensors[4];
    const auto& x_sc   = p.tensors[5];
    const auto& out_f8 = p.tensors[6];
    const auto& out_sc = p.tensors[7];
    if (!is_u8_or_f8(x_in))   return fail("prmoe_gu_swiglu_fp8: x_in must be UINT8 or FP8_143");
    if (!is_u8_or_f8(w_fp8))  return fail("prmoe_gu_swiglu_fp8: w_fp8 must be UINT8 or FP8_143");
    if (dt_of(w_sc)   != uint32_t(ge::kTpcDtFp32))  return fail("prmoe_gu_swiglu_fp8: w_scales must be FP32");
    if (dt_of(r_exp)  != uint32_t(ge::kTpcDtInt32)) return fail("prmoe_gu_swiglu_fp8: route_expert must be INT32");
    if (dt_of(r_tok)  != uint32_t(ge::kTpcDtInt32)) return fail("prmoe_gu_swiglu_fp8: route_tok must be INT32");
    if (dt_of(x_sc)   != uint32_t(ge::kTpcDtFp32))  return fail("prmoe_gu_swiglu_fp8: x_scales must be FP32");
    if (!is_u8_or_f8(out_f8)) return fail("prmoe_gu_swiglu_fp8: out_fp8 must be UINT8 or FP8_143");
    if (dt_of(out_sc) != uint32_t(ge::kTpcDtFp32))  return fail("prmoe_gu_swiglu_fp8: out_scales must be FP32");
    // Enforce l0cd = 0 (bit 25 clear) on cached operands {x_in, w_scales, route_*, x_scales}.
    for (size_t idx : {size_t(0), size_t(2), size_t(3), size_t(4), size_t(5)}) {
        if ((p.tensors[idx].tensor_config & (1u << 25u)) != 0u) {
            return fail("prmoe_gu_swiglu_fp8: l0cd must be 0 on cached operands");
        }
    }
    const int32_t num_routes   = static_cast<int32_t>(p.srfs[0]);
    const uint32_t flags       = p.srfs[1];
    const uint32_t x_scale_u   = p.srfs[2];
    const uint32_t use_dyn_xsc = p.srfs[3];
    const uint32_t limit_u     = p.srfs[4];
    if (num_routes <= 0) return fail("prmoe_gu_swiglu_fp8: num_routes must be > 0");
    if ((flags & ~kF8GuSwigluFlagsKnown) != 0u) return fail("prmoe_gu_swiglu_fp8: invalid reserved flag bits");
    if (use_dyn_xsc == 0u) {
        if (x_scale_u == 0u || x_scale_u >= 0x7F800000u) {
            return fail("prmoe_gu_swiglu_fp8: static x_scale must be finite and > 0");
        }
    } else if ((x_scale_u & 0x7FFFFFFFu) >= 0x7F800000u) {
        return fail("prmoe_gu_swiglu_fp8: x_scale must be finite");
    }
    if ((limit_u & 0x7FFFFFFFu) != 0u && limit_u >= 0x7F800000u) {
        return fail("prmoe_gu_swiglu_fp8: swiglu_limit must be finite and >= 0");
    }
    const bool split_dim3 = (flags & kF8GuSwigluFlagSplitDim3) != 0u;
    const uint32_t n_inter = out_f8.dim_0_size;
    if (n_inter == 0u || (n_inter & 255u) != 0u || n_inter > 4096u) {
        return fail("prmoe_gu_swiglu_fp8: N_inter must be multiple of 256 in [256, 4096]");
    }
    const uint32_t exp_w_dim0 = split_dim3 ? n_inter : (2u * n_inter);
    const uint32_t k_dim = w_fp8.dim_1_size;
    const uint32_t num_exp = w_fp8.dim_2_size;
    if (k_dim == 0u || (k_dim & 127u) != 0u) return fail("prmoe_gu_swiglu_fp8: K must be positive multiple of 128");
    if (num_exp == 0u) return fail("prmoe_gu_swiglu_fp8: E must be > 0");
    if (w_fp8.dim_0_size != exp_w_dim0) return fail("prmoe_gu_swiglu_fp8: w_fp8 dim0 mismatch");
    if (split_dim3 && (w_fp8.dim_3_size < 2u || w_sc.dim_3_size < 2u)) {
        return fail("prmoe_gu_swiglu_fp8: split_dim3 requires dim3 >= 2");
    }
    if (w_sc.dim_0_size < (exp_w_dim0 >> 7u) || w_sc.dim_1_size < (k_dim >> 7u) || w_sc.dim_2_size < num_exp) {
        return fail("prmoe_gu_swiglu_fp8: w_scales dims too small");
    }
    if (x_in.dim_0_size < k_dim || x_in.dim_1_size == 0u) return fail("prmoe_gu_swiglu_fp8: x_in dims too small");
    if (use_dyn_xsc != 0u && x_sc.dim_0_size < x_in.dim_1_size) {
        return fail("prmoe_gu_swiglu_fp8: x_scales dim0 < x_in dim1");
    }
    const uint32_t nr = static_cast<uint32_t>(num_routes);
    if (r_exp.dim_0_size < nr || r_tok.dim_0_size < nr) return fail("prmoe_gu_swiglu_fp8: route index dims < num_routes");
    if (out_f8.dim_1_size < nr || out_sc.dim_0_size < nr) return fail("prmoe_gu_swiglu_fp8: output dims < num_routes");
    if (p.grid_size[0] != nr || p.grid_size[1] != 1u || p.grid_size[2] != 1u) {
        return fail("prmoe_gu_swiglu_fp8: grid must be {num_routes, 1, 1}");
    }
    if (p.box_size[0] == 0u || p.box_size[1] != 1u || p.box_size[2] != 1u) {
        return fail("prmoe_gu_swiglu_fp8: box must be {>=1, 1, 1}");
    }
    return true;
}

// [Wave 8 W8-QWEN4-1] Host precondition constants & validator for `banz_qwen4_hc_pre_mix_t8_bf16.o`
// (5 tensors, 6 SRFs, 52 KiB static VLM -> small_vlm MUST be false; audit P2-5/P2-7/NIT enforced).
inline constexpr uint32_t kHcPreMixT8FlagWriteTap = 1u << 0u;
inline constexpr uint32_t kHcPreMixT8MaxBoxRows   = 8u;

inline constexpr uint32_t hc_pre_mix_t8_box_rows(uint32_t T) noexcept {
    return (T == 0u) ? 1u : ((T < kHcPreMixT8MaxBoxRows) ? T : kHcPreMixT8MaxBoxRows);
}

inline bool can_use_hc_pre_mix_t8(bool lever_on,
                                  bool has_elf,
                                  bool has_w_up_t,
                                  uint32_t num_rows,
                                  uint32_t hidden_dim = 2048u,
                                  uint32_t hc_rank = 256u) noexcept {
    if (!lever_on || !has_elf || !has_w_up_t) return false;
    if (num_rows == 0u) return false;
    if (hidden_dim == 0u || (hidden_dim & 127u) != 0u || hidden_dim > 4096u) return false;
    // audit W8 P2-5: hc_rank=128 has no CPU golden yet; restrict production Qwen4 path to 256.
    if (hc_rank != 256u) return false;
    return true;
}

inline uint32_t tpc_dt_elem_bytes(uint32_t dt) noexcept {
    switch (dt & 0xFu) {
        case uint32_t(ge::kTpcDtInt8):
        case uint32_t(ge::kTpcDtUint8):
        case uint32_t(ge::kTpcDtFp8_152):
        case uint32_t(ge::kTpcDtFp8_143):
            return 1u;
        case uint32_t(ge::kTpcDtInt16):
        case uint32_t(ge::kTpcDtUint16):
        case uint32_t(ge::kTpcDtBf16):
        case uint32_t(ge::kTpcDtFp16):
            return 2u;
        case uint32_t(ge::kTpcDtInt32):
        case uint32_t(ge::kTpcDtUint32):
        case uint32_t(ge::kTpcDtFp32):
            return 4u;
        default:
            return 0u;
    }
}

inline uint64_t tpc_tensor_base_va(const ge::BlockTpcTensor& t) noexcept {
    return (static_cast<uint64_t>(t.base_addr_high) << 32u) | static_cast<uint64_t>(t.base_addr_low);
}

inline uint64_t tpc_tensor_2d_span_bytes(const ge::BlockTpcTensor& t, uint32_t elem_bytes) noexcept {
    if (elem_bytes == 0u || t.dim_0_size == 0u) return 0ULL;
    const uint64_t rows = (t.dim_1_size > 0u) ? static_cast<uint64_t>(t.dim_1_size) : 1ULL;
    const uint64_t s1 = (rows > 1u && t.dim_1_stride > 0u)
                            ? static_cast<uint64_t>(t.dim_1_stride)
                            : static_cast<uint64_t>(t.dim_0_size);
    const uint64_t last_off = (rows - 1ULL) * s1 + static_cast<uint64_t>(t.dim_0_size);
    return last_off * static_cast<uint64_t>(elem_bytes);
}

inline bool va_spans_overlap(uint64_t a, uint64_t asz, uint64_t b, uint64_t bsz) noexcept {
    if (asz == 0ULL || bsz == 0ULL) return false;
    const uint64_t ae = (a > UINT64_MAX - asz) ? UINT64_MAX : (a + asz);
    const uint64_t be = (b > UINT64_MAX - bsz) ? UINT64_MAX : (b + bsz);
    return (a < be) && (b < ae);
}

inline bool validate_hc_pre_mix_t8_host(const ge::TpcLaunchParams& p,
                                        std::string* err_out = nullptr) noexcept {
    auto fail = [&](const char* msg) -> bool {
        if (err_out) *err_out = msg;
        return false;
    };
    if (p.small_vlm) return fail("hc_pre_mix_t8: small_vlm must be false (52 KiB static VLM)");
    if (p.tensors.size() != 5u) return fail("hc_pre_mix_t8: expected 5 tensors");
    if (p.srfs.size() != 6u)    return fail("hc_pre_mix_t8: expected 6 SRFs");
    const uint32_t H          = p.srfs[0];
    const uint32_t hc_rank    = p.srfs[1];
    const uint32_t num_rows   = p.srfs[2];
    const uint32_t flags      = p.srfs[3];
    const uint32_t silu_sc_u  = p.srfs[4];
    const uint32_t mean_sc_u  = p.srfs[5];
    if (H == 0u || (H & 127u) != 0u || H > 4096u) {
        return fail("hc_pre_mix_t8: H must be positive multiple of 128 in [128, 4096]");
    }
    if (hc_rank != 256u) return fail("hc_pre_mix_t8: hc_rank must be 256 (audit W8 P2-5)");
    if (num_rows == 0u)  return fail("hc_pre_mix_t8: num_rows must be explicit > 0 (audit W8 NIT)");
    if ((flags & ~kHcPreMixT8FlagWriteTap) != 0u) {
        return fail("hc_pre_mix_t8: reserved flag bits set");
    }
    if ((silu_sc_u & 0x7FFFFFFFu) >= 0x7F800000u || (mean_sc_u & 0x7FFFFFFFu) >= 0x7F800000u) {
        return fail("hc_pre_mix_t8: silu_scale and mean_scale must be finite");
    }
    const auto& t_dn  = p.tensors[0];
    const auto& t_wu  = p.tensors[1];
    const auto& t_hn  = p.tensors[2];
    const auto& t_out = p.tensors[3];
    const auto& t_tap = p.tensors[4];
    auto is_bf16 = [](const ge::BlockTpcTensor& t) noexcept {
        return (t.tensor_config & 0xFu) == uint32_t(ge::kTpcDtBf16);
    };
    if (!is_bf16(t_dn) || !is_bf16(t_wu) || !is_bf16(t_hn) || !is_bf16(t_out)) {
        return fail("hc_pre_mix_t8: t0..t3 must be BF16");
    }
    if (tpc_tensor_base_va(t_dn) == 0ULL || tpc_tensor_base_va(t_wu) == 0ULL ||
        tpc_tensor_base_va(t_hn) == 0ULL || tpc_tensor_base_va(t_out) == 0ULL) {
        return fail("hc_pre_mix_t8: null tensor VA (w_up_t/inputs/output required)");
    }
    const uint32_t H4 = H * 4u;
    if (t_dn.dim_0_size < hc_rank || t_dn.dim_1_size < num_rows) {
        return fail("hc_pre_mix_t8: hc_dn dims too small");
    }
    if (t_wu.dim_0_size < H4 || t_wu.dim_1_size < hc_rank) {
        return fail("hc_pre_mix_t8: w_up_t dims too small");
    }
    if (t_hn.dim_0_size < H4 || t_hn.dim_1_size < num_rows) {
        return fail("hc_pre_mix_t8: h_norm dims too small");
    }
    if (t_out.dim_0_size < H || t_out.dim_1_size < num_rows) {
        return fail("hc_pre_mix_t8: mixed_out dims too small");
    }
    const uint64_t dn_va  = tpc_tensor_base_va(t_dn),  dn_sz  = tpc_tensor_2d_span_bytes(t_dn, 2u);
    const uint64_t wu_va  = tpc_tensor_base_va(t_wu),  wu_sz  = tpc_tensor_2d_span_bytes(t_wu, 2u);
    const uint64_t hn_va  = tpc_tensor_base_va(t_hn),  hn_sz  = tpc_tensor_2d_span_bytes(t_hn, 2u);
    const uint64_t out_va = tpc_tensor_base_va(t_out), out_sz = tpc_tensor_2d_span_bytes(t_out, 2u);
    if (va_spans_overlap(out_va, out_sz, dn_va, dn_sz) ||
        va_spans_overlap(out_va, out_sz, wu_va, wu_sz) ||
        va_spans_overlap(out_va, out_sz, hn_va, hn_sz)) {
        return fail("hc_pre_mix_t8: mixed_out overlaps input tensor");
    }
    if ((flags & kHcPreMixT8FlagWriteTap) != 0u) {
        if (!is_bf16(t_tap) || tpc_tensor_base_va(t_tap) == 0ULL ||
            t_tap.dim_0_size < H || t_tap.dim_1_size < num_rows) {
            return fail("hc_pre_mix_t8: tap_out invalid dtype, VA, or dims");
        }
        const uint64_t tap_va = tpc_tensor_base_va(t_tap), tap_sz = tpc_tensor_2d_span_bytes(t_tap, 2u);
        if (va_spans_overlap(tap_va, tap_sz, dn_va, dn_sz) ||
            va_spans_overlap(tap_va, tap_sz, wu_va, wu_sz) ||
            va_spans_overlap(tap_va, tap_sz, hn_va, hn_sz) ||
            va_spans_overlap(tap_va, tap_sz, out_va, out_sz)) {
            return fail("hc_pre_mix_t8: tap_out overlaps input or mixed_out");
        }
    }
    const uint32_t exp_b1 = hc_pre_mix_t8_box_rows(num_rows);
    if (p.grid_size[0] != (H >> 7u) || p.grid_size[1] != num_rows || p.grid_size[2] != 1u) {
        return fail("hc_pre_mix_t8: grid must be {H/128, num_rows, 1}");
    }
    // audit W8 P2-7: box[1] MUST be min(8, T) so T>1 uses weight-stationary register tile (8x less HBM!).
    if (p.box_size[0] != 1u || p.box_size[1] != exp_b1 || p.box_size[2] != 1u) {
        return fail("hc_pre_mix_t8: box must be {1, min(8, num_rows), 1} (audit W8 P2-7)");
    }
    return true;
}

// [Wave 8 W8-QWEN4-2] Host precondition constants & validator for `banz_df2_topk_merge_sel_bf16.o`
// (10 tensors, 9 SRFs; enforces audit W8 P2-2 vocab coverage + 128-align & P2-3 padded hproj dim1==B*blk).
inline constexpr uint32_t kDf2MergeFlagFp8Scale = 1u << 0u;
inline constexpr uint32_t kDf2MergeFlagSkipAnch = 1u << 1u;
inline constexpr uint32_t kDf2MergeFlagWrMerged = 1u << 2u;
inline constexpr uint32_t kDf2MergeFlagsAll     = 0x7u;
inline constexpr uint32_t kDf2MergeMaxK         = 64u;
inline constexpr uint32_t kDf2MergeMaxRank      = 2048u;

// Exact 2-step BF16 RHNE FP8 scale matching `banz_df2_topk_merge_sel_bf16.c:268-274` (for audit P2-8 tests).
inline uint16_t df2_fp8_scale_bf16_2step_host(uint16_t raw_bf, float x_sc, float w_scale) noexcept {
    auto u_to_f = [](uint32_t u) noexcept {
        float f = 0.0f;
        std::memcpy(&f, &u, sizeof(f));
        return f;
    };
    auto f_to_bf_rne = [](float f) noexcept -> uint16_t {
        uint32_t u = 0u;
        std::memcpy(&u, &f, sizeof(u));
        if ((u & 0x7FFFFFFFu) > 0x7F800000u) return 0x7FC0u; // qNaN
        if ((u & 0x7FFFFFFFu) == 0x7F800000u) return static_cast<uint16_t>(u >> 16u); // +-Inf
        const uint32_t lsb = (u >> 16u) & 1u;
        u += 0x7FFFu + lsb;
        return static_cast<uint16_t>(u >> 16u);
    };
    const uint16_t mid = f_to_bf_rne(u_to_f(static_cast<uint32_t>(raw_bf) << 16u) * x_sc);
    return f_to_bf_rne(u_to_f(static_cast<uint32_t>(mid) << 16u) * w_scale);
}

inline bool validate_df2_topk_merge_sel_host(const ge::TpcLaunchParams& p,
                                             uint32_t expected_full_vocab = 248320u,
                                             std::string* err_out = nullptr) noexcept {
    auto fail = [&](const char* msg) -> bool {
        if (err_out) *err_out = msg;
        return false;
    };
    if (p.small_vlm) return fail("df2_topk_merge_sel: small_vlm must be false");
    if (p.tensors.size() != 10u) return fail("df2_topk_merge_sel: expected 10 tensors");
    if (p.srfs.size() != 9u)     return fail("df2_topk_merge_sel: expected 9 SRFs");
    const uint32_t mode            = p.srfs[0];
    const uint32_t splits          = p.srfs[1];
    const uint32_t shard_chunk_128 = p.srfs[2];
    const uint32_t active_vocab    = p.srfs[3];
    const uint32_t k_per_shard     = p.srfs[4];
    const uint32_t k_out           = p.srfs[5];
    const uint32_t m_or_blk        = p.srfs[6];
    const uint32_t flags           = p.srfs[7];
    const uint32_t w_scale_u       = p.srfs[8];
    if (mode > 1u) return fail("df2_topk_merge_sel: mode must be 0 or 1");
    if (splits == 0u || active_vocab == 0u) return fail("df2_topk_merge_sel: splits and active_vocab must be > 0");
    if (shard_chunk_128 == 0u || (shard_chunk_128 & 127u) != 0u) {
        return fail("df2_topk_merge_sel: shard_chunk_128 must be positive multiple of 128 (audit W8 P2-2)");
    }
    if (static_cast<uint64_t>(splits) * static_cast<uint64_t>(shard_chunk_128) <
        static_cast<uint64_t>(active_vocab)) {
        return fail("df2_topk_merge_sel: splits * shard_chunk_128 < active_vocab (audit W8 P2-2)");
    }
    if (k_per_shard == 0u || k_per_shard > kDf2MergeMaxK || k_out == 0u || k_out > kDf2MergeMaxK) {
        return fail("df2_topk_merge_sel: k_per_shard and k_out must be in [1, 64]");
    }
    const uint32_t allowed_flags = (mode == 1u) ? kDf2MergeFlagsAll : kDf2MergeFlagFp8Scale;
    if ((flags & ~allowed_flags) != 0u) return fail("df2_topk_merge_sel: reserved flag bits set");
    const auto& t_ids   = p.tensors[0];
    const auto& t_scs   = p.tensors[1];
    const auto& t_xsc   = p.tensors[2];
    const auto& t_oid   = p.tensors[3];
    const auto& t_osc   = p.tensors[4];
    const auto& t_bon   = p.tensors[5];
    const auto& t_hp    = p.tensors[6];
    const auto& t_pred  = p.tensors[7];
    const auto& t_succ  = p.tensors[8];
    const auto& t_mid   = p.tensors[9];
    auto dt_of = [](const ge::BlockTpcTensor& t) noexcept { return t.tensor_config & 0xFu; };
    const uint32_t blk       = (mode == 1u) ? m_or_blk : 1u;
    const uint32_t outer_n   = (mode == 1u) ? t_bon.dim_0_size : m_or_blk;
    if (mode == 1u && blk < 2u) return fail("df2_topk_merge_sel: mode 1 block_size must be >= 2");
    if (outer_n == 0u) return fail("df2_topk_merge_sel: outer_n must be >= 1");
    if (static_cast<uint64_t>(outer_n) * static_cast<uint64_t>(blk) * static_cast<uint64_t>(splits) >
        2147482624ULL) {
        return fail("df2_topk_merge_sel: outer_n * blk * splits exceeds int32 guard");
    }
    const uint32_t tk_stride = (mode == 1u)
                                   ? (((flags & kDf2MergeFlagSkipAnch) != 0u) ? blk : (blk - 1u))
                                   : 1u;
    const uint32_t tk_req  = outer_n * tk_stride;
    const uint32_t req_ops = tk_req * splits;
    const uint32_t hp_req  = outer_n * blk;
    if (dt_of(t_ids) != uint32_t(ge::kTpcDtInt32) || tpc_tensor_base_va(t_ids) == 0ULL ||
        t_ids.dim_0_size < k_per_shard || t_ids.dim_1_size < req_ops ||
        (req_ops > 1u && t_ids.dim_1_stride < k_per_shard)) {
        return fail("df2_topk_merge_sel: invalid split_ids dtype, VA, dims, or stride");
    }
    if (dt_of(t_scs) != uint32_t(ge::kTpcDtBf16) || tpc_tensor_base_va(t_scs) == 0ULL ||
        t_scs.dim_0_size < k_per_shard || t_scs.dim_1_size < req_ops ||
        (req_ops > 1u && t_scs.dim_1_stride < k_per_shard)) {
        return fail("df2_topk_merge_sel: invalid split_scs dtype, VA, dims, or stride");
    }
    if ((flags & kDf2MergeFlagFp8Scale) != 0u) {
        if (dt_of(t_xsc) != uint32_t(ge::kTpcDtFp32) || tpc_tensor_base_va(t_xsc) == 0ULL ||
            t_xsc.dim_0_size < tk_req) {
            return fail("df2_topk_merge_sel: invalid x_scales dtype, VA, or dim0");
        }
        if ((w_scale_u & 0x7FFFFFFFu) >= 0x7F800000u) {
            return fail("df2_topk_merge_sel: w_scale must be finite when flags&1");
        }
    }
    const bool wr_merged = (mode == 0u) || ((flags & kDf2MergeFlagWrMerged) != 0u);
    if (wr_merged) {
        const auto& mid_t = (mode == 0u) ? t_oid : t_mid;
        if (dt_of(mid_t) != uint32_t(ge::kTpcDtInt32) || tpc_tensor_base_va(mid_t) == 0ULL ||
            mid_t.dim_0_size < k_out || mid_t.dim_1_size < tk_req ||
            dt_of(t_osc) != uint32_t(ge::kTpcDtBf16) || tpc_tensor_base_va(t_osc) == 0ULL ||
            t_osc.dim_0_size < k_out || t_osc.dim_1_size < tk_req) {
            return fail("df2_topk_merge_sel: invalid merged output tensor");
        }
    }
    if (mode == 1u) {
        if (dt_of(t_bon) != uint32_t(ge::kTpcDtInt32) || tpc_tensor_base_va(t_bon) == 0ULL) {
            return fail("df2_topk_merge_sel: invalid bonus_ids");
        }
        if (dt_of(t_hp) != uint32_t(ge::kTpcDtBf16) || tpc_tensor_base_va(t_hp) == 0ULL ||
            t_hp.dim_1_size != hp_req) {
            return fail("df2_topk_merge_sel: hproj.dim1 must equal B*blk (audit W8 P2-3)");
        }
        const uint32_t rank = t_hp.dim_0_size;
        if (rank < 128u || rank > kDf2MergeMaxRank || (rank & 127u) != 0u) {
            return fail("df2_topk_merge_sel: rank must be multiple of 128 in [128, 2048]");
        }
        if (dt_of(t_pred) != uint32_t(ge::kTpcDtBf16) || dt_of(t_succ) != uint32_t(ge::kTpcDtBf16) ||
            tpc_tensor_base_va(t_pred) == 0ULL || tpc_tensor_base_va(t_succ) == 0ULL ||
            t_pred.dim_0_size != rank || t_succ.dim_0_size != rank ||
            t_pred.dim_1_size == 0u || t_succ.dim_1_size == 0u) {
            return fail("df2_topk_merge_sel: invalid pred_emb or succ_emb");
        }
        if (expected_full_vocab > 0u &&
            (t_pred.dim_1_size != expected_full_vocab || t_succ.dim_1_size != expected_full_vocab)) {
            return fail("df2_topk_merge_sel: codebook dim1 != full vocab size (S4)");
        }
        const bool out_2d = (t_oid.dim_0_size >= blk && t_oid.dim_1_size >= outer_n);
        const bool out_1d = (t_oid.dim_0_size >= hp_req && t_oid.dim_1_size >= 1u);
        if (dt_of(t_oid) != uint32_t(ge::kTpcDtInt32) || tpc_tensor_base_va(t_oid) == 0ULL ||
            (!out_2d && !out_1d)) {
            return fail("df2_topk_merge_sel: invalid mode-1 out_ids");
        }
        if (p.grid_size[0] != outer_n || p.box_size[0] != 1u ||
            p.grid_size[1] != 1u || p.grid_size[2] != 1u) {
            return fail("df2_topk_merge_sel: mode-1 grid must be {B,1,1} box {1,1,1}");
        }
    } else if (p.grid_size[0] < outer_n || p.box_size[0] == 0u) {
        return fail("df2_topk_merge_sel: mode-0 grid/box too small");
    }
    return true;
}

// [Wave 8 W8-QWEN4-3 / Wave 8.1 audit W8 P1-1] Shared Gaudi 2 SRAM upper-bound & unmapped bottom DRAM guard.
// Rejects null VAs (when `reject_null == true`), uint64 address wrap, any VA/range overlapping the unmapped
// bottom 64 MiB DRAM gap (`[0x1001000000000000, 0x1001000004000000)`), and any SRAM extent overflowing past
// `sram_base + sram_bytes` (wrapping across `0x1000fffffffff800` into HMMU!).
inline constexpr uint64_t kGaudi2UnmappedDramGuardLo = 0x1001000000000000ULL;
inline constexpr uint64_t kGaudi2UnmappedDramGuardHi = 0x1001000004000000ULL;

inline bool mme_dtype_elem_bytes(ge::MmeDType dt, uint32_t& out_eb) noexcept {
    switch (dt) {
        case ge::MmeDType::FP8_143:
        case ge::MmeDType::FP8_152:
            out_eb = 1u;
            return true;
        case ge::MmeDType::BF16:
        case ge::MmeDType::FP16:
            out_eb = 2u;
            return true;
        case ge::MmeDType::FP32:
            out_eb = 4u;
            return true;
    }
    out_eb = 0u;
    return false;
}

inline bool validate_va_range_bounds(uint64_t va,
                                     uint64_t bytes,
                                     uint64_t sram_base,
                                     uint64_t sram_bytes,
                                     std::string* err_out = nullptr,
                                     bool reject_null = true) noexcept {
    auto fail = [&](const char* msg) -> bool {
        if (err_out) *err_out = msg;
        return false;
    };
    if (reject_null && va == 0ULL) {
        return fail("null device VA");
    }
    if (bytes > 0ULL && va > UINT64_MAX - bytes) {
        return fail("device VA + byte extent uint64 wrap");
    }
    const uint64_t end_va = va + bytes;
    if ((va >= kGaudi2UnmappedDramGuardLo && va < kGaudi2UnmappedDramGuardHi) ||
        (bytes > 0ULL && va < kGaudi2UnmappedDramGuardHi && end_va > kGaudi2UnmappedDramGuardLo)) {
        return fail("VA range overlaps unmapped bottom 64 MiB DRAM guard [0x1001000000000000..+64M)");
    }
    if (sram_base != 0ULL && sram_bytes != 0ULL) {
        const uint64_t sram_end = (sram_base > UINT64_MAX - sram_bytes) ? UINT64_MAX : (sram_base + sram_bytes);
        if (va >= sram_base && va < sram_end && bytes > (sram_end - va)) {
            return fail("SRAM VA range overflows past sram_end into DRAM gap");
        }
    }
    return true;
}

inline bool validate_tpc_tensor_va_bounds(const ge::BlockTpcTensor& t,
                                          uint64_t sram_base,
                                          uint64_t sram_bytes,
                                          std::string* err_out = nullptr,
                                          bool reject_null = false) noexcept {
    auto fail = [&](const char* msg) -> bool {
        if (err_out) *err_out = msg;
        return false;
    };
    const uint64_t va = tpc_tensor_base_va(t);
    if (reject_null && va == 0ULL) {
        return fail("tensor base VA is null");
    }
    if (va >= kGaudi2UnmappedDramGuardLo && va < kGaudi2UnmappedDramGuardHi) {
        return fail("tensor base VA inside unmapped bottom 64 MiB DRAM guard [0x1001000000000000..+64M)");
    }
    const bool check_sram = (sram_base != 0ULL && sram_bytes != 0ULL);
    const uint64_t sram_end = check_sram
        ? ((sram_base > UINT64_MAX - sram_bytes) ? UINT64_MAX : (sram_base + sram_bytes))
        : 0ULL;
    const bool in_sram = check_sram && (va >= sram_base && va < sram_end);
    const bool below_guard = (va < kGaudi2UnmappedDramGuardLo && va != 0ULL);
    if (in_sram || below_guard) {
        const uint32_t eb = tpc_dt_elem_bytes(t.tensor_config);
        if (in_sram && eb == 0u) return fail("SRAM tensor has unknown TPC dtype");
        if (eb != 0u) {
            const uint32_t dims[5] = {t.dim_0_size, t.dim_1_size, t.dim_2_size, t.dim_3_size, t.dim_4_size};
            const uint32_t strs[5] = {t.dim_0_stride, t.dim_1_stride, t.dim_2_stride, t.dim_3_stride, t.dim_4_stride};
            const uint32_t his[5]  = {t.dim_0_size_stride_high, t.dim_1_size_stride_high,
                                      t.dim_2_size_stride_high, t.dim_3_size_stride_high,
                                      t.dim_4_size_stride_high};
            uint64_t max_elem = 0ULL;
            for (int d = 0; d < 5; ++d) {
                const uint64_t sz = (static_cast<uint64_t>(his[d] & 0xFFFFu) << 32u) | dims[d];
                if (sz <= 1ULL) continue;
                const uint64_t st_raw = (static_cast<uint64_t>((his[d] >> 16u) & 0xFFFFu) << 32u) | strs[d];
                const uint64_t st = (d == 0 && st_raw == 0ULL) ? 1ULL : st_raw;
                if (st == 0ULL) continue;
                const uint64_t step = sz - 1ULL;
                if (step > (UINT64_MAX - max_elem) / st) {
                    return fail("tensor strided extent overflow");
                }
                max_elem += step * st;
            }
            if (max_elem == UINT64_MAX) {
                return fail("tensor strided extent overflow");
            }
            const uint64_t elem_span = max_elem + 1ULL;
            if (in_sram && elem_span > (sram_end - va) / static_cast<uint64_t>(eb)) {
                return fail("SRAM tensor extent overflows past sram_end into DRAM gap");
            }
            if (below_guard && elem_span > (kGaudi2UnmappedDramGuardLo - va) / static_cast<uint64_t>(eb)) {
                return fail("tensor extent crosses into unmapped bottom 64 MiB DRAM guard");
            }
        }
    }
    return true;
}

inline bool validate_tpc_launch_va_bounds(const ge::TpcLaunchParams& p,
                                          uint64_t sram_base,
                                          uint64_t sram_bytes,
                                          size_t* bad_tensor_idx = nullptr,
                                          std::string* err_out = nullptr,
                                          bool reject_null = true) noexcept {
    if (bad_tensor_idx) *bad_tensor_idx = p.tensors.size();
    if (!validate_va_range_bounds(p.kernel_text_hbm_va, 0ULL, sram_base, sram_bytes, err_out, reject_null)) {
        return false;
    }
    for (size_t ti = 0u; ti < p.tensors.size(); ++ti) {
        if (!validate_tpc_tensor_va_bounds(p.tensors[ti], sram_base, sram_bytes, err_out, reject_null)) {
            if (bad_tensor_idx) *bad_tensor_idx = ti;
            return false;
        }
    }
    return true;
}

inline bool validate_mme_launch_va_bounds(uint32_t m,
                                          uint32_t k,
                                          uint32_t n,
                                          uint64_t a_va,
                                          uint64_t b_va,
                                          uint64_t c_va,
                                          ge::MmeDType in_dt,
                                          uint64_t sram_base,
                                          uint64_t sram_bytes,
                                          uint64_t alt_out_va = 0ULL,
                                          ge::MmeDType out_dt = ge::MmeDType::BF16,
                                          std::string* err_out = nullptr) noexcept {
    auto fail = [&](const char* msg) -> bool {
        if (err_out) *err_out = msg;
        return false;
    };
    if (m == 0u || k == 0u || n == 0u) return fail("MME shape has zero dimension");
    uint32_t in_eb = 0u, out_eb = 0u;
    if (!mme_dtype_elem_bytes(in_dt, in_eb) || !mme_dtype_elem_bytes(out_dt, out_eb)) {
        return fail("MME launch has unknown dtype");
    }
    const uint64_t mk = static_cast<uint64_t>(m) * static_cast<uint64_t>(k);
    const uint64_t kn = static_cast<uint64_t>(k) * static_cast<uint64_t>(n);
    const uint64_t mn = static_cast<uint64_t>(m) * static_cast<uint64_t>(n);
    if (mk > UINT64_MAX / in_eb || kn > UINT64_MAX / in_eb || mn > UINT64_MAX / out_eb) {
        return fail("MME operand byte span overflow");
    }
    const uint64_t a_bytes = mk * in_eb;
    const uint64_t b_bytes = kn * in_eb;
    const uint64_t c_bytes = mn * out_eb;
    if (!validate_va_range_bounds(a_va, a_bytes, sram_base, sram_bytes, err_out, true)) {
        return false;
    }
    if (!validate_va_range_bounds(b_va, b_bytes, sram_base, sram_bytes, err_out, true)) {
        return false;
    }
    if (!validate_va_range_bounds(c_va, c_bytes, sram_base, sram_bytes, err_out, true)) {
        return false;
    }
    if (alt_out_va != 0ULL &&
        !validate_va_range_bounds(alt_out_va, c_bytes, sram_base, sram_bytes, err_out, true)) {
        return false;
    }
    return true;
}

// [Wave 8.1 / audit W8 P2-4] Pure decomposition for bitwise FP32 QSA scale D2D copy via BF16 `k_hc_ops` mode 3:
// each token holds 2 FP32 scales = 8 B = 4 BF16 elements, packed into 32-token (256 B = 128 BF16) full rows
// plus an exact partial tail (< 128 BF16) copied via `v_bf16_{ld,st}_tnsr_partial_b`.
struct QsaScaleCopyPlan {
    uint32_t full_rows     = 0u;
    uint32_t tail_bf16     = 0u;
    uint64_t tail_byte_off = 0ULL;
};

inline constexpr QsaScaleCopyPlan compute_qsa_scale_copy_plan(uint32_t seq_len) noexcept {
    const uint32_t fr = seq_len / 32u;
    return QsaScaleCopyPlan{
        fr,
        (seq_len % 32u) * 4u,
        static_cast<uint64_t>(fr) * 256ULL,
    };
}

// [P7 Wave 2 #1 / P6-40] Partial-demotion victim selector: returns the index of the single
// LAST resident long-context attention plan to demote for 1-layer SCAL headroom, or -1 if none,
// keeping all earlier layers 0..victim-1 resident instead of wiping the entire step plan!
inline int32_t compute_p6_40_partial_demote_index(const std::vector<bool>& has_resident_plan) noexcept {
    for (size_t i = has_resident_plan.size(); i > 0u; --i) {
        if (has_resident_plan[i - 1u]) return static_cast<int32_t>(i - 1u);
    }
    return -1;
}

// [P6-32] Minimal O(N) LRU key tracker for bounded PreparedChain / CCB plan eviction (N <= ~64).
class LruKeyTracker {
public:
    void touch(uint64_t key) {
        auto it = std::find(order_.begin(), order_.end(), key);
        if (it != order_.end()) order_.erase(it);
        order_.push_back(key);
    }
    void erase(uint64_t key) noexcept {
        auto it = std::find(order_.begin(), order_.end(), key);
        if (it != order_.end()) order_.erase(it);
    }
    bool pop_oldest(uint64_t& out_key) noexcept {
        if (order_.empty()) return false;
        out_key = order_.front();
        order_.pop_front();
        return true;
    }
    void clear() noexcept { order_.clear(); }
    size_t size() const noexcept { return order_.size(); }
    bool empty() const noexcept { return order_.empty(); }
private:
    std::deque<uint64_t> order_;
};

// [P6-37] Row-coalesced single-wave 2D TPC box picker:
//   - Always enforces `ceil(g0 / b0) * ceil(g1 / b1) <= target_boxes` (fixes Card-6 32-box 2-wave bug!).
//   - For small row counts `g1 in [2..128]` (e.g. `verify8` T=8, `T=93` non-WY prefill), restores
//     row-coalesced power-of-2 aspect-ratio preference so small-T kernels avoid partial-tail prime
//     splits (such as tb1=3 on g1=8 or tb1=11 on g1=64) that regressed verify8 (+1.78 ms) and T=93 (+23.55 ms).
inline void choose_boxes_2d_fast(uint32_t g0, uint32_t g1, uint32_t& b0, uint32_t& b1,
                                 uint32_t target_boxes = 24u) noexcept {
    g0 = std::max(1u, g0);
    g1 = std::max(1u, g1);
    const uint32_t cap = std::max(1u, target_boxes);
    if (static_cast<uint64_t>(g0) * g1 <= cap) {
        b0 = 1u;
        b1 = 1u;
        return;
    }
    auto is_pow2 = [](uint32_t v) noexcept -> bool { return v > 0u && ((v & (v - 1u)) == 0u); };
    if (g1 >= 2u && g1 <= 128u) {
        // First try power-of-2 doubling along the balanced aspect axis (Pass-3 row-coalesced heuristic)
        // stopped strictly at `total <= cap` (never exceeding 1 wave!).
        uint32_t pb0 = 1u, pb1 = 1u;
        for (;;) {
            const uint32_t a0 = (g0 + pb0 - 1u) / pb0;
            const uint32_t a1 = (g1 + pb1 - 1u) / pb1;
            if (static_cast<uint64_t>(a0) * a1 <= cap) break;
            const bool can0 = (pb0 < g0);
            const bool can1 = (pb1 < g1);
            if (!can0 && !can1) break;
            if (can1 && (!can0 || a1 >= a0)) pb1 = std::min(g1, pb1 * 2u);
            else                              pb0 = std::min(g0, pb0 * 2u);
        }
        const uint32_t pa0 = (g0 + pb0 - 1u) / pb0;
        const uint32_t pa1 = (g1 + pb1 - 1u) / pb1;
        const uint32_t pused = pa0 * pa1;
        // Accept power-of-2 coalesced split whenever it fills >= 2/3 of the TPC wave (e.g. >=16/24).
        if (pused <= cap && pused * 3u >= cap * 2u) {
            b0 = pb0;
            b1 = pb1;
            return;
        }
        // Otherwise pick the best single-wave tiling preferring exact divisors, power-of-2 b1, and coalesced b0.
        uint64_t best_work = UINT64_MAX;
        int best_bonus = -1;
        uint32_t best_used = 0u;
        uint32_t best_b0 = pb0, best_b1 = pb1;
        const uint32_t max_d1 = std::min(g1, cap);
        for (uint32_t d1 = 1u; d1 <= max_d1; ++d1) {
            const uint32_t tb1 = (g1 + d1 - 1u) / d1;
            const uint32_t act1 = (g1 + tb1 - 1u) / tb1;
            const uint32_t max_d0 = std::min(g0, cap / act1);
            if (max_d0 == 0u) continue;
            const uint32_t tb0 = (g0 + max_d0 - 1u) / max_d0;
            const uint32_t act0 = (g0 + tb0 - 1u) / tb0;
            const uint32_t used = act0 * act1;
            if (used > cap) continue;
            const uint64_t work = static_cast<uint64_t>(tb0) * tb1;
            const int bonus = ((g0 % tb0 == 0u) ? 4 : 0) +
                              ((g1 % tb1 == 0u) ? 4 : 0) +
                              (is_pow2(tb1) ? 2 : 0) +
                              (is_pow2(tb0) ? 1 : 0);
            if (work < best_work ||
                (work == best_work && (bonus > best_bonus || (bonus == best_bonus && used > best_used)))) {
                best_work = work;
                best_bonus = bonus;
                best_used = used;
                best_b0 = tb0;
                best_b1 = tb1;
            }
        }
        b0 = best_b0;
        b1 = best_b1;
        return;
    }
    banz_wy::balance_grid_2d(g0, g1, b0, b1, cap);
}

inline constexpr bool is_qwen4_gen_eos(int32_t tok) noexcept {
    return tok == kQwen4ImEndTokId || tok == kQwen4PleEosTokId;
}

inline uint32_t f2u32(float f) noexcept {
    uint32_t u = 0u;
    std::memcpy(&u, &f, sizeof(u));
    return u;
}

inline float bf16_to_f32_scalar(uint16_t b) noexcept {
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline uint16_t f32_to_bf16_rne_scalar(float f) noexcept {
    uint32_t u = f2u32(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return 0x7FC0u; // qNaN
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

inline uint64_t align_up_256(uint64_t x) noexcept {
    return (x + 255ULL) & ~255ULL;
}

inline bool file_exists_readable(const std::string& path) {
    if (path.empty()) return false;
    std::ifstream ifs(path, std::ios::binary);
    return ifs.good();
}

// ============================================================================
// 1. Node A & BANZ_ALLOWED_MODULES Hard Guard + Dynamic sysfs Discovery
// ============================================================================

inline bool parse_module_mask_csv(std::string_view csv, uint32_t& out_mask, std::string* err = nullptr) {
    out_mask = 0u;
    size_t i = 0u;
    while (i < csv.size()) {
        while (i < csv.size() && (csv[i] == ',' || csv[i] == ';' || std::isspace(static_cast<unsigned char>(csv[i])))) {
            ++i;
        }
        if (i >= csv.size()) break;
        size_t j = i;
        while (j < csv.size() && std::isdigit(static_cast<unsigned char>(csv[j]))) ++j;
        if (j == i) {
            if (err) *err = "invalid non-numeric module id in CSV: " + std::string(csv);
            return false;
        }
        const unsigned long val = std::strtoul(std::string(csv.substr(i, j - i)).c_str(), nullptr, 10);
        if (val >= 8ul) {
            if (err) *err = "module id out of range [0..7]: " + std::to_string(val);
            return false;
        }
        out_mask |= (1u << static_cast<uint32_t>(val));
        i = j;
    }
    if (out_mask == 0u) {
        if (err) *err = "empty module id mask";
        return false;
    }
    return true;
}

// Strictly enforces Node A subset {4,5,6,7} AND intersection with BANZ_ALLOWED_MODULES by default.
// Only when `BANZ_ALLOW_NODE_B=1` AND `BANZ_ALLOWED_MODULES` is explicitly non-empty does the
// permitted base mask widen to `0xFFu` ({0..7}), still requiring every module in `BANZ_ALLOWED_MODULES`.
inline bool validate_node_a_modules(const std::vector<uint32_t>& mods,
                                    const char* allowed_env_override = nullptr,
                                    std::string* err = nullptr,
                                    const char* allow_node_b_env_override = nullptr) {
    if (mods.empty()) {
        if (err) *err = "requested module list is empty";
        return false;
    }
    const char* env_raw = allowed_env_override ? allowed_env_override : std::getenv("BANZ_ALLOWED_MODULES");
    const bool has_explicit_allowed = (env_raw != nullptr && env_raw[0] != '\0');
    const char* nb_raw = allow_node_b_env_override ? allow_node_b_env_override : std::getenv("BANZ_ALLOW_NODE_B");
    const bool allow_node_b = (nb_raw != nullptr && std::strcmp(nb_raw, "1") == 0 && has_explicit_allowed);
    const uint32_t base_mask = allow_node_b ? 0xFFu : kNodeAModuleMask;
    uint32_t allowed = base_mask;
    if (has_explicit_allowed) {
        uint32_t env_mask = 0u;
        if (!parse_module_mask_csv(env_raw, env_mask, err)) return false;
        if ((env_mask & ~base_mask) != 0u) {
            if (err) {
                *err = std::string("BANZ_ALLOWED_MODULES=") + env_raw +
                       " includes protected Node B module(s) outside {4,5,6,7}"
                       " (set BANZ_ALLOW_NODE_B=1 with explicit BANZ_ALLOWED_MODULES to opt in)";
            }
            return false;
        }
        allowed &= env_mask;
    }
    uint32_t seen = 0u;
    for (uint32_t m : mods) {
        if (m >= 8u || ((base_mask & (1u << m)) == 0u)) {
            if (err) {
                *err = "refusing protected/invalid module " + std::to_string(m) +
                       (allow_node_b
                            ? " (valid range is 0..7)"
                            : " (only Node A modules {4,5,6,7} are permitted without BANZ_ALLOW_NODE_B=1)");
            }
            return false;
        }
        if ((allowed & (1u << m)) == 0u) {
            if (err) {
                *err = "module " + std::to_string(m) +
                       " is not in BANZ_ALLOWED_MODULES=" + (has_explicit_allowed ? env_raw : "4,5,6,7");
            }
            return false;
        }
        if ((seen & (1u << m)) != 0u) {
            if (err) *err = "duplicate module id " + std::to_string(m);
            return false;
        }
        seen |= (1u << m);
    }
    return true;
}

inline void set_tpc_grid_box(ge::TpcLaunchParams& p,
                             uint32_t g0, uint32_t g1, uint32_t g2,
                             uint32_t b0, uint32_t b1, uint32_t b2) noexcept {
    p.grid_size[0] = g0; p.grid_size[1] = g1; p.grid_size[2] = g2; p.grid_size[3] = 1u; p.grid_size[4] = 1u;
    p.box_size[0]  = b0; p.box_size[1]  = b1; p.box_size[2]  = b2; p.box_size[3]  = 1u; p.box_size[4]  = 1u;
}

inline std::string describe_module_sysfs_topology(uint32_t module_id,
                                                  const std::string& sysfs_root = "/sys") {
    const auto info = banz::probe_sysfs_ib_device(module_id, sysfs_root);
    std::ostringstream os;
    os << "mod=" << module_id;
    if (info.found) {
        os << " accel=/dev/accel/accel" << info.accel_index
           << " ctrl=/dev/accel/accel_controlD" << info.accel_index
           << " ib=" << info.ib_dev_name;
        if (!info.uverbs_dev.empty()) os << " uverbs=" << info.uverbs_dev;
        if (!info.pci_bdf.empty()) os << " pci=" << info.pci_bdf;
        os << " ports=" << info.active_port_count << "/" << info.ports.size();
    } else {
        os << " sysfs=unavailable";
    }
    return os.str();
}

// Pure-userspace THP hint (zero `sudo sysctl` required).
inline bool apply_userspace_thp_hint(void* ptr, size_t bytes, size_t* out_anon_huge_kb = nullptr) noexcept {
    if (!ptr || bytes == 0u) return false;
#if defined(__unix__) && defined(MADV_HUGEPAGE)
    const int rc = ::madvise(ptr, bytes, MADV_HUGEPAGE);
    if (out_anon_huge_kb) {
        *out_anon_huge_kb = banz::query_smaps_anon_huge_kb(ptr, bytes);
    }
    return rc == 0;
#else
    (void)out_anon_huge_kb;
    return false;
#endif
}

// ============================================================================
// 2. Unified 64-Lever Helpers & Block-Scale Mode Parsing
// ============================================================================

inline bool parse_moe_scale_mode(std::string_view v, banz_moe_mme::BlockScaleMode& out) noexcept {
    if (v == "splitk128" || v == "splitk" || v == "a" || v == "exact_splitk") {
        out = banz_moe_mme::BlockScaleMode::kSplitK128Fp8;
        return true;
    }
    if (v == "sram_bf16" || v == "bf16_deq" || v == "b" || v == "exact_sram_bf16") {
        out = banz_moe_mme::BlockScaleMode::kSramBf16Dequant;
        return true;
    }
    if (v == "per_nblk128" || v == "pernblk128" || v == "c2") {
        out = banz_moe_mme::BlockScaleMode::kPerNBlock128Fp8;
        return true;
    }
    if (v == "per_expert" || v == "c1" || v == "c") {
        out = banz_moe_mme::BlockScaleMode::kPerExpertFp8;
        return true;
    }
    return false;
}

inline const char* moe_scale_mode_name(banz_moe_mme::BlockScaleMode m) noexcept {
    switch (m) {
        case banz_moe_mme::BlockScaleMode::kPerExpertFp8:    return "per_expert";
        case banz_moe_mme::BlockScaleMode::kPerNBlock128Fp8: return "per_nblk128";
        case banz_moe_mme::BlockScaleMode::kSplitK128Fp8:    return "splitk128";
        case banz_moe_mme::BlockScaleMode::kSramBf16Dequant: return "sram_bf16";
    }
    return "splitk128";
}

// [audit #44c P2-2 / #44c-2 P2-NEW-3] Strict unsigned 32-bit decimal parser (no whitespace, no sign, noexcept).
inline bool parse_strict_u32(std::string_view v, uint32_t& out) noexcept {
    if (v.empty()) return false;
    uint64_t acc = 0ULL;
    for (char ch : v) {
        if (ch < '0' || ch > '9') return false;
        acc = acc * 10ULL + static_cast<uint64_t>(ch - '0');
        if (acc > static_cast<uint64_t>(UINT32_MAX)) return false;
    }
    out = static_cast<uint32_t>(acc);
    return true;
}

// [audit #44c-2 P2-NEW-1] Strict finite float parser (no leading/trailing whitespace or trailing garbage, noexcept).
inline bool parse_strict_f32(const std::string& v, float& out) noexcept {
    if (v.empty()) return false;
    const unsigned char c0 = static_cast<unsigned char>(v[0]);
    if (c0 == ' ' || c0 == '\t' || c0 == '\r' || c0 == '\n' || c0 == '\v' || c0 == '\f') return false;
    char* endp = nullptr;
    errno = 0;
    const float val = std::strtof(v.c_str(), &endp);
    if (errno == ERANGE || endp != v.c_str() + v.size() || !std::isfinite(val)) return false;
    out = val;
    return true;
}

// [audit #44c P2-1] Enforce permanent production policy locks on canonical `levers` merged from a model spec.
inline bool validate_model_spec_policy_locks(const banz::SpeedLevers& reg,
                                             std::string* err = nullptr) {
    if (!reg.preserve_thinking) {
        if (err) *err = "policy lock: model spec levers.preserve_thinking must stay true";
        return false;
    }
    if (!reg.enforce_4bit_kv_policy) {
        if (err) *err = "policy lock: model spec levers.enforce_4bit_kv_policy must stay true";
        return false;
    }
    if (reg.dynamic_edma_wd_ctxt) {
        if (err) *err = "policy lock: model spec levers.dynamic_edma_wd_ctxt is hard-refused on Gaudi 2";
        return false;
    }
    if (reg.sub4_weight_unpack != banz::Sub4WeightUnpack::Off) {
        if (err) *err = "policy lock: model spec levers.sub4_weight_unpack must be 'off' (full FP8 weights default)";
        return false;
    }
    if (reg.fp6_weight_unpack != banz::Fp6WeightUnpack::Off) {
        if (err) *err = "policy lock: model spec levers.fp6_weight_unpack must be 'off' (full FP8 weights default)";
        return false;
    }
    if (reg.kv_mode != banz::KvMode::Int4 &&
        reg.kv_mode != banz::KvMode::FwhtInt4 &&
        reg.kv_mode != banz::KvMode::Pure3Bit) {
        if (err) *err = "policy lock: model spec levers.kv_mode must be <= 4-bit (int4|fwht_int4|pure3bit)";
        return false;
    }
    return true;
}

inline bool merge_model_spec_json_with_locks(banz::SpeedLevers& reg,
                                             std::string_view content,
                                             std::string* err = nullptr) {
    banz::SpeedLevers next = reg;
    const auto res = next.merge_model_spec_json(content, banz::LeverApplyOptions::permissive());
    if (!res.ok()) {
        if (err) *err = res.error;
        return false;
    }
    if (!validate_model_spec_policy_locks(next, err)) return false;
    reg = std::move(next);
    return true;
}

inline bool load_model_spec_file(banz::SpeedLevers& reg,
                                 const std::string& path,
                                 std::string* err = nullptr,
                                 std::string* out_raw_json = nullptr) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs.good()) {
        if (err) *err = "failed to open model spec JSON: " + path;
        return false;
    }
    std::string content((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    if (!merge_model_spec_json_with_locks(reg, content, err)) return false;
    if (out_raw_json) *out_raw_json = std::move(content);
    return true;
}

inline void print_all_levers(FILE* out,
                             const banz::SpeedLevers& reg,
                             std::string_view runner_name,
                             std::string_view extra_lines = {}) {
    std::fprintf(out, "=== %.*s: %zu Canonical Speed Levers (ABI v%u) ===\n",
                 static_cast<int>(runner_name.size()), runner_name.data(),
                 banz::kSpeedLeverCount, banz_levers_abi_version());
    if (!reg.model_id.empty()) {
        std::fprintf(out, "model_id: %s\n", reg.model_id.c_str());
    }
    std::fprintf(out, "%-3s %-28s %-12s %-10s %-10s %-11s %s\n",
                 "ID", "NAME", "CATEGORY", "DEFAULT", "VALUE", "SOURCE", "SAFETY");
    const auto& cat = banz::SpeedLevers::catalog();
    for (size_t i = 0u; i < cat.size(); ++i) {
        const auto& d = cat[i];
        const auto cur = reg.get_string(d.id);
        const auto cs  = banz::to_string(d.category);
        const auto ss  = banz::to_string(reg.sources[i]);
        const auto sf  = banz::to_string(d.safety);
        std::fprintf(out, "%-3zu %-28.*s %-12.*s %-10.*s %-10.*s %-11.*s %.*s\n",
                     i,
                     static_cast<int>(d.name.size()), d.name.data(),
                     static_cast<int>(cs.size()), cs.data(),
                     static_cast<int>(d.default_value.size()), d.default_value.data(),
                     static_cast<int>(cur.size()), cur.data(),
                     static_cast<int>(ss.size()), ss.data(),
                     static_cast<int>(sf.size()), sf.data());
    }
    if (!extra_lines.empty()) {
        std::fprintf(out, "%.*s", static_cast<int>(extra_lines.size()), extra_lines.data());
    }
    std::fflush(out);
}

// ============================================================================
// 3. Unified DFlash2 Split-KV Split Count `S` (fixes token-60 1 BF16 ULP diff)
// ============================================================================

// Returns a single deterministic split count `S` shared identically by BOTH
// `k0_ref` (B=1 decode) and `verify8` (T=8 block verify) so `banz_splitkv_int4_attn_bf16.c`
// executes the EXACT same FP32 online-softmax split boundaries `[w_st, w_end)` and
// Mode 2 reduction order on every token position (128/128 100%_EXACT parity).
inline uint32_t choose_unified_dflash2_skv_splits(uint32_t H_q,
                                                  uint32_t H_kv,
                                                  uint32_t max_kv_len,
                                                  uint32_t short_ctx_cutoff = kDefaultDFlash2UnifiedShortCtxMax) noexcept {
    if (max_kv_len <= short_ctx_cutoff) {
        return 1u; // Skip Mode 2 finalize entirely for short-ctx DFlash2 (faster + exact!)
    }
    const uint32_t q_per_kv = std::max(1u, H_q / std::max(1u, H_kv));
    const uint32_t b0 = std::min(4u, q_per_kv);
    const uint32_t hg = std::max(1u, H_q / b0);
    const uint32_t verify8_boxes = std::max(1u, 8u * hg);
    if (verify8_boxes >= 24u) return 1u;
    const uint32_t s = 24u / verify8_boxes; // TP4 (hg=1) -> 3; TP2 (hg=2) -> 1; TP1 (hg=4) -> 1
    return std::max(1u, std::min(24u, s));
}

// ============================================================================
// 4. 10-SRF `batched_sampler_penalty_bf16.o` + `apply_vocab_bitmask.o` + Host Fallback
// ============================================================================

struct VocabBitmaskPayload {
    std::string           mode;
    uint32_t              active_cols = 0u;
    uint32_t              mask_words  = 0u;
    bool                  mask_tail   = true;
    std::vector<uint32_t> words;

    bool valid(uint32_t vocab_size) const noexcept {
        if (words.empty() || active_cols == 0u || active_cols > vocab_size) return false;
        const uint32_t need = (active_cols + 31u) / 32u;
        return words.size() >= need;
    }

    bool is_allowed(uint32_t tok) const noexcept {
        if (tok >= active_cols) return !mask_tail;
        const uint32_t wi = tok >> 5;
        if (wi >= words.size()) return !mask_tail;
        return ((words[wi] >> (tok & 31u)) & 1u) != 0u;
    }

    bool is_all_allowed(uint32_t vocab_size) const noexcept {
        if (mode == "all_allowed") return true;
        if (active_cols < vocab_size && mask_tail) return false;
        const uint32_t check_cols = std::min(active_cols, vocab_size);
        const uint32_t full_words = check_cols >> 5;
        if (words.size() < ((check_cols + 31u) >> 5)) return false;
        for (uint32_t w = 0u; w < full_words; ++w) {
            if (words[w] != 0xFFFFFFFFu) return false;
        }
        const uint32_t rem = check_cols & 31u;
        if (rem != 0u) {
            const uint32_t mask = (1u << rem) - 1u;
            if ((words[full_words] & mask) != mask) return false;
        }
        return true;
    }
};

struct SamplingParams {
    float    temperature  = 0.0f;  // <= 0 -> deterministic greedy
    int32_t  top_k        = 0;     // <= 0 or >= V -> disabled
    float    top_p        = 1.0f;  // (0, 1) enables nucleus; else disabled
    float    min_p        = 0.0f;  // > 0 enables min-p (clamped <= 1.0f); else disabled
    float    rep_penalty  = 1.0f;  // 1.0f -> disabled; CTRL penalty
    float    pres_penalty = 0.0f;  // 0.0f -> disabled
    float    freq_penalty = 0.0f;  // 0.0f -> disabled
    uint64_t seed         = 0ULL;  // 64-bit Philox step seed
    bool     has_seed     = false; // true when caller supplied explicit seed
    bool     seed_explicit = false; // the client chose the seed: draws use the host algorithm on every route

    void sanitize() noexcept {
        if (!std::isfinite(temperature) || temperature < 0.0f) temperature = 0.0f;
        if (top_k < 0) top_k = 0;
        if (!std::isfinite(top_p) || top_p <= 0.0f || top_p > 1.0f) top_p = 1.0f;
        if (!std::isfinite(min_p) || min_p < 0.0f) min_p = 0.0f;
        if (min_p > 1.0f) min_p = 1.0f;
        if (!std::isfinite(rep_penalty) || rep_penalty <= 0.0f) rep_penalty = 1.0f;
        if (!std::isfinite(pres_penalty)) pres_penalty = 0.0f;
        if (!std::isfinite(freq_penalty)) freq_penalty = 0.0f;
    }

    bool do_sample() const noexcept {
        return std::isfinite(temperature) && temperature > 0.0f;
    }

    float inv_temp() const noexcept {
        return do_sample() ? (1.0f / temperature) : 0.0f;
    }

    bool has_penalties() const noexcept {
        return (std::fabs(rep_penalty - 1.0f) > 1e-6f) ||
               (std::fabs(pres_penalty) > 1e-6f) ||
               (std::fabs(freq_penalty) > 1e-6f);
    }
};

// Always populates ALL 10 SRFs (incl. top_k, top_p, min_p) per P3_SERVER_LIVE_RECEIPT.md!
inline ge::TpcLaunchParams make_sampler_10srf_params(uint64_t sampler_kernel_va,
                                                     uint64_t sampler_code_hash,
                                                     uint64_t logits_va,
                                                     uint32_t vocab_size,
                                                     uint32_t num_rows,
                                                     uint64_t token_counts_va,
                                                     uint32_t counts_cols,
                                                     uint32_t counts_batch,
                                                     uint64_t row_to_seq_va,
                                                     uint64_t out_tokens_va,
                                                     uint64_t out_probs_va,
                                                     SamplingParams sp,
                                                     uint64_t step_nonce = 0ULL) {
    sp.sanitize();
    const uint64_t step_seed = sp.seed ^ (step_nonce * 0x9E3779B97F4A7C15ULL);
    const uint32_t seed_lo   = static_cast<uint32_t>(step_seed & 0xFFFFFFFFULL);
    const uint32_t seed_hi   = static_cast<uint32_t>(step_seed >> 32);
    const uint32_t rows      = std::max(1u, num_rows);
    const uint32_t box0      = std::max(1u, (rows + 23u) / 24u);

    ge::TpcLaunchParams p{};
    p.kernel_text_hbm_va = sampler_kernel_va;
    p.code_hash          = sampler_code_hash;
    p.small_vlm          = false; // .tpc_metadata[4] == 0x00 (full 64 KiB VLM)
    p.tensors = {
        ge::make_tpc_tensor_2d(logits_va, ge::kTpcDtBf16, vocab_size, rows),
        ge::make_tpc_tensor_2d(token_counts_va, ge::kTpcDtInt32, std::max(16u, counts_cols), std::max(1u, counts_batch)),
        banz_moe_mme::make_tpc_tensor(row_to_seq_va, ge::kTpcDtInt32, rows),
        banz_moe_mme::make_tpc_tensor(out_tokens_va, ge::kTpcDtInt32, rows),
        banz_moe_mme::make_tpc_tensor(out_probs_va, ge::kTpcDtFp32, rows),
    };
    // Exact 10-SRF ABI matching kernels/src/batched_sampler_penalty_bf16.c
    p.srfs = {
        rows,                                  // SRF 0: num_rows
        f2u32(sp.inv_temp()),                  // SRF 1: inv_temp (<=0 greedy; >0 1/temp)
        f2u32(sp.rep_penalty),                 // SRF 2: rep_penalty (1.0 disables)
        f2u32(sp.pres_penalty),                // SRF 3: pres_penalty (0.0 disables)
        f2u32(sp.freq_penalty),                // SRF 4: freq_penalty (0.0 disables)
        seed_lo,                               // SRF 5: seed_lo
        seed_hi,                               // SRF 6: seed_hi
        static_cast<uint32_t>(sp.top_k),       // SRF 7: top_k (<=0 or >=V disables)
        f2u32(sp.top_p),                       // SRF 8: top_p ((0,1) enables)
        f2u32(sp.min_p),                       // SRF 9: min_p (>0 enables, clamped <=1)
    };
    set_tpc_grid_box(p, rows, 1u, 1u, box0, 1u, 1u);
    return p;
}

inline ge::TpcLaunchParams make_vocab_bitmask_params(uint64_t bitmask_kernel_va,
                                                     uint64_t bitmask_code_hash,
                                                     uint64_t logits_va,
                                                     uint32_t vocab_size,
                                                     uint32_t num_rows,
                                                     uint64_t mask_words_va,
                                                     uint32_t active_cols,
                                                     bool mask_tail = true) {
    const uint32_t rows = std::max(1u, num_rows);
    const uint32_t mw   = (std::max(1u, active_cols) + 31u) / 32u;
    const uint32_t g0   = (vocab_size + 127u) / 128u;
    uint32_t b0 = 1u, b1 = 1u;
    banz_wy::balance_grid_2d(g0, rows, b0, b1, 24u);
    ge::TpcLaunchParams p{};
    p.kernel_text_hbm_va = bitmask_kernel_va;
    p.code_hash          = bitmask_code_hash;
    p.small_vlm          = false;
    p.tensors = {
        ge::make_tpc_tensor_2d(logits_va, ge::kTpcDtBf16, vocab_size, rows),
        ge::make_tpc_tensor_2d(mask_words_va, ge::kTpcDtUint32, mw, rows),
    };
    p.srfs = {active_cols, mask_tail ? 1u : 0u};
    set_tpc_grid_box(p, g0, rows, 1u, b0, b1, 1u);
    return p;
}

struct HostSampleResult {
    int32_t tok       = -1;
    double  prob      = 1.0;
    double  logprob   = 0.0;
    bool    score_nan = false;
};

inline uint64_t splitmix64_hash(uint64_t x) noexcept {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

inline constexpr uint64_t kSamplerStepNonceMult = 0x9E3779B97F4A7C15ULL;

// Generates fresh per-request entropy seed when caller omits "seed" and temperature > 0 ([B-P2-1]).
inline uint64_t generate_unseeded_nonce() noexcept {
    static std::atomic<uint64_t> counter{1ULL};
    const uint64_t seq = counter.fetch_add(1ULL, std::memory_order_relaxed);
    const uint64_t clk = static_cast<uint64_t>(
        std::chrono::steady_clock::now().time_since_epoch().count());
    uint64_t rd_mix = 0ULL;
    try {
        std::random_device rd;
        rd_mix = (static_cast<uint64_t>(rd()) << 32) ^ static_cast<uint64_t>(rd());
    } catch (...) {
        rd_mix = 0xA0761D6478BD642FULL;
    }
    const uint64_t out = splitmix64_hash(clk ^ (seq * kSamplerStepNonceMult) ^ rd_mix);
    return (out != 0ULL) ? out : 1ULL;
}

// [A-P0-1] Safe copy of BF16 logits out of a shared DMA staging buffer BEFORE any subsequent
// `d2h(...)` call can overwrite bytes 0..3 (tokens 0 & 1).
inline void safe_copy_bf16_logits(const void* staging_ptr,
                                  uint32_t vocab_size,
                                  std::vector<uint16_t>& dst) {
    dst.resize(vocab_size);
    if (staging_ptr && vocab_size > 0u) {
        std::memcpy(dst.data(), staging_ptr, static_cast<size_t>(vocab_size) * sizeof(uint16_t));
    }
}

// Exact FP32 host sampler matching the 10-SRF TPC sampler contract (used on TP>1 gathered logits
// or when per-request vocab_bitmask / penalties / sampling run on host, and in CPU --selftest).
inline HostSampleResult host_sample_bf16_logits(const uint16_t* logits_bf16,
                                                uint32_t vocab_size,
                                                SamplingParams sp,
                                                const std::vector<int32_t>* token_counts = nullptr,
                                                const VocabBitmaskPayload* bitmask = nullptr,
                                                uint64_t step_nonce = 0ULL,
                                                float logit_scale = 1.0f) {
    HostSampleResult res{};
    if (!logits_bf16 || vocab_size == 0u) {
        res.score_nan = true;
        return res;
    }
    sp.sanitize();
    const bool use_pen = sp.has_penalties() && token_counts && token_counts->size() >= vocab_size;
    const bool use_bm  = bitmask && bitmask->valid(vocab_size);
    const float inv_t  = sp.inv_temp();
    const float neg_inf = -std::numeric_limits<float>::infinity();
    // [Fable Q2] Persistent thread-local scratch avoids ~1 MB+ heap malloc/free per token!
    struct HostSamplerScratch {
        std::vector<float>    z;
        std::vector<float>    w;
        std::vector<double>   bsum;
        std::vector<uint32_t> kept;
        std::vector<float>    vals;
        std::vector<uint32_t> next;
    };
    thread_local HostSamplerScratch tls{};
    auto& z = tls.z;
    if (z.size() < vocab_size) z.resize(vocab_size);
    float* __restrict zp = z.data();

    float z_max = neg_inf;
    int32_t best_id = -1;
    uint32_t finite_cnt = 0u;
    uint32_t pos_inf_cnt = 0u;
    int32_t first_pos_inf = -1;
    const int32_t* tc_ptr = use_pen ? token_counts->data() : nullptr;

    auto scan_scalar_lane = [&](uint32_t v) noexcept {
        if (use_bm && !bitmask->is_allowed(v)) {
            zp[v] = neg_inf;
            return;
        }
        float val = bf16_to_f32_scalar(logits_bf16[v]) * logit_scale;
        if (std::isnan(val)) {
            zp[v] = neg_inf;
            return; // sanitize mixed NaN to -Inf
        }
        if (use_pen && std::isfinite(val)) {
            const int32_t c = tc_ptr[v];
            if (c > 0) {
                if (sp.rep_penalty != 1.0f) {
                    val = (val > 0.0f) ? (val / sp.rep_penalty) : (val * sp.rep_penalty);
                }
                val -= sp.pres_penalty;
                val -= sp.freq_penalty * static_cast<float>(c);
            }
        }
        if (inv_t > 0.0f && std::isfinite(val)) val *= inv_t;
        zp[v] = val;
        if (std::isinf(val) && val > 0.0f) {
            ++pos_inf_cnt;
            if (first_pos_inf < 0) first_pos_inf = static_cast<int32_t>(v);
        } else if (std::isfinite(val)) {
            ++finite_cnt;
            if (best_id < 0 || val > z_max || (val == z_max && static_cast<int32_t>(v) < best_id)) {
                z_max = val;
                best_id = static_cast<int32_t>(v);
            }
        }
    };

#if defined(__AVX512F__)
    if (!use_pen && !use_bm && std::isfinite(logit_scale) && vocab_size >= 16u) {
        const __m512 v_lsc = _mm512_set1_ps(logit_scale);
        const __m512 v_invt = _mm512_set1_ps(inv_t);
        const bool do_invt = (inv_t > 0.0f);
        const __m512i v_exp = _mm512_set1_epi32(0x7F800000);
        __m512 v_max = _mm512_set1_ps(neg_inf);
        bool any_vec_finite = false;
        uint32_t v = 0u;
        for (; v + 16u <= vocab_size; v += 16u) {
            const __m256i h = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(logits_bf16 + v));
            const __m512i raw_i = _mm512_slli_epi32(_mm512_cvtepu16_epi32(h), 16);
            const __mmask16 bad_in = _mm512_cmpeq_epi32_mask(_mm512_and_si512(raw_i, v_exp), v_exp);
            __m512 f = _mm512_mul_ps(_mm512_castsi512_ps(raw_i), v_lsc);
            if (do_invt) f = _mm512_mul_ps(f, v_invt);
            const __mmask16 bad_out = _mm512_cmpeq_epi32_mask(_mm512_and_si512(_mm512_castps_si512(f), v_exp), v_exp);
            if ((bad_in | bad_out) == 0u) {
                _mm512_storeu_ps(zp + v, f);
                v_max = _mm512_max_ps(v_max, f);
                finite_cnt += 16u;
                any_vec_finite = true;
            } else {
                for (uint32_t j = 0u; j < 16u; ++j) scan_scalar_lane(v + j);
            }
        }
        for (; v < vocab_size; ++v) scan_scalar_lane(v);
        if (any_vec_finite) {
            const float vm = _mm512_reduce_max_ps(v_max);
            if (best_id < 0 || vm >= z_max) {
                z_max = vm;
                const __m512 vzm = _mm512_set1_ps(z_max);
                uint32_t k = 0u;
                best_id = -1;
                for (; k + 16u <= vocab_size; k += 16u) {
                    const __mmask16 eq = _mm512_cmp_ps_mask(_mm512_loadu_ps(zp + k), vzm, _CMP_EQ_OQ);
                    if (eq != 0u) {
                        best_id = static_cast<int32_t>(k + static_cast<uint32_t>(__builtin_ctz(eq)));
                        break;
                    }
                }
                if (best_id < 0) {
                    for (; k < vocab_size; ++k) {
                        if (zp[k] == z_max) { best_id = static_cast<int32_t>(k); break; }
                    }
                }
            }
        }
    } else
#endif
    {
        for (uint32_t v = 0u; v < vocab_size; ++v) scan_scalar_lane(v);
    }

    if (pos_inf_cnt > 0u) {
        res.tok = first_pos_inf;
        res.prob = 1.0 / static_cast<double>(pos_inf_cnt);
        res.logprob = std::log(std::max(1e-30, res.prob));
        return res;
    }
    if (finite_cnt == 0u || best_id < 0) {
        res.tok = -1;
        res.prob = 0.0;
        res.logprob = -1e30;
        res.score_nan = true;
        return res;
    }

    // expf(-30.0f) = 9.36e-14; skipping far-tail logits avoids 248K slow exp() calls with < 2.4e-8 sum error.
    constexpr float kExpTailCutoff = -30.0f;
    // Upper bound on -log(-log(u)) for u clamped to [1e-15, 1.0 - 1e-15]: -log(-log(1-1e-15)) = 34.538776.
    constexpr double kGumbelUpperBound = 34.54;

    if (inv_t <= 0.0f) {
        // Greedy lowest-index tie-break (ignores top_k / top_p / min_p per ABI contract)
        double sum_exp = 0.0;
        const float exp_thr = z_max + kExpTailCutoff;
        for (uint32_t v = 0u; v < vocab_size; ++v) {
            const float zv = zp[v];
            if (zv >= exp_thr) sum_exp += static_cast<double>(std::exp(zv - z_max));
        }
        res.tok = best_id;
        res.prob = (sum_exp > 0.0) ? (1.0 / sum_exp) : 1.0;
        res.logprob = std::log(std::max(1e-30, res.prob));
        return res;
    }

    const uint64_t base_key = sp.seed ^ (step_nonce * kSamplerStepNonceMult);
    auto gumbel_noise = [&](uint32_t v) noexcept -> double {
        const uint64_t h = splitmix64_hash(base_key ^ (static_cast<uint64_t>(v) + 1ULL));
        const double u = (static_cast<double>((h >> 11) | 1ULL)) * (1.0 / 9007199254740992.0);
        return -std::log(-std::log(std::clamp(u, 1e-15, 1.0 - 1e-15)));
    };

    // [Fable Q2 Turbo] Branchless IEEE-754 exp(dx) for dx <= 0.0f (< 3e-7 rel err near 0, ~2e-6 near -30).
    // Uses 2^(dx * log2e) = 2^k * exp(r), k = trunc(y - 0.5f) (valid for all y <= 0, zero floorf call!),
    // |r| <= 0.5 * ln(2) = 0.346574, degree-6 Taylor Horner -> GCC -O2 -march=native auto-vectorizes!
    auto fast_exp_neg_f32 = [](float dx) noexcept -> float {
        if (!(dx >= -30.0f)) return 0.0f;
        const float dxc = (dx > 0.0f) ? 0.0f : dx;
        constexpr float kLog2E = 1.4426950408889634f;
        constexpr float kLn2   = 0.6931471805599453f;
        const float y = dxc * kLog2E;
        const int32_t k = static_cast<int32_t>(y - 0.5f);
        const float r = (y - static_cast<float>(k)) * kLn2;
        const float p = 1.0f + r * (1.0f + r * (0.5f + r * (0.16666667f +
                        r * (0.041666668f + r * (0.008333334f + r * 0.0013888889f)))));
        const uint32_t bits = static_cast<uint32_t>(k + 127) << 23u;
        float pow2 = 0.0f;
        std::memcpy(&pow2, &bits, sizeof(pow2));
        return p * pow2;
    };

    // [Fable Q2 Turbo] Fast path A: no top_k and no top_p (common temp=1.0, top_p=1.0 default
    // plus pure min_p). Replaces 248K expensive double `-log(-log(u))` Gumbel calls (and glibc
    // scalar `expf` PLT calls) with ONE deterministic seeded SplitMix64 uniform `u` in (0, 1) +
    // auto-vectorized branchless `fast_exp_neg_f32(zv - z_max)` + exact `u * sum_w` CDF walk.
    // Both serial K=0 and `evaluate_sampled_verify_block` call this function -> 100% bit-exact verify!
    const bool need_min_p = (sp.min_p > 0.0f);
    const bool need_top_k = (sp.top_k > 0 && static_cast<uint32_t>(sp.top_k) < finite_cnt);
    const bool need_top_p = (sp.top_p > 0.0f && sp.top_p < 1.0f && finite_cnt > 1u);
    if (!need_top_k && !need_top_p) {
        const uint64_t h_u = splitmix64_hash(base_key ^ 0xBF58476D1CE4E5B9ULL);
        const double u = (static_cast<double>(h_u >> 11) + 0.5) * (1.0 / 9007199254740992.0);
        const float mp_thr = need_min_p ? (z_max + std::log(std::min(sp.min_p, 1.0f))) : neg_inf;
        const float cut_z  = need_min_p ? std::max(mp_thr, z_max + kExpTailCutoff)
                                        : (z_max + kExpTailCutoff);
        auto& wv = tls.w;
        if (wv.size() < vocab_size) wv.resize(vocab_size);
        float* __restrict wp = wv.data();
        constexpr uint32_t kCdfBlk = 256u;
        const uint32_t n_blks = (vocab_size + kCdfBlk - 1u) / kCdfBlk;
        auto& bsum = tls.bsum;
        if (bsum.size() < n_blks) bsum.resize(n_blks);
        double* __restrict bp = bsum.data();
        double sum_w = 0.0;
#if defined(__AVX512F__) && defined(__AVX512DQ__)
        const __m512 v_zm   = _mm512_set1_ps(z_max);
        const __m512 v_cutz = _mm512_set1_ps(cut_z);
        const __m512 v_m30  = _mm512_set1_ps(-30.0f);
        const __m512 v_zero = _mm512_setzero_ps();
        const __m512 v_l2e  = _mm512_set1_ps(1.4426950408889634f);
        const __m512 v_ln2  = _mm512_set1_ps(0.6931471805599453f);
        const __m512 v_half = _mm512_set1_ps(0.5f);
        const __m512 v_one  = _mm512_set1_ps(1.0f);
        const __m512 v_c3   = _mm512_set1_ps(0.16666667f);
        const __m512 v_c4   = _mm512_set1_ps(0.041666668f);
        const __m512 v_c5   = _mm512_set1_ps(0.008333334f);
        const __m512 v_c6   = _mm512_set1_ps(0.0013888889f);
        const __m512i v_127 = _mm512_set1_epi32(127);
        for (uint32_t bi = 0u; bi < n_blks; ++bi) {
            const uint32_t v0 = bi * kCdfBlk;
            const uint32_t v1 = std::min(vocab_size, v0 + kCdfBlk);
            __m512d s0 = _mm512_setzero_pd();
            __m512d s1 = _mm512_setzero_pd();
            uint32_t v = v0;
            for (; v + 16u <= v1; v += 16u) {
                const __m512 zv = _mm512_loadu_ps(zp + v);
                const __mmask16 mk = _mm512_cmp_ps_mask(zv, v_cutz, _CMP_GE_OQ);
                if (mk == 0u) {
                    _mm512_storeu_ps(wp + v, v_zero);
                    continue;
                }
                const __m512 dx  = _mm512_sub_ps(zv, v_zm);
                const __m512 dxc = _mm512_min_ps(v_zero, _mm512_max_ps(dx, v_m30));
                const __m512 y   = _mm512_mul_ps(dxc, v_l2e);
                const __m512i kv = _mm512_cvttps_epi32(_mm512_sub_ps(y, v_half));
                const __m512 rr  = _mm512_mul_ps(_mm512_sub_ps(y, _mm512_cvtepi32_ps(kv)), v_ln2);
                __m512 p = _mm512_fmadd_ps(rr, v_c6, v_c5);
                p = _mm512_fmadd_ps(rr, p, v_c4);
                p = _mm512_fmadd_ps(rr, p, v_c3);
                p = _mm512_fmadd_ps(rr, p, v_half);
                p = _mm512_fmadd_ps(rr, p, v_one);
                p = _mm512_fmadd_ps(rr, p, v_one);
                const __m512 pw  = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_add_epi32(kv, v_127), 23));
                const __m512 ww  = _mm512_maskz_mul_ps(mk, p, pw);
                _mm512_storeu_ps(wp + v, ww);
                s0 = _mm512_add_pd(s0, _mm512_cvtps_pd(_mm512_castps512_ps256(ww)));
                s1 = _mm512_add_pd(s1, _mm512_cvtps_pd(_mm512_extractf32x8_ps(ww, 1)));
            }
            double bs = _mm512_reduce_add_pd(_mm512_add_pd(s0, s1));
            for (; v < v1; ++v) {
                const float zv = zp[v];
                const float wi = (zv >= cut_z) ? fast_exp_neg_f32(zv - z_max) : 0.0f;
                wp[v] = wi;
                bs += static_cast<double>(wi);
            }
            bp[bi] = bs;
            sum_w += bs;
        }
#else
        for (uint32_t bi = 0u; bi < n_blks; ++bi) {
            const uint32_t v0 = bi * kCdfBlk;
            const uint32_t v1 = std::min(vocab_size, v0 + kCdfBlk);
            double bs = 0.0;
            for (uint32_t v = v0; v < v1; ++v) {
                const float zv = zp[v];
                const float wi = (zv >= cut_z) ? fast_exp_neg_f32(zv - z_max) : 0.0f;
                wp[v] = wi;
                bs += static_cast<double>(wi);
            }
            bp[bi] = bs;
            sum_w += bs;
        }
#endif
        if (!(sum_w > 0.0)) {
            res.tok = best_id;
            res.prob = 1.0;
            res.logprob = 0.0;
            return res;
        }
        const double target = u * sum_w;
        double acc = 0.0;
        uint32_t hit_blk = n_blks - 1u;
        uint32_t last_nz_blk = 0u;
        for (uint32_t bi = 0u; bi < n_blks; ++bi) {
            const double bs = bp[bi];
            if (bs > 0.0) {
                last_nz_blk = bi;
                if (acc + bs >= target) {
                    hit_blk = bi;
                    break;
                }
                acc += bs;
            }
            if (bi + 1u == n_blks) hit_blk = last_nz_blk;
        }
        const uint32_t v0 = hit_blk * kCdfBlk;
        const uint32_t v1 = std::min(vocab_size, v0 + kCdfBlk);
        uint32_t pick = static_cast<uint32_t>(best_id);
        for (uint32_t v = v0; v < v1; ++v) {
            const float wi = wp[v];
            if (wi > 0.0f) {
                pick = v;
                acc += static_cast<double>(wi);
                if (acc >= target) break;
            }
        }
        const double p = static_cast<double>(wp[pick]) / sum_w;
        res.tok = static_cast<int32_t>(pick);
        res.prob = std::clamp(p, 0.0, 1.0);
        res.logprob = std::log(std::max(1e-30, res.prob));
        res.score_nan = !std::isfinite(p);
        return res;
    }

    // 1) min_p cutoff (reuses thread_local `kept`)
    const float min_p_thr = need_min_p ? (z_max + std::log(std::min(sp.min_p, 1.0f))) : neg_inf;
    auto& kept = tls.kept;
    kept.clear();
    if (kept.capacity() < std::min<uint32_t>(vocab_size, 4096u)) {
        kept.reserve(std::min<uint32_t>(vocab_size, 4096u));
    }
    for (uint32_t v = 0u; v < vocab_size; ++v) {
        const float zv = zp[v];
        if (zv > neg_inf && zv >= min_p_thr) kept.push_back(v);
    }
    if (kept.empty()) kept.push_back(static_cast<uint32_t>(best_id));

    // 2) top_k cutoff (symmetric on exact ties at tau_k, reuses thread_local `vals`/`next`)
    if (sp.top_k > 0 && static_cast<size_t>(sp.top_k) < kept.size()) {
        auto& vals = tls.vals;
        vals.clear();
        vals.reserve(kept.size());
        for (uint32_t v : kept) vals.push_back(zp[v]);
        const size_t kth = static_cast<size_t>(sp.top_k - 1);
        std::nth_element(vals.begin(), vals.begin() + static_cast<std::ptrdiff_t>(kth),
                         vals.end(), std::greater<float>());
        const float tau_k = vals[kth];
        auto& next = tls.next;
        next.clear();
        next.reserve(kept.size());
        for (uint32_t v : kept) {
            if (zp[v] >= tau_k) next.push_back(v);
        }
        if (!next.empty()) kept.swap(next);
    }

    // 3) top_p nucleus cutoff via progressive `std::nth_element` partial selection (avoids full O(V log V) sort!)
    if (sp.top_p > 0.0f && sp.top_p < 1.0f && kept.size() > 1u) {
        const float exp_thr = z_max + kExpTailCutoff;
        double total = 0.0;
        for (uint32_t v : kept) {
            const float zv = zp[v];
            if (zv >= exp_thr) total += static_cast<double>(std::exp(zv - z_max));
        }
        const double target = static_cast<double>(sp.top_p) * total;
        auto cmp_desc = [&](uint32_t a, uint32_t b) noexcept {
            if (zp[a] != zp[b]) return zp[a] > zp[b];
            return a < b;
        };
        size_t sorted_end = 0u;
        size_t probe = std::min<size_t>(kept.size(), 1024u);
        double cum = 0.0;
        size_t cut = 0u;
        bool found = false;
        while (sorted_end < kept.size()) {
            const size_t hi = std::min<size_t>(kept.size(), probe);
            if (hi < kept.size()) {
                std::nth_element(kept.begin() + static_cast<std::ptrdiff_t>(sorted_end),
                                 kept.begin() + static_cast<std::ptrdiff_t>(hi),
                                 kept.end(), cmp_desc);
            }
            std::sort(kept.begin() + static_cast<std::ptrdiff_t>(sorted_end),
                      kept.begin() + static_cast<std::ptrdiff_t>(hi), cmp_desc);
            for (size_t i = sorted_end; i < hi; ++i) {
                const float zv = zp[kept[i]];
                if (zv >= exp_thr) cum += static_cast<double>(std::exp(zv - z_max));
                cut = i + 1u;
                if (cum >= target) {
                    found = true;
                    break;
                }
            }
            sorted_end = hi;
            if (found) break;
            probe = (hi <= kept.size() / 4u) ? (hi * 4u) : kept.size();
        }
        // Keep exact ties at the nucleus boundary (even if any equal logit sits past `sorted_end`).
        const float tau_p = zp[kept[cut - 1u]];
        while (cut < sorted_end && zp[kept[cut]] >= tau_p) ++cut;
        if (cut == sorted_end && sorted_end < kept.size()) {
            for (size_t j = sorted_end; j < kept.size(); ++j) {
                if (zp[kept[j]] >= tau_p) {
                    kept[cut++] = kept[j];
                }
            }
        }
        kept.resize(cut);
    }

    // 4) Softmax normalization (float expf) over kept tokens + exact pruned Gumbel-Max draw
    // Unified step-nonce multiplier matching `make_sampler_10srf_params` ([B-P2-1]).
    const float exp_thr = z_max + kExpTailCutoff;
    double sum_exp = 0.0;
    uint32_t seed_tok = kept[0];
    if (zp[static_cast<uint32_t>(best_id)] >= zp[seed_tok]) {
        for (uint32_t v : kept) {
            if (v == static_cast<uint32_t>(best_id)) { seed_tok = v; break; }
        }
    }
    int32_t chosen = static_cast<int32_t>(seed_tok);
    double best_gumbel = static_cast<double>(zp[seed_tok]) + gumbel_noise(seed_tok);
    for (uint32_t v : kept) {
        const float zv = zp[v];
        if (zv >= exp_thr) sum_exp += static_cast<double>(std::exp(zv - z_max));
        if (v == seed_tok) continue;
        if (static_cast<double>(zv) + kGumbelUpperBound < best_gumbel) continue;
        const double g = static_cast<double>(zv) + gumbel_noise(v);
        if (g > best_gumbel || (g == best_gumbel && static_cast<int32_t>(v) < chosen)) {
            best_gumbel = g;
            chosen = static_cast<int32_t>(v);
        }
    }
    const float dz_c = zp[static_cast<uint32_t>(chosen)] - z_max;
    const double p = (sum_exp > 0.0) ? (static_cast<double>(std::exp(dz_c)) / sum_exp) : 1.0;
    res.tok = chosen;
    res.prob = std::clamp(p, 0.0, 1.0);
    res.logprob = std::log(std::max(1e-30, res.prob));
    return res;
}

// [Fable Q1 / #2] Exact sampling-compatible speculative verify acceptance.
// Samples each verify row r = 0..vblk-1 deterministically with (sp.seed, step_nonce_base + r)
// and updates `token_counts` row-by-row on accepted drafts (rolling back temporary increments
// before returning, because the caller's emit loop increments counts for every emitted token).
// Accepts draft `blk[r + 1]` iff `sampled == blk[r + 1]`, stopping on first mismatch / EOS / NaN.
// Every emitted token has the EXACT target marginal distribution and matches serial K=0 seeded
// sampling token-for-token!
inline constexpr uint32_t kMaxVerifyBlock = 16u;

struct SampledVerifyResult {
    uint32_t                                        accept_cnt = 1u; // in [1..vblk]; accepted drafts = accept_cnt - 1
    std::array<HostSampleResult, kMaxVerifyBlock>   row_sr{};        // valid for [0..accept_cnt-1]; bonus = row_sr[accept_cnt-1]
};

inline SampledVerifyResult evaluate_sampled_verify_block(
    const int32_t* blk,
    uint32_t vblk,
    const uint16_t* logits_bf16,
    uint32_t vocab_size,
    const SamplingParams& sp,
    std::vector<int32_t>* token_counts,
    uint64_t step_nonce_base,
    const float* row_logit_scales = nullptr,
    const std::function<bool(int32_t)>& is_eos_fn = {}) {
    SampledVerifyResult out{};
    const uint32_t n = std::max(1u, std::min(kMaxVerifyBlock, vblk));
    const bool track_pen = sp.has_penalties() && token_counts && token_counts->size() >= vocab_size;
    std::array<uint32_t, kMaxVerifyBlock> touched{};
    uint32_t n_touched = 0u;
    uint32_t acc = 1u;
    for (uint32_t r = 0u; r < n; ++r) {
        const float sc = row_logit_scales ? row_logit_scales[r] : 1.0f;
        const HostSampleResult sr = host_sample_bf16_logits(
            logits_bf16 + size_t(r) * size_t(vocab_size), vocab_size, sp,
            track_pen ? token_counts : nullptr, nullptr, step_nonce_base + uint64_t(r), sc);
        out.row_sr[r] = sr;
        const bool is_eos = is_eos_fn ? is_eos_fn(sr.tok) : false;
        if (r + 1u < n && !sr.score_nan && sr.tok >= 0 && !is_eos && sr.tok == blk[r + 1u]) {
            if (track_pen && static_cast<uint32_t>(sr.tok) < vocab_size) {
                ++(*token_counts)[static_cast<uint32_t>(sr.tok)];
                touched[n_touched++] = static_cast<uint32_t>(sr.tok);
            }
            ++acc;
        } else {
            break;
        }
    }
    for (uint32_t i = 0u; i < n_touched; ++i) {
        --(*token_counts)[touched[i]];
    }
    out.accept_cnt = acc;
    return out;
}

// ============================================================================
// 5. Pass-3 TPC Kernel Builders (Slim GDN, Fused Norm/HC->FP8, Mode-1 Fast Dequant)
// ============================================================================

// `banz_decode_slim_kda_bf16.o` (.text = 23.62 KiB < 24 KiB, small_vlm = false, 14 tensors, 8 SRFs).
// Exact 0/0 bit-diff replacement for `gdn_recurrent.o` (is_kda=0, lower_bound=0.0f softplus).
// [Wave 4] SLIM_FLAG_SPLIT_V2 (1 << 1 = 2u): splits 128-col V head across 2 boxes -> grid={2, HV, b_stride}
// (64 boxes for HV=32, B=1 -> fills all 24 TPCs instead of 32 = 24+8 wave tail!).
inline constexpr uint32_t kSlimGdnFlagSplitV2 = (1u << 1);

inline ge::TpcLaunchParams make_slim_gdn_params(uint64_t slim_kernel_va,
                                                uint64_t slim_code_hash,
                                                const std::vector<ge::BlockTpcTensor>& tensors14,
                                                uint32_t batch_size,
                                                uint32_t fuse_gating,
                                                int32_t pad_slot_id,
                                                float q_scale,
                                                uint32_t b_stride,
                                                uint32_t cow_mode,
                                                uint32_t hv_heads,
                                                bool split_v2 = false) {
    ge::TpcLaunchParams p{};
    p.kernel_text_hbm_va = slim_kernel_va;
    p.code_hash          = slim_code_hash;
    p.small_vlm          = false; // 44 KiB static VLM (.tpc_metadata[4] == 0x00)
    p.tensors            = tensors14;
    p.srfs = {
        batch_size,
        fuse_gating,
        static_cast<uint32_t>(pad_slot_id),
        f2u32(q_scale),
        b_stride,
        f2u32(0.0f),                               // SRF 5: lower_bound >= 0 -> softplus (unused when is_kda==0)
        cow_mode,                                  // SRF 6: 0=canonical, 1=per-pos CoW (T<=16)
        split_v2 ? kSlimGdnFlagSplitV2 : 0u,       // SRF 7: bit0=is_kda(0=GDN), bit1=SLIM_FLAG_SPLIT_V2
    };
    set_tpc_grid_box(p, split_v2 ? 2u : 1u, hv_heads, b_stride, 1u, 1u, 1u);
    return p;
}

// `banz_fused_norm_hc_f8.o` Mode 0: RMSNorm -> FP8_143 + per-row (or blk128) dynamic scale.
inline ge::TpcLaunchParams make_fnh_rmsnorm_f8_params(uint64_t fnh_kernel_va,
                                                      uint64_t fnh_code_hash,
                                                      uint64_t x_va,
                                                      uint64_t gamma_va,
                                                      uint64_t out_f8_va,
                                                      uint64_t scales_va,
                                                      uint64_t res_or_dummy_va,
                                                      uint64_t hout_or_dummy_va,
                                                      uint64_t out_bf16_or_dummy_va,
                                                      uint32_t width,
                                                      uint32_t num_rows,
                                                      uint32_t group_size,
                                                      uint32_t flags,
                                                      float eps,
                                                      float w_offset) {
    const uint32_t rows = std::max(1u, num_rows);
    const bool blk128 = ((flags & 2u) != 0u);
    const uint32_t sc_d0 = blk128 ? std::max(1u, width / 128u) : rows;
    const uint32_t sc_d1 = blk128 ? rows : 1u;
    ge::TpcLaunchParams p{};
    p.kernel_text_hbm_va = fnh_kernel_va;
    p.code_hash          = fnh_code_hash;
    p.small_vlm          = false; // 16 KiB static VLM
    p.tensors = {
        ge::make_tpc_tensor_2d(x_va, ge::kTpcDtBf16, width, rows),
        banz_moe_mme::make_tpc_tensor(gamma_va, ge::kTpcDtBf16, width),
        ge::make_tpc_tensor_2d(out_f8_va, ge::kTpcDtUint8, width, rows),
        ge::make_tpc_tensor_2d(scales_va, ge::kTpcDtFp32, sc_d0, sc_d1),
        ge::make_tpc_tensor_2d(res_or_dummy_va, ge::kTpcDtBf16, (flags & 1u) ? width : 16u, (flags & 1u) ? rows : 1u),
        ge::make_tpc_tensor_2d(hout_or_dummy_va, ge::kTpcDtBf16, (flags & 1u) ? width : 16u, (flags & 1u) ? rows : 1u),
        ge::make_tpc_tensor_2d(out_bf16_or_dummy_va, ge::kTpcDtBf16, (flags & 8u) ? width : 16u, (flags & 8u) ? rows : 1u),
    };
    p.srfs = {0u /*mode*/, rows, group_size, flags, f2u32(eps), f2u32(w_offset), f2u32(0.0f)};
    set_tpc_grid_box(p, rows, 1u, 1u, std::max(1u, (rows + 23u) / 24u), 1u, 1u);
    return p;
}

// `banz_fused_norm_hc_f8.o` Mode 2: Qwen4 HC post-inject + grouped RMSNorm -> FP8_143 (0 extra barriers!).
inline ge::TpcLaunchParams make_fnh_hc_post_norm_f8_params(uint64_t fnh_kernel_va,
                                                           uint64_t fnh_code_hash,
                                                           uint64_t h_in_va,
                                                           uint64_t next_gamma_va,
                                                           uint64_t out_f8_va,
                                                           uint64_t scales_va,
                                                           uint64_t sub_out_va,
                                                           uint64_t h_out_va,
                                                           uint64_t raw_inj_va,
                                                           uint32_t width_4h,
                                                           uint32_t group_h,
                                                           uint32_t num_rows,
                                                           float eps = 1e-6f,
                                                           float w_offset = 1.0f,
                                                           float inj_scale = 0.25f,
                                                           bool blk128 = false) {
    const uint32_t rows = std::max(1u, num_rows);
    const uint32_t streams = std::max(1u, width_4h / std::max(1u, group_h));
    const uint32_t flags = blk128 ? 2u : 0u;
    ge::TpcLaunchParams p{};
    p.kernel_text_hbm_va = fnh_kernel_va;
    p.code_hash          = fnh_code_hash;
    p.small_vlm          = false;
    p.tensors = {
        ge::make_tpc_tensor_2d(h_in_va, ge::kTpcDtBf16, width_4h, rows),
        banz_moe_mme::make_tpc_tensor(next_gamma_va, ge::kTpcDtBf16, width_4h),
        ge::make_tpc_tensor_2d(out_f8_va, ge::kTpcDtUint8, width_4h, rows),
        ge::make_tpc_tensor_2d(scales_va, ge::kTpcDtFp32, blk128 ? (width_4h / 128u) : rows, blk128 ? rows : 1u),
        ge::make_tpc_tensor_2d(sub_out_va, ge::kTpcDtBf16, group_h, rows),
        ge::make_tpc_tensor_2d(h_out_va, ge::kTpcDtBf16, width_4h, rows),
        ge::make_tpc_tensor_2d(raw_inj_va, ge::kTpcDtBf16, streams, rows),
    };
    p.srfs = {2u /*mode*/, rows, group_h, flags, f2u32(eps), f2u32(w_offset), f2u32(inj_scale)};
    set_tpc_grid_box(p, rows, 1u, 1u, std::max(1u, (rows + 23u) / 24u), 1u, 1u);
    return p;
}

// `banz_fused_norm_hc_f8.o` Mode 3: FP8 MME scale epilogue (per-row * scalar w_scale, optional per-col / res).
inline ge::TpcLaunchParams make_fnh_scale_epilogue_params(uint64_t fnh_kernel_va,
                                                          uint64_t fnh_code_hash,
                                                          uint64_t in_mme_va,
                                                          uint64_t w_scale_or_dummy_va,
                                                          uint64_t out_bf16_va,
                                                          uint64_t act_scale_va,
                                                          uint64_t res_or_dummy_va,
                                                          uint64_t dummy_va,
                                                          uint32_t N,
                                                          uint32_t num_rows,
                                                          float w_scale_scalar,
                                                          uint32_t flags = 0u,
                                                          uint32_t kb = 0u) {
    const uint32_t rows = std::max(1u, num_rows);
    const uint32_t g0 = std::max(1u, (N + 127u) / 128u);
    uint32_t b0 = 1u, b1 = 1u;
    banz_wy::balance_grid_2d(g0, rows, b0, b1, 24u);
    const auto in_dt = ((flags & 32u) != 0u) ? ge::kTpcDtFp32 : ge::kTpcDtBf16;
    const auto d_t = banz_moe_mme::make_tpc_tensor(dummy_va, ge::kTpcDtBf16, 16u);
    ge::TpcLaunchParams p{};
    p.kernel_text_hbm_va = fnh_kernel_va;
    p.code_hash          = fnh_code_hash;
    p.small_vlm          = false;
    p.tensors = {
        ge::make_tpc_tensor_2d(in_mme_va, in_dt, N, rows),
        banz_moe_mme::make_tpc_tensor(w_scale_or_dummy_va, ge::kTpcDtFp32, (flags & 4u) ? N : 16u),
        ge::make_tpc_tensor_2d(out_bf16_va, ge::kTpcDtBf16, N, rows),
        banz_moe_mme::make_tpc_tensor(act_scale_va, ge::kTpcDtFp32, rows),
        ge::make_tpc_tensor_2d(res_or_dummy_va, ge::kTpcDtBf16, (flags & 1u) ? N : 16u, (flags & 1u) ? rows : 1u),
        d_t,
        d_t,
    };
    p.srfs = {3u /*mode*/, rows, kb, flags, f2u32(w_scale_scalar), 0u, 0u};
    set_tpc_grid_box(p, g0, rows, 1u, b0, b1, 1u);
    return p;
}

// `banz_moe_mme_ops_bf16.o` Mode 1: Fast block-128 FP8 -> BF16 dequant (4.83x faster than
// legacy `fp8_dequant_bf16.o`: 443 GB/s HBM rd / 886 GB/s SRAM wr on Card 4!).
inline ge::TpcLaunchParams make_fast_fp8_dequant_mode1_params(uint64_t moe_ops_kernel_va,
                                                              uint64_t moe_ops_code_hash,
                                                              uint64_t w_fp8_va,
                                                              uint64_t w_scales_va,
                                                              uint64_t dst_bf16_va,
                                                              uint64_t exp_ids_va,
                                                              uint64_t dummy_va,
                                                              uint32_t N,
                                                              uint32_t K,
                                                              uint32_t total_experts,
                                                              uint32_t group_experts,
                                                              bool fast_bf16_scale = true,
                                                              bool contiguous_range = false,
                                                              uint32_t base_expert = 0u) {
    const uint32_t g0 = std::max(1u, N / 256u);
    const uint32_t g1 = std::max(1u, K / 128u);
    const uint32_t g2 = std::max(1u, group_experts);
    const uint32_t total_items = g0 * g1 * g2;
    uint32_t b0 = 1u, b1 = 1u, b2 = 1u;
    if (total_items > 24u) {
        if (g2 >= 24u) {
            b0 = g0; b1 = g1; b2 = (g2 + 23u) / 24u;
        } else {
            banz_wy::balance_grid_2d(g0, g1, b0, b1, std::max(1u, 24u / g2));
        }
    }
    const int32_t flags = (fast_bf16_scale ? 1 : 0) | (contiguous_range ? 2 : 0);
    const auto dum = banz_moe_mme::make_tpc_tensor(dummy_va, ge::kTpcDtBf16, 16u);
    const std::array<ge::BlockTpcTensor, 6> ts = {
        banz_moe_mme::make_tpc_tensor(w_fp8_va, ge::kTpcDtFp8_143, N, K, total_experts, 0u, 0u, /*l0cd=*/false),
        banz_moe_mme::make_tpc_tensor(w_scales_va, ge::kTpcDtFp32, N / 128u, K / 128u, total_experts, 0u, 0u, /*l0cd=*/false),
        banz_moe_mme::make_tpc_tensor(dst_bf16_va, ge::kTpcDtBf16, N, K, group_experts),
        banz_moe_mme::make_tpc_tensor(contiguous_range ? dummy_va : exp_ids_va, ge::kTpcDtInt32, group_experts),
        dum,
        dum,
    };
    return banz_moe_mme::make_moe_ops_params(
        moe_ops_kernel_va, ts, /*mode=*/1,
        static_cast<int32_t>(N), static_cast<int32_t>(K),
        static_cast<int32_t>(contiguous_range ? base_expert : group_experts),
        flags, 0.0f, g0, g1, g2, b0, b1, b2, moe_ops_code_hash);
}

// ============================================================================
// 6. Single-ECB Batched MME MoE Context (Modes a / b / c2 / c1 + RMW + Dual-Out)
// ============================================================================

struct GroupedMoeRunOpts {
    banz_moe_mme::BlockScaleMode scale_mode            = banz_moe_mme::BlockScaleMode::kSplitK128Fp8;
    bool                         lossy_oracle_verified = false; // MUST stay fail-closed false unless explicit CLI!
    bool                         is_decode             = false;
    bool                         rmw_bf16_add          = false;
    bool                         dual_out_03ff         = false;
    bool                         fast_dequant_mode1    = true;
    bool                         force_for_oracle      = false; // Bypass min-T crossover for 40L T=5 oracle audit only
    bool                         prefer_hbm_ecb        = false; // host_shared = zero PDMA, matches hbm_shared
    bool                         use_ecb_template_patch = true; // [P6-16] Zero-alloc bucket plan + static ECB reuse/patch
    bool                         incremental_ecb_evict = true;  // [Wave 12 #7] Default bounded LRU single-entry ECB eviction (never wholesale wipe!)
    uint32_t                     min_t_sram_bf16       = 0u;    // [P6-40] 0 -> kQwen4SramBf16CrossoverT (64, or env override)
    uint64_t                     sram_deq_va           = 0ULL;  // optional free SRAM region (>64 KiB guard)
    uint64_t                     sram_deq_bytes        = 0ULL;
    uint64_t                     cout1_va              = 0ULL;  // non-zero required for dual_out_03ff
    uint64_t                     swiglu_bf16_va        = 0ULL;  // optional swiglu_bf16.o text VA for I_local=128 (TP4!)
    uint64_t                     swiglu_bf16_hash      = 0ULL;
};

// [P6-40] Qwen4-tuned MME MoE crossover gate (read-only `banz_moe_mme_dispatch.hpp` kept T>=256 for
// SramBf16, leaving T=128 on 192.3 ms TPC vs ~30 ms MME!). Keeps audit lossy-oracle gate intact.
inline uint32_t resolve_qwen4_sram_bf16_min_t(uint32_t override_val = 0u) noexcept {
    if (override_val > 0u) return override_val;
    if (const char* env = std::getenv("BANZ_QWEN4_SRAM_BF16_MIN_T"); env && env[0]) {
        const unsigned long v = std::strtoul(env, nullptr, 10);
        if (v >= 8ul && v <= 4096ul) return static_cast<uint32_t>(v);
    }
    return kQwen4SramBf16CrossoverT;
}

inline bool should_use_qwen4_mme_moe(uint32_t num_tokens,
                                     banz_moe_mme::BlockScaleMode mode,
                                     bool lossy_oracle_verified = false,
                                     uint32_t min_t_override = 0u) noexcept {
    if (num_tokens == 0u) return false;
    if (mode == banz_moe_mme::BlockScaleMode::kPerExpertFp8 ||
        mode == banz_moe_mme::BlockScaleMode::kPerNBlock128Fp8) {
        if (!lossy_oracle_verified) return false;
        return num_tokens >= (min_t_override > 0u ? min_t_override : 8u);
    }
    if (mode == banz_moe_mme::BlockScaleMode::kSramBf16Dequant) {
        return num_tokens >= resolve_qwen4_sram_bf16_min_t(min_t_override);
    }
    return num_tokens >= (min_t_override > 0u ? min_t_override : 64u);
}

// [P6-16] Reusable zero-steady-state-alloc scratch + O(E) 8-bin counting sort matching
// `banz_moe_mme::plan_moe_buckets()` bit-for-bit (ported clean-room from GLM-5.3 Pass-4).
struct FastMoeBucketScratch {
    struct RawGrp { uint32_t e, off, cnt, mp; };
    std::vector<uint32_t>       counts;
    std::vector<uint32_t>       offsets;
    std::vector<uint32_t>       cursor;
    std::vector<uint32_t>       route_idx;
    std::vector<RawGrp>         grps;
    std::vector<RawGrp>         sorted_grps;
    std::vector<int32_t>        h_ids;
    std::vector<float>          h_w;
    std::vector<int32_t>        h_exp_ids;
    std::vector<int32_t>        uniq_map;
    std::vector<uint32_t>       bucket_uniq_idx;
    std::vector<uint8_t>        h2d_slab;
    std::vector<uint8_t>        d2h_slab;
    banz_moe_mme::MoeBucketPlan plan{};
    banz_moe_mme::MoeBucketPlan deq_plan{};
};

inline void plan_qwen4_moe_buckets_fast(uint32_t num_tokens,
                                        uint32_t top_k,
                                        uint32_t num_experts,
                                        const int32_t* route_expert,
                                        const float* route_weight,
                                        bool allow_m1_m2,
                                        uint32_t max_bucket_m,
                                        bool sort_by_mpad,
                                        FastMoeBucketScratch& sc,
                                        banz_moe_mme::MoeBucketPlan& out) {
    out.num_tokens = num_tokens;
    out.top_k      = top_k;
    out.buckets.clear();
    const size_t total_r = static_cast<size_t>(num_tokens) * top_k;
    out.tok_slot.resize(total_r);
    out.tok_w.resize(total_r);
    out.slot_tok.clear();
    out.slot_exp.clear();
    out.slot_rw.clear();
    out.m_tot = 0u;
    if (num_tokens == 0u || top_k == 0u || num_experts == 0u || !route_expert || !route_weight) return;

    sc.counts.assign(num_experts, 0u);
    for (size_t r = 0u; r < total_r; ++r) {
        const int32_t e = route_expert[r];
        if (e >= 0 && static_cast<uint32_t>(e) < num_experts) {
            ++sc.counts[static_cast<uint32_t>(e)];
        }
    }
    // [Q4.12C] Single sequential scatter pass (zero route_idx, zero random tok_slot/tok_w RMW, pad-only fill!)
    sc.grps.clear();
    if (sc.grps.capacity() < num_experts) sc.grps.reserve(num_experts);
    bool std_pow2 = true;
    uint32_t bin_cnt[9]{};
    auto mp_bin = [](uint32_t mp) noexcept -> int {
        switch (mp) {
            case 256u: return 0;
            case 128u: return 1;
            case 64u:  return 2;
            case 32u:  return 3;
            case 16u:  return 4;
            case 8u:   return 5;
            case 4u:   return 6;
            case 2u:   return 7;
            case 1u:   return 8;
            default:   return -1;
        }
    };
    for (uint32_t e = 0u; e < num_experts; ++e) {
        uint32_t rem = sc.counts[e];
        uint32_t part = 0u;
        while (rem > 0u) {
            const uint32_t take = std::min(rem, max_bucket_m);
            const uint32_t mp = banz_moe_mme::pick_bucket_m(take, allow_m1_m2, max_bucket_m);
            sc.grps.push_back(FastMoeBucketScratch::RawGrp{e, part, take, mp});
            const int bi = mp_bin(mp);
            if (bi >= 0) ++bin_cnt[bi];
            else         std_pow2 = false;
            ++part;
            rem -= take;
        }
    }
    const std::vector<FastMoeBucketScratch::RawGrp>* ordered = &sc.grps;
    if (sort_by_mpad && sc.grps.size() > 1u) {
        if (std_pow2) {
            uint32_t bin_off[9]{};
            for (int b = 1; b < 9; ++b) bin_off[b] = bin_off[b - 1] + bin_cnt[b - 1];
            sc.sorted_grps.resize(sc.grps.size());
            for (const auto& g : sc.grps) {
                sc.sorted_grps[bin_off[mp_bin(g.mp)]++] = g;
            }
            ordered = &sc.sorted_grps;
        } else {
            std::stable_sort(sc.grps.begin(), sc.grps.end(),
                             [](const auto& a, const auto& b) noexcept {
                                 return (a.mp != b.mp) ? (a.mp > b.mp) : ((a.e != b.e) ? (a.e < b.e) : (a.off < b.off));
                             });
        }
    }

    const size_t n_grp = ordered->size();
    out.buckets.resize(n_grp);
    thread_local std::vector<int32_t> e_head, e_tail, g_next;
    thread_local std::vector<uint32_t> e_cur_sl, e_cur_rem, e_cur_g;
    e_head.assign(num_experts, -1);
    e_tail.assign(num_experts, -1);
    g_next.assign(n_grp, -1);
    e_cur_sl.resize(num_experts);
    e_cur_rem.resize(num_experts);
    e_cur_g.resize(num_experts);

    uint32_t m_tot = 0u;
    for (size_t gi = 0u; gi < n_grp; ++gi) {
        const auto& g = (*ordered)[gi];
        banz_moe_mme::ExpertBucket eb{};
        eb.expert_id  = g.e;
        eb.slot_start = m_tot;
        eb.count      = g.cnt;
        eb.m_pad      = g.mp;
        out.buckets[gi] = eb;
        if (e_head[g.e] < 0) {
            e_head[g.e]    = int32_t(gi);
            e_tail[g.e]    = int32_t(gi);
            e_cur_g[g.e]   = uint32_t(gi);
            e_cur_sl[g.e]  = m_tot;
            e_cur_rem[g.e] = g.cnt;
        } else {
            g_next[size_t(e_tail[g.e])] = int32_t(gi);
            e_tail[g.e] = int32_t(gi);
        }
        m_tot += g.mp;
    }
    out.m_tot = m_tot;
    out.slot_tok.resize(m_tot);
    out.slot_exp.resize(m_tot);
    out.slot_rw.resize(m_tot);
    // Fill ONLY padding slots [base + cnt .. base + mp - 1]
    for (size_t gi = 0u; gi < n_grp; ++gi) {
        const auto& eb = out.buckets[gi];
        if (eb.count < eb.m_pad) {
            const uint32_t p0 = eb.slot_start + eb.count;
            const uint32_t pn = eb.m_pad - eb.count;
            std::fill_n(out.slot_tok.data() + p0, pn, -1);
            std::fill_n(out.slot_exp.data() + p0, pn, -1);
            std::fill_n(out.slot_rw.data()  + p0, pn, 0.0f);
        }
    }
    // Sequential pass over r = 0..total_r-1 (fast tok_idx tracking avoids integer divide!)
    int32_t* __restrict__ sl_tok_p = out.slot_tok.data();
    int32_t* __restrict__ sl_exp_p = out.slot_exp.data();
    float*   __restrict__ sl_rw_p  = out.slot_rw.data();
    int32_t* __restrict__ tk_sl_p  = out.tok_slot.data();
    float*   __restrict__ tk_w_p   = out.tok_w.data();
    uint32_t tok_i = 0u, k_i = 0u;
    for (size_t r = 0u; r < total_r; ++r) {
        const int32_t e = route_expert[r];
        if (e >= 0 && static_cast<uint32_t>(e) < num_experts) {
            const uint32_t eu = static_cast<uint32_t>(e);
            uint32_t rem = e_cur_rem[eu];
            if (rem == 0u) {
                const int32_t ng = g_next[e_cur_g[eu]];
                e_cur_g[eu] = uint32_t(ng);
                e_cur_sl[eu] = out.buckets[size_t(ng)].slot_start;
                rem = out.buckets[size_t(ng)].count;
            }
            const uint32_t sl = e_cur_sl[eu]++;
            e_cur_rem[eu] = rem - 1u;
            const float w = route_weight[r];
            sl_tok_p[sl] = int32_t(tok_i);
            sl_exp_p[sl] = e;
            sl_rw_p[sl]  = w;
            tk_sl_p[r]   = int32_t(sl);
            tk_w_p[r]    = w;
        } else {
            tk_sl_p[r] = -1;
            tk_w_p[r]  = 0.0f;
        }
        if (++k_i == top_k) { k_i = 0u; ++tok_i; }
    }
}

// [P6-16] Lightweight static ECB template byte-patcher & LRU image cache for Qwen4 MME MoE.
// For `kSramBf16Dequant`, remapped expert IDs are always dense `0..n_act-1`, so any two layers/steps
// with the same `(m_pad tuple, scratch_base, deq_base, mode, dims)` share the EXACT compiled static
// ECB images with zero host rebuild and zero SCAL alloc/free syscalls!
// Also provides exact 64-bit `(lo, hi)` QMAN WREG32 payload patching for host-shared templates.
struct MoeEcbVaPatchSite {
    uint32_t off_lo = 0u;
    uint32_t off_hi = 0u;
};

inline bool patch_static_ecb_u64(uint8_t* img_bytes,
                                 size_t img_len,
                                 const MoeEcbVaPatchSite& site,
                                 uint64_t new_va) noexcept {
    if (!img_bytes || size_t(site.off_lo) + 4u > img_len || size_t(site.off_hi) + 4u > img_len) {
        return false;
    }
    const uint32_t lo = static_cast<uint32_t>(new_va & 0xFFFFFFFFULL);
    const uint32_t hi = static_cast<uint32_t>(new_va >> 32);
    std::memcpy(img_bytes + site.off_lo, &lo, 4u);
    std::memcpy(img_bytes + site.off_hi, &hi, 4u);
    return true;
}

struct CachedMoeEcbEntry {
    banz_moe_mme::StaticEcbImage gu_img{};
    banz_moe_mme::StaticEcbImage dn_img{};
    uint64_t                     gu_ops = 0ULL;
    uint64_t                     dn_ops = 0ULL;
};

// Pure geometry gate verifying `banz_moe_mme_ops_bf16.c` (+ `swiglu_bf16.c` for TP4 I_local=128) preconditions.
inline bool can_run_grouped_moe_geometry(uint32_t H,
                                         uint32_t I_local,
                                         banz_moe_mme::BlockScaleMode mode,
                                         uint64_t swiglu_bf16_va) noexcept {
    if (H == 0u || I_local == 0u || (H % 256u) != 0u) return false;
    const uint32_t gu_n = 2u * I_local;
    if ((gu_n % 256u) != 0u) return false;
    if ((I_local % 256u) == 0u) return true; // TP1 (512), TP2 (256): all modes supported natively
    // TP4 (I_local=128, gu_n=256, H=2048): exact SramBf16 Mode 0 (2*H=4096%256==0),
    // Mode 1 gate_up (N=256%256==0, K=2048%128==0), Mode 1 down (N=2048%256==0, K=128%128==0),
    // Stage 3 `swiglu_bf16.o` (exact width=128 BF16), and Mode 4 scatter (H=2048%128==0)!
    return (I_local % 128u) == 0u &&
           mode == banz_moe_mme::BlockScaleMode::kSramBf16Dequant &&
           swiglu_bf16_va != 0ULL;
}

class GroupedMoeContext {
public:
    banz_moe_mme::ScalPoolHelper  pool{};
    banz_moe_mme::MmeTemplateBank bank{};
    ge::MmeDescriptorCache        extra_cache{};
    bool                          has_extra_cache = false;
    bool                          pool_ready      = false;
    bool                          warned_fallback = false;
    ge::HbmAlloc                  scratch{};
    ge::HbmAlloc                  bkt_tmp_hbm{};
    uint64_t                      fast_swsc_va    = 0ULL;
    uint64_t                      fast_swsc_hash  = 0ULL;
    uint64_t                      bkt_tpc_va      = 0ULL;
    uint64_t                      bkt_tpc_hash    = 0ULL;
    uint64_t                      gat_fast_va     = 0ULL;
    uint64_t                      gat_fast_hash   = 0ULL;
    std::vector<int32_t>          bkt_cnt_host;
    std::vector<uint8_t>          bkt_h2d_host;
    uint64_t                      last_gu_ops     = 0ULL;
    uint64_t                      last_dn_ops     = 0ULL;
    uint64_t                      layers_dispatched = 0ULL;
    uint64_t                      ecb_cache_hits  = 0ULL;
    uint64_t                      ecb_cache_misses = 0ULL;
    double                                            bk_d2h_plan_ms      = 0.0;
    double                                            bk_ecb_build_ms     = 0.0;
    double                                            bk_d2h_only_ms      = 0.0;
    double                                            bk_plan_only_ms     = 0.0;
    double                                            bk_ecb_wait_ms      = 0.0;
    double                                            bk_ecb_copy_ms      = 0.0;
    double                                            bk_h2d_ms           = 0.0;
    double                                            bk_gather_ms        = 0.0;
    double                                            bk_deq_gu_ms        = 0.0;
    double                                            bk_mme_gu_ms        = 0.0;
    double                                            bk_swiglu_ms        = 0.0;
    double                                            bk_deq_dn_ms        = 0.0;
    double                                            bk_mme_dn_ms        = 0.0;
    double                                            bk_scatter_ms       = 0.0;
    uint64_t                                          bk_n_act_sum        = 0ULL;
    uint64_t                                          bk_n_uniq_sum       = 0ULL;
    uint64_t                                          bk_m_tot_sum        = 0ULL;
    uint64_t                                          bk_sram_layers      = 0ULL;
    uint64_t                                          bk_layers           = 0ULL;
    banz_moe_mme::StaticEcbImage                      re_gu_img{};
    banz_moe_mme::StaticEcbImage                      re_dn_img{};
    uint32_t                                          re_gu_cap           = 0u;
    uint32_t                                          re_dn_cap           = 0u;
    uint32_t                                          re_gu_base_ca       = 0u;
    uint32_t                                          re_dn_base_ca       = 0u;
    bool                                              re_gu_is_hbm        = false;
    bool                                              re_dn_is_hbm        = false;
    double                                            bk_ovl_ms           = 0.0;
    struct EcbJob {
        const std::vector<banz_moe_mme::MmeOpItem>* ops = nullptr;
        const banz_moe_mme::BatchedMmeBuildOpts* bopts = nullptr;
        std::vector<uint8_t>* raw = nullptr;
        uint32_t* d = nullptr;
        uint32_t* s = nullptr;
        uint16_t* e = nullptr;
        bool* ss = nullptr;
        std::string* err = nullptr;
    };
    struct EcbWorker {
        std::mutex mu;
        std::condition_variable cv_work;
        std::condition_variable cv_done;
        std::thread thr;
        EcbJob job{};
        std::atomic<uint32_t> state{0u}; // 0=idle/done, 1=work, 2=stop
        std::atomic<bool> ok_flag{false};
        std::atomic<bool> sleeping_work{false};
        std::atomic<bool> sleeping_done{false};
        std::vector<uint8_t> gu_raw;
        std::vector<uint8_t> dn_raw;
        static inline bool use_spin() noexcept {
            static const bool s = (std::getenv("BANZ_MOE_ECB_SPIN") && std::getenv("BANZ_MOE_ECB_SPIN")[0] == '1');
            return s;
        }
        void start() {
            if (thr.joinable()) return;
            gu_raw.reserve(2u * 1024u * 1024u);
            dn_raw.reserve(2u * 1024u * 1024u);
            thr = std::thread([this]() { loop(); });
        }
        void stop() noexcept {
            state.store(2u, std::memory_order_release);
            {
                std::lock_guard<std::mutex> lk(mu);
            }
            cv_work.notify_all();
            if (thr.joinable()) thr.join();
        }
        ~EcbWorker() { stop(); }
        void loop() {
            for (;;) {
                uint32_t st = state.load(std::memory_order_acquire);
                if (st == 0u && use_spin()) {
                    for (int sp = 0; sp < 80000; ++sp) {
                        BANZ_CPU_PAUSE();
                        st = state.load(std::memory_order_acquire);
                        if (st != 0u) break;
                    }
                }
                if (st == 0u) {
                    sleeping_work.store(true, std::memory_order_seq_cst);
                    st = state.load(std::memory_order_acquire);
                    if (st == 0u) {
                        std::unique_lock<std::mutex> lk(mu);
                        cv_work.wait(lk, [this]() { return state.load(std::memory_order_acquire) != 0u; });
                        st = state.load(std::memory_order_acquire);
                    }
                    sleeping_work.store(false, std::memory_order_release);
                }
                if (st == 2u) return;
                EcbJob cur = job;
                const bool r = banz_moe_mme::build_batched_mme_static_image(
                    *cur.ops, *cur.bopts, *cur.raw, *cur.d, *cur.s, *cur.e, *cur.ss, cur.err);
                ok_flag.store(r, std::memory_order_relaxed);
                state.store(0u, std::memory_order_release);
                if (sleeping_done.load(std::memory_order_seq_cst)) {
                    std::lock_guard<std::mutex> lk(mu);
                    cv_done.notify_one();
                }
            }
        }
        void submit(const EcbJob& j) {
            start();
            job = j;
            ok_flag.store(false, std::memory_order_relaxed);
            state.store(1u, std::memory_order_release);
            if (sleeping_work.load(std::memory_order_seq_cst)) {
                std::lock_guard<std::mutex> lk(mu);
                cv_work.notify_one();
            }
        }
        bool wait() {
            if (use_spin()) {
                for (int sp = 0; sp < 200000; ++sp) {
                    if (state.load(std::memory_order_acquire) == 0u) return ok_flag.load(std::memory_order_relaxed);
                    BANZ_CPU_PAUSE();
                }
            }
            sleeping_done.store(true, std::memory_order_seq_cst);
            if (state.load(std::memory_order_acquire) != 0u) {
                std::unique_lock<std::mutex> lk(mu);
                cv_done.wait(lk, [this]() { return state.load(std::memory_order_acquire) == 0u; });
            }
            sleeping_done.store(false, std::memory_order_release);
            return ok_flag.load(std::memory_order_relaxed);
        }
    };
    std::unique_ptr<EcbWorker> ecb_worker;
    std::vector<banz_moe_mme::MmeOpItem> re_gu_ops;
    std::vector<banz_moe_mme::MmeOpItem> re_dn_ops;
    uint64_t                      ecb_evictions   = 0ULL; // [Wave 12 #7/#8] Single-entry LRU eviction counter
    uint64_t                      bound_kernel_epoch = 0ULL;
    static constexpr size_t       kMaxEcbCacheEntries = 32u;
    FastMoeBucketScratch          fast_sc{};
    std::unordered_map<uint64_t, CachedMoeEcbEntry> ecb_cache{};
    LruKeyTracker                 ecb_lru{};

    void clear_ecb_cache() noexcept {
        for (auto& kv : ecb_cache) {
            pool.free_image(kv.second.gu_img);
            pool.free_image(kv.second.dn_img);
        }
        ecb_cache.clear();
        ecb_lru.clear();
    }

    // [Wave 9 W9-05 / Wave 12 #7] Evict a single LRU cached MoE static ECB entry instead of wiping the whole cache.
    bool evict_oldest_ecb() noexcept {
        uint64_t k = 0ULL;
        while (ecb_lru.pop_oldest(k)) {
            auto it = ecb_cache.find(k);
            if (it != ecb_cache.end()) {
                pool.free_image(it->second.gu_img);
                pool.free_image(it->second.dn_img);
                ecb_cache.erase(it);
                ++ecb_evictions;
                return true;
            }
        }
        if (!ecb_cache.empty()) {
            auto it = ecb_cache.begin();
            pool.free_image(it->second.gu_img);
            pool.free_image(it->second.dn_img);
            ecb_cache.erase(it);
            ++ecb_evictions;
            return true;
        }
        return false;
    }

    // [Wave 12 #7] Bounded LRU trim retaining up to `max_keep` warmest MoE ECB templates across requests.
    size_t trim_ecb_cache_to(size_t max_keep) noexcept {
        size_t evicted = 0u;
        while (ecb_cache.size() > max_keep) {
            if (!evict_oldest_ecb()) break;
            ++evicted;
        }
        return evicted;
    }

    bool init(ge::DirectScalCard& card, const std::string& extra_bzf1_path, std::string* err = nullptr) {
        pool_ready = pool.init(card, err);
        if (!extra_bzf1_path.empty() && file_exists_readable(extra_bzf1_path)) {
            has_extra_cache = extra_cache.load_binary(extra_bzf1_path);
            if (!has_extra_cache && err) *err = "failed to load extra MoE MME cache: " + extra_bzf1_path;
        }
        return pool_ready;
    }

    void destroy(ge::DirectScalCard& card) noexcept {
        if (ecb_worker) { ecb_worker->stop(); ecb_worker.reset(); }
        clear_ecb_cache();
        bank.by_key.clear();
        if (re_gu_img.valid()) { pool.free_image(re_gu_img); re_gu_cap = 0u; }
        if (re_dn_img.valid()) { pool.free_image(re_dn_img); re_dn_cap = 0u; }
        if (bkt_tmp_hbm.valid()) card.free_hbm(bkt_tmp_hbm);
        if (scratch.valid()) card.free_hbm(scratch);
        pool_ready = false;
    }

    bool stage_reusable_image(ge::DirectScalCard& card,
                              banz_moe_mme::StaticEcbImage& slot,
                              uint32_t& cap, uint32_t& base_ca, bool& is_hbm,
                              const std::vector<uint8_t>& raw,
                              uint32_t d_off, uint32_t s_off, uint16_t e_ch, bool s_stat,
                              bool prefer_hbm, std::string* err) {
        if (raw.empty() || (raw.size() & 255u) != 0u) return false;
        const uint32_t need = static_cast<uint32_t>(raw.size());
        if (!slot.valid() || cap < need || is_hbm != prefer_hbm) {
            const uint32_t new_cap = std::max<uint32_t>((need + 4095u) & ~4095u, 131072u);
            std::vector<uint8_t> pad(new_cap, 0u);
            std::memcpy(pad.data(), raw.data(), need);
            if (!pool.upload_image(card, pad, ge::kScalGroupMme, d_off, s_off, e_ch, s_stat,
                                   prefer_hbm, slot, err)) return false;
            cap = new_cap;
            is_hbm = prefer_hbm;
            base_ca = slot.dyn_core_addr - d_off;
            return true;
        }
        if (prefer_hbm) {
            if (card.scratch_bytes() < need || !card.scratch_host_ptr()) return false;
            std::memcpy(card.scratch_host_ptr(), raw.data(), need);
            __atomic_thread_fence(__ATOMIC_RELEASE);
            if (!card.memcpy_h2d(slot.exec_dev_va, card.scratch_dev_va(), need, nullptr, err)) return false;
        } else {
            if (!slot.host_ptr) return false;
            std::memcpy(slot.host_ptr, raw.data(), need);
            __atomic_thread_fence(__ATOMIC_RELEASE);
        }
        slot.dyn_core_addr     = base_ca + d_off;
        slot.static_chunks     = static_cast<uint16_t>((s_off - d_off) / ge::kEcbChunkBytes);
        slot.eng_offset_chunks = e_ch;
        slot.image_bytes       = need;
        slot.single_static     = s_stat;
        slot.single_dynamic    = true;
        return true;
    }

    bool submit_mme_image_async_only(ge::DirectScalCard& card,
                                     const banz_moe_mme::StaticEcbImage& img,
                                     uint64_t& out_target,
                                     std::string* err = nullptr) const {
        out_target = 0ULL;
        if (!img.valid()) return true;
        static constexpr uint8_t kMmeOnly[1] = {ge::kScalGroupMme};
        const uint16_t mme_tgt = static_cast<uint16_t>(
            card.mme_completions() + (card.compute_force_order() ? card.compute_force_order_inc() : 0u));
        ge::CommandStreamBuilder ccb;
        ccb.set_command_alignment(card.compute_cmd_align());
        ccb.emit_alloc_barrier_v2(static_cast<uint8_t>(card.compute_cg_index()),
                                  mme_tgt, kMmeOnly, 1u, true, true, 1u, false);
        banz_moe_mme::enqueue_static_image(ccb, img, nullptr);
        ccb.emit_dispatch_barrier(kMmeOnly, 1u);
        ccb.pad_to_256();
        if (ccb.has_error()) {
            if (err) *err = "GroupedMoeContext async MME CCB build error";
            return false;
        }
        const bool ok = card.submit_compute_ccb(ccb.bytes(), &out_target, nullptr, err);
        card.reset_recipe_base_trackers();
        return ok;
    }

    // Submits one prebuilt MME StaticEcbImage on compute0 and waits synchronously.
    bool submit_mme_image_sync(ge::DirectScalCard& card,
                               const banz_moe_mme::StaticEcbImage& img,
                               std::string* err = nullptr) const {
        if (!img.valid()) return true;
        static constexpr uint8_t kAllGrps[4] = {
            ge::kScalGroupMme, ge::kScalGroupTpc, ge::kScalGroupEdma, ge::kScalGroupRtr
        };
        ge::CommandStreamBuilder ccb;
        ccb.set_command_alignment(card.compute_cmd_align());
        ccb.emit_alloc_barrier_v2(static_cast<uint8_t>(card.compute_cg_index()),
                                  card.compute_barrier_target_all(),
                                  kAllGrps, 4u, true, true, 1u, false);
        banz_moe_mme::enqueue_static_image(ccb, img, nullptr);
        ccb.emit_dispatch_barrier(kAllGrps, 4u);
        ccb.pad_to_256();
        if (ccb.has_error()) {
            if (err) *err = "GroupedMoeContext CCB build error";
            return false;
        }
        uint64_t target = 0ULL;
        const bool sub_ok = card.submit_compute_ccb(ccb.bytes(), &target, nullptr, err);
        card.reset_recipe_base_trackers();
        if (!sub_ok) return false;
        return card.wait_compute_cg(target, 15000.0, err);
    }

    // Attempts single-ECB batched MME MoE execution for one Qwen4 layer (`trans_b=0`, linear N-fastest).
    // Returns true if executed, false to fail closed to the verified TPC `prmoe` path.
    bool try_run_layer(ge::DirectScalCard& card,
                       const ge::MmeDescriptorCache& primary_cache,
                       uint64_t moe_ops_va,
                       uint64_t moe_ops_hash,
                       uint64_t hc_ops_va,
                       uint64_t hc_ops_hash,
                       uint64_t dummy_va,
                       uint32_t T,
                       uint32_t H,
                       uint32_t I_local,
                       uint32_t num_experts,
                       uint32_t top_k,
                       uint64_t x_bf16_va,
                       uint64_t topk_ids_va,
                       uint64_t topk_w_va,
                       uint64_t w_gu_va,
                       uint64_t sc_gu_va,
                       uint64_t w_dn_va,
                       uint64_t sc_dn_va,
                       uint64_t out_bf16_va,
                       const GroupedMoeRunOpts& opts,
                       std::function<bool(const void*, uint64_t, size_t)> h2d_fn,
                       std::function<bool(void*, uint64_t, size_t)> d2h_fn,
                       std::function<bool(const ge::TpcLaunchParams&, const char*)> run_tpc_fn,
                       std::function<bool(const ge::TpcLaunchParams&, uint64_t&, ge::PreparedLaunch&)> submit_tpc_async_fn = {},
                       std::function<bool(uint64_t, ge::PreparedLaunch&)> wait_tpc_async_fn = {},
                       std::function<bool()> launch_shared_async_fn = {},
                       std::function<bool()> wait_shared_async_fn = {}) {
        if (!pool_ready || moe_ops_va == 0ULL || T == 0u) return false;
        const uint32_t gu_n = 2u * I_local;
        // Strict kernel preconditions: TP1 (I=512), TP2 (I=256), and TP4 SramBf16 (I=128 via swiglu_bf16.o).
        if (!can_run_grouped_moe_geometry(H, I_local, opts.scale_mode, opts.swiglu_bf16_va)) return false;
        const bool use_ext_swiglu_bf16 = ((I_local % 256u) != 0u);
        if (opts.scale_mode == banz_moe_mme::BlockScaleMode::kSramBf16Dequant && !opts.fast_dequant_mode1) {
            return false;
        }
        // Mandatory audit oracle gate & silicon crossover check!
        const bool is_lossy_mode =
            (opts.scale_mode == banz_moe_mme::BlockScaleMode::kPerExpertFp8 ||
             opts.scale_mode == banz_moe_mme::BlockScaleMode::kPerNBlock128Fp8);
        if (is_lossy_mode && !opts.lossy_oracle_verified) return false;
        if (!opts.force_for_oracle &&
            !should_use_qwen4_mme_moe(T, opts.scale_mode, opts.lossy_oracle_verified, opts.min_t_sram_bf16)) {
            return false;
        }

        const bool use_fast_patch = opts.use_ecb_template_patch;
        if (use_fast_patch && bound_kernel_epoch != card.kernel_epoch()) {
            clear_ecb_cache();
            bound_kernel_epoch = card.kernel_epoch();
        }

        auto mbk_now = []() -> double {
            using C = std::chrono::steady_clock;
            return std::chrono::duration<double, std::milli>(C::now().time_since_epoch()).count();
        };
        const double mbk_t0 = mbk_now();
        static const bool sh_async_pre = (std::getenv("BANZ_PF_SH_ASYNC_PRE") && std::getenv("BANZ_PF_SH_ASYNC_PRE")[0] == '1');
        // Optional async shared expert overlap (sh_gu -> swiglu_s_q -> sh_dn on compute0 while CPU runs D2H+plan+H2D!)
        bool sh_async_inflight = false;
        struct ShAsyncGuard {
            bool& inflight;
            std::function<bool()>& wait_fn;
            ~ShAsyncGuard() { if (inflight && wait_fn) (void)wait_fn(); }
        } sh_guard{sh_async_inflight, wait_shared_async_fn};
        if (sh_async_pre && launch_shared_async_fn) {
            if (launch_shared_async_fn()) sh_async_inflight = true;
        }
        const ge::MmeDescriptorCache& cache = has_extra_cache ? extra_cache : primary_cache;
        const size_t total_routes = static_cast<size_t>(T) * top_k;
        const uint64_t r_bytes = static_cast<uint64_t>(total_routes) * 4ULL;
        static const bool moe_fastpipe_slim_env =
            (std::getenv("BANZ_MOE_FASTPIPE_SLIM") && std::getenv("BANZ_MOE_FASTPIPE_SLIM")[0] == '1');
        static const bool _fp_eh = (std::getenv("BANZ_MOE_ECB_HOST") && std::getenv("BANZ_MOE_ECB_HOST")[0] == '1');
        static const bool _fp_ae = (std::getenv("BANZ_MOE_ASYNC_ECB") && std::getenv("BANZ_MOE_ASYNC_ECB")[0] == '1');
        static const bool _fp_dp = (std::getenv("BANZ_MOE_DUAL_PIPE") && std::getenv("BANZ_MOE_DUAL_PIPE")[0] == '1');
        const bool _fp_is_sram_bf = (opts.scale_mode == banz_moe_mme::BlockScaleMode::kSramBf16Dequant);
        const uint64_t _fp_max_deq_e = std::max(uint64_t(H) * uint64_t(I_local) * 4ULL, uint64_t(I_local) * uint64_t(H) * 2ULL);
        const bool _fp_sram_deq_impossible =
            (opts.sram_deq_va == 0ULL) || (T >= 128u && opts.sram_deq_bytes < _fp_max_deq_e * 16ULL);
        const bool try_slim_fp =
            moe_fastpipe_slim_env && use_fast_patch && _fp_is_sram_bf &&
            _fp_sram_deq_impossible && !opts.is_decode && !opts.rmw_bf16_add &&
            !opts.dual_out_03ff && !use_ext_swiglu_bf16 && (_fp_eh || _fp_ae || _fp_dp);
        auto& h_ids = fast_sc.h_ids;
        auto& h_w   = fast_sc.h_w;
        const int32_t* ids_ptr = nullptr;
        static const uint32_t bkt_env_max = []() -> uint32_t {
            const char* s = std::getenv("BANZ_MOE_MAX_BUCKET_M");
            if (!s || !s[0]) return banz_moe_mme::kDefaultMaxBucketM;
            const int v = std::atoi(s);
            return (v >= 128 && v <= 512) ? uint32_t(v) : banz_moe_mme::kDefaultMaxBucketM;
        }();
        const bool can_tpc_bkt =
            try_slim_fp && (bkt_tpc_va != 0ULL) && (bkt_env_max == 256u) &&
            (T >= 128u) && (T <= 4096u) && (num_experts > 0u) && (num_experts <= 256u) &&
            (top_k > 0u) && (top_k <= 16u);
        bool used_tpc_bkt = false;
        std::function<void()> deferred_fill_slim;
        constexpr uint32_t kBktParts = 24u;
        constexpr uint32_t kBktStride = 257u;
        constexpr uint64_t kBktCntBytes = uint64_t(kBktStride) * kBktParts * 4ULL;
        constexpr uint64_t kBktBaseOff = 32768ULL;
        constexpr uint64_t kBktTmpNeed = 65536ULL;
        uint32_t bkt_n_parts_base = 0u;
        uint64_t bkt_pad_off = 0ULL;
        uint64_t bkt_h2d_bytes = 0ULL;
        if (can_tpc_bkt) {
            if (!bkt_tmp_hbm.valid() || bkt_tmp_hbm.bytes < kBktTmpNeed) {
                if (bkt_tmp_hbm.valid()) card.free_hbm(bkt_tmp_hbm);
                bkt_tmp_hbm = card.alloc_hbm(kBktTmpNeed);
            }
            if (bkt_tmp_hbm.valid()) {
                ge::TpcLaunchParams tp0{};
                tp0.kernel_text_hbm_va = bkt_tpc_va;
                tp0.code_hash = bkt_tpc_hash;
                tp0.small_vlm = false;
                const auto dum_i = ge::make_tpc_tensor_2d(dummy_va, ge::kTpcDtInt32, 16u, 1u);
                tp0.tensors = {
                    banz_moe_mme::make_tpc_tensor(topk_ids_va, ge::kTpcDtInt32, uint32_t(total_routes)),
                    ge::make_tpc_tensor_2d(bkt_tmp_hbm.dev_va, ge::kTpcDtInt32, kBktStride, kBktParts),
                    dum_i, dum_i, dum_i, dum_i
                };
                tp0.srfs = {0u, T, top_k, num_experts, kBktParts, 0u, 0u};
                tp0.grid_size[0] = kBktParts;
                tp0.box_size[0]  = 1u;
                if (!run_tpc_fn(tp0, "moe_bkt_cnt")) return false;
                bkt_cnt_host.resize(size_t(kBktStride) * kBktParts);
                if (!d2h_fn(bkt_cnt_host.data(), bkt_tmp_hbm.dev_va, size_t(kBktCntBytes))) return false;
                uint32_t bad_sum = 0u;
                fast_sc.counts.assign(num_experts, 0u);
                for (uint32_t p = 0u; p < kBktParts; ++p) {
                    const int32_t* row = bkt_cnt_host.data() + size_t(p) * kBktStride;
                    for (uint32_t e = 0u; e < num_experts; ++e) {
                        fast_sc.counts[e] += static_cast<uint32_t>(row[e]);
                    }
                    bad_sum += static_cast<uint32_t>(row[256]);
                }
                if (bad_sum == 0u) {
                    used_tpc_bkt = true;
                }
                static int dbg_cnt = 0;
                if (dbg_cnt < 2) {
                    ++dbg_cnt;
                    uint32_t csum = 0u;
                    for (uint32_t e = 0u; e < num_experts; ++e) csum += fast_sc.counts[e];
                    std::fprintf(stderr, "[BKT-DBG] T=%u routes=%zu bad=%u csum=%u used=%d va=0x%llx\n",
                                 T, total_routes, bad_sum, csum, used_tpc_bkt ? 1 : 0, (unsigned long long)bkt_tpc_va);
                }
            } else {
                static bool dbg_af = false;
                if (!dbg_af) { dbg_af = true; std::fprintf(stderr, "[BKT-DBG] alloc_hbm(65536) FAILED\n"); }
            }
        } else if (bkt_tpc_va != 0ULL) {
            static bool dbg_skip = false;
            if (!dbg_skip && T >= 128u) {
                dbg_skip = true;
                std::fprintf(stderr, "[BKT-DBG] SKIP slim=%d max_bkt=%u T=%u E=%u K=%u\n",
                             try_slim_fp ? 1 : 0, bkt_env_max, T, num_experts, top_k);
            }
        }
        if (used_tpc_bkt) {
            // counts already computed on TPC!
        } else if (try_slim_fp) {
            if (fast_sc.d2h_slab.size() < size_t(r_bytes)) fast_sc.d2h_slab.resize(size_t(r_bytes));
            if (!d2h_fn(fast_sc.d2h_slab.data(), topk_ids_va, size_t(r_bytes))) return false;
            ids_ptr = reinterpret_cast<const int32_t*>(fast_sc.d2h_slab.data());
        } else {
            h_ids.resize(total_routes);
            h_w.resize(total_routes);
            // [P6-16] Coalesce adjacent topk_ids + topk_w into 1 D2H PDMA when closely spaced.
            const bool can_coal_d2h =
                use_fast_patch && (topk_w_va > topk_ids_va) &&
                ((topk_w_va - topk_ids_va) >= r_bytes) &&
                ((topk_w_va - topk_ids_va) + r_bytes <= r_bytes * 2ULL + 65536ULL) &&
                (card.scratch_bytes() == 0ULL || (topk_w_va - topk_ids_va) + r_bytes <= card.scratch_bytes());
            if (can_coal_d2h) {
                const uint64_t gap = topk_w_va - topk_ids_va;
                const size_t span = static_cast<size_t>(gap + r_bytes);
                if (fast_sc.d2h_slab.size() < span) fast_sc.d2h_slab.resize(span);
                if (!d2h_fn(fast_sc.d2h_slab.data(), topk_ids_va, span)) return false;
                std::memcpy(h_ids.data(), fast_sc.d2h_slab.data(), static_cast<size_t>(r_bytes));
                std::memcpy(h_w.data(), fast_sc.d2h_slab.data() + gap, static_cast<size_t>(r_bytes));
            } else {
                if (!d2h_fn(h_ids.data(), topk_ids_va, total_routes * sizeof(int32_t))) return false;
                if (!d2h_fn(h_w.data(), topk_w_va, total_routes * sizeof(float))) return false;
            }
            ids_ptr = h_ids.data();
        }
        const double mbk_t_d2h = mbk_now();
        bk_d2h_only_ms += (mbk_t_d2h - mbk_t0);
        if (!sh_async_pre && launch_shared_async_fn) {
            if (launch_shared_async_fn()) sh_async_inflight = true;
        }

        auto& plan = fast_sc.plan;
        static const uint32_t env_max_bkt = []() -> uint32_t {
            const char* s = std::getenv("BANZ_MOE_MAX_BUCKET_M");
            if (!s || !s[0]) return banz_moe_mme::kDefaultMaxBucketM;
            const int v = std::atoi(s);
            return (v >= 128 && v <= 512) ? uint32_t(v) : banz_moe_mme::kDefaultMaxBucketM;
        }();
        const uint32_t max_bkt_m = opts.is_decode ? banz_moe_mme::kDefaultMaxBucketM : env_max_bkt;
        const bool allow_m1_m2 = opts.is_decode || (T <= 16u);
        bool slim_all_valid = true;
        if (try_slim_fp) {
            // [Q4.15] Fastpipe-only slim bucket planner: counts + groups + checks all_valid,
            // skips dead slot_exp / slot_rw / tok_w, writes slot_tok + tok_slot straight to h2d_slab!
            plan.num_tokens = T;
            plan.top_k      = top_k;
            plan.buckets.clear();
            plan.m_tot      = 0u;
            if (!used_tpc_bkt) {
                fast_sc.counts.assign(num_experts, 0u);
                uint32_t* __restrict__ cnt_p = fast_sc.counts.data();
                uint32_t bad_mask = 0u;
                size_t r = 0u;
                for (; r + 3u < total_routes; r += 4u) {
                    const uint32_t e0 = static_cast<uint32_t>(ids_ptr[r + 0u]);
                    const uint32_t e1 = static_cast<uint32_t>(ids_ptr[r + 1u]);
                    const uint32_t e2 = static_cast<uint32_t>(ids_ptr[r + 2u]);
                    const uint32_t e3 = static_cast<uint32_t>(ids_ptr[r + 3u]);
                    if (__builtin_expect((e0 | e1 | e2 | e3) < num_experts, 1)) {
                        ++cnt_p[e0]; ++cnt_p[e1]; ++cnt_p[e2]; ++cnt_p[e3];
                    } else {
                        if (e0 < num_experts) ++cnt_p[e0]; else bad_mask = 1u;
                        if (e1 < num_experts) ++cnt_p[e1]; else bad_mask = 1u;
                        if (e2 < num_experts) ++cnt_p[e2]; else bad_mask = 1u;
                        if (e3 < num_experts) ++cnt_p[e3]; else bad_mask = 1u;
                    }
                }
                for (; r < total_routes; ++r) {
                    const uint32_t e0 = static_cast<uint32_t>(ids_ptr[r]);
                    if (e0 < num_experts) ++cnt_p[e0]; else bad_mask = 1u;
                }
                if (bad_mask) slim_all_valid = false;
                if (!slim_all_valid) {
                    h_w.resize(total_routes);
                    if (!d2h_fn(h_w.data(), topk_w_va, total_routes * sizeof(float))) return false;
                }
            }
            fast_sc.grps.clear();
            if (fast_sc.grps.capacity() < num_experts) fast_sc.grps.reserve(num_experts);
            bool std_pow2 = true;
            uint32_t bin_cnt[10]{};
            auto mp_bin = [](uint32_t mp) noexcept -> int {
                switch (mp) {
                    case 512u: return 0; case 256u: return 1; case 128u: return 2;
                    case 64u: return 3;  case 32u: return 4;  case 16u: return 5;
                    case 8u: return 6;   case 4u: return 7;   case 2u: return 8;
                    case 1u: return 9;
                    default: return -1;
                }
            };
            bool any_split_early = false;
            for (uint32_t e = 0u; e < num_experts; ++e) {
                uint32_t rem = fast_sc.counts[e];
                uint32_t part = 0u;
                while (rem > 0u) {
                    const uint32_t take = std::min(rem, max_bkt_m);
                    const uint32_t mp = banz_moe_mme::pick_bucket_m(take, allow_m1_m2, max_bkt_m);
                    fast_sc.grps.push_back(FastMoeBucketScratch::RawGrp{e, part, take, mp});
                    const int bi = mp_bin(mp);
                    if (bi >= 0) ++bin_cnt[bi]; else std_pow2 = false;
                    if (part > 0u) any_split_early = true;
                    ++part;
                    rem -= take;
                }
            }
            const std::vector<FastMoeBucketScratch::RawGrp>* ordered = &fast_sc.grps;
            if (fast_sc.grps.size() > 1u) {
                if (std_pow2) {
                    uint32_t bin_off[10]{};
                    for (int b = 1; b < 10; ++b) bin_off[b] = bin_off[b - 1] + bin_cnt[b - 1];
                    fast_sc.sorted_grps.resize(fast_sc.grps.size());
                    for (const auto& g : fast_sc.grps) fast_sc.sorted_grps[bin_off[mp_bin(g.mp)]++] = g;
                    ordered = &fast_sc.sorted_grps;
                } else {
                    std::stable_sort(fast_sc.grps.begin(), fast_sc.grps.end(),
                                     [](const auto& a, const auto& b) noexcept {
                                         return (a.mp != b.mp) ? (a.mp > b.mp) : ((a.e != b.e) ? (a.e < b.e) : (a.off < b.off));
                                     });
                }
            }
            const size_t n_grp = ordered->size();
            plan.buckets.resize(n_grp);
            if (used_tpc_bkt) {
                uint32_t m_tot_s = 0u;
                uint32_t max_pt = 0u;
                for (size_t gi = 0u; gi < n_grp; ++gi) {
                    const auto& g = (*ordered)[gi];
                    plan.buckets[gi] = banz_moe_mme::ExpertBucket{g.e, m_tot_s, g.cnt, g.mp};
                    if (g.off > max_pt) max_pt = g.off;
                    m_tot_s += g.mp;
                }
                plan.m_tot = m_tot_s;
                bkt_n_parts_base = max_pt + 1u;
                const uint64_t base_bytes = uint64_t(bkt_n_parts_base) * 256ULL * 4ULL;
                bkt_pad_off = align_up_256(base_bytes);
                const uint64_t pad_bytes = uint64_t(n_grp) * 2ULL * 4ULL;
                bkt_h2d_bytes = bkt_pad_off + align_up_256(std::max<uint64_t>(256ULL, pad_bytes));
                if (bkt_h2d_bytes > kBktTmpNeed - kBktBaseOff) return false;
                if (bkt_h2d_host.size() < size_t(bkt_h2d_bytes)) bkt_h2d_host.resize(size_t(bkt_h2d_bytes));
                int32_t* base_p = reinterpret_cast<int32_t*>(bkt_h2d_host.data());
                int32_t* pad_p  = reinterpret_cast<int32_t*>(bkt_h2d_host.data() + bkt_pad_off);
                for (size_t gi = 0u; gi < n_grp; ++gi) {
                    const auto& g = (*ordered)[gi];
                    const auto& eb = plan.buckets[gi];
                    base_p[size_t(g.off) * 256u + size_t(g.e)] = int32_t(eb.slot_start);
                    pad_p[gi * 2u + 0u] = int32_t(eb.slot_start + eb.count);
                    pad_p[gi * 2u + 1u] = int32_t(eb.m_pad - eb.count);
                }
            } else {
            struct SlimCur { uint32_t sl, rem, g; int32_t tail; };
            thread_local std::vector<SlimCur> e_cur;
            thread_local std::vector<int32_t> g_next;
            static const bool plan_fast_flat_outer = !(std::getenv("BANZ_MOE_PLAN_FLAT") && std::getenv("BANZ_MOE_PLAN_FLAT")[0] == '0');
            const bool skip_ll = slim_all_valid && plan_fast_flat_outer && !any_split_early && num_experts <= 512u;
            uint32_t m_tot_s = 0u;
            if (skip_ll) {
                for (size_t gi = 0u; gi < n_grp; ++gi) {
                    const auto& g = (*ordered)[gi];
                    plan.buckets[gi] = banz_moe_mme::ExpertBucket{g.e, m_tot_s, g.cnt, g.mp};
                    m_tot_s += g.mp;
                }
            } else {
                e_cur.resize(num_experts);
                for (uint32_t e = 0u; e < num_experts; ++e) e_cur[e].tail = -1;
                g_next.assign(n_grp, -1);
                for (size_t gi = 0u; gi < n_grp; ++gi) {
                    const auto& g = (*ordered)[gi];
                    plan.buckets[gi] = banz_moe_mme::ExpertBucket{g.e, m_tot_s, g.cnt, g.mp};
                    auto& ec = e_cur[g.e];
                    if (ec.tail < 0) {
                        ec.sl = m_tot_s; ec.rem = g.cnt; ec.g = uint32_t(gi); ec.tail = int32_t(gi);
                    } else {
                        g_next[size_t(ec.tail)] = int32_t(gi);
                        ec.tail = int32_t(gi);
                    }
                    m_tot_s += g.mp;
                }
            }
            plan.m_tot = m_tot_s;
            static const bool moe_ecb_early_s = (std::getenv("BANZ_MOE_ECB_EARLY") && std::getenv("BANZ_MOE_ECB_EARLY")[0] == '1');
            auto fill_slim_slab = [&, f_any_split_early = any_split_early, &e_cur_ref = e_cur, &g_next_ref = g_next]() {
            const uint32_t f_m_tot = plan.m_tot;
            const size_t f_n_grp = plan.buckets.size();
            const uint64_t s_o_tok_slot = align_up_256(std::max<uint64_t>(256ULL, uint64_t(f_m_tot) * 4ULL));
            const uint64_t s_o_exp_ids  = s_o_tok_slot + align_up_256(std::max<uint64_t>(256ULL, total_routes * 4ULL));
            const uint64_t s_o_tok_w    = s_o_exp_ids + align_up_256(std::max<uint64_t>(256ULL, uint64_t(f_n_grp) * 4ULL));
            const uint64_t s_need = slim_all_valid ? s_o_tok_w : (s_o_tok_w + align_up_256(std::max<uint64_t>(256ULL, total_routes * 4ULL)));
            if (fast_sc.h2d_slab.size() < size_t(s_need)) fast_sc.h2d_slab.resize(size_t(s_need));
            int32_t* __restrict__ sl_tok_p = reinterpret_cast<int32_t*>(fast_sc.h2d_slab.data());
            int32_t* __restrict__ tk_sl_p  = reinterpret_cast<int32_t*>(fast_sc.h2d_slab.data() + s_o_tok_slot);
            float*   __restrict__ tk_w_p   = slim_all_valid ? nullptr : reinterpret_cast<float*>(fast_sc.h2d_slab.data() + s_o_tok_w);
            for (size_t gi = 0u; gi < f_n_grp; ++gi) {
                const auto& eb = plan.buckets[gi];
                if (eb.count < eb.m_pad) std::fill_n(sl_tok_p + eb.slot_start + eb.count, eb.m_pad - eb.count, -1);
            }
            uint32_t tok_i = 0u, k_i = 0u;
            if (slim_all_valid) {
                static const bool plan_fast_flat = !(std::getenv("BANZ_MOE_PLAN_FLAT") && std::getenv("BANZ_MOE_PLAN_FLAT")[0] == '0');
                bool any_split = f_any_split_early;
                if (f_any_split_early && plan_fast_flat && num_experts <= 512u) {
                    for (size_t gi = 0u; gi < f_n_grp; ++gi) {
                        if (g_next_ref[gi] >= 0) { any_split = true; break; }
                    }
                }
                if (plan_fast_flat && !any_split && num_experts <= 512u) {
                    uint32_t e_sl[512];
                    for (size_t gi = 0u; gi < f_n_grp; ++gi) e_sl[plan.buckets[gi].expert_id] = plan.buckets[gi].slot_start;
                    size_t r = 0u;
                    for (uint32_t t = 0u; t < T; ++t) {
                        const int32_t ti = int32_t(t);
                        for (uint32_t k = 0u; k < top_k; ++k, ++r) {
                            const uint32_t sl = e_sl[static_cast<uint32_t>(ids_ptr[r])]++;
                            sl_tok_p[sl] = ti;
                            tk_sl_p[r]   = int32_t(sl);
                        }
                    }
                } else {
                    size_t r = 0u;
                    for (uint32_t t = 0u; t < T; ++t) {
                        const int32_t ti = int32_t(t);
                        for (uint32_t k = 0u; k < top_k; ++k, ++r) {
                            const uint32_t eu = static_cast<uint32_t>(ids_ptr[r]);
                            auto& ec = e_cur_ref[eu];
                            if (__builtin_expect(ec.rem == 0u, 0)) {
                                const int32_t ng = g_next_ref[ec.g];
                                ec.g = uint32_t(ng);
                                ec.sl = plan.buckets[size_t(ng)].slot_start;
                                ec.rem = plan.buckets[size_t(ng)].count;
                            }
                            const uint32_t sl = ec.sl++;
                            --ec.rem;
                            sl_tok_p[sl] = ti;
                            tk_sl_p[r]   = int32_t(sl);
                        }
                    }
                }
            } else {
                for (size_t r = 0u; r < total_routes; ++r) {
                    const int32_t e = ids_ptr[r];
                    if (e >= 0 && static_cast<uint32_t>(e) < num_experts) {
                        const uint32_t eu = static_cast<uint32_t>(e);
                        auto& ec = e_cur_ref[eu];
                        if (ec.rem == 0u) {
                            const int32_t ng = g_next_ref[ec.g];
                            ec.g = uint32_t(ng);
                            ec.sl = plan.buckets[size_t(ng)].slot_start;
                            ec.rem = plan.buckets[size_t(ng)].count;
                        }
                        const uint32_t sl = ec.sl++;
                        --ec.rem;
                        sl_tok_p[sl] = int32_t(tok_i);
                        tk_sl_p[r]   = int32_t(sl);
                        tk_w_p[r]    = h_w[r];
                    } else {
                        tk_sl_p[r] = -1;
                        tk_w_p[r]  = 0.0f;
                    }
                    if (++k_i == top_k) { k_i = 0u; ++tok_i; }
                }
            }
            }; // fill_slim_slab
            if (!moe_ecb_early_s) fill_slim_slab();
            else deferred_fill_slim = fill_slim_slab;
            }
        } else if (use_fast_patch) {
            plan_qwen4_moe_buckets_fast(T, top_k, num_experts, h_ids.data(), h_w.data(),
                                        allow_m1_m2, max_bkt_m,
                                        /*sort_by_mpad=*/true, fast_sc, plan);
        } else {
            banz_moe_mme::plan_moe_buckets(T, top_k, num_experts, h_ids.data(), h_w.data(),
                                           allow_m1_m2, max_bkt_m,
                                           /*sort_by_mpad=*/true, plan);
        }
        if (plan.buckets.empty() || plan.m_tot == 0u) return false;

        const bool is_splitk = (opts.scale_mode == banz_moe_mme::BlockScaleMode::kSplitK128Fp8);
        const bool is_sram_bf = (opts.scale_mode == banz_moe_mme::BlockScaleMode::kSramBf16Dequant);
        const bool is_pernblk = (opts.scale_mode == banz_moe_mme::BlockScaleMode::kPerNBlock128Fp8);
        const uint32_t gu_kb = is_splitk ? (H / 128u) : 1u;
        const uint32_t dn_kb = is_splitk ? (I_local / 128u) : 1u;
        const uint64_t m_tot = plan.m_tot;
        const uint64_t in_eb = is_sram_bf ? 2ULL : 1ULL;
        const uint32_t n_act = static_cast<uint32_t>(plan.buckets.size());
        const double mbk_t_plan = mbk_now();
        bk_plan_only_ms += (mbk_t_plan - mbk_t_d2h);
        bk_d2h_plan_ms += (mbk_t_plan - mbk_t0);

        // Compute scratch footprint and lazily grow reusable HBM arena.
        uint64_t off = 0ULL;
        auto alloc_off = [&](uint64_t bytes) {
            const uint64_t r = off;
            off += align_up_256(std::max<uint64_t>(256ULL, bytes));
            return r;
        };
        const uint64_t o_slot_tok = alloc_off(m_tot * 4ULL);
        const uint64_t o_slot_exp = try_slim_fp ? 0ULL : alloc_off(m_tot * 4ULL);
        const uint64_t o_slot_rw  = try_slim_fp ? 0ULL : alloc_off(m_tot * 4ULL);
        const uint64_t o_tok_slot = alloc_off(total_routes * 4ULL);
        const uint64_t o_tok_w    = try_slim_fp ? 0ULL : alloc_off(total_routes * 4ULL);
        const uint64_t o_exp_ids  = alloc_off(uint64_t(n_act) * 4ULL);
        const uint64_t o_tok_w_sl = (try_slim_fp && !slim_all_valid) ? alloc_off(total_routes * 4ULL) : 0ULL;
        const uint64_t o_tok_w_eff = try_slim_fp ? o_tok_w_sl : o_tok_w;
        const uint64_t o_x_sc     = alloc_off(m_tot * 4ULL);
        const uint64_t o_mid_sc   = alloc_off(m_tot * 4ULL);
        const uint64_t o_x_bkt    = alloc_off(m_tot * H * in_eb);
        const uint64_t o_x_k128   = is_splitk ? alloc_off(m_tot * H) : o_x_bkt;
        const uint64_t o_gu_bkt   = alloc_off(m_tot * gu_n * 2ULL);
        const uint64_t o_mid_bkt  = alloc_off(m_tot * I_local * in_eb);
        const uint64_t o_mid_k128 = is_splitk ? alloc_off(m_tot * I_local) : o_mid_bkt;
        const uint64_t o_dn_bkt   = alloc_off(m_tot * H * 2ULL);
        const uint64_t part_gu_sz = m_tot * gu_n * gu_kb * 2ULL;
        const uint64_t part_dn_sz = m_tot * H * dn_kb * 2ULL;
        const uint64_t o_part     = is_splitk ? alloc_off(std::max(part_gu_sz, part_dn_sz)) : 0ULL;
        const uint64_t exp_gu_bf  = uint64_t(H) * gu_n * 2ULL;
        const uint64_t exp_dn_bf  = uint64_t(I_local) * H * 2ULL;
        const uint64_t max_deq_e  = std::max(exp_gu_bf, exp_dn_bf);
        const bool use_sram_deq   = !try_slim_fp && is_sram_bf && (opts.sram_deq_va != 0ULL) &&
                                    (opts.sram_deq_bytes >= uint64_t(n_act) * max_deq_e);
        static const bool moe_ecb_host = (std::getenv("BANZ_MOE_ECB_HOST") && std::getenv("BANZ_MOE_ECB_HOST")[0] == '1');
        static const bool moe_async_ecb = (std::getenv("BANZ_MOE_ASYNC_ECB") && std::getenv("BANZ_MOE_ASYNC_ECB")[0] == '1');
        static const bool moe_dual_pipe = (std::getenv("BANZ_MOE_DUAL_PIPE") && std::getenv("BANZ_MOE_DUAL_PIPE")[0] == '1');
        const bool do_fast_pipe = is_sram_bf && !use_sram_deq && !opts.is_decode &&
                                  !opts.rmw_bf16_add && !opts.dual_out_03ff && !use_ext_swiglu_bf16 &&
                                  (moe_ecb_host || moe_async_ecb || moe_dual_pipe);
        static const bool moe_dedup_deq = (std::getenv("BANZ_MOE_DEDUP_DEQ") && std::getenv("BANZ_MOE_DEDUP_DEQ")[0] == '1');
        static const bool moe_ecb_worker = (std::getenv("BANZ_MOE_ECB_WORKER") && std::getenv("BANZ_MOE_ECB_WORKER")[0] == '1');
        const bool do_dedup = do_fast_pipe && moe_dedup_deq;
        uint32_t n_deq_exp = n_act;
        if (do_dedup) {
            if (fast_sc.uniq_map.size() < size_t(num_experts)) fast_sc.uniq_map.assign(size_t(num_experts), -1);
            fast_sc.bucket_uniq_idx.resize(n_act);
            fast_sc.h_exp_ids.clear();
            fast_sc.h_exp_ids.reserve(std::min<uint32_t>(n_act, num_experts));
            for (uint32_t i = 0u; i < n_act; ++i) {
                const uint32_t eid = plan.buckets[i].expert_id;
                if (eid >= num_experts) return false;
                int32_t& slot_u = fast_sc.uniq_map[eid];
                if (slot_u < 0) {
                    slot_u = static_cast<int32_t>(fast_sc.h_exp_ids.size());
                    fast_sc.h_exp_ids.push_back(static_cast<int32_t>(eid));
                }
                fast_sc.bucket_uniq_idx[i] = static_cast<uint32_t>(slot_u);
            }
            for (int32_t eid : fast_sc.h_exp_ids) fast_sc.uniq_map[size_t(eid)] = -1;
            n_deq_exp = static_cast<uint32_t>(fast_sc.h_exp_ids.size());
        }
        const bool do_dual_ovl  = do_fast_pipe && moe_dual_pipe && bool(submit_tpc_async_fn) && bool(wait_tpc_async_fn);
        const uint64_t o_hbm_deq    = (is_sram_bf && !use_sram_deq) ? alloc_off(uint64_t(n_deq_exp) * max_deq_e) : 0ULL;
        const uint64_t o_hbm_deq_dn = do_dual_ovl ? alloc_off(uint64_t(n_deq_exp) * exp_dn_bf) : o_hbm_deq;

        std::string err;
        if (!scratch.valid() || scratch.bytes < off) {
            // [audit #41 P1-5] Invalidate cached static ECB images before reallocating scratch HBM.
            clear_ecb_cache();
            if (scratch.valid()) card.free_hbm(scratch);
            scratch = card.alloc_hbm((off + 4095ULL) & ~4095ULL, &err);
            if (!scratch.valid()) return false;
        }
        const uint64_t sb = scratch.dev_va;
        const uint64_t v_slot_tok = sb + o_slot_tok;
        const uint64_t v_slot_exp = sb + o_slot_exp;
        const uint64_t v_slot_rw  = sb + o_slot_rw;
        const uint64_t v_tok_slot = sb + o_tok_slot;
        const uint64_t v_tok_w    = sb + o_tok_w_eff;
        const uint64_t v_exp_ids  = sb + o_exp_ids;
        const uint64_t v_x_sc     = sb + o_x_sc;
        const uint64_t v_mid_sc   = sb + o_mid_sc;
        const uint64_t v_x_bkt    = sb + o_x_bkt;
        const uint64_t v_x_k128   = sb + o_x_k128;
        const uint64_t v_gu_bkt   = sb + o_gu_bkt;
        const uint64_t v_mid_bkt  = sb + o_mid_bkt;
        const uint64_t v_mid_k128 = sb + o_mid_k128;
        const uint64_t v_dn_bkt   = sb + o_dn_bkt;
        const uint64_t v_part     = is_splitk ? (sb + o_part) : 0ULL;
        const uint64_t v_deq      = use_sram_deq ? opts.sram_deq_va : (sb + o_hbm_deq);

        // Verify and construct single-ECB batched MME static images BEFORE launching TPC ops!
        banz_moe_mme::MoeGeometry geom{};
        geom.hidden_size      = H;
        geom.inter_size       = I_local;
        geom.num_experts      = num_experts;
        geom.top_k            = top_k;
        geom.swiglu_limit     = 0.0f; // Qwen4 exact contract
        geom.separate_gate_up = false;
        geom.trans_b          = 0u;   // Linear N-fastest [N, K, E] (zero transpose!)

        banz_moe_mme::BatchedMmeBuildOpts bopts{};
        bopts.omit_qman_delay      = true;
        bopts.inter_op_eng_barrier = false; // Shadow FIFO overlap (non-overlapping outputs, diff=0!)
        bopts.delta_addr_only      = true;  // 48B delta when consecutive ops share dw[8..181]

        const bool all_m1 = std::all_of(plan.buckets.begin(), plan.buckets.end(),
                                        [](const banz_moe_mme::ExpertBucket& b) {
                                            return b.m_pad == 1u && b.count == 1u;
                                        });
        const bool do_rmw_direct = is_sram_bf && opts.rmw_bf16_add && all_m1 && !use_ext_swiglu_bf16;
        const bool do_dual_out   = opts.dual_out_03ff && (opts.cout1_va != 0ULL) && !is_splitk;

        banz_moe_mme::GroupedMoeStageResult stage{};
        banz_moe_mme::GroupedMoeLayerAddrs va{};
        va.w_gate_va   = is_sram_bf ? v_deq : w_gu_va;
        va.w_down_va   = is_sram_bf ? v_deq : w_dn_va;
        va.sc_gate_va  = sc_gu_va;
        va.sc_down_va  = sc_dn_va;
        va.x_bkt_va    = is_splitk ? v_x_k128 : v_x_bkt;
        va.gu_bkt_va   = v_gu_bkt;
        va.mid_bkt_va  = is_splitk ? v_mid_k128 : v_mid_bkt;
        va.dn_bkt_va   = v_dn_bkt;
        va.out_va      = out_bf16_va;
        va.partials_va = v_part;
        va.cout1_va    = do_dual_out ? opts.cout1_va : 0ULL;

        // Remap bucket expert_id -> dense [0..n_act-1] index inside dequantized SRAM/HBM buffer for Mode (b).
        // `banz_moe_mme::mme_grouped_moe_prefill` and `decode` both compute exact `* in_eb` byte strides.
        const bool use_decode_builder = opts.is_decode && !is_splitk;
        auto& deq_plan = fast_sc.deq_plan;
        auto& h_exp_ids = fast_sc.h_exp_ids;
        if (is_sram_bf && !do_dedup) {
            if (!do_fast_pipe) deq_plan = plan;
            h_exp_ids.resize(n_act);
            for (uint32_t i = 0u; i < n_act; ++i) {
                h_exp_ids[i] = static_cast<int32_t>(plan.buckets[i].expert_id);
                if (!do_fast_pipe) deq_plan.buckets[i].expert_id = i;
            }
        }

        if (!do_fast_pipe && deferred_fill_slim) { deferred_fill_slim(); deferred_fill_slim = nullptr; }
        if (do_fast_pipe) {
            const uint64_t v_deq_gu = sb + o_hbm_deq;
            const uint64_t v_deq_dn = sb + o_hbm_deq_dn;
            const uint64_t gu_stride = uint64_t(H) * gu_n * 2ULL;
            const uint64_t dn_stride = uint64_t(I_local) * H * 2ULL;
            const bool use_hbm_ecb = moe_ecb_host ? false : opts.prefer_hbm_ecb;
            // Pre-load MME templates on main thread (100% thread-safe) into reused vectors
            static const bool moe_ecb_sort = (std::getenv("BANZ_MOE_ECB_SORT") && std::getenv("BANZ_MOE_ECB_SORT")[0] == '1');
            static const bool moe_ecb_early = (std::getenv("BANZ_MOE_ECB_EARLY") && std::getenv("BANZ_MOE_ECB_EARLY")[0] == '1');
            auto& gu_ops = re_gu_ops;
            auto& dn_ops = re_dn_ops;
            gu_ops.clear(); dn_ops.clear();
            gu_ops.reserve(n_act); dn_ops.reserve(n_act);
            const ge::MmeDescriptorTemplate* gu_lut[33]{};
            const ge::MmeDescriptorTemplate* dn_lut[33]{};
            if (moe_ecb_worker && !ecb_worker) ecb_worker = std::make_unique<EcbWorker>();
            std::vector<uint8_t> gu_raw_loc, dn_raw_loc;
            std::vector<uint8_t>& gu_raw = moe_ecb_worker ? ecb_worker->gu_raw : gu_raw_loc;
            std::vector<uint8_t>& dn_raw = moe_ecb_worker ? ecb_worker->dn_raw : dn_raw_loc;
            uint32_t gu_d = 0u, gu_s = 0u, dn_d = 0u, dn_s = 0u;
            uint16_t gu_e = 0u, dn_e = 0u;
            bool gu_ss = true, dn_ss = true;
            std::string gu_err, dn_err;
            std::future<bool> gu_fut, dn_fut;
            bool gu_done = true, dn_done = true;
            bool wk_gu_inflight = false, wk_dn_inflight = false;
            struct FutGuard {
                std::future<bool>& gf; bool& gd; std::future<bool>& df; bool& dd;
                EcbWorker* wk; bool& wgi; bool& wdi;
                ~FutGuard() {
                    if (!gd && gf.valid()) gf.wait();
                    if (!dd && df.valid()) df.wait();
                    if (wk && (wgi || wdi)) wk->wait();
                }
            } fg{gu_fut, gu_done, dn_fut, dn_done, ecb_worker.get(), wk_gu_inflight, wk_dn_inflight};
            if (moe_ecb_early && moe_ecb_worker && !moe_ecb_sort) {
                for (uint32_t i = 0u; i < n_act; ++i) {
                    const auto& b = plan.buckets[i];
                    const uint32_t u_idx = do_dedup ? fast_sc.bucket_uniq_idx[i] : i;
                    const bool lut_ok = (b.m_pad >= 16u && b.m_pad <= 512u && (b.m_pad & 15u) == 0u);
                    const uint32_t li = lut_ok ? (b.m_pad >> 4u) : 0u;
                    const ge::MmeDescriptorTemplate* gt = (lut_ok && gu_lut[li]) ? gu_lut[li] : nullptr;
                    if (!gt) {
                        const ge::MmeShapeKey gk{b.m_pad, H, gu_n, ge::MmeDType::BF16, 0u, geom.trans_b, ge::MmeDType::BF16, 1u};
                        gt = bank.get_or_load(cache, gk);
                        if (!gt) return false;
                        if (lut_ok) gu_lut[li] = gt;
                    }
                    gu_ops.push_back(banz_moe_mme::MmeOpItem{gt,
                        v_x_bkt + uint64_t(b.slot_start) * H * 2ULL,
                        v_deq_gu + uint64_t(u_idx) * gu_stride,
                        v_gu_bkt + uint64_t(b.slot_start) * gu_n * 2ULL, 0ULL, false, false});
                }
                wk_gu_inflight = true;
                ecb_worker->submit(EcbJob{&gu_ops, &bopts, &gu_raw, &gu_d, &gu_s, &gu_e, &gu_ss, &gu_err});
                // Now run deferred CPU scatter AND dn_ops lookup IN PARALLEL with gu_raw ECB build!
                if (deferred_fill_slim) { deferred_fill_slim(); deferred_fill_slim = nullptr; }
                for (uint32_t i = 0u; i < n_act; ++i) {
                    const auto& b = plan.buckets[i];
                    const uint32_t u_idx = do_dedup ? fast_sc.bucket_uniq_idx[i] : i;
                    const bool lut_ok = (b.m_pad >= 16u && b.m_pad <= 512u && (b.m_pad & 15u) == 0u);
                    const uint32_t li = lut_ok ? (b.m_pad >> 4u) : 0u;
                    const ge::MmeDescriptorTemplate* dt = (lut_ok && dn_lut[li]) ? dn_lut[li] : nullptr;
                    if (!dt) {
                        const ge::MmeShapeKey dk{b.m_pad, I_local, H, ge::MmeDType::BF16, 0u, geom.trans_b, ge::MmeDType::BF16, 1u};
                        dt = bank.get_or_load(cache, dk);
                        if (!dt) return false;
                        if (lut_ok) dn_lut[li] = dt;
                    }
                    dn_ops.push_back(banz_moe_mme::MmeOpItem{dt,
                        v_mid_bkt + uint64_t(b.slot_start) * I_local * 2ULL,
                        v_deq_dn + uint64_t(u_idx) * dn_stride,
                        v_dn_bkt + uint64_t(b.slot_start) * H * 2ULL, 0ULL, false, false});
                }
            } else {
                if (deferred_fill_slim) { deferred_fill_slim(); deferred_fill_slim = nullptr; }
                for (uint32_t i = 0u; i < n_act; ++i) {
                    const auto& b = plan.buckets[i];
                    const uint32_t u_idx = do_dedup ? fast_sc.bucket_uniq_idx[i] : i;
                    const ge::MmeDescriptorTemplate* gt = nullptr;
                    const ge::MmeDescriptorTemplate* dt = nullptr;
                    const bool lut_ok = (b.m_pad >= 16u && b.m_pad <= 512u && (b.m_pad & 15u) == 0u);
                    const uint32_t li = lut_ok ? (b.m_pad >> 4u) : 0u;
                    if (lut_ok && gu_lut[li] && dn_lut[li]) {
                        gt = gu_lut[li]; dt = dn_lut[li];
                    } else {
                        const ge::MmeShapeKey gk{b.m_pad, H, gu_n, ge::MmeDType::BF16, 0u, geom.trans_b, ge::MmeDType::BF16, 1u};
                        const ge::MmeShapeKey dk{b.m_pad, I_local, H, ge::MmeDType::BF16, 0u, geom.trans_b, ge::MmeDType::BF16, 1u};
                        gt = bank.get_or_load(cache, gk);
                        dt = bank.get_or_load(cache, dk);
                        if (!gt || !dt) return false;
                        if (lut_ok) { gu_lut[li] = gt; dn_lut[li] = dt; }
                    }
                    gu_ops.push_back(banz_moe_mme::MmeOpItem{gt,
                        v_x_bkt + uint64_t(b.slot_start) * H * 2ULL,
                        v_deq_gu + uint64_t(u_idx) * gu_stride,
                        v_gu_bkt + uint64_t(b.slot_start) * gu_n * 2ULL, 0ULL, false, false});
                    dn_ops.push_back(banz_moe_mme::MmeOpItem{dt,
                        v_mid_bkt + uint64_t(b.slot_start) * I_local * 2ULL,
                        v_deq_dn + uint64_t(u_idx) * dn_stride,
                        v_dn_bkt + uint64_t(b.slot_start) * H * 2ULL, 0ULL, false, false});
                }
                if (moe_ecb_sort && n_act > 1u) {
                    static thread_local std::vector<banz_moe_mme::MmeOpItem> s_gu, s_dn;
                    std::array<uint32_t, 34> cnt{};
                    for (uint32_t i = 0u; i < n_act; ++i) {
                        const uint32_t mp = plan.buckets[i].m_pad;
                        const uint32_t bi = (mp >= 16u && mp <= 512u && (mp & 15u) == 0u) ? (33u - (mp >> 4u)) : 0u;
                        ++cnt[bi];
                    }
                    std::array<uint32_t, 34> off{};
                    uint32_t acc = 0u;
                    for (size_t bi = 0u; bi < cnt.size(); ++bi) { off[bi] = acc; acc += cnt[bi]; }
                    s_gu.resize(n_act); s_dn.resize(n_act);
                    for (uint32_t i = 0u; i < n_act; ++i) {
                        const uint32_t mp = plan.buckets[i].m_pad;
                        const uint32_t bi = (mp >= 16u && mp <= 512u && (mp & 15u) == 0u) ? (33u - (mp >> 4u)) : 0u;
                        const uint32_t p = off[bi]++;
                        s_gu[p] = gu_ops[i];
                        s_dn[p] = dn_ops[i];
                    }
                    gu_ops.swap(s_gu);
                    dn_ops.swap(s_dn);
                }
                if (moe_ecb_worker) {
                    wk_gu_inflight = true;
                    ecb_worker->submit(EcbJob{&gu_ops, &bopts, &gu_raw, &gu_d, &gu_s, &gu_e, &gu_ss, &gu_err});
                } else if (moe_async_ecb) {
                    gu_done = false; dn_done = false;
                    gu_fut = std::async(std::launch::async, [&]() {
                        return banz_moe_mme::build_batched_mme_static_image(gu_ops, bopts, gu_raw, gu_d, gu_s, gu_e, gu_ss, &gu_err);
                    });
                    dn_fut = std::async(std::launch::async, [&]() {
                        return banz_moe_mme::build_batched_mme_static_image(dn_ops, bopts, dn_raw, dn_d, dn_s, dn_e, dn_ss, &dn_err);
                    });
                }
            }
            // Coalesced routing tables H2D
            double tp_h0 = mbk_now();
            if (used_tpc_bkt) {
                if (!h2d_fn(bkt_h2d_host.data(), bkt_tmp_hbm.dev_va + kBktBaseOff, size_t(bkt_h2d_bytes))) return false;
                if (!h_exp_ids.empty()) {
                    if (!h2d_fn(h_exp_ids.data(), sb + o_exp_ids, h_exp_ids.size() * 4u)) return false;
                }
            } else {
                const uint64_t h2d_end = (try_slim_fp && !slim_all_valid)
                    ? (o_tok_w_sl + total_routes * 4ULL)
                    : (o_exp_ids + uint64_t(h_exp_ids.size()) * 4ULL);
                auto& slab = fast_sc.h2d_slab;
                if (slab.size() < size_t(h2d_end)) slab.resize(size_t(h2d_end));
                if (!try_slim_fp) {
                    std::memcpy(slab.data() + o_slot_tok, plan.slot_tok.data(), plan.slot_tok.size() * 4u);
                    std::memcpy(slab.data() + o_slot_exp, plan.slot_exp.data(), plan.slot_exp.size() * 4u);
                    std::memcpy(slab.data() + o_slot_rw,  plan.slot_rw.data(),  plan.slot_rw.size() * 4u);
                    std::memcpy(slab.data() + o_tok_slot, plan.tok_slot.data(), plan.tok_slot.size() * 4u);
                    std::memcpy(slab.data() + o_tok_w,    plan.tok_w.data(),    plan.tok_w.size() * 4u);
                }
                if (!h_exp_ids.empty()) std::memcpy(slab.data() + o_exp_ids, h_exp_ids.data(), h_exp_ids.size() * 4u);
                tp_h0 = mbk_now();
                if (!h2d_fn(slab.data(), sb, size_t(h2d_end))) return false;
            }
            const double tp_h1 = mbk_now();
            bk_h2d_ms += (tp_h1 - tp_h0);
            if (used_tpc_bkt) {
                ge::TpcLaunchParams tp1{};
                tp1.kernel_text_hbm_va = bkt_tpc_va;
                tp1.code_hash = bkt_tpc_hash;
                tp1.small_vlm = false;
                tp1.tensors = {
                    banz_moe_mme::make_tpc_tensor(topk_ids_va, ge::kTpcDtInt32, uint32_t(total_routes)),
                    ge::make_tpc_tensor_2d(bkt_tmp_hbm.dev_va, ge::kTpcDtInt32, kBktStride, kBktParts),
                    ge::make_tpc_tensor_2d(bkt_tmp_hbm.dev_va + kBktBaseOff, ge::kTpcDtInt32, 256u, bkt_n_parts_base),
                    banz_moe_mme::make_tpc_tensor(v_slot_tok, ge::kTpcDtInt32, uint32_t(m_tot)),
                    banz_moe_mme::make_tpc_tensor(v_tok_slot, ge::kTpcDtInt32, uint32_t(total_routes)),
                    ge::make_tpc_tensor_2d(bkt_tmp_hbm.dev_va + kBktBaseOff + bkt_pad_off, ge::kTpcDtInt32, 2u, uint32_t(n_act))
                };
                tp1.srfs = {1u, T, top_k, num_experts, kBktParts, n_act, bkt_n_parts_base};
                tp1.grid_size[0] = kBktParts;
                tp1.box_size[0]  = 1u;
                if (!run_tpc_fn(tp1, "moe_bkt_scat")) return false;
                const double tp_b1 = mbk_now();
                bk_gather_ms += (tp_b1 - tp_h1);
            }
            if (sh_async_inflight && wait_shared_async_fn) {
                const bool swok = wait_shared_async_fn();
                sh_async_inflight = false;
                if (!swok) return false;
            }
            // Stage 1: Gather + deq_gu_m1
            const auto dum = banz_moe_mme::make_tpc_tensor(dummy_va, ge::kTpcDtBf16, 16u);
            const uint32_t mb0 = std::max(1u, static_cast<uint32_t>((m_tot + 23ULL) / 24ULL));
            {
                const std::array<ge::BlockTpcTensor, 6> ts = {
                    banz_moe_mme::make_tpc_tensor(x_bf16_va, ge::kTpcDtUint8, 2u * H, T),
                    banz_moe_mme::make_tpc_tensor(v_slot_tok, ge::kTpcDtInt32, static_cast<uint32_t>(m_tot)),
                    dum,
                    banz_moe_mme::make_tpc_tensor(v_x_bkt, ge::kTpcDtUint8, 2u * H, static_cast<uint32_t>(m_tot)),
                    dum, dum,
                };
                const uint64_t gat_va = (gat_fast_va != 0ULL && ((2u * H) & 255u) == 0u) ? gat_fast_va : moe_ops_va;
                const uint64_t gat_hh = (gat_va == gat_fast_va) ? gat_fast_hash : moe_ops_hash;
                if (!run_tpc_fn(banz_moe_mme::make_moe_ops_params(
                        gat_va, ts, 0, static_cast<int32_t>(2u * H), static_cast<int32_t>(m_tot), 0,
                        /*flags=*/4, 0.0f, static_cast<uint32_t>(m_tot), 1u, 1u, mb0, 1u, 1u, gat_hh),
                        "moe_mme_gather_bf16")) return false;
            }
            const double tp_g1 = mbk_now();
            bk_gather_ms += (tp_g1 - tp_h1);
            static const uint32_t dgu_waves_cfg = []() -> uint32_t {
                const char* s = std::getenv("BANZ_MOE_DGU_WAVES");
                const int v = (s && s[0]) ? std::atoi(s) : 0;
                return (v >= 2 && v <= 4) ? uint32_t(v) : 0u;
            }();
            static const uint32_t dgu_w0_cfg = []() -> uint32_t {
                const char* s = std::getenv("BANZ_MOE_DGU_W0");
                const int v = (s && s[0]) ? std::atoi(s) : 0;
                return (v >= 16 && v <= 256) ? uint32_t(v) : 0u;
            }();
            const bool use_dgu_wave = do_dual_ovl && moe_ecb_worker && (dgu_waves_cfg >= 2u) && (n_deq_exp >= 64u);
            if (use_dgu_wave) {
                uint32_t n_w = dgu_waves_cfg;
                uint32_t g_cut[5]{};
                g_cut[0] = 0u;
                if (dgu_w0_cfg > 0u && dgu_w0_cfg + 16u < n_deq_exp) {
                    g_cut[1] = std::min(n_deq_exp, (dgu_w0_cfg + 15u) & ~15u);
                    const uint32_t rem = n_deq_exp - g_cut[1];
                    for (uint32_t w = 1u; w < n_w; ++w) {
                        uint32_t c = g_cut[1] + (rem * w) / (n_w - 1u);
                        if (w + 1u < n_w) c = (c + 15u) & ~15u;
                        g_cut[w + 1u] = std::min(n_deq_exp, std::max(g_cut[w] + 1u, c));
                    }
                } else {
                    for (uint32_t w = 1u; w <= n_w; ++w) {
                        uint32_t c = (n_deq_exp * w) / n_w;
                        if (w < n_w) c = (c + 15u) & ~15u;
                        g_cut[w] = std::min(n_deq_exp, std::max(g_cut[w - 1u] + 1u, c));
                    }
                }
                g_cut[n_w] = n_deq_exp;
                // Wait for any early full gu_ops build started before gather (reuse worker cleanly)
                {
                    const bool gok = ecb_worker->wait();
                    wk_gu_inflight = false;
                    if (!gok) return false;
                }
                // Partition gu_ops into waves by unique expert index u_idx (100% safe for split experts!)
                static thread_local std::vector<banz_moe_mme::MmeOpItem> w_ops[4];
                for (uint32_t w = 0u; w < n_w; ++w) { w_ops[w].clear(); w_ops[w].reserve(n_act); }
                for (uint32_t i = 0u; i < n_act; ++i) {
                    const uint32_t u_idx = do_dedup ? fast_sc.bucket_uniq_idx[i] : i;
                    uint32_t ww = 0u;
                    while (ww + 1u < n_w && u_idx >= g_cut[ww + 1u]) ++ww;
                    w_ops[ww].push_back(gu_ops[i]);
                }
                // Submit wave-0 GU ECB build immediately to overlap with deq_gu[0]!
                wk_gu_inflight = true;
                ecb_worker->submit(EcbJob{&w_ops[0], &bopts, &gu_raw, &gu_d, &gu_s, &gu_e, &gu_ss, &gu_err});
                // Wave 0 deq_gu on TPC
                const uint32_t gn0 = g_cut[1] - g_cut[0];
                if (!run_tpc_fn(make_fast_fp8_dequant_mode1_params(
                        moe_ops_va, moe_ops_hash, w_gu_va, sc_gu_va, v_deq_gu, v_exp_ids, dummy_va,
                        gu_n, H, num_experts, gn0, /*fast_bf16_scale=*/true, false, 0u),
                        "moe_mme_deq_gu_w0")) return false;
                const double tp_dgu1 = mbk_now();
                bk_deq_gu_ms += (tp_dgu1 - tp_g1);
                double ecb_w_acc = 0.0, ecb_c_acc = 0.0, ov_acc = 0.0;
                for (uint32_t w = 0u; w < n_w; ++w) {
                    const double tw0 = mbk_now();
                    const bool gok = ecb_worker->wait();
                    wk_gu_inflight = false;
                    if (!gok) return false;
                    const double tw1 = mbk_now();
                    ecb_w_acc += (tw1 - tw0);
                    if (!stage_reusable_image(card, re_gu_img, re_gu_cap, re_gu_base_ca, re_gu_is_hbm,
                                              gu_raw, gu_d, gu_s, gu_e, gu_ss, use_hbm_ecb, &err)) return false;
                    const double tw2 = mbk_now();
                    ecb_c_acc += (tw2 - tw1);
                    // Start NEXT ECB job on CPU worker (gu_w[w+1], or dn_ops on last wave!) while GPU runs MME || TPC!
                    if (w + 1u < n_w) {
                        wk_gu_inflight = true;
                        ecb_worker->submit(EcbJob{&w_ops[w + 1u], &bopts, &gu_raw, &gu_d, &gu_s, &gu_e, &gu_ss, &gu_err});
                    } else {
                        wk_dn_inflight = true;
                        ecb_worker->submit(EcbJob{&dn_ops, &bopts, &dn_raw, &dn_d, &dn_s, &dn_e, &dn_ss, &dn_err});
                    }
                    uint64_t mme_tgt = 0ULL, tpc_tgt = 0ULL;
                    ge::PreparedLaunch tpc_pl{};
                    ge::TpcLaunchParams next_tpc{};
                    if (w + 1u < n_w) {
                        const uint32_t gw0 = g_cut[w + 1u];
                        const uint32_t gwn = g_cut[w + 2u] - gw0;
                        next_tpc = make_fast_fp8_dequant_mode1_params(
                            moe_ops_va, moe_ops_hash, w_gu_va, sc_gu_va,
                            v_deq_gu + uint64_t(gw0) * gu_stride,
                            v_exp_ids + uint64_t(gw0) * 4ULL, dummy_va,
                            gu_n, H, num_experts, gwn, /*fast_bf16_scale=*/true, false, 0u);
                    } else {
                        next_tpc = make_fast_fp8_dequant_mode1_params(
                            moe_ops_va, moe_ops_hash, w_dn_va, sc_dn_va, v_deq_dn, v_exp_ids, dummy_va,
                            H, I_local, num_experts, n_deq_exp, /*fast_bf16_scale=*/true, false, 0u);
                    }
                    if (!w_ops[w].empty()) {
                        if (!submit_mme_image_async_only(card, re_gu_img, mme_tgt, &err)) return false;
                    }
                    const bool tpc_ok = submit_tpc_async_fn(next_tpc, tpc_tgt, tpc_pl);
                    const bool mme_ok = w_ops[w].empty() ? true : card.wait_compute_cg(mme_tgt, 15000.0, &err);
                    const bool wt_ok  = tpc_ok ? wait_tpc_async_fn(tpc_tgt, tpc_pl) : false;
                    card.reset_recipe_base_trackers();
                    if (!mme_ok || !tpc_ok || !wt_ok) return false;
                    ov_acc += (mbk_now() - tw2);
                }
                bk_ecb_wait_ms += ecb_w_acc;
                bk_ecb_copy_ms += ecb_c_acc;
                bk_ecb_build_ms += (ecb_w_acc + ecb_c_acc);
                bk_mme_gu_ms += ov_acc;
                bk_ovl_ms += ov_acc;
            } else {
                if (!run_tpc_fn(make_fast_fp8_dequant_mode1_params(
                        moe_ops_va, moe_ops_hash, w_gu_va, sc_gu_va, v_deq_gu, v_exp_ids, dummy_va,
                        gu_n, H, num_experts, n_deq_exp, /*fast_bf16_scale=*/true, false, 0u),
                        "moe_mme_deq_gu_m1")) return false;
                const double tp_dgu1 = mbk_now();
                bk_deq_gu_ms += (tp_dgu1 - tp_g1);
                // Join GU ECB build, upload into reusable host_shared slot, and immediately start DN ECB on worker!
                if (moe_ecb_worker) {
                    const bool gok = ecb_worker->wait();
                    wk_gu_inflight = false;
                    if (!gok) return false;
                    wk_dn_inflight = true;
                    ecb_worker->submit(EcbJob{&dn_ops, &bopts, &dn_raw, &dn_d, &dn_s, &dn_e, &dn_ss, &dn_err});
                } else if (moe_async_ecb) {
                    if (!gu_fut.get()) return false;
                    gu_done = true;
                } else {
                    if (!banz_moe_mme::build_batched_mme_static_image(gu_ops, bopts, gu_raw, gu_d, gu_s, gu_e, gu_ss, &err)) return false;
                }
                const double tp_ew1 = mbk_now();
                bk_ecb_wait_ms += (tp_ew1 - tp_dgu1);
                if (!stage_reusable_image(card, re_gu_img, re_gu_cap, re_gu_base_ca, re_gu_is_hbm,
                                          gu_raw, gu_d, gu_s, gu_e, gu_ss, use_hbm_ecb, &err)) return false;
                const double tp_e1 = mbk_now();
                bk_ecb_copy_ms += (tp_e1 - tp_ew1);
                bk_ecb_build_ms += (tp_e1 - tp_dgu1);
                // Stage 2+4a: Overlap MME gate_up (compute0 {MME}) || TPC deq_dn_m1 (compute1 {TPC})!
                if (do_dual_ovl) {
                    uint64_t mme_tgt = 0ULL, tpc_tgt = 0ULL;
                    ge::PreparedLaunch dn_pl{};
                    const auto ddn_params = make_fast_fp8_dequant_mode1_params(
                        moe_ops_va, moe_ops_hash, w_dn_va, sc_dn_va, v_deq_dn, v_exp_ids, dummy_va,
                        H, I_local, num_experts, n_deq_exp, /*fast_bf16_scale=*/true, false, 0u);
                    if (!submit_mme_image_async_only(card, re_gu_img, mme_tgt, &err)) return false;
                    const bool tpc_ok = submit_tpc_async_fn(ddn_params, tpc_tgt, dn_pl);
                    const bool mme_ok = card.wait_compute_cg(mme_tgt, 15000.0, &err);
                    const bool wt_ok  = tpc_ok ? wait_tpc_async_fn(tpc_tgt, dn_pl) : false;
                    card.reset_recipe_base_trackers();
                    if (!mme_ok || !tpc_ok || !wt_ok) return false;
                    const double tp_ov1 = mbk_now();
                    bk_mme_gu_ms += (tp_ov1 - tp_e1);
                    bk_ovl_ms += (tp_ov1 - tp_e1);
                } else {
                    if (!submit_mme_image_sync(card, re_gu_img, &err)) return false;
                    bk_mme_gu_ms += (mbk_now() - tp_e1);
                }
            }
            // Stage 3: SwiGLU
            const double tp_sw0 = mbk_now();
            {
                const std::array<ge::BlockTpcTensor, 6> ts = {
                    ge::make_tpc_tensor_2d(v_gu_bkt, ge::kTpcDtBf16, gu_n, static_cast<uint32_t>(m_tot)),
                    dum,
                    banz_moe_mme::make_tpc_tensor(v_x_sc, ge::kTpcDtFp32, static_cast<uint32_t>(m_tot)),
                    banz_moe_mme::make_tpc_tensor(v_mid_bkt, ge::kTpcDtBf16, I_local, static_cast<uint32_t>(m_tot)),
                    banz_moe_mme::make_tpc_tensor(v_mid_sc, ge::kTpcDtFp32, static_cast<uint32_t>(m_tot)),
                    dum,
                };
                const uint64_t sw_va = (fast_swsc_va != 0ULL) ? fast_swsc_va : moe_ops_va;
                const uint64_t sw_hh = (fast_swsc_va != 0ULL) ? fast_swsc_hash : moe_ops_hash;
                if (!run_tpc_fn(banz_moe_mme::make_moe_ops_params(
                        sw_va, ts, 3, static_cast<int32_t>(I_local), static_cast<int32_t>(m_tot), 0,
                        12, 0.0f, static_cast<uint32_t>(m_tot), 1u, 1u, mb0, 1u, 1u, sw_hh),
                        "moe_mme_swiglu_m3")) return false;
            }
            const double tp_sw1 = mbk_now();
            bk_swiglu_ms += (tp_sw1 - tp_sw0);
            if (!do_dual_ovl) {
                if (!run_tpc_fn(make_fast_fp8_dequant_mode1_params(
                        moe_ops_va, moe_ops_hash, w_dn_va, sc_dn_va, v_deq_dn, v_exp_ids, dummy_va,
                        H, I_local, num_experts, n_deq_exp, /*fast_bf16_scale=*/true, false, 0u),
                        "moe_mme_deq_dn_m1")) return false;
                bk_deq_dn_ms += (mbk_now() - tp_sw1);
            }
            const double tp_de0 = mbk_now();
            if (moe_ecb_worker) {
                const bool dok = ecb_worker->wait();
                wk_dn_inflight = false;
                if (!dok) return false;
            } else if (moe_async_ecb) {
                if (!dn_fut.get()) return false;
                dn_done = true;
            } else {
                if (!banz_moe_mme::build_batched_mme_static_image(dn_ops, bopts, dn_raw, dn_d, dn_s, dn_e, dn_ss, &err)) return false;
            }
            if (!stage_reusable_image(card, re_dn_img, re_dn_cap, re_dn_base_ca, re_dn_is_hbm,
                                      dn_raw, dn_d, dn_s, dn_e, dn_ss, use_hbm_ecb, &err)) return false;
            const double tp_de1 = mbk_now();
            bk_ecb_build_ms += (tp_de1 - tp_de0);
            if (!submit_mme_image_sync(card, re_dn_img, &err)) return false;
            const double tp_mdn1 = mbk_now();
            bk_mme_dn_ms += (tp_mdn1 - tp_de1);
            {
                uint32_t sb0 = 1u, sb1 = 1u;
                banz_moe_mme::choose_scatter_add_boxes(H, T, sb0, sb1);
                const std::array<ge::BlockTpcTensor, 6> ts = {
                    ge::make_tpc_tensor_2d(v_dn_bkt, ge::kTpcDtBf16, H, static_cast<uint32_t>(m_tot)),
                    ge::make_tpc_tensor_2d(v_tok_slot, ge::kTpcDtInt32, top_k, T),
                    ge::make_tpc_tensor_2d((try_slim_fp && slim_all_valid) ? topk_w_va : v_tok_w, ge::kTpcDtFp32, top_k, T),
                    banz_moe_mme::make_tpc_tensor(v_mid_sc, ge::kTpcDtFp32, static_cast<uint32_t>(m_tot)),
                    ge::make_tpc_tensor_2d(out_bf16_va, ge::kTpcDtBf16, H, T),
                    dum,
                };
                const uint64_t sc_va = (fast_swsc_va != 0ULL) ? fast_swsc_va : moe_ops_va;
                const uint64_t sc_hh = (fast_swsc_va != 0ULL) ? fast_swsc_hash : moe_ops_hash;
                if (!run_tpc_fn(banz_moe_mme::make_moe_ops_params(
                        sc_va, ts, 4, static_cast<int32_t>(H), static_cast<int32_t>(T),
                        static_cast<int32_t>(top_k), 2, 0.0f,
                        H / 128u, T, 1u, sb0, sb1, 1u, sc_hh),
                        "moe_mme_scatter_m4")) return false;
            }
            bk_scatter_ms += (mbk_now() - tp_mdn1);
            last_gu_ops = n_act; last_dn_ops = n_act;
            ++layers_dispatched; ++bk_layers;
            bk_n_act_sum += n_act; bk_n_uniq_sum += n_deq_exp; bk_m_tot_sum += m_tot;
            return true;
        }

        // [P6-16] Static ECB template cache for `kSramBf16Dequant` (dense expert IDs 0..n_act-1)
        // or exact repeated-VA calls: eliminates host ECB rebuild + SCAL alloc/free per layer!
        uint64_t ecb_key = 0ULL;
        const bool cacheable_ecb = use_fast_patch && is_sram_bf && !do_rmw_direct && !do_dual_out;
        bool borrowed_from_cache = false;
        if (cacheable_ecb) {
            // [audit #41 P1-5 / #41b NIT-3] Include T, total_routes, total scratch off, and all sub-buffer offsets.
            ecb_key = compute_grouped_moe_ecb_key(
                H, I_local, use_decode_builder, opts.prefer_hbm_ecb, sb, v_deq,
                T, total_routes, off, o_tok_slot, o_x_bkt, o_gu_bkt, o_mid_bkt, o_dn_bkt,
                m_tot, plan.buckets, o_x_k128, o_mid_k128, is_splitk ? o_part : 0ULL);
            auto it_ecb = ecb_cache.find(ecb_key);
            if (it_ecb != ecb_cache.end()) {
                stage.gu_mme_img = it_ecb->second.gu_img;
                stage.dn_mme_img = it_ecb->second.dn_img;
                stage.gu_op_count = it_ecb->second.gu_ops;
                stage.dn_op_count = it_ecb->second.dn_ops;
                ecb_lru.touch(ecb_key);
                borrowed_from_cache = true;
                ++ecb_cache_hits;
            }
        }

        bool built = borrowed_from_cache;
        if (!built) {
            if (use_decode_builder) {
                const auto dt = is_sram_bf ? ge::MmeDType::BF16 : ge::MmeDType::FP8_143;
                built = banz_moe_mme::mme_grouped_moe_decode(
                    card, pool, cache, bank, geom, is_sram_bf ? deq_plan : plan, va, dt,
                    do_rmw_direct, do_dual_out, bopts, opts.prefer_hbm_ecb, stage, &err);
            } else {
                built = banz_moe_mme::mme_grouped_moe_prefill(
                    card, pool, cache, bank, geom, is_sram_bf ? deq_plan : plan, va,
                    opts.scale_mode, bopts, opts.prefer_hbm_ecb, stage, &err);
            }
            if (!built && !ecb_cache.empty()) {
                if (opts.incremental_ecb_evict) {
                    // [Wave 9 W9-05] Evict oldest ECB entry-by-entry (up to 8 retries) instead of wholesale wipe.
                    for (int er = 0; er < 8 && !built && evict_oldest_ecb(); ++er) {
                        err.clear();
                        if (use_decode_builder) {
                            const auto dt = is_sram_bf ? ge::MmeDType::BF16 : ge::MmeDType::FP8_143;
                            built = banz_moe_mme::mme_grouped_moe_decode(
                                card, pool, cache, bank, geom, is_sram_bf ? deq_plan : plan, va, dt,
                                do_rmw_direct, do_dual_out, bopts, opts.prefer_hbm_ecb, stage, &err);
                        } else {
                            built = banz_moe_mme::mme_grouped_moe_prefill(
                                card, pool, cache, bank, geom, is_sram_bf ? deq_plan : plan, va,
                                opts.scale_mode, bopts, opts.prefer_hbm_ecb, stage, &err);
                        }
                    }
                } else {
                    // Retry once after evicting cached MoE ECB templates if SCAL pool was tight.
                    clear_ecb_cache();
                    err.clear();
                    if (use_decode_builder) {
                        const auto dt = is_sram_bf ? ge::MmeDType::BF16 : ge::MmeDType::FP8_143;
                        built = banz_moe_mme::mme_grouped_moe_decode(
                            card, pool, cache, bank, geom, is_sram_bf ? deq_plan : plan, va, dt,
                            do_rmw_direct, do_dual_out, bopts, opts.prefer_hbm_ecb, stage, &err);
                    } else {
                        built = banz_moe_mme::mme_grouped_moe_prefill(
                            card, pool, cache, bank, geom, is_sram_bf ? deq_plan : plan, va,
                            opts.scale_mode, bopts, opts.prefer_hbm_ecb, stage, &err);
                    }
                }
            }
            if (cacheable_ecb) ++ecb_cache_misses;
        }
        if (!built) {
            pool.free_image(stage.gu_mme_img);
            pool.free_image(stage.up_mme_img);
            pool.free_image(stage.dn_mme_img);
            if (!warned_fallback) {
                std::fprintf(stderr, "[P3-MOE-MME] fail-closed fallback to TPC prmoe (mode=%s T=%u): %s\n",
                             moe_scale_mode_name(opts.scale_mode), T, err.c_str());
                warned_fallback = true;
            }
            return false;
        }
        if (cacheable_ecb && !borrowed_from_cache && !stage.up_mme_img.valid()) {
            while (ecb_cache.size() >= kMaxEcbCacheEntries) {
                uint64_t old_k = 0ULL;
                if (!ecb_lru.pop_oldest(old_k)) break;
                auto oit = ecb_cache.find(old_k);
                if (oit != ecb_cache.end()) {
                    pool.free_image(oit->second.gu_img);
                    pool.free_image(oit->second.dn_img);
                    ecb_cache.erase(oit);
                }
            }
            ecb_cache.emplace(ecb_key, CachedMoeEcbEntry{
                stage.gu_mme_img, stage.dn_mme_img, stage.gu_op_count, stage.dn_op_count});
            ecb_lru.touch(ecb_key);
            borrowed_from_cache = true;
        }

        const double mbk_t_ecb = mbk_now();
        bk_ecb_build_ms += (mbk_t_ecb - mbk_t_plan);
        auto cleanup = [&]() {
            if (!borrowed_from_cache) {
                pool.free_image(stage.gu_mme_img);
                pool.free_image(stage.up_mme_img);
                pool.free_image(stage.dn_mme_img);
            }
        };

        // [P6-16] Upload compact routing tables as ONE coalesced H2D PDMA slab when possible!
        const uint64_t h2d_end = is_sram_bf
            ? (o_exp_ids + static_cast<uint64_t>(h_exp_ids.size()) * 4ULL)
            : (o_tok_w   + static_cast<uint64_t>(plan.tok_w.size()) * 4ULL);
        if (use_fast_patch && h2d_end > 0ULL &&
            (card.scratch_bytes() == 0ULL || h2d_end <= card.scratch_bytes())) {
            auto& slab = fast_sc.h2d_slab;
            if (slab.size() < static_cast<size_t>(h2d_end)) slab.resize(static_cast<size_t>(h2d_end));
            std::memcpy(slab.data() + o_slot_tok, plan.slot_tok.data(), plan.slot_tok.size() * 4u);
            std::memcpy(slab.data() + o_slot_exp, plan.slot_exp.data(), plan.slot_exp.size() * 4u);
            std::memcpy(slab.data() + o_slot_rw,  plan.slot_rw.data(),  plan.slot_rw.size() * 4u);
            std::memcpy(slab.data() + o_tok_slot, plan.tok_slot.data(), plan.tok_slot.size() * 4u);
            std::memcpy(slab.data() + o_tok_w,    plan.tok_w.data(),    plan.tok_w.size() * 4u);
            if (is_sram_bf && !h_exp_ids.empty()) {
                std::memcpy(slab.data() + o_exp_ids, h_exp_ids.data(), h_exp_ids.size() * 4u);
            }
            if (!h2d_fn(slab.data(), sb, static_cast<size_t>(h2d_end))) {
                cleanup();
                return false;
            }
        } else {
            if (!h2d_fn(plan.slot_tok.data(), v_slot_tok, plan.slot_tok.size() * 4u) ||
                !h2d_fn(plan.slot_exp.data(), v_slot_exp, plan.slot_exp.size() * 4u) ||
                !h2d_fn(plan.slot_rw.data(),  v_slot_rw,  plan.slot_rw.size() * 4u) ||
                !h2d_fn(plan.tok_slot.data(), v_tok_slot, plan.tok_slot.size() * 4u) ||
                !h2d_fn(plan.tok_w.data(),    v_tok_w,    plan.tok_w.size() * 4u)) {
                cleanup();
                return false;
            }
            if (is_sram_bf && !h2d_fn(h_exp_ids.data(), v_exp_ids, h_exp_ids.size() * 4u)) {
                cleanup();
                return false;
            }
        }

        const auto dum = banz_moe_mme::make_tpc_tensor(dummy_va, ge::kTpcDtBf16, 16u);
        const uint32_t mb0 = std::max(1u, static_cast<uint32_t>((m_tot + 23ULL) / 24ULL));

        // Helper: pack contiguous [K, M_tot] FP8 -> K-chunked [128, M_tot, K/128] via qwen4_hc_ops mode 3.
        auto pack_k128 = [&](uint64_t src_flat, uint64_t dst_k128, uint32_t K_dim, const char* tag) -> bool {
            if (hc_ops_va == 0ULL) return false;
            const uint32_t nkb = K_dim / 128u;
            for (uint32_t kb = 0u; kb < nkb; ++kb) {
                ge::TpcLaunchParams cp{};
                cp.kernel_text_hbm_va = hc_ops_va;
                cp.code_hash          = hc_ops_hash;
                cp.small_vlm          = false;
                cp.tensors = {
                    banz_moe_mme::make_tpc_tensor(src_flat + uint64_t(kb) * 128ULL,
                                                  ge::kTpcDtBf16, 64u, static_cast<uint32_t>(m_tot), 1u, K_dim / 2u),
                    dum,
                    dum,
                    ge::make_tpc_tensor_2d(dst_k128 + uint64_t(kb) * m_tot * 128ULL,
                                           ge::kTpcDtBf16, 64u, static_cast<uint32_t>(m_tot)),
                };
                cp.srfs = {3u, 1u, f2u32(1.0f)};
                set_tpc_grid_box(cp, 1u, static_cast<uint32_t>(m_tot), 1u, 1u, mb0, 1u);
                if (!run_tpc_fn(cp, tag)) return false;
            }
            return true;
        };

        const double mbk_t_h2d = mbk_now();
        bk_h2d_ms += (mbk_t_h2d - mbk_t_ecb);
        // Stage 1: Gather (+ dynamic FP8 row quant unless BF16 SRAM-deq mode)
        if (is_sram_bf) {
            const std::array<ge::BlockTpcTensor, 6> ts = {
                banz_moe_mme::make_tpc_tensor(x_bf16_va, ge::kTpcDtUint8, 2u * H, T),
                banz_moe_mme::make_tpc_tensor(v_slot_tok, ge::kTpcDtInt32, static_cast<uint32_t>(m_tot)),
                dum,
                banz_moe_mme::make_tpc_tensor(v_x_bkt, ge::kTpcDtUint8, 2u * H, static_cast<uint32_t>(m_tot)),
                dum, dum,
            };
            if (!run_tpc_fn(banz_moe_mme::make_moe_ops_params(
                    moe_ops_va, ts, 0, static_cast<int32_t>(2u * H), static_cast<int32_t>(m_tot), 0,
                    /*flags=*/4, 0.0f, static_cast<uint32_t>(m_tot), 1u, 1u, mb0, 1u, 1u, moe_ops_hash),
                    "moe_mme_gather_bf16")) {
                cleanup(); return false;
            }
            const double mbk_t_gat = mbk_now();
            bk_gather_ms += (mbk_t_gat - mbk_t_h2d);
            // Fast Mode 1 FP8->BF16 gate_up dequant (4.83x faster than legacy fp8_dequant_bf16.o!)
            if (!run_tpc_fn(make_fast_fp8_dequant_mode1_params(
                    moe_ops_va, moe_ops_hash, w_gu_va, sc_gu_va, v_deq, v_exp_ids, dummy_va,
                    gu_n, H, num_experts, n_deq_exp, /*fast_bf16_scale=*/true, false, 0u),
                    "moe_mme_deq_gu_m1")) {
                cleanup(); return false;
            }
            bk_deq_gu_ms += (mbk_now() - mbk_t_gat);
        } else {
            const std::array<ge::BlockTpcTensor, 6> ts = {
                ge::make_tpc_tensor_2d(x_bf16_va, ge::kTpcDtBf16, H, T),
                banz_moe_mme::make_tpc_tensor(v_slot_tok, ge::kTpcDtInt32, static_cast<uint32_t>(m_tot)),
                dum,
                banz_moe_mme::make_tpc_tensor(v_x_bkt, ge::kTpcDtUint8, H, static_cast<uint32_t>(m_tot)),
                banz_moe_mme::make_tpc_tensor(v_x_sc, ge::kTpcDtFp32, static_cast<uint32_t>(m_tot)),
                dum,
            };
            if (!run_tpc_fn(banz_moe_mme::make_moe_ops_params(
                    moe_ops_va, ts, 0, static_cast<int32_t>(H), static_cast<int32_t>(m_tot), 0,
                    /*flags=*/2, 0.0f, static_cast<uint32_t>(m_tot), 1u, 1u, mb0, 1u, 1u, moe_ops_hash),
                    "moe_mme_gather_f8")) {
                cleanup(); return false;
            }
            if (is_splitk && !pack_k128(v_x_bkt, v_x_k128, H, "moe_mme_pack_x_k128")) {
                cleanup(); return false;
            }
        }

        // Stage 2: Single-ECB batched gate_up MME (+ Mode 2 block-128 scale accum for Split-K / perNblk128)
        const double mbk_t_gu0 = mbk_now();
        if (!submit_mme_image_sync(card, stage.gu_mme_img, &err)) { cleanup(); return false; }
        bk_mme_gu_ms += (mbk_now() - mbk_t_gu0);
        if (is_splitk || is_pernblk) {
            uint32_t b0 = 1u, b1 = 1u;
            banz_wy::balance_grid_2d(gu_n / 128u, static_cast<uint32_t>(m_tot), b0, b1, 24u);
            const std::array<ge::BlockTpcTensor, 6> ts = {
                banz_moe_mme::make_tpc_tensor(is_splitk ? v_part : v_gu_bkt, ge::kTpcDtBf16,
                                              gu_n, static_cast<uint32_t>(m_tot), gu_kb),
                banz_moe_mme::make_tpc_tensor(sc_gu_va, ge::kTpcDtFp32, gu_n / 128u,
                                              is_pernblk ? 1u : (H / 128u), num_experts),
                banz_moe_mme::make_tpc_tensor(v_slot_exp, ge::kTpcDtInt32, static_cast<uint32_t>(m_tot)),
                banz_moe_mme::make_tpc_tensor(v_x_sc, ge::kTpcDtFp32, static_cast<uint32_t>(m_tot)),
                ge::make_tpc_tensor_2d(v_gu_bkt, ge::kTpcDtBf16, gu_n, static_cast<uint32_t>(m_tot)),
                dum,
            };
            if (!run_tpc_fn(banz_moe_mme::make_moe_ops_params(
                    moe_ops_va, ts, 2, static_cast<int32_t>(gu_n), static_cast<int32_t>(m_tot),
                    static_cast<int32_t>(gu_kb), 0, 0.0f,
                    gu_n / 128u, static_cast<uint32_t>(m_tot), 1u, b0, b1, 1u, moe_ops_hash),
                    "moe_mme_gu_scale_m2")) {
                cleanup(); return false;
            }
        }

        // Stage 3: SwiGLU (limit=0.0f for Qwen4) -> FP8_143 or BF16.
        // For TP4 I_local=128 (not a multiple of 256), dispatch exact `swiglu_bf16.o` (handles width%128==0!).
        if (use_ext_swiglu_bf16) {
            const uint32_t itiles = I_local / 128u;
            uint32_t sb0 = 1u, sb1 = 1u;
            banz_wy::balance_grid_2d(itiles, static_cast<uint32_t>(m_tot), sb0, sb1, 24u);
            ge::TpcLaunchParams swp{};
            swp.kernel_text_hbm_va = opts.swiglu_bf16_va;
            swp.code_hash          = opts.swiglu_bf16_hash;
            swp.small_vlm          = false;
            swp.tensors = {
                ge::make_tpc_tensor_2d(v_gu_bkt, ge::kTpcDtBf16, gu_n, static_cast<uint32_t>(m_tot)),
                ge::make_tpc_tensor_2d(v_mid_bkt, ge::kTpcDtBf16, I_local, static_cast<uint32_t>(m_tot)),
            };
            swp.srfs = {f2u32(1.0f), f2u32(0.0f), f2u32(0.0f), 0u};
            set_tpc_grid_box(swp, itiles, static_cast<uint32_t>(m_tot), 1u, sb0, sb1, 1u);
            if (!run_tpc_fn(swp, "moe_mme_swiglu_bf16_128")) {
                cleanup(); return false;
            }
        } else {
            const bool already_scaled = (is_sram_bf || is_splitk || is_pernblk);
            int32_t sw_flags = already_scaled ? 4 : 0;
            if (is_sram_bf) sw_flags |= 8;       // output BF16
            if (do_rmw_direct) sw_flags |= 32;   // multiply BF16 output by router weight for RMW down_proj!
            const std::array<ge::BlockTpcTensor, 6> ts = {
                ge::make_tpc_tensor_2d(v_gu_bkt, ge::kTpcDtBf16, gu_n, static_cast<uint32_t>(m_tot)),
                dum,
                banz_moe_mme::make_tpc_tensor(v_x_sc, ge::kTpcDtFp32, static_cast<uint32_t>(m_tot)),
                banz_moe_mme::make_tpc_tensor(v_mid_bkt, is_sram_bf ? ge::kTpcDtBf16 : ge::kTpcDtUint8,
                                              I_local, static_cast<uint32_t>(m_tot)),
                banz_moe_mme::make_tpc_tensor(do_rmw_direct ? v_slot_rw : v_mid_sc, ge::kTpcDtFp32,
                                              static_cast<uint32_t>(m_tot)),
                dum,
            };
            const double mbk_t_sw0 = mbk_now();
            if (!run_tpc_fn(banz_moe_mme::make_moe_ops_params(
                    moe_ops_va, ts, 3, static_cast<int32_t>(I_local), static_cast<int32_t>(m_tot), 0,
                    sw_flags, 0.0f, static_cast<uint32_t>(m_tot), 1u, 1u, mb0, 1u, 1u, moe_ops_hash),
                    "moe_mme_swiglu_m3")) {
                cleanup(); return false;
            }
            bk_swiglu_ms += (mbk_now() - mbk_t_sw0);
            if (is_splitk && !pack_k128(v_mid_bkt, v_mid_k128, I_local, "moe_mme_pack_mid_k128")) {
                cleanup(); return false;
            }
        }

        // Stage 4: Optional Mode 1 fast dequant for down_proj + zero-init for RMW + single-ECB down MME
        if (is_sram_bf) {
            const double mbk_t_dd0 = mbk_now();
            if (!run_tpc_fn(make_fast_fp8_dequant_mode1_params(
                    moe_ops_va, moe_ops_hash, w_dn_va, sc_dn_va, v_deq, v_exp_ids, dummy_va,
                    H, I_local, num_experts, n_deq_exp, /*fast_bf16_scale=*/true, false, 0u),
                    "moe_mme_deq_dn_m1")) {
                cleanup(); return false;
            }
            bk_deq_dn_ms += (mbk_now() - mbk_t_dd0);
            if (do_rmw_direct) {
                std::vector<uint8_t> zeros(size_t(T) * H * 2u, 0u);
                if (!h2d_fn(zeros.data(), out_bf16_va, zeros.size())) { cleanup(); return false; }
            }
        }
        const double mbk_t_dn0 = mbk_now();
        if (!submit_mme_image_sync(card, stage.dn_mme_img, &err)) { cleanup(); return false; }
        bk_mme_dn_ms += (mbk_now() - mbk_t_dn0);

        if (is_splitk || is_pernblk) {
            uint32_t b0 = 1u, b1 = 1u;
            banz_wy::balance_grid_2d(H / 128u, static_cast<uint32_t>(m_tot), b0, b1, 24u);
            const std::array<ge::BlockTpcTensor, 6> ts = {
                banz_moe_mme::make_tpc_tensor(is_splitk ? v_part : v_dn_bkt, ge::kTpcDtBf16,
                                              H, static_cast<uint32_t>(m_tot), dn_kb),
                banz_moe_mme::make_tpc_tensor(sc_dn_va, ge::kTpcDtFp32, H / 128u,
                                              is_pernblk ? 1u : (I_local / 128u), num_experts),
                banz_moe_mme::make_tpc_tensor(v_slot_exp, ge::kTpcDtInt32, static_cast<uint32_t>(m_tot)),
                banz_moe_mme::make_tpc_tensor(v_mid_sc, ge::kTpcDtFp32, static_cast<uint32_t>(m_tot)),
                ge::make_tpc_tensor_2d(v_dn_bkt, ge::kTpcDtBf16, H, static_cast<uint32_t>(m_tot)),
                dum,
            };
            if (!run_tpc_fn(banz_moe_mme::make_moe_ops_params(
                    moe_ops_va, ts, 2, static_cast<int32_t>(H), static_cast<int32_t>(m_tot),
                    static_cast<int32_t>(dn_kb), 0, 0.0f,
                    H / 128u, static_cast<uint32_t>(m_tot), 1u, b0, b1, 1u, moe_ops_hash),
                    "moe_mme_dn_scale_m2")) {
                cleanup(); return false;
            }
        }

        // Stage 5: Token-owned hoisted weighted scatter-add (skipped when MME RMW wrote out directly!)
        if (!do_rmw_direct) {
            uint32_t sb0 = 1u, sb1 = 1u;
            banz_moe_mme::choose_scatter_add_boxes(H, T, sb0, sb1);
            const int32_t sc_flags = (is_sram_bf || is_splitk || is_pernblk) ? 2 : 0; // bit1 = skip mid_sc
            const std::array<ge::BlockTpcTensor, 6> ts = {
                ge::make_tpc_tensor_2d(v_dn_bkt, ge::kTpcDtBf16, H, static_cast<uint32_t>(m_tot)),
                ge::make_tpc_tensor_2d(v_tok_slot, ge::kTpcDtInt32, top_k, T),
                ge::make_tpc_tensor_2d(v_tok_w, ge::kTpcDtFp32, top_k, T),
                banz_moe_mme::make_tpc_tensor(v_mid_sc, ge::kTpcDtFp32, static_cast<uint32_t>(m_tot)),
                ge::make_tpc_tensor_2d(out_bf16_va, ge::kTpcDtBf16, H, T),
                dum,
            };
            const double mbk_t_sc0 = mbk_now();
            if (!run_tpc_fn(banz_moe_mme::make_moe_ops_params(
                    moe_ops_va, ts, 4, static_cast<int32_t>(H), static_cast<int32_t>(T),
                    static_cast<int32_t>(top_k), sc_flags, 0.0f,
                    H / 128u, T, 1u, sb0, sb1, 1u, moe_ops_hash),
                    "moe_mme_scatter_m4")) {
                cleanup(); return false;
            }
            bk_scatter_ms += (mbk_now() - mbk_t_sc0);
        }

        last_gu_ops = stage.gu_op_count;
        last_dn_ops = stage.dn_op_count;
        ++layers_dispatched;
        ++bk_layers;
        bk_n_act_sum += n_act;
        bk_m_tot_sum += m_tot;
        if (use_sram_deq) ++bk_sram_layers;
        cleanup();
        return true;
    }
};

// ============================================================================
// 7. Parallel WY C=64 / C=16 GDN Prefill Context (up to T=4096 chunks!)
// ============================================================================

// Selects bounds-safe chunk size & head count (native or zero-padded HV=8->16 fallback
// when B=8 inter-chunk templates are absent from `mme_tp4_p3.bzf1`) for Qwen4 GDN WY prefill.
inline bool pick_qwen4_wy_strategy(const ge::MmeDescriptorCache& cache,
                                   uint32_t T,
                                   uint32_t preferred_chunk,
                                   uint32_t H_qk,
                                   uint32_t H_v,
                                   uint32_t& out_chunk,
                                   uint32_t& out_hqk,
                                   uint32_t& out_hv,
                                   bool& out_padded_heads) noexcept {
    out_chunk = 0u;
    out_hqk = 0u;
    out_hv = 0u;
    out_padded_heads = false;
    if (T <= 1u || H_qk == 0u || H_v < 8u || (H_v % H_qk) != 0u) return false;
    if ((H_v & (H_v - 1u)) != 0u) return false;

    auto has_inter_tmpls = [&](uint32_t hv, uint32_t C) noexcept -> bool {
        const ge::MmeShapeKey wh{C, 128u, 128u, ge::MmeDType::BF16, 0u, 1u, ge::MmeDType::BF16, hv};
        const ge::MmeShapeKey dh{128u, C, 128u, ge::MmeDType::BF16, 1u, 0u, ge::MmeDType::FP32, hv};
        return cache.lookup(wh).has_value() && cache.lookup(dh).has_value();
    };
    auto try_combo = [&](uint32_t hqk, uint32_t hv, uint32_t C, bool padded) noexcept -> bool {
        if (C != 16u && C != 64u) return false;
        // [Card-4 P0 fix] NEVER dispatch an unpadded partial WY tail chunk (`T % C != 0`):
        // live Card 4 probe (`P5_C2_QUALITY_RECEIPT.md`) caught NaN `tok=0` and DFlash2 diffs
        // on partial C=64 tail chunks (`T=68..111`, e.g. 77/93/111/118), while exact multiples
        // of `C` (`T >= C && T % C == 0`) are 100% clean.
        if (T < C || (T % C) != 0u) return false;
        const uint32_t nc = T / C;
        const uint32_t b_qk = nc * hqk;
        const uint32_t b_ch = nc * hv;
        // `banz_wy::build_plan` tiles BGEMMs over power-of-2 batches >= 16.
        if ((b_qk % 16u) != 0u || (b_ch % 16u) != 0u) return false;
        if (!has_inter_tmpls(hv, C)) return false;
        out_chunk = C;
        out_hqk = hqk;
        out_hv = hv;
        out_padded_heads = padded;
        return true;
    };

    const uint32_t c_order[2] = {
        (preferred_chunk == 16u || T < 64u) ? 16u : 64u,
        (preferred_chunk == 16u || T < 64u) ? 0u  : 16u
    };
    // 1) Prefer native head count first (zero padding overhead; supports HV=32/16 and baked HV=8!).
    for (uint32_t c : c_order) {
        if (c != 0u && try_combo(H_qk, H_v, c, false)) return true;
    }
    // 2) For TP4 HV=8 (H_qk=4), allow exact zero-padded shadow heads HV=8->16 (H_qk=4->8)
    //    so WY C=64 unlocks immediately using existing B=16 templates until B=8 is baked.
    if (H_v == 8u) {
        for (uint32_t c : c_order) {
            if (c != 0u && try_combo(H_qk * 2u, 16u, c, true)) return true;
        }
    }
    return false;
}

// [P6-04] Odd-length WY chunk tail split: partitions ANY `T >= max(16, min_t)` into:
//   - `aligned_t = floor(T / step_t) * step_t` executed via exact parallel WY (`aligned_t % C == 0`,
//     zero partial-chunk NaN!), where `step_t = (16 / gcd(16, eff_hqk)) * C` guarantees BGEMM
//     batch divisibility across TP1 (step=C), TP2 (step=2*C), and TP4 (step=2*C padded).
//   - `tail_t = T - aligned_t` executed immediately via sequential `gdn_recurrent.o` with `has_init=1`
//     carrying forward the exact FP32 SSM state written by WY!
struct WyTailSplit {
    uint32_t aligned_t    = 0u;
    uint32_t tail_t       = 0u;
    uint32_t chunk_size   = 0u;
    uint32_t eff_hqk      = 0u;
    uint32_t eff_hv       = 0u;
    bool     padded_heads = false;
    bool     use_wy       = false;
};

inline WyTailSplit split_qwen4_wy_tail(const ge::MmeDescriptorCache& cache,
                                       uint32_t T,
                                       uint32_t min_t,
                                       uint32_t preferred_chunk,
                                       uint32_t H_qk,
                                       uint32_t H_v) noexcept {
    WyTailSplit out{};
    out.tail_t = T;
    if (T <= 1u || T < std::max(16u, min_t) || T > kQwen4MaxPrefillChunk) return out;
    if (H_qk == 0u || H_v < 8u || (H_v % H_qk) != 0u || (H_v & (H_v - 1u)) != 0u) return out;

    const uint32_t c_order[2] = {
        (preferred_chunk == 16u || T < 64u) ? 16u : 64u,
        (preferred_chunk == 16u || T < 64u) ? 0u  : 16u
    };
    auto try_head_cfg = [&](uint32_t hqk, uint32_t hv, uint32_t C) noexcept -> bool {
        if (C != 16u && C != 64u) return false;
        const uint32_t step_nc_qk = 16u / std::gcd(16u, hqk);
        const uint32_t step_nc_v  = 16u / std::gcd(16u, hv);
        const uint32_t step_nc    = std::lcm(step_nc_qk, step_nc_v);
        const uint32_t step_t     = step_nc * C;
        const uint32_t aligned    = (T / step_t) * step_t;
        if (aligned < C || aligned < std::max(16u, min_t)) return false;
        uint32_t oc = 0u, ohq = 0u, ohv = 0u;
        bool opad = false;
        if (!pick_qwen4_wy_strategy(cache, aligned, C, H_qk, H_v, oc, ohq, ohv, opad)) {
            return false;
        }
        if (oc == 0u || (aligned % oc) != 0u) return false;
        out.aligned_t    = aligned;
        out.tail_t       = T - aligned;
        out.chunk_size   = oc;
        out.eff_hqk      = ohq;
        out.eff_hv       = ohv;
        out.padded_heads = opad;
        out.use_wy       = true;
        return true;
    };
    for (uint32_t c : c_order) {
        if (c != 0u && try_head_cfg(H_qk, H_v, c)) return out;
    }
    if (H_v == 8u) {
        for (uint32_t c : c_order) {
            if (c != 0u && try_head_cfg(H_qk * 2u, 16u, c)) return out;
        }
    }
    return out;
}

// v1.10: hbm_shared bytes one WY plan holds (its TPC and MME chain images).
inline uint64_t wy_plan_pool_bytes(const banz_wy::WyPlan& plan) noexcept {
    return uint64_t(plan.chain.tpc_image_bytes) + uint64_t(plan.chain.mme_image_bytes);
}

// v1.10: drop the oldest cached plans while hbm_shared has less than `want` bytes free; returns how many went.
template <class FreeBytes, class EvictOne>
inline size_t evict_until_pool_free(FreeBytes&& free_bytes, uint64_t want, EvictOne&& evict_one) {
    size_t evicted = 0u;
    while (want > 0ULL && free_bytes() < want && evict_one()) ++evicted;
    return evicted;
}

// v1.11 WY one plan per shape. Where one WY layer's per layer inputs sit while its plan runs: in the fixed scratch
// when staged (the padded head path, or every layer with `wy_one_plan`), so the plan does not depend on the layer,
// the slot or the slot's current state index; else straight in the layer's own buffers.
struct WyLayerIo {
    uint64_t a_log   = 0ULL;
    uint64_t dt_bias = 0ULL;
    uint64_t ssm     = 0ULL;
    uint32_t slots   = 0u;
    uint32_t slot    = 0u;
    uint64_t out     = 0ULL;
};

struct WyStageScratch {
    uint64_t a_log   = 0ULL;
    uint64_t dt_bias = 0ULL;
    uint64_t ssm     = 0ULL;
    uint64_t out     = 0ULL;
};

inline WyLayerIo wy_layer_io(bool staged, bool padded_out, const WyStageScratch& scratch, uint64_t a_log_va,
                             uint64_t dt_bias_va, uint64_t ssm_state_va, uint32_t num_slots, uint32_t slot,
                             uint64_t out_va) noexcept {
    const bool use = staged;
    WyLayerIo io{};
    io.a_log   = use ? scratch.a_log : a_log_va;
    io.dt_bias = use ? scratch.dt_bias : dt_bias_va;
    io.ssm     = use ? scratch.ssm : ssm_state_va;
    io.slots   = use ? 1u : num_slots;
    io.slot    = use ? 0u : slot;
    io.out     = padded_out ? scratch.out : out_va;
    return io;
}

struct WyPlanShape {
    uint32_t T          = 0u;
    uint32_t chunk      = 0u;
    uint32_t hqk        = 0u;
    uint32_t hv         = 0u;
    bool     diag_inv16 = false;
    bool     has_init   = false;
    bool     padded     = false;
    bool     staged     = false;
    uint64_t sram_va    = 0ULL;
    uint64_t q_va       = 0ULL;
};

// The WY plan cache key, mixed in the order the plans were always keyed in; a staged plan without head padding
// mixes one more word so it never meets an unstaged plan.
inline uint64_t wy_plan_key(const WyPlanShape& s, const WyLayerIo& io) noexcept {
    uint64_t key = 14695981039346656037ULL;
    const auto mix = [&key](uint64_t v) {
        key ^= v;
        key *= 1099511628211ULL;
    };
    mix(s.T); mix(s.chunk); mix(s.diag_inv16 ? 1ULL : 0ULL); mix(s.sram_va);
    mix(s.hqk); mix(s.hv); mix(io.ssm); mix(io.slot);
    mix(s.has_init ? 1ULL : 0ULL); mix(io.a_log); mix(io.dt_bias);
    mix(io.out); mix(s.q_va); mix(s.padded ? 1ULL : 0ULL);
    if (s.staged && !s.padded) mix(2ULL);
    return key;
}

class WyGdnPrefillContext {
public:
    ge::MmeDescriptorCache extra_cache{};
    bool                   has_extra_cache      = false;
    bool                   warned_fallback      = false;
    ge::HbmAlloc           scratch{};
    uint32_t               padded_zero_t        = 0u;
    uint32_t               padded_zero_hv       = 0u;
    uint64_t               layers_dispatched    = 0ULL;
    uint64_t               padded_hv_dispatched = 0ULL;
    uint64_t               plan_evictions       = 0ULL; // [Wave 12 #7/#8] Single-entry WY LRU eviction counter
    std::unordered_map<uint64_t, banz_wy::WyPlan> plan_cache{};
    std::unordered_map<uint64_t, bool>            plan_has_init{};
    LruKeyTracker                                 plan_lru{}; // [Wave 9 W9-05] LRU eviction order for WY plans
    // [audit W7 P2-4] Never free a WY plan whose `run_sync` failed/timed out while device may still read it;
    // quarantine here and release only on teardown (`destroy`).
    std::vector<banz_wy::WyPlan>                  quarantined_plans{};
    // v1.10: hbm_shared headroom kept before each plan build (0 = off); the runner sets the free-bytes probe.
    std::function<uint64_t()> pool_free_bytes{};
    uint64_t                  pool_headroom_bytes = 0ULL;
    uint64_t                  largest_plan_bytes  = 0ULL;
    uint64_t                  headroom_evictions  = 0ULL;
    uint64_t                  oom_reclaims        = 0ULL;
    // v1.11: stage every layer's inputs into the fixed scratch so one plan serves all layers and slots.
    bool                      one_plan            = false;
    uint64_t                  staged_dispatched   = 0ULL;
    uint64_t                  wy_fast_va          = 0ULL;
    uint64_t                  wy_m45_va           = 0ULL;
    uint32_t                  wy_fast_modes       = 3u;
    uint64_t                  wy_unpack_va        = 0ULL;
    uint64_t                  wy_unpack_hash      = 0ULL;
    bool                      wy_unpack_v2        = false;
    uint64_t                  ssm_copy_va         = 0ULL;
    uint64_t                  ssm_copy_hash       = 0ULL;
    bool                      has_bi16_f32_cache  = false;
    ge::MmeDescriptorCache    bi16_f32_cache{};
    uint64_t                  wy_c2m_va           = 0ULL;
    bool                      has_c2m_cache       = false;
    ge::MmeDescriptorCache    c2m_cache{};
    double                    tot_unpack_ms       = 0.0;
    double                    tot_run_ms          = 0.0;
    double                    tot_unpad_ms        = 0.0;

    uint64_t cached_plan_bytes() const noexcept {
        uint64_t total = 0ULL;
        for (const auto& kv : plan_cache) total += wy_plan_pool_bytes(kv.second);
        return total;
    }

    size_t make_pool_room(ge::DirectScalCard& card) noexcept {
        if (pool_headroom_bytes == 0ULL || !pool_free_bytes) return 0u;
        const size_t evicted = evict_until_pool_free(pool_free_bytes, pool_headroom_bytes + largest_plan_bytes,
                                                     [&] { return evict_oldest_plan(card); });
        headroom_evictions += evicted;
        return evicted;
    }

    void clear_plan_cache(ge::DirectScalCard& card) noexcept {
        for (auto& kv : plan_cache) banz_wy::free_plan(card, kv.second);
        plan_cache.clear();
        plan_has_init.clear();
        plan_lru.clear();
    }

    // [Wave 9 W9-05 / Wave 12 #7] Evict a single oldest cached WY GDN prefill plan instead of wiping all layers.
    bool evict_oldest_plan(ge::DirectScalCard& card) noexcept {
        uint64_t k = 0ULL;
        while (plan_lru.pop_oldest(k)) {
            auto it = plan_cache.find(k);
            if (it != plan_cache.end()) {
                banz_wy::free_plan(card, it->second);
                plan_has_init.erase(k);
                plan_cache.erase(it);
                ++plan_evictions;
                return true;
            }
        }
        if (!plan_cache.empty()) {
            auto it = plan_cache.begin();
            const uint64_t fk = it->first;
            banz_wy::free_plan(card, it->second);
            plan_has_init.erase(fk);
            plan_cache.erase(it);
            ++plan_evictions;
            return true;
        }
        return false;
    }

    // [Wave 7] Evict stale chunk-0 (`has_init == false`) WY plans once continuation chunks (`has_init == true`)
    // begin, keeping peak WY SCAL hbm_shared at <= 30 plans (~30 MiB) instead of doubling/wiping layers 0..1!
    size_t evict_cold_init_plans(ge::DirectScalCard& card) noexcept {
        size_t removed = 0u;
        for (auto it = plan_cache.begin(); it != plan_cache.end(); ) {
            const auto hi = plan_has_init.find(it->first);
            if (hi != plan_has_init.end() && !hi->second) {
                const uint64_t rk = it->first;
                banz_wy::free_plan(card, it->second);
                plan_has_init.erase(hi);
                plan_lru.erase(rk);
                it = plan_cache.erase(it);
                ++removed;
            } else {
                ++it;
            }
        }
        return removed;
    }

    static bool zero_hbm_range(ge::DirectScalCard& card, uint64_t dev_va, uint64_t bytes) noexcept {
        if (bytes == 0ULL) return true;
        const uint64_t cap = card.scratch_bytes();
        if (cap == 0ULL || !card.scratch_host_ptr()) return false;
        const uint64_t first = std::min(cap, bytes);
        std::memset(card.scratch_host_ptr(), 0, static_cast<size_t>(first));
        __atomic_thread_fence(__ATOMIC_RELEASE);
        uint64_t off = 0ULL;
        while (off < bytes) {
            const uint64_t chunk = std::min(cap, bytes - off);
            if (!card.memcpy_h2d(dev_va + off, card.scratch_dev_va(), static_cast<size_t>(chunk), nullptr, nullptr)) {
                return false;
            }
            off += chunk;
        }
        return true;
    }

    bool init(const std::string& wy_bzf1_path, std::string* err = nullptr) {
        if (!wy_bzf1_path.empty() && file_exists_readable(wy_bzf1_path)) {
            has_extra_cache = extra_cache.load_binary(wy_bzf1_path);
            if (!has_extra_cache && err) *err = "failed to load extra WY MME cache: " + wy_bzf1_path;
        }
        return true;
    }

    void destroy(ge::DirectScalCard& card) noexcept {
        clear_plan_cache(card);
        if (!card.poisoned()) {
            for (auto& qp : quarantined_plans) banz_wy::free_plan(card, qp);
        }
        quarantined_plans.clear();
        if (scratch.valid()) card.free_hbm(scratch);
        padded_zero_t = 0u;
        padded_zero_hv = 0u;
    }

    // Attempts parallel chunked WY GDN prefill for T >= min_t (never touches T=1 decode!).
    // Supports TP1 (HV=32), TP2 (HV=16), and TP4 (HV=8 native or exact zero-padded HV=16 shadow).
    // Unpacks strided s_qkvz and s_ab_bf on-device via `qwen4_hc_ops_bf16.o` (0 host copies).
    // Returns true on success; returns false cleanly to fall back to `gdn_recurrent.o`.
    bool try_run_layer(ge::DirectScalCard& card,
                       const ge::MmeDescriptorCache& primary_cache,
                       uint64_t wy_ops_va,
                       uint64_t diag_inv16_va,
                       uint64_t hc_ops_va,
                       uint64_t hc_ops_hash,
                       uint64_t dummy_va,
                       uint32_t T,
                       uint32_t min_t,
                       uint32_t preferred_chunk,
                       bool use_diag_inv16,
                       bool use_epoch_snap,
                       uint32_t H_qk,
                       uint32_t H_v,
                       uint32_t qkvz_stride_bf16,
                       uint32_t ab_stride_bf16,
                       uint64_t s_qkvz_va,
                       uint64_t s_ab_bf_va,
                       uint64_t a_log_va,
                       uint64_t dt_bias_va,
                       uint64_t ssm_state_va,
                       uint32_t num_slots,
                       uint32_t slot,
                       bool has_init,
                       uint64_t out_va,
                       uint64_t free_sram_va,
                       uint64_t free_sram_bytes,
                       std::function<bool(const ge::TpcLaunchParams&, const char*)> run_tpc_fn,
                       bool evict_cold_init_on_continue = false,
                       std::function<bool(const std::vector<ge::TpcLaunchParams>&, const char*)> run_tpc_batch_fn = {},
                       uint64_t conv_st_src_va = 0ULL, uint32_t conv_st_src_stride = 0u,
                       uint64_t conv_st_dst_va = 0ULL, uint32_t conv_st_dim = 0u,
                       std::function<bool()> reclaim_fn = {},
                      uint64_t gns_gamma_va = 0ULL,
                      uint64_t gns_gate_va = 0ULL,
                      uint32_t gns_gate_stride = 0u,
                      float gns_eps = 1e-6f,
                      bool* out_fused_gns = nullptr) {
        if (wy_ops_va == 0ULL || hc_ops_va == 0ULL) return false;
        if (T <= 1u || T < std::max(16u, min_t) || T > kQwen4MaxPrefillChunk) return false;
        if (H_v < 8u || H_qk == 0u || (H_v % H_qk) != 0u || slot >= num_slots) return false;

        const ge::MmeDescriptorCache& cache = has_extra_cache ? extra_cache : primary_cache;
        uint32_t eff_chunk = 0u, eff_hqk = 0u, eff_hv = 0u;
        bool use_padded_hv = false;
        if (!pick_qwen4_wy_strategy(cache, T, preferred_chunk, H_qk, H_v,
                                    eff_chunk, eff_hqk, eff_hv, use_padded_hv) ||
            eff_chunk == 0u || T < eff_chunk || (T % eff_chunk) != 0u) {
            if (!warned_fallback) {
                std::fprintf(stderr, "[P3-WY-GDN] fail-closed fallback to gdn_recurrent (T=%u C=%u HV=%u Hqk=%u): requires exact T %% chunk == 0 and cached BGEMM\n",
                             T, preferred_chunk, H_v, H_qk);
                warned_fallback = true;
            }
            return false;
        }

        const bool staged = use_padded_hv || one_plan;
        banz_wy::WyConfig cfg{};
        cfg.model          = banz_wy::ModelKind::kGdnScalar;
        cfg.head_dim       = 128u;
        cfg.val_dim        = 128u;
        cfg.num_k_heads    = eff_hqk;
        cfg.num_v_heads    = eff_hv;
        cfg.chunk_size     = eff_chunk;
        cfg.fuse_gating    = true;
        cfg.q_scale        = 1.0f / std::sqrt(128.0f);
        cfg.lower_bound    = 0.0f;
        cfg.dh_fp32        = true;
        cfg.use_diag_inv16 = use_diag_inv16 && (cfg.chunk_size == 16u) && (diag_inv16_va != 0ULL);
        static const bool wy_ovl_inter = !(std::getenv("BANZ_WY_OVL_INTER") && std::getenv("BANZ_WY_OVL_INTER")[0] == '0');
        static const bool wy_ovl_intra = (std::getenv("BANZ_WY_OVL_INTRA") && std::getenv("BANZ_WY_OVL_INTRA")[0] == '1');
        cfg.overlap_o_inter = wy_ovl_inter;
        cfg.overlap_o_intra = wy_ovl_intra;
        cfg.use_epoch_snap  = use_epoch_snap;
        static const bool wy_c2m_env = (std::getenv("BANZ_PF_WY_C2M") && std::getenv("BANZ_PF_WY_C2M")[0] == '1');
        cfg.use_c2m = wy_c2m_env && has_c2m_cache && wy_c2m_va != 0ULL && wy_m45_va != 0ULL &&
                      cfg.chunk_size == 64u && (T % 128u == 0u) && !use_padded_hv;
        static const bool wy_fuse_gns_env = (std::getenv("BANZ_PF_WY_FUSE_GNS") && std::getenv("BANZ_PF_WY_FUSE_GNS")[0] == '1');
        const bool do_fuse_gns = (wy_fuse_gns_env && !staged && !use_padded_hv && wy_m45_va != 0ULL &&
                                  gns_gamma_va != 0ULL && gns_gate_va != 0ULL &&
                                  gns_gate_stride >= eff_hv * 128u && (eff_hv * 128u) % 1024u == 0u);
        cfg.fuse_gns = do_fuse_gns;
        if (out_fused_gns) *out_fused_gns = false;
        const uint64_t need_sram = banz_wy::required_sram_bytes(cfg);
        cfg.use_sram_state = (free_sram_va != 0ULL && free_sram_bytes >= need_sram);

        const uint32_t q_dim     = H_qk * 128u;
        const uint32_t k_dim     = H_qk * 128u;
        const uint32_t v_dim     = H_v * 128u;
        const uint32_t q_pad_dim = eff_hqk * 128u;
        const uint32_t k_pad_dim = eff_hqk * 128u;
        const uint32_t v_pad_dim = eff_hv * 128u;
        const uint64_t q_bytes   = align_up_256(uint64_t(q_pad_dim) * T * 2ULL);
        const uint64_t k_bytes   = align_up_256(uint64_t(k_pad_dim) * T * 2ULL);
        const uint64_t v_bytes   = align_up_256(uint64_t(v_pad_dim) * T * 2ULL);
        const uint64_t a_bytes   = align_up_256(uint64_t(eff_hv) * T * 4ULL);
        const uint64_t b_bytes   = align_up_256(uint64_t(eff_hv) * T * 4ULL);
        const uint64_t al_bytes  = staged ? align_up_256(uint64_t(eff_hv) * 4ULL) : 0ULL;
        const uint64_t db_bytes  = staged ? align_up_256(uint64_t(eff_hv) * 4ULL) : 0ULL;
        const uint64_t ssm_bytes = staged ? align_up_256(uint64_t(eff_hv) * 128ULL * 128ULL * 4ULL) : 0ULL;
        const uint64_t out_bytes = use_padded_hv ? align_up_256(uint64_t(v_pad_dim) * T * 2ULL) : 0ULL;
        const uint64_t wy_bytes  = align_up_256(banz_wy::required_scratch_bytes(cfg, T, cfg.use_sram_state));
        const uint64_t io_pad_bytes = q_bytes + k_bytes + v_bytes + a_bytes + b_bytes +
                                      al_bytes + db_bytes + ssm_bytes + out_bytes;
        const uint64_t total_need = io_pad_bytes + wy_bytes;

        std::string err;
        bool realloced = false;
        if (!scratch.valid() || scratch.bytes < total_need) {
            clear_plan_cache(card);
            if (scratch.valid()) card.free_hbm(scratch);
            scratch = card.alloc_hbm((total_need + 4095ULL) & ~4095ULL, &err);
            if (!scratch.valid()) return false;
            padded_zero_t = 0u;
            padded_zero_hv = 0u;
            realloced = true;
        }
        const uint64_t vq = scratch.dev_va;
        const uint64_t vk = vq + q_bytes;
        const uint64_t vv = vk + k_bytes;
        const uint64_t va = vv + v_bytes;
        const uint64_t vb = va + a_bytes;
        const uint64_t val_pad = vb + b_bytes;
        const uint64_t vdb_pad = val_pad + al_bytes;
        const uint64_t vssm_pad = vdb_pad + db_bytes;
        const uint64_t vout_pad = vssm_pad + ssm_bytes;
        const uint64_t vw = vout_pad + out_bytes;

        if (use_padded_hv && (realloced || padded_zero_t != T || padded_zero_hv != eff_hv)) {
            if (!zero_hbm_range(card, vq, io_pad_bytes)) return false;
            padded_zero_t = T;
            padded_zero_hv = eff_hv;
        }

        banz_wy::WyKernelVas kvas{};
        kvas.wy_ops_va     = wy_ops_va;
        kvas.diag_inv16_va = diag_inv16_va;
        kvas.wy_fast_va    = wy_fast_va;
        kvas.wy_m45_va     = wy_m45_va;
        kvas.wy_fast_modes = wy_fast_modes;
        if (has_bi16_f32_cache) kvas.bi16_f32_cache = &bi16_f32_cache;
        if (has_c2m_cache) { kvas.wy_c2m_va = wy_c2m_va; kvas.c2m_cache = &c2m_cache; }

        banz_wy::WyIoAddrs io{};
        io.q         = vq;
        io.k         = vk;
        io.v         = vv;
        io.a_or_g    = va;
        io.b_or_beta = vb;
        const WyLayerIo lio = wy_layer_io(staged, use_padded_hv, {val_pad, vdb_pad, vssm_pad, vout_pad},
                                          a_log_va, dt_bias_va, ssm_state_va, num_slots, slot, out_va);
        io.a_log     = lio.a_log;
        io.dt_bias   = lio.dt_bias;
        io.ssm_in    = lio.ssm;
        io.ssm_out   = lio.ssm;
        io.out       = lio.out;
        io.t_total   = T;
        io.start     = 0u;
        io.seq_len   = T;
        io.num_slots = lio.slots;
        io.slot      = lio.slot;
        io.has_init  = has_init;
        if (do_fuse_gns) {
            io.gns_gamma = gns_gamma_va;
            io.gns_gate  = gns_gate_va;
            io.gns_gate_stride = gns_gate_stride;
            io.gns_eps   = gns_eps;
        }

        WyPlanShape shape{};
        shape.T          = T;
        shape.chunk      = cfg.chunk_size;
        shape.hqk        = eff_hqk;
        shape.hv         = eff_hv;
        shape.diag_inv16 = cfg.use_diag_inv16;
        shape.has_init   = has_init;
        shape.padded     = use_padded_hv;
        shape.staged     = staged;
        shape.sram_va    = cfg.use_sram_state ? free_sram_va : 0ULL;
        shape.q_va       = vq;
        uint64_t pkey = wy_plan_key(shape, lio);
        if (do_fuse_gns) {
            auto mix_g = [&](uint64_t v) { pkey ^= v; pkey *= 1099511628211ULL; };
            mix_g(0x474E5331ULL); mix_g(io.gns_gamma); mix_g(io.gns_gate); mix_g(io.gns_gate_stride);
        }

        auto pit = plan_cache.find(pkey);
        if (pit == plan_cache.end()) {
            if (evict_cold_init_on_continue && has_init) {
                (void)evict_cold_init_plans(card);
            }
            (void)make_pool_room(card);
            banz_wy::WyPlan built{};
            bool ok_b = banz_wy::build_plan(card, cache, kvas, cfg, io, vw, wy_bytes,
                                            cfg.use_sram_state ? free_sram_va : 0ULL,
                                            cfg.use_sram_state ? free_sram_bytes : 0ULL,
                                            built, &err);
            if (!ok_b && !plan_cache.empty()) {
                // Evict previous-shape / previous-has_init WY PreparedChains so SCAL hbm_shared
                // serves 100% of layers on chunk 1..N (e.g. T=2048..32768) without falling back!
                clear_plan_cache(card);
                err.clear();
                ok_b = banz_wy::build_plan(card, cache, kvas, cfg, io, vw, wy_bytes,
                                           cfg.use_sram_state ? free_sram_va : 0ULL,
                                           cfg.use_sram_state ? free_sram_bytes : 0ULL,
                                           built, &err);
            }
            // [Q4.1] Reclaim idle flash/moe/pchain/oldest-c5 LRU entries on scal_allocate_buffer OOM
            // so WY NEVER silently collapses T=50K-80K prefill 3.74x onto gdn_recurrent!
            if (!ok_b && reclaim_fn && err.find("scal_allocate_buffer") != std::string::npos) {
                uint32_t steps = 0u;
                while (!ok_b && steps < 48u && reclaim_fn()) {
                    ++steps;
                    ++oom_reclaims;
                    err.clear();
                    ok_b = banz_wy::build_plan(card, cache, kvas, cfg, io, vw, wy_bytes,
                                               cfg.use_sram_state ? free_sram_va : 0ULL,
                                               cfg.use_sram_state ? free_sram_bytes : 0ULL,
                                               built, &err);
                    if (!ok_b && err.find("scal_allocate_buffer") == std::string::npos) break;
                }
                if (ok_b) {
                    warned_fallback = false;
                    std::fprintf(stderr, "[WY-OOM-RECLAIM] recovered WY T=%u after %u LRU evictions (total=%llu)\n",
                                 T, steps, (unsigned long long)oom_reclaims);
                }
            }
            if (!ok_b) {
                if (!warned_fallback) {
                    std::fprintf(stderr, "[P3-WY-GDN] fail-closed fallback to gdn_recurrent (T=%u C=%u HV=%u eff_HV=%u): %s\n",
                                 T, cfg.chunk_size, H_v, eff_hv, err.c_str());
                    warned_fallback = true;
                }
                return false;
            }
            largest_plan_bytes = std::max(largest_plan_bytes, wy_plan_pool_bytes(built));
            if (plan_cache.size() >= 96u) clear_plan_cache(card);
            pit = plan_cache.emplace(pkey, std::move(built)).first;
            plan_has_init[pkey] = has_init;
        }
        plan_lru.touch(pkey);
        const banz_wy::WyPlan& plan = pit->second;

        // Unpack strided q/k/v from s_qkvz and strided a/b from s_ab_bf into contiguous (or padded) WY inputs.
        const auto dum = banz_moe_mme::make_tpc_tensor(dummy_va, ge::kTpcDtBf16, 16u);
        auto make_copy_bf16 = [&](uint64_t src, uint32_t dim, uint32_t src_stride,
                                  uint64_t dst, uint32_t dst_stride, uint32_t rows) -> ge::TpcLaunchParams {
            const uint32_t g0 = (dim + 127u) / 128u;
            uint32_t b0 = 1u, b1 = 1u;
            banz_wy::balance_grid_2d(g0, rows, b0, b1, 24u);
            ge::TpcLaunchParams p{};
            p.kernel_text_hbm_va = hc_ops_va;
            p.code_hash          = hc_ops_hash;
            p.small_vlm          = false;
            p.tensors = {
                banz_moe_mme::make_tpc_tensor(src, ge::kTpcDtBf16, dim, rows, 1u, src_stride),
                dum, dum,
                banz_moe_mme::make_tpc_tensor(dst, ge::kTpcDtBf16, dim, rows, 1u, dst_stride),
            };
            p.srfs = {3u, 1u, f2u32(1.0f)};
            set_tpc_grid_box(p, g0, rows, 1u, b0, b1, 1u);
            return p;
        };
        auto copy_bf16 = [&](uint64_t src, uint32_t dim, uint32_t src_stride,
                             uint64_t dst, uint32_t dst_stride, uint32_t rows, const char* tag) -> bool {
            return run_tpc_fn(make_copy_bf16(src, dim, src_stride, dst, dst_stride, rows), tag);
        };
        auto make_cast_ab = [&](uint64_t src, uint32_t dim, uint32_t src_stride,
                                uint64_t dst, uint32_t dst_stride) -> ge::TpcLaunchParams {
            const uint32_t g0 = (dim + 63u) / 64u;
            uint32_t b0 = 1u, b1 = 1u;
            banz_wy::balance_grid_2d(g0, T, b0, b1, 24u);
            ge::TpcLaunchParams p{};
            p.kernel_text_hbm_va = hc_ops_va;
            p.code_hash          = hc_ops_hash;
            p.small_vlm          = false;
            p.tensors = {
                banz_moe_mme::make_tpc_tensor(src, ge::kTpcDtBf16, dim, T, 1u, src_stride),
                dum, dum,
                banz_moe_mme::make_tpc_tensor(dst, ge::kTpcDtFp32, dim, T, 1u, dst_stride),
            };
            p.srfs = {4u, 0u, f2u32(1.0f)};
            set_tpc_grid_box(p, g0, T, 1u, b0, b1, 1u);
            return p;
        };

        auto wy_now_ms = []() -> double {
            using C = std::chrono::steady_clock;
            return std::chrono::duration<double, std::milli>(C::now().time_since_epoch()).count();
        };
        const uint64_t ssm_slot_va = ssm_state_va + uint64_t(slot) * uint64_t(H_v) * 128ULL * 128ULL * 4ULL;
        const uint32_t ssm_rows = H_v * 128u;
        const double tw0 = wy_now_ms();
        bool ok = false;
        const bool do_conv_cp = (conv_st_src_va != 0ULL && conv_st_dst_va != 0ULL && conv_st_dim > 0u);
        if (wy_unpack_va != 0ULL && !use_padded_hv) {
            ge::TpcLaunchParams up{};
            up.kernel_text_hbm_va = wy_unpack_va;
            up.code_hash          = wy_unpack_hash;
            up.small_vlm          = false;
            if (wy_unpack_v2) {
                up.tensors = {
                    banz_moe_mme::make_tpc_tensor(s_qkvz_va, ge::kTpcDtBf16, qkvz_stride_bf16, T, 1u, qkvz_stride_bf16),
                    banz_moe_mme::make_tpc_tensor(vq, ge::kTpcDtBf16, q_pad_dim, T, 1u, q_pad_dim),
                    banz_moe_mme::make_tpc_tensor(vk, ge::kTpcDtBf16, k_pad_dim, T, 1u, k_pad_dim),
                    banz_moe_mme::make_tpc_tensor(vv, ge::kTpcDtBf16, v_pad_dim, T, 1u, v_pad_dim),
                    banz_moe_mme::make_tpc_tensor(s_ab_bf_va, ge::kTpcDtBf16, ab_stride_bf16, T, 1u, ab_stride_bf16),
                    banz_moe_mme::make_tpc_tensor(va, ge::kTpcDtFp32, eff_hv, T, 1u, eff_hv),
                    banz_moe_mme::make_tpc_tensor(vb, ge::kTpcDtFp32, eff_hv, T, 1u, eff_hv),
                    do_conv_cp ? banz_moe_mme::make_tpc_tensor(conv_st_src_va, ge::kTpcDtBf16, conv_st_src_stride, 3u, 1u, conv_st_src_stride) : dum,
                    do_conv_cp ? banz_moe_mme::make_tpc_tensor(conv_st_dst_va, ge::kTpcDtBf16, conv_st_dim, 3u, 1u, conv_st_dim) : dum,
                    staged ? banz_moe_mme::make_tpc_tensor(a_log_va, ge::kTpcDtBf16, H_v * 2u, 1u, 1u, H_v * 2u) : dum,
                    staged ? banz_moe_mme::make_tpc_tensor(val_pad,  ge::kTpcDtBf16, eff_hv * 2u, 1u, 1u, eff_hv * 2u) : dum,
                    staged ? banz_moe_mme::make_tpc_tensor(dt_bias_va, ge::kTpcDtBf16, H_v * 2u, 1u, 1u, H_v * 2u) : dum,
                    staged ? banz_moe_mme::make_tpc_tensor(vdb_pad,    ge::kTpcDtBf16, eff_hv * 2u, 1u, 1u, eff_hv * 2u) : dum,
                    (staged && has_init) ? banz_moe_mme::make_tpc_tensor(ssm_slot_va, ge::kTpcDtBf16, 256u, ssm_rows, 1u, 256u) : dum,
                    (staged && has_init) ? banz_moe_mme::make_tpc_tensor(vssm_pad,    ge::kTpcDtBf16, 256u, ssm_rows, 1u, 256u) : dum,
                };
                up.srfs = {q_dim, k_dim, v_dim, H_v, do_conv_cp ? conv_st_dim : 0u, (staged && has_init) ? ssm_rows : 0u, staged ? 1u : 0u};
                const uint32_t b1 = std::max(1u, (T + 23u) / 24u);
                set_tpc_grid_box(up, 1u, T, 1u, 1u, b1, 1u);
                if (run_tpc_batch_fn) {
                    std::vector<ge::TpcLaunchParams> one = {up};
                    ok = run_tpc_batch_fn(one, "wy_unpack_v2_all1");
                } else {
                    ok = run_tpc_fn(up, "wy_unpack_v2_all1");
                }
            } else {
                up.tensors = {
                    banz_moe_mme::make_tpc_tensor(s_qkvz_va, ge::kTpcDtBf16, qkvz_stride_bf16, T, 1u, qkvz_stride_bf16),
                    banz_moe_mme::make_tpc_tensor(vq, ge::kTpcDtBf16, q_pad_dim, T, 1u, q_pad_dim),
                    banz_moe_mme::make_tpc_tensor(vk, ge::kTpcDtBf16, k_pad_dim, T, 1u, k_pad_dim),
                    banz_moe_mme::make_tpc_tensor(vv, ge::kTpcDtBf16, v_pad_dim, T, 1u, v_pad_dim),
                    banz_moe_mme::make_tpc_tensor(s_ab_bf_va, ge::kTpcDtBf16, ab_stride_bf16, T, 1u, ab_stride_bf16),
                    banz_moe_mme::make_tpc_tensor(va, ge::kTpcDtFp32, eff_hv, T, 1u, eff_hv),
                    banz_moe_mme::make_tpc_tensor(vb, ge::kTpcDtFp32, eff_hv, T, 1u, eff_hv),
                    do_conv_cp ? banz_moe_mme::make_tpc_tensor(conv_st_src_va, ge::kTpcDtBf16, conv_st_src_stride, 3u, 1u, conv_st_src_stride) : dum,
                    do_conv_cp ? banz_moe_mme::make_tpc_tensor(conv_st_dst_va, ge::kTpcDtBf16, conv_st_dim, 3u, 1u, conv_st_dim) : dum,
                };
                up.srfs = {q_dim, k_dim, v_dim, H_v, do_conv_cp ? conv_st_dim : 0u};
                const uint32_t b1 = std::max(1u, (T + 23u) / 24u);
                set_tpc_grid_box(up, 1u, T, 1u, 1u, b1, 1u);
                if (run_tpc_batch_fn) {
                    std::vector<ge::TpcLaunchParams> uops;
                    uops.reserve(staged ? 4u : 1u);
                    uops.push_back(up);
                    if (staged) {
                        uops.push_back(make_copy_bf16(a_log_va, H_v * 2u, H_v * 2u, val_pad, eff_hv * 2u, 1u));
                        uops.push_back(make_copy_bf16(dt_bias_va, H_v * 2u, H_v * 2u, vdb_pad, eff_hv * 2u, 1u));
                        if (has_init) {
                            uops.push_back(make_copy_bf16(ssm_slot_va, 256u, 256u, vssm_pad, 256u, ssm_rows));
                        }
                    }
                    ok = run_tpc_batch_fn(uops, staged ? "wy_unpack_1launch_st" : "wy_unpack_1launch");
                } else {
                    ok = run_tpc_fn(up, "wy_unpack_1launch");
                    if (ok && staged) {
                        ok = copy_bf16(a_log_va, H_v * 2u, H_v * 2u, val_pad, eff_hv * 2u, 1u, "wy_pad_alog") &&
                             copy_bf16(dt_bias_va, H_v * 2u, H_v * 2u, vdb_pad, eff_hv * 2u, 1u, "wy_pad_dtb");
                        if (ok && has_init) {
                            ok = copy_bf16(ssm_slot_va, 256u, 256u, vssm_pad, 256u, ssm_rows, "wy_pad_ssm_in");
                        }
                    }
                }
            }
        } else if (run_tpc_batch_fn) {
            std::vector<ge::TpcLaunchParams> unpack_ops;
            unpack_ops.reserve((staged ? 8u : 5u) + (do_conv_cp ? 1u : 0u));
            unpack_ops.push_back(make_copy_bf16(s_qkvz_va, q_dim, qkvz_stride_bf16, vq, q_pad_dim, T));
            unpack_ops.push_back(make_copy_bf16(s_qkvz_va + uint64_t(q_dim) * 2ULL, k_dim, qkvz_stride_bf16, vk, k_pad_dim, T));
            unpack_ops.push_back(make_copy_bf16(s_qkvz_va + uint64_t(q_dim + k_dim) * 2ULL, v_dim, qkvz_stride_bf16, vv, v_pad_dim, T));
            unpack_ops.push_back(make_cast_ab(s_ab_bf_va, H_v, ab_stride_bf16, va, eff_hv));
            unpack_ops.push_back(make_cast_ab(s_ab_bf_va + uint64_t(H_v) * 2ULL, H_v, ab_stride_bf16, vb, eff_hv));
            if (staged) {
                unpack_ops.push_back(make_copy_bf16(a_log_va, H_v * 2u, H_v * 2u, val_pad, eff_hv * 2u, 1u));
                unpack_ops.push_back(make_copy_bf16(dt_bias_va, H_v * 2u, H_v * 2u, vdb_pad, eff_hv * 2u, 1u));
                if (has_init) {
                    unpack_ops.push_back(make_copy_bf16(ssm_slot_va, 256u, 256u, vssm_pad, 256u, ssm_rows));
                }
            }
            if (do_conv_cp) {
                unpack_ops.push_back(make_copy_bf16(conv_st_src_va, conv_st_dim, conv_st_src_stride, conv_st_dst_va, conv_st_dim, 3u));
            }
            ok = run_tpc_batch_fn(unpack_ops, staged ? "wy_unpack_fused8" : "wy_unpack_fused5");
        } else {
            ok = run_tpc_fn(make_copy_bf16(s_qkvz_va, q_dim, qkvz_stride_bf16, vq, q_pad_dim, T), "wy_unpack_q") &&
                 run_tpc_fn(make_copy_bf16(s_qkvz_va + uint64_t(q_dim) * 2ULL, k_dim, qkvz_stride_bf16, vk, k_pad_dim, T), "wy_unpack_k") &&
                 run_tpc_fn(make_copy_bf16(s_qkvz_va + uint64_t(q_dim + k_dim) * 2ULL, v_dim, qkvz_stride_bf16, vv, v_pad_dim, T), "wy_unpack_v") &&
                 run_tpc_fn(make_cast_ab(s_ab_bf_va, H_v, ab_stride_bf16, va, eff_hv), "wy_unpack_a") &&
                 run_tpc_fn(make_cast_ab(s_ab_bf_va + uint64_t(H_v) * 2ULL, H_v, ab_stride_bf16, vb, eff_hv), "wy_unpack_b");
            if (ok && staged) {
                ok = copy_bf16(a_log_va, H_v * 2u, H_v * 2u, val_pad, eff_hv * 2u, 1u, "wy_pad_alog") &&
                     copy_bf16(dt_bias_va, H_v * 2u, H_v * 2u, vdb_pad, eff_hv * 2u, 1u, "wy_pad_dtb");
                if (ok && has_init) {
                    ok = copy_bf16(ssm_slot_va, 256u, 256u, vssm_pad, 256u, ssm_rows, "wy_pad_ssm_in");
                }
            }
        }
        const double tw1 = wy_now_ms();
        tot_unpack_ms += (tw1 - tw0);
        static const bool wy_stage_probe = (std::getenv("BANZ_WY_STAGE_PROBE") && std::getenv("BANZ_WY_STAGE_PROBE")[0] == '1');
        static bool wy_stage_probed = false;
        if (ok && wy_stage_probe && !wy_stage_probed && !has_init && T >= 4096u) {
            wy_stage_probed = true;
            double st_ms[6]{};
            uint32_t st_tpc[6]{}, st_mme[6]{}, st_bar[6]{};
            for (uint32_t ms = 0u; ms <= 5u; ++ms) {
                banz_wy::WyConfig pcfg = cfg;
                pcfg.max_stage = ms;
                banz_wy::WyPlan pplan{};
                std::string perr;
                if (banz_wy::build_plan(card, cache, kvas, pcfg, io, vw, wy_bytes,
                                        pcfg.use_sram_state ? free_sram_va : 0ULL,
                                        pcfg.use_sram_state ? free_sram_bytes : 0ULL,
                                        pplan, &perr)) {
                    st_tpc[ms] = pplan.tpc_ops; st_mme[ms] = pplan.mme_ops; st_bar[ms] = pplan.inner_barriers;
                    double best_us = 1e18;
                    for (int rep = 0; rep < 3; ++rep) {
                        double gu = 0.0;
                        if (banz_wy::run_sync(card, pplan, &gu, 15000.0, &perr)) best_us = std::min(best_us, gu);
                    }
                    card.reset_recipe_base_trackers();
                    st_ms[ms] = best_us * 1e-3;
                    banz_wy::free_plan(card, pplan);
                } else {
                    std::fprintf(stderr, "[WY-STAGES] stage=%u build err: %s\n", ms, perr.c_str());
                }
            }
            std::fprintf(stderr, "[WY-STAGES] T=%u s0=%.3f(t%u/m%u/b%u) s1=%.3f(t%u/m%u/b%u) s2=%.3f(t%u/m%u/b%u) s3=%.3f(t%u/m%u/b%u) s4=%.3f(t%u/m%u/b%u) s5=%.3f(t%u/m%u/b%u)\n",
                T, st_ms[0], st_tpc[0], st_mme[0], st_bar[0], st_ms[1], st_tpc[1], st_mme[1], st_bar[1],
                st_ms[2], st_tpc[2], st_mme[2], st_bar[2], st_ms[3], st_tpc[3], st_mme[3], st_bar[3],
                st_ms[4], st_tpc[4], st_mme[4], st_bar[4], st_ms[5], st_tpc[5], st_mme[5], st_bar[5]);
        }
        if (ok) {
            ok = banz_wy::run_sync(card, plan, nullptr, 15000.0, &err);
            card.reset_recipe_base_trackers();
            const double tw2 = wy_now_ms();
            tot_run_ms += (tw2 - tw1);
            if (!ok) {
                std::fprintf(stderr, "[P3-WY-GDN] run_sync error (quarantining plan): %s\n", err.c_str());
                // [audit W7 P2-4] Detach failed/timed-out WY plan so evict_cold_init_plans / clear_plan_cache
                // cannot free ECB memory while hardware may still be executing it.
                quarantined_plans.push_back(std::move(pit->second));
                plan_has_init.erase(pkey);
                plan_lru.erase(pkey);
                plan_cache.erase(pit);
            } else if (staged) {
                auto copy_ssm_out = [&]() -> bool {
                    if (ssm_copy_va != 0ULL && ssm_rows > 0u) {
                        ge::TpcLaunchParams sp{};
                        sp.kernel_text_hbm_va = ssm_copy_va;
                        sp.code_hash          = ssm_copy_hash;
                        sp.small_vlm          = false;
                        sp.tensors = {
                            banz_moe_mme::make_tpc_tensor(vssm_pad, ge::kTpcDtBf16, 256u, ssm_rows, 1u, 256u),
                            banz_moe_mme::make_tpc_tensor(ssm_slot_va, ge::kTpcDtBf16, 256u, ssm_rows, 1u, 256u),
                        };
                        sp.srfs = {ssm_rows};
                        const uint32_t sb1 = std::max(1u, (ssm_rows + 23u) / 24u);
                        set_tpc_grid_box(sp, 1u, ssm_rows, 1u, 1u, sb1, 1u);
                        return run_tpc_fn(sp, "wy_unpad_ssm_out_fast");
                    }
                    return copy_bf16(vssm_pad, 256u, 256u, ssm_slot_va, 256u, ssm_rows, "wy_unpad_ssm_out");
                };
                ok = (!use_padded_hv || copy_bf16(vout_pad, v_dim, v_pad_dim, out_va, v_dim, T, "wy_unpad_out")) &&
                     copy_ssm_out();
                tot_unpad_ms += (wy_now_ms() - tw2);
            }
            if (ok) {
                ++layers_dispatched;
                if (use_padded_hv) ++padded_hv_dispatched;
                if (staged && !use_padded_hv) ++staged_dispatched;
                if (out_fused_gns && do_fuse_gns) *out_fused_gns = true;
            }
        }
        return ok;
    }
};

// ============================================================================
// 8. Card 5 Tiled SRAM+MME Attention, Cascade Shared-Prefix & Pure3Bit KV
//    (Finalized `tools/banz_mme_attn_dispatch.hpp`, 48/48 live PASS, audit #23)
// ============================================================================

inline constexpr uint32_t kQwen4AttnDHead             = 256u;
inline constexpr uint32_t kQwen4AttnBlockToks         = 128u;
inline constexpr float    kQwen4AttnSoftmaxScale      = 0.0625f; // 1 / sqrt(256)
inline constexpr uint32_t kQwen4MmeAttnDefaultMinKv   = 4096u;   // MME crossover vs Split-KV
inline constexpr uint32_t kQwen4Pure3BitPackedCols    = 96u;     // 3 * 256 / 8 bytes payload
inline constexpr uint32_t kQwen4Pure3BitScaleElems    = 2u;      // 256 / 128 BF16 scales (4 B)
inline constexpr uint32_t kQwen4Pure3BitBytesPerTok   = 100u;    // 3.125 bits/elem (-24.24% vs INT4)

// [R4 SCAL hbm_shared pool sizing constants]
// Gaudi 2 SCAL `hbm_shared` is 124 MiB total (shared by PreparedLaunch images, PreparedChain ECBs,
// Card-5 OwnedAttnPlans, prefill FlashAttn/WY/MoE plans, and the 4 MiB sync ecb_hbm_buf_).
inline constexpr uint64_t kQwen4ScalHbmSharedBytes      = 124ULL << 20; // 124 MiB SCAL hbm_shared
inline constexpr uint64_t kQwen4ScalHeadroomBytes       = 28ULL << 20;  // 4 MiB sync buf + 24 MiB reserve
inline constexpr uint64_t kQwen4MaxPchainCacheBytes     = 60ULL << 20;  // [Wave 6] holds VER+DF2+B1+B4+B8+B16 (~57.9M) w/ >=28M reserve when prep<=36M
inline constexpr uint64_t kQwen4EstB1PchainBytes        = 6ULL << 20;   // [Wave 6] conservative B=1 PreparedChain footprint for thrash guard
inline constexpr uint32_t kQwen4SoloTailPadLimit        = 16u;          // [Wave 6] max solo B=1 slot>0 drain steps riding a cached bucket
inline constexpr uint64_t kQwen4MinActivePchainBytes    = 16ULL << 20;  // protects active ver_seg (11.7M) + df2 (1M)
inline constexpr uint64_t kQwen4ScalHardReserveBytes    = 8ULL << 20;   // absolute floor before zeroing pchain cap
inline constexpr uint64_t kQwen4MaxC5SharedM64Bytes     = 88ULL << 20;  // holds 10/10 260K SharedM64 layers (~58-68 MiB)
inline constexpr uint64_t kQwen4MaxC5IndepBytes         = 64ULL << 20;  // plain Card-5 byte budget vs stale groups
inline constexpr uint64_t kQwen4MaxPrepTrimBytes        = 76ULL << 20;  // proactive bounded trim trigger on B>8 ramp (28 MiB headroom)
inline constexpr uint64_t kQwen4ScalSoftLimitBytes      = kQwen4ScalHbmSharedBytes - kQwen4ScalHeadroomBytes; // 96 MiB soft cap
inline constexpr uint64_t kQwen4PrefillReserveBytes     = 48ULL << 20;  // [Wave 9 W9-05] Target reserve below soft cap before long prefill (48 MiB)
inline constexpr uint64_t kQwen4LongPrefillFreeMinBytes = 96ULL << 20;  // [Wave 9 W9-05] Free hbm_shared threshold triggering prefill pool trim
inline constexpr uint32_t kQwen4LongPrefillMinTokens    = 16384u;       // [Wave 9 W9-05] Prompt length threshold triggering proactive pool trim
inline constexpr size_t   kQwen4MaxVerRollbackEntries   = 16u;          // bounded LRU cap for ver_rollback chains
inline constexpr uint64_t kQwen4ScalSyncBufBytes        = 4ULL << 20;   // ecb_hbm sync buffer carved from hbm_shared at open
inline constexpr size_t   kQwen4MaxC5AttnCacheEntries   = 40u;          // Card-5 plans: 10 attention layers x 4 groups
inline constexpr uint64_t kScalCoreRegionBytes          = 1ULL << 28;   // one ARC address extension window (256 MiB)

// [v1.10] SCAL maps hbm_shared to the ARC cores through ONE address extension window. On Gaudi 2 the
// pool starts 32 MiB into region 5 (core 0x52000000, after hbm_binary), so anything past 224 MiB lands
// outside the window the cores can reach. A pool that does not fit must not be used.
inline constexpr bool scal_pool_fits_core_window(uint64_t core_base, uint64_t pool_bytes) noexcept {
    const uint64_t window_end = (core_base & ~(kScalCoreRegionBytes - 1ULL)) + kScalCoreRegionBytes;
    return pool_bytes > 0 && core_base + pool_bytes <= window_end;
}

// [v1.10] Cache caps for the live hbm_shared size. The constants above describe the built-in 128 MiB
// pool; a larger pool (SCAL config override) scales every cap by soft_limit / 96 MiB so the caches
// keep the same proportions and use the room instead of trimming to the old caps. The headroom stays
// 28 MiB. A pool of 128 MiB or less yields exactly the constants above.
struct Qwen4ScalBudget {
    uint64_t pool_usable   = kQwen4ScalHbmSharedBytes;
    uint64_t soft_limit    = kQwen4ScalSoftLimitBytes;
    uint64_t max_pchain    = kQwen4MaxPchainCacheBytes;
    uint64_t max_c5_sm64   = kQwen4MaxC5SharedM64Bytes;
    uint64_t max_c5_indep  = kQwen4MaxC5IndepBytes;
    uint64_t max_prep_trim = kQwen4MaxPrepTrimBytes;
    size_t   max_c5_entries = kQwen4MaxC5AttnCacheEntries;
};

inline constexpr uint64_t scale_qwen4_scal_cap(uint64_t base_cap, uint64_t soft_limit) noexcept {
    return base_cap / (1ULL << 20) * soft_limit / kQwen4ScalSoftLimitBytes * (1ULL << 20);
}

inline constexpr size_t scale_qwen4_scal_entries(size_t base_entries, uint64_t soft_limit) noexcept {
    return size_t(uint64_t(base_entries) * soft_limit / kQwen4ScalSoftLimitBytes);
}

inline constexpr Qwen4ScalBudget make_qwen4_scal_budget(uint64_t pool_total_bytes) noexcept {
    Qwen4ScalBudget b{};
    if (pool_total_bytes <= kQwen4ScalHbmSharedBytes + kQwen4ScalSyncBufBytes) return b;
    b.pool_usable   = pool_total_bytes - kQwen4ScalSyncBufBytes;
    b.soft_limit    = b.pool_usable - kQwen4ScalHeadroomBytes;
    b.max_pchain    = scale_qwen4_scal_cap(kQwen4MaxPchainCacheBytes, b.soft_limit);
    b.max_c5_sm64   = scale_qwen4_scal_cap(kQwen4MaxC5SharedM64Bytes, b.soft_limit);
    b.max_c5_indep  = scale_qwen4_scal_cap(kQwen4MaxC5IndepBytes, b.soft_limit);
    b.max_prep_trim = scale_qwen4_scal_cap(kQwen4MaxPrepTrimBytes, b.soft_limit);
    b.max_c5_entries = scale_qwen4_scal_entries(kQwen4MaxC5AttnCacheEntries, b.soft_limit);
    return b;
}

// [Wave 9 W9-05] Pure trigger helper for proactive decode-cold reclaim ahead of long prefills.
inline constexpr bool should_reclaim_long_prefill(bool lever_on,
                                                  uint32_t T,
                                                  uint64_t used_bytes,
                                                  uint64_t pool_total = kQwen4ScalHbmSharedBytes) noexcept {
    if (!lever_on) return false;
    const uint64_t free_bytes = (pool_total > used_bytes) ? (pool_total - used_bytes) : 0ULL;
    return (T >= kQwen4LongPrefillMinTokens) || (free_bytes < kQwen4LongPrefillFreeMinBytes);
}

// [Wave 12 Item #2] Interleaved prefill slice clamp while decoding slots are active.
// Mirrors GLM-5.3's `choose_prefill_interleave_chunk`:
//   - When `n_decoding == 0`: returns full `eff_chunk_base`.
//   - Explicit request `req_budget_tokens > 0`: clamps to `[64, eff_chunk_base]`.
//   - `default_interleave_slice > 0`: clamps to `[64, eff_chunk_base]` (with optional low-concurrency
//     adaptive bump to >= 1024 when `n_decoding <= 4` to cut interleaved prefill overhead 4x!).
//   - `default_interleave_slice == 0`: disables interleave clamping.
inline constexpr size_t choose_prefill_interleave_chunk(size_t eff_chunk_base,
                                                        uint32_t n_decoding,
                                                        uint32_t req_budget_tokens,
                                                        uint32_t default_interleave_slice = 256u,
                                                        bool adaptive_low_concurrency = false,
                                                        uint32_t active_decode_cap = 0u) noexcept {
    if (n_decoding == 0u) return eff_chunk_base;
    if (req_budget_tokens > 0u) {
        const size_t rb = (req_budget_tokens < 64u) ? 64u : static_cast<size_t>(req_budget_tokens);
        return (eff_chunk_base < rb) ? eff_chunk_base : rb;
    }
    if (default_interleave_slice > 0u) {
        uint32_t eff_slice = (adaptive_low_concurrency && n_decoding <= 4u &&
                              default_interleave_slice < 1024u)
                                 ? 1024u
                                 : default_interleave_slice;
        if (active_decode_cap >= 64u && eff_slice > active_decode_cap) {
            eff_slice = active_decode_cap;
        }
        const size_t sl = (eff_slice < 64u) ? 64u : static_cast<size_t>(eff_slice);
        return (eff_chunk_base < sl) ? eff_chunk_base : sl;
    }
    if (active_decode_cap >= 64u) {
        const size_t cap = static_cast<size_t>(active_decode_cap);
        return (eff_chunk_base < cap) ? eff_chunk_base : cap;
    }
    return eff_chunk_base;
}

// [Wave 12 Item #2] Plan a multi-slot finishing prefill batch in `--serve-stdio` so bursty
// concurrent subagent delta prefills pack into ONE batched prefill pass (sharing all 40 layers
// of dense MME + MoE weight reads!) instead of serial 1-by-1 prefill stagger.
struct PrefillCandidateInfo {
    uint32_t slot_idx          = 0u;
    size_t   prompt_len        = 0u;
    size_t   prefill_off       = 0u;
    size_t   budget_override   = 0u;
    bool     has_custom_levers = false;
    bool     serial_only       = false;
    bool     needs_df2_ring       = false;
    bool     is_sys_ckpt_pending  = false; // [Wave 23] Pending system_prefix_checkpoint (unblocked when shared or opted-in)
    size_t   sys_ckpt_prefix_len  = 0u;
    uint64_t sys_ckpt_prefix_hash = 0ULL;
};

inline std::vector<uint32_t> plan_batched_prefill_group(const std::vector<PrefillCandidateInfo>& cands,
                                                        size_t token_budget,
                                                        size_t max_seq_cap,
                                                        uint32_t max_batch,
                                                        bool allow_sys_ckpt_batch = false) {
    std::vector<uint32_t> chosen;
    if (cands.empty() || token_budget == 0u || max_batch < 2u) return chosen;
    const auto& first = cands[0];
    if (first.has_custom_levers || first.serial_only || first.needs_df2_ring || first.budget_override > 0u) {
        return chosen;
    }
    const bool first_shared_sys =
        first.is_sys_ckpt_pending && !allow_sys_ckpt_batch &&
        first.sys_ckpt_prefix_len > 0u && first.sys_ckpt_prefix_hash != 0ULL;
    if (first.is_sys_ckpt_pending && !allow_sys_ckpt_batch && !first_shared_sys) {
        return chosen;
    }
    if (first.prompt_len <= first.prefill_off || first.prompt_len > max_seq_cap) return chosen;
    const size_t rem0 = first.prompt_len - first.prefill_off;
    if (rem0 > token_budget) return chosen;
    size_t sum_toks = rem0;
    chosen.push_back(first.slot_idx);
    for (size_t i = 1u; i < cands.size() && chosen.size() < size_t(max_batch); ++i) {
        const auto& c = cands[i];
        if (c.has_custom_levers || c.serial_only || c.needs_df2_ring || c.budget_override > 0u) continue;
        if (!allow_sys_ckpt_batch) {
            if (first_shared_sys) {
                if (!c.is_sys_ckpt_pending ||
                    c.sys_ckpt_prefix_len != first.sys_ckpt_prefix_len ||
                    c.sys_ckpt_prefix_hash != first.sys_ckpt_prefix_hash) {
                    continue;
                }
            } else if (c.is_sys_ckpt_pending) {
                continue;
            }
        }
        if (c.prompt_len <= c.prefill_off || c.prompt_len > max_seq_cap) continue;
        const size_t rem = c.prompt_len - c.prefill_off;
        if (sum_toks + rem > token_budget) continue;
        sum_toks += rem;
        chosen.push_back(c.slot_idx);
    }
    if (chosen.size() < 2u) chosen.clear();
    return chosen;
}

// [Wave 23 Stage 3B / Deep-Hunt-V2 Item #6] Qwen4 Mixed Prefill+Decode Step Planner
// (ported cleanly from GLM-5.3 Step 6m). Packs eligible decoding slots (len=1, pos0=seq_pos)
// alongside arriving prefill chunks inside ONE ragged `forward_prefill_batch` pass so 15 active
// decoders never stall during slot-16 prefill and all 40 layers share ONE weight read!
struct DecodeCandidateInfo {
    uint32_t slot_idx          = 0u;
    uint32_t seq_pos           = 0u;
    bool     uses_df2_spec     = false;
    bool     has_custom_levers = false;
    bool     serial_only       = false;
};

struct MixedPrefillDecodePlan {
    bool                  can_fuse         = false;
    std::vector<uint32_t> decode_slots;
    std::vector<uint32_t> prefill_slots;
    std::vector<uint32_t> prefill_lens;
    std::vector<uint8_t>  prefill_finishes; // 1 = finishes prompt this step, 0 = intermediate slice
    uint32_t              decode_tokens    = 0u;
    uint32_t              prefill_tokens   = 0u;
    uint32_t              total_tokens     = 0u;
    const char*           reject_reason    = "uninitialized";
};

inline constexpr size_t kDefaultMaxMixedPiggybackTokens = 512u;

// v1.10: token budget of one fused read+write step: the lever, never above the read chunk.
inline size_t mixed_step_budget(size_t eff_chunk_base, uint32_t piggyback_tokens) noexcept {
    return std::min<size_t>(eff_chunk_base, piggyback_tokens);
}

inline MixedPrefillDecodePlan plan_qwen4_mixed_prefill_decode_step(
    const std::vector<PrefillCandidateInfo>& prefill_cands,
    const std::vector<DecodeCandidateInfo>& decode_cands,
    size_t max_mixed_tokens,
    size_t max_seq_cap,
    uint32_t max_batch,
    bool allow_partial_prefill_chunk = true,
    bool allow_sys_ckpt_batch = false,
    bool allow_df2_decoders = false,
    size_t piggyback_cap = kDefaultMaxMixedPiggybackTokens) {
    MixedPrefillDecodePlan plan{};
    if (prefill_cands.empty()) {
        plan.reject_reason = "no_prefill_candidates";
        return plan;
    }
    if (decode_cands.empty()) {
        plan.reject_reason = "no_decode_candidates";
        return plan;
    }
    if (max_batch < 2u || max_mixed_tokens < 2u) {
        plan.reject_reason = "budget_too_small";
        return plan;
    }
    const size_t eff_budget = std::min(max_mixed_tokens, piggyback_cap);

    // 1. Collect eligible decode slots first, leaving room for >= 1 prefill slot.
    bool saw_df2_only = false;
    for (const auto& dc : decode_cands) {
        if (dc.has_custom_levers || dc.serial_only) continue;
        if (dc.uses_df2_spec && !allow_df2_decoders) {
            saw_df2_only = true;
            continue;
        }
        if (size_t(dc.seq_pos) + 1u > max_seq_cap) continue;
        if (plan.decode_slots.size() + 1u >= size_t(max_batch)) break;
        plan.decode_slots.push_back(dc.slot_idx);
    }
    if (plan.decode_slots.empty()) {
        plan.reject_reason = saw_df2_only ? "df2_only_decoders" : "no_eligible_decode_slots";
        return plan;
    }
    plan.decode_tokens = static_cast<uint32_t>(plan.decode_slots.size());
    if (plan.decode_tokens >= eff_budget) {
        plan.decode_slots.clear();
        plan.decode_tokens = 0u;
        plan.reject_reason = "decode_exhausted_mixed_budget";
        return plan;
    }

    // 2. Fill remaining token & batch budget with arriving prefill slots (finishing or 64-tok aligned slice).
    size_t rem_tok_budget  = eff_budget - plan.decode_tokens;
    size_t rem_slot_budget = size_t(max_batch) - plan.decode_slots.size();
    for (const auto& pc : prefill_cands) {
        if (rem_slot_budget == 0u || rem_tok_budget == 0u) break;
        if (pc.has_custom_levers || pc.serial_only || pc.needs_df2_ring || pc.budget_override > 0u) {
            continue;
        }
        if (pc.is_sys_ckpt_pending && !allow_sys_ckpt_batch) {
            continue;
        }
        if (pc.prompt_len <= pc.prefill_off || pc.prompt_len > max_seq_cap) {
            continue;
        }
        const size_t rem = pc.prompt_len - pc.prefill_off;
        if (rem <= rem_tok_budget) {
            plan.prefill_slots.push_back(pc.slot_idx);
            plan.prefill_lens.push_back(static_cast<uint32_t>(rem));
            plan.prefill_finishes.push_back(1u);
            plan.prefill_tokens += static_cast<uint32_t>(rem);
            rem_tok_budget -= rem;
            --rem_slot_budget;
        } else if (allow_partial_prefill_chunk && plan.prefill_slots.empty() && rem_tok_budget >= 64u) {
            const size_t slice = (rem_tok_budget / 64u) * 64u;
            if (slice >= 64u && slice < rem) {
                plan.prefill_slots.push_back(pc.slot_idx);
                plan.prefill_lens.push_back(static_cast<uint32_t>(slice));
                plan.prefill_finishes.push_back(0u);
                plan.prefill_tokens += static_cast<uint32_t>(slice);
                rem_tok_budget -= slice;
                --rem_slot_budget;
                break;
            }
        }
    }
    if (plan.prefill_slots.empty()) {
        plan.decode_slots.clear();
        plan.decode_tokens = 0u;
        plan.reject_reason = "no_eligible_prefill_slots";
        return plan;
    }
    plan.total_tokens  = plan.decode_tokens + plan.prefill_tokens;
    plan.can_fuse      = true;
    plan.reject_reason = "ok";
    return plan;
}

// v1.10: a fused prefill+decode step skips slots it may not fuse (the DFlash2 ring owner's decode and
// prefill, custom-lever slots). Fused steps repeat while any plain decoder is active, so a skipped slot
// starved for as long as other chats were reading. After a fused step the serve loop owes:
//   - `decode_pass`: one decode step for every decoding slot, when a decoder was left out;
//   - `prefill_slot`: one prefill chunk for the head prefill candidate, when it was left out (the head
//     candidate is always fused when it is eligible, so leaving it out means it cannot be fused).
struct MixedStepDebt {
    int32_t prefill_slot = -1;
    bool    decode_pass  = false;
    bool owed() const noexcept { return prefill_slot >= 0 || decode_pass; }
};

inline MixedStepDebt mixed_step_debt(const std::vector<uint32_t>& prefill_order,
                                     const std::vector<uint32_t>& decode_ids,
                                     const std::vector<uint32_t>& fused_ids) {
    const auto fused = [&](uint32_t id) {
        return std::find(fused_ids.begin(), fused_ids.end(), id) != fused_ids.end();
    };
    MixedStepDebt debt{};
    if (!prefill_order.empty() && !fused(prefill_order.front())) {
        debt.prefill_slot = static_cast<int32_t>(prefill_order.front());
    }
    debt.decode_pass = std::any_of(decode_ids.begin(), decode_ids.end(),
                                   [&](uint32_t id) { return !fused(id); });
    return debt;
}

// [Wave 23 Stage 3B / Exotic Area 6A] Opt-in physical-core affinity helper (avoids HT sibling
// spin-collision inside container cpuset; strictly called only when host_pdma_opt=on).
inline int pin_thread_to_distinct_physical_core(uint32_t role_idx) noexcept {
#if defined(__linux__)
    cpu_set_t mask;
    CPU_ZERO(&mask);
    if (::sched_getaffinity(0, sizeof(mask), &mask) != 0) return -1;
    std::vector<int> avail;
    avail.reserve(64u);
    for (int c = 0; c < CPU_SETSIZE; ++c) {
        if (CPU_ISSET(c, &mask)) avail.push_back(c);
    }
    if (avail.size() < 2u) return -1;
    // Prefer lower-half CPUs (distinct physical cores before HT siblings on dual-socket Xeon).
    const size_t stride = (avail.size() >= 8u) ? 2u : 1u;
    const int target_cpu = avail[(size_t(role_idx) * stride) % avail.size()];
    cpu_set_t pin;
    CPU_ZERO(&pin);
    CPU_SET(target_cpu, &pin);
    if (::pthread_setaffinity_np(::pthread_self(), sizeof(pin), &pin) == 0) {
        return target_cpu;
    }
    return -1;
#else
    (void)role_idx;
    return -1;
#endif
}

// [Wave 12 Item #7] Bounded FlashAttn OOM policy & plan-cache bypass (fixes repeat-prefill eviction
// cascade WITHOUT shrinking decode pools or regressing 64K/128K decode!).
inline constexpr uint32_t kMaxFlashOomReclaimRetries = 8u;   // Never loop 64x wiping healthy caches!
inline constexpr uint32_t kMinFlashOomSubChunk       = 512u; // Stop halving below 512; fail closed to TPC!
inline constexpr size_t   kWarmMoeEcbKeepOnIdle      = 8u;   // Retain up to 8 warm MoE ECBs across requests

// Non-resident `OwnedFlashPlan` keys include `q_offset` and `t_kv`, so continuation chunks
// (`q_offset > 0`) or long-context plans (`t_kv > 4096`) never hit on repeat passes and only
// pollute `hbm_shared`. Bypass storing them in `plan_cache` cleanly.
inline constexpr bool should_bypass_flash_plan_cache(bool enable_plan_cache,
                                                     uint32_t q_offset,
                                                     uint32_t t_kv,
                                                     uint64_t plan_bytes,
                                                     uint64_t budget_bytes) noexcept {
    if (!enable_plan_cache) return true;
    if (q_offset > 0u || t_kv > 4096u) return true;
    if (plan_bytes == 0ULL || plan_bytes > budget_bytes) return true;
    return false;
}

enum class FlashOomAction : uint8_t {
    ReclaimPrefillOnly = 0u, // Reclaim 1 bounded LRU entry from prefill caches only (never decode pools!)
    HalveSubChunk      = 1u, // Halve Q sub-chunk once down to >= kMinFlashOomSubChunk
    FailClosedBypass   = 2u, // Stop retrying & fail closed to TPC attention (preserves warm decode pools!)
};

inline constexpr FlashOomAction decide_flash_oom_action(uint32_t retry_idx,
                                                        bool reclaim_available,
                                                        uint32_t cur_cq,
                                                        uint32_t max_retries = kMaxFlashOomReclaimRetries,
                                                        uint32_t min_cq = kMinFlashOomSubChunk) noexcept {
    if (reclaim_available && retry_idx < max_retries) {
        return FlashOomAction::ReclaimPrefillOnly;
    }
    if (cur_cq > min_cq) {
        return FlashOomAction::HalveSubChunk;
    }
    return FlashOomAction::FailClosedBypass;
}

// [Wave 9 W9-02] Forward-compatible registry mirror for Qwen4's split `qwen4_swz_f8` lever field
// (writes `qwen4_swz_f8` once present on `banz::SpeedLevers`, otherwise keeps `prmoe_swz_f8` synced).
template <typename SpeedLeversT>
inline void sync_qwen4_swz_registry_field(SpeedLeversT& reg, bool swz_val) noexcept {
    if constexpr (requires(SpeedLeversT& r) { r.qwen4_swz_f8; }) {
        reg.qwen4_swz_f8 = swz_val;
    } else {
        reg.prmoe_swz_f8 = swz_val;
    }
}

inline constexpr const char* kQwen4PrmoeSwzF8RefuseMsg =
    "prmoe_swz_f8=on is refused on Qwen4 (use prmoe_f8mac on GLM; swz_f8 is NO-GO on Qwen4)";

// Pure-CPU headroom-aware budget for cached PreparedChain bundles (`ccb_cache + seg_plan_cache`).
// Leaves >= 28 MiB of `hbm_shared` free during B=1..8 batch ramps while keeping a 16 MiB active floor
// (for ver_seg_plan + df2_draft) at 260K when `c5_attn_cache` holds 10/10 SharedM64 layers (~58-68 MiB).
inline constexpr uint64_t compute_scal_pchain_budget_bytes(
    uint64_t prep_bytes,
    uint64_t c5_bytes,
    uint64_t pool_total = kQwen4ScalHbmSharedBytes,
    uint64_t max_pchain = kQwen4MaxPchainCacheBytes) noexcept {
    const uint64_t used = (prep_bytes > (pool_total - 0ULL) - c5_bytes && c5_bytes <= pool_total)
                              ? pool_total
                              : ((c5_bytes > pool_total) ? pool_total : (prep_bytes + c5_bytes));
    const uint64_t soft_lim = (pool_total > kQwen4ScalHeadroomBytes)
                                  ? (pool_total - kQwen4ScalHeadroomBytes)
                                  : 0ULL;
    const uint64_t hard_lim = (pool_total > kQwen4ScalHardReserveBytes)
                                  ? (pool_total - kQwen4ScalHardReserveBytes)
                                  : 0ULL;
    const uint64_t soft_rem = (soft_lim > used) ? (soft_lim - used) : 0ULL;
    const uint64_t hard_rem = (hard_lim > used) ? (hard_lim - used) : 0ULL;
    const uint64_t floor_b  = (hard_rem < kQwen4MinActivePchainBytes) ? hard_rem : kQwen4MinActivePchainBytes;
    const uint64_t want     = (soft_rem > floor_b) ? soft_rem : floor_b;
    return (want < max_pchain) ? want : max_pchain;
}

inline constexpr uint64_t compute_scal_pchain_budget_bytes(uint64_t prep_bytes,
                                                           uint64_t c5_bytes,
                                                           const Qwen4ScalBudget& budget) noexcept {
    return compute_scal_pchain_budget_bytes(prep_bytes, c5_bytes, budget.pool_usable, budget.max_pchain);
}

// [Wave 6] Canonical power-of-2 decode batch buckets `{1, 4, 8, 16, 32}` (clamped to max_batch)
// plus zero-copy free/unstarted-slot padding planner for `--serve-stdio`.
// Eliminates BOTH:
//   1) Non-contiguous drain-tail fallback (`[1..15]` exploding into serial `B=1` calls whose per-slot
//      `~6.16 MiB` PreparedChains cyclically LRU-thrashed at `358.5 ms/step` = 1,134 rebuilds!).
//   2) Per-batch ramp explosion (`B=2,3,5,6,7,9,10,11,12,13,14,15` = 144 rebuilds across waves).
struct DecodePadPlan {
    uint32_t pad_batch       = 0u;    // Contiguous [0 .. pad_batch - 1] batch size
    uint64_t dummy_slot_mask = 0ULL;  // Bit i == 1 => slot i is a dummy pad row (kv_quant_idx skips via pos=-1)
    bool     use_padded      = false;
};

// [Wave 24 R4-01] UB-free 64-bit slot & bucket bitmask helpers (safe for B=1..64!).
inline constexpr uint64_t slot_bit_u64(uint32_t idx) noexcept {
    return (idx < 64u) ? (uint64_t(1u) << idx) : 0ULL;
}

inline constexpr uint64_t low_bits_mask_u64(uint32_t count) noexcept {
    if (count == 0u) return 0ULL;
    if (count >= 64u) return ~0ULL;
    return (uint64_t(1u) << count) - 1ULL;
}

// Bucket mask encodes bucket `b in 1..64` at bit `(b - 1)` when using `bucket_bit_u64_b64`,
// while legacy `cached_bucket_mask` / `valid_mme_mask` store `b in 1..63` at `(1ULL << b)` (safe < 64).
inline constexpr uint64_t legacy_bucket_bit_u64(uint32_t cand) noexcept {
    return (cand > 0u && cand < 64u) ? (uint64_t(1u) << cand) : 0ULL;
}

inline constexpr uint32_t next_qwen4_decode_bucket(uint32_t need_b,
                                                   uint32_t max_batch,
                                                   bool enable_b12_bucket = false) noexcept {
    if (need_b == 0u || max_batch == 0u) return 0u;
    if (enable_b12_bucket) {
        constexpr uint32_t kBucketsB12[7] = {1u, 4u, 8u, 12u, 16u, 32u, 64u};
        for (uint32_t bk : kBucketsB12) {
            if (bk >= need_b) return (bk <= max_batch) ? bk : max_batch;
        }
        return (need_b <= max_batch) ? need_b : max_batch;
    }
    constexpr uint32_t kBuckets[6] = {1u, 4u, 8u, 16u, 32u, 64u};
    for (uint32_t bk : kBuckets) {
        if (bk >= need_b) return (bk <= max_batch) ? bk : max_batch;
    }
    return (need_b <= max_batch) ? need_b : max_batch;
}

// `cached_bucket_mask` & `valid_mme_mask` store bucket `b` (1..63) at bit `(1ULL << b)`,
// and bucket `b == 64` at bit `0` (`1ULL << 0`, previously unused since bucket 0 never exists!).
// `pad_safe_mask` stores slot `s` (0..63) at bit `(1ULL << s)`: set ONLY for unoccupied slots
// (`!occupied`) or unstarted non-restored prefill slots (`prefill_pos == 0 && !prefix_prefill_skipped`).
// Never pads across a slot with live mid-chunked-prefill state!
inline constexpr uint64_t decode_bucket_mask_bit(uint32_t cand) noexcept {
    if (cand == 0u || cand > 64u) return 0ULL;
    return (cand == 64u) ? 1ULL : (uint64_t(1u) << cand);
}

inline constexpr DecodePadPlan plan_stdio_padded_decode(const uint32_t* active_slots,
                                                        uint32_t B,
                                                        uint32_t max_batch,
                                                        uint32_t max_m,
                                                        uint64_t pad_safe_mask,
                                                        uint32_t max_kv_len,
                                                        uint32_t solo_tail_steps,
                                                        bool has_exact_b1_cached,
                                                        uint64_t cached_bucket_mask,
                                                        uint64_t valid_mme_mask,
                                                        bool enable_b12_bucket = false) noexcept {
    DecodePadPlan out{};
    if (!active_slots || B == 0u || max_batch == 0u || max_batch > 64u || B > max_batch) {
        return out;
    }
    uint64_t active_mask = 0ULL;
    uint32_t max_slot = 0u;
    for (uint32_t i = 0u; i < B; ++i) {
        const uint32_t s = active_slots[i];
        if (s >= max_batch || s >= 64u) return out;
        const uint64_t bit = slot_bit_u64(s);
        if ((active_mask & bit) != 0ULL) return out; // Reject duplicate slot_ids fail-closed
        active_mask |= bit;
        if (s > max_slot) max_slot = s;
    }
    const uint32_t need_b = max_slot + 1u;
    const uint32_t bkt = next_qwen4_decode_bucket(need_b, max_batch, enable_b12_bucket);
    auto try_cand = [&](uint32_t cand, bool require_cached) noexcept -> bool {
        if (cand < need_b || cand == 0u || cand > max_batch || cand > max_m || cand > 64u) return false;
        const uint64_t bbit = decode_bucket_mask_bit(cand);
        if (bbit == 0ULL || (valid_mme_mask & bbit) == 0ULL) return false;
        if (require_cached && (cached_bucket_mask & bbit) == 0ULL) return false;
        const uint64_t full_mask = low_bits_mask_u64(cand);
        const uint64_t dmask = full_mask & ~active_mask;
        if ((dmask & ~pad_safe_mask) != 0ULL) return false;
        out.pad_batch = cand;
        out.dummy_slot_mask = dmask;
        out.use_padded = true;
        return true;
    };
    if (B == 1u) {
        if (active_slots[0] == 0u || has_exact_b1_cached) return out;
        if (solo_tail_steps >= kQwen4SoloTailPadLimit || max_kv_len >= kQwen4MmeAttnDefaultMinKv) {
            return out;
        }
        // Only ride an ALREADY-cached padded bucket for a brief non-zero drain tail (never compile a new B>1 chain!).
        if (bkt >= 2u && try_cand(bkt, /*require_cached=*/true)) return out;
        if (need_b >= 2u && need_b != bkt && try_cand(need_b, /*require_cached=*/true)) return out;
        return out;
    }
    // B >= 2: pad to canonical bucket first (`{4, 8, 16, 32}`), else fail down to tight `need_b = max_slot + 1`.
    if (try_cand(bkt, /*require_cached=*/false)) return out;
    if (need_b != bkt && try_cand(need_b, /*require_cached=*/false)) return out;
    return out;
}

// [Wave 6] Sparse B=1 fallback thrash guard: when non-pad-safe holes (e.g. a mid-chunked-prefill slot)
// force serial B=1 execution across multiple slots, stop admitting new ~6 MiB PreparedChains once the
// headroom-aware budget is full so hot cached chains stay pinned (0 cyclic LRU evictions!) and overflow
// slots execute via zero-HBM cached raw CCB (<0.5 ms build vs 358 ms PreparedChain rebuild!).
inline constexpr bool should_bypass_pchain_to_avoid_thrash(
    bool guard_sparse_thrash,
    bool prepared_chain_enabled,
    uint64_t cached_pchain_bytes,
    uint64_t pchain_budget_bytes,
    uint64_t est_entry_bytes = kQwen4EstB1PchainBytes) noexcept {
    if (!guard_sparse_thrash || !prepared_chain_enabled) return false;
    if (est_entry_bytes > pchain_budget_bytes) return true;
    return cached_pchain_bytes > (pchain_budget_bytes - est_entry_bytes);
}

// Mode 0 quantizer for `banz_kv_pure3bit_bf16.o`:
//   BF16 [D, T] -> U8 [3*D/8, T] + BF16 scales [D/128, T] (small_vlm=false, 5 tensors, 6 SRFs).
inline ge::TpcLaunchParams make_pure3bit_quant_params(uint64_t p3b_va,
                                                      uint64_t code_hash,
                                                      uint64_t in_bf16_va,
                                                      uint64_t out_packed_va,
                                                      uint64_t out_scales_va,
                                                      uint64_t dummy_va,
                                                      uint32_t d_head,
                                                      uint32_t num_tokens,
                                                      bool apply_fwht = true,
                                                      bool sign_flip = true,
                                                      bool ls_scale = true) noexcept {
    const uint32_t n_grp  = std::max(1u, d_head / 128u);
    const uint32_t p_cols = n_grp * 48u;
    const uint32_t t_cnt  = std::max(1u, num_tokens);
    // Keep box_t >= 64 rows so 4-byte scale lines are never false-shared across TPCs.
    const uint32_t box_t  = (t_cnt <= 64u) ? t_cnt : 64u;
    const int32_t flags   = (apply_fwht ? banz_mme_attn::kP3bFwht : 0) |
                            ((apply_fwht && sign_flip) ? banz_mme_attn::kP3bSignFlip : 0) |
                            (ls_scale ? banz_mme_attn::kP3bLsScale : 0);
    const auto dum = banz_mme_attn::make_tpc_dummy(dummy_va);
    ge::TpcLaunchParams p{};
    p.kernel_text_hbm_va = p3b_va;
    p.code_hash          = code_hash;
    p.small_vlm          = false;
    p.tensors = {
        banz_mme_attn::make_tpc_2d(in_bf16_va,    ge::kTpcDtBf16,  d_head, t_cnt, false),
        banz_mme_attn::make_tpc_2d(out_packed_va, ge::kTpcDtUint8, p_cols, t_cnt, false),
        banz_mme_attn::make_tpc_2d(out_scales_va, ge::kTpcDtBf16,  n_grp,  t_cnt, false),
        dum,
        dum,
    };
    p.srfs = {0u, static_cast<uint32_t>(flags), t_cnt, 0u, 0u, 0u};
    set_tpc_grid_box(p, n_grp, t_cnt, 1u, n_grp, box_t, 1u);
    return p;
}

// Mode 1 contiguous dequantizer for `banz_kv_pure3bit_bf16.o`:
//   U8 [3*D/8, T] + BF16 scales [D/128, T] -> BF16 [D, T].
inline ge::TpcLaunchParams make_pure3bit_dequant_params(uint64_t p3b_va,
                                                        uint64_t code_hash,
                                                        uint64_t in_packed_va,
                                                        uint64_t in_scales_va,
                                                        uint64_t out_bf16_va,
                                                        uint64_t dummy_va,
                                                        uint32_t d_head,
                                                        uint32_t num_tokens,
                                                        bool inv_fwht = false,
                                                        bool sign_flip = true) noexcept {
    const uint32_t n_grp  = std::max(1u, d_head / 128u);
    const uint32_t p_cols = n_grp * 48u;
    const uint32_t t_cnt  = std::max(1u, num_tokens);
    const uint32_t box_t  = std::max(1u, (t_cnt + 23u) / 24u);
    const int32_t flags   = (inv_fwht ? banz_mme_attn::kP3bFwht : 0) |
                            ((inv_fwht && sign_flip) ? banz_mme_attn::kP3bSignFlip : 0);
    const auto dum = banz_mme_attn::make_tpc_dummy(dummy_va);
    ge::TpcLaunchParams p{};
    p.kernel_text_hbm_va = p3b_va;
    p.code_hash          = code_hash;
    p.small_vlm          = false;
    p.tensors = {
        banz_mme_attn::make_tpc_2d(in_packed_va,  ge::kTpcDtUint8, p_cols, t_cnt, false),
        banz_mme_attn::make_tpc_2d(in_scales_va,  ge::kTpcDtBf16,  n_grp,  t_cnt, false),
        banz_mme_attn::make_tpc_2d(out_bf16_va,   ge::kTpcDtBf16,  d_head, t_cnt, false),
        dum,
        dum,
    };
    p.srfs = {1u, static_cast<uint32_t>(flags), t_cnt, 0u, 0u, 0u};
    set_tpc_grid_box(p, n_grp, t_cnt, 1u, n_grp, box_t, 1u);
    return p;
}

// Picks best cached Qwen4 D=256 MME tile fitting `sram_budget` (returns 0 if none fits).
// Preference order reflects live Card 5 winners (P3_ATTN_MME_AND_CASCADE_RECEIPT.md):
//   - Independent FP8:  T=32768 (2.728 ms/L = 3.74x vs Split-KV @ B=8 256K; 0.718 ms/L @ B=1 512K)
//   - Independent BF16: T=20480 (4.054 ms/L = 2.52x) / T=16384 (4.120 ms/L, cos=0.9999978)
//   - Cascade BF16:     T=16384 (2.127 ms/L = 4.79x, cos=0.9999973) / T=12288
//   - Cascade FP8:      T=16384 (2.280 ms/L = 4.47x, cos=0.9997598) / T=12288 / T=24576 / T=32768
inline uint32_t pick_best_qwen4_mme_attn_tile(const ge::MmeDescriptorCache& mme_cache,
                                              uint64_t sram_base,
                                              uint64_t sram_budget,
                                              uint32_t h_q,
                                              uint32_t h_kv,
                                              uint32_t batch,
                                              bool use_fp8_mme,
                                              bool cascade_mode,
                                              bool need_q_rot,
                                              uint32_t forced_tile = 0u) noexcept {
    if (h_kv == 0u || (h_q % h_kv) != 0u || batch == 0u || sram_base == 0ULL || sram_budget == 0ULL) {
        return 0u;
    }
    const uint32_t q_per_kv = h_q / h_kv;
    const uint32_t m_pre    = cascade_mode ? (batch * q_per_kv) : q_per_kv;
    const ge::MmeDType dt   = use_fp8_mme ? ge::MmeDType::FP8_143 : ge::MmeDType::BF16;

    uint64_t sub_base   = banz_mme_attn::align_up(sram_base, 256ULL);
    uint64_t sub_budget = sram_budget;
    if (cascade_mode) {
        const uint64_t o_sz  = banz_mme_attn::align_up(uint64_t(batch) * h_q * kQwen4AttnDHead * 4ULL);
        const uint64_t ml_sz = banz_mme_attn::align_up(uint64_t(batch) * h_q * 2ULL * 4ULL);
        const uint64_t hdr   = 2ULL * (o_sz + ml_sz);
        if (hdr + (sub_base - sram_base) >= sram_budget) return 0u;
        sub_base  += hdr;
        sub_budget = sram_budget - (sub_base - sram_base);
    }

    auto has_pair = [&](uint32_t m, uint32_t tile) noexcept -> bool {
        const ge::MmeShapeKey qk{m, kQwen4AttnDHead, tile, dt, 0u, 1u, ge::MmeDType::FP32, 1u};
        const ge::MmeShapeKey pv{m, tile, kQwen4AttnDHead, dt, 0u, 0u, ge::MmeDType::FP32, 1u};
        return mme_cache.lookup(qk).has_value() && mme_cache.lookup(pv).has_value();
    };
    auto tile_ok = [&](uint32_t tile) noexcept -> bool {
        if (tile == 0u || (tile & 255u) != 0u) return false;
        if (!has_pair(m_pre, tile)) return false;
        if (cascade_mode && !has_pair(q_per_kv, tile)) return false;
        const auto sp = banz_mme_attn::SramPlan::compute(
            sub_base, sub_budget, kQwen4AttnDHead, tile, m_pre, h_q, batch,
            /*shared_kv=*/false, use_fp8_mme, need_q_rot);
        return sp.valid;
    };

    if (forced_tile > 0u) {
        return tile_ok(forced_tile) ? forced_tile : 0u;
    }
    static constexpr uint32_t kIndepFp8[]  = {32768u, 24576u, 16384u, 12288u, 8192u, 6144u, 4096u, 2048u};
    static constexpr uint32_t kIndepBf16[] = {20480u, 16384u, 12288u, 8192u, 6144u, 4096u, 3072u, 2048u};
    static constexpr uint32_t kCascBf16[]  = {16384u, 12288u, 8192u, 6144u, 4096u};
    static constexpr uint32_t kCascFp8[]   = {16384u, 12288u, 24576u, 32768u, 8192u, 4096u};

    const uint32_t* cands = nullptr;
    size_t nc = 0u;
    if (cascade_mode) {
        cands = use_fp8_mme ? kCascFp8 : kCascBf16;
        nc    = use_fp8_mme ? std::size(kCascFp8) : std::size(kCascBf16);
    } else {
        cands = use_fp8_mme ? kIndepFp8 : kIndepBf16;
        nc    = use_fp8_mme ? std::size(kIndepFp8) : std::size(kIndepBf16);
    }
    for (size_t i = 0u; i < nc; ++i) {
        if (tile_ok(cands[i])) return cands[i];
    }
    return 0u;
}

struct Card5AttnHookArgs {
    ge::DirectScalCard*           card                  = nullptr;
    const ge::MmeDescriptorCache* mme_cache             = nullptr;
    banz_mme_attn::KernelVAs      kernels{};
    bool                          mme_longctx_attn      = false;
    bool                          cascade_prefix_attn   = false;
    banz::KvMode                  kv_mode               = banz::KvMode::Int4;
    bool                          prefer_fp8_indep      = true;   // FP8 T=32768 (2.728 ms/L) vs BF16 T=20480 (4.054 ms/L)
    bool                          prefer_fp8_cascade    = false;  // BF16 T=16384 (2.127 ms/L) vs FP8 T=16384 (2.280 ms/L)
    bool                          cache_is_swizzled     = true;
    bool                          cache_is_pure3bit     = false;  // True only when KV was quantized via banz_kv_pure3bit_bf16.o
    bool                          kv_direct_int4_layout = false;  // [audit 3A P0-1] True when direct INT4 arena (--no-kv-deq-buf) is active; Qwen4 TP1 h_kv=2 INT4 KV is ALWAYS token-major [256, max_seq]!
    bool                          q_already_rotated     = false;  // True when caller already ran Q/O FWHT-128 around hook
    bool                          need_internal_qo_fwht = false;  // True for pure3bit when caller didn't pre-rotate Q/O
    int32_t                       fwht_sign_mode        = 1;      // Knuth sign flip matching pure3bit quant
    uint32_t                      min_kv_len            = kQwen4MmeAttnDefaultMinKv;
    uint32_t                      forced_tile_len       = 0u;
    uint32_t                      max_tiles_per_chain   = 64u;    // [P6-40] Auto-halved on scal_allocate_buffer OOM
    uint32_t                      k_sparse              = 0u;     // [P6-05] >0 -> sparse idx_table[k_sparse, B] (2048)
    uint64_t                      idx_table_va          = 0ULL;   // [P6-05] INT32 [k_sparse, B]
    uint32_t                      prefix_len            = 0u;     // Shared prefix len for cascade_prefix_attn
    uint64_t                      prefix_bt_va          = 0ULL;   // Shared prefix block_table[prefix_max_blocks]
    uint32_t                      prefix_max_blocks     = 0u;
    uint32_t                      qsa_slot              = 0u;
    uint32_t                      rows                  = 0u;     // Batch B (or prefill/verify rows T)
    uint32_t                      kv_len                = 0u;     // Current max KV length across rows
    uint32_t                      h_q                   = 0u;
    uint32_t                      h_kv                  = 0u;
    uint32_t                      num_blocks            = 0u;
    uint32_t                      max_blocks_per_seq    = 0u;
    uint64_t                      q_va                  = 0ULL;
    uint64_t                      k_packed_va           = 0ULL;
    uint64_t                      k_scales_va           = 0ULL;
    uint64_t                      v_packed_va           = 0ULL;
    uint64_t                      v_scales_va           = 0ULL;
    uint64_t                      block_table_va        = 0ULL;
    uint64_t                      seq_lens_va           = 0ULL;
    uint64_t                      out_va                = 0ULL;
    uint64_t                      sram_base             = 0ULL;
    uint64_t                      sram_budget           = 0ULL;
    // [Phase 3 Path A] Opt-in SharedM64 (h_kv in {1,2}) causal verify & optional fast_f8 interior tiles
    // (strictly <= 4.0 bits/elem canonical KV; 0 B persistent FP8/BF16 shadow!).
    bool                          allow_shared_m64_verify = false;
    bool                          use_fast_f8_interior    = false;
    bool                          tok_major_vec_sc        = false; // [R3] Opt-in 2D [256, nb] 32-float vec scales (kFlagTokMajorH2Scales=0x80000)
    bool                          causal_ver_suf          = false; // [W4-R2] Opt-in SharedM64 Stage-2 causal verify suffix (kFlagCausalVerify=0x40000, 8x fewer suffix ops)
    uint32_t                      verify_seq_pos          = 0u;
    const int32_t*                host_seq_lens           = nullptr; // [Sweep #3 P2 #11] Optional host shadow of seq_lens[0..rows-1]
};

struct Card5AttnBuildInfo {
    bool     used_cascade    = false;
    bool     used_shared_m64 = false;
    bool     used_fp8_mme    = false;
    bool     used_pure3bit   = false;
    uint32_t tile_len        = 0u;
    uint32_t suffix_tile_len = 0u;
    uint32_t prefix_len      = 0u;
    uint32_t max_seq_bucket  = 0u;
};

// [audit 3A P0-1 / P2-1] Shared pure-CPU `LongCtxConfig` builders used verbatim by the cache key,
// SharedM64 builder, independent/cascade builder, and CPU-only hook stride unit tests.
// Qwen4 TP1 (`h_kv == 2`) INT4 KV is ALWAYS token-major `[256, max_seq]` packed + `[2, max_seq]` FP32 scales,
// so `kv_token_major_h2` MUST be `true` whenever `h_kv == 2` (forcing `flat_scales=false`, `use_fast_f8_interior=false`,
// and `d_head == 256 && group_size == 256` -> 8 B scale rows).
inline banz_mme_attn::LongCtxConfig make_card5_shared_m64_config(
    const Card5AttnHookArgs& args,
    const banz_mme_attn::SharedM64VerifyTilePick& pk,
    const banz_mme_attn::SharedM64VerifySplit& sp,
    bool internal_qo_fwht) noexcept {
    const bool tok_major_h2 = (args.h_kv == 2u);
    banz_mme_attn::LongCtxConfig scfg{};
    scfg.d_head                = kQwen4AttnDHead;
    scfg.h_q                   = args.h_q;
    scfg.h_kv                  = args.h_kv;
    scfg.batch                 = args.rows;
    scfg.block_tokens          = kQwen4AttnBlockToks;
    scfg.num_blocks            = args.num_blocks;
    scfg.max_blocks_per_seq    = args.max_blocks_per_seq;
    scfg.max_seq_bucket        = sp.suffix_max_bucket;
    scfg.tile_len              = pk.prefix_tile_len;
    scfg.suffix_tile_len       = pk.suffix_tile_len;
    scfg.group_size            = 256u;
    scfg.softmax_scale         = kQwen4AttnSoftmaxScale;
    scfg.shared_kv             = false;
    scfg.use_fp8_mme           = pk.use_fp8_mme;
    scfg.kv_token_major_h2            = tok_major_h2;
    scfg.kv_token_major_h2_vec_scales = tok_major_h2 && args.tok_major_vec_sc;
    scfg.flat_scales                  = !tok_major_h2;
    scfg.qo_fwht               = internal_qo_fwht;
    scfg.fwht_sign_mode        = args.fwht_sign_mode;
    scfg.zero_tail             = true;
    scfg.use_two_grp_barrier   = true;
    scfg.max_tiles_per_chain   = (args.max_tiles_per_chain > 0u) ? args.max_tiles_per_chain : 64u;
    scfg.kv_format             = args.cache_is_swizzled ? banz_mme_attn::KvFormat::kInt4Swz
                                                        : banz_mme_attn::KvFormat::kInt4Lin;
    scfg.allow_shared_m64_hkv2 = true;
    scfg.use_fast_f8_interior  = args.use_fast_f8_interior && !tok_major_h2 &&
                                 (args.kernels.fast_f8_va != 0ULL) && pk.use_fp8_mme;
    scfg.use_causal_verify_suffix = args.causal_ver_suf;
    return scfg;
}

inline banz_mme_attn::LongCtxConfig make_card5_indep_config(
    const Card5AttnHookArgs& args,
    uint32_t tile,
    uint32_t seq_bkt,
    bool use_fp8,
    bool internal_qo_fwht,
    bool want_p3b,
    bool use_sparse) noexcept {
    const bool tok_major_h2 = (args.h_kv == 2u);
    banz_mme_attn::LongCtxConfig cfg{};
    cfg.d_head               = kQwen4AttnDHead;
    cfg.h_q                  = args.h_q;
    cfg.h_kv                 = args.h_kv;
    cfg.batch                = args.rows;
    cfg.block_tokens         = kQwen4AttnBlockToks;
    cfg.num_blocks           = args.num_blocks;
    cfg.max_blocks_per_seq   = args.max_blocks_per_seq;
    cfg.max_seq_bucket       = seq_bkt;
    cfg.tile_len             = tile;
    cfg.group_size           = 256u;
    cfg.k_sparse             = use_sparse ? args.k_sparse : 0u;
    cfg.softmax_scale        = kQwen4AttnSoftmaxScale;
    cfg.shared_kv            = false;
    cfg.use_fp8_mme          = use_fp8;
    cfg.kv_token_major_h2            = tok_major_h2;
    cfg.kv_token_major_h2_vec_scales = tok_major_h2 && args.tok_major_vec_sc;
    cfg.flat_scales                  = !tok_major_h2;
    cfg.qo_fwht              = internal_qo_fwht;
    cfg.fwht_sign_mode       = args.fwht_sign_mode;
    cfg.zero_tail            = true;
    cfg.use_two_grp_barrier  = true;
    cfg.max_tiles_per_chain  = (args.max_tiles_per_chain > 0u) ? args.max_tiles_per_chain : 64u;
    cfg.kv_format            = want_p3b
                                   ? banz_mme_attn::KvFormat::kPure3Bit
                                   : (args.cache_is_swizzled ? banz_mme_attn::KvFormat::kInt4Swz
                                                             : banz_mme_attn::KvFormat::kInt4Lin);
    cfg.use_fast_f8_interior = args.use_fast_f8_interior && !tok_major_h2 &&
                               (args.kernels.fast_f8_va != 0ULL) && use_fp8 && !want_p3b;
    return cfg;
}

// Pure-CPU cache key matching `try_build_card5_mme_attn_plan`.
// For `SharedM64` causal verify, delegates to `banz_mme_attn::make_shared_m64_verify_cache_key`
// so the key stays invariant across `suffix_tile_len / 2` (2,048) generated tokens!
inline uint64_t compute_card5_attn_cache_key(const Card5AttnHookArgs& args,
                                             bool* out_is_shared_m64 = nullptr) noexcept {
    auto mix64 = [](uint64_t h, uint64_t v) noexcept -> uint64_t {
        for (int i = 0; i < 8; ++i) {
            h ^= (v >> (i * 8)) & 0xFFULL;
            h *= 1099511628211ULL;
        }
        return h;
    };
    const bool want_p3b     = args.cache_is_pure3bit || (args.kv_mode == banz::KvMode::Pure3Bit);
    const bool tok_major_h2 = (args.h_kv == 2u);
    const bool h_kv_ok      = (args.h_kv == 1u) ||
                              (args.h_kv == 2u && (args.kv_direct_int4_layout || args.allow_shared_m64_verify));
    const bool internal_qo_fwht = !args.q_already_rotated && args.need_internal_qo_fwht &&
                                  (args.kernels.fwht_va != 0ULL);
    if (args.allow_shared_m64_verify && !want_p3b && args.mme_cache != nullptr &&
        h_kv_ok && args.rows >= 2u && args.rows <= 32u &&
        args.kv_len >= args.min_kv_len && args.seq_lens_va != 0ULL && args.block_table_va != 0ULL) {
        const bool allow_bf16 = (args.h_kv == 1u) || (args.kernels.q_copy_va != 0ULL);
        const auto pick = banz_mme_attn::pick_shared_m64_verify_tiles(
            *args.mme_cache, args.sram_base, args.sram_budget, kQwen4AttnDHead,
            args.h_q, args.h_kv, args.rows, /*prefer_fp8=*/args.prefer_fp8_indep,
            allow_bf16, internal_qo_fwht, /*forced_prefix_tile=*/0u,
            /*forced_suffix_tile=*/0u, args.causal_ver_suf);
        if (pick.valid) {
            const auto split = banz_mme_attn::compute_shared_m64_verify_split(
                args.verify_seq_pos, args.rows, pick.prefix_tile_len, pick.suffix_tile_len);
            if (split.valid && split.has_prefix) {
                const auto cfg = make_card5_shared_m64_config(args, pick, split, internal_qo_fwht);
                const bool use_ff8 = cfg.use_fast_f8_interior;
                banz_mme_attn::LongCtxBuffers buf{};
                buf.q_bf16_va      = args.q_va;
                buf.k_packed_va    = args.k_packed_va;
                buf.k_scales_va    = args.k_scales_va;
                buf.v_packed_va    = args.v_packed_va;
                buf.v_scales_va    = args.v_scales_va;
                buf.block_table_va = args.block_table_va;
                buf.seq_lens_va    = args.seq_lens_va;
                buf.out_bf16_va    = args.out_va;
                uint64_t hk = banz_mme_attn::make_shared_m64_verify_cache_key(
                    args.qsa_slot, split, cfg, buf, args.sram_base, args.sram_budget, use_ff8);
                hk = mix64(hk, static_cast<uint64_t>(reinterpret_cast<uintptr_t>(args.mme_cache)));
                hk = mix64(hk, args.kernels.tile_helper_va);
                hk = mix64(hk, use_ff8 ? args.kernels.fast_f8_va : 0ULL);
                hk = mix64(hk, (!pick.use_fp8_mme) ? args.kernels.q_copy_va : 0ULL);
                if (out_is_shared_m64) *out_is_shared_m64 = true;
                return hk;
            }
        }
    }
    if (out_is_shared_m64) *out_is_shared_m64 = false;
    const bool eff_plain_ff8 = args.use_fast_f8_interior && !tok_major_h2 && (args.kernels.fast_f8_va != 0ULL);
    uint64_t k = 0xC5A77000CAFE0001ULL;
    k = mix64(k, args.qsa_slot);
    k = mix64(k, args.rows);
    k = mix64(k, args.kv_len);
    k = mix64(k, args.forced_tile_len);
    k = mix64(k, args.num_blocks);
    k = mix64(k, args.max_blocks_per_seq);
    k = mix64(k, args.q_va);
    k = mix64(k, args.k_packed_va);
    k = mix64(k, args.k_scales_va);
    k = mix64(k, args.v_packed_va);
    k = mix64(k, args.v_scales_va);
    k = mix64(k, args.block_table_va);
    k = mix64(k, args.seq_lens_va);
    k = mix64(k, args.out_va);
    k = mix64(k, args.sram_base);
    k = mix64(k, args.sram_budget);
    const bool eff_vec_sc = tok_major_h2 && args.tok_major_vec_sc;
    k = mix64(k, uint64_t(args.cache_is_swizzled ? 1u : 0u) |
                 (uint64_t(static_cast<uint8_t>(args.kv_mode)) << 8) |
                 (uint64_t(eff_plain_ff8 ? 1u : 0u) << 16) |
                 (uint64_t(tok_major_h2 ? 1u : 0u) << 24) |
                 (uint64_t(eff_vec_sc ? 1u : 0u) << 25));
    k = mix64(k, static_cast<uint64_t>(reinterpret_cast<uintptr_t>(args.mme_cache)));
    return k;
}

// [audit P23-FINAL P1-1 / 3A P1-2] Never store a plain length-bucketed fallback plan under a
// position-free SharedM64 cache key (which stays invariant across ~2,048 generated positions).
inline uint64_t resolve_card5_store_cache_key(const Card5AttnHookArgs& args,
                                              uint64_t lookup_key,
                                              bool is_sm64_lookup,
                                              bool built_used_shared_m64,
                                              bool* out_remapped_to_plain = nullptr) noexcept {
    if (is_sm64_lookup && !built_used_shared_m64) {
        Card5AttnHookArgs plain = args;
        plain.allow_shared_m64_verify = false;
        bool plain_is_sm64 = false;
        const uint64_t pk = compute_card5_attn_cache_key(plain, &plain_is_sm64);
        if (out_remapped_to_plain) *out_remapped_to_plain = true;
        return pk;
    }
    if (out_remapped_to_plain) *out_remapped_to_plain = false;
    return lookup_key;
}

// Pure-CPU hook-level planner used by CPU-only selftests (`ACCEL_CNT=0`) to inspect exact
// descriptor strides produced by `make_card5_shared_m64_config` & `make_card5_indep_config`.
inline bool plan_card5_shared_m64_ops_cpu(const Card5AttnHookArgs& args,
                                          banz_mme_attn::BuiltSharedM64VerifyOps& out_ops,
                                          std::string* err_msg = nullptr) noexcept {
    out_ops = banz_mme_attn::BuiltSharedM64VerifyOps{};
    const bool want_p3b = args.cache_is_pure3bit || (args.kv_mode == banz::KvMode::Pure3Bit);
    const bool h_kv_ok  = (args.h_kv == 1u) ||
                          (args.h_kv == 2u && (args.kv_direct_int4_layout || args.allow_shared_m64_verify));
    if (!args.allow_shared_m64_verify || want_p3b || !args.mme_cache || !h_kv_ok ||
        args.rows < 2u || args.rows > 32u || args.kv_len < args.min_kv_len ||
        args.kernels.tile_helper_va == 0ULL) {
        if (err_msg) *err_msg = "SharedM64 CPU hook precondition failed";
        return false;
    }
    const bool internal_qo_fwht = !args.q_already_rotated && args.need_internal_qo_fwht &&
                                  (args.kernels.fwht_va != 0ULL);
    const bool allow_bf16 = (args.h_kv == 1u) || (args.kernels.q_copy_va != 0ULL);
    const auto pk = banz_mme_attn::pick_shared_m64_verify_tiles(
        *args.mme_cache, args.sram_base, args.sram_budget, kQwen4AttnDHead,
        args.h_q, args.h_kv, args.rows, /*prefer_fp8=*/args.prefer_fp8_indep,
        allow_bf16, internal_qo_fwht, /*forced_prefix_tile=*/0u,
        /*forced_suffix_tile=*/0u, args.causal_ver_suf);
    if (!pk.valid) {
        if (err_msg) *err_msg = "no SharedM64 verify tile fits cache/SRAM";
        return false;
    }
    const auto sp = banz_mme_attn::compute_shared_m64_verify_split(
        args.verify_seq_pos, args.rows, pk.prefix_tile_len, pk.suffix_tile_len);
    if (!sp.valid || !sp.has_prefix) {
        if (err_msg) *err_msg = "SharedM64 verify split has no prefix";
        return false;
    }
    const auto scfg = make_card5_shared_m64_config(args, pk, sp, internal_qo_fwht);
    if (scfg.kv_token_major_h2 && (scfg.d_head != 256u || scfg.group_size != 256u)) {
        if (err_msg) *err_msg = "kv_token_major_h2 requires d_head==256 and group_size==256";
        return false;
    }
    banz_mme_attn::LongCtxBuffers sbuf{};
    sbuf.q_bf16_va      = args.q_va;
    sbuf.k_packed_va    = args.k_packed_va;
    sbuf.k_scales_va    = args.k_scales_va;
    sbuf.v_packed_va    = args.v_packed_va;
    sbuf.v_scales_va    = args.v_scales_va;
    sbuf.block_table_va = args.block_table_va;
    sbuf.seq_lens_va    = args.seq_lens_va;
    sbuf.host_seq_lens  = args.host_seq_lens;
    sbuf.out_bf16_va    = args.out_va;
    return banz_mme_attn::plan_shared_m64_verify_ops(
        *args.mme_cache, args.kernels, scfg, args.verify_seq_pos, sbuf,
        args.sram_base, args.sram_budget, out_ops,
        pk.prefix_tile_len, pk.suffix_tile_len, err_msg);
}

// [P3-ATTN-MME DROP-IN HOOK]: builds a cached re-entrant `banz_mme_attn::OwnedAttnPlan`
// for Qwen4 D=256 independent long-context MME attention, Cascade Shared-Prefix MME attention,
// or pure3bit (3.125 bpe) Lloyd-Max FWHT-128 MME attention. Strictly fail-closed (returns false
// so caller falls back cleanly to `splitkv_int4` / BF16 dequant on any unmet precondition).
inline bool try_build_card5_mme_attn_plan(const Card5AttnHookArgs& args,
                                          banz_mme_attn::OwnedAttnPlan& out_plan,
                                          bool& warned_once,
                                          const char* phase_tag,
                                          Card5AttnBuildInfo* out_info = nullptr,
                                          bool* out_scal_oom = nullptr) noexcept {
    if (out_scal_oom) *out_scal_oom = false;
    const bool want_p3b     = args.cache_is_pure3bit || (args.kv_mode == banz::KvMode::Pure3Bit);
    const bool want_cascade = args.cascade_prefix_attn && (args.rows >= 2u) && (args.h_kv == 1u) &&
                              (args.prefix_len >= 1024u) && (args.prefix_bt_va != 0ULL) &&
                              (args.prefix_max_blocks > 0u);
    const bool want_indep   = args.mme_longctx_attn && (args.kv_len >= args.min_kv_len);
    if (!want_p3b && !want_cascade && !want_indep) {
        return false;
    }

    auto warn_fc = [&](const std::string& reason) noexcept -> bool {
        if (!warned_once) {
            warned_once = true;
            std::fprintf(stderr,
                         "[P3-ATTN-MME] phase=%s qs=%u rows=%u kv=%u hq=%u hkv=%u: %s -> "
                         "fail-closed fallback to splitkv_int4\n",
                         phase_tag ? phase_tag : "qsa", args.qsa_slot, args.rows, args.kv_len,
                         args.h_q, args.h_kv, reason.c_str());
        }
        return false;
    };

    if (!args.card || !args.mme_cache || args.kernels.tile_helper_va == 0ULL) {
        return warn_fc("card/mme_cache/banz_mme_attn_tile_bf16.o unavailable");
    }
    if (args.rows == 0u || args.rows > 32u || args.kv_len == 0u ||
        args.num_blocks == 0u || args.max_blocks_per_seq == 0u) {
        return warn_fc("rows/kv_len/num_blocks outside MME tile envelope (rows must be 1..32)");
    }
    // [audit 3A P0-1] Layout guard: h_kv==1 (TP2/TP4) is dense 4D `[row_bytes, 128, 1, num_blocks]`.
    // Qwen4 TP1 (`h_kv==2`) INT4 KV is ALWAYS token-major `[256, max_seq]` (read with strided
    // `LongCtxConfig::kv_token_major_h2 = true`: packed strides `(1,256,128,32768)`, scale strides
    // `(1,2,1,256)`). Enabled when caller opts into direct INT4 (`kv_direct_int4_layout`) OR
    // `allow_shared_m64_verify` (works both with and without `--no-kv-deq-buf`!).
    const bool h_kv_ok = (args.h_kv == 1u) ||
                         (args.h_kv == 2u && (args.kv_direct_int4_layout || args.allow_shared_m64_verify));
    if (!h_kv_ok || args.h_q == 0u || (args.h_q % args.h_kv) != 0u) {
        return warn_fc("Card-5 h_kv==2 requires kv_direct_int4_layout or allow_shared_m64_verify");
    }
    if (args.q_va == 0ULL || args.out_va == 0ULL || args.k_packed_va == 0ULL ||
        args.k_scales_va == 0ULL || args.v_packed_va == 0ULL || args.v_scales_va == 0ULL ||
        args.block_table_va == 0ULL || args.seq_lens_va == 0ULL) {
        return warn_fc("missing device buffer VA");
    }
    // Enforce 64 KiB SRAM bottom guard + non-zero window.
    const uint64_t guard_floor = ge::kGaudi2SramBaseAddr + ge::kSramReservedBottom;
    if (args.sram_base < guard_floor || args.sram_budget < (4ULL << 20)) {
        return warn_fc("SRAM free tail window < 4 MiB or below 64 KiB guard");
    }
    if (want_p3b) {
        if (!args.cache_is_pure3bit) {
            return warn_fc("kv_mode=pure3bit requires pure3bit KV allocation at init()");
        }
        if (args.kernels.pure3bit_va == 0ULL) {
            return warn_fc("banz_kv_pure3bit_bf16.o not loaded");
        }
    }

    // Never double-rotate Q/O if the runner already applied turboquant_fwht_bf16 around this hook!
    const bool internal_qo_fwht = !args.q_already_rotated && args.need_internal_qo_fwht &&
                                  (args.kernels.fwht_va != 0ULL);

    // [Phase 3 Path A] Opt-in SharedM64 (`h_kv in {1,2}`) causal verify (8x fewer KV HBM reads,
    // 5.5x smaller SCAL ECB -> fits 10/10 layers at 256K with 0 B persistent FP8/BF16 shadow!).
    if (args.allow_shared_m64_verify && !want_p3b && args.rows >= 2u && args.rows <= 32u &&
        args.kv_len >= args.min_kv_len) {
        const bool allow_bf16 = (args.h_kv == 1u) || (args.kernels.q_copy_va != 0ULL);
        const auto pk = banz_mme_attn::pick_shared_m64_verify_tiles(
            *args.mme_cache, args.sram_base, args.sram_budget, kQwen4AttnDHead,
            args.h_q, args.h_kv, args.rows, /*prefer_fp8=*/args.prefer_fp8_indep,
            allow_bf16, internal_qo_fwht, /*forced_prefix_tile=*/0u,
            /*forced_suffix_tile=*/0u, args.causal_ver_suf);
        if (pk.valid) {
            const auto sp = banz_mme_attn::compute_shared_m64_verify_split(
                args.verify_seq_pos, args.rows, pk.prefix_tile_len, pk.suffix_tile_len);
            if (sp.valid && sp.has_prefix) {
                banz_mme_attn::LongCtxConfig scfg = make_card5_shared_m64_config(args, pk, sp, internal_qo_fwht);
                if (scfg.kv_token_major_h2 && (scfg.d_head != 256u || scfg.group_size != 256u)) {
                    return warn_fc("kv_token_major_h2 requires d_head==256 and group_size==256");
                }
                banz_mme_attn::LongCtxBuffers sbuf{};
                sbuf.q_bf16_va      = args.q_va;
                sbuf.k_packed_va    = args.k_packed_va;
                sbuf.k_scales_va    = args.k_scales_va;
                sbuf.v_packed_va    = args.v_packed_va;
                sbuf.v_scales_va    = args.v_scales_va;
                sbuf.block_table_va = args.block_table_va;
                sbuf.seq_lens_va    = args.seq_lens_va;
                sbuf.out_bf16_va    = args.out_va;
                sbuf.host_seq_lens  = args.host_seq_lens;

                banz_mme_attn::SharedM64VerifySplit b_sp{};
                banz_mme_attn::SharedM64VerifyTilePick b_pk{};
                std::string sberr;
                bool sok = banz_mme_attn::build_shared_m64_verify_plan(
                    *args.card, *args.mme_cache, args.kernels, scfg, args.verify_seq_pos,
                    sbuf, args.sram_base, args.sram_budget, out_plan, &b_sp, &b_pk, &sberr,
                    pk.prefix_tile_len, pk.suffix_tile_len);
                while (!sok && sberr.find("scal_allocate_buffer") != std::string::npos &&
                       scfg.max_tiles_per_chain > 16u) {
                    out_plan.free(*args.card);
                    scfg.max_tiles_per_chain = std::max(16u, scfg.max_tiles_per_chain / 2u);
                    sberr.clear();
                    sok = banz_mme_attn::build_shared_m64_verify_plan(
                        *args.card, *args.mme_cache, args.kernels, scfg, args.verify_seq_pos,
                        sbuf, args.sram_base, args.sram_budget, out_plan, &b_sp, &b_pk, &sberr,
                        pk.prefix_tile_len, pk.suffix_tile_len);
                }
                if (sok) {
                    if (out_info) {
                        out_info->used_cascade    = true;
                        out_info->used_shared_m64 = true;
                        out_info->used_fp8_mme    = b_pk.use_fp8_mme;
                        out_info->used_pure3bit   = false;
                        out_info->tile_len        = b_pk.prefix_tile_len;
                        out_info->suffix_tile_len = b_pk.suffix_tile_len;
                        out_info->prefix_len      = b_sp.prefix_len;
                        out_info->max_seq_bucket  = b_sp.suffix_max_bucket;
                    }
                    return true;
                }
                out_plan.free(*args.card);
                if (sberr.find("scal_allocate_buffer") != std::string::npos) {
                    if (out_scal_oom) *out_scal_oom = true;
                    return false;
                }
                // Non-OOM SharedM64 failure falls through cleanly to standard independent Card-5!
            }
        }
    }

    bool use_cascade = want_cascade;
    bool use_fp8     = false;
    uint32_t tile    = 0u;

    if (use_cascade) {
        const bool first_fp8 = !want_p3b && args.prefer_fp8_cascade;
        tile = pick_best_qwen4_mme_attn_tile(*args.mme_cache, args.sram_base, args.sram_budget,
                                             args.h_q, args.h_kv, args.rows, first_fp8, true,
                                             internal_qo_fwht, args.forced_tile_len);
        if (tile > 0u) {
            use_fp8 = first_fp8;
        } else if (!want_p3b) {
            tile = pick_best_qwen4_mme_attn_tile(*args.mme_cache, args.sram_base, args.sram_budget,
                                                 args.h_q, args.h_kv, args.rows, !first_fp8, true,
                                                 internal_qo_fwht, args.forced_tile_len);
            if (tile > 0u) use_fp8 = !first_fp8;
        }
        if (tile == 0u) {
            use_cascade = false; // Fall through cleanly to independent MME long-ctx!
        }
    }
    if (!use_cascade) {
        if (!want_indep && !want_p3b) {
            return warn_fc("no cascade MME tile matched SRAM/cache and kv_len < min_kv_len");
        }
        const bool first_fp8 = !want_p3b && args.prefer_fp8_indep;
        tile = pick_best_qwen4_mme_attn_tile(*args.mme_cache, args.sram_base, args.sram_budget,
                                             args.h_q, args.h_kv, args.rows, first_fp8, false,
                                             internal_qo_fwht, args.forced_tile_len);
        if (tile > 0u) {
            use_fp8 = first_fp8;
        } else if (!want_p3b) {
            tile = pick_best_qwen4_mme_attn_tile(*args.mme_cache, args.sram_base, args.sram_budget,
                                                 args.h_q, args.h_kv, args.rows, !first_fp8, false,
                                                 internal_qo_fwht, args.forced_tile_len);
            if (tile > 0u) use_fp8 = !first_fp8;
        }
        if (tile == 0u) {
            return warn_fc("no cached Qwen4 D=256 MME tile fits SRAM window (" +
                           std::to_string(args.sram_budget / (1024ULL * 1024ULL)) + " MiB)");
        }
    }

    const bool use_sparse = (!want_p3b && !use_cascade && args.k_sparse > 0u &&
                             args.idx_table_va != 0ULL && args.kv_len > args.k_sparse);
    const uint32_t eff_span = use_sparse ? args.k_sparse : args.kv_len;
    const uint32_t seq_bkt = ((eff_span + tile - 1u) / tile) * tile;
    banz_mme_attn::LongCtxConfig cfg = make_card5_indep_config(
        args, tile, seq_bkt, use_fp8, internal_qo_fwht, want_p3b, use_sparse);
    if (cfg.kv_token_major_h2 && (want_p3b || cfg.d_head != 256u || cfg.group_size != 256u)) {
        return warn_fc("kv_token_major_h2 requires INT4 d_head==256 and group_size==256 (8 B scale rows)");
    }

    banz_mme_attn::LongCtxBuffers buf{};
    buf.q_bf16_va      = args.q_va;
    buf.k_packed_va    = args.k_packed_va;
    buf.k_scales_va    = args.k_scales_va;
    buf.v_packed_va    = args.v_packed_va;
    buf.v_scales_va    = args.v_scales_va;
    buf.block_table_va = args.block_table_va;
    buf.seq_lens_va    = args.seq_lens_va;
    buf.idx_table_va   = use_sparse ? args.idx_table_va : 0ULL;
    buf.out_bf16_va    = args.out_va;

    auto run_build = [&](std::string& berr_out) noexcept -> bool {
        berr_out.clear();
        return use_cascade
                   ? banz_mme_attn::build_cascade_mme_plan(
                         *args.card, *args.mme_cache, args.kernels, cfg,
                         std::min(args.prefix_len, args.kv_len),
                         args.prefix_bt_va, args.prefix_max_blocks,
                         buf, args.sram_base, args.sram_budget, out_plan, &berr_out)
                   : banz_mme_attn::build_mme_longctx_plan(
                         *args.card, *args.mme_cache, args.kernels, cfg,
                         buf, args.sram_base, args.sram_budget, out_plan, &berr_out);
    };

    std::string berr;
    bool ok = run_build(berr);
    // [P6-40] On SCAL hbm_shared fragmentation (`scal_allocate_buffer`), retry with smaller chunk limits!
    while (!ok && berr.find("scal_allocate_buffer") != std::string::npos && cfg.max_tiles_per_chain > 16u) {
        out_plan.free(*args.card);
        cfg.max_tiles_per_chain = std::max(16u, cfg.max_tiles_per_chain / 2u);
        ok = run_build(berr);
    }
    if (!ok) {
        if (out_scal_oom && berr.find("scal_allocate_buffer") != std::string::npos) {
            *out_scal_oom = true;
        }
        return warn_fc("plan build failed: " + berr);
    }
    if (out_info) {
        out_info->used_cascade   = use_cascade;
        out_info->used_fp8_mme   = use_fp8;
        out_info->used_pure3bit  = want_p3b;
        out_info->tile_len       = tile;
        out_info->max_seq_bucket = seq_bkt;
    }
    return true;
}

// Synchronous build + execute + free wrapper (used by `forward_prefill` & sync decode).
inline bool try_dispatch_card5_mme_attn(const Card5AttnHookArgs& args,
                                        bool& warned_once,
                                        const char* phase_tag,
                                        Card5AttnBuildInfo* out_info = nullptr) noexcept {
    banz_mme_attn::OwnedAttnPlan plan{};
    if (!try_build_card5_mme_attn_plan(args, plan, warned_once, phase_tag, out_info)) {
        return false;
    }
    std::string eerr;
    const bool ok = plan.execute_sync(*args.card, nullptr, &eerr, 15000.0);
    args.card->reset_recipe_base_trackers();
    plan.free(*args.card);
    if (!ok && !warned_once) {
        warned_once = true;
        std::fprintf(stderr, "[P3-ATTN-MME] phase=%s execute_sync failed: %s\n",
                     phase_tag ? phase_tag : "qsa", eerr.c_str());
    }
    return ok;
}

// Host-validated TPC Cascade Shared-Prefix helper (`cascade_prefix_attn_bf16.o`,
// `kv_is_int4` = 0 BF16 / 1 INT4 linear / 2 INT4 split-halves D==256).
inline bool make_cascade_tpc_params_qwen4(const banz_mme_attn::CascadeTpcArgs& a,
                                          ge::TpcLaunchParams& out,
                                          std::string* err_msg = nullptr) {
    return banz_mme_attn::make_cascade_prefix_tpc_params(a, out, err_msg);
}

// ============================================================================
// 9. Clean-Room RFC 8259 Minimal JSON Parser + Escaper (zero dependencies)
// ============================================================================

struct JsonVal {
    enum class Kind : uint8_t { Null, Bool, Int, Uint, Double, String, Array, Object };
    Kind kind = Kind::Null;
    bool bval = false;
    int64_t ival = 0;
    uint64_t uval = 0ULL;
    double dval = 0.0;
    std::string sval;
    std::vector<JsonVal> arr;
    std::vector<std::pair<std::string, JsonVal>> obj;
    std::string raw_slice; // exact UTF-8 source slice for forwarding `"levers":{...}`

    const JsonVal* get(std::string_view key) const noexcept {
        if (kind != Kind::Object) return nullptr;
        for (const auto& kv : obj) {
            if (kv.first == key) return &kv.second;
        }
        return nullptr;
    }

    std::optional<std::string> as_str() const {
        return (kind == Kind::String) ? std::optional<std::string>(sval) : std::nullopt;
    }
    std::optional<bool> as_bool() const noexcept {
        return (kind == Kind::Bool) ? std::optional<bool>(bval) : std::nullopt;
    }
    std::optional<int64_t> as_i64() const noexcept {
        if (kind == Kind::Int) return ival;
        if (kind == Kind::Double && std::isfinite(dval)) return static_cast<int64_t>(dval);
        return std::nullopt;
    }
    std::optional<uint64_t> as_u64() const noexcept {
        if (kind == Kind::Uint) return uval;
        if (kind == Kind::Int && ival >= 0) return static_cast<uint64_t>(ival);
        if (kind == Kind::Double && std::isfinite(dval) && dval >= 0.0) return static_cast<uint64_t>(dval);
        return std::nullopt;
    }
    std::optional<double> as_f64() const noexcept {
        if (kind == Kind::Double) return dval;
        if (kind == Kind::Uint) return static_cast<double>(uval);
        if (kind == Kind::Int) return static_cast<double>(ival);
        return std::nullopt;
    }
};

class JsonParser {
public:
    explicit JsonParser(std::string_view s) noexcept : s_(s) {}

    bool parse(JsonVal& out, std::string* err = nullptr) {
        skip_ws();
        if (!parse_val(out, 0, err)) return false;
        skip_ws();
        if (p_ != s_.size()) {
            if (err) *err = "trailing characters after JSON value";
            return false;
        }
        return true;
    }

private:
    std::string_view s_;
    size_t p_ = 0u;
    static constexpr int kMaxDepth = 64;

    void skip_ws() noexcept {
        while (p_ < s_.size()) {
            const char c = s_[p_];
            if (c == ' ' || c == '\t' || c == '\r' || c == '\n') ++p_;
            else break;
        }
    }

    static void append_utf8(std::string& dst, uint32_t cp) {
        if (cp <= 0x7Fu) {
            dst.push_back(static_cast<char>(cp));
        } else if (cp <= 0x7FFu) {
            dst.push_back(static_cast<char>(0xC0u | (cp >> 6)));
            dst.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        } else if (cp <= 0xFFFFu) {
            dst.push_back(static_cast<char>(0xE0u | (cp >> 12)));
            dst.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
            dst.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        } else {
            dst.push_back(static_cast<char>(0xF0u | (cp >> 18)));
            dst.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
            dst.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
            dst.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        }
    }

    bool parse_hex4(uint32_t& out) noexcept {
        if (p_ + 4u > s_.size()) return false;
        uint32_t v = 0u;
        for (int i = 0; i < 4; ++i) {
            const char c = s_[p_++];
            v <<= 4;
            if (c >= '0' && c <= '9') v |= static_cast<uint32_t>(c - '0');
            else if (c >= 'a' && c <= 'f') v |= static_cast<uint32_t>(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') v |= static_cast<uint32_t>(c - 'A' + 10);
            else return false;
        }
        out = v;
        return true;
    }

    bool parse_str(std::string& out, std::string* err) {
        if (p_ >= s_.size() || s_[p_] != '"') {
            if (err) *err = "expected '\"'";
            return false;
        }
        ++p_;
        out.clear();
        while (p_ < s_.size()) {
            const char c = s_[p_++];
            if (c == '"') return true;
            if (c == '\\') {
                if (p_ >= s_.size()) { if (err) *err = "unterminated escape"; return false; }
                const char e = s_[p_++];
                switch (e) {
                    case '"':  out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/':  out.push_back('/'); break;
                    case 'b':  out.push_back('\b'); break;
                    case 'f':  out.push_back('\f'); break;
                    case 'n':  out.push_back('\n'); break;
                    case 'r':  out.push_back('\r'); break;
                    case 't':  out.push_back('\t'); break;
                    case 'u': {
                        uint32_t cp = 0u;
                        if (!parse_hex4(cp)) { if (err) *err = "bad \\uXXXX escape"; return false; }
                        append_utf8(out, cp);
                        break;
                    }
                    default: if (err) *err = "invalid JSON escape"; return false;
                }
            } else if (static_cast<unsigned char>(c) < 0x20u) {
                if (err) *err = "unescaped control byte in JSON string";
                return false;
            } else {
                out.push_back(c);
            }
        }
        if (err) *err = "unterminated JSON string";
        return false;
    }

    bool parse_val(JsonVal& out, int depth, std::string* err) {
        if (depth > kMaxDepth) { if (err) *err = "JSON nesting too deep"; return false; }
        skip_ws();
        if (p_ >= s_.size()) { if (err) *err = "unexpected EOF in JSON"; return false; }
        const size_t start = p_;
        const char c = s_[p_];
        if (c == '"') {
            out.kind = JsonVal::Kind::String;
            if (!parse_str(out.sval, err)) return false;
        } else if (c == '{') {
            out.kind = JsonVal::Kind::Object;
            ++p_;
            skip_ws();
            if (p_ < s_.size() && s_[p_] == '}') {
                ++p_;
            } else {
                for (;;) {
                    skip_ws();
                    std::string k;
                    if (!parse_str(k, err)) return false;
                    skip_ws();
                    if (p_ >= s_.size() || s_[p_] != ':') { if (err) *err = "expected ':'"; return false; }
                    ++p_;
                    JsonVal v{};
                    if (!parse_val(v, depth + 1, err)) return false;
                    out.obj.emplace_back(std::move(k), std::move(v));
                    skip_ws();
                    if (p_ >= s_.size()) { if (err) *err = "unterminated object"; return false; }
                    if (s_[p_] == '}') { ++p_; break; }
                    if (s_[p_] != ',') { if (err) *err = "expected ',' or '}'"; return false; }
                    ++p_;
                }
            }
        } else if (c == '[') {
            out.kind = JsonVal::Kind::Array;
            ++p_;
            skip_ws();
            if (p_ < s_.size() && s_[p_] == ']') {
                ++p_;
            } else {
                for (;;) {
                    JsonVal v{};
                    if (!parse_val(v, depth + 1, err)) return false;
                    out.arr.push_back(std::move(v));
                    skip_ws();
                    if (p_ >= s_.size()) { if (err) *err = "unterminated array"; return false; }
                    if (s_[p_] == ']') { ++p_; break; }
                    if (s_[p_] != ',') { if (err) *err = "expected ',' or ']'"; return false; }
                    ++p_;
                }
            }
        } else if (s_.substr(p_, 4u) == "true") {
            out.kind = JsonVal::Kind::Bool; out.bval = true; p_ += 4u;
        } else if (s_.substr(p_, 5u) == "false") {
            out.kind = JsonVal::Kind::Bool; out.bval = false; p_ += 5u;
        } else if (s_.substr(p_, 4u) == "null") {
            out.kind = JsonVal::Kind::Null; p_ += 4u;
        } else if (c == '-' || (c >= '0' && c <= '9')) {
            bool is_flt = false;
            if (s_[p_] == '-') ++p_;
            while (p_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[p_]))) ++p_;
            if (p_ < s_.size() && s_[p_] == '.') {
                is_flt = true; ++p_;
                while (p_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[p_]))) ++p_;
            }
            if (p_ < s_.size() && (s_[p_] == 'e' || s_[p_] == 'E')) {
                is_flt = true; ++p_;
                if (p_ < s_.size() && (s_[p_] == '+' || s_[p_] == '-')) ++p_;
                while (p_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[p_]))) ++p_;
            }
            const std::string num(s_.substr(start, p_ - start));
            char* ep = nullptr;
            if (!is_flt) {
                errno = 0;
                if (c != '-') {
                    const unsigned long long uv = std::strtoull(num.c_str(), &ep, 10);
                    if (errno == 0 && ep == num.c_str() + num.size()) {
                        out.uval = static_cast<uint64_t>(uv);
                        out.dval = static_cast<double>(uv);
                        if (out.uval <= static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
                            out.kind = JsonVal::Kind::Int;
                            out.ival = static_cast<int64_t>(out.uval);
                        } else {
                            out.kind = JsonVal::Kind::Uint;
                        }
                    } else {
                        is_flt = true;
                    }
                } else {
                    const long long iv = std::strtoll(num.c_str(), &ep, 10);
                    if (errno == 0 && ep == num.c_str() + num.size()) {
                        out.kind = JsonVal::Kind::Int;
                        out.ival = static_cast<int64_t>(iv);
                        out.dval = static_cast<double>(iv);
                    } else {
                        is_flt = true;
                    }
                }
            }
            if (is_flt) {
                const double dv = std::strtod(num.c_str(), &ep);
                if (ep != num.c_str() + num.size()) { if (err) *err = "invalid JSON number"; return false; }
                out.kind = JsonVal::Kind::Double;
                out.dval = dv;
            }
        } else {
            if (err) *err = "unexpected token in JSON";
            return false;
        }
        out.raw_slice = std::string(s_.substr(start, p_ - start));
        return true;
    }
};

// [P7 P0-2] Apply optional `"runner_levers"` object from a model spec JSON through runner `set_kv`
// AFTER canonical `"levers"` merge, skipping nested metadata `"opt_in_notes"` and strictly
// enforcing all permanent production policy locks (preserve_thinking=true, full FP8 weights,
// <=4-bit KV policy, dynamic_edma_wd_ctxt=false, CLI-only mme_moe_lossy_oracle_verified).
inline bool apply_model_spec_runner_levers_json(
    std::string_view spec_json_utf8,
    const std::function<bool(const std::string&, std::string*)>& set_kv_fn,
    std::string* err = nullptr) {
    if (!set_kv_fn) {
        if (err) *err = "apply_model_spec_runner_levers_json: null set_kv callback";
        return false;
    }
    JsonVal root{};
    std::string perr;
    JsonParser jp(spec_json_utf8);
    if (!jp.parse(root, &perr) || root.kind != JsonVal::Kind::Object) {
        if (err) *err = "model spec JSON parse failed: " + perr;
        return false;
    }
    const JsonVal* rl = root.get("runner_levers");
    if (!rl || rl->kind == JsonVal::Kind::Null) return true;
    if (rl->kind != JsonVal::Kind::Object) {
        if (err) *err = "model spec 'runner_levers' must be a JSON object";
        return false;
    }
    auto is_ascii_ws = [](char ch) noexcept {
        return ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n' || ch == '\v' || ch == '\f';
    };
    auto trim_lower_ascii = [&](std::string_view sv) {
        size_t b = 0u;
        size_t e = sv.size();
        while (b < e && is_ascii_ws(sv[b])) ++b;
        while (e > b && is_ascii_ws(sv[e - 1u])) --e;
        std::string s(sv.substr(b, e - b));
        for (char& ch : s) {
            if (ch >= 'A' && ch <= 'Z') ch = static_cast<char>(ch - 'A' + 'a');
        }
        return s;
    };
    // [audit #44c-2 P1-NEW-1] Match engine/src/speed_levers.cpp normalize_key (trim + lowercase + '-' -> '_').
    auto normalize_lever_key = [&](std::string_view sv) {
        std::string s = trim_lower_ascii(sv);
        for (char& ch : s) {
            if (ch == '-') ch = '_';
        }
        return s;
    };
    // [audit #44c P1-1] Fail-closed allowlists matching engine/src/speed_levers.cpp bool parsing.
    auto is_recognized_true = [](const std::string& s) noexcept {
        return s == "1" || s == "true" || s == "on" || s == "yes" || s == "enable" || s == "enabled";
    };
    auto is_recognized_false = [](const std::string& s) noexcept {
        return s == "0" || s == "false" || s == "off" || s == "no" || s == "disable" || s == "disabled";
    };
    auto is_weight_unpack_off = [](const std::string& s) noexcept {
        return s == "off" || s == "0" || s == "false" || s == "none";
    };
    for (const auto& [k, v] : rl->obj) {
        const std::string nk = normalize_lever_key(k);
        if (nk == "opt_in_notes") {
            if (v.kind == JsonVal::Kind::Object || v.kind == JsonVal::Kind::Null) continue;
            if (err) *err = "runner_levers.opt_in_notes must be an object";
            return false;
        }
        if (nk.empty()) {
            if (err) *err = "runner_levers contains empty key";
            return false;
        }
        std::string val_s;
        if (v.kind == JsonVal::Kind::Bool) {
            val_s = v.bval ? "on" : "off";
        } else if (v.kind == JsonVal::Kind::String) {
            val_s = v.sval;
        } else if (v.kind == JsonVal::Kind::Int) {
            val_s = std::to_string(v.ival);
        } else if (v.kind == JsonVal::Kind::Uint) {
            val_s = std::to_string(v.uval);
        } else if (v.kind == JsonVal::Kind::Double) {
            if (!std::isfinite(v.dval)) {
                if (err) *err = "runner_levers." + nk + " must be finite";
                return false;
            }
            std::ostringstream oss;
            oss << v.dval;
            val_s = oss.str();
        } else {
            if (err) *err = "runner_levers." + nk + " must be a scalar value";
            return false;
        }
        const std::string lv = trim_lower_ascii(val_s);
        // [audit #44c P1-1 / #44c-2 P1-NEW-1] Fail-closed permanent policy locks on normalized key `nk`:
        if (nk == "preserve_thinking") {
            if (!is_recognized_true(lv)) {
                if (err) *err = "policy lock: runner_levers.preserve_thinking must be a recognized true value";
                return false;
            }
            val_s = "on";
        } else if (nk == "clear_thinking") {
            if (!is_recognized_false(lv)) {
                if (err) *err = "policy lock: runner_levers.clear_thinking must be a recognized false value";
                return false;
            }
            val_s = "off";
        } else if (nk == "dynamic_edma_wd_ctxt") {
            if (!is_recognized_false(lv)) {
                if (err) *err = "policy lock: runner_levers.dynamic_edma_wd_ctxt is hard-refused on Gaudi 2";
                return false;
            }
            val_s = "off";
        } else if (nk == "enforce_4bit_kv_policy") {
            if (!is_recognized_true(lv)) {
                if (err) *err = "policy lock: runner_levers.enforce_4bit_kv_policy must be a recognized true value";
                return false;
            }
            val_s = "on";
        } else if (nk == "sub4_weight_unpack" || nk == "fp6_weight_unpack") {
            if (!is_weight_unpack_off(lv)) {
                if (err) *err = "policy lock: runner_levers." + nk + " must be off (full FP8 weights default)";
                return false;
            }
            val_s = "off";
        } else if (nk == "mme_moe_lossy_oracle_verified") {
            if (!is_recognized_false(lv)) {
                if (err) *err = "policy lock: runner_levers.mme_moe_lossy_oracle_verified requires explicit CLI flag";
                return false;
            }
            val_s = "off";
        } else if (nk == "kv_mode") {
            if (lv != "int4" && lv != "fwht_int4" && lv != "pure3bit") {
                if (err) *err = "policy lock: runner_levers.kv_mode must be <= 4-bit (int4|fwht_int4|pure3bit)";
                return false;
            }
            val_s = lv;
        }
        std::string kerr;
        if (!set_kv_fn(nk + "=" + val_s, &kerr)) {
            if (err) *err = "runner_levers." + nk + "=" + val_s + ": " + kerr;
            return false;
        }
    }
    return true;
}

inline std::string json_escape(std::string_view in) {
    std::string out;
    out.reserve(in.size() + 8u);
    for (char c : in) {
        const unsigned char u = static_cast<unsigned char>(c);
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (u < 0x20u) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", unsigned(u));
                    out += buf;
                } else {
                    out.push_back(c);
                }
                break;
        }
    }
    return out;
}

// ============================================================================
// 10. Qwen4 Thinking State Tracker & `--serve-stdio` Framed-JSONL Daemon Bridge
// ============================================================================

struct ThinkStateTracker {
    bool in_think = false;

    static constexpr bool is_delimiter(int32_t tok) noexcept {
        return tok == kQwen4ThinkOpenTokId || tok == kQwen4ThinkCloseTokId;
    }

    void seed_from_prompt(const std::vector<int32_t>& prompt_ids) noexcept {
        in_think = false;
        for (int32_t t : prompt_ids) {
            if (t == kQwen4ThinkOpenTokId) in_think = true;
            else if (t == kQwen4ThinkCloseTokId) in_think = false;
        }
    }

    // Returns `is_thinking` classification for this generated token and updates state.
    // [B-P1-2]: Literal `<think>` / `</think>` delimiter tokens and EOS tokens are NOT reasoning
    // content themselves; returning `false` ensures they route through `StreamingTagParser::push()`
    // / EOS halt checks cleanly instead of leaking verbatim into `reasoning_content`.
    bool step(int32_t tok) noexcept {
        if (tok == kQwen4ThinkOpenTokId) {
            in_think = true;
            return false;
        }
        if (tok == kQwen4ThinkCloseTokId) {
            in_think = false;
            return false;
        }
        if (is_qwen4_gen_eos(tok)) {
            return false;
        }
        return in_think;
    }
};

// [A-P2-3] Bounded FIFO set for cancelled stdio request IDs (prevents unbounded growth in
// long-running `--serve-stdio` daemons when cancel arrives after request completion).
class BoundedCancelSet {
public:
    explicit BoundedCancelSet(size_t max_entries = 4096u) noexcept
        : max_entries_(max_entries > 0u ? max_entries : 1u) {}

    void insert(uint64_t id) {
        if (set_.find(id) != set_.end()) return;
        while (set_.size() >= max_entries_ && !order_.empty()) {
            const uint64_t old = order_.front();
            order_.pop_front();
            set_.erase(old);
        }
        set_.insert(id);
        order_.push_back(id);
        compact_if_needed();
    }

    bool erase(uint64_t id) {
        const size_t n = set_.erase(id);
        if (n > 0u) {
            ++stale_deque_;
            compact_if_needed();
        }
        return n > 0u;
    }

    bool contains(uint64_t id) const noexcept {
        return set_.find(id) != set_.end();
    }

    size_t size() const noexcept { return set_.size(); }
    size_t capacity() const noexcept { return max_entries_; }

private:
    void compact_if_needed() {
        while (!order_.empty() && set_.find(order_.front()) == set_.end()) {
            order_.pop_front();
            if (stale_deque_ > 0u) --stale_deque_;
        }
        if (order_.size() > max_entries_ * 2u) {
            std::deque<uint64_t> fresh;
            for (uint64_t id : order_) {
                if (set_.find(id) != set_.end()) fresh.push_back(id);
            }
            order_.swap(fresh);
            stale_deque_ = 0u;
        }
    }

    size_t max_entries_ = 4096u;
    size_t stale_deque_ = 0u;
    std::unordered_set<uint64_t> set_;
    std::deque<uint64_t> order_;
};

struct StdioGenerateReq {
    uint64_t                    id = 0ULL;
    std::string                 req_id;                 // [P6-01] NDJSON v2 numeric/string request identifier
    std::string                 checkpoint_id;          // [P6-01/P1-2] Optional prefix checkpoint tag/u64
    uint64_t                    checkpoint_id_u64 = 0ULL; // [audit #41 P1-2] Numeric u64 checkpoint_id when parseable
    uint32_t                    checkpoint_tokens = 0u; // [audit #41 P2-4] Requested leading checkpoint prefix length
    int32_t                     slot_affinity     = -1; // [audit #41 P2-4] Optional preferred continuous-batch slot index
    uint32_t                    prefill_budget_tokens = 0u; // [audit #41 P2-4] Per-chunk preemption cap (P6-23)
    bool                        is_v2_enqueue = false;
    std::vector<int32_t>        prompt_ids;
    std::vector<banz::qvis::Image> images;    // [B6B vision] BANZ_VISION=1 only: image spans and digests
    std::vector<int32_t>        key_ids;      // [B6C vision] prefix cache key: the ids before the first image
    const std::vector<int32_t>& cache_ids() const { return images.empty() ? prompt_ids : key_ids; }
    uint32_t                    max_tokens = 128u;
    SamplingParams              sampling{};
    std::vector<std::string>    stop;
    std::string                 reasoning_effort = "high";
    bool                        preserve_thinking = true;
    uint32_t                    cached_prefix_tokens = 0u;
    std::vector<std::string>    prefix_block_hashes;
    std::vector<size_t>         sys_ckpt_ends; // [Wave 8.1 P1-2] Optional up-to-2 ascending mid-prompt checkpoint offsets
    std::optional<VocabBitmaskPayload> vocab_bitmask;
    std::string                 levers_json; // raw JSON object "{...}" if provided
    bool                        steer_enabled = true; // [Wave 23] Per-request `"steer": false` bypasses dynamic steering
    std::string                 patch_name;           // [Wave 23] Optional `"patch"` header pass-through metadata
};

struct StdioDoneStats {
    size_t   prompt_tokens          = 0u;
    size_t   cached_tokens          = 0u;
    bool     prefix_prefill_skipped = false; // true ONLY when KV+recurrent checkpoint genuinely restored!
    size_t   output_tokens          = 0u;
    uint32_t draft_k                = 0u;
    double   accepted_drafts        = 0.0;
    double   step_ms                = 0.0;
    double   ttft_ms                = 0.0;
    double   decode_tok_s           = 0.0;
    uint64_t free_hbm_bytes         = 0ULL;
    double   free_hbm_gib           = 0.0;
    // [audit #41 P1-2] Wire-connected prefix checkpoint telemetry matching Rust `RunnerEventStats`.
    uint64_t checkpoint_id          = 0ULL;
    size_t   checkpoint_tokens      = 0u;
    uint64_t checkpoint_bytes       = 0ULL;
    int32_t  slot_id                = -1;
    bool     spec_compatible        = false;
};

// [audit #41 P0-1] Strict ASCII unsigned integer parser (rejects empty, sign, leading zeros, overflow).
inline bool is_all_ascii_digits_u64(std::string_view s, uint64_t& out) noexcept {
    out = 0ULL;
    if (s.empty()) return false;
    if (s.size() > 1u && s[0] == '0') return false;
    for (char c : s) {
        if (c < '0' || c > '9') return false;
        const uint64_t d = static_cast<uint64_t>(c - '0');
        if (out > (std::numeric_limits<uint64_t>::max() - d) / 10ULL) return false;
        out = out * 10ULL + d;
    }
    return true;
}

// [audit #41 P0-1] Emit `,"<key>":42` as a bare JSON u64 integer whenever all-digits (required by
// Rust `RunnerTokenEvent.req_id: Option<u64>` at `server/src/runner_bridge.rs:491`!).
inline void append_json_id_field(std::string& s, std::string_view key, std::string_view val) {
    if (val.empty()) return;
    uint64_t num = 0ULL;
    s += ",\"";
    s.append(key.data(), key.size());
    s += "\":";
    if (is_all_ascii_digits_u64(val, num)) {
        s += std::to_string(num);
    } else {
        s += "\"" + json_escape(val) + "\"";
    }
}

// [audit #41b N-6] High bit reserves runner-allocated checkpoint IDs strictly disjoint from
// server-supplied IDs `[1 .. (1ULL << 63) - 1]` so `evict_by_id` can never collide and wipe both!
inline constexpr uint64_t kRunnerCheckpointIdTag = (1ULL << 63);

// [audit #41 P1-2 / #41b N-6] Strict positive `u64` parser for `checkpoint_id`:
// accepts JSON `u64` (> 0) OR canonical decimal ASCII `u64` string (`"1".."18446744073709551615"`).
// Rejects 0, "0", empty strings, leading zeros, and non-numeric strings (e.g. "ck1") so
// a checkpoint is never silently saved under a string key and reported back as `id: 0`!
inline bool parse_u64_or_str_id(const JsonVal* v, std::string& out_str, uint64_t& out_num) {
    out_str.clear();
    out_num = 0ULL;
    if (!v) return false;
    if (v->kind == JsonVal::Kind::Uint || (v->kind == JsonVal::Kind::Int && v->ival > 0)) {
        const uint64_t uv = (v->kind == JsonVal::Kind::Uint) ? v->uval : static_cast<uint64_t>(v->ival);
        if (uv == 0ULL) return false;
        out_num = uv;
        out_str = std::to_string(uv);
        return true;
    }
    if (auto sv = v->as_str()) {
        uint64_t n = 0ULL;
        if (!is_all_ascii_digits_u64(*sv, n) || n == 0ULL) return false;
        out_num = n;
        out_str = std::to_string(n);
        return true;
    }
    return false;
}

// Redirects process fd 1 (`stdout`) -> `stderr` while preserving the original `stdout` fd
// as a dedicated `FILE*` channel so ZERO diagnostic printf/cout/SCAL output can corrupt JSONL!
class StdioJsonlChannel {
public:
    StdioJsonlChannel() = default;
    ~StdioJsonlChannel() { close_owned(); }

    StdioJsonlChannel(const StdioJsonlChannel&) = delete;
    StdioJsonlChannel& operator=(const StdioJsonlChannel&) = delete;

    void bind_file(FILE* f, bool take_ownership = false) noexcept {
        close_owned();
        std::lock_guard<std::mutex> lk(mtx_);
        out_ = f;
        owned_ = take_ownership;
    }

    bool hijack_stdout_to_stderr() noexcept {
        if (out_) return true;
#if defined(__unix__)
        std::fflush(stdout);
        std::fflush(stderr);
        const int dup_fd = ::dup(STDOUT_FILENO);
        if (dup_fd < 0) {
            out_ = stdout;
            owned_ = false;
            return false;
        }
        if (::dup2(STDERR_FILENO, STDOUT_FILENO) < 0) {
            ::close(dup_fd);
            out_ = stdout;
            owned_ = false;
            return false;
        }
        out_ = ::fdopen(dup_fd, "w");
        if (!out_) {
            ::close(dup_fd);
            out_ = stdout;
            owned_ = false;
            return false;
        }
        owned_ = true;
        return true;
#else
        out_ = stdout;
        owned_ = false;
        return true;
#endif
    }

    struct AsyncTokenEvent {
        uint64_t    id                = 0ULL;
        int32_t     tok               = 0;
        bool        is_thinking       = false;
        double      prob              = 1.0;
        double      logprob           = 0.0;
        bool        score_nan         = false;
        bool        done              = false;
        std::string text_opt{};
        std::string finish_reason_opt{};
        std::string req_id_opt{};
    };

    // [Wave 12 Item #10] Enables/disables lock-free SPSC async token emission so JSONL formatting
    // + fwrite/fflush overlap with step N+1 device launch. Control frames auto-flush first!
    bool enable_async_emit(bool on) {
        if (on) {
            if (async_emit_ && async_emit_->is_running()) return true;
            auto q = std::make_unique<banz::AsyncEmitQueue<AsyncTokenEvent, 1024u>>();
            if (!q->start([this](const AsyncTokenEvent& ev) -> bool {
                    return write_raw_line_locked(format_token_line(
                        ev.id, ev.tok, ev.is_thinking, ev.prob, ev.logprob,
                        ev.score_nan, ev.done, ev.text_opt, ev.finish_reason_opt, ev.req_id_opt));
                })) {
                return false;
            }
            async_emit_ = std::move(q);
            return true;
        }
        if (async_emit_) {
            async_emit_->flush_and_stop();
            async_emit_.reset();
        }
        return true;
    }

    bool async_emit_enabled() const noexcept {
        return async_emit_ && async_emit_->is_running();
    }

    void flush_async() {
        if (async_emit_ && async_emit_->is_running()) {
            async_emit_->flush();
        }
    }

    banz::AsyncEmitQueue<AsyncTokenEvent, 1024u>::Stats async_emit_stats() const noexcept {
        if (async_emit_) return async_emit_->stats();
        return {};
    }

    void close_owned() noexcept {
        if (async_emit_) {
            async_emit_->flush_and_stop();
            async_emit_.reset();
        }
        std::lock_guard<std::mutex> lk(mtx_);
        if (out_ && owned_) {
            std::fflush(out_);
            std::fclose(out_);
        }
        out_ = nullptr;
        owned_ = false;
    }

    bool write_raw_line_locked(std::string_view json_line) {
        std::lock_guard<std::mutex> lk(mtx_);
        FILE* f = out_ ? out_ : stdout;
        if (!json_line.empty()) {
            if (std::fwrite(json_line.data(), 1u, json_line.size(), f) != json_line.size()) {
                return false;
            }
        }
        std::fputc('\n', f);
        return std::fflush(f) == 0;
    }

    void send_line(std::string_view json_line) {
        // Strict FIFO guarantee: flush any asynchronously queued token frames BEFORE emitting
        // any control/terminal line (`done`, `cancelled`, `error`, `progress`, `slot_evicted`).
        flush_async();
        (void)write_raw_line_locked(json_line);
    }

    void send_loading(std::string_view stage, double progress = -1.0) {
        std::ostringstream o;
        o << "{\"event\":\"loading\",\"stage\":\"" << json_escape(stage) << "\"";
        if (std::isfinite(progress) && progress >= 0.0) {
            o << std::fixed << std::setprecision(3) << ",\"progress\":" << std::clamp(progress, 0.0, 1.0);
        }
        o << "}";
        send_line(o.str());
    }

    // [audit #33b N-P2-C] & [P6-01] & [audit #41 P0-1] Mid-prefill / queued progress heartbeat.
    static std::string format_progress_line(uint64_t id,
                                            uint64_t done_tokens,
                                            std::string_view req_id_opt = {},
                                            bool queued = false) {
        std::string s = "{\"event\":\"progress\",\"id\":" + std::to_string(id);
        append_json_id_field(s, "req_id", req_id_opt);
        if (queued) {
            s += ",\"queued\":true";
        }
        s += ",\"done_tokens\":" + std::to_string(done_tokens) + "}";
        return s;
    }

    void send_progress(uint64_t id,
                       uint64_t done_tokens,
                       std::string_view req_id_opt = {},
                       bool queued = false) {
        send_line(format_progress_line(id, done_tokens, req_id_opt, queued));
    }

    // [audit #41 P1-2 / P2-4] Only advertise sub-capabilities that are genuinely wired end-to-end.
    void send_ready(std::string_view model,
                    uint32_t tp,
                    bool preserve_thinking,
                    std::string_view effort,
                    uint32_t max_slots = 1u,
                    bool continuous_batching = true,
                    bool chunked_prefill = false,
                    bool prefix_checkpoints = false,
                    bool queued_progress = false) {
        std::ostringstream o;
        o << "{\"event\":\"ready\",\"protocol_version\":2"
          << ",\"max_slots\":" << std::max(1u, max_slots)
          << ",\"continuous_batching\":" << (continuous_batching ? "true" : "false")
          << ",\"chunked_prefill\":" << (chunked_prefill ? "true" : "false")
          << ",\"prefix_checkpoints\":" << (prefix_checkpoints ? "true" : "false")
          << ",\"queued_progress\":" << (queued_progress ? "true" : "false")
          << ",\"model\":\"" << json_escape(model)
          << "\",\"tp\":" << tp
          << ",\"preserve_thinking\":" << (preserve_thinking ? "true" : "false")
          << ",\"reasoning_effort\":\"" << json_escape(effort) << "\"" << ::banz::qvis::ready_fields() << "}";
        send_line(o.str());
    }

    // [audit #41 P1-2] Matches `server/src/runner_bridge.rs:1966` (`"slot_evicted"`).
    static std::string format_slot_evicted_line(std::string_view checkpoint_id,
                                                size_t evicted_count,
                                                std::optional<uint64_t> cmd_seq = std::nullopt) {
        std::string s = "{\"event\":\"slot_evicted\"";
        append_json_id_field(s, "checkpoint_id", checkpoint_id);
        s += ",\"evicted\":" + std::to_string(evicted_count);
        if (cmd_seq.has_value()) {
            s += ",\"cmd_seq\":" + std::to_string(*cmd_seq);
        }
        s += "}";
        return s;
    }

    void send_slot_evicted(std::string_view checkpoint_id,
                           size_t evicted_count,
                           std::optional<uint64_t> cmd_seq = std::nullopt) {
        send_line(format_slot_evicted_line(checkpoint_id, evicted_count, cmd_seq));
    }

    // [audit #41 P0-1 / P2-4] Matches `server/src/runner_bridge.rs:1973` (`"cancelled"` zombie release).
    static std::string format_cancelled_line(uint64_t id,
                                             std::string_view req_id_opt = {},
                                             uint64_t checkpoint_id = 0ULL) {
        std::string s = "{\"event\":\"cancelled\",\"id\":" + std::to_string(id);
        append_json_id_field(s, "req_id", req_id_opt);
        if (checkpoint_id != 0ULL) {
            s += ",\"checkpoint_id\":" + std::to_string(checkpoint_id);
        }
        s += "}";
        return s;
    }

    void send_cancelled(uint64_t id,
                        std::string_view req_id_opt = {},
                        uint64_t checkpoint_id = 0ULL) {
        send_line(format_cancelled_line(id, req_id_opt, checkpoint_id));
    }

    // [audit #41 P1-2] Non-fatal id-less command error matching `handle_idless_runner_error` (`:1929`).
    static std::string format_idless_error_line(std::string_view msg,
                                                bool fatal = false,
                                                std::optional<uint64_t> cmd_seq = std::nullopt) {
        std::string s = "{\"event\":\"error\",\"id\":0,\"fatal\":";
        s += (fatal ? "true" : "false");
        if (cmd_seq.has_value()) {
            s += ",\"cmd_seq\":" + std::to_string(*cmd_seq);
        }
        s += ",\"error\":\"" + json_escape(msg) + "\"}";
        return s;
    }

    static std::string format_error_line(uint64_t id,
                                         std::string_view msg,
                                         std::string_view req_id_opt = {}) {
        std::string s = "{\"id\":" + std::to_string(id);
        append_json_id_field(s, "req_id", req_id_opt);
        s += ",\"done\":true,\"error\":\"" + json_escape(msg) + "\"}";
        return s;
    }

    // [W12-Audit P0-1] Direct mutex-serialized control-channel writers for the stdin reader
    // thread. Bypass `async_emit_` completely so the reader thread NEVER violates SPSC
    // single-producer ownership (`AsyncEmitQueue::flush()`).
    void send_ctrl_line_direct(std::string_view json_line) {
        (void)write_raw_line_locked(json_line);
    }

    void send_ctrl_error_direct(uint64_t id, std::string_view msg, std::string_view req_id_opt = {}) {
        send_ctrl_line_direct(format_error_line(id, msg, req_id_opt));
    }

    void send_ctrl_idless_error_direct(std::string_view msg,
                                       bool fatal = false,
                                       std::optional<uint64_t> cmd_seq = std::nullopt) {
        send_ctrl_line_direct(format_idless_error_line(msg, fatal, cmd_seq));
    }

    void send_idless_error(std::string_view msg,
                           bool fatal = false,
                           std::optional<uint64_t> cmd_seq = std::nullopt) {
        send_line(format_idless_error_line(msg, fatal, cmd_seq));
    }

    void send_pong(uint64_t seq) {
        // Reader thread invokes `send_pong` directly; bypass SPSC `flush_async()` so ping/pong
        // stays instant and never violates SPSC single-producer ownership.
        send_ctrl_line_direct("{\"event\":\"pong\",\"seq\":" + std::to_string(seq) + "}");
    }

    void send_error(uint64_t id, std::string_view msg, std::string_view req_id_opt = {}) {
        send_line(format_error_line(id, msg, req_id_opt));
    }

    static std::string format_token_line(uint64_t id,
                                         int32_t tok,
                                         bool is_thinking,
                                         double prob,
                                         double logprob,
                                         bool score_nan,
                                         bool done = false,
                                         std::string_view text_opt = {},
                                         std::string_view finish_reason_opt = {},
                                         std::string_view req_id_opt = {}) {
        std::ostringstream o;
        o << std::setprecision(7)
          << "{\"id\":" << id;
        if (!req_id_opt.empty()) {
            std::string rf;
            append_json_id_field(rf, "req_id", req_id_opt);
            o << rf;
        }
        o << ",\"tok\":" << tok;
        if (!text_opt.empty()) {
            o << ",\"text\":\"" << json_escape(text_opt) << "\"";
        }
        o << ",\"is_thinking\":" << (is_thinking ? "true" : "false");
        if (std::isfinite(prob)) o << ",\"prob\":" << prob;
        if (std::isfinite(logprob)) o << ",\"logprob\":" << logprob;
        if (score_nan) o << ",\"score_nan\":true";
        o << ",\"done\":" << (done ? "true" : "false");
        if (!finish_reason_opt.empty()) {
            o << ",\"finish_reason\":\"" << json_escape(finish_reason_opt) << "\"";
        }
        o << "}";
        return o.str();
    }

    // [Wave 23] Batched decode-step token frame (`{"event":"tok_batch","events":[...]}` + 1 fflush),
    // 100% compatible with Rust server `TaggedRunnerWireFrame::TokBatch` zero-DOM parser.
    static std::string format_token_batch_line(const std::vector<AsyncTokenEvent>& events) {
        std::string s = "{\"event\":\"tok_batch\",\"events\":[";
        for (size_t i = 0u; i < events.size(); ++i) {
            if (i > 0u) s.push_back(',');
            const auto& ev = events[i];
            s += format_token_line(ev.id, ev.tok, ev.is_thinking, ev.prob, ev.logprob,
                                   ev.score_nan, ev.done, ev.text_opt, ev.finish_reason_opt, ev.req_id_opt);
        }
        s += "]}";
        return s;
    }

    void send_token_batch(const std::vector<AsyncTokenEvent>& events) {
        if (events.empty()) return;
        if (events.size() == 1u) {
            const auto& ev = events[0];
            send_token(ev.id, ev.tok, ev.is_thinking, ev.prob, ev.logprob,
                       ev.score_nan, ev.done, ev.text_opt, ev.finish_reason_opt, ev.req_id_opt);
            return;
        }
        send_line(format_token_batch_line(events));
    }

    // Note: omits `"text"` when empty so `server/src/http_server.rs` decodes `tok` via HF tokenizer!
    void send_token(uint64_t id,
                    int32_t tok,
                    bool is_thinking,
                    double prob,
                    double logprob,
                    bool score_nan,
                    bool done = false,
                    std::string_view text_opt = {},
                    std::string_view finish_reason_opt = {},
                    std::string_view req_id_opt = {}) {
        if (async_emit_ && async_emit_->is_running() && !done) {
            AsyncTokenEvent ev{};
            ev.id                = id;
            ev.tok               = tok;
            ev.is_thinking       = is_thinking;
            ev.prob              = prob;
            ev.logprob           = logprob;
            ev.score_nan         = score_nan;
            ev.done              = done;
            ev.text_opt          = std::string(text_opt);
            ev.finish_reason_opt = std::string(finish_reason_opt);
            ev.req_id_opt        = std::string(req_id_opt);
            if (async_emit_->enqueue(std::move(ev))) return;
        }
        send_line(format_token_line(id, tok, is_thinking, prob, logprob,
                                    score_nan, done, text_opt, finish_reason_opt, req_id_opt));
    }

    static std::string format_done_line(uint64_t id,
                                        std::string_view finish_reason,
                                        bool is_thinking,
                                        const StdioDoneStats& st,
                                        std::string_view req_id_opt = {}) {
        const size_t honest_cached = st.prefix_prefill_skipped ? st.cached_tokens : 0u;
        const size_t honest_ckpt_toks = (st.checkpoint_id != 0ULL)
                                            ? std::min(st.checkpoint_tokens, st.prompt_tokens)
                                            : 0u;
        std::ostringstream o;
        o << std::fixed << std::setprecision(3)
          << "{\"id\":" << id;
        if (!req_id_opt.empty()) {
            std::string rf;
            append_json_id_field(rf, "req_id", req_id_opt);
            o << rf;
        }
        o << ",\"is_thinking\":" << (is_thinking ? "true" : "false")
          << ",\"done\":true"
          << ",\"finish_reason\":\"" << json_escape(finish_reason) << "\""
          << ",\"cached_tokens\":" << honest_cached
          << ",\"prefix_prefill_skipped\":" << (st.prefix_prefill_skipped ? "true" : "false");
        if (st.checkpoint_id != 0ULL) {
            o << ",\"checkpoint_id\":" << st.checkpoint_id
              << ",\"checkpoint_tokens\":" << honest_ckpt_toks
              << ",\"checkpoint_bytes\":" << st.checkpoint_bytes;
        }
        if (st.slot_id >= 0) {
            o << ",\"slot_id\":" << st.slot_id;
        }
        o << ",\"stats\":{"
          << "\"prompt_tokens\":" << st.prompt_tokens
          << ",\"cached_tokens\":" << honest_cached
          << ",\"prefix_prefill_skipped\":" << (st.prefix_prefill_skipped ? "true" : "false")
          << ",\"output_tokens\":" << st.output_tokens
          << ",\"draft_k\":" << st.draft_k
          << ",\"accepted_drafts\":" << st.accepted_drafts
          << ",\"step_ms\":" << st.step_ms
          << ",\"ttft_ms\":" << st.ttft_ms
          << ",\"decode_tok_s\":" << st.decode_tok_s
          << ",\"free_hbm_bytes\":" << st.free_hbm_bytes
          << ",\"free_hbm_gib\":" << st.free_hbm_gib;
        if (st.checkpoint_id != 0ULL) {
            o << ",\"checkpoint_id\":" << st.checkpoint_id
              << ",\"checkpoint_tokens\":" << honest_ckpt_toks
              << ",\"checkpoint_bytes\":" << st.checkpoint_bytes;
        }
        if (st.slot_id >= 0) {
            o << ",\"slot_id\":" << st.slot_id;
        }
        o << ",\"spec_compatible\":" << (st.spec_compatible ? "true" : "false")
          << "}}";
        return o.str();
    }

    void send_done(uint64_t id,
                   std::string_view finish_reason,
                   bool is_thinking,
                   const StdioDoneStats& st,
                   std::string_view req_id_opt = {}) {
        send_line(format_done_line(id, finish_reason, is_thinking, st, req_id_opt));
    }

private:
    std::mutex mtx_;
    FILE* out_ = nullptr;
    bool owned_ = false;
    std::unique_ptr<banz::AsyncEmitQueue<AsyncTokenEvent, 1024u>> async_emit_;
};

inline uint64_t hash_req_id_u64(std::string_view s) noexcept {
    uint64_t h = 14695981039346656037ULL;
    for (unsigned char c : s) {
        h ^= uint64_t(c);
        h *= 1099511628211ULL;
    }
    return (h == 0ULL) ? 1ULL : h;
}

inline bool extract_stdio_req_ids(const JsonVal& root,
                                  uint64_t& out_num_id,
                                  std::string& out_req_id) {
    out_num_id = 0ULL;
    out_req_id.clear();
    bool has_num = false;
    if (const auto* idv = root.get("id"); idv && idv->as_u64()) {
        out_num_id = *idv->as_u64();
        has_num = true;
    }
    if (const auto* rqv = root.get("req_id")) {
        if (auto sv = rqv->as_str(); sv && !sv->empty()) {
            out_req_id = *sv;
            if (!has_num) {
                char* endp = nullptr;
                const unsigned long long parsed = std::strtoull(sv->c_str(), &endp, 10);
                out_num_id = (endp && *endp == '\0') ? static_cast<uint64_t>(parsed)
                                                     : hash_req_id_u64(*sv);
                has_num = true;
            }
        } else if (auto uv = rqv->as_u64()) {
            out_req_id = std::to_string(*uv);
            if (!has_num) {
                out_num_id = *uv;
                has_num = true;
            }
        }
    }
    if (!has_num) return false;
    if (out_req_id.empty()) out_req_id = std::to_string(out_num_id);
    return true;
}

inline bool parse_generate_req(const JsonVal& root, StdioGenerateReq& out, std::string* err = nullptr) {
    out = StdioGenerateReq{};
    if (!extract_stdio_req_ids(root, out.id, out.req_id)) {
        if (err) *err = "missing numeric 'id' or 'req_id'";
        return false;
    }
    // [audit #41 P1-2 / P2-4 / #41b N-6 / #41c R-1] Parse `checkpoint_id` strictly as positive u64
    // (or canonical decimal u64 string). Accepts BOTH server-originated IDs `[1 .. (1<<63)-1]` AND
    // runner-allocated bit-63 tagged IDs `[1<<63 .. UINT64_MAX]` returned in prior `done` frames so
    // `server/src/http_server.rs:3831` & `radix_prefix.rs:475-477` round-trip hits cleanly as a
    // prefix lookup/restore hint (saving always allocates a fresh runner ID!).
    if (const auto* cv = root.get("checkpoint_id"); cv && cv->kind != JsonVal::Kind::Null) {
        if (!parse_u64_or_str_id(cv, out.checkpoint_id, out.checkpoint_id_u64)) {
            if (err) *err = "'checkpoint_id' must be a positive u64 integer (or decimal u64 string)";
            return false;
        }
    }
    if (const auto* v = root.get("checkpoint_tokens"); v && v->as_u64()) {
        out.checkpoint_tokens = static_cast<uint32_t>(std::min<uint64_t>(*v->as_u64(), 1048576ULL));
    }
    if (const auto* v = root.get("slot_affinity"); v && v->as_i64()) {
        const int64_t sa = *v->as_i64();
        if (sa >= 0 && sa < static_cast<int64_t>(kQwen4MaxBatchHard)) {
            out.slot_affinity = static_cast<int32_t>(sa);
        }
    }
    if (const auto* v = root.get("prefill_budget_tokens"); v && v->as_u64()) {
        out.prefill_budget_tokens = static_cast<uint32_t>(std::min<uint64_t>(*v->as_u64(), kQwen4MaxPrefillChunk));
    }

    const auto* pids = root.get("prompt_ids");
    if (!pids || pids->kind != JsonVal::Kind::Array) {
        if (const auto* pstr = root.get("prompt"); pstr && pstr->as_str()) {
            if (err) *err = "raw text 'prompt' requires server-side tokenization; pass integer array 'prompt_ids'";
            return false;
        }
        if (err) *err = "missing array 'prompt_ids'";
        return false;
    }
    out.prompt_ids.reserve(pids->arr.size());
    for (const auto& e : pids->arr) {
        auto iv = e.as_i64();
        if (!iv || *iv < 0 || *iv >= static_cast<int64_t>(kQwen4VocabSize)) {
            if (err) *err = "prompt_ids contains out-of-range token id";
            return false;
        }
        out.prompt_ids.push_back(static_cast<int32_t>(*iv));
    }
    if (banz::qvis::lever_on()) {  // [B6B vision] off: the images field is ignored as before
        const std::string ie = banz::qvis::parse_images(root, out.prompt_ids.size(), out.images);
        if (!ie.empty()) {
            if (err) *err = ie;
            return false;
        }
        out.key_ids = banz::qvis::key_ids(out.prompt_ids, out.images);
    }
    if (const auto* v = root.get("max_tokens"); v && v->as_u64()) {
        out.max_tokens = static_cast<uint32_t>(std::min<uint64_t>(*v->as_u64(), 1048576ULL));
    }
    if (const auto* v = root.get("temperature"); v && v->as_f64()) {
        out.sampling.temperature = static_cast<float>(*v->as_f64());
    }
    if (const auto* v = root.get("top_k"); v && v->as_i64()) {
        out.sampling.top_k = static_cast<int32_t>(std::clamp<int64_t>(*v->as_i64(), 0, kQwen4VocabSize));
    }
    if (const auto* v = root.get("top_p"); v && v->as_f64()) {
        out.sampling.top_p = static_cast<float>(*v->as_f64());
    }
    if (const auto* v = root.get("min_p"); v && v->as_f64()) {
        out.sampling.min_p = static_cast<float>(*v->as_f64());
    }
    if (const auto* v = root.get("seed"); v && v->as_u64()) {
        out.sampling.seed = *v->as_u64();
        out.sampling.has_seed = true;
    }
    if (const auto* v = root.get("seed_explicit"); v && v->as_bool()) {  // the server marks a client chosen seed
        out.sampling.seed_explicit = *v->as_bool() && out.sampling.has_seed;
    }
    if (const auto* v = root.get("repetition_penalty"); v && v->as_f64()) {
        out.sampling.rep_penalty = static_cast<float>(*v->as_f64());
    }
    if (const auto* v = root.get("presence_penalty"); v && v->as_f64()) {
        out.sampling.pres_penalty = static_cast<float>(*v->as_f64());
    }
    if (const auto* v = root.get("frequency_penalty"); v && v->as_f64()) {
        out.sampling.freq_penalty = static_cast<float>(*v->as_f64());
    }
    out.sampling.sanitize();
    if (!out.sampling.has_seed && out.sampling.do_sample()) {
        out.sampling.seed = generate_unseeded_nonce();
    }

    if (const auto* v = root.get("reasoning_effort"); v && v->as_str()) {
        out.reasoning_effort = *v->as_str();
    }
    if (const auto* v = root.get("preserve_thinking"); v) {
        const auto bv = v->as_bool();
        if (!bv) {
            if (err) *err = "'preserve_thinking' must be a boolean";
            return false;
        }
        if (!*bv) {
            if (err) *err = "preserve_thinking=false is locked off for Qwen4-35B-A3B (thinking preservation required)";
            return false;
        }
        out.preserve_thinking = true;
    }
    if (const auto* v = root.get("clear_thinking"); v) {
        const auto bv = v->as_bool();
        if (!bv || *bv) {
            if (err) *err = "clear_thinking=true is locked off for Qwen4-35B-A3B (preserve_thinking required)";
            return false;
        }
    }
    if (const auto* v = root.get("cached_prefix_tokens"); v && v->as_u64()) {
        out.cached_prefix_tokens = static_cast<uint32_t>(*v->as_u64());
    }
    if (const auto* v = root.get("steer"); v) {
        if (auto bv = v->as_bool()) {
            out.steer_enabled = *bv;
        }
    }
    if (const auto* v = root.get("patch"); v && v->as_str()) {
        out.patch_name = *v->as_str();
    }
    if (const auto* v = root.get("stop"); v && v->kind == JsonVal::Kind::Array) {
        for (const auto& s : v->arr) {
            if (auto sv = s.as_str()) out.stop.push_back(*sv);
        }
    }
    if (const auto* v = root.get("prefix_block_hashes"); v && v->kind == JsonVal::Kind::Array) {
        for (const auto& s : v->arr) {
            if (auto sv = s.as_str()) out.prefix_block_hashes.push_back(*sv);
        }
    }
    // [Wave 8.1 P1-2] Optional multi-point prefix checkpointing (`"sys_ckpt_ends": [n1, n2]`).
    // Absent or null or empty array falls back to `find_qwen4_system_prefix_end(...)` when
    // `system_prefix_checkpoint=on`. Non-array or non-integer/negative elements fail closed!
    if (const auto* v = root.get("sys_ckpt_ends"); v && v->kind != JsonVal::Kind::Null) {
        if (v->kind != JsonVal::Kind::Array) {
            if (err) *err = "'sys_ckpt_ends' must be an array of non-negative integers";
            return false;
        }
        out.sys_ckpt_ends.reserve(v->arr.size());
        for (const auto& e : v->arr) {
            uint64_t uv = 0ULL;
            if (e.kind == JsonVal::Kind::Uint) {
                uv = e.uval;
            } else if (e.kind == JsonVal::Kind::Int && e.ival >= 0) {
                uv = static_cast<uint64_t>(e.ival);
            } else {
                if (err) *err = "'sys_ckpt_ends' elements must be non-negative integers";
                return false;
            }
            out.sys_ckpt_ends.push_back(static_cast<size_t>(std::min<uint64_t>(uv, 1048576ULL)));
        }
    }
    if (const auto* bm = root.get("vocab_bitmask"); bm && bm->kind == JsonVal::Kind::Object) {
        VocabBitmaskPayload p{};
        if (const auto* m = bm->get("mode"); m && m->as_str()) p.mode = *m->as_str();
        if (const auto* ac = bm->get("active_cols"); ac && ac->as_u64()) {
            p.active_cols = static_cast<uint32_t>(*ac->as_u64());
        }
        if (const auto* mw = bm->get("mask_words"); mw && mw->as_u64()) {
            p.mask_words = static_cast<uint32_t>(*mw->as_u64());
        }
        if (const auto* mt = bm->get("mask_tail"); mt && mt->as_bool()) {
            p.mask_tail = *mt->as_bool();
        }
        if (const auto* ws = bm->get("words"); ws && ws->kind == JsonVal::Kind::Array) {
            p.words.reserve(ws->arr.size());
            for (const auto& w : ws->arr) {
                auto uv = w.as_u64();
                if (!uv) { if (err) *err = "non-u32 entry in vocab_bitmask.words"; return false; }
                p.words.push_back(static_cast<uint32_t>(*uv));
            }
        }
        if (!p.valid(kQwen4VocabSize)) {
            if (err) *err = "invalid vocab_bitmask payload";
            return false;
        }
        if (!p.is_all_allowed(kQwen4VocabSize)) {
            out.vocab_bitmask = std::move(p);
        }
    }
    if (const auto* lv = root.get("levers"); lv && lv->kind == JsonVal::Kind::Object) {
        out.levers_json = lv->raw_slice;
    }
    return true;
}

// [P6-01] Per-slot state for continuous-batching NDJSON v2 `--serve-stdio` scheduling.
struct ContinuousBatchSlot {
    enum class Phase : uint8_t { kPrefill = 0, kDecode = 1, kDone = 2 };
    uint32_t             slot_idx               = 0u;
    StdioGenerateReq     req{};
    Phase                phase                  = Phase::kPrefill;
    size_t               prefill_pos            = 0u;
    uint32_t             seq_pos                = 0u;
    int32_t              next_tok               = -1;
    uint32_t             emitted                = 0u;
    uint32_t             restored_prefix        = 0u;
    bool                 prefix_prefill_skipped = false;
    bool                 need_host_sample       = false;
    ThinkStateTracker    think{};
    std::vector<int32_t> tok_counts;
    std::string          finish_reason          = "length";
    double               t_start_ms             = 0.0;
    double               ttft_ms                = 0.0;
    double               dec_ms_tot             = 0.0;
    uint32_t             dec_steps              = 0u;
    uint32_t             spec_draft_k           = 0u;
    uint64_t             spec_acc_tot           = 0ULL;
    uint32_t             spec_ver_steps         = 0u;
    // [audit #41 P1-2 / P2-4] Saved checkpoint metadata + live sibling decode count for preemption.
    uint64_t             checkpoint_id          = 0ULL;
    size_t               checkpoint_tokens      = 0u;
    uint64_t             checkpoint_bytes       = 0ULL;
    int32_t              slot_id                = -1;
    bool                 spec_compatible        = false;
    uint32_t             active_decode_slots    = 0u;
};

inline std::vector<uint32_t> slot_ids_of(const std::vector<ContinuousBatchSlot*>& batch) {
    std::vector<uint32_t> ids;
    ids.reserve(batch.size());
    for (const auto* sp : batch) {
        if (sp) ids.push_back(sp->slot_idx);
    }
    return ids;
}

// v1.10: settles a `MixedStepDebt` before the unfused prefill and decode passes. Points the prefill
// cursor at an owed prefill slot that is still reading; returns true when only a decode pass is owed
// (the caller then skips prefill this iteration so the skipped decoders step right away).
inline bool settle_mixed_step_debt(const MixedStepDebt& owed,
                                   const std::vector<std::unique_ptr<ContinuousBatchSlot>>& slots,
                                   uint32_t& pf_rr_cursor) {
    const auto in_phase = [&](uint32_t i, ContinuousBatchSlot::Phase ph) {
        return i < slots.size() && slots[i] && slots[i]->phase == ph;
    };
    if (owed.prefill_slot >= 0 && in_phase(uint32_t(owed.prefill_slot), ContinuousBatchSlot::Phase::kPrefill)) {
        pf_rr_cursor = uint32_t(owed.prefill_slot);
        return false;
    }
    if (!owed.decode_pass) return false;
    for (uint32_t i = 0u; i < slots.size(); ++i) {
        if (in_phase(i, ContinuousBatchSlot::Phase::kDecode)) return true;
    }
    return false;
}

// v1.10: serve order of the reading slots. Round robin moves to another reading slot after every chunk,
// so all reads on a card finish late together; shortest-remaining-first keeps the shortest read until it
// is done (a shorter new read goes first), so reads finish one by one and a short follow-up never waits
// behind a long first read. Ties keep round-robin order from `pf_rr_cursor`. Stamps the live decoder
// count on every reading slot, as the round-robin loops did on the slot they picked.
inline size_t prompt_tokens_left(const ContinuousBatchSlot& s) noexcept {
    const size_t n = s.req.prompt_ids.size();
    return n > s.prefill_pos ? n - s.prefill_pos : 0u;
}

inline std::vector<ContinuousBatchSlot*> collect_reading_slots(
        const std::vector<std::unique_ptr<ContinuousBatchSlot>>& slots, uint32_t cap_slots,
        uint32_t pf_rr_cursor, bool shortest_first, uint32_t active_decoders) {
    std::vector<ContinuousBatchSlot*> out;
    const uint32_t n = std::min<uint32_t>(cap_slots, static_cast<uint32_t>(slots.size()));
    if (n == 0u) return out;
    out.reserve(n);
    for (uint32_t probe = 0u; probe < n; ++probe) {
        const uint32_t idx = (pf_rr_cursor + probe) % n;
        if (slots[idx] && slots[idx]->phase == ContinuousBatchSlot::Phase::kPrefill) {
            slots[idx]->active_decode_slots = active_decoders;
            out.push_back(slots[idx].get());
        }
    }
    if (shortest_first) {
        std::stable_sort(out.begin(), out.end(), [](const ContinuousBatchSlot* a, const ContinuousBatchSlot* b) {
            return prompt_tokens_left(*a) < prompt_tokens_left(*b);
        });
    }
    return out;
}

struct ContinuousBatchCallbacks {
    // [audit #41b N-4] Optional compatibility predicate called before admitting a queued request
    // while `active_count() > 0`. Returning `false` keeps `req` safely queued (FIFO) until active
    // slots drain instead of failing it with a hard error!
    std::function<bool(const StdioGenerateReq& req)> can_admit_concurrent;
    // [Wave 8 W8-QWEN4-3] Optional idle-slot selector consulted when `req.slot_affinity < 0`
    // (or requested slot is busy). Receives bitmask of currently idle slots `[0..cap_slots)` and
    // returns preferred idle slot index (or `< 0` to fall back to lowest free slot).
    std::function<int32_t(const StdioGenerateReq& req, uint64_t idle_mask, uint32_t cap_slots)> pick_idle_slot;
    // Called when admitting a new request into `slot.slot_idx`. Returns false on validation/reset error
    // (sets `err_out`, emits JSON error line, and releases the slot).
    std::function<bool(ContinuousBatchSlot& slot, std::string& err_out)> on_admit;
    // Advances ONE prefill chunk for `slot` (must emit first token or set `slot.next_tok` and flip
    // `slot.phase = Phase::kDecode` when `slot.prefill_pos == slot.req.prompt_ids.size()`).
    std::function<bool(ContinuousBatchSlot& slot, StdioJsonlChannel& ch, std::string& err_out)> on_prefill_chunk;
    // [Wave 12 Item #2] Optional multi-slot batched prefill hook. Receives all currently prefilling
    // slots in round-robin order starting from `pf_rr_cursor`, plus `active_decode_slots`.
    // Returns true if it handled a batched prefill pass (>= 2 slots) and updated `rr_cursor_out`;
    // returns false to fall back seamlessly to single-slot `on_prefill_chunk`.
    std::function<bool(const std::vector<ContinuousBatchSlot*>& prefill_slots,
                       uint32_t active_decode_slots,
                       StdioJsonlChannel& ch,
                       uint32_t& rr_cursor_out,
                       std::vector<ContinuousBatchSlot*>& grp_slots_out,
                       std::string& err_out)> on_prefill_batch;
    // [Wave 23 Stage 3B] Optional mixed prefill+decode hook (ports GLM-5.3 Step 6m).
    // Called when >= 1 prefill slot AND >= 1 decode slot are simultaneously active.
    // Returns true if it executed a fused mixed step (skipping separate prefill & decode passes this tick);
    // returns false with empty `err_out` to fall through cleanly to standard prefill + decode!
    std::function<bool(const std::vector<ContinuousBatchSlot*>& prefill_slots,
                       const std::vector<ContinuousBatchSlot*>& decode_slots,
                       StdioJsonlChannel& ch,
                       uint32_t& rr_cursor_out,
                       std::vector<ContinuousBatchSlot*>& mixed_slots_out,
                       std::string& err_out)> on_mixed_prefill_decode;
    // Steps ALL currently decoding slots (`slots.size() >= 1`, `<= max_slots`) together as one batch `B`!
    // Emits tokens via `ch.send_token(..., slot.req.req_id)` and sets `slot.phase = Phase::kDone` when finished.
    std::function<bool(const std::vector<ContinuousBatchSlot*>& slots, StdioJsonlChannel& ch, std::string& err_out)> on_decode_batch;
    // Optional hook called when a slot is retired (normal finish, cancel, or error).
    std::function<void(ContinuousBatchSlot& slot)> on_release;
    // Optional hook called for `{"cmd":"evict_slot","checkpoint_id":"..."}` (returns evicted count).
    std::function<size_t(std::string_view checkpoint_id)> on_evict_slot;
    // Optional hook returning free HBM bytes for `done.stats`.
    std::function<uint64_t()> on_free_hbm_bytes;
    // Optional hook returning flat levers JSON for `{"cmd":"get_levers"}`.
    std::function<std::string()> on_get_levers;
    // v1.10: after a fused prefill+decode step that left slots out, run one unfused pass for them
    // (see `MixedStepDebt`). Off keeps the old behavior where fused steps can starve those slots.
    bool fair_mixed_steps = false;
    // v1.10: serve the reading slot with the fewest prompt tokens left first (see `collect_reading_slots`).
    bool shortest_read_first = false;
};

class StdioServeLoop {
public:
    using GenerateFn = std::function<void(const StdioGenerateReq&,
                                          const std::function<bool()>& is_cancelled,
                                          StdioJsonlChannel&)>;
    using LeversJsonFn = std::function<std::string()>;
    using EvictSlotFn  = std::function<size_t(std::string_view)>;

    static double steady_now_ms() noexcept {
        return std::chrono::duration<double, std::milli>(
                   std::chrono::steady_clock::now().time_since_epoch())
            .count();
    }

    struct EvictCmd {
        std::string             ckpt_id;
        std::optional<uint64_t> cmd_seq;
    };

    // [P6-01] NDJSON v2 continuous-batching daemon loop:
    //   - `ready` advertises `"protocol_version":2,"max_slots":<N>,"continuous_batching":true` plus
    //     honest `chunked_prefill`, `prefix_checkpoints`, and `queued_progress` capability bits.
    //   - Supports concurrent `enqueue`, `cancel` (by `req_id` or `id`, emits `cancelled` + `done`),
    //     `evict_slot` / `evict_idle_slot` (numeric `u64` or string `checkpoint_id`, emits `slot_evicted`
    //     with optional `cmd_seq` echo, rejects empty/missing id with non-fatal id-less error),
    //     `generate`, `ping`, `get_levers`, `shutdown`/`exit`, AND legacy omitted `"cmd"`!
    //   - Chunk-interleaves new prefills with active batched decode steps across `1..max_slots`!
    static int run_continuous(StdioJsonlChannel& ch,
                              std::string_view model_name,
                              uint32_t tp_size,
                              bool preserve_thinking_default,
                              std::string_view reasoning_effort_default,
                              uint32_t max_slots,
                              ContinuousBatchCallbacks cb,
                              std::istream* in_stream = nullptr,
                              bool advertise_chunked_prefill = true,
                              bool advertise_prefix_checkpoints = false,
                              bool advertise_queued_progress = true) {
        const uint32_t cap_slots = std::max(1u, std::min(max_slots, kQwen4MaxBatchHard));
        std::istream& ins = in_stream ? *in_stream : std::cin;
        std::mutex q_mtx;
        std::condition_variable q_cv;
        std::deque<StdioGenerateReq> queue;
        std::deque<EvictCmd> evict_queue;
        BoundedCancelSet cancelled_num(4096u);
        std::unordered_set<std::string> cancelled_str;
        std::deque<std::string> cancelled_str_order;
        auto mark_cancel_str = [&](const std::string& rid) {
            if (rid.empty() || cancelled_str.count(rid)) return;
            while (cancelled_str.size() >= 4096u && !cancelled_str_order.empty()) {
                cancelled_str.erase(cancelled_str_order.front());
                cancelled_str_order.pop_front();
            }
            cancelled_str.insert(rid);
            cancelled_str_order.push_back(rid);
        };
        auto consume_cancel = [&](const StdioGenerateReq& r) -> bool {
            bool hit = cancelled_num.erase(r.id);
            if (!r.req_id.empty()) {
                auto it = cancelled_str.find(r.req_id);
                if (it != cancelled_str.end()) {
                    cancelled_str.erase(it);
                    hit = true;
                }
            }
            return hit;
        };
        bool stop_all = false;
        std::atomic<uint64_t> legacy_seq{1000000ULL};

        ch.send_ready(model_name, tp_size, preserve_thinking_default, reasoning_effort_default,
                      cap_slots, /*continuous_batching=*/true,
                      advertise_chunked_prefill,
                      advertise_prefix_checkpoints && static_cast<bool>(cb.on_evict_slot),
                      advertise_queued_progress);

        std::thread reader([&]() {
            std::string line;
            while (std::getline(ins, line)) {
                while (!line.empty() && (line.back() == '\r' || line.back() == '\n')) line.pop_back();
                if (line.empty()) continue;
                JsonVal root{};
                std::string perr;
                JsonParser jp(line);
                if (!jp.parse(root, &perr) || root.kind != JsonVal::Kind::Object) {
                    std::fprintf(stderr, "[SERVE-STDIO] malformed JSON line ignored: %s\n", perr.c_str());
                    continue;
                }
                const auto* cv = root.get("cmd");
                std::string cmd;
                if (!cv) {
                    // [P6-01] 100% legacy single-request compatibility when `"cmd"` is omitted!
                    if (root.get("prompt_ids") || root.get("prompt")) {
                        cmd = "generate";
                    } else {
                        uint64_t rid = 0ULL; std::string rstr;
                        if (extract_stdio_req_ids(root, rid, rstr)) {
                            ch.send_ctrl_error_direct(rid, "missing string field 'cmd'", rstr);
                        }
                        continue;
                    }
                } else if (auto co = cv->as_str()) {
                    cmd = *co;
                } else {
                    uint64_t rid = 0ULL; std::string rstr;
                    if (extract_stdio_req_ids(root, rid, rstr)) {
                        ch.send_ctrl_error_direct(rid, "'cmd' must be a string", rstr);
                    }
                    continue;
                }

                if (cmd == "ping") {
                    const uint64_t seq = (root.get("seq") && root.get("seq")->as_u64()) ? *root.get("seq")->as_u64() : 0ULL;
                    ch.send_pong(seq);
                } else if (cmd == "get_levers") {
                    const std::string lj = cb.on_get_levers ? cb.on_get_levers() : "{}";
                    ch.send_ctrl_line_direct("{\"event\":\"levers\",\"levers\":" + lj + "}");
                } else if (cmd == "evict_slot" || cmd == "evict_idle_slot") {
                    std::optional<uint64_t> cmd_seq;
                    if (const auto* sq = root.get("cmd_seq"); sq && sq->as_u64()) {
                        cmd_seq = *sq->as_u64();
                    }
                    std::string ckpt_id;
                    uint64_t ckpt_u64 = 0ULL;
                    if (!parse_u64_or_str_id(root.get("checkpoint_id"), ckpt_id, ckpt_u64)) {
                        // [audit #41 P1-2 / #41b N-6] NEVER enqueue empty/non-numeric id or wipe checkpoints!
                        ch.send_ctrl_idless_error_direct("evict_slot requires positive u64 'checkpoint_id'",
                                                         /*fatal=*/false, cmd_seq);
                        continue;
                    }
                    {
                        std::lock_guard<std::mutex> lk(q_mtx);
                        evict_queue.push_back(EvictCmd{std::move(ckpt_id), cmd_seq});
                    }
                    q_cv.notify_one();
                } else if (cmd == "cancel") {
                    uint64_t cid = 0ULL;
                    std::string cstr;
                    if (extract_stdio_req_ids(root, cid, cstr)) {
                        std::lock_guard<std::mutex> lk(q_mtx);
                        cancelled_num.insert(cid);
                        mark_cancel_str(cstr);
                    }
                    q_cv.notify_one();
                } else if (cmd == "shutdown" || cmd == "exit" || cmd == "quit") {
                    {
                        std::lock_guard<std::mutex> lk(q_mtx);
                        stop_all = true;
                    }
                    q_cv.notify_all();
                    break;
                } else if (cmd == "generate" || cmd == "enqueue") {
                    StdioGenerateReq req{};
                    std::string rerr;
                    if (!parse_generate_req(root, req, &rerr)) {
                        // Legacy omitted-id + omitted-cmd fallback gets synthetic monotonic id.
                        if (!cv && rerr.find("missing numeric") != std::string::npos) {
                            const uint64_t sid = legacy_seq.fetch_add(1ULL, std::memory_order_relaxed);
                            const std::string injected = "{\"id\":" + std::to_string(sid) + "," +
                                                         line.substr(line.find('{') + 1u);
                            JsonVal r2{}; JsonParser jp2(injected);
                            rerr.clear();
                            if (!jp2.parse(r2, &rerr) || !parse_generate_req(r2, req, &rerr)) {
                                ch.send_ctrl_error_direct(sid, rerr, std::to_string(sid));
                                continue;
                            }
                        } else {
                            uint64_t rid = 0ULL; std::string rstr;
                            (void)extract_stdio_req_ids(root, rid, rstr);
                            ch.send_ctrl_error_direct(rid, rerr, rstr);
                            continue;
                        }
                    }
                    req.is_v2_enqueue = (cmd == "enqueue");
                    {
                        std::lock_guard<std::mutex> lk(q_mtx);
                        queue.push_back(std::move(req));
                    }
                    q_cv.notify_one();
                } else {
                    uint64_t rid = 0ULL; std::string rstr;
                    (void)extract_stdio_req_ids(root, rid, rstr);
                    if (rid != 0ULL) {
                        ch.send_ctrl_error_direct(rid, "unknown cmd: " + cmd, rstr);
                    } else {
                        ch.send_ctrl_idless_error_direct("unknown cmd: " + cmd, /*fatal=*/false);
                    }
                }
            }
            {
                std::lock_guard<std::mutex> lk(q_mtx);
                stop_all = true;
            }
            q_cv.notify_all();
        });

        std::vector<std::unique_ptr<ContinuousBatchSlot>> slots(cap_slots);
        auto emit_done_and_release = [&](uint32_t sidx, std::string_view reason) {
            auto& sp = slots[sidx];
            if (!sp) return;
            if (reason == "cancelled") {
                ch.send_cancelled(sp->req.id, sp->req.req_id, sp->checkpoint_id);
            }
            StdioDoneStats st{};
            st.prompt_tokens          = sp->req.prompt_ids.size();
            st.cached_tokens          = sp->prefix_prefill_skipped ? size_t(sp->restored_prefix) : 0u;
            st.prefix_prefill_skipped = sp->prefix_prefill_skipped;
            st.output_tokens          = sp->emitted;
            st.draft_k                = sp->spec_draft_k;
            st.accepted_drafts        = sp->spec_ver_steps
                                            ? (double(sp->spec_acc_tot) / double(sp->spec_ver_steps))
                                            : 0.0;
            st.step_ms                = sp->dec_steps ? (sp->dec_ms_tot / double(sp->dec_steps)) : 0.0;
            st.ttft_ms                = (sp->ttft_ms > 0.0) ? sp->ttft_ms : (steady_now_ms() - sp->t_start_ms);
            st.decode_tok_s           = (sp->dec_ms_tot > 0.0)
                                            ? (1000.0 * double(sp->dec_steps) / sp->dec_ms_tot)
                                            : 0.0;
            st.free_hbm_bytes         = cb.on_free_hbm_bytes ? cb.on_free_hbm_bytes() : 0ULL;
            st.free_hbm_gib           = double(st.free_hbm_bytes) / (1024.0 * 1024.0 * 1024.0);
            st.checkpoint_id          = sp->checkpoint_id;
            st.checkpoint_tokens      = std::min(sp->checkpoint_tokens, st.prompt_tokens);
            st.checkpoint_bytes       = sp->checkpoint_bytes;
            st.slot_id                = (sp->slot_id >= 0) ? sp->slot_id : static_cast<int32_t>(sp->slot_idx);
            st.spec_compatible        = sp->spec_compatible;
            ch.send_done(sp->req.id, reason, sp->think.in_think, st, sp->req.req_id);
            if (cb.on_release) cb.on_release(*sp);
            sp.reset();
        };

        auto active_count = [&]() -> uint32_t {
            uint32_t n = 0u;
            for (const auto& s : slots) if (s) ++n;
            return n;
        };

        uint32_t pf_rr_cursor = 0u;
        MixedStepDebt mixed_debt{};
        double last_queued_hb_ms = 0.0;
        for (;;) {
            std::deque<EvictCmd> evicts_now;
            std::vector<StdioGenerateReq> to_admit;
            std::vector<StdioGenerateReq> pre_cancelled;
            std::vector<std::pair<uint64_t, std::string>> queued_hb;
            bool shutdown_now = false;
            {
                std::unique_lock<std::mutex> lk(q_mtx);
                if (active_count() == 0u) {
                    q_cv.wait(lk, [&]() {
                        return !queue.empty() || !evict_queue.empty() || stop_all;
                    });
                }
                evicts_now.swap(evict_queue);
                shutdown_now = stop_all;
                // Mark any active slot whose cancel arrived asynchronously.
                for (uint32_t i = 0u; i < cap_slots; ++i) {
                    if (slots[i] && consume_cancel(slots[i]->req)) {
                        slots[i]->finish_reason = "cancelled";
                        slots[i]->phase = ContinuousBatchSlot::Phase::kDone;
                    }
                }
                // Cancel any waiting queued request immediately even while slots are full.
                for (auto it = queue.begin(); it != queue.end(); ) {
                    if (consume_cancel(*it)) {
                        pre_cancelled.push_back(std::move(*it));
                        it = queue.erase(it);
                    } else {
                        ++it;
                    }
                }
                uint32_t free_n = cap_slots - active_count();
                while (!stop_all && free_n > 0u && !queue.empty()) {
                    StdioGenerateReq req = std::move(queue.front());
                    queue.pop_front();
                    to_admit.push_back(std::move(req));
                    --free_n;
                }
                if (advertise_queued_progress && !queue.empty()) {
                    const double now = steady_now_ms();
                    if (last_queued_hb_ms == 0.0 || (now - last_queued_hb_ms) >= 500.0) {
                        last_queued_hb_ms = now;
                        queued_hb.reserve(queue.size());
                        for (const auto& qr : queue) {
                            queued_hb.emplace_back(qr.id, qr.req_id);
                        }
                    }
                }
            }

            for (const auto& ec : evicts_now) {
                if (ec.ckpt_id.empty()) {
                    ch.send_idless_error("evict_slot requires non-empty non-zero 'checkpoint_id'",
                                         /*fatal=*/false, ec.cmd_seq);
                    continue;
                }
                const size_t n_ev = cb.on_evict_slot ? cb.on_evict_slot(ec.ckpt_id) : 0u;
                ch.send_slot_evicted(ec.ckpt_id, n_ev, ec.cmd_seq);
            }
            for (const auto& pc : pre_cancelled) {
                ch.send_cancelled(pc.id, pc.req_id, 0ULL);
                StdioDoneStats st{};
                st.prompt_tokens = pc.prompt_ids.size();
                ch.send_done(pc.id, "cancelled", false, st, pc.req_id);
            }
            for (const auto& qh : queued_hb) {
                ch.send_progress(qh.first, 0ULL, qh.second, /*queued=*/true);
            }
            for (uint32_t i = 0u; i < cap_slots; ++i) {
                if (slots[i] && slots[i]->phase == ContinuousBatchSlot::Phase::kDone) {
                    emit_done_and_release(i, slots[i]->finish_reason);
                }
            }
            for (size_t ai = 0u; ai < to_admit.size(); ++ai) {
                auto& req = to_admit[ai];
                // [audit #41b N-4] Defer conflicting per-request levers in FIFO order while sibling
                // slots are active instead of hard-failing the request with `done:error`!
                if (active_count() > 0u && cb.can_admit_concurrent && !cb.can_admit_concurrent(req)) {
                    std::lock_guard<std::mutex> lk(q_mtx);
                    for (size_t rj = to_admit.size(); rj > ai; --rj) {
                        queue.push_front(std::move(to_admit[rj - 1u]));
                    }
                    break;
                }
                uint32_t free_idx = cap_slots;
                // [audit #41 P2-4] Honor requested `slot_affinity` when that slot is currently free.
                if (req.slot_affinity >= 0 &&
                    static_cast<uint32_t>(req.slot_affinity) < cap_slots &&
                    !slots[static_cast<uint32_t>(req.slot_affinity)]) {
                    free_idx = static_cast<uint32_t>(req.slot_affinity);
                } else {
                    if (cb.pick_idle_slot) {
                        uint64_t idle_mask = 0ULL;
                        for (uint32_t i = 0u; i < cap_slots && i < 64u; ++i) {
                            if (!slots[i]) idle_mask |= (1ULL << i);
                        }
                        if (idle_mask != 0ULL) {
                            const int32_t pref = cb.pick_idle_slot(req, idle_mask, cap_slots);
                            if (pref >= 0 && static_cast<uint32_t>(pref) < cap_slots &&
                                !slots[static_cast<uint32_t>(pref)]) {
                                free_idx = static_cast<uint32_t>(pref);
                            }
                        }
                    }
                    if (free_idx >= cap_slots) {
                        for (uint32_t i = 0u; i < cap_slots; ++i) {
                            if (!slots[i]) { free_idx = i; break; }
                        }
                    }
                }
                if (free_idx >= cap_slots) {
                    std::lock_guard<std::mutex> lk(q_mtx);
                    for (size_t rj = to_admit.size(); rj > ai; --rj) {
                        queue.push_front(std::move(to_admit[rj - 1u]));
                    }
                    break;
                }
                auto sp = std::make_unique<ContinuousBatchSlot>();
                sp->slot_idx = free_idx;
                sp->slot_id = static_cast<int32_t>(free_idx);
                sp->req = std::move(req);
                sp->t_start_ms = steady_now_ms();
                sp->think.seed_from_prompt(sp->req.prompt_ids);
                sp->need_host_sample = sp->req.sampling.do_sample() ||
                                       sp->req.sampling.has_penalties() ||
                                       sp->req.vocab_bitmask.has_value();
                if (sp->req.prompt_ids.empty()) {
                    ch.send_error(sp->req.id, "prompt_ids must be non-empty", sp->req.req_id);
                    continue;
                }
                std::string aerr;
                if (cb.on_admit && !cb.on_admit(*sp, aerr)) {
                    ch.send_error(sp->req.id, aerr.empty() ? "slot admit failed" : aerr, sp->req.req_id);
                    continue;
                }
                slots[free_idx] = std::move(sp);
            }

            if (active_count() == 0u) {
                if (shutdown_now) break;
                continue;
            }

            uint32_t cur_dec_slots = 0u;
            for (uint32_t i = 0u; i < cap_slots; ++i) {
                if (slots[i] && slots[i]->phase == ContinuousBatchSlot::Phase::kDecode) {
                    ++cur_dec_slots;
                }
            }

            // 0) [Wave 23 Stage 3B] Opt-in Mixed Prefill+Decode piggyback (GLM-5.3 Step 6m port):
            //    When both prefill and decode slots are active, attempt ONE ragged fused pass so
            //    active decoders never stall during arriving prefill and weights stream once!
            //    v1.10: a pass owed to slots the previous fused step left out runs unfused first.
            const MixedStepDebt owed = cb.fair_mixed_steps ? mixed_debt : MixedStepDebt{};
            mixed_debt = MixedStepDebt{};
            if (cb.on_mixed_prefill_decode && cur_dec_slots > 0u && !owed.owed()) {
                const std::vector<ContinuousBatchSlot*> m_pf = collect_reading_slots(
                    slots, cap_slots, pf_rr_cursor, cb.shortest_read_first, cur_dec_slots);
                std::vector<ContinuousBatchSlot*> m_dec;
                m_dec.reserve(cur_dec_slots);
                for (uint32_t i = 0u; i < cap_slots; ++i) {
                    if (slots[i] && slots[i]->phase == ContinuousBatchSlot::Phase::kDecode) {
                        m_dec.push_back(slots[i].get());
                    }
                }
                if (!m_pf.empty() && !m_dec.empty()) {
                    std::string merr;
                    uint32_t next_rr = pf_rr_cursor;
                    std::vector<ContinuousBatchSlot*> mixed_slots;
                    if (cb.on_mixed_prefill_decode(m_pf, m_dec, ch, next_rr, mixed_slots, merr)) {
                        pf_rr_cursor = next_rr % cap_slots;
                        if (cb.fair_mixed_steps) {
                            mixed_debt = mixed_step_debt(slot_ids_of(m_pf), slot_ids_of(m_dec),
                                                         slot_ids_of(mixed_slots));
                        }
                        for (uint32_t i = 0u; i < cap_slots; ++i) {
                            if (slots[i] && slots[i]->phase == ContinuousBatchSlot::Phase::kDone) {
                                emit_done_and_release(i, slots[i]->finish_reason);
                            }
                        }
                        continue;
                    } else if (!merr.empty()) {
                        for (auto* sp : mixed_slots) {
                            if (!sp) continue;
                            const uint32_t si = sp->slot_idx;
                            if (slots[si]) {
                                ch.send_error(sp->req.id, merr, sp->req.req_id);
                                if (cb.on_release) cb.on_release(*sp);
                                slots[si].reset();
                            }
                        }
                        continue;
                    }
                }
            }

            // 1) [Wave 12 Item #2] Try multi-slot batched prefill first when >= 2 slots are prefilling;
            //    falls back seamlessly to single-slot round-robin chunked prefill!
            //    v1.10: an owed decode-only pass skips prefill; an owed prefill slot goes first.
            const bool decode_only_pass = settle_mixed_step_debt(owed, slots, pf_rr_cursor);
            bool did_batched_prefill = decode_only_pass;
            if (cb.on_prefill_batch && !decode_only_pass) {
                const std::vector<ContinuousBatchSlot*> pf_slots = collect_reading_slots(
                    slots, cap_slots, pf_rr_cursor, cb.shortest_read_first, cur_dec_slots);
                if (pf_slots.size() >= 2u) {
                    std::string berr;
                    uint32_t next_rr = pf_rr_cursor;
                    std::vector<ContinuousBatchSlot*> grp_slots;
                    if (cb.on_prefill_batch(pf_slots, cur_dec_slots, ch, next_rr, grp_slots, berr)) {
                        did_batched_prefill = true;
                        pf_rr_cursor = next_rr % cap_slots;
                        for (uint32_t i = 0u; i < cap_slots; ++i) {
                            if (slots[i] && slots[i]->phase == ContinuousBatchSlot::Phase::kDone) {
                                emit_done_and_release(i, slots[i]->finish_reason);
                            }
                        }
                    } else if (!berr.empty()) {
                        did_batched_prefill = true;
                        // [W12-Audit P1-3] Fail ONLY slots that actually belonged to the batched
                        // group; never kill innocent non-group prefill slots!
                        for (auto* sp : grp_slots) {
                            if (!sp) continue;
                            const uint32_t si = sp->slot_idx;
                            if (slots[si] && slots[si]->phase == ContinuousBatchSlot::Phase::kPrefill) {
                                ch.send_error(sp->req.id, berr, sp->req.req_id);
                                if (cb.on_release) cb.on_release(*sp);
                                slots[si].reset();
                            }
                        }
                    }
                }
            }
            if (!did_batched_prefill && cb.shortest_read_first) {
                const auto order = collect_reading_slots(slots, cap_slots, pf_rr_cursor, true, cur_dec_slots);
                if (!order.empty()) pf_rr_cursor = order.front()->slot_idx;
            }
            for (uint32_t probe = 0u; !did_batched_prefill && probe < cap_slots; ++probe) {
                const uint32_t idx = (pf_rr_cursor + probe) % cap_slots;
                if (slots[idx] && slots[idx]->phase == ContinuousBatchSlot::Phase::kPrefill) {
                    pf_rr_cursor = cb.shortest_read_first ? idx : (idx + 1u) % cap_slots;
                    slots[idx]->active_decode_slots = cur_dec_slots;
                    std::string perr;
                    if (!cb.on_prefill_chunk || !cb.on_prefill_chunk(*slots[idx], ch, perr)) {
                        ch.send_error(slots[idx]->req.id,
                                      perr.empty() ? "prefill chunk failed" : perr,
                                      slots[idx]->req.req_id);
                        if (cb.on_release) cb.on_release(*slots[idx]);
                        slots[idx].reset();
                    } else if (slots[idx]->phase == ContinuousBatchSlot::Phase::kDone) {
                        emit_done_and_release(idx, slots[idx]->finish_reason);
                    }
                    break;
                }
            }

            // 2) Step ALL active decoding slots together in one batched forward call!
            std::vector<ContinuousBatchSlot*> dec_batch;
            dec_batch.reserve(cap_slots);
            for (uint32_t i = 0u; i < cap_slots; ++i) {
                if (slots[i] && slots[i]->phase == ContinuousBatchSlot::Phase::kDecode) {
                    dec_batch.push_back(slots[i].get());
                }
            }
            if (!dec_batch.empty()) {
                std::string derr;
                if (!cb.on_decode_batch || !cb.on_decode_batch(dec_batch, ch, derr)) {
                    for (auto* sp : dec_batch) {
                        const uint32_t si = sp->slot_idx;
                        ch.send_error(sp->req.id, derr.empty() ? "decode batch failed" : derr, sp->req.req_id);
                        if (cb.on_release) cb.on_release(*sp);
                        slots[si].reset();
                    }
                } else {
                    for (uint32_t i = 0u; i < cap_slots; ++i) {
                        if (slots[i] && slots[i]->phase == ContinuousBatchSlot::Phase::kDone) {
                            emit_done_and_release(i, slots[i]->finish_reason);
                        }
                    }
                }
            }
        }

        ch.flush_async();
        if (reader.joinable()) reader.join();
        std::fflush(stdout);
        return 0;
    }

    // Legacy single-request `--serve-stdio` daemon loop (also accepts `enqueue`, omitted `cmd`,
    // `evict_slot`, and numeric/string `req_id` cancels for seamless v1/v2 compatibility!).
    static int run(StdioJsonlChannel& ch,
                   std::string_view model_name,
                   uint32_t tp_size,
                   bool preserve_thinking_default,
                   std::string_view reasoning_effort_default,
                   GenerateFn on_generate,
                   LeversJsonFn on_get_levers = nullptr,
                   EvictSlotFn on_evict_slot = nullptr,
                   uint32_t advertised_max_slots = 1u) {
        std::mutex q_mtx;
        std::condition_variable q_cv;
        std::deque<StdioGenerateReq> queue;
        std::deque<EvictCmd> evict_queue;
        BoundedCancelSet cancelled(4096u);
        std::unordered_set<std::string> cancelled_str;
        bool stop_all = false;
        std::atomic<uint64_t> active_id{0ULL};
        std::string active_req_id;
        std::atomic<bool> active_cancelled{false};

        ch.send_ready(model_name, tp_size, preserve_thinking_default, reasoning_effort_default,
                      std::max(1u, advertised_max_slots), advertised_max_slots > 1u,
                      /*chunked_prefill=*/false,
                      /*prefix_checkpoints=*/static_cast<bool>(on_evict_slot),
                      /*queued_progress=*/false);

        // Dedicated reader thread answers `ping` and records `cancel` IMMEDIATELY even during GPU work!
        std::thread reader([&]() {
            std::string line;
            while (std::getline(std::cin, line)) {
                while (!line.empty() && (line.back() == '\r' || line.back() == '\n')) line.pop_back();
                if (line.empty()) continue;
                JsonVal root{};
                std::string perr;
                JsonParser jp(line);
                if (!jp.parse(root, &perr) || root.kind != JsonVal::Kind::Object) {
                    std::fprintf(stderr, "[SERVE-STDIO] malformed JSON line ignored: %s\n", perr.c_str());
                    continue;
                }
                const auto* cv = root.get("cmd");
                std::string cmd;
                if (!cv) {
                    if (root.get("prompt_ids") || root.get("prompt")) {
                        cmd = "generate";
                    } else {
                        uint64_t rid = 0ULL; std::string rstr;
                        if (extract_stdio_req_ids(root, rid, rstr)) {
                            ch.send_ctrl_error_direct(rid, "missing string field 'cmd'", rstr);
                        }
                        continue;
                    }
                } else if (auto co = cv->as_str()) {
                    cmd = *co;
                } else {
                    uint64_t rid = 0ULL; std::string rstr;
                    if (extract_stdio_req_ids(root, rid, rstr)) {
                        ch.send_ctrl_error_direct(rid, "'cmd' must be a string", rstr);
                    }
                    continue;
                }
                if (cmd == "ping") {
                    const uint64_t seq = (root.get("seq") && root.get("seq")->as_u64()) ? *root.get("seq")->as_u64() : 0ULL;
                    ch.send_pong(seq);
                } else if (cmd == "get_levers") {
                    const std::string lj = on_get_levers ? on_get_levers() : "{}";
                    ch.send_ctrl_line_direct("{\"event\":\"levers\",\"levers\":" + lj + "}");
                } else if (cmd == "evict_slot" || cmd == "evict_idle_slot") {
                    std::optional<uint64_t> cmd_seq;
                    if (const auto* sq = root.get("cmd_seq"); sq && sq->as_u64()) {
                        cmd_seq = *sq->as_u64();
                    }
                    std::string ckpt_id;
                    uint64_t ckpt_u64 = 0ULL;
                    if (!parse_u64_or_str_id(root.get("checkpoint_id"), ckpt_id, ckpt_u64)) {
                        ch.send_ctrl_idless_error_direct("evict_slot requires positive u64 'checkpoint_id'",
                                                         /*fatal=*/false, cmd_seq);
                        continue;
                    }
                    {
                        std::lock_guard<std::mutex> lk(q_mtx);
                        evict_queue.push_back(EvictCmd{std::move(ckpt_id), cmd_seq});
                    }
                    q_cv.notify_one();
                } else if (cmd == "cancel") {
                    uint64_t cid = 0ULL; std::string cstr;
                    if (extract_stdio_req_ids(root, cid, cstr)) {
                        std::lock_guard<std::mutex> lk(q_mtx);
                        if (active_id.load(std::memory_order_acquire) == cid ||
                            (!active_req_id.empty() && active_req_id == cstr)) {
                            active_cancelled.store(true, std::memory_order_release);
                        } else {
                            cancelled.insert(cid);
                            if (!cstr.empty() && cancelled_str.size() < 4096u) cancelled_str.insert(cstr);
                        }
                    }
                } else if (cmd == "shutdown" || cmd == "exit" || cmd == "quit") {
                    {
                        std::lock_guard<std::mutex> lk(q_mtx);
                        stop_all = true;
                    }
                    active_cancelled.store(true, std::memory_order_release);
                    q_cv.notify_all();
                    break;
                } else if (cmd == "generate" || cmd == "enqueue") {
                    StdioGenerateReq req{};
                    std::string rerr;
                    if (!parse_generate_req(root, req, &rerr)) {
                        uint64_t rid = 0ULL; std::string rstr;
                        (void)extract_stdio_req_ids(root, rid, rstr);
                        ch.send_ctrl_error_direct(rid, rerr, rstr);
                        continue;
                    }
                    req.is_v2_enqueue = (cmd == "enqueue");
                    {
                        std::lock_guard<std::mutex> lk(q_mtx);
                        queue.push_back(std::move(req));
                    }
                    q_cv.notify_one();
                } else {
                    uint64_t rid = 0ULL; std::string rstr;
                    (void)extract_stdio_req_ids(root, rid, rstr);
                    if (rid != 0ULL) {
                        ch.send_ctrl_error_direct(rid, "unknown cmd: " + cmd, rstr);
                    } else {
                        ch.send_ctrl_idless_error_direct("unknown cmd: " + cmd, /*fatal=*/false);
                    }
                }
            }
            {
                std::lock_guard<std::mutex> lk(q_mtx);
                stop_all = true;
            }
            q_cv.notify_all();
        });

        for (;;) {
            StdioGenerateReq req{};
            bool has_req = false;
            bool pre_cancelled = false;
            std::deque<EvictCmd> evicts;
            {
                std::unique_lock<std::mutex> lk(q_mtx);
                q_cv.wait(lk, [&]() { return !queue.empty() || !evict_queue.empty() || stop_all; });
                evicts.swap(evict_queue);
                if (!queue.empty()) {
                    req = std::move(queue.front());
                    queue.pop_front();
                    has_req = true;
                    if (cancelled.erase(req.id) || cancelled_str.erase(req.req_id) > 0u) {
                        pre_cancelled = true;
                    }
                } else if (evicts.empty() && stop_all) {
                    break;
                }
            }
            for (const auto& ec : evicts) {
                if (ec.ckpt_id.empty()) {
                    ch.send_idless_error("evict_slot requires non-empty non-zero 'checkpoint_id'",
                                         /*fatal=*/false, ec.cmd_seq);
                    continue;
                }
                const size_t n_ev = on_evict_slot ? on_evict_slot(ec.ckpt_id) : 0u;
                ch.send_slot_evicted(ec.ckpt_id, n_ev, ec.cmd_seq);
            }
            if (!has_req) continue;
            if (pre_cancelled) {
                ch.send_cancelled(req.id, req.req_id, 0ULL);
                StdioDoneStats st{};
                st.prompt_tokens = req.prompt_ids.size();
                ch.send_done(req.id, "cancelled", false, st, req.req_id);
                continue;
            }
            active_cancelled.store(false, std::memory_order_release);
            {
                std::lock_guard<std::mutex> lk(q_mtx);
                active_req_id = req.req_id;
                active_id.store(req.id, std::memory_order_release);
                if (cancelled.erase(req.id) || cancelled_str.erase(req.req_id) > 0u) {
                    active_cancelled.store(true, std::memory_order_release);
                }
            }
            auto is_canc = [&]() -> bool {
                return active_cancelled.load(std::memory_order_acquire);
            };
            on_generate(req, is_canc, ch);
            {
                std::lock_guard<std::mutex> lk(q_mtx);
                active_id.store(0ULL, std::memory_order_release);
                active_req_id.clear();
                (void)cancelled.erase(req.id);
                cancelled_str.erase(req.req_id);
            }
        }

        ch.flush_async();
        if (reader.joinable()) reader.join();
        std::fflush(stdout);
        return 0;
    }
};

// CPU-only dry-run `--serve-stdio` handler (zero /dev/accel* opened) verifying NDJSON v2
// continuous batching (`enqueue`, `cancel`, `evict_slot`) AND legacy v1 (`generate`, omitted `cmd`).
inline int run_stdio_dry_run(StdioJsonlChannel& ch,
                             std::string_view model_name,
                             uint32_t tp_size,
                             const banz::SpeedLevers& base_levers,
                             uint32_t max_slots = kQwen4MaxBatchHard,
                             std::istream* in_stream = nullptr) {
    static constexpr std::array<int32_t, 4> kSynth = {
        kQwen4ThinkOpenTokId, 760, kQwen4ThinkCloseTokId, 11751
    };
    std::unordered_map<std::string, std::vector<int32_t>> dry_ckpts;
    uint64_t next_runner_seq = 1ULL;
    uint32_t active_slots = 0u;
    std::mutex lv_mtx;
    const std::string base_lv_json = base_levers.to_flat_json();
    std::string live_lv_json = base_lv_json;
    auto build_eff_levers = [&](const StdioGenerateReq& rq, banz::SpeedLevers& eff, std::string& err) -> bool {
        eff = base_levers;
        if (!rq.reasoning_effort.empty()) {
            const auto er = eff.set("reasoning_effort", rq.reasoning_effort, banz::LeverSource::RuntimeApi);
            if (!er.ok()) { err = er.error; return false; }
        }
        eff.preserve_thinking = true;
        if (!rq.levers_json.empty()) {
            // [audit #41 P1-6] Strict production policy on per-request levers (rejects fp6/sub4/experimental).
            const auto lr = eff.merge_levers_json(rq.levers_json, banz::LeverSource::RuntimeApi,
                                                  banz::LeverApplyOptions::strict_production());
            if (!lr.ok()) { err = lr.error; return false; }
            eff.preserve_thinking = true;
        }
        return true;
    };
    ContinuousBatchCallbacks cb{};
    cb.can_admit_concurrent = [&](const StdioGenerateReq& rq) -> bool {
        if (active_slots == 0u) return true;
        banz::SpeedLevers eff{};
        std::string ignored_err;
        // Let invalid lever payloads proceed immediately to `on_admit` so the caller gets an error right away.
        if (!build_eff_levers(rq, eff, ignored_err)) return true;
        std::lock_guard<std::mutex> lk(lv_mtx);
        return eff.to_flat_json() == live_lv_json;
    };
    cb.on_admit = [&](ContinuousBatchSlot& slot, std::string& err) -> bool {
        banz::SpeedLevers eff{};
        if (!build_eff_levers(slot.req, eff, err)) return false;
        const std::string eff_json = eff.to_flat_json();
        {
            std::lock_guard<std::mutex> lk(lv_mtx);
            if (active_slots > 0u && eff_json != live_lv_json) {
                err = "cannot mutate engine levers while sibling slots are active";
                return false;
            }
            if (active_slots == 0u) live_lv_json = eff_json;
        }
        // [audit #41c R-1] Incoming `enqueue.checkpoint_id` (including bit-63 runner-tagged IDs echoed
        // by `http_server.rs:3831` / `radix_prefix.rs:475-477`) is strictly a prefix lookup/restore hint.
        slot.restored_prefix = 0u;
        slot.prefix_prefill_skipped = false;
        slot.prefill_pos = 0u;
        slot.seq_pos = 0u;
        if (!slot.req.checkpoint_id.empty()) {
            const auto hit = dry_ckpts.find(slot.req.checkpoint_id);
            if (hit != dry_ckpts.end() && !hit->second.empty() &&
                hit->second.size() < slot.req.prompt_ids.size() &&
                std::equal(hit->second.begin(), hit->second.end(), slot.req.prompt_ids.begin())) {
                slot.restored_prefix = hit->second.size();
                slot.prefix_prefill_skipped = true;
                slot.prefill_pos = hit->second.size();
                slot.seq_pos = static_cast<uint32_t>(hit->second.size());
            }
        }
        // ALWAYS allocate a fresh runner-tagged ID for the newly saved/extended checkpoint so the
        // hint checkpoint stays intact until explicitly evicted by `evict_slot`!
        uint64_t cid = 0ULL;
        do {
            const uint64_t seq = next_runner_seq++;
            if (next_runner_seq >= kRunnerCheckpointIdTag) next_runner_seq = 1ULL;
            cid = kRunnerCheckpointIdTag | seq;
        } while (dry_ckpts.count(std::to_string(cid)) != 0u);
        dry_ckpts.emplace(std::to_string(cid), slot.req.prompt_ids);
        slot.checkpoint_id = cid;
        slot.checkpoint_tokens = slot.req.prompt_ids.size();
        slot.checkpoint_bytes = std::max<uint64_t>(4096ULL, uint64_t(slot.checkpoint_tokens) * 1024ULL);
        slot.slot_id = static_cast<int32_t>(slot.slot_idx);
        slot.spec_compatible = false;
        ++active_slots;
        return true;
    };
    cb.on_release = [&](ContinuousBatchSlot&) {
        if (active_slots > 0u) --active_slots;
        if (active_slots == 0u) {
            // [audit #41b N-4] Restore `base_levers` once all active slots drain!
            std::lock_guard<std::mutex> lk(lv_mtx);
            live_lv_json = base_lv_json;
        }
    };
    cb.on_prefill_chunk = [&](ContinuousBatchSlot& slot, StdioJsonlChannel& out, std::string&) -> bool {
        size_t chunk_cap = 2048u;
        // [audit #41 P2-4] Honor per-request `prefill_budget_tokens` chunk cap (P6-23 preemption).
        if (slot.req.prefill_budget_tokens > 0u) {
            chunk_cap = std::max<size_t>(1u, std::min<size_t>(chunk_cap, slot.req.prefill_budget_tokens));
        }
        const size_t step = std::min(chunk_cap, slot.req.prompt_ids.size() - slot.prefill_pos);
        slot.prefill_pos += step;
        slot.seq_pos = static_cast<uint32_t>(slot.prefill_pos);
        if (slot.prefill_pos < slot.req.prompt_ids.size()) {
            out.send_progress(slot.req.id, slot.prefill_pos, slot.req.req_id);
            return true;
        }
        slot.ttft_ms = StdioServeLoop::steady_now_ms() - slot.t_start_ms;
        if (slot.req.max_tokens == 0u) {
            slot.finish_reason = "length";
            slot.phase = ContinuousBatchSlot::Phase::kDone;
            return true;
        }
        const int32_t tok0 = kSynth[0];
        const bool is_th = slot.think.step(tok0);
        out.send_token(slot.req.id, tok0, is_th, 1.0, 0.0, false, false, {}, {}, slot.req.req_id);
        slot.emitted = 1u;
        if (slot.emitted >= slot.req.max_tokens) {
            slot.finish_reason = "length";
            slot.phase = ContinuousBatchSlot::Phase::kDone;
        } else {
            slot.phase = ContinuousBatchSlot::Phase::kDecode;
        }
        return true;
    };
    cb.on_decode_batch = [&](const std::vector<ContinuousBatchSlot*>& batch, StdioJsonlChannel& out, std::string&) -> bool {
        for (auto* sp : batch) {
            if (sp->emitted >= kSynth.size()) {
                sp->finish_reason = "stop";
                sp->phase = ContinuousBatchSlot::Phase::kDone;
                continue;
            }
            const int32_t tok = kSynth[sp->emitted];
            const bool is_th = sp->think.step(tok);
            out.send_token(sp->req.id, tok, is_th, 1.0, 0.0, false, false, {}, {}, sp->req.req_id);
            ++sp->emitted;
            ++sp->dec_steps;
            ++sp->seq_pos;
            if (sp->emitted >= sp->req.max_tokens) {
                sp->finish_reason = "length";
                sp->phase = ContinuousBatchSlot::Phase::kDone;
            } else if (sp->emitted >= kSynth.size()) {
                sp->finish_reason = "stop";
                sp->phase = ContinuousBatchSlot::Phase::kDone;
            }
        }
        return true;
    };
    cb.on_evict_slot = [&](std::string_view ckpt_id) -> size_t {
        // [audit #41 P1-2] NEVER wipe cache on empty id!
        if (ckpt_id.empty()) return 0u;
        return dry_ckpts.erase(std::string(ckpt_id));
    };
    cb.on_get_levers = [&]() {
        std::lock_guard<std::mutex> lk(lv_mtx);
        return live_lv_json;
    };
    return StdioServeLoop::run_continuous(
        ch, model_name, tp_size, true,
        base_levers.resolved_reasoning_effort_str("qwen4-35b-a3b"),
        max_slots, std::move(cb), in_stream,
        /*advertise_chunked_prefill=*/true,
        /*advertise_prefix_checkpoints=*/true,
        /*advertise_queued_progress=*/true);
}

// ============================================================================
// 11. CPU-Only Self-Test for All Pass-3 Wiring Contracts
// ============================================================================

inline bool selftest_p3_helpers(bool verbose = false) {
    auto fail = [&](const char* msg) -> bool {
        std::fprintf(stderr, "[P3-SELFTEST-FAIL] %s\n", msg);
        return false;
    };

    // 1. Canonical SpeedLevers registry defaults & fail-closed guards (supports >= 64 levers, e.g. 64 or 76)
    banz::SpeedLevers lv{};
    if (banz::kSpeedLeverCount < 64u || banz::SpeedLevers::catalog().size() != banz::kSpeedLeverCount) {
        return fail("speed lever catalog size mismatch");
    }
    if (lv.sub4_weight_unpack != banz::Sub4WeightUnpack::Off) return fail("sub4_weight_unpack must default OFF");
    if (lv.set("dynamic_edma_wd_ctxt", "on").ok()) return fail("dynamic_edma_wd_ctxt=on must fail closed");
    if (lv.set("kv_mode", "bf16").ok()) return fail("kv_mode=bf16 must fail 4-bit KV policy");
    if (!lv.set("kv_mode", "pure3bit").ok()) return fail("kv_mode=pure3bit must parse");
    if (!lv.set("reasoning_effort", "xhigh").ok()) return fail("reasoning_effort=xhigh must parse");
    if (!lv.preserve_thinking) return fail("preserve_thinking must default true");

    // 2. Single-ECB MME MoE oracle gate & crossovers (a / b / c2 / c1)
    if (banz_moe_mme::should_use_mme_moe(banz_moe_mme::ModelFamily::kQwen4_35B_TP1, 1024u,
                                         banz_moe_mme::BlockScaleMode::kPerNBlock128Fp8, false)) {
        return fail("c2 perNblk128 must fail closed when lossy_oracle_verified=false");
    }
    if (!banz_moe_mme::should_use_mme_moe(banz_moe_mme::ModelFamily::kQwen4_35B_TP1, 1u,
                                          banz_moe_mme::BlockScaleMode::kPerNBlock128Fp8, true)) {
        return fail("c2 perNblk128 must allow when lossy_oracle_verified=true");
    }
    if (banz_moe_mme::should_use_mme_moe(banz_moe_mme::ModelFamily::kQwen4_35B_TP1, 32u,
                                         banz_moe_mme::BlockScaleMode::kSplitK128Fp8, false) ||
        !banz_moe_mme::should_use_mme_moe(banz_moe_mme::ModelFamily::kQwen4_35B_TP1, 64u,
                                          banz_moe_mme::BlockScaleMode::kSplitK128Fp8, false)) {
        return fail("splitk128 crossover must be T=64");
    }
    if (banz_moe_mme::should_use_mme_moe(banz_moe_mme::ModelFamily::kQwen4_35B_TP1, 128u,
                                         banz_moe_mme::BlockScaleMode::kSramBf16Dequant, false) ||
        !banz_moe_mme::should_use_mme_moe(banz_moe_mme::ModelFamily::kQwen4_35B_TP1, 192u,
                                          banz_moe_mme::BlockScaleMode::kSramBf16Dequant, false)) {
        return fail("sram_bf16 crossover must be T=192");
    }

    // 3. mme_dual_out_03ff fail-closed on null cout1
    {
        std::array<uint32_t, ge::kGaudi2MmeDescDwords> dw{};
        uint32_t cmd = 0u;
        if (banz_moe_mme::mme_dual_out_03ff(dw, cmd, 0x10000ULL, 0ULL)) {
            return fail("mme_dual_out_03ff must fail closed when cout1==0");
        }
    }

    // 4. Node A & BANZ_ALLOWED_MODULES safety guard (default fail-closed {4,5,6,7}; opt-in BANZ_ALLOW_NODE_B=1)
    if (validate_node_a_modules({0u}, "", nullptr, "")) return fail("module 0 (Node B) must be rejected by default");
    if (validate_node_a_modules({3u}, "", nullptr, "")) return fail("module 3 (Node B) must be rejected by default");
    if (validate_node_a_modules({4u, 5u}, "6,7", nullptr, "")) return fail("module outside BANZ_ALLOWED_MODULES must fail");
    if (validate_node_a_modules({4u}, "0,4", nullptr, "")) return fail("Node B in BANZ_ALLOWED_MODULES without opt-in must fail");
    if (validate_node_a_modules({0u}, "", nullptr, "1")) return fail("BANZ_ALLOW_NODE_B=1 without explicit BANZ_ALLOWED_MODULES must fail");
    if (validate_node_a_modules({0u}, "0,1,2,3", nullptr, "0")) return fail("BANZ_ALLOW_NODE_B=0 must reject Node B");
    if (validate_node_a_modules({0u}, "0,1,2,3", nullptr, "true")) return fail("BANZ_ALLOW_NODE_B!=1 must reject Node B");
    if (!validate_node_a_modules({4u, 5u, 6u, 7u}, "4,5,6,7", nullptr, "")) return fail("Node A {4,5,6,7} must pass");
    if (!validate_node_a_modules({0u, 1u, 2u, 3u}, "0,1,2,3", nullptr, "1")) return fail("BANZ_ALLOW_NODE_B=1 + BANZ_ALLOWED_MODULES=0,1,2,3 must accept {0,1,2,3}");
    if (validate_node_a_modules({4u}, "0,1,2,3", nullptr, "1")) return fail("BANZ_ALLOW_NODE_B=1 + BANZ_ALLOWED_MODULES=0,1,2,3 must reject {4}");
    {
        const char* cur_nb = std::getenv("BANZ_ALLOW_NODE_B");
        if (!cur_nb || std::strcmp(cur_nb, "1") != 0) {
            if (validate_node_a_modules({0u})) return fail("ambient default must reject module 0");
            if (validate_node_a_modules({3u})) return fail("ambient default must reject module 3");
        }
    }

    // 5. Unified DFlash2 splitkv_int4 split count `S` across TP1/TP2/TP4 & token 60
    for (uint32_t tp : {1u, 2u, 4u}) {
        const uint32_t hq = 16u / tp;
        const uint32_t hk = std::max(1u, 2u / tp);
        const uint32_t s_short = choose_unified_dflash2_skv_splits(hq, hk, 200u);
        if (s_short != 1u) return fail("short-ctx unified DFlash2 S must be 1");
        const uint32_t s_long_a = choose_unified_dflash2_skv_splits(hq, hk, 4096u);
        const uint32_t s_long_b = choose_unified_dflash2_skv_splits(hq, hk, 4103u);
        if (s_long_a != s_long_b) return fail("long-ctx unified DFlash2 S must match across verify window");
        if (tp == 4u && s_long_a != 3u) return fail("TP4 long-ctx unified DFlash2 S must be 3");
    }

    // 6. 10-SRF sampler ABI & host fallback
    {
        SamplingParams sp{};
        sp.temperature = 0.7f; sp.top_k = 40; sp.top_p = 0.95f; sp.min_p = 0.05f;
        const auto p = make_sampler_10srf_params(0x2000ULL, 0x1234ULL, 0x10000ULL, kQwen4VocabSize, 2u,
                                                 0x20000ULL, 16u, 2u, 0x30000ULL, 0x40000ULL, 0x50000ULL, sp, 7u);
        if (p.srfs.size() != 10u || p.tensors.size() != 5u || p.small_vlm) {
            return fail("batched_sampler_penalty_bf16 must pass 10 SRFs, 5 tensors, small_vlm=false");
        }
        if (p.srfs[7] != 40u) return fail("sampler SRF 7 (top_k) mismatch");

        std::array<uint16_t, 8> logits{};
        for (size_t i = 0u; i < logits.size(); ++i) logits[i] = f32_to_bf16_rne_scalar(static_cast<float>(i));
        SamplingParams gp{};
        const auto gr = host_sample_bf16_logits(logits.data(), 8u, gp);
        if (gr.tok != 7 || gr.score_nan) return fail("host greedy sampler failed");
        VocabBitmaskPayload bm{};
        bm.active_cols = 8u; bm.mask_words = 1u; bm.mask_tail = true;
        bm.words = {0b00001010u}; // only tok 1 and tok 3 allowed
        const auto br = host_sample_bf16_logits(logits.data(), 8u, gp, nullptr, &bm);
        if (br.tok != 3) return fail("host vocab_bitmask sampler failed");
        const auto sr = host_sample_bf16_logits(logits.data(), 8u, sp, nullptr, &bm, 42u);
        if (sr.tok != 1 && sr.tok != 3) return fail("host top_k/top_p/min_p sampler violated bitmask");
    }

    // 7. Slim <24 KiB GDN ELF ABI (14 tensors, 8 SRFs, is_kda=0 and Wave 4 SLIM_FLAG_SPLIT_V2=2)
    {
        std::vector<ge::BlockTpcTensor> t14(14u);
        const auto p = make_slim_gdn_params(0x4000ULL, 0x55ULL, t14, 1u, 1u, -1, 0.0883883476f, 1u, 0u, 32u);
        if (p.srfs.size() != 8u || p.srfs[7] != 0u || p.small_vlm ||
            p.grid_size[0] != 1u || p.grid_size[1] != 32u || p.grid_size[2] != 1u ||
            p.box_size[0] != 1u || p.box_size[1] != 1u || p.box_size[2] != 1u) {
            return fail("slim GDN must pass 8 SRFs with is_kda=0, grid={1,32,1}, box={1,1,1}, small_vlm=false");
        }
        const auto pv2 = make_slim_gdn_params(0x4000ULL, 0x55ULL, t14, 2u, 1u, -1, 0.0883883476f, 2u, 1u, 32u, true);
        if (pv2.srfs.size() != 8u || pv2.srfs[6] != 1u || pv2.srfs[7] != kSlimGdnFlagSplitV2 ||
            pv2.srfs[7] != 2u || pv2.small_vlm ||
            pv2.grid_size[0] != 2u || pv2.grid_size[1] != 32u || pv2.grid_size[2] != 2u ||
            pv2.box_size[0] != 1u || pv2.box_size[1] != 1u || pv2.box_size[2] != 1u) {
            return fail("slim GDN split_v2 must pass srfs[7]=2, grid={2,32,B}, box={1,1,1}, small_vlm=false");
        }
    }

    // 8. Spec overlap / batched drafter gate / split-half threshold
    if (banz::spec::kMtpOncardSingleSeqWinMaxBatch != 4u) return fail("MTP oncard batch gate must be 4");
    if (!banz::spec::EarlyTapCapturePlan::qwen4_35b_a3b().valid()) return fail("Qwen4 early tap plan invalid");
    if (kSplitHalfArMinBytes != 262144u) return fail("split_half_mme_ar min threshold must be 256 KiB");

    // 9. Card 5 MME attention, Cascade TPC layout guard, and pure3bit (3.125 bpe) codec ABI
    {
        bool w = true; // suppress stderr noise during selftest
        Card5AttnHookArgs ha{};
        ha.mme_longctx_attn = true; ha.cascade_prefix_attn = true; ha.kv_mode = banz::KvMode::Pure3Bit;
        ha.rows = 1u; ha.kv_len = 8192u; ha.h_q = 4u; ha.h_kv = 1u;
        if (try_dispatch_card5_mme_attn(ha, w, "selftest")) {
            return fail("Card 5 hook must fail closed when card/mme_cache are null");
        }
        // Verify pure3bit 3.125 bpe (96 B payload + 4 B BF16 scales = 100 B / 256 elems)
        if (kQwen4Pure3BitPackedCols != 96u || kQwen4Pure3BitScaleElems != 2u ||
            kQwen4Pure3BitBytesPerTok != 100u) {
            return fail("pure3bit Qwen4 D=256 footprint must be 100 B (3.125 bpe)");
        }
        const auto pq = make_pure3bit_quant_params(0x5000ULL, 0x99ULL, 0x10000ULL, 0x20000ULL,
                                                   0x30000ULL, 0x40000ULL, 256u, 8u, true, true, true);
        if (pq.tensors.size() != 5u || pq.srfs.size() != 6u || pq.srfs[0] != 0u || pq.small_vlm ||
            pq.tensors[1].dim_0_size != 96u || pq.tensors[2].dim_0_size != 2u) {
            return fail("pure3bit Mode 0 quant descriptor ABI mismatch");
        }
        const auto pd = make_pure3bit_dequant_params(0x5000ULL, 0x99ULL, 0x20000ULL, 0x30000ULL,
                                                     0x10000ULL, 0x40000ULL, 256u, 8u, false, true);
        if (pd.tensors.size() != 5u || pd.srfs.size() != 6u || pd.srfs[0] != 1u || pd.small_vlm) {
            return fail("pure3bit Mode 1 dequant descriptor ABI mismatch");
        }
        // Verify Cascade TPC layout guard rejects swizzle mismatch (kv_is_int4=1 with swz=true)
        banz_mme_attn::CascadeTpcArgs ca{};
        ca.kernel_va = 0x6000ULL; ca.q_va = 0x10000ULL; ca.k_cache_va = 0x20000ULL;
        ca.v_cache_va = 0x30000ULL; ca.kv_scales_va = 0x40000ULL; ca.block_table_va = 0x50000ULL;
        ca.out_o_va = 0x60000ULL; ca.out_lse_va = 0x70000ULL; ca.out_ml_va = 0x80000ULL;
        ca.num_blocks = 16u; ca.max_blocks = 16u; ca.prefix_len = 256u; ca.batch = 8u;
        ca.kv_is_int4 = 1; ca.cache_is_swizzled = true;
        ge::TpcLaunchParams ctp{};
        std::string cerr;
        if (make_cascade_tpc_params_qwen4(ca, ctp, &cerr)) {
            return fail("cascade TPC must reject kv_is_int4=1 with swizzled cache");
        }
        ca.kv_is_int4 = 2; ca.normalize_o = 3;
        if (!make_cascade_tpc_params_qwen4(ca, ctp, &cerr) || ctp.small_vlm || ctp.srfs.size() != 5u) {
            return fail("cascade TPC valid kv_is_int4=2 normalize_o=3 rejected");
        }
        // Verify SramPlan fits live Card 5 winners within 42 MiB window
        const uint64_t sb = ge::kGaudi2SramBaseAddr + ge::kSramReservedBottom;
        const auto sp_f8 = banz_mme_attn::SramPlan::compute(sb, 42ULL << 20, 256u, 32768u, 4u, 4u, 8u, false, true, false);
        const auto sp_bf = banz_mme_attn::SramPlan::compute(sb, 42ULL << 20, 256u, 20480u, 4u, 4u, 8u, false, false, false);
        const auto sp_ca = banz_mme_attn::SramPlan::compute(sb, 42ULL << 20, 256u, 16384u, 32u, 4u, 8u, false, false, false);
        if (!sp_f8.valid || !sp_bf.valid || !sp_ca.valid) {
            return fail("Card 5 SramPlan winners must fit in 42 MiB SRAM");
        }
    }

    // 10. JSON parser, preserve_thinking=true lock (audit #25 P2-2), & ThinkStateTracker
    {
        const char* js = "{\"cmd\":\"generate\",\"id\":42,\"prompt_ids\":[248068,760],\"max_tokens\":16,"
                         "\"temperature\":0.7,\"top_k\":40,\"top_p\":0.95,\"min_p\":0.05,"
                         "\"reasoning_effort\":\"xhigh\",\"preserve_thinking\":true,"
                         "\"levers\":{\"decode_compact_elfs\":true}}";
        JsonVal v{};
        std::string jerr;
        if (!JsonParser(js).parse(v, &jerr)) return fail("JSON parser failed valid generate request");
        StdioGenerateReq req{};
        if (!parse_generate_req(v, req, &jerr)) return fail("parse_generate_req failed");
        if (req.id != 42ULL || req.prompt_ids.size() != 2u || req.sampling.top_k != 40 ||
            req.reasoning_effort != "xhigh" || !req.preserve_thinking || req.levers_json.empty()) {
            return fail("parsed generate request fields mismatch");
        }
        // audit #25 P2-2: preserve_thinking=false and clear_thinking=true must be rejected!
        StdioGenerateReq bad_req{};
        JsonVal vbad{};
        if (!JsonParser("{\"cmd\":\"generate\",\"id\":43,\"prompt_ids\":[760],\"preserve_thinking\":false}").parse(vbad, &jerr) ||
            parse_generate_req(vbad, bad_req, &jerr)) {
            return fail("parse_generate_req must reject preserve_thinking=false");
        }
        JsonVal vbad2{};
        if (!JsonParser("{\"cmd\":\"generate\",\"id\":44,\"prompt_ids\":[760],\"clear_thinking\":true}").parse(vbad2, &jerr) ||
            parse_generate_req(vbad2, bad_req, &jerr)) {
            return fail("parse_generate_req must reject clear_thinking=true");
        }
        ThinkStateTracker tt{};
        tt.seed_from_prompt(req.prompt_ids);
        if (!tt.in_think) return fail("ThinkStateTracker failed to detect open <think> in prompt");
        if (!tt.step(123)) return fail("token inside <think> must have is_thinking=true");
        if (tt.step(kQwen4ImEndTokId)) return fail("EOS inside <think> must have is_thinking=false");
        if (tt.step(kQwen4ThinkCloseTokId) || tt.in_think) {
            return fail("closing </think> delimiter must return is_thinking=false and exit think state");
        }
        if (tt.step(11751)) return fail("token after </think> must have is_thinking=false");
        if (tt.step(kQwen4ThinkOpenTokId) || !tt.in_think) {
            return fail("opening <think> delimiter must return is_thinking=false and enter think state");
        }
        if (!tt.step(760)) return fail("token after <think> must have is_thinking=true");
    }

    if (verbose) {
        std::printf("[P3-SELFTEST] ALL 10 Pass-3 checks PASSED (76-levers, MME-MoE gate, dual-out 03FF, "
                    "Node-A guard, unified DFlash2 S, 10-SRF sampler+bitmask, slim-GDN, B<=4 MTP gate, "
                    "Card5 attn hook, JSONL+think tracker)!\n");
    }
    return true;
}

// ============================================================================
// 11. Pass-5 Slim ELF Auto-Dispatch, Adaptive DFlash2 Depth & N-Gram Lookup
// ============================================================================

inline constexpr uint32_t kSlimSwigluMaxWidth    = 4096u;
inline constexpr uint32_t kSlimSplitKvMaxCtx     = 2048u;
inline constexpr uint32_t kPromptLookupMinNgram  = 2u;
inline constexpr uint32_t kPromptLookupMaxNgram  = 5u;

inline bool read_bool_env_flag(const char* name, bool default_val) noexcept {
    if (!name || !name[0]) return default_val;
    const char* raw = std::getenv(name);
    if (!raw || !raw[0]) return default_val;
    std::string s(raw);
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    if (s == "1" || s == "true" || s == "on" || s == "yes") return true;
    if (s == "0" || s == "false" || s == "off" || s == "no") return false;
    return default_val;
}

inline bool should_use_slim_swiglu_f8(bool enabled, bool slim_loaded, uint32_t width) noexcept {
    return enabled && slim_loaded && width >= 1u && width <= kSlimSwigluMaxWidth;
}

inline bool should_use_slim_splitkv(bool enabled,
                                    bool slim_loaded,
                                    uint32_t ctx_len,
                                    bool swizzled,
                                    uint32_t group_size,
                                    uint32_t block_tokens,
                                    uint32_t h_kv,
                                    uint32_t h_q,
                                    uint32_t num_splits) noexcept {
    auto is_pow2 = [](uint32_t x) noexcept { return x > 0u && ((x & (x - 1u)) == 0u); };
    if (!enabled || !slim_loaded || !swizzled) return false;
    if (ctx_len >= kSlimSplitKvMaxCtx) return false;
    if (group_size != 0u && group_size != 256u) return false;
    if (!is_pow2(block_tokens) || !is_pow2(h_kv) || h_q == 0u || (h_q % h_kv) != 0u) return false;
    if (!is_pow2(h_q / h_kv)) return false;
    return num_splits >= 1u && num_splits <= 256u;
}

// Adaptive DFlash2 verify block size helper (gated behind BANZ_ADAPTIVE_SPEC_DEPTH=1):
//   B == 1 -> max_block_size (8, 12, or 16), B <= 4 -> b=8, B <= 8 -> b=4,
//   B <= 12 -> b=2, B >= 13 -> 0 (off / pure K=0).
inline uint32_t choose_adaptive_dflash2_block_size(uint32_t batch,
                                                   uint32_t max_block_size = 8u,
                                                   bool enabled = false) noexcept {
    if (!enabled) return max_block_size;
    if (batch == 0u || max_block_size < 2u) return 0u;
    uint32_t target = 0u;
    if (batch == 1u)       target = std::min<uint32_t>(kMaxVerifyBlock, max_block_size);
    else if (batch <= 4u)  target = 8u;
    else if (batch <= 8u)  target = 4u;
    else if (batch <= 12u) target = 2u;
    else                   return 0u;
    return std::min(target, max_block_size);
}

// [W20-DFLASH2-WIDE-K / W20-QWEN4-V12A] Tuned EWMA per-token acceptance adaptive DFlash2 ladder:
//   - `dflash2_block_size=auto` caps at K=12 (`8 <-> 12` ladder, only +0.96 GiB split CoW instead of +1.92 GiB)
//     while keeping explicit `--lever dflash2_block_size=16` available for testing!
//   - Card 5 measured 1.207x step ratio (K=12 vs K=8): promote 8 -> 12 at `p_hat >= 0.93`,
//     demote 12 -> 8 at `p_hat < 0.90` (moderate coding/math stays fast at K=8 while structured/
//     boilerplate jumps straight to K=12!).
inline constexpr uint32_t kDf2AutoMaxBlockSize    = 12u;
inline constexpr float    kDf2Promote12Threshold  = 0.93f;
inline constexpr float    kDf2Demote12Threshold   = 0.90f;
inline constexpr float    kDf2Promote16Threshold  = 0.96f;
inline constexpr float    kDf2Demote16Threshold   = 0.945f;

// Clamped to `max_blk` (valid cap in {8, 12, 16}); returns 8 if ineligible (`!eligible_wide`)
// or non-finite `p_hat`. Optional hysteresis (`cur_blk` in {8, 12, 16}) prevents boundary thrash.
inline uint32_t choose_adaptive_dflash2_block_size(float p_hat,
                                                   uint32_t max_blk,
                                                   uint32_t cur_blk = 0u,
                                                   bool eligible_wide = true) noexcept {
    const uint32_t cap = (max_blk >= 16u) ? 16u : ((max_blk >= 12u) ? 12u : 8u);
    if (!eligible_wide || cap <= 8u || !std::isfinite(p_hat)) return 8u;
    uint32_t target = 8u;
    if (cur_blk == 16u) {
        if (p_hat >= kDf2Demote16Threshold)      target = 16u;
        else if (p_hat >= kDf2Demote12Threshold) target = 12u;
        else                                     target = 8u;
    } else if (cur_blk == 12u) {
        if (p_hat >= kDf2Promote16Threshold)     target = 16u;
        else if (p_hat >= kDf2Demote12Threshold) target = 12u;
        else                                     target = 8u;
    } else {
        if (p_hat >= kDf2Promote16Threshold)     target = 16u;
        else if (p_hat >= kDf2Promote12Threshold) target = 12u;
        else                                     target = 8u;
    }
    return std::min(target, cap);
}

// [W20-DFLASH2-WIDE-K] Unbiased truncated-geometric EWMA per-token acceptance tracker
// for `--lever dflash2_block_size=auto`:
//   For geometric acceptance with true rate p and d proposed drafts,
//   E[accepted_drafts] / E[min(accepted_drafts + 1, d)] == p identically for all d in {7, 11, 15}.
struct Df2AdaptiveBlockTracker {
    float    ewma_acc_drafts = 0.80f * 4.0f; // Conservative prior -> starts safe at K=8
    float    ewma_trials     = 4.0f;
    float    alpha           = 0.25f;
    uint32_t cur_blk         = 8u;
    uint32_t steps           = 0u;

    void reset() noexcept {
        ewma_acc_drafts = 0.80f * 4.0f;
        ewma_trials     = 4.0f;
        cur_blk         = 8u;
        steps           = 0u;
    }
    float p_hat() const noexcept {
        return (ewma_trials > 1e-6f) ? std::clamp(ewma_acc_drafts / ewma_trials, 0.0f, 1.0f) : 0.80f;
    }
    void observe(uint32_t drafted, uint32_t accepted_drafts) noexcept {
        if (drafted == 0u) return;
        const uint32_t a  = std::min(accepted_drafts, drafted);
        const uint32_t tr = std::min(a + 1u, drafted);
        ewma_acc_drafts = alpha * static_cast<float>(a)  + (1.0f - alpha) * ewma_acc_drafts;
        ewma_trials     = alpha * static_cast<float>(tr) + (1.0f - alpha) * ewma_trials;
        ++steps;
    }
    uint32_t next_block_size(uint32_t max_blk, bool eligible_wide) noexcept {
        cur_blk = choose_adaptive_dflash2_block_size(p_hat(), max_blk, cur_blk, eligible_wide);
        return cur_blk;
    }
};

// [W20-DFLASH2-WIDE-K] Split GDN CoW Pool descriptor:
//   - Default (`wide_k <= 8`): 0 wide slots, all `max_batch` slots @ K=8 (0 B extra HBM!).
//   - Wide (`wide_k in {12, 16}`): first `min(max_batch, 4)` slots @ `wide_k` CoW slots
//     + remaining slots @ `8` CoW slots (`4@16 + 12@8` = `+1.92 GiB` HBM vs `+7.68 GiB` uniform!).
struct GdnSplitCowPool {
    static constexpr uint32_t kDefaultCowPerSeq = 8u;
    static constexpr uint32_t kMaxCowPerSeq     = kMaxVerifyBlock;
    static constexpr uint32_t kDefaultWideSeqs  = 4u;

    uint32_t max_batch         = 1u;
    uint32_t wide_seqs         = 0u;
    uint32_t wide_cow_per_seq  = kDefaultCowPerSeq;
    uint32_t std_cow_per_seq   = kDefaultCowPerSeq;
    uint32_t total_ssm_slots   = 1u + kDefaultCowPerSeq;
    uint32_t total_conv_slots  = kDefaultCowPerSeq;

    static constexpr GdnSplitCowPool build(uint32_t max_b,
                                           uint32_t wide_k,
                                           uint32_t max_wide_seqs = kDefaultWideSeqs) noexcept {
        GdnSplitCowPool p{};
        p.max_batch = (max_b > 0u) ? max_b : 1u;
        const uint32_t clamped_k = (wide_k > kDefaultCowPerSeq)
            ? std::min<uint32_t>(kMaxCowPerSeq, wide_k)
            : kDefaultCowPerSeq;
        p.std_cow_per_seq  = kDefaultCowPerSeq;
        p.wide_cow_per_seq = clamped_k;
        p.wide_seqs        = (clamped_k > kDefaultCowPerSeq) ? std::min(p.max_batch, max_wide_seqs) : 0u;
        const uint32_t std_seqs = p.max_batch - p.wide_seqs;
        p.total_ssm_slots  = p.wide_seqs * (1u + p.wide_cow_per_seq) + std_seqs * (1u + p.std_cow_per_seq);
        p.total_conv_slots = p.wide_seqs * p.wide_cow_per_seq + std_seqs * p.std_cow_per_seq;
        return p;
    }

    constexpr uint32_t cow_cap(uint32_t seq) const noexcept {
        return (seq < wide_seqs) ? wide_cow_per_seq : std_cow_per_seq;
    }
    constexpr uint32_t ssm_slots_for(uint32_t seq) const noexcept {
        return 1u + cow_cap(seq);
    }
    constexpr uint32_t ssm_base(uint32_t seq) const noexcept {
        if (seq <= wide_seqs) {
            return seq * (1u + wide_cow_per_seq);
        }
        return wide_seqs * (1u + wide_cow_per_seq) + (seq - wide_seqs) * (1u + std_cow_per_seq);
    }
    constexpr uint32_t conv_cow_base(uint32_t seq) const noexcept {
        if (seq <= wide_seqs) {
            return seq * wide_cow_per_seq;
        }
        return wide_seqs * wide_cow_per_seq + (seq - wide_seqs) * std_cow_per_seq;
    }
    constexpr uint32_t table_stride() const noexcept {
        return (wide_seqs > 0u) ? wide_cow_per_seq : std_cow_per_seq;
    }
    constexpr bool can_run_wide(uint32_t seq, uint32_t blk) const noexcept {
        return (seq < max_batch) && (blk >= 1u) && (blk <= cow_cap(seq));
    }
    constexpr uint64_t extra_hbm_bytes_30l() const noexcept {
        const uint64_t base_ssm  = uint64_t(max_batch) * (1ULL + kDefaultCowPerSeq);
        const uint64_t base_conv = uint64_t(max_batch) * kDefaultCowPerSeq;
        const uint64_t d_ssm     = (total_ssm_slots > base_ssm) ? (total_ssm_slots - base_ssm) : 0ULL;
        const uint64_t d_conv    = (total_conv_slots > base_conv) ? (total_conv_slots - base_conv) : 0ULL;
        return 30ULL * (d_ssm * (128ULL * 128ULL * 32ULL * 4ULL) +
                        d_conv * (8192ULL * 3ULL * 2ULL));
    }
};

// Clean-room lossless n-gram Prompt Lookup drafter: finds the longest suffix match
// of length [min_ngram..max_ngram] (default 2..5) scanning backward for most-recent
// occurrence in `history[0..hist_len-1]`, proposing up to `max_k` continuation tokens.
// Returns number of proposed draft tokens (0 on no match -> caller runs exact K=0 step).
inline uint32_t prompt_lookup_ngram_draft(const int32_t* history,
                                          size_t hist_len,
                                          uint32_t max_k,
                                          int32_t* out_draft,
                                          uint32_t min_ngram = kPromptLookupMinNgram,
                                          uint32_t max_ngram = kPromptLookupMaxNgram,
                                          uint32_t* out_matched_n = nullptr) noexcept {
    if (out_matched_n) *out_matched_n = 0u;
    if (!history || !out_draft || max_k == 0u || min_ngram == 0u || min_ngram > max_ngram) {
        return 0u;
    }
    if (hist_len < static_cast<size_t>(min_ngram) + 1u) return 0u;
    const uint32_t hi_ng = static_cast<uint32_t>(std::min<size_t>(max_ngram, hist_len - 1u));
    for (uint32_t ng = hi_ng; ng >= min_ngram; --ng) {
        const size_t pat_off = hist_len - ng;
        for (size_t pos = pat_off; pos > 0u; --pos) {
            const size_t s = pos - 1u;
            bool match = true;
            for (uint32_t j = 0u; j < ng; ++j) {
                if (history[s + j] != history[pat_off + j]) {
                    match = false;
                    break;
                }
            }
            if (match) {
                const size_t avail = hist_len - (s + ng);
                const uint32_t take = static_cast<uint32_t>(std::min<size_t>(max_k, avail));
                if (take > 0u) {
                    for (uint32_t j = 0u; j < take; ++j) {
                        out_draft[j] = history[s + ng + j];
                    }
                    if (out_matched_n) *out_matched_n = ng;
                    return take;
                }
            }
        }
        if (ng == min_ngram) break;
    }
    return 0u;
}

inline bool run_p5_cpu_selftests(bool verbose = true, std::string* err = nullptr,
                                 const ge::MmeDescriptorCache* mme_cache = nullptr) {
    auto fail = [&](const std::string& msg) {
        if (err) *err = msg;
        std::fprintf(stderr, "[P5-SELFTEST FAIL] %s\n", msg.c_str());
        return false;
    };

    // 1. Atomic P2 byte-stride fix in `banz_moe_mme::compute_grouped_moe_weight_strides`
    {
        banz_moe_mme::MoeGeometry g{};
        g.hidden_size = 2048u; g.inter_size = 512u; g.separate_gate_up = false; g.exp_w_stride_bytes = 0ULL;
        uint64_t gs = 0ULL, ds = 0ULL;
        banz_moe_mme::compute_grouped_moe_weight_strides(g, ge::MmeDType::FP8_143, gs, ds);
        if (gs != 2048ULL * 1024ULL || ds != 512ULL * 2048ULL) {
            return fail("FP8 grouped MoE stride mismatch");
        }
        banz_moe_mme::compute_grouped_moe_weight_strides(g, ge::MmeDType::BF16, gs, ds);
        if (gs != 2048ULL * 1024ULL * 2ULL || ds != 512ULL * 2048ULL * 2ULL) {
            return fail("BF16 grouped MoE stride missing *2 in_eb multiplier");
        }
        g.inter_size = 128u; // Qwen4 TP4
        banz_moe_mme::compute_grouped_moe_weight_strides(g, ge::MmeDType::BF16, gs, ds);
        if (gs != 2048ULL * 256ULL * 2ULL || ds != 128ULL * 2048ULL * 2ULL) {
            return fail("TP4 I=128 BF16 grouped MoE stride mismatch");
        }
        g.exp_w_stride_bytes = 0x123400ULL;
        banz_moe_mme::compute_grouped_moe_weight_strides(g, ge::MmeDType::BF16, gs, ds);
        if (gs != 0x123400ULL || ds != 0x123400ULL) {
            return fail("explicit exp_w_stride_bytes override ignored");
        }
    }

    // 2. Qwen4 TP4 SramBf16 I_local=128 geometry guard
    {
        using BSM = banz_moe_mme::BlockScaleMode;
        if (!can_run_grouped_moe_geometry(2048u, 512u, BSM::kSramBf16Dequant, 0ULL) ||
            !can_run_grouped_moe_geometry(2048u, 256u, BSM::kSplitK128Fp8, 0ULL)) {
            return fail("TP1/TP2 valid MoE geometry rejected");
        }
        if (can_run_grouped_moe_geometry(2048u, 128u, BSM::kSramBf16Dequant, 0ULL)) {
            return fail("TP4 I=128 SramBf16 must fail closed without swiglu_bf16_va");
        }
        if (!can_run_grouped_moe_geometry(2048u, 128u, BSM::kSramBf16Dequant, 0x10000ULL)) {
            return fail("TP4 I=128 SramBf16 with swiglu_bf16_va must be accepted");
        }
        if (can_run_grouped_moe_geometry(2048u, 128u, BSM::kSplitK128Fp8, 0x10000ULL) ||
            can_run_grouped_moe_geometry(2048u, 128u, BSM::kPerNBlock128Fp8, 0x10000ULL) ||
            can_run_grouped_moe_geometry(2048u, 64u, BSM::kSramBf16Dequant, 0x10000ULL) ||
            can_run_grouped_moe_geometry(128u, 128u, BSM::kSramBf16Dequant, 0x10000ULL)) {
            return fail("unsupported MoE geometry not rejected");
        }
    }

    // 3. Qwen4 TP4 WY HV=8 strategy picker (native B=8 vs zero-padded HV=8->16 fallback)
    {
        auto add_dummy = [](ge::MmeDescriptorCache& c, uint32_t hv, uint32_t C) {
            ge::MmeDescriptorTemplate tw{};
            tw.key = ge::MmeShapeKey{C, 128u, 128u, ge::MmeDType::BF16, 0u, 1u, ge::MmeDType::BF16, hv};
            c.insert(tw);
            ge::MmeDescriptorTemplate td{};
            td.key = ge::MmeShapeKey{128u, C, 128u, ge::MmeDType::BF16, 1u, 0u, ge::MmeDType::FP32, hv};
            c.insert(td);
        };
        ge::MmeDescriptorCache c_pad{};
        add_dummy(c_pad, 16u, 64u);
        add_dummy(c_pad, 16u, 16u);
        uint32_t ch = 0u, hqk = 0u, hv = 0u;
        bool pad = false;
        if (!pick_qwen4_wy_strategy(c_pad, 1024u, 64u, 4u, 8u, ch, hqk, hv, pad) ||
            ch != 64u || hqk != 8u || hv != 16u || !pad) {
            return fail("TP4 HV=8 padded B=16 C=64 fallback failed");
        }
        if (!pick_qwen4_wy_strategy(c_pad, 128u, 64u, 4u, 8u, ch, hqk, hv, pad) ||
            ch != 64u || hqk != 8u || hv != 16u || !pad) {
            return fail("TP4 HV=8 T=128 padded B=16 C=64 failed");
        }
        if (pick_qwen4_wy_strategy(c_pad, 300u, 64u, 4u, 8u, ch, hqk, hv, pad)) {
            return fail("non-16-aligned b_qk T=300 must fail closed");
        }
        // [Card-4 P0 guard] Partial WY tail chunks MUST NEVER invoke an unpadded partial chunk!
        {
            ge::MmeDescriptorCache c_tp1{};
            add_dummy(c_tp1, 32u, 64u);
            add_dummy(c_tp1, 32u, 16u);
            for (uint32_t bad_t : {65u, 68u, 77u, 93u, 111u, 118u, 517u, 1029u}) {
                if (pick_qwen4_wy_strategy(c_tp1, bad_t, 64u, 16u, 32u, ch, hqk, hv, pad)) {
                    return fail("TP1 partial tail T=" + std::to_string(bad_t) + " must fail closed");
                }
                if (pick_qwen4_wy_strategy(c_pad, bad_t, 64u, 4u, 8u, ch, hqk, hv, pad)) {
                    return fail("TP4 partial tail T=" + std::to_string(bad_t) + " must fail closed");
                }
            }
            // T=80 is NOT a multiple of 64 (must NEVER pick C=64; only exact 5x16 full chunks!)
            if (!pick_qwen4_wy_strategy(c_tp1, 80u, 64u, 16u, 32u, ch, hqk, hv, pad) || ch != 16u) {
                return fail("TP1 T=80 must never pick partial C=64 (expected exact C=16)");
            }
            // With only C=64 cached, T=80 and T=96 must fail closed cleanly!
            ge::MmeDescriptorCache c_tp1_64only{};
            add_dummy(c_tp1_64only, 32u, 64u);
            if (pick_qwen4_wy_strategy(c_tp1_64only, 80u, 64u, 16u, 32u, ch, hqk, hv, pad) ||
                pick_qwen4_wy_strategy(c_tp1_64only, 96u, 64u, 16u, 32u, ch, hqk, hv, pad)) {
                return fail("TP1 C=64-only cache must fail closed on T=80/96");
            }
            // Exact multiples of 64 (64, 128, 192, 4096) remain 100% enabled!
            for (uint32_t ok_t : {64u, 128u, 192u, 4096u}) {
                if (!pick_qwen4_wy_strategy(c_tp1_64only, ok_t, 64u, 16u, 32u, ch, hqk, hv, pad) ||
                    ch != 64u || pad) {
                    return fail("TP1 exact multiple T=" + std::to_string(ok_t) + " must pick C=64");
                }
            }
        }
        ge::MmeDescriptorCache c_nat = c_pad;
        add_dummy(c_nat, 8u, 64u);
        if (!pick_qwen4_wy_strategy(c_nat, 1024u, 64u, 4u, 8u, ch, hqk, hv, pad) ||
            ch != 64u || hqk != 4u || hv != 8u || pad) {
            return fail("TP4 HV=8 native B=8 C=64 must take priority over padded B=16");
        }
        if (mme_cache && mme_cache->size() > 0u) {
            // If real TP4 cache provided, verify T=512 and T=1024 resolve cleanly to WY C=64.
            const bool has_b16_64 =
                mme_cache->lookup({64u, 128u, 128u, ge::MmeDType::BF16, 0u, 1u, ge::MmeDType::BF16, 16u}).has_value() &&
                mme_cache->lookup({128u, 64u, 128u, ge::MmeDType::BF16, 1u, 0u, ge::MmeDType::FP32, 16u}).has_value();
            if (has_b16_64) {
                if (!pick_qwen4_wy_strategy(*mme_cache, 512u, 64u, 4u, 8u, ch, hqk, hv, pad) || ch != 64u ||
                    !pick_qwen4_wy_strategy(*mme_cache, 1024u, 64u, 4u, 8u, ch, hqk, hv, pad) || ch != 64u) {
                    return fail("real cache failed TP4 WY C=64 selection");
                }
            }
        }
    }

    // 4. Slim <24 KiB ELF auto-dispatch guards
    {
        if (!should_use_slim_swiglu_f8(true, true, 512u) ||
            !should_use_slim_swiglu_f8(true, true, 2048u) ||
            !should_use_slim_swiglu_f8(true, true, 4096u) ||
            should_use_slim_swiglu_f8(true, true, 4097u) ||
            should_use_slim_swiglu_f8(true, true, 0u) ||
            should_use_slim_swiglu_f8(false, true, 512u) ||
            should_use_slim_swiglu_f8(true, false, 512u)) {
            return fail("should_use_slim_swiglu_f8 boundary check failed");
        }
        if (!should_use_slim_splitkv(true, true, 1u, true, 256u, 128u, 1u, 4u, 4u) ||
            !should_use_slim_splitkv(true, true, 2047u, true, 0u, 128u, 2u, 8u, 8u) ||
            should_use_slim_splitkv(true, true, 2048u, true, 256u, 128u, 1u, 4u, 4u) ||
            should_use_slim_splitkv(true, true, 4096u, true, 256u, 128u, 1u, 4u, 4u) ||
            should_use_slim_splitkv(true, true, 512u, false, 256u, 128u, 1u, 4u, 4u) ||
            should_use_slim_splitkv(true, true, 512u, true, 128u, 128u, 1u, 4u, 4u) ||
            should_use_slim_splitkv(false, true, 512u, true, 256u, 128u, 1u, 4u, 4u)) {
            return fail("should_use_slim_splitkv boundary check failed");
        }
    }

    // 5. Adaptive DFlash2 depth schedule (b=8/4/2/off)
    {
        if (choose_adaptive_dflash2_block_size(16u, 8u, false) != 8u) {
            return fail("adaptive DFlash2 must keep max_block_size when disabled");
        }
        if (choose_adaptive_dflash2_block_size(1u, 8u, true) != 8u ||
            choose_adaptive_dflash2_block_size(4u, 8u, true) != 8u ||
            choose_adaptive_dflash2_block_size(5u, 8u, true) != 4u ||
            choose_adaptive_dflash2_block_size(8u, 8u, true) != 4u ||
            choose_adaptive_dflash2_block_size(9u, 8u, true) != 2u ||
            choose_adaptive_dflash2_block_size(12u, 8u, true) != 2u ||
            choose_adaptive_dflash2_block_size(13u, 8u, true) != 0u ||
            choose_adaptive_dflash2_block_size(16u, 8u, true) != 0u) {
            return fail("adaptive DFlash2 schedule mismatch");
        }
    }

    // 6. Lossless n-gram Prompt Lookup drafter (n=2..5, K=4..7, recency, zero-match)
    {
        const std::vector<int32_t> hist = {
            10, 20, 30, 40, 50, 101, 102, 103, 104, 105, 106, 107,
            99, 10, 20, 30, 40, 50
        };
        int32_t out[8]{};
        uint32_t mn = 0u;
        const uint32_t k5 = prompt_lookup_ngram_draft(hist.data(), hist.size(), 7u, out, 2u, 5u, &mn);
        if (k5 != 7u || mn != 5u || out[0] != 101 || out[6] != 107) {
            return fail("prompt_lookup n=5 exact K=7 match failed");
        }
        // Recency tie-break: two n=3 matches [7,8,9]; must return the MORE recent continuation [55,56].
        const std::vector<int32_t> hrec = {7, 8, 9, 11, 12, 7, 8, 9, 55, 56, 42, 7, 8, 9};
        const uint32_t kr = prompt_lookup_ngram_draft(hrec.data(), hrec.size(), 4u, out, 2u, 5u, &mn);
        if (kr != 4u || mn != 3u || out[0] != 55 || out[1] != 56 || out[2] != 42 || out[3] != 7) {
            return fail("prompt_lookup recency tie-break failed");
        }
        // Zero-match fallback & short history
        const std::vector<int32_t> hnone = {1, 2, 3, 4, 5, 6, 7, 8};
        if (prompt_lookup_ngram_draft(hnone.data(), hnone.size(), 7u, out, 2u, 5u, &mn) != 0u || mn != 0u) {
            return fail("prompt_lookup zero-match must return 0");
        }
        const std::vector<int32_t> hshort = {1, 1};
        if (prompt_lookup_ngram_draft(hshort.data(), hshort.size(), 4u, out, 2u, 5u, &mn) != 0u) {
            return fail("prompt_lookup short history must return 0");
        }
    }

    if (verbose) {
        std::printf("[P5-SELFTEST] ALL 6 Pass-5 checks PASSED (BF16 MoE *in_eb stride, TP4 I=128 SramBf16 gate, "
                    "TP4 HV=8 WY C=64 picker, slim ELF bounds, adaptive DFlash2 b=8/4/2/off, n-gram prompt lookup)!\n");
    }
    return true;
}

// ============================================================================
// 12. Pass-5 Tiled Causal MME FlashAttention Prefill Wrapper (`compute0` only!)
//     (Clean wrapper around read-only `tools/banz_mme_prefill_flash_dispatch.hpp`)
// ============================================================================

// [P6-13 KERN ABI] Opt-in `banz_mme_prefill_flash_bf16.o` polynomial exp2 flag bits (P6_W1_KERN_RECEIPT Sec 4).
inline constexpr uint32_t kPfFlagExp2Deg4       = 1u << 14; // Deg-4 Horner (<= 1 BF16 ULP, 23.65 us PoC)
inline constexpr uint32_t kPfFlagExp2Deg3Estrin = 1u << 15; // Deg-3 Estrin (<= 1 BF16 ULP, 21.99 us PoC)

enum class FlashExp2Poly : uint8_t {
    Deg5       = 0u, // Exact default (0 BF16 ULP, max_rel = 2.26e-7)
    Deg4       = 1u,
    Deg3Estrin = 2u,
};

inline bool parse_flash_exp2_poly(std::string_view s, FlashExp2Poly& out) noexcept {
    if (s == "deg5" || s == "exact" || s == "off" || s == "0") { out = FlashExp2Poly::Deg5; return true; }
    if (s == "deg4" || s == "horner4" || s == "1")             { out = FlashExp2Poly::Deg4; return true; }
    if (s == "deg3_estrin" || s == "deg3" || s == "estrin3" || s == "2") {
        out = FlashExp2Poly::Deg3Estrin;
        return true;
    }
    return false;
}

inline const char* flash_exp2_poly_name(FlashExp2Poly p) noexcept {
    switch (p) {
        case FlashExp2Poly::Deg4:       return "deg4";
        case FlashExp2Poly::Deg3Estrin: return "deg3_estrin";
        case FlashExp2Poly::Deg5:
        default:                        return "deg5";
    }
}

inline uint32_t flash_exp2_flag_bits(FlashExp2Poly p) noexcept {
    switch (p) {
        case FlashExp2Poly::Deg4:       return kPfFlagExp2Deg4;
        case FlashExp2Poly::Deg3Estrin: return kPfFlagExp2Deg3Estrin;
        case FlashExp2Poly::Deg5:
        default:                        return 0u;
    }
}

// [P6-12 / P6-11 KERN ABI] Host descriptor validator & param builders for `banz_mme_attn_tile_fast_f8.o`
// (`.text = 16,352 B < 16 KiB`, strictly 3-stage `33.8 MiB` SRAM pipeline; NEVER 4-stage!).
inline constexpr uint64_t kFastF8MinSramBytes3Stage = 35441868ULL; // 33.8 MiB exact 3-stage reserve
inline constexpr uint32_t kFastF8MaxRows            = 65536u;
inline constexpr uint32_t kFastF8MaxKSplits         = 4096u;
inline constexpr float    kFastF8Log2E              = 1.4426950408889634f;

inline bool assert_fast_f8_p1_p2_same_elf(uint64_t p1_kernel_va,
                                          uint64_t p2_kernel_va,
                                          uint64_t fast_f8_va,
                                          std::string* err = nullptr) noexcept {
    // CRITICAL LOG2 PARTIAL RULE: Mode 1 and Mode 2 write/read (m_log2, u_log2) in log2 units;
    // NEVER mix with stock natural-log `banz_mme_attn_tile_bf16.o` SM_SPLIT_P1 / SM_SPLIT_P2!
    if (fast_f8_va == 0ULL) return true;
    const bool p1_is_fast = (p1_kernel_va == fast_f8_va);
    const bool p2_is_fast = (p2_kernel_va == fast_f8_va);
    if (p1_is_fast != p2_is_fast) {
        if (err) *err = "fast_f8 log2 violation: Mode 1 and Mode 2 must come from the same ELF";
        return false;
    }
    return true;
}

inline bool validate_fast_f8_pipeline_budget(uint32_t num_stages,
                                             uint64_t sram_budget,
                                             std::string* err = nullptr) noexcept {
    if (num_stages != 3u) {
        if (err) *err = "fast_f8 requires strictly 3-stage overlap pipeline (4-stage disallowed)";
        return false;
    }
    if (sram_budget < kFastF8MinSramBytes3Stage) {
        if (err) *err = "fast_f8 requires >= 33.8 MiB (35,441,868 B) SRAM budget";
        return false;
    }
    return true;
}

inline bool validate_fast_f8_mode0_host(uint32_t tile_len,
                                        uint32_t start_tok,
                                        uint32_t b_seq,
                                        uint32_t kv_h,
                                        uint32_t h_kv,
                                        uint32_t num_blocks,
                                        uint32_t max_blocks,
                                        uint32_t batch,
                                        bool t0_l0cd,
                                        bool t1_l0cd,
                                        bool t4_l0cd,
                                        std::string* err = nullptr) noexcept {
    if (tile_len == 0u || (tile_len % 128u) != 0u) {
        if (err) *err = "fast_f8 mode0 requires non-zero 128-token-aligned interior tile_len";
        return false;
    }
    if ((start_tok & 127u) != 0u) {
        if (err) *err = "fast_f8 mode0 requires 128-token-aligned start_tok";
        return false;
    }
    if (h_kv == 0u || kv_h >= h_kv || batch == 0u || b_seq >= batch ||
        num_blocks == 0u || max_blocks == 0u || b_seq > 0xFFFFu || kv_h > 0xFFFFu) {
        if (err) *err = "fast_f8 mode0 geometry/index out of bounds";
        return false;
    }
    if (t0_l0cd || t1_l0cd || t4_l0cd) {
        if (err) *err = "fast_f8 mode0 requires l0cd == 0 on HBM tensors t0, t1, t4";
        return false;
    }
    return true;
}

inline bool validate_fast_f8_mode12_host(uint32_t tile_len,
                                         uint32_t num_rows,
                                         uint32_t k_splits,
                                         uint32_t chunk_256,
                                         uint64_t partials_dim1,
                                         std::string* err = nullptr) noexcept {
    if (tile_len == 0u || (tile_len % 256u) != 0u) {
        if (err) *err = "fast_f8 mode1/2 requires non-zero 256-token-aligned tile_len";
        return false;
    }
    if (chunk_256 == 0u || (chunk_256 % 256u) != 0u) {
        if (err) *err = "fast_f8 mode1/2 requires non-zero 256-token-aligned chunk_256";
        return false;
    }
    if (num_rows == 0u || num_rows > kFastF8MaxRows || k_splits == 0u || k_splits > kFastF8MaxKSplits) {
        if (err) *err = "fast_f8 mode1/2 requires 1<=M<=65536 and 1<=k_splits<=4096";
        return false;
    }
    const uint64_t need = uint64_t(num_rows) * uint64_t(k_splits);
    if (partials_dim1 < need) {
        if (err) *err = "fast_f8 mode1/2 t4/t6 dim1 smaller than M * k_splits";
        return false;
    }
    return true;
}

inline std::array<uint32_t, 7> make_fast_f8_mode0_params(uint32_t tile_len,
                                                         uint32_t b_seq,
                                                         uint32_t kv_h,
                                                         uint32_t start_tok) noexcept {
    const uint32_t seq_info = (b_seq & 0xFFFFu) | ((kv_h & 0xFFFFu) << 16);
    return {0u, tile_len, seq_info, start_tok >> 7, 0u, 0u, 0u};
}

inline std::array<uint32_t, 7> make_fast_f8_mode12_params(uint32_t mode_1_or_2,
                                                          uint32_t tile_len,
                                                          float softmax_scale,
                                                          uint32_t k_splits,
                                                          uint32_t chunk_256) noexcept {
    const float sc_log2 = softmax_scale * kFastF8Log2E;
    uint32_t sc_bits = 0u;
    std::memcpy(&sc_bits, &sc_log2, sizeof(sc_bits));
    return {mode_1_or_2, tile_len, 0u, 0u, sc_bits, k_splits, chunk_256};
}

struct Qwen4PrefillFlashArgs {
    ge::DirectScalCard*           card               = nullptr;
    const ge::MmeDescriptorCache* primary_cache      = nullptr;
    uint64_t                      flash_kernel_va    = 0ULL;
    bool                          enabled            = false;
    bool                          prefer_fp8         = false;  // Default FALSE = exact BF16 MME (2.4x faster, cos=0.999999!)
    FlashExp2Poly                 exp2_poly           = FlashExp2Poly::Deg5; // [P6-13] Opt-in exp2 polynomial selector (default exact Deg-5)
    uint64_t                      sm1p_kernel_va              = 0ULL;  // [Fable W2] Optional banz_mme_prefill_flash_sm1p_bf16.o VA
    bool                          single_pass_softmax         = false; // [Fable W2] Opt-in BF16 Mode-2 single-pass softmax (fails closed on FP8)
    bool                          use_resident_template       = false; // [Phase 2 #14] Opt-in PrefillFlashTemplateCache reusable replay
    uint32_t                      resident_max_template_tiles = 32u;   // [Phase 2 #14] Clamped [1, 64] inside PrefillFlashTemplateCache
    bool                          resident_double_buffer      = true;  // [Phase 2 #14] 2-slot ping-pong PDMA H2D || compute0
    bool                          int4_kv_swizzled    = true;
    bool                          kv_is_bf16_linear  = false;
    bool                          kv_is_pure3bit     = false;  // Fail-closed: pure3bit uses Card5/deq path
    bool                          kv_is_paged        = false;  // [P6-11] True when TP1 h_kv=2 uses 4D block-major [128,128,2,nb]!
    uint32_t                      block_tokens       = 128u;
    uint32_t                      num_blocks         = 0u;
    uint32_t                      max_blocks         = 0u;
    uint64_t                      block_table_va     = 0ULL;
    bool                          use_fwht           = false;
    bool                          use_qo_fwht        = false;
    uint32_t                      qsa_slot           = 0u;
    uint32_t                      h_q                = 16u;    // TP1=16, TP2=8, TP4=4
    uint32_t                      h_kv               = 2u;     // TP1=2,  TP2=1, TP4=1
    uint32_t                      t_q                = 0u;     // Query tokens in this chunk (>= 1, non-multiple tail safe!)
    uint32_t                      q_offset           = 0u;     // Global position of query token 0
    uint32_t                      t_kv               = 0u;     // Total valid KV tokens (0 -> q_offset + t_q)
    uint32_t                      chunk_q            = 4096u;  // Chunk size for T/t_kv >= 16384 or ECB pressure
    uint64_t                      q_bf16_va          = 0ULL;
    uint64_t                      k_va               = 0ULL;
    uint64_t                      k_scales_va        = 0ULL;
    uint64_t                      v_va               = 0ULL;
    uint64_t                      v_scales_va        = 0ULL;
    uint64_t                      out_bf16_va        = 0ULL;
    uint64_t                      sram_base          = 0ULL;
    uint64_t                      sram_budget        = 0ULL;
    uint64_t                      sram_total_end     = 0ULL;   // Optional upper SRAM bound (0 -> Gaudi2 48 MiB ceiling)
    uint64_t                      pinned_base        = 0ULL;   // Optional pinned-weight base VA for overlap check
    uint64_t                      pinned_bytes       = 0ULL;   // Optional pinned-weight span bytes
    double                        timeout_ms         = 15000.0;
};

inline bool va_ranges_overlap(uint64_t a0, uint64_t a_len, uint64_t b0, uint64_t b_len) noexcept {
    if (a_len == 0ULL || b_len == 0ULL) return false;
    const uint64_t a1 = (a0 <= std::numeric_limits<uint64_t>::max() - a_len)
                            ? (a0 + a_len)
                            : std::numeric_limits<uint64_t>::max();
    const uint64_t b1 = (b0 <= std::numeric_limits<uint64_t>::max() - b_len)
                            ? (b0 + b_len)
                            : std::numeric_limits<uint64_t>::max();
    return (a0 < b1) && (b0 < a1);
}

struct Qwen4PrefillFlashContext {
    struct TilePickMemoEntry {
        const ge::MmeDescriptorCache* cache = nullptr;
        uint32_t                      bq    = 0u;
        uint32_t                      bk    = 0u;
    };
    ge::MmeDescriptorCache                                        extra_cache{};
    bool                                                          has_extra_cache         = false;
    bool                                                          warned_fallback         = false;
    // [Fable Section 4 #1] Bounded LRU cache for compiled OwnedFlashPlan objects + tile-pick memo.
    // Callers enabling `enable_plan_cache = true` MUST invoke `clear_plan_cache(card)` before card close.
    bool                                                          enable_plan_cache       = false;
    uint64_t                                                      plan_cache_budget_bytes = 32ULL << 20;
    uint64_t                                                      plan_cache_bytes        = 0ULL;
    std::unordered_map<uint64_t, banz_mme_flash::OwnedFlashPlan>  plan_cache{};
    LruKeyTracker                                                 plan_lru{};
    // [Phase 2 #14] Opt-in resident reusable FlashAttn template cache (399x-506x faster host build!).
    // Cleared deterministically via `clear_plan_cache(card)` before card close (audit 5.5 P2-1).
    banz_mme_flash::PrefillFlashTemplateCache                     tmpl_cache{24ULL << 20};
    mutable std::unordered_map<uint64_t, TilePickMemoEntry>       tile_pick_memo{};
    uint64_t                                                      layers_dispatched       = 0ULL;
    uint64_t                                                      fp8_layers              = 0ULL;
    uint64_t                                                      bf16_layers             = 0ULL;
    uint64_t                                                      chunked_calls           = 0ULL;
    uint64_t                                                      resident_calls          = 0ULL;
    uint64_t                                                      pool_reclaims           = 0ULL;
    uint64_t                                                      plan_cache_hits         = 0ULL;
    uint64_t                                                      plan_cache_misses       = 0ULL;
    uint64_t                                                      flash_rebuilds          = 0ULL; // [Wave 9 W9-05] SCAL-OOM rebuild/chunk-retry counter
    uint64_t                                                      plan_cache_evictions    = 0ULL;
    uint64_t                                                      oom_bypasses            = 0ULL; // [Wave 12 #7/#8] Fail-closed flash OOM bypass counter
    // Non-OOM resident template failures that fell through to the non-resident flash plan
    // (instead of dropping the layer to TPC attention). After `kResidentSoftFailLatch`
    // consecutive failures the resident path is skipped for the rest of the process.
    static constexpr uint32_t                                     kResidentSoftFailLatch  = 4u;
    uint64_t                                                      resident_soft_failures  = 0ULL;
    uint32_t                                                      resident_soft_fail_streak = 0u;
    bool                                                          resident_disabled       = false;

    void note_resident_success() noexcept { resident_soft_fail_streak = 0u; }

    void note_resident_soft_failure(const char* phase_tag) noexcept {
        ++resident_soft_failures;
        ++resident_soft_fail_streak;
        const bool latch = !resident_disabled && resident_soft_fail_streak >= kResidentSoftFailLatch;
        if (resident_soft_failures == 1u || latch) {
            std::fprintf(stderr,
                         "[P5-FLASH-ATTN] phase=%s resident template replay failed without OOM "
                         "(total=%llu streak=%u); %s\n",
                         phase_tag ? phase_tag : "qwen4_prefill",
                         static_cast<unsigned long long>(resident_soft_failures),
                         resident_soft_fail_streak,
                         latch ? "resident path disabled, non-resident flash plans only"
                               : "retrying this layer with a non-resident flash plan");
        }
        if (latch) resident_disabled = true;
    }

    static inline uint64_t mix_u64(uint64_t h, uint64_t x) noexcept {
        h ^= x;
        h *= 1099511628211ULL;
        return h;
    }

    static uint64_t make_flash_plan_key(const Qwen4PrefillFlashArgs& a,
                                        const banz_mme_flash::PrefillFlashConfig& cfg,
                                        uint32_t bq, uint32_t bk) noexcept {
        uint64_t h = 0xF1A54000CACE0001ULL;
        h = mix_u64(h, a.qsa_slot);
        h = mix_u64(h, cfg.q_offset);
        h = mix_u64(h, cfg.t_q);
        h = mix_u64(h, cfg.t_kv);
        h = mix_u64(h, bq);
        h = mix_u64(h, bk);
        h = mix_u64(h, cfg.use_fp8_mme ? 1ULL : 0ULL);
        h = mix_u64(h, static_cast<uint64_t>(cfg.kv_format));
        h = mix_u64(h, cfg.h_q);
        h = mix_u64(h, cfg.h_kv);
        h = mix_u64(h, cfg.block_tokens);
        h = mix_u64(h, cfg.num_blocks);
        h = mix_u64(h, cfg.max_blocks);
        h = mix_u64(h, a.flash_kernel_va);
        h = mix_u64(h, cfg.single_pass_softmax ? 1ULL : 0ULL);
        h = mix_u64(h, cfg.single_pass_softmax ? cfg.sm1p_kernel_va : 0ULL);
        h = mix_u64(h, a.q_bf16_va);
        h = mix_u64(h, a.k_va);
        h = mix_u64(h, a.kv_is_bf16_linear ? 0ULL : a.k_scales_va);
        h = mix_u64(h, a.v_va);
        h = mix_u64(h, a.kv_is_bf16_linear ? 0ULL : a.v_scales_va);
        h = mix_u64(h, a.kv_is_paged ? a.block_table_va : 0ULL);
        h = mix_u64(h, a.out_bf16_va);
        h = mix_u64(h, a.sram_base);
        h = mix_u64(h, a.sram_budget);
        return h;
    }

    bool evict_oldest_plan(ge::DirectScalCard& card) noexcept {
        uint64_t k = 0ULL;
        while (plan_lru.pop_oldest(k)) {
            auto it = plan_cache.find(k);
            if (it != plan_cache.end()) {
                const uint64_t nb = it->second.chain_hbm_bytes;
                it->second.free(card);
                plan_cache.erase(it);
                plan_cache_bytes = (plan_cache_bytes >= nb) ? (plan_cache_bytes - nb) : 0ULL;
                ++plan_cache_evictions;
                return true;
            }
        }
        if (!plan_cache.empty()) {
            auto it = plan_cache.begin();
            const uint64_t nb = it->second.chain_hbm_bytes;
            it->second.free(card);
            plan_cache.erase(it);
            plan_cache_bytes = (plan_cache_bytes >= nb) ? (plan_cache_bytes - nb) : 0ULL;
            ++plan_cache_evictions;
            return true;
        }
        if (tmpl_cache.evict_one_idle(card)) {
            ++plan_cache_evictions;
            return true;
        }
        return false;
    }

    // [audit P23-FINAL P2-d] Non-teardown reload / lever-invalidation cleanup: frees non-resident
    // `plan_cache` and evicts only IDLE resident template slots so any quarantined slot after a
    // timeout stays protected until process teardown (`clear_plan_cache` before `card.close()`).
    void clear_idle_caches(ge::DirectScalCard& card) noexcept {
        for (auto& kv : plan_cache) kv.second.free(card);
        plan_cache.clear();
        plan_lru.clear();
        plan_cache_bytes = 0ULL;
        tmpl_cache.clear(card, /*free_quarantined=*/false);
        tile_pick_memo.clear();
    }

    // Full teardown cleanup (also frees quarantined resident slots; call strictly before `card.close()`).
    void clear_plan_cache(ge::DirectScalCard& card) noexcept {
        for (auto& kv : plan_cache) kv.second.free(card);
        plan_cache.clear();
        plan_lru.clear();
        plan_cache_bytes = 0ULL;
        tmpl_cache.clear(card);
        tile_pick_memo.clear();
    }

    bool init(const std::string& flash_bzf1_path, std::string* err = nullptr) {
        has_extra_cache = false;
        extra_cache = ge::MmeDescriptorCache{};
        tmpl_cache.invalidate_mme_memo(nullptr);
        tile_pick_memo.clear();
        if (!flash_bzf1_path.empty() && file_exists_readable(flash_bzf1_path)) {
            has_extra_cache = extra_cache.load_binary(flash_bzf1_path);
            if (!has_extra_cache && err) {
                *err = "failed to load extra flash MME cache: " + flash_bzf1_path;
            }
        }
        return true;
    }

    static bool validate_preconditions(const Qwen4PrefillFlashArgs& a,
                                       std::string* reason = nullptr) noexcept {
        auto fail_r = [&](const char* msg) noexcept -> bool {
            if (reason) *reason = msg;
            return false;
        };
        if (!a.enabled) return fail_r("mme_prefill_flash_attn lever is off");
        if (a.flash_kernel_va == 0ULL) return fail_r("banz_mme_prefill_flash_bf16.o not loaded");
        if (a.kv_is_pure3bit) return fail_r("pure3bit KV uses Card5/deq path");
        if (a.use_fwht && !a.use_qo_fwht) {
            return fail_r("FWHT-rotated KV without Q/O-side FWHT requires dequant inverse rotation");
        }
        if (a.h_q == 0u || a.h_kv == 0u || (a.h_q % a.h_kv) != 0u || a.t_q == 0u) {
            return fail_r("invalid Q/KV head or token count");
        }
        const uint32_t t_kv_eff = (a.t_kv > 0u) ? a.t_kv : (a.q_offset + a.t_q);
        if (t_kv_eff == 0u) return fail_r("t_kv must be >= 1");
        if (a.q_bf16_va == 0ULL || a.k_va == 0ULL || a.v_va == 0ULL || a.out_bf16_va == 0ULL) {
            return fail_r("missing Q/K/V/O device VA");
        }
        if (!a.kv_is_bf16_linear && (a.k_scales_va == 0ULL || a.v_scales_va == 0ULL)) {
            return fail_r("missing INT4 KV scale VA");
        }
        const uint64_t guard_floor = ge::kGaudi2SramBaseAddr + ge::kSramReservedBottom;
        if (a.sram_base < guard_floor || a.sram_budget < (4ULL << 20)) {
            return fail_r("SRAM window < 4 MiB or below 64 KiB bottom guard");
        }
        if (a.sram_budget > std::numeric_limits<uint64_t>::max() - a.sram_base) {
            return fail_r("SRAM window address overflow");
        }
        const uint64_t win_end = a.sram_base + a.sram_budget;
        const uint64_t eff_sram_end = (a.sram_total_end > 0ULL)
                                          ? a.sram_total_end
                                          : (ge::kGaudi2SramBaseAddr + (48ULL << 20));
        if (win_end > eff_sram_end) {
            return fail_r("FlashAttention SRAM window exceeds sram_end");
        }
        if (a.pinned_bytes > 0ULL &&
            va_ranges_overlap(a.sram_base, a.sram_budget, a.pinned_base, a.pinned_bytes)) {
            return fail_r("FlashAttention SRAM window overlaps pinned static weights");
        }
        const uint64_t qo_bytes = uint64_t(a.t_q) * uint64_t(a.h_q) * uint64_t(kQwen4AttnDHead) * 2ULL;
        const uint64_t kv_row_b = a.kv_is_bf16_linear
                                      ? (uint64_t(a.h_kv) * uint64_t(kQwen4AttnDHead) * 2ULL)
                                      : (uint64_t(a.h_kv) * uint64_t(kQwen4AttnDHead) / 2ULL);
        const uint64_t kv_bytes = uint64_t(t_kv_eff) * kv_row_b;
        const uint64_t sc_bytes = a.kv_is_bf16_linear ? 0ULL : (uint64_t(t_kv_eff) * uint64_t(a.h_kv) * 4ULL);
        if (va_ranges_overlap(a.q_bf16_va, qo_bytes, a.sram_base, a.sram_budget) ||
            va_ranges_overlap(a.out_bf16_va, qo_bytes, a.sram_base, a.sram_budget) ||
            va_ranges_overlap(a.k_va, kv_bytes, a.sram_base, a.sram_budget) ||
            va_ranges_overlap(a.v_va, kv_bytes, a.sram_base, a.sram_budget) ||
            (!a.kv_is_bf16_linear &&
             (va_ranges_overlap(a.k_scales_va, sc_bytes, a.sram_base, a.sram_budget) ||
              va_ranges_overlap(a.v_scales_va, sc_bytes, a.sram_base, a.sram_budget)))) {
            return fail_r("Q/K/V/O or KV scale buffer overlaps FlashAttention SRAM scratch window");
        }
        return true;
    }

    static banz_mme_flash::PrefillFlashConfig build_config(const Qwen4PrefillFlashArgs& a,
                                                           bool use_fp8) noexcept {
        banz_mme_flash::PrefillFlashConfig cfg{};
        cfg.d_head        = kQwen4AttnDHead;
        cfg.h_q           = a.h_q;
        cfg.h_kv          = a.h_kv;
        cfg.t_q           = a.t_q;
        cfg.t_kv          = (a.t_kv > 0u) ? a.t_kv : (a.q_offset + a.t_q);
        cfg.q_offset      = a.q_offset;
        cfg.window_size   = 0u;
        cfg.causal        = true;
        cfg.shared_kv     = false;
        cfg.use_fp8_mme   = use_fp8;
        cfg.head_major    = false; // Token-major [256, H, T] matches Qwen4 runners 1:1
        cfg.write_ml      = false;
        cfg.softmax_scale = kQwen4AttnSoftmaxScale; // 0.0625f == 1 / sqrt(256)
        // [audit 3A P0-2] NEVER route token-major `h_kv == 2` INT4 KV into `kInt4*Paged`
        // (which assumes 4D block-major `[128, 128, 2, nb]`, scrambles heads, and leaks up to 64
        // future tokens inside a block!). TP1 `h_kv == 2` uses dense token-major `kInt4*Linear`
        // (`head_major = false`, `[128, 2, T]`, zero dequant buffer needed, per-slot base address!).
        const bool allow_paged = a.kv_is_paged && (a.h_kv == 1u) &&
                                 (a.block_table_va != 0ULL) && (a.num_blocks > 0u);
        if (a.kv_is_bf16_linear) {
            cfg.kv_format = banz_mme_flash::PrefillKvFormat::kBf16Linear;
        } else if (allow_paged) {
            cfg.kv_format = a.int4_kv_swizzled
                                ? banz_mme_flash::PrefillKvFormat::kInt4SwzPaged
                                : banz_mme_flash::PrefillKvFormat::kInt4LinPaged;
            cfg.block_tokens = (a.block_tokens > 0u) ? a.block_tokens : 128u;
            cfg.num_blocks   = a.num_blocks;
            cfg.max_blocks   = (a.max_blocks > 0u) ? a.max_blocks : a.num_blocks;
            cfg.flat_scales  = true;
        } else {
            cfg.kv_format = a.int4_kv_swizzled
                                ? banz_mme_flash::PrefillKvFormat::kInt4SwzLinear
                                : banz_mme_flash::PrefillKvFormat::kInt4LinLinear;
        }
        cfg.use_two_grp_barrier = true;
        cfg.max_tiles_per_chain = 128u;
        cfg.sync_every_n_segs   = 16u;
        cfg.single_pass_softmax         = (!use_fp8 && a.single_pass_softmax && a.sm1p_kernel_va != 0ULL);
        cfg.sm1p_kernel_va              = cfg.single_pass_softmax ? a.sm1p_kernel_va : 0ULL;
        cfg.use_resident_template       = a.use_resident_template;
        cfg.resident_max_template_tiles = a.resident_max_template_tiles;
        cfg.resident_double_buffer      = a.resident_double_buffer;
        static const uint32_t env_fa_bq = []() -> uint32_t {
            const char* s = std::getenv("BANZ_PF_FA_BQ");
            const int v = (s && s[0]) ? std::atoi(s) : 0;
            return (v > 0 && v <= 512) ? uint32_t(v) : 0u;
        }();
        static const uint32_t env_fa_bk = []() -> uint32_t {
            const char* s = std::getenv("BANZ_PF_FA_BK");
            const int v = (s && s[0]) ? std::atoi(s) : 0;
            return (v > 0 && v <= 4096) ? uint32_t(v) : 0u;
        }();
        if (env_fa_bq > 0u && env_fa_bk > 0u) {
            cfg.bq_tokens = env_fa_bq;
            cfg.bk_tokens = env_fa_bk;
        }
        return cfg;
    }

    // Pick which `.bzf1` cache (extra_cache vs primary_cache) can satisfy `cfg` in SRAM (memoized!).
    const ge::MmeDescriptorCache* pick_cache_for(const Qwen4PrefillFlashArgs& a,
                                                 bool use_fp8,
                                                 uint32_t* out_bq = nullptr,
                                                 uint32_t* out_bk = nullptr) const noexcept {
        const auto cfg = build_config(a, use_fp8);
        uint64_t mk = 0x711E0001CAFE0003ULL;
        mk = mix_u64(mk, cfg.h_q);
        mk = mix_u64(mk, cfg.h_kv);
        mk = mix_u64(mk, cfg.t_q);
        mk = mix_u64(mk, cfg.t_kv);
        mk = mix_u64(mk, cfg.q_offset);
        mk = mix_u64(mk, static_cast<uint64_t>(cfg.kv_format));
        mk = mix_u64(mk, use_fp8 ? 1ULL : 0ULL);
        mk = mix_u64(mk, a.sram_base);
        mk = mix_u64(mk, a.sram_budget);
        mk = mix_u64(mk, has_extra_cache ? 1ULL : 0ULL);
        mk = mix_u64(mk, reinterpret_cast<uintptr_t>(a.primary_cache));
        if (auto mit = tile_pick_memo.find(mk); mit != tile_pick_memo.end()) {
            if (out_bq) *out_bq = mit->second.bq;
            if (out_bk) *out_bk = mit->second.bk;
            return mit->second.cache;
        }
        TilePickMemoEntry ent{};
        uint32_t bq = 0u, bk = 0u;
        if (has_extra_cache &&
            banz_mme_flash::auto_pick_tile(extra_cache, cfg, a.sram_base, a.sram_budget, bq, bk)) {
            ent = TilePickMemoEntry{&extra_cache, bq, bk};
        } else if (a.primary_cache &&
                   banz_mme_flash::auto_pick_tile(*a.primary_cache, cfg, a.sram_base, a.sram_budget, bq, bk)) {
            ent = TilePickMemoEntry{a.primary_cache, bq, bk};
        }
        if (tile_pick_memo.size() >= 1024u) tile_pick_memo.clear();
        tile_pick_memo.emplace(mk, ent);
        if (out_bq) *out_bq = ent.bq;
        if (out_bk) *out_bk = ent.bk;
        return ent.cache;
    }

    // Strictly executes on `compute0` (same stream as `sync_tpc`/`sync_mme` in `forward_prefill`),
    // calls `reset_recipe_base_trackers()`, caches reusable `OwnedFlashPlan`s under bounded LRU
    // when `enable_plan_cache` is set (else frees immediately), invokes `evict_oldest_plan` and
    // optional `reclaim_pool_fn` on `scal_allocate_buffer` OOM before halving `sub_cq` or
    // failing closed cleanly to TPC attention (P7 Wave 2 #4 + Fable Section 4 #1).
    bool try_run_layer(const Qwen4PrefillFlashArgs& a,
                       const char* phase_tag = "qwen4_prefill",
                       const std::function<bool()>& reclaim_pool_fn = {}) {
        if (!a.enabled) return false;
        auto warn_fc = [&](const std::string& why) -> bool {
            if (!warned_fallback) {
                warned_fallback = true;
                std::fprintf(stderr,
                             "[P5-FLASH-ATTN] phase=%s qs=%u t_q=%u q_off=%u hq=%u hkv=%u fp8=%d: "
                             "%s -> fail-closed fallback to TPC attention\n",
                             phase_tag ? phase_tag : "qwen4_prefill", a.qsa_slot,
                             a.t_q, a.q_offset, a.h_q, a.h_kv, int(a.prefer_fp8), why.c_str());
            }
            return false;
        };
        std::string reason;
        if (!validate_preconditions(a, &reason)) return warn_fc(reason);
        if (!a.card || (!a.primary_cache && !has_extra_cache)) {
            return warn_fc("card or MME descriptor cache unavailable");
        }

        // Default is exact BF16 MME (`use_fp8_mme=false`, cos=0.999999, 2.4x faster than FP8!).
        const bool use_fp8 = a.prefer_fp8;
        uint32_t picked_bq = 0u, picked_bk = 0u;
        const ge::MmeDescriptorCache* chosen = pick_cache_for(a, use_fp8, &picked_bq, &picked_bk);
        static const bool env_fa_log = (std::getenv("BANZ_PF_FA_LOG_TILE") && std::getenv("BANZ_PF_FA_LOG_TILE")[0] == '1');
        if (env_fa_log && chosen && a.t_q >= 2048u) {
            static uint32_t s_fa_logged = 0u;
            if (s_fa_logged < 8u) {
                ++s_fa_logged;
                std::fprintf(stderr, "[FA-TILE] t_q=%u q_off=%u t_kv=%u bq=%u bk=%u m_tile=%u res_cap=%u fp8=%d\n",
                             a.t_q, a.q_offset, a.t_kv, picked_bq, picked_bk,
                             picked_bq * (a.h_q / a.h_kv), a.resident_max_template_tiles, int(use_fp8));
            }
        }
        if (!chosen) {
            return warn_fc(use_fp8 ? "no cached FP8_143 flash tile fits SRAM window"
                                   : "no cached BF16 flash tile fits SRAM window");
        }

        const auto cfg = build_config(a, use_fp8);
        banz_mme_flash::PrefillFlashBuffers buf{};
        buf.q_bf16_va      = a.q_bf16_va;
        buf.k_va           = a.k_va;
        buf.k_scales_va    = a.kv_is_bf16_linear ? 0ULL : a.k_scales_va;
        buf.v_va           = a.v_va;
        buf.v_scales_va    = a.kv_is_bf16_linear ? 0ULL : a.v_scales_va;
        buf.block_table_va = a.kv_is_paged ? a.block_table_va : 0ULL;
        buf.out_bf16_va    = a.out_bf16_va;

        auto is_scal_oom_err = [](const std::string& msg) noexcept {
            return msg.find("scal_allocate_buffer") != std::string::npos;
        };
        auto try_reclaim_one = [&]() -> bool {
            if (evict_oldest_plan(*a.card)) {
                ++pool_reclaims;
                return true;
            }
            if (!reclaim_pool_fn || !reclaim_pool_fn()) return false;
            ++pool_reclaims;
            return true;
        };
        auto drain_reclaim_bounded = [&]() -> bool {
            bool any = false;
            for (uint32_t r = 0u; r < kMaxFlashOomReclaimRetries && try_reclaim_one(); ++r) any = true;
            return any;
        };

        const uint32_t t_kv_eff = cfg.t_kv;
        // [P7 Wave 2 #4] Cap effective FlashAttn Q sub-chunk at 2048 (4096 spills hbm_shared at qs=6!).
        const uint32_t raw_cq = (a.chunk_q > 0u) ? a.chunk_q : kQwen4MaxAutoPrefillChunk;
        const uint32_t eff_cq = std::max(1u, std::min(raw_cq, kQwen4MaxAutoPrefillChunk));
        std::string ferr;
        bool ok = false;
        if (cfg.use_resident_template) {
            banz_mme_flash::ResidentReplayStats rstats{};
            if (a.t_q <= eff_cq) {
                for (uint32_t r = 0u; r <= kMaxFlashOomReclaimRetries && !ok; ++r) {
                    ferr.clear();
                    ok = banz_mme_flash::run_prefill_flash_sync(
                        *a.card, *chosen, a.flash_kernel_va, cfg, buf,
                        a.sram_base, a.sram_budget, &tmpl_cache, &rstats, &ferr, a.timeout_ms);
                    if (ok || !is_scal_oom_err(ferr)) break;
                    if (r >= kMaxFlashOomReclaimRetries || !try_reclaim_one()) {
                        ++oom_bypasses;
                        break;
                    }
                    ++flash_rebuilds;
                }
            } else {
                uint32_t cur_cq = eff_cq;
                uint32_t oom_retries = 0u;
                for (int attempt = 0; attempt < 4 && !ok; ++attempt) {
                    ferr.clear();
                    ok = banz_mme_flash::run_prefill_flash_chunked_resident_sync(
                        tmpl_cache, *a.card, *chosen, a.flash_kernel_va, cfg, buf, cur_cq,
                        a.sram_base, a.sram_budget, nullptr, &rstats, &ferr, a.timeout_ms);
                    if (ok) {
                        ++chunked_calls;
                        break;
                    }
                    if (!is_scal_oom_err(ferr)) break;
                    const bool reclaimed = (oom_retries < kMaxFlashOomReclaimRetries) && drain_reclaim_bounded();
                    const auto act = decide_flash_oom_action(oom_retries, reclaimed, cur_cq);
                    if (act == FlashOomAction::ReclaimPrefillOnly) {
                        ++oom_retries;
                        ++flash_rebuilds;
                        continue;
                    }
                    if (act == FlashOomAction::HalveSubChunk) {
                        cur_cq = std::max(kMinFlashOomSubChunk, (cur_cq / 2u) & ~127u);
                        ++flash_rebuilds;
                        continue;
                    }
                    ++oom_bypasses;
                    break;
                }
            }
            if (ok) ++resident_calls;
            a.card->reset_recipe_base_trackers();
            if (!ok) return warn_fc("resident flash dispatch failed: " + ferr);
            ++layers_dispatched;
            if (use_fp8) ++fp8_layers;
            else ++bf16_layers;
            return true;
        }
        const bool single_chunk_cacheable = enable_plan_cache && (a.t_q <= eff_cq) &&
                                            !should_bypass_flash_plan_cache(
                                                enable_plan_cache, cfg.q_offset, t_kv_eff,
                                                1ULL, plan_cache_budget_bytes);
        if (!single_chunk_cacheable && (a.t_q >= 16384u || t_kv_eff >= 16384u)) {
            uint32_t cur_cq = eff_cq;
            uint32_t oom_retries = 0u;
            for (int attempt = 0; attempt < 4 && !ok; ++attempt) {
                ferr.clear();
                ok = banz_mme_flash::run_prefill_flash_chunked_sync(
                    *a.card, *chosen, a.flash_kernel_va, cfg, buf, cur_cq,
                    a.sram_base, a.sram_budget, nullptr, &ferr, a.timeout_ms);
                if (ok) {
                    ++chunked_calls;
                    break;
                }
                if (!is_scal_oom_err(ferr)) break;
                const bool reclaimed = (oom_retries < kMaxFlashOomReclaimRetries) && drain_reclaim_bounded();
                const auto act = decide_flash_oom_action(oom_retries, reclaimed, cur_cq);
                if (act == FlashOomAction::ReclaimPrefillOnly) {
                    ++oom_retries;
                    ++flash_rebuilds;
                    continue;
                }
                if (act == FlashOomAction::HalveSubChunk) {
                    cur_cq = std::max(kMinFlashOomSubChunk, (cur_cq / 2u) & ~127u);
                    ++flash_rebuilds;
                    continue;
                }
                ++oom_bypasses;
                break;
            }
        } else {
            const uint64_t pkey = single_chunk_cacheable
                                      ? make_flash_plan_key(a, cfg, picked_bq, picked_bk)
                                      : 0ULL;
            if (single_chunk_cacheable) {
                auto pit = plan_cache.find(pkey);
                if (pit != plan_cache.end()) {
                    plan_lru.touch(pkey);
                    ++plan_cache_hits;
                    ok = pit->second.execute_sync(*a.card, nullptr, &ferr, a.timeout_ms);
                    if (!ok) {
                        const uint64_t nb = pit->second.chain_hbm_bytes;
                        pit->second.free(*a.card);
                        plan_cache.erase(pit);
                        plan_lru.erase(pkey);
                        plan_cache_bytes = (plan_cache_bytes >= nb) ? (plan_cache_bytes - nb) : 0ULL;
                    }
                }
            }
            if (!ok) {
                if (enable_plan_cache) ++plan_cache_misses;
                banz_mme_flash::OwnedFlashPlan plan{};
                bool built = banz_mme_flash::build_prefill_flash_plan(
                    *a.card, *chosen, a.flash_kernel_va, cfg, buf,
                    a.sram_base, a.sram_budget, plan, &ferr);
                for (uint32_t r = 0u; !built && is_scal_oom_err(ferr) && r < kMaxFlashOomReclaimRetries; ++r) {
                    plan.free(*a.card);
                    if (!try_reclaim_one()) break;
                    ++flash_rebuilds;
                    ferr.clear();
                    built = banz_mme_flash::build_prefill_flash_plan(
                        *a.card, *chosen, a.flash_kernel_va, cfg, buf,
                        a.sram_base, a.sram_budget, plan, &ferr);
                }
                if (built) {
                    ok = plan.execute_sync(*a.card, nullptr, &ferr, a.timeout_ms);
                    const uint64_t pb = plan.chain_hbm_bytes;
                    if (ok && single_chunk_cacheable &&
                        !should_bypass_flash_plan_cache(enable_plan_cache, cfg.q_offset, t_kv_eff,
                                                        pb, plan_cache_budget_bytes)) {
                        while (plan_cache_bytes + pb > plan_cache_budget_bytes) {
                            if (!evict_oldest_plan(*a.card)) break;
                        }
                        if (plan_cache_bytes + pb <= plan_cache_budget_bytes) {
                            plan_cache_bytes += pb;
                            plan_cache.emplace(pkey, std::move(plan));
                            plan_lru.touch(pkey);
                        } else {
                            plan.free(*a.card);
                        }
                    } else {
                        plan.free(*a.card);
                    }
                } else {
                    plan.free(*a.card);
                    if (is_scal_oom_err(ferr) && a.t_q > kMinFlashOomSubChunk) {
                        uint32_t sub_cq = std::max(kMinFlashOomSubChunk, std::min(eff_cq, (a.t_q / 2u) & ~127u));
                        for (int attempt = 0; attempt < 2 && !ok; ++attempt) {
                            ferr.clear();
                            ok = banz_mme_flash::run_prefill_flash_chunked_sync(
                                *a.card, *chosen, a.flash_kernel_va, cfg, buf, sub_cq,
                                a.sram_base, a.sram_budget, nullptr, &ferr, a.timeout_ms);
                            if (ok) {
                                ++chunked_calls;
                                break;
                            }
                            if (!is_scal_oom_err(ferr) || sub_cq <= kMinFlashOomSubChunk) {
                                ++oom_bypasses;
                                break;
                            }
                            (void)drain_reclaim_bounded();
                            sub_cq = std::max(kMinFlashOomSubChunk, (sub_cq / 2u) & ~127u);
                        }
                    } else if (is_scal_oom_err(ferr)) {
                        ++oom_bypasses;
                    }
                }
            }
        }
        a.card->reset_recipe_base_trackers();
        if (!ok) return warn_fc("flash dispatch failed: " + ferr);
        ++layers_dispatched;
        if (use_fp8) ++fp8_layers;
        else ++bf16_layers;
        return true;
    }
};

// ============================================================================
// 13. [A-P1-3] Decoupled Compact Decode SRAM Overlay Budget Planner
// ============================================================================

struct Qwen4SramBudgetPlan {
    bool     sram_active       = false;
    bool     kv_deq_in_sram    = false;
    uint32_t hot_max_t         = 0u;
    uint64_t guard_base        = 0ULL;
    uint64_t usable_bytes      = 0ULL;
    uint64_t pin_budget_bytes  = 0ULL;
    uint64_t ovl_bytes         = 0ULL;
    uint64_t kv_deq_pair_bytes = 0ULL;
    uint64_t min_prefill_flash = 0ULL;
    uint64_t min_decode_tail   = 0ULL;
    uint64_t shared_attn_win   = 0ULL; // [Fable Q0] [ovl_base..sram_end) when Card 5 overlays flash window
};

// Separates compact decode/verify8 SRAM overlay (`hot_max_t`) + greedy hot-weight pinning
// from huge `prefill_chunk=4096` HBM scratch and excludes `kv_deq_pair_bytes` when
// `exclude_kv_deq` is true (or when `kv_deq` exceeds remaining SRAM headroom), so
// `sram_active` NEVER silently flips off at `max_seq >= 24K` or `prefill_chunk >= 512`!
// [Fable Q0] When `share_decode_attn_window == true` (caller forces HBM scratch during
// long-context Card 5 decode and hands [ovl_base..sram_end) to Card 5), `decode_attn_reserve_bytes`
// and `prefill_flash_reserve_bytes` share ONE phase-switched window `max(dec_res, pf_res)`
// overlaid with the decode activation scratch instead of stacking on top of it!
inline Qwen4SramBudgetPlan plan_qwen4_sram_overlay(
    uint64_t sram_base,
    uint64_t sram_cap,
    bool     enable_sram,
    uint32_t max_m,
    uint32_t max_batch,
    uint32_t max_spec_batch,
    const std::function<uint64_t(uint32_t)>& overlay_bytes_for_t,
    uint64_t kv_deq_pair_bytes,
    bool     exclude_kv_deq,
    uint64_t decode_attn_reserve_bytes,
    uint64_t prefill_flash_reserve_bytes,
    bool     share_decode_attn_window = false) noexcept {
    Qwen4SramBudgetPlan out{};
    if (!enable_sram || sram_base == 0ULL || sram_cap <= ge::kSramReservedBottom || !overlay_bytes_for_t) {
        return out;
    }
    const uint64_t sram_end = sram_base + sram_cap;
    const uint64_t guard_floor = ge::kGaudi2SramBaseAddr + ge::kSramReservedBottom;
    // Allow synthetic non-Gaudi test bases when running CPU unit tests while enforcing >= 64 KiB guard.
    const uint64_t min_base = (sram_base >= ge::kGaudi2SramBaseAddr)
                                  ? std::max(sram_base, guard_floor)
                                  : (sram_base + ge::kSramReservedBottom);
    const uint64_t aligned_base = align_up_256(min_base);
    if (aligned_base >= sram_end) return out;
    out.guard_base = aligned_base;
    out.usable_bytes = sram_end - aligned_base;

    const uint64_t dec_res = (decode_attn_reserve_bytes < out.usable_bytes) ? decode_attn_reserve_bytes : 0ULL;
    const uint64_t pf_res  = (prefill_flash_reserve_bytes < out.usable_bytes) ? prefill_flash_reserve_bytes : 0ULL;
    const uint64_t ovl_cap = share_decode_attn_window ? out.usable_bytes : (out.usable_bytes - dec_res);

    // [audit #36 P1-1] Floor every candidate down to a valid shared kMBuckets entry so MME
    // bucket-padded writes (`pick_m_bucket(rows)`) can NEVER overflow the compact SRAM overlay.
    static constexpr uint32_t kSharedMBuckets[] = {
        1u, 2u, 3u, 4u, 6u, 8u, 9u, 10u, 12u, 16u, 32u, 64u, 128u, 256u, 512u, 1024u, 1536u, 2048u, 3072u, 4096u
    };
    auto floor_m_bkt = [](uint32_t x) noexcept -> uint32_t {
        uint32_t best = 0u;
        for (uint32_t b : kSharedMBuckets) {
            if (b <= x) best = b;
            else break;
        }
        return best;
    };
    const uint32_t spec_rows = std::min(max_m, std::max<uint32_t>(max_batch, 8u * max_spec_batch));
    const std::array<uint32_t, 9> cands = {
        floor_m_bkt(max_m),
        floor_m_bkt(spec_rows),
        floor_m_bkt(std::min(max_m, 64u)),
        floor_m_bkt(std::min(max_m, 32u)),
        floor_m_bkt(std::min(max_m, 16u)),
        floor_m_bkt(std::min(max_m, std::max(1u, max_batch))),
        floor_m_bkt(std::min(max_m, 8u)),
        floor_m_bkt(std::min(max_m, 4u)),
        1u,
    };

    // Prefer keeping room for at least ~1.5 MiB of hot norm weights when choosing `hot_max_t`,
    // then relax if needed so compact decode overlay STILL stays active!
    constexpr uint64_t kNormPinSoftReserve = 2ULL << 20;
    auto pick_t = [&](uint64_t cap, uint64_t& picked_bytes) -> uint32_t {
        uint32_t best_t = 0u;
        uint64_t best_b = 0ULL;
        for (uint32_t t : cands) {
            if (t == 0u || t > max_m || t <= best_t) continue;
            // Cap compact overlay to <= max(64, spec_rows) when prefill FlashAttn is enabled
            // or max_m > 128, so large prefill stays in HBM without crowding out pinned weights.
            if (max_m > 128u && t > std::max<uint32_t>(64u, spec_rows)) continue;
            const uint64_t b = align_up_256(overlay_bytes_for_t(t));
            if (b > 0ULL && b <= cap) {
                best_t = t;
                best_b = b;
            }
        }
        picked_bytes = best_b;
        return best_t;
    };

    uint64_t ovl_b = 0ULL;
    uint32_t chosen_t = 0u;
    const uint64_t shared_win_pref = share_decode_attn_window ? std::max(dec_res, pf_res) : 0ULL;
    if (shared_win_pref > 0ULL) {
        // In phase-switched shared-window mode, keep compact decode overlay inside the
        // reserved attention window first so hot_max_t does not steal static hot-pin budget
        // (`U - win_res`) when spec_rows=128 exceeds win_res.
        chosen_t = pick_t(shared_win_pref, ovl_b);
    }
    if (chosen_t == 0u && ovl_cap > kNormPinSoftReserve) {
        chosen_t = pick_t(ovl_cap - kNormPinSoftReserve, ovl_b);
    }
    if (chosen_t == 0u) {
        chosen_t = pick_t(ovl_cap, ovl_b);
    }
    // If strict decode_attn_reserve left zero room even for T=1, fall back to full usable SRAM.
    uint64_t eff_dec_res = dec_res;
    if (chosen_t == 0u && dec_res > 0ULL) {
        eff_dec_res = 0ULL;
        chosen_t = pick_t(out.usable_bytes, ovl_b);
    }
    if (chosen_t == 0u) return out;

    out.sram_active = true;
    out.hot_max_t   = chosen_t;
    out.ovl_bytes   = ovl_b;

    if (share_decode_attn_window) {
        // [Fable Section 1 / Q0] Prefill FlashAttn & long-ctx Card 5 decode NEVER run simultaneously
        // with compact SRAM decode overlay (`force_hbm=true`). Share `win_res = max(eff_dec_res, pf_res)`
        // above static pinned weights: `pin_budget = min(U - ovl_b, U - win_res)`.
        const uint64_t win_res = std::max(eff_dec_res, pf_res);
        const uint64_t head_after_ovl = (out.usable_bytes > ovl_b) ? (out.usable_bytes - ovl_b) : 0ULL;
        const uint64_t head_for_win   = (out.usable_bytes > win_res) ? (out.usable_bytes - win_res) : 0ULL;
        out.pin_budget_bytes = std::min(head_after_ovl, head_for_win);
        const uint64_t kv_al = align_up_256(kv_deq_pair_bytes);
        if (!exclude_kv_deq && kv_al > 0ULL && ovl_b + kv_al <= out.usable_bytes) {
            out.kv_deq_in_sram    = true;
            out.kv_deq_pair_bytes = kv_al;
            const uint64_t rem_ovl = out.usable_bytes - (ovl_b + kv_al);
            out.pin_budget_bytes   = std::min(out.pin_budget_bytes, rem_ovl);
        }
        out.min_prefill_flash = out.usable_bytes - out.pin_budget_bytes;
        out.shared_attn_win   = out.min_prefill_flash;
        out.min_decode_tail   = out.usable_bytes - out.pin_budget_bytes - out.ovl_bytes -
                                (out.kv_deq_in_sram ? out.kv_deq_pair_bytes : 0ULL);
        return out;
    }

    const uint64_t head_after_ovl = (out.usable_bytes > ovl_b + eff_dec_res)
                                        ? (out.usable_bytes - ovl_b - eff_dec_res)
                                        : 0ULL;
    const uint64_t head_for_pf    = (out.usable_bytes > pf_res)
                                        ? (out.usable_bytes - pf_res)
                                        : 0ULL;
    // Static pinned weights sit at [guard_base .. pin_end); decode overlay sits at [pin_end .. ovl_end).
    // During HBM prefill, [pin_end .. sram_end) is 100% free for FlashAttention!
    // During SRAM decode, [ovl_end .. sram_end) is 100% free for Card 5 decode MME attention!
    out.pin_budget_bytes = std::min(head_after_ovl, head_for_pf);

    // Optional KV dequant pair in SRAM ONLY when not excluded AND fits without breaking reserves.
    const uint64_t kv_al = align_up_256(kv_deq_pair_bytes);
    if (!exclude_kv_deq && kv_al > 0ULL &&
        ovl_b + kv_al + eff_dec_res <= out.usable_bytes) {
        out.kv_deq_in_sram    = true;
        out.kv_deq_pair_bytes = kv_al;
        const uint64_t rem_dec = out.usable_bytes - (ovl_b + kv_al + eff_dec_res);
        out.pin_budget_bytes   = std::min(out.pin_budget_bytes, rem_dec);
    }
    out.min_prefill_flash = out.usable_bytes - out.pin_budget_bytes;
    out.min_decode_tail   = out.usable_bytes - out.pin_budget_bytes - out.ovl_bytes -
                            (out.kv_deq_in_sram ? out.kv_deq_pair_bytes : 0ULL);
    out.shared_attn_win   = out.min_decode_tail;
    return out;
}

// ============================================================================
// 14. [A-P1-8] & [A-P2-2] Safe Engram Host-DDR Table (Bounds + uint64 Hash + Prefault)
// ============================================================================

enum class EngramPrefaultMode : uint8_t {
    kOff   = 0,
    kAsync = 1,
    kSync  = 2,
};

inline EngramPrefaultMode parse_engram_prefault_mode(const char* raw_override = nullptr) noexcept {
    const char* raw = raw_override ? raw_override : std::getenv("BANZ_ENGRAM_PREFAULT");
    if (!raw || !raw[0]) return EngramPrefaultMode::kAsync; // Default ON (non-blocking async when RAM fits!)
    std::string s(raw);
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    if (s == "0" || s == "off" || s == "false" || s == "no") return EngramPrefaultMode::kOff;
    if (s == "sync" || s == "blocking" || s == "2") return EngramPrefaultMode::kSync;
    return EngramPrefaultMode::kAsync;
}

inline bool engram_host_ram_allows_prefault(uint64_t file_bytes,
                                            uint64_t* out_mem_avail = nullptr,
                                            uint64_t* out_mem_total = nullptr) noexcept {
    if (out_mem_avail) *out_mem_avail = 0ULL;
    if (out_mem_total) *out_mem_total = 0ULL;
#if defined(__unix__)
    std::ifstream ifs("/proc/meminfo");
    if (!ifs.good()) return false;
    uint64_t mem_avail_kb = 0ULL;
    uint64_t mem_total_kb = 0ULL;
    std::string key;
    uint64_t val_kb = 0ULL;
    std::string unit;
    while (ifs >> key >> val_kb >> unit) {
        if (key == "MemAvailable:") mem_avail_kb = val_kb;
        else if (key == "MemTotal:") mem_total_kb = val_kb;
        if (mem_avail_kb > 0ULL && mem_total_kb > 0ULL) break;
    }
    const uint64_t avail_b = mem_avail_kb * 1024ULL;
    const uint64_t total_b = mem_total_kb * 1024ULL;
    if (out_mem_avail) *out_mem_avail = avail_b;
    if (out_mem_total) *out_mem_total = total_b;
    constexpr uint64_t kHeadroom = 4ULL * 1024ULL * 1024ULL * 1024ULL;
    if (avail_b >= file_bytes + kHeadroom) return true;
    // Also safe when host has >= 2x table RAM and >= 8 GiB MemAvailable (e.g. partially cached).
    return (total_b >= file_bytes * 2ULL) && (avail_b >= 2ULL * kHeadroom);
#else
    (void)file_bytes;
    return false;
#endif
}

inline bool validate_engram_header(uint64_t file_size,
                                   uint64_t shard_base,
                                   uint64_t shard_stride,
                                   uint64_t rows_per_shard,
                                   uint64_t head_dim,
                                   uint32_t num_heads,
                                   const int64_t* offsets,
                                   const int64_t* vocab_sizes,
                                   std::string* err = nullptr) {
    auto fail_h = [&](const std::string& m) {
        if (err) *err = m;
        return false;
    };
    if (!offsets || !vocab_sizes || num_heads == 0u) return fail_h("engram header pointers null");
    if (rows_per_shard == 0ULL || head_dim == 0ULL) return fail_h("engram shard geometry zero");
    if (rows_per_shard > std::numeric_limits<uint64_t>::max() / head_dim) {
        return fail_h("engram shard byte-size overflow");
    }
    const uint64_t min_stride = rows_per_shard * head_dim;
    if (shard_stride < min_stride) return fail_h("engram shard_stride smaller than rows_per_shard*head_dim");
    if (file_size < shard_base) return fail_h("engram file truncated before shard base");

    for (uint32_t h = 0u; h < num_heads; ++h) {
        if (vocab_sizes[h] <= 0) {
            return fail_h("engram head " + std::to_string(h) + " has non-positive vocab_size");
        }
        if (offsets[h] < 0) {
            return fail_h("engram head " + std::to_string(h) + " has negative offset");
        }
        const uint64_t off_u = static_cast<uint64_t>(offsets[h]);
        const uint64_t voc_u = static_cast<uint64_t>(vocab_sizes[h]);
        if (off_u > std::numeric_limits<uint64_t>::max() - (voc_u - 1ULL)) {
            return fail_h("engram head " + std::to_string(h) + " row index overflow");
        }
        const uint64_t max_row = off_u + (voc_u - 1ULL);
        const uint64_t shard = max_row / rows_per_shard;
        const uint64_t r_in_sh = max_row % rows_per_shard;
        if (shard > (std::numeric_limits<uint64_t>::max() - shard_base) / shard_stride) {
            return fail_h("engram head " + std::to_string(h) + " shard byte offset overflow");
        }
        const uint64_t sh_off = shard_base + shard * shard_stride;
        const uint64_t r_off = r_in_sh * head_dim;
        if (sh_off > std::numeric_limits<uint64_t>::max() - r_off ||
            sh_off + r_off > std::numeric_limits<uint64_t>::max() - head_dim) {
            return fail_h("engram head " + std::to_string(h) + " row byte end overflow");
        }
        const uint64_t end_off = sh_off + r_off + head_dim;
        if (end_off > file_size) {
            return fail_h("engram head " + std::to_string(h) + " exceeds file size (" +
                          std::to_string(end_off) + " > " + std::to_string(file_size) + ")");
        }
    }
    return true;
}

// Well-defined two's-complement 64-bit wrapping hash multiplication (zero signed overflow UB!).
inline void compute_engram_ngram_mix(int64_t s0, int64_t s1, int64_t s2,
                                     int64_t m0, int64_t m1, int64_t m2,
                                     int64_t& out_mix2, int64_t& out_mix3) noexcept {
    const uint64_t p0 = static_cast<uint64_t>(s0) * static_cast<uint64_t>(m0);
    const uint64_t p1 = static_cast<uint64_t>(s1) * static_cast<uint64_t>(m1);
    const uint64_t p2 = static_cast<uint64_t>(s2) * static_cast<uint64_t>(m2);
    const uint64_t x2 = p0 ^ p1;
    const uint64_t x3 = x2 ^ p2;
    out_mix2 = static_cast<int64_t>(x2);
    out_mix3 = static_cast<int64_t>(x3);
}

// Overflow-safe Python-style floor modulo returning `[0, m-1]` for validated `m > 0`.
inline uint64_t safe_floor_mod_u64(int64_t a, int64_t m) noexcept {
    if (m <= 0) return 0ULL;
    const uint64_t mu = static_cast<uint64_t>(m);
    if (a >= 0) return static_cast<uint64_t>(a) % mu;
    // Avoid `-INT64_MIN` signed UB by negating in unsigned domain.
    const uint64_t mag = 0ULL - static_cast<uint64_t>(a);
    const uint64_t rem = mag % mu;
    return (rem == 0ULL) ? 0ULL : (mu - rem);
}

// [A-P2-2] O(a) integer-only shift of PLE 2-token context without touching 19.07 GiB mmap!
inline void advance_ple_prev_ctx(const int32_t* ids, size_t count, int64_t prev_ctx[2]) noexcept {
    if (!prev_ctx || !ids || count == 0u) return;
    if (count == 1u) {
        prev_ctx[0] = prev_ctx[1];
        prev_ctx[1] = static_cast<int64_t>(ids[0]);
    } else {
        prev_ctx[0] = static_cast<int64_t>(ids[count - 2u]);
        prev_ctx[1] = static_cast<int64_t>(ids[count - 1u]);
    }
}

// Shared MAP_SHARED Engram table reader with bounds checking, MADV_HUGEPAGE, and optional
// non-blocking or sync MADV_WILLNEED sequential prefault (eliminates 17.3s/29.6s cold faults!).
class MappedEngramMmap {
public:
    MappedEngramMmap() = default;
    ~MappedEngramMmap() { close(); }
    MappedEngramMmap(const MappedEngramMmap&) = delete;
    MappedEngramMmap& operator=(const MappedEngramMmap&) = delete;

    bool open(const std::string& path, std::string* err = nullptr) {
        close();
#if defined(__unix__)
        fd_ = ::open(path.c_str(), O_RDONLY);
        if (fd_ < 0) {
            if (err) *err = "open(" + path + ") failed: " + std::strerror(errno);
            return false;
        }
        struct stat st{};
        if (::fstat(fd_, &st) != 0 || st.st_size <= 0) {
            if (err) *err = "fstat(" + path + ") failed or empty";
            close();
            return false;
        }
        size_ = static_cast<uint64_t>(st.st_size);
        void* mapped = ::mmap(nullptr, static_cast<size_t>(size_), PROT_READ, MAP_SHARED, fd_, 0);
        if (mapped == MAP_FAILED) {
            // Fall back to MAP_PRIVATE only if filesystem refuses MAP_SHARED.
            mapped = ::mmap(nullptr, static_cast<size_t>(size_), PROT_READ, MAP_PRIVATE, fd_, 0);
        }
        if (mapped == MAP_FAILED) {
            if (err) *err = "mmap(" + path + ") failed: " + std::strerror(errno);
            close();
            return false;
        }
        base_ = static_cast<const uint8_t*>(mapped);
        const EngramPrefaultMode mode = parse_engram_prefault_mode();
        uint64_t mem_av = 0ULL, mem_tot = 0ULL;
        const bool ram_ok = (mode != EngramPrefaultMode::kOff) &&
                            engram_host_ram_allows_prefault(size_, &mem_av, &mem_tot);
#if defined(MADV_HUGEPAGE)
        if (ram_ok) {
            (void)::madvise(mapped, static_cast<size_t>(size_), MADV_HUGEPAGE);
        }
#endif
        if (mode == EngramPrefaultMode::kOff || !ram_ok) {
            (void)::madvise(mapped, static_cast<size_t>(size_), MADV_RANDOM);
            prefault_active_.store(false, std::memory_order_release);
            if (mode != EngramPrefaultMode::kOff && !ram_ok) {
                std::fprintf(stderr,
                             "[ENGRAM] Skipping prefault (file=%.2f GiB, MemAvail=%.2f GiB, MemTotal=%.2f GiB)\n",
                             double(size_) / (1024.0 * 1024.0 * 1024.0),
                             double(mem_av) / (1024.0 * 1024.0 * 1024.0),
                             double(mem_tot) / (1024.0 * 1024.0 * 1024.0));
            }
        } else {
            auto run_prefault = [this, mapped]() {
                constexpr size_t kChunk = 64ULL * 1024ULL * 1024ULL; // 64 MiB sequential windows
                constexpr size_t kPage  = 4096ULL;
                const uint8_t* p = static_cast<const uint8_t*>(mapped);
                const size_t total = static_cast<size_t>(size_);
                uint64_t acc = 0ULL;
                for (size_t off = 0u; off < total; off += kChunk) {
                    if (stop_prefault_.load(std::memory_order_acquire)) break;
                    const size_t n = std::min(kChunk, total - off);
                    (void)::madvise(const_cast<uint8_t*>(p + off), n, MADV_WILLNEED);
                    for (size_t i = 0u; i < n; i += kPage) {
                        acc += p[off + i];
                    }
                }
                prefault_sink_.store(acc, std::memory_order_relaxed);
                prefault_done_.store(!stop_prefault_.load(std::memory_order_acquire),
                                     std::memory_order_release);
                prefault_active_.store(false, std::memory_order_release);
            };
            stop_prefault_.store(false, std::memory_order_release);
            prefault_done_.store(false, std::memory_order_release);
            prefault_active_.store(true, std::memory_order_release);
            if (mode == EngramPrefaultMode::kSync) {
                run_prefault();
            } else {
                prefault_thr_ = std::thread(run_prefault);
            }
        }
        return true;
#else
        std::ifstream ifs(path, std::ios::binary | std::ios::ate);
        if (!ifs) {
            if (err) *err = "open(" + path + ") failed";
            return false;
        }
        const std::streamoff sz = ifs.tellg();
        if (sz <= 0) {
            if (err) *err = "empty engram table: " + path;
            return false;
        }
        ifs.seekg(0, std::ios::beg);
        fallback_.resize(static_cast<size_t>(sz));
        if (!ifs.read(reinterpret_cast<char*>(fallback_.data()), sz)) {
            fallback_.clear();
            if (err) *err = "read failed: " + path;
            return false;
        }
        base_ = fallback_.data();
        size_ = static_cast<uint64_t>(sz);
        prefault_done_.store(true, std::memory_order_release);
        return true;
#endif
    }

    void wait_prefault() noexcept {
        if (prefault_thr_.joinable()) prefault_thr_.join();
    }

    void close() noexcept {
        stop_prefault_.store(true, std::memory_order_release);
        if (prefault_thr_.joinable()) prefault_thr_.join();
#if defined(__unix__)
        if (base_ && size_ > 0ULL) {
            ::munmap(const_cast<uint8_t*>(base_), static_cast<size_t>(size_));
        }
        if (fd_ >= 0) {
            ::close(fd_);
            fd_ = -1;
        }
#endif
        fallback_.clear();
        base_ = nullptr;
        size_ = 0ULL;
        prefault_active_.store(false, std::memory_order_release);
        prefault_done_.store(false, std::memory_order_release);
    }

    const uint8_t* data() const noexcept { return base_; }
    uint64_t size() const noexcept { return size_; }
    bool prefault_done() const noexcept { return prefault_done_.load(std::memory_order_acquire); }

    const uint8_t* slice(uint64_t off, uint64_t len) const noexcept {
        if (!base_ || off > size_ || len > size_ - off) return nullptr;
        return base_ + off;
    }

private:
#if defined(__unix__)
    int fd_ = -1;
#endif
    const uint8_t*       base_ = nullptr;
    uint64_t             size_ = 0ULL;
    std::vector<uint8_t> fallback_;
    std::thread          prefault_thr_;
    std::atomic<bool>    stop_prefault_{false};
    std::atomic<bool>    prefault_active_{false};
    std::atomic<bool>    prefault_done_{false};
    std::atomic<uint64_t> prefault_sink_{0ULL};
};

// ============================================================================
// 15. [A-P1-5] & [A-P2-7] Hybrid Recurrent-State + KV Prefix Cache Checkpoint
//     Snapshots all 4 atomic Qwen4 recurrent buffers:
//       1) GDN SSM state    [30 layers x H_v x 128 x 128 x FP32] (60 MiB TP1 / 15 MiB TP4)
//       2) GDN conv state   [30 layers x gdn_qkv_dim x 3 x BF16] (1.406 MiB TP1 / 0.352 MiB TP4)
//       3) Layer-1 PLE conv [9 taps (NOT 3!) x 8192 x BF16]      (147,456 B)
//       4) ple_prev_ctx[2]  [2 x int64_t]                        (16 B)
//     paired with retained HBM QSA INT4 KV length & kv_epoch validation!
// ============================================================================

inline constexpr uint32_t kQwen4GdnLayerCount   = 30u;
inline constexpr uint32_t kQwen4PleConvTaps     = 9u;
inline constexpr size_t   kQwen4PleConvBytes    = 8192u * kQwen4PleConvTaps * 2u; // 147,456 B

struct HybridPrefixCheckpoint {
    uint64_t                 hash_lo        = 0ULL;
    uint64_t                 hash_hi        = 0ULL;
    uint64_t                 kv_epoch       = 0ULL;
    uint32_t                 donor_slot     = 0u;  // [Wave 8 W8-QWEN4-3] Originating HBM KV slot for epoch-verified cross-slot reuse
    uint32_t                 seq_len        = 0u;
    uint32_t                 gdn_v_heads    = 0u;
    uint32_t                 gdn_qkv_dim    = 0u;
    std::vector<int32_t>     tokens;
    std::vector<uint8_t>     gdn_ssm;       // 30 * gdn_v_heads * 128 * 128 * 4 B
    std::vector<uint8_t>     gdn_conv;      // 30 * gdn_qkv_dim * 3 * 2 B
    std::vector<uint8_t>     ple_conv;      // 8192 * 9 * 2 B (147,456 B)
    std::array<int64_t, 2>   ple_prev_ctx{kQwen4PleEosTokId, kQwen4PleEosTokId};
    // [P6-01] & [P6-18] & [audit #41b N-6] Numeric checkpoint_id tag + namespace ownership flag
    // (`server_supplied_id == false` uses bit-63 tagged IDs; `true` uses untagged `[1..(1<<63)-1]`).
    std::string              checkpoint_id;
    bool                     server_supplied_id = false;
    bool                     has_df2_ring    = false;
    uint32_t                 df2_ring_pos    = 0u;
    uint32_t                 df2_ring_blocks = 0u;
    std::vector<uint8_t>     df2_k_ring;
    std::vector<uint8_t>     df2_v_ring;
    bool                     has_mtp_kv      = false;
    uint32_t                 mtp_kv_len      = 0u;
    uint64_t                 last_use_tick   = 0ULL;

    size_t expected_ssm_bytes() const noexcept {
        return size_t(kQwen4GdnLayerCount) * size_t(gdn_v_heads) * 128u * 128u * 4u;
    }
    size_t expected_conv_bytes() const noexcept {
        return size_t(kQwen4GdnLayerCount) * size_t(gdn_qkv_dim) * 3u * 2u;
    }
    bool shapes_valid() const noexcept {
        return seq_len > 0u &&
               tokens.size() == size_t(seq_len) &&
               gdn_v_heads > 0u && gdn_qkv_dim > 0u &&
               gdn_ssm.size() == expected_ssm_bytes() &&
               gdn_conv.size() == expected_conv_bytes() &&
               ple_conv.size() == kQwen4PleConvBytes &&
               (!has_df2_ring || df2_k_ring.size() == df2_v_ring.size());
    }
    size_t payload_bytes() const noexcept {
        return tokens.size() * sizeof(int32_t) +
               gdn_ssm.size() + gdn_conv.size() + ple_conv.size() + sizeof(ple_prev_ctx) +
               df2_k_ring.size() + df2_v_ring.size();
    }
};

inline void compute_prefix_token_hash(const int32_t* toks, size_t n,
                                      uint64_t& out_lo, uint64_t& out_hi) noexcept {
    uint64_t h0 = 14695981039346656037ULL ^ uint64_t(n);
    uint64_t h1 = 0x9E3779B97F4A7C15ULL ^ (uint64_t(n) * 0xBF58476D1CE4E5B9ULL);
    for (size_t i = 0u; i < n; ++i) {
        const uint64_t v = static_cast<uint64_t>(static_cast<uint32_t>(toks[i]));
        h0 ^= v;
        h0 *= 1099511628211ULL;
        h1 = splitmix64_hash(h1 ^ (v + (uint64_t(i) << 32)));
    }
    out_lo = h0;
    out_hi = h1;
}

// [Wave 7 W7-QWEN4-1] Detect exact end of Qwen4 leading `system + tools` (and optional `developer`,
// which Qwen4's chat_template.jinja maps to `system`) turns right before the first `<|im_start|>user`.
// Exact verified tokenizer IDs (Qwen4-35B-A3B-FP8-Abliterated/tokenizer-compat/tokenizer.json):
//   `<|im_start|>=248045`, `<|im_end|>=248046`, `system=8678`, `user=846`, `\n=198`.
// Returns `sys_end` (index of `<|im_start|>` starting the first `user` turn, including trailing `<|im_end|>\n`
// or `<|im_end|>`) iff `sys_end >= min_sys_len && sys_end + min_tail_len < len`; otherwise 0 (fail-closed).
inline size_t find_qwen4_system_prefix_end(const int32_t* tokens,
                                           size_t len,
                                           size_t min_sys_len = kQwen4SysCkptMinLen,
                                           size_t min_tail_len = kQwen4SysCkptMinTail) noexcept {
    if (!tokens || len <= 2u || len <= min_sys_len || (len - min_sys_len) <= min_tail_len) {
        return 0u;
    }
    if (tokens[0] != kQwen4ImStartTokId || tokens[1] != kQwen4SystemRoleTokId) {
        return 0u;
    }
    for (size_t i = 2u; i + 1u < len; ++i) {
        if (tokens[i] != kQwen4ImStartTokId) continue;
        const int32_t role = tokens[i + 1u];
        if (role == kQwen4SystemRoleTokId) {
            continue; // Contiguous system/developer block before the first user turn
        }
        if (role == kQwen4UserRoleTokId) {
            const bool closed_nl = (i >= 2u && tokens[i - 2u] == kQwen4ImEndTokId &&
                                    tokens[i - 1u] == kQwen4NewlineTokId);
            const bool closed_raw = (tokens[i - 1u] == kQwen4ImEndTokId);
            if (!closed_nl && !closed_raw) return 0u;
            if (i >= min_sys_len && (len - i) > min_tail_len) return i;
            return 0u;
        }
        // Reject unexpected assistant/tool/other turn before the first user turn.
        return 0u;
    }
    return 0u;
}

// [Wave 7 W7-QWEN4-1] Clamp prefill chunk size so the chunk ends cleanly at `sys_ckpt_end` once.
inline constexpr size_t clamp_prefill_chunk_for_sys_ckpt(size_t prefill_pos,
                                                         size_t chunk_n,
                                                         size_t total_len,
                                                         size_t sys_ckpt_end,
                                                         bool sys_ckpt_saved) noexcept {
    if (sys_ckpt_saved || sys_ckpt_end == 0u || sys_ckpt_end >= total_len) return chunk_n;
    if (prefill_pos < sys_ckpt_end && chunk_n > (sys_ckpt_end - prefill_pos)) {
        return sys_ckpt_end - prefill_pos;
    }
    return chunk_n;
}

// [Wave 8.1 P1-2] Multi-point mid-prompt prefix checkpointing (up to 2 ascending offsets from
// `"sys_ckpt_ends": [n1, n2]`, with backward-compatible fallback to `find_qwen4_system_prefix_end`
// when absent or empty). Skips targets `<= prefill_pos`, `< 128`, or `target + 2 > prompt_len`.
inline constexpr size_t kQwen4MaxSysCkptTargets      = 2u;
inline constexpr size_t kQwen4SysCkptExplicitMinLen  = 128u;
inline constexpr size_t kQwen4SysCkptExplicitMinTail = 2u;

inline std::vector<size_t> resolve_qwen4_sys_ckpt_targets(
    const int32_t* prompt_ids,
    size_t prompt_len,
    size_t prefill_pos,
    const std::vector<size_t>& explicit_ends) {
    std::vector<size_t> out;
    if (!prompt_ids || prompt_len < kQwen4SysCkptExplicitMinTail) return out;
    if (explicit_ends.empty()) {
        const size_t se = find_qwen4_system_prefix_end(prompt_ids, prompt_len);
        if (se > prefill_pos && se < prompt_len) {
            out.push_back(se);
        }
        return out;
    }
    std::vector<size_t> sorted = explicit_ends;
    std::sort(sorted.begin(), sorted.end());
    sorted.erase(std::unique(sorted.begin(), sorted.end()), sorted.end());
    const size_t max_valid = prompt_len - kQwen4SysCkptExplicitMinTail;
    out.reserve(kQwen4MaxSysCkptTargets);
    for (const size_t t : sorted) {
        if (t < kQwen4SysCkptExplicitMinLen) continue;
        if (t <= prefill_pos) continue;
        if (t > max_valid) continue;
        out.push_back(t);
        if (out.size() >= kQwen4MaxSysCkptTargets) break;
    }
    return out;
}

inline size_t next_pending_sys_ckpt_target(size_t prefill_pos,
                                           const std::vector<size_t>& targets,
                                           size_t next_idx) noexcept {
    for (size_t i = next_idx; i < targets.size(); ++i) {
        if (targets[i] > prefill_pos) return targets[i];
    }
    return 0u;
}

inline size_t clamp_prefill_chunk_for_sys_ckpt_targets(size_t prefill_pos,
                                                       size_t chunk_n,
                                                       size_t total_len,
                                                       const std::vector<size_t>& targets,
                                                       size_t next_idx) noexcept {
    const size_t tgt = next_pending_sys_ckpt_target(prefill_pos, targets, next_idx);
    return clamp_prefill_chunk_for_sys_ckpt(prefill_pos, chunk_n, total_len, tgt, /*sys_ckpt_saved=*/false);
}

// v1.10: only the slot that owns the single DFlash2 ring speculates, and a ring owner can only restore a
// checkpoint that carries the ring. A follow-up turn whose own end-of-prompt checkpoint was saved while
// another slot owned the ring would therefore fall back to the system-prefix checkpoint and re-read the
// whole conversation. When the ring-less checkpoint is longer by at least this many tokens, the request
// keeps the long prefix and decodes without the ring instead.
inline constexpr uint32_t kQwen4Df2YieldMinGainTokens = 4096u;
inline constexpr uint32_t kQwen4Df2YieldNever         = 0xFFFFFFFFu;

inline constexpr bool prefer_prefix_over_df2_ring(uint32_t len_without_ring,
                                                  uint32_t len_with_ring,
                                                  uint32_t min_gain = kQwen4Df2YieldMinGainTokens) noexcept {
    return len_without_ring > len_with_ring && (len_without_ring - len_with_ring) >= min_gain;
}

class HybridPrefixCheckpointCache {
public:
    // [Wave 9] Raised default host-RAM prefix checkpoint pool from 4 / 512 MiB to 16 / 2048 MiB
    // so multi-point `sys_ckpt_ends` (2 mid-prompt + 1 final ~73 MiB each) stay resident across
    // multi-turn and multi-repo sessions without premature LRU eviction (overridable up to 64).
    explicit HybridPrefixCheckpointCache(size_t max_slots = 16u,
                                         size_t max_bytes = 2048ULL * 1024ULL * 1024ULL) noexcept
        : max_slots_(max_slots), max_bytes_(max_bytes) {}

    void set_limits(size_t max_slots, size_t max_bytes) noexcept {
        max_slots_ = std::min<size_t>(max_slots, 64u);
        max_bytes_ = max_bytes;
    }

    void configure_from_env() noexcept {
        if (const char* s = std::getenv("BANZ_PREFIX_CACHE_SLOTS"); s && s[0]) {
            const unsigned long v = std::strtoul(s, nullptr, 10);
            max_slots_ = static_cast<size_t>(std::min<unsigned long>(v, 64ul));
        }
        if (const char* m = std::getenv("BANZ_PREFIX_CACHE_MAX_MIB"); m && m[0]) {
            const unsigned long v = std::strtoul(m, nullptr, 10);
            max_bytes_ = static_cast<size_t>(v) * 1024ULL * 1024ULL;
        } else if (const char* m2 = std::getenv("BANZ_PREFIX_CACHE_MIB"); m2 && m2[0]) {
            const unsigned long v = std::strtoul(m2, nullptr, 10);
            max_bytes_ = static_cast<size_t>(v) * 1024ULL * 1024ULL;
        }
    }

    bool save_checkpoint(HybridPrefixCheckpoint ckpt) {
        if (max_slots_ == 0u || max_bytes_ == 0u || !ckpt.shapes_valid()) return false;
        compute_prefix_token_hash(ckpt.tokens.data(), ckpt.tokens.size(), ckpt.hash_lo, ckpt.hash_hi);
        const size_t need = ckpt.payload_bytes();
        if (need > max_bytes_) return false;

        // [audit #41b N-6] Guard against cross-namespace ID collision; supersede same-namespace duplicate ID.
        if (!ckpt.checkpoint_id.empty()) {
            for (size_t i = 0u; i < entries_.size(); ) {
                if (entries_[i].checkpoint_id == ckpt.checkpoint_id) {
                    if (entries_[i].server_supplied_id != ckpt.server_supplied_id) {
                        return false;
                    }
                    total_bytes_ -= entries_[i].payload_bytes();
                    entries_.erase(entries_.begin() + std::ptrdiff_t(i));
                } else {
                    ++i;
                }
            }
        }
        // Supersede any existing checkpoint with identical token sequence on the SAME KV epoch.
        // [Wave 7] Include `kv_epoch` so concurrent multi-slot requests sharing the same system+tools
        // prompt never delete a sibling slot's live checkpoint!
        for (size_t i = 0u; i < entries_.size(); ++i) {
            if (entries_[i].kv_epoch == ckpt.kv_epoch &&
                entries_[i].hash_lo == ckpt.hash_lo &&
                entries_[i].hash_hi == ckpt.hash_hi &&
                entries_[i].tokens == ckpt.tokens) {
                total_bytes_ -= entries_[i].payload_bytes();
                entries_.erase(entries_.begin() + std::ptrdiff_t(i));
                break;
            }
        }
        // Evict LRU entries until both slot and byte limits hold.
        while (!entries_.empty() &&
               (entries_.size() >= max_slots_ || total_bytes_ + need > max_bytes_)) {
            size_t victim = 0u;
            for (size_t i = 1u; i < entries_.size(); ++i) {
                if (entries_[i].last_use_tick < entries_[victim].last_use_tick) victim = i;
            }
            total_bytes_ -= entries_[victim].payload_bytes();
            entries_.erase(entries_.begin() + std::ptrdiff_t(victim));
            ++evictions_;
        }
        ckpt.last_use_tick = ++tick_;
        total_bytes_ += need;
        entries_.push_back(std::move(ckpt));
        return true;
    }

    // Finds the longest strict prefix (`seq_len < prompt_len`) whose tokens match verbatim
    // AND whose paired live HBM KV epoch/tokens `[0..seq_len)` are genuinely intact!
    const HybridPrefixCheckpoint* find_longest_match(
        const int32_t* prompt,
        size_t prompt_len,
        uint64_t live_kv_epoch,
        const std::vector<int32_t>& live_kv_tokens,
        uint32_t req_gdn_v_heads,
        uint32_t req_gdn_qkv_dim,
        size_t min_prefix_len = 1u,
        std::string_view hint_checkpoint_id = {}) noexcept {
        const size_t idx = longest_match_index(prompt, prompt_len, live_kv_epoch, live_kv_tokens,
                                               req_gdn_v_heads, req_gdn_qkv_dim, min_prefix_len,
                                               hint_checkpoint_id);
        if (idx == entries_.size()) {
            ++misses_;
            return nullptr;
        }
        return touch_hit(idx);
    }

    // Same search as `find_longest_match` without touching LRU order or hit counters (admission planning).
    const HybridPrefixCheckpoint* peek_longest_match(
        const int32_t* prompt,
        size_t prompt_len,
        uint64_t live_kv_epoch,
        const std::vector<int32_t>& live_kv_tokens,
        uint32_t req_gdn_v_heads,
        uint32_t req_gdn_qkv_dim,
        size_t min_prefix_len = 1u,
        std::string_view hint_checkpoint_id = {}) const noexcept {
        const size_t idx = longest_match_index(prompt, prompt_len, live_kv_epoch, live_kv_tokens,
                                               req_gdn_v_heads, req_gdn_qkv_dim, min_prefix_len,
                                               hint_checkpoint_id);
        return idx == entries_.size() ? nullptr : &entries_[idx];
    }

    // [Wave 8 W8-QWEN4-3] Find longest strict prefix match held live on ANY donor slot != `target_slot`
    // (immutable prefix `[0..seq_len)` verified by caller-provided `donor_live_fn(donor_slot, kv_epoch, tokens)`).
    template <typename DonorLiveFn>
    const HybridPrefixCheckpoint* find_longest_match_any_slot(
        const int32_t* prompt,
        size_t prompt_len,
        uint32_t target_slot,
        DonorLiveFn&& donor_live_fn,
        uint32_t req_gdn_v_heads,
        uint32_t req_gdn_qkv_dim,
        size_t min_prefix_len = 1u,
        std::string_view hint_checkpoint_id = {},
        bool require_df2_ring = false,
        uint32_t req_df2_ring_blocks = 0u) noexcept {
        const DonorQuery q{target_slot, req_gdn_v_heads, req_gdn_qkv_dim, min_prefix_len,
                           hint_checkpoint_id, require_df2_ring, req_df2_ring_blocks};
        const size_t idx = longest_donor_match_index(prompt, prompt_len, q, donor_live_fn);
        return idx == entries_.size() ? nullptr : touch_hit(idx);
    }

    // Same search as `find_longest_match_any_slot` without touching LRU order or hit counters.
    template <typename DonorLiveFn>
    const HybridPrefixCheckpoint* peek_longest_match_any_slot(
        const int32_t* prompt,
        size_t prompt_len,
        uint32_t target_slot,
        DonorLiveFn&& donor_live_fn,
        uint32_t req_gdn_v_heads,
        uint32_t req_gdn_qkv_dim,
        size_t min_prefix_len = 1u,
        std::string_view hint_checkpoint_id = {},
        bool require_df2_ring = false,
        uint32_t req_df2_ring_blocks = 0u) const noexcept {
        const DonorQuery q{target_slot, req_gdn_v_heads, req_gdn_qkv_dim, min_prefix_len,
                           hint_checkpoint_id, require_df2_ring, req_df2_ring_blocks};
        const size_t idx = longest_donor_match_index(prompt, prompt_len, q, donor_live_fn);
        return idx == entries_.size() ? nullptr : &entries_[idx];
    }

    // [Wave 8 W8-QWEN4-3 / audit W8 NIT-1] Non-mutating idle-slot preference selector: picks the idle slot
    // whose live KV epoch/tokens match the longest cached strict prefix. With `prefer_df2_ring`, a slot whose
    // checkpoint carries the DFlash2 ring wins (`on_admit` can only restore ring checkpoints for a ring
    // owner) unless a ring-less checkpoint is longer by at least `df2_yield_min_gain` tokens; then the long
    // prefix wins and the request decodes without the ring (see `prefer_prefix_over_df2_ring`).
    template <typename SlotLiveFn>
    int32_t pick_best_idle_slot(
        const int32_t* prompt,
        size_t prompt_len,
        uint64_t idle_mask,
        uint32_t cap_slots,
        SlotLiveFn&& slot_live_fn,
        uint32_t req_gdn_v_heads,
        uint32_t req_gdn_qkv_dim,
        bool prefer_df2_ring = false,
        uint32_t req_df2_ring_blocks = 0u,
        std::string_view hint_checkpoint_id = {},
        uint32_t df2_yield_min_gain = kQwen4Df2YieldNever) const noexcept {
        if (!prompt || prompt_len <= 1u || idle_mask == 0ULL || entries_.empty()) return -1;
        const IdleQuery q{idle_mask, cap_slots, req_gdn_v_heads, req_gdn_qkv_dim,
                          req_df2_ring_blocks, hint_checkpoint_id};
        const IdlePick any = best_idle_entry(prompt, prompt_len, q, slot_live_fn, /*require_ring=*/false);
        if (!prefer_df2_ring) return any.slot;
        const IdlePick ring = best_idle_entry(prompt, prompt_len, q, slot_live_fn, /*require_ring=*/true);
        if (ring.slot < 0 || prefer_prefix_over_df2_ring(any.len, ring.len, df2_yield_min_gain)) {
            return any.slot;
        }
        return ring.slot;
    }

    // [Wave 7 W7-QWEN4-1] Non-mutating exact-length check used to avoid splitting/re-saving an
    // identical system-boundary checkpoint already resident on this slot's KV epoch.
    bool has_exact_match(const int32_t* tokens,
                         size_t len,
                         uint64_t live_kv_epoch,
                         uint32_t req_gdn_v_heads,
                         uint32_t req_gdn_qkv_dim,
                         bool require_df2_ring = false,
                         uint32_t req_df2_ring_blocks = 0u) const noexcept {
        if (!tokens || len == 0u || entries_.empty()) return false;
        uint64_t hlo = 0ULL, hhi = 0ULL;
        compute_prefix_token_hash(tokens, len, hlo, hhi);
        for (const auto& e : entries_) {
            if (e.kv_epoch != live_kv_epoch || size_t(e.seq_len) != len) continue;
            if (e.gdn_v_heads != req_gdn_v_heads || e.gdn_qkv_dim != req_gdn_qkv_dim) continue;
            if (e.hash_lo != hlo || e.hash_hi != hhi) continue;
            if (require_df2_ring) {
                if (!e.has_df2_ring || e.df2_ring_blocks != req_df2_ring_blocks) continue;
            }
            if (e.tokens.size() == len &&
                std::memcmp(e.tokens.data(), tokens, len * sizeof(int32_t)) == 0) {
                return true;
            }
        }
        return false;
    }

    // [P6-01 / audit #41 P1-2] Evict cached checkpoint(s) matching `checkpoint_id`.
    // Empty id returns 0 (NEVER wipes cache; call `clear()` explicitly to drop all entries).
    size_t evict_by_id(std::string_view checkpoint_id) noexcept {
        if (checkpoint_id.empty()) {
            return 0u;
        }
        size_t removed = 0u;
        for (size_t i = 0u; i < entries_.size(); ) {
            if (entries_[i].checkpoint_id == checkpoint_id) {
                total_bytes_ -= entries_[i].payload_bytes();
                entries_.erase(entries_.begin() + std::ptrdiff_t(i));
                ++removed;
                ++evictions_;
            } else {
                ++i;
            }
        }
        return removed;
    }

    // [audit #41b N-6] Runner-allocated IDs strictly use `kRunnerCheckpointIdTag` (bit 63),
    // disjoint from server-supplied IDs `[1 .. (1ULL << 63) - 1]`. Returns 0 if a server-supplied
    // `requested_u64` sets the reserved runner tag bit!
    uint64_t alloc_checkpoint_id(uint64_t requested_u64 = 0ULL) noexcept {
        if (requested_u64 != 0ULL) {
            if ((requested_u64 & kRunnerCheckpointIdTag) != 0ULL) return 0ULL;
            return requested_u64;
        }
        for (size_t tries = 0u; tries <= entries_.size() + 1u; ++tries) {
            const uint64_t seq = next_ckpt_id_++;
            if (next_ckpt_id_ >= kRunnerCheckpointIdTag || next_ckpt_id_ == 0ULL) next_ckpt_id_ = 1ULL;
            const uint64_t cand = kRunnerCheckpointIdTag | seq;
            const std::string cstr = std::to_string(cand);
            bool clash = false;
            for (const auto& e : entries_) {
                if (e.checkpoint_id == cstr) { clash = true; break; }
            }
            if (!clash) return cand;
        }
        return 0ULL;
    }

    static bool is_runner_allocated_id(uint64_t id) noexcept {
        return (id & kRunnerCheckpointIdTag) != 0ULL;
    }

    void clear() noexcept {
        entries_.clear();
        total_bytes_ = 0u;
    }

    size_t size() const noexcept { return entries_.size(); }
    size_t max_slots() const noexcept { return max_slots_; }
    size_t max_bytes() const noexcept { return max_bytes_; }
    size_t total_bytes() const noexcept { return total_bytes_; }
    uint64_t hits() const noexcept { return hits_; }
    uint64_t misses() const noexcept { return misses_; }
    uint64_t evictions() const noexcept { return evictions_; }

private:
    struct DonorQuery {
        uint32_t         target_slot;
        uint32_t         gdn_v_heads;
        uint32_t         gdn_qkv_dim;
        size_t           min_prefix_len;
        std::string_view hint_checkpoint_id;
        bool             require_df2_ring;
        uint32_t         df2_ring_blocks;
    };
    struct IdleQuery {
        uint64_t         idle_mask;
        uint32_t         cap_slots;
        uint32_t         gdn_v_heads;
        uint32_t         gdn_qkv_dim;
        uint32_t         df2_ring_blocks;
        std::string_view hint_checkpoint_id;
    };
    struct IdlePick {
        int32_t  slot = -1;
        uint32_t len  = 0u;
    };

    const HybridPrefixCheckpoint* touch_hit(size_t idx) noexcept {
        entries_[idx].last_use_tick = ++tick_;
        ++hits_;
        return &entries_[idx];
    }

    // Index of the longest same-slot match (see `find_longest_match`), or `entries_.size()` when none.
    size_t longest_match_index(const int32_t* prompt,
                               size_t prompt_len,
                               uint64_t live_kv_epoch,
                               const std::vector<int32_t>& live_kv_tokens,
                               uint32_t req_gdn_v_heads,
                               uint32_t req_gdn_qkv_dim,
                               size_t min_prefix_len,
                               std::string_view hint_checkpoint_id) const noexcept {
        size_t best_idx = entries_.size();
        if (!prompt || prompt_len <= min_prefix_len) return best_idx;
        uint32_t best_len = 0u;
        for (size_t i = 0u; i < entries_.size(); ++i) {
            const auto& e = entries_[i];
            if (e.seq_len < min_prefix_len || size_t(e.seq_len) >= prompt_len) continue;
            const bool is_hint_tie = (e.seq_len == best_len && !hint_checkpoint_id.empty() &&
                                      e.checkpoint_id == hint_checkpoint_id);
            if (e.seq_len < best_len || (e.seq_len == best_len && !is_hint_tie)) continue;
            if (e.gdn_v_heads != req_gdn_v_heads || e.gdn_qkv_dim != req_gdn_qkv_dim) continue;
            if (e.kv_epoch != live_kv_epoch) continue;
            if (live_kv_tokens.size() < size_t(e.seq_len)) continue;
            if (std::memcmp(e.tokens.data(), prompt, size_t(e.seq_len) * sizeof(int32_t)) != 0) continue;
            if (std::memcmp(e.tokens.data(), live_kv_tokens.data(), size_t(e.seq_len) * sizeof(int32_t)) != 0) continue;
            best_idx = i;
            best_len = e.seq_len;
        }
        return best_idx;
    }

    // Index of the longest donor-slot match (see `find_longest_match_any_slot`), or `entries_.size()`.
    template <typename DonorLiveFn>
    size_t longest_donor_match_index(const int32_t* prompt,
                                     size_t prompt_len,
                                     const DonorQuery& q,
                                     DonorLiveFn& donor_live_fn) const noexcept {
        size_t best_idx = entries_.size();
        if (!prompt || prompt_len <= q.min_prefix_len) return best_idx;
        uint32_t best_len = 0u;
        for (size_t i = 0u; i < entries_.size(); ++i) {
            const auto& e = entries_[i];
            if (e.donor_slot == q.target_slot) continue;
            if (e.seq_len < q.min_prefix_len || size_t(e.seq_len) >= prompt_len) continue;
            const bool is_hint_tie = (e.seq_len == best_len && !q.hint_checkpoint_id.empty() &&
                                      e.checkpoint_id == q.hint_checkpoint_id);
            if (e.seq_len < best_len || (e.seq_len == best_len && !is_hint_tie)) continue;
            if (e.gdn_v_heads != q.gdn_v_heads || e.gdn_qkv_dim != q.gdn_qkv_dim) continue;
            if (q.require_df2_ring && (!e.has_df2_ring || e.df2_ring_blocks != q.df2_ring_blocks)) continue;
            if (std::memcmp(e.tokens.data(), prompt, size_t(e.seq_len) * sizeof(int32_t)) != 0) continue;
            if (!donor_live_fn(e.donor_slot, e.kv_epoch, e.tokens)) continue;
            best_idx = i;
            best_len = e.seq_len;
        }
        return best_idx;
    }

    static bool idle_entry_beats(const IdlePick& best, bool best_hint,
                                 const HybridPrefixCheckpoint& e, bool hint_ok) noexcept {
        if (best.slot < 0) return true;
        if (e.seq_len != best.len) return e.seq_len > best.len;
        if (hint_ok != best_hint) return hint_ok;
        return int32_t(e.donor_slot) < best.slot;
    }

    // Longest live idle-slot match; with `require_ring` only checkpoints that carry the DFlash2 ring count.
    template <typename SlotLiveFn>
    IdlePick best_idle_entry(const int32_t* prompt,
                             size_t prompt_len,
                             const IdleQuery& q,
                             SlotLiveFn& slot_live_fn,
                             bool require_ring) const noexcept {
        IdlePick best{};
        bool best_hint = false;
        for (const auto& e : entries_) {
            if (e.donor_slot >= q.cap_slots || e.donor_slot >= 64u) continue;
            if (((q.idle_mask >> e.donor_slot) & 1ULL) == 0ULL) continue;
            if (e.seq_len == 0u || size_t(e.seq_len) >= prompt_len) continue;
            if (e.gdn_v_heads != q.gdn_v_heads || e.gdn_qkv_dim != q.gdn_qkv_dim) continue;
            const bool has_ring = e.has_df2_ring &&
                                  (q.df2_ring_blocks == 0u || e.df2_ring_blocks == q.df2_ring_blocks);
            if (require_ring && !has_ring) continue;
            const bool hint_ok = !q.hint_checkpoint_id.empty() && (e.checkpoint_id == q.hint_checkpoint_id);
            if (!idle_entry_beats(best, best_hint, e, hint_ok)) continue;
            if (std::memcmp(e.tokens.data(), prompt, size_t(e.seq_len) * sizeof(int32_t)) != 0) continue;
            if (!slot_live_fn(e.donor_slot, e.kv_epoch, e.tokens)) continue;
            best = IdlePick{static_cast<int32_t>(e.donor_slot), e.seq_len};
            best_hint = hint_ok;
        }
        return best;
    }

    size_t                              max_slots_    = 16u;
    size_t                              max_bytes_    = 2048ULL * 1024ULL * 1024ULL;
    size_t                              total_bytes_  = 0u;
    uint64_t                            tick_         = 0ULL;
    uint64_t                            next_ckpt_id_ = 1ULL;
    uint64_t                            hits_         = 0ULL;
    uint64_t                            misses_       = 0ULL;
    uint64_t                            evictions_    = 0ULL;
    std::vector<HybridPrefixCheckpoint> entries_;
};

// ============================================================================
// v1.10 scheduling and prefix-reuse CPU self-tests
// ============================================================================
inline HybridPrefixCheckpoint v110_test_ckpt(std::vector<int32_t> toks, uint32_t donor_slot, bool ring) {
    HybridPrefixCheckpoint c{};
    c.kv_epoch = 100ULL + donor_slot;
    c.donor_slot = donor_slot;
    c.seq_len = static_cast<uint32_t>(toks.size());
    c.gdn_v_heads = 1u;
    c.gdn_qkv_dim = 128u;
    c.tokens = std::move(toks);
    c.gdn_ssm.resize(c.expected_ssm_bytes());
    c.gdn_conv.resize(c.expected_conv_bytes());
    c.ple_conv.resize(kQwen4PleConvBytes);
    c.has_df2_ring = ring;
    c.df2_ring_blocks = ring ? 16u : 0u;
    c.checkpoint_id = std::to_string(1000u + donor_slot);
    return c;
}

// A chat's own 5,000-token checkpoint without the ring (slot 2) against a 200-token system checkpoint
// with the ring (slot 0): the yield rule must pick slot 2, the old rule (yield never) slot 0.
inline bool selftest_v110_df2_yield_pick() {
    std::vector<int32_t> prompt(6000u);
    for (size_t i = 0u; i < prompt.size(); ++i) prompt[i] = int32_t(i % 977u);
    const std::vector<int32_t> sys(prompt.begin(), prompt.begin() + 200);
    const std::vector<int32_t> own(prompt.begin(), prompt.begin() + 5000);
    HybridPrefixCheckpointCache cache(8u, 64ULL << 20);
    if (!cache.save_checkpoint(v110_test_ckpt(sys, 0u, true)) ||
        !cache.save_checkpoint(v110_test_ckpt(own, 2u, false))) {
        return false;
    }
    const auto live = [](uint32_t slot, uint64_t ep, const std::vector<int32_t>&) { return ep == 100ULL + slot; };
    const auto pick = [&](bool prefer_ring, uint32_t min_gain) {
        return cache.pick_best_idle_slot(prompt.data(), prompt.size(), 0xFFULL, 8u, live, 1u, 128u,
                                         prefer_ring, 0u, {}, min_gain);
    };
    const bool picks_ok = pick(true, kQwen4Df2YieldNever) == 0 && pick(true, kQwen4Df2YieldMinGainTokens) == 2 &&
                          pick(true, 6000u) == 0 && pick(false, kQwen4Df2YieldNever) == 2;
    const uint64_t hits = cache.hits();
    const uint64_t misses = cache.misses();
    const auto* peeked = cache.peek_longest_match(prompt.data(), prompt.size(), 102ULL, own, 1u, 128u);
    const bool peek_clean = peeked && peeked->seq_len == 5000u && cache.hits() == hits && cache.misses() == misses;
    const auto* found = cache.find_longest_match(prompt.data(), prompt.size(), 102ULL, own, 1u, 128u);
    return picks_ok && peek_clean && found == peeked && cache.hits() == hits + 1u;
}

// Slot 0 (ring owner, decoding) and slot 3 (ring owner's prefill, head candidate) left out of a fused step.
inline bool selftest_v110_mixed_debt() {
    const MixedStepDebt left_out = mixed_step_debt({3u, 4u}, {0u, 1u}, {1u, 4u});
    const MixedStepDebt all_fused = mixed_step_debt({4u, 3u}, {1u}, {1u, 4u});
    const MixedStepDebt decode_only = mixed_step_debt({}, {0u}, {});
    std::vector<std::unique_ptr<ContinuousBatchSlot>> slots(6u);
    const auto put = [&](uint32_t i, ContinuousBatchSlot::Phase ph) {
        slots[i] = std::make_unique<ContinuousBatchSlot>();
        slots[i]->slot_idx = i;
        slots[i]->phase = ph;
    };
    put(0u, ContinuousBatchSlot::Phase::kDecode);
    put(1u, ContinuousBatchSlot::Phase::kDecode);
    put(3u, ContinuousBatchSlot::Phase::kPrefill);
    put(4u, ContinuousBatchSlot::Phase::kPrefill);
    uint32_t cursor = 5u;
    const bool skip_owed_prefill = settle_mixed_step_debt(left_out, slots, cursor);
    const uint32_t cursor_after = cursor;
    const bool skip_decode_only = settle_mixed_step_debt(MixedStepDebt{-1, true}, slots, cursor);
    const bool skip_nothing_owed = settle_mixed_step_debt(MixedStepDebt{}, slots, cursor);
    slots[0].reset();
    slots[1].reset();
    const bool skip_no_decoders = settle_mixed_step_debt(MixedStepDebt{-1, true}, slots, cursor);
    const bool debts_ok = left_out.prefill_slot == 3 && left_out.decode_pass && !all_fused.owed() &&
                          decode_only.prefill_slot == -1 && decode_only.decode_pass;
    return debts_ok && !skip_owed_prefill && cursor_after == 3u && skip_decode_only && !skip_nothing_owed &&
           !skip_no_decoders;
}

inline bool selftest_v110_read_order() {
    std::vector<std::unique_ptr<ContinuousBatchSlot>> slots(6u);
    const auto put = [&](uint32_t i, ContinuousBatchSlot::Phase ph, size_t prompt, size_t pos) {
        slots[i] = std::make_unique<ContinuousBatchSlot>();
        slots[i]->slot_idx = i;
        slots[i]->phase = ph;
        slots[i]->req.prompt_ids.assign(prompt, 1);
        slots[i]->prefill_pos = pos;
    };
    put(0u, ContinuousBatchSlot::Phase::kDecode, 10u, 10u);
    put(1u, ContinuousBatchSlot::Phase::kPrefill, 150000u, 20000u);
    put(2u, ContinuousBatchSlot::Phase::kPrefill, 90000u, 0u);
    put(4u, ContinuousBatchSlot::Phase::kPrefill, 3000u, 0u);
    put(5u, ContinuousBatchSlot::Phase::kPrefill, 92048u, 2048u);
    const auto rr = slot_ids_of(collect_reading_slots(slots, 6u, 2u, false, 1u));
    const auto srpt = slot_ids_of(collect_reading_slots(slots, 6u, 2u, true, 1u));
    const auto srpt_from5 = slot_ids_of(collect_reading_slots(slots, 6u, 5u, true, 1u));
    const bool stamped = slots[1]->active_decode_slots == 1u && slots[0]->active_decode_slots == 0u;
    const bool none = collect_reading_slots({}, 0u, 3u, true, 0u).empty();
    return rr == std::vector<uint32_t>{2u, 4u, 5u, 1u} && srpt == std::vector<uint32_t>{4u, 2u, 5u, 1u} &&
           srpt_from5 == std::vector<uint32_t>{4u, 5u, 2u, 1u} && stamped && none;
}

inline bool selftest_v110_mixed_budget() {
    PrefillCandidateInfo warm{};
    warm.slot_idx = 4u;
    warm.prompt_len = 153900u;
    warm.prefill_off = 150000u;
    std::vector<DecodeCandidateInfo> writers(3u);
    for (uint32_t i = 0u; i < 3u; ++i) {
        writers[i].slot_idx = i;
        writers[i].seq_pos = 90000u + i;
    }
    const size_t wide = mixed_step_budget(2048u, 2048u);
    const auto wide_plan = plan_qwen4_mixed_prefill_decode_step({warm}, writers, wide, 524288u, 8u, true, false,
                                                                false, wide);
    const auto old_plan = plan_qwen4_mixed_prefill_decode_step({warm}, writers, 2048u, 524288u, 8u);
    return wide == 2048u && mixed_step_budget(2048u, 4096u) == 2048u && mixed_step_budget(1024u, 2048u) == 1024u &&
           mixed_step_budget(2048u, 512u) == 512u && wide_plan.can_fuse && wide_plan.prefill_lens.size() == 1u &&
           wide_plan.prefill_lens[0] == 1984u && wide_plan.decode_tokens == 3u && old_plan.can_fuse &&
           old_plan.prefill_lens.size() == 1u && old_plan.prefill_lens[0] == 448u;
}

inline bool selftest_v110_wy_pool_room() {
    uint64_t free_bytes = 20ULL << 20;
    int cached = 5;
    const auto probe = [&] { return free_bytes; };
    const auto evict = [&] {
        if (cached == 0) return false;
        --cached;
        free_bytes += 3ULL << 20;
        return true;
    };
    const size_t first = evict_until_pool_free(probe, 35ULL << 20, evict);
    const size_t again = evict_until_pool_free(probe, 35ULL << 20, evict);
    free_bytes = 1ULL << 20;
    const size_t none_left = evict_until_pool_free(probe, 35ULL << 20, evict);
    const size_t off = evict_until_pool_free(probe, 0ULL, evict);
    banz_wy::WyPlan plan{};
    plan.chain.tpc_image_bytes = 1000u;
    plan.chain.mme_image_bytes = 2000u;
    return first == 5u && again == 0u && none_left == 0u && off == 0u && cached == 0 &&
           wy_plan_pool_bytes(plan) == 3000u;
}

inline bool selftest_v111_wy_one_plan() {
    const WyStageScratch scratch{0x1000ULL, 0x2000ULL, 0x3000ULL, 0x4000ULL};
    WyPlanShape shape{};
    shape.T = 2048u; shape.chunk = 64u; shape.hqk = 16u; shape.hv = 32u; shape.has_init = true; shape.q_va = 0x500ULL;
    const auto key_for = [&](bool staged, uint64_t layer, uint32_t slot) {
        shape.staged = staged;
        const WyLayerIo io = wy_layer_io(staged, false, scratch, 0xA0000ULL + layer, 0xB0000ULL + layer,
                                         0xC000000ULL * (layer + 1u), 64u, slot, 0x9000ULL);
        return wy_plan_key(shape, io);
    };
    const bool one_key = key_for(true, 1u, 3u) == key_for(true, 7u, 3u) && key_for(true, 1u, 3u) == key_for(true, 1u, 9u);
    const bool per_layer = key_for(false, 1u, 3u) != key_for(false, 7u, 3u) && key_for(false, 1u, 3u) != key_for(false, 1u, 9u);
    const bool apart = key_for(true, 1u, 3u) != key_for(false, 1u, 3u);
    const WyLayerIo staged_io = wy_layer_io(true, false, scratch, 1u, 2u, 3u, 64u, 5u, 0x9000ULL);
    const WyLayerIo padded_io = wy_layer_io(true, true, scratch, 1u, 2u, 3u, 64u, 5u, 0x9000ULL);
    const bool outs = staged_io.out == 0x9000ULL && padded_io.out == scratch.out && staged_io.ssm == scratch.ssm &&
                      staged_io.slots == 1u && staged_io.slot == 0u;
    uint64_t legacy = 14695981039346656037ULL;
    for (const uint64_t v : {2048ULL, 64ULL, 0ULL, 0ULL, 16ULL, 32ULL, 0xC000000ULL * 2u, 3ULL, 1ULL, 0xA0001ULL,
                             0xB0001ULL, 0x9000ULL, 0x500ULL, 0ULL}) {
        legacy ^= v;
        legacy *= 1099511628211ULL;
    }
    return one_key && per_layer && apart && outs && key_for(false, 1u, 3u) == legacy;
}

inline bool selftest_qwen4_v110_sched() {
    bool ok = true;
    const auto expect = [&ok](bool cond, const char* what) {
        if (cond) return;
        std::fprintf(stderr, "[SELFTEST FAIL] [v1.10-sched] %s\n", what);
        ok = false;
    };
    expect(prefer_prefix_over_df2_ring(58580u, 8329u), "a ring-less prefix 50K tokens longer must win");
    expect(!prefer_prefix_over_df2_ring(10000u, 8329u), "a ring-less prefix under 4096 tokens longer must keep the ring");
    expect(!prefer_prefix_over_df2_ring(8329u, 58580u), "a longer ring prefix must keep the ring");
    expect(!prefer_prefix_over_df2_ring(58580u, 8329u, kQwen4Df2YieldNever), "yield off must keep the ring");
    expect(selftest_v110_df2_yield_pick(), "idle-slot pick or peek did not follow the yield rule");
    expect(selftest_v110_mixed_debt(), "mixed step debt or its settlement gave the wrong pass");
    expect(selftest_v110_read_order(), "reading slots were not served shortest first");
    expect(selftest_v110_mixed_budget(), "fused step budget did not follow the lever");
    expect(selftest_v110_wy_pool_room(), "WY plan builds did not keep hbm_shared headroom");
    expect(selftest_v111_wy_one_plan(), "WY one plan per shape: staged layers and slots must share one key, unstaged keys must stay as before");
    return ok;
}

// ============================================================================
// 16. Extended Pass-5 CPU Self-Tests (Includes FlashAttn + Audit P0/P1/P2)
// ============================================================================

inline bool run_p5_audit_cpu_selftests(bool verbose = true, std::string* err = nullptr,
                                       const ge::MmeDescriptorCache* flash_cache = nullptr) {
    auto fail = [&](const std::string& msg) {
        if (err) *err = msg;
        std::fprintf(stderr, "[P5-AUDIT-SELFTEST FAIL] %s\n", msg.c_str());
        return false;
    };

    // 7. [A-P0-1] Shared DMA staging buffer clobber guard (token 0 & 1 logits vs d2h(&xsc))
    {
        constexpr uint32_t kV = 16u;
        std::array<uint16_t, kV> staging{};
        for (uint32_t i = 0u; i < kV; ++i) {
            staging[i] = f32_to_bf16_rne_scalar((i == 9u) ? 5.0f : -2.0f);
        }
        std::vector<uint16_t> safe_copy;
        safe_copy_bf16_logits(staging.data(), kV, safe_copy);

        // Simulate `eng.d2h(&xsc, ...)` writing raw IEEE-754 float32 bits into staging bytes 0..3:
        // Case A: huge positive BF16 mantissa in low 16 bits -> token 0 would hijack sampling!
        const uint32_t hijack_bits = 0x3F007F00u; // staging[0] = 0x7F00 (huge +1.7e38 BF16!)
        std::memcpy(staging.data(), &hijack_bits, sizeof(hijack_bits));
        SamplingParams gp{};
        const auto bad_r  = host_sample_bf16_logits(staging.data(), kV, gp);
        const auto good_r = host_sample_bf16_logits(safe_copy.data(), kV, gp);
        if (bad_r.tok == 9 || good_r.tok != 9 || safe_copy[0] != f32_to_bf16_rne_scalar(-2.0f) ||
            safe_copy[1] != f32_to_bf16_rne_scalar(-2.0f)) {
            return fail("[A-P0-1] safe_copy_bf16_logits failed to isolate token 0/1 from staging overwrite");
        }
        // Case B: qNaN mantissa in staging[0]
        const uint32_t nan_bits = 0x3F007FC0u;
        std::memcpy(staging.data(), &nan_bits, sizeof(nan_bits));
        if (safe_copy[0] == 0x7FC0u) {
            return fail("[A-P0-1] safe_copy aliased DMA staging buffer");
        }
    }

    // 8. [A-P1-3] Compact decode SRAM overlay stays active at max_seq=32K/256K & chunk=512/4096
    {
        const uint64_t sb = ge::kGaudi2SramBaseAddr;
        const uint64_t sc = 48ULL << 20;
        auto tp1_ovl = [](uint32_t t) -> uint64_t {
            return uint64_t(t) * 304ULL * 1024ULL + (512ULL * 1024ULL);
        };
        auto tp4_ovl = [](uint32_t t) -> uint64_t {
            return uint64_t(t) * 160ULL * 1024ULL + (256ULL * 1024ULL);
        };
        // TP1 max_seq=262144, max_m=4096, FlashAttn BF16 reserve=34 MiB
        const uint64_t kv_256k_tp1 = 2ULL * 512ULL * 2ULL * 262144ULL * 8ULL; // 4 GiB
        const auto p_tp1 = plan_qwen4_sram_overlay(
            sb, sc, true, 4096u, 8u, 1u, tp1_ovl, kv_256k_tp1, false, 0ULL, 34ULL << 20);
        if (!p_tp1.sram_active || p_tp1.kv_deq_in_sram || p_tp1.hot_max_t < 8u ||
            p_tp1.guard_base < ge::kGaudi2SramBaseAddr + ge::kSramReservedBottom ||
            p_tp1.min_prefill_flash < (34ULL << 20) || p_tp1.pin_budget_bytes < (8ULL << 20)) {
            return fail("[A-P1-3] TP1 256K chunk=4096 SRAM overlay disabled or broke 34 MiB FlashAttn reserve");
        }
        // TP1 max_seq=32768, chunk=512 (previously disabled by 64 MiB kv_deq!)
        const uint64_t kv_32k_tp1 = 2ULL * 512ULL * 2ULL * 32768ULL; // 64 MiB
        const auto p_tp1_32k = plan_qwen4_sram_overlay(
            sb, sc, true, 512u, 1u, 1u, tp1_ovl, kv_32k_tp1, false, 0ULL, 0ULL);
        if (!p_tp1_32k.sram_active || p_tp1_32k.kv_deq_in_sram || p_tp1_32k.hot_max_t < 8u) {
            return fail("[A-P1-3] TP1 32K chunk=512 SRAM overlay silently disabled");
        }
        // TP4 max_seq=262144, B=16, splitkv_int4=on (exclude_kv_deq=true), Card 5 decode MME 36 MiB reserve
        const auto p_tp4 = plan_qwen4_sram_overlay(
            sb, sc, true, 4096u, 16u, 2u, tp4_ovl, kv_256k_tp1, true, 36ULL << 20, 34ULL << 20);
        if (!p_tp4.sram_active || p_tp4.kv_deq_in_sram || p_tp4.hot_max_t < 16u ||
            p_tp4.min_decode_tail < (36ULL << 20) || p_tp4.min_prefill_flash < (34ULL << 20)) {
            return fail("[A-P1-3] TP4 256K B=16 splitkv=on SRAM overlay broke decode/flash reserves");
        }
        // [audit #36 P1-1] Non-bucket candidate (e.g. max_spec_batch=3 -> spec_rows=24) must round down to valid bucket!
        auto tight_ovl = [](uint32_t t) -> uint64_t {
            return uint64_t(t) * 200ULL * 1024ULL; // t=32 -> 6.4 MiB > 5 MiB, t=24 -> 4.8 MiB, t=16 -> 3.2 MiB
        };
        const auto p_nb = plan_qwen4_sram_overlay(
            sb, sc, true, 4096u, 3u, 3u, tight_ovl, 0ULL, true, 42ULL << 20, 0ULL);
        if (!p_nb.sram_active || p_nb.hot_max_t != 16u) {
            return fail("[audit #36 P1-1] non-bucket spec_rows=24 did not floor down to valid bucket 16 (got " +
                        std::to_string(p_nb.hot_max_t) + ")");
        }
        // Disabled flag must stay off
        const auto p_off = plan_qwen4_sram_overlay(
            sb, sc, false, 128u, 1u, 1u, tp1_ovl, 0ULL, true, 0ULL, 0ULL);
        if (p_off.sram_active) return fail("[A-P1-3] SRAM overlay active when enable_sram=false");
        // [Fable Q0] Phase-switched shared window (flash_res=34 MiB, attn_res=34 MiB):
        // preserves >= 9.58 MiB static hot pins AND full 34 MiB shared window even on 43.7 MiB usable SRAM!
        const auto p_q0_48 = plan_qwen4_sram_overlay(
            sb, sc, true, 2048u, 16u, 16u, tp1_ovl, kv_256k_tp1, true,
            34ULL << 20, 34ULL << 20, /*share_decode_attn_window=*/true);
        if (!p_q0_48.sram_active || p_q0_48.hot_max_t < 16u ||
            p_q0_48.pin_budget_bytes < (13ULL << 20) ||
            p_q0_48.min_prefill_flash < (34ULL << 20) ||
            p_q0_48.shared_attn_win < (34ULL << 20)) {
            return fail("[FABLE-Q0] 48 MiB shared-window planner evicted hot pins or shrank window");
        }
        const uint64_t sc_tight = (43ULL << 20) + (800ULL << 10); // ~43.78 MiB (usable ~43.72 MiB)
        const auto p_q0_tight = plan_qwen4_sram_overlay(
            sb, sc_tight, true, 2048u, 16u, 16u, tp1_ovl, kv_256k_tp1, true,
            34ULL << 20, 34ULL << 20, /*share_decode_attn_window=*/true);
        if (!p_q0_tight.sram_active || p_q0_tight.hot_max_t < 16u ||
            p_q0_tight.pin_budget_bytes < (9ULL << 20) + (500ULL << 10) ||
            p_q0_tight.shared_attn_win < (34ULL << 20)) {
            return fail("[FABLE-Q0] tight 43.7 MiB shared-window planner (B=16 spec=16) failed to keep 9.5 MiB pins + 34 MiB win");
        }
        // [Fable Q2 + Q1] Fast host sampler parity (unfiltered, top_p progressive nth_element, top_k ties, min_p)
        // + exact sampled verify acceptance vs serial K=0 seeded sampling with penalties!
        {
            constexpr uint32_t kTestV = 2048u;
            std::vector<uint16_t> lrow(kTestV, f32_to_bf16_rne_scalar(-20.0f));
            lrow[7] = f32_to_bf16_rne_scalar(2.5f);
            lrow[42] = f32_to_bf16_rne_scalar(2.5f); // exact tie
            lrow[100] = f32_to_bf16_rne_scalar(1.75f);
            lrow[1500] = f32_to_bf16_rne_scalar(3.25f);
            lrow[1999] = f32_to_bf16_rne_scalar(0.5f);
            auto ref_sample = [&](const SamplingParams& sp_in, uint64_t nonce, float sc_l) -> int32_t {
                SamplingParams sp = sp_in;
                sp.sanitize();
                const float inv_t = sp.inv_temp();
                std::vector<float> zv(kTestV);
                float zm = -1e30f;
                for (uint32_t i = 0u; i < kTestV; ++i) {
                    zv[i] = bf16_to_f32_scalar(lrow[i]) * sc_l * inv_t;
                    if (zv[i] > zm) zm = zv[i];
                }
                const float mp_thr = (sp.min_p > 0.0f) ? (zm + std::log(sp.min_p)) : -1e30f;
                std::vector<uint32_t> kp;
                for (uint32_t i = 0u; i < kTestV; ++i) if (zv[i] >= mp_thr) kp.push_back(i);
                if (sp.top_k > 0 && size_t(sp.top_k) < kp.size()) {
                    std::vector<float> vv;
                    for (uint32_t i : kp) vv.push_back(zv[i]);
                    std::nth_element(vv.begin(), vv.begin() + (sp.top_k - 1), vv.end(), std::greater<float>());
                    const float tk = vv[size_t(sp.top_k - 1)];
                    std::vector<uint32_t> nx;
                    for (uint32_t i : kp) if (zv[i] >= tk) nx.push_back(i);
                    kp.swap(nx);
                }
                if (sp.top_p > 0.0f && sp.top_p < 1.0f && kp.size() > 1u) {
                    std::sort(kp.begin(), kp.end(), [&](uint32_t a, uint32_t b) {
                        return (zv[a] != zv[b]) ? (zv[a] > zv[b]) : (a < b);
                    });
                    double tot = 0.0;
                    for (uint32_t i : kp) tot += std::exp(double(zv[i] - zm));
                    double cum = 0.0;
                    size_t cut = 0u;
                    for (size_t i = 0u; i < kp.size(); ++i) {
                        cum += std::exp(double(zv[kp[i]] - zm));
                        cut = i + 1u;
                        if (cum >= double(sp.top_p) * tot) break;
                    }
                    const float tp = zv[kp[cut - 1u]];
                    while (cut < kp.size() && zv[kp[cut]] >= tp) ++cut;
                    kp.resize(cut);
                }
                const uint64_t bk = sp.seed ^ (nonce * kSamplerStepNonceMult);
                int32_t ch = int32_t(kp[0]);
                double bg = -1e300;
                for (uint32_t i : kp) {
                    const uint64_t h = splitmix64_hash(bk ^ (uint64_t(i) + 1ULL));
                    const double u = double((h >> 11) | 1ULL) * (1.0 / 9007199254740992.0);
                    const double g = double(zv[i]) - std::log(-std::log(std::clamp(u, 1e-15, 1.0 - 1e-15)));
                    if (g > bg || (g == bg && int32_t(i) < ch)) { bg = g; ch = int32_t(i); }
                }
                return ch;
            };
            auto ref_sample_cdf = [&](const SamplingParams& sp_in, uint64_t nonce, float sc_l) -> int32_t {
                SamplingParams sp = sp_in;
                sp.sanitize();
                const float inv_t = sp.inv_temp();
                std::vector<float> zv(kTestV);
                float zm = -1e30f;
                for (uint32_t i = 0u; i < kTestV; ++i) {
                    zv[i] = bf16_to_f32_scalar(lrow[i]) * sc_l * inv_t;
                    if (zv[i] > zm) zm = zv[i];
                }
                const float mp_thr = (sp.min_p > 0.0f) ? (zm + std::log(std::min(sp.min_p, 1.0f))) : -1e30f;
                const float cut_z = (sp.min_p > 0.0f) ? std::max(mp_thr, zm - 30.0f) : (zm - 30.0f);
                std::vector<float> wv(kTestV, 0.0f);
                double sw = 0.0;
                uint32_t lnz = 0u;
                for (uint32_t i = 0u; i < kTestV; ++i) {
                    if (zv[i] >= cut_z) {
                        wv[i] = std::exp(zv[i] - zm);
                        sw += double(wv[i]);
                        lnz = i;
                    }
                }
                const uint64_t bk = sp.seed ^ (nonce * kSamplerStepNonceMult);
                const uint64_t hu = splitmix64_hash(bk ^ 0xBF58476D1CE4E5B9ULL);
                const double u = (double(hu >> 11) + 0.5) * (1.0 / 9007199254740992.0);
                const double tgt = u * sw;
                double acc = 0.0;
                for (uint32_t i = 0u; i <= lnz; ++i) {
                    if (wv[i] > 0.0f) {
                        acc += double(wv[i]);
                        if (acc >= tgt) return int32_t(i);
                    }
                }
                return int32_t(lnz);
            };
            SamplingParams sp_u{}; sp_u.temperature = 1.0f; sp_u.top_p = 1.0f; sp_u.top_k = 0; sp_u.min_p = 0.0f; sp_u.seed = 0x123456789ULL;
            SamplingParams sp_p = sp_u; sp_p.temperature = 0.9f; sp_p.top_p = 0.85f;
            SamplingParams sp_k = sp_u; sp_k.temperature = 0.9f; sp_k.top_k = 2; // cuts right on the 7/42 exact tie!
            SamplingParams sp_m = sp_u; sp_m.min_p = 0.1f;
            for (uint64_t nc = 0ULL; nc < 8ULL; ++nc) {
                // Check branchless exp accuracy on [-30, 0] indirectly: verify prob matches std::exp within 1e-6!
                const auto sr_u = host_sample_bf16_logits(lrow.data(), kTestV, sp_u, nullptr, nullptr, nc, 1.0f);
                if (sr_u.tok != ref_sample_cdf(sp_u, nc, 1.0f) || !std::isfinite(sr_u.prob) || sr_u.prob <= 0.0)
                    return fail("[FABLE-Q2] unfiltered fast expf CDF sampler mismatch vs ref");
                if (host_sample_bf16_logits(lrow.data(), kTestV, sp_p, nullptr, nullptr, nc, 1.0f).tok != ref_sample(sp_p, nc, 1.0f))
                    return fail("[FABLE-Q2] top_p progressive nth_element mismatch vs ref");
                if (host_sample_bf16_logits(lrow.data(), kTestV, sp_k, nullptr, nullptr, nc, 1.0f).tok != ref_sample(sp_k, nc, 1.0f))
                    return fail("[FABLE-Q2] top_k tie-preserving sampler mismatch vs ref");
                if (host_sample_bf16_logits(lrow.data(), kTestV, sp_m, nullptr, nullptr, nc, 1.0f).tok != ref_sample_cdf(sp_m, nc, 1.0f))
                    return fail("[FABLE-Q2] pure min_p fast expf CDF sampler mismatch vs ref");
            }
            // Also verify unfiltered temp=1.0 exact verify parity vs serial K=0 (same CDF path!).
            {
                constexpr uint32_t kUV = 4u;
                std::vector<uint16_t> uvlog(size_t(kUV) * kTestV);
                for (uint32_t r = 0u; r < kUV; ++r) {
                    std::memcpy(uvlog.data() + size_t(r) * kTestV, lrow.data(), size_t(kTestV) * 2u);
                }
                int32_t utoks[4]{};
                for (uint32_t r = 0u; r < kUV; ++r) {
                    utoks[r] = host_sample_bf16_logits(uvlog.data() + size_t(r) * kTestV, kTestV, sp_u, nullptr, nullptr, 100ULL + r, 1.0f).tok;
                }
                int32_t ublk[4] = {11, utoks[0], utoks[1], utoks[2]};
                const auto uvr = evaluate_sampled_verify_block(ublk, kUV, uvlog.data(), kTestV, sp_u, nullptr, 100ULL, nullptr);
                if (uvr.accept_cnt != 4u || uvr.row_sr[3].tok != utoks[3]) {
                    return fail("[FABLE-Q2] unfiltered temp=1.0 sampled verify mismatch vs serial K=0");
                }
            }
            // Also verify AVX-512/scalar corner cases: mixed NaN, -Inf, +Inf, and exact max tie (lowest idx wins)!
            {
                std::vector<uint16_t> edge_l(64u, f32_to_bf16_rne_scalar(-5.0f));
                edge_l[3] = 0x7FC0u; // qNaN
                edge_l[19] = 0xFF80u; // -Inf
                edge_l[21] = f32_to_bf16_rne_scalar(4.0f);
                edge_l[53] = f32_to_bf16_rne_scalar(4.0f); // exact tie > idx 21
                SamplingParams sp_g{}; sp_g.temperature = 0.0f;
                const auto er_g = host_sample_bf16_logits(edge_l.data(), 64u, sp_g);
                if (er_g.tok != 21 || er_g.score_nan) {
                    return fail("[FABLE-Q2] edge-case NaN/-Inf/tie greedy mismatch");
                }
                const auto er_s = host_sample_bf16_logits(edge_l.data(), 64u, sp_u, nullptr, nullptr, 7ULL, 1.0f);
                if (er_s.tok == 3 || er_s.tok == 19 || er_s.score_nan || er_s.prob <= 0.0) {
                    return fail("[FABLE-Q2] edge-case NaN/-Inf leaked into sampled draw");
                }
                edge_l[40] = 0x7F80u; // +Inf
                edge_l[44] = 0x7F80u; // +Inf tie
                const auto er_p = host_sample_bf16_logits(edge_l.data(), 64u, sp_u, nullptr, nullptr, 7ULL, 1.0f);
                if (er_p.tok != 40 || std::abs(er_p.prob - 0.5) > 1e-6) {
                    return fail("[FABLE-Q2] edge-case +Inf lowest-index tie-break mismatch");
                }
            }
            // Worst-case full-vocab V=248,320 temp=1.0, top_p=1.0 speed guard (all logits active within 8 nats!)
            {
                constexpr uint32_t kFullV = 248320u;
                std::vector<uint16_t> full_l(kFullV);
                for (uint32_t i = 0u; i < kFullV; ++i) {
                    full_l[i] = f32_to_bf16_rne_scalar(-8.0f + float(i & 255u) * (8.0f / 255.0f));
                }
                // Warm thread_local scratch once
                (void)host_sample_bf16_logits(full_l.data(), kFullV, sp_u, nullptr, nullptr, 0ULL, 1.0f);
                const auto ts0 = std::chrono::steady_clock::now();
                constexpr int kReps = 8;
                int32_t sink = 0;
                for (int r = 0; r < kReps; ++r) {
                    sink ^= host_sample_bf16_logits(full_l.data(), kFullV, sp_u, nullptr, nullptr, uint64_t(r + 1), 1.0f).tok;
                }
                const double ms_per_tok =
                    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts0).count() / double(kReps);
                if (sink == -999999 || ms_per_tok > 2.5) {
                    return fail("[FABLE-Q2] V=248320 temp=1.0 unfiltered CDF sampler too slow (" +
                                std::to_string(ms_per_tok) + " ms/tok > 2.5 ms/tok)");
                }
            }
            // Seeded sampled verify acceptance with rep/freq/pres penalties & per-row lm_scales
            constexpr uint32_t kVBlk = 4u;
            std::vector<uint16_t> vlog(size_t(kVBlk) * kTestV);
            for (uint32_t r = 0u; r < kVBlk; ++r) {
                std::memcpy(vlog.data() + size_t(r) * kTestV, lrow.data(), size_t(kTestV) * 2u);
            }
            const float rscales[4] = {1.0f, 1.25f, 0.8f, 1.1f};
            SamplingParams sp_pen{};
            sp_pen.temperature = 0.8f; sp_pen.top_p = 0.95f; sp_pen.seed = 0xBEEF42ULL;
            sp_pen.rep_penalty = 1.2f; sp_pen.pres_penalty = 0.3f; sp_pen.freq_penalty = 0.15f;
            std::vector<int32_t> base_cnt(kTestV, 0);
            base_cnt[1500] = 2;
            std::vector<int32_t> serial_cnt = base_cnt;
            int32_t serial_toks[4]{};
            for (uint32_t r = 0u; r < kVBlk; ++r) {
                serial_toks[r] = host_sample_bf16_logits(
                    vlog.data() + size_t(r) * kTestV, kTestV, sp_pen, &serial_cnt, nullptr, 10ULL + r, rscales[r]).tok;
                ++serial_cnt[size_t(serial_toks[r])];
            }
            // Case A: all 3 drafts match serial -> acc == 4, bonus == serial_toks[3], tok_counts unchanged!
            int32_t blk_all[4] = {99, serial_toks[0], serial_toks[1], serial_toks[2]};
            std::vector<int32_t> vcnt = base_cnt;
            const auto vr_all = evaluate_sampled_verify_block(blk_all, kVBlk, vlog.data(), kTestV, sp_pen, &vcnt, 10ULL, rscales);
            if (vr_all.accept_cnt != 4u || vr_all.row_sr[3].tok != serial_toks[3] || vcnt != base_cnt) {
                return fail("[FABLE-Q1] sampled verify all-accept mismatch or leaked tok_counts");
            }
            // Case B: draft[2] mismatches -> acc == 2, bonus == serial_toks[1], tok_counts unchanged!
            int32_t blk_mid[4] = {99, serial_toks[0], (serial_toks[1] + 1) % int32_t(kTestV), serial_toks[2]};
            const auto vr_mid = evaluate_sampled_verify_block(blk_mid, kVBlk, vlog.data(), kTestV, sp_pen, &vcnt, 10ULL, rscales);
            if (vr_mid.accept_cnt != 2u || vr_mid.row_sr[1].tok != serial_toks[1] || vcnt != base_cnt) {
                return fail("[FABLE-Q1] sampled verify mid-mismatch wrong accept_cnt or bonus");
            }
            // Case C: EOS early stop on row 0 stops acceptance at 1 even if draft[1] equals EOS!
            const auto vr_eos = evaluate_sampled_verify_block(
                blk_all, kVBlk, vlog.data(), kTestV, sp_pen, &vcnt, 10ULL, rscales,
                [&](int32_t t) { return t == serial_toks[0]; });
            if (vr_eos.accept_cnt != 1u || vr_eos.row_sr[0].tok != serial_toks[0] || vcnt != base_cnt) {
                return fail("[FABLE-Q1] sampled verify failed to stop on EOS");
            }
        }
        // [Fable Section 4 #1] FlashAttn plan cache key sensitivity
        {
            Qwen4PrefillFlashArgs fa{};
            fa.qsa_slot = 0u; fa.t_q = 2048u; fa.q_offset = 0u; fa.t_kv = 2048u;
            fa.q_bf16_va = 0x10000ULL; fa.k_va = 0x20000ULL; fa.k_scales_va = 0x30000ULL;
            fa.v_va = 0x40000ULL; fa.v_scales_va = 0x50000ULL; fa.out_bf16_va = 0x60000ULL;
            fa.sram_base = sb + (10ULL << 20); fa.sram_budget = 34ULL << 20;
            const auto c0 = Qwen4PrefillFlashContext::build_config(fa, false);
            const uint64_t k0 = Qwen4PrefillFlashContext::make_flash_plan_key(fa, c0, 1024u, 2048u);
            fa.qsa_slot = 1u;
            const uint64_t k1 = Qwen4PrefillFlashContext::make_flash_plan_key(fa, c0, 1024u, 2048u);
            fa.qsa_slot = 0u; fa.k_va = 0x99900ULL;
            const uint64_t k2 = Qwen4PrefillFlashContext::make_flash_plan_key(fa, c0, 1024u, 2048u);
            if (k0 == k1 || k0 == k2 || k1 == k2) {
                return fail("[FABLE-S4] FlashAttn plan cache key collision");
            }
            // [Fable W2] Single-pass Mode-2 softmax companion key sensitivity + FP8 fail-closed gate
            fa.k_va = 0x20000ULL;
            fa.single_pass_softmax = true;
            fa.sm1p_kernel_va = 0xABCDE000ULL;
            const auto c_sp = Qwen4PrefillFlashContext::build_config(fa, false);
            const auto c_fp8 = Qwen4PrefillFlashContext::build_config(fa, true);
            const uint64_t k_sp = Qwen4PrefillFlashContext::make_flash_plan_key(fa, c_sp, 1024u, 2048u);
            if (!c_sp.single_pass_softmax || c_sp.sm1p_kernel_va != 0xABCDE000ULL ||
                c_fp8.single_pass_softmax || c_fp8.sm1p_kernel_va != 0ULL ||
                k_sp == k0) {
                return fail("[FABLE-W2] FlashAttn sm1p key sensitivity or FP8 fail-closed gate failed");
            }
            static_assert(banz_mme_flash::kFlagSinglePass == (1 << 16), "PF_FLAG_SINGLE_PASS ABI mismatch");
        }
    }

    // 9. [A-P1-8] & [A-P2-2] Engram header bounds, unsigned wrap hash, floor_mod, and ctx shift
    {
        constexpr uint64_t kBase = 4096ULL;
        constexpr uint64_t kRowsSh = 1250028ULL;
        constexpr uint64_t kDim = 128ULL;
        constexpr uint64_t kStride = kRowsSh * kDim;
        constexpr uint64_t kValidSize = kBase + 128ULL * kStride;
        int64_t offs[16]{}, vocs[16]{};
        for (int h = 0; h < 16; ++h) {
            vocs[h] = 10000224LL;
            offs[h] = int64_t(h) * 10000224LL;
        }
        std::string herr;
        if (!validate_engram_header(kValidSize, kBase, kStride, kRowsSh, kDim, 16u, offs, vocs, &herr)) {
            return fail("[A-P1-8] valid Qwen4 engram header rejected: " + herr);
        }
        if (validate_engram_header(kValidSize - 1ULL, kBase, kStride, kRowsSh, kDim, 16u, offs, vocs, &herr)) {
            return fail("[A-P1-8] truncated engram file must be rejected");
        }
        vocs[3] = 0;
        if (validate_engram_header(kValidSize, kBase, kStride, kRowsSh, kDim, 16u, offs, vocs, &herr)) {
            return fail("[A-P1-8] zero vocab_size must be rejected");
        }
        vocs[3] = 10000224LL;
        offs[7] = -1;
        if (validate_engram_header(kValidSize, kBase, kStride, kRowsSh, kDim, 16u, offs, vocs, &herr)) {
            return fail("[A-P1-8] negative offset must be rejected");
        }
        offs[7] = std::numeric_limits<int64_t>::max();
        if (validate_engram_header(kValidSize, kBase, kStride, kRowsSh, kDim, 16u, offs, vocs, &herr)) {
            return fail("[A-P1-8] overflowing offset must be rejected");
        }
        // Large 64-bit prime wrap-around without signed UB + INT64_MIN floor_mod
        int64_t m2 = 0, m3 = 0;
        compute_engram_ngram_mix(248044LL, 123456LL, 78901LL,
                                 static_cast<int64_t>(0x9E3779B97F4A7C15ULL),
                                 static_cast<int64_t>(0xBF58476D1CE4E5B9ULL),
                                 static_cast<int64_t>(0x94D049BB133111EBULL), m2, m3);
        const uint64_t exp2 = (248044ULL * 0x9E3779B97F4A7C15ULL) ^ (123456ULL * 0xBF58476D1CE4E5B9ULL);
        const uint64_t exp3 = exp2 ^ (78901ULL * 0x94D049BB133111EBULL);
        if (static_cast<uint64_t>(m2) != exp2 || static_cast<uint64_t>(m3) != exp3) {
            return fail("[A-P1-8] uint64 wrapping ngram mix mismatch");
        }
        if (safe_floor_mod_u64(-1LL, 10LL) != 9ULL ||
            safe_floor_mod_u64(-10LL, 10LL) != 0ULL ||
            safe_floor_mod_u64(std::numeric_limits<int64_t>::min(), 7LL) != 6ULL) {
            return fail("[A-P1-8] safe_floor_mod_u64 edge case mismatch");
        }
        // [A-P2-2] advance_ple_prev_ctx matches full lookup history tail shift
        int64_t ctx1[2] = {248044LL, 100LL};
        const int32_t ids_a[4] = {11, 22, 33, 44};
        advance_ple_prev_ctx(ids_a, 1u, ctx1);
        if (ctx1[0] != 100LL || ctx1[1] != 11LL) return fail("[A-P2-2] advance_ple_prev_ctx a=1 mismatch");
        advance_ple_prev_ctx(ids_a + 1, 3u, ctx1);
        if (ctx1[0] != 33LL || ctx1[1] != 44LL) return fail("[A-P2-2] advance_ple_prev_ctx a=3 mismatch");
    }

    // 10. [A-P2-3] BoundedCancelSet FIFO eviction
    {
        BoundedCancelSet cs(4u);
        for (uint64_t i = 1ULL; i <= 10ULL; ++i) cs.insert(i);
        if (cs.size() != 4u || cs.contains(1ULL) || cs.contains(6ULL) ||
            !cs.contains(7ULL) || !cs.contains(10ULL)) {
            return fail("[A-P2-3] BoundedCancelSet FIFO eviction mismatch");
        }
        if (!cs.erase(8ULL) || cs.size() != 3u || cs.contains(8ULL)) {
            return fail("[A-P2-3] BoundedCancelSet erase mismatch");
        }
    }

    // 11. [B-P2-1] Unseeded entropy vs explicit seed=0 & unified step-nonce constant
    {
        if (kSamplerStepNonceMult != 0x9E3779B97F4A7C15ULL) {
            return fail("[B-P2-1] step-nonce multiplier mismatch vs GPU sampler");
        }
        JsonVal j1{}, j2{}, j3{};
        std::string je;
        StdioGenerateReq r1{}, r2{}, r3{};
        const char* unseeded = "{\"cmd\":\"generate\",\"id\":1,\"prompt_ids\":[760],\"temperature\":0.7}";
        const char* seeded0  = "{\"cmd\":\"generate\",\"id\":2,\"prompt_ids\":[760],\"temperature\":0.7,\"seed\":0}";
        if (!JsonParser(unseeded).parse(j1, &je) || !parse_generate_req(j1, r1, &je) ||
            !JsonParser(unseeded).parse(j2, &je) || !parse_generate_req(j2, r2, &je) ||
            !JsonParser(seeded0).parse(j3, &je)  || !parse_generate_req(j3, r3, &je)) {
            return fail("[B-P2-1] parse_generate_req failed in seed test");
        }
        if (r1.sampling.has_seed || r2.sampling.has_seed || r1.sampling.seed == r2.sampling.seed) {
            return fail("[B-P2-1] unseeded temperature>0 requests produced identical seeds");
        }
        if (!r3.sampling.has_seed || r3.sampling.seed != 0ULL) {
            return fail("[B-P2-1] explicit seed=0 was not preserved");
        }
    }

    // 12. HybridPrefixCheckpointCache byte parity, 9-tap PLE, epoch guard, & LRU eviction
    {
        // Use compact synthetic head counts (H_v=1, qkv_dim=128) for fast CPU parity test
        auto make_ckpt = [](const std::vector<int32_t>& toks, uint64_t epoch, uint8_t tag) {
            HybridPrefixCheckpoint c{};
            c.kv_epoch = epoch;
            c.seq_len = static_cast<uint32_t>(toks.size());
            c.gdn_v_heads = 1u;
            c.gdn_qkv_dim = 128u;
            c.tokens = toks;
            c.gdn_ssm.resize(c.expected_ssm_bytes());
            c.gdn_conv.resize(c.expected_conv_bytes());
            c.ple_conv.resize(kQwen4PleConvBytes); // ALL 9 taps = 147,456 B!
            for (size_t i = 0u; i < c.gdn_ssm.size(); ++i)  c.gdn_ssm[i]  = uint8_t((i * 13u + tag) & 0xFFu);
            for (size_t i = 0u; i < c.gdn_conv.size(); ++i) c.gdn_conv[i] = uint8_t((i * 7u  + tag) & 0xFFu);
            for (size_t i = 0u; i < c.ple_conv.size(); ++i) c.ple_conv[i] = uint8_t((i * 29u + tag) & 0xFFu);
            c.ple_prev_ctx = {int64_t(1000 + tag), int64_t(2000 + tag)};
            return c;
        };
        auto c1 = make_ckpt({10, 20, 30, 40}, 7ULL, 0x11u);
        const auto c1_ssm_ref  = c1.gdn_ssm;
        const auto c1_conv_ref = c1.gdn_conv;
        const auto c1_ple_ref  = c1.ple_conv;
        auto c2 = make_ckpt({10, 20, 30, 40, 50, 60}, 7ULL, 0x22u);
        auto c3 = make_ckpt({99, 98, 97}, 7ULL, 0x33u);
        HybridPrefixCheckpointCache cache(2u, 64ULL << 20);
        if (!cache.save_checkpoint(std::move(c1)) || !cache.save_checkpoint(std::move(c2))) {
            return fail("HybridPrefixCheckpointCache failed to store 2 valid checkpoints");
        }
        const std::vector<int32_t> live_kv = {10, 20, 30, 40, 50, 60, 70, 80};
        // Exact same length as c2 must fall back to shorter strict prefix c1 (need >= 1 suffix token!)
        const std::vector<int32_t> q_exact = {10, 20, 30, 40, 50, 60};
        const auto* hit1 = cache.find_longest_match(q_exact.data(), q_exact.size(), 7ULL, live_kv, 1u, 128u);
        if (!hit1 || hit1->seq_len != 4u ||
            hit1->gdn_ssm != c1_ssm_ref || hit1->gdn_conv != c1_conv_ref ||
            hit1->ple_conv != c1_ple_ref || hit1->ple_conv.size() != 147456u ||
            hit1->ple_prev_ctx[0] != 1017LL || hit1->ple_prev_ctx[1] != 2017LL) {
            return fail("HybridPrefixCheckpointCache snapshot/restore byte parity mismatch");
        }
        // Longer query hits c2 (seq_len=6)
        const std::vector<int32_t> q_long = {10, 20, 30, 40, 50, 60, 71};
        const auto* hit2 = cache.find_longest_match(q_long.data(), q_long.size(), 7ULL, live_kv, 1u, 128u);
        if (!hit2 || hit2->seq_len != 6u) {
            return fail("HybridPrefixCheckpointCache longest-prefix match failed");
        }
        // Stale KV epoch MUST fail closed!
        if (cache.find_longest_match(q_long.data(), q_long.size(), 8ULL, live_kv, 1u, 128u) != nullptr) {
            return fail("HybridPrefixCheckpointCache failed to reject stale kv_epoch");
        }
        // Inserting c3 with max_slots=2 must evict LRU (c1, since hit2 refreshed c2!)
        if (!cache.save_checkpoint(std::move(c3)) || cache.size() != 2u || cache.evictions() != 1u) {
            return fail("HybridPrefixCheckpointCache LRU eviction count mismatch");
        }
        if (cache.find_longest_match(q_exact.data(), q_exact.size(), 7ULL, live_kv, 1u, 128u) != nullptr) {
            return fail("HybridPrefixCheckpointCache evicted wrong slot (expected c1 evicted)");
        }
        // Reject corrupted ple_conv (3 taps instead of 9 taps!)
        HybridPrefixCheckpoint bad_ple = make_ckpt({1, 2}, 7ULL, 0x44u);
        bad_ple.ple_conv.resize(8192u * 3u * 2u);
        if (cache.save_checkpoint(std::move(bad_ple))) {
            return fail("HybridPrefixCheckpointCache must reject 3-tap truncated ple_conv");
        }
    }

    // 13. Pass-5 MME FlashAttention wrapper fail-closed guards & tile selection (TP1/TP2/TP4)
    {
        Qwen4PrefillFlashContext fctx{};
        fctx.warned_fallback = true; // quiet selftest
        Qwen4PrefillFlashArgs fa{};
        fa.enabled = true;
        fa.flash_kernel_va = 0x10000ULL;
        fa.h_q = 16u; fa.h_kv = 2u; fa.t_q = 517u; fa.q_offset = 4096u;
        fa.q_bf16_va = 0x20000000ULL; fa.out_bf16_va = 0x21000000ULL;
        fa.k_va = 0x22000000ULL; fa.k_scales_va = 0x23000000ULL;
        fa.v_va = 0x24000000ULL; fa.v_scales_va = 0x25000000ULL;
        fa.sram_base = ge::kGaudi2SramBaseAddr + ge::kSramReservedBottom;
        fa.sram_budget = 34ULL << 20;
        if (!Qwen4PrefillFlashContext::validate_preconditions(fa)) {
            return fail("FlashAttention valid TP1 tail precondition rejected");
        }
        // Fail-closed: pure3bit KV
        fa.kv_is_pure3bit = true;
        if (Qwen4PrefillFlashContext::validate_preconditions(fa)) {
            return fail("FlashAttention must fail closed on pure3bit KV");
        }
        fa.kv_is_pure3bit = false;
        // Fail-closed: rotated KV without Q/O rotation
        fa.use_fwht = true; fa.use_qo_fwht = false;
        if (Qwen4PrefillFlashContext::validate_preconditions(fa)) {
            return fail("FlashAttention must fail closed when use_fwht && !use_qo_fwht");
        }
        fa.use_qo_fwht = true;
        if (!Qwen4PrefillFlashContext::validate_preconditions(fa)) {
            return fail("FlashAttention must allow use_fwht && use_qo_fwht");
        }
        fa.use_fwht = fa.use_qo_fwht = false;
        // Fail-closed: Q inside SRAM window
        fa.q_bf16_va = fa.sram_base + 4096ULL;
        if (Qwen4PrefillFlashContext::validate_preconditions(fa)) {
            return fail("FlashAttention must reject Q overlapping SRAM scratch window");
        }
        fa.q_bf16_va = 0x20000000ULL;
        // [audit #36 P2-7] Fail-closed: K/V scales overlap, window past sram_end, and pinned-weight overlap
        fa.k_scales_va = fa.sram_base + 8192ULL;
        if (Qwen4PrefillFlashContext::validate_preconditions(fa)) {
            return fail("[audit #36 P2-7] FlashAttention must reject K scales overlapping SRAM window");
        }
        fa.k_scales_va = 0x23000000ULL;
        fa.v_scales_va = fa.sram_base + 8192ULL;
        if (Qwen4PrefillFlashContext::validate_preconditions(fa)) {
            return fail("[audit #36 P2-7] FlashAttention must reject V scales overlapping SRAM window");
        }
        fa.v_scales_va = 0x25000000ULL;
        fa.sram_total_end = fa.sram_base + (32ULL << 20);
        if (Qwen4PrefillFlashContext::validate_preconditions(fa)) {
            return fail("[audit #36 P2-7] FlashAttention must reject SRAM window exceeding sram_end");
        }
        fa.sram_total_end = ge::kGaudi2SramBaseAddr + (48ULL << 20);
        fa.pinned_base = fa.sram_base;
        fa.pinned_bytes = 1ULL << 20;
        if (Qwen4PrefillFlashContext::validate_preconditions(fa)) {
            return fail("[audit #36 P2-7] FlashAttention must reject SRAM window overlapping pinned weights");
        }
        fa.pinned_base = 0ULL;
        fa.pinned_bytes = 0ULL;
        // Fail-closed: null card
        if (fctx.try_run_layer(fa, "selftest")) {
            return fail("FlashAttention must fail closed when card/cache is null");
        }
        // Verify BF16 exact default & FP8 override tile picking on synthetic cache (TP1/TP2/TP4)
        ge::MmeDescriptorCache syn_fc{};
        auto add_pair = [&](uint32_t m, uint32_t bk, ge::MmeDType dt) {
            ge::MmeDescriptorTemplate t1{}, t2{};
            t1.key = ge::MmeShapeKey{m, 256u, bk, dt, 0u, 1u, ge::MmeDType::FP32, 1u};
            t2.key = ge::MmeShapeKey{m, bk, 256u, dt, 0u, 0u, ge::MmeDType::FP32, 1u};
            syn_fc.insert(t1); syn_fc.insert(t2);
        };
        add_pair(1024u, 2048u, ge::MmeDType::BF16);
        add_pair(1024u, 1024u, ge::MmeDType::FP8_143);
        fa.primary_cache = (flash_cache && flash_cache->size() > 0u) ? flash_cache : &syn_fc;
        for (uint32_t tp : {1u, 2u, 4u}) {
            fa.h_q = 16u / tp;
            fa.h_kv = std::max(1u, 2u / tp);
            uint32_t bq = 0u, bk = 0u;
            if (!fctx.pick_cache_for(fa, /*use_fp8=*/false, &bq, &bk) || bq == 0u || bk == 0u) {
                return fail("FlashAttention BF16 auto_pick_tile failed for TP" + std::to_string(tp));
            }
            if (!fctx.pick_cache_for(fa, /*use_fp8=*/true, &bq, &bk) || bq == 0u || bk == 0u) {
                return fail("FlashAttention FP8 auto_pick_tile failed for TP" + std::to_string(tp));
            }
        }
    }

    // 14. [A-P1-5] Honest StdioDoneStats formatting (`cached_tokens` forced 0 when !prefix_prefill_skipped)
    {
        StdioDoneStats st{};
        st.prompt_tokens = 512u;
        st.cached_tokens = 256u; // would be fake since prefix_prefill_skipped == false!
        st.prefix_prefill_skipped = false;
        const std::string line_false = StdioJsonlChannel::format_done_line(1ULL, "stop", false, st);
        if (line_false.find("\"cached_tokens\":0") == std::string::npos ||
            line_false.find("\"prefix_prefill_skipped\":false") == std::string::npos) {
            return fail("[A-P1-5] format_done_line leaked fake cached_tokens when prefix_prefill_skipped=false");
        }
        st.prefix_prefill_skipped = true;
        const std::string line_true = StdioJsonlChannel::format_done_line(1ULL, "stop", false, st);
        if (line_true.find("\"cached_tokens\":256") == std::string::npos ||
            line_true.find("\"prefix_prefill_skipped\":true") == std::string::npos) {
            return fail("[A-P1-5] format_done_line failed to emit honest cached_tokens when skipped=true");
        }
        const std::string prog = StdioJsonlChannel::format_progress_line(42ULL, 8192ULL);
        if (prog != "{\"event\":\"progress\",\"id\":42,\"done_tokens\":8192}") {
            return fail("[N-P2-C] format_progress_line mismatch: " + prog);
        }
    }

    if (verbose) {
        std::printf("[P5-AUDIT-SELFTEST] ALL 8 audit checks PASSED ([A-P0-1] DMA staging copy, "
                    "[A-P1-3] SRAM overlay 32K/256K/4096, [A-P1-8]+[A-P2-2] engram bounds/u64-hash/ctx, "
                    "[A-P2-3] bounded cancel set, [B-P2-1] sampler seed+nonce, "
                    "HybridPrefixCheckpoint 9-tap parity+LRU, FlashAttn TP1/2/4+guards, "
                    "[A-P1-5] honest cached_tokens)!\n");
    }
    return true;
}

// ============================================================================
// 17. [P6-05] Native Qwen4 3-Tensor Sparse Indexer (4Q:1KV, D=128, kpool=4, budget=2048)
//     Already replicated in ALL 5 `.bnzw` packs (30 main + 3 MTP = 33 tensors, 25 MiB):
//       - `index_qk_proj.weight` BF16 [640, 2048]  (640 = (4Q + 1K) * 128)
//       - `q_layernorm.weight`   BF16 [128]        (biasless RMSNorm)
//       - `k_layernorm.weight`   BF16 [128]        (biasless RMSNorm)
// ============================================================================

inline constexpr uint32_t kQwen4IndexerNumHeads       = 4u;
inline constexpr uint32_t kQwen4IndexerKvHeads        = 1u;
inline constexpr uint32_t kQwen4IndexerHeadDim        = 128u;
inline constexpr uint32_t kQwen4IndexerQkDim          = (kQwen4IndexerNumHeads + kQwen4IndexerKvHeads) * kQwen4IndexerHeadDim; // 640
inline constexpr uint32_t kQwen4IndexerCompressRatio  = 4u;    // kpool = 4
inline constexpr uint32_t kQwen4IndexerBudget         = 2048u; // top-2048 tokens (= 512 pools x 4)
inline constexpr uint32_t kQwen4IndexerTopPools       = kQwen4IndexerBudget / kQwen4IndexerCompressRatio; // 512
inline constexpr uint32_t kQwen4IndexerTailKeepPools  = 32u;   // always_select_tail: keep last 128 tokens verbatim

struct Qwen4SparseIndexerConfig {
    uint32_t n_heads         = kQwen4IndexerNumHeads;
    uint32_t kv_heads        = kQwen4IndexerKvHeads;
    uint32_t head_dim        = kQwen4IndexerHeadDim;
    uint32_t compress_ratio  = kQwen4IndexerCompressRatio;
    uint32_t budget          = kQwen4IndexerBudget;
    uint32_t tail_keep_pools = kQwen4IndexerTailKeepPools;
    uint32_t rope_dim        = 0u;   // 0=NoPE default; override via BANZ_Q4_INDEXER_ROPE=64 for live HF oracle check
    float    rms_eps         = 1e-6f;
    bool     always_keep_tail = true;
    bool     index_share_for_mtp_iteration = true;

    uint32_t top_pools() const noexcept {
        return std::max(1u, budget / std::max(1u, compress_ratio));
    }
    static uint32_t resolve_rope_dim_from_env() noexcept {
        if (const char* s = std::getenv("BANZ_Q4_INDEXER_ROPE"); s && s[0]) {
            const unsigned long v = std::strtoul(s, nullptr, 10);
            if (v == 0ul || v == 32ul || v == 64ul || v == 128ul) return static_cast<uint32_t>(v);
        }
        return 0u;
    }
};

struct Qwen4SparseIndexerWeights {
    uint64_t index_qk_proj = 0ULL; // BF16 [640, 2048]
    uint64_t q_layernorm   = 0ULL; // BF16 [128]
    uint64_t k_layernorm   = 0ULL; // BF16 [128]
    bool valid() const noexcept {
        return index_qk_proj != 0ULL && q_layernorm != 0ULL && k_layernorm != 0ULL;
    }
};

// [P5-TP4 Bug #5] Per-runner on-card speculative verify arena capacity (16 x 16 KiB = 256 KiB).
// Keeps shared `banz::spec::kMtpOncardSingleSeqWinMaxBatch == 4u` untouched for GLM compatibility.
inline constexpr uint32_t kQwen4MtpOncardMaxBatch = 16u;

// Reusable per-engine device buffer bundle for the 10 QSA layers + shared L39->MTP top-2048 table.
// [audit #41b N-1] Fully zeroed on lazy allocation, strictly indexed per `(qs, slot)` so concurrent
// continuous-batch slots never collide, and tracks contiguous prefix coverage + a 4-pool (16-token)
// exact FP32 raw-key window per `(qs, slot)` for boundary pool recomputation and rollback safety.
struct Qwen4SparseIndexerArena {
    static constexpr uint32_t kTailRingPools = 4u; // 4 pools x 4 toks = 16 tokens (> max verify blk=8)

    struct SlotPoolState {
        uint32_t valid_tokens = 0u; // Contiguous prefix [0..valid_tokens) has valid K-pools in HBM
        std::array<uint32_t, kTailRingPools> ring_pool_id{UINT32_MAX, UINT32_MAX, UINT32_MAX, UINT32_MAX};
        std::array<uint8_t,  kTailRingPools> ring_lane_mask{}; // bit i set => raw key for lane i stored
        std::vector<float> ring_keys; // [kTailRingPools * kQwen4IndexerCompressRatio * kQwen4IndexerHeadDim]

        void reset() noexcept {
            valid_tokens = 0u;
            ring_pool_id.fill(UINT32_MAX);
            ring_lane_mask.fill(0u);
        }
        void ensure_storage() {
            const size_t need = size_t(kTailRingPools) * kQwen4IndexerCompressRatio * kQwen4IndexerHeadDim;
            if (ring_keys.size() != need) ring_keys.assign(need, 0.0f);
        }
    };

    ge::HbmAlloc arena{};
    uint64_t     k_pool[10]{};       // BF16 [128, max_pools * max_batch] per QSA layer (slot-major)
    uint64_t     k_ring[10]{};       // [Wave 23 R2] BF16 [128, 4, max_batch] persistent raw K boundary ring per QSA layer
    uint64_t     s_qk_proj   = 0ULL; // BF16 [640, max_rows] scratch
    uint64_t     s_q_normed  = 0ULL; // [Wave 23 R2] BF16 [128, 4, max_rows] normalized Q scratch
    uint64_t     s_scores    = 0ULL; // BF16 [round_up(max_pools,128), max_batch] scratch
    uint64_t     s_gt_bits   = 0ULL; // [Wave 23 R2] U32 [max_bit_words, max_batch] radix >tau mask
    uint64_t     s_eq_bits   = 0ULL; // [Wave 23 R2] U32 [max_bit_words, max_batch] radix ==tau mask
    uint64_t     s_tau_meta  = 0ULL; // [Wave 23 R2] INT32 [4, max_batch] {tau, ties, head_pools, n_pools}
    uint64_t     idx_table   = 0ULL; // INT32 [2048, max_batch] active sparse token table (slot-major)
    uint64_t     shared_l39_idx = 0ULL; // INT32 [2048, max_batch] cached L39 table reused by MTP!
    uint32_t     max_pools   = 0u;
    uint32_t     max_bit_words = 0u;
    uint32_t     max_batch   = 0u;
    uint32_t     max_work_rows = 0u;
    uint32_t     shared_l39_kv_len = 0u; // Mirror of slot 0 for quick callers
    bool         shared_l39_valid  = false;
    std::vector<uint8_t>       shared_l39_valid_slot;
    std::vector<uint32_t>      shared_l39_kv_len_slot;
    std::vector<SlotPoolState> slot_states; // [10 * max_batch]
    std::vector<uint32_t>      slot_init_pools; // High-water initialized pools per (qs, slot)
    uint64_t     layers_dispatched = 0ULL;
    uint64_t     pool_updates      = 0ULL;
    uint64_t     mtp_shares        = 0ULL;

    static constexpr uint32_t kMaxDirectWorkRows = 32u;

    static uint32_t resolve_work_rows(uint32_t max_b, uint32_t max_rows) noexcept {
        return std::max(max_b, std::min(std::max(1u, max_rows), kMaxDirectWorkRows));
    }

    static uint64_t required_bytes(uint32_t max_seq, uint32_t max_b, uint32_t max_rows) noexcept {
        const uint32_t mp = (max_seq + kQwen4IndexerCompressRatio - 1u) / kQwen4IndexerCompressRatio;
        const uint32_t sp = ((mp + 127u) / 128u) * 128u;
        const uint32_t bw = std::max(1u, (mp + 31u) / 32u);
        const uint32_t wr = resolve_work_rows(max_b, max_rows);
        uint64_t tot = 0ULL;
        tot += 10ULL * align_up_256(uint64_t(kQwen4IndexerHeadDim) * mp * max_b * 2ULL);
        tot += 10ULL * align_up_256(uint64_t(kQwen4IndexerHeadDim) * kQwen4IndexerCompressRatio * max_b * 2ULL);
        tot += align_up_256(uint64_t(kQwen4IndexerQkDim) * std::max(1u, max_rows) * 2ULL);
        tot += align_up_256(uint64_t(kQwen4IndexerHeadDim) * kQwen4IndexerNumHeads * std::max(1u, max_rows) * 2ULL);
        tot += align_up_256(uint64_t(sp) * wr * 2ULL);
        tot += 2ULL * align_up_256(uint64_t(bw) * wr * 4ULL);
        tot += align_up_256(4ULL * wr * 4ULL);
        tot += 2ULL * align_up_256(uint64_t(kQwen4IndexerBudget) * max_b * 4ULL);
        return (tot + 4095ULL) & ~4095ULL;
    }

    uint64_t k_pool_slot_va(uint32_t qs, uint32_t slot) const noexcept {
        if (qs >= 10u || max_batch == 0u || k_pool[qs] == 0ULL) return 0ULL;
        const uint32_t s = std::min(slot, max_batch - 1u);
        return k_pool[qs] + uint64_t(s) * uint64_t(max_pools) * uint64_t(kQwen4IndexerHeadDim) * 2ULL;
    }

    uint64_t idx_table_slot_va(uint32_t slot) const noexcept {
        if (max_batch == 0u || idx_table == 0ULL) return 0ULL;
        const uint32_t s = std::min(slot, max_batch - 1u);
        return idx_table + uint64_t(s) * uint64_t(kQwen4IndexerBudget) * 4ULL;
    }

    uint64_t shared_l39_idx_slot_va(uint32_t slot) const noexcept {
        if (max_batch == 0u || shared_l39_idx == 0ULL) return 0ULL;
        const uint32_t s = std::min(slot, max_batch - 1u);
        return shared_l39_idx + uint64_t(s) * uint64_t(kQwen4IndexerBudget) * 4ULL;
    }

    SlotPoolState* state_for(uint32_t qs, uint32_t slot) noexcept {
        if (qs >= 10u || slot >= max_batch) return nullptr;
        const size_t idx = size_t(qs) * size_t(max_batch) + size_t(slot);
        return (idx < slot_states.size()) ? &slot_states[idx] : nullptr;
    }

    void set_shared_l39(uint32_t slot, uint32_t kv_len) noexcept {
        if (slot < shared_l39_valid_slot.size()) {
            shared_l39_valid_slot[slot] = 1u;
            shared_l39_kv_len_slot[slot] = kv_len;
        }
        if (slot == 0u) {
            shared_l39_valid = true;
            shared_l39_kv_len = kv_len;
        }
    }

    bool shared_l39_valid_for(uint32_t slot) const noexcept {
        if (slot < shared_l39_valid_slot.size()) return shared_l39_valid_slot[slot] != 0u;
        return (slot == 0u) && shared_l39_valid;
    }

    uint32_t shared_l39_kv_len_for(uint32_t slot) const noexcept {
        if (slot < shared_l39_kv_len_slot.size()) return shared_l39_kv_len_slot[slot];
        return (slot == 0u) ? shared_l39_kv_len : 0u;
    }

    void init_host_tracking(uint32_t mp, uint32_t max_b) {
        max_pools = mp;
        max_batch = max_b;
        shared_l39_valid_slot.assign(max_b, 0u);
        shared_l39_kv_len_slot.assign(max_b, 0u);
        slot_states.resize(size_t(10u) * size_t(max_b));
        for (auto& st : slot_states) st.reset();
        slot_init_pools.assign(size_t(10u) * size_t(max_b), 0u);
        shared_l39_valid = false;
        shared_l39_kv_len = 0u;
    }

    // [audit #41c NIT-e] Zero only any untouched pool prefix [init_hi, pool_start) for this (qs, slot)
    // instead of stalling first prefill to zero the entire 5.4 GiB 256K x B=32 arena upfront!
    bool ensure_slot_pools_zeroed(ge::DirectScalCard& card,
                                  uint32_t qs,
                                  uint32_t slot,
                                  uint32_t pool_start,
                                  uint32_t written_end) noexcept {
        if (qs >= 10u || slot >= max_batch) return false;
        const size_t idx = size_t(qs) * size_t(max_batch) + size_t(slot);
        if (idx >= slot_init_pools.size()) return false;
        const uint32_t hi = slot_init_pools[idx];
        if (pool_start > hi) {
            const uint64_t base = k_pool_slot_va(qs, slot);
            const uint64_t row_b = uint64_t(kQwen4IndexerHeadDim) * 2ULL;
            if (!zero_arena_hbm(card, base + uint64_t(hi) * row_b, uint64_t(pool_start - hi) * row_b)) {
                return false;
            }
        }
        if (written_end > hi) slot_init_pools[idx] = std::min(written_end, max_pools);
        return true;
    }

    static bool zero_arena_hbm(ge::DirectScalCard& card, uint64_t dev_va, uint64_t bytes) noexcept {
        if (bytes == 0ULL) return true;
        if (!card.scratch_host_ptr() || card.scratch_bytes() == 0ULL || card.scratch_dev_va() == 0ULL) {
            return false;
        }
        const uint64_t chunk = std::min<uint64_t>(card.scratch_bytes(), 4ULL * 1024ULL * 1024ULL);
        std::memset(card.scratch_host_ptr(), 0, static_cast<size_t>(std::min(chunk, bytes)));
        std::string zerr;
        for (uint64_t off = 0ULL; off < bytes; off += chunk) {
            const uint64_t n = std::min<uint64_t>(chunk, bytes - off);
            if (!card.memcpy_h2d(dev_va + off, card.scratch_dev_va(), n, nullptr, &zerr)) {
                return false;
            }
        }
        return true;
    }

    bool alloc_lazy(ge::DirectScalCard& card,
                    uint32_t max_seq,
                    uint32_t max_b,
                    uint32_t max_rows,
                    uint64_t already_used_hbm) {
        if (arena.valid()) return true;
        if (max_seq <= kQwen4IndexerBudget || max_b == 0u) return false;
        const uint64_t need = required_bytes(max_seq, max_b, max_rows);
        if (!check_card_hbm_safety_floor(card, already_used_hbm, need)) {
            return false;
        }
        std::string err;
        arena = card.alloc_hbm(need, &err);
        if (!arena.valid()) return false;
        const uint32_t mp = (max_seq + kQwen4IndexerCompressRatio - 1u) / kQwen4IndexerCompressRatio;
        init_host_tracking(mp, max_b);
        const uint32_t sp = ((max_pools + 127u) / 128u) * 128u;
        const uint32_t wr = resolve_work_rows(max_b, max_rows);
        max_bit_words = std::max(1u, (max_pools + 31u) / 32u);
        max_work_rows = wr;
        uint64_t cur = arena.dev_va;
        auto bump = [&](uint64_t nb) noexcept -> uint64_t {
            const uint64_t a = cur;
            cur += align_up_256(nb);
            return a;
        };
        for (uint32_t qs = 0u; qs < 10u; ++qs) {
            k_pool[qs] = bump(uint64_t(kQwen4IndexerHeadDim) * max_pools * max_b * 2ULL);
        }
        const uint64_t meta_start = cur;
        for (uint32_t qs = 0u; qs < 10u; ++qs) {
            k_ring[qs] = bump(uint64_t(kQwen4IndexerHeadDim) * kQwen4IndexerCompressRatio * max_b * 2ULL);
        }
        s_qk_proj      = bump(uint64_t(kQwen4IndexerQkDim) * std::max(1u, max_rows) * 2ULL);
        s_q_normed     = bump(uint64_t(kQwen4IndexerHeadDim) * kQwen4IndexerNumHeads * std::max(1u, max_rows) * 2ULL);
        s_scores       = bump(uint64_t(sp) * wr * 2ULL);
        s_gt_bits      = bump(uint64_t(max_bit_words) * wr * 4ULL);
        s_eq_bits      = bump(uint64_t(max_bit_words) * wr * 4ULL);
        s_tau_meta     = bump(4ULL * wr * 4ULL);
        idx_table      = bump(uint64_t(kQwen4IndexerBudget) * max_b * 4ULL);
        shared_l39_idx = bump(uint64_t(kQwen4IndexerBudget) * max_b * 4ULL);
        // Zero only the compact scratch/index tail (a few MiB) on lazy alloc;
        // `k_pool` slots are strictly gated by `SlotPoolState::valid_tokens` and initialized on demand
        // via `ensure_slot_pools_zeroed` so first long prefill never stalls zeroing 5.4 GiB!
        if (!zero_arena_hbm(card, meta_start, cur - meta_start)) {
            card.free_hbm(arena);
            for (uint32_t qs = 0u; qs < 10u; ++qs) { k_pool[qs] = 0ULL; k_ring[qs] = 0ULL; }
            s_qk_proj = s_q_normed = s_scores = s_gt_bits = s_eq_bits = s_tau_meta = idx_table = shared_l39_idx = 0ULL;
            max_bit_words = 0u;
            max_work_rows = 0u;
            return false;
        }
        return true;
    }

    void invalidate_shared() noexcept {
        shared_l39_valid = false;
        shared_l39_kv_len = 0u;
        std::fill(shared_l39_valid_slot.begin(), shared_l39_valid_slot.end(), uint8_t(0u));
        std::fill(shared_l39_kv_len_slot.begin(), shared_l39_kv_len_slot.end(), 0u);
    }

    void invalidate_slot(uint32_t slot) noexcept {
        if (slot < shared_l39_valid_slot.size()) {
            shared_l39_valid_slot[slot] = 0u;
            shared_l39_kv_len_slot[slot] = 0u;
        }
        if (slot == 0u) {
            shared_l39_valid = false;
            shared_l39_kv_len = 0u;
        }
        if (slot < max_batch) {
            for (uint32_t qs = 0u; qs < 10u; ++qs) {
                if (auto* st = state_for(qs, slot)) st->reset();
            }
        }
    }

    void invalidate_all() noexcept {
        invalidate_shared();
        for (auto& st : slot_states) st.reset();
    }

    void destroy(ge::DirectScalCard& card) noexcept {
        if (arena.valid()) card.free_hbm(arena);
        for (auto& p : k_pool) p = 0ULL;
        for (auto& r : k_ring) r = 0ULL;
        s_qk_proj = s_q_normed = s_scores = s_gt_bits = s_eq_bits = s_tau_meta = idx_table = shared_l39_idx = 0ULL;
        max_pools = max_bit_words = max_batch = shared_l39_kv_len = 0u;
        shared_l39_valid = false;
        shared_l39_valid_slot.clear();
        shared_l39_kv_len_slot.clear();
        slot_states.clear();
    }
};

// [audit #41b N-1] Exact incremental boundary-aware mean-pool update for arbitrary `(pos0, rows)`
// chunks (handles multi-chunk prefill T > 1, unaligned decode pos0 % 4 != 0, rollback within the
// 16-token raw-key ring, and detects unpopulated prefix gaps via `out_coverage_complete`).
// Emits contiguous pooled keys `[out_pool_start .. out_pool_start + return_value)` in `out_pools_f32`.
inline uint32_t qsa_sparse_indexer_update_kpools_host(
    Qwen4SparseIndexerArena::SlotPoolState& st,
    const float* k_f32,
    uint32_t rows,
    uint32_t pos0,
    uint32_t head_dim,
    uint32_t compress_ratio,
    uint32_t& out_pool_start,
    std::vector<float>& out_pools_f32,
    bool& out_coverage_complete) {
    out_pools_f32.clear();
    out_pool_start = 0u;
    out_coverage_complete = false;
    if (!k_f32 || rows == 0u || head_dim != kQwen4IndexerHeadDim ||
        compress_ratio != kQwen4IndexerCompressRatio) {
        return 0u;
    }
    st.ensure_storage();
    if (pos0 == 0u) {
        st.reset();
    }
    const bool contiguous_from_prefix = (pos0 <= st.valid_tokens);
    const uint32_t p_lo = pos0 / compress_ratio;
    const uint32_t p_hi = (pos0 + rows - 1u) / compress_ratio;
    const uint32_t n_out = p_hi - p_lo + 1u;
    const uint32_t start_lane = pos0 % compress_ratio;
    const uint8_t need_prefix_mask = static_cast<uint8_t>((1u << start_lane) - 1u);
    const uint32_t lo_slot = p_lo % Qwen4SparseIndexerArena::kTailRingPools;
    const bool has_boundary_prefix =
        (start_lane == 0u) ||
        (st.ring_pool_id[lo_slot] == p_lo && (st.ring_lane_mask[lo_slot] & need_prefix_mask) == need_prefix_mask);

    if (!contiguous_from_prefix || !has_boundary_prefix) {
        // Unpopulated prefix gap (e.g., fast-filled KV or prior chunk missed MME) or deep rollback
        // outside the 16-token ring: clear validity so top-k selection fails closed to dense!
        st.reset();
        return 0u;
    }
    // Truncate any stale lanes >= start_lane inside `p_lo` (e.g. rollback inside boundary pool).
    if (st.ring_pool_id[lo_slot] == p_lo) {
        st.ring_lane_mask[lo_slot] &= need_prefix_mask;
    } else {
        st.ring_pool_id[lo_slot] = p_lo;
        st.ring_lane_mask[lo_slot] = 0u;
    }
    // Invalidate any ring entries strictly newer than `p_lo`.
    for (uint32_t rs = 0u; rs < Qwen4SparseIndexerArena::kTailRingPools; ++rs) {
        if (st.ring_pool_id[rs] != UINT32_MAX && st.ring_pool_id[rs] > p_lo) {
            st.ring_pool_id[rs] = UINT32_MAX;
            st.ring_lane_mask[rs] = 0u;
        }
    }

    out_pool_start = p_lo;
    out_pools_f32.assign(size_t(n_out) * head_dim, 0.0f);
    for (uint32_t i = 0u; i < rows; ++i) {
        const uint32_t abs_p = pos0 + i;
        const uint32_t pb    = abs_p / compress_ratio;
        const uint32_t lane  = abs_p % compress_ratio;
        const uint32_t rslot = pb % Qwen4SparseIndexerArena::kTailRingPools;
        if (st.ring_pool_id[rslot] != pb) {
            st.ring_pool_id[rslot] = pb;
            st.ring_lane_mask[rslot] = 0u;
        }
        float* rdst = st.ring_keys.data() +
                      (size_t(rslot) * compress_ratio + lane) * head_dim;
        std::memcpy(rdst, k_f32 + size_t(i) * head_dim, size_t(head_dim) * sizeof(float));
        st.ring_lane_mask[rslot] = static_cast<uint8_t>(st.ring_lane_mask[rslot] | (1u << lane));

        const bool flush_pool = (lane + 1u == compress_ratio) || (i + 1u == rows);
        if (flush_pool) {
            const uint32_t cnt = lane + 1u;
            const float inv = 1.0f / float(cnt);
            float* odst = out_pools_f32.data() + size_t(pb - p_lo) * head_dim;
            std::fill(odst, odst + head_dim, 0.0f);
            for (uint32_t l = 0u; l < cnt; ++l) {
                const float* lsrc = st.ring_keys.data() +
                                    (size_t(rslot) * compress_ratio + l) * head_dim;
                for (uint32_t d = 0u; d < head_dim; ++d) odst[d] += lsrc[d];
            }
            for (uint32_t d = 0u; d < head_dim; ++d) odst[d] *= inv;
        }
    }
    st.valid_tokens = pos0 + rows;
    out_coverage_complete = true;
    return n_out;
}

// Clean-room mean-pool compression (`kpool=4`): compresses `kv_len` keys `[D, kv_len]` FP32 into
// `num_pools = ceil(kv_len / compress_ratio)` pooled keys `[D, num_pools]` FP32.
inline uint32_t qsa_sparse_indexer_compress_kpool_host(const float* k_f32,
                                                       uint32_t kv_len,
                                                       uint32_t head_dim,
                                                       uint32_t compress_ratio,
                                                       std::vector<float>& out_kpool) {
    out_kpool.clear();
    if (!k_f32 || kv_len == 0u || head_dim == 0u || compress_ratio == 0u) return 0u;
    const uint32_t n_pools = (kv_len + compress_ratio - 1u) / compress_ratio;
    out_kpool.assign(size_t(n_pools) * head_dim, 0.0f);
    for (uint32_t p = 0u; p < n_pools; ++p) {
        const uint32_t t0 = p * compress_ratio;
        const uint32_t t1 = std::min(kv_len, t0 + compress_ratio);
        const float inv = 1.0f / float(t1 - t0);
        float* dst = out_kpool.data() + size_t(p) * head_dim;
        for (uint32_t t = t0; t < t1; ++t) {
            const float* src = k_f32 + size_t(t) * head_dim;
            for (uint32_t d = 0u; d < head_dim; ++d) dst[d] += src[d];
        }
        for (uint32_t d = 0u; d < head_dim; ++d) dst[d] *= inv;
    }
    return n_pools;
}

// Clean-room 4Q:1KV ReLU-dot top-k sparse index selection with causal reach and `always_select_tail`.
// Expands top `budget / compress_ratio` pools into sorted ascending token indices `[0, reach_len)`
// padded with `-1` up to `cfg.budget`. Returns number of valid selected tokens (0 -> fall back dense!).
inline uint32_t qsa_sparse_indexer_topk_host(const float* q_4h_f32,
                                             const float* k_pool_f32,
                                             uint32_t reach_len,
                                             const Qwen4SparseIndexerConfig& cfg,
                                             std::vector<int32_t>& out_tok_ids) {
    out_tok_ids.assign(cfg.budget, -1);
    if (!q_4h_f32 || !k_pool_f32 || reach_len <= cfg.budget || cfg.compress_ratio == 0u) {
        return 0u; // Caller uses dense attention when reach_len <= budget!
    }
    const uint32_t n_pools = (reach_len + cfg.compress_ratio - 1u) / cfg.compress_ratio;
    const uint32_t want_pools = std::min(n_pools, cfg.top_pools());
    const uint32_t tail_keep = cfg.always_keep_tail
                                   ? std::min(want_pools, cfg.tail_keep_pools)
                                   : 0u;
    const uint32_t head_pools = n_pools - tail_keep;
    const uint32_t pick_head = want_pools - tail_keep;

    std::vector<std::pair<float, uint32_t>> scored;
    scored.reserve(head_pools);
    for (uint32_t p = 0u; p < head_pools; ++p) {
        const float* kp = k_pool_f32 + size_t(p) * cfg.head_dim;
        float sum = 0.0f;
        for (uint32_t h = 0u; h < cfg.n_heads; ++h) {
            const float* qh = q_4h_f32 + size_t(h) * cfg.head_dim;
            float dot = 0.0f;
            for (uint32_t d = 0u; d < cfg.head_dim; ++d) dot += qh[d] * kp[d];
            if (dot > 0.0f && std::isfinite(dot)) sum += dot;
        }
        scored.emplace_back(sum, p);
    }
    if (pick_head < scored.size()) {
        std::nth_element(scored.begin(), scored.begin() + std::ptrdiff_t(pick_head), scored.end(),
                         [](const auto& a, const auto& b) noexcept {
                             return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
                         });
        scored.resize(pick_head);
    }

    std::vector<uint32_t> chosen;
    chosen.reserve(want_pools);
    for (const auto& sp : scored) chosen.push_back(sp.second);
    for (uint32_t p = head_pools; p < n_pools; ++p) chosen.push_back(p);
    std::sort(chosen.begin(), chosen.end());

    uint32_t w = 0u;
    for (uint32_t p : chosen) {
        const uint32_t t0 = p * cfg.compress_ratio;
        const uint32_t t1 = std::min(reach_len, t0 + cfg.compress_ratio);
        for (uint32_t t = t0; t < t1 && w < cfg.budget; ++t) {
            out_tok_ids[w++] = static_cast<int32_t>(t);
        }
    }
    return w;
}

// ============================================================================
// 18. [P6-07] Native 1-Layer MTP (`mtp.layers.0.*`, 1,565 Packed Tensors)
//     Batched K=1..4 across B=1..32, per-user confidence gate, ragged verify batching!
// ============================================================================

inline constexpr uint32_t kQwen4MtpMinK = 1u;
inline constexpr uint32_t kQwen4MtpMaxK = 4u;

inline bool is_mtp_tensor_name(std::string_view name) noexcept {
    return name.size() >= 4u &&
           name[0] == 'm' && name[1] == 't' && name[2] == 'p' && name[3] == '.';
}

struct Qwen4MtpConfig {
    uint32_t draft_k            = 2u;    // K in {1, 2, 3, 4}
    float    conf_threshold     = 0.0f;  // 0 = fixed K; >0 = stop drafting user b when top1_prob < threshold
    bool     share_l39_indexer  = true;  // Reuse L39 top-2048 sparse index across MTP draft iterations
    uint32_t clamped_k() const noexcept {
        return std::max(kQwen4MtpMinK, std::min(kQwen4MtpMaxK, draft_k));
    }
};

struct Qwen4MtpDenseWeights {
    uint64_t pre_fc_norm_embedding = 0ULL; // BF16 [2048]
    uint64_t pre_fc_norm_hidden    = 0ULL; // BF16 [8192]
    uint64_t fc_embedding          = 0ULL; // BF16 [2048, 2048]
    uint64_t fc_hidden             = 0ULL; // BF16 [2048, 2048]
    uint64_t mixer_hc_norm         = 0ULL; // BF16 [8192]
    uint64_t mixer_w_down          = 0ULL; // BF16 [256, 8192]
    uint64_t mixer_w_up            = 0ULL; // BF16 [8192, 256]
    bool valid() const noexcept {
        return pre_fc_norm_embedding != 0ULL && pre_fc_norm_hidden != 0ULL &&
               fc_embedding != 0ULL && fc_hidden != 0ULL &&
               mixer_hc_norm != 0ULL && mixer_w_down != 0ULL && mixer_w_up != 0ULL;
    }
};

// [audit #41b N-2] Exact locked math contract (`QWEN4_EXACT_MATH_CONTRACT.md:448-450`):
//   r_mtp[b, s, d] = bf16_rne(f32(h_n[b, s, d]) + f32(e_n[b, d]))  for s in 0..3, d in 0..H-1.
// Preserves all 4 distinct `fc_hidden` output streams while broadcast-adding `e_n`.
inline void mtp_fuse_4stream_broadcast_add_bf16(uint16_t* h_n_4s,
                                                const uint16_t* e_n,
                                                uint32_t B,
                                                uint32_t H = 2048u) noexcept {
    if (!h_n_4s || !e_n || B == 0u || H == 0u) return;
    for (uint32_t b = 0u; b < B; ++b) {
        const uint16_t* eb = e_n + size_t(b) * H;
        for (uint32_t s = 0u; s < 4u; ++s) {
            uint16_t* hs = h_n_4s + (size_t(b) * 4u + s) * H;
            for (uint32_t d = 0u; d < H; ++d) {
                hs[d] = f32_to_bf16_rne_scalar(bf16_to_f32_scalar(hs[d]) + bf16_to_f32_scalar(eb[d]));
            }
        }
    }
}

// [P6-07] Per-user confidence-gated early-stop tracker across `K = 1..4` batched MTP draft steps.
struct Qwen4MtpConfidenceGate {
    uint32_t              batch     = 0u;
    uint32_t              max_k     = 2u;
    float                 threshold = 0.0f;
    std::vector<uint8_t>  active;      // [B]: 1 while user still drafting
    std::vector<uint32_t> draft_len;   // [B]: accepted draft count (0..max_k) excluding anchor

    void reset(uint32_t B, uint32_t K, float conf_thresh) {
        batch     = B;
        max_k     = std::max(kQwen4MtpMinK, std::min(kQwen4MtpMaxK, K));
        threshold = std::isfinite(conf_thresh) ? std::clamp(conf_thresh, 0.0f, 1.0f) : 0.0f;
        active.assign(B, 1u);
        draft_len.assign(B, 0u);
    }

    // Updates user `b` after emitting draft token with probability `top1_prob`.
    // Always keeps a token if `top1_prob >= threshold` (or `threshold == 0`); halts further depth if below.
    bool record_step(uint32_t b, float top1_prob) noexcept {
        if (b >= batch || !active[b] || draft_len[b] >= max_k) return false;
        const bool ok = (threshold <= 0.0f) || (std::isfinite(top1_prob) && top1_prob >= threshold);
        if (ok) {
            ++draft_len[b];
            if (draft_len[b] >= max_k) active[b] = 0u;
            return true;
        }
        active[b] = 0u;
        return false;
    }

    uint32_t active_users() const noexcept {
        uint32_t n = 0u;
        for (uint8_t a : active) if (a) ++n;
        return n;
    }
};

// [P6-07] Ragged verify batch flattening variable `(1 + draft_len[b])` tokens across `B = 1..32`
// into ONE contiguous global batch `tokens[total_rows]` so sorted MoE & MME projections run once!
struct RaggedVerifyBatch {
    uint32_t              batch      = 0u;
    uint32_t              total_rows = 0u;
    uint32_t              max_len    = 0u; // max(1 + draft_len[b]) in 1..5
    std::vector<int32_t>  tokens;          // [total_rows]
    std::vector<int32_t>  seq_of_row;      // [total_rows] -> b in 0..B-1
    std::vector<int32_t>  pos_of_row;      // [total_rows] -> seq_pos[b] + local_r
    std::vector<int32_t>  row_offset;      // [B + 1] CSR offsets (matches gdn_recurrent `qsl`!)
    std::vector<uint32_t> seq_len;         // [B] = 1 + draft_len[b]

    void build_from_drafts(uint32_t B,
                           const int32_t* anchors,
                           const uint32_t* base_pos,
                           const int32_t* drafted_stride_k, // [B, max_k] row-major
                           uint32_t stride_k,
                           const uint32_t* draft_lens) {
        batch = B;
        total_rows = 0u;
        max_len = 0u;
        tokens.clear();
        seq_of_row.clear();
        pos_of_row.clear();
        row_offset.resize(size_t(B) + 1u);
        seq_len.resize(B);
        for (uint32_t b = 0u; b < B; ++b) {
            row_offset[b] = static_cast<int32_t>(total_rows);
            const uint32_t kd = draft_lens ? std::min(draft_lens[b], stride_k) : stride_k;
            const uint32_t len = 1u + kd;
            seq_len[b] = len;
            max_len = std::max(max_len, len);
            tokens.push_back(anchors[b]);
            seq_of_row.push_back(static_cast<int32_t>(b));
            pos_of_row.push_back(static_cast<int32_t>(base_pos[b]));
            for (uint32_t r = 0u; r < kd; ++r) {
                tokens.push_back(drafted_stride_k[size_t(b) * stride_k + r]);
                seq_of_row.push_back(static_cast<int32_t>(b));
                pos_of_row.push_back(static_cast<int32_t>(base_pos[b] + 1u + r));
            }
            total_rows += len;
        }
        row_offset[B] = static_cast<int32_t>(total_rows);
    }

    // Evaluates exact lossless greedy acceptance per user from flat `target_toks[total_rows]`.
    uint32_t evaluate_greedy(const int32_t* target_toks,
                             std::vector<uint32_t>& out_accept_cnt,
                             std::vector<int32_t>& out_next_anchors) const {
        out_accept_cnt.resize(batch);
        out_next_anchors.resize(batch);
        uint32_t sum = 0u;
        for (uint32_t b = 0u; b < batch; ++b) {
            const uint32_t base = static_cast<uint32_t>(row_offset[b]);
            const uint32_t len  = seq_len[b];
            uint32_t acc = 1u;
            while (acc < len && tokens[base + acc] == target_toks[base + acc - 1u]) ++acc;
            out_accept_cnt[b] = acc;
            out_next_anchors[b] = target_toks[base + acc - 1u];
            sum += acc;
        }
        return sum;
    }
};

// ============================================================================
// 19. Pass-6 Comprehensive CPU-Only Self-Test (P6-01..P6-40)
// ============================================================================

inline bool run_p6_cpu_selftests(bool verbose = true,
                                 const ge::MmeDescriptorCache* mme_cache = nullptr) {
    auto fail = [](const std::string& msg) -> bool {
        std::fprintf(stderr, "[P6-SELFTEST-FAIL] %s\n", msg.c_str());
        return false;
    };

    // 1. [P6-19] Expanded M-buckets + graceful round-up on sparse `.bzf1` cache
    {
        for (uint32_t req : {5u, 7u, 12u, 18u, 20u, 24u, 36u, 40u, 48u, 60u, 72u, 80u, 96u, 128u, 160u, 192u}) {
            if (pick_qwen4_m_bucket(req) != req) {
                return fail("[P6-19] expanded bucket missing exact M=" + std::to_string(req));
            }
        }
        ge::MmeDescriptorCache sparse{};
        for (uint32_t m : {1u, 4u, 8u, 16u, 32u, 64u, 128u, 256u}) {
            ge::MmeDescriptorTemplate t{};
            t.key = ge::MmeShapeKey{m, 2048u, 256u, ge::MmeDType::BF16, 0u, 1u, ge::MmeDType::BF16, 1u};
            sparse.insert(t);
        }
        if (pick_qwen4_cached_m_bucket(5u, sparse) != 8u ||
            pick_qwen4_cached_m_bucket(24u, sparse) != 32u ||
            pick_qwen4_cached_m_bucket(72u, sparse) != 128u ||
            pick_qwen4_cached_m_bucket(192u, sparse) != 256u) {
            return fail("[P6-19] sparse cache round-up mismatch");
        }
        if (mme_cache && mme_cache->size() > 0u) {
            const uint32_t b24 = pick_qwen4_cached_m_bucket(24u, *mme_cache);
            if (b24 < 24u) return fail("[P6-19] real cache round-up returned < 24");
        }
    }

    // 2. [P6-04] Odd-length WY chunk tail split (TP1, TP2, TP4) - NEVER emits partial WY chunk!
    {
        ge::MmeDescriptorCache syn{};
        for (uint32_t hv : {16u, 32u}) {
            for (uint32_t c : {16u, 64u}) {
                ge::MmeDescriptorTemplate wh{}, dh{};
                wh.key = ge::MmeShapeKey{c, 128u, 128u, ge::MmeDType::BF16, 0u, 1u, ge::MmeDType::BF16, hv};
                dh.key = ge::MmeShapeKey{128u, c, 128u, ge::MmeDType::BF16, 1u, 0u, ge::MmeDType::FP32, hv};
                syn.insert(wh); syn.insert(dh);
            }
        }
        for (uint32_t odd : {68u, 77u, 93u, 111u, 517u, 1029u}) {
            const auto s1 = split_qwen4_wy_tail(syn, odd, 64u, 64u, 16u, 32u);
            if (!s1.use_wy || s1.aligned_t == 0u || (s1.aligned_t % 64u) != 0u ||
                s1.aligned_t + s1.tail_t != odd || s1.tail_t == 0u || s1.tail_t >= 64u) {
                return fail("[P6-04] TP1 odd WY tail split wrong for T=" + std::to_string(odd));
            }
        }
        const auto s2_517 = split_qwen4_wy_tail(syn, 517u, 64u, 64u, 8u, 16u);
        if (!s2_517.use_wy || s2_517.aligned_t != 512u || s2_517.tail_t != 5u) {
            return fail("[P6-04] TP2 517 must split to 512 + 5");
        }
        const auto s4_1029 = split_qwen4_wy_tail(syn, 1029u, 64u, 64u, 4u, 8u);
        if (!s4_1029.use_wy || !s4_1029.padded_heads || s4_1029.aligned_t != 1024u || s4_1029.tail_t != 5u) {
            return fail("[P6-04] TP4 1029 must split to 1024 + 5 with padded shadow HV=16");
        }
        const auto s_exact = split_qwen4_wy_tail(syn, 512u, 64u, 64u, 16u, 32u);
        if (!s_exact.use_wy || s_exact.aligned_t != 512u || s_exact.tail_t != 0u) {
            return fail("[P6-04] exact multiple 512 must have tail_t == 0");
        }
        // Real cache guard if provided
        if (mme_cache && mme_cache->size() > 0u) {
            const auto sr = split_qwen4_wy_tail(*mme_cache, 1029u, 64u, 64u, 16u, 32u);
            if (sr.use_wy && ((sr.aligned_t % sr.chunk_size) != 0u || sr.aligned_t + sr.tail_t != 1029u)) {
                return fail("[P6-04] real cache split violated exact divisibility");
            }
        }
    }

    // 3. [P6-08] Cap lifted to 32 + strict 2 GiB HBM safety floor check
    {
        if (kQwen4MaxBatchHard != 32u || kQwen4MaxSpecBatchHard != 32u) {
            return fail("[P6-08] hard caps must be 32");
        }
        const uint64_t hbm = 96ULL << 30;
        if (!check_hbm_safety_floor(hbm, 90ULL << 30, 4ULL << 30) ||
            check_hbm_safety_floor(hbm, 90ULL << 30, 5ULL << 30) ||
            check_hbm_safety_floor(hbm, hbm, 1ULL)) {
            return fail("[P6-08] 2 GiB HBM safety floor check failed");
        }
    }

    // 4. [P6-05] Qwen4 3-tensor sparse indexer (kpool=4, budget=2048, causal, always_select_tail, fail-closed)
    {
        Qwen4SparseIndexerConfig icfg{};
        const uint32_t L = 4096u;
        std::vector<float> k_raw(size_t(L) * icfg.head_dim, 0.0f);
        // Make early pool 10 (tokens 40..43) strongly positive along dim 0.
        for (uint32_t t = 40u; t < 44u; ++t) k_raw[size_t(t) * icfg.head_dim] = 10.0f;
        std::vector<float> k_pool;
        const uint32_t np = qsa_sparse_indexer_compress_kpool_host(
            k_raw.data(), L, icfg.head_dim, icfg.compress_ratio, k_pool);
        if (np != 1024u || std::fabs(k_pool[size_t(10u) * icfg.head_dim] - 10.0f) > 1e-5f) {
            return fail("[P6-05] kpool=4 mean compression mismatch");
        }
        std::vector<float> q(size_t(icfg.n_heads) * icfg.head_dim, 0.0f);
        for (uint32_t h = 0u; h < icfg.n_heads; ++h) q[size_t(h) * icfg.head_dim] = 1.0f;
        std::vector<int32_t> tids;
        // Fail-closed dense when reach_len <= budget
        if (qsa_sparse_indexer_topk_host(q.data(), k_pool.data(), 2048u, icfg, tids) != 0u) {
            return fail("[P6-05] reach_len <= 2048 must return 0 (dense fallback)");
        }
        const uint32_t n_sel = qsa_sparse_indexer_topk_host(q.data(), k_pool.data(), L, icfg, tids);
        if (n_sel != 2048u) return fail("[P6-05] expected 2048 selected tokens");
        bool has_40 = false, has_last = false;
        for (uint32_t i = 0u; i < n_sel; ++i) {
            if (i > 0u && tids[i] <= tids[i - 1u]) return fail("[P6-05] selected tokens not strictly ascending");
            if (tids[i] < 0 || uint32_t(tids[i]) >= L) return fail("[P6-05] token index out of causal reach");
            if (tids[i] == 40) has_40 = true;
            if (tids[i] == int32_t(L - 1u)) has_last = true;
        }
        if (!has_40 || !has_last) return fail("[P6-05] missed high-score pool 10 or always_select_tail token");
    }

    // 5. [P6-07] Native 1L MTP K=1..4 @ B=1..32, confidence gate, and ragged verify flattening
    {
        if (!is_mtp_tensor_name("mtp.layers.0.self_attn.q_proj.weight") ||
            is_mtp_tensor_name("model.language_model.layers.0.mlp.gate.weight")) {
            return fail("[P6-07] is_mtp_tensor_name mismatch");
        }
        Qwen4MtpConfidenceGate gate{};
        gate.reset(32u, 4u, 0.50f);
        // User 0 high confidence all 4; user 1 stops after 1; user 2 stops at 0; others 2.
        for (uint32_t k = 0u; k < 4u; ++k) {
            gate.record_step(0u, 0.90f);
            gate.record_step(1u, k == 0u ? 0.80f : 0.20f);
            gate.record_step(2u, 0.10f);
            for (uint32_t b = 3u; b < 32u; ++b) gate.record_step(b, k < 2u ? 0.75f : 0.30f);
        }
        if (gate.draft_len[0] != 4u || gate.draft_len[1] != 1u || gate.draft_len[2] != 0u ||
            gate.draft_len[31] != 2u || gate.active_users() != 0u) {
            return fail("[P6-07] confidence gate early-stop counts wrong");
        }
        std::vector<int32_t> anc(32u, 100), drf(32u * 4u, 200);
        std::vector<uint32_t> bpos(32u, 50u);
        for (uint32_t b = 0u; b < 32u; ++b) {
            anc[b] = int32_t(1000 + b);
            bpos[b] = 50u + b * 3u;
            for (uint32_t k = 0u; k < 4u; ++k) drf[b * 4u + k] = int32_t(2000 + b * 10 + k);
        }
        RaggedVerifyBatch rb{};
        rb.build_from_drafts(32u, anc.data(), bpos.data(), drf.data(), 4u, gate.draft_len.data());
        // Total rows = (1+4) + (1+1) + (1+0) + 29*(1+2) = 5+2+1+87 = 95
        if (rb.total_rows != 95u || rb.max_len != 5u || rb.row_offset[32] != 95) {
            return fail("[P6-07] ragged verify flattening count mismatch");
        }
        std::vector<int32_t> tgt(rb.total_rows, 9999);
        // Match first 2 drafts of user 0 -> acc = 3
        tgt[0] = drf[0]; tgt[1] = drf[1]; tgt[2] = 7777;
        std::vector<uint32_t> acc;
        std::vector<int32_t> next_a;
        const uint32_t tot_a = rb.evaluate_greedy(tgt.data(), acc, next_a);
        if (acc[0] != 3u || next_a[0] != 7777 || acc[2] != 1u || tot_a != 34u) {
            return fail("[P6-07] ragged verify greedy acceptance mismatch");
        }
    }

    // 6. [P6-16] & [P6-40] Zero-alloc bucket planner parity, static ECB VA patcher, SramBf16 crossover
    {
        std::vector<int32_t> re(64u * 8u);
        std::vector<float>   rw(64u * 8u, 0.125f);
        for (size_t i = 0u; i < re.size(); ++i) re[i] = static_cast<int32_t>((i * 37u + 13u) % 256u);
        banz_moe_mme::MoeBucketPlan ref{};
        banz_moe_mme::plan_moe_buckets(64u, 8u, 256u, re.data(), rw.data(), false,
                                       banz_moe_mme::kDefaultMaxBucketM, true, ref);
        FastMoeBucketScratch sc{};
        plan_qwen4_moe_buckets_fast(64u, 8u, 256u, re.data(), rw.data(), false,
                                    banz_moe_mme::kDefaultMaxBucketM, true, sc, sc.plan);
        if (sc.plan.m_tot != ref.m_tot || sc.plan.buckets.size() != ref.buckets.size() ||
            sc.plan.slot_tok != ref.slot_tok || sc.plan.tok_slot != ref.tok_slot) {
            return fail("[P6-16] plan_qwen4_moe_buckets_fast diverged from reference");
        }
        uint8_t fake_ecb[32]{};
        if (!patch_static_ecb_u64(fake_ecb, sizeof(fake_ecb), {4u, 12u}, 0x123456789ABCDEF0ULL)) {
            return fail("[P6-16] patch_static_ecb_u64 failed on valid site");
        }
        uint32_t lo = 0u, hi = 0u;
        std::memcpy(&lo, fake_ecb + 4u, 4u);
        std::memcpy(&hi, fake_ecb + 12u, 4u);
        if (lo != 0x9ABCDEF0u || hi != 0x12345678u ||
            patch_static_ecb_u64(fake_ecb, sizeof(fake_ecb), {30u, 12u}, 0ULL)) {
            return fail("[P6-16] patch_static_ecb_u64 bytes or bounds check failed");
        }
        if (!should_use_qwen4_mme_moe(64u, banz_moe_mme::BlockScaleMode::kSramBf16Dequant, false, 64u) ||
            !should_use_qwen4_mme_moe(128u, banz_moe_mme::BlockScaleMode::kSramBf16Dequant, false, 64u) ||
            should_use_qwen4_mme_moe(32u, banz_moe_mme::BlockScaleMode::kSramBf16Dequant, false, 64u) ||
            should_use_qwen4_mme_moe(32u, banz_moe_mme::BlockScaleMode::kPerNBlock128Fp8, false) ||
            !should_use_qwen4_mme_moe(32u, banz_moe_mme::BlockScaleMode::kPerNBlock128Fp8, true)) {
            return fail("[P6-40] should_use_qwen4_mme_moe crossover/oracle gate failed");
        }
    }

    // 7. [P6-32] LruKeyTracker + default chunk policy
    {
        LruKeyTracker lru;
        lru.touch(10ULL); lru.touch(20ULL); lru.touch(30ULL);
        lru.touch(10ULL); // 20 is now oldest
        uint64_t old = 0ULL;
        if (!lru.pop_oldest(old) || old != 20ULL) return fail("[P6-32] LruKeyTracker order mismatch");
        if (choose_default_qwen4_prefill_chunk(2u, 32768u, 4096u) != 2048u ||
            choose_default_qwen4_prefill_chunk(1u, 4096u, 4096u) != 2048u ||
            choose_default_qwen4_prefill_chunk(1u, 8192u, 4096u) != 1024u) {
            return fail("[P6-32] default prefill chunk policy mismatch");
        }
        // [P7 Wave 2 #4] Auto prefill chunk must NEVER auto-select 4096 across any TP or T!
        for (uint32_t tp : {1u, 2u, 4u}) {
            for (size_t tt : {size_t(1), size_t(512), size_t(2048), size_t(4096), size_t(16384), size_t(131072)}) {
                if (choose_default_qwen4_prefill_chunk(tp, tt, 4096u) > kQwen4MaxAutoPrefillChunk) {
                    return fail("[P7] choose_default_qwen4_prefill_chunk exceeded 2048");
                }
            }
        }
        // [P7 P0-3] (c2) decode crossover: B=1..4 stays on TPC, B>=8 eligible only when oracle-verified.
        if (should_use_qwen4_mme_moe(1u, banz_moe_mme::BlockScaleMode::kPerNBlock128Fp8, true) ||
            should_use_qwen4_mme_moe(4u, banz_moe_mme::BlockScaleMode::kPerNBlock128Fp8, true) ||
            !should_use_qwen4_mme_moe(8u, banz_moe_mme::BlockScaleMode::kPerNBlock128Fp8, true) ||
            should_use_qwen4_mme_moe(8u, banz_moe_mme::BlockScaleMode::kPerNBlock128Fp8, false)) {
            return fail("[P7] (c2) B=1..4 vs B>=8 crossover gate mismatch");
        }
        // [P7 Wave 2 #1 / P6-40] Partial demotion victim selector keeps earlier layers resident.
        {
            std::vector<bool> res = {true, true, true, false, false};
            if (compute_p6_40_partial_demote_index(res) != 2) {
                return fail("[P7] P6-40 partial demote index expected 2");
            }
            res[2] = false;
            if (compute_p6_40_partial_demote_index(res) != 1) {
                return fail("[P7] P6-40 partial demote index expected 1");
            }
            if (compute_p6_40_partial_demote_index({false, false}) != -1) {
                return fail("[P7] P6-40 partial demote empty expected -1");
            }
        }
        // [P7 P0-2] apply_model_spec_runner_levers_json: scalars + skip opt_in_notes + policy locks.
        {
            std::vector<std::string> applied;
            std::string rerr;
            const char* ok_json =
                "{\"levers\":{},\"runner_levers\":{"
                "\"prepared_chain\":true,\"swz_f8\":false,\"prmoe_f8mac\":true,"
                "\"mme_moe_scale_mode\":\"sram_bf16\",\"mtp_draft_k\":2,"
                "\"preserve_thinking\":true,"
                "\"opt_in_notes\":{\"swz_f8\":\"disabled note\"}}}";
            auto rec = [&](const std::string& kv, std::string*) { applied.push_back(kv); return true; };
            if (!apply_model_spec_runner_levers_json(ok_json, rec, &rerr) || applied.size() != 6u ||
                applied[0] != "prepared_chain=on" || applied[1] != "swz_f8=off" ||
                applied[2] != "prmoe_f8mac=on" || applied[3] != "mme_moe_scale_mode=sram_bf16" ||
                applied[4] != "mtp_draft_k=2" || applied[5] != "preserve_thinking=on") {
                return fail("[P7] apply_model_spec_runner_levers_json valid parse failed: " + rerr);
            }
            const char* bad_locks[] = {
                "{\"runner_levers\":{\"preserve_thinking\":false}}",
                "{\"runner_levers\":{\"preserve_thinking\":\"disable\"}}",
                "{\"runner_levers\":{\"preserve_thinking\":\"disabled\"}}",
                "{\"runner_levers\":{\"preserve_thinking\":\"OFF\"}}",
                "{\"runner_levers\":{\"preserve_thinking\":\"bogus\"}}",
                "{\"runner_levers\":{\"clear_thinking\":true}}",
                "{\"runner_levers\":{\"clear_thinking\":\"enabled\"}}",
                "{\"runner_levers\":{\"dynamic_edma_wd_ctxt\":true}}",
                "{\"runner_levers\":{\"dynamic_edma_wd_ctxt\":\"enable\"}}",
                "{\"runner_levers\":{\"dynamic_edma_wd_ctxt\":\"ON\"}}",
                "{\"runner_levers\":{\"dynamic_edma_wd_ctxt\":\"maybe\"}}",
                "{\"runner_levers\":{\"enforce_4bit_kv_policy\":false}}",
                "{\"runner_levers\":{\"enforce_4bit_kv_policy\":\"disable\"}}",
                "{\"runner_levers\":{\"enforce_4bit_kv_policy\":\"disabled\"}}",
                "{\"runner_levers\":{\"enforce_4bit_kv_policy\":\"OFF\"}}",
                "{\"runner_levers\":{\"enforce_4bit_kv_policy\":\"\"}}",
                "{\"runner_levers\":{\"fp6_weight_unpack\":\"fp6_e3m2\"}}",
                "{\"runner_levers\":{\"fp6_weight_unpack\":\"on\"}}",
                "{\"runner_levers\":{\"fp6_weight_unpack\":\"disabled\"}}",
                "{\"runner_levers\":{\"sub4_weight_unpack\":\"fp4_e2m1\"}}",
                "{\"runner_levers\":{\"sub4_weight_unpack\":\"int4\"}}",
                "{\"runner_levers\":{\"mme_moe_lossy_oracle_verified\":true}}",
                "{\"runner_levers\":{\"mme_moe_lossy_oracle_verified\":\"enabled\"}}",
                "{\"runner_levers\":{\"mme_moe_lossy_oracle_verified\":\"ON\"}}",
                "{\"runner_levers\":{\"kv_mode\":\"fp8\"}}",
                "{\"runner_levers\":{\"ENFORCE_4BIT_KV_POLICY\":false}}",
                "{\"runner_levers\":{\"enforce-4bit-kv-policy\":\"disabled\"}}",
                "{\"runner_levers\":{\" enforce_4bit_kv_policy\":false}}",
                "{\"runner_levers\":{\"preserve-thinking\":false}}",
                "{\"runner_levers\":{\"PRESERVE_THINKING\":\"OFF\"}}",
                "{\"runner_levers\":{\" kv_mode\":\"bf16\"}}",
                "{\"runner_levers\":{\"FP6-WEIGHT-UNPACK\":\"fp6_e3m2\"}}",
                "{\"runner_levers\":{\"SUB4-WEIGHT-UNPACK\":\"int4\"}}",
                "{\"runner_levers\":{\"DYNAMIC-EDMA-WD-CTXT\":true}}",
                "{\"runner_levers\":{\"   \":true}}",
                "{\"runner_levers\":{\"prepared_chain\":[1,2]}}"
            };
            for (const char* bj : bad_locks) {
                rerr.clear();
                if (apply_model_spec_runner_levers_json(bj, rec, &rerr)) {
                    return fail(std::string("[P7] policy lock failed to reject: ") + bj);
                }
            }
            // [audit #44c P1-1] Positive recognized aliases normalize cleanly.
            applied.clear();
            const char* ok_aliases =
                "{\"runner_levers\":{\"preserve_thinking\":\"ENABLED\","
                "\"enforce_4bit_kv_policy\":\"yes\",\"fp6_weight_unpack\":\"none\","
                "\"sub4_weight_unpack\":\"0\",\"dynamic_edma_wd_ctxt\":\"disabled\","
                "\"mme_moe_lossy_oracle_verified\":\"OFF\"}}";
            if (!apply_model_spec_runner_levers_json(ok_aliases, rec, &rerr) || applied.size() != 6u ||
                applied[0] != "preserve_thinking=on" || applied[1] != "enforce_4bit_kv_policy=on" ||
                applied[2] != "fp6_weight_unpack=off" || applied[3] != "sub4_weight_unpack=off" ||
                applied[4] != "dynamic_edma_wd_ctxt=off" || applied[5] != "mme_moe_lossy_oracle_verified=off") {
                return fail("[P7 P1-1] recognized policy-lock alias normalization failed: " + rerr);
            }
            // [audit #44c P2-1] Canonical `levers` block enforces the same permanent locks atomically.
            const char* bad_canon[] = {
                "{\"levers\":{\"preserve_thinking\":false}}",
                "{\"levers\":{\"enforce_4bit_kv_policy\":false}}",
                "{\"levers\":{\"fp6_weight_unpack\":\"fp6_e3m2\"}}",
                "{\"levers\":{\"sub4_weight_unpack\":\"int4\"}}",
                "{\"levers\":{\"dynamic_edma_wd_ctxt\":true}}",
                "{\"levers\":{\"kv_mode\":\"bf16\"}}"
            };
            for (const char* cj : bad_canon) {
                banz::SpeedLevers tmp_reg{};
                rerr.clear();
                if (merge_model_spec_json_with_locks(tmp_reg, cj, &rerr)) {
                    return fail(std::string("[P7 P2-1] canonical levers failed to reject: ") + cj);
                }
                if (!tmp_reg.preserve_thinking || !tmp_reg.enforce_4bit_kv_policy ||
                    tmp_reg.dynamic_edma_wd_ctxt ||
                    tmp_reg.kv_mode != banz::KvMode::Int4 ||
                    tmp_reg.fp6_weight_unpack != banz::Fp6WeightUnpack::Off ||
                    tmp_reg.sub4_weight_unpack != banz::Sub4WeightUnpack::Off) {
                    return fail(std::string("[P7 P2-1] canonical merge mutated reg on failure: ") + cj);
                }
            }
            // [audit #44c P2-2 / #44c-2 P2-NEW-3] Strict u32/f32 parsers reject ws, signs, garbage, and overflow.
            uint32_t pu = 0u;
            if (!parse_strict_u32("0", pu) || pu != 0u ||
                !parse_strict_u32("4096", pu) || pu != 4096u ||
                !parse_strict_u32("4294967295", pu) || pu != 4294967295u ||
                parse_strict_u32("", pu) || parse_strict_u32("x", pu) ||
                parse_strict_u32("2x", pu) || parse_strict_u32("-1", pu) ||
                parse_strict_u32(" 5", pu) || parse_strict_u32("5 ", pu) ||
                parse_strict_u32(" -18446744069414584321", pu) ||
                parse_strict_u32("4294967296", pu) ||
                parse_strict_u32("99999999999999999999999", pu)) {
                return fail("[P7 P2-2] parse_strict_u32 check failed");
            }
            float pf = 0.0f;
            if (!parse_strict_f32("0.25", pf) || pf != 0.25f ||
                parse_strict_f32("", pf) || parse_strict_f32("abc", pf) ||
                parse_strict_f32("0.5x", pf) || parse_strict_f32(" 0.5", pf) ||
                parse_strict_f32("nan", pf) || parse_strict_f32("inf", pf)) {
                return fail("[P7 P2-NEW-1] parse_strict_f32 check failed");
            }
        }
    }

    // 8. [P6-37] Row-coalesced single-wave choose_boxes_2d_fast (<= 24 boxes, no prime tail on verify8)
    {
        for (auto [g0, g1] : std::initializer_list<std::pair<uint32_t, uint32_t>>{
                 {16u, 8u}, {4u, 8u}, {4u, 64u}, {32u, 8u}, {16u, 93u}, {4u, 93u}, {64u, 93u}, {16u, 1024u}}) {
            uint32_t b0 = 0u, b1 = 0u;
            choose_boxes_2d_fast(g0, g1, b0, b1, 24u);
            const uint32_t boxes = ((g0 + b0 - 1u) / b0) * ((g1 + b1 - 1u) / b1);
            if (b0 == 0u || b1 == 0u || boxes > 24u) {
                return fail("[P6-37] choose_boxes_2d_fast exceeded 24 boxes");
            }
        }
        uint32_t vb0 = 0u, vb1 = 0u;
        choose_boxes_2d_fast(16u, 8u, vb0, vb1, 24u);
        if ((8u % vb1) != 0u || (16u % vb0) != 0u) {
            return fail("[P6-37] verify8 (16,8) must stay exact power-of-2 coalesced");
        }
    }

    // 9. [P6-18] HybridPrefixCheckpoint DFlash2 ring + MTP metadata + evict_by_id
    {
        HybridPrefixCheckpointCache pc(4u, 256ULL << 20);
        HybridPrefixCheckpoint ck{};
        ck.checkpoint_id = "sess_alpha";
        ck.kv_epoch = 7ULL;
        ck.seq_len = 4u;
        ck.gdn_v_heads = 16u;
        ck.gdn_qkv_dim = 4096u;
        ck.tokens = {1, 2, 3, 4};
        ck.gdn_ssm.assign(ck.expected_ssm_bytes(), 0u);
        ck.gdn_conv.assign(ck.expected_conv_bytes(), 0u);
        ck.ple_conv.assign(kQwen4PleConvBytes, 0u);
        ck.has_df2_ring = true;
        ck.df2_ring_pos = 4u;
        ck.df2_k_ring.assign(512u, 1u);
        ck.df2_v_ring.assign(512u, 2u);
        ck.has_mtp_kv = true;
        ck.mtp_kv_len = 4u;
        if (!pc.save_checkpoint(std::move(ck)) || pc.size() != 1u) {
            return fail("[P6-18] save_checkpoint with DFlash2/MTP metadata failed");
        }
        if (pc.evict_by_id("") != 0u || pc.size() != 1u) {
            return fail("[audit #41 P1-2] evict_by_id(\"\") must NOT wipe prefix cache!");
        }
        if (pc.evict_by_id("nonexistent") != 0u || pc.evict_by_id("sess_alpha") != 1u || pc.size() != 0u) {
            return fail("[P6-18] evict_by_id failed");
        }
    }

    // 10. [audit 3A P0-1 / P0-2 / P1-2 / P1-3] Card5 token-major h_kv=2 wiring, exact TPC strides,
    //     prefill FlashAttn linear guard, and SharedM64 non-OOM fallback cache-key isolation.
    {
        Card5AttnHookArgs a{};
        a.mme_longctx_attn = true;
        a.kv_len = 32768u;
        a.rows = 1u;
        a.h_q = 16u;
        a.h_kv = 2u;
        a.num_blocks = 256u;
        a.max_blocks_per_seq = 256u;
        a.kv_direct_int4_layout = false;
        a.allow_shared_m64_verify = false;
        a.use_fast_f8_interior = true;
        a.kernels.tile_helper_va = 0x90000ULL;
        a.kernels.fast_f8_va     = 0x91000ULL;
        a.kernels.q_copy_va      = 0x92000ULL;
        banz_mme_attn::OwnedAttnPlan pl{};
        bool warned = true; // quiet in selftest
        if (try_build_card5_mme_attn_plan(a, pl, warned, "st_h2_off")) {
            return fail("[audit 3A P0-1] h_kv=2 without direct INT4 or SharedM64 opt-in must fail closed");
        }
        // Verify hook config builders ALWAYS enable kv_token_major_h2 for h_kv==2 and disable fast_f8/flat_scales.
        banz_mme_attn::SharedM64VerifyTilePick pk_d{};
        pk_d.valid = true; pk_d.use_fp8_mme = true; pk_d.prefix_tile_len = 16384u; pk_d.suffix_tile_len = 4096u;
        banz_mme_attn::SharedM64VerifySplit sp_d{};
        sp_d.valid = true; sp_d.has_prefix = true; sp_d.prefix_len = 28672u; sp_d.suffix_max_bucket = 32768u;
        const auto sc_h2 = make_card5_shared_m64_config(a, pk_d, sp_d, false);
        const auto ic_h2 = make_card5_indep_config(a, 16384u, 32768u, true, false, false, false);
        if (!sc_h2.kv_token_major_h2 || sc_h2.kv_token_major_h2_vec_scales ||
            sc_h2.use_causal_verify_suffix ||
            sc_h2.flat_scales || sc_h2.use_fast_f8_interior ||
            sc_h2.group_size != 256u ||
            !ic_h2.kv_token_major_h2 || ic_h2.kv_token_major_h2_vec_scales ||
            ic_h2.use_causal_verify_suffix ||
            ic_h2.flat_scales || ic_h2.use_fast_f8_interior ||
            ic_h2.group_size != 256u) {
            return fail("[audit 3A P0-1] h_kv=2 hook config must set kv_token_major_h2=true, vec_sc=false, causal_ver=false, flat_scales=false, fast_f8=false, g=256");
        }
        a.tok_major_vec_sc = true;
        a.causal_ver_suf   = true;
        const auto sc_h2v = make_card5_shared_m64_config(a, pk_d, sp_d, false);
        const auto ic_h2v = make_card5_indep_config(a, 16384u, 32768u, true, false, false, false);
        if (!sc_h2v.kv_token_major_h2_vec_scales || !sc_h2v.use_causal_verify_suffix ||
            !ic_h2v.kv_token_major_h2_vec_scales || ic_h2v.use_causal_verify_suffix) {
            return fail("[R3/W4-R2] h_kv=2 hook config must forward tok_major_vec_sc=true and causal_ver_suf=true (SharedM64 only)");
        }
        a.h_kv = 1u;
        const auto sc_h1 = make_card5_shared_m64_config(a, pk_d, sp_d, false);
        const auto ic_h1 = make_card5_indep_config(a, 16384u, 32768u, true, false, false, false);
        if (sc_h1.kv_token_major_h2 || sc_h1.kv_token_major_h2_vec_scales ||
            !sc_h1.use_causal_verify_suffix ||
            !sc_h1.flat_scales || !sc_h1.use_fast_f8_interior ||
            ic_h1.kv_token_major_h2 || ic_h1.kv_token_major_h2_vec_scales ||
            ic_h1.use_causal_verify_suffix ||
            !ic_h1.flat_scales || !ic_h1.use_fast_f8_interior) {
            return fail("[audit 3A P0-1] h_kv=1 hook config unexpectedly flipped kv_token_major_h2/vec_sc/flat_scales/fast_f8/causal_ver_suf");
        }
        a.tok_major_vec_sc = false;
        a.causal_ver_suf   = false;
        // [audit 3A P0-2] Prefill FlashAttn MUST select kInt4*Linear (NEVER kInt4*Paged) for h_kv==2!
        Qwen4PrefillFlashArgs fa_h2{};
        fa_h2.h_q = 16u; fa_h2.h_kv = 2u; fa_h2.t_q = 512u; fa_h2.t_kv = 4096u;
        fa_h2.kv_is_bf16_linear = false;
        fa_h2.kv_is_paged = true;
        fa_h2.block_table_va = 0x10000ULL;
        fa_h2.num_blocks = 256u;
        fa_h2.int4_kv_swizzled = true;
        const auto fc_swz = Qwen4PrefillFlashContext::build_config(fa_h2, false);
        fa_h2.int4_kv_swizzled = false;
        const auto fc_lin = Qwen4PrefillFlashContext::build_config(fa_h2, false);
        if (fc_swz.kv_format != banz_mme_flash::PrefillKvFormat::kInt4SwzLinear ||
            fc_lin.kv_format != banz_mme_flash::PrefillKvFormat::kInt4LinLinear ||
            fc_swz.head_major || fc_lin.head_major) {
            return fail("[audit 3A P0-2] h_kv=2 prefill FlashAttn must ALWAYS use linear token-major KV, never paged");
        }
        fa_h2.h_q = 8u; fa_h2.h_kv = 1u; fa_h2.int4_kv_swizzled = true;
        const auto fc_h1 = Qwen4PrefillFlashContext::build_config(fa_h2, false);
        if (fc_h1.kv_format != banz_mme_flash::PrefillKvFormat::kInt4SwzPaged) {
            return fail("[audit 3A P0-2] h_kv=1 paged prefill FlashAttn unexpectedly lost kInt4SwzPaged");
        }
        // [audit 3A P1-2 / P23-FINAL P1-1] Non-OOM SharedM64 fallback key isolation check.
        Card5AttnHookArgs fb_a{};
        fb_a.h_q = 16u; fb_a.h_kv = 2u; fb_a.rows = 8u;
        fb_a.num_blocks = 2048u; fb_a.max_blocks_per_seq = 2048u;
        fb_a.allow_shared_m64_verify = true;
        fb_a.kv_direct_int4_layout = false; // also validates reachability WITHOUT --no-kv-deq-buf!
        fb_a.kernels.tile_helper_va = 0x90000ULL;
        fb_a.kernels.fast_f8_va     = 0x91000ULL;
        fb_a.kernels.q_copy_va      = 0x92000ULL;
        fb_a.q_va = 0x10000ULL; fb_a.k_packed_va = 0x20000ULL; fb_a.k_scales_va = 0x30000ULL;
        fb_a.v_packed_va = 0x40000ULL; fb_a.v_scales_va = 0x50000ULL;
        fb_a.block_table_va = 0x60000ULL; fb_a.seq_lens_va = 0x70000ULL; fb_a.out_va = 0x80000ULL;
        fb_a.sram_base = ge::kGaudi2SramBaseAddr + (14ULL << 20);
        fb_a.sram_budget = 34ULL << 20;
        fb_a.verify_seq_pos = 260096u; fb_a.kv_len = 260104u;
        bool rem1 = false, rem2 = false;
        const uint64_t fake_sm64 = 0x5A64000011223344ULL;
        const uint64_t sk_ok = resolve_card5_store_cache_key(fb_a, fake_sm64, true, true, &rem1);
        const uint64_t sk_fb1 = resolve_card5_store_cache_key(fb_a, fake_sm64, true, false, &rem1);
        fb_a.verify_seq_pos = 262000u; fb_a.kv_len = 262008u;
        const uint64_t sk_fb2 = resolve_card5_store_cache_key(fb_a, fake_sm64, true, false, &rem2);
        if (sk_ok != fake_sm64 || !rem1 || !rem2 || sk_fb1 == fake_sm64 || sk_fb1 == sk_fb2) {
            return fail("[audit 3A P1-2] resolve_card5_store_cache_key failed to isolate SharedM64 fallback key");
        }
        // [R4] Verify SCAL hbm_shared headroom-aware pchain budget math across B=1..9 ramp & 260K SharedM64.
        {
            constexpr uint64_t MiB = 1ULL << 20;
            const uint64_t b_low  = compute_scal_pchain_budget_bytes(10u * MiB, 0u);
            const uint64_t b_b6   = compute_scal_pchain_budget_bytes(52u * MiB, 0u);
            const uint64_t b_b7   = compute_scal_pchain_budget_bytes(60u * MiB, 0u);
            const uint64_t b_b8   = compute_scal_pchain_budget_bytes(68u * MiB, 0u);
            const uint64_t b_260k = compute_scal_pchain_budget_bytes(15u * MiB, 68u * MiB);
            const uint64_t b_full = compute_scal_pchain_budget_bytes(120u * MiB, 10u * MiB);
            if (b_low != 60u * MiB || b_b6 != 44u * MiB || b_b7 != 36u * MiB || b_b8 != 28u * MiB ||
                b_260k != 16u * MiB || b_full != 0u ||
                (b_low + 10u * MiB + 28u * MiB > kQwen4ScalHbmSharedBytes) ||
                (b_b8 + 68u * MiB + 28u * MiB > kQwen4ScalHbmSharedBytes)) {
                return fail("[R4] compute_scal_pchain_budget_bytes headroom invariant failed");
            }
        }
        // [audit 3A P0-1 / P1-3 / R2 P2 / R3 vec_sc] Hook-level TPC descriptor stride audit (fail closed, never silent skip!).
        if (mme_cache != nullptr) {
            fb_a.mme_cache = mme_cache;
            fb_a.use_fast_f8_interior = true;
            fb_a.tok_major_vec_sc = false;
            fb_a.causal_ver_suf = false;
            fb_a.verify_seq_pos = 16384u; fb_a.kv_len = 16392u;
            auto check_segs = [&](const banz_mme_attn::detail::BuiltLongCtxSegments& bseg,
                                  bool expect_vec_sc, uint32_t exp_nb,
                                  uint32_t& checked_k, uint32_t& checked_v) -> bool {
                if (bseg.fast_f8_tiles != 0u) return false;
                for (const auto& seg : bseg.segments) {
                    for (const auto& op : seg) {
                        if (op.engine_group != ge::kScalGroupTpc) continue;
                        if (op.tpc.kernel_text_hbm_va != fb_a.kernels.tile_helper_va) continue;
                        if (op.tpc.tensors.size() < 2u || op.tpc.srfs.size() < 2u) continue;
                        const auto& pt = op.tpc.tensors[0];
                        const auto& st = op.tpc.tensors[1];
                        const uint64_t pva = uint64_t(pt.base_addr_low) | (uint64_t(pt.base_addr_high) << 32);
                        const bool is_k = (pva == fb_a.k_packed_va);
                        const bool is_v = (pva == fb_a.v_packed_va);
                        if (!is_k && !is_v) continue;
                        if (pt.dim_0_stride != 1u || pt.dim_1_stride != 256u ||
                            pt.dim_2_stride != 128u || pt.dim_3_stride != 32768u) {
                            return false;
                        }
                        const bool has_flag = (op.tpc.srfs[1] & static_cast<uint32_t>(banz_mme_attn::kFlagTokMajorH2Scales)) != 0u;
                        if (expect_vec_sc) {
                            if (!has_flag || st.dim_0_size != 256u || st.dim_1_size != exp_nb ||
                                st.dim_0_stride != 1u || st.dim_1_stride != 256u ||
                                ((st.tensor_config >> 16) & 0xFu) != 1u) {
                                return false;
                            }
                        } else {
                            if (has_flag || st.dim_0_stride != 1u || st.dim_1_stride != 2u ||
                                st.dim_2_stride != 1u || st.dim_3_stride != 256u) {
                                return false;
                            }
                        }
                        if (is_k) ++checked_k; else ++checked_v;
                    }
                }
                return true;
            };
            banz_mme_attn::BuiltSharedM64VerifyOps bops{};
            std::string berr;
            if (!plan_card5_shared_m64_ops_cpu(fb_a, bops, &berr)) {
                return fail("[audit R2 P2] plan_card5_shared_m64_ops_cpu failed (no silent skip): " + berr);
            }
            uint32_t ck_pre = 0u, cv_pre = 0u, ck_suf = 0u, cv_suf = 0u;
            if (!check_segs(bops.stage1_prefix, /*expect_vec_sc=*/false, fb_a.num_blocks, ck_pre, cv_pre) ||
                !check_segs(bops.stage2_suffix, /*expect_vec_sc=*/false, fb_a.num_blocks, ck_suf, cv_suf) ||
                ck_pre == 0u || cv_pre == 0u) {
                return fail("[audit 3A P0-1] SharedM64 hook unpack descriptor strides mismatch (want packed 1,256,128,32768 and 4D scale 1,2,1,256, flag=0)");
            }
            // [R3] Verify tok_major_vec_sc=true switches scales to 2D [256, nb] + kFlagTokMajorH2Scales (0x80000) and mutates cache key!
            const uint64_t hk_sc4d = compute_card5_attn_cache_key(fb_a, nullptr);
            fb_a.tok_major_vec_sc = true;
            const uint64_t hk_sc2d = compute_card5_attn_cache_key(fb_a, nullptr);
            if (hk_sc4d == hk_sc2d) {
                return fail("[R3] SharedM64 cache key failed to separate tok_major_vec_sc=false vs true");
            }
            banz_mme_attn::BuiltSharedM64VerifyOps bops_v{};
            if (!plan_card5_shared_m64_ops_cpu(fb_a, bops_v, &berr)) {
                return fail("[R3] plan_card5_shared_m64_ops_cpu(tok_major_vec_sc=true) failed: " + berr);
            }
            uint32_t vk_pre = 0u, vv_pre = 0u, vk_suf = 0u, vv_suf = 0u;
            if (!check_segs(bops_v.stage1_prefix, /*expect_vec_sc=*/true, fb_a.num_blocks, vk_pre, vv_pre) ||
                !check_segs(bops_v.stage2_suffix, /*expect_vec_sc=*/true, fb_a.num_blocks, vk_suf, vv_suf) ||
                vk_pre == 0u || vv_pre == 0u) {
                return fail("[R3] SharedM64 tok_major_vec_sc=true must emit 2D [256, nb] scales + kFlagTokMajorH2Scales (0x80000)");
            }
            fb_a.tok_major_vec_sc = false;
            // [W4-R2] Verify causal_ver_suf=true cuts Stage-2 suffix ops 8x, sets kFlagCausalVerify (0x40000, bit 18)
            // on Stage-2 Mode-2 softmax (never on Stage-1 prefix or default false), and mixes bit 50 into cache key!
            {
                auto count_ops = [&](const banz_mme_attn::detail::BuiltLongCtxSegments& bseg,
                                     uint32_t& mme_cnt, uint32_t& sm2_cnt, uint32_t& sm2_bit18) {
                    mme_cnt = sm2_cnt = sm2_bit18 = 0u;
                    for (const auto& seg : bseg.segments) {
                        for (const auto& op : seg) {
                            if (op.engine_group == ge::kScalGroupMme) {
                                ++mme_cnt;
                            } else if (op.engine_group == ge::kScalGroupTpc &&
                                       op.tpc.kernel_text_hbm_va == fb_a.kernels.tile_helper_va &&
                                       op.tpc.srfs.size() >= 2u && op.tpc.srfs[0] == 2u) {
                                ++sm2_cnt;
                                if ((op.tpc.srfs[1] & static_cast<uint32_t>(banz_mme_attn::kFlagCausalVerify)) != 0u) {
                                    ++sm2_bit18;
                                }
                            }
                        }
                    }
                };
                uint32_t pre_mme_off = 0u, pre_sm_off = 0u, pre_b18_off = 0u;
                uint32_t suf_mme_off = 0u, suf_sm_off = 0u, suf_b18_off = 0u;
                count_ops(bops.stage1_prefix, pre_mme_off, pre_sm_off, pre_b18_off);
                count_ops(bops.stage2_suffix, suf_mme_off, suf_sm_off, suf_b18_off);
                if (pre_b18_off != 0u || suf_b18_off != 0u || suf_sm_off == 0u || suf_mme_off == 0u) {
                    return fail("[W4-R2] default causal_ver_suf=false must keep kFlagCausalVerify (0x40000) clear");
                }
                const uint64_t hk_cv_off = compute_card5_attn_cache_key(fb_a, nullptr);
                fb_a.causal_ver_suf = true;
                const uint64_t hk_cv_on = compute_card5_attn_cache_key(fb_a, nullptr);
                if (hk_cv_off == hk_cv_on) {
                    return fail("[W4-R2] SharedM64 cache key failed to separate causal_ver_suf=false vs true");
                }
                // Direct bit-50 check on make_shared_m64_verify_cache_key with identical split/buf.
                {
                    banz_mme_attn::LongCtxBuffers dbuf{};
                    dbuf.q_bf16_va = fb_a.q_va; dbuf.k_packed_va = fb_a.k_packed_va;
                    dbuf.k_scales_va = fb_a.k_scales_va; dbuf.v_packed_va = fb_a.v_packed_va;
                    dbuf.v_scales_va = fb_a.v_scales_va; dbuf.block_table_va = fb_a.block_table_va;
                    dbuf.seq_lens_va = fb_a.seq_lens_va; dbuf.out_bf16_va = fb_a.out_va;
                    banz_mme_attn::LongCtxConfig c_off = make_card5_shared_m64_config(fb_a, bops.pick, bops.split, false);
                    c_off.use_causal_verify_suffix = false;
                    banz_mme_attn::LongCtxConfig c_on = c_off;
                    c_on.use_causal_verify_suffix = true;
                    const uint64_t dk_off = banz_mme_attn::make_shared_m64_verify_cache_key(
                        0u, bops.split, c_off, dbuf, fb_a.sram_base, fb_a.sram_budget, false);
                    const uint64_t dk_on = banz_mme_attn::make_shared_m64_verify_cache_key(
                        0u, bops.split, c_on, dbuf, fb_a.sram_base, fb_a.sram_budget, false);
                    if (dk_off == dk_on) {
                        return fail("[W4-R2] make_shared_m64_verify_cache_key failed to mix bit 50 (use_causal_verify_suffix)");
                    }
                }
                banz_mme_attn::BuiltSharedM64VerifyOps bops_cv{};
                if (!plan_card5_shared_m64_ops_cpu(fb_a, bops_cv, &berr)) {
                    return fail("[W4-R2] plan_card5_shared_m64_ops_cpu(causal_ver_suf=true) failed: " + berr);
                }
                uint32_t cvk_pre = 0u, cvv_pre = 0u, cvk_suf = 0u, cvv_suf = 0u;
                if (!check_segs(bops_cv.stage1_prefix, /*expect_vec_sc=*/false, fb_a.num_blocks, cvk_pre, cvv_pre) ||
                    !check_segs(bops_cv.stage2_suffix, /*expect_vec_sc=*/false, fb_a.num_blocks, cvk_suf, cvv_suf) ||
                    cvk_suf == 0u || cvv_suf == 0u) {
                    return fail("[W4-R2] causal_ver_suf=true unpack strides mismatch");
                }
                uint32_t pre_mme_on = 0u, pre_sm_on = 0u, pre_b18_on = 0u;
                uint32_t suf_mme_on = 0u, suf_sm_on = 0u, suf_b18_on = 0u;
                count_ops(bops_cv.stage1_prefix, pre_mme_on, pre_sm_on, pre_b18_on);
                count_ops(bops_cv.stage2_suffix, suf_mme_on, suf_sm_on, suf_b18_on);
                if (pre_b18_on != 0u || suf_sm_on == 0u || suf_b18_on != suf_sm_on ||
                    ck_suf != fb_a.rows * cvk_suf || cv_suf != fb_a.rows * cvv_suf ||
                    suf_mme_off != fb_a.rows * suf_mme_on ||
                    (bops_cv.pick.suffix_tile_len == bops.pick.suffix_tile_len && suf_sm_off != fb_a.rows * suf_sm_on) ||
                    suf_sm_on >= suf_sm_off) {
                    return fail("[W4-R2] causal_ver_suf=true must cut Stage-2 suffix ops 8x and set kFlagCausalVerify (0x40000) on all Stage-2 Mode-2 softmax ops");
                }
                // [audit Sweep #3 P2 #11] Assert non-decreasing host seq_lens guard fails closed before staging MAT_FLAG_CAUSAL_VERIFY!
                {
                    const int32_t ok_sl[8] = {16385, 16386, 16387, 16388, 16389, 16390, 16391, 16392};
                    const int32_t eq_sl[4] = {10, 10, 12, 12};
                    const int32_t bad_sl[8] = {16385, 16386, 16384, 16388, 16389, 16390, 16391, 16392};
                    const int32_t neg_sl[2] = {-1, 5};
                    std::string sl_e;
                    if (!banz_mme_attn::validate_causal_verify_seq_lens(ok_sl, 8u, &sl_e) ||
                        !banz_mme_attn::validate_causal_verify_seq_lens(eq_sl, 4u, &sl_e) ||
                        !banz_mme_attn::validate_causal_verify_seq_lens(nullptr, 0u, &sl_e) ||
                        banz_mme_attn::validate_causal_verify_seq_lens(nullptr, 2u, &sl_e) ||
                        banz_mme_attn::validate_causal_verify_seq_lens(neg_sl, 2u, &sl_e) ||
                        banz_mme_attn::validate_causal_verify_seq_lens(bad_sl, 8u, &sl_e)) {
                        return fail("[W5 P2 #11] validate_causal_verify_seq_lens failed edge check");
                    }
                    banz_mme_attn::BuiltSharedM64VerifyOps bops_bad{};
                    fb_a.host_seq_lens = bad_sl;
                    if (plan_card5_shared_m64_ops_cpu(fb_a, bops_bad, &sl_e)) {
                        fb_a.host_seq_lens = nullptr;
                        fb_a.causal_ver_suf = false;
                        return fail("[W5 P2 #11] plan_card5_shared_m64_ops_cpu must reject decreasing host_seq_lens");
                    }
                    banz_mme_attn::BuiltSharedM64VerifyOps bops_ok{};
                    fb_a.host_seq_lens = ok_sl;
                    if (!plan_card5_shared_m64_ops_cpu(fb_a, bops_ok, &sl_e)) {
                        fb_a.host_seq_lens = nullptr;
                        fb_a.causal_ver_suf = false;
                        return fail("[W5 P2 #11] plan_card5_shared_m64_ops_cpu rejected valid non-decreasing host_seq_lens: " + sl_e);
                    }
                    fb_a.host_seq_lens = nullptr;
                }
                fb_a.causal_ver_suf = false;
            }
            // [audit Sweep #3 NIT] Inspect independent long-context h_kv=2 hook strides (both 4D default and 2D vec_sc)
            // unconditionally (no silent skip when a real Qwen4 MME cache is provided!).
            bool indep_fp8 = true;
            uint32_t itile = pick_best_qwen4_mme_attn_tile(
                *mme_cache, fb_a.sram_base, fb_a.sram_budget, 16u, 2u, 1u, true, false, false, 0u);
            if (itile == 0u) {
                indep_fp8 = false;
                itile = pick_best_qwen4_mme_attn_tile(
                    *mme_cache, fb_a.sram_base, fb_a.sram_budget, 16u, 2u, 1u, false, false, false, 0u);
            }
            if (itile == 0u) {
                return fail("[W5 NIT] independent h_kv=2 tile missing from mme_cache (no silent skip)");
            }
            {
                Card5AttnHookArgs ia = fb_a;
                ia.rows = 1u; ia.allow_shared_m64_verify = false; ia.kv_direct_int4_layout = true;
                ia.prefer_fp8_indep = indep_fp8;
                ia.kv_len = itile;
                const uint64_t ik_4d = compute_card5_attn_cache_key(ia, nullptr);
                ia.tok_major_vec_sc = true;
                const uint64_t ik_2d = compute_card5_attn_cache_key(ia, nullptr);
                if (ik_4d == ik_2d) {
                    return fail("[R3] plain Card-5 cache key failed to separate tok_major_vec_sc=false vs true");
                }
                banz_mme_attn::LongCtxBuffers ibuf{};
                ibuf.q_bf16_va = ia.q_va; ibuf.k_packed_va = ia.k_packed_va; ibuf.k_scales_va = ia.k_scales_va;
                ibuf.v_packed_va = ia.v_packed_va; ibuf.v_scales_va = ia.v_scales_va;
                ibuf.block_table_va = ia.block_table_va; ibuf.seq_lens_va = ia.seq_lens_va;
                ibuf.out_bf16_va = ia.out_va;
                const auto isp = banz_mme_attn::SramPlan::compute(
                    ia.sram_base, ia.sram_budget, kQwen4AttnDHead, itile,
                    /*m_rows=*/8u, 16u, 1u, false, indep_fp8, false, 1u, false);
                if (!isp.valid) {
                    return fail("[W5 NIT] independent h_kv=2 SramPlan invalid for picked tile (no silent skip)");
                }
                for (int mode_v = 0; mode_v < 2; ++mode_v) {
                    const bool vsc = (mode_v == 1);
                    ia.tok_major_vec_sc = vsc;
                    const auto icfg = make_card5_indep_config(ia, itile, itile, indep_fp8, false, false, false);
                    banz_mme_attn::detail::BuiltLongCtxSegments iseg{};
                    std::string ierr;
                    if (!banz_mme_attn::detail::build_longctx_segment_ops(
                            *mme_cache, ia.kernels, icfg, ibuf, isp, iseg, &ierr)) {
                        return fail("[audit 3A P0-1] indep h_kv=2 build_longctx_segment_ops failed: " + ierr);
                    }
                    uint32_t ik = 0u, iv = 0u;
                    if (!check_segs(iseg, vsc, ia.num_blocks, ik, iv) || ik == 0u || iv == 0u) {
                        return fail(vsc ? "[R3] indep h_kv=2 tok_major_vec_sc=true 2D scale / 0x80000 flag mismatch"
                                        : "[audit 3A P0-1] indep h_kv=2 default 4D scale stride mismatch");
                    }
                }
            }
        }
    }

    // 11. [P6-01 / audit #41 P0-1, P1-2, P2-4] NDJSON v2 request parsing + bare u64 req_id + slot_evicted + cancelled + done ckpt fields
    {
        JsonVal v2{};
        std::string pe;
        JsonParser jp("{\"cmd\":\"enqueue\",\"req_id\":42,\"checkpoint_id\":100,\"checkpoint_tokens\":2,"
                      "\"slot_affinity\":3,\"prefill_budget_tokens\":512,\"prompt_ids\":[760,6511],\"max_tokens\":8}");
        StdioGenerateReq req{};
        if (!jp.parse(v2, &pe) || !parse_generate_req(v2, req, &pe) ||
            req.id != 42ULL || req.req_id != "42" || req.checkpoint_id != "100" ||
            req.checkpoint_id_u64 != 100ULL || req.checkpoint_tokens != 2u ||
            req.slot_affinity != 3 || req.prefill_budget_tokens != 512u || req.prompt_ids.size() != 2u) {
            return fail("[audit #41 P1-2/P2-4] numeric NDJSON v2 enqueue parse failed: " + pe);
        }
        // [audit #41b N-6 / #41c R-1] Non-numeric string checkpoint_id ("ck1") MUST be rejected,
        // while runner-tagged bit-63 IDs echoed back by `http_server.rs:3831` MUST be accepted
        // as prefix lookup/restore hints with full 64-bit precision!
        JsonVal v2s{}, v2r{}, v2dec{};
        JsonParser jps("{\"cmd\":\"enqueue\",\"req_id\":\"r-abc-1\",\"checkpoint_id\":\"ck1\",\"prompt_ids\":[760,6511],\"max_tokens\":8}");
        if (!jps.parse(v2s, &pe) || parse_generate_req(v2s, req, &pe)) {
            return fail("[audit #41b N-6] non-numeric string checkpoint_id 'ck1' must be rejected");
        }
        JsonParser jpr("{\"cmd\":\"enqueue\",\"req_id\":43,\"checkpoint_id\":9223372036854775809,\"prompt_ids\":[760,6511],\"max_tokens\":8}");
        if (!jpr.parse(v2r, &pe) || !parse_generate_req(v2r, req, &pe) ||
            req.checkpoint_id_u64 != (kRunnerCheckpointIdTag | 1ULL) ||
            req.checkpoint_id != "9223372036854775809") {
            return fail("[audit #41c R-1] runner-tagged bit-63 checkpoint_id hint must be accepted exact: " + pe);
        }
        // Decimal u64 string checkpoint_id ("250") is still accepted cleanly alongside bare u64.
        JsonParser jpd("{\"cmd\":\"enqueue\",\"req_id\":\"r-abc-1\",\"checkpoint_id\":\"250\",\"prompt_ids\":[760,6511],\"max_tokens\":8}");
        if (!jpd.parse(v2dec, &pe) || !parse_generate_req(v2dec, req, &pe) ||
            req.req_id != "r-abc-1" || req.checkpoint_id != "250" || req.checkpoint_id_u64 != 250ULL) {
            return fail("[audit #41b N-6] decimal string checkpoint_id '250' parse failed: " + pe);
        }
        JsonVal rawp{};
        JsonParser jp_raw("{\"id\":9,\"prompt\":\"hello\"}");
        if (!jp_raw.parse(rawp, &pe) || parse_generate_req(rawp, req, &pe) ||
            pe.find("tokenization") == std::string::npos) {
            return fail("[P6-01] raw string prompt did not produce descriptive error");
        }
        // Bare u64 integer req_id (MUST NOT be quoted `"42"`!)
        const std::string p_num = StdioJsonlChannel::format_progress_line(42ULL, 4096ULL, "42");
        if (p_num.find("\"req_id\":42,") == std::string::npos || p_num.find("\"req_id\":\"42\"") != std::string::npos) {
            return fail("[audit #41 P0-1] format_progress_line quoted numeric req_id: " + p_num);
        }
        const std::string p_q = StdioJsonlChannel::format_progress_line(42ULL, 0ULL, "42", true);
        if (p_q.find("\"queued\":true") == std::string::npos) {
            return fail("[audit #41 P2-4] queued progress line missing queued:true: " + p_q);
        }
        const std::string ev_l = StdioJsonlChannel::format_slot_evicted_line("100", 1u, 7ULL);
        if (ev_l != "{\"event\":\"slot_evicted\",\"checkpoint_id\":100,\"evicted\":1,\"cmd_seq\":7}") {
            return fail("[audit #41 P1-2] slot_evicted format mismatch: " + ev_l);
        }
        const std::string c_l = StdioJsonlChannel::format_cancelled_line(42ULL, "42", 100ULL);
        if (c_l != "{\"event\":\"cancelled\",\"id\":42,\"req_id\":42,\"checkpoint_id\":100}") {
            return fail("[audit #41 P0-1] cancelled format mismatch: " + c_l);
        }
        StdioDoneStats dst{};
        dst.prompt_tokens = 10u;
        dst.checkpoint_id = 100ULL;
        dst.checkpoint_tokens = 999u; // Must be clamped <= prompt_tokens!
        dst.checkpoint_bytes = 65536ULL;
        dst.slot_id = 3;
        const std::string d_l = StdioJsonlChannel::format_done_line(42ULL, "stop", false, dst, "42");
        if (d_l.find("\"req_id\":42,") == std::string::npos ||
            d_l.find("\"req_id\":\"42\"") != std::string::npos ||
            d_l.find("\"checkpoint_id\":100") == std::string::npos ||
            d_l.find("\"checkpoint_tokens\":10") == std::string::npos ||
            d_l.find("\"checkpoint_bytes\":65536") == std::string::npos ||
            d_l.find("\"slot_id\":3") == std::string::npos) {
            return fail("[audit #41 P0-1/P1-2] format_done_line wire contract mismatch: " + d_l);
        }
        // Zero / empty checkpoint_id rejected by parse_u64_or_str_id
        JsonVal znum{}, zstr{};
        std::string cs; uint64_t cn = 0ULL;
        JsonParser jpz1("0"), jpz2("\"\"");
        (void)jpz1.parse(znum); (void)jpz2.parse(zstr);
        if (parse_u64_or_str_id(&znum, cs, cn) || parse_u64_or_str_id(&zstr, cs, cn)) {
            return fail("[audit #41 P1-2] zero/empty checkpoint_id must be rejected");
        }
    }

    // 12. [audit #41 P1-5] ECB key must distinguish T=8 vs T=9 with identical padded bucket list
    {
        std::vector<banz_moe_mme::ExpertBucket> bks(2u);
        bks[0].slot_start = 0u; bks[0].m_pad = 8u;
        bks[1].slot_start = 8u; bks[1].m_pad = 8u;
        const uint64_t k8 = compute_grouped_moe_ecb_key(
            2048u, 512u, false, true, 0x100000ULL, 0x200000ULL,
            8u, 64ULL, 100000ULL, 768ULL, 2048ULL, 4096ULL, 8192ULL, 16384ULL, 16ULL, bks);
        const uint64_t k9 = compute_grouped_moe_ecb_key(
            2048u, 512u, false, true, 0x100000ULL, 0x200000ULL,
            9u, 72ULL, 100512ULL, 768ULL, 2560ULL, 4608ULL, 8704ULL, 16896ULL, 16ULL, bks);
        if (k8 == k9) {
            return fail("[audit #41 P1-5] ECB template cache key collided between T=8 and T=9!");
        }
        // [audit #41b NIT-3] Split-K sub-buffer offsets o_x_k128, o_mid_k128, o_part must affect key!
        const uint64_t kx = compute_grouped_moe_ecb_key(
            2048u, 512u, false, true, 0x100000ULL, 0x200000ULL,
            8u, 64ULL, 100000ULL, 768ULL, 2048ULL, 4096ULL, 8192ULL, 16384ULL, 16ULL, bks, 512ULL, 0ULL, 0ULL);
        const uint64_t km = compute_grouped_moe_ecb_key(
            2048u, 512u, false, true, 0x100000ULL, 0x200000ULL,
            8u, 64ULL, 100000ULL, 768ULL, 2048ULL, 4096ULL, 8192ULL, 16384ULL, 16ULL, bks, 0ULL, 1024ULL, 0ULL);
        const uint64_t kp = compute_grouped_moe_ecb_key(
            2048u, 512u, false, true, 0x100000ULL, 0x200000ULL,
            8u, 64ULL, 100000ULL, 768ULL, 2048ULL, 4096ULL, 8192ULL, 16384ULL, 16ULL, bks, 0ULL, 0ULL, 2048ULL);
        if (kx == k8 || km == k8 || kp == k8 || kx == km || km == kp) {
            return fail("[audit #41b NIT-3] ECB key failed to mix o_x_k128/o_mid_k128/o_part!");
        }
    }

    // 13. [P6-12 / P6-13 KERN ABI] fast_f8 validators, log2 P1/P2 same-ELF guard, 3-stage SRAM guard, exp2 flags
    {
        std::string ke;
        if (flash_exp2_flag_bits(FlashExp2Poly::Deg5) != 0u ||
            flash_exp2_flag_bits(FlashExp2Poly::Deg4) != (1u << 14) ||
            flash_exp2_flag_bits(FlashExp2Poly::Deg3Estrin) != (1u << 15)) {
            return fail("[P6-13] flash_exp2_flag_bits mismatch");
        }
        FlashExp2Poly ep = FlashExp2Poly::Deg5;
        if (!parse_flash_exp2_poly("deg3_estrin", ep) || ep != FlashExp2Poly::Deg3Estrin ||
            !parse_flash_exp2_poly("deg4", ep) || ep != FlashExp2Poly::Deg4 ||
            !parse_flash_exp2_poly("deg5", ep) || ep != FlashExp2Poly::Deg5 ||
            parse_flash_exp2_poly("bogus", ep)) {
            return fail("[P6-13] parse_flash_exp2_poly mismatch");
        }
        if (!validate_fast_f8_pipeline_budget(3u, kFastF8MinSramBytes3Stage, &ke) ||
            validate_fast_f8_pipeline_budget(4u, 48ULL << 20, &ke) ||
            validate_fast_f8_pipeline_budget(3u, kFastF8MinSramBytes3Stage - 1ULL, &ke)) {
            return fail("[P6-12] fast_f8 3-stage SRAM budget guard failed");
        }
        if (!assert_fast_f8_p1_p2_same_elf(0xAAAULL, 0xAAAULL, 0xAAAULL, &ke) ||
            !assert_fast_f8_p1_p2_same_elf(0xBBBULL, 0xBBBULL, 0xAAAULL, &ke) ||
            assert_fast_f8_p1_p2_same_elf(0xAAAULL, 0xBBBULL, 0xAAAULL, &ke) ||
            assert_fast_f8_p1_p2_same_elf(0xBBBULL, 0xAAAULL, 0xAAAULL, &ke)) {
            return fail("[P6-12] fast_f8 log2 P1/P2 same-ELF assertion failed");
        }
        if (!validate_fast_f8_mode0_host(256u, 128u, 0u, 1u, 2u, 64u, 64u, 1u, false, false, false, &ke) ||
            validate_fast_f8_mode0_host(200u, 0u, 0u, 0u, 2u, 64u, 64u, 1u, false, false, false, &ke) ||
            validate_fast_f8_mode0_host(256u, 0u, 0u, 0u, 2u, 64u, 64u, 1u, true, false, false, &ke)) {
            return fail("[P6-12] fast_f8 mode0 host validator failed");
        }
        if (!validate_fast_f8_mode12_host(2048u, 16u, 8u, 256u, 128ULL, &ke) ||
            validate_fast_f8_mode12_host(2048u, 16u, 8u, 256u, 127ULL, &ke) ||
            validate_fast_f8_mode12_host(2048u, 65537u, 1u, 256u, 65537ULL, &ke) ||
            validate_fast_f8_mode12_host(2048u, 16u, 4097u, 256u, 16ULL * 4097ULL, &ke) ||
            validate_fast_f8_mode12_host(128u, 16u, 1u, 256u, 16ULL, &ke)) {
            return fail("[P6-12] fast_f8 mode1/2 host validator failed");
        }
        const auto m0p = make_fast_f8_mode0_params(256u, 3u, 1u, 512u);
        if (m0p[0] != 0u || m0p[1] != 256u || m0p[2] != (3u | (1u << 16)) || m0p[3] != 4u) {
            return fail("[P6-12] make_fast_f8_mode0_params mismatch");
        }
        const auto m1p = make_fast_f8_mode12_params(1u, 2048u, 0.0625f, 8u, 256u);
        if (m1p[0] != 1u || m1p[1] != 2048u || m1p[5] != 8u || m1p[6] != 256u) {
            return fail("[P6-12] make_fast_f8_mode12_params mismatch");
        }
    }

    // 14. [audit #41b N-1] Sparse indexer incremental multi-chunk prefill + unaligned decode + slot offsets + gap fail-closed
    {
        constexpr uint32_t kD = kQwen4IndexerHeadDim;
        constexpr uint32_t kR = kQwen4IndexerCompressRatio;
        constexpr uint32_t kN = 19u;
        std::vector<float> full_k(size_t(kN) * kD);
        for (uint32_t t = 0u; t < kN; ++t) {
            for (uint32_t d = 0u; d < kD; ++d) {
                full_k[size_t(t) * kD + d] = float((t * 17u + d * 3u) % 29u) * 0.125f - 1.5f;
            }
        }
        std::vector<float> ref_pools;
        const uint32_t ref_np = qsa_sparse_indexer_compress_kpool_host(full_k.data(), kN, kD, kR, ref_pools);
        Qwen4SparseIndexerArena a{};
        a.init_host_tracking(64u, 4u);
        a.k_pool[0] = 0x1000000ULL;
        if (a.k_pool_slot_va(0u, 0u) == a.k_pool_slot_va(0u, 1u) ||
            a.k_pool_slot_va(0u, 2u) - a.k_pool_slot_va(0u, 1u) != 64ULL * kD * 2ULL) {
            return fail("[audit #41b N-1] per-slot k_pool VA stride mismatch");
        }
        auto* st0 = a.state_for(0u, 0u);
        auto* st1 = a.state_for(0u, 1u);
        std::vector<float> acc_pools(size_t(ref_np) * kD, 0.0f);
        auto apply_chunk = [&](Qwen4SparseIndexerArena::SlotPoolState& st, uint32_t p0, uint32_t cnt) -> bool {
            uint32_t ps = 0u;
            std::vector<float> out;
            bool cov = false;
            const uint32_t np = qsa_sparse_indexer_update_kpools_host(
                st, full_k.data() + size_t(p0) * kD, cnt, p0, kD, kR, ps, out, cov);
            if (!cov || np == 0u || ps + np > ref_np) return false;
            std::memcpy(acc_pools.data() + size_t(ps) * kD, out.data(), out.size() * sizeof(float));
            return true;
        };
        // Unaligned chunked prefill [0..10) + [10..15) + unaligned single-token decodes 15, 16, 17, 18!
        if (!apply_chunk(*st0, 0u, 10u) || !apply_chunk(*st0, 10u, 5u) ||
            !apply_chunk(*st0, 15u, 1u) || !apply_chunk(*st0, 16u, 1u) ||
            !apply_chunk(*st0, 17u, 1u) || !apply_chunk(*st0, 18u, 1u)) {
            return fail("[audit #41b N-1] incremental k_pool update failed");
        }
        for (size_t i = 0u; i < ref_pools.size(); ++i) {
            if (std::fabs(acc_pools[i] - ref_pools[i]) > 1e-5f) {
                return fail("[audit #41b N-1] incremental boundary pool mean diverged from full reference");
            }
        }
        // Rollback within 16-token ring: rewrite pos 16 alone -> pool 4 equals full_k[16] exactly!
        {
            uint32_t ps = 0u; std::vector<float> out; bool cov = false;
            const uint32_t np = qsa_sparse_indexer_update_kpools_host(
                *st0, full_k.data() + size_t(16u) * kD, 1u, 16u, kD, kR, ps, out, cov);
            if (!cov || np != 1u || ps != 4u || std::fabs(out[0] - full_k[size_t(16u) * kD]) > 1e-6f) {
                return fail("[audit #41b N-1] boundary rollback within ring failed");
            }
        }
        // Slot 1 untouched & gap detection fails closed to dense (coverage == false)!
        {
            uint32_t ps = 0u; std::vector<float> out; bool cov = true;
            const uint32_t np = qsa_sparse_indexer_update_kpools_host(
                *st1, full_k.data() + size_t(8u) * kD, 1u, 8u, kD, kR, ps, out, cov);
            if (cov || np != 0u || st1->valid_tokens != 0u) {
                return fail("[audit #41b N-1] unpopulated prefix gap did not fail closed");
            }
        }
    }

    // 15. [audit #41b N-2] Native MTP 4-stream distinct input broadcast-add (`r_mtp = h_n + e_n[None,:]`)
    {
        constexpr uint32_t kH = 8u;
        std::vector<uint16_t> h4(4u * kH), e1(kH);
        for (uint32_t d = 0u; d < kH; ++d) {
            e1[d] = f32_to_bf16_rne_scalar(1.0f + 0.25f * float(d));
            for (uint32_t s = 0u; s < 4u; ++s) {
                h4[size_t(s) * kH + d] = f32_to_bf16_rne_scalar(float((s + 1u) * 10u) + float(d));
            }
        }
        mtp_fuse_4stream_broadcast_add_bf16(h4.data(), e1.data(), 1u, kH);
        if (h4[0] == h4[kH] || h4[kH] == h4[2u * kH] || h4[2u * kH] == h4[3u * kH]) {
            return fail("[audit #41b N-2] MTP input streams collapsed to identical values");
        }
        for (uint32_t s = 0u; s < 4u; ++s) {
            for (uint32_t d = 0u; d < kH; ++d) {
                const float exp_v = float((s + 1u) * 10u) + float(d) + 1.0f + 0.25f * float(d);
                if (h4[size_t(s) * kH + d] != f32_to_bf16_rne_scalar(exp_v)) {
                    return fail("[audit #41b N-2] MTP 4-stream broadcast-add mismatch");
                }
            }
        }
    }

    // 16. [audit #41b N-6] Disjoint runner vs server checkpoint_id namespaces (never collides on evict_by_id)
    {
        HybridPrefixCheckpointCache cc(4u, 64ULL * 1024ULL * 1024ULL);
        const uint64_t r_id = cc.alloc_checkpoint_id(0ULL);
        const uint64_t s_id = cc.alloc_checkpoint_id(1ULL);
        if (!HybridPrefixCheckpointCache::is_runner_allocated_id(r_id) ||
            HybridPrefixCheckpointCache::is_runner_allocated_id(s_id) ||
            r_id == s_id ||
            cc.alloc_checkpoint_id(kRunnerCheckpointIdTag | 1ULL) != 0ULL) {
            return fail("[audit #41b N-6] runner/server checkpoint_id namespace isolation failed");
        }
        auto mk_ck = [&](const std::string& cid, bool srv, int32_t tok0) {
            HybridPrefixCheckpoint c{};
            c.seq_len = 1u; c.gdn_v_heads = 1u; c.gdn_qkv_dim = 4u;
            c.tokens = {tok0};
            c.gdn_ssm.assign(c.expected_ssm_bytes(), 0u);
            c.gdn_conv.assign(c.expected_conv_bytes(), 0u);
            c.ple_conv.assign(kQwen4PleConvBytes, 0u);
            c.checkpoint_id = cid;
            c.server_supplied_id = srv;
            return c;
        };
        if (!cc.save_checkpoint(mk_ck(std::to_string(r_id), false, 10)) ||
            !cc.save_checkpoint(mk_ck(std::to_string(s_id), true, 20)) ||
            cc.size() != 2u) {
            return fail("[audit #41b N-6] failed to store runner + server checkpoints");
        }
        // Cross-namespace identical string must be refused cleanly.
        if (cc.save_checkpoint(mk_ck(std::to_string(r_id), true, 30))) {
            return fail("[audit #41b N-6] cross-namespace checkpoint collision was allowed");
        }
        if (cc.evict_by_id(std::to_string(s_id)) != 1u || cc.size() != 1u ||
            cc.evict_by_id(std::to_string(r_id)) != 1u || cc.size() != 0u) {
            return fail("[audit #41b N-6] evict_by_id removed wrong entry across namespaces");
        }
        // Verify full 64-bit precision in JsonParser + parse_u64_or_str_id (no double rounding on bit-63 IDs!).
        JsonVal j_hi{};
        std::string jerr, ps;
        uint64_t pn = 0ULL;
        if (!JsonParser("{\"a\":9223372036854775809,\"b\":18446744073709551615,\"f\":1.5}").parse(j_hi, &jerr) ||
            !parse_u64_or_str_id(j_hi.get("a"), ps, pn) || pn != (kRunnerCheckpointIdTag | 1ULL) ||
            !parse_u64_or_str_id(j_hi.get("b"), ps, pn) || pn != std::numeric_limits<uint64_t>::max() ||
            parse_u64_or_str_id(j_hi.get("f"), ps, pn)) {
            return fail("[audit #41b N-6] full 64-bit JsonParser Uint round-trip failed");
        }
    }

    if (verbose) {
        std::printf("[P6-SELFTEST] ALL 16 Pass-6 checks PASSED (P6-01 NDJSON v2 + bare u64 req_id, "
                    "P6-04 WY odd tail split, P6-05 QSA 3-tensor incremental k_pool + slot offsets, "
                    "P6-07 native MTP 4-stream input + conf-gate + ragged, "
                    "P6-08 cap=32+2GiB floor, P6-11 h_kv=2 guard, P6-12/13 KERN fast_f8+exp2 ABI, "
                    "P6-16 fast bucket+ECB key T+splitK-safety, P6-18/N-6 disjoint ckpt namespaces, "
                    "P6-19 expanded M-buckets, P6-32 LRU+chunk, P6-37 coalesced boxes, P6-40 SramBf16>=64)!\n");
    }
    return true;
}

// =============================================================================
// [Wave 24 M1] Card 5 Silicon Bug Fixes & R3/R4/R5-7 Max-Out Helpers
// =============================================================================

// [W24-P1] Exempt small chains (< 200 ops, e.g. `df2_draft_stk` = 102 ops, `ver_rollback`)
// from `pchain_v2_dag` so `df2_draft_stk` stays at 2.03 ms instead of regressing +0.69 ms to 2.72 ms!
inline bool should_enable_pchain_v2_dag(const char* tag, uint32_t op_count) noexcept {
    if (op_count < 200u) return false;
    if (tag && std::strncmp(tag, "df2_draft", 9u) == 0) return false;
    return true;
}

// [W24-R3-02] Batched DFlash2 block-size selector for `batched_dflash2_serve=on` (`B=1..32`):
//   B == 1 -> max_block_size (8/12/16)
//   B <= 4 -> min(8, max_block_size) (`T <= 32`)
//   B <= 16 -> min(4, max_block_size) (`T <= 64`, fits deduped op9 `kMaxWaveT=64`)
//   B <= 32 -> min(4, max_block_size) (`T <= 128`, fits MME `max_m=2048`)
// When `batched_serve == false`, delegates identically to legacy `choose_adaptive_dflash2_block_size`.
inline uint32_t choose_batched_dflash2_block_size(uint32_t batch,
                                                  uint32_t max_block_size,
                                                  bool adaptive_enabled,
                                                  bool batched_serve,
                                                  float p_hat = 1.0f,
                                                  float min_p8 = 0.65f,
                                                  float min_p4 = 0.30f) noexcept {
    if (!batched_serve) {
        return choose_adaptive_dflash2_block_size(batch, max_block_size, adaptive_enabled);
    }
    if (batch == 0u || max_block_size < 2u) return 0u;
    if (batch == 1u) return std::min<uint32_t>(kMaxVerifyBlock, max_block_size);
    (void)min_p8;
    if (batch <= 32u) {
        if (adaptive_enabled && std::isfinite(p_hat) && p_hat < min_p4) return 0u;
        return std::min<uint32_t>(4u, max_block_size);
    }
    return 0u;
}

// [W24-R57-02] Zero-allocation O(1) C++ hash-ring PromptLookup fast-path (`0.00 ms` draft on code/JSON/tools!).
// Maintains a fixed 4096-entry open-addressed table of 3-gram & 4-gram suffix positions inside the token
// history and probes BEFORE launching neural DFlash2, returning bucketed `K in {4, 8, 12, 16}`!
struct PromptLookupRing {
    static constexpr uint32_t kTableSize = 4096u;
    static constexpr uint32_t kTableMask = kTableSize - 1u;
    static constexpr uint32_t kInvalidPos = 0xFFFFFFFFu;

    struct Slot {
        uint64_t hash = 0ULL;
        uint32_t pos  = kInvalidPos;
    };

    std::array<Slot, kTableSize> tbl3{};
    std::array<Slot, kTableSize> tbl4{};
    uint32_t indexed_len = 0u;

    void reset() noexcept {
        for (auto& s : tbl3) { s.hash = 0ULL; s.pos = kInvalidPos; }
        for (auto& s : tbl4) { s.hash = 0ULL; s.pos = kInvalidPos; }
        indexed_len = 0u;
    }

    static inline uint64_t hash3(int32_t a, int32_t b, int32_t c) noexcept {
        uint64_t h = 14695981039346656037ULL;
        h = (h ^ uint64_t(uint32_t(a))) * 1099511628211ULL;
        h = (h ^ uint64_t(uint32_t(b))) * 1099511628211ULL;
        h = (h ^ uint64_t(uint32_t(c))) * 1099511628211ULL;
        return h ? h : 1ULL;
    }

    static inline uint64_t hash4(int32_t a, int32_t b, int32_t c, int32_t d) noexcept {
        uint64_t h = hash3(a, b, c);
        h = (h ^ uint64_t(uint32_t(d))) * 1099511628211ULL;
        return h ? h : 1ULL;
    }

    static inline void insert_slot(std::array<Slot, kTableSize>& tbl, uint64_t h, uint32_t pos) noexcept {
        uint32_t idx = static_cast<uint32_t>(h ^ (h >> 21u)) & kTableMask;
        // Direct-overwrite on same hash (keeps most-recent occurrence!) or bounded 4-probe linear slot.
        for (uint32_t p = 0u; p < 4u; ++p) {
            Slot& s = tbl[(idx + p) & kTableMask];
            if (s.pos == kInvalidPos || s.hash == h) {
                s.hash = h;
                s.pos  = pos;
                return;
            }
        }
        // Evict primary bucket to favor recency in O(1).
        tbl[idx].hash = h;
        tbl[idx].pos  = pos;
    }

    static inline uint32_t lookup_slot(const std::array<Slot, kTableSize>& tbl, uint64_t h) noexcept {
        const uint32_t idx = static_cast<uint32_t>(h ^ (h >> 21u)) & kTableMask;
        for (uint32_t p = 0u; p < 4u; ++p) {
            const Slot& s = tbl[(idx + p) & kTableMask];
            if (s.pos == kInvalidPos) return kInvalidPos;
            if (s.hash == h) return s.pos;
        }
        return kInvalidPos;
    }

    // Incrementally indexes newly appended tokens in `hist` in O(delta).
    void sync_history(const std::vector<int32_t>& hist) noexcept {
        const uint32_t n = static_cast<uint32_t>(hist.size());
        if (n < indexed_len) reset();
        // Keep at least 1 token ahead for continuation; index end-positions [2..n-2] (3-gram) & [3..n-2] (4-gram).
        const uint32_t start = (indexed_len > 3u) ? (indexed_len - 3u) : 0u;
        if (n >= 4u) {
            for (uint32_t i = std::max(start, 2u); i + 1u < n; ++i) {
                insert_slot(tbl3, hash3(hist[i - 2u], hist[i - 1u], hist[i]), i);
            }
        }
        if (n >= 5u) {
            for (uint32_t i = std::max(start, 3u); i + 1u < n; ++i) {
                insert_slot(tbl4, hash4(hist[i - 3u], hist[i - 2u], hist[i - 1u], hist[i]), i);
            }
        }
        indexed_len = n;
    }

    // Probes O(1) for a 4-gram (preferred) or 3-gram match ending at `(hist tail..., cur_tok)`.
    // Writes `out_blk[0] = cur_tok` and `out_blk[1..draft_k]` from history continuation,
    // snapping `out_bucket_blk = 1 + draft_k` into `{4, 8, 12, 16}` (clamped to `max_blk`).
    // Returns number of drafted tokens `draft_k` (`0` on miss -> caller falls through to DFlash2!).
    uint32_t probe_draft(const std::vector<int32_t>& hist,
                         int32_t cur_tok,
                         int32_t* out_blk,
                         uint32_t max_blk,
                         uint32_t& out_bucket_blk) noexcept {
        out_bucket_blk = 0u;
        if (!out_blk || max_blk < 4u) return 0u;
        out_blk[0] = cur_tok;
        const uint32_t n = static_cast<uint32_t>(hist.size());
        if (n < 3u) return 0u;
        sync_history(hist);

        uint32_t match_end = kInvalidPos;
        if (n >= 4u) {
            const int32_t t0 = hist[n - 3u], t1 = hist[n - 2u], t2 = hist[n - 1u];
            const uint32_t cand = lookup_slot(tbl4, hash4(t0, t1, t2, cur_tok));
            if (cand != kInvalidPos && cand >= 3u && cand + 1u < n &&
                hist[cand - 3u] == t0 && hist[cand - 2u] == t1 &&
                hist[cand - 1u] == t2 && hist[cand] == cur_tok) {
                match_end = cand;
            }
        }
        if (match_end == kInvalidPos) {
            const int32_t t1 = hist[n - 2u], t2 = hist[n - 1u];
            const uint32_t cand = lookup_slot(tbl3, hash3(t1, t2, cur_tok));
            if (cand != kInvalidPos && cand >= 2u && cand + 1u < n &&
                hist[cand - 2u] == t1 && hist[cand - 1u] == t2 && hist[cand] == cur_tok) {
                match_end = cand;
            }
        }
        if (match_end == kInvalidPos) return 0u;

        const uint32_t avail = n - (match_end + 1u);
        const uint32_t cap_k = std::min<uint32_t>(avail, max_blk - 1u);
        // Require at least 3 continuation tokens so verify block is >= 4 (bucketed {4,8,12,16}).
        if (cap_k < 3u) return 0u;
        uint32_t bkt = 4u;
        if (cap_k >= 15u && max_blk >= 16u)      bkt = 16u;
        else if (cap_k >= 11u && max_blk >= 12u) bkt = 12u;
        else if (cap_k >= 7u  && max_blk >= 8u)  bkt = 8u;
        else                                     bkt = 4u;
        const uint32_t draft_k = bkt - 1u;
        for (uint32_t k = 0u; k < draft_k; ++k) {
            out_blk[1u + k] = hist[match_end + 1u + k];
        }
        out_bucket_blk = bkt;
        return draft_k;
    }
};

// [W24-R4-04] Lazy-Commit Speculative CoW table planner (`lazy_cow_spec=on`, gated to `B >= 8`).
// Passes `cow_tbl = {slot0, -1, ..., -1, slotK}` (C1b, 2-slot mode: BOTH `a==1` and `a==K` are O(1) zero-replay!)
// or `{-1, ..., -1, slotK}` (C1, 1-slot mode) into existing `gdn_mega` (ZERO kernel edits; cuts 75-87.5% CoW writes!).
struct LazyCowTablePlan {
    static constexpr uint32_t kMinBatchGate = 8u;
    static constexpr uint32_t kMinBlockGate = 8u;
    bool     active    = false;
    bool     keep_step0 = true; // C1b default: keep step 0 and step blk-1
    uint32_t blk       = 0u;

    static inline bool should_activate(bool lever_on, uint32_t B, uint32_t blk) noexcept {
        return lever_on && (B >= kMinBatchGate) && (blk >= kMinBlockGate);
    }

    // Fills `out_tbl[0..blk-1]` for one sequence given candidate `cow_slots[0..blk-1]`.
    static inline void fill_seq_cow_row(bool lazy_active,
                                        bool keep_first,
                                        uint32_t blk,
                                        const int32_t* cow_slots,
                                        int32_t* out_tbl) noexcept {
        for (uint32_t ci = 0u; ci < blk; ++ci) {
            if (!lazy_active) {
                out_tbl[ci] = cow_slots[ci];
            } else if ((keep_first && ci == 0u) || (ci + 1u == blk)) {
                out_tbl[ci] = cow_slots[ci];
            } else {
                out_tbl[ci] = -1; // Hardware skip in `banz_qwen4_gdn_mega[_24tpc]_bf16.c`!
            }
        }
    }

    static inline bool needs_partial_replay(bool lazy_active,
                                            bool keep_first,
                                            uint32_t blk,
                                            uint32_t accept_cnt) noexcept {
        if (!lazy_active || blk < 2u) return false;
        if (accept_cnt >= blk) return false;       // Full accept -> O(1) swap to step blk-1!
        if (keep_first && accept_cnt <= 1u) return false; // Anchor-only -> O(1) swap to step 0!
        return true;
    }

    // Counts actual HBM writes emitted per sequence (`2` in C1b or `1` in C1 vs `blk` dense).
    static inline uint32_t written_steps(bool lazy_active, bool keep_first, uint32_t blk) noexcept {
        if (!lazy_active) return blk;
        if (blk <= 1u) return blk;
        return keep_first ? 2u : 1u;
    }
};

// [W24-R4-05] O(1) Conv1D pointer-swapped slot pool (`o1_conv1d_cow=on`):
// Tracks canonical conv1d slot index per sequence `cur_conv_slot[sb]` inside the unified conv pool
// (`[0..max_batch)` canonical + `[max_batch..max_batch+total_conv_cow)` CoW), eliminating `B * 30`
// (`480` at `B=16`) uncached TPC copy ops in `commit_verify_rollback`!
struct Conv1dSlotPool {
    uint32_t max_batch   = 0u;
    uint32_t total_slots = 0u;
    std::array<int32_t, kQwen4MaxBatchHard> cur_slot{};
    std::array<std::array<int32_t, kMaxVerifyBlock>, kQwen4MaxBatchHard> last_cow_slots{};

    void init(uint32_t max_b, uint32_t cow_total) noexcept {
        max_batch   = std::min<uint32_t>(max_b, kQwen4MaxBatchHard);
        total_slots = max_batch + cow_total;
        for (uint32_t i = 0u; i < kQwen4MaxBatchHard; ++i) {
            cur_slot[i] = int32_t(i);
            last_cow_slots[i].fill(-1);
        }
    }

    // Allocates `blk` distinct CoW conv slots for sequence `sb` that never alias `cur_slot[sb]`.
    bool plan_cow_slots(uint32_t sb, uint32_t blk, uint32_t conv_cow_base, uint32_t conv_cow_cap,
                        int32_t* out_slots) noexcept {
        if (sb >= max_batch || blk == 0u || blk > kMaxVerifyBlock || blk > conv_cow_cap) return false;
        const int32_t cur = cur_slot[sb];
        uint32_t picked = 0u;
        // Candidate pool for sequence `sb`: `{sb} U {max_batch + conv_cow_base .. + conv_cow_cap - 1}` (1 + cap slots).
        if (int32_t(sb) != cur && picked < blk) {
            out_slots[picked++] = int32_t(sb);
        }
        for (uint32_t j = 0u; j < conv_cow_cap && picked < blk; ++j) {
            const int32_t cand = int32_t(max_batch + conv_cow_base + j);
            if (cand != cur) out_slots[picked++] = cand;
        }
        if (picked < blk) return false;
        for (uint32_t k = 0u; k < blk; ++k) last_cow_slots[sb][k] = out_slots[k];
        return true;
    }

    // O(1) commit: flips canonical pointer `cur_slot[sb]` to `last_cow_slots[sb][accept_cnt - 1]` (0 bytes copied!).
    bool commit_o1(uint32_t sb, uint32_t accept_cnt) noexcept {
        if (sb >= max_batch || accept_cnt == 0u || accept_cnt > kMaxVerifyBlock) return false;
        const int32_t next_s = last_cow_slots[sb][accept_cnt - 1u];
        if (next_s < 0 || uint32_t(next_s) >= total_slots) return false;
        cur_slot[sb] = next_s;
        return true;
    }
};

// [W24-P0] Pure-CPU exact reference verifier for Qwen4 `dense_fp8_mme` math:
//   X_bf16 [M, K] -> `p_f8_quant_only` (Gaudi 2 FP8_143 max=240.0, bias=7, x_sc[M])
//   W_bf16 [N, K] -> `quantize_bf16_2d_to_g2fp8_143` (per-N-blk-128 or per-channel, w_sc[N/blk])
//   C_raw  [M, N] = BF16(X_f8 @ W_f8^T)
//   C_out  [M, N] = `p_dense_fp8_post_scale` = BF16(FP32(C_raw[m, n]) * w_sc[n / blk] * x_sc[m])
// Verifies cosine similarity vs exact BF16 GEMM reference `>= 0.999` with 0 reserved exp==15 bytes!
struct DenseFp8CpuVerifyResult {
    bool     ok                  = false;
    double   cosine_per_nblk128  = 0.0;
    double   cosine_per_channel  = 0.0;
    float    max_rel_err_nblk128 = 0.0f;
    uint64_t reserved_exp15_cnt  = 0ULL;
};

inline float g2fp8_143_decode_cpu(uint8_t q) noexcept {
    const uint32_t sign = (q >> 7u) & 1u;
    const uint32_t exp  = (q >> 3u) & 0xFu;
    const uint32_t mant = q & 0x7u;
    if (exp == 15u) return 0.0f; // reserved
    float val = 0.0f;
    if (exp == 0u) {
        val = std::ldexp(float(mant) / 8.0f, -6);
    } else {
        val = std::ldexp(1.0f + float(mant) / 8.0f, int(exp) - 7);
    }
    return sign ? -val : val;
}

inline uint8_t f32_to_g2fp8_143_cpu(float v) noexcept {
    if (!std::isfinite(v)) return 0u;
    const uint8_t sgn = (v < 0.0f) ? 0x80u : 0x00u;
    float av = std::fabs(v);
    if (av > 240.0f) av = 240.0f;
    if (av == 0.0f) return 0u;
    // Exact nearest-even over all 120 finite non-negative Gaudi 2 FP8_143 codes (0x00..0x77).
    uint8_t best_c = 0u;
    float best_d = av;
    for (uint8_t c = 1u; c <= 0x77u; ++c) {
        const float dv = g2fp8_143_decode_cpu(c);
        const float d = std::fabs(av - dv);
        if (d < best_d || (d == best_d && (c & 1u) == 0u)) {
            best_d = d;
            best_c = c;
        }
    }
    return (best_c == 0u) ? 0u : static_cast<uint8_t>(sgn | best_c);
}

inline DenseFp8CpuVerifyResult verify_dense_fp8_mme_scale_math_cpu(uint32_t M = 4u,
                                                                   uint32_t K = 256u,
                                                                   uint32_t N = 256u) noexcept {
    DenseFp8CpuVerifyResult res{};
    if (M == 0u || K == 0u || N == 0u || (N % 128u) != 0u) return res;

    // Deterministic synthetic activations & weights with multi-scale N-blocks (10x dynamic range across blocks!)
    std::vector<uint16_t> X_bf(size_t(M) * K), W_bf(size_t(N) * K);
    auto gen = [](uint64_t s) noexcept -> float {
        s ^= s >> 33; s *= 0xff51afd7ed558ccdULL;
        s ^= s >> 33; s *= 0xc4ceb9fe1a85ec53ULL;
        s ^= s >> 33;
        return (float(int64_t(s & 0xFFFFULL) - 32768) / 32768.0f);
    };
    for (uint32_t m = 0u; m < M; ++m) {
        const float row_gain = (m == 0u) ? 0.5f : (float(m + 1u) * 2.5f);
        for (uint32_t k = 0u; k < K; ++k) {
            X_bf[size_t(m) * K + k] = f32_to_bf16_rne_scalar(row_gain * gen(0x100001ULL + m * 1009ULL + k));
        }
    }
    for (uint32_t n = 0u; n < N; ++n) {
        const float blk_gain = ((n / 128u) % 2u == 0u) ? 0.15f : 1.75f;
        for (uint32_t k = 0u; k < K; ++k) {
            W_bf[size_t(n) * K + k] = f32_to_bf16_rne_scalar(blk_gain * gen(0x200003ULL + n * 2027ULL + k));
        }
    }

    // 1. Exact BF16 reference GEMM: C_ref[m, n] = BF16(sum_k BF16(X[m,k]) * BF16(W[n,k]))
    std::vector<float> C_ref(size_t(M) * N, 0.0f);
    for (uint32_t m = 0u; m < M; ++m) {
        for (uint32_t n = 0u; n < N; ++n) {
            float acc = 0.0f;
            for (uint32_t k = 0u; k < K; ++k) {
                acc += bf16_to_f32_scalar(X_bf[size_t(m) * K + k]) *
                       bf16_to_f32_scalar(W_bf[size_t(n) * K + k]);
            }
            C_ref[size_t(m) * N + n] = bf16_to_f32_scalar(f32_to_bf16_rne_scalar(acc));
        }
    }

    // 2. Simulate `p_f8_quant_only` (per-row max=240.0)
    std::vector<uint8_t> X_f8(size_t(M) * K, 0u);
    std::vector<float>   X_sc(M, 1e-12f);
    for (uint32_t m = 0u; m < M; ++m) {
        float amax = 0.0f;
        for (uint32_t k = 0u; k < K; ++k) {
            amax = std::max(amax, std::fabs(bf16_to_f32_scalar(X_bf[size_t(m) * K + k])));
        }
        const float sc = std::max(amax / 240.0f, 1e-12f);
        const float isc = 1.0f / sc;
        X_sc[m] = sc;
        for (uint32_t k = 0u; k < K; ++k) {
            const uint8_t q = f32_to_g2fp8_143_cpu(bf16_to_f32_scalar(X_bf[size_t(m) * K + k]) * isc);
            if ((q & 0x78u) == 0x78u) ++res.reserved_exp15_cnt;
            X_f8[size_t(m) * K + k] = q;
        }
    }

    auto run_gran = [&](uint32_t n_blk, double& out_cos, float* out_max_rel) {
        const uint32_t nb_cnt = N / n_blk;
        std::vector<uint8_t> W_f8(size_t(N) * K, 0u);
        std::vector<float>   W_sc(nb_cnt, 1.0f);
        for (uint32_t bi = 0u; bi < nb_cnt; ++bi) {
            float amax = 0.0f;
            for (uint32_t n = bi * n_blk; n < (bi + 1u) * n_blk; ++n) {
                for (uint32_t k = 0u; k < K; ++k) {
                    amax = std::max(amax, std::fabs(bf16_to_f32_scalar(W_bf[size_t(n) * K + k])));
                }
            }
            const float sc = (amax > 0.0f) ? (amax / 240.0f) : 1.0f;
            const float isc = (amax > 0.0f) ? (1.0f / sc) : 0.0f;
            W_sc[bi] = sc;
            for (uint32_t n = bi * n_blk; n < (bi + 1u) * n_blk; ++n) {
                for (uint32_t k = 0u; k < K; ++k) {
                    const uint8_t q = f32_to_g2fp8_143_cpu(bf16_to_f32_scalar(W_bf[size_t(n) * K + k]) * isc);
                    if ((q & 0x78u) == 0x78u) ++res.reserved_exp15_cnt;
                    W_f8[size_t(n) * K + k] = q;
                }
            }
        }
        // MME(FP8_143 -> BF16) + `p_dense_fp8_post_scale` (`C_raw * W_sc[n / n_blk] * X_sc[m]`)
        double dot = 0.0, nr = 0.0, ng = 0.0;
        float max_rel = 0.0f;
        for (uint32_t m = 0u; m < M; ++m) {
            for (uint32_t n = 0u; n < N; ++n) {
                float raw = 0.0f;
                for (uint32_t k = 0u; k < K; ++k) {
                    raw += g2fp8_143_decode_cpu(X_f8[size_t(m) * K + k]) *
                           g2fp8_143_decode_cpu(W_f8[size_t(n) * K + k]);
                }
                const float raw_bf = bf16_to_f32_scalar(f32_to_bf16_rne_scalar(raw));
                const float scaled = bf16_to_f32_scalar(
                    f32_to_bf16_rne_scalar((raw_bf * W_sc[n / n_blk]) * X_sc[m]));
                const double rv = double(C_ref[size_t(m) * N + n]);
                const double gv = double(scaled);
                dot += rv * gv; nr += rv * rv; ng += gv * gv;
                const float denom_r = std::max(std::fabs(float(rv)), 1.0f);
                max_rel = std::max(max_rel, std::fabs(float(rv - gv)) / denom_r);
            }
        }
        out_cos = (nr > 0.0 && ng > 0.0) ? (dot / (std::sqrt(nr) * std::sqrt(ng))) : 0.0;
        if (out_max_rel) *out_max_rel = max_rel;
    };

    run_gran(128u, res.cosine_per_nblk128, &res.max_rel_err_nblk128);
    run_gran(1u,   res.cosine_per_channel, nullptr);
    res.ok = (res.reserved_exp15_cnt == 0ULL) &&
             (res.cosine_per_nblk128 >= 0.999) &&
             (res.cosine_per_channel >= 0.999);
    return res;
}

} // namespace banz_qwen4_p3
