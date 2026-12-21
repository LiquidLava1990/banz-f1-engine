// SPDX-License-Identifier: Apache-2.0
#pragma once
// Model-Agnostic On-Device Speculative Verification & Lock-Free PCIe Completion Ring
// (`tools/banz_ondev_spec_loop.hpp`).
//
// Shared across DeepSeek (`DirectDecodeEngine`) and Qwen4 (`Qwen4DirectDecodeEngine`).
// Eliminates per-step host D2H/CPU/H2D speculative verification round-trips by:
//   1. Launching `banz_ondev_spec_verify_i32` directly on-device after `lm_head` argmax / sampling.
//   2. Publishing per-slot `{step_seq, accept_cnt, emitted_tok[0..5]}` into a 256B-aligned
//      4-slot lock-free PCIe host completion ring (`OnDevSpecHostRing`, zero `memcpy_d2h`).
//   3. Polling the sentinel `step_seq` word asynchronously on host with acquire ordering,
//      draining emitted tokens, and emitting an exact KV rollback plan for rejected slots.
//
// Control (opt-in; default OFF, fail-closed):
//   - BANZ_ONDEV_SPEC_LOOP : "0" (default, disabled) or "1" (enabled).
//     Fails closed whenever disabled, PCIe ring buffer is unavailable/unaligned,
//     tree-spec mode is active, or batch/draft dimensions exceed hardware bounds.

#include "banz/scal_packets.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

namespace banz::spec {

// ============================================================================
// 1. Constants, Env Toggle & Kernel ABI Definitions
// ============================================================================

inline constexpr std::string_view kEnvOnDevSpecLoop           = "BANZ_ONDEV_SPEC_LOOP";
inline constexpr const char*      kOnDevSpecVerifyKernelName  = "banz_ondev_spec_verify_i32";

inline constexpr uint32_t kOnDevSpecMaxSlots          = 24u;
inline constexpr uint32_t kOnDevSpecMaxDraftK         = 7u;
inline constexpr uint32_t kOnDevSpecMaxEmitted        = kOnDevSpecMaxDraftK + 1u; // 8
inline constexpr uint32_t kOnDevSpecHostPktWords      = 8u;                       // [0]=seq,[1]=cnt,[2..7]=tok[0..5]
inline constexpr uint32_t kOnDevSpecHostPktWordsExt   = 10u;                      // +[8]=tok[6],[9]=hit_eos
inline constexpr uint32_t kOnDevSpecHostPktWordsWide  = 11u;                      // +[10]=tok[7], preserve EOS at [9]
inline constexpr uint32_t kOnDevSpecRingDepth         = 4u;
inline constexpr size_t   kOnDevSpecRingAlignBytes    = 256u;
inline constexpr size_t   kOnDevSpecRingSlotBytes     = 768u;                     // 24 * 8 * 4 B (3 * 256 B)
inline constexpr size_t   kOnDevSpecRingSlotBytesExt  = 1024u;                    // align_up(24 * 10 * 4, 256)
inline constexpr uint64_t kOnDevSpecDefaultSpinLimit  = 50'000'000ULL;

static_assert((kOnDevSpecRingDepth & (kOnDevSpecRingDepth - 1u)) == 0u,
              "OnDevSpecHostRing depth must be a power of two");
static_assert((kOnDevSpecRingSlotBytes % kOnDevSpecRingAlignBytes) == 0u,
              "Standard ring slot stride must be 256B aligned");
static_assert((kOnDevSpecRingSlotBytesExt % kOnDevSpecRingAlignBytes) == 0u,
              "Extended ring slot stride must be 256B aligned");
static_assert(kOnDevSpecRingSlotBytes >= kOnDevSpecMaxSlots * kOnDevSpecHostPktWords * sizeof(int32_t),
              "Standard ring slot must hold 24 slots of 8 int32 words");
static_assert(kOnDevSpecRingSlotBytesExt >= kOnDevSpecMaxSlots * kOnDevSpecHostPktWordsExt * sizeof(int32_t),
              "Extended ring slot must hold 24 slots of 10 int32 words");

enum class OnDevSpecVerifyMode : uint32_t {
    kGreedy     = 0u,
    kStochastic = 1u,
    kPerSlot    = 2u,
};

inline constexpr uint32_t kOnDevSpecSlotFlagActive     = 1u << 0;
inline constexpr uint32_t kOnDevSpecSlotFlagStochastic = 1u << 1;
inline constexpr uint32_t kOnDevSpecKernelFlagSkipHost = 1u << 0;

// Strictly opt-in env parser: only exact "1" enables; nullptr / "" / "0" / anything else fails closed.
inline bool parse_ondev_spec_loop_env(const char* raw) noexcept {
    return raw != nullptr && std::strcmp(raw, "1") == 0;
}

inline bool ondev_spec_loop_env_enabled() noexcept {
    return parse_ondev_spec_loop_env(std::getenv(kEnvOnDevSpecLoop.data()));
}

namespace detail {

inline void spec_cpu_relax() noexcept {
#if defined(__x86_64__) || defined(_M_X64)
    _mm_pause();
#elif defined(__aarch64__)
    __asm__ __volatile__("yield" ::: "memory");
#else
    std::atomic_signal_fence(std::memory_order_seq_cst);
#endif
}

inline void atomic_store_i32_release(volatile int32_t* ptr, int32_t val) noexcept {
#if defined(__GNUC__) || defined(__clang__)
    __atomic_store_n(ptr, val, __ATOMIC_RELEASE);
#else
    std::atomic_thread_fence(std::memory_order_release);
    *ptr = val;
#endif
}

inline int32_t atomic_load_i32_acquire(const volatile int32_t* ptr) noexcept {
#if defined(__GNUC__) || defined(__clang__)
    return __atomic_load_n(ptr, __ATOMIC_ACQUIRE);
#else
    const int32_t v = *ptr;
    std::atomic_thread_fence(std::memory_order_acquire);
    return v;
#endif
}

inline ::ge::BlockTpcTensor make_tpc_tensor_2d(uint64_t dev_va,
                                               ::ge::TpcTensorDataType dt,
                                               uint32_t dim0_size,
                                               uint32_t dim1_size) noexcept {
    ::ge::BlockTpcTensor t{};
    const uint32_t d0     = std::max(1u, dim0_size);
    const uint32_t d1     = std::max(1u, dim1_size);
    const uint32_t last_d = (d1 > 1u) ? 1u : 0u;
    t.base_addr_low       = static_cast<uint32_t>(dev_va & 0xFFFFFFFFULL);
    t.base_addr_high      = static_cast<uint32_t>(dev_va >> 32u);
    t.tensor_config       = (static_cast<uint32_t>(dt) & 0xFu) | (0x1Fu << 8u) | (last_d << 16u);
    t.dim_0_size          = d0;
    t.dim_0_stride        = 1u;
    t.dim_1_size          = d1;
    t.dim_1_stride        = d0;
    t.dim_2_size          = 1u;
    t.dim_3_size          = 1u;
    t.dim_4_size          = 1u;
    return t;
}

// Bit-exact IEEE-754 FP32 stochastic rejection predicate matching `spec_stochastic_accept` in
// `kernels/src/banz_ondev_spec_verify_i32.c` (no division, no SFU LUTs).
inline bool stochastic_accept_f32(float pt, float pd, float u) noexcept {
    uint32_t pt_u = 0u;
    uint32_t pd_u = 0u;
    uint32_t u_u  = 0u;
    std::memcpy(&pt_u, &pt, sizeof(pt_u));
    std::memcpy(&pd_u, &pd, sizeof(pd_u));
    std::memcpy(&u_u, &u, sizeof(u_u));

    if ((pt_u - 1u) >= 0x7F7FFFFFu) return false;
    if ((pd_u - 1u) >= 0x7F7FFFFFu) return false;
    if (!(u_u < 0x3F800000u || u_u == 0x80000000u)) return false;

    if (pt_u >= pd_u) return true;
    if ((u_u & 0x7FFFFFFFu) == 0u) return true;

    const float lhs = u * pd;
    return lhs < pt;
}

} // namespace detail

// ============================================================================
// 2. Lock-Free 4-Slot 256B-Aligned PCIe Host Completion Ring
// ============================================================================

class OnDevSpecHostRing {
public:
    static constexpr size_t slot_stride_bytes(uint32_t pkt_words = kOnDevSpecHostPktWords) noexcept {
        if (pkt_words == kOnDevSpecHostPktWordsWide) {
            constexpr size_t bytes = kOnDevSpecMaxSlots * kOnDevSpecHostPktWordsWide * sizeof(int32_t);
            return ((bytes + kOnDevSpecRingAlignBytes - 1) / kOnDevSpecRingAlignBytes) * kOnDevSpecRingAlignBytes;
        }
        return (pkt_words >= kOnDevSpecHostPktWordsExt) ? kOnDevSpecRingSlotBytesExt
                                                        : kOnDevSpecRingSlotBytes;
    }

    static constexpr size_t total_ring_bytes(uint32_t pkt_words = kOnDevSpecHostPktWords) noexcept {
        return kOnDevSpecRingDepth * slot_stride_bytes(pkt_words);
    }

    static constexpr uint32_t ring_index(int32_t step_seq) noexcept {
        return static_cast<uint32_t>(step_seq - 1) & (kOnDevSpecRingDepth - 1u);
    }

    bool attach(void* host_ptr,
                uint64_t dev_va,
                size_t bytes,
                uint32_t pkt_words = kOnDevSpecHostPktWords,
                std::string* err = nullptr) noexcept {
        detach();
        if (host_ptr == nullptr || dev_va == 0ULL) {
            if (err != nullptr) *err = "OnDevSpecHostRing: null host pointer or zero PCIe device VA";
            return false;
        }
        if (pkt_words != kOnDevSpecHostPktWords && pkt_words != kOnDevSpecHostPktWordsExt &&
            pkt_words != kOnDevSpecHostPktWordsWide) {
            if (err != nullptr) *err = "OnDevSpecHostRing: unsupported packet word count (expected 8, 10 or 11)";
            return false;
        }
        const auto host_addr = reinterpret_cast<uintptr_t>(host_ptr);
        if ((host_addr & (kOnDevSpecRingAlignBytes - 1u)) != 0u ||
            (dev_va & (kOnDevSpecRingAlignBytes - 1u)) != 0ULL) {
            if (err != nullptr) *err = "OnDevSpecHostRing: buffer and device VA must be 256B aligned";
            return false;
        }
        const size_t stride = slot_stride_bytes(pkt_words);
        const size_t needed = total_ring_bytes(pkt_words);
        if (bytes < needed) {
            if (err != nullptr) *err = "OnDevSpecHostRing: backing buffer too small for 4-slot ring";
            return false;
        }

        host_base_   = static_cast<volatile uint8_t*>(host_ptr);
        dev_va_base_ = dev_va;
        slot_bytes_  = stride;
        total_bytes_ = needed;
        pkt_words_   = pkt_words;

        // Clear all sentinel words across the 4 ring slots before enabling.
        for (uint32_t r = 0u; r < kOnDevSpecRingDepth; ++r) {
            volatile int32_t* slot = slot_words_by_index(r);
            for (uint32_t b = 0u; b < kOnDevSpecMaxSlots; ++b) {
                detail::atomic_store_i32_release(slot + static_cast<size_t>(b) * pkt_words_, 0);
            }
        }
        return true;
    }

    void detach() noexcept {
        host_base_   = nullptr;
        dev_va_base_ = 0ULL;
        slot_bytes_  = 0u;
        total_bytes_ = 0u;
        pkt_words_   = kOnDevSpecHostPktWords;
    }

    bool     valid() const noexcept { return host_base_ != nullptr && dev_va_base_ != 0ULL; }
    uint32_t pkt_words() const noexcept { return pkt_words_; }
    size_t   slot_bytes() const noexcept { return slot_bytes_; }
    size_t   total_bytes() const noexcept { return total_bytes_; }

    uint64_t slot_dev_va(int32_t step_seq) const noexcept {
        if (!valid() || step_seq <= 0) return 0ULL;
        return dev_va_base_ + static_cast<uint64_t>(ring_index(step_seq)) * slot_bytes_;
    }

    volatile int32_t* slot_host_ptr(int32_t step_seq) const noexcept {
        if (!valid() || step_seq <= 0) return nullptr;
        return slot_words_by_index(ring_index(step_seq));
    }

    // Clears sentinel words for `step_seq`'s ring slot before device submission so an old
    // completion from 4 steps earlier can never satisfy the spin-poll.
    void arm_slot(int32_t step_seq, uint32_t batch_size) noexcept {
        if (!valid() || step_seq <= 0) return;
        volatile int32_t* base = slot_host_ptr(step_seq);
        const uint32_t    n    = std::min(batch_size, kOnDevSpecMaxSlots);
        for (uint32_t b = 0u; b < n; ++b) {
            volatile int32_t* pkt = base + static_cast<size_t>(b) * pkt_words_;
            pkt[1]                = 0;
            for (uint32_t i = 2u; i < pkt_words_; ++i) pkt[i] = -1;
            detail::atomic_store_i32_release(&pkt[0], 0);
        }
    }

    bool is_packet_ready(int32_t step_seq, uint32_t batch_size) const noexcept {
        if (!valid() || step_seq <= 0 || batch_size == 0u || batch_size > kOnDevSpecMaxSlots) {
            return false;
        }
        const volatile int32_t* base = slot_host_ptr(step_seq);
        for (uint32_t b = 0u; b < batch_size; ++b) {
            const volatile int32_t* pkt = base + static_cast<size_t>(b) * pkt_words_;
            if (detail::atomic_load_i32_acquire(&pkt[0]) != step_seq) {
                return false;
            }
        }
        return true;
    }

    bool read_slot_packet(int32_t step_seq,
                          uint32_t batch_idx,
                          int32_t& out_accept_cnt,
                          std::array<int32_t, kOnDevSpecMaxEmitted>& out_emitted,
                          int32_t* out_hit_eos = nullptr) const noexcept {
        if (!valid() || step_seq <= 0 || batch_idx >= kOnDevSpecMaxSlots) return false;
        const volatile int32_t* base = slot_host_ptr(step_seq);
        const volatile int32_t* pkt  = base + static_cast<size_t>(batch_idx) * pkt_words_;
        if (detail::atomic_load_i32_acquire(&pkt[0]) != step_seq) return false;

        out_accept_cnt = pkt[1];
        out_emitted.fill(-1);
        for (uint32_t i = 0u; i < 6u; ++i) {
            out_emitted[i] = pkt[2u + i];
        }
        if (pkt_words_ >= 9u) {
            out_emitted[6] = pkt[8];
        }
        if (pkt_words_ >= kOnDevSpecHostPktWordsWide) out_emitted[7] = pkt[10];
        if (out_hit_eos != nullptr) {
            *out_hit_eos = (pkt_words_ >= 10u) ? pkt[9] : -1;
        }
        return true;
    }

private:
    volatile int32_t* slot_words_by_index(uint32_t idx) const noexcept {
        return reinterpret_cast<volatile int32_t*>(host_base_ + static_cast<size_t>(idx) * slot_bytes_);
    }

    volatile uint8_t* host_base_   = nullptr;
    uint64_t          dev_va_base_ = 0ULL;
    size_t            slot_bytes_  = 0u;
    size_t            total_bytes_ = 0u;
    uint32_t          pkt_words_   = kOnDevSpecHostPktWords;
};

// ============================================================================
// 3. Launch Descriptor, Step Decoding, KV Rollback & Token Drain Types
// ============================================================================

struct OnDevSpecDeviceBuffers {
    uint64_t draft_ids_va     = 0ULL; // I32 [K, B] (optional when max_k == 0)
    uint64_t target_ids_va    = 0ULL; // I32 [K+1, B]
    uint64_t target_probs_va  = 0ULL; // F32 [K, B] (optional when mode == kGreedy or max_k == 0)
    uint64_t draft_probs_va   = 0ULL; // F32 [K, B] (optional when mode == kGreedy or max_k == 0)
    uint64_t rand_u_va        = 0ULL; // F32 [K, B] (optional when mode == kGreedy or max_k == 0)
    uint64_t slot_meta_va     = 0ULL; // I32 [4, B]
    uint64_t out_slot_meta_va = 0ULL; // I32 [4, B]
    uint64_t out_emitted_va   = 0ULL; // I32 [K+1, B]
};

struct OnDevSpecVerifyRequest {
    uint32_t               batch_size       = 0u;
    uint32_t               max_k            = 0u;
    OnDevSpecVerifyMode    mode             = OnDevSpecVerifyMode::kGreedy;
    int32_t                step_seq         = 0; // <= 0 auto-assigns next monotonic step_seq
    bool                   tree_spec_active = false;
    uint32_t               kernel_flags     = 0u;
    OnDevSpecDeviceBuffers bufs{};
};

// Exact Gaudi 2 Direct-SCAL launch descriptor matching `banz_ondev_spec_verify_i32.c`.
struct OnDevSpecVerifyLaunchDesc {
    const char*                           kernel_name     = kOnDevSpecVerifyKernelName;
    int32_t                               step_seq        = 0;
    uint32_t                              ring_slot       = 0u;
    uint64_t                              host_pkt_dev_va = 0ULL;
    std::array<::ge::BlockTpcTensor, 9>   tensors{};
    std::array<uint32_t, 5>               srfs{};
    std::array<uint32_t, 5>               grid_size       = {1u, 1u, 1u, 1u, 1u};
    std::array<uint32_t, 5>               box_size        = {1u, 1u, 1u, 1u, 1u};
    bool                                  small_vlm       = false;
    bool                                  pin_tpc0        = true;

    std::vector<::ge::BlockTpcTensor> tensors_vec() const {
        return std::vector<::ge::BlockTpcTensor>(tensors.begin(), tensors.end());
    }
    std::vector<uint32_t> srfs_vec() const {
        return std::vector<uint32_t>(srfs.begin(), srfs.end());
    }
};

struct OnDevSpecSlotInput {
    int32_t  slot_id    = -1;
    int32_t  cur_pos    = 0;
    uint32_t draft_len  = 0u;
    int32_t  eos_id     = -1;
    bool     active     = false;
    bool     stochastic = false;
};

struct OnDevSpecSlotOutcome {
    int32_t                                   slot_id              = -1;
    bool                                      active               = false;
    int32_t                                   cur_pos              = 0;
    int32_t                                   new_pos              = 0;
    uint32_t                                  draft_len            = 0u;
    uint32_t                                  accept_cnt           = 0u;
    uint32_t                                  accepted_drafts      = 0u;
    uint32_t                                  rollback_kv_rows     = 0u;
    bool                                      hit_eos              = false;
    bool                                      needs_rollback       = false;
    bool                                      needs_bonus_fallback = false;
    int32_t                                   next_anchor          = -1;
    std::array<int32_t, kOnDevSpecMaxEmitted> emitted              = {-1, -1, -1, -1, -1, -1, -1, -1};
};

struct OnDevSpecStepResult {
    int32_t                                               step_seq             = 0;
    uint32_t                                              ring_slot            = 0u;
    uint32_t                                              batch_size           = 0u;
    uint32_t                                              total_emitted        = 0u;
    uint32_t                                              total_rollback_slots = 0u;
    std::array<OnDevSpecSlotOutcome, kOnDevSpecMaxSlots>  slots{};
};

struct OnDevSpecKvRollbackEntry {
    int32_t  slot_id          = -1;
    int32_t  committed_pos    = 0;
    uint32_t rollback_kv_rows = 0u;
};

struct OnDevSpecTokenEvent {
    int32_t slot_id  = -1;
    int32_t token_id = -1;
    int32_t position = 0;
    bool    is_eos   = false;
};

// ============================================================================
// 4. Bit-Exact Reference CPU Oracle (`cpu_verify_reference`)
// ============================================================================

struct OnDevSpecCpuRefInput {
    uint32_t            batch_size    = 0u;
    uint32_t            max_k         = 0u;
    OnDevSpecVerifyMode mode          = OnDevSpecVerifyMode::kGreedy;
    int32_t             step_seq      = 1;
    uint32_t            kernel_flags  = 0u;
    const int32_t*      draft_ids     = nullptr; // [draft_dim0, B]
    const int32_t*      target_ids    = nullptr; // [target_dim0, B]
    const float*        target_probs  = nullptr; // [draft_dim0, B] (optional in greedy)
    const float*        draft_probs   = nullptr; // [draft_dim0, B] (optional in greedy)
    const float*        rand_u        = nullptr; // [draft_dim0, B] (optional in greedy)
    const int32_t*      slot_meta     = nullptr; // [4, B]
    uint32_t            draft_dim0    = 0u;      // 0 => max(1, max_k)
    uint32_t            target_dim0   = 0u;      // 0 => max_k + 1
    uint32_t            emit_dim0     = 0u;      // 0 => max_k + 1
    uint32_t            host_pkt_dim0 = kOnDevSpecHostPktWords;
};

struct OnDevSpecCpuRefOutput {
    int32_t*          out_slot_meta = nullptr; // [4, B]
    int32_t*          out_emitted   = nullptr; // [emit_dim0, B]
    volatile int32_t* host_pkt      = nullptr; // [host_pkt_dim0, B] (optional)
};

// Executes the exact scalar algorithm and sentinel write ordering of
// `kernels/src/banz_ondev_spec_verify_i32.c` bit-for-bit on CPU.
inline bool cpu_verify_reference(const OnDevSpecCpuRefInput& in,
                                 const OnDevSpecCpuRefOutput& out,
                                 std::string* err = nullptr) noexcept {
    if (in.batch_size == 0u || in.batch_size > kOnDevSpecMaxSlots) {
        if (err != nullptr) *err = "cpu_verify_reference: batch_size out of [1..24]";
        return false;
    }
    if (in.max_k > kOnDevSpecMaxDraftK) {
        if (err != nullptr) *err = "cpu_verify_reference: max_k out of [0..7]";
        return false;
    }
    if (in.target_ids == nullptr || in.slot_meta == nullptr ||
        out.out_slot_meta == nullptr || out.out_emitted == nullptr) {
        if (err != nullptr) *err = "cpu_verify_reference: missing required input/output tensor pointer";
        return false;
    }
    const uint32_t d_dim0 = (in.draft_dim0 > 0u) ? in.draft_dim0 : std::max(1u, in.max_k);
    const uint32_t t_dim0 = (in.target_dim0 > 0u) ? in.target_dim0 : (in.max_k + 1u);
    const uint32_t e_dim0 = std::min<uint32_t>(
        (in.emit_dim0 > 0u) ? in.emit_dim0 : (in.max_k + 1u), kOnDevSpecMaxEmitted);

    if (t_dim0 < 1u || e_dim0 < 1u) {
        if (err != nullptr) *err = "cpu_verify_reference: invalid target/emit dim0";
        return false;
    }
    const uint32_t k_eff = std::min<uint32_t>({in.max_k, kOnDevSpecMaxDraftK, t_dim0 - 1u, e_dim0 - 1u});
    if (k_eff > 0u && in.draft_ids == nullptr) {
        if (err != nullptr) *err = "cpu_verify_reference: draft_ids required when max_k > 0";
        return false;
    }
    if (k_eff > 0u && in.mode != OnDevSpecVerifyMode::kGreedy &&
        (in.target_probs == nullptr || in.draft_probs == nullptr || in.rand_u == nullptr)) {
        if (err != nullptr) *err = "cpu_verify_reference: prob/rand tensors required for stochastic mode";
        return false;
    }

    const bool write_host =
        ((in.kernel_flags & kOnDevSpecKernelFlagSkipHost) == 0u) && (out.host_pkt != nullptr);
    const uint32_t hp_d0 = write_host ? in.host_pkt_dim0 : 0u;

    // Pass 1: Verify every slot and write device outputs + non-sentinel host_pkt payload words.
    for (uint32_t b = 0u; b < in.batch_size; ++b) {
        const int32_t* sm         = in.slot_meta + static_cast<size_t>(b) * 4u;
        const int32_t  cur_pos    = sm[0];
        const int32_t  draft_len  = sm[1];
        const int32_t  eos_id     = sm[2];
        const uint32_t slot_flags = static_cast<uint32_t>(sm[3]);

        std::array<int32_t, kOnDevSpecMaxEmitted> emit{};
        emit.fill(-1);

        int32_t new_pos    = cur_pos;
        int32_t accept_cnt = 0;
        int32_t bonus_tok  = -1;
        int32_t hit_eos    = 0;

        if ((slot_flags & kOnDevSpecSlotFlagActive) != 0u) {
            int32_t len = draft_len;
            if (len < 0) len = 0;
            if (static_cast<uint32_t>(len) > k_eff) len = static_cast<int32_t>(k_eff);

            const bool use_stoch =
                (in.mode == OnDevSpecVerifyMode::kStochastic) ||
                ((in.mode == OnDevSpecVerifyMode::kPerSlot) &&
                 ((slot_flags & kOnDevSpecSlotFlagStochastic) != 0u));

            int32_t accepted_drafts = 0;
            for (int32_t j = 0; j < len; ++j) {
                const size_t  d_off = static_cast<size_t>(b) * d_dim0 + static_cast<size_t>(j);
                const int32_t d_tok = in.draft_ids[d_off];
                bool          ok    = false;
                if (d_tok >= 0) {
                    if (use_stoch) {
                        ok = detail::stochastic_accept_f32(
                            in.target_probs[d_off], in.draft_probs[d_off], in.rand_u[d_off]);
                    } else {
                        const size_t  t_off = static_cast<size_t>(b) * t_dim0 + static_cast<size_t>(j);
                        const int32_t t_tok = in.target_ids[t_off];
                        ok                  = (t_tok >= 0 && t_tok == d_tok);
                    }
                }
                if (!ok) break;
                emit[static_cast<size_t>(accepted_drafts)] = d_tok;
                ++accepted_drafts;
                if (eos_id >= 0 && d_tok == eos_id) {
                    hit_eos = 1;
                    break;
                }
            }

            if (hit_eos != 0) {
                accept_cnt = accepted_drafts;
                bonus_tok  = -1;
            } else {
                const size_t  t_off     = static_cast<size_t>(b) * t_dim0 + static_cast<size_t>(accepted_drafts);
                const int32_t final_tok = in.target_ids[t_off];
                emit[static_cast<size_t>(accepted_drafts)] = final_tok;
                accept_cnt = accepted_drafts + 1;
                bonus_tok  = final_tok;
                if (eos_id >= 0 && final_tok == eos_id) {
                    hit_eos = 1;
                }
            }
            new_pos = cur_pos + accept_cnt;
        }

        int32_t* osm = out.out_slot_meta + static_cast<size_t>(b) * 4u;
        osm[0]       = new_pos;
        osm[1]       = accept_cnt;
        osm[2]       = bonus_tok;
        osm[3]       = hit_eos;

        int32_t* oem = out.out_emitted + static_cast<size_t>(b) * e_dim0;
        for (uint32_t i = 0u; i < e_dim0; ++i) {
            oem[i] = emit[i];
        }

        if (write_host && hp_d0 >= 8u) {
            volatile int32_t* hp = out.host_pkt + static_cast<size_t>(b) * hp_d0;
            hp[1]                = accept_cnt;
            for (uint32_t i = 0u; i < 6u; ++i) {
                hp[2u + i] = emit[i];
            }
            if (hp_d0 >= 9u) hp[8] = emit[6];
            if (hp_d0 >= 10u) hp[9] = hit_eos;
            if (hp_d0 >= kOnDevSpecHostPktWordsWide) hp[10] = emit[7];
        }
    }

    // Mirrors TPC `cache_flush(0)` BEFORE writing sentinel `step_seq`.
    std::atomic_thread_fence(std::memory_order_release);

    if (write_host && hp_d0 >= 1u) {
        for (int32_t b = static_cast<int32_t>(in.batch_size) - 1; b >= 0; --b) {
            volatile int32_t* hp = out.host_pkt + static_cast<size_t>(b) * hp_d0;
            detail::atomic_store_i32_release(&hp[0], in.step_seq);
        }
        // Mirrors TPC `cache_flush(0)` AFTER writing sentinel `step_seq`.
        std::atomic_thread_fence(std::memory_order_release);
    }
    return true;
}

// ============================================================================
// 5. Model-Agnostic On-Device Speculative Loop Runtime (`OnDevSpecLoop`)
// ============================================================================

class OnDevSpecLoop {
public:
    OnDevSpecLoop() noexcept : enabled_(ondev_spec_loop_env_enabled()) {}
    explicit OnDevSpecLoop(bool enable_override) noexcept : enabled_(enable_override) {}

    void set_enabled(bool enabled) noexcept { enabled_ = enabled; }
    bool enabled() const noexcept { return enabled_; }

    bool attach_ring(void* host_ptr,
                     uint64_t dev_va,
                     size_t bytes,
                     uint32_t pkt_words = kOnDevSpecHostPktWords,
                     std::string* err = nullptr) noexcept {
        return ring_.attach(host_ptr, dev_va, bytes, pkt_words, err);
    }

    void detach_ring() noexcept { ring_.detach(); }

    const OnDevSpecHostRing& ring() const noexcept { return ring_; }
    OnDevSpecHostRing&       ring() noexcept { return ring_; }

    // Fail-closed eligibility gate shared by DeepSeek and Qwen4 decode engines.
    bool is_eligible(bool tree_spec_active, uint32_t batch_size, uint32_t max_k) const noexcept {
        if (!enabled_) return false;
        if (!ring_.valid()) return false;
        if (tree_spec_active) return false;
        if (batch_size == 0u || batch_size > kOnDevSpecMaxSlots) return false;
        if (max_k > kOnDevSpecMaxDraftK) return false;
        return true;
    }

    int32_t allocate_step_seq() noexcept {
        const int32_t seq = next_seq_;
        next_seq_         = (next_seq_ == std::numeric_limits<int32_t>::max()) ? 1 : (next_seq_ + 1);
        return seq;
    }

    void reset_sequence(int32_t first_seq = 1) noexcept {
        next_seq_ = (first_seq > 0) ? first_seq : 1;
    }

    // Packs `slot_meta [4, B]` host staging array matching kernel ABI.
    static bool pack_slot_meta(std::span<const OnDevSpecSlotInput> slots,
                               int32_t* out_slot_meta,
                               std::string* err = nullptr) noexcept {
        if (slots.empty() || slots.size() > kOnDevSpecMaxSlots || out_slot_meta == nullptr) {
            if (err != nullptr) *err = "OnDevSpecLoop::pack_slot_meta: invalid slots or null buffer";
            return false;
        }
        for (size_t b = 0u; b < slots.size(); ++b) {
            const OnDevSpecSlotInput& s = slots[b];
            uint32_t                  f = 0u;
            if (s.active) f |= kOnDevSpecSlotFlagActive;
            if (s.stochastic) f |= kOnDevSpecSlotFlagStochastic;
            int32_t* dst = out_slot_meta + b * 4u;
            dst[0]       = s.cur_pos;
            dst[1]       = static_cast<int32_t>(std::min(s.draft_len, kOnDevSpecMaxDraftK));
            dst[2]       = s.eos_id;
            dst[3]       = static_cast<int32_t>(f);
        }
        return true;
    }

    // Chooses optimal kernel mode for a batch of slots (pure greedy avoids prob/rand reads).
    static OnDevSpecVerifyMode select_batch_mode(std::span<const OnDevSpecSlotInput> slots) noexcept {
        bool any_greedy = false;
        bool any_stoch  = false;
        for (const OnDevSpecSlotInput& s : slots) {
            if (!s.active) continue;
            if (s.stochastic) {
                any_stoch = true;
            } else {
                any_greedy = true;
            }
        }
        if (!any_stoch) return OnDevSpecVerifyMode::kGreedy;
        if (!any_greedy) return OnDevSpecVerifyMode::kStochastic;
        return OnDevSpecVerifyMode::kPerSlot;
    }

    // Builds exact 9-tensor + 5-SRF launch descriptor matching `banz_ondev_spec_verify_i32.c`,
    // arming the target PCIe completion ring slot beforehand. Fails closed on any invalid input.
    bool build_verify_launch(const OnDevSpecVerifyRequest& req,
                             OnDevSpecVerifyLaunchDesc& out,
                             std::string* err = nullptr) noexcept {
        out = OnDevSpecVerifyLaunchDesc{};
        if (!enabled_) {
            if (err != nullptr) *err = "OnDevSpecLoop disabled (BANZ_ONDEV_SPEC_LOOP != 1)";
            return false;
        }
        if (req.tree_spec_active) {
            if (err != nullptr) *err = "OnDevSpecLoop fail-closed: tree-spec mode falls back to host SpecDecoder";
            return false;
        }
        if (!ring_.valid()) {
            if (err != nullptr) *err = "OnDevSpecLoop fail-closed: PCIe host completion ring not attached";
            return false;
        }
        if (req.batch_size == 0u || req.batch_size > kOnDevSpecMaxSlots) {
            if (err != nullptr) *err = "OnDevSpecLoop: batch_size must be in [1..24]";
            return false;
        }
        if (req.max_k > kOnDevSpecMaxDraftK) {
            if (err != nullptr) *err = "OnDevSpecLoop: max_k must be in [0..7]";
            return false;
        }
        const uint32_t mode_u = static_cast<uint32_t>(req.mode);
        if (mode_u > static_cast<uint32_t>(OnDevSpecVerifyMode::kPerSlot)) {
            if (err != nullptr) *err = "OnDevSpecLoop: invalid verify mode";
            return false;
        }

        const OnDevSpecDeviceBuffers& b = req.bufs;
        if (b.target_ids_va == 0ULL || b.slot_meta_va == 0ULL ||
            b.out_slot_meta_va == 0ULL || b.out_emitted_va == 0ULL) {
            if (err != nullptr) *err = "OnDevSpecLoop: missing required device tensor VA";
            return false;
        }
        if (req.max_k > 0u && b.draft_ids_va == 0ULL) {
            if (err != nullptr) *err = "OnDevSpecLoop: draft_ids_va required when max_k > 0";
            return false;
        }
        if (req.max_k > 0u && req.mode != OnDevSpecVerifyMode::kGreedy &&
            (b.target_probs_va == 0ULL || b.draft_probs_va == 0ULL || b.rand_u_va == 0ULL)) {
            if (err != nullptr) *err = "OnDevSpecLoop: prob/rand device VAs required for stochastic verify";
            return false;
        }

        const int32_t seq = (req.step_seq > 0) ? req.step_seq : allocate_step_seq();
        if (seq <= 0) {
            if (err != nullptr) *err = "OnDevSpecLoop: step_seq must be positive";
            return false;
        }

        const bool skip_host = (req.kernel_flags & kOnDevSpecKernelFlagSkipHost) != 0u;
        if (!skip_host) {
            ring_.arm_slot(seq, req.batch_size);
        }

        const uint32_t k_dim0       = std::max(1u, req.max_k);
        const uint32_t kp1_dim0     = req.max_k + 1u;
        const uint64_t draft_va     = (b.draft_ids_va != 0ULL) ? b.draft_ids_va : b.target_ids_va;
        const uint64_t tprob_va     = (b.target_probs_va != 0ULL) ? b.target_probs_va : b.slot_meta_va;
        const uint64_t dprob_va     = (b.draft_probs_va != 0ULL) ? b.draft_probs_va : b.slot_meta_va;
        const uint64_t rand_va      = (b.rand_u_va != 0ULL) ? b.rand_u_va : b.slot_meta_va;
        const uint64_t host_pkt_va  = ring_.slot_dev_va(seq);
        const uint32_t prob_d0      = (req.mode == OnDevSpecVerifyMode::kGreedy) ? 1u : k_dim0;
        const uint32_t prob_d1      = (req.mode == OnDevSpecVerifyMode::kGreedy) ? 1u : req.batch_size;

        out.kernel_name     = kOnDevSpecVerifyKernelName;
        out.step_seq        = seq;
        out.ring_slot       = OnDevSpecHostRing::ring_index(seq);
        out.host_pkt_dev_va = host_pkt_va;

        out.tensors[0] = detail::make_tpc_tensor_2d(draft_va, ::ge::kTpcDtInt32, k_dim0, req.batch_size);
        out.tensors[1] = detail::make_tpc_tensor_2d(b.target_ids_va, ::ge::kTpcDtInt32, kp1_dim0, req.batch_size);
        out.tensors[2] = detail::make_tpc_tensor_2d(tprob_va, ::ge::kTpcDtFp32, prob_d0, prob_d1);
        out.tensors[3] = detail::make_tpc_tensor_2d(dprob_va, ::ge::kTpcDtFp32, prob_d0, prob_d1);
        out.tensors[4] = detail::make_tpc_tensor_2d(rand_va, ::ge::kTpcDtFp32, prob_d0, prob_d1);
        out.tensors[5] = detail::make_tpc_tensor_2d(b.slot_meta_va, ::ge::kTpcDtInt32, 4u, req.batch_size);
        out.tensors[6] = detail::make_tpc_tensor_2d(b.out_slot_meta_va, ::ge::kTpcDtInt32, 4u, req.batch_size);
        out.tensors[7] = detail::make_tpc_tensor_2d(b.out_emitted_va, ::ge::kTpcDtInt32, kp1_dim0, req.batch_size);
        out.tensors[8] = detail::make_tpc_tensor_2d(host_pkt_va, ::ge::kTpcDtInt32, ring_.pkt_words(), req.batch_size);

        out.srfs[0] = req.batch_size;
        out.srfs[1] = req.max_k;
        out.srfs[2] = mode_u;
        out.srfs[3] = static_cast<uint32_t>(seq);
        out.srfs[4] = req.kernel_flags;

        out.grid_size = {1u, 1u, 1u, 1u, 1u};
        out.box_size  = {1u, 1u, 1u, 1u, 1u};
        out.small_vlm = false;
        out.pin_tpc0  = true;
        return true;
    }

    // Lock-free host spin-poll on `host_pkt[0, b] == step_seq` (zero `memcpy_d2h`), decoding
    // exact emitted tokens, updated KV positions, EOS flags, and per-slot KV rollback counts.
    bool poll_step_packet(int32_t step_seq,
                          std::span<const OnDevSpecSlotInput> slot_inputs,
                          OnDevSpecStepResult& out,
                          uint64_t spin_limit = kOnDevSpecDefaultSpinLimit,
                          std::string* err = nullptr) const noexcept {
        out = OnDevSpecStepResult{};
        if (!enabled_ || !ring_.valid()) {
            if (err != nullptr) *err = "OnDevSpecLoop::poll_step_packet: disabled or ring not attached";
            return false;
        }
        if (step_seq <= 0 || slot_inputs.empty() || slot_inputs.size() > kOnDevSpecMaxSlots) {
            if (err != nullptr) *err = "OnDevSpecLoop::poll_step_packet: invalid step_seq or batch size";
            return false;
        }

        const uint32_t batch_size = static_cast<uint32_t>(slot_inputs.size());
        uint64_t       spins      = 0ULL;
        while (!ring_.is_packet_ready(step_seq, batch_size)) {
            if (++spins > spin_limit) {
                if (err != nullptr) *err = "OnDevSpecLoop::poll_step_packet: timed out waiting on PCIe ring sentinel";
                return false;
            }
            detail::spec_cpu_relax();
        }

        out.step_seq   = step_seq;
        out.ring_slot  = OnDevSpecHostRing::ring_index(step_seq);
        out.batch_size = batch_size;

        const uint32_t inline_tok_cap = ring_.pkt_words() >= kOnDevSpecHostPktWordsWide ? 8u :
                                        ring_.pkt_words() >= 9u ? 7u : 6u;

        for (uint32_t b = 0u; b < batch_size; ++b) {
            const OnDevSpecSlotInput& in_s = slot_inputs[b];
            OnDevSpecSlotOutcome&     o    = out.slots[b];

            int32_t                                   raw_cnt = 0;
            std::array<int32_t, kOnDevSpecMaxEmitted> toks{};
            int32_t                                   pkt_eos = -1;
            if (!ring_.read_slot_packet(step_seq, b, raw_cnt, toks, &pkt_eos)) {
                if (err != nullptr) *err = "OnDevSpecLoop::poll_step_packet: ring slot overwritten during poll";
                return false;
            }

            const uint32_t clamped_draft_len = std::min(in_s.draft_len, kOnDevSpecMaxDraftK);
            const uint32_t max_possible      = clamped_draft_len + 1u;

            o.slot_id   = in_s.slot_id;
            o.active    = in_s.active;
            o.cur_pos   = in_s.cur_pos;
            o.draft_len = clamped_draft_len;
            o.emitted   = toks;

            if (!in_s.active || raw_cnt <= 0) {
                o.new_pos              = in_s.cur_pos;
                o.accept_cnt           = 0u;
                o.accepted_drafts      = 0u;
                o.rollback_kv_rows     = 0u;
                o.hit_eos              = false;
                o.needs_rollback       = false;
                o.needs_bonus_fallback = false;
                o.next_anchor          = -1;
                continue;
            }

            const uint32_t cnt = std::min(static_cast<uint32_t>(raw_cnt), max_possible);
            o.accept_cnt       = cnt;
            o.new_pos          = in_s.cur_pos + static_cast<int32_t>(cnt);
            o.rollback_kv_rows = (max_possible >= cnt) ? (max_possible - cnt) : 0u;
            o.needs_rollback   = (o.rollback_kv_rows > 0u);
            o.needs_bonus_fallback = (cnt > inline_tok_cap);

            if (pkt_eos >= 0) {
                o.hit_eos = (pkt_eos != 0);
            } else if (in_s.eos_id >= 0 && cnt <= inline_tok_cap) {
                o.hit_eos = (toks[cnt - 1u] == in_s.eos_id);
            } else {
                o.hit_eos = false;
            }

            if (!o.hit_eos) {
                o.accepted_drafts = cnt - 1u;
                o.next_anchor     = (cnt <= inline_tok_cap) ? toks[cnt - 1u] : -1;
            } else {
                o.accepted_drafts = std::min(cnt - 1u, clamped_draft_len);
                o.next_anchor     = -1;
            }

            out.total_emitted += cnt;
            if (o.needs_rollback) ++out.total_rollback_slots;
        }
        return true;
    }

    // Extracts exact KV rollback plan for slots that rejected one or more speculative drafts.
    static void build_kv_rollback_plan(const OnDevSpecStepResult& step,
                                       std::vector<OnDevSpecKvRollbackEntry>& out) {
        out.clear();
        out.reserve(step.total_rollback_slots);
        for (uint32_t b = 0u; b < step.batch_size; ++b) {
            const OnDevSpecSlotOutcome& s = step.slots[b];
            if (!s.active || !s.needs_rollback) continue;
            out.push_back(OnDevSpecKvRollbackEntry{s.slot_id, s.new_pos, s.rollback_kv_rows});
        }
    }

    // Drains all inline-available emitted tokens from a completed step packet in exact slot order.
    static void drain_token_stream(const OnDevSpecStepResult& step,
                                   std::vector<OnDevSpecTokenEvent>& out,
                                   uint32_t inline_tok_cap = kOnDevSpecMaxEmitted) {
        out.clear();
        out.reserve(step.total_emitted);
        for (uint32_t b = 0u; b < step.batch_size; ++b) {
            const OnDevSpecSlotOutcome& s = step.slots[b];
            if (!s.active || s.accept_cnt == 0u) continue;
            const uint32_t lim = std::min<uint32_t>({s.accept_cnt, inline_tok_cap, kOnDevSpecMaxEmitted});
            for (uint32_t i = 0u; i < lim; ++i) {
                if (s.emitted[i] < 0 && s.needs_bonus_fallback) break;
                const bool is_last = (i + 1u == s.accept_cnt);
                out.push_back(OnDevSpecTokenEvent{
                    s.slot_id,
                    s.emitted[i],
                    s.cur_pos + static_cast<int32_t>(i) + 1,
                    is_last && s.hit_eos,
                });
            }
        }
    }

private:
    bool              enabled_  = false;
    int32_t           next_seq_ = 1;
    OnDevSpecHostRing ring_{};
};

} // namespace banz::spec
