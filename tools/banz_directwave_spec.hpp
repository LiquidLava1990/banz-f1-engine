// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: Clean-Room Reusable DirectWave Speculation & Async Execution Helpers
// (`tools/banz_directwave_spec.hpp`).
//
// Usable by BOTH Qwen4-35B-A3B (`banz_qwen4_runner.cpp`) AND GLM-5.3-Flash
// (`banz_glm53_runner.cpp`) with zero PyTorch, zero Synapse runtime, and zero
// third-party GPL/AGPL code.
//
// Implements 4 toggleable Wave-2 levers:
//   1. `batched_drafter_oncard`    : Zero-host-sync on-card `mtp_verify_advance_bf16.o`
//                                    invocation, depth-2 ring `prev_mtp_state_in ->
//                                    mtp_state_io` chaining, batched B=1,2,4,8 drafter
//                                    block pack/unpack + NaN guard, and CoW rollback bank.
//   2. `dflash2_early_tap_overlap` : Early target hidden-layer tap capture plan (Qwen4 40L
//      + `two_lane_directwave`       & GLM-5.3 45L), single-stream MME||TPC intra-chain
//                                    overlap plan, and optional `sm=1` cross-stream SOB
//                                    gate (`compute0` + `compute1` isolated subprocess safe).
//   3. `sram_hot_expert_pin`       : Byte-budgeted hot-expert SRAM cache table with
//                                    frequency + EMA tracker, `pin_hot_experts()`,
//                                    `va_for_expert(layer, exp_id)` (SRAM on hit, HBM on
//                                    miss, zero extra HBM copy), and route hit/miss split.
//                                    Strictly enforces the 64 KiB SRAM bottom guard.
//   4. `chained_step_ecb`          : Live `ChainedStepBuilder` (`chained_step_ecb.hpp`)
//                                    verification helper (`N-2` producer-ordinal wait,
//                                    live `hbm_shared` `ScalArcAddressWindow` binding,
//                                    `force_order` CCB barrier target patch, and 1-bar vs
//                                    21-bar segmented `PreparedChain` comparison).
//
// SAFETY NOTE: Never mix raw `compute1` `scal_stream_submit` with
// `DirectScalCard::launch_tpc_sync` in the same process (reset recipe_base0 trackers or
// isolate dual-stream probes in a dedicated subprocess).

#pragma once

#include "banz/async_mtp.hpp"
#include "banz/chained_step_ecb.hpp"
#include "banz/contracts.hpp"
#include "banz/hw_direct_scal.hpp"
#include "banz/scal_loader.hpp"
#include "banz/scal_packets.hpp"
#include "banz/speed_levers.hpp"
#include "banz/sram_arena.hpp"
#include "banz/tpc_elf.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#if defined(__unix__)
#include <dlfcn.h>
#endif

namespace banz::spec {

// ============================================================================
// Common Constants, Toggle Config, & Bit-Level Utility Helpers
// ============================================================================

inline constexpr uint32_t kMaxSpecBatch              = 8u;
inline constexpr uint32_t kDefaultTapCount           = 5u;
inline constexpr uint64_t kSramMinBottomGuardBytes   = ::ge::kSramReservedBottom; // 64 KiB
inline constexpr uint64_t kSramExpertAlignBytes      = ::ge::kSramAlignBytes;     // 128 B
inline constexpr uint16_t kBf16QuietNan              = 0x7FC0u;

// Empirically gated from live Gaudi 2 Card 7 measurements (`P3_SPEC_ASYNC_RECEIPT.md`):
//   - `kDualStreamCompute01DefaultOn = false`: Gaudi 2 exposes one shared pool of 24 TPCs
//     + 2 master (4 total) MMEs across `compute0`/`compute1` on the same
//     `compute_media_scheduler` ARC. Homogeneous interleaved MME+TPC dual-stream timed out
//     cleanly (`target=161, current=154..155`, 0 resets), whereas disjoint heterogeneous
//     `MME(c0) || TPC(c1)` overlapped 85.5%-91.0% (+2.44 us sm=1 SOB handshake) and
//     single-stream intra-chain `PreparedChain` with `enable_epoch_snapshot=true` achieved
//     1.23x-1.27x balanced speedup (bit-exact, 0 timeouts, 0 recipe_base0 desync).
//   - `kRawDynamicWdCtxtSiliconValidated = false`: `ChainedStepBuilder` N-2 ordinal waits,
//     binary integrity, and double-buffered flight slots pass 100%, and live submission
//     completes with 0 hangs, but raw Dynamic-ECB `WD_FENCE_AND_EXE` left output untouched
//     (32,768/32,768 poison) in both default 4-mod-8 and 8B-aligned QMAN modes. Use
//     `PreparedChain` (`sm=1` hardware QMAN SOB+MON+CP_FENCE3) for live execution.
//   - `kMtpOncardSingleSeqWinMaxBatch = 4u`: Single-seq `mtp_verify_advance_bf16.o` wins
//     1.34x-4.94x over host D2H+CPU+H2D rollback for B=1..4 (4.81-19.05 us vs 23.78-26.12 us);
//     at B=8 serializing 8 single-seq ops inside one chain takes 34.76-37.74 us.
inline constexpr bool     kDualStreamCompute01DefaultOn     = false;
inline constexpr bool     kRawDynamicWdCtxtSiliconValidated = false;
inline constexpr uint32_t kMtpOncardSingleSeqWinMaxBatch    = 4u;

// Unified toggle struct mirroring `banz::SpeedLevers` for both Qwen4 and GLM-5.3 runners.
struct DirectWaveSpecConfig {
    bool batched_drafter_oncard    = true;
    bool dflash2_early_tap_overlap = false;
    bool two_lane_directwave       = false;
    bool sram_hot_expert_pin       = false;
    bool chained_step_ecb          = false;

    [[nodiscard]] static constexpr DirectWaveSpecConfig from_speed_levers(
        const ::banz::SpeedLevers& lv) noexcept {
        DirectWaveSpecConfig cfg{};
        cfg.batched_drafter_oncard    = lv.batched_drafter_oncard;
        cfg.dflash2_early_tap_overlap = lv.dflash2_early_tap_overlap;
        cfg.two_lane_directwave       = lv.two_lane_directwave;
        cfg.sram_hot_expert_pin       = lv.sram_hot_expert_pin;
        cfg.chained_step_ecb          = lv.chained_step_ecb;
        return cfg;
    }
};

[[nodiscard]] inline constexpr uint64_t align_up_u64(uint64_t val, uint64_t align) noexcept {
    if (align <= 1ULL) return val;
    const uint64_t rem = align - 1ULL;
    if (val > std::numeric_limits<uint64_t>::max() - rem) return 0ULL;
    return (val + rem) & ~rem;
}

[[nodiscard]] inline uint32_t f32_to_u32(float f) noexcept {
    uint32_t u = 0u;
    std::memcpy(&u, &f, sizeof(u));
    return u;
}

[[nodiscard]] inline constexpr bool bf16_is_nan(uint16_t b) noexcept {
    return ((b & 0x7F80u) == 0x7F80u) && ((b & 0x007Fu) != 0u);
}

[[nodiscard]] inline constexpr bool bf16_is_inf(uint16_t b) noexcept {
    return (b & 0x7FFFu) == 0x7F80u;
}

[[nodiscard]] inline constexpr bool bf16_is_nan_or_inf(uint16_t b) noexcept {
    return (b & 0x7F80u) == 0x7F80u;
}

[[nodiscard]] inline size_t count_bf16_nan_inf(const uint16_t* data, size_t count) noexcept {
    if (!data) return 0u;
    size_t bad = 0u;
    for (size_t i = 0u; i < count; ++i) {
        if (bf16_is_nan_or_inf(data[i])) ++bad;
    }
    return bad;
}

inline size_t sanitize_bf16_nan_inf(uint16_t* data, size_t count, uint16_t replacement = 0u) noexcept {
    if (!data) return 0u;
    size_t fixed = 0u;
    for (size_t i = 0u; i < count; ++i) {
        if (bf16_is_nan_or_inf(data[i])) {
            data[i] = replacement;
            ++fixed;
        }
    }
    return fixed;
}

[[nodiscard]] inline uint64_t fnv1a_64_bytes(const void* data, size_t len) noexcept {
    const auto* p = static_cast<const uint8_t*>(data);
    uint64_t h = ::banz::kFnv1a64OffsetBasis;
    for (size_t i = 0u; i < len; ++i) {
        h ^= static_cast<uint64_t>(p[i]);
        h *= ::banz::kFnv1a64Prime;
    }
    return h;
}

// 1D Gaudi 2 TPC tensor descriptor.
[[nodiscard]] inline ::ge::BlockTpcTensor make_tpc_tensor_1d(
    uint64_t dev_va,
    ::ge::TpcTensorDataType dt,
    uint32_t dim0_size,
    bool bypass_l0_cache = false) noexcept {
    return ::ge::make_tpc_tensor_2d(dev_va, dt, dim0_size, 1u, bypass_l0_cache);
}

// 3D contiguous Gaudi 2 TPC tensor descriptor [dim0, dim1, dim2] (dim0 fastest).
// Populates high stride bits if `dim0 * dim1` exceeds 32 bits.
[[nodiscard]] inline ::ge::BlockTpcTensor make_tpc_tensor_3d(
    uint64_t dev_va,
    ::ge::TpcTensorDataType dt,
    uint32_t dim0_size,
    uint32_t dim1_size,
    uint32_t dim2_size,
    bool bypass_l0_cache = false) noexcept {
    ::ge::BlockTpcTensor t{};
    t.base_addr_low  = static_cast<uint32_t>(dev_va & 0xFFFFFFFFULL);
    t.base_addr_high = static_cast<uint32_t>(dev_va >> 32);
    const uint32_t last_dim = (dim2_size > 1u) ? 2u : ((dim1_size > 1u) ? 1u : 0u);
    t.tensor_config = (static_cast<uint32_t>(dt) & 0xFu)
                    | (0x1Fu << 8)
                    | (last_dim << 16)
                    | (bypass_l0_cache ? (1u << 25) : 0u);
    const uint64_t s2 = static_cast<uint64_t>(dim0_size) * static_cast<uint64_t>(dim1_size);
    t.dim_0_size   = dim0_size;
    t.dim_0_stride = 1u;
    t.dim_1_size   = dim1_size;
    t.dim_1_stride = dim0_size;
    t.dim_2_size   = dim2_size;
    t.dim_2_stride = static_cast<uint32_t>(s2 & 0xFFFFFFFFULL);
    t.dim_2_size_stride_high = static_cast<uint32_t>((s2 >> 32) << 16);
    t.dim_3_size   = 1u;
    t.dim_3_stride = 0u;
    t.dim_4_size   = 1u;
    t.dim_4_stride = 0u;
    return t;
}

// ============================================================================
// LEVER 1: `batched_drafter_oncard`
//   - Bit-exact CPU oracle matching `kernels/src/mtp_verify_advance_bf16.c`
//     (including depth-2 ring `prev_mtp_state_in -> mtp_state_io` and
//     `reserved[8]` preservation across chained steps!).
//   - Zero-host-sync `mtp_verify_advance_bf16.o` descriptor & batched
//     `PreparedChain` dispatcher (B=1,2,4,8; K=1..16; alternating ring slots).
//   - Batched drafter block pack/unpack + BF16 NaN guard.
//   - O(1) zero-copy CoW rollback bank wrapping `banz::HybridSpecStateBank`.
// ============================================================================

// Bit-exact CPU reference of `kernels/src/mtp_verify_advance_bf16.c`.
// Note: `out_state` may safely alias `prev_state`. Unlike legacy
// `engine/src/async_mtp.cpp::verify_mtp_step_cpu` (which zeroes `reserved[8]`),
// this mirrors `mtp_verify_advance_bf16.c:128-176` verbatim by preserving
// `reserved[0..7]` and applying `old_step_id == 0 ? max(prev, next) : next`.
[[nodiscard]] inline bool verify_mtp_step_cpu_ring(
    const ::banz::MtpVerifyCpuParams& params,
    const ::banz::MtpState& prev_state,
    ::banz::MtpState& out_state,
    uint16_t* selected_hidden_out = nullptr,
    int32_t* next_step_input_token_out = nullptr) noexcept {
    if (!params.target_argmax_ids || !params.draft_token_ids) return false;

    int32_t k = params.num_draft_k;
    if (k < ::banz::kMtpMinDraftK) k = ::banz::kMtpMinDraftK;
    if (k > ::banz::kMtpMaxDraftK) k = ::banz::kMtpMaxDraftK;

    int32_t accepted_count = 0;
    int32_t bonus_token_id = 0;
    int32_t eos_hit = 0;
    bool matched_all = true;

    for (int32_t i = 0; i < k; ++i) {
        const int32_t t_tok = params.target_argmax_ids[i];
        const int32_t d_tok = params.draft_token_ids[i];
        const bool is_eos = (params.eos_token_id >= 0 && t_tok == params.eos_token_id) ||
                            (params.eos_token_id_2 >= 0 && t_tok == params.eos_token_id_2);
        if (t_tok != d_tok) {
            accepted_count = i + 1;
            bonus_token_id = t_tok;
            eos_hit = is_eos ? 1 : 0;
            matched_all = false;
            break;
        }
        if (is_eos) {
            accepted_count = i + 1;
            bonus_token_id = t_tok;
            eos_hit = 1;
            matched_all = false;
            break;
        }
    }
    if (matched_all) {
        const int32_t b_tok = params.target_argmax_ids[k];
        accepted_count = k + 1;
        bonus_token_id = b_tok;
        if ((params.eos_token_id >= 0 && b_tok == params.eos_token_id) ||
            (params.eos_token_id_2 >= 0 && b_tok == params.eos_token_id_2)) {
            eos_hit = 1;
        }
    }

    const int32_t last_accepted_idx = accepted_count - 1;
    const int32_t old_kv_prev = prev_state.kv_write_pos_prev;
    const int32_t old_kv_next = prev_state.kv_write_pos_next;
    const int32_t old_step_id = prev_state.step_seq_id;

    int32_t res_copy[8]{};
    for (int r = 0; r < 8; ++r) res_copy[r] = prev_state.reserved[r];

    int32_t kv_base = (old_step_id == 0) ? std::max(old_kv_prev, old_kv_next) : old_kv_next;
    if (kv_base < 0) kv_base = 0;

    int32_t kv_next = 0;
    if (params.max_seq_len > 0) {
        if (kv_base >= params.max_seq_len) {
            kv_next = params.max_seq_len;
        } else if (accepted_count > params.max_seq_len - kv_base) {
            kv_next = params.max_seq_len;
        } else {
            kv_next = kv_base + accepted_count;
        }
    } else {
        kv_next = kv_base + accepted_count;
    }

    out_state.accepted_count    = accepted_count;
    out_state.bonus_token_id    = bonus_token_id;
    out_state.last_accepted_idx = last_accepted_idx;
    out_state.kv_write_pos_prev = kv_base;
    out_state.kv_write_pos_next = kv_next;
    out_state.eos_hit_flag      = eos_hit;
    out_state.step_seq_id       = old_step_id + 1;
    out_state.num_draft_k       = k;

    const int32_t n_write = std::min(accepted_count, 16);
    for (int32_t i = 0; i < 16; ++i) {
        out_state.accepted_tokens[i] = (i < n_write) ? params.target_argmax_ids[i] : -1;
    }
    for (int r = 0; r < 8; ++r) {
        out_state.reserved[r] = res_copy[r];
    }

    if (next_step_input_token_out) {
        *next_step_input_token_out = bonus_token_id;
    }
    if (params.hidden_dim > 0 && params.hidden_states_bf16 && selected_hidden_out) {
        const size_t h = static_cast<size_t>(params.hidden_dim);
        std::memcpy(selected_hidden_out,
                    params.hidden_states_bf16 + static_cast<size_t>(last_accepted_idx) * h,
                    h * sizeof(uint16_t));
    }
    return true;
}

// Device HBM bindings for one sequence's `mtp_verify_advance_bf16.o` invocation.
struct MtpVerifySeqDeviceBindings {
    uint64_t target_argmax_va   = 0ULL; // INT32 [K + 1]
    uint64_t draft_tokens_va    = 0ULL; // INT32 [K]
    uint64_t hidden_states_va   = 0ULL; // BF16  [hidden_dim, K + 1]
    uint64_t prev_state_va      = 0ULL; // INT32 [32] (128B aligned; slot[N & 1])
    uint64_t out_state_va       = 0ULL; // INT32 [32] (128B aligned; slot[(N+1) & 1], may alias prev)
    uint64_t selected_hidden_va = 0ULL; // BF16  [hidden_dim, 1]
    uint64_t next_token_va      = 0ULL; // INT32 [1]
};

struct MtpVerifyLaunchConfig {
    int32_t num_draft_k    = 1;  // Clamped to [1, 16] on device; validated >= 1 here
    int32_t hidden_dim     = 2048; // 2048 (Qwen4) or 4096 (GLM-5.3); 0 skips gather
    int32_t eos_token_id   = -1; // < 0 disables
    int32_t eos_token_id_2 = -1; // < 0 disables
    int32_t max_seq_len    = 0;  // <= 0 disables clamp
};

// Constructs validated `ge::TpcLaunchParams` matching `mtp_verify_advance_bf16.c` 7-tensor / 5-SRF ABI.
// Fails closed on null device VA, unaligned MtpState (< 128 B), or invalid K / hidden_dim.
[[nodiscard]] inline bool make_mtp_verify_tpc_params(
    uint64_t kernel_text_va,
    uint64_t kernel_code_hash,
    bool small_vlm,
    const MtpVerifySeqDeviceBindings& dev,
    const MtpVerifyLaunchConfig& cfg,
    ::ge::TpcLaunchParams& out,
    std::string* err_msg = nullptr,
    uint32_t num_tpcs = ::banz::kGaudi2TpcCount) {
    if (kernel_text_va == 0ULL) {
        if (err_msg) *err_msg = "mtp_verify: kernel_text_va is 0";
        return false;
    }
    if (cfg.num_draft_k < ::banz::kMtpMinDraftK || cfg.num_draft_k > ::banz::kMtpMaxDraftK) {
        if (err_msg) *err_msg = "mtp_verify: num_draft_k must be in [1, 16]";
        return false;
    }
    if (cfg.hidden_dim < 0) {
        if (err_msg) *err_msg = "mtp_verify: hidden_dim must be >= 0";
        return false;
    }
    if (!dev.target_argmax_va || !dev.draft_tokens_va || !dev.prev_state_va ||
        !dev.out_state_va || !dev.next_token_va) {
        if (err_msg) *err_msg = "mtp_verify: required token/state device VA is 0";
        return false;
    }
    if ((dev.prev_state_va % ::banz::kMtpStateBytes) != 0ULL ||
        (dev.out_state_va % ::banz::kMtpStateBytes) != 0ULL) {
        if (err_msg) *err_msg = "mtp_verify: MtpState VAs must be 128-byte aligned";
        return false;
    }
    if (cfg.hidden_dim > 0 && (!dev.hidden_states_va || !dev.selected_hidden_va)) {
        if (err_msg) *err_msg = "mtp_verify: hidden_states_va/selected_hidden_va required when hidden_dim > 0";
        return false;
    }
    if (num_tpcs == 0u || num_tpcs > ::banz::kGaudi2TpcCount) {
        num_tpcs = ::banz::kGaudi2TpcCount;
    }

    const uint32_t k_u = static_cast<uint32_t>(cfg.num_draft_k);
    const uint32_t h_u = (cfg.hidden_dim > 0) ? static_cast<uint32_t>(cfg.hidden_dim) : 1u;
    const uint64_t h_src_va = (cfg.hidden_dim > 0) ? dev.hidden_states_va : dev.prev_state_va;
    const uint64_t h_dst_va = (cfg.hidden_dim > 0) ? dev.selected_hidden_va : dev.next_token_va;

    out = ::ge::TpcLaunchParams{};
    out.kernel_text_hbm_va = kernel_text_va;
    out.code_hash = kernel_code_hash;
    out.small_vlm = small_vlm;
    out.tensors = {
        make_tpc_tensor_1d(dev.target_argmax_va, ::ge::kTpcDtInt32, k_u + 1u, false),
        make_tpc_tensor_1d(dev.draft_tokens_va,  ::ge::kTpcDtInt32, k_u,      false),
        ::ge::make_tpc_tensor_2d(h_src_va,       ::ge::kTpcDtBf16,  h_u, k_u + 1u, false),
        make_tpc_tensor_1d(dev.prev_state_va,    ::ge::kTpcDtInt32, 32u,      false),
        make_tpc_tensor_1d(dev.out_state_va,     ::ge::kTpcDtInt32, 32u,      false),
        ::ge::make_tpc_tensor_2d(h_dst_va,       ::ge::kTpcDtBf16,  h_u, 1u,       false),
        make_tpc_tensor_1d(dev.next_token_va,    ::ge::kTpcDtInt32, 1u,       false),
    };
    out.srfs = {
        static_cast<uint32_t>(cfg.num_draft_k),
        static_cast<uint32_t>(cfg.hidden_dim),
        static_cast<uint32_t>(cfg.eos_token_id),
        static_cast<uint32_t>(cfg.eos_token_id_2),
        static_cast<uint32_t>(cfg.max_seq_len),
    };

    const uint32_t chunks = (cfg.hidden_dim > 0) ? ((h_u + 127u) >> 7) : 1u;
    const uint32_t box0 = (chunks + num_tpcs - 1u) / num_tpcs;
    out.base_cord[0] = 0u;
    out.grid_size[0] = chunks;
    out.box_size[0]  = std::max(1u, box0);
    for (int d = 1; d < 5; ++d) {
        out.base_cord[d] = 0u;
        out.grid_size[d] = 1u;
        out.box_size[d]  = 1u;
    }
    return true;
}

// Builds a single-doorbell `ge::PreparedChain` verifying all `B` sequences on card with
// zero host sync. Independent sequences use `ChainBarrierMode::kNone` between them so
// TPC engines flow without cross-sequence stalls.
[[nodiscard]] inline bool prepare_mtp_verify_batch_chain(
    ::ge::DirectScalCard& card,
    uint64_t kernel_text_va,
    uint64_t kernel_code_hash,
    bool small_vlm,
    std::span<const MtpVerifySeqDeviceBindings> batch_dev,
    const MtpVerifyLaunchConfig& cfg,
    ::ge::PreparedChain& out_chain,
    std::string* err_msg = nullptr,
    const ::ge::ChainBuildOptions& opts = {}) {
    if (batch_dev.empty() || batch_dev.size() > kMaxSpecBatch) {
        if (err_msg) *err_msg = "prepare_mtp_verify_batch_chain: batch size must be in [1, 8]";
        return false;
    }
    std::vector<::ge::ChainOpSpec> ops;
    ops.reserve(batch_dev.size());
    for (size_t b = 0u; b < batch_dev.size(); ++b) {
        ::ge::ChainOpSpec sp{};
        sp.engine_group = ::ge::kScalGroupTpc;
        sp.wait_before  = ::ge::ChainBarrierMode::kNone;
        sp.signal_after = true; // Safe for `in_chain_sob_reset = true` (internal P1-1)
        if (!make_mtp_verify_tpc_params(kernel_text_va, kernel_code_hash, small_vlm,
                                        batch_dev[b], cfg, sp.tpc, err_msg)) {
            return false;
        }
        ops.push_back(std::move(sp));
    }
    return card.prepare_chain(ops, out_chain, opts, err_msg);
}

// Alternating depth-2 ring pair of persistent `PreparedChain` objects (`slot0 -> slot1`
// and `slot1 -> slot0`) for zero-staging (`stage_us = 0.0`), zero-host-sync speculation.
struct DualParityMtpVerifyChains {
    ::ge::PreparedChain chain_0_to_1{}; // step_id even: reads slot 0, writes slot 1
    ::ge::PreparedChain chain_1_to_0{}; // step_id odd:  reads slot 1, writes slot 0
    uint32_t batch_size = 0u;
    int32_t  draft_k    = 0;
    int32_t  hidden_dim = 0;

    [[nodiscard]] bool valid() const noexcept {
        return batch_size > 0u && chain_0_to_1.valid() && chain_1_to_0.valid();
    }

    [[nodiscard]] const ::ge::PreparedChain& chain_for_step(uint64_t step_id) const noexcept {
        return ((step_id & 1ULL) == 0ULL) ? chain_0_to_1 : chain_1_to_0;
    }

    void free_all(::ge::DirectScalCard& card) noexcept {
        card.free_prepared_chain(chain_0_to_1);
        card.free_prepared_chain(chain_1_to_0);
        batch_size = 0u;
        draft_k = 0;
        hidden_dim = 0;
    }

    [[nodiscard]] bool prepare(::ge::DirectScalCard& card,
                               uint64_t kernel_text_va,
                               uint64_t kernel_code_hash,
                               bool small_vlm,
                               std::span<const MtpVerifySeqDeviceBindings> even_bindings,
                               const MtpVerifyLaunchConfig& cfg,
                               std::string* err_msg = nullptr) {
        free_all(card);
        std::vector<MtpVerifySeqDeviceBindings> odd_bindings(even_bindings.begin(), even_bindings.end());
        for (auto& ob : odd_bindings) {
            std::swap(ob.prev_state_va, ob.out_state_va);
        }
        ::ge::ChainBuildOptions opts{};
        opts.in_chain_sob_reset = true;
        if (!prepare_mtp_verify_batch_chain(card, kernel_text_va, kernel_code_hash, small_vlm,
                                            even_bindings, cfg, chain_0_to_1, err_msg, opts)) {
            free_all(card);
            return false;
        }
        if (!prepare_mtp_verify_batch_chain(card, kernel_text_va, kernel_code_hash, small_vlm,
                                            odd_bindings, cfg, chain_1_to_0, err_msg, opts)) {
            free_all(card);
            return false;
        }
        batch_size = static_cast<uint32_t>(even_bindings.size());
        draft_k    = cfg.num_draft_k;
        hidden_dim = cfg.hidden_dim;
        return true;
    }
};

// Batched B=1,2,4,8 drafter block pack/unpack + BF16 NaN guard (Qwen4 & GLM-5.3).
struct BatchedDrafterBlock {
    uint32_t batch_size = 0u;
    uint32_t draft_k    = 0u;
    uint32_t hidden_dim = 0u;

    std::vector<uint32_t> seq_ids;              // [B]
    std::vector<int32_t>  packed_target_ids;    // [B * (K + 1)]
    std::vector<int32_t>  packed_draft_ids;     // [B * K]
    std::vector<uint16_t> packed_hidden_bf16;   // [B * (K + 1) * H]
    size_t                sanitized_nan_count = 0u;

    struct SeqUnpackResult {
        uint32_t seq_id = 0u;
        int32_t  accepted_count = 0;
        int32_t  bonus_token_id = 0;
        int32_t  kv_write_pos_next = 0;
        bool     eos_hit = false;
        std::vector<int32_t> accepted_tokens;
    };

    [[nodiscard]] bool pack(uint32_t b_size,
                            uint32_t k,
                            uint32_t h_dim,
                            const uint32_t* in_seq_ids,
                            const int32_t* const* per_seq_target,
                            const int32_t* const* per_seq_draft,
                            const uint16_t* const* per_seq_hidden_bf16,
                            bool sanitize_nans = false,
                            bool reject_nans = true,
                            std::string* err_msg = nullptr) {
        if (b_size == 0u || b_size > kMaxSpecBatch ||
            k < static_cast<uint32_t>(::banz::kMtpMinDraftK) ||
            k > static_cast<uint32_t>(::banz::kMtpMaxDraftK)) {
            if (err_msg) *err_msg = "BatchedDrafterBlock::pack: invalid batch_size or draft_k";
            return false;
        }
        if (!in_seq_ids || !per_seq_target || !per_seq_draft) {
            if (err_msg) *err_msg = "BatchedDrafterBlock::pack: null input array pointer";
            return false;
        }
        batch_size = b_size;
        draft_k    = k;
        hidden_dim = h_dim;
        sanitized_nan_count = 0u;

        const size_t stride_t = static_cast<size_t>(k) + 1u;
        const size_t stride_d = static_cast<size_t>(k);
        const size_t stride_h = stride_t * static_cast<size_t>(h_dim);

        seq_ids.assign(in_seq_ids, in_seq_ids + b_size);
        packed_target_ids.resize(static_cast<size_t>(b_size) * stride_t);
        packed_draft_ids.resize(static_cast<size_t>(b_size) * stride_d);
        packed_hidden_bf16.resize((h_dim > 0u && per_seq_hidden_bf16)
                                      ? static_cast<size_t>(b_size) * stride_h
                                      : 0u);

        for (uint32_t b = 0u; b < b_size; ++b) {
            if (!per_seq_target[b] || !per_seq_draft[b]) {
                if (err_msg) *err_msg = "BatchedDrafterBlock::pack: null per-seq token pointer";
                return false;
            }
            std::memcpy(packed_target_ids.data() + static_cast<size_t>(b) * stride_t,
                        per_seq_target[b], stride_t * sizeof(int32_t));
            std::memcpy(packed_draft_ids.data() + static_cast<size_t>(b) * stride_d,
                        per_seq_draft[b], stride_d * sizeof(int32_t));
            if (!packed_hidden_bf16.empty()) {
                if (!per_seq_hidden_bf16[b]) {
                    if (err_msg) *err_msg = "BatchedDrafterBlock::pack: null per-seq hidden pointer";
                    return false;
                }
                uint16_t* dst = packed_hidden_bf16.data() + static_cast<size_t>(b) * stride_h;
                std::memcpy(dst, per_seq_hidden_bf16[b], stride_h * sizeof(uint16_t));
                const size_t bad = count_bf16_nan_inf(dst, stride_h);
                if (bad > 0u) {
                    if (sanitize_nans) {
                        sanitized_nan_count += sanitize_bf16_nan_inf(dst, stride_h, 0u);
                    } else if (reject_nans) {
                        if (err_msg) {
                            *err_msg = "BatchedDrafterBlock::pack: detected " +
                                       std::to_string(bad) + " BF16 NaN/Inf in seq " +
                                       std::to_string(b);
                        }
                        return false;
                    }
                }
            }
        }
        return true;
    }

    [[nodiscard]] bool unpack(std::span<const ::banz::MtpState> device_states,
                              std::vector<SeqUnpackResult>& out_results,
                              std::string* err_msg = nullptr) const {
        if (device_states.size() != batch_size) {
            if (err_msg) *err_msg = "BatchedDrafterBlock::unpack: state count != batch_size";
            return false;
        }
        out_results.clear();
        out_results.resize(batch_size);
        for (uint32_t b = 0u; b < batch_size; ++b) {
            const auto& st = device_states[b];
            if (st.accepted_count < 1 ||
                st.accepted_count > static_cast<int32_t>(draft_k) + 1) {
                if (err_msg) {
                    *err_msg = "BatchedDrafterBlock::unpack: out-of-range accepted_count=" +
                               std::to_string(st.accepted_count);
                }
                return false;
            }
            auto& r = out_results[b];
            r.seq_id = seq_ids[b];
            r.accepted_count = st.accepted_count;
            r.bonus_token_id = st.bonus_token_id;
            r.kv_write_pos_next = st.kv_write_pos_next;
            r.eos_hit = (st.eos_hit_flag != 0);
            r.accepted_tokens.clear();
            (void)::banz::extract_accepted_tokens(st, r.accepted_tokens);
        }
        return true;
    }
};

// CoW rollback state helper for batched speculation (B=1..8, K=1..16).
// Wraps `banz::HybridSpecStateBank` (FP32 GDN/KDA recurrent + causal_conv1d rolling states)
// plus optional per-sequence PLE rolling conv1d slot index (`ple_conv_spec_rollback`),
// performing strictly O(1) pointer-swap commits with ZERO state copy.
class BatchedCowRollbackBank {
public:
    [[nodiscard]] bool init(uint32_t max_seqs,
                            uint32_t max_draft_k,
                            uint64_t recurrent_base_va,
                            uint64_t recurrent_slot_bytes,
                            uint64_t conv_base_va,
                            uint64_t conv_slot_bytes,
                            bool enable_ple_conv_slots = false) noexcept {
        if (!bank_.init(max_seqs, max_draft_k, recurrent_base_va,
                        recurrent_slot_bytes, conv_base_va, conv_slot_bytes)) {
            return false;
        }
        ple_enabled_ = enable_ple_conv_slots;
        ple_canonical_.assign(max_seqs, 0u);
        rollbacks_ = 0ULL;
        return true;
    }

    [[nodiscard]] bool init_synthetic(uint32_t max_seqs,
                                      uint32_t max_draft_k,
                                      uint64_t recurrent_slot_bytes,
                                      uint64_t conv_slot_bytes,
                                      bool enable_ple_conv_slots = false) noexcept {
        if (!bank_.init_synthetic(max_seqs, max_draft_k, recurrent_slot_bytes, conv_slot_bytes)) {
            return false;
        }
        ple_enabled_ = enable_ple_conv_slots;
        ple_canonical_.assign(max_seqs, 0u);
        rollbacks_ = 0ULL;
        return true;
    }

    [[nodiscard]] bool begin_batch(std::span<const uint32_t> seq_ids,
                                   uint32_t draft_k,
                                   std::vector<::banz::HybridVerifySlotPlan>& out_plans) {
        out_plans.clear();
        out_plans.resize(seq_ids.size());
        for (size_t i = 0u; i < seq_ids.size(); ++i) {
            if (!bank_.begin_verify_step(seq_ids[i], draft_k, out_plans[i])) {
                for (size_t j = 0u; j < i; ++j) (void)bank_.abort_verify_step(seq_ids[j]);
                out_plans.clear();
                return false;
            }
        }
        return true;
    }

    [[nodiscard]] bool commit_batch_from_mtp(std::span<const uint32_t> seq_ids,
                                             std::span<const ::banz::MtpState> states,
                                             std::vector<uint32_t>* out_new_slots = nullptr) {
        if (seq_ids.size() != states.size()) return false;
        if (out_new_slots) out_new_slots->resize(seq_ids.size());
        for (size_t i = 0u; i < seq_ids.size(); ++i) {
            uint32_t new_slot = 0u;
            if (!bank_.commit_from_mtp_state(seq_ids[i], states[i], &new_slot)) {
                return false;
            }
            if (ple_enabled_ && seq_ids[i] < ple_canonical_.size()) {
                ple_canonical_[seq_ids[i]] = new_slot % bank_.slots_per_seq();
            }
            if (out_new_slots) (*out_new_slots)[i] = new_slot;
        }
        return true;
    }

    void rollback_batch(std::span<const uint32_t> seq_ids) noexcept {
        for (uint32_t s : seq_ids) {
            if (bank_.abort_verify_step(s)) ++rollbacks_;
        }
    }

    [[nodiscard]] const ::banz::HybridSpecStateBank& bank() const noexcept { return bank_; }
    [[nodiscard]] uint32_t ple_canonical_local(uint32_t seq) const noexcept {
        return (seq < ple_canonical_.size()) ? ple_canonical_[seq] : 0u;
    }
    [[nodiscard]] uint64_t total_rollbacks() const noexcept { return rollbacks_; }

private:
    ::banz::HybridSpecStateBank bank_{};
    bool ple_enabled_ = false;
    std::vector<uint32_t> ple_canonical_;
    uint64_t rollbacks_ = 0ULL;
};

// ============================================================================
// LEVER 2: `dflash2_early_tap_overlap` + `two_lane_directwave`
//   - Early target hidden-layer tap capture plan (Qwen4 40L & GLM-5.3 45L).
//   - Single-stream MME||TPC intra-chain overlap builder (`PreparedChain`).
//   - Optional `sm=1` cross-stream hardware SOB gate (`compute0` <-> `compute1`),
//     strictly isolated so `launch_tpc_sync` is never mixed with raw `compute1`.
// ============================================================================

enum class TwoLaneMode : uint8_t {
    kDisabled                    = 0u,
    kIntraChainMmeTpcOverlap     = 1u, // Safe default: 1 outer barrier, 0 recipe_base0 desync
    kDualStreamCompute01CrossSob = 2u, // Opt-in isolated subprocess probe via sm=1 SOB+MON
};

struct EarlyTapCapturePlan {
    uint32_t target_num_layers  = 40u;
    uint32_t drafter_num_layers = 5u;
    uint32_t hidden_dim         = 2048u;
    uint32_t elem_bytes         = 2u; // BF16
    uint32_t num_taps           = 5u;
    std::array<uint32_t, 8> tap_layers{20u, 24u, 28u, 32u, 36u, 0u, 0u, 0u};

    [[nodiscard]] static constexpr EarlyTapCapturePlan qwen4_35b_a3b() noexcept {
        EarlyTapCapturePlan p{};
        p.target_num_layers  = 40u;
        p.drafter_num_layers = 5u;
        p.hidden_dim         = 2048u;
        p.elem_bytes         = 2u;
        p.num_taps           = 5u;
        p.tap_layers         = {20u, 24u, 28u, 32u, 36u, 0u, 0u, 0u};
        return p;
    }

    [[nodiscard]] static constexpr EarlyTapCapturePlan glm53_flash(int32_t tap_offset = 0) noexcept {
        EarlyTapCapturePlan p{};
        p.target_num_layers  = 45u;
        p.drafter_num_layers = 5u;
        p.hidden_dim         = 4096u;
        p.elem_bytes         = 2u;
        p.num_taps           = 5u;
        constexpr uint32_t kBase[5] = {5u, 14u, 24u, 33u, 42u};
        for (uint32_t i = 0u; i < 5u; ++i) {
            const int32_t shifted = static_cast<int32_t>(kBase[i]) + tap_offset;
            const int32_t clamped = (shifted < 0) ? 0 : ((shifted >= 45) ? 44 : shifted);
            p.tap_layers[i] = static_cast<uint32_t>(clamped);
        }
        return p;
    }

    [[nodiscard]] constexpr bool valid() const noexcept {
        if (target_num_layers == 0u || drafter_num_layers == 0u ||
            hidden_dim == 0u || elem_bytes == 0u || num_taps == 0u || num_taps > 8u) {
            return false;
        }
        for (uint32_t i = 0u; i < num_taps; ++i) {
            if (tap_layers[i] >= target_num_layers) return false;
            if (i > 0u && tap_layers[i] <= tap_layers[i - 1u]) return false;
        }
        return true;
    }

    [[nodiscard]] constexpr int32_t tap_slot_for_layer(uint32_t layer) const noexcept {
        for (uint32_t i = 0u; i < num_taps; ++i) {
            if (tap_layers[i] == layer) return static_cast<int32_t>(i);
        }
        return -1;
    }

    [[nodiscard]] constexpr bool is_tap_layer(uint32_t layer) const noexcept {
        return tap_slot_for_layer(layer) >= 0;
    }

    [[nodiscard]] constexpr uint32_t last_tap_layer() const noexcept {
        return (num_taps > 0u) ? tap_layers[num_taps - 1u] : 0u;
    }

    // Number of remaining tail target layers after the final tap is captured (including
    // the final tap layer's sublayers executed after its pre-norm tap capture).
    [[nodiscard]] constexpr uint32_t overlap_tail_layers() const noexcept {
        return (valid() && last_tap_layer() < target_num_layers)
                   ? (target_num_layers - last_tap_layer())
                   : 0u;
    }

    [[nodiscard]] constexpr uint64_t row_stride_bytes() const noexcept {
        return static_cast<uint64_t>(num_taps) * hidden_dim * elem_bytes;
    }

    [[nodiscard]] constexpr uint64_t total_tap_buffer_bytes(uint32_t num_rows) const noexcept {
        return static_cast<uint64_t>(num_rows) * row_stride_bytes();
    }

    [[nodiscard]] constexpr uint64_t tap_slot_va(uint64_t base_va,
                                                 uint32_t row,
                                                 uint32_t tap_slot) const noexcept {
        return base_va +
               static_cast<uint64_t>(row) * row_stride_bytes() +
               static_cast<uint64_t>(tap_slot) * hidden_dim * elem_bytes;
    }
};

// Interleaves independent tail target layer stages with early-tapped 5-layer drafter
// stages inside ONE single-stream `PreparedChain` so drafter MME overlaps target TPC
// and drafter TPC overlaps target MME under ONE outer barrier (zero cross-stream
// `recipe_base0` hazard!).
struct StageOpPair {
    std::optional<::ge::ChainOpSpec> mme_op;
    std::optional<::ge::ChainOpSpec> tpc_op;
};

struct IntraChainOverlapStats {
    uint32_t target_ops  = 0u;
    uint32_t drafter_ops = 0u;
    uint32_t paired_slots = 0u; // Slots where target MME || drafter TPC or target TPC || drafter MME
};

[[nodiscard]] inline bool build_intra_chain_overlap_ops(
    std::span<const StageOpPair> target_tail_stages,
    std::span<const StageOpPair> drafter_stages,
    std::vector<::ge::ChainOpSpec>& out_ops,
    IntraChainOverlapStats* out_stats = nullptr) {
    out_ops.clear();
    IntraChainOverlapStats st{};
    const size_t n_slots = std::max(target_tail_stages.size(), drafter_stages.size());
    if (n_slots == 0u) {
        if (out_stats) *out_stats = st;
        return false;
    }

    auto emit_pair = [&](const std::optional<::ge::ChainOpSpec>& mme,
                         const std::optional<::ge::ChainOpSpec>& tpc,
                         bool wait_prev_mme,
                         bool wait_prev_tpc) {
        const auto m_wait = wait_prev_tpc
                                ? (wait_prev_mme ? ::ge::ChainBarrierMode::kWaitAll
                                                 : ::ge::ChainBarrierMode::kWaitTpc)
                                : (wait_prev_mme ? ::ge::ChainBarrierMode::kWaitMme
                                                 : ::ge::ChainBarrierMode::kNone);
        // Emit MME before TPC when both exist in a cross-lane slot so MME only waits
        // on the prior barrier's TPC epoch while current TPC overlaps concurrently!
        if (mme.has_value()) {
            auto sp = *mme;
            sp.engine_group = ::ge::kScalGroupMme;
            sp.wait_before  = m_wait;
            sp.signal_after = true;
            out_ops.push_back(std::move(sp));
        }
        if (tpc.has_value()) {
            auto sp = *tpc;
            sp.engine_group = ::ge::kScalGroupTpc;
            sp.wait_before  = wait_prev_mme
                                  ? (wait_prev_tpc ? ::ge::ChainBarrierMode::kWaitAll
                                                   : ::ge::ChainBarrierMode::kWaitMme)
                                  : (wait_prev_tpc ? ::ge::ChainBarrierMode::kWaitTpc
                                                   : ::ge::ChainBarrierMode::kNone);
            // If MME was just pushed in this slot, keep TPC waiting only on prior MME
            // via kWaitTpc/kNone when target and drafter are disjoint in this half-slot.
            if (mme.has_value() && !wait_prev_mme) {
                sp.wait_before = wait_prev_tpc ? ::ge::ChainBarrierMode::kWaitTpc
                                               : ::ge::ChainBarrierMode::kNone;
            }
            sp.signal_after = true;
            out_ops.push_back(std::move(sp));
        }
    };

    // Checkerboard 2-phase schedule per slot:
    //   Phase A: target.mme || drafter.tpc (independent tensors -> MME || TPC overlap!)
    //   Phase B: drafter.mme || target.tpc (independent tensors -> MME || TPC overlap!)
    bool prev_has_mme = false;
    bool prev_has_tpc = false;
    for (size_t s = 0u; s < n_slots; ++s) {
        const bool has_tgt = (s < target_tail_stages.size());
        const bool has_drf = (s < drafter_stages.size());

        const std::optional<::ge::ChainOpSpec> a_mme = has_tgt ? target_tail_stages[s].mme_op : std::nullopt;
        const std::optional<::ge::ChainOpSpec> a_tpc = has_drf ? drafter_stages[s].tpc_op     : std::nullopt;
        if (a_mme || a_tpc) {
            emit_pair(a_mme, a_tpc, prev_has_mme, prev_has_tpc);
            if (a_mme) ++st.target_ops;
            if (a_tpc) ++st.drafter_ops;
            if (a_mme && a_tpc) ++st.paired_slots;
            prev_has_mme = a_mme.has_value();
            prev_has_tpc = a_tpc.has_value();
        }

        const std::optional<::ge::ChainOpSpec> b_mme = has_drf ? drafter_stages[s].mme_op     : std::nullopt;
        const std::optional<::ge::ChainOpSpec> b_tpc = has_tgt ? target_tail_stages[s].tpc_op : std::nullopt;
        if (b_mme || b_tpc) {
            emit_pair(b_mme, b_tpc, prev_has_mme, prev_has_tpc);
            if (b_mme) ++st.drafter_ops;
            if (b_tpc) ++st.target_ops;
            if (b_mme && b_tpc) ++st.paired_slots;
            prev_has_mme = b_mme.has_value();
            prev_has_tpc = b_tpc.has_value();
        }
    }
    if (out_stats) *out_stats = st;
    return !out_ops.empty();
}

// ============================================================================
// Low-Level SCAL ABI Helpers (matching Intel 1.24.2 `scal.h`, read-only dlopen)
// ============================================================================

namespace scal_detail {

struct BufferInfoAbi {
    void*    pool;
    uint32_t core_address;
    void*    host_address;
    uint64_t device_address;
};

struct StreamInfoAbi {
    const char* name;
    void*       scheduler_handle;
    unsigned    index;
    unsigned    type;
    unsigned    current_pi;
    void*       control_core_buffer;
    unsigned    submission_alignment;
    unsigned    command_alignment;
    unsigned    priority;
    bool        isDirectMode;
    uint64_t    fenceCounterAddress;
};

struct CgInfoV3Abi {
    void*    scheduler_handle;
    unsigned index_in_scheduler;
    unsigned sm;
    uint64_t sm_base_addr;
    unsigned sos_base;
    unsigned sos_num;
    unsigned long_so_sm;
    uint64_t long_so_sm_base_addr;
    unsigned long_so_index;
    uint64_t current_value;
    uint64_t tdr_value;
    bool     tdr_enabled;
    unsigned tdr_sos;
    uint64_t timeoutUs;
    bool     timeoutDisabled;
    bool     force_order;
    unsigned force_order_inc_value;
    unsigned num_slave_schedulers;
    void*    slave_schedulers[5];
    unsigned index_in_slave_schedulers[5];
    bool     isDirectMode;
};
static_assert(sizeof(CgInfoV3Abi) == 0xA8, "CgInfoV3Abi must be 0xA8 bytes (SCAL 1.24.2)");

struct SoPoolInfoAbi {
    void*       scal;
    unsigned    smIndex;
    uint64_t    smBaseAddr;
    const char* name;
    unsigned    size;
    unsigned    baseIdx;
    unsigned    dcoreIndex;
};

struct ControlCoreInfoV2Abi {
    void*       scal;
    const char* name;
    unsigned    idx;
    uint64_t    dccm_message_queue_address;
    unsigned    hdCore;
};

inline constexpr uint64_t kG2SmMonPayAddrLOff = 0x08000ULL;
inline constexpr uint64_t kG2SmMonPayAddrHOff = 0x0A000ULL;
inline constexpr uint64_t kG2SmMonPayDataOff  = 0x0C000ULL;
inline constexpr uint64_t kG2SmMonArmOff      = 0x0E000ULL;
inline constexpr uint64_t kG2SmMonConfigOff   = 0x10000ULL;

// Reserves the LOW end of `network_gp_sos_2` / `network_gp_monitors_2` on `sm=1`
// (strictly disjoint from `PreparedChain`, which reserves the TOP 6 SOBs and TOP 26 monitors).
inline constexpr uint32_t kPchainReservedTopSobs = 6u;
inline constexpr uint32_t kPchainReservedTopMons = 26u;

inline bool is_hcl_loaded_in_process() noexcept {
#if defined(__unix__)
    const char* override_env = std::getenv("BANZ_ALLOW_PCHAIN_WITH_HCL");
    if (override_env && std::strcmp(override_env, "1") == 0) return false;
    static constexpr const char* kLibs[] = {
        "libhcl.so", "/usr/lib/habanalabs/libhcl.so",
        "libhccl.so", "/usr/lib/habanalabs/libhccl.so",
    };
    for (const char* lib : kLibs) {
        void* h = dlopen(lib, RTLD_LAZY | RTLD_NOLOAD);
        if (h) {
            dlclose(h);
            return true;
        }
    }
    (void)dlerror();
#endif
    return false;
}

} // namespace scal_detail

// Optional `sm=1` cross-stream hardware SOB + monitor primitive for isolated
// `compute0` <-> `compute1` tests. Uses scheduler ARC DCCM fence (`fence_id = 63`
// or caller-specified) via `SCHED_MON_EXP_FENCE_UPDATE` (opcode=0) written by an
// `sm=1` monitor to the target scheduler's `dccm_message_queue_address`.
struct CrossStreamSobHandle {
    bool     ready         = false;
    uint32_t sm_index      = 0u;
    uint64_t sm_base_addr  = 0ULL;
    uint16_t sob_id        = 0u;
    uint16_t mon_id        = 0u;
    uint64_t sched_dccm_mq = 0ULL;
    uint8_t  fence_id      = static_cast<uint8_t>(::ge::kChainFenceId); // 63

    [[nodiscard]] uint32_t sob_lbu_addr() const noexcept {
        return static_cast<uint32_t>((sm_base_addr + 4ULL * sob_id) & 0xFFFFFFFFULL);
    }

    // Emits an atomic SOB increment (+delta) from producer stream's CCB.
    void emit_signal(::ge::CommandStreamBuilder& ccb, uint16_t delta = 1u) const {
        ccb.emit_lbw_write(sob_lbu_addr(), ::ge::make_g2_sob_inc(delta));
    }

    // Resets the SOB to 0 via LBW write.
    void emit_reset(::ge::CommandStreamBuilder& ccb) const {
        ccb.emit_lbw_write(sob_lbu_addr(), 0u);
    }

    // Arms the `sm=1` monitor for `SOB >= target_val` and waits on scheduler `fence_id`.
    void emit_arm_and_fence_wait(::ge::CommandStreamBuilder& ccb, uint16_t target_val) const {
        const uint32_t sm_lo = static_cast<uint32_t>(sm_base_addr & 0xFFFFFFFFULL);
        ::ge::SchedMonExpFenceUpdate upd{};
        upd.opcode   = 0u; // MON_EXP_FENCE_UPDATE
        upd.fence_id = fence_id & 0x3Fu;
        uint32_t pay_data = 0u;
        std::memcpy(&pay_data, &upd, sizeof(pay_data));

        const uint32_t mcfg = ::ge::make_g2_mon_config(sob_id, 0u, false, false, false);
        const uint32_t marm = ::ge::make_g2_mon_arm(sob_id, target_val, false);
        ccb.emit_lbw_write(sm_lo + static_cast<uint32_t>(scal_detail::kG2SmMonPayAddrLOff) + 4u * mon_id,
                           static_cast<uint32_t>(sched_dccm_mq & 0xFFFFFFFFULL));
        ccb.emit_lbw_write(sm_lo + static_cast<uint32_t>(scal_detail::kG2SmMonPayAddrHOff) + 4u * mon_id,
                           static_cast<uint32_t>(sched_dccm_mq >> 32));
        ccb.emit_lbw_write(sm_lo + static_cast<uint32_t>(scal_detail::kG2SmMonPayDataOff) + 4u * mon_id,
                           pay_data);
        ccb.emit_lbw_write(sm_lo + static_cast<uint32_t>(scal_detail::kG2SmMonConfigOff) + 4u * mon_id,
                           mcfg);
        ccb.emit_lbw_write(sm_lo + static_cast<uint32_t>(scal_detail::kG2SmMonArmOff) + 4u * mon_id,
                           marm);
        ccb.emit_fence_wait(fence_id, 1u);
    }
};

// Lightweight standalone `compute1` stream wrapper (isolated subprocess ONLY;
// NEVER mix `submit()` here with `DirectScalCard::launch_tpc_sync()` in the same process!).
class IsolatedSecondaryComputeStream {
public:
    IsolatedSecondaryComputeStream() = default;
    ~IsolatedSecondaryComputeStream() { close(); }

    IsolatedSecondaryComputeStream(const IsolatedSecondaryComputeStream&) = delete;
    IsolatedSecondaryComputeStream& operator=(const IsolatedSecondaryComputeStream&) = delete;

    [[nodiscard]] bool open(::ge::DirectScalCard& card,
                            const char* stream_name = "compute1",
                            const char* cg_name = "compute_completion_queue1",
                            uint32_t ccb_bytes = 65536u,
                            std::string* err_msg = nullptr) {
        close();
        if (!card.is_open() || !card.scal_handle()) {
            if (err_msg) *err_msg = "DirectScalCard is not open";
            return false;
        }
#if !defined(__unix__)
        (void)stream_name; (void)cg_name; (void)ccb_bytes;
        if (err_msg) *err_msg = "IsolatedSecondaryComputeStream requires Linux libscal.so";
        return false;
#else
        if (!::ge::load_scal_api(api_, err_msg)) return false;
        using FnGetByName = int (*)(void*, const char*, void**);
        using FnAllocBuf  = int (*)(void*, uint64_t, void**);
        using FnBufInfo   = int (*)(void*, scal_detail::BufferInfoAbi*);
        using FnSetCcb    = int (*)(void*, void*);
        using FnStrmInfo  = int (*)(void*, scal_detail::StreamInfoAbi*);
        using FnCgInfoV3  = int (*)(void*, scal_detail::CgInfoV3Abi*);
        using FnSetPrio   = int (*)(void*, unsigned);

        void* scal = card.scal_handle();
        auto fn_pool  = reinterpret_cast<FnGetByName>(api_.scal_get_pool_handle_by_name);
        auto fn_strm  = reinterpret_cast<FnGetByName>(api_.scal_get_stream_handle_by_name);
        auto fn_cg    = reinterpret_cast<FnGetByName>(api_.scal_get_completion_group_handle_by_name);
        auto fn_alloc = reinterpret_cast<FnAllocBuf>(api_.scal_allocate_buffer);
        auto fn_binfo = reinterpret_cast<FnBufInfo>(api_.scal_buffer_get_info);
        auto fn_sccb  = reinterpret_cast<FnSetCcb>(api_.scal_stream_set_commands_buffer);
        auto fn_sinfo = reinterpret_cast<FnStrmInfo>(api_.scal_stream_get_info);
        auto fn_cinfo = reinterpret_cast<FnCgInfoV3>(api_.scal_completion_group_get_infoV3);

        void* host_pool = nullptr;
        if (fn_pool(scal, "host_shared", &host_pool) != 0 || !host_pool) {
            if (err_msg) *err_msg = "Failed to acquire host_shared pool";
            close();
            return false;
        }
        if (fn_strm(scal, stream_name, &stream_) != 0 || !stream_) {
            if (err_msg) *err_msg = std::string("Failed to acquire stream ") + stream_name;
            close();
            return false;
        }
        if (fn_cg(scal, cg_name, &cg_) != 0 || !cg_) {
            if (err_msg) *err_msg = std::string("Failed to acquire CG ") + cg_name;
            close();
            return false;
        }
        ccb_size_ = ccb_bytes;
        if (fn_alloc(host_pool, ccb_size_, &ccb_buf_) != 0 || !ccb_buf_) {
            if (err_msg) *err_msg = "Failed to allocate secondary CCB";
            close();
            return false;
        }
        scal_detail::BufferInfoAbi bi{};
        if (fn_binfo(ccb_buf_, &bi) != 0 || !bi.host_address) {
            if (err_msg) *err_msg = "Failed to inspect secondary CCB";
            close();
            return false;
        }
        ccb_host_ = static_cast<uint8_t*>(bi.host_address);
        std::memset(ccb_host_, 0, ccb_size_);
        if (fn_sccb(stream_, ccb_buf_) != 0) {
            if (err_msg) *err_msg = "scal_stream_set_commands_buffer failed";
            close();
            return false;
        }
        if (api_.scal_stream_set_priority) {
            auto fn_prio = reinterpret_cast<FnSetPrio>(api_.scal_stream_set_priority);
            if (fn_prio(stream_, 1u) != 0) (void)fn_prio(stream_, 2u);
        }
        scal_detail::StreamInfoAbi si{};
        if (fn_sinfo(stream_, &si) != 0) {
            if (err_msg) *err_msg = "scal_stream_get_info failed";
            close();
            return false;
        }
        sched_handle_ = si.scheduler_handle;
        stream_index_ = si.index;
        ccb_pi_       = si.current_pi;
        sub_align_    = si.submission_alignment ? si.submission_alignment : 256u;
        cmd_align_    = si.command_alignment ? si.command_alignment : 256u;

        scal_detail::CgInfoV3Abi ci{};
        if (fn_cinfo(cg_, &ci) != 0) {
            if (err_msg) *err_msg = "scal_completion_group_get_infoV3 failed";
            close();
            return false;
        }
        cg_index_    = ci.index_in_scheduler;
        cg_target_   = ci.current_value;
        force_order_ = ci.force_order;
        fo_inc_      = ci.force_order ? ci.force_order_inc_value : 0u;
        scal_        = scal;
        ready_       = true;
        return true;
#endif
    }

    // Allocates one private disjoint `sm=1` SOB+monitor pair targeting this stream's scheduler.
    [[nodiscard]] bool init_cross_sob(CrossStreamSobHandle& out,
                                      uint32_t slot_offset = 0u,
                                      uint8_t fence_id = static_cast<uint8_t>(::ge::kChainFenceId),
                                      std::string* err_msg = nullptr) const {
        out = CrossStreamSobHandle{};
        if (!ready_ || !scal_ || !sched_handle_) {
            if (err_msg) *err_msg = "Secondary stream not open";
            return false;
        }
#if !defined(__unix__)
        (void)slot_offset; (void)fence_id;
        return false;
#else
        if (scal_detail::is_hcl_loaded_in_process()) {
            if (err_msg) *err_msg = "HCL loaded in-process; sm=1 pool blocked";
            return false;
        }
        using FnGetByName   = int (*)(void*, const char*, void**);
        using FnSoPoolInfo  = int (*)(void*, scal_detail::SoPoolInfoAbi*);
        using FnCoreInfoV2  = int (*)(void*, scal_detail::ControlCoreInfoV2Abi*);
        auto fn_so_pool   = reinterpret_cast<FnGetByName>(api_.scal_get_so_pool_handle_by_name);
        auto fn_so_info   = reinterpret_cast<FnSoPoolInfo>(api_.scal_so_pool_get_info);
        auto fn_mon_pool  = reinterpret_cast<FnGetByName>(api_.scal_get_so_monitor_handle_by_name);
        auto fn_mon_info  = reinterpret_cast<FnSoPoolInfo>(dlsym(api_.handle, "scal_monitor_pool_get_info"));
        auto fn_core_info = reinterpret_cast<FnCoreInfoV2>(dlsym(api_.handle, "scal_control_core_get_infoV2"));
        if (!fn_so_pool || !fn_so_info || !fn_mon_pool || !fn_mon_info || !fn_core_info) {
            if (err_msg) *err_msg = "Missing libscal.so monitor/core symbols";
            return false;
        }
        void* sp = nullptr;
        void* mp = nullptr;
        scal_detail::SoPoolInfoAbi spi{};
        scal_detail::SoPoolInfoAbi mpi{};
        if (fn_so_pool(scal_, "network_gp_sos_2", &sp) != 0 || !sp ||
            fn_mon_pool(scal_, "network_gp_monitors_2", &mp) != 0 || !mp ||
            fn_so_info(sp, &spi) != 0 || fn_mon_info(mp, &mpi) != 0 ||
            spi.smIndex != mpi.smIndex) {
            if (err_msg) *err_msg = "Same-SM network_gp_*_2 pool unavailable";
            return false;
        }
        if (spi.size <= scal_detail::kPchainReservedTopSobs + slot_offset ||
            mpi.size <= scal_detail::kPchainReservedTopMons + slot_offset) {
            if (err_msg) *err_msg = "Insufficient headroom below PreparedChain reserved top SOBs/mons";
            return false;
        }
        scal_detail::ControlCoreInfoV2Abi cinfo{};
        if (fn_core_info(sched_handle_, &cinfo) != 0 || cinfo.dccm_message_queue_address == 0ULL) {
            if (err_msg) *err_msg = "Failed to query scheduler DCCM message queue address";
            return false;
        }
        out.ready         = true;
        out.sm_index      = spi.smIndex;
        out.sm_base_addr  = (spi.smBaseAddr != 0ULL)
                                ? spi.smBaseAddr
                                : (0x1000007FFC100000ULL + static_cast<uint64_t>(spi.smIndex) * 0x200000ULL);
        out.sob_id        = static_cast<uint16_t>(spi.baseIdx + slot_offset);
        out.mon_id        = static_cast<uint16_t>(mpi.baseIdx + slot_offset);
        out.sched_dccm_mq = cinfo.dccm_message_queue_address;
        out.fence_id      = fence_id;
        return true;
#endif
    }

    [[nodiscard]] bool submit(const std::vector<uint8_t>& pkt,
                              uint64_t* out_target,
                              uint32_t cg_increments = 1u,
                              std::string* err_msg = nullptr) {
        if (!ready_ || pkt.empty() || pkt.size() > ccb_size_ || (pkt.size() % sub_align_) != 0u) {
            if (err_msg) *err_msg = "Invalid secondary CCB submit size or alignment";
            return false;
        }
        using FnSubmit = int (*)(void*, unsigned, unsigned);
        auto fn_sub = reinterpret_cast<FnSubmit>(api_.scal_stream_submit);
        const uint32_t sz = static_cast<uint32_t>(pkt.size());
        const uint32_t off = ccb_pi_ % ccb_size_;
        if (off + sz <= ccb_size_) {
            std::memcpy(ccb_host_ + off, pkt.data(), sz);
        } else {
            const uint32_t first = ccb_size_ - off;
            std::memcpy(ccb_host_ + off, pkt.data(), first);
            std::memcpy(ccb_host_, pkt.data() + first, sz - first);
        }
        const uint32_t new_pi = ccb_pi_ + sz;
        const int rc = fn_sub(stream_, new_pi, sub_align_);
        if (rc != 0) {
            if (err_msg) *err_msg = "scal_stream_submit(compute1) failed rc=" + std::to_string(rc);
            return false;
        }
        ccb_pi_ = new_pi;
        cg_target_ += cg_increments;
        if (out_target) *out_target = cg_target_;
        return true;
    }

    [[nodiscard]] bool wait(uint64_t target,
                            uint64_t timeout_us = 2000000ULL,
                            std::string* err_msg = nullptr) const {
        if (!ready_) return false;
        using FnCgInfoV3 = int (*)(void*, scal_detail::CgInfoV3Abi*);
        auto fn_info = reinterpret_cast<FnCgInfoV3>(api_.scal_completion_group_get_infoV3);
        const auto t_start = std::chrono::steady_clock::now();
        scal_detail::CgInfoV3Abi info{};
        uint64_t spins = 0ULL;
        for (;;) {
            const int rc = fn_info(cg_, &info);
            if (rc != 0) {
                if (err_msg) *err_msg = "scal_completion_group_get_infoV3(compute1) failed rc=" + std::to_string(rc);
                return false;
            }
            if (info.current_value >= target) return true;
            if ((++spins & 0xFFFu) == 0ULL) {
                const auto elapsed_us = static_cast<uint64_t>(
                    std::chrono::duration_cast<std::chrono::microseconds>(
                        std::chrono::steady_clock::now() - t_start).count());
                if (elapsed_us >= timeout_us) {
                    if (err_msg) {
                        *err_msg = "compute1 CG timeout target=" + std::to_string(target) +
                                   " cur=" + std::to_string(info.current_value);
                    }
                    return false;
                }
            }
        }
    }

    [[nodiscard]] static bool query_cg_value(::ge::DirectScalCard& card,
                                             const char* cg_name,
                                             uint64_t& out_val) noexcept {
        out_val = 0ULL;
        if (!card.is_open() || !card.scal_handle()) return false;
#if !defined(__unix__)
        (void)cg_name;
        return false;
#else
        ::ge::ScalApiTable api{};
        if (!::ge::load_scal_api(api, nullptr)) return false;
        using FnGetByName = int (*)(void*, const char*, void**);
        using FnCgInfoV3  = int (*)(void*, scal_detail::CgInfoV3Abi*);
        void* cg = nullptr;
        scal_detail::CgInfoV3Abi info{};
        const bool ok =
            reinterpret_cast<FnGetByName>(api.scal_get_completion_group_handle_by_name)(
                card.scal_handle(), cg_name, &cg) == 0 &&
            cg != nullptr &&
            reinterpret_cast<FnCgInfoV3>(api.scal_completion_group_get_infoV3)(cg, &info) == 0;
        if (ok) out_val = info.current_value;
        ::ge::unload_scal_api(api);
        return ok;
#endif
    }

    void close() noexcept {
#if defined(__unix__)
        if (ccb_buf_ && api_.scal_free_buffer) {
            using FnFreeBuf = int (*)(void*);
            (void)reinterpret_cast<FnFreeBuf>(api_.scal_free_buffer)(ccb_buf_);
        }
        ::ge::unload_scal_api(api_);
#endif
        ccb_buf_      = nullptr;
        ccb_host_     = nullptr;
        stream_       = nullptr;
        cg_           = nullptr;
        sched_handle_ = nullptr;
        scal_         = nullptr;
        ready_        = false;
    }

    [[nodiscard]] bool     ready() const noexcept { return ready_; }
    [[nodiscard]] uint32_t stream_index() const noexcept { return stream_index_; }
    [[nodiscard]] uint32_t cg_index() const noexcept { return cg_index_; }
    [[nodiscard]] uint32_t cmd_align() const noexcept { return cmd_align_; }
    [[nodiscard]] uint32_t sub_align() const noexcept { return sub_align_; }
    [[nodiscard]] bool     force_order() const noexcept { return force_order_; }
    [[nodiscard]] uint32_t force_order_inc() const noexcept { return fo_inc_; }
    [[nodiscard]] void*    scheduler_handle() const noexcept { return sched_handle_; }

private:
    ::ge::ScalApiTable api_{};
    void*    scal_         = nullptr;
    void*    stream_       = nullptr;
    void*    cg_           = nullptr;
    void*    sched_handle_ = nullptr;
    void*    ccb_buf_      = nullptr;
    uint8_t* ccb_host_     = nullptr;
    uint32_t ccb_size_     = 0u;
    uint32_t ccb_pi_       = 0u;
    uint32_t stream_index_ = 0u;
    uint32_t cg_index_     = 0u;
    uint32_t cmd_align_    = 256u;
    uint32_t sub_align_    = 256u;
    uint64_t cg_target_    = 0ULL;
    bool     force_order_  = false;
    uint32_t fo_inc_       = 0u;
    bool     ready_        = false;
};

// ============================================================================
// LEVER 3: `sram_hot_expert_pin`
//   - Byte-budgeted hot-expert SRAM cache table inside Gaudi 2's 48 MiB SRAM.
//   - Strictly enforces the 64 KiB bottom guard (`ge::kSramReservedBottom`).
//   - Frequency + EMA routing hotness tracker.
//   - `va_for_expert(layer, exp_id)` returns SRAM VA on hit, HBM VA on miss
//     (zero extra HBM copy!).
//   - `partition_routes_hit_miss()` splits routes cleanly for `banz_prmoe_f8mac_fast.o`.
// ============================================================================

struct ExpertKey {
    uint16_t layer  = 0u;
    uint16_t exp_id = 0u;

    [[nodiscard]] constexpr uint32_t packed() const noexcept {
        return (static_cast<uint32_t>(layer) << 16) | static_cast<uint32_t>(exp_id);
    }
    constexpr bool operator==(const ExpertKey& o) const noexcept {
        return layer == o.layer && exp_id == o.exp_id;
    }
};

struct SramHotExpertConfig {
    uint64_t sram_base_va              = ::ge::kGaudi2SramBaseAddr;
    uint64_t sram_total_bytes          = ::ge::kSramTotalBytes;      // 50,329,600 B on G2
    uint64_t reserved_bottom_bytes     = kSramMinBottomGuardBytes;   // Clamped >= 64 KiB!
    uint64_t activation_headroom_bytes = 0ULL;                       // Placed below expert slab
    uint64_t budget_bytes              = 24ULL * 1024ULL * 1024ULL;  // Hard byte cap for pinned experts
    uint64_t expert_weight_bytes       = 1572864ULL;                 // 1.5 MiB (Qwen4 matrix avg)
    uint64_t expert_scale_bytes        = 1024ULL;                    // Optional FP32 block-128 scales (0=none)
    uint64_t align_bytes               = kSramExpertAlignBytes;      // 128 B
    float    ema_decay                 = 0.90f;                      // Per-step exponential decay in (0, 1]

    [[nodiscard]] static constexpr SramHotExpertConfig qwen4_1_5mib(
        uint64_t sram_base = ::ge::kGaudi2SramBaseAddr,
        uint64_t sram_bytes = ::ge::kSramTotalBytes,
        uint64_t budget = 18ULL * 1024ULL * 1024ULL,
        uint64_t act_headroom = 1024ULL * 1024ULL) noexcept {
        SramHotExpertConfig c{};
        c.sram_base_va              = sram_base;
        c.sram_total_bytes          = sram_bytes;
        c.reserved_bottom_bytes     = kSramMinBottomGuardBytes;
        c.activation_headroom_bytes = act_headroom;
        c.budget_bytes              = budget;
        c.expert_weight_bytes       = 1536ULL * 1024ULL; // 1.5 MiB (e.g. N=768,K=2048 or N=1024,K=1536 FP8)
        c.expert_scale_bytes        = 512ULL;            // 128 FP32 block-128 scales
        return c;
    }

    [[nodiscard]] static constexpr SramHotExpertConfig qwen4_gate_up_2mib(
        uint64_t sram_base = ::ge::kGaudi2SramBaseAddr,
        uint64_t sram_bytes = ::ge::kSramTotalBytes,
        uint64_t budget = 24ULL * 1024ULL * 1024ULL,
        uint64_t act_headroom = 1024ULL * 1024ULL) noexcept {
        SramHotExpertConfig c = qwen4_1_5mib(sram_base, sram_bytes, budget, act_headroom);
        c.expert_weight_bytes = 2048ULL * 1024ULL;       // 2.0 MiB (N=1024, K=2048 FP8)
        c.expert_scale_bytes  = 512ULL;                  // (1024/128)*(2048/128)*4 = 512 B
        return c;
    }

    [[nodiscard]] static constexpr SramHotExpertConfig glm53_tp4_6mib(
        uint64_t sram_base = ::ge::kGaudi2SramBaseAddr,
        uint64_t sram_bytes = ::ge::kSramTotalBytes,
        uint64_t budget = 36ULL * 1024ULL * 1024ULL,
        uint64_t act_headroom = 1024ULL * 1024ULL) noexcept {
        SramHotExpertConfig c{};
        c.sram_base_va              = sram_base;
        c.sram_total_bytes          = sram_bytes;
        c.reserved_bottom_bytes     = kSramMinBottomGuardBytes;
        c.activation_headroom_bytes = act_headroom;
        c.budget_bytes              = budget;
        c.expert_weight_bytes       = 6ULL * 1024ULL * 1024ULL; // 6.0 MiB (gate_up 4 MiB + down 2 MiB FP8)
        c.expert_scale_bytes        = 1536ULL;                  // 256 + 128 FP32 block-128 scales
        return c;
    }
};

struct SramPinCopyOp {
    uint16_t layer        = 0u;
    uint16_t exp_id       = 0u;
    uint32_t sram_slot    = 0u;
    uint64_t src_hbm_va   = 0ULL;
    uint64_t dst_sram_va  = 0ULL;
    uint64_t weight_bytes = 0ULL;
    uint64_t src_scale_va = 0ULL;
    uint64_t dst_scale_va = 0ULL;
    uint64_t scale_bytes  = 0ULL;
};

struct RoutePartition {
    std::vector<int32_t> hit_sram_slots; // Remapped expert index in [0, pinned_count)
    std::vector<int32_t> hit_orig_route; // Original route index in [0, R)
    std::vector<int32_t> hit_tok;
    std::vector<float>   hit_weight;

    std::vector<int32_t> miss_hbm_exps;  // Original HBM expert ID
    std::vector<int32_t> miss_orig_route;
    std::vector<int32_t> miss_tok;
    std::vector<float>   miss_weight;

    [[nodiscard]] double hit_fraction() const noexcept {
        const size_t tot = hit_sram_slots.size() + miss_hbm_exps.size();
        return (tot > 0u) ? (static_cast<double>(hit_sram_slots.size()) / static_cast<double>(tot)) : 0.0;
    }
};

class SramHotExpertCache {
public:
    struct LayerHbmDesc {
        uint32_t num_experts   = 0u;
        uint64_t weights_base  = 0ULL;
        uint64_t scales_base   = 0ULL;
        uint64_t weight_stride = 0ULL;
        uint64_t scale_stride  = 0ULL;
    };

    struct HotStats {
        uint64_t freq = 0ULL;
        float    ema  = 0.0f;
    };

    struct PinEntry {
        uint32_t sram_slot     = 0u;
        uint64_t sram_va       = 0ULL;
        uint64_t hbm_va        = 0ULL;
        uint64_t sram_scale_va = 0ULL;
        uint64_t hbm_scale_va  = 0ULL;
    };

    [[nodiscard]] bool init(const SramHotExpertConfig& cfg, std::string* err_msg = nullptr) {
        valid_ = false;
        pinned_.clear();
        pinned_order_.clear();
        layers_.clear();
        stats_.clear();
        lookups_ = 0ULL;
        hits_ = 0ULL;

        if (cfg.sram_base_va == 0ULL || cfg.sram_total_bytes <= kSramMinBottomGuardBytes) {
            if (err_msg) *err_msg = "SramHotExpertCache: invalid SRAM window";
            return false;
        }
        if (cfg.expert_weight_bytes == 0ULL) {
            if (err_msg) *err_msg = "SramHotExpertCache: expert_weight_bytes must be > 0";
            return false;
        }
        if (cfg.align_bytes < kSramExpertAlignBytes || (cfg.align_bytes & (cfg.align_bytes - 1ULL)) != 0ULL) {
            if (err_msg) *err_msg = "SramHotExpertCache: align_bytes must be power-of-2 >= 128";
            return false;
        }
        if (cfg.reserved_bottom_bytes < kSramMinBottomGuardBytes) {
            if (err_msg) *err_msg = "SramHotExpertCache: reserved_bottom_bytes violates 64 KiB SRAM bottom guard";
            return false;
        }
        if (!(cfg.ema_decay > 0.0f && cfg.ema_decay <= 1.0f)) {
            if (err_msg) *err_msg = "SramHotExpertCache: ema_decay must be in (0, 1]";
            return false;
        }

        const uint64_t guard_off = align_up_u64(cfg.reserved_bottom_bytes + cfg.activation_headroom_bytes,
                                                cfg.align_bytes);
        if (guard_off == 0ULL || guard_off >= cfg.sram_total_bytes) {
            if (err_msg) *err_msg = "SramHotExpertCache: bottom guard + activation headroom exceeds SRAM";
            return false;
        }
        const uint64_t avail = cfg.sram_total_bytes - guard_off;
        const uint64_t eff_budget = std::min(cfg.budget_bytes, avail);
        const uint64_t w_stride = align_up_u64(cfg.expert_weight_bytes, cfg.align_bytes);
        const uint64_t s_stride = (cfg.expert_scale_bytes > 0ULL)
                                      ? align_up_u64(cfg.expert_scale_bytes, cfg.align_bytes)
                                      : 0ULL;
        const uint64_t per_exp = w_stride + s_stride;
        if (w_stride == 0ULL || per_exp < w_stride) {
            if (err_msg) *err_msg = "SramHotExpertCache: stride overflow";
            return false;
        }

        cfg_              = cfg;
        sram_usable_base_ = cfg.sram_base_va + guard_off;
        sram_end_va_      = cfg.sram_base_va + cfg.sram_total_bytes;
        effective_budget_ = eff_budget;
        weight_stride_    = w_stride;
        scale_stride_     = s_stride;
        max_slots_        = static_cast<uint32_t>(eff_budget / per_exp);
        // Contiguous weight slab followed by contiguous scale slab so `banz_prmoe_f8mac_fast.o`
        // can index `[N, K, E_pinned]` and `[N/128, K/128, E_pinned]` directly in one call!
        weight_slab_base_ = sram_usable_base_;
        scale_slab_base_  = (s_stride > 0ULL)
                                ? align_up_u64(weight_slab_base_ + static_cast<uint64_t>(max_slots_) * w_stride,
                                               cfg.align_bytes)
                                : 0ULL;
        if (s_stride > 0ULL &&
            (scale_slab_base_ + static_cast<uint64_t>(max_slots_) * s_stride) > (sram_usable_base_ + eff_budget)) {
            if (max_slots_ > 0u) --max_slots_;
            scale_slab_base_ = align_up_u64(weight_slab_base_ + static_cast<uint64_t>(max_slots_) * w_stride,
                                            cfg.align_bytes);
        }
        valid_ = true;
        return true;
    }

    [[nodiscard]] bool register_layer_hbm(uint16_t layer,
                                          uint32_t num_experts,
                                          uint64_t weights_base_va,
                                          uint64_t scales_base_va = 0ULL,
                                          uint64_t weight_stride = 0ULL,
                                          uint64_t scale_stride = 0ULL) {
        if (!valid_ || num_experts == 0u || weights_base_va == 0ULL) return false;
        LayerHbmDesc d{};
        d.num_experts   = num_experts;
        d.weights_base  = weights_base_va;
        d.scales_base   = scales_base_va;
        d.weight_stride = (weight_stride != 0ULL) ? weight_stride : cfg_.expert_weight_bytes;
        d.scale_stride  = (scale_stride != 0ULL) ? scale_stride : cfg_.expert_scale_bytes;
        layers_[layer]  = d;
        return true;
    }

    void decay_ema() noexcept {
        const float d = cfg_.ema_decay;
        for (auto& kv : stats_) {
            kv.second.ema *= d;
        }
    }

    void record_routes(uint16_t layer, const int32_t* exp_ids, size_t count) {
        if (!exp_ids) return;
        const float add = 1.0f - cfg_.ema_decay;
        const float inc = (add > 0.0f) ? add : 1.0f;
        for (size_t i = 0u; i < count; ++i) {
            if (exp_ids[i] < 0 || exp_ids[i] > 65535) continue;
            const ExpertKey k{layer, static_cast<uint16_t>(exp_ids[i])};
            auto& st = stats_[k.packed()];
            ++st.freq;
            st.ema += inc;
        }
    }

    [[nodiscard]] HotStats expert_stats(uint16_t layer, uint16_t exp_id) const noexcept {
        auto it = stats_.find(ExpertKey{layer, exp_id}.packed());
        return (it != stats_.end()) ? it->second : HotStats{};
    }

    [[nodiscard]] std::vector<ExpertKey> top_hot_candidates(uint32_t limit = 0u) const {
        struct Scored {
            ExpertKey key;
            float ema;
            uint64_t freq;
        };
        std::vector<Scored> all;
        all.reserve(stats_.size());
        for (const auto& kv : stats_) {
            ExpertKey k{static_cast<uint16_t>(kv.first >> 16),
                        static_cast<uint16_t>(kv.first & 0xFFFFu)};
            all.push_back(Scored{k, kv.second.ema, kv.second.freq});
        }
        std::sort(all.begin(), all.end(), [](const Scored& a, const Scored& b) {
            if (a.ema != b.ema) return a.ema > b.ema;
            if (a.freq != b.freq) return a.freq > b.freq;
            return a.key.packed() < b.key.packed();
        });
        const size_t cap = (limit == 0u) ? all.size() : std::min<size_t>(all.size(), limit);
        std::vector<ExpertKey> out;
        out.reserve(cap);
        for (size_t i = 0u; i < cap; ++i) out.push_back(all[i].key);
        return out;
    }

    // Pins explicit ordered list of hot `(layer, exp_id)` candidates into contiguous SRAM
    // slots up to `max_slots_` (strictly bounded by `effective_budget_` and above 64 KiB guard).
    // Returns exact HBM -> SRAM copy descriptors (zero extra HBM copy!).
    [[nodiscard]] std::vector<SramPinCopyOp> pin_hot_experts(
        std::span<const ExpertKey> ordered_candidates) {
        pinned_.clear();
        pinned_order_.clear();
        std::vector<SramPinCopyOp> copies;
        if (!valid_ || max_slots_ == 0u) return copies;

        copies.reserve(std::min<size_t>(ordered_candidates.size(), max_slots_));
        for (const ExpertKey k : ordered_candidates) {
            if (pinned_order_.size() >= max_slots_) break;
            if (pinned_.count(k.packed()) != 0u) continue;
            auto lit = layers_.find(k.layer);
            if (lit == layers_.end() || k.exp_id >= lit->second.num_experts) continue;

            const uint32_t slot = static_cast<uint32_t>(pinned_order_.size());
            const LayerHbmDesc& ld = lit->second;
            const uint64_t hbm_w = ld.weights_base + static_cast<uint64_t>(k.exp_id) * ld.weight_stride;
            const uint64_t sram_w = weight_slab_base_ + static_cast<uint64_t>(slot) * weight_stride_;
            const uint64_t hbm_s = (ld.scales_base != 0ULL && scale_stride_ > 0ULL)
                                       ? (ld.scales_base + static_cast<uint64_t>(k.exp_id) * ld.scale_stride)
                                       : 0ULL;
            const uint64_t sram_s = (scale_slab_base_ != 0ULL && scale_stride_ > 0ULL)
                                        ? (scale_slab_base_ + static_cast<uint64_t>(slot) * scale_stride_)
                                        : 0ULL;

            // Enforce strict bottom 64 KiB guard and upper SRAM end check.
            if (sram_w < cfg_.sram_base_va + kSramMinBottomGuardBytes ||
                sram_w + cfg_.expert_weight_bytes > sram_end_va_) {
                break;
            }
            if (sram_s != 0ULL && sram_s + cfg_.expert_scale_bytes > sram_end_va_) {
                break;
            }

            pinned_.emplace(k.packed(), PinEntry{slot, sram_w, hbm_w, sram_s, hbm_s});
            pinned_order_.push_back(k);
            copies.push_back(SramPinCopyOp{
                k.layer, k.exp_id, slot, hbm_w, sram_w, cfg_.expert_weight_bytes,
                hbm_s, sram_s, (hbm_s != 0ULL && sram_s != 0ULL) ? cfg_.expert_scale_bytes : 0ULL
            });
        }
        return copies;
    }

    [[nodiscard]] std::vector<SramPinCopyOp> pin_top_hot_from_tracker(uint32_t max_experts = 0u) {
        const uint32_t cap = (max_experts == 0u) ? max_slots_ : std::min(max_experts, max_slots_);
        const auto cands = top_hot_candidates(cap);
        return pin_hot_experts(cands);
    }

    // Core O(1) lookup: returns SRAM VA on hit, HBM VA on miss (0 if unregistered).
    // Zero extra HBM copy!
    [[nodiscard]] uint64_t va_for_expert(uint16_t layer, uint16_t exp_id) const noexcept {
        ++lookups_;
        const auto pit = pinned_.find(ExpertKey{layer, exp_id}.packed());
        if (pit != pinned_.end()) {
            ++hits_;
            return pit->second.sram_va;
        }
        const auto lit = layers_.find(layer);
        if (lit == layers_.end() || exp_id >= lit->second.num_experts) return 0ULL;
        return lit->second.weights_base + static_cast<uint64_t>(exp_id) * lit->second.weight_stride;
    }

    [[nodiscard]] uint64_t scale_va_for_expert(uint16_t layer, uint16_t exp_id) const noexcept {
        const auto pit = pinned_.find(ExpertKey{layer, exp_id}.packed());
        if (pit != pinned_.end() && pit->second.sram_scale_va != 0ULL) {
            return pit->second.sram_scale_va;
        }
        const auto lit = layers_.find(layer);
        if (lit == layers_.end() || exp_id >= lit->second.num_experts || lit->second.scales_base == 0ULL) {
            return 0ULL;
        }
        return lit->second.scales_base + static_cast<uint64_t>(exp_id) * lit->second.scale_stride;
    }

    [[nodiscard]] int32_t sram_slot_for_expert(uint16_t layer, uint16_t exp_id) const noexcept {
        const auto pit = pinned_.find(ExpertKey{layer, exp_id}.packed());
        return (pit != pinned_.end()) ? static_cast<int32_t>(pit->second.sram_slot) : -1;
    }

    [[nodiscard]] bool is_pinned(uint16_t layer, uint16_t exp_id) const noexcept {
        return sram_slot_for_expert(layer, exp_id) >= 0;
    }

    // Splits one layer's routed batch into SRAM-resident hits (remapped to contiguous slots
    // `0..pinned_count()-1`) and HBM-resident misses so `banz_prmoe_f8mac_fast.o` runs both
    // without touching or duplicating any HBM weight buffer.
    void partition_routes_hit_miss(uint16_t layer,
                                   const int32_t* route_expert,
                                   const int32_t* route_tok,
                                   const float* route_weight,
                                   size_t num_routes,
                                   RoutePartition& out) const {
        out.hit_sram_slots.clear();
        out.hit_orig_route.clear();
        out.hit_tok.clear();
        out.hit_weight.clear();
        out.miss_hbm_exps.clear();
        out.miss_orig_route.clear();
        out.miss_tok.clear();
        out.miss_weight.clear();
        if (!route_expert || !route_tok) return;

        for (size_t r = 0u; r < num_routes; ++r) {
            const int32_t e = route_expert[r];
            const int32_t t = route_tok[r];
            const float   w = route_weight ? route_weight[r] : 1.0f;
            if (e < 0 || e > 65535) continue;
            const int32_t slot = sram_slot_for_expert(layer, static_cast<uint16_t>(e));
            if (slot >= 0) {
                out.hit_sram_slots.push_back(slot);
                out.hit_orig_route.push_back(static_cast<int32_t>(r));
                out.hit_tok.push_back(t);
                out.hit_weight.push_back(w);
            } else {
                out.miss_hbm_exps.push_back(e);
                out.miss_orig_route.push_back(static_cast<int32_t>(r));
                out.miss_tok.push_back(t);
                out.miss_weight.push_back(w);
            }
        }
    }

    void reset_lookup_counters() noexcept { lookups_ = 0ULL; hits_ = 0ULL; }

    [[nodiscard]] bool     valid() const noexcept { return valid_; }
    [[nodiscard]] uint32_t max_slots() const noexcept { return max_slots_; }
    [[nodiscard]] uint32_t pinned_count() const noexcept { return static_cast<uint32_t>(pinned_order_.size()); }
    [[nodiscard]] uint64_t pinned_bytes() const noexcept {
        return static_cast<uint64_t>(pinned_order_.size()) * (weight_stride_ + scale_stride_);
    }
    [[nodiscard]] uint64_t effective_budget_bytes() const noexcept { return effective_budget_; }
    [[nodiscard]] uint64_t sram_usable_base() const noexcept { return sram_usable_base_; }
    [[nodiscard]] uint64_t sram_end_va() const noexcept { return sram_end_va_; }
    [[nodiscard]] uint64_t weight_slab_va() const noexcept { return weight_slab_base_; }
    [[nodiscard]] uint64_t scale_slab_va() const noexcept { return scale_slab_base_; }
    [[nodiscard]] uint64_t weight_stride() const noexcept { return weight_stride_; }
    [[nodiscard]] uint64_t scale_stride() const noexcept { return scale_stride_; }
    [[nodiscard]] uint64_t lookup_count() const noexcept { return lookups_; }
    [[nodiscard]] uint64_t hit_count() const noexcept { return hits_; }
    [[nodiscard]] double   hit_rate() const noexcept {
        return (lookups_ > 0ULL) ? (static_cast<double>(hits_) / static_cast<double>(lookups_)) : 0.0;
    }

private:
    bool     valid_            = false;
    SramHotExpertConfig cfg_{};
    uint64_t sram_usable_base_ = 0ULL;
    uint64_t sram_end_va_      = 0ULL;
    uint64_t effective_budget_ = 0ULL;
    uint64_t weight_stride_    = 0ULL;
    uint64_t scale_stride_     = 0ULL;
    uint32_t max_slots_        = 0u;
    uint64_t weight_slab_base_ = 0ULL;
    uint64_t scale_slab_base_  = 0ULL;

    std::unordered_map<uint16_t, LayerHbmDesc> layers_;
    std::unordered_map<uint32_t, HotStats>     stats_;
    std::unordered_map<uint32_t, PinEntry>     pinned_;
    std::vector<ExpertKey>                     pinned_order_;
    mutable uint64_t lookups_ = 0ULL;
    mutable uint64_t hits_    = 0ULL;
};

// ============================================================================
// LEVER 4: `chained_step_ecb`
//   - Live SCAL `hbm_shared` window binder (`banz::ScalArcAddressWindow`).
//   - `N-2` producer-ordinal wait verifier (positive exact + negative fail-closed).
//   - Outer `ALLOC_BARRIER_V2::target_value` `force_order` patcher (adds `+fo_inc`
//     without touching `engine/src/chained_step_ecb.cpp`).
//   - Whole-step (`1` outer bar) vs segmented (`21` outer bars) `PreparedChain`
//     CCB comparator.
// ============================================================================

class ScalHbmSharedWindow {
public:
    ScalHbmSharedWindow() = default;
    ~ScalHbmSharedWindow() { free_window(); }

    ScalHbmSharedWindow(const ScalHbmSharedWindow&) = delete;
    ScalHbmSharedWindow& operator=(const ScalHbmSharedWindow&) = delete;

    [[nodiscard]] bool alloc(::ge::DirectScalCard& card,
                             uint64_t bytes,
                             std::string* err_msg = nullptr) {
        free_window();
        if (!card.is_open() || !card.scal_handle() || bytes == 0ULL) {
            if (err_msg) *err_msg = "ScalHbmSharedWindow: card not open or bytes == 0";
            return false;
        }
#if !defined(__unix__)
        (void)bytes;
        if (err_msg) *err_msg = "ScalHbmSharedWindow requires Linux libscal.so";
        return false;
#else
        if (!::ge::load_scal_api(api_, err_msg)) return false;
        using FnGetByName = int (*)(void*, const char*, void**);
        using FnAllocBuf  = int (*)(void*, uint64_t, void**);
        using FnBufInfo   = int (*)(void*, scal_detail::BufferInfoAbi*);

        auto fn_pool  = reinterpret_cast<FnGetByName>(api_.scal_get_pool_handle_by_name);
        auto fn_alloc = reinterpret_cast<FnAllocBuf>(api_.scal_allocate_buffer);
        auto fn_binfo = reinterpret_cast<FnBufInfo>(api_.scal_buffer_get_info);

        void* pool = nullptr;
        if (fn_pool(card.scal_handle(), "hbm_shared", &pool) != 0 || !pool) {
            if (err_msg) *err_msg = "ScalHbmSharedWindow: hbm_shared pool unavailable";
            free_window();
            return false;
        }
        const uint64_t aligned_bytes = align_up_u64(bytes, ::ge::kEcbChunkBytes);
        if (fn_alloc(pool, aligned_bytes, &scal_buf_) != 0 || !scal_buf_) {
            if (err_msg) *err_msg = "ScalHbmSharedWindow: scal_allocate_buffer failed";
            free_window();
            return false;
        }
        scal_detail::BufferInfoAbi bi{};
        if (fn_binfo(scal_buf_, &bi) != 0 || bi.device_address == 0ULL || bi.core_address == 0u) {
            if (err_msg) *err_msg = "ScalHbmSharedWindow: scal_buffer_get_info invalid";
            free_window();
            return false;
        }
        window_.hbm_base_va   = bi.device_address;
        window_.arc_core_base = bi.core_address;
        window_.window_bytes  = aligned_bytes;
        if (!window_.valid()) {
            if (err_msg) *err_msg = "ScalHbmSharedWindow: window failed ScalArcAddressWindow::valid()";
            free_window();
            return false;
        }
        return true;
#endif
    }

    void free_window() noexcept {
#if defined(__unix__)
        if (scal_buf_ && api_.scal_free_buffer) {
            using FnFreeBuf = int (*)(void*);
            (void)reinterpret_cast<FnFreeBuf>(api_.scal_free_buffer)(scal_buf_);
        }
        ::ge::unload_scal_api(api_);
#endif
        scal_buf_ = nullptr;
        window_   = ::banz::ScalArcAddressWindow{};
    }

    [[nodiscard]] bool valid() const noexcept { return scal_buf_ != nullptr && window_.valid(); }
    [[nodiscard]] const ::banz::ScalArcAddressWindow& window() const noexcept { return window_; }

private:
    ::ge::ScalApiTable api_{};
    void* scal_buf_ = nullptr;
    ::banz::ScalArcAddressWindow window_{};
};

// Builds an 8-byte-register-aligned Gaudi 2 TPC Static QMAN payload for use with
// `banz::ChainedTpcOpSpec::raw_qman_override`.
// Why needed: On Gaudi 2, `kRegTpcTensor0Base` (0xB5DC) and `kRegTpcNonTensorBase` (0xBAE4)
// are both 4 mod 8. `PACKET_WREG_BULK` requires 8-byte-aligned register offsets (bit [2] == 0);
// unaligned `WREG_BULK(0xB5DC)` shifts every tensor descriptor register down by 4 bytes.
// Splitting off the leading/trailing 32-bit word via `WREG32` matches `hw_direct_scal.cpp`.
[[nodiscard]] inline std::vector<uint8_t> build_aligned_tpc_qman_payload(
    const ::ge::TpcLaunchParams& params,
    uint32_t icache_cmd_flags = 0x0Fu,
    uint32_t sink_sob_lbw_addr = 0u) {
    std::vector<uint8_t> pkt;
    pkt.reserve(params.tensors.size() * 96u + 280u);
    for (size_t ti = 0u; ti < params.tensors.size(); ++ti) {
        const uint16_t tbase = static_cast<uint16_t>(::ge::kRegTpcTensor0Base + ti * sizeof(::ge::BlockTpcTensor));
        const auto* tw = reinterpret_cast<const uint32_t*>(&params.tensors[ti]);
        ::ge::append_qman_wreg32(pkt, tbase, tw[0], false);
        ::ge::append_qman_wreg_bulk(pkt, static_cast<uint16_t>(tbase + 4u), tw + 1, 9u, false);
        ::ge::append_qman_wreg32(pkt, static_cast<uint16_t>(tbase + 76u), tw[19], false);
    }
    if (sink_sob_lbw_addr != 0u) {
        ::ge::append_qman_wreg32(pkt, ::ge::kRegTpcSyncObjMessage, 0x80000000u, false);
        ::ge::append_qman_wreg32(pkt, ::ge::kRegTpcSyncObjAddr, sink_sob_lbw_addr, false);
    }
    const ::ge::BlockTpcNonTensorDesc ntd = ::ge::make_tpc_non_tensor_desc(
        params.kernel_text_hbm_va,
        params.srfs.empty() ? nullptr : params.srfs.data(),
        static_cast<uint32_t>(params.srfs.size()),
        params.small_vlm,
        params.wr_rate_limit_rst_token,
        params.rd_rate_limit_rst_token);
    const auto* nw = reinterpret_cast<const uint32_t*>(&ntd);
    ::ge::append_qman_wreg32(pkt, ::ge::kRegTpcNonTensorBase, nw[0], false);
    ::ge::append_qman_wreg_bulk(pkt, static_cast<uint16_t>(::ge::kRegTpcNonTensorBase + 4u), nw + 1, 26u, false);
    if (icache_cmd_flags != 0u) {
        ::ge::append_qman_wreg32(pkt, ::ge::kRegTpcCmd, icache_cmd_flags, false);
    }
    ::ge::append_qman_nop(pkt, /*eng_barrier=*/true, /*msg_barrier=*/true, /*swtc=*/true);
    return pkt;
}

// Builds a Gaudi 2 MME Static QMAN payload for `ChainedMmeOpSpec::raw_qman_override` that
// omits duplicate static `MME_CTRL_LO_CMD` so Engine ARC `WD_FENCE_AND_EXE` (`MmeWdCtxt`)
// commits the activation exactly once.
[[nodiscard]] inline std::vector<uint8_t> build_wd_mme_qman_payload(
    const std::array<uint32_t, ::ge::kGaudi2MmeDescDwords>& patched_dw) {
    std::vector<uint8_t> pkt;
    pkt.reserve(768u);
    ::ge::append_qman_wreg_bulk(pkt, ::ge::kRegMmeBaseAddrCout1Lo, patched_dw.data(), 1u, false);
    ::ge::append_qman_wreg_bulk(pkt, static_cast<uint16_t>(::ge::kRegMmeBaseAddrCout1Lo + 0x08u), patched_dw.data() + 2u, 3u, false);
    ::ge::append_qman_wreg_bulk(pkt, static_cast<uint16_t>(::ge::kRegMmeBaseAddrCout1Lo + 0x20u), patched_dw.data() + 8u, 87u, false);
    ::ge::append_qman_nop(pkt, /*eng_barrier=*/true, /*msg_barrier=*/true, /*swtc=*/true);
    return pkt;
}

// Safely patches the first `ALLOC_BARRIER_V2::target_value` inside a CCB built by
// `ChainedStepBuilder` to add `force_order_inc` (e.g. +1 when SCAL completion group
// has `force_order == true`). Walks commands strictly by opcode and alignment.
[[nodiscard]] inline bool patch_ccb_alloc_barrier_target(
    std::vector<uint8_t>& ccb_bytes,
    uint16_t expected_old_target,
    uint16_t new_target,
    uint32_t* out_patched = nullptr) noexcept {
    if (out_patched) *out_patched = 0u;
    if (new_target == 0u || new_target > 0x3FFFu) return false;
    size_t pos = 0u;
    uint32_t patched = 0u;
    while (pos + 4u <= ccb_bytes.size()) {
        uint32_t w0 = 0u;
        std::memcpy(&w0, ccb_bytes.data() + pos, sizeof(w0));
        const uint32_t opcode = w0 & 0x1Fu;
        if (opcode == ::ge::kOpNop) {
            ::ge::SchedCmdNop np{};
            std::memcpy(&np, &w0, sizeof(np));
            const size_t step = 4u + static_cast<size_t>(np.padding_count) * 4u;
            if (step == 0u || pos + step > ccb_bytes.size()) return false;
            pos += step;
        } else if (opcode == ::ge::kOpUpdateRecipeBaseV2) {
            if (pos + sizeof(::ge::SchedCmdUpdateRecipeBaseV2Hdr) > ccb_bytes.size()) return false;
            ::ge::SchedCmdUpdateRecipeBaseV2Hdr hdr{};
            std::memcpy(&hdr, ccb_bytes.data() + pos, sizeof(hdr));
            const size_t step = sizeof(hdr) + static_cast<size_t>(hdr.num_recipe_addrs) * 8u;
            if (pos + step > ccb_bytes.size()) return false;
            pos += step;
        } else if (opcode == ::ge::kOpAllocBarrierV2) {
            if (pos + sizeof(::ge::SchedCmdAllocBarrierV2) > ccb_bytes.size()) return false;
            ::ge::SchedCmdAllocBarrierV2 ab{};
            std::memcpy(&ab, ccb_bytes.data() + pos, sizeof(ab));
            if (expected_old_target != 0u && ab.target_value != expected_old_target) {
                return false;
            }
            ab.target_value = new_target & 0x3FFFu;
            std::memcpy(ccb_bytes.data() + pos, &ab, sizeof(ab));
            ++patched;
            pos += sizeof(ab);
        } else if (opcode == ::ge::kOpDispatchComputeEcbListV3) {
            if (pos + sizeof(::ge::SchedCmdDispatchComputeEcbV3) > ccb_bytes.size()) return false;
            pos += sizeof(::ge::SchedCmdDispatchComputeEcbV3);
        } else if (opcode == ::ge::kOpDispatchBarrier) {
            if (pos + sizeof(::ge::SchedCmdDispatchBarrier) > ccb_bytes.size()) return false;
            pos += sizeof(::ge::SchedCmdDispatchBarrier);
        } else if (opcode == ::ge::kOpLbwWrite) {
            if (pos + sizeof(::ge::SchedCmdLbwWrite) > ccb_bytes.size()) return false;
            pos += sizeof(::ge::SchedCmdLbwWrite);
        } else if (opcode == ::ge::kOpFenceWait) {
            pos += sizeof(::ge::SchedCmdFenceWait);
        } else {
            return false;
        }
    }
    if (out_patched) *out_patched = patched;
    return patched > 0u;
}

// Re-encodes an outer single-doorbell CCB directly from a finalized `ChainedStepImage`
// targeting `card.compute_cg_index()` with exact `force_order_inc` and engine groups.
[[nodiscard]] inline bool build_live_ccb_from_chained_image(
    const ::banz::ChainedStepImage& img,
    uint8_t cg_index,
    uint16_t barrier_target,
    uint32_t cmd_align,
    bool include_recipe_base,
    std::vector<uint8_t>& out_ccb,
    std::string* err_msg = nullptr) {
    if (!img.valid() || img.active_engine_groups.empty()) {
        if (err_msg) *err_msg = "Invalid ChainedStepImage";
        return false;
    }
    ::ge::CommandStreamBuilder ccb;
    ccb.set_command_alignment(cmd_align);
    if (include_recipe_base) {
        ccb.emit_update_recipe_base0(img.recipe_base_dev_va,
                                     img.active_engine_groups.data(),
                                     static_cast<uint8_t>(img.active_engine_groups.size()));
    }
    ccb.emit_alloc_barrier_v2(cg_index,
                              barrier_target,
                              img.active_engine_groups.data(),
                              static_cast<uint8_t>(img.active_engine_groups.size()),
                              img.allocate_so_set,
                              img.release_so_set,
                              img.watch_dog_sig_value,
                              img.b2b_exec_with_no_fence);
    for (uint8_t g : img.active_engine_groups) {
        const uint8_t sl = (g == ::ge::kScalGroupMme) ? 0u : ((g == ::ge::kScalGroupTpc) ? 1u : 2u);
        const auto& gs = img.groups[sl];
        if (!gs.active) continue;
        ccb.emit_dispatch_ecb_v3(gs.engine_group_type,
                                 gs.dyn_core_addr,
                                 gs.static_offset_chunks,
                                 gs.single_static_chunk,
                                 gs.single_dynamic_chunk,
                                 gs.static_eng_offset_chunks);
    }
    ccb.emit_dispatch_barrier(img.active_engine_groups.data(),
                              static_cast<uint8_t>(img.active_engine_groups.size()));
    ccb.pad_to_256();
    if (ccb.has_error()) {
        if (err_msg) *err_msg = "CommandStreamBuilder overflow";
        return false;
    }
    out_ccb = ccb.bytes();
    return true;
}

struct N2OrdinalGuardResult {
    bool exact_finalize_ok       = false;
    bool exact_integrity_ok      = false;
    bool exact_dag_ok            = false;
    bool under_thresh_rejected   = false;
    bool missing_bit_rejected    = false;
    uint32_t expected_tpc_thresh = 0u;
    std::string under_thresh_err;
};

// Verifies the internal N-2 producer-ordinal wait contract in `ChainedStepBuilder`:
//   - Case A (positive): 2 TPC producers (`sig_inc=4`, 24 TPCs -> ordinal 3 then 6 units of 32)
//     followed by an MME consumer waiting on `thresh=6` -> PASS finalize + integrity + DAG.
//   - Case B (negative): same 2 TPC producers, MME consumer waiting on `thresh=3` (< 6) ->
//     MUST fail closed with under-threshold N-2 rejection!
//   - Case C (negative): MME consumer with `wait_vsob_bitmap=0` -> MUST fail closed!
[[nodiscard]] inline N2OrdinalGuardResult verify_n2_producer_ordinal_guard(
    const ::banz::ScalArcAddressWindow& win,
    uint64_t dummy_text_va = 0x1001000010000000ULL,
    uint64_t dummy_buf_va  = 0x1001000020000000ULL) {
    N2OrdinalGuardResult res{};
    auto run_case = [&](uint16_t mme_wait_tpc_thresh, bool set_wait_bit,
                        ::banz::ChainedStepImage& img, std::string& err) -> bool {
        ::banz::ChainedStepBuildConfig cfg{};
        cfg.bind_scal_window(win.hbm_base_va, win.arc_core_base, win.window_bytes, 0ULL);
        cfg.kernel_epoch    = 1ULL;
        cfg.recipe_base_gen = 1ULL;
        cfg.tpc_completions = 24u;
        cfg.mme_completions = 4u;
        cfg.model_tag       = "n2_guard_probe";

        ::banz::ChainedStepBuilder b(cfg);
        ::banz::ChainedTpcOpSpec t0{};
        t0.layer_idx        = 0;
        t0.kernel_text_va   = dummy_text_va;
        t0.kernel_code_hash = 0x1111222233334444ULL;
        t0.sig_inc_value    = 4u; // 24 * 4 = 96 = 3 * 32
        t0.tensors.push_back(make_tpc_tensor_1d(dummy_buf_va, ::ge::kTpcDtBf16, 128u));
        const auto id0 = b.add_tpc_op(t0);
        if (!id0) { err = b.last_error(); return false; }

        ::banz::ChainedTpcOpSpec t1 = t0;
        t1.layer_idx = 1;
        t1.deps      = {*id0};
        const auto id1 = b.add_tpc_op(t1);
        if (!id1) { err = b.last_error(); return false; }

        ::banz::ChainedMmeOpSpec m0{};
        m0.layer_idx  = 1;
        m0.addr_a     = dummy_buf_va;
        m0.addr_b     = dummy_buf_va + 4096ULL;
        m0.addr_cout0 = dummy_buf_va + 8192ULL;
        m0.deps       = {*id1};
        if (set_wait_bit) {
            m0.wait_vsob_bitmap     = ::ge::kVirtSobBitTpc;
            m0.wait_vsob_ids.tpc_raw = ::ge::pack_tpc_virt_sob(/*sob_offset=*/0u, mme_wait_tpc_thresh);
        }
        const auto id2 = b.add_mme_op(m0);
        if (!id2) { err = b.last_error(); return false; }
        return b.finalize(img, &err);
    };

    res.expected_tpc_thresh = 6u; // 2 * (24 * 4 / 32) = 6
    {
        ::banz::ChainedStepImage img{};
        std::string err;
        res.exact_finalize_ok = run_case(6u, true, img, err);
        if (res.exact_finalize_ok) {
            res.exact_integrity_ok = ::banz::verify_ecb_image_integrity(img, &err);
            const auto dag = ::banz::verify_dual_stream_dag(img);
            res.exact_dag_ok = dag.valid && dag.acyclic &&
                               dag.unsynced_cross_engine_edges == 0u &&
                               dag.under_threshold_cross_engine_edges == 0u;
        }
    }
    {
        ::banz::ChainedStepImage img{};
        std::string err;
        const bool ok = run_case(3u, true, img, err);
        res.under_thresh_rejected = (!ok && err.find("Under-threshold") != std::string::npos);
        res.under_thresh_err = err;
    }
    {
        ::banz::ChainedStepImage img{};
        std::string err;
        const bool ok = run_case(0u, false, img, err);
        res.missing_bit_rejected = !ok;
    }
    return res;
}

// Packs `num_segments` pre-built `ge::PreparedChain` segments into ONE CCB with
// `num_segments` outer `ALLOC_BARRIER_V2 / DISPATCH_BARRIER` pairs (e.g. 21 outer bars
// vs 1 outer bar for direct apples-to-apples whole-step overhead benchmarking!).
[[nodiscard]] inline bool encode_segmented_pchain_ccb(
    const ::ge::DirectScalCard& card,
    std::span<const ::ge::PreparedChain> segments,
    bool use_two_group_barrier,
    std::vector<uint8_t>& out_ccb,
    uint32_t& out_outer_barriers,
    std::string* err_msg = nullptr) {
    out_ccb.clear();
    out_outer_barriers = 0u;
    if (segments.empty()) {
        if (err_msg) *err_msg = "encode_segmented_pchain_ccb: empty segments";
        return false;
    }
    static constexpr uint8_t kAll[4] = {
        ::ge::kScalGroupMme, ::ge::kScalGroupTpc, ::ge::kScalGroupEdma, ::ge::kScalGroupRtr
    };
    static constexpr uint8_t kTwo[2] = {::ge::kScalGroupMme, ::ge::kScalGroupTpc};

    const uint8_t* grps = use_two_group_barrier ? kTwo : kAll;
    const uint8_t ngrps = use_two_group_barrier ? 2u : 4u;
    const uint16_t target = use_two_group_barrier
                                ? static_cast<uint16_t>(card.mme_completions() + card.tpc_completions() +
                                                        (card.compute_force_order() ? card.compute_force_order_inc() : 0u))
                                : card.compute_barrier_target_all();

    ::ge::CommandStreamBuilder ccb;
    ccb.set_command_alignment(card.compute_cmd_align());
    uint64_t lb_tpc = 0ULL;
    uint64_t lb_mme = 0ULL;
    for (const auto& ch : segments) {
        if (!ch.valid() || !ch.in_chain_sob_reset) {
            if (err_msg) *err_msg = "encode_segmented_pchain_ccb: invalid segment or in_chain_sob_reset==false";
            return false;
        }
        ccb.emit_alloc_barrier_v2(static_cast<uint8_t>(card.compute_cg_index()),
                                  target, grps, ngrps, true, true, 1u, false);
        if (ch.has_tpc()) {
            if (lb_tpc != ch.tpc_exec_dev_va) {
                const uint8_t g = ::ge::kScalGroupTpc;
                ccb.emit_update_recipe_base0(ch.tpc_exec_dev_va, &g, 1u);
                lb_tpc = ch.tpc_exec_dev_va;
            }
            ccb.emit_dispatch_ecb_v3(::ge::kScalGroupTpc, ch.tpc_dyn_core_addr,
                                     ch.tpc_stat_chunks, ch.tpc_single_static, true,
                                     ch.tpc_eng_off_chunks);
        }
        if (ch.has_mme()) {
            if (lb_mme != ch.mme_exec_dev_va) {
                const uint8_t g = ::ge::kScalGroupMme;
                ccb.emit_update_recipe_base0(ch.mme_exec_dev_va, &g, 1u);
                lb_mme = ch.mme_exec_dev_va;
            }
            ccb.emit_dispatch_ecb_v3(::ge::kScalGroupMme, ch.mme_dyn_core_addr,
                                     ch.mme_stat_chunks, ch.mme_single_static, true,
                                     ch.mme_eng_off_chunks);
        }
        ccb.emit_dispatch_barrier(grps, ngrps);
        ++out_outer_barriers;
    }
    ccb.pad_to_256();
    if (ccb.has_error()) {
        if (err_msg) *err_msg = "encode_segmented_pchain_ccb: CCB overflow";
        return false;
    }
    out_ccb = ccb.bytes();
    return true;
}

// ============================================================================
// Built-In Zero-Device CPU Self-Test Covering All 4 Levers (`--selftest`)
// ============================================================================

struct SelftestSummary {
    uint32_t passed = 0u;
    uint32_t failed = 0u;
    std::string first_error;

    [[nodiscard]] bool ok() const noexcept { return failed == 0u && passed > 0u; }
};

[[nodiscard]] inline SelftestSummary run_cpu_selftest(bool verbose = true) {
    SelftestSummary sum{};
    auto check = [&](bool cond, const char* name) {
        if (cond) {
            ++sum.passed;
            if (verbose) std::printf("[SELFTEST PASS] %s\n", name);
        } else {
            ++sum.failed;
            if (sum.first_error.empty()) sum.first_error = name;
            std::fprintf(stderr, "[SELFTEST FAIL] %s\n", name);
        }
    };

    // 0. SpeedLevers toggle mapping
    {
        ::banz::SpeedLevers lv{};
        lv.batched_drafter_oncard    = true;
        lv.dflash2_early_tap_overlap = true;
        lv.two_lane_directwave       = false;
        lv.sram_hot_expert_pin       = true;
        lv.chained_step_ecb          = true;
        const auto cfg = DirectWaveSpecConfig::from_speed_levers(lv);
        check(cfg.batched_drafter_oncard && cfg.dflash2_early_tap_overlap &&
              !cfg.two_lane_directwave && cfg.sram_hot_expert_pin && cfg.chained_step_ecb,
              "toggle_config_from_speed_levers");
    }

    // 1A. verify_mtp_step_cpu_ring: reject-at-0, partial, EOS, all-accept K=16 (17 toks), reserved[8]
    {
        ::banz::MtpState s0{};
        s0.kv_write_pos_prev = 10;
        s0.kv_write_pos_next = 10;
        s0.step_seq_id       = 0;
        for (int r = 0; r < 8; ++r) s0.reserved[r] = 0x51A70000 + r;

        std::array<int32_t, 17> tgt{};
        std::array<int32_t, 16> drf{};
        for (int i = 0; i < 16; ++i) { tgt[static_cast<size_t>(i)] = 100 + i; drf[static_cast<size_t>(i)] = 100 + i; }
        tgt[16] = 999;

        // Reject at 0
        drf[0] = 777;
        ::banz::MtpVerifyCpuParams p{};
        p.target_argmax_ids = tgt.data();
        p.draft_token_ids   = drf.data();
        p.num_draft_k       = 8;
        p.max_seq_len       = 100;
        ::banz::MtpState s1{};
        int32_t next_tok = -1;
        check(verify_mtp_step_cpu_ring(p, s0, s1, nullptr, &next_tok) &&
              s1.accepted_count == 1 && s1.bonus_token_id == 100 && next_tok == 100 &&
              s1.last_accepted_idx == 0 && s1.kv_write_pos_prev == 10 && s1.kv_write_pos_next == 11 &&
              s1.step_seq_id == 1 && s1.accepted_tokens[0] == 100 && s1.accepted_tokens[1] == -1 &&
              s1.reserved[7] == 0x51A70007,
              "mtp_ring_reject_at_0_and_reserved_carry");

        // All-accept K=16 chained from s1 -> s2 (17 tokens extracted!)
        drf[0] = 100;
        p.num_draft_k = 16;
        std::vector<uint16_t> hid(17u * 256u, 0x3C00u);
        for (size_t j = 0u; j < 256u; ++j) hid[16u * 256u + j] = static_cast<uint16_t>(0x4000u + (j & 0x3Fu));
        std::vector<uint16_t> sel(256u, kBf16QuietNan);
        p.hidden_states_bf16 = hid.data();
        p.hidden_dim = 256;
        ::banz::MtpState s2{};
        check(verify_mtp_step_cpu_ring(p, s1, s2, sel.data(), &next_tok) &&
              s2.accepted_count == 17 && s2.bonus_token_id == 999 && next_tok == 999 &&
              s2.last_accepted_idx == 16 && s2.kv_write_pos_prev == 11 && s2.kv_write_pos_next == 28 &&
              s2.step_seq_id == 2 && s2.reserved[0] == 0x51A70000 &&
              sel[0] == 0x4000u && sel[63] == 0x403Fu,
              "mtp_ring_all_accept_k16_chained_hidden_gather");

        std::vector<int32_t> extracted;
        (void)::banz::extract_accepted_tokens(s2, extracted);
        check(extracted.size() == 17u && extracted[0] == 100 && extracted[15] == 115 && extracted[16] == 999,
              "mtp_ring_extract_17_tokens");

        // EOS mid-draft truncation + max_seq_len clamp
        p.eos_token_id = 103;
        p.max_seq_len  = 30;
        ::banz::MtpState s3{};
        check(verify_mtp_step_cpu_ring(p, s2, s3) &&
              s3.accepted_count == 4 && s3.bonus_token_id == 103 &&
              s3.eos_hit_flag == 1 && s3.kv_write_pos_prev == 28 && s3.kv_write_pos_next == 30,
              "mtp_ring_eos_mid_draft_and_kv_clamp");
    }

    // 1B. make_mtp_verify_tpc_params fail-closed guards & valid 24-TPC grid
    {
        MtpVerifySeqDeviceBindings dev{
            0x1001000000100000ULL, 0x1001000000101000ULL, 0x1001000000110000ULL,
            0x1001000000120000ULL, 0x1001000000120080ULL, 0x1001000000130000ULL,
            0x1001000000140000ULL
        };
        MtpVerifyLaunchConfig cfg{8, 4096, 154820, 154827, 4096};
        ::ge::TpcLaunchParams lp{};
        std::string err;
        check(make_mtp_verify_tpc_params(0x1001000000010000ULL, 0xABCDULL, false, dev, cfg, lp, &err) &&
              lp.tensors.size() == 7u && lp.srfs.size() == 5u &&
              lp.grid_size[0] == 32u && lp.box_size[0] == 2u,
              "mtp_verify_tpc_params_valid_h4096");

        dev.prev_state_va += 4ULL; // Misaligned!
        check(!make_mtp_verify_tpc_params(0x1001000000010000ULL, 0xABCDULL, false, dev, cfg, lp, &err),
              "mtp_verify_tpc_params_reject_unaligned_state");
    }

    // 1C. BatchedDrafterBlock pack/unpack + NaN guard + CoW rollback bank (B=4, K=8)
    {
        constexpr uint32_t B = 4u, K = 8u, H = 128u;
        std::array<uint32_t, B> sids{0u, 1u, 2u, 3u};
        std::array<std::vector<int32_t>, B> tgts, drfs;
        std::array<std::vector<uint16_t>, B> hids;
        std::array<const int32_t*, B> pt{}, pd{};
        std::array<const uint16_t*, B> ph{};
        for (uint32_t b = 0u; b < B; ++b) {
            tgts[b].resize(K + 1u);
            drfs[b].resize(K);
            hids[b].assign((K + 1u) * H, 0x3F80u);
            for (uint32_t i = 0u; i <= K; ++i) tgts[b][i] = static_cast<int32_t>(1000u * b + i);
            for (uint32_t i = 0u; i < K; ++i)  drfs[b][i] = static_cast<int32_t>(1000u * b + i);
            pt[b] = tgts[b].data();
            pd[b] = drfs[b].data();
            ph[b] = hids[b].data();
        }
        drfs[0][0] = -99; // seq 0 reject-at-0 -> acc=1
        drfs[1][3] = -99; // seq 1 mismatch at 3 -> acc=4
        // seq 2 all-accept -> acc=9
        hids[3][5] = kBf16QuietNan; // Inject NaN into seq 3

        BatchedDrafterBlock blk;
        std::string err;
        check(!blk.pack(B, K, H, sids.data(), pt.data(), pd.data(), ph.data(), false, true, &err),
              "batched_drafter_nan_reject");
        check(blk.pack(B, K, H, sids.data(), pt.data(), pd.data(), ph.data(), true, true, &err) &&
              blk.sanitized_nan_count == 1u &&
              count_bf16_nan_inf(blk.packed_hidden_bf16.data(), blk.packed_hidden_bf16.size()) == 0u,
              "batched_drafter_nan_sanitize");

        std::array<::banz::MtpState, B> states{};
        for (uint32_t b = 0u; b < B; ++b) {
            ::banz::MtpVerifyCpuParams vp{};
            vp.target_argmax_ids = blk.packed_target_ids.data() + b * (K + 1u);
            vp.draft_token_ids   = blk.packed_draft_ids.data() + b * K;
            vp.num_draft_k       = static_cast<int32_t>(K);
            (void)verify_mtp_step_cpu_ring(vp, states[b], states[b]);
        }
        std::vector<BatchedDrafterBlock::SeqUnpackResult> unpacked;
        check(blk.unpack(states, unpacked, &err) && unpacked.size() == B &&
              unpacked[0].accepted_count == 1 && unpacked[1].accepted_count == 4 &&
              unpacked[2].accepted_count == 9 && unpacked[3].accepted_count == 9,
              "batched_drafter_unpack_b4_k8");

        BatchedCowRollbackBank cow;
        check(cow.init_synthetic(8u, 16u, 4096ULL, 1024ULL, true), "cow_rollback_init");
        std::vector<::banz::HybridVerifySlotPlan> plans;
        const uint32_t pre0 = cow.bank().canonical_slot(0u);
        check(cow.begin_batch(sids, K, plans) && plans.size() == B, "cow_rollback_begin_batch");
        cow.rollback_batch(sids);
        check(cow.bank().canonical_slot(0u) == pre0 && cow.total_rollbacks() == B,
              "cow_rollback_abort_preserves_canonical");
        check(cow.begin_batch(sids, K, plans) && cow.commit_batch_from_mtp(sids, states) &&
              cow.bank().total_state_copies() == 0ULL &&
              cow.bank().canonical_slot(0u) == plans[0].draft_slots[0] &&
              cow.bank().canonical_slot(2u) == plans[2].draft_slots[8],
              "cow_rollback_o1_commit_zero_copy");
    }

    // 2. dflash2_early_tap_overlap + intra-chain MME||TPC overlap planner
    {
        const auto q4 = EarlyTapCapturePlan::qwen4_35b_a3b();
        const auto g5 = EarlyTapCapturePlan::glm53_flash(-1);
        check(q4.valid() && q4.is_tap_layer(20u) && q4.tap_slot_for_layer(36u) == 4 &&
              q4.overlap_tail_layers() == 4u && q4.total_tap_buffer_bytes(8u) == 8ULL * 5u * 2048u * 2u,
              "early_tap_qwen4_preset");
        check(g5.valid() && g5.tap_layers[0] == 4u && g5.tap_layers[4] == 41u &&
              g5.overlap_tail_layers() == 4u && g5.row_stride_bytes() == 5ULL * 4096u * 2u,
              "early_tap_glm53_preset_offset");

        std::vector<StageOpPair> tgt(4u), drf(5u);
        ::ge::ChainOpSpec dummy_mme{};
        dummy_mme.engine_group = ::ge::kScalGroupMme;
        ::ge::ChainOpSpec dummy_tpc{};
        dummy_tpc.engine_group = ::ge::kScalGroupTpc;
        for (auto& s : tgt) { s.mme_op = dummy_mme; s.tpc_op = dummy_tpc; }
        for (auto& s : drf) { s.mme_op = dummy_mme; s.tpc_op = dummy_tpc; }
        std::vector<::ge::ChainOpSpec> ops;
        IntraChainOverlapStats ost{};
        check(build_intra_chain_overlap_ops(tgt, drf, ops, &ost) &&
              ost.target_ops == 8u && ost.drafter_ops == 10u && ost.paired_slots == 8u &&
              ops.size() == 18u,
              "intra_chain_mme_tpc_overlap_schedule");
    }

    // 3. sram_hot_expert_pin: 64 KiB bottom guard, EMA tracker, va_for_expert hit/miss, route split
    {
        std::string err;
        SramHotExpertCache bad_cache;
        auto bad_cfg = SramHotExpertConfig::qwen4_1_5mib();
        bad_cfg.reserved_bottom_bytes = 4096ULL; // Violates 64 KiB bottom guard!
        check(!bad_cache.init(bad_cfg, &err), "sram_hot_expert_reject_bottom_guard_violation");

        SramHotExpertCache cache;
        auto cfg = SramHotExpertConfig::qwen4_1_5mib(
            ::ge::kGaudi2SramBaseAddr, ::ge::kSramTotalBytes, 12ULL * 1024ULL * 1024ULL + 16384ULL, 65536ULL);
        check(cache.init(cfg, &err) && cache.max_slots() == 8u &&
              cache.sram_usable_base() >= ::ge::kGaudi2SramBaseAddr + kSramMinBottomGuardBytes,
              "sram_hot_expert_init_qwen4_8_slots");

        constexpr uint64_t kHbmW = 0x1002000000000000ULL;
        constexpr uint64_t kHbmS = 0x1002100000000000ULL;
        check(cache.register_layer_hbm(0u, 256u, kHbmW, kHbmS), "sram_hot_expert_register_layer");
        const int32_t hot_routes[12] = {7, 7, 7, 42, 42, 3, 3, 99, 7, 42, 12, 5};
        cache.record_routes(0u, hot_routes, 12u);
        cache.decay_ema();
        const int32_t hot_routes2[4] = {7, 42, 7, 3};
        cache.record_routes(0u, hot_routes2, 4u);

        const auto copies = cache.pin_top_hot_from_tracker(4u);
        check(copies.size() == 4u && cache.pinned_count() == 4u &&
              cache.is_pinned(0u, 7u) && cache.is_pinned(0u, 42u) && cache.is_pinned(0u, 3u) &&
              !cache.is_pinned(0u, 200u),
              "sram_hot_expert_ema_pin_top4");

        const uint64_t va_hit  = cache.va_for_expert(0u, 7u);
        const uint64_t va_miss = cache.va_for_expert(0u, 200u);
        check(va_hit >= cache.sram_usable_base() && va_hit < cache.sram_end_va() &&
              va_miss == kHbmW + 200ULL * cfg.expert_weight_bytes &&
              cache.hit_count() == 1ULL && cache.lookup_count() == 2ULL,
              "sram_hot_expert_va_hit_sram_miss_hbm_zero_copy");

        const int32_t re[4] = {7, 200, 42, 201};
        const int32_t rt[4] = {0, 0, 1, 1};
        const float   rw[4] = {0.6f, 0.4f, 0.7f, 0.3f};
        RoutePartition rp{};
        cache.partition_routes_hit_miss(0u, re, rt, rw, 4u, rp);
        check(rp.hit_sram_slots.size() == 2u && rp.miss_hbm_exps.size() == 2u &&
              std::fabs(rp.hit_fraction() - 0.5) < 1e-9,
              "sram_hot_expert_partition_50pct");
    }

    // 4. chained_step_ecb N-2 producer-ordinal wait guard + CCB force_order patch
    {
        ::banz::ScalArcAddressWindow win{
            0x1001000000000000ULL, 0x00200000u, 16ULL * 1024ULL * 1024ULL
        };
        const auto n2 = verify_n2_producer_ordinal_guard(win);
        check(n2.exact_finalize_ok && n2.exact_integrity_ok && n2.exact_dag_ok &&
              n2.under_thresh_rejected && n2.missing_bit_rejected,
              "chained_step_ecb_n2_ordinal_guard");

        ::ge::CommandStreamBuilder ccb;
        ccb.set_command_alignment(256u);
        const uint8_t grps[2] = {::ge::kScalGroupMme, ::ge::kScalGroupTpc};
        ccb.emit_update_recipe_base0(win.hbm_base_va, grps, 2u);
        ccb.emit_alloc_barrier_v2(0u, 28u, grps, 2u, true, true, 1u, false);
        ccb.emit_dispatch_barrier(grps, 2u);
        ccb.pad_to_256();
        auto bytes = ccb.bytes();
        uint32_t patched = 0u;
        check(patch_ccb_alloc_barrier_target(bytes, 28u, 29u, &patched) && patched == 1u,
              "chained_step_ecb_force_order_target_patch");

        ::ge::TpcLaunchParams tlp{};
        tlp.kernel_text_hbm_va = 0x1001000000010000ULL;
        tlp.tensors.push_back(make_tpc_tensor_1d(0x1001000000020000ULL, ::ge::kTpcDtBf16, 128u));
        tlp.srfs = {1u, 2u};
        const auto aligned_pkt = build_aligned_tpc_qman_payload(tlp, 0x0Fu, 0u);
        std::vector<::banz::QmanStaticChunk> qchunks;
        std::string qerr;
        check(::banz::split_qman_static_payload(aligned_pkt.data(), aligned_pkt.size(), qchunks, &qerr) &&
              qchunks.size() == 1u,
              "chained_step_ecb_aligned_tpc_qman_payload");
    }

    return sum;
}

} // namespace banz::spec
