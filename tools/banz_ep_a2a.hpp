// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: Clean-Room Reusable Expert Parallelism (EP2/EP4/EP8) All-to-All
// Dispatcher + Split-Half MME + Overlapped FastArShm / RoCE AllReduce Helper.
//
// Zero PyTorch, zero Synapse runtime, zero third-party GPL/AGPL code.
// Contains:
//   1. Gaudi 2 IEEE FP8_143 (bias=7, exp=0..14, max finite 240.0, RNE) + FP32 per-row
//      scale packing/unpacking (~2.0x smaller All-to-All activation payload than BF16).
//   2. `EpAllToAllDispatcher`: EP2 / EP4 / EP8 routed token partition, dispatch, local
//      full-width expert execution callback (e.g. 2048-inter on GLM-5.3 = 4x wider MME
//      tiles than TP4), and canonical FP32-accumulated RNE weighted combine with
//      bit-exact parity against TP reference (in BF16 mode) and bounded quantization
//      accuracy (in FP8_143 + FP32 scale mode). Handles skewed routing (all tokens -> 1
//      rank) and completely empty ranks without deadlock or out-of-bounds access.
//   3. `SplitHalfMmeArExecutor`: Micro-pipelined half-GEMM (`cols [0..N/2)` and
//      `[N/2..N)` into two contiguous HBM buffers) overlapped with `pdma_rx` D2H,
//      canonical AVX-512 `FastArShmReducer` slice reduction, and `pdma_tx` H2D (or
//      direct RoCE RDMA hook).

#pragma once

#include "banz/contracts.hpp"
#include "banz/direct_roce_nic.hpp"
#include "banz/fast_ar_shm.hpp"
#include "banz/hw_direct_scal.hpp"
#include "banz/scal_packets.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

namespace banz::ep {

// ============================================================================
// Gaudi 2 IEEE FP8_143 Codec (bias=7, exp=0..14, max finite = 240.0, RNE)
// ============================================================================

inline constexpr float kG2Fp8143MaxFinite = 240.0f;

inline uint8_t f32_to_g2_fp8_143(float f) noexcept {
    uint32_t u = 0u;
    std::memcpy(&u, &f, sizeof(u));
    const uint8_t sign = static_cast<uint8_t>((u >> 24) & 0x80u);
    const uint32_t mag = u & 0x7FFFFFFFu;
    if (mag > 0x7F800000u) return 0u; // NaN -> 0
    float af = 0.0f;
    std::memcpy(&af, &mag, sizeof(af));
    if (af >= kG2Fp8143MaxFinite) return static_cast<uint8_t>(sign | 0x77u); // e=14, m=7 => 240.0
    if (af < 0.0009765625f) return sign; // < 2^-10 (half of min subnormal 2^-9)

    const int exp_u = static_cast<int>((mag >> 23) & 0xFFu) - 127;
    const int e8 = exp_u + 7;
    if (e8 >= 1) {
        uint32_t mant = (mag >> 20) & 0x7u;
        const uint32_t rem = mag & 0xFFFFFu;
        if (rem > 0x80000u || (rem == 0x80000u && (mant & 1u))) {
            ++mant;
            if (mant == 8u) {
                mant = 0u;
                const int ne = e8 + 1;
                if (ne >= 15) return static_cast<uint8_t>(sign | 0x77u);
                return static_cast<uint8_t>(sign | (static_cast<uint32_t>(ne) << 3));
            }
        }
        return static_cast<uint8_t>(sign | (static_cast<uint32_t>(e8) << 3) | mant);
    }
    // Subnormal: value = m * 2^-9, round-to-nearest-even in [0..8]
    const float scaled = af * 512.0f;
    const uint32_t q = static_cast<uint32_t>(std::nearbyint(scaled));
    if (q >= 8u) return static_cast<uint8_t>(sign | 0x08u); // e=1, m=0
    return static_cast<uint8_t>(sign | q);
}

inline float g2_fp8_143_to_f32(uint8_t b) noexcept {
    const float sign = ((b & 0x80u) != 0u) ? -1.0f : 1.0f;
    const uint32_t exp = (b >> 3) & 0xFu;
    const uint32_t mant = b & 0x7u;
    if (exp == 0u) {
        return sign * (static_cast<float>(mant) * (1.0f / 512.0f));
    }
    if (exp == 15u) {
        return 0.0f; // IEEE FP8_143 inf/nan sentinel clamped to 0 for activation decode
    }
    const float val = std::ldexp(1.0f + static_cast<float>(mant) * 0.125f,
                                 static_cast<int>(exp) - 7);
    return sign * val;
}

inline std::array<float, 256> build_g2_fp8_143_lut() noexcept {
    std::array<float, 256> lut{};
    for (uint32_t i = 0u; i < 256u; ++i) {
        lut[i] = g2_fp8_143_to_f32(static_cast<uint8_t>(i));
    }
    return lut;
}

// Quantizes one BF16 row [hidden_dim] -> Gaudi 2 FP8_143 [hidden_dim] + FP32 scale.
inline float pack_bf16_row_to_fp8_143(const uint16_t* src_bf16,
                                      uint32_t hidden_dim,
                                      uint8_t* dst_fp8) noexcept {
    float amax = 0.0f;
    for (uint32_t j = 0u; j < hidden_dim; ++j) {
        const float v = std::fabs(ge::FastArShmReducer::bf16_to_f32(src_bf16[j]));
        if (v > amax) amax = v;
    }
    if (amax == 0.0f) {
        std::memset(dst_fp8, 0, hidden_dim);
        return 1.0f;
    }
    const float scale = amax / kG2Fp8143MaxFinite;
    const float inv_scale = kG2Fp8143MaxFinite / amax;
    for (uint32_t j = 0u; j < hidden_dim; ++j) {
        const float v = ge::FastArShmReducer::bf16_to_f32(src_bf16[j]) * inv_scale;
        dst_fp8[j] = f32_to_g2_fp8_143(v);
    }
    return scale;
}

inline void unpack_fp8_143_row_to_bf16(const uint8_t* src_fp8,
                                       float scale,
                                       uint32_t hidden_dim,
                                       uint16_t* dst_bf16,
                                       const std::array<float, 256>& lut) noexcept {
    for (uint32_t j = 0u; j < hidden_dim; ++j) {
        dst_bf16[j] = ge::FastArShmReducer::f32_to_bf16_rne(lut[src_fp8[j]] * scale);
    }
}

// ============================================================================
// Expert Parallelism (EP2 / EP4 / EP8) All-to-All Dispatcher & Combine
// ============================================================================

enum class EpPayloadFormat : uint8_t {
    Bf16Exact            = 0u, // 2 * H bytes/row (bit-exact vs TP reference)
    Fp8_143WithF32Scale  = 1u, // 1 * H + 4 bytes/row (~2.0x smaller wire payload!)
};

// One routed (token, expert, gating weight) assignment produced by the MoE router.
struct RoutedAssignment {
    uint32_t tok_idx  = 0u; // Local token index in [0, num_local_tokens)
    uint16_t slot_k   = 0u; // Router top-k slot index in [0, top_k) for canonical combine order
    uint16_t exp_id   = 0u; // Global expert ID in [0, num_experts)
    float    weight   = 0.0f;
};

// Fixed 16-byte per-assignment wire record carried alongside activation rows.
struct EpWireMeta {
    uint32_t tok_idx   = 0u;
    uint16_t slot_k    = 0u;
    uint16_t local_exp = 0u;
    uint16_t src_rank  = 0u;
    uint16_t reserved  = 0u;
    float    weight    = 0.0f;
};
static_assert(sizeof(EpWireMeta) == 16, "EpWireMeta must be 16 bytes");

struct EpConfig {
    uint32_t        world_size  = 4u;    // 2, 4, or 8 (1 also works as local bypass)
    uint32_t        num_experts = 256u;  // E (must be divisible by world_size)
    uint32_t        hidden_dim  = 2048u; // H (e.g. 2048 Qwen4, 4096 GLM-5.3)
    uint32_t        top_k       = 8u;
    EpPayloadFormat dispatch_fmt = EpPayloadFormat::Fp8_143WithF32Scale;
    EpPayloadFormat combine_fmt  = EpPayloadFormat::Bf16Exact;

    bool valid(std::string* err_msg = nullptr) const noexcept {
        if (!ge::is_valid_world_size(world_size)) {
            if (err_msg) *err_msg = "EP world_size must be 1, 2, 4, or 8";
            return false;
        }
        if (num_experts == 0u || (num_experts % world_size) != 0u) {
            if (err_msg) *err_msg = "EP num_experts must be non-zero and divisible by world_size";
            return false;
        }
        if (hidden_dim == 0u || top_k == 0u) {
            if (err_msg) *err_msg = "EP hidden_dim and top_k must be non-zero";
            return false;
        }
        return true;
    }

    uint32_t experts_per_rank() const noexcept { return num_experts / world_size; }

    uint32_t owner_rank(uint32_t exp_id) const noexcept {
        return exp_id / experts_per_rank();
    }

    uint16_t local_expert_id(uint32_t exp_id) const noexcept {
        return static_cast<uint16_t>(exp_id % experts_per_rank());
    }

    size_t row_payload_bytes(EpPayloadFormat fmt) const noexcept {
        if (fmt == EpPayloadFormat::Fp8_143WithF32Scale) {
            // [FP32 scale (4B)] + [FP8_143 row (H B)]
            return sizeof(float) + static_cast<size_t>(hidden_dim);
        }
        return static_cast<size_t>(hidden_dim) * sizeof(uint16_t);
    }

    size_t wire_record_bytes(EpPayloadFormat fmt) const noexcept {
        return sizeof(EpWireMeta) + row_payload_bytes(fmt);
    }
};

struct EpStepStats {
    uint32_t sent_rows_total       = 0u;
    uint32_t sent_rows_remote      = 0u;
    uint32_t recv_rows_total       = 0u;
    uint32_t active_local_experts  = 0u;
    size_t   dispatch_wire_bytes   = 0u;
    size_t   dispatch_bf16_bytes   = 0u; // Baseline BF16 wire bytes for compression ratio
    size_t   combine_wire_bytes    = 0u;
    double   dispatch_ratio_vs_bf16() const noexcept {
        return (dispatch_wire_bytes > 0u)
            ? (static_cast<double>(dispatch_bf16_bytes) / static_cast<double>(dispatch_wire_bytes))
            : 1.0;
    }
};

// Transport hook for variable-size per-rank All-to-All byte exchange.
// Wraps either `FastArShmArena::alltoall_host_rank` or a direct `DirectRoceCard` exchange.
using EpAllToAllExchangeFn = std::function<bool(uint32_t rank,
                                                const uint8_t* const* send_ptrs,
                                                const size_t* send_bytes,
                                                uint8_t* const* recv_ptrs,
                                                const size_t* recv_cap,
                                                size_t* recv_bytes_out,
                                                std::string* err_msg)>;

// Local full-width expert execution callback invoked per active local expert `local_exp`.
// `in_bf16`: `[row_count, hidden_dim]` contiguous BF16 activation rows (already dequantized
//            if dispatched as FP8_143 + scale; callers using native FP8 MME GEMM can also
//            read `in_fp8_opt` / `in_scales_opt` directly when non-null!).
// `out_bf16`: `[row_count, hidden_dim]` contiguous BF16 expert output rows.
using EpLocalExpertFn = std::function<void(uint16_t local_exp,
                                           uint32_t row_count,
                                           const uint16_t* in_bf16,
                                           const uint8_t* in_fp8_opt,
                                           const float* in_scales_opt,
                                           uint16_t* out_bf16)>;

// Builds an `EpAllToAllExchangeFn` backed by `FastArShmArena` (POSIX/NUMA-1 SHM fallback).
inline EpAllToAllExchangeFn make_shm_a2a_exchange(FastArShmArena& arena) {
    return [&arena](uint32_t rank,
                    const uint8_t* const* send_ptrs,
                    const size_t* send_bytes,
                    uint8_t* const* recv_ptrs,
                    const size_t* recv_cap,
                    size_t* recv_bytes_out,
                    std::string* err_msg) -> bool {
        return arena.alltoall_host_rank(
            rank, send_ptrs, send_bytes, recv_ptrs, recv_cap, recv_bytes_out, err_msg);
    };
}

// Reusable per-rank Expert Parallelism dispatcher (pre-allocates scratch once, no hot malloc
// once warmed up for a given `max_tokens_per_rank`).
class EpAllToAllDispatcher {
public:
    bool init(const EpConfig& cfg,
              uint32_t rank,
              uint32_t max_tokens_per_rank,
              std::string* err_msg = nullptr) {
        if (!cfg.valid(err_msg)) return false;
        if (rank >= cfg.world_size) {
            if (err_msg) *err_msg = "EP rank out of range";
            return false;
        }
        cfg_ = cfg;
        rank_ = rank;
        max_tokens_ = std::max(1u, max_tokens_per_rank);
        fp8_lut_ = build_g2_fp8_143_lut();

        const size_t max_rows_per_peer = static_cast<size_t>(max_tokens_) * cfg_.top_k;
        const size_t max_disp_rec = cfg_.wire_record_bytes(cfg_.dispatch_fmt);
        const size_t max_comb_rec = cfg_.wire_record_bytes(cfg_.combine_fmt);
        const size_t max_all_rows = max_rows_per_peer * cfg_.world_size;

        for (uint32_t p = 0u; p < cfg_.world_size; ++p) {
            disp_send_[p].reserve(max_rows_per_peer * max_disp_rec);
            disp_recv_[p].resize(max_rows_per_peer * max_disp_rec);
            comb_send_[p].reserve(max_rows_per_peer * max_comb_rec);
            comb_recv_[p].resize(max_rows_per_peer * max_comb_rec);
        }
        bucket_indices_.resize(cfg_.experts_per_rank());
        grouped_in_bf16_.reserve(max_all_rows * cfg_.hidden_dim);
        grouped_in_fp8_.reserve(max_all_rows * cfg_.hidden_dim);
        grouped_in_scales_.reserve(max_all_rows);
        grouped_out_bf16_.reserve(max_all_rows * cfg_.hidden_dim);
        return true;
    }

    const EpConfig& config() const noexcept { return cfg_; }
    uint32_t        rank() const noexcept { return rank_; }

    // Runs full EP step for this rank:
    //   1. Partition `routes` across `world_size` peer ranks (`owner = exp_id / (E / W)`).
    //   2. Pack rows into `disp_send_[peer]` (`FP8_143 + FP32 scale` or `BF16`).
    //   3. All-to-All dispatch via `exchange_fn` (supports both RoCE and FastArShm).
    //   4. Group received tokens by `local_exp`, invoke `local_expert_fn` per non-empty
    //      full-width expert (empty ranks naturally execute 0 experts without stalling!).
    //   5. Pack expert outputs back to `src_rank`, run reverse All-to-All combine.
    //   6. Weighted-sum combine per `tok_idx` in canonical `slot_k` ascending order
    //      using FP32 accumulation + RNE rounding back to BF16 in `out_tokens_bf16`.
    bool run_step(const uint16_t* local_tokens_bf16,
                  uint32_t num_local_tokens,
                  const std::vector<RoutedAssignment>& routes,
                  const EpAllToAllExchangeFn& exchange_fn,
                  const EpLocalExpertFn& local_expert_fn,
                  uint16_t* out_tokens_bf16,
                  EpStepStats* out_stats = nullptr,
                  std::string* err_msg = nullptr) {
        if (num_local_tokens > 0u && (!local_tokens_bf16 || !out_tokens_bf16)) {
            if (err_msg) *err_msg = "EP run_step null token buffer";
            return false;
        }
        if (!exchange_fn || !local_expert_fn) {
            if (err_msg) *err_msg = "EP run_step null callback";
            return false;
        }

        const uint32_t W = cfg_.world_size;
        const uint32_t H = cfg_.hidden_dim;
        const size_t disp_rec = cfg_.wire_record_bytes(cfg_.dispatch_fmt);
        const size_t comb_rec = cfg_.wire_record_bytes(cfg_.combine_fmt);
        const size_t bf16_rec = cfg_.wire_record_bytes(EpPayloadFormat::Bf16Exact);

        EpStepStats stats{};
        for (uint32_t p = 0u; p < W; ++p) {
            disp_send_[p].clear();
            comb_send_[p].clear();
        }

        // 1 & 2. Partition and pack dispatch buffers per peer rank.
        for (const RoutedAssignment& ra : routes) {
            if (ra.tok_idx >= num_local_tokens) {
                if (err_msg) *err_msg = "EP route tok_idx out of range";
                return false;
            }
            if (ra.exp_id >= cfg_.num_experts) {
                if (err_msg) *err_msg = "EP route exp_id out of range";
                return false;
            }
            const uint32_t owner = cfg_.owner_rank(ra.exp_id);
            const uint16_t lexp  = cfg_.local_expert_id(ra.exp_id);

            auto& dst_vec = disp_send_[owner];
            const size_t off = dst_vec.size();
            dst_vec.resize(off + disp_rec);
            uint8_t* ptr = dst_vec.data() + off;

            EpWireMeta meta{};
            meta.tok_idx   = ra.tok_idx;
            meta.slot_k    = ra.slot_k;
            meta.local_exp = lexp;
            meta.src_rank  = static_cast<uint16_t>(rank_);
            meta.weight    = ra.weight;
            std::memcpy(ptr, &meta, sizeof(meta));
            ptr += sizeof(meta);

            const uint16_t* row_src = local_tokens_bf16 + static_cast<size_t>(ra.tok_idx) * H;
            if (cfg_.dispatch_fmt == EpPayloadFormat::Fp8_143WithF32Scale) {
                uint8_t* fp8_dst = ptr + sizeof(float);
                const float scale = pack_bf16_row_to_fp8_143(row_src, H, fp8_dst);
                std::memcpy(ptr, &scale, sizeof(float));
            } else {
                std::memcpy(ptr, row_src, static_cast<size_t>(H) * sizeof(uint16_t));
            }

            ++stats.sent_rows_total;
            if (owner != rank_) ++stats.sent_rows_remote;
            stats.dispatch_wire_bytes += disp_rec;
            stats.dispatch_bf16_bytes += bf16_rec;
        }

        // Ensure receive buffers can hold worst-case skewed fan-in (all tokens from peer).
        const size_t min_disp_cap = std::max<size_t>(
            disp_recv_[0].size(),
            static_cast<size_t>(std::max(max_tokens_, num_local_tokens)) * cfg_.top_k * disp_rec);
        const uint8_t* send_ptrs[ge::kMaxWorldSize]{};
        size_t         send_bytes[ge::kMaxWorldSize]{};
        uint8_t*       recv_ptrs[ge::kMaxWorldSize]{};
        size_t         recv_cap[ge::kMaxWorldSize]{};
        size_t         recv_bytes[ge::kMaxWorldSize]{};

        for (uint32_t p = 0u; p < W; ++p) {
            if (disp_recv_[p].size() < min_disp_cap) disp_recv_[p].resize(min_disp_cap);
            send_ptrs[p]  = disp_send_[p].data();
            send_bytes[p] = disp_send_[p].size();
            recv_ptrs[p]  = disp_recv_[p].data();
            recv_cap[p]   = disp_recv_[p].size();
        }

        // 3. Forward All-to-All dispatch.
        if (!exchange_fn(rank_, send_ptrs, send_bytes, recv_ptrs, recv_cap, recv_bytes, err_msg)) {
            return false;
        }

        // 4. Bucket received rows by local expert ID.
        const uint32_t E_loc = cfg_.experts_per_rank();
        for (uint32_t e = 0u; e < E_loc; ++e) bucket_indices_[e].clear();

        struct RecvRef {
            uint32_t   peer = 0u;
            size_t     byte_off = 0u;
            EpWireMeta meta{};
        };
        std::vector<RecvRef> all_recv;
        for (uint32_t p = 0u; p < W; ++p) {
            if (recv_bytes[p] % disp_rec != 0u) {
                if (err_msg) *err_msg = "EP dispatch received unaligned payload bytes";
                return false;
            }
            const size_t nrows = recv_bytes[p] / disp_rec;
            for (size_t i = 0u; i < nrows; ++i) {
                const size_t boff = i * disp_rec;
                EpWireMeta meta{};
                std::memcpy(&meta, disp_recv_[p].data() + boff, sizeof(meta));
                if (meta.local_exp >= E_loc) {
                    if (err_msg) *err_msg = "EP received local_exp out of range";
                    return false;
                }
                const uint32_t ref_idx = static_cast<uint32_t>(all_recv.size());
                all_recv.push_back({p, boff, meta});
                bucket_indices_[meta.local_exp].push_back(ref_idx);
            }
        }
        stats.recv_rows_total = static_cast<uint32_t>(all_recv.size());

        // Execute each non-empty local full-width expert and pack return payloads.
        const bool disp_is_fp8 = (cfg_.dispatch_fmt == EpPayloadFormat::Fp8_143WithF32Scale);
        for (uint32_t e = 0u; e < E_loc; ++e) {
            const auto& bkt = bucket_indices_[e];
            if (bkt.empty()) continue;
            ++stats.active_local_experts;

            const uint32_t cnt = static_cast<uint32_t>(bkt.size());
            grouped_in_bf16_.resize(static_cast<size_t>(cnt) * H);
            grouped_out_bf16_.resize(static_cast<size_t>(cnt) * H);
            if (disp_is_fp8) {
                grouped_in_fp8_.resize(static_cast<size_t>(cnt) * H);
                grouped_in_scales_.resize(cnt);
            }

            for (uint32_t i = 0u; i < cnt; ++i) {
                const RecvRef& rr = all_recv[bkt[i]];
                const uint8_t* payload = disp_recv_[rr.peer].data() + rr.byte_off + sizeof(EpWireMeta);
                uint16_t* bf16_row = grouped_in_bf16_.data() + static_cast<size_t>(i) * H;
                if (disp_is_fp8) {
                    float scale = 1.0f;
                    std::memcpy(&scale, payload, sizeof(float));
                    const uint8_t* fp8_src = payload + sizeof(float);
                    grouped_in_scales_[i] = scale;
                    std::memcpy(grouped_in_fp8_.data() + static_cast<size_t>(i) * H, fp8_src, H);
                    unpack_fp8_143_row_to_bf16(fp8_src, scale, H, bf16_row, fp8_lut_);
                } else {
                    std::memcpy(bf16_row, payload, static_cast<size_t>(H) * sizeof(uint16_t));
                }
            }

            local_expert_fn(static_cast<uint16_t>(e),
                            cnt,
                            grouped_in_bf16_.data(),
                            disp_is_fp8 ? grouped_in_fp8_.data() : nullptr,
                            disp_is_fp8 ? grouped_in_scales_.data() : nullptr,
                            grouped_out_bf16_.data());

            // 5. Pack return payloads into `comb_send_[src_rank]`.
            for (uint32_t i = 0u; i < cnt; ++i) {
                const RecvRef& rr = all_recv[bkt[i]];
                const uint32_t dst_peer = rr.meta.src_rank;
                auto& cvec = comb_send_[dst_peer];
                const size_t off = cvec.size();
                cvec.resize(off + comb_rec);
                uint8_t* ptr = cvec.data() + off;
                std::memcpy(ptr, &rr.meta, sizeof(EpWireMeta));
                ptr += sizeof(EpWireMeta);

                const uint16_t* out_row = grouped_out_bf16_.data() + static_cast<size_t>(i) * H;
                if (cfg_.combine_fmt == EpPayloadFormat::Fp8_143WithF32Scale) {
                    const float sc = pack_bf16_row_to_fp8_143(out_row, H, ptr + sizeof(float));
                    std::memcpy(ptr, &sc, sizeof(float));
                } else {
                    std::memcpy(ptr, out_row, static_cast<size_t>(H) * sizeof(uint16_t));
                }
                stats.combine_wire_bytes += comb_rec;
            }
        }

        // Reverse All-to-All combine.
        const size_t min_comb_cap = std::max<size_t>(
            comb_recv_[0].size(),
            static_cast<size_t>(std::max(max_tokens_, num_local_tokens)) * cfg_.top_k * comb_rec);
        for (uint32_t p = 0u; p < W; ++p) {
            if (comb_recv_[p].size() < min_comb_cap) comb_recv_[p].resize(min_comb_cap);
            send_ptrs[p]  = comb_send_[p].data();
            send_bytes[p] = comb_send_[p].size();
            recv_ptrs[p]  = comb_recv_[p].data();
            recv_cap[p]   = comb_recv_[p].size();
            recv_bytes[p] = 0u;
        }
        if (!exchange_fn(rank_, send_ptrs, send_bytes, recv_ptrs, recv_cap, recv_bytes, err_msg)) {
            return false;
        }

        // 6. Gather returned rows per token, sort by canonical `slot_k` ascending, and
        //    accumulate `weight * val` in FP32 with RNE rounding back to BF16.
        struct CombRef {
            uint32_t peer = 0u;
            size_t   byte_off = 0u;
            uint16_t slot_k = 0u;
            float    weight = 0.0f;
        };
        std::vector<std::vector<CombRef>> per_tok(num_local_tokens);
        for (uint32_t p = 0u; p < W; ++p) {
            if (recv_bytes[p] % comb_rec != 0u) {
                if (err_msg) *err_msg = "EP combine received unaligned payload bytes";
                return false;
            }
            const size_t nrows = recv_bytes[p] / comb_rec;
            for (size_t i = 0u; i < nrows; ++i) {
                const size_t boff = i * comb_rec;
                EpWireMeta meta{};
                std::memcpy(&meta, comb_recv_[p].data() + boff, sizeof(meta));
                if (meta.tok_idx >= num_local_tokens) {
                    if (err_msg) *err_msg = "EP combine tok_idx out of range";
                    return false;
                }
                per_tok[meta.tok_idx].push_back({p, boff, meta.slot_k, meta.weight});
            }
        }

        std::vector<float> acc(H, 0.0f);
        const bool comb_is_fp8 = (cfg_.combine_fmt == EpPayloadFormat::Fp8_143WithF32Scale);
        for (uint32_t t = 0u; t < num_local_tokens; ++t) {
            auto& lst = per_tok[t];
            std::sort(lst.begin(), lst.end(),
                      [](const CombRef& a, const CombRef& b) { return a.slot_k < b.slot_k; });
            std::fill(acc.begin(), acc.end(), 0.0f);
            for (const CombRef& cr : lst) {
                const uint8_t* payload = comb_recv_[cr.peer].data() + cr.byte_off + sizeof(EpWireMeta);
                const float w = cr.weight;
                if (comb_is_fp8) {
                    float sc = 1.0f;
                    std::memcpy(&sc, payload, sizeof(float));
                    const uint8_t* fp8 = payload + sizeof(float);
                    const float ws = w * sc;
                    for (uint32_t j = 0u; j < H; ++j) {
                        acc[j] += ws * fp8_lut_[fp8[j]];
                    }
                } else {
                    const auto* bf = reinterpret_cast<const uint16_t*>(payload);
                    for (uint32_t j = 0u; j < H; ++j) {
                        acc[j] += w * ge::FastArShmReducer::bf16_to_f32(bf[j]);
                    }
                }
            }
            uint16_t* dst = out_tokens_bf16 + static_cast<size_t>(t) * H;
            for (uint32_t j = 0u; j < H; ++j) {
                dst[j] = ge::FastArShmReducer::f32_to_bf16_rne(acc[j]);
            }
        }

        if (out_stats) *out_stats = stats;
        return true;
    }

private:
    EpConfig                                  cfg_{};
    uint32_t                                  rank_ = 0u;
    uint32_t                                  max_tokens_ = 1u;
    std::array<float, 256>                    fp8_lut_{};
    std::vector<uint8_t>                      disp_send_[ge::kMaxWorldSize];
    std::vector<uint8_t>                      disp_recv_[ge::kMaxWorldSize];
    std::vector<uint8_t>                      comb_send_[ge::kMaxWorldSize];
    std::vector<uint8_t>                      comb_recv_[ge::kMaxWorldSize];
    std::vector<std::vector<uint32_t>>        bucket_indices_;
    std::vector<uint16_t>                     grouped_in_bf16_;
    std::vector<uint8_t>                      grouped_in_fp8_;
    std::vector<float>                        grouped_in_scales_;
    std::vector<uint16_t>                     grouped_out_bf16_;
};

// ============================================================================
// Split-Half MME + Overlapped FastArShm / RoCE AllReduce Micro-Pipeline
// ============================================================================

struct SplitHalfMmeArHandles {
    ge::DirectScalCard*       card = nullptr;
    const ge::PreparedLaunch* mme_full  = nullptr; // Baseline [B, K] x [K, N] -> dev_full_va
    const ge::PreparedLaunch* mme_half0 = nullptr; // Half 0 [B, K] x [K, N/2] -> dev_half0_va
    const ge::PreparedLaunch* mme_half1 = nullptr; // Half 1 [B, K] x [K, N/2] -> dev_half1_va

    uint64_t dev_full_va  = 0ULL;
    uint64_t dev_half0_va = 0ULL;
    uint64_t dev_half1_va = 0ULL;

    // Mapped FastArShm host bounce addresses for this rank (separate halves allow full-duplex)
    uint64_t shm_in_dev_va  = 0ULL; // This rank's input slot device VA (size >= total_bytes)
    uint64_t shm_out_dev_va = 0ULL; // Shared reduced output slot device VA (size >= total_bytes)

    const uint16_t* const* rank_in_host_ptrs = nullptr; // [world_size] host pointers to partial slots
    uint16_t*              out_host_ptr      = nullptr; // Shared reduced output host pointer

    uint32_t world_size  = 4u;
    uint32_t rank        = 0u;
    uint32_t total_numel = 0u; // B * N (must be even & half_bytes 128B aligned)

    // Optional barrier hooks (no-op for single-card simulated TP4 overlap benchmark).
    std::function<void()> barrier_fn;
};

struct SplitHalfMmeArTiming {
    double serial_total_us      = 0.0;
    double serial_mme_us        = 0.0;
    double serial_d2h_us        = 0.0;
    double serial_reduce_us     = 0.0;
    double serial_h2d_us        = 0.0;
    double pipelined_total_us   = 0.0;
    double saved_us             = 0.0;
    double overlap_efficiency   = 0.0; // saved_us / (serial_d2h + serial_reduce + serial_h2d)
};

// Submits a prepared compute launch asynchronously on `card.compute0` without waiting.
inline bool submit_prepared_async(ge::DirectScalCard& card,
                                  const ge::PreparedLaunch& pl,
                                  uint64_t& out_target,
                                  std::string* err_msg = nullptr) {
    static constexpr uint8_t kAllGrps[4] = {
        ge::kScalGroupMme, ge::kScalGroupTpc, ge::kScalGroupEdma, ge::kScalGroupRtr
    };
    const uint16_t all_target = card.compute_barrier_target_all();

    ge::CommandStreamBuilder ccb;
    ccb.set_command_alignment(card.compute_cmd_align());
    ccb.emit_alloc_barrier_v2(static_cast<uint8_t>(card.compute_cg_index()),
                              all_target,
                              kAllGrps, 4u,
                              /*alloc_so_set=*/true,
                              /*rel_so_set=*/true,
                              /*watch_dog_sig_value=*/1u);
    if (!card.enqueue_prepared(ccb, pl, err_msg)) {
        return false;
    }
    ccb.emit_dispatch_barrier(kAllGrps, 4u);
    ccb.pad_to_256();
    if (ccb.has_error()) {
        if (err_msg) *err_msg = "CommandStreamBuilder overflow/error in submit_prepared_async";
        return false;
    }
    return card.submit_compute_ccb(ccb.bytes(), &out_target, nullptr, err_msg);
}

// Helper reducing a slice `[elem_off, elem_off + elem_cnt)` across `W` ranks using
// `rank`'s disjoint AVX-512 sub-slice (canonical FP32 RNE, bit-exact with full reduce).
inline void reduce_half_rank_slice(const uint16_t* const* rank_ptrs,
                                   uint32_t world_size,
                                   uint32_t rank,
                                   size_t elem_off,
                                   size_t elem_cnt,
                                   uint16_t* out_host,
                                   bool single_rank_full_reduce = false) noexcept {
    if (!rank_ptrs || !out_host || world_size == 0u || elem_cnt == 0u) return;
    size_t sub_beg = 0u;
    size_t sub_cnt = elem_cnt;
    if (!single_rank_full_reduce && world_size > 1u) {
        const size_t chunk = ((elem_cnt + world_size - 1u) / world_size + 31u) & ~size_t(31u);
        sub_beg = std::min(elem_cnt, static_cast<size_t>(rank) * chunk);
        const size_t sub_end = (rank + 1u == world_size)
            ? elem_cnt
            : std::min(elem_cnt, sub_beg + chunk);
        sub_cnt = (sub_end > sub_beg) ? (sub_end - sub_beg) : 0u;
    }
    if (sub_cnt == 0u) return;
    const uint16_t* sub_ptrs[ge::kMaxWorldSize]{};
    for (uint32_t r = 0u; r < world_size; ++r) {
        sub_ptrs[r] = rank_ptrs[r] + elem_off + sub_beg;
    }
    ge::FastArShmReducer::sum_bf16_n(sub_ptrs, world_size, sub_cnt, out_host + elem_off + sub_beg);
}

// Executes serial baseline: MME_full -> D2H -> barrier -> reduce -> barrier -> H2D.
inline bool run_serial_mme_ar(const SplitHalfMmeArHandles& h,
                              bool single_rank_full_reduce,
                              SplitHalfMmeArTiming* out_t = nullptr,
                              std::string* err_msg = nullptr) {
    using Clk = std::chrono::steady_clock;
    auto us_since = [](Clk::time_point a, Clk::time_point b) -> double {
        return std::chrono::duration<double, std::micro>(b - a).count();
    };
    if (!h.card || !h.mme_full) {
        if (err_msg) *err_msg = "run_serial_mme_ar missing card or mme_full";
        return false;
    }
    const uint64_t bytes = static_cast<uint64_t>(h.total_numel) * sizeof(uint16_t);
    const auto t0 = Clk::now();
    if (!h.card->launch_prepared_sync(*h.mme_full, nullptr, err_msg)) return false;
    const auto t1 = Clk::now();
    if (!h.card->memcpy_d2h(h.shm_in_dev_va, h.dev_full_va, bytes, nullptr, err_msg)) return false;
    const auto t2 = Clk::now();
    if (h.barrier_fn) h.barrier_fn();
    reduce_half_rank_slice(h.rank_in_host_ptrs, h.world_size, h.rank,
                           0u, h.total_numel, h.out_host_ptr, single_rank_full_reduce);
    if (h.barrier_fn) h.barrier_fn();
    const auto t3 = Clk::now();
    if (!h.card->memcpy_h2d(h.dev_full_va, h.shm_out_dev_va, bytes, nullptr, err_msg)) return false;
    const auto t4 = Clk::now();

    if (out_t) {
        out_t->serial_mme_us    = us_since(t0, t1);
        out_t->serial_d2h_us    = us_since(t1, t2);
        out_t->serial_reduce_us = us_since(t2, t3);
        out_t->serial_h2d_us    = us_since(t3, t4);
        out_t->serial_total_us  = us_since(t0, t4);
    }
    return true;
}

// Executes micro-pipelined `split_half_mme_ar`:
//   MME(H0) -> [MME(H1) || pdma_rx(H0)] -> [pdma_rx(H1) || CPU_reduce(H0) || pdma_tx(H0)]
//           -> [CPU_reduce(H1) || pdma_tx(H0)] -> pdma_tx(H1) -> sync.
inline bool run_split_half_mme_ar(const SplitHalfMmeArHandles& h,
                                  bool single_rank_full_reduce,
                                  double* out_elapsed_us = nullptr,
                                  std::string* err_msg = nullptr) {
    using Clk = std::chrono::steady_clock;
    if (!h.card || !h.mme_half0 || !h.mme_half1) {
        if (err_msg) *err_msg = "run_split_half_mme_ar missing card or half launches";
        return false;
    }
    if ((h.total_numel & 1u) != 0u || h.total_numel == 0u) {
        if (err_msg) *err_msg = "run_split_half_mme_ar requires non-zero even total_numel";
        return false;
    }
    const uint32_t half_numel = h.total_numel / 2u;
    const uint64_t half_bytes = static_cast<uint64_t>(half_numel) * sizeof(uint16_t);

    const auto t0 = Clk::now();

    // Stage 1: Launch MME half 0 and wait.
    uint64_t mme0_tgt = 0ULL;
    if (!submit_prepared_async(*h.card, *h.mme_half0, mme0_tgt, err_msg)) return false;
    if (!h.card->wait_compute_cg(mme0_tgt, 5000.0, err_msg)) return false;

    // Stage 2: Launch MME half 1 AND D2H half 0 concurrently!
    uint64_t mme1_tgt = 0ULL;
    uint64_t rx0_tgt  = 0ULL;
    if (!submit_prepared_async(*h.card, *h.mme_half1, mme1_tgt, err_msg)) return false;
    if (!h.card->submit_pdma_async(ge::kPdmaDev2Host,
                                   h.shm_in_dev_va,
                                   h.dev_half0_va,
                                   half_bytes,
                                   &rx0_tgt,
                                   err_msg)) return false;

    // Stage 3: Wait D2H half 0, reduce half 0, kick off H2D half 0, all overlapping MME half 1!
    if (!h.card->wait_pdma_cg(ge::kPdmaDev2Host, rx0_tgt, 5000.0, err_msg)) return false;
    if (h.barrier_fn) h.barrier_fn();
    reduce_half_rank_slice(h.rank_in_host_ptrs, h.world_size, h.rank,
                           0u, half_numel, h.out_host_ptr, single_rank_full_reduce);
    if (h.barrier_fn) h.barrier_fn();

    uint64_t tx0_tgt = 0ULL;
    if (!h.card->submit_pdma_async(ge::kPdmaHost2Dev,
                                   h.dev_half0_va,
                                   h.shm_out_dev_va,
                                   half_bytes,
                                   &tx0_tgt,
                                   err_msg)) return false;

    // Stage 4: Wait MME half 1, submit D2H half 1 (overlaps with H2D half 0!).
    if (!h.card->wait_compute_cg(mme1_tgt, 5000.0, err_msg)) return false;
    uint64_t rx1_tgt = 0ULL;
    if (!h.card->submit_pdma_async(ge::kPdmaDev2Host,
                                   h.shm_in_dev_va + half_bytes,
                                   h.dev_half1_va,
                                   half_bytes,
                                   &rx1_tgt,
                                   err_msg)) return false;

    // Stage 5: Wait D2H half 1, reduce half 1 (still overlaps with H2D half 0!), submit H2D half 1.
    if (!h.card->wait_pdma_cg(ge::kPdmaDev2Host, rx1_tgt, 5000.0, err_msg)) return false;
    if (h.barrier_fn) h.barrier_fn();
    reduce_half_rank_slice(h.rank_in_host_ptrs, h.world_size, h.rank,
                           half_numel, half_numel, h.out_host_ptr, single_rank_full_reduce);
    if (h.barrier_fn) h.barrier_fn();

    uint64_t tx1_tgt = 0ULL;
    if (!h.card->submit_pdma_async(ge::kPdmaHost2Dev,
                                   h.dev_half1_va,
                                   h.shm_out_dev_va + half_bytes,
                                   half_bytes,
                                   &tx1_tgt,
                                   err_msg)) return false;

    // Stage 6: Wait both H2D completions (pdma_tx is ordered, wait tx1 implies tx0).
    if (!h.card->wait_pdma_cg(ge::kPdmaHost2Dev, tx0_tgt, 5000.0, err_msg)) return false;
    if (!h.card->wait_pdma_cg(ge::kPdmaHost2Dev, tx1_tgt, 5000.0, err_msg)) return false;

    const auto t1 = Clk::now();
    if (out_elapsed_us) {
        *out_elapsed_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
    }
    return true;
}

// Variant B of `split_half_mme_ar`: when MME half 1 finishes *before* CPU reduce of half 0,
// wait MME(H1) immediately after rx0 completes and fire rx1 BEFORE CPU reduce(H0) so
// `CPU_reduce(H0)` overlaps directly with `pdma_rx(H1)`!
inline bool run_split_half_mme_ar_eager_rx1(const SplitHalfMmeArHandles& h,
                                            bool single_rank_full_reduce,
                                            double* out_elapsed_us = nullptr,
                                            std::string* err_msg = nullptr) {
    using Clk = std::chrono::steady_clock;
    if (!h.card || !h.mme_half0 || !h.mme_half1) {
        if (err_msg) *err_msg = "run_split_half_mme_ar_eager_rx1 missing card or half launches";
        return false;
    }
    if ((h.total_numel & 1u) != 0u || h.total_numel == 0u) {
        if (err_msg) *err_msg = "run_split_half_mme_ar_eager_rx1 requires non-zero even total_numel";
        return false;
    }
    const uint32_t half_numel = h.total_numel / 2u;
    const uint64_t half_bytes = static_cast<uint64_t>(half_numel) * sizeof(uint16_t);

    const auto t0 = Clk::now();

    uint64_t mme0_tgt = 0ULL;
    if (!submit_prepared_async(*h.card, *h.mme_half0, mme0_tgt, err_msg)) return false;
    if (!h.card->wait_compute_cg(mme0_tgt, 5000.0, err_msg)) return false;

    uint64_t mme1_tgt = 0ULL;
    uint64_t rx0_tgt  = 0ULL;
    if (!submit_prepared_async(*h.card, *h.mme_half1, mme1_tgt, err_msg)) return false;
    if (!h.card->submit_pdma_async(ge::kPdmaDev2Host,
                                   h.shm_in_dev_va,
                                   h.dev_half0_va,
                                   half_bytes,
                                   &rx0_tgt,
                                   err_msg)) return false;

    // Wait MME(H1) & enqueue rx1 immediately, then overlap CPU_reduce(H0) + tx0 with rx1!
    if (!h.card->wait_compute_cg(mme1_tgt, 5000.0, err_msg)) return false;
    uint64_t rx1_tgt = 0ULL;
    if (!h.card->submit_pdma_async(ge::kPdmaDev2Host,
                                   h.shm_in_dev_va + half_bytes,
                                   h.dev_half1_va,
                                   half_bytes,
                                   &rx1_tgt,
                                   err_msg)) return false;

    if (!h.card->wait_pdma_cg(ge::kPdmaDev2Host, rx0_tgt, 5000.0, err_msg)) return false;
    if (h.barrier_fn) h.barrier_fn();
    reduce_half_rank_slice(h.rank_in_host_ptrs, h.world_size, h.rank,
                           0u, half_numel, h.out_host_ptr, single_rank_full_reduce);
    if (h.barrier_fn) h.barrier_fn();

    uint64_t tx0_tgt = 0ULL;
    if (!h.card->submit_pdma_async(ge::kPdmaHost2Dev,
                                   h.dev_half0_va,
                                   h.shm_out_dev_va,
                                   half_bytes,
                                   &tx0_tgt,
                                   err_msg)) return false;

    if (!h.card->wait_pdma_cg(ge::kPdmaDev2Host, rx1_tgt, 5000.0, err_msg)) return false;
    if (h.barrier_fn) h.barrier_fn();
    reduce_half_rank_slice(h.rank_in_host_ptrs, h.world_size, h.rank,
                           half_numel, half_numel, h.out_host_ptr, single_rank_full_reduce);
    if (h.barrier_fn) h.barrier_fn();

    uint64_t tx1_tgt = 0ULL;
    if (!h.card->submit_pdma_async(ge::kPdmaHost2Dev,
                                   h.dev_half1_va,
                                   h.shm_out_dev_va + half_bytes,
                                   half_bytes,
                                   &tx1_tgt,
                                   err_msg)) return false;

    if (!h.card->wait_pdma_cg(ge::kPdmaHost2Dev, tx1_tgt, 5000.0, err_msg)) return false;

    const auto t1 = Clk::now();
    if (out_elapsed_us) {
        *out_elapsed_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
    }
    return true;
}

} // namespace banz::ep
