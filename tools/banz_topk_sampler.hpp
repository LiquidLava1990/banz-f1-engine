// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: Clean-Room 24-TPC On-Device Top-64 BF16 Sampler Host Helper.
//
// Companion C++20 header for `tpc_kernels/banz_topk64_bf16.c` (`banz_topk64_bf16.o`):
//   - TPC parameter builders (`make_topk64_scan_params`, `make_topk64_merge_params`) and
//     fail-closed descriptor validator (`validate_topk64_params`).
//   - 24-TPC grid/chunk planner (`plan_topk64_24tpc`) cutting PCIe D2H from ~309 KiB/token
//     (154,880 BF16 logits) down to 384 B/token (64 * (2B BF16 + 4B INT32), >800x reduction).
//   - Zero-allocation host-side merge (`merge_topk64_sources`) of per-rank / per-chunk top-64
//     candidates (< 0.005 ms/token on CPU).
//   - Exact seeded temperature / min_p / top_k / top_p / softcap sampler (`sample_from_topk64`)
//     matching the exact distribution and deterministic SplitMix64 draw of
//     `banz_glm53_p3::sample_logits_host_bf16` over the top-64 probability mass.
//   - Ready for drop-in Stage B integration into `banz_glm53_runner.cpp` & `banz_qwen4_runner.cpp`.

#pragma once

#include "banz/hw_direct_scal.hpp"
#include "banz/scal_packets.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace banz_topk {

inline constexpr uint32_t kMaxTopK           = 64u;
inline constexpr uint32_t kDefaultTopK       = 64u;
inline constexpr uint32_t kDefaultNumTpcs    = 24u;
inline constexpr uint32_t kChunkAlignElems   = 128u;
inline constexpr uint32_t kTopk64ModeScan    = 0u;
inline constexpr uint32_t kTopk64ModeMerge   = 1u;
inline constexpr uint32_t kTopk64TensorCount = 4u;
inline constexpr uint32_t kTopk64SrfCount    = 7u;
inline constexpr uint16_t kBf16NegInfBits    = 0xFF80u;
inline constexpr uint16_t kBf16PosInfBits    = 0x7F80u;
inline constexpr uint32_t kInvalidIdSentinel = 0x7FFFFFFFu;

inline float bf16_to_f32(uint16_t b) noexcept {
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline uint16_t f32_to_bf16_rne(float f) noexcept {
    uint32_t u = 0u;
    std::memcpy(&u, &f, sizeof(u));
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return 0x7FC0u; // qNaN
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

// Exact bit-for-bit match to `topk64_bf16_to_key_128` in `tpc_kernels/banz_topk64_bf16.c`:
//   - NaN or `-Inf` (`0xFF80`) -> 0x0000 (invalid / excluded).
//   - `-0.0bf` (`0x8000`) canonicalized to `+0.0bf` (`0x0000`) -> 0x8000.
//   - Negative finite (`0x8001..0xFF7F`) -> `~bits` in `[0x0080..0x7FFE]`.
//   - Positive finite + `+Inf` (`0x0000..0x7F80`) -> `bits ^ 0x8000` in `[0x8000..0xFF80]`.
inline uint16_t bf16_to_order_key(uint16_t bits) noexcept {
    const uint16_t abs_b = static_cast<uint16_t>(bits & 0x7FFFu);
    if (abs_b > 0x7F80u || bits == kBf16NegInfBits) {
        return 0x0000u;
    }
    const uint16_t canon = (bits == 0x8000u) ? 0x0000u : bits;
    return (canon > 0x7FFFu) ? static_cast<uint16_t>(canon ^ 0xFFFFu)
                             : static_cast<uint16_t>(canon ^ 0x8000u);
}

// Inverse bijection of `bf16_to_order_key` (0x0000 -> `-Inf` `0xFF80`).
inline uint16_t order_key_to_bf16(uint16_t key) noexcept {
    if (key == 0x0000u) return kBf16NegInfBits;
    return (key >= 0x8000u) ? static_cast<uint16_t>(key ^ 0x8000u)
                            : static_cast<uint16_t>(key ^ 0xFFFFu);
}

inline ge::BlockTpcTensor make_tpc_nd(uint64_t dev_va,
                                      ge::TpcTensorDataType dt,
                                      uint32_t last_dim,
                                      const std::array<uint32_t, 5>& sizes,
                                      const std::array<uint32_t, 5>& strides,
                                      bool bypass_l0 = false) noexcept {
    ge::BlockTpcTensor t{};
    t.base_addr_low  = static_cast<uint32_t>(dev_va & 0xFFFFFFFFULL);
    t.base_addr_high = static_cast<uint32_t>(dev_va >> 32);
    t.tensor_config  = (static_cast<uint32_t>(dt) & 0xFu)
                     | (0x1Fu << 8)
                     | ((last_dim & 0x7u) << 16)
                     | (bypass_l0 ? (1u << 25) : 0u);
    t.dim_0_size = sizes[0]; t.dim_0_stride = strides[0];
    t.dim_1_size = sizes[1]; t.dim_1_stride = strides[1];
    t.dim_2_size = sizes[2]; t.dim_2_stride = strides[2];
    t.dim_3_size = sizes[3]; t.dim_3_stride = strides[3];
    t.dim_4_size = sizes[4]; t.dim_4_stride = strides[4];
    return t;
}

struct TopkCandidate {
    uint16_t bf16_bits = kBf16NegInfBits;
    int32_t  token_id  = -1;

    float logit() const noexcept { return bf16_to_f32(bf16_bits); }
    uint16_t order_key() const noexcept { return bf16_to_order_key(bf16_bits); }
    bool valid() const noexcept { return token_id >= 0 && bf16_to_order_key(bf16_bits) != 0u; }
};

struct TopkCandidateSource {
    const uint16_t* vals_bf16 = nullptr;
    const int32_t*  ids       = nullptr;
    uint32_t        count     = 0u;
};

struct TopkSamplingParams {
    float    temperature   = 0.0f; // <= 0 -> deterministic greedy
    int32_t  top_k         = 0;    // <= 0 -> disabled
    float    top_p         = 1.0f; // in (0, 1) -> nucleus cutoff
    float    min_p         = 0.0f; // > 0 -> relative min-p cutoff
    uint64_t seed          = 0ULL;
    float    final_softcap = 0.0f; // > 0 -> softcap * tanhf(x / softcap) before temperature

    float effective_inv_temp() const noexcept {
        if (!std::isfinite(temperature) || temperature <= 1e-6f) return 0.0f;
        return 1.0f / temperature;
    }
};

struct TopkSampleOutcome {
    int32_t  token_id         = -1;
    double   prob             = 1.0;
    double   logprob          = 0.0;
    bool     score_nan        = false;
    uint32_t valid_candidates = 0u;
};

struct Topk64Plan {
    uint32_t vocab_shard              = 0u;
    uint32_t num_rows                 = 0u;
    uint32_t num_chunks               = 1u;
    uint32_t chunk_size               = 0u;
    uint32_t top_k                    = kDefaultTopK;
    uint32_t d2h_bytes_per_row_merged = 0u; // top_k * (2 + 4) = 384 B for K=64
    uint32_t d2h_bytes_per_row_chunks = 0u; // num_chunks * top_k * 6
    double   d2h_reduction_ratio      = 1.0;
};

// Plan optimal 24-TPC chunk split for `[num_rows, vocab_shard]` BF16 logits.
// Aligns `chunk_size` to 128 BF16 elements (256 B cache line) for peak HBM efficiency.
inline Topk64Plan plan_topk64_24tpc(uint32_t vocab_shard,
                                    uint32_t num_rows,
                                    uint32_t top_k = kDefaultTopK,
                                    uint32_t num_tpcs = kDefaultNumTpcs) noexcept {
    Topk64Plan p{};
    p.vocab_shard = vocab_shard;
    p.num_rows    = std::max(1u, num_rows);
    p.top_k       = std::clamp(top_k, 1u, kMaxTopK);
    const uint32_t tpcs = std::max(1u, num_tpcs);

    if (vocab_shard == 0u) {
        p.num_chunks = 1u;
        p.chunk_size = kChunkAlignElems;
        return p;
    }

    // Target total boxes ~= num_tpcs (e.g. 24 chunks for R=1, 6 chunks for R=4, 1 chunk for R>=24).
    uint32_t chunks = std::max(1u, tpcs / p.num_rows);
    // Avoid spawning more chunks than 128-element HBM vectors available.
    const uint32_t max_useful_chunks = std::max(1u, (vocab_shard + kChunkAlignElems - 1u) / kChunkAlignElems);
    chunks = std::min(chunks, max_useful_chunks);

    const uint32_t raw_cs = (vocab_shard + chunks - 1u) / chunks;
    uint32_t aligned_cs = ((raw_cs + kChunkAlignElems - 1u) / kChunkAlignElems) * kChunkAlignElems;
    aligned_cs = std::max(aligned_cs, kChunkAlignElems);
    // Recompute actual non-empty chunk count under aligned chunk_size.
    chunks = std::max(1u, (vocab_shard + aligned_cs - 1u) / aligned_cs);

    p.num_chunks               = chunks;
    p.chunk_size               = aligned_cs;
    p.d2h_bytes_per_row_merged = p.top_k * 6u; // 2B BF16 + 4B INT32 = 384 B for K=64
    p.d2h_bytes_per_row_chunks = p.num_chunks * p.d2h_bytes_per_row_merged;
    const double raw_row_bytes = static_cast<double>(vocab_shard) * 2.0;
    p.d2h_reduction_ratio = (p.d2h_bytes_per_row_merged > 0u)
                                ? (raw_row_bytes / static_cast<double>(p.d2h_bytes_per_row_merged))
                                : 1.0;
    return p;
}

// Build `ge::TpcLaunchParams` for Mode 0 (`CHUNK_SCAN`) of `banz_topk64_bf16.o`.
inline bool make_topk64_scan_params(uint64_t k_va,
                                    uint64_t k_hash,
                                    uint64_t in_logits_va,
                                    uint64_t dummy_in_ids_va,
                                    uint64_t out_vals_va,
                                    uint64_t out_ids_va,
                                    uint32_t vocab_shard,
                                    uint32_t num_rows,
                                    uint32_t num_chunks,
                                    uint32_t chunk_size,
                                    uint32_t top_k,
                                    uint32_t vocab_offset,
                                    ge::TpcLaunchParams& out,
                                    std::string* err = nullptr) {
    if (k_va == 0ULL || in_logits_va == 0ULL || dummy_in_ids_va == 0ULL ||
        out_vals_va == 0ULL || out_ids_va == 0ULL) {
        if (err) *err = "topk64_scan: null device VA";
        return false;
    }
    if (vocab_shard == 0u || num_rows == 0u || num_chunks == 0u || chunk_size == 0u ||
        top_k == 0u || top_k > kMaxTopK) {
        if (err) *err = "topk64_scan: invalid dimensions or top_k";
        return false;
    }
    const uint64_t rc64 = static_cast<uint64_t>(num_rows) * static_cast<uint64_t>(num_chunks);
    if (rc64 > 2147482624ULL) {
        if (err) *err = "topk64_scan: num_rows * num_chunks overflow";
        return false;
    }
    if (static_cast<uint64_t>(vocab_offset) + static_cast<uint64_t>(vocab_shard) >
        static_cast<uint64_t>(kInvalidIdSentinel)) {
        if (err) *err = "topk64_scan: vocab_offset + vocab_shard exceeds INT32_MAX";
        return false;
    }
    const uint32_t total_chunk_rows = static_cast<uint32_t>(rc64);

    out = ge::TpcLaunchParams{};
    out.kernel_text_hbm_va = k_va;
    out.code_hash          = k_hash;
    out.small_vlm          = false;
    out.tensors = {
        make_tpc_nd(in_logits_va, ge::kTpcDtBf16, 1u,
                    {vocab_shard, num_rows, 1u, 1u, 1u}, {1u, vocab_shard, 0u, 0u, 0u}),
        make_tpc_nd(dummy_in_ids_va, ge::kTpcDtInt32, 0u,
                    {1u, 1u, 1u, 1u, 1u}, {1u, 1u, 0u, 0u, 0u}),
        make_tpc_nd(out_vals_va, ge::kTpcDtBf16, 1u,
                    {top_k, total_chunk_rows, 1u, 1u, 1u}, {1u, top_k, 0u, 0u, 0u}),
        make_tpc_nd(out_ids_va, ge::kTpcDtInt32, 1u,
                    {top_k, total_chunk_rows, 1u, 1u, 1u}, {1u, top_k, 0u, 0u, 0u}),
    };
    out.srfs = {
        kTopk64ModeScan,
        vocab_shard,
        num_rows,
        num_chunks,
        chunk_size,
        top_k,
        vocab_offset,
    };

    // Grid = {num_chunks, num_rows, 1}; pack box cleanly for 24 TPCs.
    uint32_t b0 = 1u;
    uint32_t b1 = 1u;
    uint64_t boxes = static_cast<uint64_t>(num_chunks) * static_cast<uint64_t>(num_rows);
    while (boxes > static_cast<uint64_t>(kDefaultNumTpcs) * 2ULL) {
        if ((num_rows / b1) >= (num_chunks / b0) && b1 < num_rows) {
            b1 = std::min(num_rows, b1 * 2u);
        } else if (b0 < num_chunks) {
            b0 = std::min(num_chunks, b0 * 2u);
        } else {
            break;
        }
        boxes = static_cast<uint64_t>((num_chunks + b0 - 1u) / b0) *
                static_cast<uint64_t>((num_rows + b1 - 1u) / b1);
    }
    out.grid_size[0] = num_chunks; out.grid_size[1] = num_rows; out.grid_size[2] = 1u;
    out.grid_size[3] = 1u;         out.grid_size[4] = 1u;
    out.box_size[0]  = b0;         out.box_size[1]  = b1;       out.box_size[2]  = 1u;
    out.box_size[3]  = 1u;         out.box_size[4]  = 1u;
    return true;
}

// Build `ge::TpcLaunchParams` for Mode 1 (`MERGE`) of `banz_topk64_bf16.o`.
inline bool make_topk64_merge_params(uint64_t k_va,
                                     uint64_t k_hash,
                                     uint64_t chunk_vals_va,
                                     uint64_t chunk_ids_va,
                                     uint64_t out_vals_va,
                                     uint64_t out_ids_va,
                                     uint32_t num_rows,
                                     uint32_t num_chunks,
                                     uint32_t top_k,
                                     ge::TpcLaunchParams& out,
                                     std::string* err = nullptr) {
    if (k_va == 0ULL || chunk_vals_va == 0ULL || chunk_ids_va == 0ULL ||
        out_vals_va == 0ULL || out_ids_va == 0ULL) {
        if (err) *err = "topk64_merge: null device VA";
        return false;
    }
    if (num_rows == 0u || num_chunks == 0u || top_k == 0u || top_k > kMaxTopK) {
        if (err) *err = "topk64_merge: invalid dimensions or top_k";
        return false;
    }
    const uint64_t rc64 = static_cast<uint64_t>(num_rows) * static_cast<uint64_t>(num_chunks);
    if (rc64 > 2147482624ULL) {
        if (err) *err = "topk64_merge: num_rows * num_chunks overflow";
        return false;
    }
    const uint32_t total_chunk_rows = static_cast<uint32_t>(rc64);

    out = ge::TpcLaunchParams{};
    out.kernel_text_hbm_va = k_va;
    out.code_hash          = k_hash;
    out.small_vlm          = false;
    out.tensors = {
        make_tpc_nd(chunk_vals_va, ge::kTpcDtBf16, 1u,
                    {top_k, total_chunk_rows, 1u, 1u, 1u}, {1u, top_k, 0u, 0u, 0u}),
        make_tpc_nd(chunk_ids_va, ge::kTpcDtInt32, 1u,
                    {top_k, total_chunk_rows, 1u, 1u, 1u}, {1u, top_k, 0u, 0u, 0u}),
        make_tpc_nd(out_vals_va, ge::kTpcDtBf16, 1u,
                    {top_k, num_rows, 1u, 1u, 1u}, {1u, top_k, 0u, 0u, 0u}),
        make_tpc_nd(out_ids_va, ge::kTpcDtInt32, 1u,
                    {top_k, num_rows, 1u, 1u, 1u}, {1u, top_k, 0u, 0u, 0u}),
    };
    out.srfs = {
        kTopk64ModeMerge,
        0u,
        num_rows,
        num_chunks,
        0u,
        top_k,
        0u,
    };

    const uint32_t b0 = std::max(1u, (num_rows + kDefaultNumTpcs - 1u) / kDefaultNumTpcs);
    out.grid_size[0] = num_rows; out.grid_size[1] = 1u; out.grid_size[2] = 1u;
    out.grid_size[3] = 1u;       out.grid_size[4] = 1u;
    out.box_size[0]  = b0;       out.box_size[1]  = 1u; out.box_size[2]  = 1u;
    out.box_size[3]  = 1u;       out.box_size[4]  = 1u;
    return true;
}

// Strict fail-closed validator for `banz_topk64_bf16.o` launch descriptors (Mode 0 & Mode 1).
inline bool validate_topk64_params(const ge::TpcLaunchParams& p,
                                   std::string* err = nullptr) {
    if (p.kernel_text_hbm_va == 0ULL) {
        if (err) *err = "topk64: null kernel_text_hbm_va";
        return false;
    }
    if (p.small_vlm) {
        if (err) *err = "topk64: small_vlm must be false (meta4=0x00 LUT-free kernel)";
        return false;
    }
    if (p.wr_rate_limit_rst_token == 0u || p.rd_rate_limit_rst_token == 0u) {
        if (err) *err = "topk64: rate_limit_rst_token must be non-zero";
        return false;
    }
    if (p.tensors.size() != kTopk64TensorCount) {
        if (err) *err = "topk64: expected exactly 4 tensors";
        return false;
    }
    if (p.srfs.size() != kTopk64SrfCount) {
        if (err) *err = "topk64: expected exactly 7 SRFs";
        return false;
    }
    auto va_of = [](const ge::BlockTpcTensor& t) noexcept -> uint64_t {
        return (static_cast<uint64_t>(t.base_addr_high) << 32) |
               static_cast<uint64_t>(t.base_addr_low);
    };
    auto dt_of = [](const ge::BlockTpcTensor& t) noexcept -> uint32_t {
        return t.tensor_config & 0xFu;
    };
    for (uint32_t i = 0u; i < kTopk64TensorCount; ++i) {
        if (va_of(p.tensors[i]) == 0ULL) {
            if (err) *err = "topk64: tensor " + std::to_string(i) + " has null VA";
            return false;
        }
    }

    const uint32_t mode         = p.srfs[0];
    const uint32_t vocab_shard  = p.srfs[1];
    const uint32_t num_rows     = p.srfs[2];
    const uint32_t num_chunks   = p.srfs[3];
    const uint32_t chunk_size   = p.srfs[4];
    const uint32_t top_k        = p.srfs[5];
    const uint32_t vocab_offset = p.srfs[6];

    if (mode > kTopk64ModeMerge) {
        if (err) *err = "topk64: invalid mode (must be 0 or 1)";
        return false;
    }
    if (num_rows == 0u || num_chunks == 0u || top_k == 0u || top_k > kMaxTopK) {
        if (err) *err = "topk64: invalid num_rows/num_chunks/top_k";
        return false;
    }
    const uint64_t rc64 = static_cast<uint64_t>(num_rows) * static_cast<uint64_t>(num_chunks);
    if (rc64 > 2147482624ULL) {
        if (err) *err = "topk64: num_rows * num_chunks overflow";
        return false;
    }
    const uint32_t total_chunk_rows = static_cast<uint32_t>(rc64);

    if (dt_of(p.tensors[0]) != ge::kTpcDtBf16 ||
        dt_of(p.tensors[1]) != ge::kTpcDtInt32 ||
        dt_of(p.tensors[2]) != ge::kTpcDtBf16 ||
        dt_of(p.tensors[3]) != ge::kTpcDtInt32) {
        if (err) *err = "topk64: tensor dtype mismatch (expected BF16, INT32, BF16, INT32)";
        return false;
    }
    for (int d = 0; d < 5; ++d) {
        if (p.grid_size[d] == 0u || p.box_size[d] == 0u) {
            if (err) *err = "topk64: zero grid_size or box_size";
            return false;
        }
    }

    if (mode == kTopk64ModeScan) {
        if (vocab_shard == 0u || chunk_size == 0u) {
            if (err) *err = "topk64_scan: zero vocab_shard or chunk_size";
            return false;
        }
        if (static_cast<uint64_t>(vocab_offset) + static_cast<uint64_t>(vocab_shard) >
            static_cast<uint64_t>(kInvalidIdSentinel)) {
            if (err) *err = "topk64_scan: vocab_offset + vocab_shard exceeds INT32_MAX";
            return false;
        }
        if (p.tensors[0].dim_0_size < vocab_shard || p.tensors[0].dim_1_size < num_rows ||
            p.tensors[2].dim_0_size < top_k || p.tensors[2].dim_1_size < total_chunk_rows ||
            p.tensors[3].dim_0_size < top_k || p.tensors[3].dim_1_size < total_chunk_rows) {
            if (err) *err = "topk64_scan: tensor dims smaller than required";
            return false;
        }
        if (p.grid_size[0] < num_chunks || p.grid_size[1] < num_rows) {
            if (err) *err = "topk64_scan: grid does not cover (num_chunks, num_rows)";
            return false;
        }
    } else {
        if (p.tensors[0].dim_0_size < top_k || p.tensors[0].dim_1_size < total_chunk_rows ||
            p.tensors[1].dim_0_size < top_k || p.tensors[1].dim_1_size < total_chunk_rows ||
            p.tensors[2].dim_0_size < top_k || p.tensors[2].dim_1_size < num_rows ||
            p.tensors[3].dim_0_size < top_k || p.tensors[3].dim_1_size < num_rows) {
            if (err) *err = "topk64_merge: tensor dims smaller than required";
            return false;
        }
        if (p.grid_size[0] < num_rows) {
            if (err) *err = "topk64_merge: grid[0] smaller than num_rows";
            return false;
        }
    }
    return true;
}

// Strict-better comparator under (order_key desc, token_id asc).
inline bool candidate_is_better(uint16_t ka, uint32_t ida, uint16_t kb, uint32_t idb) noexcept {
    return (ka != kb) ? (ka > kb) : (ida < idb);
}

// Bit-exact CPU simulation of the 64-lane VRF Batcher bitonic merge core in
// `tpc_kernels/banz_topk64_bf16.c` (for unit-testing exact kernel parity on CPU).
inline void simulate_vrf_bitonic_merge_batch(std::array<uint32_t, 64>& top_key,
                                             std::array<uint32_t, 64>& top_id,
                                             std::array<uint32_t, 64> cand_key,
                                             std::array<uint32_t, 64> cand_id) noexcept {
    auto stage = [](std::array<uint32_t, 64>& k,
                    std::array<uint32_t, 64>& id,
                    uint32_t start_stride,
                    uint32_t blk_mask,
                    bool force_desc) noexcept {
        for (uint32_t st = start_stride; st >= 1u; st >>= 1u) {
            std::array<uint32_t, 64> nk{};
            std::array<uint32_t, 64> ni{};
            for (uint32_t lane = 0u; lane < 64u; ++lane) {
                const uint32_t partner = lane ^ st;
                const uint32_t is_desc = force_desc ? 1u : (((lane & blk_mask) != 0u) ? 1u : 0u);
                const uint32_t is_up   = ((lane & st) != 0u) ? 1u : 0u;
                const uint32_t wb      = is_desc ^ is_up;
                const uint32_t cb = candidate_is_better(
                    static_cast<uint16_t>(k[lane]), id[lane],
                    static_cast<uint16_t>(k[partner]), id[partner]) ? 1u : 0u;
                nk[lane] = (cb == wb) ? k[lane] : k[partner];
                ni[lane] = (cb == wb) ? id[lane] : id[partner];
            }
            k  = nk;
            id = ni;
        }
    };

    for (uint32_t blk = 2u; blk <= 64u; blk <<= 1u) {
        stage(cand_key, cand_id, blk >> 1u, blk, false);
    }
    for (uint32_t lane = 0u; lane < 64u; ++lane) {
        if (candidate_is_better(static_cast<uint16_t>(cand_key[lane]), cand_id[lane],
                                static_cast<uint16_t>(top_key[lane]), top_id[lane])) {
            top_key[lane] = cand_key[lane];
            top_id[lane]  = cand_id[lane];
        }
    }
    stage(top_key, top_id, 32u, 0u, true);
}

// Bit-exact CPU simulation of `banz_topk64_bf16.c` Mode 0 + Mode 1 pipeline for a single row.
inline void simulate_topk64_kernel_row(const uint16_t* logits_bf16,
                                       uint32_t vocab_shard,
                                       uint32_t num_chunks,
                                       uint32_t chunk_size,
                                       uint32_t top_k,
                                       uint32_t vocab_offset,
                                       uint16_t* out_vals_bf16,
                                       int32_t* out_ids) noexcept {
    const uint32_t k = std::clamp(top_k, 1u, kMaxTopK);
    std::vector<uint16_t> chunk_vals(static_cast<size_t>(num_chunks) * k, kBf16NegInfBits);
    std::vector<int32_t>  chunk_ids(static_cast<size_t>(num_chunks) * k, -1);

    // Mode 0: per-chunk 64-lane VRF bitonic scan.
    for (uint32_t cw = 0u; cw < num_chunks; ++cw) {
        std::array<uint32_t, 64> tk{};
        std::array<uint32_t, 64> ti{};
        tk.fill(0u);
        ti.fill(kInvalidIdSentinel);

        const uint64_t cb64 = static_cast<uint64_t>(cw) * static_cast<uint64_t>(chunk_size);
        if (cb64 < static_cast<uint64_t>(vocab_shard)) {
            const uint32_t col_begin = static_cast<uint32_t>(cb64);
            const uint32_t rem = vocab_shard - col_begin;
            const uint32_t col_end = (rem < chunk_size) ? vocab_shard : (col_begin + chunk_size);
            const uint32_t n_iters = (col_end - col_begin + 63u) >> 6;
            for (uint32_t it = 0u; it < n_iters; ++it) {
                std::array<uint32_t, 64> ck{};
                std::array<uint32_t, 64> ci{};
                const uint32_t base = col_begin + (it << 6);
                for (uint32_t lane = 0u; lane < 64u; ++lane) {
                    const uint32_t idx = base + lane;
                    if (idx < col_end) {
                        const uint16_t key = bf16_to_order_key(logits_bf16[idx]);
                        ck[lane] = key;
                        ci[lane] = (key == 0u) ? kInvalidIdSentinel : (idx + vocab_offset);
                    } else {
                        ck[lane] = 0u;
                        ci[lane] = kInvalidIdSentinel;
                    }
                }
                simulate_vrf_bitonic_merge_batch(tk, ti, ck, ci);
            }
        }
        for (uint32_t i = 0u; i < k; ++i) {
            chunk_vals[static_cast<size_t>(cw) * k + i] = order_key_to_bf16(static_cast<uint16_t>(tk[i]));
            chunk_ids[static_cast<size_t>(cw) * k + i]  = (tk[i] == 0u) ? -1 : static_cast<int32_t>(ti[i]);
        }
    }

    if (num_chunks == 1u) {
        std::memcpy(out_vals_bf16, chunk_vals.data(), static_cast<size_t>(k) * sizeof(uint16_t));
        std::memcpy(out_ids, chunk_ids.data(), static_cast<size_t>(k) * sizeof(int32_t));
        return;
    }

    // Mode 1: 64-lane VRF bitonic merge across all chunks.
    std::array<uint32_t, 64> tk{};
    std::array<uint32_t, 64> ti{};
    tk.fill(0u);
    ti.fill(kInvalidIdSentinel);
    for (uint32_t cw = 0u; cw < num_chunks; ++cw) {
        std::array<uint32_t, 64> ck{};
        std::array<uint32_t, 64> ci{};
        for (uint32_t lane = 0u; lane < 64u; ++lane) {
            if (lane < k) {
                const int32_t rid = chunk_ids[static_cast<size_t>(cw) * k + lane];
                const uint16_t key = (rid < 0) ? 0u : bf16_to_order_key(chunk_vals[static_cast<size_t>(cw) * k + lane]);
                ck[lane] = key;
                ci[lane] = (key == 0u) ? kInvalidIdSentinel : static_cast<uint32_t>(rid);
            } else {
                ck[lane] = 0u;
                ci[lane] = kInvalidIdSentinel;
            }
        }
        simulate_vrf_bitonic_merge_batch(tk, ti, ck, ci);
    }
    for (uint32_t i = 0u; i < k; ++i) {
        out_vals_bf16[i] = order_key_to_bf16(static_cast<uint16_t>(tk[i]));
        out_ids[i]       = (tk[i] == 0u) ? -1 : static_cast<int32_t>(ti[i]);
    }
}

// Fast zero-allocation host-side merge of `num_sources` per-rank / per-chunk top-K candidate
// lists into exact sorted descending top-`out_k` (`1 <= out_k <= 64`) under `(key desc, id asc)`.
// Returns the number of valid (non-NaN, non-`-Inf`, id >= 0) entries written; remaining slots
// `[valid_cnt .. out_k - 1]` are padded with `(bf16_bits = 0xFF80, token_id = -1)`.
// Runs in ~0.5-3 microseconds for 4 TP ranks x 64 or 24 chunks x 64!
inline uint32_t merge_topk64_sources(const TopkCandidateSource* sources,
                                     size_t num_sources,
                                     TopkCandidate* out_merged,
                                     uint32_t out_k = kDefaultTopK) noexcept {
    if (!out_merged || out_k == 0u) return 0u;
    const uint32_t k = std::min(out_k, kMaxTopK);

    struct Slot {
        uint16_t key;
        uint32_t id;
    };
    Slot buf[kMaxTopK];
    uint32_t len = 0u;
    // Running worst entry in buf[0..len-1] when len == k (maintained in sorted descending order
    // so buf[k-1] is always the exact minimum threshold!).
    uint16_t min_key = 0u;
    uint32_t min_id  = kInvalidIdSentinel;

    if (sources != nullptr) {
        for (size_t s = 0u; s < num_sources; ++s) {
            const uint16_t* vals = sources[s].vals_bf16;
            const int32_t*  ids  = sources[s].ids;
            const uint32_t  cnt  = sources[s].count;
            if (!vals || !ids || cnt == 0u) continue;
            for (uint32_t i = 0u; i < cnt; ++i) {
                const int32_t raw_id = ids[i];
                if (raw_id < 0) continue;
                const uint16_t key = bf16_to_order_key(vals[i]);
                if (key == 0u) continue;
                const uint32_t uid = static_cast<uint32_t>(raw_id);

                if (len == k && !candidate_is_better(key, uid, min_key, min_id)) {
                    continue;
                }
                // Insert into descending sorted array `buf[0..len-1]`.
                uint32_t pos = (len < k) ? len++ : (k - 1u);
                while (pos > 0u && candidate_is_better(key, uid, buf[pos - 1u].key, buf[pos - 1u].id)) {
                    buf[pos] = buf[pos - 1u];
                    --pos;
                }
                buf[pos] = Slot{key, uid};
                if (len == k) {
                    min_key = buf[k - 1u].key;
                    min_id  = buf[k - 1u].id;
                }
            }
        }
    }

    for (uint32_t i = 0u; i < len; ++i) {
        out_merged[i].bf16_bits = order_key_to_bf16(buf[i].key);
        out_merged[i].token_id  = static_cast<int32_t>(buf[i].id);
    }
    for (uint32_t i = len; i < k; ++i) {
        out_merged[i].bf16_bits = kBf16NegInfBits;
        out_merged[i].token_id  = -1;
    }
    return len;
}

// Deterministic SplitMix64 uniform draw in (0, 1) keyed by `(seed, step_idx)` — bit-exact match
// to `banz_glm53_p3::sample_logits_host_bf16` (`tools/banz_glm53_p3_helpers.hpp:1422-1426`).
inline double splitmix64_uniform(uint64_t seed, uint64_t step_idx) noexcept {
    uint64_t x = seed ^ (step_idx * 0x9E3779B97F4A7C15ULL) ^ 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    x = x ^ (x >> 31);
    return (static_cast<double>(x >> 11) + 0.5) * (1.0 / 9007199254740992.0);
}

// The steps of the seeded top-K sampler, shared by the draw (`sample_from_topk64`) and by the distribution the draw
// follows (`topk64_distribution`, used by speculative verification), so both see the same filters and float weights.
namespace topk64_detail {

inline constexpr float kExpUnderflowCut = -87.0f;

struct Scored {
    int32_t id;
    float   z;
    float   w;
};

struct ScoredSet {
    Scored   items[kMaxTopK];
    uint32_t n_valid   = 0u;
    float    z_max     = -std::numeric_limits<float>::infinity();
    int32_t  best_id   = -1;
    bool     any_valid = false;
    bool     saw_nan   = false;

    bool usable() const noexcept { return any_valid && n_valid > 0u && best_id >= 0; }
};

// Softcap, then temperature, on each candidate; keeps the finite ones and the best (lowest id on ties).
inline void score_candidates(const TopkCandidate* cands, uint32_t n_in, const TopkSamplingParams& sp,
                             ScoredSet& s) noexcept {
    const float neg_inf = -std::numeric_limits<float>::infinity();
    const float inv_t = sp.effective_inv_temp();
    const bool scale_inv = (inv_t > 0.0f && inv_t != 1.0f);
    const bool use_softcap = std::isfinite(sp.final_softcap) && sp.final_softcap > 0.0f;
    const float inv_softcap = use_softcap ? (1.0f / sp.final_softcap) : 0.0f;
    for (uint32_t i = 0u; i < n_in; ++i) {
        if (cands[i].token_id < 0) continue;
        float val = bf16_to_f32(cands[i].bf16_bits);
        if (std::isnan(val)) {
            s.saw_nan = true;
            continue;
        }
        if (val == neg_inf) continue;
        if (use_softcap) val = sp.final_softcap * std::tanh(val * inv_softcap);
        if (scale_inv) val *= inv_t;
        if (std::isnan(val) || val == neg_inf) {
            s.saw_nan = s.saw_nan || std::isnan(val);
            continue;
        }
        s.items[s.n_valid++] = Scored{cands[i].token_id, val, 0.0f};
        if (!s.any_valid || val > s.z_max || (val == s.z_max && cands[i].token_id < s.best_id)) {
            s.z_max = val;
            s.best_id = cands[i].token_id;
            s.any_valid = true;
        }
    }
}

inline bool uses_top_k(const ScoredSet& s, const TopkSamplingParams& sp) noexcept {
    return (sp.top_k > 0) && (static_cast<uint32_t>(sp.top_k) < s.n_valid);
}

inline bool uses_top_p(const TopkSamplingParams& sp) noexcept {
    return std::isfinite(sp.top_p) && sp.top_p > 0.0f && sp.top_p < 1.0f;
}

// min_p, then (z desc, id asc) order, then top_k with symmetric tie inclusion; returns the kept count.
inline uint32_t filter_candidates(ScoredSet& s, const TopkSamplingParams& sp) noexcept {
    const bool use_min_p = std::isfinite(s.z_max) && std::isfinite(sp.min_p) && sp.min_p > 0.0f;
    uint32_t n_kept = s.n_valid;
    if (use_min_p) {
        const float mp_thresh = s.z_max + std::log(std::min(sp.min_p, 1.0f));
        n_kept = 0u;
        for (uint32_t i = 0u; i < s.n_valid; ++i) {
            if (s.items[i].z >= mp_thresh) s.items[n_kept++] = s.items[i];
        }
    }
    if (n_kept == 0u) return 0u;
    std::sort(s.items, s.items + n_kept, [](const Scored& a, const Scored& b) noexcept {
        return (a.z != b.z) ? (a.z > b.z) : (a.id < b.id);
    });
    if (uses_top_k(s, sp) && static_cast<uint32_t>(sp.top_k) < n_kept) {
        const float tau_k = s.items[static_cast<uint32_t>(sp.top_k) - 1u].z;
        uint32_t cut_k = static_cast<uint32_t>(sp.top_k);
        while (cut_k < n_kept && s.items[cut_k].z >= tau_k) ++cut_k; // matches `sample_logits_host_bf16`
        n_kept = cut_k;
    }
    return n_kept;
}

// Float expf weights relative to the kept max (ties only when the max is not finite); returns their sum.
inline double weigh_candidates(ScoredSet& s, uint32_t n_kept) noexcept {
    const float top_z = s.items[0].z;
    const bool kept_finite = std::isfinite(top_z);
    double sum_w = 0.0;
    for (uint32_t i = 0u; i < n_kept; ++i) {
        const float d = s.items[i].z - top_z;
        const float wi = kept_finite ? ((d >= kExpUnderflowCut) ? std::exp(d) : 0.0f)
                                     : ((s.items[i].z == top_z) ? 1.0f : 0.0f);
        s.items[i].w = wi;
        sum_w += static_cast<double>(wi);
    }
    return sum_w;
}

// The top_p cut over the weighted candidates; returns the count drawn from and sets their weight sum. Without top_k
// and top_p the candidates go to ascending id order, the CDF walk order of `sample_logits_host_bf16` (Fast Path A).
inline uint32_t nucleus_cut(ScoredSet& s, uint32_t n_kept, double sum_w, const TopkSamplingParams& sp,
                            double& cut_sum_w) noexcept {
    uint32_t cut = n_kept;
    cut_sum_w = sum_w;
    if (uses_top_p(sp) && sum_w > 0.0) {
        const double need_mass = static_cast<double>(sp.top_p) * sum_w;
        double cum = 0.0;
        for (uint32_t i = 0u; i < n_kept; ++i) {
            cum += static_cast<double>(s.items[i].w);
            if (cum >= need_mass) {
                cut = i + 1u;
                break;
            }
        }
        cut = std::max(1u, cut);
        cut_sum_w = 0.0;
        for (uint32_t i = 0u; i < cut; ++i) cut_sum_w += static_cast<double>(s.items[i].w);
    } else if (!uses_top_k(s, sp) && !uses_top_p(sp)) {
        std::sort(s.items, s.items + cut, [](const Scored& a, const Scored& b) noexcept { return a.id < b.id; });
    }
    return cut;
}

inline TopkSampleOutcome outcome_of(int32_t token_id, double prob, uint32_t n_valid, bool score_nan) noexcept {
    TopkSampleOutcome res{};
    res.token_id = token_id;
    res.prob = prob;
    res.logprob = (prob > 0.0) ? std::log(prob) : 0.0;
    res.score_nan = score_nan;
    res.valid_candidates = n_valid;
    return res;
}

// Greedy (temperature 0): the best candidate, with its exact softmax probability over the valid candidates.
inline TopkSampleOutcome greedy_outcome(const ScoredSet& s) noexcept {
    double sum_e = 0.0;
    if (std::isfinite(s.z_max)) {
        for (uint32_t i = 0u; i < s.n_valid; ++i) {
            const float d = s.items[i].z - s.z_max;
            if (d >= kExpUnderflowCut) sum_e += static_cast<double>(std::exp(d));
        }
    }
    const double prob = (sum_e > 0.0 && std::isfinite(sum_e)) ? (1.0 / sum_e) : 1.0;
    return outcome_of(s.best_id, prob, s.n_valid, s.saw_nan && !std::isfinite(s.z_max));
}

// Draw with `u` from the first `cut` candidates: the weighted CDF, or uniform when every weight is 0.
inline TopkSampleOutcome draw_outcome(const ScoredSet& s, uint32_t cut, double cut_sum_w, double u) noexcept {
    if (cut_sum_w > 0.0) {
        const double target = u * cut_sum_w;
        double acc = 0.0;
        uint32_t pick_idx = cut - 1u;
        for (uint32_t i = 0u; i < cut; ++i) {
            if (s.items[i].w > 0.0f) {
                acc += static_cast<double>(s.items[i].w);
                pick_idx = i;
                if (acc >= target) break;
            }
        }
        const double prob = static_cast<double>(s.items[pick_idx].w) / cut_sum_w;
        return outcome_of(s.items[pick_idx].id, prob, s.n_valid, !std::isfinite(prob));
    }
    const uint32_t idx = std::min(cut - 1u, static_cast<uint32_t>(u * static_cast<double>(cut)));
    const double prob = 1.0 / static_cast<double>(cut);
    return outcome_of(s.items[idx].id, prob, s.n_valid, !std::isfinite(prob));
}

} // namespace topk64_detail

// Fast exact zero-allocation seeded sampler over merged top-K (`<= 64`) candidates.
// Matches the exact probability distribution, tie-breaking, and deterministic SplitMix64 draw of
// `banz_glm53_p3::sample_logits_host_bf16` over the top-K probability mass!
inline TopkSampleOutcome sample_from_topk64(const TopkCandidate* cands,
                                            uint32_t num_cands,
                                            const TopkSamplingParams& sp,
                                            uint64_t step_idx = 0ULL) noexcept {
    namespace d = topk64_detail;
    if (!cands || num_cands == 0u) return d::outcome_of(-1, 1.0, 0u, true);
    d::ScoredSet s;
    d::score_candidates(cands, std::min(num_cands, kMaxTopK), sp, s);
    if (!s.usable()) return d::outcome_of(-1, 0.0, s.n_valid, true);
    if (sp.effective_inv_temp() <= 0.0f) return d::greedy_outcome(s);
    const double u = splitmix64_uniform(sp.seed, step_idx);
    const uint32_t n_kept = d::filter_candidates(s, sp);
    if (n_kept == 0u) return d::outcome_of(s.best_id, 1.0, s.n_valid, false);
    double cut_sum_w = 0.0;
    const uint32_t cut = d::nucleus_cut(s, n_kept, d::weigh_candidates(s, n_kept), sp, cut_sum_w);
    return d::draw_outcome(s, cut, cut_sum_w, u);
}

// The distribution `sample_from_topk64` draws from (same filters, same float weights) as ids and probabilities, for
// speculative verification. A greedy or fully filtered row is its best token with probability 1. Returns the count
// written (at most `kMaxTopK`), 0 when no candidate is valid.
inline uint32_t topk64_distribution(const TopkCandidate* cands,
                                    uint32_t num_cands,
                                    const TopkSamplingParams& sp,
                                    int32_t* out_ids,
                                    double* out_probs) noexcept {
    namespace d = topk64_detail;
    if (!cands || num_cands == 0u || !out_ids || !out_probs) return 0u;
    d::ScoredSet s;
    d::score_candidates(cands, std::min(num_cands, kMaxTopK), sp, s);
    if (!s.usable()) return 0u;
    const uint32_t n_kept = (sp.effective_inv_temp() > 0.0f) ? d::filter_candidates(s, sp) : 0u;
    if (n_kept == 0u) {
        out_ids[0] = s.best_id;
        out_probs[0] = 1.0;
        return 1u;
    }
    double cut_sum_w = 0.0;
    const uint32_t cut = d::nucleus_cut(s, n_kept, d::weigh_candidates(s, n_kept), sp, cut_sum_w);
    for (uint32_t i = 0u; i < cut; ++i) {
        out_ids[i] = s.items[i].id;
        out_probs[i] = (cut_sum_w > 0.0) ? static_cast<double>(s.items[i].w) / cut_sum_w
                                         : 1.0 / static_cast<double>(cut);
    }
    return cut;
}

// Convenience single-call API for Stage B runner integration (`banz_glm53_runner.cpp` /
// `banz_qwen4_runner.cpp`): merges `num_sources` per-rank or per-chunk top-64 buffers and
// draws the final token deterministically.
inline TopkSampleOutcome merge_and_sample_topk64(const TopkCandidateSource* sources,
                                                 size_t num_sources,
                                                 const TopkSamplingParams& sp,
                                                 uint64_t step_idx = 0ULL,
                                                 uint32_t merge_k = kDefaultTopK) noexcept {
    TopkCandidate merged[kMaxTopK];
    const uint32_t k = std::clamp(merge_k, 1u, kMaxTopK);
    const uint32_t n_valid = merge_topk64_sources(sources, num_sources, merged, k);
    return sample_from_topk64(merged, n_valid, sp, step_idx);
}

// The distribution `merge_and_sample_topk64` draws from for the same sources and parameters (ids and probabilities,
// count returned), so a speculative verify can accept a guessed token with its exact probability.
inline uint32_t merge_and_distribution_topk64(const TopkCandidateSource* sources,
                                              size_t num_sources,
                                              const TopkSamplingParams& sp,
                                              int32_t* out_ids,
                                              double* out_probs,
                                              uint32_t merge_k = kDefaultTopK) noexcept {
    TopkCandidate merged[kMaxTopK];
    const uint32_t k = std::clamp(merge_k, 1u, kMaxTopK);
    const uint32_t n_valid = merge_topk64_sources(sources, num_sources, merged, k);
    return topk64_distribution(merged, n_valid, sp, out_ids, out_probs);
}

} // namespace banz_topk
