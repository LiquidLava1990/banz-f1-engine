// SPDX-License-Identifier: Apache-2.0
#pragma once
// Boot-Time BF16 MME + Multi-TPC Mean-Square Driver for DeepSeek V4.1 mHC Mixes
// (`tools/banz_dsv41_hc_mixes_mme.hpp`).
//
// Controls (default OFF so the exact FP32 TPC baseline stays bit-exact when unset):
//   - BANZ_DSV41_HC_MIXES_MME=1          : Replaces `mhc_pre_attn_collapse/banz_dsv4_hc_mixes_f32`
//                                          and `mhc_pre_ffn_collapse/banz_dsv4_hc_mixes_f32` on
//                                          prefill chunks (`rows >= min_rows`) with:
//                                            1. Native Gaudi 2 MME BF16 -> FP32 GEMM:
//                                                 `fn_bf16 [M=24, W=20480] @ x^T [W=20480, T] -> mixes [24, T]`
//                                               Writing directly in token-fastest `mixes_t [T, 24]` layout
//                                               expected by `mhc_sinkhorn_f32` (zero transpose kernel, zero
//                                               scratch HBM buffer!).
//                                            2. Existing 24-TPC `mhc_ms_bf16.o` (multi-TPC per-token mode,
//                                               0 SRFs, compensated 0-ULP FP32 sum) for `ms[T]` when
//                                               `flags & 1 != 0`.
//   - BANZ_DSV41_HC_MIXES_MME_MIN_ROWS=N : Minimum launch row bucket (default 5; accepts 1..4096)
//                                          to dispatch on MME instead of the FP32 TPC kernel.
//   - BANZ_DSV41_HC_MIXES_INLINE=0|1     : Inline-expand into enclosing StepExecutor PreparedChain
//                                          via `expand_op_into_chain` when `rows >= inline_min_rows`
//                                          (default 1; set 0 to force standalone `run_op` fallback).
//   - BANZ_DSV41_HC_MIXES_INLINE_MIN_ROWS=N : Minimum row bucket for inline chain expansion
//                                             (default 1; accepts 1..4096 so decode buckets b=1..24
//                                             also stay inline with zero chain breaks).
//   - BANZ_DSV41_HC_MIXES_OVERLAP=0|1    : Run MME `fn_bf16 @ x^T` and TPC `mhc_ms_bf16` concurrently
//                                          in the same barrier group (`kChainOpSameGroupAsPrev`) and
//                                          emit the immediately following Sinkhorn consumer with
//                                          `kWaitAll` (default 1; set 0 for serial `kWaitMme`).
//   - BANZ_DSV41_HC_MIXES_FUSE_SINKHORN=0|1 : Fuse `mhc_sinkhorn_f32` directly into the following
//                                          `banz_dsv4_hc_norm_q32_bf16` (`flags |= 16`, 12 tensors,
//                                          7 SRFs), eliminating 80 Sinkhorn TPC launches + 80 GPU
//                                          barriers per forward step across all buckets while
//                                          preserving W15B MME+TPC overlap and dense_fp8 skip-quant
//                                          (`flags | 8`) (default 1; set 0 for standalone Sinkhorn).
//   - BANZ_DSV41_HC_MIXES_FUSE_MS_POST=0|1 : Upgrade the immediately preceding `mhc_ms_post_bf16`
//                                          producer of `r0`'s `x` stream (`mhc_post_mixer_scatter`
//                                          and non-Engram `mhc_post_ffn_scatter`, `rows >= 1`) to
//                                          `mode=3` (P6-15 fused `ms_out[t]` accumulation), omitting
//                                          `mhc_ms_bf16` completely so `r0` emits ONLY the BF16 MME
//                                          GEMM and `r2` (`hc_norm`) waits on `kWaitMme` (zero TPC
//                                          wait barrier, -77 launches & -6.16 GiB HBM reads on 2K;
//                                          default 1, set 0 to disable).
//   - BANZ_DSV41_HC_MIXES_SUPER_POST_NORM=0|1 : Post-to-Next-Pre Super-Kernel (default 1, set 0
//                                          to opt out). Upgrades immediate `mhc_ms_post_bf16`
//                                          producers (`rows >= SUPER_MIN_ROWS`) to `mode=4` (or
//                                          Direct-RX `mode=0x34`), computing `y_streams` + `ms_out` +
//                                          next-sublayer `hc_pre` collapse + RMSNorm + Q32/FP8 IN ONE
//                                          PASS (zero `y_streams` HBM re-read -> -6.16 GiB/step on
//                                          2K!), absorbing `mhc_pre_*_collapse/hc_norm_q32_bf16`, and
//                                          optionally fusing `mhc_pre_attn_collapse/mhc_sinkhorn_f32`
//                                          into `mla_q_norm` (`flags |= 16`, B2B MME with `mla_qkv_a_proj`).
//   - BANZ_DSV41_HC_MIXES_SUPER_MIN_ROWS=N : Minimum row bucket for Super-Kernel activation
//                                          (default 1; accepts 1..4096; still gated by MME min_rows).
//   - BANZ_DSV41_HC_MIXES_SUPER_FUSE_Q_SINK=0|1 : When `SUPER_POST_NORM=1`, fuse absorbed
//                                          `mhc_pre_attn_collapse/mhc_sinkhorn_f32` into the layer's
//                                          following `mla_q_norm` (`flags |= 16`, default 1).
//
// HBM footprint (DeepSeek V4.1 1214: 40 layers x 2 stages = 80 weights, M=24, W=20480):
//   - 80 * 24 * 20480 * 2 B = 78,643,200 B (75.00 MiB) + 400 KiB disjoint mixes/ms scratch tail
//     in one contiguous 256B-aligned slab (75.39 MiB total).
//   - Zero new TPC ELF (reuses resident `mhc_ms_bf16.o` and `banz_dsv4_hc_norm_q32_bf16.o`).

#include "banz_dsv41_roce_fp32.hpp"

#include "banz/dsv41_driver.hpp"
#include "banz/dsv41_weights.hpp"
#include "banz/native_mme_desc.hpp"
#include "banz/step_executor.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace banz::dsv41 {

inline constexpr const char* kDsv41MhcMsKernelFile        = "mhc_ms_bf16.o";
inline constexpr const char* kDsv41MhcMsKernelName        = "mhc_ms_bf16";
inline constexpr const char* kDsv41MhcPostKernelName      = "mhc_ms_post_bf16";
inline constexpr const char* kDsv41MhcSinkhornKernelName  = "mhc_sinkhorn_f32";
inline constexpr const char* kDsv41HcMixesTpcKernelName   = "banz_dsv4_hc_mixes_f32";
inline constexpr const char* kDsv41HcNormKernelName       = "banz_dsv4_hc_norm_q32_bf16";
inline constexpr const char* kHcMixesPreAttnOpName        = "mhc_pre_attn_collapse/banz_dsv4_hc_mixes_f32";
inline constexpr const char* kHcMixesPreFfnOpName         = "mhc_pre_ffn_collapse/banz_dsv4_hc_mixes_f32";
inline constexpr const char* kHcSinkhornPreAttnOpName     = "mhc_pre_attn_collapse/mhc_sinkhorn_f32";
inline constexpr const char* kHcSinkhornPreFfnOpName      = "mhc_pre_ffn_collapse/mhc_sinkhorn_f32";
inline constexpr const char* kHcNormPreAttnOpName         = "mhc_pre_attn_collapse/banz_dsv4_hc_norm_q32_bf16";
inline constexpr const char* kHcNormPreFfnOpName          = "mhc_pre_ffn_collapse/banz_dsv4_hc_norm_q32_bf16";
inline constexpr const char* kHcPostMixerOpName           = "mhc_post_mixer_scatter/mhc_ms_post_bf16";
inline constexpr const char* kHcPostAttnOpName            = "mhc_post_attn_scatter/mhc_ms_post_bf16";
inline constexpr const char* kHcPostFfnOpName             = "mhc_post_ffn_scatter/mhc_ms_post_bf16";
inline constexpr uint32_t    kHcNormFlagFusedSinkhorn     = 16u;
inline constexpr uint32_t    kHcNormFlagDualF8            = 32u;
inline constexpr uint32_t    kHcMixesDefaultMinRows       = 5u;
inline constexpr uint32_t    kHcMixesInlineMinRowsDefault = 1u;
inline constexpr uint32_t    kHcMixesFuseMsPostMinRows    = 1u;
inline constexpr uint32_t    kHcMixesSuperMinRowsDefault  = 1u;
inline constexpr uint32_t    kHcMixesSuperMaxHidden       = 6144u;
inline constexpr uint32_t    kHcMixesMaxMinRows           = 4096u;
inline constexpr const char* kHcMixesQkvAOpName           = "mla_qkv_a_proj";
inline constexpr const char* kHcMixesQNormOpName          = "mla_q_norm";

inline bool hc_mixes_mme_on() noexcept {
    const char* v = std::getenv("BANZ_DSV41_HC_MIXES_MME");
    return v != nullptr && std::strcmp(v, "1") == 0;
}

inline uint32_t hc_mixes_mme_min_rows() noexcept {
    const char* v = std::getenv("BANZ_DSV41_HC_MIXES_MME_MIN_ROWS");
    if (v != nullptr && v[0] != '\0') {
        char* end = nullptr;
        const unsigned long parsed = std::strtoul(v, &end, 10);
        if (end != v && *end == '\0' && parsed >= 1ul && parsed <= kHcMixesMaxMinRows) {
            return static_cast<uint32_t>(parsed);
        }
    }
    return kHcMixesDefaultMinRows;
}

inline bool hc_mixes_inline_on() noexcept {
    const char* v = std::getenv("BANZ_DSV41_HC_MIXES_INLINE");
    return v == nullptr || std::strcmp(v, "0") != 0;
}

inline uint32_t hc_mixes_inline_min_rows() noexcept {
    const char* v = std::getenv("BANZ_DSV41_HC_MIXES_INLINE_MIN_ROWS");
    if (v != nullptr && v[0] != '\0') {
        char* end = nullptr;
        const unsigned long parsed = std::strtoul(v, &end, 10);
        if (end != v && *end == '\0' && parsed >= 1ul && parsed <= kHcMixesMaxMinRows) {
            return static_cast<uint32_t>(parsed);
        }
    }
    return kHcMixesInlineMinRowsDefault;
}

inline bool hc_mixes_overlap_on() noexcept {
    const char* v = std::getenv("BANZ_DSV41_HC_MIXES_OVERLAP");
    return v == nullptr || std::strcmp(v, "0") != 0;
}

inline bool hc_mixes_fuse_sinkhorn_on() noexcept {
    const char* v = std::getenv("BANZ_DSV41_HC_MIXES_FUSE_SINKHORN");
    return v == nullptr || std::strcmp(v, "0") != 0;
}

inline bool hc_mixes_fuse_ms_post_on() noexcept {
    const char* v = std::getenv("BANZ_DSV41_HC_MIXES_FUSE_MS_POST");
    return v == nullptr || std::strcmp(v, "0") != 0;
}

inline bool hc_mixes_super_post_norm_on() noexcept {
    const char* v = std::getenv("BANZ_DSV41_HC_MIXES_SUPER_POST_NORM");
    return v != nullptr && std::strcmp(v, "1") == 0;
}

inline uint32_t hc_mixes_super_min_rows() noexcept {
    const char* v = std::getenv("BANZ_DSV41_HC_MIXES_SUPER_MIN_ROWS");
    if (v != nullptr && v[0] != '\0') {
        char* end = nullptr;
        const unsigned long parsed = std::strtoul(v, &end, 10);
        if (end != v && *end == '\0' && parsed >= 1ul && parsed <= kHcMixesMaxMinRows) {
            return static_cast<uint32_t>(parsed);
        }
    }
    return kHcMixesSuperMinRowsDefault;
}

inline bool hc_mixes_super_fuse_q_sink_on() noexcept {
    const char* v = std::getenv("BANZ_DSV41_HC_MIXES_SUPER_FUSE_Q_SINK");
    return v == nullptr || std::strcmp(v, "0") != 0;
}

inline bool hc_mixes_step_family_timing_on() noexcept {
    const char* v = std::getenv("BANZ_STEP_FAMILY_TIMING");
    return v != nullptr && std::strcmp(v, "1") == 0;
}

inline bool hc_mixes_should_inline_expand(uint32_t rows) noexcept {
    return hc_mixes_inline_on() && rows >= hc_mixes_inline_min_rows();
}

inline bool is_hc_mixes_op_name(std::string_view op_name) noexcept {
    return op_name == kHcMixesPreAttnOpName || op_name == kHcMixesPreFfnOpName;
}

inline bool is_mhc_post_scatter_op_name(std::string_view op_name) noexcept {
    return op_name == kHcPostMixerOpName || op_name == kHcPostAttnOpName || op_name == kHcPostFfnOpName;
}

inline bool is_matching_hc_sinkhorn_op(std::string_view mixes_op, std::string_view next_op) noexcept {
    return (mixes_op == kHcMixesPreAttnOpName && next_op == kHcSinkhornPreAttnOpName) ||
           (mixes_op == kHcMixesPreFfnOpName && next_op == kHcSinkhornPreFfnOpName);
}

inline bool is_matching_hc_norm_op(std::string_view sink_op, std::string_view norm_op) noexcept {
    return (sink_op == kHcSinkhornPreAttnOpName && norm_op == kHcNormPreAttnOpName) ||
           (sink_op == kHcSinkhornPreFfnOpName && norm_op == kHcNormPreFfnOpName);
}

// Builds the `WeightAddrs::params` key `"L<layer>.mhc_pre_<stage>_collapse|fn"` for a layer and op name.
// Accepts either full `"mhc_pre_<stage>_collapse/banz_dsv4_hc_mixes_f32"` or prefix `"mhc_pre_<stage>_collapse"`.
inline std::string hc_mixes_param_key(int32_t layer_idx, std::string_view op_name) {
    if (layer_idx < 0) return {};
    const size_t slash = op_name.find('/');
    const std::string_view base = (slash == std::string_view::npos) ? op_name : op_name.substr(0u, slash);
    if (base != "mhc_pre_attn_collapse" && base != "mhc_pre_ffn_collapse") {
        return {};
    }
    std::string out = "L";
    out += std::to_string(layer_idx);
    out.push_back('.');
    out.append(base.data(), base.size());
    out += "|fn";
    return out;
}

// IEEE-754 Round-to-Nearest-Even (RHNE) FP32 -> BF16 conversion preserving Inf, signed zero, and quiet NaN.
inline uint16_t hc_mixes_f32_to_bf16_rhne(float v) noexcept {
    uint32_t u = 0u;
    std::memcpy(&u, &v, sizeof(u));
    if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0u) {
        return static_cast<uint16_t>((u >> 16u) | 0x0040u);
    }
    const uint32_t lsb  = (u >> 16u) & 1u;
    const uint32_t bias = 0x00007FFFu + lsb;
    return static_cast<uint16_t>((u + bias) >> 16u);
}

// Launch builder for `mhc_ms_bf16.o` (0 SRFs, 2 tensors: BF16 `x [width, rows]` -> FP32 `ms [rows]`).
// Uses the multi-TPC per-token contract (`grid={rows, 1, 2}, box={ceil(rows/24), 1, 2}`) for `rows >= 2`
// so all 24 TPC cores execute in 1 wave with 256B-aligned coalesced stores and zero cache-line false sharing.
inline ::ge::TpcLaunchParams make_hc_mixes_ms_launch(uint64_t kernel_va,
                                                     uint64_t code_hash,
                                                     bool small_vlm,
                                                     uint64_t x_bf16_va,
                                                     uint64_t ms_f32_va,
                                                     uint32_t width,
                                                     uint32_t rows) {
    ::ge::TpcLaunchParams p{};
    p.kernel_text_hbm_va = kernel_va;
    p.code_hash          = code_hash;
    p.small_vlm          = small_vlm;
    if (rows >= 2u) {
        p.grid_size[0] = rows;
        p.grid_size[1] = 1u;
        p.grid_size[2] = 2u;
        p.box_size[0]  = std::max(1u, (rows + banz::kG2DefaultTpcCores - 1u) / banz::kG2DefaultTpcCores);
        p.box_size[1]  = 1u;
        p.box_size[2]  = 2u;
    } else {
        p.grid_size[0] = 1u;
        p.grid_size[1] = 1u;
        p.grid_size[2] = 1u;
        p.box_size[0]  = 1u;
        p.box_size[1]  = 1u;
        p.box_size[2]  = 1u;
    }
    p.tensors.reserve(2u);
    p.tensors.push_back(::ge::make_tpc_tensor_2d(x_bf16_va, ::ge::kTpcDtBf16, width, rows));
    p.tensors.push_back(::ge::make_tpc_tensor_2d(ms_f32_va, ::ge::kTpcDtFp32, rows, 1u));
    return p;
}

// Compiles and validates the native Gaudi 2 MME BF16 -> FP32 template for:
//   `fn_bf16 [M=mixes, K=width] @ x^T [K=width, N=rows] -> mixes_t [M=mixes, N=rows]` (FP32, trans_b = 1).
inline std::optional<::ge::MmeDescriptorTemplate> compile_hc_mixes_mme_template(
    uint32_t mixes,
    uint32_t width,
    uint32_t rows,
    std::string* err = nullptr) {
    if (mixes == 0u || width == 0u || rows == 0u) {
        if (err != nullptr) *err = "hc_mixes_mme: zero GEMM dimension";
        return std::nullopt;
    }
    if ((width % 64u) != 0u || (mixes % 2u) != 0u) {
        if (err != nullptr) {
            *err = "hc_mixes_mme: unsupported alignment (need width % 64 == 0 and mixes % 2 == 0, got mixes=" +
                   std::to_string(mixes) + ", width=" + std::to_string(width) + ")";
        }
        return std::nullopt;
    }
    constexpr uint64_t kMaxI32 = static_cast<uint64_t>(std::numeric_limits<int32_t>::max());
    if (uint64_t(rows) * uint64_t(width) > kMaxI32 ||
        uint64_t(mixes) * uint64_t(width) > kMaxI32 ||
        uint64_t(mixes) * uint64_t(rows) > kMaxI32) {
        if (err != nullptr) *err = "hc_mixes_mme: tensor exceeds 32-bit Gaudi 2 MME coordinate range";
        return std::nullopt;
    }

    ::ge::MmeShapeKey key{};
    key.m         = mixes;
    key.k         = width;
    key.n         = rows;
    key.batch     = 1u;
    key.dtype     = ::ge::MmeDType::BF16;
    key.out_dtype = ::ge::MmeDType::FP32;
    key.trans_a   = 0u;
    key.trans_b   = 1u;

    ::ge::NativeMmeOptions opts{};
    opts.mem_a           = ::ge::MmeMemorySpace::HBM;
    opts.mem_b           = ::ge::MmeMemorySpace::HBM;
    opts.mem_c           = ::ge::MmeMemorySpace::HBM;
    opts.enable_sb_reuse = true;

    auto res = ::ge::compile_gaudi2_mme_descriptor(key, opts);
    if (!res.ok || res.tmpl.descs.empty()) {
        if (err != nullptr) *err = "hc_mixes_mme: MME compile failed: " + res.error;
        return std::nullopt;
    }
    std::string verr;
    if (!::ge::validate_gaudi2_mme_desc(res.tmpl, &verr, /*single_engine_independent=*/false)) {
        if (err != nullptr) *err = "hc_mixes_mme: MME validate failed: " + verr;
        return std::nullopt;
    }
    return std::move(res.tmpl);
}

// Per-rank boot-time BF16 `hc_fn` weight cache, MME template cache, and inline/standalone
// dispatcher replacing `banz_dsv4_hc_mixes_f32` on large-row prefill chunks.
struct HcMixesMmeCache {
    using TpcParamsCb = std::function<bool(const ::banz::OpDispatchRecord&, ::ge::TpcLaunchParams&, std::string*)>;

    struct WeightEntry {
        std::string param_key;            // "L<layer>.mhc_pre_<stage>_collapse|fn"
        uint64_t    src_f32_va     = 0ULL; // Original FP32 [mixes, width] VA in WeightAddrs::params
        uint64_t    weight_bf16_va = 0ULL; // Converted BF16 [mixes, width] VA in contiguous HBM slab
        uint32_t    mixes          = 0u;   // M = (2 + hc_mult) * hc_mult (24)
        uint32_t    width          = 0u;   // K = hc_mult * hidden (20480)
    };

    struct ResolvedOpArgs {
        const WeightEntry* entry    = nullptr;
        uint64_t           x_va     = 0ULL;
        uint64_t           mixes_va = 0ULL;
        uint64_t           ms_va    = 0ULL;
        uint32_t           mixes    = 0u;
        uint32_t           width    = 0u;
        uint32_t           rows     = 0u;
        bool               write_ms = true;
    };

    struct MmeKey {
        uint32_t mixes = 0u;
        uint32_t width = 0u;
        uint32_t rows  = 0u;

        bool operator==(const MmeKey& o) const noexcept {
            return mixes == o.mixes && width == o.width && rows == o.rows;
        }
    };

    struct MmeKeyHash {
        size_t operator()(const MmeKey& k) const noexcept {
            uint64_t h = 14695981039346656037ULL;
            auto mix = [&](uint64_t v) noexcept {
                h ^= v;
                h *= 1099511628211ULL;
            };
            mix(k.mixes);
            mix(k.width);
            mix(k.rows);
            return static_cast<size_t>(h);
        }
    };

    struct OpChainKey {
        uint64_t    plan_key  = 0ULL;
        int32_t     layer_idx = -1;
        uint32_t    rows      = 0u;
        uint8_t     flags     = 0u;
        std::string op_name;

        bool operator==(const OpChainKey& o) const noexcept {
            return plan_key == o.plan_key && layer_idx == o.layer_idx && rows == o.rows &&
                   flags == o.flags && op_name == o.op_name;
        }
    };

    struct OpChainKeyHash {
        size_t operator()(const OpChainKey& k) const noexcept {
            uint64_t h = 14695981039346656037ULL;
            auto mix = [&](uint64_t v) noexcept {
                h ^= v;
                h *= 1099511628211ULL;
            };
            mix(k.plan_key);
            mix(static_cast<uint64_t>(static_cast<uint32_t>(k.layer_idx)));
            mix((uint64_t(k.rows) << 8u) | uint64_t(k.flags));
            for (char c : k.op_name) mix(static_cast<uint8_t>(c));
            return static_cast<size_t>(h);
        }
    };

    // Resident `mhc_ms_bf16.o` kernel (borrowed from RankDriver's registry or loaded from elfs_dir)
    // and optional borrowed metadata for `mhc_sinkhorn_f32`, `banz_dsv4_hc_norm_q32_bf16`, and
    // `banz_dsv4_hc_mixes_f32` (for MME+TPC overlap and fused Sinkhorn-into-norm dispatch).
    RoceFp32Kernel ms_kernel{};
    bool           ms_borrowed            = false;
    uint64_t       ms_va                  = 0ULL;
    uint64_t       ms_hash                = 0ULL;
    bool           ms_small_vlm           = false;
    uint64_t       sinkhorn_va            = 0ULL;
    uint64_t       sinkhorn_hash          = 0ULL;
    bool           sinkhorn_small_vlm     = false;
    bool           sinkhorn_ready         = false;
    uint64_t       hc_norm_va             = 0ULL;
    uint64_t       hc_norm_hash           = 0ULL;
    bool           hc_norm_small_vlm      = false;
    bool           hc_norm_ready          = false;
    uint64_t       hc_mixes_tpc_va        = 0ULL;
    uint64_t       hc_mixes_tpc_hash      = 0ULL;
    bool           hc_mixes_tpc_small_vlm = false;
    bool           hc_mixes_tpc_ready     = false;
    uint64_t       mhc_post_va            = 0ULL;
    uint64_t       mhc_post_hash          = 0ULL;
    bool           mhc_post_small_vlm     = false;
    bool           mhc_post_ready         = false;
    bool           kernels_tried          = false;
    bool           kernels_ready          = false;

    // Single contiguous HBM slab holding all converted BF16 `hc_fn [mixes, width]` matrices plus
    // a 400 KiB 256B-aligned disjoint scratch tail for `mixes_t [<=4096, 24]` + `ms [<=4096]`.
    ::ge::HbmAlloc weight_alloc{};
    uint64_t       weight_alloc_bytes  = 0ULL;
    uint64_t       src_f32_bytes       = 0ULL;
    uint64_t       scratch_mixes_va    = 0ULL;
    uint64_t       scratch_mixes_bytes = 0ULL;
    uint64_t       scratch_ms_va       = 0ULL;
    uint64_t       scratch_ms_bytes    = 0ULL;
    uint32_t       model_mixes         = 0u;
    uint32_t       model_width         = 0u;
    size_t         num_weights         = 0u;

    uint64_t       epoch                     = 0ULL;
    uint64_t       fuse_logged_rows_mask     = 0ULL;
    uint64_t       fuse_ms_logged_rows_mask  = 0ULL;
    uint64_t       super_logged_rows_mask    = 0ULL;
    uint64_t       ffn_dual_f8_va            = 0ULL;
    uint64_t       ffn_dual_f8_bytes         = 0ULL;
    uint32_t       init_rank                 = 0u;
    bool           ready                     = false;

    static constexpr uint8_t kRoleNone             = 0u;
    static constexpr uint8_t kRoleExpandSerial     = 1u;
    static constexpr uint8_t kRoleExpandOverlap    = 2u;
    static constexpr uint8_t kRoleOverlapSinkhorn  = 3u;
    static constexpr uint8_t kRoleReplaceOnly      = 4u;
    static constexpr uint8_t kRoleFusedSinkhorn    = 5u;
    static constexpr uint8_t kRoleFusedNormOverlap = 6u;
    static constexpr uint8_t kRoleFusedNormSerial  = 7u;
    static constexpr uint8_t kRoleTpcMixRedirect   = 8u;
    static constexpr uint8_t kRoleExpandMmeOnly    = 9u;
    static constexpr uint8_t kRoleReplaceMmeOnly   = 10u;
    static constexpr uint8_t kRoleFusedMsPost      = 11u;
    static constexpr uint8_t kRoleSuperPostNorm    = 12u;
    static constexpr uint8_t kRoleSuperNormAbsorb  = 13u;
    static constexpr uint8_t kRoleSuperSinkhorn    = 14u;
    static constexpr uint8_t kRoleSuperQNormSink   = 15u;

    struct FusedOpEntry {
        uint64_t              sig = 0ULL;
        ::ge::TpcLaunchParams tpc{};
    };

    struct OverlapPlanKey {
        uint64_t plan_key        = 0ULL;
        uint64_t tpc_bind_key    = 0ULL;
        uint64_t hc_norm_va      = 0ULL;
        uint64_t mhc_post_va     = 0ULL;
        size_t   op_count        = 0u;
        uint32_t rows            = 0u;
        uint32_t min_rows        = 0u;
        uint32_t inline_min_rows = 0u;
        uint16_t flags           = 0u;

        bool operator==(const OverlapPlanKey& o) const noexcept {
            return plan_key == o.plan_key && tpc_bind_key == o.tpc_bind_key &&
                   hc_norm_va == o.hc_norm_va && mhc_post_va == o.mhc_post_va &&
                   op_count == o.op_count && rows == o.rows &&
                   min_rows == o.min_rows && inline_min_rows == o.inline_min_rows && flags == o.flags;
        }
    };

    struct OverlapPlanKeyHash {
        size_t operator()(const OverlapPlanKey& k) const noexcept {
            uint64_t h = 14695981039346656037ULL;
            auto mix = [&](uint64_t v) noexcept {
                h ^= v;
                h *= 1099511628211ULL;
            };
            mix(k.plan_key);
            mix(k.tpc_bind_key);
            mix(k.hc_norm_va);
            mix(k.mhc_post_va);
            mix(static_cast<uint64_t>(k.op_count));
            mix((uint64_t(k.rows) << 32u) | uint64_t(k.min_rows));
            mix((uint64_t(k.inline_min_rows) << 16u) | uint64_t(k.flags));
            return static_cast<size_t>(h);
        }
    };

    struct OverlapPlanIndex {
        uint64_t                  epoch = 0ULL;
        std::vector<uint8_t>      role_by_dispatch;
        std::vector<uint8_t>      use_scratch_by_dispatch;
        std::vector<int32_t>      fused_idx_by_dispatch;
        std::vector<uint64_t>     post_ms_va_by_dispatch;
        std::vector<FusedOpEntry> fused_entries;
        std::unordered_map<int32_t, std::pair<uint64_t, uint64_t>> ffn_dual_f8_by_layer;

        uint8_t role_for(const ::banz::OpDispatchRecord& rec) const noexcept {
            return rec.dispatch_idx < role_by_dispatch.size() ? role_by_dispatch[rec.dispatch_idx] : kRoleNone;
        }

        bool use_scratch_for(const ::banz::OpDispatchRecord& rec) const noexcept {
            return rec.dispatch_idx < use_scratch_by_dispatch.size() &&
                   use_scratch_by_dispatch[rec.dispatch_idx] != 0u;
        }

        const FusedOpEntry* fused_entry_for(const ::banz::OpDispatchRecord& rec) const noexcept {
            if (rec.dispatch_idx >= fused_idx_by_dispatch.size()) return nullptr;
            const int32_t idx = fused_idx_by_dispatch[rec.dispatch_idx];
            return (idx >= 0 && static_cast<size_t>(idx) < fused_entries.size())
                       ? &fused_entries[static_cast<size_t>(idx)]
                       : nullptr;
        }

        uint64_t post_ms_va_for(uint32_t dispatch_idx) const noexcept {
            return dispatch_idx < post_ms_va_by_dispatch.size() ? post_ms_va_by_dispatch[dispatch_idx] : 0ULL;
        }
    };

    const OverlapPlanIndex* last_installed_plan = nullptr;

    // Returns the target `ms_out` HBM VA (non-zero) iff `dispatch_idx` is a `mhc_ms_post_bf16`
    // scatter op upgraded to `mode=3` in the most recently installed step plan. Downstream
    // Direct-RX hooks on `mhc_post_mixer_scatter` consult this to preserve `base_mode = 3`
    // (`mode = 0x33`), `T5 = ms_out_va`, and `grid = {1, rows, 1}` when fusing 4-rank peer reduction.
    uint64_t ms_out_va_for_post_op(uint32_t dispatch_idx) const noexcept {
        return last_installed_plan != nullptr ? last_installed_plan->post_ms_va_for(dispatch_idx) : 0ULL;
    }

    // Returns the pre-built `mode=4` Super-Kernel `FusedOpEntry` (13 or 14 tensors, 3 SRFs) iff
    // `dispatch_idx` is a `mhc_ms_post_bf16` scatter op upgraded to `kRoleSuperPostNorm` in the
    // most recently installed step plan. Downstream Direct-RX hooks use this + `patch_super_post_direct_rx`
    // to fuse 4-rank peer reduction directly into `mode = 0x34`!
    const FusedOpEntry* super_post_entry_for_post_op(uint32_t dispatch_idx) const noexcept {
        if (last_installed_plan == nullptr ||
            dispatch_idx >= last_installed_plan->role_by_dispatch.size() ||
            last_installed_plan->role_by_dispatch[dispatch_idx] != kRoleSuperPostNorm) {
            return nullptr;
        }
        const int32_t idx = (dispatch_idx < last_installed_plan->fused_idx_by_dispatch.size())
                                ? last_installed_plan->fused_idx_by_dispatch[dispatch_idx]
                                : -1;
        return (idx >= 0 && static_cast<size_t>(idx) < last_installed_plan->fused_entries.size())
                   ? &last_installed_plan->fused_entries[static_cast<size_t>(idx)]
                   : nullptr;
    }

    // Optional dual-emit FFN FP8 scratch slab (`dense_fp8.get_ffn_dual_f8_slab`) enabling
    // `mhc_post_mixer_scatter` (`mode=4`, `T13`, `norm_flags |= 32`) to emit BF16 `ffn_in_q8`
    // (for VMOE/CompactMoE) AND FP8_143 + FP32 row_scale (for `dsv4_shared_up`) in ONE pass.
    void set_ffn_dual_f8_scratch(uint64_t va, uint64_t bytes) noexcept {
        ffn_dual_f8_va    = va;
        ffn_dual_f8_bytes = bytes;
    }

    bool lookup_ffn_dual_f8(int32_t layer_idx, uint64_t& out_f8_va, uint64_t& out_rs_va) const noexcept {
        if (last_installed_plan == nullptr) return false;
        const auto it = last_installed_plan->ffn_dual_f8_by_layer.find(layer_idx);
        if (it == last_installed_plan->ffn_dual_f8_by_layer.end()) return false;
        out_f8_va = it->second.first;
        out_rs_va = it->second.second;
        return true;
    }

    const std::unordered_map<int32_t, std::pair<uint64_t, uint64_t>>* ffn_dual_f8_map() const noexcept {
        return (last_installed_plan != nullptr && !last_installed_plan->ffn_dual_f8_by_layer.empty())
                   ? &last_installed_plan->ffn_dual_f8_by_layer
                   : nullptr;
    }

    // Patches a pre-built `mode=4` Super-Kernel `TpcLaunchParams` (13 or 14 tensors, 3 SRFs)
    // to fuse 4-rank Direct-RX peer reduction (`mode = 0x34`, `T1 = rank_va[0]`, `T6..T8 = rank_va[1..3]`).
    static bool patch_super_post_direct_rx(::ge::TpcLaunchParams& tp,
                                           const uint64_t rank_va[4]) noexcept {
        if (tp.tensors.size() < 13u || tp.srfs.size() < 3u || (tp.srfs[0] & 0x0Fu) != 4u) {
            return false;
        }
        set_tensor_va(tp.tensors[1], rank_va[0]);
        set_tensor_va(tp.tensors[6], rank_va[1]);
        set_tensor_va(tp.tensors[7], rank_va[2]);
        set_tensor_va(tp.tensors[8], rank_va[3]);
        tp.srfs[0] = (tp.srfs[0] & 0x0Fu) | (3u << 4u);
        return true;
    }

    std::unordered_map<std::string, WeightEntry>                by_key;
    std::unordered_map<uint64_t, std::string>                   key_by_src_va;
    std::unordered_map<MmeKey, ::ge::MmeDescriptorTemplate, MmeKeyHash> mme_templates;
    std::unordered_map<OpChainKey, ::ge::PreparedChain, OpChainKeyHash> op_chains;
    std::unordered_map<OverlapPlanKey, OverlapPlanIndex, OverlapPlanKeyHash> overlap_plans;

    static ::ge::TpcTensorDataType tensor_dtype(const ::ge::BlockTpcTensor& t) noexcept {
        return static_cast<::ge::TpcTensorDataType>(t.tensor_config & 0xFu);
    }

    static uint64_t tensor_va(const ::ge::BlockTpcTensor& t) noexcept {
        return static_cast<uint64_t>(t.base_addr_low) | (static_cast<uint64_t>(t.base_addr_high) << 32u);
    }

    static void set_tensor_va(::ge::BlockTpcTensor& t, uint64_t va) noexcept {
        t.base_addr_low  = static_cast<uint32_t>(va & 0xFFFFFFFFULL);
        t.base_addr_high = static_cast<uint32_t>(va >> 32u);
    }

    static bool ranges_overlap(uint64_t a0, uint64_t a_sz, uint64_t b0, uint64_t b_sz) noexcept {
        return (a_sz > 0ULL && b_sz > 0ULL) && (a0 < b0 + b_sz) && (b0 < a0 + a_sz);
    }

    static uint64_t tensor_span_bytes(const ::ge::BlockTpcTensor& t) noexcept {
        uint64_t elem_b = 4ULL;
        const auto dt = tensor_dtype(t);
        if (dt == ::ge::kTpcDtBf16) elem_b = 2ULL;
        else if (dt == ::ge::kTpcDtFp8_143 || dt == ::ge::kTpcDtUint8) elem_b = 1ULL;
        uint64_t span = std::max<uint64_t>(1ULL, t.dim_0_size);
        if (t.dim_1_size > 1u) span += uint64_t(t.dim_1_size - 1u) * std::max<uint64_t>(1ULL, t.dim_1_stride);
        if (t.dim_2_size > 1u) span += uint64_t(t.dim_2_size - 1u) * std::max<uint64_t>(1ULL, t.dim_2_stride);
        if (t.dim_3_size > 1u) span += uint64_t(t.dim_3_size - 1u) * std::max<uint64_t>(1ULL, t.dim_3_stride);
        if (t.dim_4_size > 1u) span += uint64_t(t.dim_4_size - 1u) * std::max<uint64_t>(1ULL, t.dim_4_stride);
        return span * elem_b;
    }

    static uint64_t compute_tpc_sig(uint64_t tag, const ::ge::TpcLaunchParams& p) noexcept {
        uint64_t h = 14695981039346656037ULL;
        mix_sig(h, tag);
        mix_sig(h, p.kernel_text_hbm_va);
        mix_sig(h, p.code_hash);
        mix_sig(h, p.small_vlm ? 1ULL : 0ULL);
        for (uint32_t d = 0u; d < 5u; ++d) {
            mix_sig(h, (uint64_t(p.grid_size[d]) << 32u) | uint64_t(p.box_size[d]));
        }
        mix_sig(h, static_cast<uint64_t>(p.tensors.size()));
        for (const auto& t : p.tensors) {
            mix_sig(h, tensor_va(t));
            mix_sig(h, t.tensor_config);
            mix_sig(h, (uint64_t(t.dim_0_size) << 32u) | uint64_t(t.dim_1_size));
            mix_sig(h, (uint64_t(t.dim_2_size) << 32u) | uint64_t(t.dim_1_stride));
            mix_sig(h, static_cast<uint64_t>(t.dim_2_stride));
        }
        mix_sig(h, static_cast<uint64_t>(p.srfs.size()));
        for (uint32_t s : p.srfs) mix_sig(h, static_cast<uint64_t>(s));
        return h;
    }

    static void mix_sig(uint64_t& h, uint64_t v) noexcept {
        h ^= v;
        h *= 1099511628211ULL;
    }

    static void stamp_mme_b2b_footprint(::ge::ChainOpSpec& op,
                                        uint64_t a_lo, uint64_t a_bytes,
                                        uint64_t b_lo, uint64_t b_bytes,
                                        uint64_t c_lo, uint64_t c_bytes) noexcept {
        if (a_bytes == 0ULL || b_bytes == 0ULL || c_bytes == 0ULL) return;
        op.mme_b2b_reads[0]        = {a_lo, a_lo + a_bytes};
        op.mme_b2b_reads[1]        = {b_lo, b_lo + b_bytes};
        op.mme_b2b_read_count      = 2u;
        op.mme_b2b_writes[0]       = {c_lo, c_lo + c_bytes};
        op.mme_b2b_write_count     = 1u;
        op.mme_b2b_footprint_valid = true;
    }

    static bool read_hbm_bytes(::ge::DirectScalCard& dev,
                               uint64_t src_va,
                               void* dst,
                               uint64_t bytes,
                               std::string* err) {
        const uint64_t cap      = dev.scratch_bytes();
        void*          host_ptr = dev.scratch_host_ptr();
        const uint64_t host_va  = dev.scratch_dev_va();
        if (cap == 0ULL || host_ptr == nullptr || host_va == 0ULL) {
            if (err != nullptr) *err = "hc_mixes_mme: DirectScalCard scratch buffer unavailable for D2H";
            return false;
        }
        auto* out = static_cast<uint8_t*>(dst);
        for (uint64_t off = 0ULL; off < bytes; off += cap) {
            const uint64_t n = std::min<uint64_t>(cap, bytes - off);
            if (!dev.memcpy_d2h(host_va, src_va + off, n, nullptr, err)) return false;
            std::memcpy(out + off, host_ptr, static_cast<size_t>(n));
        }
        return true;
    }

    static bool write_hbm_bytes(::ge::DirectScalCard& dev,
                                uint64_t dst_va,
                                const void* src,
                                uint64_t bytes,
                                std::string* err) {
        const uint64_t cap      = dev.scratch_bytes();
        void*          host_ptr = dev.scratch_host_ptr();
        const uint64_t host_va  = dev.scratch_dev_va();
        if (cap == 0ULL || host_ptr == nullptr || host_va == 0ULL) {
            if (err != nullptr) *err = "hc_mixes_mme: DirectScalCard scratch buffer unavailable for H2D";
            return false;
        }
        const auto* in = static_cast<const uint8_t*>(src);
        for (uint64_t off = 0ULL; off < bytes; off += cap) {
            const uint64_t n = std::min<uint64_t>(cap, bytes - off);
            std::memcpy(host_ptr, in + off, static_cast<size_t>(n));
            if (!dev.memcpy_h2d(dst_va + off, host_va, n, nullptr, err)) return false;
        }
        return true;
    }

    uint64_t total_alloc_bytes() const noexcept { return weight_alloc_bytes; }

    const WeightEntry* find_by_key(const std::string& param_key) const noexcept {
        if (param_key.empty()) return nullptr;
        const auto it = by_key.find(param_key);
        return it == by_key.end() ? nullptr : &it->second;
    }

    const WeightEntry* find(int32_t layer_idx, std::string_view op_name, uint64_t src_f32_va = 0ULL) const {
        if (layer_idx >= 0) {
            if (const WeightEntry* e = find_by_key(hc_mixes_param_key(layer_idx, op_name))) {
                return e;
            }
        }
        if (src_f32_va != 0ULL) {
            if (const auto vit = key_by_src_va.find(src_f32_va); vit != key_by_src_va.end()) {
                return find_by_key(vit->second);
            }
        }
        return nullptr;
    }

    bool should_replace(const ::banz::OpDispatchRecord& rec,
                        uint32_t min_rows = hc_mixes_mme_min_rows()) const {
        if (!ready || !kernels_ready) return false;
        if (rec.op_kind != ::banz::StepOpKind::TPC) return false;
        if (rec.layer_idx < 0 || rec.rows < min_rows) return false;
        if (!is_hc_mixes_op_name(rec.op_name)) return false;
        return find(rec.layer_idx, rec.op_name) != nullptr;
    }

    static bool should_inline_expand(uint32_t rows) noexcept {
        return hc_mixes_should_inline_expand(rows);
    }

    bool should_inline_expand(const ::banz::OpDispatchRecord& rec,
                              uint32_t min_rows = hc_mixes_mme_min_rows()) const {
        return should_inline_expand(rec.rows) && should_replace(rec, min_rows);
    }

    bool ensure_kernels(::ge::DirectScalCard& dev,
                        RankDriver& driver,
                        const std::string& elfs_dir,
                        std::string* err = nullptr) {
        if (const ::ge::TpcKernelSlot* sslot = driver.registry().find(kDsv41MhcSinkhornKernelName);
            sslot != nullptr && sslot->loaded && sslot->hbm_va != 0ULL) {
            sinkhorn_va        = sslot->hbm_va;
            sinkhorn_hash      = sslot->code_hash != 0ULL ? sslot->code_hash : sslot->fnv1a_hash;
            sinkhorn_small_vlm = sslot->image.small_vlm;
            sinkhorn_ready     = true;
        } else {
            sinkhorn_va        = 0ULL;
            sinkhorn_hash      = 0ULL;
            sinkhorn_small_vlm = false;
            sinkhorn_ready     = false;
        }
        if (const ::ge::TpcKernelSlot* nslot = driver.registry().find(kDsv41HcNormKernelName);
            nslot != nullptr && nslot->loaded && nslot->hbm_va != 0ULL) {
            hc_norm_va        = nslot->hbm_va;
            hc_norm_hash      = nslot->code_hash != 0ULL ? nslot->code_hash : nslot->fnv1a_hash;
            hc_norm_small_vlm = nslot->image.small_vlm;
            hc_norm_ready     = true;
        } else {
            hc_norm_va        = 0ULL;
            hc_norm_hash      = 0ULL;
            hc_norm_small_vlm = false;
            hc_norm_ready     = false;
        }
        if (const ::ge::TpcKernelSlot* mslot = driver.registry().find(kDsv41HcMixesTpcKernelName);
            mslot != nullptr && mslot->loaded && mslot->hbm_va != 0ULL) {
            hc_mixes_tpc_va        = mslot->hbm_va;
            hc_mixes_tpc_hash      = mslot->code_hash != 0ULL ? mslot->code_hash : mslot->fnv1a_hash;
            hc_mixes_tpc_small_vlm = mslot->image.small_vlm;
            hc_mixes_tpc_ready     = true;
        } else {
            hc_mixes_tpc_va        = 0ULL;
            hc_mixes_tpc_hash      = 0ULL;
            hc_mixes_tpc_small_vlm = false;
            hc_mixes_tpc_ready     = false;
        }
        if (const ::ge::TpcKernelSlot* pslot = driver.registry().find(kDsv41MhcPostKernelName);
            pslot != nullptr && pslot->loaded && pslot->hbm_va != 0ULL) {
            mhc_post_va        = pslot->hbm_va;
            mhc_post_hash      = pslot->code_hash != 0ULL ? pslot->code_hash : pslot->fnv1a_hash;
            mhc_post_small_vlm = pslot->image.small_vlm;
            mhc_post_ready     = true;
        } else {
            mhc_post_va        = 0ULL;
            mhc_post_hash      = 0ULL;
            mhc_post_small_vlm = false;
            mhc_post_ready     = false;
        }

        if (kernels_ready) return true;
        if (kernels_tried) return false;
        kernels_tried = true;

        if (const ::ge::TpcKernelSlot* slot = driver.registry().find(kDsv41MhcMsKernelName);
            slot != nullptr && slot->loaded && slot->hbm_va != 0ULL) {
            ms_borrowed  = true;
            ms_va        = slot->hbm_va;
            ms_hash      = slot->code_hash != 0ULL ? slot->code_hash : slot->fnv1a_hash;
            ms_small_vlm = slot->image.small_vlm;
            kernels_ready = true;
            return true;
        }

        std::string lerr;
        if (!load_roce_kernel_file(dev, elfs_dir, kDsv41MhcMsKernelFile, ms_kernel, lerr)) {
            if (err != nullptr) *err = std::string("hc_mixes_mme: ") + lerr;
            return false;
        }
        ms_borrowed   = false;
        ms_va         = ms_kernel.dev_va();
        ms_hash       = ms_kernel.code_hash;
        ms_small_vlm  = ms_kernel.small_vlm;
        kernels_ready = true;
        return true;
    }

    // Boot-time FP32 -> BF16 RHNE conversion of all `mhc_pre_attn_collapse|fn` and
    // `mhc_pre_ffn_collapse|fn` weights in `addrs.params` into one contiguous HBM slab.
    bool init(::ge::DirectScalCard& dev,
              RankDriver& driver,
              const WeightAddrs& addrs,
              const std::string& elfs_dir,
              uint32_t rank,
              std::string* err = nullptr) {
        if (ready && epoch == dev.kernel_epoch()) return true;

        clear_weights_and_chains(dev);
        if (!ensure_kernels(dev, driver, elfs_dir, err)) {
            return false;
        }

        const auto& spec    = driver.graph().spec();
        const uint32_t hc   = spec.residual.hc_mult > 0u ? spec.residual.hc_mult : 4u;
        const uint32_t hid  = spec.hidden_size;
        const uint32_t wdim = hc * hid;
        const uint32_t mdim = (2u + hc) * hc;
        if (wdim == 0u || (wdim % 64u) != 0u || mdim == 0u || (mdim % 2u) != 0u) {
            if (err != nullptr) {
                *err = "hc_mixes_mme: unsupported model dims (hc_mult=" + std::to_string(hc) +
                       ", hidden=" + std::to_string(hid) + ")";
            }
            return false;
        }

        struct PlannedWeight {
            std::string param_key;
            uint64_t    src_f32_va = 0ULL;
            uint64_t    dst_off    = 0ULL;
        };

        const uint64_t elem_count   = uint64_t(mdim) * uint64_t(wdim);
        const uint64_t one_f32_bytes  = elem_count * sizeof(float);
        const uint64_t one_bf16_bytes = elem_count * sizeof(uint16_t);
        const uint64_t one_bf16_stride = detail::align_up_256(one_bf16_bytes);

        std::vector<PlannedWeight>   planned;
        std::unordered_set<std::string> seen_keys;
        std::unordered_map<uint64_t, uint64_t> off_by_src_va;
        uint64_t cur_off = 0ULL;

        auto maybe_add = [&](const std::string& key, uint64_t va) {
            if (va == 0ULL || !seen_keys.insert(key).second) return;
            PlannedWeight pw{};
            pw.param_key  = key;
            pw.src_f32_va = va;
            if (const auto oit = off_by_src_va.find(va); oit != off_by_src_va.end()) {
                pw.dst_off = oit->second;
            } else {
                pw.dst_off = cur_off;
                off_by_src_va.emplace(va, cur_off);
                cur_off += one_bf16_stride;
            }
            planned.push_back(std::move(pw));
        };

        for (const ::ge::LayerPlan& lp : driver.graph().layers()) {
            for (const char* stage : {"attn", "ffn"}) {
                const std::string key = "L" + std::to_string(lp.logical_layer_id) +
                                        ".mhc_pre_" + stage + "_collapse|fn";
                if (const auto it = addrs.params.find(key); it != addrs.params.end()) {
                    maybe_add(key, it->second);
                }
            }
        }
        // Catch any additional matching param slots not covered by logical_layer_id scan.
        for (const auto& [key, va] : addrs.params) {
            if (key.ends_with(".mhc_pre_attn_collapse|fn") || key.ends_with(".mhc_pre_ffn_collapse|fn")) {
                maybe_add(key, va);
            }
        }

        if (planned.empty()) {
            model_mixes = mdim;
            model_width = wdim;
            epoch       = dev.kernel_epoch();
            ready       = true;
            return true;
        }

        const auto t0 = std::chrono::steady_clock::now();

        const uint64_t sc_mixes_bytes = detail::align_up_256(
            uint64_t(kHcMixesMaxMinRows) * uint64_t(mdim) * sizeof(float));
        const uint64_t sc_ms_bytes    = detail::align_up_256(
            uint64_t(kHcMixesMaxMinRows) * sizeof(float));
        const uint64_t sc_mixes_off   = detail::align_up_256(cur_off);
        const uint64_t sc_ms_off      = sc_mixes_off + sc_mixes_bytes;
        const uint64_t total_alloc    = std::max<uint64_t>(sc_ms_off + sc_ms_bytes, 4096ULL);
        weight_alloc = dev.alloc_hbm(total_alloc, err);
        if (!weight_alloc.valid()) {
            clear_weights_and_chains(dev);
            return false;
        }

        std::vector<float>    h_f32(static_cast<size_t>(elem_count));
        std::vector<uint16_t> h_bf16(static_cast<size_t>(elem_count));
        std::unordered_set<uint64_t> uploaded_src_vas;

        by_key.reserve(planned.size());
        key_by_src_va.reserve(planned.size());

        for (const PlannedWeight& pw : planned) {
            const uint64_t dst_va = weight_alloc.dev_va + pw.dst_off;
            if (uploaded_src_vas.insert(pw.src_f32_va).second) {
                if (!read_hbm_bytes(dev, pw.src_f32_va, h_f32.data(), one_f32_bytes, err)) {
                    clear_weights_and_chains(dev);
                    return false;
                }
                for (size_t i = 0u; i < h_f32.size(); ++i) {
                    h_bf16[i] = hc_mixes_f32_to_bf16_rhne(h_f32[i]);
                }
                if (!write_hbm_bytes(dev, dst_va, h_bf16.data(), one_bf16_bytes, err)) {
                    clear_weights_and_chains(dev);
                    return false;
                }
            }

            WeightEntry entry{};
            entry.param_key      = pw.param_key;
            entry.src_f32_va     = pw.src_f32_va;
            entry.weight_bf16_va = dst_va;
            entry.mixes          = mdim;
            entry.width          = wdim;
            key_by_src_va.emplace(pw.src_f32_va, pw.param_key);
            by_key.emplace(pw.param_key, std::move(entry));
        }

        weight_alloc_bytes  = total_alloc;
        src_f32_bytes       = uint64_t(uploaded_src_vas.size()) * one_f32_bytes;
        scratch_mixes_va    = weight_alloc.dev_va + sc_mixes_off;
        scratch_mixes_bytes = sc_mixes_bytes;
        scratch_ms_va       = weight_alloc.dev_va + sc_ms_off;
        scratch_ms_bytes    = sc_ms_bytes;
        model_mixes         = mdim;
        model_width         = wdim;
        num_weights         = uploaded_src_vas.size();
        epoch               = dev.kernel_epoch();
        init_rank           = rank;
        ready               = true;

        if (rank == 0u) {
            const double ms = std::chrono::duration<double, std::milli>(
                                  std::chrono::steady_clock::now() - t0)
                                  .count();
            constexpr double kMiB = double(1ULL << 20u);
            std::fprintf(stderr,
                         "[INFO] dsv41 hc_mixes_mme: converted %zu hc_fn weights [%u, %u] FP32 (%.2f MiB) -> "
                         "BF16 (%.2f MiB HBM, min_rows=%u, inline=%u[>=%u], overlap=%u[sink=%u], "
                         "fuse_sink=%u[norm=%u], fuse_ms_post=%u[post=%u,>=%u], super_post=%u[>=%u,q_sink=%u], init=%.1f ms)\n",
                         num_weights, model_mixes, model_width,
                         static_cast<double>(src_f32_bytes) / kMiB,
                         static_cast<double>(weight_alloc_bytes) / kMiB,
                         hc_mixes_mme_min_rows(), hc_mixes_inline_on() ? 1u : 0u,
                         hc_mixes_inline_min_rows(), hc_mixes_overlap_on() ? 1u : 0u,
                         sinkhorn_ready ? 1u : 0u, hc_mixes_fuse_sinkhorn_on() ? 1u : 0u,
                         hc_norm_ready ? 1u : 0u, hc_mixes_fuse_ms_post_on() ? 1u : 0u,
                         mhc_post_ready ? 1u : 0u, kHcMixesFuseMsPostMinRows,
                         hc_mixes_super_post_norm_on() ? 1u : 0u, hc_mixes_super_min_rows(),
                         hc_mixes_super_fuse_q_sink_on() ? 1u : 0u, ms);
        }
        return true;
    }

    // Lookup or compile cached BF16 -> FP32 MME template for `[mixes, width] @ [rows, width]^T`.
    const ::ge::MmeDescriptorTemplate* get_or_compile_template(uint32_t mixes,
                                                               uint32_t width,
                                                               uint32_t rows,
                                                               std::string* err = nullptr) {
        const MmeKey mk{mixes, width, rows};
        if (const auto it = mme_templates.find(mk); it != mme_templates.end()) {
            return &it->second;
        }
        auto tmpl_opt = compile_hc_mixes_mme_template(mixes, width, rows, err);
        if (!tmpl_opt.has_value()) {
            return nullptr;
        }
        auto [ins_it, ok] = mme_templates.emplace(mk, std::move(*tmpl_opt));
        (void)ok;
        return &ins_it->second;
    }

    // Pre-compile the MME template for padded row bucket `rows`.
    bool precompile_bucket(uint32_t rows, std::string* err = nullptr) {
        if (!ready || model_mixes == 0u || model_width == 0u) {
            if (err != nullptr) *err = "hc_mixes_mme: precompile_bucket called before init";
            return false;
        }
        return get_or_compile_template(model_mixes, model_width, rows, err) != nullptr;
    }

    // Resolves tensor VAs, dimensions, and `flags` bit 0 from the graph's TPC binder callback.
    bool resolve_op_args(const ::banz::OpDispatchRecord& rec,
                         const TpcParamsCb& tpc_params_cb,
                         ResolvedOpArgs& out,
                         std::string* err = nullptr) const {
        if (!ready || !kernels_ready) {
            if (err != nullptr) *err = "hc_mixes_mme: cache not initialized";
            return false;
        }
        if (!tpc_params_cb) {
            if (err != nullptr) *err = "hc_mixes_mme: missing tpc_params_cb";
            return false;
        }
        ::ge::TpcLaunchParams orig{};
        orig.kernel_text_hbm_va = (ms_va != 0ULL) ? ms_va : 1ULL;
        if (!tpc_params_cb(rec, orig, err)) {
            return false;
        }
        if (orig.tensors.size() < 4u) {
            if (err != nullptr) {
                *err = "hc_mixes_mme: expected 4 tensors on " + rec.op_name + ", got " +
                       std::to_string(orig.tensors.size());
            }
            return false;
        }
        const ::ge::BlockTpcTensor& tx    = orig.tensors[0];
        const ::ge::BlockTpcTensor& tfn   = orig.tensors[1];
        const ::ge::BlockTpcTensor& tmix  = orig.tensors[2];
        const ::ge::BlockTpcTensor& tms   = orig.tensors[3];

        if (tensor_dtype(tx) != ::ge::kTpcDtBf16 || tensor_dtype(tfn) != ::ge::kTpcDtFp32 ||
            tensor_dtype(tmix) != ::ge::kTpcDtFp32 || tensor_dtype(tms) != ::ge::kTpcDtFp32) {
            if (err != nullptr) *err = "hc_mixes_mme: unexpected tensor dtypes on " + rec.op_name;
            return false;
        }
        const uint32_t width = tx.dim_0_size;
        const uint32_t rows  = tx.dim_1_size;
        const uint32_t mixes = tfn.dim_1_size;
        if (width == 0u || rows == 0u || mixes == 0u ||
            tfn.dim_0_size != width || tmix.dim_0_size != rows || tmix.dim_1_size != mixes ||
            tms.dim_0_size != rows) {
            if (err != nullptr) *err = "hc_mixes_mme: tensor shape mismatch on " + rec.op_name;
            return false;
        }

        const uint64_t x_va     = tensor_va(tx);
        const uint64_t fn_va    = tensor_va(tfn);
        const uint64_t mixes_va = tensor_va(tmix);
        const uint64_t ms_va_t  = tensor_va(tms);
        const uint32_t flags    = orig.srfs.empty() ? 1u : orig.srfs[0];
        const bool     write_ms = (flags & 1u) != 0u;
        if (x_va == 0ULL || fn_va == 0ULL || mixes_va == 0ULL || (write_ms && ms_va_t == 0ULL)) {
            if (err != nullptr) *err = "hc_mixes_mme: zero tensor VA on " + rec.op_name;
            return false;
        }

        const WeightEntry* entry = find(rec.layer_idx, rec.op_name, fn_va);
        if (entry == nullptr) {
            if (err != nullptr) {
                *err = "hc_mixes_mme: missing BF16 weight entry for L" + std::to_string(rec.layer_idx) + "." +
                       rec.op_name;
            }
            return false;
        }
        if (entry->width != width || entry->mixes != mixes) {
            if (err != nullptr) {
                *err = "hc_mixes_mme: weight shape [" + std::to_string(entry->mixes) + "," +
                       std::to_string(entry->width) + "] disagrees with op [" + std::to_string(mixes) + "," +
                       std::to_string(width) + "]";
            }
            return false;
        }

        out.entry    = entry;
        out.x_va     = x_va;
        out.mixes_va = mixes_va;
        out.ms_va    = ms_va_t;
        out.mixes    = mixes;
        out.width    = width;
        out.rows     = rows;
        out.write_ms = write_ms;
        return true;
    }

    // Inline chain expansion matching `StepOpHooks::expand_fn` (zero chain breaks, zero host round-trips).
    // Emits:
    //   1. MME `fn_bf16 @ x^T -> mixes_t` waiting on `prev_group`.
    //   2. If `write_ms`:
    //      - When `overlap_ms` is true (immediately followed by `expand_sinkhorn_into_chain` with `kWaitAll`):
    //        TPC `mhc_ms_bf16(x -> ms)` runs CONCURRENTLY with MME in the same barrier group
    //        (`wait_before = entry_wait`, `flags |= kChainOpSameGroupAsPrev`), hiding `ms` behind MME!
    //      - Otherwise (serial fallback): TPC `mhc_ms_bf16(x -> ms)` waits on MME (`kWaitMme`), so the
    //        next op waiting on `out_last_group = kScalGroupTpc` (`kWaitTpc`) sees both completed buffers.
    bool expand_op_into_chain(const ::banz::OpDispatchRecord& rec,
                              const TpcParamsCb& tpc_params_cb,
                              uint8_t prev_group,
                              std::vector<::ge::MmeDescriptorTemplate>& owned_tmpls,
                              std::vector<::ge::ChainOpSpec>& out_ops,
                              uint64_t& seg_sig,
                              uint8_t& out_last_group,
                              std::string* err = nullptr,
                              bool overlap_ms = false,
                              bool use_scratch_mix = false,
                              bool omit_ms = false) {
        ResolvedOpArgs args{};
        if (!resolve_op_args(rec, tpc_params_cb, args, err)) {
            return false;
        }
        if (use_scratch_mix) {
            const uint64_t need_mix = uint64_t(args.rows) * uint64_t(args.mixes) * sizeof(float);
            const uint64_t need_ms  = uint64_t(args.rows) * sizeof(float);
            if (scratch_mixes_va == 0ULL || scratch_ms_va == 0ULL ||
                need_mix > scratch_mixes_bytes || need_ms > scratch_ms_bytes) {
                if (err != nullptr) *err = "hc_mixes_mme: scratch mixes/ms buffer too small for redirect";
                return false;
            }
            args.mixes_va = scratch_mixes_va;
            args.ms_va    = scratch_ms_va;
        }
        const ::ge::MmeDescriptorTemplate* tmpl =
            get_or_compile_template(args.mixes, args.width, args.rows, err);
        if (tmpl == nullptr) {
            return false;
        }

        ::ge::ChainBarrierMode entry_wait = ::ge::ChainBarrierMode::kNone;
        if (prev_group == ::ge::kScalGroupMme) {
            entry_wait = ::ge::ChainBarrierMode::kWaitMme;
        } else if (prev_group == ::ge::kScalGroupTpc) {
            entry_wait = ::ge::ChainBarrierMode::kWaitTpc;
        } else if (prev_group != 0xFFu) {
            entry_wait = ::ge::ChainBarrierMode::kWaitAll;
        }

        // StepExecutor reserves >= 16 spare slots in `owned_tmpls` before invoking `expand_fn`,
        // so pushing 1 template keeps prior pointers intact and `&owned_tmpls.back()` valid.
        owned_tmpls.push_back(*tmpl);
        const uint64_t a_bytes = uint64_t(args.mixes) * uint64_t(args.width) * sizeof(uint16_t);
        const uint64_t b_bytes = uint64_t(args.rows) * uint64_t(args.width) * sizeof(uint16_t);
        const uint64_t c_bytes = uint64_t(args.mixes) * uint64_t(args.rows) * sizeof(float);
        ::ge::ChainOpSpec mop{};
        mop.engine_group = ::ge::kScalGroupMme;
        mop.wait_before  = entry_wait;
        mop.signal_after = true;
        mop.mme_tmpl     = &owned_tmpls.back();
        mop.mme_addr_a   = args.entry->weight_bf16_va;
        mop.mme_addr_b   = args.x_va;
        mop.mme_addr_c   = args.mixes_va;
        stamp_mme_b2b_footprint(mop,
                                args.entry->weight_bf16_va, a_bytes,
                                args.x_va, b_bytes,
                                args.mixes_va, c_bytes);
        out_ops.push_back(std::move(mop));

        const bool emit_ms = args.write_ms && !omit_ms;
        if (emit_ms) {
            ::ge::ChainOpSpec top{};
            top.engine_group = ::ge::kScalGroupTpc;
            top.signal_after = true;
            if (overlap_ms) {
                top.wait_before = entry_wait;
                top.flags       = static_cast<uint8_t>(top.flags | ::ge::kChainOpSameGroupAsPrev);
            } else {
                top.wait_before = ::ge::ChainBarrierMode::kWaitMme;
            }
            top.tpc          = make_hc_mixes_ms_launch(ms_va, ms_hash, ms_small_vlm,
                                                       args.x_va, args.ms_va, args.width, args.rows);
            out_ops.push_back(std::move(top));
            out_last_group = ::ge::kScalGroupTpc;
        } else {
            out_last_group = ::ge::kScalGroupMme;
        }

        mix_sig(seg_sig, 0x48434D49584D4D45ULL); // "HCMIXMME"
        mix_sig(seg_sig, args.entry->weight_bf16_va);
        mix_sig(seg_sig, args.x_va);
        mix_sig(seg_sig, args.mixes_va);
        mix_sig(seg_sig, emit_ms ? args.ms_va : 0ULL);
        mix_sig(seg_sig, (uint64_t(args.mixes) << 32u) | uint64_t(args.width));
        mix_sig(seg_sig, (uint64_t(args.rows) << 8u) | uint64_t(emit_ms ? 1u : 0u) |
                             uint64_t((emit_ms && overlap_ms) ? 2u : 0u) |
                             uint64_t(omit_ms ? 4u : 0u));
        mix_sig(seg_sig, emit_ms ? ms_hash : 0ULL);
        mix_sig(seg_sig, (uint64_t(static_cast<uint8_t>(entry_wait)) << 8u) | uint64_t(prev_group));
        return true;
    }

    // Inline expansion for the immediately following `mhc_sinkhorn_f32` op when MME+TPC overlap is
    // enabled: emits the exact bound `mhc_sinkhorn_f32` TPC op with `kWaitAll` so it waits for BOTH
    // the concurrent MME `mixes_t` GEMM and the concurrent TPC `mhc_ms_bf16` reduction.
    bool expand_sinkhorn_into_chain(const ::banz::OpDispatchRecord& rec,
                                    const TpcParamsCb& tpc_params_cb,
                                    uint8_t prev_group,
                                    std::vector<::ge::ChainOpSpec>& out_ops,
                                    uint64_t& seg_sig,
                                    uint8_t& out_last_group,
                                    std::string* err = nullptr) const {
        if (!sinkhorn_ready || sinkhorn_va == 0ULL) {
            if (err != nullptr) *err = "hc_mixes_mme: mhc_sinkhorn_f32 kernel not ready for overlap barrier";
            return false;
        }
        if (!tpc_params_cb) {
            if (err != nullptr) *err = "hc_mixes_mme: missing tpc_params_cb for mhc_sinkhorn_f32";
            return false;
        }
        ::ge::TpcLaunchParams tp{};
        tp.kernel_text_hbm_va = sinkhorn_va;
        tp.code_hash          = sinkhorn_hash;
        tp.small_vlm          = sinkhorn_small_vlm;
        tp.grid_size[0]       = rec.tpc_grid_x;
        tp.box_size[0]        = 1u;
        if (!tpc_params_cb(rec, tp, err)) {
            return false;
        }
        ::ge::ChainOpSpec cop{};
        cop.engine_group = ::ge::kScalGroupTpc;
        cop.wait_before  = (prev_group == 0xFFu) ? ::ge::ChainBarrierMode::kNone
                                                 : ::ge::ChainBarrierMode::kWaitAll;
        cop.signal_after = true;
        cop.tpc          = std::move(tp);

        mix_sig(seg_sig, 0x484353494E4B414CULL); // "HCSINKAL"
        mix_sig(seg_sig, cop.tpc.kernel_text_hbm_va);
        mix_sig(seg_sig, cop.tpc.code_hash);
        mix_sig(seg_sig, cop.tpc.small_vlm ? 1ULL : 0ULL);
        for (uint32_t g : cop.tpc.grid_size) mix_sig(seg_sig, g);
        for (uint32_t b : cop.tpc.box_size) mix_sig(seg_sig, b);
        for (const auto& t : cop.tpc.tensors) {
            mix_sig(seg_sig, tensor_va(t));
            mix_sig(seg_sig, t.tensor_config);
            mix_sig(seg_sig, (uint64_t(t.dim_0_size) << 32u) | uint64_t(t.dim_1_size));
            mix_sig(seg_sig, (uint64_t(t.dim_2_size) << 32u) | uint64_t(t.dim_1_stride));
        }
        for (uint32_t s : cop.tpc.srfs) mix_sig(seg_sig, s);
        mix_sig(seg_sig, (uint64_t(static_cast<uint8_t>(cop.wait_before)) << 8u) | uint64_t(prev_group));

        out_ops.push_back(std::move(cop));
        out_last_group = ::ge::kScalGroupTpc;
        return true;
    }

    // Standalone 2-op chain builder (used by `prepare_op_chain` / `run_op`).
    // Because a standalone `PreparedChain`'s outer barrier drains both MME and TPC before returning,
    // MME and `mhc_ms_bf16` run concurrently in the same barrier group (`kChainOpSameGroupAsPrev`).
    bool append_standalone_ops(const ResolvedOpArgs& args,
                               std::vector<::ge::ChainOpSpec>& out,
                               std::string* err = nullptr,
                               bool omit_ms = false) {
        const ::ge::MmeDescriptorTemplate* tmpl =
            get_or_compile_template(args.mixes, args.width, args.rows, err);
        if (tmpl == nullptr) {
            return false;
        }

        const uint64_t a_bytes = uint64_t(args.mixes) * uint64_t(args.width) * sizeof(uint16_t);
        const uint64_t b_bytes = uint64_t(args.rows) * uint64_t(args.width) * sizeof(uint16_t);
        const uint64_t c_bytes = uint64_t(args.mixes) * uint64_t(args.rows) * sizeof(float);
        ::ge::ChainOpSpec mop{};
        mop.engine_group = ::ge::kScalGroupMme;
        mop.wait_before  = ::ge::ChainBarrierMode::kNone;
        mop.signal_after = true;
        mop.mme_tmpl     = tmpl;
        mop.mme_addr_a   = args.entry->weight_bf16_va;
        mop.mme_addr_b   = args.x_va;
        mop.mme_addr_c   = args.mixes_va;
        stamp_mme_b2b_footprint(mop,
                                args.entry->weight_bf16_va, a_bytes,
                                args.x_va, b_bytes,
                                args.mixes_va, c_bytes);
        out.push_back(std::move(mop));

        if (args.write_ms && !omit_ms) {
            ::ge::ChainOpSpec top{};
            top.engine_group = ::ge::kScalGroupTpc;
            top.wait_before  = ::ge::ChainBarrierMode::kNone;
            top.signal_after = true;
            top.flags        = static_cast<uint8_t>(top.flags | ::ge::kChainOpSameGroupAsPrev);
            top.tpc          = make_hc_mixes_ms_launch(ms_va, ms_hash, ms_small_vlm,
                                                       args.x_va, args.ms_va, args.width, args.rows);
            out.push_back(std::move(top));
        }
        return true;
    }

    // Prepare (or retrieve cached) standalone `PreparedChain` for one `hc_mixes` op.
    const ::ge::PreparedChain* prepare_op_chain(::ge::DirectScalCard& dev,
                                                uint64_t plan_key,
                                                const ::banz::OpDispatchRecord& rec,
                                                const TpcParamsCb& tpc_params_cb,
                                                std::string* err = nullptr,
                                                bool use_scratch_mix = false,
                                                bool omit_ms = false) {
        const uint8_t cflags = static_cast<uint8_t>((use_scratch_mix ? 1u : 0u) | (omit_ms ? 2u : 0u));
        const OpChainKey ck{plan_key, rec.layer_idx, rec.rows, cflags, rec.op_name};
        if (const auto it = op_chains.find(ck); it != op_chains.end()) {
            if (it->second.valid() && it->second.kernel_epoch == dev.kernel_epoch()) {
                return &it->second;
            }
            if (it->second.valid() && dev.is_open()) {
                dev.free_prepared_chain(it->second);
            }
            op_chains.erase(it);
        }

        ResolvedOpArgs args{};
        if (!resolve_op_args(rec, tpc_params_cb, args, err)) {
            return nullptr;
        }
        if (use_scratch_mix) {
            const uint64_t need_mix = uint64_t(args.rows) * uint64_t(args.mixes) * sizeof(float);
            const uint64_t need_ms  = uint64_t(args.rows) * sizeof(float);
            if (scratch_mixes_va == 0ULL || scratch_ms_va == 0ULL ||
                need_mix > scratch_mixes_bytes || need_ms > scratch_ms_bytes) {
                if (err != nullptr) *err = "hc_mixes_mme: scratch mixes/ms buffer too small for redirect";
                return nullptr;
            }
            args.mixes_va = scratch_mixes_va;
            args.ms_va    = scratch_ms_va;
        }
        std::vector<::ge::ChainOpSpec> ops;
        ops.reserve(2u);
        if (!append_standalone_ops(args, ops, err, omit_ms)) {
            return nullptr;
        }

        ::ge::ChainBuildOptions copts{};
        copts.in_chain_sob_reset           = true;
        copts.enable_qman_delta_compaction = false;
        copts.enable_qman_compaction       = true;
        const char* b2b = std::getenv("BANZ_CHAIN_MME_B2B");
        if (b2b != nullptr && b2b[0] == '1') {
            copts.enable_mme_b2b_no_eb = true;
        }

        ::ge::PreparedChain ch{};
        if (!dev.prepare_chain(ops, ch, copts, err)) {
            return nullptr;
        }
        auto [ins_it, ok] = op_chains.emplace(ck, std::move(ch));
        (void)ok;
        return &ins_it->second;
    }

    // Execute one `hc_mixes` op via cached `PreparedChain` (or sync fallback if QMAN chain sync is off).
    bool run_op(::ge::DirectScalCard& dev,
                uint64_t plan_key,
                const ::banz::OpDispatchRecord& rec,
                const TpcParamsCb& tpc_params_cb,
                std::string* err = nullptr,
                bool async_launch = true,
                bool use_scratch_mix = false,
                bool omit_ms = false) {
        if (!dev.has_qman_chain_sync()) {
            ResolvedOpArgs args{};
            if (!resolve_op_args(rec, tpc_params_cb, args, err)) return false;
            if (use_scratch_mix) {
                const uint64_t need_mix = uint64_t(args.rows) * uint64_t(args.mixes) * sizeof(float);
                const uint64_t need_ms  = uint64_t(args.rows) * sizeof(float);
                if (scratch_mixes_va == 0ULL || scratch_ms_va == 0ULL ||
                    need_mix > scratch_mixes_bytes || need_ms > scratch_ms_bytes) {
                    if (err != nullptr) *err = "hc_mixes_mme: scratch mixes/ms buffer too small for redirect";
                    return false;
                }
                args.mixes_va = scratch_mixes_va;
                args.ms_va    = scratch_ms_va;
            }
            const ::ge::MmeDescriptorTemplate* tmpl =
                get_or_compile_template(args.mixes, args.width, args.rows, err);
            if (tmpl == nullptr) return false;
            if (!dev.launch_mme_sync(*tmpl, args.entry->weight_bf16_va, args.x_va, args.mixes_va,
                                     nullptr, err)) {
                return false;
            }
            if (args.write_ms && !omit_ms) {
                const ::ge::TpcLaunchParams lp = make_hc_mixes_ms_launch(
                    ms_va, ms_hash, ms_small_vlm, args.x_va, args.ms_va, args.width, args.rows);
                if (!dev.launch_tpc_sync(lp, nullptr, err)) return false;
            }
            return true;
        }

        const ::ge::PreparedChain* ch =
            prepare_op_chain(dev, plan_key, rec, tpc_params_cb, err, use_scratch_mix, omit_ms);
        if (ch == nullptr) return false;
        if (async_launch && dev.has_async_chain()) {
            return dev.launch_chain_async(*ch, err);
        }
        return dev.launch_chain_sync(*ch, nullptr, err, 10000.0);
    }

    // Prepare (or retrieve cached) standalone 1-op `PreparedChain` for an overlapped `mhc_sinkhorn_f32`
    // op when StepExecutor falls back to non-chained `replace_fn` dispatch.
    const ::ge::PreparedChain* prepare_sinkhorn_chain(::ge::DirectScalCard& dev,
                                                      uint64_t plan_key,
                                                      const ::banz::OpDispatchRecord& rec,
                                                      const TpcParamsCb& tpc_params_cb,
                                                      std::string* err = nullptr) {
        const OpChainKey ck{plan_key, rec.layer_idx, rec.rows, 0u, rec.op_name};
        if (const auto it = op_chains.find(ck); it != op_chains.end()) {
            if (it->second.valid() && it->second.kernel_epoch == dev.kernel_epoch()) {
                return &it->second;
            }
            if (it->second.valid() && dev.is_open()) {
                dev.free_prepared_chain(it->second);
            }
            op_chains.erase(it);
        }
        if (!sinkhorn_ready || sinkhorn_va == 0ULL) {
            if (err != nullptr) *err = "hc_mixes_mme: mhc_sinkhorn_f32 kernel not ready";
            return nullptr;
        }
        if (!tpc_params_cb) {
            if (err != nullptr) *err = "hc_mixes_mme: missing tpc_params_cb for mhc_sinkhorn_f32";
            return nullptr;
        }
        ::ge::TpcLaunchParams tp{};
        tp.kernel_text_hbm_va = sinkhorn_va;
        tp.code_hash          = sinkhorn_hash;
        tp.small_vlm          = sinkhorn_small_vlm;
        tp.grid_size[0]       = rec.tpc_grid_x;
        tp.box_size[0]        = 1u;
        if (!tpc_params_cb(rec, tp, err)) {
            return nullptr;
        }
        ::ge::ChainOpSpec cop{};
        cop.engine_group = ::ge::kScalGroupTpc;
        cop.wait_before  = ::ge::ChainBarrierMode::kNone;
        cop.signal_after = true;
        cop.tpc          = std::move(tp);
        std::vector<::ge::ChainOpSpec> ops;
        ops.push_back(std::move(cop));

        ::ge::ChainBuildOptions copts{};
        copts.in_chain_sob_reset           = true;
        copts.enable_qman_delta_compaction = false;
        copts.enable_qman_compaction       = true;

        ::ge::PreparedChain ch{};
        if (!dev.prepare_chain(ops, ch, copts, err)) {
            return nullptr;
        }
        auto [ins_it, ok] = op_chains.emplace(ck, std::move(ch));
        (void)ok;
        return &ins_it->second;
    }

    // Execute one overlapped `mhc_sinkhorn_f32` op on non-chained fallback paths (`replace_fn`).
    bool run_sinkhorn_op(::ge::DirectScalCard& dev,
                         uint64_t plan_key,
                         const ::banz::OpDispatchRecord& rec,
                         const TpcParamsCb& tpc_params_cb,
                         std::string* err = nullptr,
                         bool async_launch = true) {
        if (!dev.has_qman_chain_sync()) {
            if (!sinkhorn_ready || sinkhorn_va == 0ULL) {
                if (err != nullptr) *err = "hc_mixes_mme: mhc_sinkhorn_f32 kernel not ready";
                return false;
            }
            if (!tpc_params_cb) {
                if (err != nullptr) *err = "hc_mixes_mme: missing tpc_params_cb for mhc_sinkhorn_f32";
                return false;
            }
            ::ge::TpcLaunchParams tp{};
            tp.kernel_text_hbm_va = sinkhorn_va;
            tp.code_hash          = sinkhorn_hash;
            tp.small_vlm          = sinkhorn_small_vlm;
            tp.grid_size[0]       = rec.tpc_grid_x;
            tp.box_size[0]        = 1u;
            if (!tpc_params_cb(rec, tp, err)) return false;
            return dev.launch_tpc_sync(tp, nullptr, err);
        }
        const ::ge::PreparedChain* ch = prepare_sinkhorn_chain(dev, plan_key, rec, tpc_params_cb, err);
        if (ch == nullptr) return false;
        if (async_launch && dev.has_async_chain()) {
            return dev.launch_chain_async(*ch, err);
        }
        return dev.launch_chain_sync(*ch, nullptr, err, 10000.0);
    }

    // Inline expansion for a pre-built fused TPC op (`banz_dsv4_hc_norm_q32_bf16` with `flags |= 16`,
    // or scratch-redirected `banz_dsv4_hc_mixes_f32`).
    static bool expand_fused_tpc_into_chain(const FusedOpEntry& entry,
                                            uint8_t prev_group,
                                            bool force_wait_all,
                                            std::vector<::ge::ChainOpSpec>& out_ops,
                                            uint64_t& seg_sig,
                                            uint8_t& out_last_group) {
        ::ge::ChainBarrierMode wait_mode = ::ge::ChainBarrierMode::kNone;
        if (prev_group != 0xFFu) {
            if (force_wait_all) {
                wait_mode = ::ge::ChainBarrierMode::kWaitAll;
            } else if (prev_group == ::ge::kScalGroupTpc) {
                wait_mode = ::ge::ChainBarrierMode::kWaitTpc;
            } else if (prev_group == ::ge::kScalGroupMme) {
                wait_mode = ::ge::ChainBarrierMode::kWaitMme;
            } else {
                wait_mode = ::ge::ChainBarrierMode::kWaitAll;
            }
        }
        ::ge::ChainOpSpec cop{};
        cop.engine_group = ::ge::kScalGroupTpc;
        cop.wait_before  = wait_mode;
        cop.signal_after = true;
        cop.tpc          = entry.tpc;
        out_ops.push_back(std::move(cop));
        out_last_group = ::ge::kScalGroupTpc;
        mix_sig(seg_sig, entry.sig);
        mix_sig(seg_sig, (uint64_t(static_cast<uint8_t>(wait_mode)) << 8u) | uint64_t(prev_group));
        return true;
    }

    // Prepare (or retrieve cached) standalone 1-op `PreparedChain` for a pre-built fused TPC op.
    const ::ge::PreparedChain* prepare_fused_tpc_chain(::ge::DirectScalCard& dev,
                                                       uint64_t plan_key,
                                                       const ::banz::OpDispatchRecord& rec,
                                                       const FusedOpEntry& entry,
                                                       uint8_t role_tag,
                                                       std::string* err = nullptr) {
        const OpChainKey ck{plan_key, rec.layer_idx, rec.rows, role_tag, rec.op_name};
        if (const auto it = op_chains.find(ck); it != op_chains.end()) {
            if (it->second.valid() && it->second.kernel_epoch == dev.kernel_epoch()) {
                return &it->second;
            }
            if (it->second.valid() && dev.is_open()) {
                dev.free_prepared_chain(it->second);
            }
            op_chains.erase(it);
        }
        ::ge::ChainOpSpec cop{};
        cop.engine_group = ::ge::kScalGroupTpc;
        cop.wait_before  = ::ge::ChainBarrierMode::kNone;
        cop.signal_after = true;
        cop.tpc          = entry.tpc;
        std::vector<::ge::ChainOpSpec> ops;
        ops.push_back(std::move(cop));

        ::ge::ChainBuildOptions copts{};
        copts.in_chain_sob_reset           = true;
        copts.enable_qman_delta_compaction = false;
        copts.enable_qman_compaction       = true;

        ::ge::PreparedChain ch{};
        if (!dev.prepare_chain(ops, ch, copts, err)) {
            return nullptr;
        }
        auto [ins_it, ok] = op_chains.emplace(ck, std::move(ch));
        (void)ok;
        return &ins_it->second;
    }

    // Execute one pre-built fused TPC op on non-chained fallback paths (`replace_fn`).
    bool run_fused_tpc_op(::ge::DirectScalCard& dev,
                          uint64_t plan_key,
                          const ::banz::OpDispatchRecord& rec,
                          const FusedOpEntry& entry,
                          uint8_t role_tag,
                          std::string* err = nullptr,
                          bool async_launch = true) {
        if (!dev.has_qman_chain_sync()) {
            return dev.launch_tpc_sync(entry.tpc, nullptr, err);
        }
        const ::ge::PreparedChain* ch = prepare_fused_tpc_chain(dev, plan_key, rec, entry, role_tag, err);
        if (ch == nullptr) return false;
        if (async_launch && dev.has_async_chain()) {
            return dev.launch_chain_async(*ch, err);
        }
        return dev.launch_chain_sync(*ch, nullptr, err, 10000.0);
    }

    // Installs both inline chain expansion (`expand_pred`/`expand_fn`, preferred in chained live steps)
    // and standalone fallback (`replace_pred`/`replace_fn`, used under `BANZ_STEP_PROFILE_OPS=1`,
    // `BANZ_STEP_FAMILY_TIMING=1`, or when QMAN chain sync is off), preserving any previously installed
    // hooks in either registration order.
    //
    // When `BANZ_DSV41_HC_MIXES_FUSE_SINKHORN=1` (default), fuses every matched
    // `(mhc_sinkhorn_f32, banz_dsv4_hc_norm_q32_bf16)` pair into ONE `banz_dsv4_hc_norm_q32_bf16`
    // launch (`flags |= 16`, 12 tensors, 7 SRFs) across all row buckets, eliminating 80 standalone
    // Sinkhorn launches + 80 GPU barriers per forward step while preserving 100% of W15B MME+TPC
    // overlap (`kChainOpSameGroupAsPrev` + `kWaitAll`) and upstream `dense_fp8` skip-quant (`flags | 8`).
    //
    // The per-plan dispatch role table is built ONCE per `(plan_key, tpc_bind_key, hc_norm_va, op_count,
    // rows, thresholds, flags)` and cached in `overlap_plans`, so steady-state steps pay O(1) lookup
    // with zero per-step op scanning or heap allocation.
    void install_hooks(::ge::DirectScalCard& dev,
                       const RankDriver& d,
                       uint64_t arena,
                       ::banz::LiveStepBuffers& bufs,
                       ::banz::StepOpHooks& saved_hooks,
                       bool& wrapped_hooks,
                       uint32_t min_rows = hc_mixes_mme_min_rows(),
                       bool direct_rx_mixer_aware = false) {
        if (!ready || !kernels_ready || !dev.is_open() || !bufs.tpc_params_cb) return;
        if (d.graph().options().dspark_graph != ::ge::DsparkGraph::Backbone) return;
        const bool want_fuse_sinkhorn = hc_mixes_fuse_sinkhorn_on() && !hc_mixes_step_family_timing_on() &&
                                        hc_norm_ready && hc_norm_va != 0ULL && dev.has_qman_chain_sync();
        const bool want_fuse_ms_post  = hc_mixes_fuse_ms_post_on() && !hc_mixes_step_family_timing_on() &&
                                        mhc_post_ready && mhc_post_va != 0ULL &&
                                        d.rows() >= kHcMixesFuseMsPostMinRows;
        const uint32_t super_min_rows = hc_mixes_super_min_rows();
        const bool want_super_post_norm = hc_mixes_super_post_norm_on() && !hc_mixes_step_family_timing_on() &&
                                          mhc_post_ready && mhc_post_va != 0ULL &&
                                          dev.has_qman_chain_sync() && d.rows() >= super_min_rows &&
                                          (sinkhorn_ready || hc_norm_ready);
        const bool want_super_q_sink    = want_super_post_norm && hc_mixes_super_fuse_q_sink_on() &&
                                          hc_norm_ready && hc_norm_va != 0ULL;
        // Auto fail-closed guard for TP4 Direct-RX `mhc_post_mixer_scatter` when caller has not
        // yet wired `super_post_entry_for_post_op` + `patch_super_post_direct_rx`:
        // prefill (`rows >= prefill_min`) has Direct-RX OFF so all 77 stages fire; TP4 decode
        // skips mixer scatter unless `direct_rx_mixer_aware == true` while still firing all 37 FFN scatters!
        bool allow_mixer_super = want_super_post_norm;
        if (allow_mixer_super && !direct_rx_mixer_aware && d.graph().world_size() == 4u) {
            const char* rfp = std::getenv("BANZ_DSV41_ROCE_FP32");
            const char* rks = std::getenv("BANZ_DSV41_ROCE_KSOB");
            const char* rfr = std::getenv("BANZ_DSV41_ROCE_FUSED_REDUCE");
            const bool maybe_direct_rx = (rfp != nullptr && std::strcmp(rfp, "1") == 0) &&
                                         (rks != nullptr && std::strcmp(rks, "1") == 0) &&
                                         (rfr == nullptr || std::strcmp(rfr, "0") != 0);
            if (maybe_direct_rx) {
                const char* pf_env = std::getenv("BANZ_DSV41_PREFILL_AR_BF16");
                const bool pf_on   = (pf_env == nullptr || std::strcmp(pf_env, "0") != 0);
                uint32_t pf_min    = 128u;
                if (const char* pm = std::getenv("BANZ_DSV41_PREFILL_AR_BF16_MIN_ROWS"); pm != nullptr && pm[0] != '\0') {
                    char* end = nullptr;
                    const unsigned long v = std::strtoul(pm, &end, 10);
                    if (end != pm && *end == '\0' && v > 0ul) pf_min = static_cast<uint32_t>(v);
                }
                if (!pf_on || d.rows() < pf_min) {
                    allow_mixer_super = false;
                }
            }
        }
        if (d.rows() < min_rows && !want_fuse_sinkhorn && !want_super_post_norm) return;
        if (!wrapped_hooks) {
            saved_hooks   = bufs.op_hooks;
            wrapped_hooks = true;
        }
        const uint64_t     plan_key        = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(&d)) ^ arena;
        const TpcParamsCb* tpc_cb          = &bufs.tpc_params_cb;
        const bool         inline_on       = hc_mixes_inline_on();
        const uint32_t     inline_min_rows = hc_mixes_inline_min_rows();
        const bool         want_overlap    = hc_mixes_overlap_on() && !hc_mixes_step_family_timing_on() &&
                                             dev.has_qman_chain_sync() && (sinkhorn_ready || want_fuse_sinkhorn);
        const uint64_t     cur_epoch       = dev.kernel_epoch();
        const auto&        ops             = d.trace().ops;
        const uint16_t     pflags          = static_cast<uint16_t>((inline_on ? 1u : 0u) |
                                                                   (want_overlap ? 2u : 0u) |
                                                                   (want_fuse_sinkhorn ? 4u : 0u) |
                                                                   (bufs.op_hooks.expand_pred ? 8u : 0u) |
                                                                   (bufs.op_hooks.replace_pred ? 16u : 0u) |
                                                                   (bufs.op_hooks.skip ? 32u : 0u) |
                                                                   (bufs.op_hooks.sync_after ? 64u : 0u) |
                                                                   (bufs.op_hooks.async_after ? 128u : 0u) |
                                                                   (want_fuse_ms_post ? 256u : 0u) |
                                                                   (want_super_post_norm ? 512u : 0u) |
                                                                   (allow_mixer_super ? 1024u : 0u) |
                                                                   (want_super_q_sink ? 2048u : 0u) |
                                                                   ((want_super_post_norm && ffn_dual_f8_va != 0ULL) ? 4096u : 0u));

        const OverlapPlanKey pk{plan_key, bufs.tpc_bind_key, (want_fuse_sinkhorn || want_super_q_sink) ? hc_norm_va : 0ULL,
                                (want_fuse_ms_post || want_super_post_norm) ? mhc_post_va : 0ULL,
                                ops.size(), d.rows(), min_rows, inline_min_rows, pflags};
        const OverlapPlanIndex* pi = nullptr;
        if (const auto it = overlap_plans.find(pk); it != overlap_plans.end() && it->second.epoch == cur_epoch) {
            pi = &it->second;
        } else {
            OverlapPlanIndex built{};
            built.epoch = cur_epoch;
            size_t max_didx = 0u;
            for (const auto& op : ops) {
                if (op.dispatch_idx > max_didx) max_didx = op.dispatch_idx;
            }
            const size_t table_sz = ops.empty() ? 0u : (max_didx + 1u);
            built.role_by_dispatch.assign(table_sz, kRoleNone);
            built.use_scratch_by_dispatch.assign(table_sz, 0u);
            built.fused_idx_by_dispatch.assign(table_sz, -1);
            built.post_ms_va_by_dispatch.assign(table_sz, 0ULL);

            const auto& aplan       = d.activation_plan();
            const bool  aplan_valid = (aplan.records.size() == ops.size());

            auto op_blocked = [&](const ::banz::OpDispatchRecord& rec) -> bool {
                if (bufs.op_hooks.skip && bufs.op_hooks.skip(rec)) return true;
                if (bufs.op_hooks.sync_after && bufs.op_hooks.sync_after(rec)) return true;
                if (bufs.op_hooks.async_after && bufs.op_hooks.async_after(rec)) return true;
                return false;
            };
            auto op_claimed = [&](const ::banz::OpDispatchRecord& rec) -> bool {
                if (op_blocked(rec)) return true;
                if (bufs.op_hooks.expand_pred && bufs.op_hooks.expand_pred(rec)) return true;
                if (bufs.op_hooks.replace_pred && bufs.op_hooks.replace_pred(rec)) return true;
                return false;
            };
            // Returns true iff `param` produced at `prod_pos` is ONLY read at `only_reader_pos` before overwrite.
            auto has_sole_reader = [&](size_t prod_pos, std::string_view param, size_t only_reader_pos) -> bool {
                if (!aplan_valid || prod_pos >= aplan.records.size()) return false;
                int32_t buf_id = -1;
                for (const ::banz::act::ParamBinding& pb : aplan.records[prod_pos].params) {
                    if (pb.param == param &&
                        (pb.role == ::banz::act::Role::Out || pb.role == ::banz::act::Role::InOut)) {
                        buf_id = static_cast<int32_t>(pb.buffer);
                        break;
                    }
                }
                if (buf_id < 0) return false;
                const uint32_t bu = static_cast<uint32_t>(buf_id);
                bool saw_expected = false;
                for (size_t k = prod_pos + 1u; k < aplan.records.size(); ++k) {
                    bool is_read  = false;
                    bool is_write = false;
                    for (const ::banz::act::ParamBinding& pb : aplan.records[k].params) {
                        if (pb.role == ::banz::act::Role::Weight || pb.role == ::banz::act::Role::External ||
                            pb.role == ::banz::act::Role::StepIn) {
                            continue;
                        }
                        if (pb.buffer != bu) continue;
                        if (pb.role == ::banz::act::Role::In) {
                            is_read = true;
                        } else if (pb.role == ::banz::act::Role::InOut) {
                            is_read  = true;
                            is_write = true;
                        } else if (pb.role == ::banz::act::Role::Out) {
                            is_write = true;
                        }
                    }
                    if (is_read) {
                        if (k != only_reader_pos) return false;
                        saw_expected = true;
                    }
                    if (is_write) break;
                }
                return saw_expected;
            };
            // Returns the index of the immediate writer of `r0`'s `x` buffer before `i`, or -1 if none/StepIn.
            // Automatically rejects Engram layers (L1, L14) where `engram_gate` modifies `prev.hc` in-place
            // between `mhc_post_ffn_scatter` and `mhc_pre_attn_collapse`, as well as L0 (`step.hc`).
            auto find_immediate_x_producer = [&](size_t i) -> int64_t {
                if (!aplan_valid || i >= aplan.records.size()) return -1;
                int32_t x_buf = -1;
                for (const ::banz::act::ParamBinding& pb : aplan.records[i].params) {
                    if (pb.param == "x" && pb.role == ::banz::act::Role::In) {
                        x_buf = static_cast<int32_t>(pb.buffer);
                        break;
                    }
                }
                if (x_buf < 0 || static_cast<size_t>(x_buf) >= aplan.buffers.size()) return -1;
                const uint32_t xb = static_cast<uint32_t>(x_buf);
                const uint64_t x_lo = arena + aplan.buffers[xb].offset;
                const uint64_t x_sz = aplan.buffers[xb].bytes;
                for (size_t k = i; k > 0u; --k) {
                    const size_t idx = k - 1u;
                    for (const ::banz::act::ParamBinding& pb : aplan.records[idx].params) {
                        if (pb.role == ::banz::act::Role::Weight || pb.role == ::banz::act::Role::External ||
                            pb.role == ::banz::act::Role::StepIn) {
                            continue;
                        }
                        if (pb.role != ::banz::act::Role::Out && pb.role != ::banz::act::Role::InOut) continue;
                        if (pb.buffer == xb) return static_cast<int64_t>(idx);
                        if (pb.buffer < aplan.buffers.size()) {
                            const auto& b = aplan.buffers[pb.buffer];
                            if (ranges_overlap(arena + b.offset, b.bytes, x_lo, x_sz)) {
                                return static_cast<int64_t>(idx);
                            }
                        }
                    }
                }
                return -1;
            };
            // Returns true iff no op in `[lo_pos, hi_pos)` reads or writes any arena byte overlapping `[va, va + sz)`.
            auto span_untouched_in_range = [&](size_t lo_pos, size_t hi_pos, uint64_t va, uint64_t sz) -> bool {
                if (!aplan_valid || sz == 0ULL) return false;
                for (size_t k = lo_pos; k < hi_pos && k < aplan.records.size(); ++k) {
                    for (const ::banz::act::ParamBinding& pb : aplan.records[k].params) {
                        if (pb.role == ::banz::act::Role::Weight || pb.role == ::banz::act::Role::External ||
                            pb.role == ::banz::act::Role::StepIn) {
                            continue;
                        }
                        if (pb.buffer >= aplan.buffers.size()) continue;
                        const auto& b = aplan.buffers[pb.buffer];
                        if (ranges_overlap(arena + b.offset, b.bytes, va, sz)) return false;
                    }
                }
                return true;
            };

            // Returns true iff no op in `[lo_pos, hi_pos)` writes any arena byte overlapping `[va, va + sz)`.
            auto span_unwritten_in_range = [&](size_t lo_pos, size_t hi_pos, uint64_t va, uint64_t sz) -> bool {
                if (!aplan_valid || sz == 0ULL) return false;
                for (size_t k = lo_pos; k < hi_pos && k < aplan.records.size(); ++k) {
                    for (const ::banz::act::ParamBinding& pb : aplan.records[k].params) {
                        if (pb.role != ::banz::act::Role::Out && pb.role != ::banz::act::Role::InOut) continue;
                        if (pb.buffer >= aplan.buffers.size()) continue;
                        const auto& b = aplan.buffers[pb.buffer];
                        if (ranges_overlap(arena + b.offset, b.bytes, va, sz)) return false;
                    }
                }
                return true;
            };

            size_t total_mhc_stages       = 0u;
            size_t total_ms_post_cand     = 0u;
            size_t fused_stages           = 0u;
            size_t fused_overlap          = 0u;
            size_t fused_fp8              = 0u;
            size_t fused_dual_f8          = 0u;
            size_t fused_redir            = 0u;
            size_t va_blocked             = 0u;
            size_t fused_ms_post_stages   = 0u;
            size_t fused_ms_post_scratch  = 0u;
            size_t super_post_stages      = 0u;
            size_t super_q_sink_stages    = 0u;
            size_t super_mixer_stages     = 0u;
            size_t super_ffn_stages       = 0u;
            size_t super_va_blocked       = 0u;
            bool   have_scratch_ms_reader = false;
            size_t last_scratch_ms_reader = 0u;

            // Helper: attempt to upgrade the immediately preceding `mhc_ms_post_bf16` producer of `r0`'s `x`
            // stream to `mode=3` (P6-15 fused `ms_out[t]` accumulation). Fails closed unless:
            //   1. `ops[p]` is an unclaimed `mhc_post_*_scatter/mhc_ms_post_bf16` op writing `r0`'s exact `x` VA
            //      with contiguous `[H, 4, rows]` layout and `base_mode == 0, also_mix_streams == 0`,
            //   2. `ms_dst_va` (either `va_ms` if completely disjoint from `ops[p]` and `(p, i)`, or the
            //      disjoint `scratch_ms_va` tail when `allow_scratch_ms` is true) has zero aliasing.
            auto try_fuse_ms_post = [&](size_t i,
                                        const ::banz::OpDispatchRecord& r0,
                                        uint64_t va_x,
                                        uint64_t va_ms,
                                        uint32_t width,
                                        bool     allow_arena_ms,
                                        bool     allow_scratch_ms,
                                        uint64_t& out_ms_va,
                                        bool&    out_used_scratch) -> bool {
                out_ms_va        = 0ULL;
                out_used_scratch = false;
                if (!want_fuse_ms_post || !aplan_valid || r0.rows < kHcMixesFuseMsPostMinRows) return false;
                const int64_t p_idx = find_immediate_x_producer(i);
                if (p_idx < 0) return false;
                const size_t p = static_cast<size_t>(p_idx);
                const ::banz::OpDispatchRecord& rp = ops[p];
                if (rp.op_kind != ::banz::StepOpKind::TPC || !is_mhc_post_scatter_op_name(rp.op_name) ||
                    rp.rows != r0.rows || op_claimed(rp) ||
                    rp.dispatch_idx >= built.role_by_dispatch.size() ||
                    built.role_by_dispatch[rp.dispatch_idx] != kRoleNone) {
                    return false;
                }
                ::ge::TpcLaunchParams p_post{};
                p_post.kernel_text_hbm_va = mhc_post_va;
                p_post.code_hash          = mhc_post_hash;
                p_post.small_vlm          = mhc_post_small_vlm;
                std::string perr;
                if (!bufs.tpc_params_cb(rp, p_post, &perr)) return false;
                if (p_post.tensors.size() != 5u || p_post.srfs.size() != 2u) return false;
                if ((p_post.srfs[0] & 0x0Fu) != 0u || p_post.srfs[1] != 0u) return false;
                const auto& ty = p_post.tensors[4];
                if (tensor_dtype(ty) != ::ge::kTpcDtBf16 || tensor_va(ty) != va_x ||
                    ty.dim_1_size != 4u || ty.dim_2_size != r0.rows ||
                    ty.dim_0_size == 0u || uint64_t(ty.dim_0_size) * 4ULL != uint64_t(width) ||
                    ty.dim_0_stride != 1u || ty.dim_1_stride != ty.dim_0_size ||
                    ty.dim_2_stride != width) {
                    return false;
                }
                for (size_t ti = 0u; ti < 5u; ++ti) {
                    if (tensor_va(p_post.tensors[ti]) == 0ULL) return false;
                }

                const uint64_t ms_bytes = uint64_t(r0.rows) * sizeof(float);
                uint64_t chosen_ms_va = 0ULL;
                bool     used_scratch = false;
                if (allow_arena_ms && va_ms != 0ULL) {
                    bool overlaps_post = false;
                    for (size_t ti = 0u; ti < 5u; ++ti) {
                        if (ranges_overlap(va_ms, ms_bytes, tensor_va(p_post.tensors[ti]),
                                           tensor_span_bytes(p_post.tensors[ti]))) {
                            overlaps_post = true;
                            break;
                        }
                    }
                    if (!overlaps_post && span_untouched_in_range(p + 1u, i, va_ms, ms_bytes)) {
                        chosen_ms_va = va_ms;
                    }
                }
                if (chosen_ms_va == 0ULL && allow_scratch_ms &&
                    scratch_ms_va != 0ULL && ms_bytes <= scratch_ms_bytes &&
                    has_sole_reader(i, "ms", i + 1u) &&
                    (!have_scratch_ms_reader || p > last_scratch_ms_reader)) {
                    chosen_ms_va = scratch_ms_va;
                    used_scratch = true;
                }
                if (chosen_ms_va == 0ULL) return false;

                p_post.kernel_text_hbm_va = mhc_post_va;
                p_post.code_hash          = mhc_post_hash;
                p_post.small_vlm          = mhc_post_small_vlm;
                p_post.tensors.reserve(6u);
                p_post.tensors.push_back(::ge::make_tpc_tensor_2d(chosen_ms_va, ::ge::kTpcDtFp32, r0.rows, 1u));
                p_post.srfs[0] = (p_post.srfs[0] & ~0x0Fu) | 3u;
                p_post.srfs[1] = 0u;
                // Mode 3 requires begin[0] == 0 so every TPC sweeps the full hidden dim per token.
                p_post.grid_size[0] = 1u;
                p_post.grid_size[1] = r0.rows;
                p_post.grid_size[2] = 1u;
                p_post.grid_size[3] = 1u;
                p_post.grid_size[4] = 1u;
                p_post.box_size[0]  = 1u;
                p_post.box_size[1]  = std::max(1u, (r0.rows + banz::kG2DefaultTpcCores - 1u) /
                                                       banz::kG2DefaultTpcCores);
                p_post.box_size[2]  = 1u;
                p_post.box_size[3]  = 1u;
                p_post.box_size[4]  = 1u;

                FusedOpEntry post_entry{};
                post_entry.sig = compute_tpc_sig(0x4D4843504F535433ULL ^ uint64_t(rp.dispatch_idx), p_post);
                post_entry.tpc = std::move(p_post);
                const int32_t post_eidx = static_cast<int32_t>(built.fused_entries.size());
                built.fused_entries.push_back(std::move(post_entry));

                built.role_by_dispatch[rp.dispatch_idx]       = kRoleFusedMsPost;
                built.fused_idx_by_dispatch[rp.dispatch_idx]  = post_eidx;
                built.post_ms_va_by_dispatch[rp.dispatch_idx] = chosen_ms_va;

                out_ms_va        = chosen_ms_va;
                out_used_scratch = used_scratch;
                return true;
            };

            for (size_t i = 0u; i < ops.size(); ++i) {
                const ::banz::OpDispatchRecord& r0 = ops[i];
                if (r0.op_kind != ::banz::StepOpKind::TPC || !is_hc_mixes_op_name(r0.op_name)) continue;

                const bool can_mme          = should_replace(r0, min_rows);
                const bool r0_upstream_exp  = (bufs.op_hooks.expand_pred && bufs.op_hooks.expand_pred(r0));
                const bool mme_inline       = can_mme && inline_on && r0.rows >= inline_min_rows && !r0_upstream_exp;
                const bool mme_replace_only = can_mme && !mme_inline;

                bool fused_this_stage = false;
                if ((want_fuse_sinkhorn || want_super_post_norm) && i + 2u < ops.size()) {
                    const ::banz::OpDispatchRecord& r1 = ops[i + 1u];
                    const ::banz::OpDispatchRecord& r2 = ops[i + 2u];
                    if (r1.op_kind == ::banz::StepOpKind::TPC && r2.op_kind == ::banz::StepOpKind::TPC &&
                        r1.layer_idx == r0.layer_idx && r2.layer_idx == r0.layer_idx &&
                        r1.rows == r0.rows && r2.rows == r0.rows && r0.rows > 0u &&
                        is_matching_hc_sinkhorn_op(r0.op_name, r1.op_name) &&
                        is_matching_hc_norm_op(r1.op_name, r2.op_name) &&
                        !op_claimed(r1) && !op_blocked(r2)) {
                        ++total_mhc_stages;
                        ::ge::TpcLaunchParams p_sink{};
                        p_sink.kernel_text_hbm_va = (sinkhorn_va != 0ULL) ? sinkhorn_va : hc_norm_va;
                        std::string berr;
                        bool ok = bufs.tpc_params_cb(r1, p_sink, &berr) &&
                                  p_sink.tensors.size() >= 7u && p_sink.srfs.size() >= 5u;

                        // Obtain base norm launch params for r2: either unclaimed via `tpc_params_cb`
                        // or absorbed from an upstream `banz_dsv4_hc_norm_q32_bf16` hook (such as
                        // `dense_fp8.install_skip_quant_hooks` with `flags | 8` + FP8 `out_q`).
                        ::ge::TpcLaunchParams p_norm{};
                        bool absorbed_upstream_norm = false;
                        if (ok) {
                            const bool r2_exp = (bufs.op_hooks.expand_pred && bufs.op_hooks.expand_pred(r2));
                            const bool r2_rep = (bufs.op_hooks.replace_pred && bufs.op_hooks.replace_pred(r2));
                            if (!r2_exp && !r2_rep) {
                                p_norm.kernel_text_hbm_va = hc_norm_va;
                                p_norm.code_hash          = hc_norm_hash;
                                p_norm.small_vlm          = hc_norm_small_vlm;
                                ok = bufs.tpc_params_cb(r2, p_norm, &berr);
                            } else if (r2_exp && bufs.op_hooks.expand_fn) {
                                std::vector<::ge::MmeDescriptorTemplate> tmp_tmpls;
                                std::vector<::ge::ChainOpSpec>           tmp_ops;
                                uint64_t                                 tmp_sig  = 0ULL;
                                uint8_t                                  tmp_last = 0xFFu;
                                if (bufs.op_hooks.expand_fn(r2, ::ge::kScalGroupTpc, tmp_tmpls, tmp_ops,
                                                            tmp_sig, tmp_last, &berr) &&
                                    tmp_ops.size() == 1u &&
                                    tmp_ops[0].engine_group == ::ge::kScalGroupTpc &&
                                    tmp_ops[0].tpc.kernel_text_hbm_va == hc_norm_va &&
                                    tmp_ops[0].tpc.srfs.size() == 2u &&
                                    (tmp_ops[0].tpc.tensors.size() == 5u ||
                                     (tmp_ops[0].tpc.tensors.size() == 13u &&
                                      (tmp_ops[0].tpc.srfs[1] & kHcNormFlagDualF8) != 0u))) {
                                    p_norm = std::move(tmp_ops[0].tpc);
                                    absorbed_upstream_norm = true;
                                } else {
                                    ok = false;
                                }
                            } else {
                                ok = false;
                            }
                        }

                        const bool p_norm_dual_f8 =
                            ok && p_norm.tensors.size() == 13u && p_norm.srfs.size() == 2u &&
                            (p_norm.srfs[1] & kHcNormFlagDualF8) != 0u;
                        if (ok && (p_norm.tensors.size() == 5u || p_norm_dual_f8) && p_norm.srfs.size() == 2u &&
                            (p_norm.srfs[1] & kHcNormFlagFusedSinkhorn) == 0u &&
                            p_norm.grid_size[0] == r0.rows && p_norm.box_size[0] >= 1u) {
                            const uint32_t rows       = r0.rows;
                            const uint32_t norm_flags = p_norm.srfs[1];
                            const auto&    t_x        = p_norm.tensors[0];
                            const auto&    t_pre_in   = p_norm.tensors[1];
                            const auto&    t_w        = p_norm.tensors[2];
                            const auto&    t_o        = p_norm.tensors[3];
                            const auto&    t_oq       = p_norm.tensors[4];
                            const ::ge::BlockTpcTensor t_df8 =
                                p_norm_dual_f8 ? p_norm.tensors[12] : ::ge::BlockTpcTensor{};

                            ::ge::BlockTpcTensor t_mixes = p_sink.tensors[0];
                            ::ge::BlockTpcTensor t_ms    = p_sink.tensors[1];
                            const auto&          t_scale = p_sink.tensors[2];
                            const auto&          t_base  = p_sink.tensors[3];
                            const auto&          t_pre_o = p_sink.tensors[4];
                            const auto&          t_pst_o = p_sink.tensors[5];
                            const auto&          t_cmb_o = p_sink.tensors[6];

                            const bool dtypes_ok =
                                tensor_dtype(t_mixes) == ::ge::kTpcDtFp32 &&
                                tensor_dtype(t_ms) == ::ge::kTpcDtFp32 &&
                                tensor_dtype(t_scale) == ::ge::kTpcDtFp32 &&
                                tensor_dtype(t_base) == ::ge::kTpcDtFp32 &&
                                tensor_dtype(t_pre_o) == ::ge::kTpcDtFp32 &&
                                tensor_dtype(t_pst_o) == ::ge::kTpcDtFp32 &&
                                tensor_dtype(t_cmb_o) == ::ge::kTpcDtFp32 &&
                                tensor_dtype(t_x) == ::ge::kTpcDtBf16 &&
                                tensor_dtype(t_pre_in) == ::ge::kTpcDtFp32 &&
                                tensor_dtype(t_w) == ::ge::kTpcDtBf16 &&
                                (((norm_flags & 8u) != 0u) ? (tensor_dtype(t_oq) == ::ge::kTpcDtFp8_143)
                                                           : (tensor_dtype(t_oq) == ::ge::kTpcDtBf16)) &&
                                (!p_norm_dual_f8 ||
                                 ((norm_flags & 8u) == 0u && (norm_flags & 4u) != 0u &&
                                  tensor_dtype(t_df8) == ::ge::kTpcDtFp8_143 &&
                                  t_df8.dim_0_size == t_w.dim_0_size && t_df8.dim_1_size == rows &&
                                  t_df8.dim_2_size >= 2u && t_df8.dim_2_stride > 0u));

                            const bool shapes_ok =
                                t_mixes.dim_0_size == rows && t_mixes.dim_1_size >= 24u &&
                                t_ms.dim_0_size >= rows &&
                                t_scale.dim_0_size >= 3u && t_base.dim_0_size >= 24u &&
                                t_pre_o.dim_0_size == rows && t_pre_o.dim_1_size == 4u &&
                                t_pre_o.dim_0_stride == 1u && t_pre_o.dim_1_stride == rows &&
                                t_pst_o.dim_0_size == rows && t_pst_o.dim_1_size == 4u &&
                                t_pst_o.dim_0_stride == 1u && t_pst_o.dim_1_stride == rows &&
                                t_cmb_o.dim_0_size == rows && t_cmb_o.dim_1_size == 16u &&
                                t_cmb_o.dim_0_stride == 1u && t_cmb_o.dim_1_stride == rows &&
                                t_oq.dim_1_size == rows;

                            const uint64_t va_mixes  = tensor_va(t_mixes);
                            const uint64_t va_ms     = tensor_va(t_ms);
                            const uint64_t va_scale  = tensor_va(t_scale);
                            const uint64_t va_base   = tensor_va(t_base);
                            const uint64_t va_pre_o  = tensor_va(t_pre_o);
                            const uint64_t va_pst_o  = tensor_va(t_pst_o);
                            const uint64_t va_cmb_o  = tensor_va(t_cmb_o);
                            const uint64_t va_x      = tensor_va(t_x);
                            const uint64_t va_pre_in = tensor_va(t_pre_in);
                            const uint64_t va_w      = tensor_va(t_w);
                            const uint64_t va_o      = tensor_va(t_o);
                            const uint64_t va_oq     = tensor_va(t_oq);
                            const uint64_t va_df8    = p_norm_dual_f8 ? tensor_va(t_df8) : 0ULL;

                            const bool vas_nonzero =
                                va_mixes != 0ULL && va_ms != 0ULL && va_scale != 0ULL && va_base != 0ULL &&
                                va_pre_o != 0ULL && va_pst_o != 0ULL && va_cmb_o != 0ULL &&
                                va_x != 0ULL && va_w != 0ULL &&
                                ((norm_flags & 1u) == 0u || va_pre_in != 0ULL) &&
                                ((norm_flags & 2u) == 0u || va_o != 0ULL) &&
                                ((norm_flags & 12u) == 0u || va_oq != 0ULL) &&
                                (!p_norm_dual_f8 || (va_df8 != 0ULL && (va_df8 % 256ULL) == 0ULL));

                            // Parallel 64-token tile ownership when `rows % 64 == 0` requires 256B base alignment.
                            const bool align_ok =
                                ((rows % 64u) != 0u) ||
                                ((va_pre_o % 256ULL) == 0ULL && (va_pst_o % 256ULL) == 0ULL &&
                                 (va_cmb_o % 256ULL) == 0ULL);

                            if (dtypes_ok && shapes_ok && vas_nonzero && align_ok) {
                                struct Span {
                                    uint64_t lo;
                                    uint64_t sz;
                                };
                                const uint64_t oq_sz = ((norm_flags & 8u) != 0u)
                                                           ? std::max<uint64_t>(
                                                                 tensor_span_bytes(t_oq),
                                                                 uint64_t(t_oq.dim_2_stride) +
                                                                     uint64_t(rows) * sizeof(float))
                                                           : tensor_span_bytes(t_oq);
                                const uint64_t df8_sz =
                                    p_norm_dual_f8
                                        ? std::max<uint64_t>(
                                              tensor_span_bytes(t_df8),
                                              uint64_t(t_df8.dim_2_stride) + uint64_t(rows) * sizeof(float))
                                        : 0ULL;
                                const Span sp_pre_o{va_pre_o, tensor_span_bytes(t_pre_o)};
                                const Span sp_pst_o{va_pst_o, tensor_span_bytes(t_pst_o)};
                                const Span sp_cmb_o{va_cmb_o, tensor_span_bytes(t_cmb_o)};
                                const Span sp_x{va_x, tensor_span_bytes(t_x)};
                                const Span sp_pre_in{va_pre_in, (norm_flags & 1u) ? tensor_span_bytes(t_pre_in) : 0ULL};
                                const Span sp_w{va_w, tensor_span_bytes(t_w)};
                                const Span sp_o{va_o, (norm_flags & 2u) ? tensor_span_bytes(t_o) : 0ULL};
                                const Span sp_oq{va_oq, (norm_flags & 12u) ? oq_sz : 0ULL};
                                const Span sp_df8{va_df8, df8_sz};
                                const Span sp_scale{va_scale, tensor_span_bytes(t_scale)};
                                const Span sp_base{va_base, tensor_span_bytes(t_base)};
                                const Span sp_mixes{va_mixes, tensor_span_bytes(t_mixes)};
                                const Span sp_ms{va_ms, tensor_span_bytes(t_ms)};

                                auto ov = [](const Span& a, const Span& b) noexcept {
                                    return ranges_overlap(a.lo, a.sz, b.lo, b.sz);
                                };

                                // Check all non-redirectable buffers for strict disjointness.
                                bool fixed_disjoint =
                                    !ov(sp_pre_o, sp_pst_o) && !ov(sp_pre_o, sp_cmb_o) && !ov(sp_pst_o, sp_cmb_o);
                                const Span sink_outs[3] = {sp_pre_o, sp_pst_o, sp_cmb_o};
                                const Span fixed_other[8] = {sp_x, sp_pre_in, sp_w, sp_o, sp_oq, sp_df8, sp_scale, sp_base};
                                for (const Span& so : sink_outs) {
                                    for (const Span& fo : fixed_other) {
                                        if (ov(so, fo)) fixed_disjoint = false;
                                    }
                                }
                                if (ov(sp_o, sp_scale) || ov(sp_o, sp_base) ||
                                    ov(sp_oq, sp_scale) || ov(sp_oq, sp_base) ||
                                    ov(sp_df8, sp_scale) || ov(sp_df8, sp_base) ||
                                    ov(sp_df8, sp_x) || ov(sp_df8, sp_pre_in) || ov(sp_df8, sp_w) ||
                                    ov(sp_df8, sp_o) || ov(sp_df8, sp_oq)) {
                                    fixed_disjoint = false;
                                }

                                // Check whether `mixes_t` or `ms` overlaps any output of the fused op
                                // (`pre_out`, `post_out`, `comb_out`, `out`, `out_q`, `out_f8`).
                                bool mix_overlaps_out = false;
                                const Span all_outs[6] = {sp_pre_o, sp_pst_o, sp_cmb_o, sp_o, sp_oq, sp_df8};
                                for (const Span& ao : all_outs) {
                                    if (ov(sp_mixes, ao) || ov(sp_ms, ao)) {
                                        mix_overlaps_out = true;
                                        break;
                                    }
                                }

                                bool need_scratch_redir = false;
                                bool can_fuse_va        = fixed_disjoint;
                                ::ge::TpcLaunchParams p_r0_redir{};
                                bool have_r0_tpc_redir  = false;

                                if (can_fuse_va && mix_overlaps_out) {
                                    const uint64_t need_mix =
                                        uint64_t(rows) * uint64_t(t_mixes.dim_1_size) * sizeof(float);
                                    const uint64_t need_ms = uint64_t(rows) * sizeof(float);
                                    const bool scratch_ok =
                                        scratch_mixes_va != 0ULL && scratch_ms_va != 0ULL &&
                                        need_mix <= scratch_mixes_bytes && need_ms <= scratch_ms_bytes &&
                                        has_sole_reader(i, "mixes", i + 1u) &&
                                        has_sole_reader(i, "ms", i + 1u);
                                    if (!scratch_ok) {
                                        can_fuse_va = false;
                                    } else if (mme_inline || mme_replace_only) {
                                        need_scratch_redir = true;
                                    } else if (!can_mme && hc_mixes_tpc_ready && !op_claimed(r0)) {
                                        p_r0_redir.kernel_text_hbm_va = hc_mixes_tpc_va;
                                        p_r0_redir.code_hash          = hc_mixes_tpc_hash;
                                        p_r0_redir.small_vlm          = hc_mixes_tpc_small_vlm;
                                        if (bufs.tpc_params_cb(r0, p_r0_redir, &berr) &&
                                            p_r0_redir.tensors.size() >= 4u &&
                                            tensor_va(p_r0_redir.tensors[2]) == va_mixes &&
                                            tensor_va(p_r0_redir.tensors[3]) == va_ms) {
                                            set_tensor_va(p_r0_redir.tensors[2], scratch_mixes_va);
                                            set_tensor_va(p_r0_redir.tensors[3], scratch_ms_va);
                                            need_scratch_redir = true;
                                            have_r0_tpc_redir  = true;
                                        } else {
                                            can_fuse_va = false;
                                        }
                                    } else {
                                        can_fuse_va = false;
                                    }
                                }

                                if (!can_fuse_va) {
                                    ++va_blocked;
                                } else {
                                    // Wave-23D Super-Kernel (`BANZ_DSV41_HC_MIXES_SUPER_POST_NORM=1`):
                                    // Upgrade immediate `mhc_ms_post_bf16` producer `ops[p]` to `mode=4`
                                    // (emitting `y_streams` + `ms_out` + next-sublayer `norm_out` + `norm_out_q`
                                    // in ONE pass with ZERO `y_streams` HBM re-read!), absorb `r2` (`hc_norm`),
                                    // and fuse `r1` (`mhc_sinkhorn_f32`) into `mla_q_norm` (`flags |= 16`)
                                    // when eligible (else emit standalone `r1` waiting `kWaitMme`).
                                    bool super_fused = false;
                                    if (want_super_post_norm && (mme_inline || mme_replace_only) &&
                                        aplan_valid && (norm_flags & 1u) != 0u && (norm_flags & 12u) != 12u) {
                                        const int64_t p_idx = find_immediate_x_producer(i);
                                        if (p_idx >= 0) {
                                            const size_t p = static_cast<size_t>(p_idx);
                                            const ::banz::OpDispatchRecord& rp = ops[p];
                                            const bool rp_is_mixer =
                                                (rp.op_name == kHcPostMixerOpName || rp.op_name == kHcPostAttnOpName);
                                            const bool rp_ok =
                                                rp.op_kind == ::banz::StepOpKind::TPC &&
                                                is_mhc_post_scatter_op_name(rp.op_name) &&
                                                (!rp_is_mixer || allow_mixer_super) &&
                                                rp.rows == rows && !op_claimed(rp) &&
                                                rp.dispatch_idx < built.role_by_dispatch.size() &&
                                                built.role_by_dispatch[rp.dispatch_idx] == kRoleNone;
                                            ResolvedOpArgs r0_args{};
                                            if (rp_ok && resolve_op_args(r0, bufs.tpc_params_cb, r0_args) &&
                                                r0_args.write_ms && r0_args.x_va == va_x &&
                                                r0_args.ms_va == va_ms) {
                                                ::ge::TpcLaunchParams p_post{};
                                                p_post.kernel_text_hbm_va = mhc_post_va;
                                                p_post.code_hash          = mhc_post_hash;
                                                p_post.small_vlm          = mhc_post_small_vlm;
                                                std::string perr;
                                                if (bufs.tpc_params_cb(rp, p_post, &perr) &&
                                                    p_post.tensors.size() == 5u && p_post.srfs.size() == 2u &&
                                                    (p_post.srfs[0] & 0x0Fu) == 0u && p_post.srfs[1] == 0u) {
                                                    const auto& ty = p_post.tensors[4];
                                                    const uint32_t hid = ty.dim_0_size;
                                                    const bool post_layout_ok =
                                                        tensor_dtype(ty) == ::ge::kTpcDtBf16 &&
                                                        tensor_va(ty) == va_x &&
                                                        ty.dim_1_size == 4u && ty.dim_2_size == rows &&
                                                        hid > 0u && (hid % 128u) == 0u &&
                                                        hid <= kHcMixesSuperMaxHidden &&
                                                        uint64_t(hid) * 4ULL == uint64_t(r0_args.width) &&
                                                        t_w.dim_0_size == hid &&
                                                        ty.dim_0_stride == 1u && ty.dim_1_stride == hid &&
                                                        ty.dim_2_stride == r0_args.width;
                                                    bool post_vas_ok = post_layout_ok;
                                                    for (size_t ti = 0u; ti < 5u && post_vas_ok; ++ti) {
                                                        if (tensor_va(p_post.tensors[ti]) == 0ULL) post_vas_ok = false;
                                                    }
                                                    // Choose disjoint `ms_out` VA (arena if safe, else scratch_ms_va).
                                                    const uint64_t ms_bytes = uint64_t(rows) * sizeof(float);
                                                    uint64_t chosen_ms_va = 0ULL;
                                                    bool     used_scratch_ms = false;
                                                    if (post_vas_ok && !need_scratch_redir && va_ms != 0ULL) {
                                                        bool ov_p = false;
                                                        for (size_t ti = 0u; ti < 5u; ++ti) {
                                                            if (ranges_overlap(va_ms, ms_bytes,
                                                                               tensor_va(p_post.tensors[ti]),
                                                                               tensor_span_bytes(p_post.tensors[ti]))) {
                                                                ov_p = true;
                                                                break;
                                                            }
                                                        }
                                                        if (!ov_p && span_untouched_in_range(p + 1u, i, va_ms, ms_bytes)) {
                                                            chosen_ms_va = va_ms;
                                                        }
                                                    }
                                                    if (post_vas_ok && chosen_ms_va == 0ULL &&
                                                        scratch_ms_va != 0ULL && ms_bytes <= scratch_ms_bytes &&
                                                        has_sole_reader(i, "ms", i + 1u) &&
                                                        (!have_scratch_ms_reader || p > last_scratch_ms_reader)) {
                                                        chosen_ms_va    = scratch_ms_va;
                                                        used_scratch_ms = true;
                                                    }

                                                    // Prove `next_pre` (`t_pre_in`) is ready before `ops[p]` and untouched
                                                    // through `ops[i+2]`, and `norm_out`/`norm_out_q` are 100% disjoint
                                                    // from `ops[p]` inputs/outputs, `r0` mixes/ms, and `r1` Sinkhorn.
                                                    const uint64_t eff_mix_va =
                                                        need_scratch_redir ? scratch_mixes_va : va_mixes;
                                                    const Span sp_eff_mix{eff_mix_va, sp_mixes.sz};
                                                    const Span sp_eff_ms{chosen_ms_va, ms_bytes};
                                                    bool super_safe = (chosen_ms_va != 0ULL) &&
                                                        span_unwritten_in_range(p, i + 3u, sp_pre_in.lo, sp_pre_in.sz) &&
                                                        !ov(sp_pre_in, sp_eff_ms) && !ov(sp_pre_in, sp_o) &&
                                                        !ov(sp_pre_in, sp_oq) &&
                                                        !ov(sp_o, sp_oq) && !ov(sp_o, sp_eff_ms) && !ov(sp_oq, sp_eff_ms) &&
                                                        !ov(sp_o, sp_eff_mix) && !ov(sp_oq, sp_eff_mix) &&
                                                        !ov(sp_o, sp_w) && !ov(sp_oq, sp_w) &&
                                                        (sp_o.sz == 0ULL || span_untouched_in_range(p + 1u, i, sp_o.lo, sp_o.sz)) &&
                                                        (sp_oq.sz == 0ULL || span_untouched_in_range(p + 1u, i, sp_oq.lo, sp_oq.sz));
                                                    // Exact row-wise in-place `norm_out == h_sub` is 100% race-free on
                                                    // non-Direct-RX `mhc_post_ffn_scatter`: each TPC finishes reading
                                                    // row `t` of `h_sub` (`SW_L0CS`) in Phase 1 before writing row `t`
                                                    // of `norm_out` (same 256B-aligned cachelines, zero cross-TPC overlap).
                                                    const auto& t_hsub = p_post.tensors[1];
                                                    const bool hsub_inplace_o_ok =
                                                        !rp_is_mixer &&
                                                        (norm_flags & 2u) != 0u &&
                                                        tensor_dtype(t_hsub) == ::ge::kTpcDtBf16 &&
                                                        tensor_dtype(t_o) == ::ge::kTpcDtBf16 &&
                                                        tensor_va(t_o) == tensor_va(t_hsub) &&
                                                        t_hsub.dim_0_size == hid && t_hsub.dim_1_size == rows &&
                                                        t_hsub.dim_0_stride == 1u && t_hsub.dim_1_stride == hid &&
                                                        t_o.dim_0_size == hid && t_o.dim_1_size == rows &&
                                                        t_o.dim_0_stride == 1u && t_o.dim_1_stride == hid &&
                                                        sp_o.sz == tensor_span_bytes(t_hsub);
                                                    for (size_t ti = 0u; ti < 5u && super_safe; ++ti) {
                                                        const Span sp_pt{tensor_va(p_post.tensors[ti]),
                                                                         tensor_span_bytes(p_post.tensors[ti])};
                                                        if (ov(sp_pt, sp_oq)) super_safe = false;
                                                        if (ov(sp_pt, sp_o) && !(ti == 1u && hsub_inplace_o_ok)) {
                                                            super_safe = false;
                                                        }
                                                    }
                                                    if (super_safe &&
                                                        (ov(sp_pre_in, Span{tensor_va(ty), tensor_span_bytes(ty)}) ||
                                                         ov(sp_w, Span{tensor_va(ty), tensor_span_bytes(ty)}))) {
                                                        super_safe = false;
                                                    }
                                                    if (!super_safe) {
                                                        ++super_va_blocked;
                                                    }

                                                    // Now decide `r1` (`mhc_sinkhorn_f32`):
                                                    // (A) Prefer fusing `r1` into `mla_q_norm` (`flags |= 16`) on
                                                    //     `mhc_pre_attn_collapse` (eliminating `r1` launch/barrier and
                                                    //     enabling B2B MME between `hc_mixes` and `mla_qkv_a_proj`!).
                                                    // (B) Fallback: emit standalone `mhc_sinkhorn_f32` (`kRoleSuperSinkhorn`)
                                                    //     waiting `kWaitMme` (~12 us, 0.2 MiB, zero `y_streams` re-read!).
                                                    bool   fused_r1_into_qn = false;
                                                    size_t qn_pos           = 0u;
                                                    ::ge::TpcLaunchParams p_qn_fused{};
                                                    if (super_safe && want_super_q_sink &&
                                                        r0.op_name == kHcMixesPreAttnOpName &&
                                                        i + 4u < ops.size()) {
                                                        const auto& r_qkv = ops[i + 3u];
                                                        const auto& r_qn  = ops[i + 4u];
                                                        if (r_qkv.op_kind == ::banz::StepOpKind::MME &&
                                                            r_qkv.layer_idx == r0.layer_idx &&
                                                            r_qkv.op_name == kHcMixesQkvAOpName &&
                                                            r_qn.op_kind == ::banz::StepOpKind::TPC &&
                                                            r_qn.layer_idx == r0.layer_idx &&
                                                            r_qn.rows == rows &&
                                                            r_qn.op_name == kHcMixesQNormOpName &&
                                                            !op_blocked(r_qn) &&
                                                            r_qn.dispatch_idx < built.role_by_dispatch.size() &&
                                                            built.role_by_dispatch[r_qn.dispatch_idx] == kRoleNone) {
                                                            ::ge::TpcLaunchParams p_qn{};
                                                            bool qn_ok = false;
                                                            const bool qn_exp =
                                                                (bufs.op_hooks.expand_pred && bufs.op_hooks.expand_pred(r_qn));
                                                            const bool qn_rep =
                                                                (bufs.op_hooks.replace_pred && bufs.op_hooks.replace_pred(r_qn));
                                                            if (!qn_exp && !qn_rep) {
                                                                p_qn.kernel_text_hbm_va = hc_norm_va;
                                                                p_qn.code_hash          = hc_norm_hash;
                                                                p_qn.small_vlm          = hc_norm_small_vlm;
                                                                qn_ok = bufs.tpc_params_cb(r_qn, p_qn, &perr);
                                                            } else if (qn_exp && bufs.op_hooks.expand_fn) {
                                                                std::vector<::ge::MmeDescriptorTemplate> tmp_tmpls;
                                                                std::vector<::ge::ChainOpSpec>           tmp_ops;
                                                                uint64_t                                 tmp_sig  = 0ULL;
                                                                uint8_t                                  tmp_last = 0xFFu;
                                                                if (bufs.op_hooks.expand_fn(r_qn, ::ge::kScalGroupTpc,
                                                                                            tmp_tmpls, tmp_ops,
                                                                                            tmp_sig, tmp_last, &perr) &&
                                                                    tmp_ops.size() == 1u &&
                                                                    tmp_ops[0].engine_group == ::ge::kScalGroupTpc &&
                                                                    tmp_ops[0].tpc.kernel_text_hbm_va == hc_norm_va &&
                                                                    tmp_ops[0].tpc.tensors.size() == 5u &&
                                                                    tmp_ops[0].tpc.srfs.size() == 2u) {
                                                                    p_qn  = std::move(tmp_ops[0].tpc);
                                                                    qn_ok = true;
                                                                }
                                                            }
                                                            if (qn_ok && p_qn.tensors.size() == 5u && p_qn.srfs.size() == 2u &&
                                                                (p_qn.srfs[1] & 1u) == 0u &&
                                                                (p_qn.srfs[1] & kHcNormFlagFusedSinkhorn) == 0u &&
                                                                p_qn.grid_size[0] == rows && p_qn.box_size[0] >= 1u) {
                                                                const uint32_t qn_f  = p_qn.srfs[1];
                                                                const auto&    q_tx  = p_qn.tensors[0];
                                                                const auto&    q_tw  = p_qn.tensors[2];
                                                                const auto&    q_to  = p_qn.tensors[3];
                                                                const auto&    q_toq = p_qn.tensors[4];
                                                                const uint64_t q_oq_sz =
                                                                    ((qn_f & 8u) != 0u)
                                                                        ? std::max<uint64_t>(
                                                                              tensor_span_bytes(q_toq),
                                                                              uint64_t(q_toq.dim_2_stride) +
                                                                                  uint64_t(rows) * sizeof(float))
                                                                        : tensor_span_bytes(q_toq);
                                                                const Span sp_qx{tensor_va(q_tx), tensor_span_bytes(q_tx)};
                                                                const Span sp_qw{tensor_va(q_tw), tensor_span_bytes(q_tw)};
                                                                const Span sp_qo{tensor_va(q_to), (qn_f & 2u) ? tensor_span_bytes(q_to) : 0ULL};
                                                                const Span sp_qoq{tensor_va(q_toq), (qn_f & 12u) ? q_oq_sz : 0ULL};
                                                                bool qn_redir_mix = need_scratch_redir;
                                                                const bool mix_needs_redir =
                                                                    !span_untouched_in_range(i + 3u, i + 4u, sp_eff_mix.lo, sp_eff_mix.sz) ||
                                                                    ov(sp_qo, sp_eff_mix) || ov(sp_qoq, sp_eff_mix);
                                                                if (!qn_redir_mix && mix_needs_redir &&
                                                                    scratch_mixes_va != 0ULL && sp_mixes.sz <= scratch_mixes_bytes &&
                                                                    has_sole_reader(i, "mixes", i + 1u)) {
                                                                    qn_redir_mix = true;
                                                                }
                                                                bool qn_redir_ms = used_scratch_ms;
                                                                const bool ms_needs_redir =
                                                                    !span_untouched_in_range(i + 3u, i + 4u, sp_eff_ms.lo, sp_eff_ms.sz) ||
                                                                    ov(sp_qo, sp_eff_ms) || ov(sp_qoq, sp_eff_ms);
                                                                if (!qn_redir_ms && ms_needs_redir &&
                                                                    scratch_ms_va != 0ULL && ms_bytes <= scratch_ms_bytes &&
                                                                    has_sole_reader(i, "ms", i + 1u) &&
                                                                    (!have_scratch_ms_reader || p > last_scratch_ms_reader)) {
                                                                    qn_redir_ms = true;
                                                                }
                                                                const Span sp_qn_mix{qn_redir_mix ? scratch_mixes_va : sp_eff_mix.lo, sp_eff_mix.sz};
                                                                const Span sp_qn_ms{qn_redir_ms ? scratch_ms_va : sp_eff_ms.lo, ms_bytes};
                                                                bool qn_disjoint =
                                                                    (qn_redir_mix ||
                                                                     span_untouched_in_range(i + 3u, i + 4u, sp_qn_mix.lo, sp_qn_mix.sz)) &&
                                                                    (qn_redir_ms ||
                                                                     span_untouched_in_range(i + 3u, i + 4u, sp_qn_ms.lo, sp_qn_ms.sz)) &&
                                                                    span_untouched_in_range(i + 3u, i + 4u, sp_pre_o.lo, sp_pre_o.sz) &&
                                                                    span_untouched_in_range(i + 3u, i + 4u, sp_pst_o.lo, sp_pst_o.sz) &&
                                                                    span_untouched_in_range(i + 3u, i + 4u, sp_cmb_o.lo, sp_cmb_o.sz);
                                                                const Span q_other[4] = {sp_qx, sp_qw, sp_qo, sp_qoq};
                                                                for (const Span& so : sink_outs) {
                                                                    for (const Span& qo : q_other) {
                                                                        if (ov(so, qo)) qn_disjoint = false;
                                                                    }
                                                                    if (ov(so, sp_qn_mix) || ov(so, sp_qn_ms)) qn_disjoint = false;
                                                                }
                                                                if (ov(sp_qo, sp_qn_mix) || ov(sp_qo, sp_qn_ms) ||
                                                                    ov(sp_qoq, sp_qn_mix) || ov(sp_qoq, sp_qn_ms) ||
                                                                    ov(sp_qo, sp_scale) || ov(sp_qo, sp_base) ||
                                                                    ov(sp_qoq, sp_scale) || ov(sp_qoq, sp_base)) {
                                                                    qn_disjoint = false;
                                                                }
                                                                if (qn_disjoint) {
                                                                    if (qn_redir_mix) need_scratch_redir = true;
                                                                    if (qn_redir_ms) {
                                                                        used_scratch_ms = true;
                                                                        chosen_ms_va    = scratch_ms_va;
                                                                    }
                                                                    ::ge::BlockTpcTensor q_tmix = t_mixes;
                                                                    ::ge::BlockTpcTensor q_tms  = t_ms;
                                                                    if (qn_redir_mix) set_tensor_va(q_tmix, scratch_mixes_va);
                                                                    set_tensor_va(q_tms, chosen_ms_va);
                                                                    p_qn_fused = std::move(p_qn);
                                                                    p_qn_fused.kernel_text_hbm_va = hc_norm_va;
                                                                    p_qn_fused.code_hash          = hc_norm_hash;
                                                                    p_qn_fused.small_vlm          = hc_norm_small_vlm;
                                                                    p_qn_fused.tensors.reserve(12u);
                                                                    p_qn_fused.tensors.push_back(q_tmix);
                                                                    p_qn_fused.tensors.push_back(q_tms);
                                                                    p_qn_fused.tensors.push_back(t_scale);
                                                                    p_qn_fused.tensors.push_back(t_base);
                                                                    p_qn_fused.tensors.push_back(t_pre_o);
                                                                    p_qn_fused.tensors.push_back(t_pst_o);
                                                                    p_qn_fused.tensors.push_back(t_cmb_o);
                                                                    p_qn_fused.srfs[1] |= kHcNormFlagFusedSinkhorn;
                                                                    p_qn_fused.srfs.reserve(7u);
                                                                    p_qn_fused.srfs.push_back(p_sink.srfs[0]);
                                                                    p_qn_fused.srfs.push_back(p_sink.srfs[1]);
                                                                    p_qn_fused.srfs.push_back(p_sink.srfs[2]);
                                                                    p_qn_fused.srfs.push_back(p_sink.srfs[3]);
                                                                    p_qn_fused.srfs.push_back(p_sink.srfs[4]);
                                                                    fused_r1_into_qn = true;
                                                                    qn_pos           = i + 4u;
                                                                }
                                                            }
                                                        }
                                                    }

                                                    if (super_safe && (fused_r1_into_qn || (sinkhorn_ready && sinkhorn_va != 0ULL))) {
                                                        // Commit Super-Kernel `mode=4` on `ops[p]`!
                                                        const uint64_t dual_plane_stride =
                                                            p_norm_dual_f8
                                                                ? uint64_t(t_df8.dim_2_stride)
                                                                : detail::align_up_256(uint64_t(hid) * uint64_t(rows));
                                                        const uint64_t dual_rs_bytes = uint64_t(rows) * sizeof(float);
                                                        const uint64_t eff_dual_va =
                                                            p_norm_dual_f8 ? va_df8 : ffn_dual_f8_va;
                                                        const bool dual_bounds_ok =
                                                            p_norm_dual_f8
                                                                ? (eff_dual_va != 0ULL && (eff_dual_va % 256ULL) == 0ULL &&
                                                                   dual_plane_stride <= 0xFFFFFFFFULL)
                                                                : (eff_dual_va != 0ULL && (eff_dual_va % 256ULL) == 0ULL &&
                                                                   dual_plane_stride <= 0xFFFFFFFFULL &&
                                                                   dual_plane_stride + dual_rs_bytes <= ffn_dual_f8_bytes);
                                                        bool emit_ffn_dual_f8 =
                                                            (r0.op_name == kHcMixesPreFfnOpName) &&
                                                            (norm_flags & 4u) != 0u && (norm_flags & 8u) == 0u &&
                                                            dual_bounds_ok;
                                                        if (emit_ffn_dual_f8) {
                                                            const Span sp_dual{eff_dual_va, dual_plane_stride + dual_rs_bytes};
                                                            if (ov(sp_dual, sp_eff_ms) || ov(sp_dual, sp_o) ||
                                                                ov(sp_dual, sp_oq) || ov(sp_dual, sp_pre_in) ||
                                                                ov(sp_dual, sp_w)) {
                                                                emit_ffn_dual_f8 = false;
                                                            }
                                                            for (size_t ti = 0u; ti < 5u && emit_ffn_dual_f8; ++ti) {
                                                                const Span sp_pt{tensor_va(p_post.tensors[ti]),
                                                                                 tensor_span_bytes(p_post.tensors[ti])};
                                                                if (ov(sp_pt, sp_dual)) emit_ffn_dual_f8 = false;
                                                            }
                                                        }
                                                        const ::ge::BlockTpcTensor dummy_rx = p_post.tensors[1];
                                                        p_post.kernel_text_hbm_va = mhc_post_va;
                                                        p_post.code_hash          = mhc_post_hash;
                                                        p_post.small_vlm          = mhc_post_small_vlm;
                                                        p_post.tensors.reserve(emit_ffn_dual_f8 ? 14u : 13u);
                                                        p_post.tensors.push_back(
                                                            ::ge::make_tpc_tensor_2d(chosen_ms_va, ::ge::kTpcDtFp32, rows, 1u));
                                                        p_post.tensors.push_back(dummy_rx); // 6: rx0 (patched by Direct-RX)
                                                        p_post.tensors.push_back(dummy_rx); // 7: rx1
                                                        p_post.tensors.push_back(dummy_rx); // 8: rx2
                                                        p_post.tensors.push_back(t_pre_in); // 9: next_pre
                                                        p_post.tensors.push_back(t_w);      // 10: norm_weight
                                                        p_post.tensors.push_back(t_o);      // 11: norm_out
                                                        p_post.tensors.push_back(t_oq);     // 12: norm_out_q
                                                        uint32_t super_nflags = 1u | (norm_flags & 0x0Eu);
                                                        if (emit_ffn_dual_f8) {
                                                            ::ge::BlockTpcTensor t_super_df8 = ::ge::make_tpc_tensor_2d(
                                                                eff_dual_va, ::ge::kTpcDtFp8_143, hid, rows);
                                                            t_super_df8.dim_2_size    = 2u;
                                                            t_super_df8.dim_2_stride  = static_cast<uint32_t>(dual_plane_stride);
                                                            t_super_df8.tensor_config = (t_super_df8.tensor_config & ~(7u << 16u)) | (2u << 16u);
                                                            p_post.tensors.push_back(t_super_df8); // 13: norm_out_f8
                                                            super_nflags |= 32u;
                                                            built.ffn_dual_f8_by_layer[r0.layer_idx] = {
                                                                eff_dual_va, eff_dual_va + dual_plane_stride};
                                                        }
                                                        p_post.srfs = {
                                                            (p_post.srfs[0] & ~0x0Fu) | 4u,
                                                            super_nflags,
                                                            p_norm.srfs[0],
                                                        };
                                                        p_post.grid_size[0] = 1u;
                                                        p_post.grid_size[1] = rows;
                                                        p_post.grid_size[2] = 1u;
                                                        p_post.grid_size[3] = 1u;
                                                        p_post.grid_size[4] = 1u;
                                                        p_post.box_size[0]  = 1u;
                                                        p_post.box_size[1]  = std::max(1u, (rows + banz::kG2DefaultTpcCores - 1u) /
                                                                                               banz::kG2DefaultTpcCores);
                                                        p_post.box_size[2]  = 1u;
                                                        p_post.box_size[3]  = 1u;
                                                        p_post.box_size[4]  = 1u;

                                                        FusedOpEntry super_entry{};
                                                        super_entry.sig = compute_tpc_sig(
                                                            0x4D48435355505234ULL ^ uint64_t(rp.dispatch_idx), p_post);
                                                        super_entry.tpc = std::move(p_post);
                                                        const int32_t super_eidx =
                                                            static_cast<int32_t>(built.fused_entries.size());
                                                        built.fused_entries.push_back(std::move(super_entry));

                                                        built.role_by_dispatch[rp.dispatch_idx]       = kRoleSuperPostNorm;
                                                        built.fused_idx_by_dispatch[rp.dispatch_idx]  = super_eidx;
                                                        built.post_ms_va_by_dispatch[rp.dispatch_idx] = chosen_ms_va;

                                                        if (mme_inline) {
                                                            built.role_by_dispatch[r0.dispatch_idx] = kRoleExpandMmeOnly;
                                                        } else {
                                                            built.role_by_dispatch[r0.dispatch_idx] = kRoleReplaceMmeOnly;
                                                        }
                                                        built.use_scratch_by_dispatch[r0.dispatch_idx] =
                                                            need_scratch_redir ? 1u : 0u;

                                                        built.role_by_dispatch[r2.dispatch_idx] = kRoleSuperNormAbsorb;

                                                        if (fused_r1_into_qn) {
                                                            FusedOpEntry qn_entry{};
                                                            qn_entry.sig = compute_tpc_sig(
                                                                0x4843514E53494E4BULL ^ uint64_t(ops[qn_pos].dispatch_idx),
                                                                p_qn_fused);
                                                            qn_entry.tpc = std::move(p_qn_fused);
                                                            const int32_t qn_eidx =
                                                                static_cast<int32_t>(built.fused_entries.size());
                                                            built.fused_entries.push_back(std::move(qn_entry));
                                                            built.role_by_dispatch[r1.dispatch_idx] = kRoleFusedSinkhorn;
                                                            built.role_by_dispatch[ops[qn_pos].dispatch_idx] =
                                                                kRoleSuperQNormSink;
                                                            built.fused_idx_by_dispatch[ops[qn_pos].dispatch_idx] =
                                                                qn_eidx;
                                                            if (used_scratch_ms || need_scratch_redir) {
                                                                have_scratch_ms_reader = true;
                                                                last_scratch_ms_reader = qn_pos;
                                                            }
                                                            ++super_q_sink_stages;
                                                        } else {
                                                            p_sink.kernel_text_hbm_va = sinkhorn_va;
                                                            p_sink.code_hash          = sinkhorn_hash;
                                                            p_sink.small_vlm          = sinkhorn_small_vlm;
                                                            if (need_scratch_redir) {
                                                                set_tensor_va(p_sink.tensors[0], scratch_mixes_va);
                                                            }
                                                            set_tensor_va(p_sink.tensors[1], chosen_ms_va);
                                                            FusedOpEntry sink_entry{};
                                                            sink_entry.sig = compute_tpc_sig(
                                                                0x4843535550534E4BULL ^ uint64_t(r1.dispatch_idx), p_sink);
                                                            sink_entry.tpc = std::move(p_sink);
                                                            const int32_t sink_eidx =
                                                                static_cast<int32_t>(built.fused_entries.size());
                                                            built.fused_entries.push_back(std::move(sink_entry));
                                                            built.role_by_dispatch[r1.dispatch_idx]      = kRoleSuperSinkhorn;
                                                            built.fused_idx_by_dispatch[r1.dispatch_idx] = sink_eidx;
                                                            if (used_scratch_ms || need_scratch_redir) {
                                                                have_scratch_ms_reader = true;
                                                                last_scratch_ms_reader = i + 1u;
                                                            }
                                                        }

                                                        super_fused      = true;
                                                        fused_this_stage = true;
                                                        ++super_post_stages;
                                                        if (rp_is_mixer) ++super_mixer_stages;
                                                        else ++super_ffn_stages;
                                                        ++total_ms_post_cand;
                                                        ++fused_ms_post_stages;
                                                        if (used_scratch_ms) ++fused_ms_post_scratch;
                                                        if (absorbed_upstream_norm || (norm_flags & 8u) != 0u) ++fused_fp8;
                                                        if (need_scratch_redir) ++fused_redir;
                                                    }
                                                }
                                            }
                                        }
                                    }
                                    if (super_fused) {
                                        continue;
                                    }
                                    if (!want_fuse_sinkhorn) {
                                        continue;
                                    }

                                    if (need_scratch_redir) {
                                        set_tensor_va(t_mixes, scratch_mixes_va);
                                        set_tensor_va(t_ms, scratch_ms_va);
                                        have_scratch_ms_reader = true;
                                        last_scratch_ms_reader = i + 2u;
                                    }

                                    // P6-15: If `r0` runs on MME and `ops[p]` is the immediate `mhc_ms_post_bf16`
                                    // writer of `r0`'s `x`, upgrade `ops[p]` to `mode=3` so `r0` omits `mhc_ms_bf16`
                                    // completely and `r2` (`hc_norm`) waits only on `kWaitMme`!
                                    bool     fused_ms_post = false;
                                    uint64_t post_ms_va    = 0ULL;
                                    bool     post_scratch  = false;
                                    if (want_fuse_ms_post && (mme_inline || mme_replace_only)) {
                                        ++total_ms_post_cand;
                                        ResolvedOpArgs r0_args{};
                                        if (resolve_op_args(r0, bufs.tpc_params_cb, r0_args) &&
                                            r0_args.write_ms && r0_args.x_va == va_x &&
                                            r0_args.ms_va == va_ms &&
                                            try_fuse_ms_post(i, r0, va_x, va_ms, r0_args.width,
                                                             /*allow_arena_ms=*/!need_scratch_redir,
                                                             /*allow_scratch_ms=*/true,
                                                             post_ms_va, post_scratch)) {
                                            fused_ms_post = true;
                                            if (post_scratch) {
                                                set_tensor_va(t_ms, post_ms_va);
                                                have_scratch_ms_reader = true;
                                                last_scratch_ms_reader = i + 2u;
                                                ++fused_ms_post_scratch;
                                            }
                                            ++fused_ms_post_stages;
                                        }
                                    }

                                    ::ge::TpcLaunchParams p_fused = std::move(p_norm);
                                    p_fused.kernel_text_hbm_va    = hc_norm_va;
                                    p_fused.code_hash             = hc_norm_hash;
                                    p_fused.small_vlm             = hc_norm_small_vlm;
                                    if (p_norm_dual_f8) {
                                        // Upstream `dense_fp8` already populated T12 (`out_f8`) with `flags |= 32`;
                                        // overwrite placeholder T5..T11 with live Sinkhorn tensors while preserving T12!
                                        p_fused.tensors[5]  = t_mixes; // 5: mixes_t  F32 [R, 24]
                                        p_fused.tensors[6]  = t_ms;    // 6: ms       F32 [R]
                                        p_fused.tensors[7]  = t_scale; // 7: scale    F32 [3]
                                        p_fused.tensors[8]  = t_base;  // 8: base     F32 [24]
                                        p_fused.tensors[9]  = t_pre_o; // 9: pre_out  F32 [R, 4]
                                        p_fused.tensors[10] = t_pst_o; // 10: post_out F32 [R, 4]
                                        p_fused.tensors[11] = t_cmb_o; // 11: comb_out F32 [R, 16]
                                        built.ffn_dual_f8_by_layer[r0.layer_idx] = {
                                            va_df8, va_df8 + uint64_t(t_df8.dim_2_stride)};
                                    } else {
                                        p_fused.tensors.reserve(12u);
                                        p_fused.tensors.push_back(t_mixes); // 5: mixes_t  F32 [R, 24]
                                        p_fused.tensors.push_back(t_ms);    // 6: ms       F32 [R]
                                        p_fused.tensors.push_back(t_scale); // 7: scale    F32 [3]
                                        p_fused.tensors.push_back(t_base);  // 8: base     F32 [24]
                                        p_fused.tensors.push_back(t_pre_o); // 9: pre_out  F32 [R, 4]
                                        p_fused.tensors.push_back(t_pst_o); // 10: post_out F32 [R, 4]
                                        p_fused.tensors.push_back(t_cmb_o); // 11: comb_out F32 [R, 16]
                                    }
                                    p_fused.srfs[1] |= kHcNormFlagFusedSinkhorn;
                                    p_fused.srfs.reserve(7u);
                                    p_fused.srfs.push_back(p_sink.srfs[0]); // 2: rms_eps
                                    p_fused.srfs.push_back(p_sink.srfs[1]); // 3: hc_pre_eps
                                    p_fused.srfs.push_back(p_sink.srfs[2]); // 4: hc_sinkhorn_eps
                                    p_fused.srfs.push_back(p_sink.srfs[3]); // 5: post_mult
                                    p_fused.srfs.push_back(p_sink.srfs[4]); // 6: sinkhorn_iters

                                    FusedOpEntry norm_entry{};
                                    norm_entry.sig = compute_tpc_sig(
                                        0x48434E53494E4B31ULL ^ uint64_t(r2.dispatch_idx), p_fused);
                                    norm_entry.tpc = std::move(p_fused);
                                    const int32_t norm_eidx = static_cast<int32_t>(built.fused_entries.size());
                                    built.fused_entries.push_back(std::move(norm_entry));

                                    bool stage_overlap = false;
                                    if (mme_inline) {
                                        if (fused_ms_post) {
                                            stage_overlap                           = false;
                                            built.role_by_dispatch[r0.dispatch_idx] = kRoleExpandMmeOnly;
                                        } else {
                                            stage_overlap = want_overlap;
                                            built.role_by_dispatch[r0.dispatch_idx] =
                                                stage_overlap ? kRoleExpandOverlap : kRoleExpandSerial;
                                        }
                                        built.use_scratch_by_dispatch[r0.dispatch_idx] =
                                            need_scratch_redir ? 1u : 0u;
                                    } else if (mme_replace_only) {
                                        built.role_by_dispatch[r0.dispatch_idx] =
                                            fused_ms_post ? kRoleReplaceMmeOnly : kRoleReplaceOnly;
                                        built.use_scratch_by_dispatch[r0.dispatch_idx] =
                                            need_scratch_redir ? 1u : 0u;
                                    } else if (have_r0_tpc_redir) {
                                        FusedOpEntry mix_entry{};
                                        mix_entry.sig = compute_tpc_sig(
                                            0x48434D5852445231ULL ^ uint64_t(r0.dispatch_idx), p_r0_redir);
                                        mix_entry.tpc = std::move(p_r0_redir);
                                        const int32_t mix_eidx = static_cast<int32_t>(built.fused_entries.size());
                                        built.fused_entries.push_back(std::move(mix_entry));
                                        built.role_by_dispatch[r0.dispatch_idx]      = kRoleTpcMixRedirect;
                                        built.fused_idx_by_dispatch[r0.dispatch_idx] = mix_eidx;
                                    }

                                    built.role_by_dispatch[r1.dispatch_idx]      = kRoleFusedSinkhorn;
                                    built.role_by_dispatch[r2.dispatch_idx]      =
                                        stage_overlap ? kRoleFusedNormOverlap : kRoleFusedNormSerial;
                                    built.fused_idx_by_dispatch[r2.dispatch_idx] = norm_eidx;

                                    fused_this_stage = true;
                                    ++fused_stages;
                                    if (stage_overlap) ++fused_overlap;
                                    if (absorbed_upstream_norm || (norm_flags & 8u) != 0u) ++fused_fp8;
                                    if (p_norm_dual_f8) ++fused_dual_f8;
                                    if (need_scratch_redir) ++fused_redir;
                                }
                            }
                        }
                    }
                }

                if (fused_this_stage) {
                    continue;
                }

                // Fallback (when `BANZ_DSV41_HC_MIXES_FUSE_SINKHORN=0` or stage failed closed):
                // attempt P6-15 mode=3 fusion (arena-VA only, so standalone Sinkhorn reads `va_ms` directly),
                // else preserve exact W15B MME + TPC overlap / serial dispatch.
                if (!can_mme) continue;
                bool fused_ms_post_fb = false;
                if (want_fuse_ms_post) {
                    ++total_ms_post_cand;
                    ResolvedOpArgs r0_args{};
                    uint64_t       post_ms_va   = 0ULL;
                    bool           post_scratch = false;
                    if (resolve_op_args(r0, bufs.tpc_params_cb, r0_args) && r0_args.write_ms &&
                        try_fuse_ms_post(i, r0, r0_args.x_va, r0_args.ms_va, r0_args.width,
                                         /*allow_arena_ms=*/true, /*allow_scratch_ms=*/false,
                                         post_ms_va, post_scratch)) {
                        fused_ms_post_fb = true;
                        ++fused_ms_post_stages;
                    }
                }
                if (mme_replace_only) {
                    built.role_by_dispatch[r0.dispatch_idx] =
                        fused_ms_post_fb ? kRoleReplaceMmeOnly : kRoleReplaceOnly;
                    continue;
                }
                if (fused_ms_post_fb) {
                    built.role_by_dispatch[r0.dispatch_idx] = kRoleExpandMmeOnly;
                    continue;
                }
                bool overlap = false;
                if (want_overlap && sinkhorn_ready && i + 1u < ops.size()) {
                    const ::banz::OpDispatchRecord& r1 = ops[i + 1u];
                    if (r1.op_kind == ::banz::StepOpKind::TPC && r1.layer_idx == r0.layer_idx &&
                        r1.rows == r0.rows && is_matching_hc_sinkhorn_op(r0.op_name, r1.op_name) &&
                        !op_claimed(r1)) {
                        overlap = true;
                        built.role_by_dispatch[r1.dispatch_idx] = kRoleOverlapSinkhorn;
                    }
                }
                built.role_by_dispatch[r0.dispatch_idx] = overlap ? kRoleExpandOverlap : kRoleExpandSerial;
            }

            if (init_rank == 0u && want_super_post_norm && total_mhc_stages > 0u) {
                const uint32_t rbucket = d.rows();
                const uint64_t rbit    = (rbucket < 64u) ? (1ULL << rbucket) : (1ULL << 63u);
                if ((super_logged_rows_mask & rbit) == 0ULL) {
                    super_logged_rows_mask |= rbit;
                    std::fprintf(stderr,
                                 "[INFO] dsv41 hc_mixes_mme super_post_norm: active on %zu/%zu stages "
                                 "(ffn_post=%zu mixer_post=%zu q_norm_sink=%zu va_ov_blocked=%zu, "
                                 "-%zu hc_norm re-reads & -%zu extra Sinkhorn launches, rows=%u)\n",
                                 super_post_stages, total_mhc_stages, super_ffn_stages, super_mixer_stages,
                                 super_q_sink_stages, super_va_blocked, super_post_stages,
                                 super_q_sink_stages, rbucket);
                }
            }
            if (init_rank == 0u && want_fuse_sinkhorn && total_mhc_stages > 0u) {
                const uint32_t rbucket = d.rows();
                const uint64_t rbit    = (rbucket < 64u) ? (1ULL << rbucket) : (1ULL << 63u);
                if ((fuse_logged_rows_mask & rbit) == 0ULL) {
                    fuse_logged_rows_mask |= rbit;
                    std::fprintf(stderr,
                                 "[INFO] dsv41 hc_mixes_mme fuse_sinkhorn: active on %zu/%zu stages "
                                 "(-%zu Sinkhorn launches & barriers/step, overlap=%zu, fp8=%zu, dual_f8=%zu, "
                                 "redir=%zu, va_blocked=%zu, rows=%u)\n",
                                 fused_stages, total_mhc_stages, fused_stages, fused_overlap,
                                 fused_fp8, fused_dual_f8, fused_redir, va_blocked, rbucket);
                }
            }
            if (init_rank == 0u && want_fuse_ms_post && total_ms_post_cand > 0u) {
                const uint32_t rbucket = d.rows();
                const uint64_t rbit    = (rbucket < 64u) ? (1ULL << rbucket) : (1ULL << 63u);
                if ((fuse_ms_logged_rows_mask & rbit) == 0ULL) {
                    fuse_ms_logged_rows_mask |= rbit;
                    std::fprintf(stderr,
                                 "[INFO] dsv41 hc_mixes_mme fuse_ms_post: active on %zu/%zu stages "
                                 "(-%zu mhc_ms_bf16 launches, scratch_ms=%zu, rows=%u)\n",
                                 fused_ms_post_stages, total_ms_post_cand, fused_ms_post_stages,
                                 fused_ms_post_scratch, rbucket);
                }
            }

            auto& slot = overlap_plans[pk];
            slot = std::move(built);
            pi = &slot;
        }
        last_installed_plan = pi;

        auto orig_ep = std::move(bufs.op_hooks.expand_pred);
        auto orig_ef = std::move(bufs.op_hooks.expand_fn);
        auto orig_rp = std::move(bufs.op_hooks.replace_pred);
        auto orig_rf = std::move(bufs.op_hooks.replace_fn);

        bufs.op_hooks.expand_pred = [pi, orig_ep](const ::banz::OpDispatchRecord& rec) -> bool {
            const uint8_t role = pi->role_for(rec);
            if (role == kRoleExpandSerial || role == kRoleExpandOverlap || role == kRoleExpandMmeOnly ||
                role == kRoleOverlapSinkhorn || role == kRoleFusedSinkhorn || role == kRoleFusedNormOverlap ||
                role == kRoleFusedNormSerial || role == kRoleTpcMixRedirect || role == kRoleFusedMsPost ||
                role == kRoleSuperPostNorm || role == kRoleSuperNormAbsorb || role == kRoleSuperSinkhorn ||
                role == kRoleSuperQNormSink) {
                return true;
            }
            return orig_ep ? orig_ep(rec) : false;
        };
        bufs.op_hooks.expand_fn = [this, pi, tpc_cb,
                                   orig_ep = std::move(orig_ep), orig_ef = std::move(orig_ef)](
                                      const ::banz::OpDispatchRecord& rec,
                                      uint8_t prev_group,
                                      std::vector<::ge::MmeDescriptorTemplate>& owned_tmpls,
                                      std::vector<::ge::ChainOpSpec>& out_ops,
                                      uint64_t& seg_sig,
                                      uint8_t& out_last_group,
                                      std::string* e) -> bool {
            const uint8_t role = pi->role_for(rec);
            if (role == kRoleExpandSerial || role == kRoleExpandOverlap || role == kRoleExpandMmeOnly) {
                return expand_op_into_chain(rec, *tpc_cb, prev_group, owned_tmpls, out_ops,
                                            seg_sig, out_last_group, e,
                                            role == kRoleExpandOverlap, pi->use_scratch_for(rec),
                                            role == kRoleExpandMmeOnly);
            }
            if (role == kRoleOverlapSinkhorn) {
                return expand_sinkhorn_into_chain(rec, *tpc_cb, prev_group, out_ops,
                                                  seg_sig, out_last_group, e);
            }
            if (role == kRoleFusedSinkhorn || role == kRoleSuperNormAbsorb) {
                // Absorbed into the fused `banz_dsv4_hc_norm_q32_bf16` or preceding `mhc_ms_post_bf16`
                // Super-Kernel (`mode=4`) with zero chain break and zero GPU barrier.
                out_last_group = prev_group;
                const uint64_t tag = (role == kRoleSuperNormAbsorb) ? 0x48435355504E4142ULL : 0x48434653534B4950ULL;
                mix_sig(seg_sig, tag ^ uint64_t(rec.dispatch_idx));
                return true;
            }
            if (role == kRoleFusedNormOverlap || role == kRoleFusedNormSerial ||
                role == kRoleTpcMixRedirect || role == kRoleFusedMsPost ||
                role == kRoleSuperPostNorm || role == kRoleSuperSinkhorn ||
                role == kRoleSuperQNormSink) {
                const FusedOpEntry* entry = pi->fused_entry_for(rec);
                if (entry == nullptr) {
                    if (e != nullptr) *e = "hc_mixes_mme: missing fused entry in expand_fn: " + rec.op_name;
                    return false;
                }
                return expand_fused_tpc_into_chain(*entry, prev_group,
                                                   role == kRoleFusedNormOverlap,
                                                   out_ops, seg_sig, out_last_group);
            }
            if (orig_ep && orig_ef && orig_ep(rec)) {
                return orig_ef(rec, prev_group, owned_tmpls, out_ops, seg_sig, out_last_group, e);
            }
            if (e != nullptr) *e = "hc_mixes_mme: unexpected op in expand_fn: " + rec.op_name;
            return false;
        };
        // Claim every expanded op in `replace_pred`/`replace_fn` as well, so downstream hook wrappers
        // forward non-chained fallback calls here cleanly instead of treating an expanded TPC op as MME.
        bufs.op_hooks.replace_pred = [pi, orig_rp](const ::banz::OpDispatchRecord& rec) -> bool {
            if (pi->role_for(rec) != kRoleNone) return true;
            return orig_rp ? orig_rp(rec) : false;
        };
        bufs.op_hooks.replace_fn = [this, &dev, plan_key, pi, tpc_cb, orig_rp = std::move(orig_rp),
                                    orig_rf = std::move(orig_rf)](
                                       const ::banz::OpDispatchRecord& rec, std::string* e) -> bool {
            const uint8_t role = pi->role_for(rec);
            if (role == kRoleExpandSerial || role == kRoleExpandOverlap || role == kRoleReplaceOnly ||
                role == kRoleExpandMmeOnly || role == kRoleReplaceMmeOnly) {
                const bool omit_ms = (role == kRoleExpandMmeOnly || role == kRoleReplaceMmeOnly);
                return run_op(dev, plan_key, rec, *tpc_cb, e, /*async_launch=*/true,
                              pi->use_scratch_for(rec), omit_ms);
            }
            if (role == kRoleOverlapSinkhorn) {
                return run_sinkhorn_op(dev, plan_key, rec, *tpc_cb, e, /*async_launch=*/true);
            }
            if (role == kRoleFusedSinkhorn || role == kRoleSuperNormAbsorb) {
                return true;
            }
            if (role == kRoleFusedNormOverlap || role == kRoleFusedNormSerial ||
                role == kRoleTpcMixRedirect || role == kRoleFusedMsPost ||
                role == kRoleSuperPostNorm || role == kRoleSuperSinkhorn ||
                role == kRoleSuperQNormSink) {
                const FusedOpEntry* entry = pi->fused_entry_for(rec);
                if (entry == nullptr) {
                    if (e != nullptr) *e = "hc_mixes_mme: missing fused entry in replace_fn: " + rec.op_name;
                    return false;
                }
                return run_fused_tpc_op(dev, plan_key, rec, *entry, role, e, /*async_launch=*/true);
            }
            if (orig_rp && orig_rf && orig_rp(rec)) {
                return orig_rf(rec, e);
            }
            if (e != nullptr) *e = "hc_mixes_mme: unexpected op in replace_fn: " + rec.op_name;
            return false;
        };
    }

    void clear_op_chains(::ge::DirectScalCard& dev) noexcept {
        if (dev.is_open()) {
            for (auto& kv : op_chains) {
                if (kv.second.valid()) dev.free_prepared_chain(kv.second);
            }
        }
        op_chains.clear();
    }

    void clear_weights_and_chains(::ge::DirectScalCard& dev) noexcept {
        clear_op_chains(dev);
        if (dev.is_open() && weight_alloc.valid()) {
            dev.free_hbm(weight_alloc);
        }
        weight_alloc          = ::ge::HbmAlloc{};
        weight_alloc_bytes    = 0ULL;
        src_f32_bytes         = 0ULL;
        scratch_mixes_va      = 0ULL;
        scratch_mixes_bytes   = 0ULL;
        scratch_ms_va         = 0ULL;
        scratch_ms_bytes      = 0ULL;
        model_mixes              = 0u;
        model_width              = 0u;
        num_weights              = 0u;
        fuse_logged_rows_mask    = 0ULL;
        fuse_ms_logged_rows_mask = 0ULL;
        super_logged_rows_mask   = 0ULL;
        last_installed_plan      = nullptr;
        by_key.clear();
        key_by_src_va.clear();
        mme_templates.clear();
        overlap_plans.clear();
        ready = false;
        epoch = 0ULL;
    }

    void clear(::ge::DirectScalCard& dev) noexcept {
        clear_weights_and_chains(dev);
        if (dev.is_open() && !ms_borrowed && ms_kernel.text_alloc.valid()) {
            dev.free_hbm(ms_kernel.text_alloc);
        }
        ms_kernel              = RoceFp32Kernel{};
        ms_borrowed            = false;
        ms_va                  = 0ULL;
        ms_hash                = 0ULL;
        ms_small_vlm           = false;
        sinkhorn_va            = 0ULL;
        sinkhorn_hash          = 0ULL;
        sinkhorn_small_vlm     = false;
        sinkhorn_ready         = false;
        hc_norm_va             = 0ULL;
        hc_norm_hash           = 0ULL;
        hc_norm_small_vlm      = false;
        hc_norm_ready          = false;
        hc_mixes_tpc_va        = 0ULL;
        hc_mixes_tpc_hash      = 0ULL;
        hc_mixes_tpc_small_vlm = false;
        hc_mixes_tpc_ready     = false;
        mhc_post_va            = 0ULL;
        mhc_post_hash          = 0ULL;
        mhc_post_small_vlm     = false;
        mhc_post_ready         = false;
        kernels_tried          = false;
        kernels_ready          = false;
    }
};

} // namespace banz::dsv41

namespace banz::dsv41_weights {
using ::banz::dsv41::HcMixesMmeCache;
using ::banz::dsv41::compile_hc_mixes_mme_template;
using ::banz::dsv41::hc_mixes_f32_to_bf16_rhne;
using ::banz::dsv41::hc_mixes_fuse_ms_post_on;
using ::banz::dsv41::hc_mixes_fuse_sinkhorn_on;
using ::banz::dsv41::hc_mixes_inline_min_rows;
using ::banz::dsv41::hc_mixes_inline_on;
using ::banz::dsv41::hc_mixes_mme_min_rows;
using ::banz::dsv41::hc_mixes_mme_on;
using ::banz::dsv41::hc_mixes_overlap_on;
using ::banz::dsv41::hc_mixes_param_key;
using ::banz::dsv41::hc_mixes_should_inline_expand;
using ::banz::dsv41::hc_mixes_step_family_timing_on;
using ::banz::dsv41::hc_mixes_super_fuse_q_sink_on;
using ::banz::dsv41::hc_mixes_super_min_rows;
using ::banz::dsv41::hc_mixes_super_post_norm_on;
using ::banz::dsv41::is_hc_mixes_op_name;
using ::banz::dsv41::is_matching_hc_norm_op;
using ::banz::dsv41::is_matching_hc_sinkhorn_op;
using ::banz::dsv41::is_mhc_post_scatter_op_name;
using ::banz::dsv41::kDsv41HcMixesTpcKernelName;
using ::banz::dsv41::kDsv41HcNormKernelName;
using ::banz::dsv41::kDsv41MhcMsKernelFile;
using ::banz::dsv41::kDsv41MhcMsKernelName;
using ::banz::dsv41::kDsv41MhcPostKernelName;
using ::banz::dsv41::kDsv41MhcSinkhornKernelName;
using ::banz::dsv41::kHcMixesDefaultMinRows;
using ::banz::dsv41::kHcMixesFuseMsPostMinRows;
using ::banz::dsv41::kHcMixesInlineMinRowsDefault;
using ::banz::dsv41::kHcMixesMaxMinRows;
using ::banz::dsv41::kHcMixesPreAttnOpName;
using ::banz::dsv41::kHcMixesPreFfnOpName;
using ::banz::dsv41::kHcNormFlagFusedSinkhorn;
using ::banz::dsv41::kHcNormPreAttnOpName;
using ::banz::dsv41::kHcNormPreFfnOpName;
using ::banz::dsv41::kHcPostAttnOpName;
using ::banz::dsv41::kHcPostFfnOpName;
using ::banz::dsv41::kHcPostMixerOpName;
using ::banz::dsv41::kHcSinkhornPreAttnOpName;
using ::banz::dsv41::kHcSinkhornPreFfnOpName;
using ::banz::dsv41::make_hc_mixes_ms_launch;
} // namespace banz::dsv41_weights
