// SPDX-License-Identifier: Apache-2.0
#pragma once
// Boot-Time Tight Power-of-Two Per-Channel Dense FP8_143 Weight Converter & MME Driver
// for DeepSeek V4.1 1214 (`tools/banz_dsv41_dense_fp8.hpp`).
//
// Controls (all default OFF unless BANZ_DSV41_DENSE_FP8=1 so the BF16 baseline stays 100% bit-exact):
//   - BANZ_DSV41_DENSE_FP8=1         : Replaces `BANZ_DSV41_CACHE_DENSE_BF16=1`'s 5.49 GiB/rank
//                                      BF16 dense weight expansion with boot-time native
//                                      per-channel PoT `FP8_143` `[K, N]` weights (2.74 GiB/rank)
//                                      + FP32 `c_scale[N]` (4.02 MiB/rank) via
//                                      `banz_dsv4_mxfp8_to_f8_pc.o` (Mode 0 for single-K-piece
//                                      projections, Mode 1 + Mode 2 for multi-K-piece projections
//                                      such as `dsv4_shared_down`) and dispatches native
//                                      865-TFLOPS `FP8_143 -> BF16` MME GEMMs with dynamic
//                                      per-row quant/rescale (`banz_dsv4_bf16_to_f8_row.o`).
//   - BANZ_DSV41_DENSE_FP8_INPLACE=1 : Opt-in in-place conversion for 256B-aligned single-piece
//                                      projections (`mla_q_b_proj`, `attn_o_b_proj`, `engram_wkv`,
//                                      `idx_wq_b`, `mtp_main_proj`), reducing new HBM allocation
//                                      (mutates their uploaded `WeightAddrs::sources` buffers
//                                      in-place with strict `orig_va` deduplication).
//   - BANZ_DSV41_DENSE_FP8_MTP=0|1   : Default ON (`1`) when `BANZ_DSV41_DENSE_FP8=1`; also
//                                      converts DSpark/MTP stage projections (`L40..L42`) and
//                                      `L40.mtp_main_proj` (`[5120, 15360]`) to native FP8_143.
//                                      Set to `0` to disable MTP dense FP8 for A/B comparison.
//   - BANZ_DSV41_DENSE_FP8_SKIP_IN_QUANT=0|1 :
//                                      Default ON (`1`) when `BANZ_DSV41_DENSE_FP8=1` (auto-OFF
//                                      under `BANZ_STEP_FAMILY_TIMING=1` and batch-diff trace).
//                                      Eliminates redundant per-row input-quant TPC launches +
//                                      barriers/step by fusing FP8_143 + FP32 row_scale emission
//                                      directly into:
//                                        (a) `attn_oa_act_quant` -> `attn_o_b_proj` (-40; dual-plane
//                                            `fp8_fake_quant_b32_bf16` scale_fmt=24, or Mode 3 fallback)
//                                        (b) `mhc_pre_attn_collapse` -> `mla_qkv_a_proj` (-40; flags|8)
//                                        (c) `mhc_pre_ffn_collapse` -> `dsv4_shared_up` (flags|8,
//                                            fail-closed when BF16 `ffn_in_q8` readers exist)
//                                        (d) `mla_q_norm` -> `mla_q_b_proj` + `idx_wq_b` (-48; flags|8)
//   - BANZ_DSV41_DENSE_FP8_FUSE_QB_ROPE=0|1 :
//                                      Default ON (`1`) when `BANZ_DSV41_DENSE_FP8=1` (auto-OFF
//                                      under `BANZ_STEP_FAMILY_TIMING=1` and batch-diff trace).
//                                      Fuses `mla_q_b_proj`'s post-MME rescale into the following
//                                      `attn_causal_paged/rope_tail_bf16` or
//                                      `attn_mla_dsa_sparse/rope_tail_bf16` (`grouped | 2`), saving
//                                      -40 TPC launches, -40 barriers, and -1.28 GiB HBM on b=2048.
//   - BANZ_DSV41_DENSE_FP8_FUSE_SHDOWN_COMBINE=0|1 :
//                                      Default ON (`1`) when `BANZ_DSV41_DENSE_FP8=1` (auto-OFF
//                                      under `BANZ_STEP_FAMILY_TIMING=1` and batch-diff trace).
//                                      Fuses `dsv4_shared_down`'s post-MME rescale into the following
//                                      `moe_combine_shared` (`mode |= 32`, reusing unread T0/T1 as
//                                      `sh_row_scale` / `sh_col_scale`), saving -40 TPC launches,
//                                      -40 barriers, and -800 MiB HBM on b=2048 (-38.4 MiB on b=96).
//   - BANZ_DSV41_DENSE_FP8_ATTN_OA=0|1 :
//                                      Opt-in default OFF (`0`) so champion defaults keep lossless
//                                      BF16 on `attn_o_a_proj` for peak MTP acceptance. Set `1` to
//                                      convert BF16 grouped `attn_o_a_proj` (`40+3` layers x 2 groups
//                                      x `[1024, 4096]`, 640 MiB/step backbone) in-place (0 MiB net
//                                      new weight HBM!) to native per-channel `FP8_143` at boot and
//                                      fuse input quant into `banz_dsv4_kv_prep_fused_bf16` Mode 3
//                                      (40/40 layers, -40 launches & barriers).
//
// Covered dense op families (9 families, 250 Backbone + 19 MTP GEMMs on TP4):
//   1. `mla_qkv_a_proj`   (40+3x [1792, 5120], 2 row-pieces, Mode 0)    : 376.25 MiB FP8
//   2. `mla_q_b_proj`     (40+3x [8192, 1280], 1 piece, Mode 0)         : 430.00 MiB FP8
//   3. `attn_o_b_proj`    (40+3x [5120, 2048], 1 piece, Mode 0)         : 430.00 MiB FP8
//   4. `dsv4_shared_up`   (40+3x [4608, 5120], 8 row-pieces, Mode 0)    : 967.50 MiB FP8
//   5. `dsv4_shared_down` (40+3x [5120, 2304], 4 K-pieces, Mode 1 + 2)  : 483.75 MiB FP8
//   6. `engram_wkv`       ( 2x   [25600, 6144], 1 piece, Mode 0)        : 300.00 MiB FP8
//   7. `idx_wq_b`         ( 8x   [1024, 1280], 1 piece, Mode 0)         :  10.00 MiB FP8
//   8. `mtp_main_proj`    ( 1x   [5120, 15360], 1 piece, Mode 0)        :  75.00 MiB FP8
//   9. `attn_o_a_proj`    (40+3x 2g x [1024, 4096], BF16 -> FP8 boot)   : 344.00 MiB FP8

#include "banz_dsv41_fp8_mme.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace banz::dsv41 {

inline constexpr const char* kDsv41DenseFp8ConvKernelFile = "banz_dsv4_mxfp8_to_f8_pc.o";
inline constexpr const char* kDsv41DenseFp8ConvKernelName = "banz_dsv4_mxfp8_to_f8_pc";
inline constexpr const char* kDsv41DenseFp8KvpKernelFile  = "banz_dsv4_kv_prep_fused_bf16.o";
inline constexpr const char* kDsv41DenseFp8KvpKernelName  = "banz_dsv4_kv_prep_fused_bf16";
// Enable Dual-MME N/2 parallel weight reads for rows >= 5 (MTP b=5, verify b=6, decode batches 8/24/32/48/64 and prefill);
// keep ultra-low-M decode (rows < 5) cooperative 4-core to avoid doubling A reads at M=1..4.
inline constexpr uint32_t    kDenseFp8DualMmeMinRows       = 5u;
// Default minimum row count for inline `expand_fn` chain fusion; rows < threshold use lean `replace_fn`
// per-op PreparedChains so small decode/MTP buckets avoid 200 MiB `chain_slab_` bloat/spill.
inline constexpr uint32_t    kDenseFp8InlineMinRowsDefault = 64u;

inline bool dense_fp8_on() noexcept {
    const char* v = std::getenv("BANZ_DSV41_DENSE_FP8");
    return v != nullptr && std::strcmp(v, "1") == 0;
}

inline bool dense_fp8_inplace_on() noexcept {
    const char* v = std::getenv("BANZ_DSV41_DENSE_FP8_INPLACE");
    return v != nullptr && std::strcmp(v, "1") == 0;
}

inline bool dense_fp8_mtp_on() noexcept {
    if (!dense_fp8_on()) return false;
    const char* v = std::getenv("BANZ_DSV41_DENSE_FP8_MTP");
    return v == nullptr || std::strcmp(v, "0") != 0;
}

inline bool dense_fp8_skip_in_quant_only_on() noexcept {
    if (!dense_fp8_on()) return false;
    const char* ft = std::getenv("BANZ_STEP_FAMILY_TIMING");
    if (ft != nullptr && std::strcmp(ft, "1") == 0) return false;
    const char* v = std::getenv("BANZ_DSV41_DENSE_FP8_SKIP_IN_QUANT");
    return v == nullptr || std::strcmp(v, "0") != 0;
}

inline bool dense_fp8_fuse_qb_rope_on() noexcept {
    if (!dense_fp8_on()) return false;
    const char* ft = std::getenv("BANZ_STEP_FAMILY_TIMING");
    if (ft != nullptr && std::strcmp(ft, "1") == 0) return false;
    const char* v = std::getenv("BANZ_DSV41_DENSE_FP8_FUSE_QB_ROPE");
    return v == nullptr || std::strcmp(v, "0") != 0;
}

inline bool dense_fp8_fuse_shdown_combine_on() noexcept {
    if (!dense_fp8_on()) return false;
    const char* ft = std::getenv("BANZ_STEP_FAMILY_TIMING");
    if (ft != nullptr && std::strcmp(ft, "1") == 0) return false;
    const char* v = std::getenv("BANZ_DSV41_DENSE_FP8_FUSE_SHDOWN_COMBINE");
    return v == nullptr || std::strcmp(v, "0") != 0;
}

inline bool dense_fp8_attn_oa_on() noexcept {
    if (!dense_fp8_on()) return false;
    const char* v = std::getenv("BANZ_DSV41_DENSE_FP8_ATTN_OA");
    return v != nullptr && std::strcmp(v, "1") == 0;
}

inline bool dense_fp8_ffn_dual_f8_on() noexcept {
    if (!dense_fp8_skip_in_quant_only_on()) return false;
    const char* v = std::getenv("BANZ_DSV41_DENSE_FP8_FFN_DUAL_F8");
    return v != nullptr && std::strcmp(v, "1") == 0;
}

// Opt-in Plan B: Boot-time TP4 Shared-Expert weight sharding (`I=2304 -> I=576`/rank) for
// StepExecutor (`BANZ_DSV41_STEP_SHARED_TP4=1`, default 0 for clean A/B). Slices into a dedicated
// side table via `banz_dsv4_slice_shared_tp4.o` without mutating replicated `entries` (so
// DirectDecode and CP4 prefill remain 100% untouched).
inline bool step_shared_tp4_on() noexcept {
    if (!dense_fp8_on()) return false;
    const char* v = std::getenv("BANZ_DSV41_STEP_SHARED_TP4");
    return v != nullptr && std::strcmp(v, "1") == 0;
}

inline bool dense_fp8_skip_in_quant_on() noexcept {
    return dense_fp8_skip_in_quant_only_on() || dense_fp8_fuse_qb_rope_on() ||
           dense_fp8_fuse_shdown_combine_on();
}

inline uint32_t align_up_64_u32(uint32_t v) noexcept {
    return (v + 63u) & ~63u;
}

inline uint32_t dense_fp8_inline_min_rows() noexcept {
    const char* v = std::getenv("BANZ_DSV41_DENSE_FP8_INLINE_MIN_ROWS");
    if (v == nullptr || v[0] < '0' || v[0] > '9') return kDenseFp8InlineMinRowsDefault;
    char* end = nullptr;
    const unsigned long parsed = std::strtoul(v, &end, 10);
    if (end == v || *end != '\0' || parsed > 0xFFFFFFFFul) return kDenseFp8InlineMinRowsDefault;
    return static_cast<uint32_t>(parsed);
}

inline bool should_inline_expand(uint32_t rows) noexcept {
    return rows >= dense_fp8_inline_min_rows();
}

inline bool is_dense_fp8_op_name(std::string_view op) noexcept {
    return op == "dsv4_shared_up" || op == "dsv4_shared_down" || op == "mla_qkv_a_proj" ||
           op == "mla_q_b_proj" || op == "attn_o_b_proj" || op == "engram_wkv" ||
           op == "idx_wq_b" || op == "mtp_main_proj";
}

inline bool is_dense_fp8_op_key(std::string_view key) noexcept {
    const size_t dot = key.find('.');
    if (dot == std::string_view::npos || dot + 1u >= key.size()) return false;
    return is_dense_fp8_op_name(key.substr(dot + 1u));
}

inline std::string dense_fp8_op_key(int32_t layer_idx, std::string_view op_name) {
    std::string out = "L";
    out += std::to_string(layer_idx);
    out.push_back('.');
    out.append(op_name.data(), op_name.size());
    return out;
}

inline ::ge::BlockTpcTensor make_tpc_tensor_2d_strided(uint64_t dev_va,
                                                       ::ge::TpcTensorDataType dt,
                                                       uint32_t dim0_size,
                                                       uint32_t dim1_size,
                                                       uint32_t dim1_stride,
                                                       bool bypass_l0_cache = false) noexcept {
    ::ge::BlockTpcTensor t = ::ge::make_tpc_tensor_2d(dev_va, dt, dim0_size, dim1_size, bypass_l0_cache);
    t.dim_1_stride = dim1_stride;
    return t;
}

inline ::ge::BlockTpcTensor make_tpc_tensor_3d_strided(uint64_t dev_va,
                                                       ::ge::TpcTensorDataType dt,
                                                       uint32_t dim0_size,
                                                       uint32_t dim1_size,
                                                       uint32_t dim1_stride,
                                                       uint32_t dim2_size,
                                                       uint32_t dim2_stride,
                                                       bool bypass_l0_cache = false) noexcept {
    ::ge::BlockTpcTensor t = ::ge::make_tpc_tensor_2d(dev_va, dt, dim0_size, dim1_size, bypass_l0_cache);
    const uint32_t d2      = std::max(1u, dim2_size);
    const uint32_t last_d  = (d2 > 1u) ? 2u : ((t.dim_1_size > 1u) ? 1u : 0u);
    t.tensor_config        = (t.tensor_config & ~(7u << 16u)) | (last_d << 16u);
    t.dim_1_stride         = dim1_stride;
    t.dim_2_size           = d2;
    t.dim_2_stride         = dim2_stride;
    return t;
}

inline ::ge::BlockTpcTensor make_tpc_tensor_4d_dense(uint64_t dev_va,
                                                     ::ge::TpcTensorDataType dt,
                                                     uint32_t dim0_size,
                                                     uint32_t dim1_size,
                                                     uint32_t dim2_size,
                                                     uint32_t dim3_size,
                                                     bool bypass_l0_cache = false) noexcept {
    ::ge::BlockTpcTensor t = ::ge::make_tpc_tensor_2d(dev_va, dt, dim0_size, dim1_size, bypass_l0_cache);
    const uint32_t d2      = std::max(1u, dim2_size);
    const uint32_t d3      = std::max(1u, dim3_size);
    const uint32_t last_d  = (d3 > 1u) ? 3u : ((d2 > 1u) ? 2u : ((t.dim_1_size > 1u) ? 1u : 0u));
    t.tensor_config        = (t.tensor_config & ~(7u << 16u)) | (last_d << 16u);
    t.dim_1_stride         = dim0_size;
    t.dim_2_size           = d2;
    t.dim_2_stride         = dim0_size * dim1_size;
    t.dim_3_size           = d3;
    t.dim_3_stride         = dim0_size * dim1_size * d2;
    return t;
}

// Launch builder for `banz_dsv4_mxfp8_to_f8_pc.o` (Modes 0, 1, 2).
//   mode == 0 : Single-K-piece full convert (`in_w [K, N]` + `in_scale [K/32, N/32]` -> `out_f8` + `c_scale[N]`)
//   mode == 1 : Multi-K-piece Pass 1 `accum_scale` (`flags == 0`: overwrite, `flags != 0`: max-accumulate)
//   mode == 2 : Multi-K-piece Pass 2 `apply_scale` (reads finalized `c_scale[N]`, writes strided `out_f8`)
inline ::ge::TpcLaunchParams make_mxfp8_to_f8_pc_params(uint64_t kernel_va,
                                                        uint64_t code_hash,
                                                        bool small_vlm,
                                                        uint64_t in_w_va,
                                                        uint64_t in_scale_va,
                                                        uint64_t out_f8_va,
                                                        uint64_t c_scale_va,
                                                        uint32_t piece_cols,
                                                        uint32_t piece_rows,
                                                        uint32_t out_stride_k,
                                                        uint32_t mode,
                                                        uint32_t flags = 0u) {
    const uint32_t sb_k = (piece_cols + 31u) / 32u;
    const uint32_t sb_n = (piece_rows + 31u) / 32u;
    const uint32_t box0 = std::max(1u, (piece_rows + banz::kG2DefaultTpcCores - 1u) / banz::kG2DefaultTpcCores);

    ::ge::TpcLaunchParams p{};
    p.kernel_text_hbm_va = kernel_va;
    p.code_hash          = code_hash;
    p.small_vlm          = small_vlm;
    p.grid_size[0]       = piece_rows;
    p.grid_size[1]       = 1u;
    p.box_size[0]        = box0;
    p.box_size[1]        = 1u;
    p.tensors.reserve(4u);
    p.tensors.push_back(::ge::make_tpc_tensor_2d(in_w_va, ::ge::kTpcDtUint8, piece_cols, piece_rows));
    p.tensors.push_back(::ge::make_tpc_tensor_2d(in_scale_va, ::ge::kTpcDtUint8, sb_k, sb_n));
    if (mode == 1u) {
        // Mode 1 never touches out_f8; bind a valid 1-elem dummy address.
        p.tensors.push_back(::ge::make_tpc_tensor_2d(c_scale_va, ::ge::kTpcDtFp8_143, 1u, 1u));
    } else {
        p.tensors.push_back(make_tpc_tensor_2d_strided(out_f8_va, ::ge::kTpcDtFp8_143, piece_cols, piece_rows,
                                                       out_stride_k));
    }
    p.tensors.push_back(::ge::make_tpc_tensor_2d(c_scale_va, ::ge::kTpcDtFp32, piece_rows, 1u));
    p.srfs = {mode, flags};
    return p;
}

// Convenience wrapper matching `banz_dsv4_bf16_to_f8_row.o` Mode 0 (dynamic per-row BF16 -> FP8_143 quant).
inline ::ge::TpcLaunchParams build_bf16_to_f8_row_launch(uint64_t kernel_va,
                                                         uint64_t code_hash,
                                                         bool small_vlm,
                                                         uint64_t in_bf16_va,
                                                         uint64_t out_f8_va,
                                                         uint64_t row_scale_va,
                                                         uint64_t dummy_col_va,
                                                         uint32_t k_dim,
                                                         uint32_t rows) {
    return make_bf16_to_f8_quant_params(kernel_va, code_hash, small_vlm, in_bf16_va, out_f8_va, row_scale_va,
                                        dummy_col_va, k_dim, rows);
}

// Convenience wrapper matching `banz_dsv4_bf16_to_f8_row.o` Mode 3 (fused Q32 UE8M0 fake-quant + FP8_143 quant).
inline ::ge::TpcLaunchParams build_bf16_q32_to_f8_row_launch(uint64_t kernel_va,
                                                             uint64_t code_hash,
                                                             bool small_vlm,
                                                             uint64_t in_bf16_va,
                                                             uint64_t out_f8_va,
                                                             uint64_t row_scale_va,
                                                             uint64_t dummy_col_va,
                                                             uint32_t k_dim,
                                                             uint32_t rows) {
    ::ge::TpcLaunchParams p = make_bf16_to_f8_quant_params(kernel_va, code_hash, small_vlm, in_bf16_va, out_f8_va,
                                                           row_scale_va, dummy_col_va, k_dim, rows);
    if (!p.srfs.empty()) {
        p.srfs[0] = 3u;
    }
    return p;
}

// Convenience wrapper matching `banz_dsv4_bf16_to_f8_row.o` Modes 1/2 (post-MME per-row/per-channel rescale).
inline ::ge::TpcLaunchParams build_f8_post_mme_rescale_launch(uint64_t kernel_va,
                                                              uint64_t code_hash,
                                                              bool small_vlm,
                                                              uint64_t in_va,
                                                              uint64_t out_va,
                                                              uint64_t row_scale_va,
                                                              uint64_t col_scale_va,
                                                              uint32_t n_dim,
                                                              uint32_t rows,
                                                              bool f32_in = false) {
    return make_f8_post_mme_rescale_params(kernel_va, code_hash, small_vlm, in_va, out_va, row_scale_va, col_scale_va,
                                           n_dim, rows, f32_in);
}

// Grouped 3D wrapper for `banz_dsv4_bf16_to_f8_row.o` Mode 0 on token-outer interleaved `[rows, G, K]`
// inputs (e.g. `attn_o_a_proj`): writes `out_f8` `[rows, G, K]` and `row_scale` `[G, align_up_64(rows)]`.
inline ::ge::TpcLaunchParams build_bf16_to_f8_row_grouped_launch(uint64_t kernel_va,
                                                                 uint64_t code_hash,
                                                                 bool small_vlm,
                                                                 uint64_t in_bf16_va,
                                                                 uint64_t out_f8_va,
                                                                 uint64_t row_scale_va,
                                                                 uint64_t dummy_col_va,
                                                                 uint32_t k_dim,
                                                                 uint32_t rows,
                                                                 uint32_t groups) {
    const uint32_t rs_stride = align_up_64_u32(rows);
    uint32_t box0 = 1u;
    uint32_t box1 = 1u;
    choose_tpc_2d_box(rows, groups, banz::kG2DefaultTpcCores, box0, box1);

    ::ge::TpcLaunchParams p{};
    p.kernel_text_hbm_va = kernel_va;
    p.code_hash          = code_hash;
    p.small_vlm          = small_vlm;
    p.grid_size[0]       = rows;
    p.grid_size[1]       = groups;
    p.box_size[0]        = box0;
    p.box_size[1]        = box1;
    p.tensors.reserve(4u);
    p.tensors.push_back(make_tpc_tensor_3d_strided(in_bf16_va, ::ge::kTpcDtBf16,
                                                   k_dim, rows, groups * k_dim, groups, k_dim));
    p.tensors.push_back(make_tpc_tensor_3d_strided(out_f8_va, ::ge::kTpcDtFp8_143,
                                                   k_dim, rows, groups * k_dim, groups, k_dim));
    p.tensors.push_back(make_tpc_tensor_2d_strided(row_scale_va, ::ge::kTpcDtFp32, rows, groups, rs_stride));
    p.tensors.push_back(::ge::make_tpc_tensor_2d(dummy_col_va, ::ge::kTpcDtFp32, 1u, 1u));
    p.srfs = {0u, rows, k_dim};
    return p;
}

// Grouped 3D wrapper for `banz_dsv4_bf16_to_f8_row.o` Mode 1 on token-outer interleaved `[rows, G, N]`
// BGEMM outputs (e.g. `attn_o_a_proj`): applies `(mme_out[n, t, g] * c_scale[n, g]) * row_scale[t, g]`.
inline ::ge::TpcLaunchParams build_f8_post_mme_rescale_grouped_launch(uint64_t kernel_va,
                                                                      uint64_t code_hash,
                                                                      bool small_vlm,
                                                                      uint64_t in_va,
                                                                      uint64_t out_va,
                                                                      uint64_t row_scale_va,
                                                                      uint64_t col_scale_va,
                                                                      uint32_t n_dim,
                                                                      uint32_t rows,
                                                                      uint32_t groups) {
    const uint32_t n_chunks  = (n_dim + 127u) / 128u;
    const uint32_t rs_stride = align_up_64_u32(rows);
    const uint32_t n_tpc     = banz::kG2DefaultTpcCores;
    uint32_t box0 = n_chunks;
    uint32_t box1 = 1u;
    uint32_t box2 = 1u;
    if (uint64_t(rows) * uint64_t(groups) >= uint64_t(n_tpc)) {
        const uint32_t g_split = std::min(groups, n_tpc);
        box2 = (groups + g_split - 1u) / g_split;
        const uint32_t r_split = std::max(1u, n_tpc / g_split);
        box1 = (rows + r_split - 1u) / r_split;
        box0 = n_chunks;
    } else {
        box2 = 1u;
        box1 = 1u;
        const uint32_t c_split = std::max(1u, n_tpc / std::max(1u, rows * groups));
        box0 = std::max(1u, (n_chunks + c_split - 1u) / c_split);
    }

    ::ge::TpcLaunchParams p{};
    p.kernel_text_hbm_va = kernel_va;
    p.code_hash          = code_hash;
    p.small_vlm          = small_vlm;
    p.grid_size[0]       = n_chunks;
    p.grid_size[1]       = rows;
    p.grid_size[2]       = groups;
    p.box_size[0]        = box0;
    p.box_size[1]        = box1;
    p.box_size[2]        = box2;
    p.tensors.reserve(4u);
    p.tensors.push_back(make_tpc_tensor_3d_strided(in_va, ::ge::kTpcDtBf16,
                                                   n_dim, rows, groups * n_dim, groups, n_dim));
    p.tensors.push_back(make_tpc_tensor_3d_strided(out_va, ::ge::kTpcDtBf16,
                                                   n_dim, rows, groups * n_dim, groups, n_dim));
    p.tensors.push_back(make_tpc_tensor_2d_strided(row_scale_va, ::ge::kTpcDtFp32, rows, groups, rs_stride));
    p.tensors.push_back(make_tpc_tensor_2d_strided(col_scale_va, ::ge::kTpcDtFp32, n_dim, groups, n_dim));
    p.srfs = {1u, rows, n_dim};
    return p;
}

// Compile an `FP8_143 -> BF16` dense MME template (`fp8_bias_a = fp8_bias_b = 7`, `mem_b = HBM`,
// `trans_a = 0`, `trans_b = 1`). Reuses `compile_fp8_mme_template` for HBM activations and supports
// optional SRAM activations (`mem_a = SRAM`) as well as `single_engine_independent` Dual-MME.
inline std::optional<::ge::MmeDescriptorTemplate> compile_dense_fp8_mme_template(
    const ::ge::MmeShapeKey& base_key,
    bool single_engine_independent = false,
    ::ge::MmeMemorySpace mem_a = ::ge::MmeMemorySpace::HBM,
    std::string* err = nullptr) {
    if (mem_a == ::ge::MmeMemorySpace::HBM) {
        return compile_fp8_mme_template(base_key, single_engine_independent, ::ge::MmeMemorySpace::HBM, err);
    }
    ::ge::MmeShapeKey key = base_key;
    key.dtype     = ::ge::MmeDType::FP8_143;
    key.out_dtype = ::ge::MmeDType::BF16;
    key.trans_a   = 0u;
    key.trans_b   = 1u;

    ::ge::NativeMmeOptions opts{};
    opts.mem_a                     = mem_a;
    opts.mem_b                     = ::ge::MmeMemorySpace::HBM;
    opts.mem_c                     = ::ge::MmeMemorySpace::HBM;
    opts.fp8_bias_a                = 7u;
    opts.fp8_bias_b                = 7u;
    opts.fp8_bias_out              = 0u;
    opts.single_engine_independent = single_engine_independent;

    auto res = ::ge::compile_gaudi2_mme_descriptor(key, opts);
    if (!res.ok || res.tmpl.descs.empty()) {
        if (err != nullptr) *err = "dense_fp8_mme compile failed: " + res.error;
        return std::nullopt;
    }
    std::string verr;
    if (!::ge::validate_gaudi2_mme_desc(res.tmpl, &verr, single_engine_independent)) {
        if (err != nullptr) *err = "dense_fp8_mme validate failed: " + verr;
        return std::nullopt;
    }
    return std::move(res.tmpl);
}

// Per-rank boot-time dense FP8_143 weight cache, per-bucket FP8 MME template registry, and
// 3-op dispatch builder (`bf16_to_f8_row Mode 0` -> `FP8_143 MME` -> `bf16_to_f8_row Mode 1`).
struct DenseFp8Cache {
    struct WeightEntry {
        std::string key;                 // "L<layer>.<op>"
        uint64_t    weight_f8_va = 0ULL; // Native FP8_143 [G, N, K] in HBM (row-major, trans_b = 1)
        uint64_t    c_scale_va   = 0ULL; // Per-channel FP32 c_scale[G, N] in HBM
        uint32_t    n            = 0u;   // Per-group output channels (N)
        uint32_t    k            = 0u;   // Per-group reduction dimension (K)
        uint32_t    groups       = 1u;   // BGEMM group count (1 for standard dense, groups_local for attn_o_a_proj)
        bool        in_place     = false;
        bool        multi_k      = false;
    };

    struct DualMmeTemplates {
        ::ge::MmeDescriptorTemplate coop{};        // Cooperative 4-core MME template (always populated)
        ::ge::MmeDescriptorTemplate dual_e0{};     // Optional single_engine_independent Pair 0 (N/2)
        ::ge::MmeDescriptorTemplate dual_e1{};     // Optional single_engine_independent Pair 1 (N/2)
        bool                        has_dual_split = false;
    };

    struct MmeKey {
        uint32_t m                 = 0u;
        uint32_t k                 = 0u;
        uint32_t n                 = 0u;
        uint32_t batch             = 1u;
        uint8_t  mem_a             = 0u;
        uint8_t  allow_dual        = 0u;
        uint8_t  batch_interleaved = 0u;

        bool operator==(const MmeKey& o) const noexcept {
            return m == o.m && k == o.k && n == o.n && batch == o.batch &&
                   mem_a == o.mem_a && allow_dual == o.allow_dual &&
                   batch_interleaved == o.batch_interleaved;
        }
    };

    struct MmeKeyHash {
        size_t operator()(const MmeKey& k) const noexcept {
            uint64_t h = 14695981039346656037ULL;
            auto mix = [&](uint64_t v) noexcept {
                h ^= v;
                h *= 1099511628211ULL;
            };
            mix(k.m);
            mix(k.k);
            mix(k.n);
            mix(k.batch);
            mix((uint64_t(k.mem_a) << 16u) | (uint64_t(k.batch_interleaved) << 8u) | uint64_t(k.allow_dual));
            return static_cast<size_t>(h);
        }
    };

    struct OpChainKey {
        uint64_t    plan_key  = 0ULL;
        int32_t     layer_idx = -1;
        std::string op_name;
        uint64_t    args_sig  = 0ULL;

        bool operator==(const OpChainKey& o) const noexcept {
            return plan_key == o.plan_key && layer_idx == o.layer_idx &&
                   args_sig == o.args_sig && op_name == o.op_name;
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
            mix(k.args_sig);
            for (char c : k.op_name) mix(static_cast<uint8_t>(c));
            return static_cast<size_t>(h);
        }
    };

    struct DispatchArgs {
        uint64_t               a_bf16_va         = 0ULL; // Input BF16 [M, K]
        uint64_t               c_bf16_va         = 0ULL; // Output BF16 [M, N] (rescaled in-place by Mode 1)
        uint64_t               a_f8_va           = 0ULL; // Optional caller FP8_143 [M, K] scratch (0 => internal HBM scratch)
        uint64_t               row_scale_va      = 0ULL; // Optional caller FP32 [M] scratch (0 => internal HBM scratch)
        uint32_t               rows              = 0u;   // M (padded bucket rows)
        ::ge::MmeMemorySpace   mem_a             = ::ge::MmeMemorySpace::HBM;
        bool                   allow_dual_mme    = false;
        bool                   skip_input_quant  = false; // Reuse previously quantized (a_f8_va, row_scale_va)
        bool                   skip_post_rescale = false; // Omit Mode 1 post-MME rescale (e.g., fused into rope_tail_bf16)
        ::ge::ChainBarrierMode entry_wait        = ::ge::ChainBarrierMode::kNone;
    };

    // TPC kernels (either borrowed from RankDriver's registry or loaded once from elfs_dir).
    RoceFp32Kernel conv_kernel{};
    bool           conv_borrowed  = false;
    uint64_t       conv_va        = 0ULL;
    uint64_t       conv_hash      = 0ULL;
    bool           conv_small_vlm = false;

    RoceFp32Kernel row_kernel{};
    bool           row_borrowed   = false;
    uint64_t       row_va         = 0ULL;
    uint64_t       row_hash       = 0ULL;
    bool           row_small_vlm  = false;

    // Optional fused KV-prep / attn_o inv-RoPE + Q32 + direct FP8 kernel (Mode 3 for attn_o_a_proj).
    RoceFp32Kernel kvp_kernel{};
    bool           kvp_borrowed   = false;
    uint64_t       kvp_va         = 0ULL;
    uint64_t       kvp_hash       = 0ULL;
    bool           kvp_small_vlm  = false;

    bool           kernels_tried  = false;
    bool           kernels_ready  = false;

    struct InPlaceRecord {
        uint64_t weight_f8_va = 0ULL;
        uint64_t c_scale_va   = 0ULL;
        uint32_t n            = 0u;
        uint32_t k            = 0u;
        uint32_t groups       = 1u;
    };

    // Single contiguous HBM slab holding converted FP8_143 weights + FP32 per-channel c_scale[N],
    // plus any additional slabs allocated by `init_extra_graph`.
    ::ge::HbmAlloc                                weight_scale_alloc{};
    std::vector<::ge::HbmAlloc>                   extra_weight_scale_allocs;
    std::unordered_set<uint64_t>                  seen_in_w_vas;
    std::unordered_map<uint64_t, InPlaceRecord>   inplace_by_orig_va;
    uint64_t       weight_base_va           = 0ULL;
    uint64_t       scale_base_va            = 0ULL;
    uint64_t       bf16_equivalent_bytes    = 0ULL; // Bytes BANZ_DSV41_CACHE_DENSE_BF16=1 would allocate
    uint64_t       fp8_weight_logical_bytes = 0ULL; // Sum of N * K across all converted dense GEMMs
    uint64_t       fp8_weight_alloc_bytes   = 0ULL; // New HBM allocated for FP8 weights (excludes in-place)
    uint64_t       scale_alloc_bytes        = 0ULL; // New HBM allocated for FP32 c_scale[N]
    uint32_t       max_k                    = 0u;
    size_t         num_gemms                = 0u;
    size_t         num_single_k_gemms       = 0u;
    size_t         num_multi_k_gemms        = 0u;
    size_t         num_in_place_gemms       = 0u;
    size_t         num_boot_launches        = 0u;

    // Optional lazily allocated HBM activation scratch:
    //   - General:   `a_f8 [max_rows, max_k]` + `row_scale [max_groups, align_up_64(max_rows)]`
    //   - Dedicated: `qb_a_f8 [max_rows, max_qb_k]` + contiguous `qb_row_scale [max_rows]`
    //                (race-free across `idx_wq_b` / `csa_*` / `idx_*` until `rope_tail_bf16`)
    //   - Dedicated: `ffn_a_f8 [max_rows, max_ffn_k]` + contiguous `ffn_row_scale [max_rows]`
    //                (race-free across `dsv4_moe_gate` / `VMOE` / `CompactMoE` until `dsv4_shared_up`)
    //   - Dedicated: `shdown_row_scale [max_rows]` (8 KiB for b=2048; race-free from
    //                `dsv4_shared_down` across `ffn_allreduce` to `moe_combine_shared`)
    ::ge::HbmAlloc scratch_alloc{};
    uint64_t       scratch_a_f8_va              = 0ULL;
    uint64_t       scratch_row_scale_va         = 0ULL;
    uint64_t       scratch_a_f8_bytes           = 0ULL;
    uint64_t       scratch_scale_bytes          = 0ULL;
    uint64_t       scratch_qb_a_f8_va           = 0ULL;
    uint64_t       scratch_qb_row_scale_va      = 0ULL;
    uint64_t       scratch_qb_a_f8_bytes        = 0ULL;
    uint64_t       scratch_qb_scale_bytes       = 0ULL;
    uint64_t       scratch_ffn_a_f8_va          = 0ULL;
    uint64_t       scratch_ffn_row_scale_va     = 0ULL;
    uint64_t       scratch_ffn_a_f8_bytes       = 0ULL;
    uint64_t       scratch_ffn_scale_bytes      = 0ULL;
    uint64_t       scratch_shdown_row_scale_va  = 0ULL;
    uint64_t       scratch_shdown_scale_bytes   = 0ULL;
    uint32_t       max_qb_k                     = 0u;
    uint32_t       max_ffn_k                    = 0u;
    uint32_t       max_groups                   = 1u;

    struct SkipQuantProducer {
        bool                  active       = false;
        bool                  absorb       = false;
        int32_t               layer_idx    = -1;
        uint64_t              op_name_hash = 0ULL;
        uint64_t              sig          = 0ULL;
        ::ge::TpcLaunchParams tpc{};
    };

    struct SkipQuantConsumer {
        bool     active            = false;
        bool     skip_input_quant  = false;
        bool     skip_post_rescale = false;
        int32_t  layer_idx         = -1;
        uint64_t op_name_hash      = 0ULL;
        uint64_t a_f8_va           = 0ULL;
        uint64_t row_scale_va      = 0ULL;
    };

    struct ShdownCombineInfo {
        bool     active             = false;
        int32_t  layer_idx          = -1;
        uint64_t row_scale_va       = 0ULL;
        uint64_t col_scale_va       = 0ULL;
        uint64_t shared_va_override = 0ULL; // Optional disjoint sh_out VA (Plan A)
        uint32_t dim                = 0u;
        uint32_t rows               = 0u;
    };

    struct SkipQuantPlan {
        bool                           attempted                = false;
        bool                           usable                   = false;
        uint64_t                       epoch                    = 0ULL;
        uint64_t                       df8_epoch                = 0ULL;
        uint32_t                       rows                     = 0u;
        uint32_t                       fused_oa_ops             = 0u;
        uint32_t                       fused_attn_oa_kvp_ops    = 0u;
        uint32_t                       fused_mhc_pre_ops        = 0u;
        uint32_t                       fused_mhc_pre_dead_out   = 0u;
        uint32_t                       fused_mhc_ffn_ops        = 0u;
        uint32_t                       fused_mhc_ffn_dead_out   = 0u;
        uint32_t                       fused_mhc_dead_out       = 0u;
        uint32_t                       fused_q_norm_ops         = 0u;
        uint32_t                       fused_qb_rope_ops        = 0u;
        uint32_t                       fused_shdown_combine_ops = 0u;
        uint32_t                       fused_consumers          = 0u;
        ::ge::DirectScalCard*          dev                      = nullptr;
        std::vector<SkipQuantProducer> producers;
        std::vector<SkipQuantConsumer> consumers;
        std::vector<ShdownCombineInfo> shdown_combines;
        std::unordered_map<int32_t, ShdownCombineInfo> shdown_combine_by_layer;
        std::unordered_map<std::string, SkipQuantConsumer> consumer_by_key;
        std::unordered_map<int32_t, std::pair<uint64_t, uint64_t>> ffn_dual_f8_by_layer;

        const std::unordered_map<int32_t, std::pair<uint64_t, uint64_t>>* ffn_dual_f8_map() const noexcept {
            return (usable && !ffn_dual_f8_by_layer.empty()) ? &ffn_dual_f8_by_layer : nullptr;
        }

        static uint64_t hash_name(std::string_view s) noexcept {
            uint64_t h = 14695981039346656037ULL;
            for (unsigned char c : s) {
                h ^= static_cast<uint64_t>(c);
                h *= 1099511628211ULL;
            }
            return h;
        }

        const SkipQuantProducer* find_producer(const ::banz::OpDispatchRecord& rec) const noexcept {
            if (!usable || rec.dispatch_idx >= producers.size()) return nullptr;
            const SkipQuantProducer& p = producers[rec.dispatch_idx];
            if (!p.active || p.layer_idx != rec.layer_idx || p.op_name_hash != hash_name(rec.op_name)) {
                return nullptr;
            }
            return &p;
        }

        const SkipQuantConsumer* find_consumer(const ::banz::OpDispatchRecord& rec) const noexcept {
            if (!usable || rec.dispatch_idx >= consumers.size()) return nullptr;
            const SkipQuantConsumer& c = consumers[rec.dispatch_idx];
            if (!c.active || c.layer_idx != rec.layer_idx || c.op_name_hash != hash_name(rec.op_name)) {
                return nullptr;
            }
            return &c;
        }

        bool lookup(int32_t layer_idx,
                    std::string_view op_name,
                    uint64_t& out_a_f8_va,
                    uint64_t& out_rs_va) const {
            if (!usable || layer_idx < 0) return false;
            const auto it = consumer_by_key.find(dense_fp8_op_key(layer_idx, op_name));
            if (it == consumer_by_key.end() || !it->second.active || !it->second.skip_input_quant) return false;
            out_a_f8_va = it->second.a_f8_va;
            out_rs_va   = it->second.row_scale_va;
            return true;
        }

        bool apply_to_dispatch(const ::banz::OpDispatchRecord& rec, DispatchArgs& da) const noexcept {
            const SkipQuantConsumer* c = find_consumer(rec);
            if (c == nullptr) return false;
            if (c->skip_input_quant) {
                da.skip_input_quant = true;
                da.a_f8_va          = c->a_f8_va;
                da.row_scale_va     = c->row_scale_va;
            } else if (c->row_scale_va != 0ULL) {
                da.row_scale_va = c->row_scale_va;
            }
            if (c->skip_post_rescale) {
                da.skip_post_rescale = true;
            }
            return true;
        }

        const ShdownCombineInfo* find_shdown_combine(const ::banz::OpDispatchRecord& rec) const noexcept {
            if (!usable || rec.op_name != "moe_combine_shared") return nullptr;
            if (rec.dispatch_idx < shdown_combines.size()) {
                const ShdownCombineInfo& info = shdown_combines[rec.dispatch_idx];
                if (info.active && info.layer_idx == rec.layer_idx) return &info;
            }
            const auto it = shdown_combine_by_layer.find(rec.layer_idx);
            return (it != shdown_combine_by_layer.end() && it->second.active) ? &it->second : nullptr;
        }

        bool has_shdown_skip_rescale(int32_t layer_idx) const noexcept {
            if (!usable || layer_idx < 0) return false;
            const auto it = shdown_combine_by_layer.find(layer_idx);
            return it != shdown_combine_by_layer.end() && it->second.active;
        }

        // Patches any `moe_combine_shared` TpcLaunchParams (mode 1 -> 33 or Direct-RX mode 17 -> 49)
        // to bind T0=sh_row_scale, T1=sh_col_scale and set mode bit 5 (`32`).
        static void patch_moe_combine_rescale(::ge::TpcLaunchParams& tp,
                                              const ShdownCombineInfo& info) noexcept {
            if (!info.active || tp.tensors.size() < 6u || tp.srfs.empty()) return;
            tp.tensors[0] = ::ge::make_tpc_tensor_2d(info.row_scale_va, ::ge::kTpcDtFp32, info.rows, 1u);
            tp.tensors[1] = ::ge::make_tpc_tensor_2d(info.col_scale_va, ::ge::kTpcDtFp32, info.dim, 1u);
            if (info.shared_va_override != 0ULL) {
                tp.tensors[4].base_addr_low  = static_cast<uint32_t>(info.shared_va_override & 0xFFFFFFFFULL);
                tp.tensors[4].base_addr_high = static_cast<uint32_t>(info.shared_va_override >> 32u);
            }
            tp.srfs[0]   |= 32u;
        }
    };

    uint64_t       epoch                        = 0ULL;
    bool           ready                        = false;
    uint64_t       skip_quant_logged_rows_mask  = 0ULL;

    std::unordered_map<std::string, WeightEntry>                        entries;
    std::unordered_map<std::string, WeightEntry>                        shared_tp4_entries;
    std::vector<::ge::HbmAlloc>                                         shared_tp4_slabs;
    bool                                                                shared_tp4_ready = false;
    uint32_t                                                            shared_tp4_world = 0u;
    uint32_t                                                            shared_tp4_rank  = 0u;
    std::unordered_map<MmeKey, DualMmeTemplates, MmeKeyHash>            mme_templates;
    std::unordered_map<OpChainKey, ::ge::PreparedChain, OpChainKeyHash> op_chains;
    std::unordered_map<uint64_t, SkipQuantPlan>                         skip_quant_plans;

    static uint64_t scratch_bytes_for(uint32_t max_rows, uint32_t k_max,
                                      uint32_t qb_k = 1280u, uint32_t ffn_k = 0u,
                                      uint32_t groups_max = 2u) noexcept {
        if (max_rows == 0u || k_max == 0u) return 0ULL;
        const uint32_t use_qb_k  = (qb_k > 0u) ? qb_k : std::min<uint32_t>(k_max, 1280u);
        const uint32_t use_ffn_k = (ffn_k > 0u) ? ffn_k : k_max;
        const uint32_t use_g     = std::max<uint32_t>(1u, groups_max);
        const uint64_t a_bytes   = detail::align_up_256(uint64_t(max_rows) * uint64_t(k_max));
        const uint64_t qb_bytes  = detail::align_up_256(uint64_t(max_rows) * uint64_t(use_qb_k));
        const uint64_t ffn_bytes = detail::align_up_256(uint64_t(max_rows) * uint64_t(use_ffn_k));
        const uint64_t s_gen_b   = detail::align_up_256(
            uint64_t(use_g) * uint64_t(align_up_64_u32(max_rows)) * sizeof(float));
        const uint64_t s_bytes   = detail::align_up_256(uint64_t(max_rows) * sizeof(float));
        return detail::align_up_256(a_bytes + qb_bytes + ffn_bytes + s_gen_b + 3ULL * s_bytes);
    }

    uint64_t total_alloc_bytes() const noexcept {
        return fp8_weight_alloc_bytes + scale_alloc_bytes;
    }

    uint64_t saved_vs_bf16_bytes() const noexcept {
        const uint64_t used = total_alloc_bytes();
        return bf16_equivalent_bytes > used ? (bf16_equivalent_bytes - used) : 0ULL;
    }

    const WeightEntry* find(const std::string& key) const noexcept {
        const auto it = entries.find(key);
        return it == entries.end() ? nullptr : &it->second;
    }

    const WeightEntry* find(int32_t layer_idx, std::string_view op_name) const {
        return find(dense_fp8_op_key(layer_idx, op_name));
    }

    const WeightEntry* find_shared_tp4(int32_t layer_idx, std::string_view op_name) const {
        if (!shared_tp4_ready) return nullptr;
        const auto it = shared_tp4_entries.find(dense_fp8_op_key(layer_idx, op_name));
        return it == shared_tp4_entries.end() ? nullptr : &it->second;
    }

    // Idempotent boot/lazy TP4 slicer for StepExecutor shared-expert weights (`I -> I/world`).
    // Slices all unsliced `L<lid>.dsv4_shared_up` / `L<lid>.dsv4_shared_down` pairs in `entries`
    // (covering both backbone L0..L39 and MTP L40..L42) via `banz_dsv4_slice_shared_tp4.o` into
    // `shared_tp4_entries` without mutating replicated `entries`.
    bool ensure_shared_tp4(::ge::DirectScalCard& dev,
                           const std::string& elfs_dir,
                           uint32_t rank,
                           uint32_t world,
                           std::string* err = nullptr) {
        if (!step_shared_tp4_on() || !ready || world != 4u || rank >= world || !dev.is_open()) {
            return false;
        }
        struct PendingLayer {
            int32_t     lid      = -1;
            std::string up_key;
            std::string dn_key;
            WeightEntry up_src{};
            WeightEntry dn_src{};
            uint32_t    i_loc    = 0u;
            uint64_t    up_w_off = 0ULL;
            uint64_t    up_s_off = 0ULL;
            uint64_t    dn_w_off = 0ULL;
        };
        std::vector<PendingLayer> todo;
        uint64_t total_bytes = 0ULL;
        for (const auto& [k, up_e] : entries) {
            const size_t dot = k.find('.');
            if (dot == std::string::npos || dot < 2u || k[0] != 'L') continue;
            if (std::string_view(k).substr(dot + 1u) != "dsv4_shared_up") continue;
            if (shared_tp4_entries.find(k) != shared_tp4_entries.end()) continue;
            char* endp = nullptr;
            const long lid_l = std::strtol(k.c_str() + 1u, &endp, 10);
            if (endp == nullptr || *endp != '.' || lid_l < 0L) continue;
            const int32_t lid = static_cast<int32_t>(lid_l);
            const std::string dn_key = dense_fp8_op_key(lid, "dsv4_shared_down");
            const auto dit = entries.find(dn_key);
            if (dit == entries.end()) continue;
            const WeightEntry& dn_e = dit->second;
            if (up_e.groups != 1u || dn_e.groups != 1u) continue;
            if (up_e.k == 0u || (up_e.k & 255u) != 0u || dn_e.n != up_e.k) continue;
            if (dn_e.k == 0u || up_e.n != 2u * dn_e.k) continue;
            if ((dn_e.k % (world * 32u)) != 0u) continue;
            const uint32_t i_loc = dn_e.k / world;
            PendingLayer pl{};
            pl.lid      = lid;
            pl.up_key   = k;
            pl.dn_key   = dn_key;
            pl.up_src   = up_e;
            pl.dn_src   = dn_e;
            pl.i_loc    = i_loc;
            pl.up_w_off = total_bytes;
            total_bytes += detail::align_up_256(uint64_t(up_e.k) * uint64_t(2u * i_loc));
            pl.up_s_off = total_bytes;
            total_bytes += detail::align_up_256(uint64_t(2u * i_loc) * sizeof(float));
            pl.dn_w_off = total_bytes;
            total_bytes += detail::align_up_256(uint64_t(i_loc) * uint64_t(dn_e.n));
            todo.push_back(std::move(pl));
        }
        if (todo.empty()) {
            return shared_tp4_ready;
        }
        RoceFp32Kernel slice_kern{};
        std::string lerr;
        if (!load_roce_kernel_file(dev, elfs_dir, "banz_dsv4_slice_shared_tp4.o", slice_kern, lerr)) {
            if (err != nullptr) *err = "step_shared_tp4: " + lerr;
            return shared_tp4_ready;
        }
        struct KernGuard {
            ::ge::DirectScalCard& d;
            RoceFp32Kernel&       k;
            ~KernGuard() noexcept {
                if (d.is_open() && k.text_alloc.valid()) d.free_hbm(k.text_alloc);
            }
        } kguard{dev, slice_kern};

        ::ge::HbmAlloc slab = dev.alloc_hbm(total_bytes, err);
        if (!slab.valid()) {
            return shared_tp4_ready;
        }
        const uint64_t sbase = slab.dev_va;
        const uint32_t n_tpc = std::clamp<uint32_t>(dev.chain_num_tpc(), 1u, 24u);
        auto make_slice_tpc = [&](uint32_t mode, uint32_t h_dim, uint32_t full_inter, uint32_t i_loc,
                                  uint64_t src_w, uint64_t dst_w, uint64_t src_s, uint64_t dst_s) {
            ::ge::TpcLaunchParams p{};
            p.kernel_text_hbm_va = slice_kern.dev_va();
            p.code_hash          = slice_kern.code_hash;
            p.small_vlm          = slice_kern.small_vlm;
            p.grid_size[0]       = n_tpc;
            p.box_size[0]        = 1u;
            if (mode == 0u) {
                p.tensors.push_back(::ge::make_tpc_tensor_2d(src_w, ::ge::kTpcDtUint8, h_dim, 2u * full_inter));
                p.tensors.push_back(::ge::make_tpc_tensor_2d(dst_w, ::ge::kTpcDtUint8, h_dim, 2u * i_loc));
                p.tensors.push_back(::ge::make_tpc_tensor_2d(src_s, ::ge::kTpcDtFp32, 2u * full_inter, 1u));
                p.tensors.push_back(::ge::make_tpc_tensor_2d(dst_s, ::ge::kTpcDtFp32, 2u * i_loc, 1u));
            } else {
                p.tensors.push_back(::ge::make_tpc_tensor_2d(src_w, ::ge::kTpcDtUint8, full_inter, h_dim));
                p.tensors.push_back(::ge::make_tpc_tensor_2d(dst_w, ::ge::kTpcDtUint8, i_loc, h_dim));
                p.tensors.push_back(::ge::make_tpc_tensor_2d(src_w, ::ge::kTpcDtFp32, 1u, 1u));
                p.tensors.push_back(::ge::make_tpc_tensor_2d(dst_w, ::ge::kTpcDtFp32, 1u, 1u));
            }
            p.srfs = {mode, rank, world, full_inter};
            return p;
        };

        bool ok = true;
        for (const PendingLayer& pl : todo) {
            const auto p0 = make_slice_tpc(0u, pl.up_src.k, pl.dn_src.k, pl.i_loc,
                                           pl.up_src.weight_f8_va, sbase + pl.up_w_off,
                                           pl.up_src.c_scale_va, sbase + pl.up_s_off);
            const auto p1 = make_slice_tpc(1u, pl.dn_src.n, pl.dn_src.k, pl.i_loc,
                                           pl.dn_src.weight_f8_va, sbase + pl.dn_w_off,
                                           0ULL, 0ULL);
            if (!dev.launch_tpc_sync(p0, nullptr, err) || !dev.launch_tpc_sync(p1, nullptr, err)) {
                ok = false;
                break;
            }
        }
        if (!ok) {
            dev.free_hbm(slab);
            return shared_tp4_ready;
        }
        shared_tp4_slabs.push_back(slab);
        for (const PendingLayer& pl : todo) {
            WeightEntry ue = pl.up_src;
            ue.weight_f8_va = sbase + pl.up_w_off;
            ue.c_scale_va   = sbase + pl.up_s_off;
            ue.n            = 2u * pl.i_loc;
            ue.in_place     = false;
            shared_tp4_entries[pl.up_key] = std::move(ue);

            WeightEntry de = pl.dn_src;
            de.weight_f8_va = sbase + pl.dn_w_off;
            de.k            = pl.i_loc;
            de.in_place     = false;
            shared_tp4_entries[pl.dn_key] = std::move(de);
        }
        shared_tp4_ready = !shared_tp4_entries.empty();
        shared_tp4_world = world;
        shared_tp4_rank  = rank;
        if (rank == 0u) {
            std::fprintf(stderr,
                         "[INFO] dsv41 step_shared_tp4: sliced %zu layers (I=%u -> %u/rank, %.2f MiB HBM, total_entries=%zu)\n",
                         todo.size(), todo[0].dn_src.k, todo[0].i_loc,
                         static_cast<double>(total_bytes) / (1024.0 * 1024.0),
                         shared_tp4_entries.size());
        }
        return shared_tp4_ready;
    }

    bool has_op(int32_t layer_idx, std::string_view op_name) const {
        return ready && find(layer_idx, op_name) != nullptr;
    }

    // Optional helper to mirror converted FP8 weight VAs into `addrs.op_weight_vas`.
    void populate_op_weight_vas(WeightAddrs& addrs) const {
        for (const auto& [key, e] : entries) {
            addrs.op_weight_vas[key] = e.weight_f8_va;
        }
    }

    bool ensure_kernels(::ge::DirectScalCard& dev, RankDriver& driver, const std::string& elfs_dir,
                        std::string* err = nullptr) {
        if (kernels_ready) return true;
        if (kernels_tried) return false;
        kernels_tried = true;

        auto load_or_borrow = [&](const char* reg_name, const char* file_name,
                                  RoceFp32Kernel& dst, bool& borrowed,
                                  uint64_t& va, uint64_t& hash, bool& small_vlm) -> bool {
            if (const ::ge::TpcKernelSlot* slot = driver.registry().find(reg_name);
                slot != nullptr && slot->loaded && slot->hbm_va != 0ULL) {
                borrowed  = true;
                va        = slot->hbm_va;
                hash      = slot->code_hash != 0ULL ? slot->code_hash : slot->fnv1a_hash;
                small_vlm = slot->image.small_vlm;
                return true;
            }
            std::string lerr;
            if (!load_roce_kernel_file(dev, elfs_dir, file_name, dst, lerr)) {
                if (err != nullptr) *err = std::string("dense_fp8: ") + lerr;
                return false;
            }
            borrowed  = false;
            va        = dst.dev_va();
            hash      = dst.code_hash;
            small_vlm = dst.small_vlm;
            return true;
        };

        if (!load_or_borrow(kDsv41DenseFp8ConvKernelName, kDsv41DenseFp8ConvKernelFile,
                            conv_kernel, conv_borrowed, conv_va, conv_hash, conv_small_vlm)) {
            return false;
        }
        if (!load_or_borrow(kDsv41Bf16ToF8KernelName, kDsv41Bf16ToF8KernelFile,
                            row_kernel, row_borrowed, row_va, row_hash, row_small_vlm)) {
            if (!conv_borrowed && conv_kernel.text_alloc.valid() && dev.is_open()) {
                dev.free_hbm(conv_kernel.text_alloc);
            }
            conv_kernel = RoceFp32Kernel{};
            conv_va     = 0ULL;
            return false;
        }
        // Optional fused kv_prep ELF for attn_o_a_proj Mode 3 skip_input_quant (non-fatal if absent).
        (void)load_or_borrow(kDsv41DenseFp8KvpKernelName, kDsv41DenseFp8KvpKernelFile,
                             kvp_kernel, kvp_borrowed, kvp_va, kvp_hash, kvp_small_vlm);
        kernels_ready = true;
        return true;
    }

    bool ensure_scratch(::ge::DirectScalCard& dev, uint32_t max_rows, uint32_t k_dim = 0u,
                        std::string* err = nullptr) {
        for (const auto& [key, e] : entries) {
            const uint32_t g = std::max(1u, e.groups);
            if (g * e.k > max_k) max_k = g * e.k;
            if (g > max_groups) max_groups = g;
            const size_t dot = key.find('.');
            if (dot != std::string::npos && dot + 1u < key.size()) {
                const std::string_view op = std::string_view(key).substr(dot + 1u);
                if (op == "mla_q_b_proj" && e.k > max_qb_k) max_qb_k = e.k;
                if (op == "dsv4_shared_up" && e.k > max_ffn_k) max_ffn_k = e.k;
            }
        }
        const uint32_t use_k     = (k_dim > 0u) ? std::max(k_dim, max_k) : max_k;
        const uint32_t use_qb_k  = (max_qb_k > 0u) ? max_qb_k : std::min<uint32_t>(use_k, 1280u);
        const uint32_t use_ffn_k = (max_ffn_k > 0u) ? max_ffn_k : use_k;
        const uint32_t use_g     = std::max<uint32_t>(1u, max_groups);
        if (max_rows == 0u || use_k == 0u) {
            if (err != nullptr) *err = "dense_fp8: zero scratch dimensions";
            return false;
        }
        const uint64_t req_a        = detail::align_up_256(uint64_t(max_rows) * uint64_t(use_k));
        const uint64_t req_gen_s    = detail::align_up_256(
            uint64_t(use_g) * uint64_t(align_up_64_u32(max_rows)) * sizeof(float));
        const uint64_t req_s        = detail::align_up_256(uint64_t(max_rows) * sizeof(float));
        const uint64_t req_qb_a     = detail::align_up_256(uint64_t(max_rows) * uint64_t(use_qb_k));
        const uint64_t req_ffn_a    = detail::align_up_256(uint64_t(max_rows) * uint64_t(use_ffn_k));
        if (scratch_alloc.valid() &&
            scratch_a_f8_bytes >= req_a && scratch_scale_bytes >= req_gen_s &&
            scratch_qb_a_f8_bytes >= req_qb_a && scratch_qb_scale_bytes >= req_s &&
            scratch_ffn_a_f8_bytes >= req_ffn_a && scratch_ffn_scale_bytes >= req_s &&
            scratch_shdown_scale_bytes >= req_s) {
            return true;
        }
        const uint64_t new_a        = std::max(req_a, scratch_a_f8_bytes);
        const uint64_t new_gen_s    = std::max(req_gen_s, scratch_scale_bytes);
        const uint64_t new_qb_a     = std::max(req_qb_a, scratch_qb_a_f8_bytes);
        const uint64_t new_qb_s     = std::max(req_s, scratch_qb_scale_bytes);
        const uint64_t new_ffn_a    = std::max(req_ffn_a, scratch_ffn_a_f8_bytes);
        const uint64_t new_ffn_s    = std::max(req_s, scratch_ffn_scale_bytes);
        const uint64_t new_shdown_s = std::max(req_s, scratch_shdown_scale_bytes);
        // Reallocate to the larger scratch envelope; invalidate prepared op chains that baked old scratch VAs.
        clear_op_chains(dev);
        if (scratch_alloc.valid() && dev.is_open()) {
            dev.free_hbm(scratch_alloc);
        }
        scratch_alloc               = ::ge::HbmAlloc{};
        scratch_a_f8_va             = 0ULL;
        scratch_row_scale_va        = 0ULL;
        scratch_a_f8_bytes          = 0ULL;
        scratch_scale_bytes         = 0ULL;
        scratch_qb_a_f8_va          = 0ULL;
        scratch_qb_row_scale_va     = 0ULL;
        scratch_qb_a_f8_bytes       = 0ULL;
        scratch_qb_scale_bytes      = 0ULL;
        scratch_ffn_a_f8_va         = 0ULL;
        scratch_ffn_row_scale_va    = 0ULL;
        scratch_ffn_a_f8_bytes      = 0ULL;
        scratch_ffn_scale_bytes     = 0ULL;
        scratch_shdown_row_scale_va = 0ULL;
        scratch_shdown_scale_bytes  = 0ULL;

        const uint64_t off_s        = new_a;
        const uint64_t off_qb_a     = off_s + new_gen_s;
        const uint64_t off_qb_s     = off_qb_a + new_qb_a;
        const uint64_t off_ffn_a    = off_qb_s + new_qb_s;
        const uint64_t off_ffn_s    = off_ffn_a + new_ffn_a;
        const uint64_t off_shdown_s = off_ffn_s + new_ffn_s;
        const uint64_t total        = detail::align_up_256(off_shdown_s + new_shdown_s);
        scratch_alloc = dev.alloc_hbm(total, err);
        if (!scratch_alloc.valid()) {
            return false;
        }
        scratch_a_f8_va             = scratch_alloc.dev_va;
        scratch_row_scale_va        = scratch_alloc.dev_va + off_s;
        scratch_a_f8_bytes          = new_a;
        scratch_scale_bytes         = new_gen_s;
        scratch_qb_a_f8_va          = scratch_alloc.dev_va + off_qb_a;
        scratch_qb_row_scale_va     = scratch_alloc.dev_va + off_qb_s;
        scratch_qb_a_f8_bytes       = new_qb_a;
        scratch_qb_scale_bytes      = new_qb_s;
        scratch_ffn_a_f8_va         = scratch_alloc.dev_va + off_ffn_a;
        scratch_ffn_row_scale_va    = scratch_alloc.dev_va + off_ffn_s;
        scratch_ffn_a_f8_bytes      = new_ffn_a;
        scratch_ffn_scale_bytes     = new_ffn_s;
        scratch_shdown_row_scale_va = scratch_alloc.dev_va + off_shdown_s;
        scratch_shdown_scale_bytes  = new_shdown_s;
        return true;
    }

    static std::vector<GemmSource> collect_graph_dense_sources(const ::ge::LayerGraph& graph) {
        std::vector<GemmSource> srcs = gemm_sources(graph);
        const auto dspark            = graph.options().dspark_graph;
        if (dspark != ::ge::DsparkGraph::Backbone) {
            const uint32_t base = mtp_backbone_layers(graph);
            for (GemmSource& g : srcs) {
                for (BPiece& p : g.pieces) {
                    p.weight = mtp_tensor_name(p.weight, base);
                    p.scale  = mtp_tensor_name(p.scale, base);
                }
            }
            if (dspark == ::ge::DsparkGraph::MtpCommit) {
                const int64_t h = static_cast<int64_t>(graph.spec().hidden_size);
                const int64_t k = h * static_cast<int64_t>(mtp::kDefaultMtpTapCount);
                if (h > 0 && k > 0) {
                    GemmSource mp{};
                    mp.key    = "L" + std::to_string(base) + ".mtp_main_proj";
                    mp.expand = Expand::Fp8Block32;
                    mp.n      = h;
                    mp.k      = k;
                    mp.pieces = {BPiece{"mtp.0.main_proj.weight", "mtp.0.main_proj.scale", 0, 0, h, k}};
                    srcs.insert(srcs.begin(), std::move(mp));
                }
            }
        }
        return srcs;
    }

    // Derives DSpark/MTP stage dense FP8 sources (`L40..L42` + `L40.mtp_main_proj`) directly from
    // the Backbone graph's per-TP shapes and uploaded `sources` map (thread-safe, zero recompile).
    static std::vector<GemmSource> collect_mtp_sources_from_backbone(
        const ::ge::LayerGraph& backbone,
        const std::unordered_map<std::string, uint64_t>& sources) {
        std::vector<GemmSource> out;
        if (backbone.options().dspark_graph != ::ge::DsparkGraph::Backbone) return out;
        const auto mp_w = sources.find("mtp.0.main_proj.weight");
        const auto mp_s = sources.find("mtp.0.main_proj.scale");
        if (mp_w == sources.end() || mp_s == sources.end() || mp_w->second == 0ULL || mp_s->second == 0ULL) {
            return out;
        }
        const uint32_t base = mtp_backbone_layers(backbone);
        const int64_t  h    = static_cast<int64_t>(backbone.spec().hidden_size);
        const int64_t  k    = h * static_cast<int64_t>(mtp::kDefaultMtpTapCount);
        if (h > 0 && k > 0) {
            GemmSource mp{};
            mp.key    = "L" + std::to_string(base) + ".mtp_main_proj";
            mp.expand = Expand::Fp8Block32;
            mp.n      = h;
            mp.k      = k;
            mp.pieces = {BPiece{"mtp.0.main_proj.weight", "mtp.0.main_proj.scale", 0, 0, h, k}};
            out.push_back(std::move(mp));
        }

        // Gather one Backbone template per MTP stage dense op family to preserve exact TP sharding.
        static constexpr const char* kStageOps[] = {
            "mla_qkv_a_proj", "mla_q_b_proj", "attn_o_b_proj", "dsv4_shared_up", "dsv4_shared_down",
        };
        std::unordered_map<std::string, GemmSource> tmpls;
        for (const GemmSource& g : gemm_sources(backbone)) {
            if (g.expand != Expand::Fp8Block32 || g.n <= 0 || g.k <= 0 || g.pieces.empty()) continue;
            const size_t dot = g.key.find('.');
            if (dot == std::string::npos || dot + 1u >= g.key.size()) continue;
            const std::string op = g.key.substr(dot + 1u);
            if (tmpls.find(op) != tmpls.end()) continue;
            for (const char* want : kStageOps) {
                if (op == want) {
                    tmpls.emplace(op, g);
                    break;
                }
            }
            if (tmpls.size() == sizeof(kStageOps) / sizeof(kStageOps[0])) break;
        }

        auto rewrite_to_mtp = [](const std::string& name, uint32_t stage) -> std::string {
            static constexpr std::string_view kLayers = "layers.";
            if (name.rfind(kLayers.data(), 0u, kLayers.size()) != 0u) return name;
            const size_t dot = name.find('.', kLayers.size());
            if (dot == std::string::npos) return name;
            return "mtp." + std::to_string(stage) + name.substr(dot);
        };

        for (uint32_t stage = 0u; stage < mtp::kDefaultMtpStages; ++stage) {
            const uint32_t layer_id = base + stage;
            for (const char* op : kStageOps) {
                const auto it = tmpls.find(op);
                if (it == tmpls.end()) continue;
                GemmSource mg = it->second;
                mg.key        = "L" + std::to_string(layer_id) + "." + op;
                bool all_present = true;
                for (BPiece& p : mg.pieces) {
                    p.weight = rewrite_to_mtp(p.weight, stage);
                    p.scale  = rewrite_to_mtp(p.scale, stage);
                    const auto wit = sources.find(p.weight);
                    const auto sit = sources.find(p.scale);
                    if (wit == sources.end() || sit == sources.end() ||
                        wit->second == 0ULL || sit->second == 0ULL) {
                        all_present = false;
                        break;
                    }
                }
                if (all_present) {
                    out.push_back(std::move(mg));
                }
            }
        }
        return out;
    }

    bool convert_sources_impl(::ge::DirectScalCard& dev,
                              const std::vector<GemmSource>& srcs,
                              const std::unordered_map<std::string, uint64_t>& sources,
                              uint32_t rank,
                              bool is_extra,
                              std::string* err,
                              bool in_place_single_piece) {
        const auto t0 = std::chrono::steady_clock::now();

        struct PlannedPiece {
            uint64_t in_w_va = 0ULL;
            uint64_t in_s_va = 0ULL;
            uint32_t row     = 0u;
            uint32_t col     = 0u;
            uint32_t rows    = 0u;
            uint32_t cols    = 0u;
        };
        struct PlannedGemm {
            std::string               key;
            uint32_t                  n           = 0u;
            uint32_t                  k           = 0u;
            bool                      multi_k     = false;
            bool                      in_place    = false;
            uint64_t                  weight_off  = 0ULL;
            uint64_t                  scale_off   = 0ULL;
            uint64_t                  in_place_va = 0ULL;
            std::vector<PlannedPiece> pieces;
        };
        struct PendingAlias {
            std::string key;
            size_t      planned_idx = 0u;
            uint32_t    n           = 0u;
            uint32_t    k           = 0u;
        };

        std::vector<PlannedGemm>              planned;
        std::vector<PendingAlias>             pending_aliases;
        std::vector<WeightEntry>              ready_aliases;
        std::unordered_set<std::string>       planned_keys;
        std::unordered_map<uint64_t, size_t>  batch_inplace_idx;
        std::unordered_set<uint64_t>          batch_seen_vas;
        uint64_t cur_w_off   = 0ULL;
        uint64_t cur_s_off   = 0ULL;
        uint64_t bf16_bytes  = 0ULL;
        uint64_t fp8_logical = 0ULL;
        uint32_t local_max_k = 0u;

        for (const GemmSource& g : srcs) {
            if (g.expand != Expand::Fp8Block32 || !is_dense_fp8_op_key(g.key)) continue;
            if (g.n <= 0 || g.k <= 0 || g.pieces.empty()) continue;
            if (entries.find(g.key) != entries.end() || !planned_keys.insert(g.key).second) continue;

            PlannedGemm pg{};
            pg.key = g.key;
            pg.n   = static_cast<uint32_t>(g.n);
            pg.k   = static_cast<uint32_t>(g.k);
            pg.pieces.reserve(g.pieces.size());

            bool all_full_k = true;
            for (const BPiece& p : g.pieces) {
                const auto wit = sources.find(p.weight);
                const auto sit = sources.find(p.scale);
                if (wit == sources.end() || sit == sources.end() ||
                    wit->second == 0ULL || sit->second == 0ULL) {
                    if (err != nullptr) *err = "dense_fp8: missing source weight/scale for " + g.key;
                    return false;
                }
                if (p.row < 0 || p.col < 0 || p.rows <= 0 || p.cols <= 0 ||
                    p.row + p.rows > g.n || p.col + p.cols > g.k) {
                    if (err != nullptr) *err = "dense_fp8: out-of-bounds piece in " + g.key;
                    return false;
                }
                if (p.col != 0 || p.cols != g.k) {
                    all_full_k = false;
                }
                pg.pieces.push_back(PlannedPiece{
                    wit->second,
                    sit->second,
                    static_cast<uint32_t>(p.row),
                    static_cast<uint32_t>(p.col),
                    static_cast<uint32_t>(p.rows),
                    static_cast<uint32_t>(p.cols),
                });
            }
            pg.multi_k = !all_full_k;

            const bool single_full_piece = !pg.multi_k && pg.pieces.size() == 1u &&
                                           pg.pieces[0].row == 0u && pg.pieces[0].col == 0u &&
                                           pg.pieces[0].rows == pg.n && pg.pieces[0].cols == pg.k;

            // Strict `orig_va` deduplication: if a single-piece buffer was already converted in-place
            // (either in an earlier call or earlier in this batch), reuse its native FP8_143 weight
            // and c_scale directly instead of double-converting mutated bytes.
            if (single_full_piece) {
                const uint64_t orig_va = pg.pieces[0].in_w_va;
                if (const auto ip_it = inplace_by_orig_va.find(orig_va); ip_it != inplace_by_orig_va.end()) {
                    if (ip_it->second.n != pg.n || ip_it->second.k != pg.k) {
                        if (err != nullptr) {
                            *err = "dense_fp8: shape mismatch on shared in-place VA for " + g.key;
                        }
                        return false;
                    }
                    WeightEntry alias{};
                    alias.key          = pg.key;
                    alias.weight_f8_va = ip_it->second.weight_f8_va;
                    alias.c_scale_va   = ip_it->second.c_scale_va;
                    alias.n            = pg.n;
                    alias.k            = pg.k;
                    alias.in_place     = true;
                    alias.multi_k      = false;
                    ready_aliases.push_back(std::move(alias));
                    local_max_k = std::max(local_max_k, pg.k);
                    continue;
                }
                if (const auto bi_it = batch_inplace_idx.find(orig_va); bi_it != batch_inplace_idx.end()) {
                    const PlannedGemm& prev = planned[bi_it->second];
                    if (prev.n != pg.n || prev.k != pg.k) {
                        if (err != nullptr) {
                            *err = "dense_fp8: shape mismatch on shared in-place VA for " + g.key;
                        }
                        return false;
                    }
                    pending_aliases.push_back(PendingAlias{pg.key, bi_it->second, pg.n, pg.k});
                    local_max_k = std::max(local_max_k, pg.k);
                    continue;
                }
            }

            // Fail-closed if any piece of a multi-piece or partial GEMM aliases an already in-place buffer.
            for (const auto& pp : pg.pieces) {
                if (inplace_by_orig_va.find(pp.in_w_va) != inplace_by_orig_va.end() ||
                    batch_inplace_idx.find(pp.in_w_va) != batch_inplace_idx.end()) {
                    if (err != nullptr) {
                        *err = "dense_fp8: source piece VA already converted in-place for " + g.key;
                    }
                    return false;
                }
            }

            const bool va_fresh = single_full_piece &&
                                  seen_in_w_vas.find(pg.pieces[0].in_w_va) == seen_in_w_vas.end() &&
                                  batch_seen_vas.find(pg.pieces[0].in_w_va) == batch_seen_vas.end();
            const bool can_in_place = in_place_single_piece && single_full_piece &&
                                      (pg.k % 256u) == 0u && (pg.pieces[0].in_w_va % 256ULL) == 0ULL &&
                                      va_fresh;
            for (const auto& pp : pg.pieces) {
                batch_seen_vas.insert(pp.in_w_va);
            }

            const uint64_t w_raw_bytes = uint64_t(pg.n) * uint64_t(pg.k);
            const uint64_t s_raw_bytes = uint64_t(pg.n) * sizeof(float);
            bf16_bytes  += w_raw_bytes * sizeof(uint16_t);
            fp8_logical += w_raw_bytes;
            local_max_k  = std::max(local_max_k, pg.k);

            if (can_in_place) {
                pg.in_place    = true;
                pg.in_place_va = pg.pieces[0].in_w_va;
                batch_inplace_idx.emplace(pg.in_place_va, planned.size());
            } else {
                pg.in_place   = false;
                pg.weight_off = cur_w_off;
                cur_w_off    += detail::align_up_256(w_raw_bytes);
            }
            pg.scale_off = cur_s_off;
            cur_s_off   += detail::align_up_256(s_raw_bytes);

            planned.push_back(std::move(pg));
        }

        if (planned.empty()) {
            for (auto& alias : ready_aliases) {
                entries.emplace(alias.key, std::move(alias));
            }
            max_k = std::max(max_k, local_max_k);
            return true;
        }

        const uint64_t total_w_alloc = detail::align_up_256(cur_w_off);
        const uint64_t total_s_alloc = detail::align_up_256(cur_s_off);
        const uint64_t total_alloc   = detail::align_up_256(total_w_alloc + total_s_alloc);

        ::ge::HbmAlloc slab = dev.alloc_hbm(total_alloc, err);
        if (!slab.valid()) {
            return false;
        }
        const uint64_t slab_w_base = slab.dev_va;
        const uint64_t slab_s_base = slab.dev_va + total_w_alloc;

        ::ge::ChainBuildOptions boot_opts{};
        boot_opts.in_chain_sob_reset           = true;
        boot_opts.enable_qman_delta_compaction = false;
        boot_opts.enable_qman_compaction       = true;

        std::vector<::ge::ChainOpSpec> chunk_ops;
        constexpr size_t kMaxChunkOps = 128u;
        chunk_ops.reserve(kMaxChunkOps);
        bool   chunk_has_dependent = false;
        size_t batch_launches      = 0u;
        size_t batch_single_k      = 0u;
        size_t batch_multi_k       = 0u;
        size_t batch_in_place      = 0u;

        auto flush_chunk = [&]() -> bool {
            if (chunk_ops.empty()) return true;
            if (dev.has_qman_chain_sync()) {
                std::string cerr;
                if (dev.launch_temp_chain_sync(chunk_ops, boot_opts, &cerr, 15000.0)) {
                    chunk_ops.clear();
                    chunk_has_dependent = false;
                    return true;
                }
                if (dev.poisoned()) {
                    if (err != nullptr) *err = "dense_fp8: boot conversion chain poisoned device: " + cerr;
                    return false;
                }
            }
            for (const auto& op : chunk_ops) {
                if (!dev.launch_tpc_sync(op.tpc, nullptr, err)) return false;
            }
            chunk_ops.clear();
            chunk_has_dependent = false;
            return true;
        };

        auto enqueue_tpc = [&](::ge::TpcLaunchParams lp, ::ge::ChainBarrierMode wait, bool same_group) -> bool {
            ::ge::ChainOpSpec cop{};
            cop.engine_group = ::ge::kScalGroupTpc;
            cop.wait_before  = chunk_ops.empty() ? ::ge::ChainBarrierMode::kNone : wait;
            if (same_group && !chunk_ops.empty()) {
                cop.flags = static_cast<uint8_t>(cop.flags | ::ge::kChainOpSameGroupAsPrev);
            }
            cop.tpc = std::move(lp);
            chunk_ops.push_back(std::move(cop));
            ++batch_launches;
            if (chunk_ops.size() >= kMaxChunkOps) {
                return flush_chunk();
            }
            return true;
        };

        std::vector<WeightEntry> new_entries;
        new_entries.reserve(planned.size() + pending_aliases.size() + ready_aliases.size());
        for (const PlannedGemm& pg : planned) {
            const uint64_t w_va = pg.in_place ? pg.in_place_va : (slab_w_base + pg.weight_off);
            const uint64_t s_va = slab_s_base + pg.scale_off;

            WeightEntry entry{};
            entry.key          = pg.key;
            entry.weight_f8_va = w_va;
            entry.c_scale_va   = s_va;
            entry.n            = pg.n;
            entry.k            = pg.k;
            entry.in_place     = pg.in_place;
            entry.multi_k      = pg.multi_k;

            if (!pg.multi_k) {
                if (chunk_has_dependent && !flush_chunk()) {
                    if (dev.is_open()) dev.free_hbm(slab);
                    return false;
                }
                for (const PlannedPiece& pp : pg.pieces) {
                    const uint64_t out_va = w_va + uint64_t(pp.row) * uint64_t(pg.k);
                    const uint64_t cs_va  = s_va + uint64_t(pp.row) * sizeof(float);
                    auto lp = make_mxfp8_to_f8_pc_params(conv_va, conv_hash, conv_small_vlm,
                                                         pp.in_w_va, pp.in_s_va, out_va, cs_va,
                                                         pp.cols, pp.rows, pg.k, /*mode=*/0u, /*flags=*/0u);
                    if (!enqueue_tpc(std::move(lp), ::ge::ChainBarrierMode::kNone, /*same_group=*/true)) {
                        if (dev.is_open()) dev.free_hbm(slab);
                        return false;
                    }
                }
                ++batch_single_k;
            } else {
                struct RowBand {
                    uint32_t            row  = 0u;
                    uint32_t            rows = 0u;
                    std::vector<size_t> idxs;
                };
                std::vector<RowBand> bands;
                for (size_t pi = 0u; pi < pg.pieces.size(); ++pi) {
                    const auto& pp = pg.pieces[pi];
                    auto bit = std::find_if(bands.begin(), bands.end(), [&](const RowBand& b) {
                        return b.row == pp.row && b.rows == pp.rows;
                    });
                    if (bit == bands.end()) {
                        bands.push_back(RowBand{pp.row, pp.rows, {pi}});
                    } else {
                        bit->idxs.push_back(pi);
                    }
                }

                chunk_has_dependent = true;
                for (const RowBand& band : bands) {
                    const uint64_t cs_va = s_va + uint64_t(band.row) * sizeof(float);
                    for (size_t bi = 0u; bi < band.idxs.size(); ++bi) {
                        const PlannedPiece& pp = pg.pieces[band.idxs[bi]];
                        auto lp = make_mxfp8_to_f8_pc_params(conv_va, conv_hash, conv_small_vlm,
                                                             pp.in_w_va, pp.in_s_va, cs_va, cs_va,
                                                             pp.cols, pp.rows, pg.k, /*mode=*/1u,
                                                             bi == 0u ? 0u : 1u);
                        if (!enqueue_tpc(std::move(lp), ::ge::ChainBarrierMode::kWaitTpc, /*same_group=*/false)) {
                            if (dev.is_open()) dev.free_hbm(slab);
                            return false;
                        }
                    }
                    for (size_t bi = 0u; bi < band.idxs.size(); ++bi) {
                        const PlannedPiece& pp = pg.pieces[band.idxs[bi]];
                        const uint64_t out_va  = w_va + uint64_t(pp.row) * uint64_t(pg.k) + uint64_t(pp.col);
                        auto lp = make_mxfp8_to_f8_pc_params(conv_va, conv_hash, conv_small_vlm,
                                                             pp.in_w_va, pp.in_s_va, out_va, cs_va,
                                                             pp.cols, pp.rows, pg.k, /*mode=*/2u, /*flags=*/0u);
                        if (!enqueue_tpc(std::move(lp), ::ge::ChainBarrierMode::kWaitTpc, /*same_group=*/false)) {
                            if (dev.is_open()) dev.free_hbm(slab);
                            return false;
                        }
                    }
                }
                ++batch_multi_k;
            }

            if (pg.in_place) ++batch_in_place;
            new_entries.push_back(std::move(entry));
        }

        if (!flush_chunk()) {
            if (dev.is_open()) dev.free_hbm(slab);
            return false;
        }

        if (!is_extra) {
            weight_scale_alloc = slab;
            weight_base_va     = slab_w_base;
            scale_base_va      = slab_s_base;
        } else {
            extra_weight_scale_allocs.push_back(slab);
        }

        bf16_equivalent_bytes    += bf16_bytes;
        fp8_weight_logical_bytes += fp8_logical;
        fp8_weight_alloc_bytes   += total_w_alloc;
        scale_alloc_bytes        += total_s_alloc;
        max_k                     = std::max(max_k, local_max_k);
        num_gemms                += planned.size();
        num_single_k_gemms       += batch_single_k;
        num_multi_k_gemms        += batch_multi_k;
        num_in_place_gemms       += batch_in_place;
        num_boot_launches        += batch_launches;

        for (uint64_t va : batch_seen_vas) {
            seen_in_w_vas.insert(va);
        }
        for (size_t i = 0u; i < planned.size(); ++i) {
            if (planned[i].in_place) {
                inplace_by_orig_va[planned[i].in_place_va] = InPlaceRecord{
                    new_entries[i].weight_f8_va,
                    new_entries[i].c_scale_va,
                    planned[i].n,
                    planned[i].k,
                    1u,
                };
            }
        }
        for (const PendingAlias& pa : pending_aliases) {
            const WeightEntry& base_e = new_entries[pa.planned_idx];
            WeightEntry alias{};
            alias.key          = pa.key;
            alias.weight_f8_va = base_e.weight_f8_va;
            alias.c_scale_va   = base_e.c_scale_va;
            alias.n            = pa.n;
            alias.k            = pa.k;
            alias.in_place     = true;
            alias.multi_k      = false;
            new_entries.push_back(std::move(alias));
        }
        for (auto& alias : ready_aliases) {
            new_entries.push_back(std::move(alias));
        }

        entries.reserve(entries.size() + new_entries.size());
        for (auto& e : new_entries) {
            std::string k = e.key;
            entries.emplace(std::move(k), std::move(e));
        }

        if (rank == 0u) {
            const double ms = std::chrono::duration<double, std::milli>(
                                  std::chrono::steady_clock::now() - t0)
                                  .count();
            constexpr double kGiB = double(1ULL << 30u);
            constexpr double kMiB = double(1ULL << 20u);
            std::fprintf(stderr,
                         "[INFO] dsv41 dense_fp8%s: converted %zu dense GEMMs (%zu single-K, %zu multi-K, "
                         "%zu in-place, %zu launches) -> FP8_143 %.2f GiB alloc (%.2f GiB logical) + "
                         "c_scale %.2f MiB (saves %.2f GiB/rank vs %.2f GiB BF16 cache, init=%.1f ms)\n",
                         is_extra ? " (extra)" : "",
                         planned.size(), batch_single_k, batch_multi_k, batch_in_place, batch_launches,
                         static_cast<double>(total_w_alloc) / kGiB,
                         static_cast<double>(fp8_logical) / kGiB,
                         static_cast<double>(total_s_alloc) / kMiB,
                         static_cast<double>(saved_vs_bf16_bytes()) / kGiB,
                         static_cast<double>(bf16_equivalent_bytes) / kGiB, ms);
        }
        return true;
    }

    bool get_ffn_dual_f8_slab(uint64_t& out_va, uint64_t& out_bytes) const noexcept {
        if (!scratch_alloc.valid() || scratch_ffn_a_f8_va == 0ULL ||
            (scratch_ffn_a_f8_va % 256ULL) != 0ULL) {
            out_va    = 0ULL;
            out_bytes = 0ULL;
            return false;
        }
        out_va    = scratch_ffn_a_f8_va;
        out_bytes = scratch_ffn_a_f8_bytes + scratch_ffn_scale_bytes;
        return out_bytes > 0ULL;
    }

    static bool copy_hbm_via_host_scratch(::ge::DirectScalCard& dev,
                                          uint64_t dst_va,
                                          uint64_t src_va,
                                          uint64_t bytes,
                                          std::string* err) {
        const uint64_t cap      = dev.scratch_bytes();
        void*          host_ptr = dev.scratch_host_ptr();
        const uint64_t host_va  = dev.scratch_dev_va();
        if (cap == 0ULL || host_ptr == nullptr || host_va == 0ULL) {
            if (err != nullptr) *err = "dense_fp8: DirectScalCard host scratch unavailable for in-place D2D copy";
            return false;
        }
        for (uint64_t off = 0ULL; off < bytes; off += cap) {
            const uint64_t n = std::min<uint64_t>(cap, bytes - off);
            if (!dev.memcpy_d2h(host_va, src_va + off, n, nullptr, err)) return false;
            if (!dev.memcpy_h2d(dst_va + off, host_va, n, nullptr, err)) return false;
        }
        return true;
    }

    // Boot-time conversion of BF16 grouped `attn_o_a_proj` weights (`[G, N, K]` BF16 ->
    // native per-channel `FP8_143 [G, N, K]` + FP32 `c_scale[G, N]`) using resident
    // `banz_dsv4_bf16_to_f8_row.o` Mode 0. Converts IN-PLACE into each existing `2*G*N*K` BF16
    // weight buffer (using one temporary `~8 MiB` staging slab freed immediately after boot ->
    // 0.00 MiB net new weight HBM, preserving `vmoe hot_fp8_bank` headroom!) with strict
    // `orig_va` deduplication, falling back to out-of-place slab allocation only if host scratch
    // is unavailable.
    bool convert_bf16_attn_oa_impl(::ge::DirectScalCard& dev,
                                   const ::ge::LayerGraph& graph,
                                   const std::unordered_map<std::string, uint64_t>& op_weight_vas,
                                   uint32_t rank,
                                   std::string* err) {
        if (!dense_fp8_attn_oa_on() || row_va == 0ULL) return true;
        // Keep grouped FP8 attn_o_a_proj strictly on Backbone layers (L0..L39) so MtpDraft/MtpCommit
        // retain exact BF16 draft-head logits with zero speculative acceptance drift.
        if (graph.options().dspark_graph != ::ge::DsparkGraph::Backbone) return true;
        const auto t0 = std::chrono::steady_clock::now();

        struct PlannedAttnOa {
            std::string key;
            uint64_t    in_bf16_va  = 0ULL;
            uint32_t    groups      = 1u;
            uint32_t    n           = 0u;
            uint32_t    k           = 0u;
            uint64_t    w_raw       = 0ULL;
            uint64_t    w_aligned   = 0ULL;
            uint64_t    s_raw       = 0ULL;
            uint64_t    s_aligned   = 0ULL;
            uint64_t    weight_off  = 0ULL;
            uint64_t    scale_off   = 0ULL;
            bool        in_place    = false;
        };
        struct PendingOaAlias {
            std::string key;
            size_t      planned_idx = 0u;
            uint32_t    groups      = 1u;
            uint32_t    n           = 0u;
            uint32_t    k           = 0u;
        };

        const bool can_bounce_d2d =
            dev.scratch_bytes() > 0ULL && dev.scratch_host_ptr() != nullptr && dev.scratch_dev_va() != 0ULL;

        std::vector<PlannedAttnOa>           planned;
        std::vector<PendingOaAlias>          pending_aliases;
        std::vector<WeightEntry>             ready_aliases;
        std::unordered_set<std::string>      planned_keys;
        std::unordered_map<uint64_t, size_t> batch_inplace_idx;
        uint64_t cur_w_off     = 0ULL;
        uint64_t cur_s_off     = 0ULL;
        uint64_t max_tmp_bytes = 0ULL;
        uint64_t bf16_bytes    = 0ULL;
        uint64_t fp8_logical   = 0ULL;
        uint32_t tmpl_g        = 0u;
        uint32_t tmpl_n        = 0u;
        uint32_t tmpl_k        = 0u;

        auto try_add = [&](const std::string& key, uint32_t g, uint32_t n, uint32_t k) {
            if (g == 0u || n == 0u || k == 0u) return;
            if (entries.find(key) != entries.end() || !planned_keys.insert(key).second) return;
            const auto wit = op_weight_vas.find(key);
            if (wit == op_weight_vas.end() || wit->second == 0ULL) return;
            const uint64_t orig_va    = wit->second;
            const uint64_t total_rows = uint64_t(g) * uint64_t(n);
            const uint64_t w_raw      = total_rows * uint64_t(k);
            const uint64_t w_aligned  = detail::align_up_256(w_raw);
            const uint64_t s_raw      = total_rows * sizeof(float);
            const uint64_t s_aligned  = detail::align_up_256(s_raw);

            if (const auto ip_it = inplace_by_orig_va.find(orig_va); ip_it != inplace_by_orig_va.end()) {
                if (ip_it->second.n == n && ip_it->second.k == k && ip_it->second.groups == g) {
                    WeightEntry alias{};
                    alias.key          = key;
                    alias.weight_f8_va = ip_it->second.weight_f8_va;
                    alias.c_scale_va   = ip_it->second.c_scale_va;
                    alias.n            = n;
                    alias.k            = k;
                    alias.groups       = g;
                    alias.in_place     = true;
                    alias.multi_k      = false;
                    ready_aliases.push_back(std::move(alias));
                    return;
                }
            }
            if (const auto bi_it = batch_inplace_idx.find(orig_va); bi_it != batch_inplace_idx.end()) {
                const PlannedAttnOa& prev = planned[bi_it->second];
                if (prev.groups == g && prev.n == n && prev.k == k) {
                    pending_aliases.push_back(PendingOaAlias{key, bi_it->second, g, n, k});
                    return;
                }
            }

            const bool use_inplace = can_bounce_d2d && (orig_va % 256ULL) == 0ULL &&
                                     (w_aligned + s_aligned <= w_raw * sizeof(uint16_t)) &&
                                     seen_in_w_vas.find(orig_va) == seen_in_w_vas.end();

            PlannedAttnOa pa{};
            pa.key        = key;
            pa.in_bf16_va = orig_va;
            pa.groups     = g;
            pa.n          = n;
            pa.k          = k;
            pa.w_raw      = w_raw;
            pa.w_aligned  = w_aligned;
            pa.s_raw      = s_raw;
            pa.s_aligned  = s_aligned;
            pa.in_place   = use_inplace;
            if (use_inplace) {
                max_tmp_bytes = std::max(max_tmp_bytes, w_aligned + s_aligned);
                batch_inplace_idx.emplace(orig_va, planned.size());
            } else {
                pa.weight_off = cur_w_off;
                pa.scale_off  = cur_s_off;
                cur_w_off    += w_aligned;
                cur_s_off    += s_aligned;
            }
            bf16_bytes  += w_raw * sizeof(uint16_t);
            fp8_logical += w_raw;
            planned.push_back(std::move(pa));
        };

        for (const ::ge::LayerPlan& lp : graph.layers()) {
            for (const ::ge::LayerOpNode& node : lp.ops) {
                if (node.name != "attn_o_a_proj") continue;
                const auto* mp = std::get_if<::ge::OpMmeGemmPayload>(&node.payload);
                if (mp == nullptr) continue;
                if (mp->shape.dtype != ::ge::MmeDType::BF16 || mp->shape.out_dtype != ::ge::MmeDType::BF16 ||
                    mp->shape.trans_a != 0u || mp->shape.trans_b != 1u) {
                    continue;
                }
                const uint32_t g = std::max<uint32_t>(1u, mp->shape.batch);
                const uint32_t n = mp->shape.n;
                const uint32_t k = mp->shape.k;
                if (tmpl_n == 0u) {
                    tmpl_g = g;
                    tmpl_n = n;
                    tmpl_k = k;
                }
                try_add("L" + std::to_string(lp.logical_layer_id) + ".attn_o_a_proj", g, n, k);
            }
        }

        // Backbone-only grouped attn_o_a_proj (L0..L39): intentionally skip L40..L42 MTP stages
        // to preserve exact draft-head acceptance while cutting 320 MiB/step on Backbone.
        (void)tmpl_g;
        (void)tmpl_n;
        (void)tmpl_k;

        if (planned.empty()) {
            for (auto& alias : ready_aliases) {
                max_k      = std::max(max_k, alias.groups * alias.k);
                max_groups = std::max(max_groups, alias.groups);
                std::string k = alias.key;
                entries.emplace(std::move(k), std::move(alias));
            }
            return true;
        }

        const uint64_t total_w_alloc = detail::align_up_256(cur_w_off);
        const uint64_t total_s_alloc = detail::align_up_256(cur_s_off);
        const uint64_t total_alloc   = detail::align_up_256(total_w_alloc + total_s_alloc);
        ::ge::HbmAlloc slab{};
        if (total_alloc > 0ULL) {
            slab = dev.alloc_hbm(total_alloc, err);
            if (!slab.valid()) {
                return false;
            }
        }
        const uint64_t slab_w_base = slab.valid() ? slab.dev_va : 0ULL;
        const uint64_t slab_s_base = slab.valid() ? (slab.dev_va + total_w_alloc) : 0ULL;

        ::ge::HbmAlloc tmp_slab{};
        if (max_tmp_bytes > 0ULL) {
            tmp_slab = dev.alloc_hbm(detail::align_up_256(max_tmp_bytes), err);
            if (!tmp_slab.valid()) {
                if (slab.valid() && dev.is_open()) dev.free_hbm(slab);
                return false;
            }
        }

        std::vector<::ge::ChainOpSpec> oop_ops;
        size_t inplace_count = 0u;
        for (const PlannedAttnOa& pa : planned) {
            if (pa.in_place) {
                const uint64_t tmp_w_va = tmp_slab.dev_va;
                const uint64_t tmp_s_va = tmp_slab.dev_va + pa.w_aligned;
                const ::ge::TpcLaunchParams lp = build_bf16_to_f8_row_launch(
                    row_va, row_hash, row_small_vlm, pa.in_bf16_va, tmp_w_va, tmp_s_va, tmp_s_va,
                    pa.k, pa.groups * pa.n);
                if (!dev.launch_tpc_sync(lp, nullptr, err) ||
                    !copy_hbm_via_host_scratch(dev, pa.in_bf16_va, tmp_w_va, pa.w_aligned + pa.s_raw, err)) {
                    if (tmp_slab.valid() && dev.is_open()) dev.free_hbm(tmp_slab);
                    if (slab.valid() && dev.is_open()) dev.free_hbm(slab);
                    return false;
                }
                ++inplace_count;
            } else {
                const uint64_t w_va = slab_w_base + pa.weight_off;
                const uint64_t s_va = slab_s_base + pa.scale_off;
                ::ge::ChainOpSpec cop{};
                cop.engine_group = ::ge::kScalGroupTpc;
                cop.wait_before  = ::ge::ChainBarrierMode::kNone;
                if (!oop_ops.empty()) {
                    cop.flags = static_cast<uint8_t>(cop.flags | ::ge::kChainOpSameGroupAsPrev);
                }
                cop.tpc = build_bf16_to_f8_row_launch(row_va, row_hash, row_small_vlm,
                                                      pa.in_bf16_va, w_va, s_va, s_va,
                                                      pa.k, pa.groups * pa.n);
                oop_ops.push_back(std::move(cop));
            }
        }
        if (tmp_slab.valid() && dev.is_open()) {
            dev.free_hbm(tmp_slab);
            tmp_slab = ::ge::HbmAlloc{};
        }

        if (!oop_ops.empty()) {
            ::ge::ChainBuildOptions boot_opts{};
            boot_opts.in_chain_sob_reset           = true;
            boot_opts.enable_qman_delta_compaction = false;
            boot_opts.enable_qman_compaction       = true;

            bool exec_ok = false;
            if (dev.has_qman_chain_sync()) {
                std::string cerr;
                exec_ok = dev.launch_temp_chain_sync(oop_ops, boot_opts, &cerr, 15000.0);
                if (!exec_ok && dev.poisoned()) {
                    if (err != nullptr) *err = "dense_fp8 attn_o_a_proj: boot chain poisoned device: " + cerr;
                    if (slab.valid() && dev.is_open()) dev.free_hbm(slab);
                    return false;
                }
            }
            if (!exec_ok) {
                for (const auto& op : oop_ops) {
                    if (!dev.launch_tpc_sync(op.tpc, nullptr, err)) {
                        if (slab.valid() && dev.is_open()) dev.free_hbm(slab);
                        return false;
                    }
                }
            }
        }

        if (slab.valid()) {
            extra_weight_scale_allocs.push_back(slab);
        }
        std::vector<WeightEntry> new_entries;
        new_entries.reserve(planned.size() + pending_aliases.size() + ready_aliases.size());
        for (const PlannedAttnOa& pa : planned) {
            WeightEntry e{};
            e.key          = pa.key;
            e.weight_f8_va = pa.in_place ? pa.in_bf16_va : (slab_w_base + pa.weight_off);
            e.c_scale_va   = pa.in_place ? (pa.in_bf16_va + pa.w_aligned) : (slab_s_base + pa.scale_off);
            e.n            = pa.n;
            e.k            = pa.k;
            e.groups       = pa.groups;
            e.in_place     = pa.in_place;
            e.multi_k      = false;
            seen_in_w_vas.insert(pa.in_bf16_va);
            if (pa.in_place) {
                inplace_by_orig_va[pa.in_bf16_va] =
                    InPlaceRecord{e.weight_f8_va, e.c_scale_va, e.n, e.k, e.groups};
            }
            max_k          = std::max(max_k, pa.groups * pa.k);
            max_groups     = std::max(max_groups, pa.groups);
            new_entries.push_back(std::move(e));
        }
        for (const PendingOaAlias& pa : pending_aliases) {
            const WeightEntry& base_e = new_entries[pa.planned_idx];
            WeightEntry alias{};
            alias.key          = pa.key;
            alias.weight_f8_va = base_e.weight_f8_va;
            alias.c_scale_va   = base_e.c_scale_va;
            alias.n            = pa.n;
            alias.k            = pa.k;
            alias.groups       = pa.groups;
            alias.in_place     = true;
            alias.multi_k      = false;
            max_k              = std::max(max_k, pa.groups * pa.k);
            max_groups         = std::max(max_groups, pa.groups);
            new_entries.push_back(std::move(alias));
        }
        for (auto& alias : ready_aliases) {
            max_k      = std::max(max_k, alias.groups * alias.k);
            max_groups = std::max(max_groups, alias.groups);
            new_entries.push_back(std::move(alias));
        }
        entries.reserve(entries.size() + new_entries.size());
        for (auto& e : new_entries) {
            std::string k = e.key;
            entries.emplace(std::move(k), std::move(e));
        }
        bf16_equivalent_bytes    += bf16_bytes;
        fp8_weight_logical_bytes += fp8_logical;
        fp8_weight_alloc_bytes   += total_w_alloc;
        scale_alloc_bytes        += total_s_alloc;
        num_gemms                += planned.size();
        num_single_k_gemms       += planned.size();
        num_in_place_gemms       += inplace_count;
        num_boot_launches        += planned.size();

        if (rank == 0u) {
            const double ms = std::chrono::duration<double, std::milli>(
                                  std::chrono::steady_clock::now() - t0)
                                  .count();
            constexpr double kMiB = double(1ULL << 20u);
            std::fprintf(stderr,
                         "[INFO] dsv41 dense_fp8 attn_o_a_proj: converted %zu BF16 BGEMMs (%zu in-place, %ug x [%u, %u]) -> "
                         "FP8_143 %.1f MiB new alloc (%.1f MiB logical) + c_scale %.2f MiB (cuts weight reads %.1f -> %.1f MiB/step, init=%.1f ms)\n",
                         planned.size(), inplace_count, planned.front().groups, planned.front().n, planned.front().k,
                         static_cast<double>(total_w_alloc) / kMiB,
                         static_cast<double>(fp8_logical) / kMiB,
                         static_cast<double>(total_s_alloc) / kMiB,
                         static_cast<double>(bf16_bytes) / kMiB,
                         static_cast<double>(fp8_logical) / kMiB, ms);
        }
        return true;
    }

    // Boot-time conversion of all Fp8Block32 dense op families across `driver.graph()` (and, when
    // `BANZ_DSV41_DENSE_FP8_MTP != 0` and MTP weights are uploaded in `addrs.sources`, also the
    // DSpark/MTP stage projections `L40..L42` and `L40.mtp_main_proj`), plus BF16 `attn_o_a_proj`
    // when `BANZ_DSV41_DENSE_FP8_ATTN_OA != 0`.
    bool init(::ge::DirectScalCard& dev,
              RankDriver& driver,
              const WeightAddrs& addrs,
              const std::string& elfs_dir,
              uint32_t rank,
              std::string* err = nullptr,
              bool in_place_single_piece = dense_fp8_inplace_on()) {
        if (ready && epoch == dev.kernel_epoch()) return true;

        clear_weights_and_chains(dev);
        if (!ensure_kernels(dev, driver, elfs_dir, err)) {
            return false;
        }

        std::vector<GemmSource> srcs = collect_graph_dense_sources(driver.graph());
        if (dense_fp8_mtp_on() && driver.graph().options().dspark_graph == ::ge::DsparkGraph::Backbone) {
            std::vector<GemmSource> mtp_srcs = collect_mtp_sources_from_backbone(driver.graph(), addrs.sources);
            srcs.insert(srcs.end(), std::make_move_iterator(mtp_srcs.begin()),
                        std::make_move_iterator(mtp_srcs.end()));
        }

        if (!convert_sources_impl(dev, srcs, addrs.sources, rank, /*is_extra=*/false, err, in_place_single_piece)) {
            clear_weights_and_chains(dev);
            return false;
        }
        if (!convert_bf16_attn_oa_impl(dev, driver.graph(), addrs.op_weight_vas, rank, err)) {
            clear_weights_and_chains(dev);
            return false;
        }

        epoch = dev.kernel_epoch();
        ready = true;
        return true;
    }

    // Converts any unconverted Fp8Block32 dense `GemmSource` in an extra graph (`MtpDraft` `L40..L42`
    // or `MtpCommit` `L40.mtp_main_proj` + `L40..L42.mla_qkv_a_proj`) into native `FP8_143` weights.
    // Deduplicates strictly by op key AND by `orig_va` so shared weights across graphs are never
    // double-converted in-place; updates `max_k` automatically.
    bool init_extra_graph(::ge::DirectScalCard& dev,
                          const ::ge::LayerGraph& graph,
                          const std::unordered_map<std::string, uint64_t>& sources,
                          uint32_t rank = 0u,
                          std::string* err = nullptr,
                          bool in_place_single_piece = dense_fp8_inplace_on()) {
        if (!ready || !kernels_ready) {
            if (err != nullptr) *err = "dense_fp8: init_extra_graph called before init";
            return false;
        }
        if (graph.options().dspark_graph != ::ge::DsparkGraph::Backbone && !dense_fp8_mtp_on()) {
            return true;
        }
        const std::vector<GemmSource> srcs = collect_graph_dense_sources(graph);
        return convert_sources_impl(dev, srcs, sources, rank, /*is_extra=*/true, err, in_place_single_piece);
    }

    bool init_extra_graph(::ge::DirectScalCard& dev,
                          const ::ge::LayerGraph& graph,
                          const WeightAddrs& addrs,
                          uint32_t rank = 0u,
                          std::string* err = nullptr,
                          bool in_place_single_piece = dense_fp8_inplace_on()) {
        if (!init_extra_graph(dev, graph, addrs.sources, rank, err, in_place_single_piece)) {
            return false;
        }
        if (graph.options().dspark_graph != ::ge::DsparkGraph::Backbone && !dense_fp8_mtp_on()) {
            return true;
        }
        return convert_bf16_attn_oa_impl(dev, graph, addrs.op_weight_vas, rank, err);
    }

    // Lookup or compile per-bucket `FP8_143 -> BF16` MME template (`fp8_bias_a = fp8_bias_b = 7`,
    // `mem_b = HBM`). Supports both standard `batch == 1` GEMMs (with optional half-N Dual-MME split)
    // and grouped `batch > 1` interleaved BGEMMs (`attn_o_a_proj`, cooperative 4-core).
    const DualMmeTemplates* get_or_compile_template(uint32_t m,
                                                    uint32_t k,
                                                    uint32_t n,
                                                    ::ge::MmeMemorySpace mem_a = ::ge::MmeMemorySpace::HBM,
                                                    bool allow_dual_mme = dual_mme_on(),
                                                    std::string* err = nullptr,
                                                    uint32_t batch = 1u,
                                                    bool batch_interleaved = false) {
        if (m == 0u || k == 0u || n == 0u) {
            if (err != nullptr) *err = "dense_fp8: zero MME shape dimension";
            return nullptr;
        }
        const uint32_t eff_batch = std::max<uint32_t>(1u, batch);
        const bool eff_inter     = (eff_batch > 1u && m > 1u) ? batch_interleaved : false;
        const bool use_dual_mme  = (eff_batch == 1u) && allow_dual_mme && (m >= kDenseFp8DualMmeMinRows);
        const MmeKey mk{m, k, n, eff_batch, static_cast<uint8_t>(mem_a),
                        static_cast<uint8_t>(use_dual_mme ? 1u : 0u),
                        static_cast<uint8_t>(eff_inter ? 1u : 0u)};
        if (const auto it = mme_templates.find(mk); it != mme_templates.end()) {
            return &it->second;
        }

        ::ge::MmeShapeKey base{};
        base.m                 = m;
        base.k                 = k;
        base.n                 = n;
        base.batch             = eff_batch;
        base.dtype             = ::ge::MmeDType::FP8_143;
        base.out_dtype         = ::ge::MmeDType::BF16;
        base.trans_a           = 0u;
        base.trans_b           = 1u;
        base.batch_interleaved = eff_inter;

        auto coop_opt = compile_dense_fp8_mme_template(base, /*single_engine_independent=*/false, mem_a, err);
        if (!coop_opt.has_value()) {
            return nullptr;
        }

        DualMmeTemplates out{};
        out.coop = std::move(*coop_opt);

        if (use_dual_mme && (n % 1024u) == 0u) {
            ::ge::MmeShapeKey half_key = base;
            half_key.n = n / 2u;
            if (m > 1u) {
                half_key.c_row_stride = n;
            }
            if (dual_mme_shape_eligible(half_key)) {
                std::string derr;
                auto dual_opt = compile_dense_fp8_mme_template(half_key, /*single_engine_independent=*/true,
                                                               mem_a, &derr);
                if (dual_opt.has_value() &&
                    split_dual_mme_template(*dual_opt, out.dual_e0, out.dual_e1)) {
                    out.has_dual_split = true;
                }
            }
        }

        auto [ins_it, ok] = mme_templates.emplace(mk, std::move(out));
        (void)ok;
        return &ins_it->second;
    }

    // Pre-compile all unique `(k, n, groups)` dense FP8 MME templates for padded row bucket `rows`.
    bool precompile_bucket(uint32_t rows,
                           ::ge::MmeMemorySpace mem_a = ::ge::MmeMemorySpace::HBM,
                           bool allow_dual_mme = dual_mme_on(),
                           std::string* err = nullptr) {
        if (!ready) {
            if (err != nullptr) *err = "dense_fp8: precompile_bucket called before init";
            return false;
        }
        std::unordered_set<uint64_t> seen_kng;
        for (const auto& [key, e] : entries) {
            (void)key;
            const uint32_t g   = std::max<uint32_t>(1u, e.groups);
            const uint64_t kng = (uint64_t(e.k) << 32u) ^ (uint64_t(e.n) << 8u) ^ uint64_t(g);
            if (!seen_kng.insert(kng).second) continue;
            if (get_or_compile_template(rows, e.k, e.n, mem_a, allow_dual_mme, err,
                                        g, /*batch_interleaved=*/(g > 1u && rows > 1u)) == nullptr) {
                return false;
            }
        }
        return true;
    }

    // 3-op dispatch builder:
    //   1. `banz_dsv4_bf16_to_f8_row.o` Mode 0: dynamic per-row BF16 `[M, G, K]` -> `FP8_143 [M, G, K]` + `row_scale`
    //      (skipped when `args.skip_input_quant` is true so fused producers can emit FP8+scale directly)
    //   2. Native `FP8_143 -> BF16` MME (`fp8_bias_a = fp8_bias_b = 7`, cooperative 4-core or Dual-MME split)
    //   3. `banz_dsv4_bf16_to_f8_row.o` Mode 1: in-place post-MME `(mme_out * c_scale) * row_scale`
    //      (skipped when `args.skip_post_rescale` is true, e.g. fused into `rope_tail_bf16` or `moe_combine_shared`)
    bool append_gemm_ops(const WeightEntry& entry,
                         const DispatchArgs& args,
                         std::vector<::ge::ChainOpSpec>& out,
                         std::string* err = nullptr) {
        if (!ready || !kernels_ready) {
            if (err != nullptr) *err = "dense_fp8: cache not initialized";
            return false;
        }
        if (args.rows == 0u || args.a_bf16_va == 0ULL || args.c_bf16_va == 0ULL) {
            if (err != nullptr) *err = "dense_fp8: invalid dispatch args for " + entry.key;
            return false;
        }

        const uint32_t groups          = std::max<uint32_t>(1u, entry.groups);
        const bool     grouped         = (groups > 1u);
        const uint32_t rs_group_stride = grouped ? align_up_64_u32(args.rows) : args.rows;

        uint64_t a_f8_va      = args.a_f8_va;
        uint64_t row_scale_va = args.row_scale_va;
        if (a_f8_va == 0ULL) {
            const uint64_t need_a = uint64_t(args.rows) * uint64_t(groups) * uint64_t(entry.k);
            if (!scratch_alloc.valid() || scratch_a_f8_bytes < need_a) {
                if (err != nullptr) {
                    *err = "dense_fp8: scratch a_f8 buffer not allocated or too small for " + entry.key +
                           " (call ensure_scratch or pass caller scratch VAs)";
                }
                return false;
            }
            a_f8_va = scratch_a_f8_va;
        }
        if (row_scale_va == 0ULL) {
            const uint64_t need_s = uint64_t(groups) * uint64_t(rs_group_stride) * sizeof(float);
            if (!scratch_alloc.valid() || scratch_scale_bytes < need_s) {
                if (err != nullptr) {
                    *err = "dense_fp8: scratch row_scale buffer not allocated or too small for " + entry.key +
                           " (call ensure_scratch or pass caller scratch VAs)";
                }
                return false;
            }
            row_scale_va = scratch_row_scale_va;
        }

        const bool use_dual_mme = (!grouped) && args.allow_dual_mme && (args.rows >= kDenseFp8DualMmeMinRows);
        const DualMmeTemplates* tmpls = get_or_compile_template(
            args.rows, entry.k, entry.n, args.mem_a, use_dual_mme, err,
            groups, /*batch_interleaved=*/(grouped && args.rows > 1u));
        if (tmpls == nullptr) {
            return false;
        }

        if (!args.skip_input_quant) {
            ::ge::ChainOpSpec qop{};
            qop.engine_group = ::ge::kScalGroupTpc;
            qop.wait_before  = args.entry_wait;
            qop.signal_after = true;
            qop.tpc          = grouped
                                   ? build_bf16_to_f8_row_grouped_launch(row_va, row_hash, row_small_vlm,
                                                                         args.a_bf16_va, a_f8_va, row_scale_va,
                                                                         entry.c_scale_va, entry.k, args.rows, groups)
                                   : build_bf16_to_f8_row_launch(row_va, row_hash, row_small_vlm,
                                                                 args.a_bf16_va, a_f8_va, row_scale_va,
                                                                 entry.c_scale_va, entry.k, args.rows);
            out.push_back(std::move(qop));
        }

        const ::ge::ChainBarrierMode mme_wait =
            args.skip_input_quant ? args.entry_wait : ::ge::ChainBarrierMode::kWaitTpc;

        const uint64_t a_bytes = uint64_t(args.rows) * uint64_t(groups) * uint64_t(entry.k);
        const uint64_t b_bytes = uint64_t(groups) * uint64_t(entry.n) * uint64_t(entry.k);
        const uint64_t c_bytes = uint64_t(args.rows) * uint64_t(groups) * uint64_t(entry.n) * sizeof(uint16_t);
        auto stamp_mme_b2b = [](::ge::ChainOpSpec& op,
                                uint64_t a_lo, uint64_t a_sz,
                                uint64_t b_lo, uint64_t b_sz,
                                uint64_t c_lo, uint64_t c_sz) noexcept {
            if (a_sz == 0ULL || b_sz == 0ULL || c_sz == 0ULL) return;
            op.mme_b2b_reads[0]        = {a_lo, a_lo + a_sz};
            op.mme_b2b_reads[1]        = {b_lo, b_lo + b_sz};
            op.mme_b2b_read_count      = 2u;
            op.mme_b2b_writes[0]       = {c_lo, c_lo + c_sz};
            op.mme_b2b_write_count     = 1u;
            op.mme_b2b_footprint_valid = true;
        };

        if (use_dual_mme && tmpls->has_dual_split) {
            const uint32_t half_n     = entry.n / 2u;
            const uint64_t b_half_off = uint64_t(half_n) * uint64_t(entry.k);
            const uint64_t c_half_off = uint64_t(half_n) * sizeof(uint16_t);

            ::ge::ChainOpSpec m0{};
            m0.engine_group = ::ge::kScalGroupMme;
            m0.wait_before  = mme_wait;
            m0.signal_after = true;
            m0.mme_tmpl     = &tmpls->dual_e0;
            m0.mme_addr_a   = a_f8_va;
            m0.mme_addr_b   = entry.weight_f8_va;
            m0.mme_addr_c   = args.c_bf16_va;
            stamp_mme_b2b(m0, a_f8_va, a_bytes,
                          entry.weight_f8_va, b_half_off,
                          args.c_bf16_va, (args.rows == 1u) ? c_half_off : c_bytes);
            out.push_back(std::move(m0));

            ::ge::ChainOpSpec m1{};
            m1.engine_group = ::ge::kScalGroupMme;
            m1.wait_before  = mme_wait;
            m1.signal_after = true;
            m1.flags        = static_cast<uint8_t>(m1.flags | ::ge::kChainOpSameGroupAsPrev);
            m1.mme_tmpl     = &tmpls->dual_e1;
            m1.mme_addr_a   = a_f8_va;
            m1.mme_addr_b   = entry.weight_f8_va + b_half_off;
            m1.mme_addr_c   = args.c_bf16_va + c_half_off;
            stamp_mme_b2b(m1, a_f8_va, a_bytes,
                          entry.weight_f8_va + b_half_off, b_bytes - b_half_off,
                          args.c_bf16_va + c_half_off, c_bytes - c_half_off);
            out.push_back(std::move(m1));
        } else {
            ::ge::ChainOpSpec mop{};
            mop.engine_group = ::ge::kScalGroupMme;
            mop.wait_before  = mme_wait;
            mop.signal_after = true;
            mop.mme_tmpl     = &tmpls->coop;
            mop.mme_addr_a   = a_f8_va;
            mop.mme_addr_b   = entry.weight_f8_va;
            mop.mme_addr_c   = args.c_bf16_va;
            stamp_mme_b2b(mop, a_f8_va, a_bytes,
                          entry.weight_f8_va, b_bytes,
                          args.c_bf16_va, c_bytes);
            out.push_back(std::move(mop));
        }

        if (!args.skip_post_rescale) {
            ::ge::ChainOpSpec rop{};
            rop.engine_group = ::ge::kScalGroupTpc;
            rop.wait_before  = ::ge::ChainBarrierMode::kWaitMme;
            rop.signal_after = true;
            rop.tpc          = grouped
                                   ? build_f8_post_mme_rescale_grouped_launch(row_va, row_hash, row_small_vlm,
                                                                              args.c_bf16_va, args.c_bf16_va,
                                                                              row_scale_va, entry.c_scale_va,
                                                                              entry.n, args.rows, groups)
                                   : build_f8_post_mme_rescale_launch(row_va, row_hash, row_small_vlm,
                                                                      args.c_bf16_va, args.c_bf16_va,
                                                                      row_scale_va, entry.c_scale_va,
                                                                      entry.n, args.rows, /*f32_in=*/false);
            out.push_back(std::move(rop));
        }
        return true;
    }

    std::optional<std::vector<::ge::ChainOpSpec>> build_gemm_ops(int32_t layer_idx,
                                                                 std::string_view op_name,
                                                                 const DispatchArgs& args,
                                                                 std::string* err = nullptr) {
        const WeightEntry* entry = find(layer_idx, op_name);
        if (entry == nullptr) {
            if (err != nullptr) *err = "dense_fp8: missing weight entry " + dense_fp8_op_key(layer_idx, op_name);
            return std::nullopt;
        }
        std::vector<::ge::ChainOpSpec> ops;
        ops.reserve(4u);
        if (!append_gemm_ops(*entry, args, ops, err)) {
            return std::nullopt;
        }
        return ops;
    }

    static bool should_inline_expand(uint32_t rows) noexcept {
        return ::banz::dsv41::should_inline_expand(rows);
    }

    // Inline chain-fusion helper for StepExecutor (`StepOpHooks::expand_fn`): appends the
    // 3-op dense FP8 sequence (quant TPC -> FP8_143 MME -> rescale TPC) directly into the
    // enclosing `PreparedChain` segment with zero extra outer ALLOC_BARRIER_V2 round-trips.
    //
    // Multiple dense FP8 ops inside the same segment safely share `scratch_a_f8_va` /
    // `scratch_row_scale_va`: op N+1's quant TPC waits (`kWaitTpc`) on op N's rescale TPC,
    // which itself waited (`kWaitMme`) on op N's MME, guaranteeing zero RAW/WAR hazard.
    bool expand_op_into_chain(::ge::DirectScalCard& dev,
                              int32_t layer_idx,
                              std::string_view op_name,
                              const DispatchArgs& args,
                              uint8_t prev_group,
                              std::vector<::ge::ChainOpSpec>& out_ops,
                              uint64_t& seg_sig,
                              uint8_t& out_last_group,
                              std::string* err = nullptr) {
        if (!ready || !kernels_ready) {
            if (err != nullptr) *err = "dense_fp8: cache not initialized";
            return false;
        }
        const WeightEntry* entry = find(layer_idx, op_name);
        if (entry == nullptr) {
            if (err != nullptr) *err = "dense_fp8: missing weight entry " + dense_fp8_op_key(layer_idx, op_name);
            return false;
        }
        if ((args.a_f8_va == 0ULL || args.row_scale_va == 0ULL) &&
            !ensure_scratch(dev, args.rows, std::max(max_k, std::max<uint32_t>(1u, entry->groups) * entry->k), err)) {
            return false;
        }

        ::ge::ChainBarrierMode entry_wait = ::ge::ChainBarrierMode::kNone;
        if (prev_group == ::ge::kScalGroupTpc) {
            entry_wait = ::ge::ChainBarrierMode::kWaitTpc;
        } else if (prev_group == ::ge::kScalGroupMme) {
            entry_wait = ::ge::ChainBarrierMode::kWaitMme;
        } else if (prev_group != 0xFFu) {
            entry_wait = ::ge::ChainBarrierMode::kWaitAll;
        }

        const bool effective_dual = args.allow_dual_mme && (args.rows >= kDenseFp8DualMmeMinRows);
        DispatchArgs args_with_wait   = args;
        args_with_wait.entry_wait     = entry_wait;
        args_with_wait.allow_dual_mme = effective_dual;

        const size_t prev_ops = out_ops.size();
        if (!append_gemm_ops(*entry, args_with_wait, out_ops, err)) {
            out_ops.resize(prev_ops);
            return false;
        }

        const uint64_t eff_a_f8_va      = (args.a_f8_va != 0ULL) ? args.a_f8_va : scratch_a_f8_va;
        const uint64_t eff_row_scale_va = (args.row_scale_va != 0ULL) ? args.row_scale_va : scratch_row_scale_va;

        auto mix_sig = [&](uint64_t v) noexcept {
            seg_sig ^= v;
            seg_sig *= 1099511628211ULL;
        };
        mix_sig(0xDF8C4A19E001ULL);
        mix_sig(static_cast<uint64_t>(static_cast<uint32_t>(layer_idx)));
        mix_sig(static_cast<uint64_t>(op_name.size()));
        for (char c : op_name) {
            mix_sig(static_cast<uint8_t>(c));
        }
        mix_sig(static_cast<uint64_t>(args.rows));
        mix_sig(args.a_bf16_va);
        mix_sig(entry->weight_f8_va);
        mix_sig(entry->c_scale_va);
        mix_sig(args.c_bf16_va);
        mix_sig(eff_a_f8_va);
        mix_sig(eff_row_scale_va);
        mix_sig(row_hash);
        mix_sig(static_cast<uint64_t>(effective_dual ? 1u : 0u) |
                (static_cast<uint64_t>(args.skip_input_quant ? 1u : 0u) << 1u) |
                (static_cast<uint64_t>(args.skip_post_rescale ? 1u : 0u) << 2u) |
                (static_cast<uint64_t>(static_cast<uint8_t>(args.mem_a)) << 8u) |
                (static_cast<uint64_t>(static_cast<uint8_t>(entry_wait)) << 16u));

        out_last_group = args.skip_post_rescale ? ::ge::kScalGroupMme : ::ge::kScalGroupTpc;
        return true;
    }

    // Prepare (or retrieve cached) 2/3-op PreparedChain for one dense GEMM in a step plan/arena.
    const ::ge::PreparedChain* prepare_op_chain(::ge::DirectScalCard& dev,
                                                uint64_t plan_key,
                                                int32_t layer_idx,
                                                std::string_view op_name,
                                                const DispatchArgs& args,
                                                std::string* err = nullptr) {
        uint64_t args_sig = 14695981039346656037ULL;
        auto mix_a = [&](uint64_t v) noexcept {
            args_sig ^= v;
            args_sig *= 1099511628211ULL;
        };
        mix_a(static_cast<uint64_t>(args.rows));
        mix_a(args.a_bf16_va);
        mix_a(args.c_bf16_va);
        mix_a(args.a_f8_va);
        mix_a(args.row_scale_va);
        mix_a(static_cast<uint64_t>(args.skip_input_quant ? 1u : 0u) |
              (static_cast<uint64_t>(args.allow_dual_mme ? 1u : 0u) << 1u) |
              (static_cast<uint64_t>(args.skip_post_rescale ? 1u : 0u) << 2u) |
              (static_cast<uint64_t>(static_cast<uint8_t>(args.mem_a)) << 8u));

        const OpChainKey ck{plan_key, layer_idx, std::string(op_name), args_sig};
        if (const auto it = op_chains.find(ck); it != op_chains.end()) {
            if (it->second.valid() && it->second.kernel_epoch == dev.kernel_epoch()) {
                return &it->second;
            }
            if (it->second.valid() && dev.is_open()) {
                dev.free_prepared_chain(it->second);
            }
            op_chains.erase(it);
        }

        const WeightEntry* entry = find(layer_idx, op_name);
        if (entry == nullptr) {
            if (err != nullptr) *err = "dense_fp8: missing weight entry " + dense_fp8_op_key(layer_idx, op_name);
            return nullptr;
        }
        if ((args.a_f8_va == 0ULL || args.row_scale_va == 0ULL) &&
            !ensure_scratch(dev, args.rows, std::max(max_k, std::max<uint32_t>(1u, entry->groups) * entry->k), err)) {
            return nullptr;
        }

        std::vector<::ge::ChainOpSpec> ops;
        ops.reserve(4u);
        if (!append_gemm_ops(*entry, args, ops, err)) {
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

    // Execute one dense FP8 GEMM via its cached PreparedChain (async on force-ordered compute0 or sync).
    bool run_op(::ge::DirectScalCard& dev,
                uint64_t plan_key,
                int32_t layer_idx,
                std::string_view op_name,
                const DispatchArgs& args,
                std::string* err = nullptr,
                bool async_launch = true) {
        const ::ge::PreparedChain* ch = prepare_op_chain(dev, plan_key, layer_idx, op_name, args, err);
        if (ch == nullptr) return false;
        if (async_launch && dev.has_async_chain()) {
            return dev.launch_chain_async(*ch, err);
        }
        return dev.launch_chain_sync(*ch, nullptr, err, 10000.0);
    }

    // Static eligibility helper for `shared_mid_fused` / `vmoe` glue: returns true iff `layer_idx`
    // in a Backbone graph has `dsv4_shared_down` whose sole output reader is `moe_combine_shared`
    // (mode 1) and `banz_dsv4_moe_combine_f32` is loaded in `d.registry()`.
    static bool can_fuse_shdown_combine(RankDriver& d, int32_t layer_idx) noexcept {
        if (!dense_fp8_fuse_shdown_combine_on()) return false;
        if (d.traces_batch_diff()) return false;
        if (d.graph().options().dspark_graph != ::ge::DsparkGraph::Backbone) return false;
        if (layer_idx < 0) return false;
        const ::ge::TpcKernelSlot* cslot = d.registry().find("banz_dsv4_moe_combine_f32");
        if (cslot == nullptr || !cslot->loaded || cslot->hbm_va == 0ULL) return false;
        const auto& ops   = d.trace().ops;
        const auto& aplan = d.activation_plan();
        if (ops.empty() || aplan.records.size() != ops.size()) return false;
        for (size_t i = 0u; i < ops.size(); ++i) {
            const OpDispatchRecord& rec = ops[i];
            if (rec.layer_idx != layer_idx || rec.op_kind != StepOpKind::MME || rec.rmw_fused ||
                rec.op_name != "dsv4_shared_down") {
                continue;
            }
            int32_t c_buf = -1;
            for (const act::ParamBinding& pb : aplan.records[i].params) {
                if (pb.param == "C" && (pb.role == act::Role::Out || pb.role == act::Role::InOut)) {
                    c_buf = static_cast<int32_t>(pb.buffer);
                    break;
                }
            }
            if (c_buf < 0) return false;
            const uint32_t bu = static_cast<uint32_t>(c_buf);
            size_t reader_cnt = 0u;
            size_t combine_pos = ops.size();
            for (size_t k = i + 1u; k < aplan.records.size(); ++k) {
                bool is_read = false, is_write = false;
                for (const act::ParamBinding& pb : aplan.records[k].params) {
                    if (pb.role == act::Role::Weight || pb.role == act::Role::External ||
                        pb.role == act::Role::StepIn) {
                        continue;
                    }
                    if (pb.buffer != bu) continue;
                    if (pb.role == act::Role::In) is_read = true;
                    else if (pb.role == act::Role::InOut) { is_read = true; is_write = true; }
                    else if (pb.role == act::Role::Out) is_write = true;
                }
                if (is_read) {
                    ++reader_cnt;
                    combine_pos = k;
                }
                if (is_write) break;
            }
            return reader_cnt == 1u && combine_pos < ops.size() &&
                   ops[combine_pos].op_kind == StepOpKind::TPC &&
                   ops[combine_pos].layer_idx == layer_idx &&
                   ops[combine_pos].op_name == "moe_combine_shared";
        }
        return false;
    }

    // Plans zero-allocation `skip_input_quant` and `skip_post_rescale` fusions for one
    // `(driver, arena, bind_key, rows)` Backbone step:
    //   - Path (a): `attn_oa_act_quant` -> dual-plane `fp8_fake_quant_b32_bf16` (`scale_fmt=24`,
    //     or `banz_dsv4_bf16_to_f8_row` Mode 3 fallback) -> skips input quant on `attn_o_b_proj` (-40).
    //   - Path (a2): `attn_o_rope_inverse` + `attn_o_act_quant` -> `banz_dsv4_kv_prep_fused_bf16`
    //     Mode 3 (direct per-(row, group) native `FP8_143` + `FP32 row_scale`) -> skips input quant
    //     on `attn_o_a_proj` (-40 launches & barriers, -2.56 GiB HBM on b=2048).
    //   - Path (b1): `mhc_pre_attn_collapse/banz_dsv4_hc_norm_q32_bf16` (when not claimed by
    //     `mhc_pre_fused`) -> `flags | 8` (and elides dead BF16 `attn_in` store when unread)
    //     -> skips input quant on `mla_qkv_a_proj` (-40).
    //   - Path (b2): `mhc_pre_ffn_collapse/banz_dsv4_hc_norm_q32_bf16` (fail-closed: activates only
    //     when every `ffn_in_q8` reader is an unclaimed dense FP8 MME so BF16 MoE readers stay intact)
    //     -> `flags | 8` into dedicated `scratch_ffn_*` -> skips input quant on `dsv4_shared_up`.
    //   - Path (c): `mla_q_norm` -> `flags = 8` (into dedicated `scratch_qb_*` when Fusion 1 is active)
    //     -> skips input quant on `mla_q_b_proj` + `idx_wq_b` (-48).
    //   - Path (d): `mla_q_b_proj` -> `attn_causal_paged/rope_tail_bf16` or
    //     `attn_mla_dsa_sparse/rope_tail_bf16` (`grouped | 2`) -> skips `mla_q_b_proj` post-MME
    //     rescale (-40 launches, -40 barriers, -1.28 GiB HBM on b=2048).
    //   - Path (e): `dsv4_shared_down` -> `moe_combine_shared` (`mode |= 32`, reusing T0/T1 as
    //     `sh_row_scale` / `sh_col_scale`) -> skips `dsv4_shared_down` post-MME rescale (-40 launches,
    //     -40 barriers, -800 MiB HBM on b=2048 / -38.4 MiB on b=96).
    //     `direct_rx_combine_mode`:
    //       -1 = auto fail-closed (disables Path (e) if TP4 Direct-RX may intercept `moe_combine_shared`)
    //        0 = explicit non-Direct-RX (installs `mode 33` inline in-chain)
    //        1 = explicit Direct-RX (populates `shdown_combines` so session Direct-RX patches `mode 49`)
    //     `external_shdown_rs_va`: non-zero when `shared_mid_fused` owns `dsv4_shared_down` and omits
    //     its post-MME rescale, supplying its dedicated `out_row_scale_va`.
    // Strict fail-closed validation via `d.activation_plan()` buffer liveness & VA overlap checks.
    const SkipQuantPlan* plan_skip_quant(::ge::DirectScalCard& dev,
                                         RankDriver& d,
                                         uint64_t arena,
                                         const LiveStepBuffers& bufs,
                                         uint32_t rank,
                                         bool mhc_pre_fused_active = false,
                                         int direct_rx_combine_mode = -1,
                                         uint64_t external_shdown_rs_va = 0ULL,
                                         bool external_ffn_dual_f8_ready = false,
                                         const std::unordered_map<int32_t, std::pair<uint64_t, uint64_t>>*
                                             ext_ffn_dual_f8_by_layer = nullptr,
                                         uint64_t external_shdown_out_va = 0ULL,
                                         bool disable_shdown_combine = false,
                                         bool disable_ffn_dual_f8 = false) {
        const bool do_skip_in        = dense_fp8_skip_in_quant_only_on();
        const bool do_qb_rope        = dense_fp8_fuse_qb_rope_on();
        const bool do_shdown_combine = dense_fp8_fuse_shdown_combine_on();
        const bool do_ffn_dual_f8    = !disable_ffn_dual_f8 && dense_fp8_ffn_dual_f8_on();
        if (!do_skip_in && !do_qb_rope && !do_shdown_combine) return nullptr;
        if (!ready || !kernels_ready || row_va == 0ULL) return nullptr;
        if (!dev.is_open() || !dev.has_qman_chain_sync() || !bufs.tpc_params_cb || !bufs.mme_addrs_cb) {
            return nullptr;
        }
        if (d.traces_batch_diff()) return nullptr;
        // Keep skip_input_quant & skip_post_rescale strictly on Backbone graphs; MtpCommit/MtpDraft
        // use distinct multi-stage norm/tap reuse patterns where standard dense_fp8 guarantees exact draft acceptance.
        if (d.graph().options().dspark_graph != ::ge::DsparkGraph::Backbone) return nullptr;

        const uint32_t rows = d.rows();
        if (rows == 0u) return nullptr;

        // Guarantee activation scratch slabs (`a_f8`, `qb_a_f8`, `ffn_a_f8`, `row_scale`) cover `rows`
        // before hashing scratch VAs into `pkey` or evaluating Mode 3 / qb_rope / mhc_ffn eligibility.
        (void)ensure_scratch(dev, rows, max_k, nullptr);

        const auto& ops   = d.trace().ops;
        const auto& aplan = d.activation_plan();
        if (ops.empty() || aplan.records.size() != ops.size()) return nullptr;

        uint64_t hc_norm_va        = 0ULL;
        uint64_t hc_norm_hash      = 0ULL;
        bool     hc_norm_small_vlm = false;
        if (const ::ge::TpcKernelSlot* slot = d.registry().find("banz_dsv4_hc_norm_q32_bf16");
            slot != nullptr && slot->loaded && slot->hbm_va != 0ULL) {
            hc_norm_va        = slot->hbm_va;
            hc_norm_hash      = (slot->code_hash != 0ULL) ? slot->code_hash : slot->fnv1a_hash;
            hc_norm_small_vlm = slot->image.small_vlm;
        }

        uint64_t fq_va        = 0ULL;
        uint64_t fq_hash      = 0ULL;
        bool     fq_small_vlm = false;
        if (const ::ge::TpcKernelSlot* slot = d.registry().find("fp8_fake_quant_b32_bf16");
            slot != nullptr && slot->loaded && slot->hbm_va != 0ULL) {
            fq_va        = slot->hbm_va;
            fq_hash      = (slot->code_hash != 0ULL) ? slot->code_hash : slot->fnv1a_hash;
            fq_small_vlm = slot->image.small_vlm;
        }

        uint64_t rope_va        = 0ULL;
        uint64_t rope_hash      = 0ULL;
        bool     rope_small_vlm = false;
        if (const ::ge::TpcKernelSlot* slot = d.registry().find("rope_tail_bf16");
            slot != nullptr && slot->loaded && slot->hbm_va != 0ULL) {
            rope_va        = slot->hbm_va;
            rope_hash      = (slot->code_hash != 0ULL) ? slot->code_hash : slot->fnv1a_hash;
            rope_small_vlm = slot->image.small_vlm;
        }

        uint64_t combine_va        = 0ULL;
        uint64_t combine_hash      = 0ULL;
        bool     combine_small_vlm = false;
        if (const ::ge::TpcKernelSlot* slot = d.registry().find("banz_dsv4_moe_combine_f32");
            slot != nullptr && slot->loaded && slot->hbm_va != 0ULL) {
            combine_va        = slot->hbm_va;
            combine_hash      = (slot->code_hash != 0ULL) ? slot->code_hash : slot->fnv1a_hash;
            combine_small_vlm = slot->image.small_vlm;
        }

        // Auto fail-closed check when caller has not explicitly informed us about TP4 Direct-RX ownership
        // of `moe_combine_shared` (`direct_rx_combine_mode < 0`).
        bool eff_shdown_combine   = !disable_shdown_combine && do_shdown_combine && (combine_va != 0ULL);
        bool defer_comb_direct_rx = (direct_rx_combine_mode > 0);
        if (eff_shdown_combine && direct_rx_combine_mode < 0 && d.graph().world_size() == 4u) {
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
                if (!pf_on || rows < pf_min) {
                    eff_shdown_combine = false;
                }
            }
        }

        auto mix_u64 = [](uint64_t h, uint64_t v) noexcept -> uint64_t {
            h ^= v;
            h *= 1099511628211ULL;
            return h;
        };

        uint64_t pkey = 14695981039346656037ULL;
        pkey = mix_u64(pkey, static_cast<uint64_t>(reinterpret_cast<uintptr_t>(&d)));
        pkey = mix_u64(pkey, arena);
        pkey = mix_u64(pkey, bufs.tpc_bind_key);
        pkey = mix_u64(pkey, static_cast<uint64_t>(rows));
        pkey = mix_u64(pkey, static_cast<uint64_t>(rank));
        pkey = mix_u64(pkey, (mhc_pre_fused_active ? 1ULL : 0ULL) |
                             (do_skip_in ? 2ULL : 0ULL) |
                             (do_qb_rope ? 4ULL : 0ULL) |
                             (eff_shdown_combine ? 8ULL : 0ULL) |
                             (defer_comb_direct_rx ? 16ULL : 0ULL) |
                             (external_ffn_dual_f8_ready ? 32ULL : 0ULL) |
                             (do_ffn_dual_f8 ? 64ULL : 0ULL));
        if (ext_ffn_dual_f8_by_layer != nullptr && !ext_ffn_dual_f8_by_layer->empty()) {
            uint64_t ext_sig = static_cast<uint64_t>(ext_ffn_dual_f8_by_layer->size());
            for (const auto& kv : *ext_ffn_dual_f8_by_layer) {
                ext_sig ^= mix_u64(mix_u64(static_cast<uint64_t>(kv.first), kv.second.first), kv.second.second);
            }
            pkey = mix_u64(pkey, ext_sig);
        }
        pkey = mix_u64(pkey, external_shdown_rs_va);
        pkey = mix_u64(pkey, external_shdown_out_va);
        pkey = mix_u64(pkey, disable_shdown_combine ? 1ULL : 0ULL);
        pkey = mix_u64(pkey, row_va);
        pkey = mix_u64(pkey, kvp_va);
        pkey = mix_u64(pkey, hc_norm_va);
        pkey = mix_u64(pkey, fq_va);
        pkey = mix_u64(pkey, rope_va);
        pkey = mix_u64(pkey, combine_va);
        pkey = mix_u64(pkey, scratch_a_f8_va);
        pkey = mix_u64(pkey, scratch_row_scale_va);
        pkey = mix_u64(pkey, scratch_qb_a_f8_va);
        pkey = mix_u64(pkey, scratch_qb_row_scale_va);
        pkey = mix_u64(pkey, scratch_ffn_a_f8_va);
        pkey = mix_u64(pkey, scratch_ffn_row_scale_va);
        pkey = mix_u64(pkey, scratch_shdown_row_scale_va);

        SkipQuantPlan& pi        = skip_quant_plans[pkey];
        const uint64_t cur_epoch = dev.kernel_epoch();
        if (pi.attempted && pi.epoch == cur_epoch && pi.df8_epoch == epoch) {
            return pi.usable ? &pi : nullptr;
        }

        pi           = SkipQuantPlan{};
        pi.attempted = true;
        pi.epoch     = cur_epoch;
        pi.df8_epoch = epoch;
        pi.rows      = rows;
        pi.dev       = &dev;

        uint32_t max_didx = 0u;
        for (const OpDispatchRecord& op : ops) {
            max_didx = std::max(max_didx, op.dispatch_idx);
        }
        pi.producers.resize(static_cast<size_t>(max_didx) + 1u);
        pi.consumers.resize(static_cast<size_t>(max_didx) + 1u);
        pi.shdown_combines.resize(static_cast<size_t>(max_didx) + 1u);

        auto block_va = [](const ::ge::BlockTpcTensor& t) noexcept -> uint64_t {
            return (static_cast<uint64_t>(t.base_addr_high) << 32u) | static_cast<uint64_t>(t.base_addr_low);
        };
        auto block_dt = [](const ::ge::BlockTpcTensor& t) noexcept -> ::ge::TpcTensorDataType {
            return static_cast<::ge::TpcTensorDataType>(t.tensor_config & 0xFu);
        };
        auto is_dense_2d = [](const ::ge::BlockTpcTensor& t, uint32_t d0, uint32_t d1) noexcept -> bool {
            if (t.dim_0_size != d0 || t.dim_1_size != d1) return false;
            if (t.dim_2_size > 1u || t.dim_3_size > 1u || t.dim_4_size > 1u) return false;
            if (t.dim_0_stride != 1u) return false;
            if (d1 > 1u && t.dim_1_stride != d0) return false;
            return true;
        };
        // Accepts both 2D `{d0, rows}` and 3D `{d0, 1, rows}` (the view layout bound to `fp8_fake_quant_b32_bf16`).
        auto is_dense_rows = [](const ::ge::BlockTpcTensor& t, uint32_t d0, uint32_t r) noexcept -> bool {
            if (t.dim_0_size != d0 || t.dim_0_stride != 1u) return false;
            if (t.dim_3_size > 1u || t.dim_4_size > 1u) return false;
            if (t.dim_1_size == r && t.dim_2_size <= 1u) {
                return (r <= 1u) || (t.dim_1_stride == d0);
            }
            if (t.dim_1_size == 1u && t.dim_2_size == r) {
                return (r <= 1u) || (t.dim_2_stride == d0);
            }
            return false;
        };
        auto ranges_overlap = [](uint64_t a0, uint64_t a_sz, uint64_t b0, uint64_t b_sz) noexcept -> bool {
            return (a_sz > 0ULL && b_sz > 0ULL) && (a0 < b0 + b_sz) && (b0 < a0 + a_sz);
        };
        auto tensor_span_bytes = [&](const ::ge::BlockTpcTensor& t) noexcept -> uint64_t {
            uint64_t elem_b = 4ULL;
            const auto dt = block_dt(t);
            if (dt == ::ge::kTpcDtBf16) elem_b = 2ULL;
            else if (dt == ::ge::kTpcDtFp8_143 || dt == ::ge::kTpcDtUint8) elem_b = 1ULL;
            uint64_t span = std::max<uint64_t>(1ULL, t.dim_0_size);
            if (t.dim_1_size > 1u) span += uint64_t(t.dim_1_size - 1u) * std::max<uint64_t>(1ULL, t.dim_1_stride);
            if (t.dim_2_size > 1u) span += uint64_t(t.dim_2_size - 1u) * std::max<uint64_t>(1ULL, t.dim_2_stride);
            if (t.dim_3_size > 1u) span += uint64_t(t.dim_3_size - 1u) * std::max<uint64_t>(1ULL, t.dim_3_stride);
            if (t.dim_4_size > 1u) span += uint64_t(t.dim_4_size - 1u) * std::max<uint64_t>(1ULL, t.dim_4_stride);
            return span * elem_b;
        };
        auto hash_tpc = [&](uint64_t tag, const ::ge::TpcLaunchParams& p) noexcept -> uint64_t {
            uint64_t h = mix_u64(14695981039346656037ULL, tag);
            h = mix_u64(h, p.kernel_text_hbm_va);
            h = mix_u64(h, p.code_hash);
            h = mix_u64(h, p.small_vlm ? 1ULL : 0ULL);
            for (uint32_t dim_i = 0u; dim_i < 5u; ++dim_i) {
                h = mix_u64(h, (uint64_t(p.grid_size[dim_i]) << 32u) | uint64_t(p.box_size[dim_i]));
            }
            h = mix_u64(h, static_cast<uint64_t>(p.tensors.size()));
            for (const ::ge::BlockTpcTensor& t : p.tensors) {
                h = mix_u64(h, block_va(t));
                h = mix_u64(h, static_cast<uint64_t>(t.tensor_config));
                h = mix_u64(h, (uint64_t(t.dim_0_size) << 32u) | uint64_t(t.dim_1_size));
                h = mix_u64(h, (uint64_t(t.dim_2_size) << 32u) | uint64_t(t.dim_1_stride));
                h = mix_u64(h, static_cast<uint64_t>(t.dim_2_stride));
            }
            h = mix_u64(h, static_cast<uint64_t>(p.srfs.size()));
            for (uint32_t s : p.srfs) h = mix_u64(h, static_cast<uint64_t>(s));
            return h;
        };
        auto is_claimed = [&](const OpDispatchRecord& rec) -> bool {
            if (bufs.op_hooks.skip && bufs.op_hooks.skip(rec)) return true;
            if (bufs.op_hooks.expand_pred && bufs.op_hooks.expand_pred(rec)) return true;
            if (bufs.op_hooks.replace_pred && bufs.op_hooks.replace_pred(rec)) return true;
            return false;
        };
        auto find_out_buf = [&](size_t pos, std::string_view param) noexcept -> int32_t {
            for (const act::ParamBinding& pb : aplan.records[pos].params) {
                if (pb.param == param && (pb.role == act::Role::Out || pb.role == act::Role::InOut)) {
                    return static_cast<int32_t>(pb.buffer);
                }
            }
            return -1;
        };
        auto collect_readers = [&](size_t prod_pos, int32_t buf_id, std::vector<size_t>& readers) {
            readers.clear();
            if (buf_id < 0) return;
            const uint32_t bu = static_cast<uint32_t>(buf_id);
            for (size_t k = prod_pos + 1u; k < aplan.records.size(); ++k) {
                bool is_read  = false;
                bool is_write = false;
                for (const act::ParamBinding& pb : aplan.records[k].params) {
                    if (pb.role == act::Role::Weight || pb.role == act::Role::External ||
                        pb.role == act::Role::StepIn) {
                        continue;
                    }
                    if (pb.buffer != bu) continue;
                    if (pb.role == act::Role::In) {
                        is_read = true;
                    } else if (pb.role == act::Role::InOut) {
                        is_read  = true;
                        is_write = true;
                    } else if (pb.role == act::Role::Out) {
                        is_write = true;
                    }
                }
                if (is_read) readers.push_back(k);
                if (is_write) break;
            }
        };

        auto validate_consumers = [&](const std::vector<size_t>& readers,
                                      uint64_t expected_a_va,
                                      uint32_t expected_k,
                                      uint64_t f8_region_va,
                                      uint64_t f8_region_bytes,
                                      const WeightEntry*& first_entry) -> bool {
            first_entry = nullptr;
            if (readers.empty()) return false;
            for (size_t r_idx : readers) {
                const OpDispatchRecord& crec = ops[r_idx];
                if (crec.op_kind != StepOpKind::MME || crec.rmw_fused || crec.layer_idx < 0) return false;
                if (is_claimed(crec)) return false;
                if (crec.dispatch_idx >= pi.consumers.size() || pi.consumers[crec.dispatch_idx].active) return false;
                const WeightEntry* we = find(crec.layer_idx, crec.op_name);
                if (we == nullptr || we->k != expected_k) return false;
                const uint32_t c_rows = (crec.mme_shape.m > 0u) ? crec.mme_shape.m : rows;
                if (c_rows != rows) return false;
                uint64_t a_va = 0ULL, c_va = 0ULL;
                std::string berr;
                if (!bufs.mme_addrs_cb(crec, a_va, c_va, &berr) || a_va != expected_a_va || c_va == 0ULL) {
                    return false;
                }
                const uint64_t c_bytes = uint64_t(rows) * uint64_t(we->n) * sizeof(uint16_t);
                if (ranges_overlap(c_va, c_bytes, f8_region_va, f8_region_bytes)) return false;
                if (first_entry == nullptr) first_entry = we;
            }
            return first_entry != nullptr;
        };

        std::vector<size_t> readers;
        std::vector<size_t> out_readers;
        readers.reserve(4u);
        out_readers.reserve(4u);

        if (do_skip_in) {
            for (size_t i = 0u; i < ops.size(); ++i) {
                const OpDispatchRecord& rec = ops[i];
                if (rec.op_kind != StepOpKind::TPC || rec.dispatch_idx >= pi.producers.size()) continue;
                if (is_claimed(rec)) continue;

                const bool is_oa_quant = (rec.op_name == "attn_oa_act_quant" || rec.op_name == "mtp_tap_act_quant");
                const bool is_mhc_pre  = (rec.op_name == "mhc_pre_attn_collapse/banz_dsv4_hc_norm_q32_bf16");
                const bool is_mhc_ffn  = (rec.op_name == "mhc_pre_ffn_collapse/banz_dsv4_hc_norm_q32_bf16");
                const bool is_q_norm   = (rec.op_name == "mla_q_norm" || rec.op_name == "mtp_main_norm");
                if (!is_oa_quant && !is_mhc_pre && !is_mhc_ffn && !is_q_norm) continue;

                if (is_oa_quant) {
                    ::ge::TpcLaunchParams p_orig{};
                    p_orig.kernel_text_hbm_va = (fq_va != 0ULL) ? fq_va : row_va;
                    std::string berr;
                    if (!bufs.tpc_params_cb(rec, p_orig, &berr)) continue;
                    if (p_orig.tensors.size() < 2u || p_orig.srfs.empty() || p_orig.srfs[0] != 0u) continue;

                    const ::ge::BlockTpcTensor& t_in  = p_orig.tensors[0];
                    const ::ge::BlockTpcTensor& t_out = p_orig.tensors[1];
                    if (block_dt(t_in) != ::ge::kTpcDtBf16 || block_dt(t_out) != ::ge::kTpcDtBf16) continue;
                    const uint32_t k_dim = t_in.dim_0_size;
                    if (k_dim == 0u || (k_dim % 32u) != 0u) continue;
                    if (!is_dense_rows(t_in, k_dim, rows) || !is_dense_rows(t_out, k_dim, rows)) continue;

                    const uint64_t in_va    = block_va(t_in);
                    const uint64_t out_va   = block_va(t_out);
                    const uint64_t bf_bytes = uint64_t(k_dim) * uint64_t(rows) * sizeof(uint16_t);
                    if (in_va == 0ULL || out_va == 0ULL) continue;

                    const int32_t out_buf = find_out_buf(i, "output");
                    collect_readers(i, out_buf, readers);
                    if (readers.empty()) continue;

                    uint64_t a_f8_va   = 0ULL;
                    uint64_t rs_va     = 0ULL;
                    uint64_t reg_va    = 0ULL;
                    uint64_t reg_bytes = 0ULL;

                    const uint64_t f8_aligned = detail::align_up_256(uint64_t(k_dim) * uint64_t(rows));
                    const uint64_t rs_bytes   = uint64_t(rows) * sizeof(float);
                    if (!ranges_overlap(in_va, bf_bytes, out_va, bf_bytes) &&
                        (out_va % 256ULL) == 0ULL &&
                        f8_aligned + rs_bytes <= bf_bytes) {
                        a_f8_va   = out_va;
                        rs_va     = out_va + f8_aligned;
                        reg_va    = out_va;
                        reg_bytes = bf_bytes;
                    } else if (readers.size() == 1u && readers[0] == i + 1u &&
                               scratch_alloc.valid() &&
                               scratch_a_f8_bytes >= uint64_t(k_dim) * uint64_t(rows) &&
                               scratch_scale_bytes >= rs_bytes &&
                               !ranges_overlap(in_va, bf_bytes, scratch_a_f8_va, scratch_a_f8_bytes) &&
                               !ranges_overlap(in_va, bf_bytes, scratch_row_scale_va, scratch_scale_bytes)) {
                        a_f8_va   = scratch_a_f8_va;
                        rs_va     = scratch_row_scale_va;
                        reg_va    = scratch_a_f8_va;
                        reg_bytes = scratch_a_f8_bytes;
                    } else {
                        continue;
                    }

                    const WeightEntry* first_entry = nullptr;
                    if (!validate_consumers(readers, out_va, k_dim, reg_va, reg_bytes, first_entry)) continue;

                    ::ge::TpcLaunchParams p_fused{};
                    uint64_t sig_tag = 0x53514F414D333031ULL;
                    if (fq_va != 0ULL && p_orig.grid_size[0] > 0u) {
                        // Dual-plane quad-interleaved `fp8_fake_quant_b32_bf16` (`scale_fmt=24`: skip dead BF16 store).
                        p_fused                    = p_orig;
                        p_fused.kernel_text_hbm_va = fq_va;
                        p_fused.code_hash          = fq_hash;
                        p_fused.small_vlm          = fq_small_vlm;
                        p_fused.box_size[0]        = p_fused.grid_size[0];
                        p_fused.tensors.resize(2u);
                        p_fused.tensors.push_back(
                            ::ge::make_tpc_tensor_2d(a_f8_va, ::ge::kTpcDtFp8_143, k_dim, rows));
                        p_fused.tensors.push_back(
                            ::ge::make_tpc_tensor_2d(rs_va, ::ge::kTpcDtFp32, rows, 1u));
                        p_fused.srfs.resize(1u);
                        p_fused.srfs[0] = 24u;
                        sig_tag         = 0x53514F4146513234ULL; // "SQOAFQ24"
                    } else {
                        p_fused = build_bf16_q32_to_f8_row_launch(
                            row_va, row_hash, row_small_vlm, in_va, a_f8_va, rs_va, first_entry->c_scale_va,
                            k_dim, rows);
                    }

                    SkipQuantProducer prod{};
                    prod.active       = true;
                    prod.layer_idx    = rec.layer_idx;
                    prod.op_name_hash = SkipQuantPlan::hash_name(rec.op_name);
                    prod.sig          = hash_tpc(mix_u64(sig_tag, static_cast<uint64_t>(rec.dispatch_idx)), p_fused);
                    prod.tpc          = std::move(p_fused);
                    pi.producers[rec.dispatch_idx] = std::move(prod);
                    ++pi.fused_oa_ops;

                    for (size_t r_idx : readers) {
                        const OpDispatchRecord& crec = ops[r_idx];
                        SkipQuantConsumer cons{};
                        cons.active           = true;
                        cons.skip_input_quant = true;
                        cons.layer_idx        = crec.layer_idx;
                        cons.op_name_hash     = SkipQuantPlan::hash_name(crec.op_name);
                        cons.a_f8_va          = a_f8_va;
                        cons.row_scale_va     = rs_va;
                        pi.consumers[crec.dispatch_idx] = cons;
                        pi.consumer_by_key[dense_fp8_op_key(crec.layer_idx, crec.op_name)] = cons;
                        ++pi.fused_consumers;
                    }
                    continue;
                }

                // Paths (b1), (b2), & (c): `banz_dsv4_hc_norm_q32_bf16` with `flags | 8`.
                if (hc_norm_va == 0ULL) continue;
                if ((is_mhc_pre || is_mhc_ffn) && mhc_pre_fused_active) continue;

                ::ge::TpcLaunchParams p_orig{};
                p_orig.kernel_text_hbm_va = hc_norm_va;
                std::string berr;
                if (!bufs.tpc_params_cb(rec, p_orig, &berr)) continue;
                if (p_orig.tensors.size() != 5u || p_orig.srfs.size() < 2u) continue;

                const uint32_t orig_flags = p_orig.srfs[1];
                if (is_q_norm && orig_flags != 4u) continue;
                if ((is_mhc_pre || is_mhc_ffn) && orig_flags != 7u) continue;

                const ::ge::BlockTpcTensor& t_x  = p_orig.tensors[0];
                const ::ge::BlockTpcTensor& t_p  = p_orig.tensors[1];
                const ::ge::BlockTpcTensor& t_w  = p_orig.tensors[2];
                const ::ge::BlockTpcTensor& t_o  = p_orig.tensors[3];
                const ::ge::BlockTpcTensor& t_oq = p_orig.tensors[4];
                if (block_dt(t_w) != ::ge::kTpcDtBf16 || block_dt(t_oq) != ::ge::kTpcDtBf16) continue;

                const uint32_t dim = t_w.dim_0_size;
                if (dim < 256u || dim > 8192u || (dim % 128u) != 0u) continue;
                if (!is_dense_2d(t_oq, dim, rows)) continue;

                const uint64_t oq_va        = block_va(t_oq);
                const uint64_t oq_bf_bytes  = uint64_t(dim) * uint64_t(rows) * sizeof(uint16_t);
                const uint64_t plane_stride = detail::align_up_256(uint64_t(dim) * uint64_t(rows));
                const uint64_t rs_bytes     = uint64_t(rows) * sizeof(float);
                if (oq_va == 0ULL || (oq_va % 256ULL) != 0ULL) continue;
                if (plane_stride > 0xFFFFFFFFULL || plane_stride + rs_bytes > oq_bf_bytes) continue;

                // Select dual-plane FP8 + row_scale destination:
                // - `mla_q_norm` with `do_qb_rope`: dedicated `scratch_qb_*` slab so `row_scale` stays
                //   race-free across arena reuse (`csa_*`, `idx_*`) all the way to `rope_tail_bf16`!
                // - `mhc_pre_ffn_collapse`: dedicated `scratch_ffn_*` slab (zero conflict with FFN arena).
                // - Otherwise: in-place inside dead BF16 `out_q` buffer (0 extra HBM).
                uint64_t dst_va    = oq_va;
                uint64_t dst_bytes = oq_bf_bytes;
                if (is_q_norm && do_qb_rope && scratch_alloc.valid() && scratch_qb_a_f8_va != 0ULL &&
                    (scratch_qb_a_f8_va % 256ULL) == 0ULL &&
                    plane_stride + rs_bytes <= scratch_qb_a_f8_bytes + scratch_qb_scale_bytes) {
                    dst_va    = scratch_qb_a_f8_va;
                    dst_bytes = plane_stride + rs_bytes;
                } else if (is_mhc_ffn && scratch_alloc.valid() && scratch_ffn_a_f8_va != 0ULL &&
                           (scratch_ffn_a_f8_va % 256ULL) == 0ULL &&
                           plane_stride + rs_bytes <= scratch_ffn_a_f8_bytes + scratch_ffn_scale_bytes) {
                    dst_va    = scratch_ffn_a_f8_va;
                    dst_bytes = plane_stride + rs_bytes;
                }

                bool need_bf16_out = false;
                if (is_mhc_pre || is_mhc_ffn) {
                    const int32_t out_buf = find_out_buf(i, "out");
                    if (out_buf < 0) {
                        need_bf16_out = true;
                    } else {
                        collect_readers(i, out_buf, out_readers);
                        need_bf16_out = !out_readers.empty();
                    }
                }

                // Strict VA disjointness check: destination FP8+row_scale buffer must not overlap inputs (or BF16 `out`).
                if (ranges_overlap(dst_va, dst_bytes, block_va(t_x), tensor_span_bytes(t_x))) continue;
                if ((orig_flags & 1u) != 0u &&
                    ranges_overlap(dst_va, dst_bytes, block_va(t_p), tensor_span_bytes(t_p))) {
                    continue;
                }
                if (ranges_overlap(dst_va, dst_bytes, block_va(t_w), tensor_span_bytes(t_w))) continue;
                if (need_bf16_out &&
                    ranges_overlap(dst_va, dst_bytes, block_va(t_o), tensor_span_bytes(t_o))) {
                    continue;
                }

                // Fail-closed consumer validation:
                // - Single-consumer / pure-FP8 stages (`mhc_pre_attn`, `mla_q_norm`): EVERY reader of `out_q`
                //   must be an unclaimed dense FP8 MME so `T4` can safely switch to FP8 (`flags | 8`).
                // - Dual-reader `mhc_pre_ffn_collapse` (`dsv4_moe_up` reads BF16 `ffn_in_q8`, while
                //   `dsv4_shared_up` reads FP8): when `BANZ_DSV41_DENSE_FP8_FFN_DUAL_F8=1` and the
                //   dedicated `scratch_ffn_a_f8_va` slab is available, preserve BF16 `T4 (out_q)` (`flags | 4`)
                //   and dual-emit `FP8_143` + `FP32 row_scale` to trailing `T12 (out_f8)` (`flags | 32`)!
                const int32_t oq_buf = find_out_buf(i, "out_q");
                collect_readers(i, oq_buf, readers);
                const WeightEntry* first_entry = nullptr;
                const bool pure_f8_ok = validate_consumers(readers, oq_va, dim, dst_va, dst_bytes, first_entry);
                if (!pure_f8_ok) {
                    if (!(is_mhc_ffn && do_ffn_dual_f8 && scratch_alloc.valid() &&
                          scratch_ffn_a_f8_va != 0ULL && (scratch_ffn_a_f8_va % 256ULL) == 0ULL &&
                          dst_va == scratch_ffn_a_f8_va && plane_stride <= 0xFFFFFFFFULL &&
                          plane_stride + rs_bytes <= scratch_ffn_a_f8_bytes + scratch_ffn_scale_bytes)) {
                        continue;
                    }
                    if (ranges_overlap(dst_va, dst_bytes, oq_va, oq_bf_bytes)) continue;

                    size_t shared_up_idx = ops.size();
                    const WeightEntry* sh_we = nullptr;
                    for (size_t r_idx : readers) {
                        if (r_idx >= ops.size()) continue;
                        const OpDispatchRecord& crec = ops[r_idx];
                        if (crec.op_kind != StepOpKind::MME || crec.rmw_fused ||
                            crec.layer_idx != rec.layer_idx || crec.op_name != "dsv4_shared_up") {
                            continue;
                        }
                        if (crec.dispatch_idx >= pi.consumers.size() || pi.consumers[crec.dispatch_idx].active) {
                            continue;
                        }
                        const WeightEntry* we = find(crec.layer_idx, crec.op_name);
                        if (we == nullptr || we->k != dim || we->groups != 1u) continue;
                        const uint32_t c_rows = (crec.mme_shape.m > 0u) ? crec.mme_shape.m : rows;
                        if (c_rows != rows) continue;
                        uint64_t a_va = 0ULL, c_va = 0ULL;
                        std::string merr;
                        if (!bufs.mme_addrs_cb(crec, a_va, c_va, &merr) || a_va != oq_va || c_va == 0ULL) {
                            continue;
                        }
                        const uint64_t c_bytes = uint64_t(rows) * uint64_t(we->n) * sizeof(uint16_t);
                        if (ranges_overlap(dst_va, dst_bytes, c_va, c_bytes)) continue;
                        shared_up_idx = r_idx;
                        sh_we         = we;
                        break;
                    }
                    if (shared_up_idx >= ops.size() || sh_we == nullptr) continue;

                    const uint32_t new_flags = (orig_flags & 1u) | (need_bf16_out ? 2u : 0u) | 4u | 32u;
                    ::ge::TpcLaunchParams p_fused = p_orig;
                    p_fused.kernel_text_hbm_va    = hc_norm_va;
                    p_fused.code_hash             = hc_norm_hash;
                    p_fused.small_vlm             = hc_norm_small_vlm;
                    // T5..T11 are Sinkhorn slots (populated when hc_mixes_mme fuses Sinkhorn with flags |= 16,
                    // unread when flags & 16 == 0); T12 holds dual-emitted FP8_143 + FP32 row_scale.
                    p_fused.tensors.reserve(13u);
                    for (uint32_t pad = 0u; pad < 7u; ++pad) {
                        p_fused.tensors.push_back(t_p);
                    }
                    ::ge::BlockTpcTensor t_df8 = ::ge::make_tpc_tensor_2d(dst_va, ::ge::kTpcDtFp8_143, dim, rows);
                    t_df8.dim_2_size           = 2u;
                    t_df8.dim_2_stride         = static_cast<uint32_t>(plane_stride);
                    p_fused.tensors.push_back(t_df8); // T12: out_f8
                    p_fused.srfs[1] = new_flags;

                    const uint64_t a_f8_va = dst_va;
                    const uint64_t rs_va   = dst_va + plane_stride;

                    SkipQuantProducer prod{};
                    prod.active       = true;
                    prod.layer_idx    = rec.layer_idx;
                    prod.op_name_hash = SkipQuantPlan::hash_name(rec.op_name);
                    prod.sig          = hash_tpc(mix_u64(0x535148434E303332ULL, static_cast<uint64_t>(rec.dispatch_idx)),
                                                 p_fused);
                    prod.tpc          = std::move(p_fused);
                    pi.producers[rec.dispatch_idx] = std::move(prod);

                    pi.ffn_dual_f8_by_layer[rec.layer_idx] = {a_f8_va, rs_va};
                    ++pi.fused_mhc_ffn_ops;
                    if (!need_bf16_out) {
                        ++pi.fused_mhc_ffn_dead_out;
                        ++pi.fused_mhc_dead_out;
                    }

                    const OpDispatchRecord& crec = ops[shared_up_idx];
                    SkipQuantConsumer cons{};
                    cons.active           = true;
                    cons.skip_input_quant = true;
                    cons.layer_idx        = crec.layer_idx;
                    cons.op_name_hash     = SkipQuantPlan::hash_name(crec.op_name);
                    cons.a_f8_va          = a_f8_va;
                    cons.row_scale_va     = rs_va;
                    pi.consumer_by_key[dense_fp8_op_key(crec.layer_idx, crec.op_name)] = cons;
                    if (!is_claimed(crec)) {
                        pi.consumers[crec.dispatch_idx] = cons;
                    }
                    ++pi.fused_consumers;
                    continue;
                }

                const uint32_t new_flags = (orig_flags & 1u) | (need_bf16_out ? 2u : 0u) | 8u;
                ::ge::TpcLaunchParams p_fused = p_orig;
                p_fused.kernel_text_hbm_va    = hc_norm_va;
                p_fused.code_hash             = hc_norm_hash;
                p_fused.small_vlm             = hc_norm_small_vlm;
                ::ge::BlockTpcTensor t_oq_f8  = ::ge::make_tpc_tensor_2d(dst_va, ::ge::kTpcDtFp8_143, dim, rows);
                t_oq_f8.dim_2_size            = 2u;
                t_oq_f8.dim_2_stride          = static_cast<uint32_t>(plane_stride);
                p_fused.tensors[4]            = t_oq_f8;
                p_fused.srfs[1]               = new_flags;

                const uint64_t a_f8_va = dst_va;
                const uint64_t rs_va   = dst_va + plane_stride;

                SkipQuantProducer prod{};
                prod.active       = true;
                prod.layer_idx    = rec.layer_idx;
                prod.op_name_hash = SkipQuantPlan::hash_name(rec.op_name);
                prod.sig          = hash_tpc(mix_u64(0x535148434E303038ULL, static_cast<uint64_t>(rec.dispatch_idx)),
                                             p_fused);
                prod.tpc          = std::move(p_fused);
                pi.producers[rec.dispatch_idx] = std::move(prod);

                if (is_mhc_pre) {
                    ++pi.fused_mhc_pre_ops;
                    if (!need_bf16_out) {
                        ++pi.fused_mhc_pre_dead_out;
                        ++pi.fused_mhc_dead_out;
                    }
                } else if (is_mhc_ffn) {
                    ++pi.fused_mhc_ffn_ops;
                    if (!need_bf16_out) {
                        ++pi.fused_mhc_ffn_dead_out;
                        ++pi.fused_mhc_dead_out;
                    }
                } else {
                    ++pi.fused_q_norm_ops;
                }

                for (size_t r_idx : readers) {
                    const OpDispatchRecord& crec = ops[r_idx];
                    SkipQuantConsumer cons{};
                    cons.active           = true;
                    cons.skip_input_quant = true;
                    cons.layer_idx        = crec.layer_idx;
                    cons.op_name_hash     = SkipQuantPlan::hash_name(crec.op_name);
                    cons.a_f8_va          = a_f8_va;
                    cons.row_scale_va     = rs_va;
                    pi.consumers[crec.dispatch_idx] = cons;
                    pi.consumer_by_key[dense_fp8_op_key(crec.layer_idx, crec.op_name)] = cons;
                    ++pi.fused_consumers;
                }
            }
        }

        // Path (d): Fuse `mla_q_b_proj` post-MME rescale into `attn_causal_paged/rope_tail_bf16` or
        // `attn_mla_dsa_sparse/rope_tail_bf16` (`grouped | 2`, binding `row_scale` & `col_scale`).
        if (do_qb_rope && rope_va != 0ULL) {
            const uint64_t rs_bytes = uint64_t(rows) * sizeof(float);
            for (size_t i = 0u; i < ops.size(); ++i) {
                const OpDispatchRecord& rec = ops[i];
                if (rec.op_kind != StepOpKind::MME || rec.rmw_fused || rec.layer_idx < 0) continue;
                if (rec.op_name != "mla_q_b_proj" || rec.dispatch_idx >= pi.consumers.size()) continue;
                if (is_claimed(rec)) continue;

                const WeightEntry* qb_we = find(rec.layer_idx, rec.op_name);
                if (qb_we == nullptr || qb_we->c_scale_va == 0ULL || qb_we->n == 0u) continue;
                const uint32_t qb_rows = (rec.mme_shape.m > 0u) ? rec.mme_shape.m : rows;
                if (qb_rows != rows) continue;

                uint64_t qb_a_va = 0ULL, qb_c_va = 0ULL;
                std::string berr;
                if (!bufs.mme_addrs_cb(rec, qb_a_va, qb_c_va, &berr) || qb_c_va == 0ULL) continue;

                const int32_t q_buf = find_out_buf(i, "C");
                collect_readers(i, q_buf, readers);
                if (readers.size() != 1u) continue;
                const size_t rope_pos = readers[0];
                const OpDispatchRecord& rrec = ops[rope_pos];
                if (rrec.op_kind != StepOpKind::TPC || rrec.layer_idx != rec.layer_idx) continue;
                if (rrec.op_name != "attn_causal_paged/rope_tail_bf16" &&
                    rrec.op_name != "attn_mla_dsa_sparse/rope_tail_bf16") {
                    continue;
                }
                if (rrec.dispatch_idx >= pi.producers.size() || pi.producers[rrec.dispatch_idx].active) continue;
                if (is_claimed(rrec)) continue;

                ::ge::TpcLaunchParams p_rope{};
                p_rope.kernel_text_hbm_va = rope_va;
                if (!bufs.tpc_params_cb(rrec, p_rope, &berr)) continue;
                if (p_rope.tensors.size() != 4u || p_rope.srfs.size() != 3u) continue;
                if (p_rope.srfs[1] != 0u) continue; // Require in-place grouped==0 layout

                const ::ge::BlockTpcTensor& t_in  = p_rope.tensors[0];
                const ::ge::BlockTpcTensor& t_out = p_rope.tensors[3];
                if (block_dt(t_in) != ::ge::kTpcDtBf16 || block_dt(t_out) != ::ge::kTpcDtBf16) continue;
                if (block_va(t_in) != qb_c_va || block_va(t_out) != qb_c_va) continue;
                const uint32_t hd = t_in.dim_0_size;
                const uint32_t nh = t_in.dim_1_size;
                const uint32_t ng = t_in.dim_2_size;
                const uint32_t nr = t_in.dim_3_size;
                if (hd == 0u || (hd % 128u) != 0u || nh == 0u || ng == 0u || nr != rows) continue;
                if (uint64_t(hd) * uint64_t(nh) * uint64_t(ng) != uint64_t(qb_we->n)) continue;
                if (t_out.dim_0_size != hd || t_out.dim_1_size != nh ||
                    t_out.dim_2_size != ng || t_out.dim_3_size != nr) {
                    continue;
                }
                const auto contiguous_4d = [&](const ::ge::BlockTpcTensor& t) noexcept -> bool {
                    if (t.dim_0_stride != 1u) return false;
                    if (nh > 1u && t.dim_1_stride != hd) return false;
                    if (ng > 1u && t.dim_2_stride != hd * nh) return false;
                    if (nr > 1u && t.dim_3_stride != qb_we->n) return false;
                    return true;
                };
                if (!contiguous_4d(t_in) || !contiguous_4d(t_out)) continue;

                SkipQuantConsumer& existing_qb = pi.consumers[rec.dispatch_idx];
                const bool already_skip_q      = existing_qb.active && existing_qb.skip_input_quant;
                uint64_t qb_rs_va              = 0ULL;
                if (already_skip_q) {
                    qb_rs_va = existing_qb.row_scale_va;
                } else {
                    if (!scratch_alloc.valid() || scratch_qb_row_scale_va == 0ULL ||
                        scratch_qb_scale_bytes < rs_bytes) {
                        continue;
                    }
                    qb_rs_va = scratch_qb_row_scale_va;
                }
                if (qb_rs_va == 0ULL) continue;

                // Verify `qb_rs_va` cannot be overwritten between `mla_q_b_proj` and `rope_tail_bf16`.
                // Any VA inside our dedicated `scratch_qb_*` slab is mathematically immune to arena reuse
                // and `idx_wq_b`; otherwise prove zero arena-write overlap across all intermediate ops.
                const bool rs_in_qb_scratch =
                    scratch_alloc.valid() &&
                    scratch_qb_a_f8_va != 0ULL &&
                    qb_rs_va >= scratch_qb_a_f8_va &&
                    qb_rs_va + rs_bytes <= scratch_qb_row_scale_va + scratch_qb_scale_bytes;
                if (!rs_in_qb_scratch) {
                    bool clobbered = false;
                    for (size_t k = i + 1u; k < rope_pos && !clobbered; ++k) {
                        for (const act::ParamBinding& pb : aplan.records[k].params) {
                            if (pb.role != act::Role::Out && pb.role != act::Role::InOut) continue;
                            if (pb.buffer >= aplan.buffers.size()) {
                                clobbered = true;
                                break;
                            }
                            const act::PlannedBuffer& b = aplan.buffers[pb.buffer];
                            if (ranges_overlap(qb_rs_va, rs_bytes, arena + b.offset, b.bytes)) {
                                clobbered = true;
                                break;
                            }
                        }
                    }
                    if (clobbered) continue;
                }

                // Patch `rope_tail_bf16` to bind trailing `(row_scale, col_scale)` and set `grouped |= 2`.
                p_rope.kernel_text_hbm_va = rope_va;
                p_rope.code_hash          = rope_hash;
                p_rope.small_vlm          = rope_small_vlm;
                p_rope.tensors.push_back(::ge::make_tpc_tensor_2d(qb_rs_va, ::ge::kTpcDtFp32, rows, 1u));
                ::ge::BlockTpcTensor t_cs = ::ge::make_tpc_tensor_2d(qb_we->c_scale_va, ::ge::kTpcDtFp32, hd, nh);
                t_cs.dim_2_size           = ng;
                t_cs.dim_2_stride         = hd * nh;
                p_rope.tensors.push_back(t_cs);
                p_rope.srfs[1] = (p_rope.srfs[1] & 1u) | 2u;

                SkipQuantProducer rprod{};
                rprod.active       = true;
                rprod.layer_idx    = rrec.layer_idx;
                rprod.op_name_hash = SkipQuantPlan::hash_name(rrec.op_name);
                rprod.sig          = hash_tpc(mix_u64(0x53515142524F5032ULL, static_cast<uint64_t>(rrec.dispatch_idx)),
                                              p_rope);
                rprod.tpc          = std::move(p_rope);
                pi.producers[rrec.dispatch_idx] = std::move(rprod);

                if (!existing_qb.active) {
                    existing_qb.active       = true;
                    existing_qb.layer_idx    = rec.layer_idx;
                    existing_qb.op_name_hash = SkipQuantPlan::hash_name(rec.op_name);
                    existing_qb.row_scale_va = qb_rs_va;
                }
                existing_qb.skip_post_rescale = true;
                pi.consumer_by_key[dense_fp8_op_key(rec.layer_idx, rec.op_name)] = existing_qb;
                ++pi.fused_qb_rope_ops;
            }
        }

        // Path (a2): Fuse `attn_o_rope_inverse` + `attn_o_act_quant` -> `banz_dsv4_kv_prep_fused_bf16`
        // Mode 3 (direct per-(row, group) native `FP8_143` + `FP32 row_scale` into disjoint scratch),
        // preempting `kv_prep_fused` Mode 1 and skipping input quant on `attn_o_a_proj` (-40 launches & barriers).
        if (do_skip_in && kvp_va != 0ULL && dense_fp8_attn_oa_on() && scratch_alloc.valid()) {
            const uint32_t rs_stride = align_up_64_u32(rows);
            for (size_t i = 0u; i + 2u < ops.size(); ++i) {
                const OpDispatchRecord& r_rope = ops[i];
                const OpDispatchRecord& r_q    = ops[i + 1u];
                const OpDispatchRecord& r_oa   = ops[i + 2u];
                if (r_rope.op_kind != StepOpKind::TPC || r_q.op_kind != StepOpKind::TPC ||
                    r_oa.op_kind != StepOpKind::MME || r_oa.rmw_fused) {
                    continue;
                }
                if (r_rope.layer_idx < 0 || r_q.layer_idx != r_rope.layer_idx ||
                    r_oa.layer_idx != r_rope.layer_idx) {
                    continue;
                }
                if (r_rope.op_name != "attn_o_rope_inverse" || r_q.op_name != "attn_o_act_quant" ||
                    r_oa.op_name != "attn_o_a_proj") {
                    continue;
                }
                if (r_rope.dispatch_idx >= pi.producers.size() || r_q.dispatch_idx >= pi.producers.size() ||
                    r_oa.dispatch_idx >= pi.consumers.size()) {
                    continue;
                }
                if (pi.producers[r_rope.dispatch_idx].active || pi.producers[r_q.dispatch_idx].active ||
                    pi.consumers[r_oa.dispatch_idx].active || is_claimed(r_oa)) {
                    continue;
                }
                const WeightEntry* oa_we = find(r_oa.layer_idx, r_oa.op_name);
                if (oa_we == nullptr || oa_we->k == 0u || oa_we->n == 0u) continue;
                const uint32_t oa_rows = (r_oa.mme_shape.m > 0u) ? r_oa.mme_shape.m : rows;
                if (oa_rows != rows) continue;

                const int32_t q_out_buf = find_out_buf(i + 1u, "output");
                collect_readers(i + 1u, q_out_buf, readers);
                if (readers.size() != 1u || readers[0] != i + 2u) continue;

                ::ge::TpcLaunchParams p_rope{};
                p_rope.kernel_text_hbm_va = kvp_va;
                std::string berr;
                if (!bufs.tpc_params_cb(r_rope, p_rope, &berr)) continue;
                if (p_rope.tensors.size() < 4u || p_rope.srfs.size() < 3u) continue;
                const uint32_t rope_inv = p_rope.srfs[0];
                const uint32_t rope_grp = p_rope.srfs[1];
                const uint32_t rope_dim = p_rope.srfs[2];
                if (rope_grp != 0u || rope_inv > 1u) continue;

                const ::ge::BlockTpcTensor& rin  = p_rope.tensors[0];
                const ::ge::BlockTpcTensor& rpos = p_rope.tensors[1];
                const ::ge::BlockTpcTensor& rtbl = p_rope.tensors[2];
                const ::ge::BlockTpcTensor& rout = p_rope.tensors[3];
                if (block_dt(rin) != ::ge::kTpcDtBf16 || block_dt(rout) != ::ge::kTpcDtBf16 ||
                    block_dt(rpos) != ::ge::kTpcDtInt32 || block_dt(rtbl) != ::ge::kTpcDtFp32) {
                    continue;
                }
                ::ge::TpcLaunchParams p_q{};
                p_q.kernel_text_hbm_va = (fq_va != 0ULL) ? fq_va : kvp_va;
                if (!bufs.tpc_params_cb(r_q, p_q, &berr) || p_q.tensors.size() < 2u || p_q.srfs.empty() ||
                    p_q.srfs[0] != 0u || block_va(p_q.tensors[0]) != block_va(rout) ||
                    block_va(p_q.tensors[1]) != block_va(rout)) {
                    continue;
                }

                // `attn_o_rope_inverse` binds `attn_o` as contiguous 4D `[head_dim, heads_local, 1, rows]`
                // (e.g. `[512, 16, 1, rows]`), while `attn_o_a_proj` splits `heads_local` into
                // `[oa_groups, heads_per_group]` (e.g. `[2, 8]`, `oa_we->k = 4096`). Because `rin`/`rout`
                // are strictly dense 4D, re-wrapping `[512, 16, 1, rows]` -> `[512, 8, 2, rows]` has
                // identical byte layout and keeps `heads_per_group * (width / 128) = 32 <= KVP_VLM_MAX_CHUNKS`!
                const uint32_t width      = rin.dim_0_size;
                const uint32_t rin_heads  = rin.dim_1_size;
                const uint32_t rin_groups = rin.dim_2_size;
                const uint32_t nrows      = rin.dim_3_size;
                const uint32_t tbl_w      = rtbl.dim_0_size;
                if (width < 256u || (width % 256u) != 0u || rin_heads == 0u || rin_groups == 0u || nrows != rows) {
                    continue;
                }
                const uint32_t oa_groups = std::max<uint32_t>(1u, oa_we->groups);
                if (oa_we->k < width || (oa_we->k % width) != 0u) continue;
                const uint32_t heads_per_group = oa_we->k / width;
                if (heads_per_group == 0u ||
                    uint64_t(rin_heads) * uint64_t(rin_groups) != uint64_t(heads_per_group) * uint64_t(oa_groups)) {
                    continue;
                }
                if (heads_per_group * (width / 128u) > 32u) continue; // VLM g_kvp_y[32] ceiling
                if (tbl_w == 0u || (tbl_w % 128u) != 0u || tbl_w > width || rope_dim > tbl_w || rtbl.dim_1_size == 0u) {
                    continue;
                }
                const auto dense_4d = [&](const ::ge::BlockTpcTensor& t) noexcept -> bool {
                    return t.dim_0_size == width && t.dim_1_size == rin_heads && t.dim_2_size == rin_groups &&
                           t.dim_3_size == nrows && t.dim_0_stride == 1u &&
                           (rin_heads <= 1u || t.dim_1_stride == width) &&
                           (rin_groups <= 1u || t.dim_2_stride == width * rin_heads) &&
                           (nrows <= 1u || t.dim_3_stride == width * rin_heads * rin_groups);
                };
                if (!dense_4d(rin) || !dense_4d(rout)) continue;

                uint64_t oa_a_va = 0ULL, oa_c_va = 0ULL;
                if (!bufs.mme_addrs_cb(r_oa, oa_a_va, oa_c_va, &berr) ||
                    oa_a_va != block_va(rout) || oa_c_va == 0ULL) {
                    continue;
                }

                const uint64_t f8_bytes = uint64_t(rows) * uint64_t(oa_groups) * uint64_t(oa_we->k);
                const uint64_t rs_bytes = uint64_t(oa_groups) * uint64_t(rs_stride) * sizeof(float);
                const uint64_t in_bytes = f8_bytes * sizeof(uint16_t);
                const uint64_t c_bytes  = uint64_t(rows) * uint64_t(oa_groups) * uint64_t(oa_we->n) * sizeof(uint16_t);
                if (scratch_a_f8_bytes < f8_bytes || scratch_scale_bytes < rs_bytes) continue;
                if (ranges_overlap(block_va(rin), in_bytes, scratch_a_f8_va, f8_bytes) ||
                    ranges_overlap(block_va(rin), in_bytes, scratch_row_scale_va, rs_bytes) ||
                    ranges_overlap(oa_c_va, c_bytes, scratch_a_f8_va, f8_bytes) ||
                    ranges_overlap(oa_c_va, c_bytes, scratch_row_scale_va, rs_bytes)) {
                    continue;
                }

                const uint32_t n_tpc = banz::kG2DefaultTpcCores;
                const uint32_t bg    = (oa_groups <= n_tpc) ? 1u : ((oa_groups + n_tpc - 1u) / n_tpc);
                const uint32_t r_div = std::max<uint32_t>(1u, n_tpc / std::min<uint32_t>(oa_groups, n_tpc));
                const uint32_t br    = (uint64_t(rows) * uint64_t(oa_groups) >= uint64_t(n_tpc))
                                           ? ((rows + r_div - 1u) / r_div)
                                           : 1u;

                ::ge::TpcLaunchParams p_kvp{};
                p_kvp.kernel_text_hbm_va = kvp_va;
                p_kvp.code_hash          = kvp_hash;
                p_kvp.small_vlm          = kvp_small_vlm;
                p_kvp.grid_size[0]       = heads_per_group;
                p_kvp.grid_size[1]       = rows;
                p_kvp.grid_size[2]       = oa_groups;
                p_kvp.box_size[0]        = heads_per_group; // Full head ownership per (row, group) for 0-sync amax
                p_kvp.box_size[1]        = br;
                p_kvp.box_size[2]        = bg;
                p_kvp.tensors            = {
                    make_tpc_tensor_4d_dense(block_va(rin), ::ge::kTpcDtBf16, width, heads_per_group, oa_groups, nrows),
                    make_tpc_tensor_2d_strided(scratch_row_scale_va, ::ge::kTpcDtFp32, rows, oa_groups, rs_stride),
                    rpos,
                    rtbl,
                    make_tpc_tensor_4d_dense(scratch_a_f8_va, ::ge::kTpcDtFp8_143, width, heads_per_group, oa_groups, rows),
                };
                p_kvp.srfs = {3u, 0u, rope_inv, rope_dim};

                SkipQuantProducer prod_r{};
                prod_r.active       = true;
                prod_r.layer_idx    = r_rope.layer_idx;
                prod_r.op_name_hash = SkipQuantPlan::hash_name(r_rope.op_name);
                prod_r.sig          = hash_tpc(mix_u64(0x53514B56504D3331ULL, static_cast<uint64_t>(r_rope.dispatch_idx)),
                                               p_kvp);
                prod_r.tpc          = std::move(p_kvp);
                pi.producers[r_rope.dispatch_idx] = std::move(prod_r);

                SkipQuantProducer prod_q{};
                prod_q.active       = true;
                prod_q.absorb       = true;
                prod_q.layer_idx    = r_q.layer_idx;
                prod_q.op_name_hash = SkipQuantPlan::hash_name(r_q.op_name);
                prod_q.sig          = mix_u64(0x53514B5650414253ULL, static_cast<uint64_t>(r_q.dispatch_idx));
                pi.producers[r_q.dispatch_idx] = std::move(prod_q);

                SkipQuantConsumer cons{};
                cons.active           = true;
                cons.skip_input_quant = true;
                cons.layer_idx        = r_oa.layer_idx;
                cons.op_name_hash     = SkipQuantPlan::hash_name(r_oa.op_name);
                cons.a_f8_va          = scratch_a_f8_va;
                cons.row_scale_va     = scratch_row_scale_va;
                pi.consumers[r_oa.dispatch_idx] = cons;
                pi.consumer_by_key[dense_fp8_op_key(r_oa.layer_idx, r_oa.op_name)] = cons;
                ++pi.fused_attn_oa_kvp_ops;
                ++pi.fused_consumers;
            }
        }

        // Path (b2-super): When an external producer (e.g. `mhc_post_mixer_scatter` Super-Kernel `mode=4`,
        // T13 `norm_flags |= 32`) dual-emits BF16 `ffn_in_q8` (for VMOE/CompactMoE) + FP8_143 + row_scale,
        // register every matching `dsv4_shared_up` consumer to skip its input quant launch (-40).
        const bool have_ext_ffn_map = (ext_ffn_dual_f8_by_layer != nullptr && !ext_ffn_dual_f8_by_layer->empty());
        if (do_skip_in && (have_ext_ffn_map || (external_ffn_dual_f8_ready && scratch_alloc.valid() &&
            scratch_ffn_a_f8_va != 0ULL && (scratch_ffn_a_f8_va % 256ULL) == 0ULL))) {
            const uint64_t ffn_slab_bytes = scratch_ffn_a_f8_bytes + scratch_ffn_scale_bytes;
            const uint64_t rs_bytes       = uint64_t(rows) * sizeof(float);
            for (size_t i = 0u; i < ops.size(); ++i) {
                const OpDispatchRecord& crec = ops[i];
                if (crec.op_kind != StepOpKind::MME || crec.rmw_fused || crec.layer_idx < 0) continue;
                if (crec.op_name != "dsv4_shared_up" || crec.dispatch_idx >= pi.consumers.size()) continue;
                if (pi.consumers[crec.dispatch_idx].active) continue;
                if (pi.ffn_dual_f8_by_layer.find(crec.layer_idx) != pi.ffn_dual_f8_by_layer.end()) continue;
                const WeightEntry* we = find(crec.layer_idx, crec.op_name);
                if (we == nullptr || we->k == 0u || we->groups != 1u) continue;
                const uint32_t c_rows = (crec.mme_shape.m > 0u) ? crec.mme_shape.m : rows;
                if (c_rows != rows) continue;
                uint64_t a_f8_va = 0ULL;
                uint64_t rs_va   = 0ULL;
                if (have_ext_ffn_map) {
                    const auto eit = ext_ffn_dual_f8_by_layer->find(crec.layer_idx);
                    if (eit == ext_ffn_dual_f8_by_layer->end() ||
                        eit->second.first == 0ULL || eit->second.second == 0ULL) {
                        continue;
                    }
                    a_f8_va = eit->second.first;
                    rs_va   = eit->second.second;
                } else {
                    const uint64_t plane_stride = detail::align_up_256(uint64_t(we->k) * uint64_t(rows));
                    if (plane_stride > 0xFFFFFFFFULL || plane_stride + rs_bytes > ffn_slab_bytes) continue;
                    a_f8_va = scratch_ffn_a_f8_va;
                    rs_va   = scratch_ffn_a_f8_va + plane_stride;
                }
                SkipQuantConsumer cons{};
                cons.active           = true;
                cons.skip_input_quant = true;
                cons.layer_idx        = crec.layer_idx;
                cons.op_name_hash     = SkipQuantPlan::hash_name(crec.op_name);
                cons.a_f8_va          = a_f8_va;
                cons.row_scale_va     = rs_va;
                pi.ffn_dual_f8_by_layer[crec.layer_idx] = {a_f8_va, rs_va};
                pi.consumer_by_key[dense_fp8_op_key(crec.layer_idx, crec.op_name)] = cons;
                if (!is_claimed(crec)) {
                    pi.consumers[crec.dispatch_idx] = cons;
                }
                ++pi.fused_mhc_ffn_ops;
                ++pi.fused_consumers;
            }
        }

        // Path (e): Fuse `dsv4_shared_down` post-MME rescale into `moe_combine_shared`
        // (`mode |= 32`, reusing unread T0=sh_row_scale, T1=sh_col_scale).
        if (eff_shdown_combine) {
            const uint64_t rs_bytes = uint64_t(rows) * sizeof(float);
            for (size_t i = 0u; i < ops.size(); ++i) {
                const OpDispatchRecord& rec = ops[i];
                if (rec.op_kind != StepOpKind::MME || rec.rmw_fused || rec.layer_idx < 0) continue;
                if (rec.op_name != "dsv4_shared_down" || rec.dispatch_idx >= pi.consumers.size()) continue;

                const bool dn_claimed = is_claimed(rec);
                if (dn_claimed && external_shdown_rs_va == 0ULL) continue;

                const WeightEntry* dn_we = find(rec.layer_idx, rec.op_name);
                if (dn_we == nullptr || dn_we->groups != 1u || dn_we->c_scale_va == 0ULL ||
                    dn_we->n == 0u || (dn_we->n % 64u) != 0u) {
                    continue;
                }
                const uint32_t dn_rows = (rec.mme_shape.m > 0u) ? rec.mme_shape.m : rows;
                if (dn_rows != rows) continue;

                uint64_t dn_a_va = 0ULL, dn_c_va = 0ULL;
                std::string berr;
                if (!bufs.mme_addrs_cb(rec, dn_a_va, dn_c_va, &berr) || dn_c_va == 0ULL) continue;

                const int32_t sh_buf = find_out_buf(i, "C");
                collect_readers(i, sh_buf, readers);
                if (readers.size() != 1u) continue;
                const size_t comb_pos = readers[0];
                const OpDispatchRecord& crec = ops[comb_pos];
                if (crec.op_kind != StepOpKind::TPC || crec.layer_idx != rec.layer_idx ||
                    crec.op_name != "moe_combine_shared") {
                    continue;
                }
                if (crec.dispatch_idx >= pi.producers.size() || pi.producers[crec.dispatch_idx].active) continue;
                if (!defer_comb_direct_rx && is_claimed(crec)) continue;

                ::ge::TpcLaunchParams p_comb{};
                p_comb.kernel_text_hbm_va = combine_va;
                if (!bufs.tpc_params_cb(crec, p_comb, &berr)) continue;
                if (p_comb.tensors.size() < 6u || p_comb.srfs.size() < 2u) continue;
                if ((p_comb.srfs[0] & 0x0Fu) != 1u || (p_comb.srfs[0] & 0x20u) != 0u) continue;

                const ::ge::BlockTpcTensor& t_y   = p_comb.tensors[3];
                const ::ge::BlockTpcTensor& t_sh  = p_comb.tensors[4];
                const ::ge::BlockTpcTensor& t_out = p_comb.tensors[5];
                if (block_dt(t_y) != ::ge::kTpcDtFp32 || block_dt(t_sh) != ::ge::kTpcDtBf16 ||
                    block_dt(t_out) != ::ge::kTpcDtBf16) {
                    continue;
                }
                if (block_va(t_sh) != dn_c_va) continue;
                if (!is_dense_2d(t_y, dn_we->n, rows) || !is_dense_2d(t_sh, dn_we->n, rows) ||
                    !is_dense_2d(t_out, dn_we->n, rows)) {
                    continue;
                }

                uint64_t sh_rs_va = 0ULL;
                if (external_shdown_rs_va != 0ULL) {
                    sh_rs_va = external_shdown_rs_va;
                } else if (!dn_claimed) {
                    SkipQuantConsumer& existing_dn = pi.consumers[rec.dispatch_idx];
                    if (existing_dn.active && existing_dn.skip_input_quant && existing_dn.row_scale_va != 0ULL) {
                        sh_rs_va = existing_dn.row_scale_va;
                    } else if (scratch_alloc.valid() && scratch_shdown_row_scale_va != 0ULL &&
                               scratch_shdown_scale_bytes >= rs_bytes) {
                        sh_rs_va = scratch_shdown_row_scale_va;
                    }
                }
                if (sh_rs_va == 0ULL) continue;

                ShdownCombineInfo shc{};
                shc.active             = true;
                shc.layer_idx          = rec.layer_idx;
                shc.row_scale_va       = sh_rs_va;
                shc.col_scale_va       = dn_we->c_scale_va;
                shc.shared_va_override = external_shdown_out_va;
                shc.dim                = dn_we->n;
                shc.rows               = rows;
                pi.shdown_combines[crec.dispatch_idx]      = shc;
                pi.shdown_combine_by_layer[rec.layer_idx]  = shc;

                if (!dn_claimed) {
                    SkipQuantConsumer& existing_dn = pi.consumers[rec.dispatch_idx];
                    if (!existing_dn.active) {
                        existing_dn.active       = true;
                        existing_dn.layer_idx    = rec.layer_idx;
                        existing_dn.op_name_hash = SkipQuantPlan::hash_name(rec.op_name);
                        existing_dn.row_scale_va = sh_rs_va;
                    }
                    existing_dn.skip_post_rescale = true;
                    pi.consumer_by_key[dense_fp8_op_key(rec.layer_idx, rec.op_name)] = existing_dn;
                }

                if (!defer_comb_direct_rx) {
                    p_comb.kernel_text_hbm_va = combine_va;
                    p_comb.code_hash          = combine_hash;
                    p_comb.small_vlm          = combine_small_vlm;
                    SkipQuantPlan::patch_moe_combine_rescale(p_comb, shc);

                    SkipQuantProducer cprod{};
                    cprod.active       = true;
                    cprod.layer_idx    = crec.layer_idx;
                    cprod.op_name_hash = SkipQuantPlan::hash_name(crec.op_name);
                    cprod.sig          = hash_tpc(
                        mix_u64(0x5351534843423333ULL, static_cast<uint64_t>(crec.dispatch_idx)), p_comb);
                    cprod.tpc          = std::move(p_comb);
                    pi.producers[crec.dispatch_idx] = std::move(cprod);
                }
                ++pi.fused_shdown_combine_ops;
            }
        }

        pi.usable = (pi.fused_consumers > 0u || pi.fused_qb_rope_ops > 0u || pi.fused_shdown_combine_ops > 0u);
        const uint64_t row_bit = (rows < 64u) ? (1ULL << rows) : (1ULL << 63u);
        if (pi.usable && (skip_quant_logged_rows_mask & row_bit) == 0ULL && rank == 0u) {
            skip_quant_logged_rows_mask |= row_bit;
            const uint32_t total_saved =
                pi.fused_consumers + pi.fused_qb_rope_ops + pi.fused_shdown_combine_ops;
            std::fprintf(stderr,
                         "[INFO] dsv41 dense_fp8 skip_in_quant: active rows=%u "
                         "(oa=%u oa_kvp=%u mhc_pre=%u[dead_out=%u] mhc_ffn=%u[dead_out=%u] q_norm=%u qb_rope=%u shdown_comb=%u "
                         "-> -%u TPC launches & barriers/step)\n",
                         rows, pi.fused_oa_ops, pi.fused_attn_oa_kvp_ops,
                         pi.fused_mhc_pre_ops, pi.fused_mhc_pre_dead_out,
                         pi.fused_mhc_ffn_ops, pi.fused_mhc_ffn_dead_out,
                         pi.fused_q_norm_ops,
                         pi.fused_qb_rope_ops, pi.fused_shdown_combine_ops, total_saved);
        }
        return pi.usable ? &pi : nullptr;
    }

    // Convenience wrapper to query a planned consumer's pre-quantized `(a_f8_va, row_scale_va)` by `(layer, op)`.
    static bool lookup_skip_quant(const SkipQuantPlan* plan,
                                  int32_t layer_idx,
                                  std::string_view op_name,
                                  uint64_t& out_a_f8_va,
                                  uint64_t& out_rs_va) {
        return plan != nullptr && plan->lookup(layer_idx, op_name, out_a_f8_va, out_rs_va);
    }

    // Installs inline chain expansion (ZERO chain breaks) + standalone `replace_fn` fallback for all
    // matched `skip_input_quant` producer TPC ops. Call BEFORE wrapping `bufs.op_hooks` with dense FP8
    // consumer hooks so producer TPC ops stay in-chain at all batch sizes (`b=1..2048`).
    void install_skip_quant_hooks(LiveStepBuffers& bufs,
                                  const SkipQuantPlan& plan,
                                  StepOpHooks& saved_hooks,
                                  bool& wrapped_hooks) const {
        if (!plan.usable) return;
        if (!wrapped_hooks) {
            saved_hooks   = bufs.op_hooks;
            wrapped_hooks = true;
        }

        const SkipQuantPlan* plan_ptr = &plan;
        auto orig_ep = std::move(bufs.op_hooks.expand_pred);
        auto orig_ef = std::move(bufs.op_hooks.expand_fn);
        auto orig_rp = std::move(bufs.op_hooks.replace_pred);
        auto orig_rf = std::move(bufs.op_hooks.replace_fn);

        bufs.op_hooks.expand_pred = [plan_ptr, orig_ep](const ::banz::OpDispatchRecord& rec) -> bool {
            if (plan_ptr->find_producer(rec) != nullptr) return true;
            return orig_ep ? orig_ep(rec) : false;
        };

        bufs.op_hooks.expand_fn = [plan_ptr, orig_ep = std::move(orig_ep), orig_ef = std::move(orig_ef)](
                                      const ::banz::OpDispatchRecord& rec,
                                      uint8_t prev_group,
                                      std::vector<::ge::MmeDescriptorTemplate>& owned_tmpls,
                                      std::vector<::ge::ChainOpSpec>& out_ops,
                                      uint64_t& seg_sig,
                                      uint8_t& out_last_group,
                                      std::string* err) -> bool {
            const SkipQuantProducer* prod = plan_ptr->find_producer(rec);
            if (prod == nullptr) {
                if (orig_ep && orig_ef && orig_ep(rec)) {
                    return orig_ef(rec, prev_group, owned_tmpls, out_ops, seg_sig, out_last_group, err);
                }
                if (err != nullptr) *err = "dense_fp8 skip_in_quant: unexpected op in expand_fn: " + rec.op_name;
                return false;
            }
            if (prod->absorb) {
                out_last_group = prev_group;
                seg_sig ^= prod->sig;
                seg_sig *= 1099511628211ULL;
                return true;
            }
            ::ge::ChainBarrierMode entry_wait = ::ge::ChainBarrierMode::kNone;
            if (prev_group == ::ge::kScalGroupTpc) {
                entry_wait = ::ge::ChainBarrierMode::kWaitTpc;
            } else if (prev_group == ::ge::kScalGroupMme) {
                entry_wait = ::ge::ChainBarrierMode::kWaitMme;
            } else if (prev_group != 0xFFu) {
                entry_wait = ::ge::ChainBarrierMode::kWaitAll;
            }

            ::ge::ChainOpSpec top{};
            top.engine_group = ::ge::kScalGroupTpc;
            top.wait_before  = entry_wait;
            top.signal_after = true;
            top.tpc          = prod->tpc;
            out_ops.push_back(std::move(top));

            out_last_group = ::ge::kScalGroupTpc;
            seg_sig ^= prod->sig;
            seg_sig *= 1099511628211ULL;
            seg_sig ^= (static_cast<uint64_t>(static_cast<uint8_t>(entry_wait)) << 8u) |
                       static_cast<uint64_t>(prev_group);
            seg_sig *= 1099511628211ULL;
            return true;
        };

        bufs.op_hooks.replace_pred = [plan_ptr, orig_rp](const ::banz::OpDispatchRecord& rec) -> bool {
            if (plan_ptr->find_producer(rec) != nullptr) return true;
            return orig_rp ? orig_rp(rec) : false;
        };

        bufs.op_hooks.replace_fn = [plan_ptr, orig_rp = std::move(orig_rp), orig_rf = std::move(orig_rf)](
                                       const ::banz::OpDispatchRecord& rec, std::string* err) -> bool {
            const SkipQuantProducer* prod = plan_ptr->find_producer(rec);
            if (prod == nullptr) {
                if (orig_rp && orig_rf && orig_rp(rec)) {
                    return orig_rf(rec, err);
                }
                if (err != nullptr) *err = "dense_fp8 skip_in_quant: unexpected op in replace_fn: " + rec.op_name;
                return false;
            }
            if (prod->absorb) {
                return true;
            }
            if (plan_ptr->dev == nullptr || !plan_ptr->dev->is_open()) {
                if (err != nullptr) *err = "dense_fp8 skip_in_quant: device unavailable for replace_fn";
                return false;
            }
            return plan_ptr->dev->launch_tpc_sync(prod->tpc, nullptr, err);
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
        if (dev.is_open()) {
            if (scratch_alloc.valid()) dev.free_hbm(scratch_alloc);
            if (weight_scale_alloc.valid()) dev.free_hbm(weight_scale_alloc);
            for (auto& extra : extra_weight_scale_allocs) {
                if (extra.valid()) dev.free_hbm(extra);
            }
            for (auto& slab : shared_tp4_slabs) {
                if (slab.valid()) dev.free_hbm(slab);
            }
        }
        shared_tp4_slabs.clear();
        shared_tp4_entries.clear();
        shared_tp4_ready = false;
        shared_tp4_world = 0u;
        shared_tp4_rank  = 0u;
        scratch_alloc            = ::ge::HbmAlloc{};
        scratch_a_f8_va          = 0ULL;
        scratch_row_scale_va     = 0ULL;
        scratch_a_f8_bytes       = 0ULL;
        scratch_scale_bytes      = 0ULL;
        scratch_qb_a_f8_va       = 0ULL;
        scratch_qb_row_scale_va  = 0ULL;
        scratch_qb_a_f8_bytes    = 0ULL;
        scratch_qb_scale_bytes   = 0ULL;
        scratch_ffn_a_f8_va      = 0ULL;
        scratch_ffn_row_scale_va = 0ULL;
        scratch_ffn_a_f8_bytes      = 0ULL;
        scratch_ffn_scale_bytes     = 0ULL;
        scratch_shdown_row_scale_va = 0ULL;
        scratch_shdown_scale_bytes  = 0ULL;
        max_qb_k                    = 0u;
        max_ffn_k                   = 0u;
        max_groups                  = 1u;
        weight_scale_alloc       = ::ge::HbmAlloc{};
        extra_weight_scale_allocs.clear();
        seen_in_w_vas.clear();
        inplace_by_orig_va.clear();
        weight_base_va           = 0ULL;
        scale_base_va            = 0ULL;
        bf16_equivalent_bytes    = 0ULL;
        fp8_weight_logical_bytes = 0ULL;
        fp8_weight_alloc_bytes   = 0ULL;
        scale_alloc_bytes        = 0ULL;
        max_k                    = 0u;
        num_gemms                = 0u;
        num_single_k_gemms       = 0u;
        num_multi_k_gemms        = 0u;
        num_in_place_gemms       = 0u;
        num_boot_launches        = 0u;
        entries.clear();
        mme_templates.clear();
        skip_quant_plans.clear();
        skip_quant_logged_rows_mask = 0ULL;
        ready = false;
        epoch = 0ULL;
    }

    void clear(::ge::DirectScalCard& dev) noexcept {
        clear_weights_and_chains(dev);
        if (dev.is_open()) {
            if (!conv_borrowed && conv_kernel.text_alloc.valid()) dev.free_hbm(conv_kernel.text_alloc);
            if (!row_borrowed && row_kernel.text_alloc.valid()) dev.free_hbm(row_kernel.text_alloc);
            if (!kvp_borrowed && kvp_kernel.text_alloc.valid()) dev.free_hbm(kvp_kernel.text_alloc);
        }
        conv_kernel    = RoceFp32Kernel{};
        row_kernel     = RoceFp32Kernel{};
        kvp_kernel     = RoceFp32Kernel{};
        conv_borrowed  = false;
        row_borrowed   = false;
        kvp_borrowed   = false;
        conv_va        = 0ULL;
        conv_hash      = 0ULL;
        conv_small_vlm = false;
        row_va         = 0ULL;
        row_hash       = 0ULL;
        row_small_vlm  = false;
        kvp_va         = 0ULL;
        kvp_hash       = 0ULL;
        kvp_small_vlm  = false;
        kernels_tried  = false;
        kernels_ready  = false;
    }
};

} // namespace banz::dsv41

namespace banz::dsv41_weights {
using ::banz::dsv41::DenseFp8Cache;
using ::banz::dsv41::align_up_64_u32;
using ::banz::dsv41::build_bf16_q32_to_f8_row_launch;
using ::banz::dsv41::build_bf16_to_f8_row_grouped_launch;
using ::banz::dsv41::build_bf16_to_f8_row_launch;
using ::banz::dsv41::build_f8_post_mme_rescale_grouped_launch;
using ::banz::dsv41::build_f8_post_mme_rescale_launch;
using ::banz::dsv41::compile_dense_fp8_mme_template;
using ::banz::dsv41::dense_fp8_attn_oa_on;
using ::banz::dsv41::dense_fp8_ffn_dual_f8_on;
using ::banz::dsv41::dense_fp8_fuse_qb_rope_on;
using ::banz::dsv41::dense_fp8_fuse_shdown_combine_on;
using ::banz::dsv41::dense_fp8_inline_min_rows;
using ::banz::dsv41::dense_fp8_inplace_on;
using ::banz::dsv41::dense_fp8_mtp_on;
using ::banz::dsv41::dense_fp8_on;
using ::banz::dsv41::dense_fp8_op_key;
using ::banz::dsv41::dense_fp8_skip_in_quant_on;
using ::banz::dsv41::dense_fp8_skip_in_quant_only_on;
using ::banz::dsv41::is_dense_fp8_op_key;
using ::banz::dsv41::is_dense_fp8_op_name;
using ::banz::dsv41::kDenseFp8DualMmeMinRows;
using ::banz::dsv41::kDenseFp8InlineMinRowsDefault;
using ::banz::dsv41::kDsv41DenseFp8ConvKernelFile;
using ::banz::dsv41::kDsv41DenseFp8ConvKernelName;
using ::banz::dsv41::kDsv41DenseFp8KvpKernelFile;
using ::banz::dsv41::kDsv41DenseFp8KvpKernelName;
using ::banz::dsv41::make_mxfp8_to_f8_pc_params;
using ::banz::dsv41::make_tpc_tensor_2d_strided;
using ::banz::dsv41::make_tpc_tensor_3d_strided;
using ::banz::dsv41::make_tpc_tensor_4d_dense;
using ::banz::dsv41::should_inline_expand;
using ::banz::dsv41::step_shared_tp4_on;
} // namespace banz::dsv41_weights
