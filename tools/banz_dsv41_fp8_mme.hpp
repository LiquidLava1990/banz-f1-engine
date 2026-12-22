// SPDX-License-Identifier: Apache-2.0
#pragma once
// Native Per-Channel Power-of-Two FP8_143 CompactMoE MME + Dual-MME helper for DeepSeek V4.1 1214.
//
// Controls (both default OFF so the BF16 baseline stays 100% bit-exact when unset):
//   - BANZ_DSV41_FP8_MME=1  : Enables native 865-TFLOPS FP8_143 MME GEMMs for routed MoE experts
//                             using boot-time PoT per-channel scales (`c_code` u8 + `c_scale` FP32)
//                             from `banz_dsv4_mxfp4_unpack_sram_f8_pc.o` and dynamic per-row
//                             BF16 <-> FP8_143 quant/rescale from `banz_dsv4_bf16_to_f8_row.o`.
//   - BANZ_DSV41_DUAL_MME=1 : Enables `NativeMmeOptions::single_engine_independent` Dual-MME
//                             dispatch (MME Pair 0 || MME Pair 1 on independent even/odd tiles)
//                             when `batch == 1` and `N >= 64 && N % 64 == 0` (0 B extra HBM; works
//                             for both BF16 and FP8 MME, including TP4-sharded `inter = 576`).

#include "banz_dsv41_roce_fp32.hpp"

#include "banz/dsv41_driver.hpp"
#include "banz/native_mme_desc.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <optional>
#include <string>
#include <vector>

namespace banz::dsv41 {

inline constexpr const char* kDsv41Fp8UnpackKernelFile        = "banz_dsv4_mxfp4_unpack_sram_f8_pc.o";
inline constexpr const char* kDsv41Fp8UnpackKernelName        = "banz_dsv4_mxfp4_unpack_sram_f8_pc";
inline constexpr const char* kDsv41Fp8UnpackFastKernelFile    = "banz_dsv4_mxfp4_unpack_sram_f8_fast.o";
inline constexpr const char* kDsv41Fp8UnpackFastKernelName    = "banz_dsv4_mxfp4_unpack_sram_f8_fast";
inline constexpr const char* kDsv41Fp8UnpackFastSwzKernelFile = "banz_dsv4_mxfp4_unpack_sram_f8_fast_swz.o";
inline constexpr const char* kDsv41Fp8UnpackFastSwzKernelName = "banz_dsv4_mxfp4_unpack_sram_f8_fast_swz";
inline constexpr const char* kDsv41Bf16ToF8KernelFile         = "banz_dsv4_bf16_to_f8_row.o";
inline constexpr const char* kDsv41Bf16ToF8KernelName         = "banz_dsv4_bf16_to_f8_row";

// Opt-in 5-VPU-op linear MXFP4 -> FP8_143 SRAM unpack (`BANZ_DSV41_A2_SRAM_UNPACK=1`, default OFF).
// Keeps backbone routed weights in native linear `.bnzw` nibble layout (0 extra HBM, skips backbone
// boot SWZ-0x100 swizzle) and routes ep4_pingpong, CompactMoE, CompactB8OnDev, and EPLB through
// the 5-op hardware `SW_UNPCK_4_TO_8` + `mul.f8_143` + `convert.f32->f8_143` unpackers.
inline bool a2_sram_unpack_on() noexcept {
    const char* v = std::getenv("BANZ_DSV41_A2_SRAM_UNPACK");
    return v != nullptr && std::strcmp(v, "1") == 0;
}

// Opt-in 6.5-VPU-op SWZ-0x100 256B `SW_L0CS` streaming unpack (`BANZ_DSV41_FAST5_SWZ=1`, default OFF).
// Keeps standard SWZ-0x100 weights across backbone + MTP (100% compatible with vmoe_f8, RMW, HotFp8,
// CompactB8OnDev, EPLB) while replacing 8.5-9.5-op shift/clamp math with hardware FP8 mul+convert.
inline bool fast5_swz_on() noexcept {
    const char* v = std::getenv("BANZ_DSV41_FAST5_SWZ");
    return v != nullptr && std::strcmp(v, "1") == 0;
}

// Optional split toggle (`BANZ_DSV41_FAST5_SWZ_EP4_ONLY=1`, default OFF): when paired with
// `BANZ_DSV41_FAST5_SWZ=1`, routes `ep4_pingpong` through `deq_ep4_fast_swz_f8.o` while keeping
// `CompactMoE` / `mtp_compact_moe` on stock `unpack_sram_f8_pc.o` for clean per-subsystem A/B.
inline bool fast5_swz_ep4_only_on() noexcept {
    const char* v = std::getenv("BANZ_DSV41_FAST5_SWZ_EP4_ONLY");
    return v != nullptr && std::strcmp(v, "1") == 0;
}

inline bool fp8_moe_mme_on() noexcept {
    static const bool on = []() noexcept {
        const char* v = std::getenv("BANZ_DSV41_FP8_MME");
        return v != nullptr && std::strcmp(v, "1") == 0;
    }();
    return on;
}

inline bool dual_mme_on() noexcept {
    static const bool on = []() noexcept {
        const char* v = std::getenv("BANZ_DSV41_DUAL_MME");
        return v != nullptr && std::strcmp(v, "1") == 0;
    }();
    return on;
}

inline bool dual_mme_shape_eligible(const ::ge::MmeShapeKey& key) noexcept {
    return key.batch == 1u && key.m > 0u && key.k > 0u && key.n >= 64u && (key.n % 64u) == 0u;
}

inline uint64_t tpc_tensor_va(const ::ge::BlockTpcTensor& t) noexcept {
    return static_cast<uint64_t>(t.base_addr_low) | (static_cast<uint64_t>(t.base_addr_high) << 32u);
}

inline void choose_tpc_2d_box(uint32_t g0, uint32_t g1, uint32_t max_tpcs,
                              uint32_t& out_b0, uint32_t& out_b1) noexcept {
    const uint32_t s0   = std::max(1u, g0);
    const uint32_t s1   = std::max(1u, g1);
    const uint32_t tpcs = std::max(1u, max_tpcs);
    // Prefer splitting dim 1 across TPCs so each TPC reuses L0-cached col scales across rows,
    // while factoring dim 0 when dim 1 alone would leave TPC cores idle.
    uint32_t best_d0 = 1u;
    uint32_t best_d1 = std::min(s1, tpcs);
    uint64_t best_cost = uint64_t(-1);
    for (uint32_t d0 = 1u; d0 <= tpcs; ++d0) {
        if ((tpcs % d0) != 0u) continue;
        const uint32_t d1 = tpcs / d0;
        if (d0 > s0 && d0 > 1u) continue;
        if (d1 > s1 && d1 > 1u) continue;
        const uint32_t b0 = (s0 + d0 - 1u) / d0;
        const uint32_t b1 = (s1 + d1 - 1u) / d1;
        const uint64_t cost = uint64_t(b0) * uint64_t(b1);
        if (cost < best_cost || (cost == best_cost && d1 > best_d1)) {
            best_cost = cost;
            best_d0   = d0;
            best_d1   = d1;
        }
    }
    out_b0 = std::max(1u, (s0 + best_d0 - 1u) / best_d0);
    out_b1 = std::max(1u, (s1 + best_d1 - 1u) / best_d1);
}

// Compile an FP8_143 -> BF16 Gaudi 2 MME descriptor template (`fp8_bias_a = fp8_bias_b = 7`,
// `trans_a = 0`, `trans_b = 1`). Optionally enables `single_engine_independent` for Dual-MME.
inline std::optional<::ge::MmeDescriptorTemplate> compile_fp8_mme_template(
    const ::ge::MmeShapeKey& base_key,
    bool single_engine_independent = false,
    ::ge::MmeMemorySpace mem_b = ::ge::MmeMemorySpace::SRAM,
    std::string* err = nullptr) {
    ::ge::MmeShapeKey key = base_key;
    key.dtype     = ::ge::MmeDType::FP8_143;
    key.out_dtype = ::ge::MmeDType::BF16;
    key.trans_a   = 0u;
    key.trans_b   = 1u;

    ::ge::NativeMmeOptions opts{};
    opts.mem_b                     = mem_b;
    opts.fp8_bias_a                = 7u;
    opts.fp8_bias_b                = 7u;
    opts.fp8_bias_out              = 0u;
    opts.single_engine_independent = single_engine_independent;

    auto res = ::ge::compile_gaudi2_mme_descriptor(key, opts);
    if (!res.ok || res.tmpl.descs.empty()) {
        if (err != nullptr) *err = "fp8_mme compile failed: " + res.error;
        return std::nullopt;
    }
    std::string verr;
    if (!::ge::validate_gaudi2_mme_desc(res.tmpl, &verr, single_engine_independent)) {
        if (err != nullptr) *err = "fp8_mme validate failed: " + verr;
        return std::nullopt;
    }
    return std::move(res.tmpl);
}

// Compile either a BF16 or FP8_143 CompactMoE MME template (optionally `single_engine_independent`).
inline std::optional<::ge::MmeDescriptorTemplate> compile_compact_mme_template(
    const ::ge::MmeShapeKey& key,
    bool fp8_mode,
    bool single_engine_independent = false,
    std::string* err = nullptr) {
    if (fp8_mode) {
        return compile_fp8_mme_template(key, single_engine_independent, ::ge::MmeMemorySpace::SRAM, err);
    }
    ::ge::NativeMmeOptions opts{};
    opts.mem_b                     = ::ge::MmeMemorySpace::SRAM;
    opts.single_engine_independent = single_engine_independent;
    auto res = ::ge::compile_gaudi2_mme_descriptor(key, opts);
    if (!res.ok || res.tmpl.descs.empty()) {
        if (err != nullptr) *err = "bf16_mme compile failed: " + res.error;
        return std::nullopt;
    }
    std::string verr;
    if (!::ge::validate_gaudi2_mme_desc(res.tmpl, &verr, single_engine_independent)) {
        if (err != nullptr) *err = "bf16_mme validate failed: " + verr;
        return std::nullopt;
    }
    return std::move(res.tmpl);
}

// Split a `single_engine_independent` template into dedicated MME engine 0 and engine 1 templates
// so adjacent independent tiles execute concurrently on MME Pair 0 and MME Pair 1.
inline bool split_dual_mme_template(const ::ge::MmeDescriptorTemplate& combined,
                                    ::ge::MmeDescriptorTemplate& out_e0,
                                    ::ge::MmeDescriptorTemplate& out_e1) {
    out_e0 = combined;
    out_e1 = combined;
    out_e0.descs.clear();
    out_e1.descs.clear();
    for (const auto& ed : combined.descs) {
        if (ed.engine_id == 0u) {
            out_e0.descs.push_back(ed);
        } else if (ed.engine_id == 1u) {
            out_e1.descs.push_back(ed);
        }
    }
    if (out_e0.descs.empty() || out_e1.descs.empty()) {
        out_e0.descs.clear();
        out_e1.descs.clear();
        return false;
    }
    out_e0.dwords = out_e0.descs.front().dwords;
    out_e1.dwords = out_e1.descs.front().dwords;
    return true;
}

// Mode 0 (`compute_chan_scale`): computes per-channel PoT `c_code` (u8 [N]) and `c_scale` (FP32 [N])
// from UE8M0 block scales `[K/32, N]`.
// K the per-channel scale scan and the FP8 unpack take: whole 256 wide tiles, or those plus one 64 wide tail (the
// 576 wide side of a TP4-sharded routed expert).
inline constexpr bool fp8_chan_k_ok(uint32_t k_dim) noexcept {
    return k_dim >= 64u && ((k_dim % 256u) == 0u || (k_dim % 256u) == 64u);
}

// SRF 0 of the Mode 0 scan: K / 256 tiles, or 0 for a K with a tail, which makes the kernel scan every scale block
// of `in_scales` dim 0 (K / 32, the tail's two included) instead of 8 a tile.
inline constexpr uint32_t fp8_chan_scan_tiles_k(uint32_t k_dim) noexcept {
    return (k_dim % 256u) == 0u ? k_dim / 256u : 0u;
}

inline ::ge::TpcLaunchParams make_fp8_chan_scale_params(uint64_t kernel_va,
                                                        uint64_t code_hash,
                                                        bool small_vlm,
                                                        uint64_t in_scales_va,
                                                        uint64_t c_code_va,
                                                        uint64_t c_scale_va,
                                                        uint32_t k_dim,
                                                        uint32_t n_dim) {
    const uint32_t tiles_k = fp8_chan_scan_tiles_k(k_dim);
    const uint32_t kb_dim  = k_dim / 32u;
    const uint32_t box0    = std::max(1u, (n_dim + banz::kG2DefaultTpcCores - 1u) / banz::kG2DefaultTpcCores);
    ::ge::TpcLaunchParams p{};
    p.kernel_text_hbm_va = kernel_va;
    p.code_hash          = code_hash;
    p.small_vlm          = small_vlm;
    p.grid_size[0]       = n_dim;
    p.grid_size[1]       = 1u;
    p.box_size[0]        = box0;
    p.box_size[1]        = 1u;
    p.tensors.reserve(5u);
    // t0 (in_packed_w) and t2 (out_sram_f8) are dummies (>=1 elem) in Mode 0.
    p.tensors.push_back(::ge::make_tpc_tensor_2d(in_scales_va, ::ge::kTpcDtUint8, 1u, 1u));
    p.tensors.push_back(::ge::make_tpc_tensor_2d(in_scales_va, ::ge::kTpcDtUint8, kb_dim, n_dim));
    p.tensors.push_back(::ge::make_tpc_tensor_2d(c_code_va, ::ge::kTpcDtUint8, 1u, 1u));
    p.tensors.push_back(::ge::make_tpc_tensor_2d(c_code_va, ::ge::kTpcDtUint8, n_dim, 1u));
    p.tensors.push_back(::ge::make_tpc_tensor_2d(c_scale_va, ::ge::kTpcDtFp32, n_dim, 1u));
    p.srfs = {tiles_k, n_dim, 0u};
    return p;
}

// Modes 1 / 2 (`unpack_sram_f8`): unpacks OCP MXFP4 `[K/2, N]` + UE8M0 `[K/32, N]` + `c_code[N]`
// directly to contiguous 1-byte/weight `FP8_143` `[K, N]` in 48 MiB SRAM.
inline ::ge::TpcLaunchParams make_fp8_unpack_sram_params(uint64_t kernel_va,
                                                         uint64_t code_hash,
                                                         bool small_vlm,
                                                         uint64_t in_packed_w_va,
                                                         uint64_t in_scales_va,
                                                         uint64_t out_sram_f8_va,
                                                         uint64_t c_code_va,
                                                         uint64_t c_scale_va,
                                                         uint32_t k_dim,
                                                         uint32_t n_dim,
                                                         bool is_swz) {
    const uint32_t tiles_k = k_dim / 256u;
    const uint32_t box1    = std::max(1u, (n_dim + banz::kG2DefaultTpcCores - 1u) / banz::kG2DefaultTpcCores);
    ::ge::TpcLaunchParams p{};
    p.kernel_text_hbm_va = kernel_va;
    p.code_hash          = code_hash;
    p.small_vlm          = small_vlm;
    p.grid_size[0]       = tiles_k;
    p.grid_size[1]       = n_dim;
    p.box_size[0]        = tiles_k;
    p.box_size[1]        = box1;
    p.tensors.reserve(5u);
    p.tensors.push_back(::ge::make_tpc_tensor_2d(in_packed_w_va, ::ge::kTpcDtUint8, k_dim / 2u, n_dim));
    p.tensors.push_back(::ge::make_tpc_tensor_2d(in_scales_va, ::ge::kTpcDtUint8, k_dim / 32u, n_dim));
    p.tensors.push_back(::ge::make_tpc_tensor_2d(out_sram_f8_va, ::ge::kTpcDtFp8_143, k_dim, n_dim));
    p.tensors.push_back(::ge::make_tpc_tensor_2d(c_code_va, ::ge::kTpcDtUint8, n_dim, 1u));
    p.tensors.push_back(::ge::make_tpc_tensor_2d(c_scale_va, ::ge::kTpcDtFp32, n_dim, 1u));
    p.srfs = {tiles_k, n_dim, is_swz ? 1u : 2u};
    return p;
}

// Mode 3 (`unpack_sram_f8_dual_w13`): fused dual-matrix SWZ 0x100 unpack of w1 (T0..T3) + w3 (T5..T8)
// into two SRAM banks simultaneously in ONE 24-TPC launch (`grid = {K/256, 2*N}`, `box = {K/256, ceil(2*N/24)}`).
inline ::ge::TpcLaunchParams make_fp8_unpack_sram_dual_w13_params(uint64_t kernel_va,
                                                                  uint64_t code_hash,
                                                                  bool small_vlm,
                                                                  uint64_t w1_packed_va,
                                                                  uint64_t w1_scales_va,
                                                                  uint64_t w1_out_sram_va,
                                                                  uint64_t w1_c_code_va,
                                                                  uint64_t dummy_c_scale_va,
                                                                  uint64_t w3_packed_va,
                                                                  uint64_t w3_scales_va,
                                                                  uint64_t w3_out_sram_va,
                                                                  uint64_t w3_c_code_va,
                                                                  uint32_t k_dim,
                                                                  uint32_t n_dim) {
    const uint32_t tiles_k    = k_dim / 256u;
    const uint32_t total_cols = n_dim * 2u;
    const uint32_t box1       = std::max(1u, (total_cols + banz::kG2DefaultTpcCores - 1u) / banz::kG2DefaultTpcCores);
    ::ge::TpcLaunchParams p{};
    p.kernel_text_hbm_va = kernel_va;
    p.code_hash          = code_hash;
    p.small_vlm          = small_vlm;
    p.grid_size[0]       = tiles_k;
    p.grid_size[1]       = total_cols;
    p.box_size[0]        = tiles_k;
    p.box_size[1]        = box1;
    p.tensors.reserve(9u);
    p.tensors.push_back(::ge::make_tpc_tensor_2d(w1_packed_va,     ::ge::kTpcDtUint8,   k_dim / 2u,  n_dim));
    p.tensors.push_back(::ge::make_tpc_tensor_2d(w1_scales_va,     ::ge::kTpcDtUint8,   k_dim / 32u, n_dim));
    p.tensors.push_back(::ge::make_tpc_tensor_2d(w1_out_sram_va,   ::ge::kTpcDtFp8_143, k_dim,       n_dim));
    p.tensors.push_back(::ge::make_tpc_tensor_2d(w1_c_code_va,     ::ge::kTpcDtUint8,   n_dim,       1u));
    p.tensors.push_back(::ge::make_tpc_tensor_2d(dummy_c_scale_va, ::ge::kTpcDtFp32,    n_dim,       1u));
    p.tensors.push_back(::ge::make_tpc_tensor_2d(w3_packed_va,     ::ge::kTpcDtUint8,   k_dim / 2u,  n_dim));
    p.tensors.push_back(::ge::make_tpc_tensor_2d(w3_scales_va,     ::ge::kTpcDtUint8,   k_dim / 32u, n_dim));
    p.tensors.push_back(::ge::make_tpc_tensor_2d(w3_out_sram_va,   ::ge::kTpcDtFp8_143, k_dim,       n_dim));
    p.tensors.push_back(::ge::make_tpc_tensor_2d(w3_c_code_va,     ::ge::kTpcDtUint8,   n_dim,       1u));
    p.srfs = {tiles_k, n_dim, 3u};
    return p;
}

// Mode 0 (`banz_dsv4_bf16_to_f8_row.o`): dynamic per-row BF16 `[K, T]` -> `FP8_143` `[K, T]` + `row_scale[T]`.
inline ::ge::TpcLaunchParams make_bf16_to_f8_quant_params(uint64_t kernel_va,
                                                          uint64_t code_hash,
                                                          bool small_vlm,
                                                          uint64_t in_bf16_va,
                                                          uint64_t out_f8_va,
                                                          uint64_t row_scale_va,
                                                          uint64_t dummy_col_va,
                                                          uint32_t k_dim,
                                                          uint32_t rows) {
    const uint32_t box0 = std::max(1u, (rows + banz::kG2DefaultTpcCores - 1u) / banz::kG2DefaultTpcCores);
    ::ge::TpcLaunchParams p{};
    p.kernel_text_hbm_va = kernel_va;
    p.code_hash          = code_hash;
    p.small_vlm          = small_vlm;
    p.grid_size[0]       = rows;
    p.grid_size[1]       = 1u;
    p.box_size[0]        = box0;
    p.box_size[1]        = 1u;
    p.tensors.reserve(4u);
    p.tensors.push_back(::ge::make_tpc_tensor_2d(in_bf16_va, ::ge::kTpcDtBf16, k_dim, rows));
    p.tensors.push_back(::ge::make_tpc_tensor_2d(out_f8_va, ::ge::kTpcDtFp8_143, k_dim, rows));
    p.tensors.push_back(::ge::make_tpc_tensor_2d(row_scale_va, ::ge::kTpcDtFp32, rows, 1u));
    p.tensors.push_back(::ge::make_tpc_tensor_2d(dummy_col_va, ::ge::kTpcDtFp32, 1u, 1u));
    p.srfs = {0u, rows, k_dim};
    return p;
}

// Modes 1 / 2 (`banz_dsv4_bf16_to_f8_row.o`): post-MME per-row/per-channel rescale
// `out_bf16[n, t] = (mme_out[n, t] * c_scale[n]) * row_scale[t]` (in-place safe in Mode 1).
inline ::ge::TpcLaunchParams make_f8_post_mme_rescale_params(uint64_t kernel_va,
                                                             uint64_t code_hash,
                                                             bool small_vlm,
                                                             uint64_t in_va,
                                                             uint64_t out_va,
                                                             uint64_t row_scale_va,
                                                             uint64_t col_scale_va,
                                                             uint32_t n_dim,
                                                             uint32_t rows,
                                                             bool f32_in = false) {
    const uint32_t n_chunks = (n_dim + 127u) / 128u;
    uint32_t box0 = 1u;
    uint32_t box1 = 1u;
    choose_tpc_2d_box(n_chunks, rows, banz::kG2DefaultTpcCores, box0, box1);
    ::ge::TpcLaunchParams p{};
    p.kernel_text_hbm_va = kernel_va;
    p.code_hash          = code_hash;
    p.small_vlm          = small_vlm;
    p.grid_size[0]       = n_chunks;
    p.grid_size[1]       = rows;
    p.box_size[0]        = box0;
    p.box_size[1]        = box1;
    p.tensors.reserve(4u);
    p.tensors.push_back(::ge::make_tpc_tensor_2d(in_va, f32_in ? ::ge::kTpcDtFp32 : ::ge::kTpcDtBf16, n_dim, rows));
    p.tensors.push_back(::ge::make_tpc_tensor_2d(out_va, ::ge::kTpcDtBf16, n_dim, rows));
    p.tensors.push_back(::ge::make_tpc_tensor_2d(row_scale_va, ::ge::kTpcDtFp32, rows, 1u));
    p.tensors.push_back(::ge::make_tpc_tensor_2d(col_scale_va, ::ge::kTpcDtFp32, n_dim, 1u));
    p.srfs = {f32_in ? 2u : 1u, rows, n_dim};
    return p;
}

// Batched 3D post-MME rescale across `batch` experts in ONE TPC launch:
// `out_bf16[n, t, b] = (mme_out[n, t, b] * c_scale[n, b]) * row_scale[t, b]`.
inline ::ge::TpcLaunchParams make_f8_post_mme_rescale_batched_params(uint64_t kernel_va,
                                                                     uint64_t code_hash,
                                                                     bool small_vlm,
                                                                     uint64_t in_va,
                                                                     uint64_t out_va,
                                                                     uint64_t row_scale_va,
                                                                     uint64_t col_scale_va,
                                                                     uint32_t col_scale_stride_elems,
                                                                     uint32_t n_dim,
                                                                     uint32_t rows,
                                                                     uint32_t batch,
                                                                     bool f32_in = false) {
    const uint32_t n_chunks = (n_dim + 127u) / 128u;
    const uint32_t box2     = std::max(1u, (batch + banz::kG2DefaultTpcCores - 1u) / banz::kG2DefaultTpcCores);
    ::ge::TpcLaunchParams p{};
    p.kernel_text_hbm_va = kernel_va;
    p.code_hash          = code_hash;
    p.small_vlm          = small_vlm;
    p.grid_size[0]       = n_chunks;
    p.grid_size[1]       = rows;
    p.grid_size[2]       = batch;
    p.box_size[0]        = n_chunks;
    p.box_size[1]        = rows;
    p.box_size[2]        = box2;
    auto mk3d = [](uint64_t va, ::ge::TpcTensorDataType dt, uint32_t d0, uint32_t d1, uint32_t d2) {
        ::ge::BlockTpcTensor t = ::ge::make_tpc_tensor_2d(va, dt, d0, d1);
        t.dim_2_size   = d2;
        t.dim_2_stride = d0 * d1;
        return t;
    };
    ::ge::BlockTpcTensor cs = ::ge::make_tpc_tensor_2d(col_scale_va, ::ge::kTpcDtFp32, n_dim, batch);
    cs.dim_1_stride         = col_scale_stride_elems;
    p.tensors.reserve(4u);
    p.tensors.push_back(mk3d(in_va, f32_in ? ::ge::kTpcDtFp32 : ::ge::kTpcDtBf16, n_dim, rows, batch));
    p.tensors.push_back(mk3d(out_va, ::ge::kTpcDtBf16, n_dim, rows, batch));
    p.tensors.push_back(::ge::make_tpc_tensor_2d(row_scale_va, ::ge::kTpcDtFp32, rows, batch));
    p.tensors.push_back(cs);
    p.srfs = {f32_in ? 2u : 1u, rows, n_dim};
    return p;
}

// Per-rank boot-time table holding `c_code` (u8) and `c_scale` (FP32) for every routed expert
// matrix (`w1`, `w3`, `w2`) across all MoE layers, plus the two FP8 TPC kernels.
// Layout keeps `w1` and `w3` `c_scale` strictly contiguous `[2 * inter]` per expert so post-MME
// up-projection rescale runs in a single contiguous TPC launch per expert.
struct MoeChanScaleTable {
    struct LayerScaleSource {
        int32_t               layer_idx = -1;
        std::vector<uint64_t> up_scale_vas; // [2 * n_local]: w1 then w3 per expert
        std::vector<uint64_t> dn_scale_vas; // [n_local]: w2 per expert
    };

    RoceFp32Kernel unpack_kernel{};
    bool           unpack_borrowed  = false;
    uint64_t       unpack_va        = 0ULL;
    uint64_t       unpack_hash      = 0ULL;
    bool           unpack_small_vlm = false;

    RoceFp32Kernel row_kernel{};
    bool           row_borrowed     = false;
    uint64_t       row_va           = 0ULL;
    uint64_t       row_hash         = 0ULL;
    bool           row_small_vlm    = false;

    bool           kernels_tried            = false;
    bool           kernels_ready            = false;
    bool           prefer_fast_linear_unpack = false;
    bool           prefer_fast_swz_unpack    = false;
    bool           unpack_is_fast_linear     = false;
    bool           unpack_is_fast_swz        = false;

    ::ge::HbmAlloc scale_alloc{};
    uint64_t       epoch            = 0ULL;
    uint32_t       n_local          = 0u;
    uint32_t       hidden           = 0u;
    uint32_t       inter            = 0u;
    uint32_t       num_layers       = 0u;
    bool           ready            = false;
    bool           attempted        = false;

    uint64_t       code_base_va     = 0ULL;
    uint64_t       scale_base_va    = 0ULL;
    uint64_t       w_up_code_stride = 0ULL; // inter: w3's codes follow w1's with no gap (`cc13` is U8 [2 * inter, E])
    uint32_t       w2_k_blocks      = 0u;   // inter / 32 scale blocks along K of `w2` (72 at 2304, 18 at 576)
    uint64_t       w_dn_code_stride = 0ULL; // align_up_256(hidden)
    uint64_t       layer_code_bytes = 0ULL;
    uint64_t       up_scale_stride  = 0ULL; // align_up_256(2 * inter * 4)
    uint64_t       dn_scale_stride  = 0ULL; // align_up_256(hidden * 4)
    uint64_t       layer_scale_bytes = 0ULL;
    uint64_t       total_code_bytes = 0ULL;
    uint64_t       total_scale_bytes = 0ULL;

    std::array<int32_t, 128> layer_slot{};

    MoeChanScaleTable() { layer_slot.fill(-1); }

    bool has_layer(int32_t lid) const noexcept {
        return ready && lid >= 0 && static_cast<size_t>(lid) < layer_slot.size() &&
               layer_slot[static_cast<size_t>(lid)] >= 0;
    }

    uint64_t w1_code_va(int32_t lid, uint32_t l) const noexcept {
        const uint64_t slot = static_cast<uint64_t>(layer_slot[static_cast<size_t>(lid)]);
        return code_base_va + slot * layer_code_bytes + uint64_t(l) * 2ULL * w_up_code_stride;
    }

    uint64_t w3_code_va(int32_t lid, uint32_t l) const noexcept {
        return w1_code_va(lid, l) + w_up_code_stride;
    }

    uint64_t w2_code_va(int32_t lid, uint32_t l) const noexcept {
        const uint64_t slot = static_cast<uint64_t>(layer_slot[static_cast<size_t>(lid)]);
        const uint64_t up_block = uint64_t(n_local) * 2ULL * w_up_code_stride;
        return code_base_va + slot * layer_code_bytes + up_block + uint64_t(l) * w_dn_code_stride;
    }

    // Contiguous `[2 * inter]` FP32 scales: `[0..inter)` = w1, `[inter..2*inter)` = w3.
    uint64_t up_scale_va(int32_t lid, uint32_t l) const noexcept {
        const uint64_t slot = static_cast<uint64_t>(layer_slot[static_cast<size_t>(lid)]);
        return scale_base_va + slot * layer_scale_bytes + uint64_t(l) * up_scale_stride;
    }

    uint64_t w1_scale_va(int32_t lid, uint32_t l) const noexcept {
        return up_scale_va(lid, l);
    }

    uint64_t w3_scale_va(int32_t lid, uint32_t l) const noexcept {
        return up_scale_va(lid, l) + uint64_t(inter) * sizeof(float);
    }

    uint64_t w2_scale_va(int32_t lid, uint32_t l) const noexcept {
        const uint64_t slot = static_cast<uint64_t>(layer_slot[static_cast<size_t>(lid)]);
        const uint64_t up_block = uint64_t(n_local) * up_scale_stride;
        return scale_base_va + slot * layer_scale_bytes + up_block + uint64_t(l) * dn_scale_stride;
    }

    // The table's strides and sizes for `in_n_local` experts a layer of [in_inter, in_hidden] (no device touched):
    // 96 x 2304 on an EP4 pack, 384 x 576 on a TP4-sharded one.
    void set_geometry(uint32_t in_n_local, uint32_t in_hidden, uint32_t in_inter, uint32_t in_num_layers) noexcept {
        n_local          = in_n_local;
        hidden           = in_hidden;
        inter            = in_inter;
        num_layers       = in_num_layers;
        // One expert's codes are w1 then w3, `inter` each with no pad: the chains read them as one dense
        // U8 [2 * inter, E] tensor. (An intermediate of n x 256 gave the same stride when it was rounded up.)
        w_up_code_stride = inter;
        w2_k_blocks      = inter / 32u;
        w_dn_code_stride = detail::align_up_256(hidden);
        layer_code_bytes = detail::align_up_256(
            uint64_t(n_local) * (2ULL * w_up_code_stride + w_dn_code_stride));

        up_scale_stride   = detail::align_up_256(uint64_t(2u * inter) * sizeof(float));
        dn_scale_stride   = detail::align_up_256(uint64_t(hidden) * sizeof(float));
        layer_scale_bytes = detail::align_up_256(
            uint64_t(n_local) * (up_scale_stride + dn_scale_stride));

        total_code_bytes  = detail::align_up_256(uint64_t(num_layers) * layer_code_bytes);
        total_scale_bytes = detail::align_up_256(uint64_t(num_layers) * layer_scale_bytes);
    }

    bool ensure_kernels(::ge::DirectScalCard& dev, RankDriver& d, const std::string& elfs_dir,
                        std::string* err) {
        if (kernels_ready) return true;
        if (kernels_tried) return false;
        kernels_tried = true;

        auto load_or_borrow = [&](const char* reg_name, const char* file_name,
                                  RoceFp32Kernel& dst, bool& borrowed,
                                  uint64_t& va, uint64_t& hash, bool& small_vlm) -> bool {
            if (const ::ge::TpcKernelSlot* slot = d.executor().tpc_registry().find(reg_name)) {
                borrowed  = true;
                va        = slot->hbm_va;
                hash      = slot->code_hash != 0ULL ? slot->code_hash : slot->fnv1a_hash;
                small_vlm = slot->image.small_vlm;
                return true;
            }
            std::string lerr;
            if (!load_roce_kernel_file(dev, elfs_dir, file_name, dst, lerr)) {
                if (err != nullptr) *err = std::string("fp8_moe_mme: ") + lerr;
                return false;
            }
            borrowed  = false;
            va        = dst.dev_va();
            hash      = dst.code_hash;
            small_vlm = dst.small_vlm;
            return true;
        };

        const char* const unpack_name = prefer_fast_linear_unpack
                                            ? kDsv41Fp8UnpackFastKernelName
                                            : (prefer_fast_swz_unpack ? kDsv41Fp8UnpackFastSwzKernelName
                                                                      : kDsv41Fp8UnpackKernelName);
        const char* const unpack_file = prefer_fast_linear_unpack
                                            ? kDsv41Fp8UnpackFastKernelFile
                                            : (prefer_fast_swz_unpack ? kDsv41Fp8UnpackFastSwzKernelFile
                                                                      : kDsv41Fp8UnpackKernelFile);
        if (!load_or_borrow(unpack_name, unpack_file,
                            unpack_kernel, unpack_borrowed, unpack_va, unpack_hash, unpack_small_vlm)) {
            return false;
        }
        unpack_is_fast_linear = prefer_fast_linear_unpack;
        unpack_is_fast_swz    = !prefer_fast_linear_unpack && prefer_fast_swz_unpack;
        if (!load_or_borrow(kDsv41Bf16ToF8KernelName, kDsv41Bf16ToF8KernelFile,
                            row_kernel, row_borrowed, row_va, row_hash, row_small_vlm)) {
            if (!unpack_borrowed && unpack_kernel.text_alloc.valid() && dev.is_open()) {
                dev.free_hbm(unpack_kernel.text_alloc);
            }
            unpack_kernel = RoceFp32Kernel{};
            unpack_va     = 0ULL;
            return false;
        }
        kernels_ready = true;
        return true;
    }

    void free_table(::ge::DirectScalCard& dev) noexcept {
        if (scale_alloc.valid() && dev.is_open()) {
            dev.free_hbm(scale_alloc);
        }
        scale_alloc       = ::ge::HbmAlloc{};
        code_base_va      = 0ULL;
        scale_base_va     = 0ULL;
        total_code_bytes  = 0ULL;
        total_scale_bytes = 0ULL;
        num_layers        = 0u;
        ready             = false;
        layer_slot.fill(-1);
    }

    void clear(::ge::DirectScalCard& dev) noexcept {
        free_table(dev);
        if (dev.is_open()) {
            if (!unpack_borrowed && unpack_kernel.text_alloc.valid()) dev.free_hbm(unpack_kernel.text_alloc);
            if (!row_borrowed && row_kernel.text_alloc.valid()) dev.free_hbm(row_kernel.text_alloc);
        }
        unpack_kernel = RoceFp32Kernel{};
        row_kernel    = RoceFp32Kernel{};
        unpack_va     = 0ULL;
        row_va        = 0ULL;
        kernels_tried            = false;
        kernels_ready            = false;
        unpack_is_fast_linear    = false;
        unpack_is_fast_swz       = false;
        attempted     = false;
        epoch         = 0ULL;
    }

    bool ensure_initialized(::ge::DirectScalCard& dev,
                            RankDriver& d,
                            const std::string& elfs_dir,
                            uint32_t in_n_local,
                            uint32_t in_hidden,
                            uint32_t in_inter,
                            const std::vector<LayerScaleSource>& sources,
                            uint32_t rank,
                            std::string* err) {
        const uint64_t cur_epoch = dev.kernel_epoch();
        if (ready && epoch == cur_epoch && n_local == in_n_local &&
            hidden == in_hidden && inter == in_inter) {
            bool all_covered = !sources.empty();
            for (const auto& s : sources) {
                if (!has_layer(s.layer_idx)) {
                    all_covered = false;
                    break;
                }
            }
            if (all_covered) return true;
        }
        if (attempted && epoch == cur_epoch && !ready) return false;

        free_table(dev);
        attempted = true;
        epoch     = cur_epoch;

        if (sources.empty() || in_n_local == 0u || in_hidden == 0u || (in_hidden % 256u) != 0u ||
            !fp8_chan_k_ok(in_inter)) {
            if (err != nullptr) {
                *err = "fp8_moe_mme: invalid expert dimensions (hidden must be n x 256, the intermediate n x 256 or "
                       "n x 256 + 64)";
            }
            return false;
        }
        if (!ensure_kernels(dev, d, elfs_dir, err)) {
            return false;
        }

        set_geometry(in_n_local, in_hidden, in_inter, static_cast<uint32_t>(sources.size()));
        const uint64_t total_bytes = detail::align_up_256(total_code_bytes + total_scale_bytes);

        scale_alloc = dev.alloc_hbm(total_bytes, err);
        if (!scale_alloc.valid()) {
            free_table(dev);
            return false;
        }
        code_base_va  = scale_alloc.dev_va;
        scale_base_va = scale_alloc.dev_va + total_code_bytes;

        layer_slot.fill(-1);
        for (size_t si = 0u; si < sources.size(); ++si) {
            const int32_t lid = sources[si].layer_idx;
            if (lid < 0 || static_cast<size_t>(lid) >= layer_slot.size() ||
                sources[si].up_scale_vas.size() != size_t(2u * n_local) ||
                sources[si].dn_scale_vas.size() != size_t(n_local)) {
                if (err != nullptr) *err = "fp8_moe_mme: invalid layer scale source metadata";
                free_table(dev);
                return false;
            }
            layer_slot[static_cast<size_t>(lid)] = static_cast<int32_t>(si);
        }

        const auto t0 = std::chrono::steady_clock::now();
        ::ge::ChainBuildOptions init_opts{};
        init_opts.in_chain_sob_reset           = true;
        init_opts.enable_qman_delta_compaction = false;
        init_opts.enable_qman_compaction       = true;

        std::vector<::ge::ChainOpSpec> chunk_ops;
        constexpr size_t kMaxChunkOps = 128u;
        chunk_ops.reserve(kMaxChunkOps);

        auto flush_chunk = [&]() -> bool {
            if (chunk_ops.empty()) return true;
            if (dev.has_qman_chain_sync()) {
                std::string cerr;
                if (dev.launch_temp_chain_sync(chunk_ops, init_opts, &cerr, 10000.0)) {
                    chunk_ops.clear();
                    return true;
                }
                if (dev.poisoned()) {
                    if (err != nullptr) *err = "fp8_moe_mme: Mode 0 chain poisoned device: " + cerr;
                    return false;
                }
            }
            for (const auto& op : chunk_ops) {
                if (!dev.launch_tpc_sync(op.tpc, nullptr, err)) return false;
            }
            chunk_ops.clear();
            return true;
        };

        auto enqueue_mode0 = [&](uint64_t in_sc_va, uint64_t cc_va, uint64_t cs_va,
                                 uint32_t k_dim, uint32_t n_dim) -> bool {
            ::ge::ChainOpSpec cop{};
            cop.engine_group = ::ge::kScalGroupTpc;
            cop.wait_before  = ::ge::ChainBarrierMode::kNone;
            if (!chunk_ops.empty()) {
                cop.flags = static_cast<uint8_t>(cop.flags | ::ge::kChainOpSameGroupAsPrev);
            }
            cop.tpc = make_fp8_chan_scale_params(unpack_va, unpack_hash, unpack_small_vlm,
                                                 in_sc_va, cc_va, cs_va, k_dim, n_dim);
            chunk_ops.push_back(std::move(cop));
            if (chunk_ops.size() >= kMaxChunkOps) {
                return flush_chunk();
            }
            return true;
        };

        for (const auto& src : sources) {
            const int32_t lid = src.layer_idx;
            for (uint32_t l = 0u; l < n_local; ++l) {
                if (!enqueue_mode0(src.up_scale_vas[2u * l], w1_code_va(lid, l), w1_scale_va(lid, l),
                                   hidden, inter) ||
                    !enqueue_mode0(src.up_scale_vas[2u * l + 1u], w3_code_va(lid, l), w3_scale_va(lid, l),
                                   hidden, inter) ||
                    !enqueue_mode0(src.dn_scale_vas[l], w2_code_va(lid, l), w2_scale_va(lid, l),
                                   inter, hidden)) {
                    free_table(dev);
                    return false;
                }
            }
        }
        if (!flush_chunk()) {
            free_table(dev);
            return false;
        }

        ready = true;
        if (rank == 0u) {
            const double ms = std::chrono::duration<double, std::milli>(
                                  std::chrono::steady_clock::now() - t0)
                                  .count();
            std::fprintf(stderr,
                         "[INFO] dsv41 fp8_moe_mme: PoT per-channel scale table ready "
                         "(layers=%u, local_e=%u, H=%u, I=%u, c_code=%.2f MiB, c_scale=%.2f MiB, "
                         "total=%.2f MiB, init=%.1f ms)\n",
                         num_layers, n_local, hidden, inter,
                         static_cast<double>(total_code_bytes) / (1024.0 * 1024.0),
                         static_cast<double>(total_scale_bytes) / (1024.0 * 1024.0),
                         static_cast<double>(total_bytes) / (1024.0 * 1024.0), ms);
        }
        return true;
    }
};

} // namespace banz::dsv41

namespace banz::dsv41_weights {
using ::banz::dsv41::MoeChanScaleTable;
using ::banz::dsv41::a2_sram_unpack_on;
using ::banz::dsv41::choose_tpc_2d_box;
using ::banz::dsv41::compile_compact_mme_template;
using ::banz::dsv41::compile_fp8_mme_template;
using ::banz::dsv41::dual_mme_on;
using ::banz::dsv41::dual_mme_shape_eligible;
using ::banz::dsv41::fast5_swz_on;
using ::banz::dsv41::fp8_moe_mme_on;
using ::banz::dsv41::kDsv41Bf16ToF8KernelFile;
using ::banz::dsv41::kDsv41Bf16ToF8KernelName;
using ::banz::dsv41::kDsv41Fp8UnpackFastKernelFile;
using ::banz::dsv41::kDsv41Fp8UnpackFastKernelName;
using ::banz::dsv41::kDsv41Fp8UnpackFastSwzKernelFile;
using ::banz::dsv41::kDsv41Fp8UnpackFastSwzKernelName;
using ::banz::dsv41::kDsv41Fp8UnpackKernelFile;
using ::banz::dsv41::kDsv41Fp8UnpackKernelName;
using ::banz::dsv41::make_bf16_to_f8_quant_params;
using ::banz::dsv41::make_f8_post_mme_rescale_params;
using ::banz::dsv41::make_fp8_chan_scale_params;
using ::banz::dsv41::make_fp8_unpack_sram_params;
using ::banz::dsv41::split_dual_mme_template;
using ::banz::dsv41::tpc_tensor_va;
} // namespace banz::dsv41_weights
