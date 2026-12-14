// SPDX-License-Identifier: Apache-2.0
// Clean-Room Native Gaudi 2 MME Hardware Descriptor Compiler (`native_mme_desc.hpp`).
// Synthesizes 182-dword (728-byte) Gaudi 2 MME descriptors directly from mathematical
// GEMM/BGEMM shape parameters without linking or invoking libSynapse.so / banz_dump_mme.

#pragma once

#include "banz/mme_cache.hpp"

#include <array>
#include <cstdint>
#include <optional>
#include <string>

namespace ge {

// Gaudi 2 MME physical geometry configurations across the 2 Master/Slave pairs
// (4 physical MME cores: engine_id 0 = MME0+MME1, engine_id 1 = MME2+MME3).
enum class MmeGeometry : uint8_t {
    Auto             = 0, // Automatically select geometry from (M, K, N, batch, dtype)
    Sym2x2_W         = 1, // 2x2 symmetric, engines split N (256M x 512N per step)
    Sym2x2_H         = 2, // 2x2 symmetric, engines split M (512M x 256N per step)
    Wide4x1          = 3, // 4xw wide, engines split N (128M x 1024N per step)
    Tall1x4          = 4, // 4xh tall, engines split M (1024M x 128N per step)
    Small2x1_Bgemm4x = 5, // 2x1 / BGEMM 4x (64M x 128N per core, 4x batch concurrency)
    Sym2x2_Bgemm2x   = 6, // 2x2 / BGEMM 2x (256M x 256N per pair, 2x batch concurrency)
    Tall1x2          = 7, // 1x2 tall-narrow (256M x 64N per core, 4x batch concurrency)
};

// Tensor memory placement hint (HBM vs on-chip SRAM).
enum class MmeMemorySpace : uint8_t {
    HBM  = 0,
    SRAM = 1,
};

// Compilation knobs for clean-room native Gaudi 2 MME descriptor synthesis.
struct NativeMmeOptions {
    MmeGeometry    geometry           = MmeGeometry::Auto;
    MmeMemorySpace mem_a              = MmeMemorySpace::HBM;
    MmeMemorySpace mem_b              = MmeMemorySpace::HBM;
    MmeMemorySpace mem_c              = MmeMemorySpace::HBM;
    uint32_t       rate_limiter       = kGaudi2MmeDefaultRateLimiter; // 0x00040404
    bool           enable_sb_reuse    = true;
    bool           enable_rmw_bf16_add = false;
    uint8_t        fp8_bias_a         = 0; // 0 => auto (7 for FP8_143, 15 for FP8_152)
    uint8_t        fp8_bias_b         = 0; // 0 => auto
    uint8_t        fp8_bias_out       = 0; // 0 => auto (0 for BF16/FP32, 7/15 for FP8)
    bool           single_engine_independent = false; // Wide4x1 n_step=512, eng_col=0, a_reused=1 for independent 2-MME even/odd experts
};

// Decoded view of a 22-dword Gaudi 2 MME tensor descriptor (A, B, or Cout).
struct DecodedMmeTensor {
    std::array<uint32_t, 5> valid_elements{};
    std::array<int32_t, 5>  loop_stride{};
    std::array<uint32_t, 4> roi_size{};
    std::array<int32_t, 4>  spatial_strides{};
    std::array<int32_t, 4>  start_offset{};
};

// Decoded structural view of a 182-dword Gaudi 2 MME hardware descriptor.
struct DecodedMmeDesc {
    // Base addresses (64-bit; zeroed in templates prior to runtime patch_into).
    uint64_t base_cout1 = 0;
    uint64_t base_cout0 = 0;
    uint64_t base_a     = 0;
    uint64_t base_b     = 0;

    // Brains (dw[8..9]).
    uint32_t brains_lo = 0;
    uint32_t brains_hi = 0;
    uint8_t  brain_agu_a    = 0;
    uint8_t  brain_agu_b    = 0;
    uint8_t  brain_agu_out0 = 0;
    uint8_t  brain_agu_out1 = 0;
    uint8_t  brain_eu       = 0;
    uint8_t  brain_ap       = 0;

    // Header (dw[10..11]).
    uint32_t header_lo = 0;
    uint32_t header_hi = 0;
    bool     trans_a_hw       = false;
    bool     trans_b_hw       = false;
    bool     accum_en         = false;
    uint8_t  roll_accums      = 0;
    uint8_t  agu_reads_a      = 0;
    uint8_t  agu_reads_b      = 0;
    bool     double_accums_inv = false;
    bool     store_en0        = false;
    bool     store_en1        = false;
    uint8_t  dtype_in_hw      = 0;
    uint8_t  dtype_out_hw     = 0;
    bool     hx2              = false;
    uint8_t  partial_h_loop_a = 0;
    uint8_t  partial_h_loop_b = 0;

    // EU master/slave routing control (dw[12..13]).
    uint32_t eus_master = 0;
    uint32_t eus_slave  = 0;

    // Tensor descriptors (dw[14..79]).
    DecodedMmeTensor tensor_a{};
    DecodedMmeTensor tensor_b{};
    DecodedMmeTensor tensor_c{};

    // Sync object (dw[80..84]).
    std::array<uint32_t, 5> sync_obj{};

    // AGU offsets: agu_in[port 0..4][0=master,1=slave][dim 0..4], agu_out[port 0..1][0..1][0..4].
    std::array<std::array<std::array<int32_t, 5>, 2>, 5> agu_in{};
    std::array<std::array<std::array<int32_t, 5>, 2>, 2> agu_out{};

    // Spatial sizes minus 1 (dw[135], dw[136], dw[157]).
    uint32_t spatial_m1_a    = 0;
    uint32_t spatial_m1_b    = 0;
    uint32_t spatial_m1_cout = 0;

    // Loop control (dw[158..163]).
    std::array<uint8_t, 4>  conv_size_m1{};
    std::array<uint16_t, 4> conv_assoc{};
    uint16_t outer_assoc       = 0;
    uint8_t  outer_size_m1     = 0;
    uint32_t num_iterations_m1 = 0;
    uint32_t sb_repeat         = 0;

    // Tail config (dw[164..169]).
    uint32_t fp8_bias     = 0;
    uint32_t rate_limiter = 0;
    uint32_t user_data    = 0;
    uint32_t perf_evt_in  = 0;
    uint32_t perf_evt_out = 0;
    uint32_t pcu          = 0;
};

// Compilation result carrying the synthesized template and tiling metadata.
struct NativeMmeCompileResult {
    bool                  ok                = false;
    MmeGeometry           selected_geometry = MmeGeometry::Auto;
    uint32_t              num_activations   = 0;
    uint32_t              k_splits          = 1;
    MmeDescriptorTemplate tmpl{};
    std::string           error;
};

// Maps MmeDType to the 4-bit Gaudi 2 MME hardware data type encoding.
uint8_t gaudi2_mme_hw_dtype(MmeDType dt) noexcept;

// Returns the element byte width (1, 2, or 4) for MmeDType.
uint32_t gaudi2_mme_dtype_bytes(MmeDType dt) noexcept;

// Returns a human-readable name for MmeGeometry.
const char* mme_geometry_name(MmeGeometry geo) noexcept;

// Selects the Gaudi 2 MME geometry matching Gaudi 2 EU/port/batch tiling rules.
MmeGeometry select_gaudi2_mme_geometry(const MmeShapeKey& key) noexcept;

// Wave 23 Exotic Lever 1A: Split-K `batch=2/4` BGEMM helper for narrow high-K projections.
// Returns `4` (`Small2x1_Bgemm4x`, waking all 4 MME cores) when `N <= 128 && K >= 4096 && K % 4 == 0`
// (and `M <= 128`), `2` (`Sym2x2_Bgemm2x`, waking Pair 1) when `N <= 256 && K >= 4096 && K % 2 == 0`
// (and `M <= 256`), or `1` when ineligible.
inline constexpr uint32_t splitk_bgemm_batch_factor(uint32_t k, uint32_t n, uint32_t m = 1u) noexcept {
    if (n == 0u || k < 4096u || m == 0u) return 1u;
    if (n <= 128u && m <= 128u && (k % 4u) == 0u) return 4u;
    if (n <= 256u && m <= 256u && (k % 2u) == 0u) return 2u;
    return 1u;
}

// Returns true iff `(K, N)` (and optional `M`, default 1) is eligible for Split-K `batch=2/4` BGEMM.
inline constexpr bool can_use_splitk_bgemm(uint32_t k, uint32_t n, uint32_t m = 1u) noexcept {
    return splitk_bgemm_batch_factor(k, n, m) > 1u;
}

// Converts an eligible 2D GEMM shape (`base.batch <= 1`) into its Split-K BGEMM shape
// `[split_k, M, K / split_k, N]`. Returns `std::nullopt` if already batched or ineligible.
inline std::optional<MmeShapeKey> make_splitk_bgemm_shape(const MmeShapeKey& base,
                                                          uint32_t* out_split_k = nullptr) noexcept {
    if (base.batch > 1u) {
        if (out_split_k) *out_split_k = 1u;
        return std::nullopt;
    }
    const uint32_t sk = splitk_bgemm_batch_factor(base.k, base.n, base.m);
    if (sk <= 1u) {
        if (out_split_k) *out_split_k = 1u;
        return std::nullopt;
    }
    MmeShapeKey bg = base;
    bg.k     = base.k / sk;
    bg.batch = sk;
    if (out_split_k) *out_split_k = sk;
    return bg;
}

// Compiles a Gaudi 2 MME hardware descriptor template (all activations x engines 0..1)
// cleanly from mathematical GEMM/BGEMM shape parameters.
NativeMmeCompileResult compile_gaudi2_mme_descriptor(
    const MmeShapeKey& key,
    const NativeMmeOptions& opts = {});

// Offline alternative for partial tiles, small batched attention and two-axis
// scratch-buffer reuse in prefill. Validate against a golden before use.
NativeMmeCompileResult compile_gaudi2_mme_compact_tail(
    const MmeShapeKey& key, const NativeMmeOptions& opts = {});

// Opt-in wide BF16 decode. Unrelated shapes retain the supplied layout policy.
NativeMmeCompileResult compile_gaudi2_mme_wide_decode(
    const MmeShapeKey& key, const NativeMmeOptions& opts, bool compact_tail);

// Convenience wrapper returning std::optional<MmeDescriptorTemplate>.
std::optional<MmeDescriptorTemplate> synthesize_gaudi2_mme_template(
    const MmeShapeKey& key,
    const NativeMmeOptions& opts = {});

// Decodes a raw 182-dword Gaudi 2 MME descriptor into named structural fields.
DecodedMmeDesc decode_gaudi2_mme_desc(
    const std::array<uint32_t, kGaudi2MmeDescDwords>& dw) noexcept;

// Structural sanity validator for synthesized or cached Gaudi 2 MME templates
// (verifies engine IDs, address indices, dtypes, AGU port masks, K-split accumulation
// consistency, zeroed base addresses, and reserved tail dwords).
bool validate_gaudi2_mme_desc(
    const MmeDescriptorTemplate& tmpl,
    std::string* err_out = nullptr,
    bool single_engine_independent = false) noexcept;

} // namespace ge
