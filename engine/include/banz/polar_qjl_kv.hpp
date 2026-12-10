// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: Clean-Room 3-Bit / 2-Bit Randomized FWHT Scalar + 1-Bit QJL
// Residual KV Cache Reference Codec (`namespace banz`).
//
// NOTE (CPU reference codec): This implementation allocates small per-call scratch
// vectors on the host heap for clarity and thread safety; device/TPC hot-path
// kernels use pre-allocated SRAM/stack buffers.
//
// Model dimension fit (P2-19):
//   - Qwen4 (`head_dim = 256`): supported directly as a single power-of-2 vector.
//   - GLM-5.3 MLA (`576 = 512 + 64`): encode as two separate vectors (`512` latent
//     compressed via this codec + `64` RoPE kept in BF16 or FP8).
//
// Mathematical basis (published literature, clean-room implementation):
//   1. Subsampled/full Randomized Hadamard Transform (SRHT): orthonormal `P_1`
//      (`H_d D_2 H_d D_1` or `H_d D_1`, where `H_d` is normalized by `1/sqrt(d)`
//      and `D_k` are deterministic Rademacher `{-1, +1}` diagonal matrices from
//      SplitMix64) flattens heavy-outlier KV channels into approximately spherical
//      / isotropic Gaussian marginals.
//   2. Per-coordinate symmetric Lloyd-Max optimal quantization (Lloyd, 1957;
//      Max, 1960 Table 1 for `N(0, 1)`, plus converged `S^{63}` and `S^{127}`
//      Beta marginals for `d <= 64` and `d == 128`) at 3 bits (8 levels) or 2 bits
//      (4 levels), with closed-form optimal per-vector FP16 scale `g`
//      (`g = <z, c> / <c, c>`, zero extra metadata bytes).
//   3. Optional 1-bit Quantized Johnson-Lindenstrauss (QJL; Zandieh et al.) sign
//      sketch of the true quantization residual `r = x - x_hat` under an
//      independent orthonormal SRHT `P_2`:
//        `s = sign(P_2 r) in {-1, +1}^d`, `||r||_2` stored in IEEE-754 FP16.
//      Important statistical caveat (P2-17):
//        Price's / Grothendieck's sign identity
//          `E[<q, x_hat> + sqrt(pi/2) / d * ||r||_2 * <R q, s>] = <q, x>`
//        (where `R = sqrt(d) * P_2`, so `<R q, s> / d == <P_2 q, s> / sqrt(d)`)
//        is EXACT for i.i.d. Gaussian projection matrices `R`. With a randomized
//        Hadamard rotation (`SRHT`), coordinate marginals are APPROXIMATELY
//        Gaussian, and near-unbiasedness holds in expectation over random
//        Rademacher seeds (not for a single adversarial vector under one fixed seed).
//      Replacing `sqrt(pi/2)` with `sqrt(2/pi)` yields the MMSE shrinkage scale
//      from the exact same packed bit representation.
//
// Permanent <= 4-bit KV policy (P0-3):
//   - `PolarQjlConfig::enforce_4bit_policy` defaults to `true`, requiring
//     `total_bytes * 8 <= dim * 4` (`<= 4.000 bits/elem` INCLUDING FP16 norms).
//   - Byte budgets at `d = 128` (vs 256 B BF16):
//       * Pure3Bit:     48 B codes +  0 B QJL + 2 B FP16 = 50 B (3.125 b/elem, 5.12x) [ALLOWED]
//       * Bit2PlusQjl1: 32 B codes + 16 B QJL + 4 B FP16 = 52 B (3.250 b/elem, 4.92x) [ALLOWED]
//       * Pure2Bit:     32 B codes +  0 B QJL + 2 B FP16 = 34 B (2.125 b/elem, 7.53x) [ALLOWED]
//       * Bit3PlusQjl1: 48 B codes + 16 B QJL + 4 B FP16 = 68 B (4.250 b/elem, 3.76x) [GATED OFF]
//         (At `d = 256`: 132 B = 4.125 b/elem; exceeds 4 b/elem for ALL `d`. Requires
//         explicit `enforce_4bit_policy = false` for offline diagnostics only.)

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace banz {

/// Supported bit-budget configurations for [`PolarQjlKvCodec`].
enum class PolarQjlMode : uint8_t {
    /// 3-bit Lloyd-Max FWHT codes + 1x FP16 scale (`50 B` = `3.125 b/elem` at `d=128`).
    Pure3Bit = 0,
    /// 3-bit Lloyd-Max FWHT codes + 1-bit QJL sign sketch + 2x FP16 norms (`68 B` = `4.25 b/elem` at `d=128`).
    /// Exceeds the permanent `<= 4-bit` KV policy for every `dim`; gated OFF unless
    /// `PolarQjlConfig::enforce_4bit_policy = false` (offline diagnostics only).
    Bit3PlusQjl1 = 1,
    /// 2-bit Lloyd-Max FWHT codes + 1-bit QJL sign sketch + 2x FP16 norms (`52 B` = `3.25 b/elem` at `d=128`).
    Bit2PlusQjl1 = 2,
    /// 2-bit Lloyd-Max FWHT codes + 1x FP16 scale (`34 B` = `2.125 b/elem` at `d=128`).
    Pure2Bit = 3,
};

/// Exact supported head-dimension bounds (must be power of 2 so FWHT & 8-elem packing align).
inline constexpr uint32_t kPolarQjlMinDim = 8u;
inline constexpr uint32_t kPolarQjlMaxDim = 4096u;

/// Permanent project-wide KV cache density ceiling (bits/element, including metadata norms).
inline constexpr uint32_t kPolarQjlMaxPolicyBitsPerElem = 4u;

/// Maximum finite IEEE-754 binary16 (FP16) representable magnitude.
inline constexpr float kPolarQjlFp16MaxFinite = 65504.0f;

/// Default deterministic SplitMix64 seed (`"BANZQJL1"` in ASCII).
inline constexpr uint64_t kPolarQjlDefaultSeed = 0x42414E5A514A4C31ULL;

/// Converged symmetric 8-level (3-bit) Lloyd-Max centroids for `sqrt(d) * u_i`, `u ~ Unif(S^{63})`.
/// Distortion: `MSE = 0.0333909`, `sqrt(1 - MSE) = 0.9831628`.
inline constexpr std::array<float, 8> kSphere64LloydMax3Bit = {
    -2.1120551f, -1.3302463f, -0.7514544f, -0.2440803f,
     0.2440803f,  0.7514544f,  1.3302463f,  2.1120551f,
};

/// Converged symmetric 8-level (3-bit) Lloyd-Max centroids for `sqrt(d) * u_i`, `u ~ Unif(S^{127})`.
/// Distortion: `MSE = 0.0339660`, `sqrt(1 - MSE) = 0.9828703`.
inline constexpr std::array<float, 8> kSphere128LloydMax3Bit = {
    -2.1321725f, -1.3374273f, -0.7540621f, -0.2447292f,
     0.2447292f,  0.7540621f,  1.3374273f,  2.1321725f,
};

/// Exact symmetric 8-level (3-bit) Lloyd-Max centroids for `N(0, 1)` (Max, 1960 Table 1;
/// analytic fixed point converged to `< 1e-14`).
/// Distortion: `MSE = 0.0345478`, `sqrt(1 - MSE) = 0.9825743`.
inline constexpr std::array<float, 8> kGaussianLloydMax3Bit = {
    -2.1519457f, -1.3439093f, -0.7560053f, -0.2450942f,
     0.2450942f,  0.7560053f,  1.3439093f,  2.1519457f,
};

/// Converged symmetric 4-level (2-bit) Lloyd-Max centroids for `sqrt(d) * u_i`, `u ~ Unif(S^{63})`.
/// Distortion: `MSE = 0.1145258`, `sqrt(1 - MSE) = 0.9409964`.
inline constexpr std::array<float, 4> kSphere64LloydMax2Bit = {
    -1.5001736f, -0.4522182f, 0.4522182f, 1.5001736f,
};

/// Converged symmetric 4-level (2-bit) Lloyd-Max centroids for `sqrt(d) * u_i`, `u ~ Unif(S^{127})`.
/// Distortion: `MSE = 0.1160001`, `sqrt(1 - MSE) = 0.9402127`.
inline constexpr std::array<float, 4> kSphere128LloydMax2Bit = {
    -1.5052539f, -0.4524832f, 0.4524832f, 1.5052539f,
};

/// Exact symmetric 4-level (2-bit) Lloyd-Max centroids for `N(0, 1)` (Max, 1960 Table 1;
/// analytic fixed point converged to `< 1e-14`).
/// Distortion: `MSE = 0.1174818`, `sqrt(1 - MSE) = 0.9394244`.
inline constexpr std::array<float, 4> kGaussianLloydMax2Bit = {
    -1.5104176f, -0.4527800f, 0.4527800f, 1.5104176f,
};

/// Byte/bit accounting for a single quantized KV head vector of length `dim`.
struct PolarQjlBitBudget {
    uint32_t     dim                   = 0u;
    PolarQjlMode mode                  = PolarQjlMode::Pure3Bit;
    uint32_t     primary_bits          = 0u;
    bool         has_qjl_residual      = false;
    bool         within_4bit_kv_policy = false; // Exact `total_bytes * 8 <= dim * 4`
    size_t       code_bytes            = 0u;
    size_t       qjl_sign_bytes        = 0u;
    size_t       norm_bytes            = 0u;
    size_t       total_bytes           = 0u;
    size_t       bf16_bytes            = 0u;
    double       bits_per_elem         = 0.0;
    double       compression_vs_bf16   = 0.0;
};

/// Configuration knobs for [`PolarQjlKvCodec`].
struct PolarQjlConfig {
    /// Defaults to policy-compliant `Pure3Bit` (`3.125 b/elem` at `d = 128`).
    PolarQjlMode mode                      = PolarQjlMode::Pure3Bit;
    uint64_t     seed                      = kPolarQjlDefaultSeed;
    /// Enables closed-form per-vector gain search (`g = <z, c> / <c, c>`) stored inside
    /// the single FP16 primary scale (zero extra metadata bytes).
    bool         optimize_per_vector_scale = true;
    /// Uses 2-round randomized Hadamard `H_d D_2 H_d D_1` for isotropic smoothing across
    /// both coordinate-aligned outliers and Hadamard-aligned vectors.
    bool         double_fwht_rotation      = true;
    /// P0-3: Enforces the permanent `<= 4-bit` KV cache policy (`total_bytes * 8 <= dim * 4`).
    /// When `true` (default), constructing `Bit3PlusQjl1` (or tiny dims whose FP16 header
    /// pushes total bits/elem above 4.0) leaves `valid() == false`. Set `false` ONLY for
    /// explicit offline diagnostics/benchmarks.
    bool         enforce_4bit_policy       = true;
    /// P1-T3-4: Controls behavior when `g * ||x||_2` or `||r||_2` exceeds FP16 max `65504.0f`.
    /// When `false` (default, fail-closed), `encode()` flags saturation and returns `false`
    /// instead of silently corrupting magnitude. When `true`, clamps to `65504.0f` while
    /// still flagging saturation in `PolarQjlCode` and `PolarQjlEncodeStats`.
    bool         allow_scale_saturation    = false;
};

/// Diagnostic telemetry populated by [`PolarQjlKvCodec::encode`].
struct PolarQjlEncodeStats {
    bool     primary_scale_saturated = false; // `g * ||x||_2 > 65504.0f`
    bool     residual_norm_saturated = false; // `||r||_2 > 65504.0f`
    uint32_t non_finite_inputs       = 0u;    // P2-20: count of `NaN`/`Inf` entries zeroed
};

/// Tightly packed quantized representation of one KV head vector.
struct PolarQjlCode {
    uint32_t             dim                     = 0u;
    PolarQjlMode         mode                    = PolarQjlMode::Pure3Bit;
    uint16_t             primary_scale_fp16      = 0u; // `g * ||x||_2` in IEEE-754 binary16
    uint16_t             residual_norm_fp16      = 0u; // `||r||_2` in IEEE-754 binary16 (0 in pure modes)
    bool                 primary_scale_saturated = false; // In-memory telemetry (not on wire)
    bool                 residual_norm_saturated = false; // In-memory telemetry (not on wire)
    std::vector<uint8_t> packed_codes;            // Tightly packed 3-bit or 2-bit centroid indices
    std::vector<uint8_t> packed_qjl_signs;        // Tightly packed 1-bit QJL signs (empty if pure)

    /// Exact flat HBM wire size (bytes): `norm_bytes + code_bytes + qjl_sign_bytes`.
    size_t serialized_bytes() const noexcept;

    /// Serializes into the exact flat layout:
    ///   `[primary_scale_fp16 (2 B)][optional residual_norm_fp16 (2 B)][packed_codes][packed_qjl_signs]`
    /// (little-endian FP16 words). Returns empty vector if invalid.
    std::vector<uint8_t> serialize_raw() const;

    /// Deserializes a flat buffer produced by [`serialize_raw`] with strict size validation.
    static bool deserialize_raw(const uint8_t* data,
                                size_t         len,
                                uint32_t       dim,
                                PolarQjlMode   mode,
                                PolarQjlCode&  out);
};

/// Query vector rotated once per decode step so scoring `L` cached keys takes `O(d)` each.
struct PreprojectedQuery {
    uint32_t           dim = 0u;
    std::vector<float> q_primary; // `P_1 * q`
    std::vector<float> q_qjl;     // `P_2 * q` (empty if codec uses a pure mode)
};

// ============================================================================
// Low-Level Clean-Room Primitives
// ============================================================================

/// Returns true iff `dim` is a power of 2 in `[kPolarQjlMinDim, kPolarQjlMaxDim]`.
bool is_supported_polar_dim(uint32_t dim) noexcept;

/// Computes exact per-vector byte & bit budget (`total_bytes == 0` for unsupported `dim`).
PolarQjlBitBudget compute_polar_qjl_bit_budget(uint32_t dim, PolarQjlMode mode) noexcept;

/// Software IEEE-754 binary16 round-to-nearest-even converter (handles normals & subnormals).
uint16_t fp32_to_fp16(float value) noexcept;

/// Software IEEE-754 binary16 -> binary32 exact converter.
float fp16_to_fp32(uint16_t bits) noexcept;

/// Orthonormal in-place Fast Walsh-Hadamard Transform (`H_d`, scaled by `1 / sqrt(dim)`).
/// No-op if `data == nullptr` or `dim` is not a power of 2 >= 2.
void normalized_fwht_inplace(float* data, uint32_t dim) noexcept;

/// Packs `dim` 3-bit indices (`0..7`, `dim` multiple of 8) into `dim * 3 / 8` bytes (LSB-first).
void pack_3bit_indices(const uint8_t* indices, uint32_t dim, uint8_t* out_bytes) noexcept;

/// Unpacks `dim * 3 / 8` bytes into `dim` 3-bit indices (`0..7`, `dim` multiple of 8).
void unpack_3bit_indices(const uint8_t* in_bytes, uint32_t dim, uint8_t* out_indices) noexcept;

/// Packs `dim` 2-bit indices (`0..3`, `dim` multiple of 4) into `dim / 4` bytes (LSB-first).
void pack_2bit_indices(const uint8_t* indices, uint32_t dim, uint8_t* out_bytes) noexcept;

/// Unpacks `dim / 4` bytes into `dim` 2-bit indices (`0..3`, `dim` multiple of 4).
void unpack_2bit_indices(const uint8_t* in_bytes, uint32_t dim, uint8_t* out_indices) noexcept;

/// Packs `dim` 1-bit sign sketches (`bit = (v >= 0.0f) ? 1 : 0`, `dim` multiple of 8) into `dim / 8` bytes.
void pack_1bit_signs(const float* values, uint32_t dim, uint8_t* out_bytes) noexcept;

/// Unpacks `dim / 8` bytes into `dim` float signs (`+1.0f` for bit 1, `-1.0f` for bit 0).
void unpack_1bit_signs(const uint8_t* in_bytes, uint32_t dim, float* out_signs) noexcept;

// ============================================================================
// Stateless Thread-Safe CPU Reference Codec
// ============================================================================

/// Thread-safe, deterministic KV head-vector reference codec supporting `Pure3Bit`,
/// `Bit2PlusQjl1`, `Pure2Bit` (all within the `<= 4-bit` KV policy at head dims `>= 32`),
/// and opt-in diagnostic `Bit3PlusQjl1` (`enforce_4bit_policy = false`).
class PolarQjlKvCodec {
public:
    explicit PolarQjlKvCodec(uint32_t dim, PolarQjlConfig config = {});

    bool valid() const noexcept { return valid_; }
    bool rejected_by_4bit_policy() const noexcept { return rejected_by_4bit_policy_; }
    uint32_t dim() const noexcept { return dim_; }
    const PolarQjlConfig& config() const noexcept { return config_; }
    PolarQjlBitBudget bit_budget() const noexcept {
        return compute_polar_qjl_bit_budget(dim_, config_.mode);
    }

    /// Encodes `dim()` FP32 elements into `out`.
    /// - Non-finite (`NaN`/`Inf`) entries are zeroed and counted in `out_stats->non_finite_inputs`.
    /// - Zero vectors encode cleanly to zero norms and zero codes.
    /// - If `g * ||x||_2 > 65504.0f` or `||r||_2 > 65504.0f`, sets the matching saturation
    ///   flag in both `out` and `out_stats` and returns `false` unless
    ///   `config_.allow_scale_saturation == true` (fail-closed by default, P1-T3-4).
    bool encode(const float*         src,
                PolarQjlCode&        out,
                PolarQjlEncodeStats* out_stats = nullptr) const;

    /// Reconstructs `dim()` FP32 elements into `dst`.
    /// When `mmse_residual_scale == true` (default), scales the 1-bit QJL residual by
    /// `sqrt(2/pi) / sqrt(d) * ||r||_2` (minimum-MSE shrinkage scale).
    /// When `false`, scales by `sqrt(pi/2) / sqrt(d) * ||r||_2` (the exact dual vector of
    /// `estimate_dot_unbiased`, i.e., `<q, dst> == estimate_dot_unbiased(q, code)`).
    bool decode(const PolarQjlCode& code, float* dst, bool mmse_residual_scale = true) const;

    /// Reconstructs only the primary 3-bit or 2-bit FWHT Lloyd-Max approximation (ignoring QJL).
    bool decode_primary_only(const PolarQjlCode& code, float* dst) const;

    /// Rotates a query vector `q` (`dim()` floats) once for fast repeated inner-product scoring.
    /// Non-finite entries in `q` are zeroed; if `out_non_finite != nullptr`, receives that count.
    bool preproject_query(const float*       q,
                          PreprojectedQuery& out,
                          uint32_t*          out_non_finite = nullptr) const;

    /// SRHT-QJL inner-product estimator using the Gaussian Price-identity scale
    /// `sqrt(pi/2) / d * ||r||_2 * <R q, s>` (exact for i.i.d. Gaussian `R`; approximate
    /// under SRHT and near-unbiased in expectation over random Rademacher seeds).
    /// Returns `0.0f` on invalid inputs or dimension/mode mismatch.
    float estimate_dot_unbiased(const float* q, const PolarQjlCode& code) const;

    /// Fast `O(d)` SRHT-QJL inner-product estimator using a preprojected query.
    float estimate_dot_unbiased(const PreprojectedQuery& pq,
                                const PolarQjlCode&      code) const noexcept;

    /// Fast `O(d)` MMSE-scaled (`sqrt(2/pi)`) inner-product estimator using a preprojected query.
    float estimate_dot_mmse(const PreprojectedQuery& pq,
                            const PolarQjlCode&      code) const noexcept;

    /// Scores `count` cached key codes against query `q` with a single query FWHT projection.
    bool estimate_dots_batch_unbiased(const float*        q,
                                      const PolarQjlCode* keys,
                                      size_t              count,
                                      float*              out_dots) const;

private:
    void apply_primary_forward(float* buf) const noexcept;
    void apply_primary_inverse(float* buf) const noexcept;
    void apply_qjl_forward(float* buf) const noexcept;
    void apply_qjl_inverse(float* buf) const noexcept;
    const float* active_codebook(uint32_t& out_levels) const noexcept;
    bool validate_code(const PolarQjlCode& code) const noexcept;
    float estimate_dot_impl(const PreprojectedQuery& pq,
                            const PolarQjlCode&      code,
                            float                    qjl_const_factor) const noexcept;

    uint32_t           dim_                     = 0u;
    PolarQjlConfig     config_{};
    bool               valid_                   = false;
    bool               rejected_by_4bit_policy_ = false;
    float              sqrt_dim_                = 0.0f;
    float              inv_sqrt_dim_            = 0.0f;
    std::vector<float> p_sign1_; // Primary Rademacher mask D_1
    std::vector<float> p_sign2_; // Primary Rademacher mask D_2
    std::vector<float> q_sign1_; // Independent QJL Rademacher mask D_r1
    std::vector<float> q_sign2_; // Independent QJL Rademacher mask D_r2
};

} // namespace banz
