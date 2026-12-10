// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: Clean-Room 3-Bit / 2-Bit Randomized FWHT Scalar + 1-Bit QJL
// Residual KV Cache Reference Codec Implementation.

#include "banz/polar_qjl_kv.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <limits>
#include <numbers>

namespace banz {
namespace {

// Deterministic SplitMix64 mixing function (public-domain algorithm by Steele et al., 2014).
inline uint64_t splitmix64(uint64_t& state) noexcept {
    state += 0x9E3779B97F4A7C15ULL;
    uint64_t z = state;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

std::vector<float> make_rademacher_signs(uint32_t dim, uint64_t seed, uint64_t domain) {
    std::vector<float> signs(dim, 1.0f);
    uint64_t st = seed ^ (domain * 0xD6E8FEB86659FD93ULL);
    uint64_t bits = 0ULL;
    for (uint32_t i = 0; i < dim; ++i) {
        if ((i & 63u) == 0u) {
            bits = splitmix64(st);
        }
        signs[i] = ((bits >> (i & 63u)) & 1ULL) != 0ULL ? 1.0f : -1.0f;
    }
    return signs;
}

inline uint16_t encode_nonneg_scale_fp16(double value, bool& out_saturated) noexcept {
    out_saturated = false;
    if (!std::isfinite(value)) {
        out_saturated = true;
        return 0u;
    }
    if (value <= 0.0) {
        return 0u;
    }
    constexpr double kMax = static_cast<double>(kPolarQjlFp16MaxFinite);
    if (value > kMax) {
        out_saturated = true;
        return fp32_to_fp16(kPolarQjlFp16MaxFinite);
    }
    const uint16_t bits = fp32_to_fp16(static_cast<float>(value));
    if ((bits & 0x7FFFu) >= 0x7C00u) {
        // Guard against round-to-nearest-even rounding (65504, 65520] up to +Inf.
        out_saturated = true;
        return fp32_to_fp16(kPolarQjlFp16MaxFinite);
    }
    return bits;
}

inline bool mode_has_qjl(PolarQjlMode mode) noexcept {
    return mode == PolarQjlMode::Bit3PlusQjl1 || mode == PolarQjlMode::Bit2PlusQjl1;
}

inline uint32_t mode_primary_bits(PolarQjlMode mode) noexcept {
    return (mode == PolarQjlMode::Pure3Bit || mode == PolarQjlMode::Bit3PlusQjl1) ? 3u : 2u;
}

inline uint8_t nearest_centroid_index(float x, const float* cb, uint32_t levels) noexcept {
    // Symmetric sorted codebook: linear midpoint scan for 4 or 8 levels is branchless-friendly.
    uint8_t idx = 0u;
    for (uint32_t k = 0; k + 1u < levels; ++k) {
        const float midpoint = 0.5f * (cb[k] + cb[k + 1u]);
        idx = static_cast<uint8_t>(idx + static_cast<uint8_t>(x > midpoint));
    }
    return idx;
}

inline float sanitize_float(float v, uint32_t& non_finite_count) noexcept {
    if (std::isfinite(v)) {
        return v;
    }
    ++non_finite_count;
    return 0.0f;
}

inline void multiply_signs_inplace(float* data, const std::vector<float>& signs) noexcept {
    const size_t n = signs.size();
    for (size_t i = 0; i < n; ++i) {
        data[i] *= signs[i];
    }
}

} // namespace

// ============================================================================
// Low-Level Clean-Room Primitives
// ============================================================================

bool is_supported_polar_dim(uint32_t dim) noexcept {
    return dim >= kPolarQjlMinDim && dim <= kPolarQjlMaxDim && ((dim & (dim - 1u)) == 0u);
}

PolarQjlBitBudget compute_polar_qjl_bit_budget(uint32_t dim, PolarQjlMode mode) noexcept {
    PolarQjlBitBudget b{};
    b.dim = dim;
    b.mode = mode;
    b.primary_bits = mode_primary_bits(mode);
    b.has_qjl_residual = mode_has_qjl(mode);
    if (!is_supported_polar_dim(dim)) {
        return b;
    }
    b.code_bytes = (static_cast<size_t>(dim) * b.primary_bits) / 8u;
    b.qjl_sign_bytes = b.has_qjl_residual ? (static_cast<size_t>(dim) / 8u) : 0u;
    b.norm_bytes = b.has_qjl_residual ? 4u : 2u;
    b.total_bytes = b.code_bytes + b.qjl_sign_bytes + b.norm_bytes;
    b.bf16_bytes = static_cast<size_t>(dim) * 2u;
    b.within_4bit_kv_policy =
        (b.total_bytes * 8u) <= (static_cast<size_t>(dim) * kPolarQjlMaxPolicyBitsPerElem);
    b.bits_per_elem = (static_cast<double>(b.total_bytes) * 8.0) / static_cast<double>(dim);
    b.compression_vs_bf16 = static_cast<double>(b.bf16_bytes) / static_cast<double>(b.total_bytes);
    return b;
}

uint16_t fp32_to_fp16(float value) noexcept {
    const uint32_t u = std::bit_cast<uint32_t>(value);
    const uint16_t sign = static_cast<uint16_t>((u >> 16) & 0x8000u);
    const uint32_t exp = (u >> 23) & 0xFFu;
    const uint32_t mant = u & 0x7FFFFFu;

    if (exp == 0xFFu) {
        if (mant == 0u) {
            return static_cast<uint16_t>(sign | 0x7C00u); // Inf
        }
        uint16_t payload = static_cast<uint16_t>(mant >> 13);
        if (payload == 0u) {
            payload = 1u;
        }
        return static_cast<uint16_t>(sign | 0x7E00u | payload); // Quiet NaN
    }

    if (exp > 142u) {
        return static_cast<uint16_t>(sign | 0x7C00u); // Overflow to Inf
    }

    if (exp >= 113u) {
        // Normal binary16 range: biased exp in [1, 30].
        uint32_t exp16 = exp - 112u;
        const uint32_t round_add = 0x00000FFFu + ((mant >> 13) & 1u);
        uint32_t mant_rounded = mant + round_add;
        if ((mant_rounded & 0x00800000u) != 0u) {
            mant_rounded = 0u;
            ++exp16;
            if (exp16 >= 31u) {
                return static_cast<uint16_t>(sign | 0x7C00u);
            }
        }
        return static_cast<uint16_t>(sign | (exp16 << 10) | (mant_rounded >> 13));
    }

    if (exp >= 102u) {
        // Subnormal binary16 range with round-to-nearest-even and sticky bit.
        const uint32_t sig = 0x00800000u | mant;
        const uint32_t shift = 126u - exp; // in [14, 24]
        const uint32_t quot = sig >> shift;
        const uint32_t rem_mask = (1u << shift) - 1u;
        const uint32_t rem = sig & rem_mask;
        const uint32_t half = 1u << (shift - 1u);
        uint32_t rounded = quot;
        if (rem > half || (rem == half && (quot & 1u) != 0u)) {
            ++rounded;
        }
        return static_cast<uint16_t>(sign | rounded);
    }

    return sign; // Underflow to signed zero
}

float fp16_to_fp32(uint16_t bits) noexcept {
    const uint32_t sign = static_cast<uint32_t>(bits & 0x8000u) << 16;
    const uint32_t exp = (bits >> 10) & 0x1Fu;
    const uint32_t mant = bits & 0x03FFu;

    if (exp == 0u) {
        if (mant == 0u) {
            return std::bit_cast<float>(sign);
        }
        // Normalize binary16 subnormal value.
        uint32_t m = mant;
        int32_t e = -14;
        while ((m & 0x0400u) == 0u) {
            m <<= 1;
            --e;
        }
        m &= 0x03FFu;
        const uint32_t exp32 = static_cast<uint32_t>(e + 127) << 23;
        return std::bit_cast<float>(sign | exp32 | (m << 13));
    }

    if (exp == 0x1Fu) {
        if (mant == 0u) {
            return std::bit_cast<float>(sign | 0x7F800000u); // Inf
        }
        return std::bit_cast<float>(sign | 0x7FC00000u | (mant << 13)); // Quiet NaN
    }

    const uint32_t exp32 = (exp + 112u) << 23;
    return std::bit_cast<float>(sign | exp32 | (mant << 13));
}

void normalized_fwht_inplace(float* data, uint32_t dim) noexcept {
    if (!data || dim < 2u || (dim & (dim - 1u)) != 0u) {
        return;
    }
    for (uint32_t len = 1u; len < dim; len <<= 1) {
        const uint32_t stride = len << 1;
        for (uint32_t i = 0u; i < dim; i += stride) {
            for (uint32_t j = 0u; j < len; ++j) {
                const float u = data[i + j];
                const float v = data[i + j + len];
                data[i + j] = u + v;
                data[i + j + len] = u - v;
            }
        }
    }
    const float inv_sqrt = 1.0f / std::sqrt(static_cast<float>(dim));
    for (uint32_t i = 0u; i < dim; ++i) {
        data[i] *= inv_sqrt;
    }
}

void pack_3bit_indices(const uint8_t* indices, uint32_t dim, uint8_t* out_bytes) noexcept {
    if (!indices || !out_bytes || (dim % 8u) != 0u) {
        return;
    }
    const uint32_t groups = dim / 8u;
    for (uint32_t g = 0u; g < groups; ++g) {
        const uint8_t* src = indices + g * 8u;
        uint32_t word = 0u;
        for (uint32_t j = 0u; j < 8u; ++j) {
            word |= static_cast<uint32_t>(src[j] & 0x07u) << (3u * j);
        }
        uint8_t* dst = out_bytes + g * 3u;
        dst[0] = static_cast<uint8_t>((word >> 0u) & 0xFFu);
        dst[1] = static_cast<uint8_t>((word >> 8u) & 0xFFu);
        dst[2] = static_cast<uint8_t>((word >> 16u) & 0xFFu);
    }
}

void unpack_3bit_indices(const uint8_t* in_bytes, uint32_t dim, uint8_t* out_indices) noexcept {
    if (!in_bytes || !out_indices || (dim % 8u) != 0u) {
        return;
    }
    const uint32_t groups = dim / 8u;
    for (uint32_t g = 0u; g < groups; ++g) {
        const uint8_t* src = in_bytes + g * 3u;
        const uint32_t word =
            static_cast<uint32_t>(src[0]) |
            (static_cast<uint32_t>(src[1]) << 8u) |
            (static_cast<uint32_t>(src[2]) << 16u);
        uint8_t* dst = out_indices + g * 8u;
        for (uint32_t j = 0u; j < 8u; ++j) {
            dst[j] = static_cast<uint8_t>((word >> (3u * j)) & 0x07u);
        }
    }
}

void pack_2bit_indices(const uint8_t* indices, uint32_t dim, uint8_t* out_bytes) noexcept {
    if (!indices || !out_bytes || (dim % 4u) != 0u) {
        return;
    }
    const uint32_t groups = dim / 4u;
    for (uint32_t g = 0u; g < groups; ++g) {
        const uint8_t* src = indices + g * 4u;
        out_bytes[g] = static_cast<uint8_t>(
            (src[0] & 0x03u) |
            ((src[1] & 0x03u) << 2u) |
            ((src[2] & 0x03u) << 4u) |
            ((src[3] & 0x03u) << 6u));
    }
}

void unpack_2bit_indices(const uint8_t* in_bytes, uint32_t dim, uint8_t* out_indices) noexcept {
    if (!in_bytes || !out_indices || (dim % 4u) != 0u) {
        return;
    }
    const uint32_t groups = dim / 4u;
    for (uint32_t g = 0u; g < groups; ++g) {
        const uint8_t byte = in_bytes[g];
        uint8_t* dst = out_indices + g * 4u;
        dst[0] = static_cast<uint8_t>((byte >> 0u) & 0x03u);
        dst[1] = static_cast<uint8_t>((byte >> 2u) & 0x03u);
        dst[2] = static_cast<uint8_t>((byte >> 4u) & 0x03u);
        dst[3] = static_cast<uint8_t>((byte >> 6u) & 0x03u);
    }
}

void pack_1bit_signs(const float* values, uint32_t dim, uint8_t* out_bytes) noexcept {
    if (!values || !out_bytes || (dim % 8u) != 0u) {
        return;
    }
    const uint32_t bytes = dim / 8u;
    for (uint32_t b = 0u; b < bytes; ++b) {
        uint8_t acc = 0u;
        const float* src = values + b * 8u;
        for (uint32_t j = 0u; j < 8u; ++j) {
            if (src[j] >= 0.0f) {
                acc = static_cast<uint8_t>(acc | (1u << j));
            }
        }
        out_bytes[b] = acc;
    }
}

void unpack_1bit_signs(const uint8_t* in_bytes, uint32_t dim, float* out_signs) noexcept {
    if (!in_bytes || !out_signs || (dim % 8u) != 0u) {
        return;
    }
    const uint32_t bytes = dim / 8u;
    for (uint32_t b = 0u; b < bytes; ++b) {
        const uint8_t byte = in_bytes[b];
        float* dst = out_signs + b * 8u;
        for (uint32_t j = 0u; j < 8u; ++j) {
            dst[j] = ((byte >> j) & 1u) != 0u ? 1.0f : -1.0f;
        }
    }
}

// ============================================================================
// PolarQjlCode Serialization
// ============================================================================

size_t PolarQjlCode::serialized_bytes() const noexcept {
    return compute_polar_qjl_bit_budget(dim, mode).total_bytes;
}

std::vector<uint8_t> PolarQjlCode::serialize_raw() const {
    const PolarQjlBitBudget budget = compute_polar_qjl_bit_budget(dim, mode);
    if (budget.total_bytes == 0u ||
        packed_codes.size() != budget.code_bytes ||
        packed_qjl_signs.size() != budget.qjl_sign_bytes) {
        return {};
    }
    std::vector<uint8_t> raw(budget.total_bytes, 0u);
    size_t off = 0u;
    raw[off++] = static_cast<uint8_t>(primary_scale_fp16 & 0xFFu);
    raw[off++] = static_cast<uint8_t>((primary_scale_fp16 >> 8u) & 0xFFu);
    if (budget.has_qjl_residual) {
        raw[off++] = static_cast<uint8_t>(residual_norm_fp16 & 0xFFu);
        raw[off++] = static_cast<uint8_t>((residual_norm_fp16 >> 8u) & 0xFFu);
    }
    if (budget.code_bytes > 0u) {
        std::memcpy(raw.data() + off, packed_codes.data(), budget.code_bytes);
        off += budget.code_bytes;
    }
    if (budget.qjl_sign_bytes > 0u) {
        std::memcpy(raw.data() + off, packed_qjl_signs.data(), budget.qjl_sign_bytes);
    }
    return raw;
}

bool PolarQjlCode::deserialize_raw(const uint8_t* data,
                                   size_t         len,
                                   uint32_t       dim,
                                   PolarQjlMode   mode,
                                   PolarQjlCode&  out) {
    const PolarQjlBitBudget budget = compute_polar_qjl_bit_budget(dim, mode);
    if (!data || budget.total_bytes == 0u || len != budget.total_bytes) {
        return false;
    }
    out.dim = dim;
    out.mode = mode;
    out.primary_scale_saturated = false;
    out.residual_norm_saturated = false;
    size_t off = 0u;
    out.primary_scale_fp16 = static_cast<uint16_t>(
        static_cast<uint16_t>(data[off]) |
        (static_cast<uint16_t>(data[off + 1u]) << 8u));
    off += 2u;
    if (budget.has_qjl_residual) {
        out.residual_norm_fp16 = static_cast<uint16_t>(
            static_cast<uint16_t>(data[off]) |
            (static_cast<uint16_t>(data[off + 1u]) << 8u));
        off += 2u;
    } else {
        out.residual_norm_fp16 = 0u;
    }
    out.packed_codes.assign(data + off, data + off + budget.code_bytes);
    off += budget.code_bytes;
    if (budget.qjl_sign_bytes > 0u) {
        out.packed_qjl_signs.assign(data + off, data + off + budget.qjl_sign_bytes);
    } else {
        out.packed_qjl_signs.clear();
    }
    return true;
}

// ============================================================================
// PolarQjlKvCodec
// ============================================================================

PolarQjlKvCodec::PolarQjlKvCodec(uint32_t dim, PolarQjlConfig config)
    : dim_(dim), config_(config) {
    if (!is_supported_polar_dim(dim_)) {
        valid_ = false;
        return;
    }
    const PolarQjlBitBudget budget = compute_polar_qjl_bit_budget(dim_, config_.mode);
    if (config_.enforce_4bit_policy && !budget.within_4bit_kv_policy) {
        // P0-3: Fail closed when total serialized density (including FP16 norms) exceeds 4 b/elem.
        rejected_by_4bit_policy_ = true;
        valid_ = false;
        return;
    }
    valid_ = true;
    sqrt_dim_ = std::sqrt(static_cast<float>(dim_));
    inv_sqrt_dim_ = 1.0f / sqrt_dim_;
    p_sign1_ = make_rademacher_signs(dim_, config_.seed, 1ULL);
    p_sign2_ = make_rademacher_signs(dim_, config_.seed, 2ULL);
    q_sign1_ = make_rademacher_signs(dim_, config_.seed, 3ULL);
    q_sign2_ = make_rademacher_signs(dim_, config_.seed, 4ULL);
}

void PolarQjlKvCodec::apply_primary_forward(float* buf) const noexcept {
    multiply_signs_inplace(buf, p_sign1_);
    normalized_fwht_inplace(buf, dim_);
    if (config_.double_fwht_rotation) {
        multiply_signs_inplace(buf, p_sign2_);
        normalized_fwht_inplace(buf, dim_);
    }
}

void PolarQjlKvCodec::apply_primary_inverse(float* buf) const noexcept {
    if (config_.double_fwht_rotation) {
        normalized_fwht_inplace(buf, dim_);
        multiply_signs_inplace(buf, p_sign2_);
    }
    normalized_fwht_inplace(buf, dim_);
    multiply_signs_inplace(buf, p_sign1_);
}

void PolarQjlKvCodec::apply_qjl_forward(float* buf) const noexcept {
    multiply_signs_inplace(buf, q_sign1_);
    normalized_fwht_inplace(buf, dim_);
    if (config_.double_fwht_rotation) {
        multiply_signs_inplace(buf, q_sign2_);
        normalized_fwht_inplace(buf, dim_);
    }
}

void PolarQjlKvCodec::apply_qjl_inverse(float* buf) const noexcept {
    if (config_.double_fwht_rotation) {
        normalized_fwht_inplace(buf, dim_);
        multiply_signs_inplace(buf, q_sign2_);
    }
    normalized_fwht_inplace(buf, dim_);
    multiply_signs_inplace(buf, q_sign1_);
}

const float* PolarQjlKvCodec::active_codebook(uint32_t& out_levels) const noexcept {
    // Dimension-matched codebook selection (P2-18):
    //   - `dim <= 64`:  `S^{63}` spherical Beta Lloyd-Max table (closest finite-d fit;
    //                   exact for head_dim=64, tighter tails than N(0,1) for smaller dims).
    //   - `dim == 128`: `S^{127}` spherical Beta Lloyd-Max table.
    //   - `dim >= 256`: exact Max (1960) `N(0, 1)` Gaussian Lloyd-Max table (e.g. Qwen4 256,
    //                   GLM-5.3 MLA latent 512).
    const uint32_t bits = mode_primary_bits(config_.mode);
    if (bits == 3u) {
        out_levels = 8u;
        if (dim_ <= 64u) {
            return kSphere64LloydMax3Bit.data();
        }
        if (dim_ == 128u) {
            return kSphere128LloydMax3Bit.data();
        }
        return kGaussianLloydMax3Bit.data();
    }
    out_levels = 4u;
    if (dim_ <= 64u) {
        return kSphere64LloydMax2Bit.data();
    }
    if (dim_ == 128u) {
        return kSphere128LloydMax2Bit.data();
    }
    return kGaussianLloydMax2Bit.data();
}

bool PolarQjlKvCodec::validate_code(const PolarQjlCode& code) const noexcept {
    if (!valid_ || code.dim != dim_ || code.mode != config_.mode) {
        return false;
    }
    const PolarQjlBitBudget budget = bit_budget();
    return code.packed_codes.size() == budget.code_bytes &&
           code.packed_qjl_signs.size() == budget.qjl_sign_bytes;
}

bool PolarQjlKvCodec::encode(const float*         src,
                             PolarQjlCode&        out,
                             PolarQjlEncodeStats* out_stats) const {
    PolarQjlEncodeStats stats{};
    if (out_stats) {
        *out_stats = stats;
    }
    if (!valid_ || !src) {
        return false;
    }
    const PolarQjlBitBudget budget = bit_budget();
    out.dim = dim_;
    out.mode = config_.mode;
    out.primary_scale_fp16 = 0u;
    out.residual_norm_fp16 = 0u;
    out.primary_scale_saturated = false;
    out.residual_norm_saturated = false;
    out.packed_codes.assign(budget.code_bytes, 0u);
    out.packed_qjl_signs.assign(budget.qjl_sign_bytes, 0u);

    std::vector<float> clean(dim_, 0.0f);
    double sum_sq = 0.0;
    for (uint32_t i = 0u; i < dim_; ++i) {
        const float v = sanitize_float(src[i], stats.non_finite_inputs);
        clean[i] = v;
        sum_sq += static_cast<double>(v) * static_cast<double>(v);
    }
    if (out_stats) {
        *out_stats = stats;
    }
    const double norm_x = std::sqrt(sum_sq);
    if (!std::isfinite(norm_x)) {
        stats.primary_scale_saturated = true;
        out.primary_scale_saturated = true;
        if (out_stats) {
            *out_stats = stats;
        }
        return false;
    }
    if (norm_x <= 0.0) {
        return true; // Exact zero encoding
    }

    // Rotate normalized vector so coordinates have unit variance: `z = sqrt(d) * P_1 * (x / ||x||)`.
    std::vector<float> z(dim_, 0.0f);
    const double inv_norm = 1.0 / norm_x;
    for (uint32_t i = 0u; i < dim_; ++i) {
        z[i] = static_cast<float>(static_cast<double>(clean[i]) * inv_norm);
    }
    apply_primary_forward(z.data());
    for (uint32_t i = 0u; i < dim_; ++i) {
        z[i] *= sqrt_dim_;
    }

    uint32_t levels = 0u;
    const float* cb = active_codebook(levels);
    std::vector<uint8_t> best_idx(dim_, 0u);
    std::vector<uint8_t> cand_idx(dim_, 0u);
    double best_gain = 1.0;

    if (config_.optimize_per_vector_scale) {
        double best_err = std::numeric_limits<double>::infinity();
        constexpr int kNumAlphas = 19;
        for (int k = 0; k < kNumAlphas; ++k) {
            const float alpha = 0.775f + 0.025f * static_cast<float>(k); // [0.775, 1.225]
            const float inv_alpha = 1.0f / alpha;
            double zc = 0.0;
            double cc = 0.0;
            for (uint32_t i = 0u; i < dim_; ++i) {
                const uint8_t idx = nearest_centroid_index(z[i] * inv_alpha, cb, levels);
                cand_idx[i] = idx;
                const double cv = static_cast<double>(cb[idx]);
                zc += static_cast<double>(z[i]) * cv;
                cc += cv * cv;
            }
            if (cc <= 0.0) {
                continue;
            }
            const double gain = std::max(0.0, zc / cc);
            // Since `||z||^2` is constant across alpha, minimizing `||z - g*c||^2`
            // is equivalent to minimizing `g*g*cc - 2*g*zc = -zc*zc / cc`.
            const double err = static_cast<double>(dim_) - (zc * zc) / cc;
            if (err < best_err) {
                best_err = err;
                best_gain = gain;
                best_idx.swap(cand_idx);
            }
        }
    } else {
        for (uint32_t i = 0u; i < dim_; ++i) {
            best_idx[i] = nearest_centroid_index(z[i], cb, levels);
        }
    }

    bool prim_sat = false;
    out.primary_scale_fp16 = encode_nonneg_scale_fp16(best_gain * norm_x, prim_sat);
    out.primary_scale_saturated = prim_sat;
    stats.primary_scale_saturated = prim_sat;
    if (budget.primary_bits == 3u) {
        pack_3bit_indices(best_idx.data(), dim_, out.packed_codes.data());
    } else {
        pack_2bit_indices(best_idx.data(), dim_, out.packed_codes.data());
    }

    bool res_sat = false;
    if (budget.has_qjl_residual) {
        // Compute exact residual `r = x - x_hat` using the FP16-quantized primary scale so
        // the QJL sketch corrects both Lloyd-Max error and FP16 scale rounding error.
        const float eff_scale = fp16_to_fp32(out.primary_scale_fp16) * inv_sqrt_dim_;
        std::vector<float> x_hat(dim_, 0.0f);
        for (uint32_t i = 0u; i < dim_; ++i) {
            x_hat[i] = eff_scale * cb[best_idx[i]];
        }
        apply_primary_inverse(x_hat.data());

        std::vector<float> residual(dim_, 0.0f);
        double res_sq = 0.0;
        for (uint32_t i = 0u; i < dim_; ++i) {
            const float r = clean[i] - x_hat[i];
            residual[i] = r;
            res_sq += static_cast<double>(r) * static_cast<double>(r);
        }
        const double norm_r = std::sqrt(res_sq);
        out.residual_norm_fp16 = encode_nonneg_scale_fp16(norm_r, res_sat);
        out.residual_norm_saturated = res_sat;
        stats.residual_norm_saturated = res_sat;
        if (out.residual_norm_fp16 != 0u) {
            apply_qjl_forward(residual.data());
            pack_1bit_signs(residual.data(), dim_, out.packed_qjl_signs.data());
        }
    }

    if (out_stats) {
        *out_stats = stats;
    }
    if ((prim_sat || res_sat) && !config_.allow_scale_saturation) {
        // P1-T3-4: Fail closed rather than silently corrupting vector magnitude.
        return false;
    }
    return true;
}

bool PolarQjlKvCodec::decode_primary_only(const PolarQjlCode& code, float* dst) const {
    if (!dst || !validate_code(code)) {
        return false;
    }
    const float raw_scale = fp16_to_fp32(code.primary_scale_fp16);
    if (!std::isfinite(raw_scale) || raw_scale == 0.0f) {
        std::fill(dst, dst + dim_, 0.0f);
        return true;
    }

    uint32_t levels = 0u;
    const float* cb = active_codebook(levels);
    std::vector<uint8_t> idx(dim_, 0u);
    if (mode_primary_bits(config_.mode) == 3u) {
        unpack_3bit_indices(code.packed_codes.data(), dim_, idx.data());
    } else {
        unpack_2bit_indices(code.packed_codes.data(), dim_, idx.data());
    }

    const float eff_scale = raw_scale * inv_sqrt_dim_;
    for (uint32_t i = 0u; i < dim_; ++i) {
        dst[i] = eff_scale * cb[idx[i]];
    }
    apply_primary_inverse(dst);
    return true;
}

bool PolarQjlKvCodec::decode(const PolarQjlCode& code,
                             float*              dst,
                             bool                mmse_residual_scale) const {
    if (!decode_primary_only(code, dst)) {
        return false;
    }
    if (!mode_has_qjl(config_.mode) || code.residual_norm_fp16 == 0u) {
        return true;
    }
    const float norm_r = fp16_to_fp32(code.residual_norm_fp16);
    if (!std::isfinite(norm_r) || norm_r == 0.0f) {
        return true;
    }

    constexpr double kPi = std::numbers::pi_v<double>;
    const float qjl_const = static_cast<float>(
        mmse_residual_scale ? std::sqrt(2.0 / kPi) : std::sqrt(kPi / 2.0));
    const float factor = qjl_const * norm_r * inv_sqrt_dim_;

    std::vector<float> res_hat(dim_, 0.0f);
    unpack_1bit_signs(code.packed_qjl_signs.data(), dim_, res_hat.data());
    for (uint32_t i = 0u; i < dim_; ++i) {
        res_hat[i] *= factor;
    }
    apply_qjl_inverse(res_hat.data());
    for (uint32_t i = 0u; i < dim_; ++i) {
        dst[i] += res_hat[i];
    }
    return true;
}

bool PolarQjlKvCodec::preproject_query(const float*       q,
                                       PreprojectedQuery& out,
                                       uint32_t*          out_non_finite) const {
    uint32_t non_finite = 0u;
    if (out_non_finite) {
        *out_non_finite = 0u;
    }
    if (!valid_ || !q) {
        return false;
    }
    out.dim = dim_;
    out.q_primary.resize(dim_);
    for (uint32_t i = 0u; i < dim_; ++i) {
        out.q_primary[i] = sanitize_float(q[i], non_finite);
    }
    if (out_non_finite) {
        *out_non_finite = non_finite;
    }
    if (mode_has_qjl(config_.mode)) {
        out.q_qjl = out.q_primary;
        apply_qjl_forward(out.q_qjl.data());
    } else {
        out.q_qjl.clear();
    }
    apply_primary_forward(out.q_primary.data());
    return true;
}

float PolarQjlKvCodec::estimate_dot_impl(const PreprojectedQuery& pq,
                                         const PolarQjlCode&      code,
                                         float                    qjl_const_factor) const noexcept {
    if (!validate_code(code) || pq.dim != dim_ || pq.q_primary.size() != dim_) {
        return 0.0f;
    }
    const bool has_qjl = mode_has_qjl(config_.mode);
    if (has_qjl && pq.q_qjl.size() != dim_) {
        return 0.0f;
    }

    double total = 0.0;
    const float raw_scale = fp16_to_fp32(code.primary_scale_fp16);
    if (std::isfinite(raw_scale) && raw_scale != 0.0f) {
        uint32_t levels = 0u;
        const float* cb = active_codebook(levels);
        const float* qp = pq.q_primary.data();
        double primary_dot = 0.0;
        if (mode_primary_bits(config_.mode) == 3u) {
            const uint32_t groups = dim_ / 8u;
            const uint8_t* bytes = code.packed_codes.data();
            for (uint32_t g = 0u; g < groups; ++g) {
                const uint32_t word =
                    static_cast<uint32_t>(bytes[g * 3u]) |
                    (static_cast<uint32_t>(bytes[g * 3u + 1u]) << 8u) |
                    (static_cast<uint32_t>(bytes[g * 3u + 2u]) << 16u);
                const float* qg = qp + g * 8u;
                for (uint32_t j = 0u; j < 8u; ++j) {
                    const uint32_t idx = (word >> (3u * j)) & 0x07u;
                    primary_dot += static_cast<double>(qg[j]) * static_cast<double>(cb[idx]);
                }
            }
        } else {
            const uint32_t groups = dim_ / 4u;
            const uint8_t* bytes = code.packed_codes.data();
            for (uint32_t g = 0u; g < groups; ++g) {
                const uint8_t byte = bytes[g];
                const float* qg = qp + g * 4u;
                primary_dot += static_cast<double>(qg[0]) * static_cast<double>(cb[(byte >> 0u) & 0x03u]);
                primary_dot += static_cast<double>(qg[1]) * static_cast<double>(cb[(byte >> 2u) & 0x03u]);
                primary_dot += static_cast<double>(qg[2]) * static_cast<double>(cb[(byte >> 4u) & 0x03u]);
                primary_dot += static_cast<double>(qg[3]) * static_cast<double>(cb[(byte >> 6u) & 0x03u]);
            }
        }
        total += primary_dot * static_cast<double>(raw_scale) * static_cast<double>(inv_sqrt_dim_);
    }

    if (has_qjl && code.residual_norm_fp16 != 0u) {
        const float norm_r = fp16_to_fp32(code.residual_norm_fp16);
        if (std::isfinite(norm_r) && norm_r != 0.0f) {
            const uint32_t num_bytes = dim_ / 8u;
            const uint8_t* sbytes = code.packed_qjl_signs.data();
            const float* qq = pq.q_qjl.data();
            double sign_dot = 0.0;
            for (uint32_t b = 0u; b < num_bytes; ++b) {
                const uint8_t sb = sbytes[b];
                const float* qg = qq + b * 8u;
                for (uint32_t j = 0u; j < 8u; ++j) {
                    const double qv = static_cast<double>(qg[j]);
                    sign_dot += (((sb >> j) & 1u) != 0u) ? qv : -qv;
                }
            }
            // Note: with orthonormal `P_2`, `<P_2 q, s> / sqrt(d) == <R q, s> / d` where `R = sqrt(d) * P_2`.
            total += sign_dot * static_cast<double>(qjl_const_factor) *
                     static_cast<double>(norm_r) * static_cast<double>(inv_sqrt_dim_);
        }
    }

    return static_cast<float>(total);
}

float PolarQjlKvCodec::estimate_dot_unbiased(const PreprojectedQuery& pq,
                                             const PolarQjlCode&      code) const noexcept {
    const float c_unbiased = static_cast<float>(std::sqrt(std::numbers::pi_v<double> / 2.0));
    return estimate_dot_impl(pq, code, c_unbiased);
}

float PolarQjlKvCodec::estimate_dot_mmse(const PreprojectedQuery& pq,
                                         const PolarQjlCode&      code) const noexcept {
    const float c_mmse = static_cast<float>(std::sqrt(2.0 / std::numbers::pi_v<double>));
    return estimate_dot_impl(pq, code, c_mmse);
}

float PolarQjlKvCodec::estimate_dot_unbiased(const float* q, const PolarQjlCode& code) const {
    PreprojectedQuery pq;
    if (!preproject_query(q, pq)) {
        return 0.0f;
    }
    return estimate_dot_unbiased(pq, code);
}

bool PolarQjlKvCodec::estimate_dots_batch_unbiased(const float*        q,
                                                   const PolarQjlCode* keys,
                                                   size_t              count,
                                                   float*              out_dots) const {
    if (!valid_ || !q || (count > 0u && (!keys || !out_dots))) {
        return false;
    }
    if (count == 0u) {
        return true;
    }
    PreprojectedQuery pq;
    if (!preproject_query(q, pq)) {
        return false;
    }
    for (size_t i = 0u; i < count; ++i) {
        if (!validate_code(keys[i])) {
            return false;
        }
        out_dots[i] = estimate_dot_unbiased(pq, keys[i]);
    }
    return true;
}

} // namespace banz
