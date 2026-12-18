// RoPE tables for rope_tail_bf16, equal to model.py's precompute_freqs_cis (see banz/rope_table.hpp).
// Every FP32 operation of model.py is done in FP64 and rounded once to FP32, which is IEEE FP32 arithmetic for
// +, -, x and / and keeps the compiler from fusing a multiply into an add.
#include "banz/rope_table.hpp"

#include <algorithm>
#include <cmath>

namespace banz::rope {
namespace {

constexpr uint32_t kBlock        = 128u;               // table values per block: 64 cosines, then 64 sines
constexpr uint32_t kLanes        = kBlock / 2u;        // rotary pairs per block
constexpr uint32_t kMaxPositions = 1u << 24;           // FP32 positions stay exact
constexpr double   kPi           = 3.141592653589793;  // Python's math.pi

float round_f32(double v) { return static_cast<float>(v); }

// FP32 product, rounded once (the FP64 product of two FP32 values is exact).
float mul_f32(float a, float b) { return round_f32(static_cast<double>(a) * static_cast<double>(b)); }

std::string key_error(const ge::RopeTableKey& key) {
    if (key.rotary_dim == 0u || key.rotary_dim % 2u != 0u) {
        return "rotary_dim " + std::to_string(key.rotary_dim) + " is not a positive even count";
    }
    if (!(key.theta > 0.0)) return "theta " + std::to_string(key.theta) + " must be above 0";
    if (key.yarn.original_seq_len > 0u && !(key.yarn.factor > 0.0)) {
        return "YaRN factor " + std::to_string(key.yarn.factor) + " must be above 0 when original_seq_len is set";
    }
    return {};
}

// model.py's YaRN band: the dims whose wavelength completes beta_fast and beta_slow turns over original_seq_len,
// in FP64 as Python's math does.
void ramp_band(const ge::RopeTableKey& key, double& low, double& high) {
    const double dim  = key.rotary_dim;
    const double orig = key.yarn.original_seq_len;
    const auto   corrected = [&](double rotations) {
        return dim * std::log(orig / (rotations * 2.0 * kPi)) / (2.0 * std::log(key.theta));
    };
    low  = std::max(std::floor(corrected(key.yarn.beta_fast)), 0.0);
    high = std::min(std::ceil(corrected(key.yarn.beta_slow)), dim - 1.0);
}

// freqs / factor x (1 - smooth) + freqs x smooth, smooth = 1 - clamp((i - low) / max(high - low, 1e-3), 0, 1).
void apply_yarn(const ge::RopeTableKey& key, std::vector<float>& freqs) {
    double low = 0.0, high = 0.0;
    ramp_band(key, low, high);
    const double span   = high - low;
    const double denom  = span > 1e-3 ? span : static_cast<double>(1e-3f);
    const double factor = static_cast<float>(key.yarn.factor);
    for (size_t i = 0; i < freqs.size(); ++i) {
        const float ramp   = std::clamp(round_f32((static_cast<double>(i) - low) / denom), 0.0f, 1.0f);
        const float smooth = round_f32(1.0 - ramp);
        const float scaled = mul_f32(round_f32(freqs[i] / factor), round_f32(1.0 - smooth));
        freqs[i]           = round_f32(static_cast<double>(scaled) + mul_f32(freqs[i], smooth));
    }
}

// One position: cos 1 and sin 0 outside the rotary pairs, pair i at lane first + i across the 128-wide blocks.
void fill_position(uint32_t p, const std::vector<float>& freqs, uint32_t first, uint32_t width, float* row) {
    for (uint32_t b = 0u; b < width; b += kBlock) std::fill(row + b, row + b + kLanes, 1.0f);
    const float pos = static_cast<float>(p);
    for (size_t i = 0; i < freqs.size(); ++i) {
        const uint32_t lane  = first + static_cast<uint32_t>(i);
        float*         block = row + static_cast<size_t>(lane / kLanes) * kBlock;
        const double   angle = mul_f32(pos, freqs[i]);
        block[lane % kLanes]          = round_f32(std::cos(angle));
        block[kLanes + lane % kLanes] = round_f32(std::sin(angle));
    }
}

}  // namespace

std::vector<float> frequencies(const ge::RopeTableKey& key) {
    if (!key_error(key).empty()) return {};
    const double       base = static_cast<float>(key.theta);
    std::vector<float> out(key.rotary_dim / 2u);
    for (size_t i = 0; i < out.size(); ++i) {
        const float exponent = round_f32(2.0 * static_cast<double>(i) / key.rotary_dim);
        out[i]               = round_f32(1.0 / round_f32(std::pow(base, static_cast<double>(exponent))));
    }
    if (key.yarn.original_seq_len > 0u) apply_yarn(key, out);
    return out;
}

bool build_table(const ge::RopeTableKey& key, uint32_t positions, Table& out, std::string* err) {
    out             = Table{};
    std::string why = key_error(key);
    if (why.empty() && (positions == 0u || positions > kMaxPositions)) {
        why = "positions " + std::to_string(positions) + " outside 1 to 16,777,216 (2^24, where FP32 positions are exact)";
    }
    if (!why.empty()) {
        if (err != nullptr) *err = "rope table: " + why;
        return false;
    }
    const std::vector<float> freqs = frequencies(key);
    out.width     = (key.rotary_dim + kBlock - 1u) / kBlock * kBlock;
    out.positions = positions;
    out.values.assign(static_cast<size_t>(out.width) * positions, 0.0f);
    const uint32_t first = (out.width - key.rotary_dim) / 2u;
    for (uint32_t p = 0u; p < positions; ++p) {
        fill_position(p, freqs, first, out.width, &out.values[static_cast<size_t>(p) * out.width]);
    }
    return true;
}

}  // namespace banz::rope
