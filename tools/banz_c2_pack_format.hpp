// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: Offline & Load-Time `per_nblk128` (c2, splitk=0) `.bnzw` Pack Format,
// Bit-Exact Gaudi 2 IEEE FP8_143 LUT Repacker, Fail-Closed Detector, and Instant-Boot Loader.
//
// Supported models & layouts (all dynamically inferred from `.bnzw` TOC shapes):
//   - GLM-5.3 (TP4/TP2/TP1): `kBnzwFlagC2PerNblk128 | kBnzwFlagC2FusedGateUp`
//       * Routed experts under `model.language_model.layers.{l}.mlp.experts.{e}.*`:
//         - `down_proj.weight` (`[I, H]` N-fastest) repacked in-place per_nblk128.
//         - `down_proj.weight_scale_inv` (`[I/128, H/128]`) broadcast with `smax` along K.
//         - Contiguous `(gate_proj.weight, up_proj.weight)` (`[H, I]` + `[H, I]`) repacked & fused
//           across the contiguous `2*H*I` byte span into `[H, 2*I]` N-fastest (0-bit diff vs
//           online `rescale_experts_pernblk128(fuse_gu=true)`, 0 extra HBM!).
//         - Contiguous `(gate_proj.weight_scale_inv, up_proj.weight_scale_inv)` receive the
//           fused 2D broadcast `[H/128, 2*I/128]` FP32 scales across their contiguous span.
//         - Appended 256B-aligned compact c2 scale tensors (streamed into HBM with the arena!):
//             `model.language_model.layers.{l}.mlp.experts.c2_gate_up_scale` (`F32 [E, 2*I/128]`)
//             `model.language_model.layers.{l}.mlp.experts.c2_down_scale`    (`F32 [E, H/128]`)
//   - Qwen4 (TP1/TP2/TP4 `n_fastest`): `kBnzwFlagC2PerNblk128` (NOT `kBnzwFlagC2FusedGateUp`)
//       * Routed experts under `model.language_model.layers.{l}.mlp.experts.{e}.*`:
//         - `gate_proj.weight`, `up_proj.weight` (`[H, I]`), `down_proj.weight` (`[I, H]`)
//           each repacked in-place per_nblk128; their 2D `weight_scale_inv` broadcast with `smax`.
//         - Appended 256B-aligned compact c2 scale tensors:
//             `model.language_model.layers.{l}.mlp.experts.c2_gate_up_scale` (`F32 [E, 2*I/128]`)
//             `model.language_model.layers.{l}.mlp.experts.c2_down_scale`    (`F32 [E, H/128]`)
//         - Note: Qwen4 Phase A ignores `*.mlp.experts.*` automatically, and Phase B copies
//           separate repacked `gate_proj`/`up_proj` at PCIe roofline (~1.5s, 0 LUT math) while
//           uploading the 960 KiB compact c2 scales directly to `c2_sc_arena`!
//   - Every non-MoE tensor (embeddings, attention, norms, dense MLP, shared experts, MTP `mtp.*`)
//     is preserved 100% bit-exact. Every tensor CRC32 and v2 TOC CRC32 is freshly computed.
#pragma once

#include "banz/bnzw_loader.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <iomanip>
#include <limits>
#include <map>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#if defined(_WIN32)
#include <fcntl.h>
#include <io.h>
#include <process.h>
#include <sys/stat.h>
#else
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace banz_c2_pack {

// -----------------------------------------------------------------------------
// Format flags & naming contract
// -----------------------------------------------------------------------------

// Bits above `ge::kBnzwFlagHasCrc32` (1u << 2) in `ge::BnzwHeader::flags`.
inline constexpr uint32_t kBnzwFlagC2PerNblk128  = 1u << 3; // Routed MoE experts pre-repacked c2 (splitk=0)
inline constexpr uint32_t kBnzwFlagC2FusedGateUp = 1u << 4; // Contiguous (gate_proj, up_proj) fused [K, 2*I]
inline constexpr uint32_t kC2PackFormatVersion   = 1u;

enum class C2ModelKind : uint8_t {
    Auto  = 0,
    Glm53 = 1,
    Qwen4 = 2,
};

inline const char* model_kind_name(C2ModelKind k) noexcept {
    switch (k) {
        case C2ModelKind::Glm53: return "glm53";
        case C2ModelKind::Qwen4: return "qwen4";
        case C2ModelKind::Auto:  return "auto";
    }
    return "auto";
}

inline std::string c2_gate_up_scale_name(uint32_t layer) {
    return "model.language_model.layers." + std::to_string(layer) + ".mlp.experts.c2_gate_up_scale";
}

inline std::string c2_down_scale_name(uint32_t layer) {
    return "model.language_model.layers." + std::to_string(layer) + ".mlp.experts.c2_down_scale";
}

inline uint64_t align_up_u64(uint64_t v, uint64_t a) noexcept {
    return (v + a - 1ull) & ~(a - 1ull);
}

// -----------------------------------------------------------------------------
// Exact Gaudi 2 IEEE FP8_143 (bias=7, exp 0..14, max 240.0) per_nblk128 math
// 100% bit-exact with both `banz_glm53_runner.cpp` and `banz_qwen4_runner.cpp`.
// -----------------------------------------------------------------------------

inline float g2fp8_143_to_f32(uint8_t b) noexcept {
    const uint32_t s = (uint32_t(b) >> 7u) & 1u;
    const uint32_t e = (uint32_t(b) >> 3u) & 0xFu;
    const uint32_t m = uint32_t(b) & 0x7u;
    if (e == 15u) return 0.0f; // Sanitize Gaudi 2 reserved Inf/NaN
    const float v = (e == 0u)
        ? std::ldexp(float(m), -9)
        : std::ldexp(1.0f + float(m) * 0.125f, int(e) - 7);
    return s ? -v : v;
}

inline uint8_t f32_to_g2fp8_143_rne(float x) noexcept {
    uint32_t u = 0u;
    std::memcpy(&u, &x, sizeof(u));
    const uint32_t abs_u = u & 0x7FFFFFFFu;
    if (abs_u >= 0x7F800000u || abs_u == 0u) return 0u; // NaN/Inf/zero -> 0x00
    const uint8_t sign = static_cast<uint8_t>((u >> 24u) & 0x80u);
    const float ax = std::fabs(x);
    if (ax >= 240.0f) return static_cast<uint8_t>(sign | 0x77u); // exp=14, mant=7 (240.0)
    if (ax < 0.015625f) {
        // Subnormal: step = 2^-9 = 1/512, exact IEEE-754 ties-to-even (RNE) via integer bit math
        // Immune to host FP rounding mode; 100% bit-identical to nearbyintf/magic-add in FE_TONEAREST.
        if (ax < 0.0009765625f) return 0u; // < 0.5 * 2^-9
        const float sc = ax * 512.0f;      // in [0.5, 8.0)
        // Convert exact positive float `sc` to integer with ties-to-even
        uint32_t su = 0u;
        std::memcpy(&su, &sc, sizeof(su));
        const int se = static_cast<int>((su >> 23u) & 0xFFu) - 127; // in [-1, 2]
        const uint32_t sm = (su & 0x7FFFFFu) | 0x800000u;           // 1.xxx * 2^23
        const int shift = 23 - se;                                  // in [21, 24]
        uint32_t q = (shift >= 32) ? 0u : (sm >> static_cast<uint32_t>(shift));
        const uint32_t half = 1u << static_cast<uint32_t>(shift - 1);
        const uint32_t rem  = sm & ((1u << static_cast<uint32_t>(shift)) - 1u);
        if (rem > half || (rem == half && (q & 1u) != 0u)) {
            ++q;
        }
        if (q == 0u) return 0u;
        if (q >= 8u) return static_cast<uint8_t>(sign | 0x08u); // smallest normal 2^-6
        return static_cast<uint8_t>(sign | q);
    }
    int e8 = static_cast<int>((abs_u >> 23u) & 0xFFu) - 127 + 7;
    const uint32_t m23 = abs_u & 0x7FFFFFu;
    uint32_t m3 = m23 >> 20u;
    const uint32_t rem = m23 & 0xFFFFFu;
    if (rem > 0x80000u || (rem == 0x80000u && (m3 & 1u) != 0u)) {
        ++m3;
        if (m3 >= 8u) {
            m3 = 0u;
            ++e8;
        }
    }
    if (e8 >= 15) return static_cast<uint8_t>(sign | 0x77u);
    if (e8 <= 0)  return static_cast<uint8_t>(sign | 0x08u);
    return static_cast<uint8_t>(sign | (uint32_t(e8) << 3u) | m3);
}

inline const std::array<float, 256>& g2fp8_143_dec_table() noexcept {
    static const std::array<float, 256> kTbl = []() {
        std::array<float, 256> t{};
        for (uint32_t i = 0u; i < 256u; ++i) {
            t[i] = g2fp8_143_to_f32(static_cast<uint8_t>(i));
        }
        return t;
    }();
    return kTbl;
}

// Build exact 256-byte FP8_143 LUT for multiplying decoded values by `ratio = s_old / s_new`.
// - Preserves `ratio == 1.0f` bit-identically across all 240 finite codes while sanitizing `exp == 15`.
// - Never emits `exp == 15` (`(out_lut[b] & 0x78u) != 0x78u` for all 256 entries).
inline void build_g2fp8_143_scale_lut(float ratio, uint8_t out_lut[256]) noexcept {
    if (!std::isfinite(ratio) || ratio == 0.0f) {
        std::memset(out_lut, 0, 256u);
        return;
    }
    if (ratio == 1.0f) {
        for (uint32_t b = 0u; b < 256u; ++b) {
            out_lut[b] = ((b & 0x78u) == 0x78u) ? 0x00u : static_cast<uint8_t>(b);
        }
        return;
    }
    const auto& dec = g2fp8_143_dec_table();
    for (uint32_t b = 0u; b < 256u; ++b) {
        out_lut[b] = f32_to_g2fp8_143_rne(dec[b] * ratio);
    }
}

// Repack one 128-column N-block across all `kb = K / 128` K-blocks.
// Supports both out-of-place fusion and in-place (`src_base == dst_base`, `sc_in == sc_128_dst`).
inline void repack_nblk128_slice(
    const uint8_t* src_base,
    uint32_t src_row_stride,
    uint32_t src_col_off,
    uint8_t* dst_base,
    uint32_t dst_row_stride,
    uint32_t dst_col_off,
    uint32_t K,
    const float* sc_in,
    uint32_t sc_in_stride,
    float* sc_128_dst,
    uint32_t sc_out_stride,
    float* sc_c2_dst) noexcept {
    const uint32_t kb = K / 128u;
    float smax = 0.0f;
    for (uint32_t ki = 0u; ki < kb; ++ki) {
        const float s = sc_in[size_t(ki) * sc_in_stride];
        if (std::isfinite(s)) {
            const float as = std::fabs(s);
            if (as > smax) smax = as;
        }
    }
    if (sc_c2_dst) *sc_c2_dst = smax;
    uint8_t lut[256]{};
    for (uint32_t ki = 0u; ki < kb; ++ki) {
        const float s = sc_in[size_t(ki) * sc_in_stride];
        if (sc_128_dst) sc_128_dst[size_t(ki) * sc_out_stride] = smax;
        const float ratio = (smax > 0.0f && std::isfinite(s)) ? (s / smax) : 0.0f;
        build_g2fp8_143_scale_lut(ratio, lut);
        const uint32_t k0 = ki * 128u;
        for (uint32_t kk = k0; kk < k0 + 128u; ++kk) {
            const uint8_t* rsrc = src_base + size_t(kk) * src_row_stride + src_col_off;
            uint8_t*       rdst = dst_base + size_t(kk) * dst_row_stride + dst_col_off;
            for (uint32_t nn = 0u; nn < 128u; ++nn) {
                rdst[nn] = lut[rsrc[nn]];
            }
        }
    }
}

// Multi-threaded RAII-guarded per_nblk128 (c2) FP8 repack over `E` routed experts `[N, K, E]`
// (N-fastest, `sc_128_in` layout `[nb, kb, E]`, `sc_c2_out` layout `[nb, 1, E]`).
inline void repack_routed_experts_per_nblk128(
    const uint8_t* src_w,
    uint8_t* dst_w,
    const float* sc_128_in,
    float* sc_128_out,
    float* sc_c2_out,
    uint32_t E,
    uint32_t N,
    uint32_t K,
    uint32_t num_threads = 16u) {
    if (!src_w || !dst_w || !sc_128_in || !sc_c2_out ||
        E == 0u || N == 0u || K == 0u || (N % 128u) != 0u || (K % 128u) != 0u) {
        return;
    }
    const uint32_t nb = N / 128u;
    const uint32_t kb = K / 128u;
    const size_t exp_w_bytes   = size_t(N) * K;
    const size_t exp_sc_elems  = size_t(nb) * kb;
    const uint64_t total_nblks = uint64_t(E) * nb;
    const uint32_t nt = static_cast<uint32_t>(std::min<uint64_t>(
        std::max<uint32_t>(1u, std::min<uint32_t>(num_threads, 64u)), total_nblks));

    auto run_range = [&](uint64_t beg, uint64_t end) {
        for (uint64_t idx = beg; idx < end; ++idx) {
            const uint32_t e  = static_cast<uint32_t>(idx / nb);
            const uint32_t ni = static_cast<uint32_t>(idx % nb);
            const uint8_t* sw = src_w + size_t(e) * exp_w_bytes;
            uint8_t*       dw = dst_w + size_t(e) * exp_w_bytes;
            const float*   si = sc_128_in + size_t(e) * exp_sc_elems + ni;
            float*         so = sc_128_out ? (sc_128_out + size_t(e) * exp_sc_elems + ni) : nullptr;
            float*         c2 = sc_c2_out + size_t(e) * nb + ni;
            repack_nblk128_slice(sw, N, ni * 128u, dw, N, ni * 128u, K, si, nb, so, nb, c2);
        }
    };

    if (nt <= 1u) {
        run_range(0ULL, total_nblks);
        return;
    }
    struct JoinGuard {
        std::vector<std::thread> th;
        ~JoinGuard() {
            for (auto& t : th) {
                if (t.joinable()) t.join();
            }
        }
    } jg;
    jg.th.reserve(nt - 1u);
    for (uint32_t t = 1u; t < nt; ++t) {
        const uint64_t b0 = (total_nblks * t) / nt;
        const uint64_t e0 = (total_nblks * (t + 1u)) / nt;
        jg.th.emplace_back(run_range, b0, e0);
    }
    run_range(0ULL, total_nblks / nt);
}

// Multi-threaded RAII-guarded per_nblk128 (c2) FP8 repack + out-of-place fusion of separate
// `gate_proj [K, I]` + `up_proj [K, I]` into single `[K, 2*I]` N-fastest `gate_up` per expert.
// Emits consistent 2D `[kb, 2*I/128]` broadcast scales (`sc_gu_2d_out`) and compact
// `[2*I/128]` c2 scales (`sc_gu_c2_out`) per expert.
inline void repack_fuse_gate_up_per_nblk128(
    const uint8_t* src_gate,
    const uint8_t* src_up,
    size_t src_exp_w_stride,
    const float* sc_gate_in,
    const float* sc_up_in,
    size_t src_exp_sc_stride,
    uint8_t* dst_gu,
    size_t dst_exp_w_stride,
    float* sc_gu_2d_out,
    size_t dst_exp_sc2d_stride,
    float* sc_gu_c2_out,
    uint32_t E,
    uint32_t I,
    uint32_t K,
    uint32_t num_threads = 16u) {
    if (!src_gate || !src_up || !sc_gate_in || !sc_up_in || !dst_gu || !sc_gu_c2_out ||
        E == 0u || I == 0u || K == 0u || (I % 128u) != 0u || (K % 128u) != 0u) {
        return;
    }
    const uint32_t nb_half = I / 128u;
    const uint32_t nb_gu   = 2u * nb_half;
    const uint32_t N_gu    = 2u * I;
    const uint64_t total_nblks = uint64_t(E) * nb_gu;
    const uint32_t nt = static_cast<uint32_t>(std::min<uint64_t>(
        std::max<uint32_t>(1u, std::min<uint32_t>(num_threads, 64u)), total_nblks));

    auto run_range = [&](uint64_t beg, uint64_t end) {
        for (uint64_t idx = beg; idx < end; ++idx) {
            const uint32_t e  = static_cast<uint32_t>(idx / nb_gu);
            const uint32_t ni = static_cast<uint32_t>(idx % nb_gu);
            const bool is_up  = (ni >= nb_half);
            const uint32_t sni = is_up ? (ni - nb_half) : ni;
            const uint8_t* sw = (is_up ? src_up : src_gate) + size_t(e) * src_exp_w_stride;
            uint8_t*       dw = dst_gu + size_t(e) * dst_exp_w_stride;
            const float*   si = (is_up ? sc_up_in : sc_gate_in) + size_t(e) * src_exp_sc_stride + sni;
            float*         so = sc_gu_2d_out ? (sc_gu_2d_out + size_t(e) * dst_exp_sc2d_stride + ni) : nullptr;
            float*         c2 = sc_gu_c2_out + size_t(e) * nb_gu + ni;
            repack_nblk128_slice(sw, I, sni * 128u, dw, N_gu, ni * 128u, K, si, nb_half, so, nb_gu, c2);
        }
    };

    if (nt <= 1u) {
        run_range(0ULL, total_nblks);
        return;
    }
    struct JoinGuard {
        std::vector<std::thread> th;
        ~JoinGuard() {
            for (auto& t : th) {
                if (t.joinable()) t.join();
            }
        }
    } jg;
    jg.th.reserve(nt - 1u);
    for (uint32_t t = 1u; t < nt; ++t) {
        const uint64_t b0 = (total_nblks * t) / nt;
        const uint64_t e0 = (total_nblks * (t + 1u)) / nt;
        jg.th.emplace_back(run_range, b0, e0);
    }
    run_range(0ULL, total_nblks / nt);
}

// -----------------------------------------------------------------------------
// MoE layout discovery & fail-closed C2 prepacked pack detector
// -----------------------------------------------------------------------------

struct ExpertTensorRefs {
    const ge::BnzwTensorEntry* dw = nullptr;
    const ge::BnzwTensorEntry* ds = nullptr;
    const ge::BnzwTensorEntry* gw = nullptr;
    const ge::BnzwTensorEntry* gs = nullptr;
    const ge::BnzwTensorEntry* uw = nullptr;
    const ge::BnzwTensorEntry* us = nullptr;
};

struct MoeLayerLayout {
    uint32_t layer_id               = 0u;
    uint32_t num_experts            = 0u;
    uint32_t hidden                 = 0u;
    uint32_t moe_inter              = 0u;
    bool     gate_up_contiguous_w   = false;
    bool     gate_up_contiguous_sc  = false;
    std::vector<ExpertTensorRefs> experts;
};

struct C2PackInfo {
    bool        ok              = false;
    bool        has_c2_flag     = false;
    bool        fused_gate_up   = false;
    C2ModelKind detected_model  = C2ModelKind::Auto;
    uint32_t    first_moe_layer = 0u;
    uint32_t    num_moe_layers  = 0u;
    uint32_t    num_experts     = 0u;
    uint32_t    hidden          = 0u;
    uint32_t    moe_inter       = 0u;
    std::vector<MoeLayerLayout> moe_layers;
    std::string reason;
};

namespace detail {

inline void set_err(std::string* err, const std::string& msg) {
    if (err) *err = msg;
}

inline std::string to_lower_ascii(std::string s) {
    for (char& c : s) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return s;
}

inline bool parse_u32_decimal(const std::string& s, uint32_t& out) noexcept {
    if (s.empty() || s.size() > 10u) return false;
    uint64_t v = 0ull;
    for (char c : s) {
        if (c < '0' || c > '9') return false;
        v = v * 10ull + static_cast<uint64_t>(c - '0');
        if (v > std::numeric_limits<uint32_t>::max()) return false;
    }
    out = static_cast<uint32_t>(v);
    return true;
}

// Parse routed MoE tensor name:
//   "model.language_model.layers.<L>.mlp.experts.<E>.<suffix>"
// Strictly ignores `mtp.*`, `shared_expert*`, and `c2_*_scale`.
inline bool parse_routed_expert_name(const std::string& name,
                                     uint32_t& out_layer,
                                     uint32_t& out_expert,
                                     std::string& out_suffix) {
    static constexpr const char kPre[] = "model.language_model.layers.";
    static constexpr size_t kPreLen = sizeof(kPre) - 1u;
    if (name.size() <= kPreLen || name.compare(0u, kPreLen, kPre) != 0) return false;

    const size_t dot1 = name.find('.', kPreLen);
    if (dot1 == std::string::npos) return false;
    if (!parse_u32_decimal(name.substr(kPreLen, dot1 - kPreLen), out_layer)) return false;

    static constexpr const char kMid[] = ".mlp.experts.";
    static constexpr size_t kMidLen = sizeof(kMid) - 1u;
    if (name.size() <= dot1 + kMidLen || name.compare(dot1, kMidLen, kMid) != 0) return false;

    const size_t exp_pos = dot1 + kMidLen;
    const size_t dot2 = name.find('.', exp_pos);
    if (dot2 == std::string::npos) return false;
    if (!parse_u32_decimal(name.substr(exp_pos, dot2 - exp_pos), out_expert)) return false;

    out_suffix = name.substr(dot2 + 1u);
    return !out_suffix.empty();
}

inline C2ModelKind detect_model_kind(const ge::BnzwManifest& m) {
    const std::string id   = to_lower_ascii(m.model_id);
    const std::string spec = to_lower_ascii(m.model_spec);
    if (id.find("glm") != std::string::npos || spec.find("glm") != std::string::npos) {
        return C2ModelKind::Glm53;
    }
    if (id.find("qwen") != std::string::npos || spec.find("qwen") != std::string::npos) {
        return C2ModelKind::Qwen4;
    }
    return C2ModelKind::Auto;
}

inline std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 4u);
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b";  break;
            case '\f': out += "\\f";  break;
            case '\n': out += "\\n";  break;
            case '\r': out += "\\r";  break;
            case '\t': out += "\\t";  break;
            default:
                if (c < 0x20u) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
                break;
        }
    }
    return out;
}

inline std::string format_hex_u32(uint32_t v) {
    char buf[16];
    std::snprintf(buf, sizeof(buf), "0x%08x", v);
    return std::string(buf);
}

inline std::string format_json_double(double v) {
    if (!std::isfinite(v)) return "0.0";
    std::ostringstream oss;
    oss << std::setprecision(9) << v;
    return oss.str();
}

inline bool pread_exact(int fd, uint8_t* dst, uint64_t len, uint64_t offset, std::mutex* win_mu) {
    uint64_t done = 0ull;
    while (done < len) {
#if defined(_WIN32)
        std::lock_guard<std::mutex> lk(*win_mu);
        if (_lseeki64(fd, static_cast<__int64>(offset + done), SEEK_SET) < 0) return false;
        const unsigned int chunk = static_cast<unsigned int>(std::min<uint64_t>(len - done, 16ull << 20));
        const int r = _read(fd, dst + done, chunk);
        if (r <= 0) return false;
        done += static_cast<uint64_t>(r);
#else
        (void)win_mu;
        const ssize_t r = ::pread(fd, dst + done, static_cast<size_t>(len - done),
                                  static_cast<off_t>(offset + done));
        if (r < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (r == 0) return false;
        done += static_cast<uint64_t>(r);
#endif
    }
    return true;
}

inline bool pwrite_exact(int fd, const uint8_t* src, uint64_t len, uint64_t offset, std::mutex* win_mu) {
    uint64_t done = 0ull;
    while (done < len) {
#if defined(_WIN32)
        std::lock_guard<std::mutex> lk(*win_mu);
        if (_lseeki64(fd, static_cast<__int64>(offset + done), SEEK_SET) < 0) return false;
        const unsigned int chunk = static_cast<unsigned int>(std::min<uint64_t>(len - done, 16ull << 20));
        const int r = _write(fd, src + done, chunk);
        if (r <= 0) return false;
        done += static_cast<uint64_t>(r);
#else
        (void)win_mu;
        const ssize_t r = ::pwrite(fd, src + done, static_cast<size_t>(len - done),
                                   static_cast<off_t>(offset + done));
        if (r < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (r == 0) return false;
        done += static_cast<uint64_t>(r);
#endif
    }
    return true;
}

inline int open_rdonly(const std::string& path) {
#if defined(_WIN32)
    return ::_open(path.c_str(), _O_RDONLY | _O_BINARY);
#else
    return ::open(path.c_str(), O_RDONLY);
#endif
}

inline int open_create_trunc_rw(const std::string& path) {
#if defined(_WIN32)
    return ::_open(path.c_str(), _O_RDWR | _O_CREAT | _O_TRUNC | _O_BINARY, _S_IREAD | _S_IWRITE);
#else
    return ::open(path.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0644);
#endif
}

inline void close_fd(int& fd) noexcept {
    if (fd >= 0) {
#if defined(_WIN32)
        ::_close(fd);
#else
        ::close(fd);
#endif
        fd = -1;
    }
}

inline bool fsync_fd(int fd) noexcept {
#if defined(_WIN32)
    return ::_commit(fd) == 0;
#else
    return ::fsync(fd) == 0;
#endif
}

inline uint64_t current_pid() noexcept {
#if defined(_WIN32)
    return static_cast<uint64_t>(::_getpid());
#else
    return static_cast<uint64_t>(::getpid());
#endif
}

} // namespace detail

// Discover & strictly validate routed MoE expert tensors inside an open `.bnzw` file.
// Works identically on original `n_fastest` packs and `c2`-prepacked packs.
inline bool inspect_moe_layout(const ge::BnzwLoader& loader,
                               C2PackInfo& out,
                               std::string* err = nullptr) {
    out = C2PackInfo{};
    if (!loader.is_open()) {
        out.reason = "loader is not open";
        detail::set_err(err, out.reason);
        return false;
    }

    const uint32_t flags = loader.header().flags;
    out.has_c2_flag    = (flags & kBnzwFlagC2PerNblk128) != 0u;
    out.fused_gate_up  = (flags & kBnzwFlagC2FusedGateUp) != 0u;
    out.detected_model = detail::detect_model_kind(loader.manifest());

    // Optional hidden dim cross-check from embed_tokens (detects legacy K-fastest packs cleanly).
    uint32_t embed_hidden = 0u;
    if (const auto* emb = loader.find_entry("model.language_model.embed_tokens.weight")) {
        if (emb->shape.size() == 2u && emb->shape[1] > 0 && emb->shape[1] <= 1048576) {
            embed_hidden = static_cast<uint32_t>(emb->shape[1]);
        }
    }

    std::map<uint32_t, std::map<uint32_t, ExpertTensorRefs>> grouped;
    for (const auto& t : loader.manifest().tensors) {
        uint32_t l = 0u, e = 0u;
        std::string suf;
        if (!detail::parse_routed_expert_name(t.name, l, e, suf)) continue;
        auto& ref = grouped[l][e];
        if      (suf == "down_proj.weight")           ref.dw = &t;
        else if (suf == "down_proj.weight_scale_inv") ref.ds = &t;
        else if (suf == "gate_proj.weight")           ref.gw = &t;
        else if (suf == "gate_proj.weight_scale_inv") ref.gs = &t;
        else if (suf == "up_proj.weight")             ref.uw = &t;
        else if (suf == "up_proj.weight_scale_inv")   ref.us = &t;
    }

    if (grouped.empty()) {
        out.reason = "no routed MoE experts found under model.language_model.layers.*.mlp.experts.*";
        detail::set_err(err, out.reason);
        return false;
    }

    bool have_global_dims = false;
    out.moe_layers.reserve(grouped.size());
    for (const auto& [layer_id, exp_map] : grouped) {
        if (exp_map.empty()) {
            out.reason = "empty expert map in layer " + std::to_string(layer_id);
            detail::set_err(err, out.reason);
            return false;
        }
        const uint32_t num_e = static_cast<uint32_t>(exp_map.size());
        MoeLayerLayout ll{};
        ll.layer_id = layer_id;
        ll.num_experts = num_e;
        ll.gate_up_contiguous_w  = true;
        ll.gate_up_contiguous_sc = true;
        ll.experts.resize(num_e);

        for (uint32_t e = 0u; e < num_e; ++e) {
            auto it = exp_map.find(e);
            if (it == exp_map.end()) {
                out.reason = "non-contiguous expert index " + std::to_string(e) +
                             " in layer " + std::to_string(layer_id);
                detail::set_err(err, out.reason);
                return false;
            }
            const ExpertTensorRefs& r = it->second;
            if (!r.dw || !r.ds || !r.gw || !r.gs || !r.uw || !r.us) {
                out.reason = "incomplete expert tensor set at L" + std::to_string(layer_id) +
                             ".E" + std::to_string(e);
                detail::set_err(err, out.reason);
                return false;
            }
            if (r.dw->dtype != ge::BnzwDType::F8_E4M3 ||
                r.gw->dtype != ge::BnzwDType::F8_E4M3 ||
                r.uw->dtype != ge::BnzwDType::F8_E4M3) {
                out.reason = "expert weight dtype must be F8_E4M3 at L" + std::to_string(layer_id) +
                             ".E" + std::to_string(e);
                detail::set_err(err, out.reason);
                return false;
            }
            if (r.ds->dtype != ge::BnzwDType::F32 ||
                r.gs->dtype != ge::BnzwDType::F32 ||
                r.us->dtype != ge::BnzwDType::F32) {
                out.reason = "expert weight_scale_inv dtype must be F32 at L" + std::to_string(layer_id) +
                             ".E" + std::to_string(e);
                detail::set_err(err, out.reason);
                return false;
            }
            if (r.gw->shape.size() != 2u || r.uw->shape.size() != 2u || r.dw->shape.size() != 2u ||
                r.gs->shape.size() != 2u || r.us->shape.size() != 2u || r.ds->shape.size() != 2u) {
                out.reason = "expert weights and scales must be 2D at L" + std::to_string(layer_id) +
                             ".E" + std::to_string(e);
                detail::set_err(err, out.reason);
                return false;
            }

            const int64_t H64 = r.gw->shape[0];
            const int64_t I64 = r.gw->shape[1];
            if (H64 <= 0 || I64 <= 0 || (H64 % 128) != 0 || (I64 % 128) != 0 ||
                H64 > 1048576 || I64 > 1048576) {
                out.reason = "expert weight shape must be positive multiples of 128 at L" +
                             std::to_string(layer_id) + ".E" + std::to_string(e);
                detail::set_err(err, out.reason);
                return false;
            }
            if (embed_hidden != 0u && static_cast<uint32_t>(H64) != embed_hidden) {
                if (static_cast<uint32_t>(I64) == embed_hidden) {
                    out.reason = "input .bnzw uses legacy K-fastest expert layout (not n_fastest gaudi2_ieee_143)";
                } else {
                    out.reason = "expert hidden dim (" + std::to_string(H64) +
                                 ") mismatches embed_tokens hidden (" + std::to_string(embed_hidden) + ")";
                }
                detail::set_err(err, out.reason);
                return false;
            }
            if (r.uw->shape[0] != H64 || r.uw->shape[1] != I64 ||
                r.dw->shape[0] != I64 || r.dw->shape[1] != H64) {
                out.reason = "mismatched up/down expert weight shapes at L" + std::to_string(layer_id) +
                             ".E" + std::to_string(e);
                detail::set_err(err, out.reason);
                return false;
            }
            const int64_t hb = H64 / 128;
            const int64_t ib = I64 / 128;
            if (r.gs->shape[0] != hb || r.gs->shape[1] != ib ||
                r.us->shape[0] != hb || r.us->shape[1] != ib ||
                r.ds->shape[0] != ib || r.ds->shape[1] != hb) {
                out.reason = "wrong expert weight_scale_inv shape at L" + std::to_string(layer_id) +
                             ".E" + std::to_string(e);
                detail::set_err(err, out.reason);
                return false;
            }

            const uint32_t H = static_cast<uint32_t>(H64);
            const uint32_t I = static_cast<uint32_t>(I64);
            if (!have_global_dims) {
                out.first_moe_layer = layer_id;
                out.num_experts     = num_e;
                out.hidden          = H;
                out.moe_inter       = I;
                have_global_dims    = true;
            } else if (num_e != out.num_experts || H != out.hidden || I != out.moe_inter) {
                out.reason = "inconsistent MoE dimensions across layers at L" + std::to_string(layer_id);
                detail::set_err(err, out.reason);
                return false;
            }
            ll.hidden    = H;
            ll.moe_inter = I;
            if (r.uw->offset != r.gw->offset + r.gw->nbytes) {
                ll.gate_up_contiguous_w = false;
            }
            if (r.us->offset != r.gs->offset + r.gs->nbytes) {
                ll.gate_up_contiguous_sc = false;
            }
            ll.experts[e] = r;
        }
        out.moe_layers.push_back(std::move(ll));
    }

    out.num_moe_layers = static_cast<uint32_t>(out.moe_layers.size());
    out.ok = true;
    return true;
}

// Fail-closed C2 pre-packed detector:
// Verifies BOTH header flag bits AND presence/dtype/shape of every MoE layer's compact c2 scale
// tensors (`c2_gate_up_scale`, `c2_down_scale`), plus gate+up contiguity if `fused_gate_up`.
inline bool is_c2_prepacked(const ge::BnzwLoader& loader,
                            C2PackInfo* out_info = nullptr,
                            const bool* expected_fused_gate_up = nullptr,
                            std::string* out_reason = nullptr) {
    C2PackInfo info{};
    if (!loader.is_open()) {
        detail::set_err(out_reason, "loader is not open");
        if (out_info) *out_info = std::move(info);
        return false;
    }
    const uint32_t flags = loader.header().flags;
    if ((flags & kBnzwFlagC2PerNblk128) == 0u) {
        detail::set_err(out_reason, "kBnzwFlagC2PerNblk128 header flag is not set");
        if (out_info) *out_info = std::move(info);
        return false;
    }
    std::string lerr;
    if (!inspect_moe_layout(loader, info, &lerr)) {
        detail::set_err(out_reason, "MoE layout validation failed: " + lerr);
        if (out_info) *out_info = std::move(info);
        return false;
    }
    if (expected_fused_gate_up != nullptr && info.fused_gate_up != *expected_fused_gate_up) {
        detail::set_err(out_reason, std::string("fused_gate_up flag mismatch (got ") +
                                        (info.fused_gate_up ? "true" : "false") + ", expected " +
                                        (*expected_fused_gate_up ? "true" : "false") + ")");
        if (out_info) *out_info = std::move(info);
        return false;
    }
    const int64_t exp_e     = static_cast<int64_t>(info.num_experts);
    const int64_t exp_gu_nb = static_cast<int64_t>((2u * info.moe_inter) / 128u);
    const int64_t exp_dn_nb = static_cast<int64_t>(info.hidden / 128u);

    for (const auto& ll : info.moe_layers) {
        if (info.fused_gate_up && (!ll.gate_up_contiguous_w || !ll.gate_up_contiguous_sc)) {
            detail::set_err(out_reason, "fused_gate_up pack has non-contiguous gate+up at L" +
                                            std::to_string(ll.layer_id));
            if (out_info) *out_info = std::move(info);
            return false;
        }
        const auto* gu_sc = loader.find_entry(c2_gate_up_scale_name(ll.layer_id));
        const auto* dn_sc = loader.find_entry(c2_down_scale_name(ll.layer_id));
        if (!gu_sc || !dn_sc) {
            detail::set_err(out_reason, "missing compact c2 scale tensor at L" + std::to_string(ll.layer_id));
            if (out_info) *out_info = std::move(info);
            return false;
        }
        if (gu_sc->dtype != ge::BnzwDType::F32 || dn_sc->dtype != ge::BnzwDType::F32) {
            detail::set_err(out_reason, "compact c2 scale dtype must be F32 at L" + std::to_string(ll.layer_id));
            if (out_info) *out_info = std::move(info);
            return false;
        }
        if (gu_sc->shape.size() != 2u || gu_sc->shape[0] != exp_e || gu_sc->shape[1] != exp_gu_nb) {
            detail::set_err(out_reason, "wrong c2_gate_up_scale shape at L" + std::to_string(ll.layer_id));
            if (out_info) *out_info = std::move(info);
            return false;
        }
        if (dn_sc->shape.size() != 2u || dn_sc->shape[0] != exp_e || dn_sc->shape[1] != exp_dn_nb) {
            detail::set_err(out_reason, "wrong c2_down_scale shape at L" + std::to_string(ll.layer_id));
            if (out_info) *out_info = std::move(info);
            return false;
        }
    }

    if (out_info) *out_info = std::move(info);
    return true;
}

// -----------------------------------------------------------------------------
// Stage-2 Instant-Boot Loader Hooks (`try_load_c2_prepacked`)
// -----------------------------------------------------------------------------

// GLM-5.3 instant-boot hook: zero extra HBM, zero extra PDMA, 0.000s repack!
// Binds `nblk_gu_sc[l]`, `nblk_gate_sc[l]`, `nblk_up_sc[l]=0`, `nblk_down_sc[l]` directly
// to the already-streamed HBM VAs inside `bnzw_res.weights`, and sets
// `moe_nblk_rescaled = true; moe_gu_fused_c2 = true;`.
inline bool try_load_c2_prepacked(
    const ge::BnzwLoader& loader,
    const ge::BnzwWeightMap& wm,
    uint32_t first_dense_layers,
    uint32_t num_layers,
    uint32_t num_experts,
    uint32_t hidden,
    uint32_t moe_inter,
    uint64_t* nblk_gu_sc,
    uint64_t* nblk_gate_sc,
    uint64_t* nblk_up_sc,
    uint64_t* nblk_down_sc,
    bool& moe_nblk_rescaled,
    bool& moe_gu_fused_c2,
    std::string* err = nullptr) {
    if (!nblk_gu_sc || !nblk_gate_sc || !nblk_up_sc || !nblk_down_sc || first_dense_layers >= num_layers) {
        detail::set_err(err, "try_load_c2_prepacked(glm53): invalid output pointers or layer bounds");
        return false;
    }
    const bool want_fused = true;
    C2PackInfo info{};
    std::string reason;
    if (!is_c2_prepacked(loader, &info, &want_fused, &reason)) {
        detail::set_err(err, reason);
        return false;
    }
    const uint32_t expected_moe_layers = num_layers - first_dense_layers;
    if (info.first_moe_layer != first_dense_layers ||
        info.num_moe_layers != expected_moe_layers ||
        info.num_experts != num_experts ||
        info.hidden != hidden ||
        info.moe_inter != moe_inter) {
        detail::set_err(err, "try_load_c2_prepacked(glm53): MoE geometry mismatch");
        return false;
    }

    const int64_t exp_e     = static_cast<int64_t>(num_experts);
    const int64_t exp_gu_nb = static_cast<int64_t>((2u * moe_inter) / 128u);
    const int64_t exp_dn_nb = static_cast<int64_t>(hidden / 128u);

    std::vector<uint64_t> gu_addrs(num_layers, 0ull);
    std::vector<uint64_t> dn_addrs(num_layers, 0ull);
    for (uint32_t l = first_dense_layers; l < num_layers; ++l) {
        const auto* gu = wm.find(c2_gate_up_scale_name(l));
        const auto* dn = wm.find(c2_down_scale_name(l));
        if (!gu || !gu->valid() || gu->dtype != ge::BnzwDType::F32 ||
            gu->shape.size() != 2u || gu->shape[0] != exp_e || gu->shape[1] != exp_gu_nb) {
            detail::set_err(err, "try_load_c2_prepacked(glm53): missing/invalid HBM view for c2_gate_up_scale L" +
                                     std::to_string(l));
            return false;
        }
        if (!dn || !dn->valid() || dn->dtype != ge::BnzwDType::F32 ||
            dn->shape.size() != 2u || dn->shape[0] != exp_e || dn->shape[1] != exp_dn_nb) {
            detail::set_err(err, "try_load_c2_prepacked(glm53): missing/invalid HBM view for c2_down_scale L" +
                                     std::to_string(l));
            return false;
        }
        gu_addrs[l] = gu->addr;
        dn_addrs[l] = dn->addr;
    }

    for (uint32_t l = first_dense_layers; l < num_layers; ++l) {
        nblk_gu_sc[l]   = gu_addrs[l];
        nblk_gate_sc[l] = gu_addrs[l];
        nblk_up_sc[l]   = 0ull;
        nblk_down_sc[l] = dn_addrs[l];
    }
    moe_nblk_rescaled = true;
    moe_gu_fused_c2   = true;
    return true;
}

// Qwen4 instant-boot hook: validates non-fused c2 pack and uploads each layer's precomputed
// compact c2 scale tensors (`c2_gate_up_scale`, `c2_down_scale`) from mmap'd `.bnzw` payload
// into `c2_sc_arena` via `upload_h2d(dst_va, host_src, nbytes)` (<0.1 ms total!), skipping
// all online LUT repack math in Phase B.
template <typename UploadFn>
inline bool try_load_c2_prepacked(
    const ge::BnzwLoader& loader,
    const uint8_t* payload_base,
    uint64_t payload_bytes,
    uint32_t num_layers,
    uint32_t num_experts,
    uint32_t hidden,
    uint32_t moe_inter,
    const uint64_t* c2_s_gate_up,
    const uint64_t* c2_s_down,
    UploadFn&& upload_h2d,
    bool& c2_rescaled,
    std::string* err = nullptr) {
    if (!payload_base || !c2_s_gate_up || !c2_s_down || num_layers == 0u) {
        detail::set_err(err, "try_load_c2_prepacked(qwen4): invalid arguments");
        return false;
    }
    const bool want_fused = false;
    C2PackInfo info{};
    std::string reason;
    if (!is_c2_prepacked(loader, &info, &want_fused, &reason)) {
        detail::set_err(err, reason);
        return false;
    }
    if (info.first_moe_layer != 0u ||
        info.num_moe_layers != num_layers ||
        info.num_experts != num_experts ||
        info.hidden != hidden ||
        info.moe_inter != moe_inter) {
        detail::set_err(err, "try_load_c2_prepacked(qwen4): MoE geometry mismatch");
        return false;
    }

    const uint64_t exp_gu_bytes = uint64_t(num_experts) * ((2u * moe_inter) / 128u) * sizeof(float);
    const uint64_t exp_dn_bytes = uint64_t(num_experts) * (hidden / 128u) * sizeof(float);

    std::vector<const ge::BnzwTensorEntry*> gu_entries(num_layers, nullptr);
    std::vector<const ge::BnzwTensorEntry*> dn_entries(num_layers, nullptr);
    for (uint32_t l = 0u; l < num_layers; ++l) {
        if (c2_s_gate_up[l] == 0ull || c2_s_down[l] == 0ull) {
            detail::set_err(err, "try_load_c2_prepacked(qwen4): null HBM destination VA at L" + std::to_string(l));
            return false;
        }
        const auto* gu = loader.find_entry(c2_gate_up_scale_name(l));
        const auto* dn = loader.find_entry(c2_down_scale_name(l));
        if (!gu || !dn || gu->nbytes != exp_gu_bytes || dn->nbytes != exp_dn_bytes ||
            gu->offset > payload_bytes || gu->nbytes > payload_bytes - gu->offset ||
            dn->offset > payload_bytes || dn->nbytes > payload_bytes - dn->offset) {
            detail::set_err(err, "try_load_c2_prepacked(qwen4): out-of-bounds c2 scale tensor at L" + std::to_string(l));
            return false;
        }
        gu_entries[l] = gu;
        dn_entries[l] = dn;
    }

    for (uint32_t l = 0u; l < num_layers; ++l) {
        const uint8_t* gu_src = payload_base + gu_entries[l]->offset;
        const uint8_t* dn_src = payload_base + dn_entries[l]->offset;
        if (gu_entries[l]->has_crc32 &&
            ge::bnzw_crc32_update(0u, gu_src, size_t(gu_entries[l]->nbytes)) != gu_entries[l]->crc32) {
            detail::set_err(err, "try_load_c2_prepacked(qwen4): CRC32 mismatch on c2_gate_up_scale L" +
                                     std::to_string(l));
            return false;
        }
        if (dn_entries[l]->has_crc32 &&
            ge::bnzw_crc32_update(0u, dn_src, size_t(dn_entries[l]->nbytes)) != dn_entries[l]->crc32) {
            detail::set_err(err, "try_load_c2_prepacked(qwen4): CRC32 mismatch on c2_down_scale L" +
                                     std::to_string(l));
            return false;
        }
        if (!upload_h2d(c2_s_gate_up[l], gu_src, gu_entries[l]->nbytes) ||
            !upload_h2d(c2_s_down[l],    dn_src, dn_entries[l]->nbytes)) {
            detail::set_err(err, "try_load_c2_prepacked(qwen4): H2D upload failed at L" + std::to_string(l));
            return false;
        }
    }
    c2_rescaled = true;
    return true;
}

// -----------------------------------------------------------------------------
// Streaming Offline C2 Repacker (`repack_bnzw_file_to_c2`) + Verifier
// -----------------------------------------------------------------------------

struct RepackOptions {
    std::string input_path;
    std::string output_path;
    C2ModelKind model          = C2ModelKind::Auto;
    uint32_t    threads        = 16u;
    uint32_t    expert_batch   = 16u;   // Streaming batch size (~96 MiB RAM on GLM-5.3 TP4)
    bool        dry_run        = false;
    bool        verify         = false;
    bool        verbose        = true;
};

struct RepackReport {
    bool        ok                 = false;
    C2ModelKind resolved_model     = C2ModelKind::Auto;
    bool        fused_gate_up      = false;
    uint32_t    moe_layers         = 0u;
    uint32_t    num_experts        = 0u;
    uint32_t    hidden             = 0u;
    uint32_t    moe_inter          = 0u;
    uint64_t    in_tensors         = 0ull;
    uint64_t    out_tensors        = 0ull;
    uint64_t    repacked_tensors   = 0ull;
    uint64_t    verbatim_tensors   = 0ull;
    uint64_t    added_c2_tensors   = 0ull;
    uint64_t    in_file_bytes      = 0ull;
    uint64_t    out_file_bytes     = 0ull;
    uint64_t    out_data_bytes     = 0ull;
    uint32_t    out_toc_crc32      = 0u;
    bool        verified_cpu       = false;
    bool        verified_bit_exact = false;
};

namespace detail {

struct OutTensorMeta {
    std::string          name;
    std::string          dtype_str;
    std::vector<int64_t> shape;
    std::vector<int64_t> global_shape;
    uint64_t             offset      = 0ull;
    uint64_t             nbytes      = 0ull;
    std::string          shard_mode  = "rep";
    int32_t              shard_axis  = -1;
    uint32_t             shard_index = 0u;
    uint32_t             crc32       = 0u;
    std::string          layout; // optional descriptive tag
};

inline std::string serialize_c2_toc_json(
    const ge::BnzwManifest& src_m,
    uint64_t out_data_offset,
    uint64_t out_data_bytes,
    C2ModelKind model_kind,
    bool fused_gate_up,
    const C2PackInfo& info,
    const std::vector<OutTensorMeta>& out_tensors) {
    std::ostringstream oss;
    oss << "{\"format\":\"bnzw\",\"version\":" << ge::kBnzwVersionV2
        << ",\"model_id\":\"" << json_escape(src_m.model_id) << "\"";
    if (!src_m.model_spec.empty()) {
        oss << ",\"model_spec\":\"" << json_escape(src_m.model_spec) << "\"";
    }
    oss << ",\"rank\":" << src_m.rank
        << ",\"world_size\":" << src_m.world_size
        << ",\"ep\":" << (src_m.ep ? "true" : "false")
        << ",\"align_bytes\":" << ge::kBnzwAlign
        << ",\"data_offset\":" << out_data_offset
        << ",\"data_bytes\":" << out_data_bytes;

    // C2 pack metadata block (ignored safely by BnzwLoader::open, readable by inspection tools).
    oss << ",\"c2_pack\":{\"version\":" << kC2PackFormatVersion
        << ",\"scale_mode\":\"per_nblk128\",\"splitk\":0"
        << ",\"fused_gate_up\":" << (fused_gate_up ? "true" : "false")
        << ",\"model\":\"" << model_kind_name(model_kind) << "\""
        << ",\"first_moe_layer\":" << info.first_moe_layer
        << ",\"moe_layers\":" << info.num_moe_layers
        << ",\"num_experts\":" << info.num_experts
        << ",\"hidden\":" << info.hidden
        << ",\"moe_inter\":" << info.moe_inter
        << ",\"c2_scale_tensors\":" << (2u * info.num_moe_layers) << "}";

    // Preserve full Engram metadata (128+ tables for Qwen4 host RAM N-gram lookup!).
    const auto& eng = src_m.engram;
    oss << ",\"engram\":{\"enabled\":" << (eng.enabled ? "true" : "false")
        << ",\"host_table_file\":\"" << json_escape(eng.host_table_file) << "\""
        << ",\"align_bytes\":" << eng.align_bytes
        << ",\"total_bytes\":" << eng.total_bytes;
    if (eng.enabled) {
        oss << ",\"max_ngram\":" << eng.max_ngram
            << ",\"num_heads\":" << eng.num_heads
            << ",\"head_dim\":" << eng.head_dim
            << ",\"hash_cols\":" << eng.hash_cols
            << ",\"split_ngram_parts\":" << eng.split_ngram_parts
            << ",\"rows_per_shard\":" << eng.rows_per_shard
            << ",\"total_ngram_rows\":" << eng.total_ngram_rows
            << ",\"packed_row_bytes\":" << eng.packed_row_bytes
            << ",\"storage_dtype\":\"" << json_escape(eng.storage_dtype) << "\""
            << ",\"weight_scale_bf16_f32\":" << format_json_double(eng.weight_scale_bf16_f32)
            << ",\"prefetch_overlap_layers\":" << eng.prefetch_overlap_layers
            << ",\"fuse_kernel\":\"" << json_escape(eng.fuse_kernel) << "\"";
    }
    oss << ",\"tables\":[";
    for (size_t i = 0u; i < eng.tables.size(); ++i) {
        const auto& tb = eng.tables[i];
        if (i > 0u) oss << ",";
        oss << "{\"name\":\"" << json_escape(tb.name) << "\""
            << ",\"layer_id\":" << tb.layer_id
            << ",\"offset\":" << tb.offset
            << ",\"nbytes\":" << tb.nbytes
            << ",\"global_row_offset\":" << tb.global_row_offset
            << ",\"dtype\":\"" << json_escape(tb.dtype_str) << "\""
            << ",\"shape\":[";
        for (size_t j = 0u; j < tb.shape.size(); ++j) {
            if (j > 0u) oss << ",";
            oss << tb.shape[j];
        }
        oss << "]";
        if (tb.has_crc32) {
            oss << ",\"crc32\":\"" << format_hex_u32(tb.crc32) << "\"";
        }
        oss << "}";
    }
    oss << "]}";

    // Preserve full Diffusion metadata.
    const auto& diff = src_m.diffusion;
    oss << ",\"diffusion\":{\"enabled\":" << (diff.enabled ? "true" : "false");
    if (diff.enabled) {
        oss << ",\"block_size\":" << diff.block_size
            << ",\"mask_token_id\":" << diff.mask_token_id
            << ",\"max_denoise_steps_per_block\":" << diff.max_denoise_steps_per_block
            << ",\"confidence_threshold\":" << format_json_double(double(diff.confidence_threshold))
            << ",\"remask_threshold\":" << format_json_double(double(diff.remask_threshold))
            << ",\"min_unmask_per_step\":" << diff.min_unmask_per_step
            << ",\"schedule\":\"" << json_escape(diff.schedule) << "\""
            << ",\"unmask_kernel\":\"" << json_escape(diff.unmask_kernel) << "\""
            << ",\"commit_kv_on_block_converge\":" << (diff.commit_kv_on_block_converge ? "true" : "false");
    }
    oss << "}";

    // Tensors array (every crc32 is fixed-width 10-char "0x%08x", so placeholder & final TOC have IDENTICAL length!).
    oss << ",\"tensors\":[";
    for (size_t i = 0u; i < out_tensors.size(); ++i) {
        const auto& t = out_tensors[i];
        if (i > 0u) oss << ",";
        oss << "{\"name\":\"" << json_escape(t.name) << "\""
            << ",\"offset\":" << t.offset
            << ",\"nbytes\":" << t.nbytes
            << ",\"dtype\":\"" << json_escape(t.dtype_str) << "\""
            << ",\"shape\":[";
        for (size_t j = 0u; j < t.shape.size(); ++j) {
            if (j > 0u) oss << ",";
            oss << t.shape[j];
        }
        oss << "],\"global_shape\":[";
        for (size_t j = 0u; j < t.global_shape.size(); ++j) {
            if (j > 0u) oss << ",";
            oss << t.global_shape[j];
        }
        oss << "],\"shard_mode\":\"" << json_escape(t.shard_mode) << "\""
            << ",\"shard_axis\":" << t.shard_axis
            << ",\"shard_index\":" << t.shard_index
            << ",\"crc32\":\"" << format_hex_u32(t.crc32) << "\"";
        if (!t.layout.empty()) {
            oss << ",\"layout\":\"" << json_escape(t.layout) << "\"";
        }
        oss << "}";
    }
    oss << "]}";
    return oss.str();
}

} // namespace detail

// Independent streaming round-trip verification of an offline-packed `.bnzw` against the original:
//   1. Runs `ge::BnzwLoader::verify_cpu(true)` (full TOC CRC32 + every tensor CRC32 + alignment/bounds).
//   2. Verifies `is_c2_prepacked` passes with expected `fused_gate_up`.
//   3. Verifies EVERY verbatim (non-MoE) tensor is 100% bit-exact vs original.
//   4. Re-computes single-threaded reference `repack_fuse_gate_up_per_nblk128` /
//      `repack_routed_experts_per_nblk128` from the original file and verifies 0-bit diff across
//      every repacked MoE weight, 2D broadcast scale, and compact c2 scale tensor!
inline bool verify_c2_bnzw_against_source(const std::string& src_path,
                                          const std::string& c2_path,
                                          bool expected_fused_gate_up,
                                          std::string* err = nullptr) {
    ge::BnzwLoader src_loader, c2_loader;
    std::string lerr;
    if (!src_loader.open(src_path, true, &lerr)) {
        detail::set_err(err, "verify: open src failed: " + lerr);
        return false;
    }
    if (!c2_loader.open(c2_path, true, &lerr)) {
        detail::set_err(err, "verify: open c2 failed: " + lerr);
        return false;
    }
    const auto src_vrep = src_loader.verify_cpu(true);
    if (!src_vrep.ok) {
        detail::set_err(err, "verify: source verify_cpu failed: " + src_vrep.summary);
        return false;
    }
    const auto vrep = c2_loader.verify_cpu(true);
    if (!vrep.ok || !vrep.crc32_verified) {
        detail::set_err(err, "verify: verify_cpu failed: " + vrep.summary);
        return false;
    }
    C2PackInfo src_info{}, c2_info{};
    if (!inspect_moe_layout(src_loader, src_info, &lerr)) {
        detail::set_err(err, "verify: inspect src MoE layout failed: " + lerr);
        return false;
    }
    if (!is_c2_prepacked(c2_loader, &c2_info, &expected_fused_gate_up, &lerr)) {
        detail::set_err(err, "verify: is_c2_prepacked failed: " + lerr);
        return false;
    }

    int src_fd = detail::open_rdonly(src_path);
    int c2_fd  = detail::open_rdonly(c2_path);
    struct FdGuard {
        int& a;
        int& b;
        ~FdGuard() { detail::close_fd(a); detail::close_fd(b); }
    } guard{src_fd, c2_fd};
    if (src_fd < 0 || c2_fd < 0) {
        detail::set_err(err, "verify: failed to open file descriptors");
        return false;
    }
    std::mutex io_mu;

    // Identify all routed MoE tensor names so we can check all non-MoE tensors verbatim.
    std::unordered_map<std::string, bool> is_moe_tensor;
    is_moe_tensor.reserve(src_info.num_moe_layers * src_info.num_experts * 6u + 16u);
    for (const auto& ll : src_info.moe_layers) {
        for (const auto& ex : ll.experts) {
            is_moe_tensor[ex.dw->name] = true;
            is_moe_tensor[ex.ds->name] = true;
            is_moe_tensor[ex.gw->name] = true;
            is_moe_tensor[ex.gs->name] = true;
            is_moe_tensor[ex.uw->name] = true;
            is_moe_tensor[ex.us->name] = true;
        }
    }

    const uint64_t src_doff = src_loader.header().data_offset;
    const uint64_t c2_doff  = c2_loader.header().data_offset;

    // 1. Verify every verbatim tensor bit-exact (chunked 4 MiB).
    constexpr uint64_t kChunk = 4ull << 20;
    std::vector<uint8_t> b_src, b_c2;
    for (const auto& t : src_loader.manifest().tensors) {
        if (is_moe_tensor.find(t.name) != is_moe_tensor.end()) continue;
        const auto* ct = c2_loader.find_entry(t.name);
        if (!ct || ct->nbytes != t.nbytes || ct->dtype != t.dtype || ct->shape != t.shape) {
            detail::set_err(err, "verify: verbatim tensor metadata mismatch: " + t.name);
            return false;
        }
        uint64_t done = 0ull;
        while (done < t.nbytes) {
            const uint64_t n = std::min<uint64_t>(kChunk, t.nbytes - done);
            if (b_src.size() < n) { b_src.resize(n); b_c2.resize(n); }
            if (!detail::pread_exact(src_fd, b_src.data(), n, src_doff + t.offset + done, &io_mu) ||
                !detail::pread_exact(c2_fd,  b_c2.data(),  n, c2_doff  + ct->offset + done, &io_mu)) {
                detail::set_err(err, "verify: pread failed on verbatim tensor " + t.name);
                return false;
            }
            if (std::memcmp(b_src.data(), b_c2.data(), static_cast<size_t>(n)) != 0) {
                detail::set_err(err, "verify: verbatim tensor byte mismatch: " + t.name);
                return false;
            }
            done += n;
        }
    }

    // 2. Verify every MoE layer & expert 0-bit diff vs 1-thread reference repack!
    const uint32_t H     = src_info.hidden;
    const uint32_t I     = src_info.moe_inter;
    const uint32_t E     = src_info.num_experts;
    const uint32_t hb    = H / 128u;
    const uint32_t ib    = I / 128u;
    const uint32_t gu_nb = 2u * ib;
    const size_t   one_w = size_t(H) * I;
    const size_t   g_sc  = size_t(hb) * ib;
    const size_t   d_sc  = size_t(ib) * hb;

    std::vector<uint8_t> g_in(one_w), u_in(one_w), d_in(one_w);
    std::vector<uint8_t> ref_gu(expected_fused_gate_up ? (2u * one_w) : 0u);
    std::vector<uint8_t> got_w0(one_w), got_w1(one_w);
    std::vector<float>   gs_in(g_sc), us_in(g_sc), ds_in(d_sc);
    std::vector<float>   ref_gus2d(expected_fused_gate_up ? (2u * g_sc) : 0u);
    std::vector<float>   got_s0(g_sc), got_s1(g_sc), got_ds(d_sc);
    std::vector<float>   ref_c2_gu(size_t(E) * gu_nb), ref_c2_dn(size_t(E) * hb);
    std::vector<float>   got_c2_gu(size_t(E) * gu_nb), got_c2_dn(size_t(E) * hb);

    for (const auto& ll : src_info.moe_layers) {
        const auto* c2_gu_ent = c2_loader.find_entry(c2_gate_up_scale_name(ll.layer_id));
        const auto* c2_dn_ent = c2_loader.find_entry(c2_down_scale_name(ll.layer_id));
        if (!c2_gu_ent || !c2_dn_ent) {
            detail::set_err(err, "verify: missing c2 scale tensor at L" + std::to_string(ll.layer_id));
            return false;
        }
        if (!detail::pread_exact(c2_fd, reinterpret_cast<uint8_t*>(got_c2_gu.data()),
                                 got_c2_gu.size() * sizeof(float), c2_doff + c2_gu_ent->offset, &io_mu) ||
            !detail::pread_exact(c2_fd, reinterpret_cast<uint8_t*>(got_c2_dn.data()),
                                 got_c2_dn.size() * sizeof(float), c2_doff + c2_dn_ent->offset, &io_mu)) {
            detail::set_err(err, "verify: pread c2 scales failed at L" + std::to_string(ll.layer_id));
            return false;
        }

        for (uint32_t e = 0u; e < E; ++e) {
            const auto& se = ll.experts[e];
            const auto* cg = c2_loader.find_entry(se.gw->name);
            const auto* cu = c2_loader.find_entry(se.uw->name);
            const auto* cd = c2_loader.find_entry(se.dw->name);
            const auto* cgs = c2_loader.find_entry(se.gs->name);
            const auto* cus = c2_loader.find_entry(se.us->name);
            const auto* cds = c2_loader.find_entry(se.ds->name);
            if (!cg || !cu || !cd || !cgs || !cus || !cds) {
                detail::set_err(err, "verify: missing repacked expert entry");
                return false;
            }
            if (!detail::pread_exact(src_fd, g_in.data(), one_w, src_doff + se.gw->offset, &io_mu) ||
                !detail::pread_exact(src_fd, u_in.data(), one_w, src_doff + se.uw->offset, &io_mu) ||
                !detail::pread_exact(src_fd, d_in.data(), one_w, src_doff + se.dw->offset, &io_mu) ||
                !detail::pread_exact(src_fd, reinterpret_cast<uint8_t*>(gs_in.data()), g_sc * 4u, src_doff + se.gs->offset, &io_mu) ||
                !detail::pread_exact(src_fd, reinterpret_cast<uint8_t*>(us_in.data()), g_sc * 4u, src_doff + se.us->offset, &io_mu) ||
                !detail::pread_exact(src_fd, reinterpret_cast<uint8_t*>(ds_in.data()), d_sc * 4u, src_doff + se.ds->offset, &io_mu)) {
                detail::set_err(err, "verify: pread src expert failed");
                return false;
            }

            if (expected_fused_gate_up) {
                repack_fuse_gate_up_per_nblk128(
                    g_in.data(), u_in.data(), one_w,
                    gs_in.data(), us_in.data(), g_sc,
                    ref_gu.data(), 2u * one_w,
                    ref_gus2d.data(), 2u * g_sc,
                    ref_c2_gu.data() + size_t(e) * gu_nb,
                    1u, I, H, 1u);
                if (!detail::pread_exact(c2_fd, got_w0.data(), one_w, c2_doff + cg->offset, &io_mu) ||
                    !detail::pread_exact(c2_fd, got_w1.data(), one_w, c2_doff + cu->offset, &io_mu) ||
                    !detail::pread_exact(c2_fd, reinterpret_cast<uint8_t*>(got_s0.data()), g_sc * 4u, c2_doff + cgs->offset, &io_mu) ||
                    !detail::pread_exact(c2_fd, reinterpret_cast<uint8_t*>(got_s1.data()), g_sc * 4u, c2_doff + cus->offset, &io_mu)) {
                    detail::set_err(err, "verify: pread c2 fused gate/up failed");
                    return false;
                }
                if (std::memcmp(got_w0.data(), ref_gu.data(), one_w) != 0 ||
                    std::memcmp(got_w1.data(), ref_gu.data() + one_w, one_w) != 0 ||
                    std::memcmp(got_s0.data(), ref_gus2d.data(), g_sc * 4u) != 0 ||
                    std::memcmp(got_s1.data(), ref_gus2d.data() + g_sc, g_sc * 4u) != 0) {
                    detail::set_err(err, "verify: fused gate_up mismatch at L" +
                                             std::to_string(ll.layer_id) + ".E" + std::to_string(e));
                    return false;
                }
            } else {
                repack_routed_experts_per_nblk128(
                    g_in.data(), g_in.data(), gs_in.data(), gs_in.data(),
                    ref_c2_gu.data() + size_t(e) * gu_nb, 1u, I, H, 1u);
                repack_routed_experts_per_nblk128(
                    u_in.data(), u_in.data(), us_in.data(), us_in.data(),
                    ref_c2_gu.data() + size_t(e) * gu_nb + ib, 1u, I, H, 1u);
                if (!detail::pread_exact(c2_fd, got_w0.data(), one_w, c2_doff + cg->offset, &io_mu) ||
                    !detail::pread_exact(c2_fd, got_w1.data(), one_w, c2_doff + cu->offset, &io_mu) ||
                    !detail::pread_exact(c2_fd, reinterpret_cast<uint8_t*>(got_s0.data()), g_sc * 4u, c2_doff + cgs->offset, &io_mu) ||
                    !detail::pread_exact(c2_fd, reinterpret_cast<uint8_t*>(got_s1.data()), g_sc * 4u, c2_doff + cus->offset, &io_mu)) {
                    detail::set_err(err, "verify: pread c2 separate gate/up failed");
                    return false;
                }
                if (std::memcmp(got_w0.data(), g_in.data(), one_w) != 0 ||
                    std::memcmp(got_w1.data(), u_in.data(), one_w) != 0 ||
                    std::memcmp(got_s0.data(), gs_in.data(), g_sc * 4u) != 0 ||
                    std::memcmp(got_s1.data(), us_in.data(), g_sc * 4u) != 0) {
                    detail::set_err(err, "verify: separate gate/up mismatch at L" +
                                             std::to_string(ll.layer_id) + ".E" + std::to_string(e));
                    return false;
                }
            }

            repack_routed_experts_per_nblk128(
                d_in.data(), d_in.data(), ds_in.data(), ds_in.data(),
                ref_c2_dn.data() + size_t(e) * hb, 1u, H, I, 1u);
            if (!detail::pread_exact(c2_fd, got_w0.data(), one_w, c2_doff + cd->offset, &io_mu) ||
                !detail::pread_exact(c2_fd, reinterpret_cast<uint8_t*>(got_ds.data()), d_sc * 4u, c2_doff + cds->offset, &io_mu)) {
                detail::set_err(err, "verify: pread c2 down failed");
                return false;
            }
            if (std::memcmp(got_w0.data(), d_in.data(), one_w) != 0 ||
                std::memcmp(got_ds.data(), ds_in.data(), d_sc * 4u) != 0) {
                detail::set_err(err, "verify: down_proj mismatch at L" +
                                         std::to_string(ll.layer_id) + ".E" + std::to_string(e));
                return false;
            }
        }

        if (std::memcmp(got_c2_gu.data(), ref_c2_gu.data(), ref_c2_gu.size() * sizeof(float)) != 0 ||
            std::memcmp(got_c2_dn.data(), ref_c2_dn.data(), ref_c2_dn.size() * sizeof(float)) != 0) {
            detail::set_err(err, "verify: compact c2 scale mismatch at L" + std::to_string(ll.layer_id));
            return false;
        }
    }

    return true;
}

// Streaming, low-RAM, atomic offline `.bnzw` -> C2 `per_nblk128` repacker.
// NEVER mutates `opt.input_path`; writes to `<output>.c2repack.tmp.<pid>` and atomically renames.
inline bool repack_bnzw_file_to_c2(const RepackOptions& opt,
                                   RepackReport& report,
                                   std::string* err = nullptr) {
    report = RepackReport{};
    if (opt.input_path.empty()) {
        detail::set_err(err, "input_path is empty");
        return false;
    }
    if (!opt.dry_run && opt.output_path.empty()) {
        detail::set_err(err, "output_path is empty");
        return false;
    }

    // Fail-closed guard: NEVER allow in-place overwrite of the input `.bnzw`!
    if (!opt.dry_run) {
        std::error_code ec1, ec2;
        const auto in_canon  = std::filesystem::weakly_canonical(opt.input_path, ec1);
        const auto out_canon = std::filesystem::weakly_canonical(opt.output_path, ec2);
        if (!ec1 && !ec2 && in_canon == out_canon) {
            detail::set_err(err, "refusing to overwrite input .bnzw in place: " + opt.input_path);
            return false;
        }
    }

    ge::BnzwLoader loader;
    std::string lerr;
    if (!loader.open(opt.input_path, true, &lerr)) {
        detail::set_err(err, "BnzwLoader::open failed: " + lerr);
        return false;
    }
    if ((loader.header().flags & kBnzwFlagC2PerNblk128) != 0u) {
        detail::set_err(err, "input .bnzw is already c2 per_nblk128 prepacked (refusing double-repack)");
        return false;
    }

    C2PackInfo info{};
    if (!inspect_moe_layout(loader, info, &lerr)) {
        detail::set_err(err, "inspect_moe_layout failed: " + lerr);
        return false;
    }

    C2ModelKind model = opt.model;
    if (model == C2ModelKind::Auto) {
        model = info.detected_model;
        if (model == C2ModelKind::Auto) {
            detail::set_err(err, "could not auto-detect model (glm53|qwen4) from model_id='" +
                                     loader.manifest().model_id + "'; pass --model glm53|qwen4");
            return false;
        }
    }
    const bool fuse_gu = (model == C2ModelKind::Glm53);
    if (fuse_gu) {
        for (const auto& ll : info.moe_layers) {
            if (!ll.gate_up_contiguous_w || !ll.gate_up_contiguous_sc) {
                detail::set_err(err, "GLM-5.3 fused gate_up requires contiguous gate_proj+up_proj weights "
                                         "and scales (failed at L" + std::to_string(ll.layer_id) + ")");
                return false;
            }
        }
    }

    const uint32_t H     = info.hidden;
    const uint32_t I     = info.moe_inter;
    const uint32_t E     = info.num_experts;
    const uint32_t hb    = H / 128u;
    const uint32_t ib    = I / 128u;
    const uint32_t gu_nb = 2u * ib;
    const uint32_t nt    = std::clamp<uint32_t>(opt.threads == 0u ? 16u : opt.threads, 1u, 64u);
    const uint32_t batch_e = std::clamp<uint32_t>(opt.expert_batch == 0u ? 16u : opt.expert_batch, 1u, E);

    // Map input tensor index -> fast lookup, and mark MoE tensors.
    const auto& src_tensors = loader.manifest().tensors;
    std::unordered_map<std::string, size_t> name_to_out_idx;
    name_to_out_idx.reserve((src_tensors.size() + 2u * info.num_moe_layers) * 2u + 1u);

    std::vector<detail::OutTensorMeta> out_tensors;
    out_tensors.reserve(src_tensors.size() + 2u * info.num_moe_layers);
    for (size_t i = 0u; i < src_tensors.size(); ++i) {
        const auto& s = src_tensors[i];
        detail::OutTensorMeta m{};
        m.name         = s.name;
        m.dtype_str    = s.dtype_str;
        m.shape        = s.shape;
        m.global_shape = s.global_shape;
        m.offset       = s.offset;
        m.nbytes       = s.nbytes;
        m.shard_mode   = s.shard_mode;
        m.shard_axis   = s.shard_axis;
        m.shard_index  = s.shard_index;
        m.crc32        = s.has_crc32 ? s.crc32 : 0u;
        name_to_out_idx[m.name] = out_tensors.size();
        out_tensors.push_back(std::move(m));
    }

    std::vector<uint8_t> is_moe_idx(src_tensors.size(), 0u);
    const char* moe_layout_tag = fuse_gu ? "c2_per_nblk128_fused" : "c2_per_nblk128";
    uint64_t repacked_count = 0ull;
    for (const auto& ll : info.moe_layers) {
        for (const auto& ex : ll.experts) {
            const ge::BnzwTensorEntry* ptrs[6] = {ex.dw, ex.ds, ex.gw, ex.gs, ex.uw, ex.us};
            for (const auto* p : ptrs) {
                const size_t idx = name_to_out_idx.at(p->name);
                is_moe_idx[idx] = 1u;
                out_tensors[idx].layout = moe_layout_tag;
                out_tensors[idx].crc32  = 0u; // will be freshly computed
                ++repacked_count;
            }
        }
    }

    // Append 256B-aligned compact c2 scale tensors at the end of the original payload!
    uint64_t out_data_cursor = align_up_u64(loader.header().data_bytes, ge::kBnzwAlign);
    const uint64_t c2_gu_nbytes = uint64_t(E) * gu_nb * sizeof(float);
    const uint64_t c2_dn_nbytes = uint64_t(E) * hb    * sizeof(float);

    struct AppendedLayerIdx {
        size_t gu_idx = 0u;
        size_t dn_idx = 0u;
    };
    std::vector<AppendedLayerIdx> appended_idx(info.moe_layers.size());
    for (size_t li = 0u; li < info.moe_layers.size(); ++li) {
        const uint32_t layer_id = info.moe_layers[li].layer_id;
        {
            detail::OutTensorMeta m{};
            m.name         = c2_gate_up_scale_name(layer_id);
            m.dtype_str    = "F32";
            m.shape        = {static_cast<int64_t>(E), static_cast<int64_t>(gu_nb)};
            m.global_shape = {static_cast<int64_t>(E),
                              static_cast<int64_t>(gu_nb * loader.header().world_size)};
            m.offset       = out_data_cursor;
            m.nbytes       = c2_gu_nbytes;
            m.shard_mode   = (loader.header().world_size > 1u) ? "shard" : "rep";
            m.shard_axis   = (loader.header().world_size > 1u) ? 1 : -1;
            m.shard_index  = (loader.header().world_size > 1u) ? loader.header().rank : 0u;
            m.crc32        = 0u;
            m.layout       = "c2_per_nblk128_scale";
            appended_idx[li].gu_idx = out_tensors.size();
            out_tensors.push_back(std::move(m));
            out_data_cursor = align_up_u64(out_data_cursor + c2_gu_nbytes, ge::kBnzwAlign);
        }
        {
            detail::OutTensorMeta m{};
            m.name         = c2_down_scale_name(layer_id);
            m.dtype_str    = "F32";
            m.shape        = {static_cast<int64_t>(E), static_cast<int64_t>(hb)};
            m.global_shape = {static_cast<int64_t>(E), static_cast<int64_t>(hb)};
            m.offset       = out_data_cursor;
            m.nbytes       = c2_dn_nbytes;
            m.shard_mode   = "rep";
            m.shard_axis   = -1;
            m.shard_index  = 0u;
            m.crc32        = 0u;
            m.layout       = "c2_per_nblk128_scale";
            appended_idx[li].dn_idx = out_tensors.size();
            out_tensors.push_back(std::move(m));
            out_data_cursor = align_up_u64(out_data_cursor + c2_dn_nbytes, ge::kBnzwAlign);
        }
    }
    const uint64_t out_data_bytes = out_data_cursor;

    // Pre-compute exact TOC length & `out_data_offset` (fixed-point in <= 2 iterations because
    // `data_offset` decimal digits can grow by at most 1 digit; every crc32 is fixed 10 chars!).
    const uint64_t toc_offset = ge::kBnzwHeaderSize + ge::kBnzwHeaderV2ExtSize;
    uint64_t out_data_offset = align_up_u64(loader.header().data_offset + 65536ull, ge::kBnzwAlign);
    std::string placeholder_toc;
    for (int iter = 0; iter < 4; ++iter) {
        placeholder_toc = detail::serialize_c2_toc_json(
            loader.manifest(), out_data_offset, out_data_bytes, model, fuse_gu, info, out_tensors);
        const uint64_t needed = align_up_u64(toc_offset + placeholder_toc.size(), ge::kBnzwAlign);
        if (needed == out_data_offset) break;
        out_data_offset = needed;
    }
    // Final convergence check: if decimal width changed on last step, bump by 256B and re-serialize once.
    {
        const uint64_t needed = align_up_u64(toc_offset + placeholder_toc.size(), ge::kBnzwAlign);
        if (needed > out_data_offset) {
            out_data_offset = align_up_u64(needed + 256ull, ge::kBnzwAlign);
            placeholder_toc = detail::serialize_c2_toc_json(
                loader.manifest(), out_data_offset, out_data_bytes, model, fuse_gu, info, out_tensors);
        }
    }

    report.resolved_model   = model;
    report.fused_gate_up    = fuse_gu;
    report.moe_layers       = info.num_moe_layers;
    report.num_experts      = E;
    report.hidden           = H;
    report.moe_inter        = I;
    report.in_tensors       = src_tensors.size();
    report.out_tensors      = out_tensors.size();
    report.repacked_tensors = repacked_count;
    report.verbatim_tensors = src_tensors.size() - repacked_count;
    report.added_c2_tensors = 2ull * info.num_moe_layers;
    report.in_file_bytes    = loader.file_size();
    report.out_data_bytes   = out_data_bytes;
    report.out_file_bytes   = out_data_offset + out_data_bytes;

    if (opt.dry_run) {
        report.ok = true;
        return true;
    }

    // Create parent directory if needed & open atomic temp file in the SAME directory as output_path.
    const std::filesystem::path out_fs(opt.output_path);
    if (out_fs.has_parent_path()) {
        std::error_code ec;
        std::filesystem::create_directories(out_fs.parent_path(), ec);
        if (ec) {
            detail::set_err(err, "failed to create output directory: " + ec.message());
            return false;
        }
    }
    const std::string tmp_path = opt.output_path + ".c2repack.tmp." + std::to_string(detail::current_pid());

    int in_fd  = detail::open_rdonly(opt.input_path);
    int out_fd = detail::open_create_trunc_rw(tmp_path);
    bool keep_tmp = false;
    struct CleanupGuard {
        int& in_f;
        int& out_f;
        const std::string& tmp;
        bool& keep;
        ~CleanupGuard() {
            detail::close_fd(in_f);
            detail::close_fd(out_f);
            if (!keep) {
                std::error_code ec;
                std::filesystem::remove(tmp, ec);
            }
        }
    } cleanup{in_fd, out_fd, tmp_path, keep_tmp};

    if (in_fd < 0) {
        detail::set_err(err, "failed to open input file: " + opt.input_path);
        return false;
    }
    if (out_fd < 0) {
        detail::set_err(err, "failed to create temp output file: " + tmp_path);
        return false;
    }

    std::mutex io_mu;
    const uint64_t in_doff = loader.header().data_offset;

    // 1. Stream-copy all non-MoE (verbatim) tensors in sorted offset order (16 MiB chunks, bit-exact!).
    std::vector<size_t> verbatim_indices;
    verbatim_indices.reserve(src_tensors.size() - static_cast<size_t>(repacked_count));
    for (size_t i = 0u; i < src_tensors.size(); ++i) {
        if (!is_moe_idx[i]) verbatim_indices.push_back(i);
    }
    std::sort(verbatim_indices.begin(), verbatim_indices.end(), [&](size_t a, size_t b) {
        return src_tensors[a].offset < src_tensors[b].offset;
    });

    constexpr uint64_t kCopyChunk = 16ull << 20;
    std::vector<uint8_t> copy_buf;
    for (size_t idx : verbatim_indices) {
        const auto& t = src_tensors[idx];
        const uint64_t aligned_len = align_up_u64(t.nbytes, ge::kBnzwAlign);
        uint32_t running_crc = 0u;
        const bool need_crc = !t.has_crc32;
        uint64_t done = 0ull;
        while (done < t.nbytes) {
            const uint64_t n = std::min<uint64_t>(kCopyChunk, t.nbytes - done);
            if (copy_buf.size() < n) copy_buf.resize(static_cast<size_t>(n));
            if (!detail::pread_exact(in_fd, copy_buf.data(), n, in_doff + t.offset + done, &io_mu)) {
                detail::set_err(err, "pread failed on verbatim tensor " + t.name);
                return false;
            }
            if (need_crc) {
                running_crc = ge::bnzw_crc32_parallel(running_crc, copy_buf.data(), static_cast<size_t>(n),
                                                      std::min<size_t>(nt, ge::kBnzwMaxPreadJobs));
            }
            if (!detail::pwrite_exact(out_fd, copy_buf.data(), n, out_data_offset + t.offset + done, &io_mu)) {
                detail::set_err(err, "pwrite failed on verbatim tensor " + t.name);
                return false;
            }
            done += n;
        }
        if (aligned_len > t.nbytes) {
            const uint64_t pad = aligned_len - t.nbytes;
            std::array<uint8_t, 256> zeros{};
            if (!detail::pwrite_exact(out_fd, zeros.data(), pad, out_data_offset + t.offset + t.nbytes, &io_mu)) {
                detail::set_err(err, "pwrite padding failed on verbatim tensor " + t.name);
                return false;
            }
        }
        if (need_crc) {
            out_tensors[idx].crc32 = running_crc;
        }
    }
    copy_buf.clear();
    copy_buf.shrink_to_fit();

    // 2. Stream-repack MoE layers in `batch_e` chunks (~96 MiB RAM on GLM-5.3 TP4!).
    const size_t one_w_e = size_t(H) * I;
    const size_t gu_w_e  = 2u * one_w_e;
    const size_t g_sc_e  = size_t(hb) * ib;
    const size_t gu_sc_e = 2u * g_sc_e;
    const size_t d_sc_e  = size_t(ib) * hb;

    std::vector<uint8_t> g_buf(size_t(batch_e) * one_w_e);
    std::vector<uint8_t> u_buf(size_t(batch_e) * one_w_e);
    std::vector<uint8_t> d_buf(size_t(batch_e) * one_w_e);
    std::vector<uint8_t> gu_out_buf(fuse_gu ? (size_t(batch_e) * gu_w_e) : 0u);
    std::vector<float>   gs_buf(size_t(batch_e) * g_sc_e);
    std::vector<float>   us_buf(size_t(batch_e) * g_sc_e);
    std::vector<float>   ds_buf(size_t(batch_e) * d_sc_e);
    std::vector<float>   gus_2d_buf(fuse_gu ? (size_t(batch_e) * gu_sc_e) : 0u);

    std::vector<float> layer_c2_gu(size_t(E) * gu_nb, 0.0f);
    std::vector<float> layer_c2_dn(size_t(E) * hb, 0.0f);
    std::vector<float> tmp_c2_g(fuse_gu ? 0u : (size_t(batch_e) * ib), 0.0f);
    std::vector<float> tmp_c2_u(fuse_gu ? 0u : (size_t(batch_e) * ib), 0.0f);

    const std::array<uint8_t, 256> kZeroPad{};

    for (size_t li = 0u; li < info.moe_layers.size(); ++li) {
        const auto& ll = info.moe_layers[li];
        std::fill(layer_c2_gu.begin(), layer_c2_gu.end(), 0.0f);
        std::fill(layer_c2_dn.begin(), layer_c2_dn.end(), 0.0f);

        for (uint32_t e0 = 0u; e0 < E; e0 += batch_e) {
            const uint32_t eb = std::min<uint32_t>(batch_e, E - e0);

            // Read `eb` experts' weights and scales.
            for (uint32_t j = 0u; j < eb; ++j) {
                const auto& ex = ll.experts[e0 + j];
                if (!detail::pread_exact(in_fd, d_buf.data() + size_t(j) * one_w_e, one_w_e, in_doff + ex.dw->offset, &io_mu) ||
                    !detail::pread_exact(in_fd, g_buf.data() + size_t(j) * one_w_e, one_w_e, in_doff + ex.gw->offset, &io_mu) ||
                    !detail::pread_exact(in_fd, u_buf.data() + size_t(j) * one_w_e, one_w_e, in_doff + ex.uw->offset, &io_mu) ||
                    !detail::pread_exact(in_fd, reinterpret_cast<uint8_t*>(ds_buf.data() + size_t(j) * d_sc_e),
                                         d_sc_e * sizeof(float), in_doff + ex.ds->offset, &io_mu) ||
                    !detail::pread_exact(in_fd, reinterpret_cast<uint8_t*>(gs_buf.data() + size_t(j) * g_sc_e),
                                         g_sc_e * sizeof(float), in_doff + ex.gs->offset, &io_mu) ||
                    !detail::pread_exact(in_fd, reinterpret_cast<uint8_t*>(us_buf.data() + size_t(j) * g_sc_e),
                                         g_sc_e * sizeof(float), in_doff + ex.us->offset, &io_mu)) {
                    detail::set_err(err, "pread failed on MoE L" + std::to_string(ll.layer_id) +
                                             ".E" + std::to_string(e0 + j));
                    return false;
                }
            }

            // Verify source CRC32 on all 6 MoE tensors before repacking (internal W22 P1-1: never launder
            // corrupted source bytes into freshly signed C2 CRCs!).
            {
                std::atomic<uint32_t> bad_j{eb};
                auto verify_src_range = [&](uint32_t beg, uint32_t end) {
                    for (uint32_t j = beg; j < end; ++j) {
                        if (bad_j.load(std::memory_order_relaxed) < eb) return;
                        const auto& ex = ll.experts[e0 + j];
                        auto src_ok = [&](const ge::BnzwTensorEntry* t, const void* p) -> bool {
                            return !t->has_crc32 ||
                                   ge::bnzw_crc32_update(0u, static_cast<const uint8_t*>(p), size_t(t->nbytes)) == t->crc32;
                        };
                        if (!src_ok(ex.dw, d_buf.data()  + size_t(j) * one_w_e) ||
                            !src_ok(ex.gw, g_buf.data()  + size_t(j) * one_w_e) ||
                            !src_ok(ex.uw, u_buf.data()  + size_t(j) * one_w_e) ||
                            !src_ok(ex.ds, ds_buf.data() + size_t(j) * d_sc_e)  ||
                            !src_ok(ex.gs, gs_buf.data() + size_t(j) * g_sc_e)  ||
                            !src_ok(ex.us, us_buf.data() + size_t(j) * g_sc_e)) {
                            uint32_t cur = bad_j.load(std::memory_order_relaxed);
                            while (j < cur && !bad_j.compare_exchange_weak(cur, j, std::memory_order_relaxed)) {}
                            return;
                        }
                    }
                };
                const uint32_t src_crc_nt = std::min<uint32_t>(nt, eb);
                if (src_crc_nt <= 1u) {
                    verify_src_range(0u, eb);
                } else {
                    std::vector<std::thread> vth;
                    vth.reserve(src_crc_nt - 1u);
                    const uint32_t per = (eb + src_crc_nt - 1u) / src_crc_nt;
                    for (uint32_t t = 1u; t < src_crc_nt; ++t) {
                        const uint32_t b = t * per;
                        const uint32_t e = std::min<uint32_t>(eb, b + per);
                        if (b < e) vth.emplace_back(verify_src_range, b, e);
                    }
                    verify_src_range(0u, std::min<uint32_t>(eb, per));
                    for (auto& th : vth) th.join();
                }
                const uint32_t fail_j = bad_j.load(std::memory_order_relaxed);
                if (fail_j < eb) {
                    detail::set_err(err, "source CRC32 mismatch on MoE L" + std::to_string(ll.layer_id) +
                                             ".E" + std::to_string(e0 + fail_j));
                    return false;
                }
            }

            // Multi-threaded exact per_nblk128 LUT repack.
            if (fuse_gu) {
                repack_fuse_gate_up_per_nblk128(
                    g_buf.data(), u_buf.data(), one_w_e,
                    gs_buf.data(), us_buf.data(), g_sc_e,
                    gu_out_buf.data(), gu_w_e,
                    gus_2d_buf.data(), gu_sc_e,
                    layer_c2_gu.data() + size_t(e0) * gu_nb,
                    eb, I, H, nt);
            } else {
                repack_routed_experts_per_nblk128(
                    g_buf.data(), g_buf.data(), gs_buf.data(), gs_buf.data(),
                    tmp_c2_g.data(), eb, I, H, nt);
                repack_routed_experts_per_nblk128(
                    u_buf.data(), u_buf.data(), us_buf.data(), us_buf.data(),
                    tmp_c2_u.data(), eb, I, H, nt);
                for (uint32_t j = 0u; j < eb; ++j) {
                    float* dst_c2 = layer_c2_gu.data() + size_t(e0 + j) * gu_nb;
                    std::memcpy(dst_c2,      tmp_c2_g.data() + size_t(j) * ib, ib * sizeof(float));
                    std::memcpy(dst_c2 + ib, tmp_c2_u.data() + size_t(j) * ib, ib * sizeof(float));
                }
            }
            repack_routed_experts_per_nblk128(
                d_buf.data(), d_buf.data(), ds_buf.data(), ds_buf.data(),
                layer_c2_dn.data() + size_t(e0) * hb, eb, H, I, nt);

            // Parallel per-tensor CRC32 over all `eb` experts (6 tensors/expert).
            std::vector<uint32_t> crcs(size_t(eb) * 6u, 0u);
            auto compute_crc_range = [&](uint32_t beg, uint32_t end) {
                for (uint32_t j = beg; j < end; ++j) {
                    const uint8_t* dw_p = d_buf.data() + size_t(j) * one_w_e;
                    const uint8_t* gw_p = fuse_gu ? (gu_out_buf.data() + size_t(j) * gu_w_e)
                                                  : (g_buf.data() + size_t(j) * one_w_e);
                    const uint8_t* uw_p = fuse_gu ? (gu_out_buf.data() + size_t(j) * gu_w_e + one_w_e)
                                                  : (u_buf.data() + size_t(j) * one_w_e);
                    const uint8_t* ds_p = reinterpret_cast<const uint8_t*>(ds_buf.data() + size_t(j) * d_sc_e);
                    const uint8_t* gs_p = reinterpret_cast<const uint8_t*>(
                        fuse_gu ? (gus_2d_buf.data() + size_t(j) * gu_sc_e)
                                : (gs_buf.data() + size_t(j) * g_sc_e));
                    const uint8_t* us_p = reinterpret_cast<const uint8_t*>(
                        fuse_gu ? (gus_2d_buf.data() + size_t(j) * gu_sc_e + g_sc_e)
                                : (us_buf.data() + size_t(j) * g_sc_e));
                    crcs[size_t(j) * 6u + 0u] = ge::bnzw_crc32_update(0u, dw_p, one_w_e);
                    crcs[size_t(j) * 6u + 1u] = ge::bnzw_crc32_update(0u, gw_p, one_w_e);
                    crcs[size_t(j) * 6u + 2u] = ge::bnzw_crc32_update(0u, uw_p, one_w_e);
                    crcs[size_t(j) * 6u + 3u] = ge::bnzw_crc32_update(0u, ds_p, d_sc_e * sizeof(float));
                    crcs[size_t(j) * 6u + 4u] = ge::bnzw_crc32_update(0u, gs_p, g_sc_e * sizeof(float));
                    crcs[size_t(j) * 6u + 5u] = ge::bnzw_crc32_update(0u, us_p, g_sc_e * sizeof(float));
                }
            };
            const uint32_t crc_nt = std::min<uint32_t>(nt, eb);
            if (crc_nt <= 1u) {
                compute_crc_range(0u, eb);
            } else {
                std::vector<std::thread> cth;
                cth.reserve(crc_nt - 1u);
                for (uint32_t t = 1u; t < crc_nt; ++t) {
                    cth.emplace_back(compute_crc_range, (eb * t) / crc_nt, (eb * (t + 1u)) / crc_nt);
                }
                compute_crc_range(0u, eb / crc_nt);
                for (auto& t : cth) t.join();
            }

            // Write repacked weights & broadcast 2D scales at their exact original offsets.
            for (uint32_t j = 0u; j < eb; ++j) {
                const auto& ex = ll.experts[e0 + j];
                const uint8_t* dw_p = d_buf.data() + size_t(j) * one_w_e;
                const uint8_t* gw_p = fuse_gu ? (gu_out_buf.data() + size_t(j) * gu_w_e)
                                              : (g_buf.data() + size_t(j) * one_w_e);
                const uint8_t* uw_p = fuse_gu ? (gu_out_buf.data() + size_t(j) * gu_w_e + one_w_e)
                                              : (u_buf.data() + size_t(j) * one_w_e);
                const uint8_t* ds_p = reinterpret_cast<const uint8_t*>(ds_buf.data() + size_t(j) * d_sc_e);
                const uint8_t* gs_p = reinterpret_cast<const uint8_t*>(
                    fuse_gu ? (gus_2d_buf.data() + size_t(j) * gu_sc_e)
                            : (gs_buf.data() + size_t(j) * g_sc_e));
                const uint8_t* us_p = reinterpret_cast<const uint8_t*>(
                    fuse_gu ? (gus_2d_buf.data() + size_t(j) * gu_sc_e + g_sc_e)
                            : (us_buf.data() + size_t(j) * g_sc_e));

                if (!detail::pwrite_exact(out_fd, dw_p, one_w_e, out_data_offset + ex.dw->offset, &io_mu) ||
                    !detail::pwrite_exact(out_fd, gw_p, one_w_e, out_data_offset + ex.gw->offset, &io_mu) ||
                    !detail::pwrite_exact(out_fd, uw_p, one_w_e, out_data_offset + ex.uw->offset, &io_mu) ||
                    !detail::pwrite_exact(out_fd, ds_p, d_sc_e * sizeof(float), out_data_offset + ex.ds->offset, &io_mu) ||
                    !detail::pwrite_exact(out_fd, gs_p, g_sc_e * sizeof(float), out_data_offset + ex.gs->offset, &io_mu) ||
                    !detail::pwrite_exact(out_fd, us_p, g_sc_e * sizeof(float), out_data_offset + ex.us->offset, &io_mu)) {
                    detail::set_err(err, "pwrite failed on MoE L" + std::to_string(ll.layer_id) +
                                             ".E" + std::to_string(e0 + j));
                    return false;
                }

                // Zero-pad any sub-256B scale tensors (e.g. mini synthetic tests with small H/I).
                auto pad_if_needed = [&](const ge::BnzwTensorEntry* e_ptr) -> bool {
                    const uint64_t al = align_up_u64(e_ptr->nbytes, ge::kBnzwAlign);
                    if (al > e_ptr->nbytes) {
                        return detail::pwrite_exact(out_fd, kZeroPad.data(), al - e_ptr->nbytes,
                                                    out_data_offset + e_ptr->offset + e_ptr->nbytes, &io_mu);
                    }
                    return true;
                };
                if (!pad_if_needed(ex.ds) || !pad_if_needed(ex.gs) || !pad_if_needed(ex.us)) {
                    detail::set_err(err, "pwrite scale pad failed on MoE L" + std::to_string(ll.layer_id));
                    return false;
                }

                out_tensors[name_to_out_idx.at(ex.dw->name)].crc32 = crcs[size_t(j) * 6u + 0u];
                out_tensors[name_to_out_idx.at(ex.gw->name)].crc32 = crcs[size_t(j) * 6u + 1u];
                out_tensors[name_to_out_idx.at(ex.uw->name)].crc32 = crcs[size_t(j) * 6u + 2u];
                out_tensors[name_to_out_idx.at(ex.ds->name)].crc32 = crcs[size_t(j) * 6u + 3u];
                out_tensors[name_to_out_idx.at(ex.gs->name)].crc32 = crcs[size_t(j) * 6u + 4u];
                out_tensors[name_to_out_idx.at(ex.us->name)].crc32 = crcs[size_t(j) * 6u + 5u];
            }
        }

        // Write appended compact c2 scale tensors for this layer (256B-aligned).
        const size_t gu_idx = appended_idx[li].gu_idx;
        const size_t dn_idx = appended_idx[li].dn_idx;
        const auto* gu_bytes_p = reinterpret_cast<const uint8_t*>(layer_c2_gu.data());
        const auto* dn_bytes_p = reinterpret_cast<const uint8_t*>(layer_c2_dn.data());
        out_tensors[gu_idx].crc32 = ge::bnzw_crc32_update(0u, gu_bytes_p, static_cast<size_t>(c2_gu_nbytes));
        out_tensors[dn_idx].crc32 = ge::bnzw_crc32_update(0u, dn_bytes_p, static_cast<size_t>(c2_dn_nbytes));

        if (!detail::pwrite_exact(out_fd, gu_bytes_p, c2_gu_nbytes,
                                  out_data_offset + out_tensors[gu_idx].offset, &io_mu) ||
            !detail::pwrite_exact(out_fd, dn_bytes_p, c2_dn_nbytes,
                                  out_data_offset + out_tensors[dn_idx].offset, &io_mu)) {
            detail::set_err(err, "pwrite compact c2 scales failed at L" + std::to_string(ll.layer_id));
            return false;
        }
        const uint64_t gu_pad = align_up_u64(c2_gu_nbytes, ge::kBnzwAlign) - c2_gu_nbytes;
        const uint64_t dn_pad = align_up_u64(c2_dn_nbytes, ge::kBnzwAlign) - c2_dn_nbytes;
        if (gu_pad > 0ull && !detail::pwrite_exact(out_fd, kZeroPad.data(), gu_pad,
                                                   out_data_offset + out_tensors[gu_idx].offset + c2_gu_nbytes, &io_mu)) {
            detail::set_err(err, "pwrite c2_gu pad failed");
            return false;
        }
        if (dn_pad > 0ull && !detail::pwrite_exact(out_fd, kZeroPad.data(), dn_pad,
                                                   out_data_offset + out_tensors[dn_idx].offset + c2_dn_nbytes, &io_mu)) {
            detail::set_err(err, "pwrite c2_dn pad failed");
            return false;
        }
    }

    // 3. Serialize final JSON TOC with exact CRCs and write Header + V2Ext + TOC + padding.
    const std::string final_toc = detail::serialize_c2_toc_json(
        loader.manifest(), out_data_offset, out_data_bytes, model, fuse_gu, info, out_tensors);
    if (toc_offset + final_toc.size() > out_data_offset) {
        detail::set_err(err, "internal error: final TOC exceeded reserved data_offset (" +
                                 std::to_string(toc_offset + final_toc.size()) + " > " +
                                 std::to_string(out_data_offset) + ")");
        return false;
    }

    ge::BnzwHeader hdr = loader.header();
    std::memcpy(hdr.magic, ge::kBnzwMagic, 8u);
    hdr.version      = ge::kBnzwVersionV2;
    hdr.flags        = (loader.header().flags & (ge::kBnzwFlagHasEngram | ge::kBnzwFlagHasDiffusion)) |
                       ge::kBnzwFlagHasCrc32 |
                       kBnzwFlagC2PerNblk128 |
                       (fuse_gu ? kBnzwFlagC2FusedGateUp : 0u);
    hdr.align_bytes  = static_cast<uint32_t>(ge::kBnzwAlign);
    hdr.tensor_count = static_cast<uint32_t>(out_tensors.size());
    hdr.toc_offset   = toc_offset;
    hdr.toc_len      = final_toc.size();
    hdr.data_offset  = out_data_offset;
    hdr.data_bytes   = out_data_bytes;

    ge::BnzwHeaderV2Ext v2_ext{};
    v2_ext.toc_crc32 = ge::bnzw_crc32_update(
        0u, reinterpret_cast<const uint8_t*>(final_toc.data()), final_toc.size());
    v2_ext.reserved  = 0u;
    report.out_toc_crc32 = v2_ext.toc_crc32;

    if (!detail::pwrite_exact(out_fd, reinterpret_cast<const uint8_t*>(&hdr), sizeof(hdr), 0ull, &io_mu) ||
        !detail::pwrite_exact(out_fd, reinterpret_cast<const uint8_t*>(&v2_ext), sizeof(v2_ext), ge::kBnzwHeaderSize, &io_mu) ||
        !detail::pwrite_exact(out_fd, reinterpret_cast<const uint8_t*>(final_toc.data()),
                              final_toc.size(), toc_offset, &io_mu)) {
        detail::set_err(err, "pwrite header/TOC failed");
        return false;
    }
    const uint64_t hdr_pad = out_data_offset - (toc_offset + final_toc.size());
    if (hdr_pad > 0ull) {
        std::vector<uint8_t> zpad(static_cast<size_t>(hdr_pad), 0u);
        if (!detail::pwrite_exact(out_fd, zpad.data(), hdr_pad, toc_offset + final_toc.size(), &io_mu)) {
            detail::set_err(err, "pwrite header padding failed");
            return false;
        }
    }

    if (!detail::fsync_fd(out_fd)) {
        detail::set_err(err, "fsync temp output file failed");
        return false;
    }
    detail::close_fd(out_fd);
    detail::close_fd(in_fd);

    // 4. Optional full round-trip + bit-exact verification BEFORE atomic publish!
    if (opt.verify) {
        std::string verr;
        if (!verify_c2_bnzw_against_source(opt.input_path, tmp_path, fuse_gu, &verr)) {
            detail::set_err(err, verr);
            return false;
        }
        report.verified_cpu       = true;
        report.verified_bit_exact = true;
    }

    // 5. Atomic rename temp -> final output path + parent directory fsync for crash durability.
    std::error_code rec;
    std::filesystem::rename(tmp_path, opt.output_path, rec);
    if (rec) {
        detail::set_err(err, "atomic rename failed (" + tmp_path + " -> " + opt.output_path + "): " + rec.message());
        return false;
    }
#if !defined(_WIN32)
    {
        std::filesystem::path parent = std::filesystem::path(opt.output_path).parent_path();
        if (parent.empty()) parent = ".";
        const int dfd = ::open(parent.c_str(), O_RDONLY | O_DIRECTORY);
        if (dfd >= 0) {
            (void)::fsync(dfd);
            ::close(dfd);
        }
    }
#endif
    keep_tmp = true;
    report.ok = true;
    return true;
}

} // namespace banz_c2_pack
