// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: Offline All-FP8 Dense Projection `.bnzw` Format, Streaming Multi-Threaded
// Converter (`BF16 -> Gaudi 2 IEEE FP8_143` per-N-block-128 or per-N-channel, `splitk=0`),
// Optional Contiguous Projection Fusion, Fail-Closed Detector, and Stage-2 Loader Hooks.
//
// Design invariants:
//   - 100% backward-compatible `.bnzw` v2 format (64B BnzwHeader + 8B BnzwHeaderV2Ext + 256B align).
//   - Header flag `kBnzwFlagDensePerNblk128Fp8 = 1u << 5` (and optional `kBnzwFlagDenseFusedProj = 1u << 6`),
//     strictly PRESERVING `kBnzwFlagHasEngram`, `kBnzwFlagHasDiffusion`, `kBnzwFlagC2PerNblk128`,
//     and `kBnzwFlagC2FusedGateUp` when present (so combined `c2 + dense_fp8` packs work seamlessly!).
//   - ZERO scale interleaving: ALL `<weight>.dense_fp8_scale` (and optional fused scale) tensors are
//     appended in a dedicated `dense_fp8_scales` section at the end of the payload (strictly AFTER all
//     weight tensors), guaranteeing paired weights (`in_proj_qkv`+`in_proj_z`, `in_proj_a`+`in_proj_b`,
//     `shared_expert.gate_proj`+`up_proj`, GLM-5.3 `experts.{e}.gate_proj`+`up_proj`, etc.) remain
//     0-byte-gap contiguous!
//   - Fail-closed accuracy & integrity:
//       * Verifies source IEEE CRC32 on EVERY tensor before converting/copying (never launders corrupt bytes).
//       * Rejects any BF16 source tensor containing NaN or Inf.
//       * Emits ZERO reserved Gaudi 2 `exp==15` FP8_143 bytes (`(b & 0x78u) != 0x78u`).
//       * Measures exact FP64 per-tensor cosine similarity vs BF16 source and fails closed if any tensor
//         drops below `opt.min_cosine` (default `0.999`).
//       * Refuses in-place overwrite and double-repack.
#pragma once

#include "banz_c2_pack_format.hpp"

#include <algorithm>
#include <array>
#include <atomic>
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
#include <unordered_set>
#include <utility>
#include <vector>

namespace banz_dense_fp8 {

// -----------------------------------------------------------------------------
// Format flags, granularity, and naming contract
// -----------------------------------------------------------------------------

// Bits above `banz_c2_pack::kBnzwFlagC2FusedGateUp` (1u << 4) in `ge::BnzwHeader::flags`.
inline constexpr uint32_t kBnzwFlagDensePerNblk128Fp8 = 1u << 5; // Dense BF16 projections converted to splitk=0 FP8_143
inline constexpr uint32_t kBnzwFlagDenseFusedProj     = 1u << 6; // Contiguous multi-proj groups reordered + fused scales
inline constexpr uint32_t kDenseFp8FormatVersion      = 1u;
inline constexpr uint32_t kDenseNBlk128               = 128u;
inline constexpr double   kDefaultMinCosine           = 0.999;

inline constexpr const char* kDenseScaleSuffix = ".dense_fp8_scale";

enum class DenseScaleGranularity : uint8_t {
    PerNblk128 = 0, // 1 F32 scale per 128 output rows: shape [N / 128]
    PerChannel = 1, // 1 F32 scale per output row:      shape [N]
};

inline const char* granularity_name(DenseScaleGranularity g) noexcept {
    switch (g) {
        case DenseScaleGranularity::PerNblk128: return "per_nblk128";
        case DenseScaleGranularity::PerChannel: return "per_channel";
    }
    return "per_nblk128";
}

inline std::string dense_fp8_scale_name(const std::string& weight_name) {
    return weight_name + kDenseScaleSuffix;
}

inline bool is_dense_fp8_scale_name(const std::string& name) noexcept {
    static constexpr size_t kSufLen = 16u; // strlen(".dense_fp8_scale")
    return name.size() > kSufLen &&
           name.compare(name.size() - kSufLen, kSufLen, kDenseScaleSuffix) == 0;
}

inline bool is_any_scale_name(const std::string& name) noexcept {
    if (is_dense_fp8_scale_name(name)) return true;
    auto ends_with = [&](const char* suf) -> bool {
        const size_t n = std::strlen(suf);
        return name.size() >= n && name.compare(name.size() - n, n, suf) == 0;
    };
    return ends_with("_scale_inv") ||
           ends_with(".scale_inv") ||
           ends_with(".c2_gate_up_scale") ||
           ends_with(".c2_down_scale");
}

// Fused scale tensor names emitted under `--fuse-proj`.
inline std::string qwen4_fused_qkv_scale_name(uint32_t layer) {
    return "model.language_model.layers." + std::to_string(layer) + ".self_attn.fused_qkv" + kDenseScaleSuffix;
}
inline std::string qwen4_fused_ple_kv_scale_name(uint32_t layer) {
    return "model.language_model.layers." + std::to_string(layer) + ".ple.fused_kv" + kDenseScaleSuffix;
}
inline std::string glm53_fused_kda_qkv_scale_name(uint32_t layer) {
    return "model.language_model.layers." + std::to_string(layer) + ".self_attn.fused_kda_qkv" + kDenseScaleSuffix;
}
inline std::string glm53_fused_kda_qkv_faga_scale_name(uint32_t layer) {
    return "model.language_model.layers." + std::to_string(layer) + ".self_attn.fused_kda_qkv_faga" + kDenseScaleSuffix;
}

// -----------------------------------------------------------------------------
// Exact BF16 -> Gaudi 2 IEEE FP8_143 (bias=7, max=240.0, RNE) quantization math
// -----------------------------------------------------------------------------

inline float bf16_to_f32(uint16_t u) noexcept {
    const uint32_t bits = static_cast<uint32_t>(u) << 16u;
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

inline uint16_t f32_to_bf16_rne(float f) noexcept {
    uint32_t bits = 0u;
    std::memcpy(&bits, &f, sizeof(bits));
    const uint32_t abs_b = bits & 0x7FFFFFFFu;
    if (abs_b > 0x7F800000u) return static_cast<uint16_t>((bits >> 16u) | 0x0040u); // quiet NaN
    const uint32_t lsb = (bits >> 16u) & 1u;
    bits += 0x7FFFu + lsb;
    return static_cast<uint16_t>(bits >> 16u);
}

struct DenseQuantStats {
    bool     ok                  = false;
    bool     had_nan_or_inf      = false;
    uint32_t bad_row             = 0u;
    uint32_t bad_col             = 0u;
    uint64_t reserved_exp15_cnt  = 0ull;
    double   cosine              = 0.0;
    double   worst_block_cosine  = 1.0;
    float    max_abs_err         = 0.0f;
};

// Quantize a 2D BF16 row-major `[N, K]` weight matrix into Gaudi 2 IEEE FP8_143 `[N, K]`
// with 1D F32 output scales (`[N/128]` for PerNblk128 or `[N]` for PerChannel).
// Multi-threaded over output blocks; computes exact FP64 cosine similarity & fails closed on NaN/Inf.
inline DenseQuantStats quantize_bf16_2d_to_g2fp8_143(
    const uint16_t* src_bf16,
    uint8_t* dst_fp8,
    float* dst_scales,
    uint32_t N,
    uint32_t K,
    DenseScaleGranularity gran = DenseScaleGranularity::PerNblk128,
    uint32_t num_threads = 16u) {
    DenseQuantStats st{};
    const uint32_t n_blk = (gran == DenseScaleGranularity::PerNblk128) ? kDenseNBlk128 : 1u;
    if (!src_bf16 || !dst_fp8 || !dst_scales || N == 0u || K == 0u || (N % n_blk) != 0u) {
        return st;
    }

    const uint32_t num_blocks = N / n_blk;
    const uint32_t nt = std::min<uint32_t>(
        std::max<uint32_t>(1u, std::min<uint32_t>(num_threads, 64u)), num_blocks);
    const auto& dec = banz_c2_pack::g2fp8_143_dec_table();

    struct ThreadAccum {
        bool     bad         = false;
        uint32_t bad_r       = 0u;
        uint32_t bad_c       = 0u;
        uint64_t exp15_cnt   = 0ull;
        double   dot         = 0.0;
        double   nsrc        = 0.0;
        double   ndeq        = 0.0;
        double   worst_bcos  = 1.0;
        float    max_abs_err = 0.0f;
    };
    std::vector<ThreadAccum> acc(nt);

    auto run_range = [&](uint32_t tid, uint32_t b_beg, uint32_t b_end) {
        ThreadAccum& a = acc[tid];
        for (uint32_t bi = b_beg; bi < b_end; ++bi) {
            const uint32_t r0 = bi * n_blk;
            const uint32_t r1 = r0 + n_blk;

            // 1. Exact uint16 magnitude scan + fail-closed NaN/Inf check.
            uint16_t max_u = 0u;
            for (uint32_t r = r0; r < r1; ++r) {
                const uint16_t* row = src_bf16 + size_t(r) * K;
                for (uint32_t c = 0u; c < K; ++c) {
                    const uint16_t au = static_cast<uint16_t>(row[c] & 0x7FFFu);
                    if (au >= 0x7F80u) {
                        a.bad   = true;
                        a.bad_r = r;
                        a.bad_c = c;
                        return;
                    }
                    if (au > max_u) max_u = au;
                }
            }

            const float amax  = bf16_to_f32(max_u);
            const float scale = (amax > 0.0f) ? (amax / 240.0f) : 1.0f;
            const float inv_s = (amax > 0.0f) ? (1.0f / scale) : 0.0f;
            dst_scales[bi]    = scale;

            // 2. Quantize elements to Gaudi 2 FP8_143 RNE & accumulate FP64 cosine stats.
            double b_dot = 0.0, b_nsrc = 0.0, b_ndeq = 0.0;
            for (uint32_t r = r0; r < r1; ++r) {
                const uint16_t* srow = src_bf16 + size_t(r) * K;
                uint8_t*        drow = dst_fp8  + size_t(r) * K;
                for (uint32_t c = 0u; c < K; ++c) {
                    const float v   = bf16_to_f32(srow[c]);
                    const uint8_t q = (inv_s > 0.0f)
                        ? banz_c2_pack::f32_to_g2fp8_143_rne(v * inv_s)
                        : 0u;
                    if ((q & 0x78u) == 0x78u) ++a.exp15_cnt;
                    drow[c] = q;

                    const float deq_f = dec[q] * scale;
                    const float aerr  = std::fabs(v - deq_f);
                    if (aerr > a.max_abs_err) a.max_abs_err = aerr;

                    const double vd = static_cast<double>(v);
                    const double dd = static_cast<double>(deq_f);
                    b_dot  += vd * dd;
                    b_nsrc += vd * vd;
                    b_ndeq += dd * dd;
                }
            }
            a.dot  += b_dot;
            a.nsrc += b_nsrc;
            a.ndeq += b_ndeq;
            if (b_nsrc > 0.0) {
                const double denom = std::sqrt(b_nsrc) * std::sqrt(b_ndeq);
                const double bcos  = (denom > 0.0) ? (b_dot / denom) : 0.0;
                if (bcos < a.worst_bcos) a.worst_bcos = bcos;
            }
        }
    };

    if (nt <= 1u) {
        run_range(0u, 0u, num_blocks);
    } else {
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
            const uint32_t b0 = (num_blocks * t) / nt;
            const uint32_t b1 = (num_blocks * (t + 1u)) / nt;
            jg.th.emplace_back(run_range, t, b0, b1);
        }
        run_range(0u, 0u, num_blocks / nt);
    }

    double tot_dot = 0.0, tot_nsrc = 0.0, tot_ndeq = 0.0;
    for (uint32_t t = 0u; t < nt; ++t) {
        if (acc[t].bad) {
            st.had_nan_or_inf = true;
            st.bad_row        = acc[t].bad_r;
            st.bad_col        = acc[t].bad_c;
            st.ok             = false;
            return st;
        }
        st.reserved_exp15_cnt += acc[t].exp15_cnt;
        tot_dot  += acc[t].dot;
        tot_nsrc += acc[t].nsrc;
        tot_ndeq += acc[t].ndeq;
        if (acc[t].worst_bcos < st.worst_block_cosine) st.worst_block_cosine = acc[t].worst_bcos;
        if (acc[t].max_abs_err > st.max_abs_err) st.max_abs_err = acc[t].max_abs_err;
    }

    if (tot_nsrc == 0.0) {
        st.cosine = 1.0;
    } else {
        const double denom = std::sqrt(tot_nsrc) * std::sqrt(tot_ndeq);
        st.cosine = (denom > 0.0) ? (tot_dot / denom) : 0.0;
    }
    st.ok = (st.reserved_exp15_cnt == 0ull) && std::isfinite(st.cosine);
    return st;
}

// Compute exact FP64 cosine similarity between a BF16 `[N, K]` reference and quantized FP8 `[N, K]`
// + 1D F32 scales (`[N / n_blk]`). Fails closed if any reserved exp==15 byte or non-finite scale is found.
inline bool verify_fp8_against_bf16_cosine(
    const uint16_t* src_bf16,
    const uint8_t* got_fp8,
    const float* got_scales,
    uint32_t N,
    uint32_t K,
    DenseScaleGranularity gran,
    double& out_cosine,
    std::string* err = nullptr) {
    const uint32_t n_blk = (gran == DenseScaleGranularity::PerNblk128) ? kDenseNBlk128 : 1u;
    if (!src_bf16 || !got_fp8 || !got_scales || N == 0u || K == 0u || (N % n_blk) != 0u) {
        banz_c2_pack::detail::set_err(err, "invalid arguments to verify_fp8_against_bf16_cosine");
        return false;
    }
    const uint32_t num_blocks = N / n_blk;
    const auto& dec = banz_c2_pack::g2fp8_143_dec_table();

    double dot = 0.0, nsrc = 0.0, ndeq = 0.0;
    for (uint32_t bi = 0u; bi < num_blocks; ++bi) {
        const float sc = got_scales[bi];
        if (!std::isfinite(sc) || sc <= 0.0f) {
            banz_c2_pack::detail::set_err(err, "non-finite or non-positive scale at block " + std::to_string(bi));
            return false;
        }
        const uint32_t r0 = bi * n_blk;
        const uint32_t r1 = r0 + n_blk;
        for (uint32_t r = r0; r < r1; ++r) {
            const uint16_t* srow = src_bf16 + size_t(r) * K;
            const uint8_t*  qrow = got_fp8  + size_t(r) * K;
            for (uint32_t c = 0u; c < K; ++c) {
                const uint16_t au = static_cast<uint16_t>(srow[c] & 0x7FFFu);
                if (au >= 0x7F80u) {
                    banz_c2_pack::detail::set_err(err, "source BF16 has NaN/Inf");
                    return false;
                }
                const uint8_t q = qrow[c];
                if ((q & 0x78u) == 0x78u) {
                    banz_c2_pack::detail::set_err(err, "output FP8 contains reserved exp==15 code");
                    return false;
                }
                const double vd = static_cast<double>(bf16_to_f32(srow[c]));
                const double dd = static_cast<double>(dec[q] * sc);
                dot  += vd * dd;
                nsrc += vd * vd;
                ndeq += dd * dd;
            }
        }
    }
    if (nsrc == 0.0) {
        out_cosine = 1.0;
    } else {
        const double denom = std::sqrt(nsrc) * std::sqrt(ndeq);
        out_cosine = (denom > 0.0) ? (dot / denom) : 0.0;
    }
    if (!std::isfinite(out_cosine)) {
        banz_c2_pack::detail::set_err(err, "computed cosine similarity is non-finite");
        return false;
    }
    return true;
}

// -----------------------------------------------------------------------------
// Dense projection classification & layout rules (Qwen4 & GLM-5.3)
// -----------------------------------------------------------------------------

namespace detail {

inline bool starts_with(const std::string& s, const char* pre) noexcept {
    const size_t n = std::strlen(pre);
    return s.size() >= n && s.compare(0u, n, pre) == 0;
}

inline bool ends_with(const std::string& s, const char* suf) noexcept {
    const size_t n = std::strlen(suf);
    return s.size() >= n && s.compare(s.size() - n, n, suf) == 0;
}

// Parse "model.language_model.layers.<L>.<rest>"
inline bool parse_lm_layer_name(const std::string& name, uint32_t& out_layer, std::string& out_rest) {
    static constexpr const char kPre[] = "model.language_model.layers.";
    static constexpr size_t kPreLen = sizeof(kPre) - 1u;
    if (name.size() <= kPreLen || name.compare(0u, kPreLen, kPre) != 0) return false;
    const size_t dot = name.find('.', kPreLen);
    if (dot == std::string::npos) return false;
    if (!banz_c2_pack::detail::parse_u32_decimal(name.substr(kPreLen, dot - kPreLen), out_layer)) return false;
    out_rest = name.substr(dot + 1u);
    return !out_rest.empty();
}

// Return true iff a BF16 2D tensor should be quantized to dense FP8_143 for the resolved model.
// Strictly preserves:
//   - Qwen4 tiny/sensitive SRAM-pinned weights: `in_proj_a`, `in_proj_b`, `block_inject_weight`,
//     `mlp.gate.weight` (router), `shared_expert_gate.weight`, `indexer.*`, `embed_tokens`, `mtp.*`,
//     all norms/conv1d, all routed MoE `*.mlp.experts.*`.
//   - GLM-5.3 sensitive/existing-FP8 weights: `f_b_proj`, `g_b_proj`, `b_proj`, `kv_b_proj`,
//     `hc_attn_fn`, `hc_ffn_fn`, `mlp.gate.weight` (router), `indexer.*`, `embed_tokens`,
//     all existing FP8 MLA/Dense/Shared/MoE weights & scales (and `f_a_proj`/`g_a_proj` unless opted in).
inline bool is_dense_fp8_target(const ge::BnzwTensorEntry& e,
                                banz_c2_pack::C2ModelKind model,
                                DenseScaleGranularity gran,
                                bool quant_lm_head,
                                bool quant_kda_gates) {
    if (e.dtype != ge::BnzwDType::BF16 || e.shape.size() != 2u) return false;
    const int64_t N = e.shape[0];
    const int64_t K = e.shape[1];
    if (N <= 0 || K <= 0 || N > 1048576 || K > 1048576) return false;
    const int64_t n_blk = (gran == DenseScaleGranularity::PerNblk128) ? int64_t(kDenseNBlk128) : 1;
    if ((N % n_blk) != 0) return false;
    if (N < 128 || K < 128) return false;

    const std::string& nm = e.name;
    if (is_any_scale_name(nm)) return false;
    if (starts_with(nm, "mtp.")) return false;
    if (nm.find(".mlp.experts.") != std::string::npos) return false;
    if (nm == "model.language_model.embed_tokens.weight") return false;
    if (nm == "lm_head.weight") return quant_lm_head;

    if (model == banz_c2_pack::C2ModelKind::Qwen4) {
        if (nm == "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight" ||
            nm == "model.language_model.hyper_connection_mixer.input_mix_weight_up.weight") {
            return true;
        }
        uint32_t layer = 0u;
        std::string rest;
        if (!parse_lm_layer_name(nm, layer, rest)) return false;
        // Audit A Section 3.2 exact 9 major dense projection groups (414 tensors on 40L Qwen4):
        return rest == "linear_attn.in_proj_qkv.weight" ||
               rest == "linear_attn.in_proj_z.weight" ||
               rest == "linear_attn.out_proj.weight" ||
               rest == "self_attn.q_proj.weight" ||
               rest == "self_attn.k_proj.weight" ||
               rest == "self_attn.v_proj.weight" ||
               rest == "self_attn.o_proj.weight" ||
               rest == "attn_hyper_connection.input_mix_weight_down.weight" ||
               rest == "attn_hyper_connection.input_mix_weight_up.weight" ||
               rest == "mlp_hyper_connection.input_mix_weight_down.weight" ||
               rest == "mlp_hyper_connection.input_mix_weight_up.weight" ||
               rest == "mlp.shared_expert.gate_proj.weight" ||
               rest == "mlp.shared_expert.up_proj.weight" ||
               rest == "mlp.shared_expert.down_proj.weight" ||
               rest == "ple.key_proj.weight" ||
               rest == "ple.value_proj.weight";
    }

    if (model == banz_c2_pack::C2ModelKind::Glm53) {
        uint32_t layer = 0u;
        std::string rest;
        if (!parse_lm_layer_name(nm, layer, rest)) return false;
        // Audit B Section 3.1: 34L KDA BF16 q/k/v/o projections (MLA o_proj is already F8_E4M3 so skipped!).
        if (rest == "self_attn.q_proj.weight" ||
            rest == "self_attn.k_proj.weight" ||
            rest == "self_attn.v_proj.weight" ||
            rest == "self_attn.o_proj.weight") {
            return true;
        }
        if (quant_kda_gates &&
            (rest == "self_attn.f_a_proj.weight" || rest == "self_attn.g_a_proj.weight")) {
            return true;
        }
        return false;
    }

    return false;
}

// Compute a deterministic ordering of source tensor indices that:
//   1. Keeps all non-scale tensors strictly BEFORE all scale tensors (NEVER interleaves scales!).
//   2. Preserves all required contiguous runs (`in_proj_qkv`+`in_proj_z`, `in_proj_a`+`in_proj_b`,
//      `shared_expert.gate_proj`+`up_proj`, GLM-5.3 `experts.{e}.gate_proj`+`up_proj` + scales).
//   3. When `fuse_proj == true`, additionally groups multi-projection GEMM families contiguously
//      with 0-byte gap:
//      - Qwen4: `[q_proj, k_proj, v_proj]` (`F2`, 9216x2048), `[ple.key_proj, ple.value_proj]` (`F5`, 10240x2048)
//      - GLM-5.3 KDA: `[q_proj, k_proj, v_proj (, f_a_proj, g_a_proj if quant_kda_gates)]`,
//        plus `[f_a_proj, g_a_proj]` (when BF16) and `[f_b_proj, g_b_proj]` (for batch=2 BGEMM).
struct FusedScaleGroup {
    std::string              fused_scale_name;
    std::vector<std::string> member_weight_names; // ordered identically to contiguous payload layout
    int64_t                  total_n = 0;
};

inline void build_output_order_and_fused_groups(
    const std::vector<ge::BnzwTensorEntry>& src_tensors,
    banz_c2_pack::C2ModelKind model,
    bool fuse_proj,
    bool quant_kda_gates,
    const std::unordered_set<std::string>& quant_set,
    std::vector<size_t>& out_order,
    std::vector<FusedScaleGroup>& out_fused_groups) {
    out_order.clear();
    out_fused_groups.clear();

    // Index by name for fast group lookup.
    std::unordered_map<std::string, size_t> name_to_idx;
    name_to_idx.reserve(src_tensors.size() * 2u + 1u);
    for (size_t i = 0u; i < src_tensors.size(); ++i) {
        name_to_idx[src_tensors[i].name] = i;
    }

    // Build contiguous follower chains: `leader_idx -> [follower1, follower2, ...]`.
    // Followers are emitted immediately after their leader (0-byte gap when 256B-sized!).
    std::unordered_map<size_t, std::vector<size_t>> followers;
    std::unordered_set<size_t> is_follower;

    auto link_group = [&](const std::vector<std::string>& names) -> bool {
        std::vector<size_t> idxs;
        idxs.reserve(names.size());
        for (const auto& nm : names) {
            auto it = name_to_idx.find(nm);
            if (it == name_to_idx.end()) return false;
            idxs.push_back(it->second);
        }
        if (idxs.size() < 2u) return false;
        for (size_t k = 1u; k < idxs.size(); ++k) {
            if (is_follower.count(idxs[k]) != 0u) return false;
        }
        auto& fl = followers[idxs[0]];
        for (size_t k = 1u; k < idxs.size(); ++k) {
            fl.push_back(idxs[k]);
            is_follower.insert(idxs[k]);
        }
        return true;
    };

    // Collect layer IDs present in source manifest (sorted).
    std::map<uint32_t, bool> layer_ids;
    for (const auto& t : src_tensors) {
        uint32_t l = 0u;
        std::string rest;
        if (parse_lm_layer_name(t.name, l, rest)) layer_ids[l] = true;
    }

    if (model == banz_c2_pack::C2ModelKind::Qwen4) {
        for (const auto& [l, _] : layer_ids) {
            const std::string lp = "model.language_model.layers." + std::to_string(l) + ".";
            // Always enforce paired contiguity (never allow gaps or interleaved scales!).
            link_group({lp + "linear_attn.in_proj_qkv.weight", lp + "linear_attn.in_proj_z.weight"});
            link_group({lp + "linear_attn.in_proj_a.weight",   lp + "linear_attn.in_proj_b.weight"});
            link_group({lp + "mlp.shared_expert.gate_proj.weight", lp + "mlp.shared_expert.up_proj.weight"});

            if (fuse_proj) {
                const std::vector<std::string> qkv = {
                    lp + "self_attn.q_proj.weight",
                    lp + "self_attn.k_proj.weight",
                    lp + "self_attn.v_proj.weight",
                };
                if (link_group(qkv) &&
                    quant_set.count(qkv[0]) && quant_set.count(qkv[1]) && quant_set.count(qkv[2])) {
                    FusedScaleGroup fg{};
                    fg.fused_scale_name    = qwen4_fused_qkv_scale_name(l);
                    fg.member_weight_names = qkv;
                    fg.total_n = src_tensors[name_to_idx[qkv[0]]].shape[0] +
                                 src_tensors[name_to_idx[qkv[1]]].shape[0] +
                                 src_tensors[name_to_idx[qkv[2]]].shape[0];
                    out_fused_groups.push_back(std::move(fg));
                }
                const std::vector<std::string> ple_kv = {
                    lp + "ple.key_proj.weight",
                    lp + "ple.value_proj.weight",
                };
                if (link_group(ple_kv) &&
                    quant_set.count(ple_kv[0]) && quant_set.count(ple_kv[1])) {
                    FusedScaleGroup fg{};
                    fg.fused_scale_name    = qwen4_fused_ple_kv_scale_name(l);
                    fg.member_weight_names = ple_kv;
                    fg.total_n = src_tensors[name_to_idx[ple_kv[0]]].shape[0] +
                                 src_tensors[name_to_idx[ple_kv[1]]].shape[0];
                    out_fused_groups.push_back(std::move(fg));
                }
            }
        }
    } else if (model == banz_c2_pack::C2ModelKind::Glm53 && fuse_proj) {
        for (const auto& [l, _] : layer_ids) {
            const std::string lp = "model.language_model.layers." + std::to_string(l) + ".";
            const std::string qn  = lp + "self_attn.q_proj.weight";
            const std::string kn  = lp + "self_attn.k_proj.weight";
            const std::string vn  = lp + "self_attn.v_proj.weight";
            const std::string fan = lp + "self_attn.f_a_proj.weight";
            const std::string gan = lp + "self_attn.g_a_proj.weight";
            const std::string fbn = lp + "self_attn.f_b_proj.weight";
            const std::string gbn = lp + "self_attn.g_b_proj.weight";

            if (quant_set.count(qn) && quant_set.count(kn) && quant_set.count(vn)) {
                if (quant_kda_gates && quant_set.count(fan) && quant_set.count(gan)) {
                    const std::vector<std::string> g5 = {qn, kn, vn, fan, gan};
                    if (link_group(g5)) {
                        FusedScaleGroup fg{};
                        fg.fused_scale_name    = glm53_fused_kda_qkv_faga_scale_name(l);
                        fg.member_weight_names = g5;
                        for (const auto& m : g5) fg.total_n += src_tensors[name_to_idx[m]].shape[0];
                        out_fused_groups.push_back(std::move(fg));
                    }
                } else {
                    const std::vector<std::string> g3 = {qn, kn, vn};
                    if (link_group(g3)) {
                        FusedScaleGroup fg{};
                        fg.fused_scale_name    = glm53_fused_kda_qkv_scale_name(l);
                        fg.member_weight_names = g3;
                        for (const auto& m : g3) fg.total_n += src_tensors[name_to_idx[m]].shape[0];
                        out_fused_groups.push_back(std::move(fg));
                    }
                    // Group BF16 [f_a, g_a] contiguously for 2-way BF16 GEMM too!
                    link_group({fan, gan});
                }
                // Group BF16 [f_b, g_b] contiguously for batch=2 BGEMM (Audit B #3)!
                link_group({fbn, gbn});
            }
        }
    }

    // Emit non-scale tensors first (preserving original relative order + contiguous follower chains),
    // then emit all pre-existing scale tensors (preserving their exact original relative order!).
    out_order.reserve(src_tensors.size());
    std::vector<size_t> existing_scale_indices;
    for (size_t i = 0u; i < src_tensors.size(); ++i) {
        if (is_any_scale_name(src_tensors[i].name)) {
            existing_scale_indices.push_back(i);
            continue;
        }
        if (is_follower.count(i) != 0u) continue;
        out_order.push_back(i);
        auto fit = followers.find(i);
        if (fit != followers.end()) {
            for (size_t fi : fit->second) out_order.push_back(fi);
        }
    }
    for (size_t si : existing_scale_indices) {
        out_order.push_back(si);
    }
}

} // namespace detail

// -----------------------------------------------------------------------------
// Fail-Closed Dense-FP8 Prepacked Detector (`is_dense_fp8_prepacked`)
// -----------------------------------------------------------------------------

struct DenseFp8PackInfo {
    bool                      ok                 = false;
    bool                      has_dense_fp8_flag = false;
    bool                      has_fused_proj     = false;
    bool                      has_c2_flag        = false;
    bool                      has_c2_fused_gu    = false;
    banz_c2_pack::C2ModelKind detected_model     = banz_c2_pack::C2ModelKind::Auto;
    DenseScaleGranularity     granularity        = DenseScaleGranularity::PerNblk128;
    uint32_t                  dense_fp8_tensors  = 0u;
    uint32_t                  dense_scale_tensors = 0u;
    uint32_t                  fused_scale_tensors = 0u;
    uint64_t                  dense_fp8_bytes    = 0ull;
    uint64_t                  dense_scale_bytes  = 0ull;
    std::string               reason;
};

// Fail-closed detector verifying:
//   1. `kBnzwFlagDensePerNblk128Fp8` header flag is set.
//   2. At least one `<w>.dense_fp8_scale` tensor exists and EVERY `<w>.dense_fp8_scale`
//      matches an existing 2D `F8_E4M3` tensor `<w>` (or fused group if `has_fused_proj`) with
//      exact F32 1D shape `[N/128]` (PerNblk128) or `[N]` (PerChannel), uniform across the file.
//   3. ZERO scale interleaving: NO `*.dense_fp8_scale` appears before ANY non-scale weight tensor!
//   4. Contiguity checks:
//      - Qwen4: every `in_proj_qkv`+`in_proj_z`, `in_proj_a`+`in_proj_b`, `shared_expert.gate_proj`+`up_proj`
//        pair has 0-byte gap (`offset(b) == offset(a) + a.nbytes`); if `has_fused_proj`, `q+k+v` and `ple key+val`
//        also have 0-byte gap!
//      - GLM-5.3: if `has_fused_proj`, every KDA `q+k+v` has 0-byte gap!
//   5. If `kBnzwFlagC2PerNblk128` is ALSO set, `banz_c2_pack::is_c2_prepacked(loader)` MUST pass!
inline bool is_dense_fp8_prepacked(const ge::BnzwLoader& loader,
                                   DenseFp8PackInfo* out_info = nullptr,
                                   std::string* out_reason = nullptr) {
    DenseFp8PackInfo info{};
    if (!loader.is_open()) {
        info.reason = "loader is not open";
        banz_c2_pack::detail::set_err(out_reason, info.reason);
        if (out_info) *out_info = std::move(info);
        return false;
    }

    const uint32_t flags = loader.header().flags;
    info.has_dense_fp8_flag = (flags & kBnzwFlagDensePerNblk128Fp8) != 0u;
    info.has_fused_proj     = (flags & kBnzwFlagDenseFusedProj) != 0u;
    info.has_c2_flag        = (flags & banz_c2_pack::kBnzwFlagC2PerNblk128) != 0u;
    info.has_c2_fused_gu    = (flags & banz_c2_pack::kBnzwFlagC2FusedGateUp) != 0u;
    info.detected_model     = banz_c2_pack::detail::detect_model_kind(loader.manifest());

    if (!info.has_dense_fp8_flag) {
        info.reason = "kBnzwFlagDensePerNblk128Fp8 header flag is not set";
        banz_c2_pack::detail::set_err(out_reason, info.reason);
        if (out_info) *out_info = std::move(info);
        return false;
    }

    // If C2 flag is also set, validate combined C2 invariants too!
    if (info.has_c2_flag) {
        std::string c2_err;
        if (!banz_c2_pack::is_c2_prepacked(loader, nullptr, nullptr, &c2_err)) {
            info.reason = "combined C2 validation failed: " + c2_err;
            banz_c2_pack::detail::set_err(out_reason, info.reason);
            if (out_info) *out_info = std::move(info);
            return false;
        }
    }

    const auto& tensors = loader.manifest().tensors;
    bool seen_dense_scale = false;
    bool have_gran        = false;
    DenseScaleGranularity gran = DenseScaleGranularity::PerNblk128;

    static constexpr size_t kSufLen = 16u;
    for (const auto& t : tensors) {
        if (is_dense_fp8_scale_name(t.name)) {
            seen_dense_scale = true;
            if (t.dtype != ge::BnzwDType::F32 || t.shape.size() != 1u || t.shape[0] <= 0) {
                info.reason = "invalid dense_fp8_scale dtype/shape on " + t.name;
                banz_c2_pack::detail::set_err(out_reason, info.reason);
                if (out_info) *out_info = std::move(info);
                return false;
            }
            const std::string base = t.name.substr(0u, t.name.size() - kSufLen);
            const auto* w = loader.find_entry(base);
            if (!w) {
                // Allowed only for recognized fused-group scale tensors when `has_fused_proj` is set.
                const bool is_fused_sc = info.has_fused_proj && (
                    base.find(".self_attn.fused_qkv") != std::string::npos ||
                    base.find(".ple.fused_kv") != std::string::npos ||
                    base.find(".self_attn.fused_kda_qkv") != std::string::npos);
                if (!is_fused_sc) {
                    info.reason = "orphan dense_fp8_scale tensor without matching weight: " + t.name;
                    banz_c2_pack::detail::set_err(out_reason, info.reason);
                    if (out_info) *out_info = std::move(info);
                    return false;
                }
                ++info.fused_scale_tensors;
                info.dense_scale_bytes += t.nbytes;
                continue;
            }
            if (w->dtype != ge::BnzwDType::F8_E4M3 || w->shape.size() != 2u || w->shape[0] <= 0 || w->shape[1] <= 0) {
                info.reason = "parent weight for " + t.name + " is not 2D F8_E4M3";
                banz_c2_pack::detail::set_err(out_reason, info.reason);
                if (out_info) *out_info = std::move(info);
                return false;
            }
            const int64_t N = w->shape[0];
            DenseScaleGranularity g_here = DenseScaleGranularity::PerNblk128;
            if ((N % int64_t(kDenseNBlk128)) == 0 && t.shape[0] == N / int64_t(kDenseNBlk128)) {
                g_here = DenseScaleGranularity::PerNblk128;
            } else if (t.shape[0] == N) {
                g_here = DenseScaleGranularity::PerChannel;
            } else {
                info.reason = "dense_fp8_scale shape mismatch on " + t.name +
                              " (got " + std::to_string(t.shape[0]) + ", N=" + std::to_string(N) + ")";
                banz_c2_pack::detail::set_err(out_reason, info.reason);
                if (out_info) *out_info = std::move(info);
                return false;
            }
            if (!have_gran) {
                gran      = g_here;
                have_gran = true;
            } else if (g_here != gran) {
                info.reason = "mixed dense_fp8_scale granularities in one .bnzw at " + t.name;
                banz_c2_pack::detail::set_err(out_reason, info.reason);
                if (out_info) *out_info = std::move(info);
                return false;
            }
            ++info.dense_fp8_tensors;
            ++info.dense_scale_tensors;
            info.dense_fp8_bytes   += w->nbytes;
            info.dense_scale_bytes += t.nbytes;
        } else if (!is_any_scale_name(t.name)) {
            if (seen_dense_scale) {
                info.reason = "scale interleaving detected: weight tensor " + t.name +
                              " appears after a dense_fp8_scale tensor";
                banz_c2_pack::detail::set_err(out_reason, info.reason);
                if (out_info) *out_info = std::move(info);
                return false;
            }
        }
    }

    if (info.dense_fp8_tensors == 0u) {
        info.reason = "kBnzwFlagDensePerNblk128Fp8 is set but zero dense_fp8_scale tensors were found";
        banz_c2_pack::detail::set_err(out_reason, info.reason);
        if (out_info) *out_info = std::move(info);
        return false;
    }

    // Verify contiguous paired weights have 0-byte gaps (prevents `L0 qkv+z not contiguous`!).
    auto check_pair = [&](const std::string& a_nm, const std::string& b_nm, const char* tag) -> bool {
        const auto* a = loader.find_entry(a_nm);
        const auto* b = loader.find_entry(b_nm);
        if (!a || !b) return true;
        if (b->offset != a->offset + a->nbytes) {
            info.reason = std::string("non-contiguous paired weights (") + tag + "): " + a_nm + " + " + b_nm;
            return false;
        }
        return true;
    };

    std::map<uint32_t, bool> layers;
    for (const auto& t : tensors) {
        uint32_t l = 0u;
        std::string rest;
        if (detail::parse_lm_layer_name(t.name, l, rest)) layers[l] = true;
    }
    for (const auto& [l, _] : layers) {
        const std::string lp = "model.language_model.layers." + std::to_string(l) + ".";
        if (!check_pair(lp + "linear_attn.in_proj_qkv.weight", lp + "linear_attn.in_proj_z.weight", "qkv+z") ||
            !check_pair(lp + "linear_attn.in_proj_a.weight",   lp + "linear_attn.in_proj_b.weight", "a+b") ||
            !check_pair(lp + "mlp.shared_expert.gate_proj.weight", lp + "mlp.shared_expert.up_proj.weight", "sh_gu")) {
            banz_c2_pack::detail::set_err(out_reason, info.reason);
            if (out_info) *out_info = std::move(info);
            return false;
        }
        if (info.has_fused_proj) {
            if (!check_pair(lp + "self_attn.q_proj.weight", lp + "self_attn.k_proj.weight", "fused_q+k") ||
                !check_pair(lp + "self_attn.k_proj.weight", lp + "self_attn.v_proj.weight", "fused_k+v") ||
                !check_pair(lp + "ple.key_proj.weight",     lp + "ple.value_proj.weight",   "fused_ple_kv")) {
                banz_c2_pack::detail::set_err(out_reason, info.reason);
                if (out_info) *out_info = std::move(info);
                return false;
            }
        }
    }

    info.granularity = gran;
    info.ok          = true;
    if (out_info) *out_info = std::move(info);
    return true;
}

// -----------------------------------------------------------------------------
// Stage-2 Instant-Boot Loader Hooks (`try_load_dense_fp8_prepacked`)
// -----------------------------------------------------------------------------

// Per-layer HBM VAs for Qwen4 dense FP8 1D scales (assembled contiguously in one tiny ~110 KiB arena!).
struct Qwen4DenseFp8ScaleVAs {
    uint64_t gdn_qkvz_sc   = 0ull; // [qkv_sc; z_sc] contiguous 0-gap F32!
    uint64_t gdn_out_sc    = 0ull;
    uint64_t qsa_q_sc      = 0ull;
    uint64_t qsa_k_sc      = 0ull;
    uint64_t qsa_v_sc      = 0ull;
    uint64_t qsa_qkv_sc    = 0ull; // [q_sc; k_sc; v_sc] contiguous 0-gap F32 (when fused)
    uint64_t qsa_o_sc      = 0ull;
    uint64_t attn_hc_dn_sc = 0ull;
    uint64_t attn_hc_up_sc = 0ull;
    uint64_t mlp_hc_dn_sc  = 0ull;
    uint64_t mlp_hc_up_sc  = 0ull;
    uint64_t sh_gate_up_sc = 0ull; // [gate_sc; up_sc] contiguous 0-gap F32!
    uint64_t sh_down_sc    = 0ull;
};

struct Qwen4DenseFp8ScaleBinding {
    uint64_t final_hc_dn_sc = 0ull;
    uint64_t final_hc_up_sc = 0ull;
    uint64_t ple_key_sc     = 0ull;
    uint64_t ple_val_sc     = 0ull;
    uint64_t ple_kv_sc      = 0ull;
    uint64_t total_bytes    = 0ull;
    DenseScaleGranularity granularity = DenseScaleGranularity::PerNblk128;
    std::vector<Qwen4DenseFp8ScaleVAs> layers;
};

// Stage-2 Qwen4 loader hook: validates `is_dense_fp8_prepacked`, verifies scale CRC32s,
// packs all 1D F32 dense scales into one contiguous host buffer (with paired `[qkv, z]` and
// `[sh_gate, sh_up]` concatenated with 0-byte gap!), and invokes `alloc_and_upload(host_buf, out_base_va)`.
template <typename AllocUploadFn>
inline bool try_load_dense_fp8_prepacked_qwen4(
    const ge::BnzwLoader& loader,
    const uint8_t* payload_base,
    uint64_t payload_bytes,
    uint32_t num_layers,
    AllocUploadFn&& alloc_and_upload,
    Qwen4DenseFp8ScaleBinding& out_bind,
    std::string* err = nullptr) {
    out_bind = Qwen4DenseFp8ScaleBinding{};
    if (!payload_base || num_layers == 0u) {
        banz_c2_pack::detail::set_err(err, "try_load_dense_fp8_prepacked_qwen4: invalid args");
        return false;
    }
    DenseFp8PackInfo info{};
    std::string reason;
    if (!is_dense_fp8_prepacked(loader, &info, &reason)) {
        banz_c2_pack::detail::set_err(err, reason);
        return false;
    }

    std::vector<uint8_t> host_arena;
    host_arena.reserve(static_cast<size_t>(info.dense_scale_bytes + 65536ull));
    struct PendingRel { uint64_t* dst_va; uint64_t rel_off; };
    std::vector<PendingRel> rels;

    auto append_scales = [&](const std::vector<std::string>& weight_names,
                             uint64_t* dst_va_ptr,
                             bool required) -> bool {
        std::vector<const ge::BnzwTensorEntry*> ents;
        ents.reserve(weight_names.size());
        for (const auto& wn : weight_names) {
            const auto* se = loader.find_entry(dense_fp8_scale_name(wn));
            if (!se) {
                if (required) {
                    banz_c2_pack::detail::set_err(err, "missing dense scale for " + wn);
                    return false;
                }
                return true;
            }
            if (se->offset > payload_bytes || se->nbytes > payload_bytes - se->offset) {
                banz_c2_pack::detail::set_err(err, "out-of-bounds dense scale " + se->name);
                return false;
            }
            if (se->has_crc32 &&
                ge::bnzw_crc32_update(0u, payload_base + se->offset, static_cast<size_t>(se->nbytes)) != se->crc32) {
                banz_c2_pack::detail::set_err(err, "CRC32 mismatch on dense scale " + se->name);
                return false;
            }
            ents.push_back(se);
        }
        const uint64_t rel = banz_c2_pack::align_up_u64(host_arena.size(), ge::kBnzwAlign);
        host_arena.resize(static_cast<size_t>(rel), 0u);
        for (const auto* se : ents) {
            const size_t pos = host_arena.size();
            host_arena.resize(pos + static_cast<size_t>(se->nbytes));
            std::memcpy(host_arena.data() + pos, payload_base + se->offset, static_cast<size_t>(se->nbytes));
        }
        rels.push_back({dst_va_ptr, rel});
        return true;
    };

    out_bind.granularity = info.granularity;
    out_bind.layers.resize(num_layers);

    if (!append_scales({"model.language_model.hyper_connection_mixer.input_mix_weight_down.weight"},
                       &out_bind.final_hc_dn_sc, false) ||
        !append_scales({"model.language_model.hyper_connection_mixer.input_mix_weight_up.weight"},
                       &out_bind.final_hc_up_sc, false) ||
        !append_scales({"model.language_model.layers.1.ple.key_proj.weight"},   &out_bind.ple_key_sc, false) ||
        !append_scales({"model.language_model.layers.1.ple.value_proj.weight"}, &out_bind.ple_val_sc, false) ||
        !append_scales({"model.language_model.layers.1.ple.key_proj.weight",
                        "model.language_model.layers.1.ple.value_proj.weight"}, &out_bind.ple_kv_sc, false)) {
        return false;
    }

    for (uint32_t l = 0u; l < num_layers; ++l) {
        const std::string lp = "model.language_model.layers." + std::to_string(l) + ".";
        auto& lv = out_bind.layers[l];
        if (!append_scales({lp + "attn_hyper_connection.input_mix_weight_down.weight"}, &lv.attn_hc_dn_sc, true) ||
            !append_scales({lp + "attn_hyper_connection.input_mix_weight_up.weight"},   &lv.attn_hc_up_sc, true) ||
            !append_scales({lp + "mlp_hyper_connection.input_mix_weight_down.weight"},  &lv.mlp_hc_dn_sc,  true) ||
            !append_scales({lp + "mlp_hyper_connection.input_mix_weight_up.weight"},    &lv.mlp_hc_up_sc,  true) ||
            !append_scales({lp + "mlp.shared_expert.gate_proj.weight",
                            lp + "mlp.shared_expert.up_proj.weight"},                   &lv.sh_gate_up_sc, true) ||
            !append_scales({lp + "mlp.shared_expert.down_proj.weight"},                 &lv.sh_down_sc,    true)) {
            return false;
        }
        if (loader.find_entry(lp + "linear_attn.in_proj_qkv.weight") != nullptr) {
            if (!append_scales({lp + "linear_attn.in_proj_qkv.weight",
                                lp + "linear_attn.in_proj_z.weight"}, &lv.gdn_qkvz_sc, true) ||
                !append_scales({lp + "linear_attn.out_proj.weight"},  &lv.gdn_out_sc,  true)) {
                return false;
            }
        }
        if (loader.find_entry(lp + "self_attn.q_proj.weight") != nullptr) {
            if (!append_scales({lp + "self_attn.q_proj.weight"}, &lv.qsa_q_sc, true) ||
                !append_scales({lp + "self_attn.k_proj.weight"}, &lv.qsa_k_sc, true) ||
                !append_scales({lp + "self_attn.v_proj.weight"}, &lv.qsa_v_sc, true) ||
                !append_scales({lp + "self_attn.q_proj.weight",
                                lp + "self_attn.k_proj.weight",
                                lp + "self_attn.v_proj.weight"}, &lv.qsa_qkv_sc, true) ||
                !append_scales({lp + "self_attn.o_proj.weight"}, &lv.qsa_o_sc, true)) {
                return false;
            }
        }
    }

    const uint64_t total_aligned = banz_c2_pack::align_up_u64(host_arena.size(), 4096ull);
    host_arena.resize(static_cast<size_t>(total_aligned), 0u);
    uint64_t dev_base = 0ull;
    if (!alloc_and_upload(host_arena.data(), total_aligned, dev_base) || dev_base == 0ull) {
        banz_c2_pack::detail::set_err(err, "try_load_dense_fp8_prepacked_qwen4: HBM alloc/upload failed");
        return false;
    }
    for (const auto& pr : rels) {
        *pr.dst_va = dev_base + pr.rel_off;
    }
    out_bind.total_bytes = total_aligned;
    return true;
}

// Per-layer HBM VAs for GLM-5.3 KDA dense FP8 scales (zero-copy directly from `BnzwWeightMap`!).
struct Glm53KdaFp8ScaleVAs {
    uint64_t kda_q_sc   = 0ull;
    uint64_t kda_k_sc   = 0ull;
    uint64_t kda_v_sc   = 0ull;
    uint64_t kda_o_sc   = 0ull;
    uint64_t kda_qkv_sc = 0ull; // non-zero when `--fuse-proj` packed fused KDA QKV scale
};

// Stage-2 GLM-5.3 zero-copy loader hook: binds KDA FP8 scales directly from already-streamed HBM `wm`.
inline bool try_load_dense_fp8_prepacked_glm53(
    const ge::BnzwLoader& loader,
    const ge::BnzwWeightMap& wm,
    uint32_t num_layers,
    std::vector<Glm53KdaFp8ScaleVAs>& out_scales,
    DenseScaleGranularity* out_gran = nullptr,
    std::string* err = nullptr) {
    out_scales.clear();
    DenseFp8PackInfo info{};
    std::string reason;
    if (!is_dense_fp8_prepacked(loader, &info, &reason)) {
        banz_c2_pack::detail::set_err(err, reason);
        return false;
    }
    std::vector<Glm53KdaFp8ScaleVAs> tmp(num_layers);
    uint32_t kda_bound = 0u;
    for (uint32_t l = 0u; l < num_layers; ++l) {
        const std::string lp = "model.language_model.layers." + std::to_string(l) + ".";
        const auto* qw = wm.find(lp + "self_attn.q_proj.weight");
        if (!qw) continue; // MLA layer
        if (qw->dtype != ge::BnzwDType::F8_E4M3) {
            banz_c2_pack::detail::set_err(err, "KDA q_proj is not F8_E4M3 at L" + std::to_string(l));
            return false;
        }
        auto req_sc = [&](const std::string& wn) -> uint64_t {
            const auto* sv = wm.find(dense_fp8_scale_name(wn));
            return (sv && sv->valid() && sv->dtype == ge::BnzwDType::F32) ? sv->addr : 0ull;
        };
        auto& lv = tmp[l];
        lv.kda_q_sc = req_sc(lp + "self_attn.q_proj.weight");
        lv.kda_k_sc = req_sc(lp + "self_attn.k_proj.weight");
        lv.kda_v_sc = req_sc(lp + "self_attn.v_proj.weight");
        lv.kda_o_sc = req_sc(lp + "self_attn.o_proj.weight");
        if (!lv.kda_q_sc || !lv.kda_k_sc || !lv.kda_v_sc || !lv.kda_o_sc) {
            banz_c2_pack::detail::set_err(err, "missing KDA dense_fp8_scale in HBM at L" + std::to_string(l));
            return false;
        }
        if (const auto* fsv = wm.find(glm53_fused_kda_qkv_scale_name(l))) {
            if (fsv->valid() && fsv->dtype == ge::BnzwDType::F32) lv.kda_qkv_sc = fsv->addr;
        } else if (const auto* fsv5 = wm.find(glm53_fused_kda_qkv_faga_scale_name(l))) {
            if (fsv5->valid() && fsv5->dtype == ge::BnzwDType::F32) lv.kda_qkv_sc = fsv5->addr;
        }
        ++kda_bound;
    }
    if (kda_bound == 0u) {
        banz_c2_pack::detail::set_err(err, "no KDA FP8 layers found in BnzwWeightMap");
        return false;
    }
    out_scales = std::move(tmp);
    if (out_gran) *out_gran = info.granularity;
    return true;
}

// -----------------------------------------------------------------------------
// Streaming Offline Dense-FP8 Converter (`repack_bnzw_file_to_dense_fp8`)
// -----------------------------------------------------------------------------

struct DenseRepackOptions {
    std::string               input_path;
    std::string               output_path;
    banz_c2_pack::C2ModelKind model           = banz_c2_pack::C2ModelKind::Auto;
    DenseScaleGranularity     granularity     = DenseScaleGranularity::PerNblk128;
    uint32_t                  threads         = 16u;
    double                    min_cosine      = kDefaultMinCosine;
    bool                      fuse_proj       = false;
    bool                      quant_lm_head   = false;
    bool                      quant_kda_gates = false;
    bool                      dry_run         = false;
    bool                      verify          = false;
    bool                      verbose         = true;
};

struct DenseRepackReport {
    bool                      ok                   = false;
    banz_c2_pack::C2ModelKind resolved_model       = banz_c2_pack::C2ModelKind::Auto;
    DenseScaleGranularity     granularity          = DenseScaleGranularity::PerNblk128;
    bool                      preserved_c2         = false;
    bool                      preserved_c2_fused   = false;
    bool                      fused_proj           = false;
    uint64_t                  in_tensors           = 0ull;
    uint64_t                  out_tensors          = 0ull;
    uint64_t                  quantized_tensors    = 0ull;
    uint64_t                  verbatim_tensors     = 0ull;
    uint64_t                  added_scale_tensors  = 0ull;
    uint64_t                  added_fused_scales   = 0ull;
    uint64_t                  bf16_bytes_before    = 0ull;
    uint64_t                  fp8_bytes_after      = 0ull;
    uint64_t                  scale_bytes_added    = 0ull;
    uint64_t                  net_bytes_saved      = 0ull;
    uint64_t                  in_file_bytes        = 0ull;
    uint64_t                  out_file_bytes       = 0ull;
    uint64_t                  out_data_bytes       = 0ull;
    uint32_t                  out_toc_crc32        = 0u;
    double                    min_tensor_cosine    = 1.0;
    double                    mean_tensor_cosine   = 1.0;
    std::string               worst_cosine_tensor;
    bool                      verified_cpu         = false;
    bool                      verified_cosine      = false;
};

namespace detail {

inline std::string serialize_dense_fp8_toc_json(
    const ge::BnzwManifest& src_m,
    uint64_t out_data_offset,
    uint64_t out_data_bytes,
    banz_c2_pack::C2ModelKind model_kind,
    DenseScaleGranularity gran,
    bool fuse_proj,
    bool has_c2,
    const banz_c2_pack::C2PackInfo& c2_info,
    uint64_t quantized_count,
    uint64_t added_scales,
    const std::vector<banz_c2_pack::detail::OutTensorMeta>& out_tensors) {
    using banz_c2_pack::detail::json_escape;
    using banz_c2_pack::detail::format_hex_u32;
    using banz_c2_pack::detail::format_json_double;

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

    if (has_c2 && c2_info.ok) {
        oss << ",\"c2_pack\":{\"version\":" << banz_c2_pack::kC2PackFormatVersion
            << ",\"scale_mode\":\"per_nblk128\",\"splitk\":0"
            << ",\"fused_gate_up\":" << (c2_info.fused_gate_up ? "true" : "false")
            << ",\"model\":\"" << banz_c2_pack::model_kind_name(model_kind) << "\""
            << ",\"first_moe_layer\":" << c2_info.first_moe_layer
            << ",\"moe_layers\":" << c2_info.num_moe_layers
            << ",\"num_experts\":" << c2_info.num_experts
            << ",\"hidden\":" << c2_info.hidden
            << ",\"moe_inter\":" << c2_info.moe_inter
            << ",\"c2_scale_tensors\":" << (2u * c2_info.num_moe_layers) << "}";
    }

    oss << ",\"dense_fp8_pack\":{\"version\":" << kDenseFp8FormatVersion
        << ",\"fp8_format\":\"gaudi2_ieee_143\""
        << ",\"scale_mode\":\"" << granularity_name(gran) << "\""
        << ",\"splitk\":0"
        << ",\"fused_proj\":" << (fuse_proj ? "true" : "false")
        << ",\"scales_grouped_after_weights\":true"
        << ",\"model\":\"" << banz_c2_pack::model_kind_name(model_kind) << "\""
        << ",\"quantized_tensors\":" << quantized_count
        << ",\"added_scale_tensors\":" << added_scales << "}";

    // Preserve full Engram metadata (128+ tables for Qwen4).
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

// Independent streaming round-trip verification of a dense-FP8 `.bnzw` against its BF16 source:
//   1. Runs `out_loader.verify_cpu(true)` (full TOC CRC32 + EVERY tensor CRC32 + alignment/bounds).
//   2. Verifies `is_dense_fp8_prepacked(out_loader)` (zero scale interleaving, contiguous pairs, combined c2!).
//   3. Verifies EVERY verbatim tensor is 100% bit-exact vs source.
//   4. Verifies EVERY converted dense FP8 tensor has 0 reserved exp==15 bytes, valid positive F32 scales,
//      0-bit diff vs 1-thread reference conversion, and exact FP64 cosine >= `min_cosine`.
inline bool verify_dense_fp8_bnzw_against_source(
    const std::string& src_path,
    const std::string& out_path,
    double min_cosine = kDefaultMinCosine,
    double* out_min_cosine = nullptr,
    std::string* err = nullptr) {
    ge::BnzwLoader src_loader, out_loader;
    std::string lerr;
    if (!src_loader.open(src_path, true, &lerr)) {
        banz_c2_pack::detail::set_err(err, "verify: open src failed: " + lerr);
        return false;
    }
    const auto src_vrep = src_loader.verify_cpu(true);
    if (!src_vrep.ok || !src_vrep.crc32_verified) {
        banz_c2_pack::detail::set_err(err, "verify: source verify_cpu failed: " + src_vrep.summary);
        return false;
    }
    if (!out_loader.open(out_path, true, &lerr)) {
        banz_c2_pack::detail::set_err(err, "verify: open out failed: " + lerr);
        return false;
    }
    const auto vrep = out_loader.verify_cpu(true);
    if (!vrep.ok || !vrep.crc32_verified) {
        banz_c2_pack::detail::set_err(err, "verify: output verify_cpu failed: " + vrep.summary);
        return false;
    }
    DenseFp8PackInfo dinfo{};
    if (!is_dense_fp8_prepacked(out_loader, &dinfo, &lerr)) {
        banz_c2_pack::detail::set_err(err, "verify: is_dense_fp8_prepacked failed: " + lerr);
        return false;
    }

    int src_fd = banz_c2_pack::detail::open_rdonly(src_path);
    int out_fd = banz_c2_pack::detail::open_rdonly(out_path);
    struct FdGuard {
        int& a;
        int& b;
        ~FdGuard() {
            banz_c2_pack::detail::close_fd(a);
            banz_c2_pack::detail::close_fd(b);
        }
    } guard{src_fd, out_fd};
    if (src_fd < 0 || out_fd < 0) {
        banz_c2_pack::detail::set_err(err, "verify: failed to open file descriptors");
        return false;
    }

    std::mutex io_mu;
    const uint64_t src_doff = src_loader.header().data_offset;
    const uint64_t out_doff = out_loader.header().data_offset;

    constexpr uint64_t kChunk = 4ull << 20;
    std::vector<uint8_t> b_src, b_out;
    std::vector<uint16_t> bf_buf;
    std::vector<uint8_t>  q_got, q_ref;
    std::vector<float>    s_got, s_ref;
    double worst_cos = 1.0;

    for (const auto& st : src_loader.manifest().tensors) {
        const auto* ot = out_loader.find_entry(st.name);
        if (!ot) {
            banz_c2_pack::detail::set_err(err, "verify: missing tensor in output: " + st.name);
            return false;
        }
        const auto* sc_ent = out_loader.find_entry(dense_fp8_scale_name(st.name));
        if (sc_ent != nullptr) {
            if (st.dtype != ge::BnzwDType::BF16 || ot->dtype != ge::BnzwDType::F8_E4M3 ||
                st.shape != ot->shape || st.shape.size() != 2u) {
                banz_c2_pack::detail::set_err(err, "verify: quantized tensor dtype/shape mismatch: " + st.name);
                return false;
            }
            const uint32_t N = static_cast<uint32_t>(st.shape[0]);
            const uint32_t K = static_cast<uint32_t>(st.shape[1]);
            const uint32_t sc_elems = static_cast<uint32_t>(sc_ent->shape[0]);

            bf_buf.resize(size_t(N) * K);
            q_got.resize(size_t(N) * K);
            q_ref.resize(size_t(N) * K);
            s_got.resize(sc_elems);
            s_ref.resize(sc_elems);

            if (!banz_c2_pack::detail::pread_exact(src_fd, reinterpret_cast<uint8_t*>(bf_buf.data()),
                                                   st.nbytes, src_doff + st.offset, &io_mu) ||
                !banz_c2_pack::detail::pread_exact(out_fd, q_got.data(), ot->nbytes, out_doff + ot->offset, &io_mu) ||
                !banz_c2_pack::detail::pread_exact(out_fd, reinterpret_cast<uint8_t*>(s_got.data()),
                                                   sc_ent->nbytes, out_doff + sc_ent->offset, &io_mu)) {
                banz_c2_pack::detail::set_err(err, "verify: pread failed on quantized tensor " + st.name);
                return false;
            }
            double cos_v = 0.0;
            std::string cerr;
            if (!verify_fp8_against_bf16_cosine(bf_buf.data(), q_got.data(), s_got.data(),
                                                N, K, dinfo.granularity, cos_v, &cerr)) {
                banz_c2_pack::detail::set_err(err, "verify: " + st.name + ": " + cerr);
                return false;
            }
            if (cos_v < min_cosine) {
                banz_c2_pack::detail::set_err(err, "verify: cosine below threshold on " + st.name +
                                                       " (" + std::to_string(cos_v) + " < " +
                                                       std::to_string(min_cosine) + ")");
                return false;
            }
            if (cos_v < worst_cos) worst_cos = cos_v;

            // Cross-check 0-bit diff against 1-thread reference conversion!
            const auto rst = quantize_bf16_2d_to_g2fp8_143(
                bf_buf.data(), q_ref.data(), s_ref.data(), N, K, dinfo.granularity, 1u);
            if (!rst.ok ||
                std::memcmp(q_got.data(), q_ref.data(), q_got.size()) != 0 ||
                std::memcmp(s_got.data(), s_ref.data(), s_got.size() * sizeof(float)) != 0) {
                banz_c2_pack::detail::set_err(err, "verify: non-zero bit diff vs 1T reference on " + st.name);
                return false;
            }
        } else {
            if (ot->nbytes != st.nbytes || ot->dtype != st.dtype || ot->shape != st.shape) {
                banz_c2_pack::detail::set_err(err, "verify: verbatim tensor metadata mismatch: " + st.name);
                return false;
            }
            uint64_t done = 0ull;
            while (done < st.nbytes) {
                const uint64_t n = std::min<uint64_t>(kChunk, st.nbytes - done);
                if (b_src.size() < n) { b_src.resize(static_cast<size_t>(n)); b_out.resize(static_cast<size_t>(n)); }
                if (!banz_c2_pack::detail::pread_exact(src_fd, b_src.data(), n, src_doff + st.offset + done, &io_mu) ||
                    !banz_c2_pack::detail::pread_exact(out_fd, b_out.data(), n, out_doff + ot->offset + done, &io_mu)) {
                    banz_c2_pack::detail::set_err(err, "verify: pread failed on verbatim tensor " + st.name);
                    return false;
                }
                if (std::memcmp(b_src.data(), b_out.data(), static_cast<size_t>(n)) != 0) {
                    banz_c2_pack::detail::set_err(err, "verify: verbatim tensor byte mismatch: " + st.name);
                    return false;
                }
                done += n;
            }
        }
    }

    if (out_min_cosine) *out_min_cosine = worst_cos;
    return true;
}

// Streaming, low-RAM, atomic offline `.bnzw` -> All-FP8 Dense (`per_nblk128` or `per_channel`) converter.
// NEVER mutates `opt.input_path`; writes `<output>.densefp8.tmp.<pid>`, fsyncs, verifies, and renames atomically.
inline bool repack_bnzw_file_to_dense_fp8(const DenseRepackOptions& opt,
                                          DenseRepackReport& report,
                                          std::string* err = nullptr) {
    report = DenseRepackReport{};
    if (opt.input_path.empty()) {
        banz_c2_pack::detail::set_err(err, "input_path is empty");
        return false;
    }
    if (!opt.dry_run && opt.output_path.empty()) {
        banz_c2_pack::detail::set_err(err, "output_path is empty");
        return false;
    }
    if (!std::isfinite(opt.min_cosine) || opt.min_cosine < 0.0 || opt.min_cosine > 1.0) {
        banz_c2_pack::detail::set_err(err, "min_cosine must be in [0.0, 1.0]");
        return false;
    }

    // Fail-closed guard: NEVER overwrite input `.bnzw` in place!
    if (!opt.dry_run) {
        std::error_code ec1, ec2;
        const auto in_canon  = std::filesystem::weakly_canonical(opt.input_path, ec1);
        const auto out_canon = std::filesystem::weakly_canonical(opt.output_path, ec2);
        if (!ec1 && !ec2 && in_canon == out_canon) {
            banz_c2_pack::detail::set_err(err, "refusing to overwrite input .bnzw in place: " + opt.input_path);
            return false;
        }
    }

    ge::BnzwLoader loader;
    std::string lerr;
    if (!loader.open(opt.input_path, true, &lerr)) {
        banz_c2_pack::detail::set_err(err, "BnzwLoader::open failed: " + lerr);
        return false;
    }
    if ((loader.header().flags & kBnzwFlagDensePerNblk128Fp8) != 0u) {
        banz_c2_pack::detail::set_err(err, "input .bnzw already has kBnzwFlagDensePerNblk128Fp8 (refusing double-repack)");
        return false;
    }

    banz_c2_pack::C2ModelKind model = opt.model;
    if (model == banz_c2_pack::C2ModelKind::Auto) {
        model = banz_c2_pack::detail::detect_model_kind(loader.manifest());
        if (model == banz_c2_pack::C2ModelKind::Auto) {
            banz_c2_pack::detail::set_err(
                err, "could not auto-detect model (glm53|qwen4) from model_id='" +
                         loader.manifest().model_id + "'; pass --model glm53|qwen4");
            return false;
        }
    }

    // Check if source pack is already C2-prepacked so we preserve C2 flags & metadata seamlessly!
    const bool src_has_c2 = (loader.header().flags & banz_c2_pack::kBnzwFlagC2PerNblk128) != 0u;
    banz_c2_pack::C2PackInfo c2_info{};
    if (src_has_c2) {
        std::string c2_err;
        if (!banz_c2_pack::is_c2_prepacked(loader, &c2_info, nullptr, &c2_err)) {
            banz_c2_pack::detail::set_err(err, "source pack has C2 flag set but failed is_c2_prepacked: " + c2_err);
            return false;
        }
    }

    const auto& src_tensors = loader.manifest().tensors;
    std::unordered_set<std::string> quant_set;
    quant_set.reserve(512u);
    for (const auto& t : src_tensors) {
        if (detail::is_dense_fp8_target(t, model, opt.granularity, opt.quant_lm_head, opt.quant_kda_gates)) {
            quant_set.insert(t.name);
        }
    }
    if (quant_set.empty()) {
        banz_c2_pack::detail::set_err(
            err, std::string("zero eligible BF16 dense projections found for model=") +
                     banz_c2_pack::model_kind_name(model));
        return false;
    }

    // Build non-interleaved output order + optional fused projection groups.
    std::vector<size_t> src_order;
    std::vector<detail::FusedScaleGroup> fused_groups;
    detail::build_output_order_and_fused_groups(
        src_tensors, model, opt.fuse_proj, opt.quant_kda_gates, quant_set, src_order, fused_groups);

    const uint32_t n_blk = (opt.granularity == DenseScaleGranularity::PerNblk128) ? kDenseNBlk128 : 1u;
    const uint32_t nt    = std::clamp<uint32_t>(opt.threads == 0u ? 16u : opt.threads, 1u, 64u);
    const char* dense_layout_tag =
        (opt.granularity == DenseScaleGranularity::PerNblk128) ? "dense_per_nblk128_fp8" : "dense_per_channel_fp8";

    // Plan output TOC entries & tight 256B-aligned offsets (scales strictly appended at end!).
    std::vector<banz_c2_pack::detail::OutTensorMeta> out_tensors;
    out_tensors.reserve(src_tensors.size() + quant_set.size() + fused_groups.size());

    struct PlannedSource {
        size_t src_idx   = 0u;
        size_t out_idx   = 0u;
        bool   quantize  = false;
        size_t scale_out = std::numeric_limits<size_t>::max();
    };
    std::vector<PlannedSource> plan;
    plan.reserve(src_order.size());

    uint64_t out_cursor = 0ull;
    uint64_t bf16_before = 0ull;
    uint64_t fp8_after   = 0ull;
    uint64_t scale_bytes = 0ull;
    std::vector<size_t> quant_plan_indices;
    quant_plan_indices.reserve(quant_set.size());

    for (size_t sidx : src_order) {
        const auto& s = src_tensors[sidx];
        const bool do_q = (quant_set.count(s.name) != 0u);
        banz_c2_pack::detail::OutTensorMeta m{};
        m.name         = s.name;
        m.shape        = s.shape;
        m.global_shape = s.global_shape;
        m.shard_mode   = s.shard_mode;
        m.shard_axis   = s.shard_axis;
        m.shard_index  = s.shard_index;
        m.offset       = out_cursor;

        if (do_q) {
            m.dtype_str = "F8_E4M3";
            m.nbytes    = s.nbytes / 2ull; // BF16 (2B) -> FP8 (1B)
            m.crc32     = 0u;
            m.layout    = dense_layout_tag;
            bf16_before += s.nbytes;
            fp8_after   += m.nbytes;
        } else {
            m.dtype_str = s.dtype_str;
            m.nbytes    = s.nbytes;
            m.crc32     = s.has_crc32 ? s.crc32 : 0u;
        }
        const size_t oidx = out_tensors.size();
        out_tensors.push_back(std::move(m));
        out_cursor = banz_c2_pack::align_up_u64(out_cursor + out_tensors.back().nbytes, ge::kBnzwAlign);

        PlannedSource ps{};
        ps.src_idx  = sidx;
        ps.out_idx  = oidx;
        ps.quantize = do_q;
        if (do_q) quant_plan_indices.push_back(plan.size());
        plan.push_back(ps);
    }

    // Append dedicated `dense_fp8_scales` section STRICTLY AFTER all weights and existing tensors!
    std::unordered_map<std::string, size_t> weight_to_scale_plan;
    weight_to_scale_plan.reserve(quant_plan_indices.size() * 2u + 1u);
    for (size_t pidx : quant_plan_indices) {
        auto& ps = plan[pidx];
        const auto& s = src_tensors[ps.src_idx];
        const int64_t sc_len = s.shape[0] / int64_t(n_blk);
        const int64_t g_sc_len = (!s.global_shape.empty() && (s.global_shape[0] % int64_t(n_blk)) == 0)
                                     ? (s.global_shape[0] / int64_t(n_blk))
                                     : sc_len;
        banz_c2_pack::detail::OutTensorMeta sm{};
        sm.name         = dense_fp8_scale_name(s.name);
        sm.dtype_str    = "F32";
        sm.shape        = {sc_len};
        sm.global_shape = {g_sc_len};
        sm.offset       = out_cursor;
        sm.nbytes       = static_cast<uint64_t>(sc_len) * sizeof(float);
        sm.shard_mode   = (s.shard_axis == 0) ? s.shard_mode : "rep";
        sm.shard_axis   = (s.shard_axis == 0) ? 0 : -1;
        sm.shard_index  = (s.shard_axis == 0) ? s.shard_index : 0u;
        sm.crc32        = 0u;
        sm.layout       = "dense_fp8_scale";

        ps.scale_out = out_tensors.size();
        weight_to_scale_plan[s.name] = pidx;
        scale_bytes += sm.nbytes;
        out_tensors.push_back(std::move(sm));
        out_cursor = banz_c2_pack::align_up_u64(out_cursor + out_tensors.back().nbytes, ge::kBnzwAlign);
    }

    // Append optional fused-group scale tensors in the same tail section.
    std::vector<size_t> fused_scale_out_idx;
    fused_scale_out_idx.reserve(fused_groups.size());
    for (const auto& fg : fused_groups) {
        const int64_t sc_len = fg.total_n / int64_t(n_blk);
        banz_c2_pack::detail::OutTensorMeta fm{};
        fm.name         = fg.fused_scale_name;
        fm.dtype_str    = "F32";
        fm.shape        = {sc_len};
        fm.global_shape = {sc_len};
        fm.offset       = out_cursor;
        fm.nbytes       = static_cast<uint64_t>(sc_len) * sizeof(float);
        fm.shard_mode   = "rep";
        fm.shard_axis   = -1;
        fm.shard_index  = 0u;
        fm.crc32        = 0u;
        fm.layout       = "dense_fp8_fused_scale";

        fused_scale_out_idx.push_back(out_tensors.size());
        scale_bytes += fm.nbytes;
        out_tensors.push_back(std::move(fm));
        out_cursor = banz_c2_pack::align_up_u64(out_cursor + out_tensors.back().nbytes, ge::kBnzwAlign);
    }

    const uint64_t out_data_bytes = out_cursor;
    const uint64_t added_total_scales = static_cast<uint64_t>(quant_plan_indices.size() + fused_groups.size());

    // Fixed-point TOC size & `out_data_offset` convergence (exact width because all CRCs are "0x%08x").
    const uint64_t toc_offset = ge::kBnzwHeaderSize + ge::kBnzwHeaderV2ExtSize;
    uint64_t out_data_offset  = banz_c2_pack::align_up_u64(loader.header().data_offset + 65536ull, ge::kBnzwAlign);
    std::string placeholder_toc;
    for (int iter = 0; iter < 4; ++iter) {
        placeholder_toc = detail::serialize_dense_fp8_toc_json(
            loader.manifest(), out_data_offset, out_data_bytes, model, opt.granularity, opt.fuse_proj,
            src_has_c2, c2_info, quant_plan_indices.size(), added_total_scales, out_tensors);
        const uint64_t needed = banz_c2_pack::align_up_u64(toc_offset + placeholder_toc.size(), ge::kBnzwAlign);
        if (needed == out_data_offset) break;
        out_data_offset = needed;
    }
    {
        const uint64_t needed = banz_c2_pack::align_up_u64(toc_offset + placeholder_toc.size(), ge::kBnzwAlign);
        if (needed > out_data_offset) {
            out_data_offset = banz_c2_pack::align_up_u64(needed + 256ull, ge::kBnzwAlign);
            placeholder_toc = detail::serialize_dense_fp8_toc_json(
                loader.manifest(), out_data_offset, out_data_bytes, model, opt.granularity, opt.fuse_proj,
                src_has_c2, c2_info, quant_plan_indices.size(), added_total_scales, out_tensors);
        }
    }

    report.resolved_model      = model;
    report.granularity         = opt.granularity;
    report.preserved_c2        = src_has_c2;
    report.preserved_c2_fused  = src_has_c2 && c2_info.fused_gate_up;
    report.fused_proj          = opt.fuse_proj;
    report.in_tensors          = src_tensors.size();
    report.out_tensors         = out_tensors.size();
    report.quantized_tensors   = quant_plan_indices.size();
    report.verbatim_tensors    = src_tensors.size() - quant_plan_indices.size();
    report.added_scale_tensors = quant_plan_indices.size();
    report.added_fused_scales  = fused_groups.size();
    report.bf16_bytes_before   = bf16_before;
    report.fp8_bytes_after     = fp8_after;
    report.scale_bytes_added   = scale_bytes;
    report.net_bytes_saved     = (bf16_before > fp8_after + scale_bytes)
                                     ? (bf16_before - fp8_after - scale_bytes)
                                     : 0ull;
    report.in_file_bytes       = loader.file_size();
    report.out_data_bytes      = out_data_bytes;
    report.out_file_bytes      = out_data_offset + out_data_bytes;

    if (opt.dry_run) {
        report.ok = true;
        return true;
    }

    // Create parent directory & open atomic temp file in the SAME directory as `opt.output_path`.
    const std::filesystem::path out_fs(opt.output_path);
    if (out_fs.has_parent_path()) {
        std::error_code ec;
        std::filesystem::create_directories(out_fs.parent_path(), ec);
        if (ec) {
            banz_c2_pack::detail::set_err(err, "failed to create output directory: " + ec.message());
            return false;
        }
    }
    const std::string tmp_path = opt.output_path + ".densefp8.tmp." +
                                 std::to_string(banz_c2_pack::detail::current_pid());

    int in_fd  = banz_c2_pack::detail::open_rdonly(opt.input_path);
    int out_fd = banz_c2_pack::detail::open_create_trunc_rw(tmp_path);
    bool keep_tmp = false;
    struct CleanupGuard {
        int& in_f;
        int& out_f;
        const std::string& tmp;
        bool& keep;
        ~CleanupGuard() {
            banz_c2_pack::detail::close_fd(in_f);
            banz_c2_pack::detail::close_fd(out_f);
            if (!keep) {
                std::error_code ec;
                std::filesystem::remove(tmp, ec);
            }
        }
    } cleanup{in_fd, out_fd, tmp_path, keep_tmp};

    if (in_fd < 0) {
        banz_c2_pack::detail::set_err(err, "failed to open input file: " + opt.input_path);
        return false;
    }
    if (out_fd < 0) {
        banz_c2_pack::detail::set_err(err, "failed to create temp output file: " + tmp_path);
        return false;
    }

    std::mutex io_mu;
    const uint64_t in_doff = loader.header().data_offset;
    const std::array<uint8_t, 256> kZeroPad{};

    // Hold computed 1D F32 scales for fused-group assembly (tiny: <= ~5 MiB total even for per_channel!).
    std::unordered_map<std::string, std::vector<float>> computed_scales;
    if (!fused_groups.empty()) {
        computed_scales.reserve(quant_plan_indices.size() * 2u + 1u);
    }

    // 1. Stream all verbatim & quantized dense tensors, verifying source CRC32 on EVERY tensor!
    constexpr uint64_t kCopyChunk = 16ull << 20;
    std::vector<uint8_t>  copy_buf;
    std::vector<uint16_t> bf_buf;
    std::vector<uint8_t>  fp8_buf;
    std::vector<float>    sc_buf;

    double cos_sum    = 0.0;
    double worst_cos  = 1.0;
    std::string worst_name;

    for (const auto& ps : plan) {
        const auto& s = src_tensors[ps.src_idx];
        auto& o = out_tensors[ps.out_idx];

        if (!ps.quantize) {
            uint32_t running_crc = 0u;
            uint64_t done = 0ull;
            while (done < s.nbytes) {
                const uint64_t n = std::min<uint64_t>(kCopyChunk, s.nbytes - done);
                if (copy_buf.size() < n) copy_buf.resize(static_cast<size_t>(n));
                if (!banz_c2_pack::detail::pread_exact(in_fd, copy_buf.data(), n, in_doff + s.offset + done, &io_mu)) {
                    banz_c2_pack::detail::set_err(err, "pread failed on verbatim tensor " + s.name);
                    return false;
                }
                running_crc = ge::bnzw_crc32_parallel(
                    running_crc, copy_buf.data(), static_cast<size_t>(n),
                    std::min<size_t>(nt, ge::kBnzwMaxPreadJobs));
                if (!banz_c2_pack::detail::pwrite_exact(out_fd, copy_buf.data(), n, out_data_offset + o.offset + done, &io_mu)) {
                    banz_c2_pack::detail::set_err(err, "pwrite failed on verbatim tensor " + s.name);
                    return false;
                }
                done += n;
            }
            if (s.has_crc32 && running_crc != s.crc32) {
                banz_c2_pack::detail::set_err(err, "source CRC32 mismatch on verbatim tensor " + s.name);
                return false;
            }
            o.crc32 = running_crc;
            const uint64_t pad = banz_c2_pack::align_up_u64(o.nbytes, ge::kBnzwAlign) - o.nbytes;
            if (pad > 0ull &&
                !banz_c2_pack::detail::pwrite_exact(out_fd, kZeroPad.data(), pad, out_data_offset + o.offset + o.nbytes, &io_mu)) {
                banz_c2_pack::detail::set_err(err, "pwrite pad failed on verbatim tensor " + s.name);
                return false;
            }
        } else {
            const uint32_t N = static_cast<uint32_t>(s.shape[0]);
            const uint32_t K = static_cast<uint32_t>(s.shape[1]);
            const uint32_t sc_len = N / n_blk;

            bf_buf.resize(size_t(N) * K);
            fp8_buf.resize(size_t(N) * K);
            sc_buf.resize(sc_len);

            if (!banz_c2_pack::detail::pread_exact(in_fd, reinterpret_cast<uint8_t*>(bf_buf.data()),
                                                   s.nbytes, in_doff + s.offset, &io_mu)) {
                banz_c2_pack::detail::set_err(err, "pread failed on BF16 dense tensor " + s.name);
                return false;
            }
            if (s.has_crc32) {
                const uint32_t src_crc = ge::bnzw_crc32_parallel(
                    0u, reinterpret_cast<const uint8_t*>(bf_buf.data()), static_cast<size_t>(s.nbytes),
                    std::min<size_t>(nt, ge::kBnzwMaxPreadJobs));
                if (src_crc != s.crc32) {
                    banz_c2_pack::detail::set_err(err, "source CRC32 mismatch on BF16 dense tensor " + s.name);
                    return false;
                }
            }

            const auto qst = quantize_bf16_2d_to_g2fp8_143(
                bf_buf.data(), fp8_buf.data(), sc_buf.data(), N, K, opt.granularity, nt);
            if (!qst.ok) {
                if (qst.had_nan_or_inf) {
                    banz_c2_pack::detail::set_err(
                        err, "BF16 source contains NaN/Inf in " + s.name + " at (" +
                                 std::to_string(qst.bad_row) + "," + std::to_string(qst.bad_col) + ")");
                } else {
                    banz_c2_pack::detail::set_err(err, "quantization failed on " + s.name);
                }
                return false;
            }
            if (qst.cosine < opt.min_cosine) {
                banz_c2_pack::detail::set_err(
                    err, "quantization cosine below threshold on " + s.name +
                             " (cos=" + std::to_string(qst.cosine) + " < " +
                             std::to_string(opt.min_cosine) + ")");
                return false;
            }
            cos_sum += qst.cosine;
            if (qst.cosine < worst_cos) {
                worst_cos  = qst.cosine;
                worst_name = s.name;
            }

            // Write quantized FP8 weight + CRC32.
            o.crc32 = ge::bnzw_crc32_parallel(
                0u, fp8_buf.data(), fp8_buf.size(), std::min<size_t>(nt, ge::kBnzwMaxPreadJobs));
            if (!banz_c2_pack::detail::pwrite_exact(out_fd, fp8_buf.data(), o.nbytes, out_data_offset + o.offset, &io_mu)) {
                banz_c2_pack::detail::set_err(err, "pwrite failed on FP8 dense tensor " + s.name);
                return false;
            }
            const uint64_t wpad = banz_c2_pack::align_up_u64(o.nbytes, ge::kBnzwAlign) - o.nbytes;
            if (wpad > 0ull &&
                !banz_c2_pack::detail::pwrite_exact(out_fd, kZeroPad.data(), wpad, out_data_offset + o.offset + o.nbytes, &io_mu)) {
                banz_c2_pack::detail::set_err(err, "pwrite pad failed on FP8 dense tensor " + s.name);
                return false;
            }

            // Write 1D F32 scale into the appended `dense_fp8_scales` section + CRC32.
            auto& so = out_tensors[ps.scale_out];
            const auto* sc_bytes_p = reinterpret_cast<const uint8_t*>(sc_buf.data());
            so.crc32 = ge::bnzw_crc32_update(0u, sc_bytes_p, static_cast<size_t>(so.nbytes));
            if (!banz_c2_pack::detail::pwrite_exact(out_fd, sc_bytes_p, so.nbytes, out_data_offset + so.offset, &io_mu)) {
                banz_c2_pack::detail::set_err(err, "pwrite failed on dense scale " + so.name);
                return false;
            }
            const uint64_t spad = banz_c2_pack::align_up_u64(so.nbytes, ge::kBnzwAlign) - so.nbytes;
            if (spad > 0ull &&
                !banz_c2_pack::detail::pwrite_exact(out_fd, kZeroPad.data(), spad, out_data_offset + so.offset + so.nbytes, &io_mu)) {
                banz_c2_pack::detail::set_err(err, "pwrite pad failed on dense scale " + so.name);
                return false;
            }

            if (!fused_groups.empty()) {
                computed_scales[s.name] = sc_buf;
            }
        }
    }

    // 2. Write optional fused-group scale tensors in the tail section.
    for (size_t fi = 0u; fi < fused_groups.size(); ++fi) {
        const auto& fg = fused_groups[fi];
        auto& fo = out_tensors[fused_scale_out_idx[fi]];
        std::vector<float> fused_sc;
        fused_sc.reserve(static_cast<size_t>(fg.total_n / int64_t(n_blk)));
        for (const auto& m : fg.member_weight_names) {
            const auto& v = computed_scales.at(m);
            fused_sc.insert(fused_sc.end(), v.begin(), v.end());
        }
        const auto* fp = reinterpret_cast<const uint8_t*>(fused_sc.data());
        fo.crc32 = ge::bnzw_crc32_update(0u, fp, static_cast<size_t>(fo.nbytes));
        if (!banz_c2_pack::detail::pwrite_exact(out_fd, fp, fo.nbytes, out_data_offset + fo.offset, &io_mu)) {
            banz_c2_pack::detail::set_err(err, "pwrite failed on fused scale " + fo.name);
            return false;
        }
        const uint64_t fpad = banz_c2_pack::align_up_u64(fo.nbytes, ge::kBnzwAlign) - fo.nbytes;
        if (fpad > 0ull &&
            !banz_c2_pack::detail::pwrite_exact(out_fd, kZeroPad.data(), fpad, out_data_offset + fo.offset + fo.nbytes, &io_mu)) {
            banz_c2_pack::detail::set_err(err, "pwrite pad failed on fused scale " + fo.name);
            return false;
        }
    }

    report.min_tensor_cosine   = worst_cos;
    report.mean_tensor_cosine  = cos_sum / static_cast<double>(quant_plan_indices.size());
    report.worst_cosine_tensor = worst_name;

    // 3. Serialize final JSON TOC & write Header + V2Ext + TOC + padding.
    const std::string final_toc = detail::serialize_dense_fp8_toc_json(
        loader.manifest(), out_data_offset, out_data_bytes, model, opt.granularity, opt.fuse_proj,
        src_has_c2, c2_info, quant_plan_indices.size(), added_total_scales, out_tensors);
    if (toc_offset + final_toc.size() > out_data_offset) {
        banz_c2_pack::detail::set_err(err, "internal error: final TOC exceeded reserved data_offset");
        return false;
    }

    ge::BnzwHeader hdr = loader.header();
    std::memcpy(hdr.magic, ge::kBnzwMagic, 8u);
    hdr.version      = ge::kBnzwVersionV2;
    hdr.flags        = (loader.header().flags & (ge::kBnzwFlagHasEngram |
                                                 ge::kBnzwFlagHasDiffusion |
                                                 banz_c2_pack::kBnzwFlagC2PerNblk128 |
                                                 banz_c2_pack::kBnzwFlagC2FusedGateUp)) |
                       ge::kBnzwFlagHasCrc32 |
                       kBnzwFlagDensePerNblk128Fp8 |
                       (opt.fuse_proj ? kBnzwFlagDenseFusedProj : 0u);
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

    if (!banz_c2_pack::detail::pwrite_exact(out_fd, reinterpret_cast<const uint8_t*>(&hdr), sizeof(hdr), 0ull, &io_mu) ||
        !banz_c2_pack::detail::pwrite_exact(out_fd, reinterpret_cast<const uint8_t*>(&v2_ext), sizeof(v2_ext), ge::kBnzwHeaderSize, &io_mu) ||
        !banz_c2_pack::detail::pwrite_exact(out_fd, reinterpret_cast<const uint8_t*>(final_toc.data()),
                                            final_toc.size(), toc_offset, &io_mu)) {
        banz_c2_pack::detail::set_err(err, "pwrite header/TOC failed");
        return false;
    }
    const uint64_t hdr_pad = out_data_offset - (toc_offset + final_toc.size());
    if (hdr_pad > 0ull) {
        std::vector<uint8_t> zpad(static_cast<size_t>(hdr_pad), 0u);
        if (!banz_c2_pack::detail::pwrite_exact(out_fd, zpad.data(), hdr_pad, toc_offset + final_toc.size(), &io_mu)) {
            banz_c2_pack::detail::set_err(err, "pwrite header padding failed");
            return false;
        }
    }

    if (!banz_c2_pack::detail::fsync_fd(out_fd)) {
        banz_c2_pack::detail::set_err(err, "fsync temp output file failed");
        return false;
    }
    banz_c2_pack::detail::close_fd(out_fd);
    banz_c2_pack::detail::close_fd(in_fd);

    // 4. Optional full round-trip + cosine + 0-bit-diff verification BEFORE atomic publish!
    if (opt.verify) {
        double v_min_cos = 1.0;
        std::string verr;
        if (!verify_dense_fp8_bnzw_against_source(opt.input_path, tmp_path, opt.min_cosine, &v_min_cos, &verr)) {
            banz_c2_pack::detail::set_err(err, verr);
            return false;
        }
        report.verified_cpu    = true;
        report.verified_cosine = true;
    }

    // 5. Atomic rename temp -> final output + parent dir fsync for crash durability.
    std::error_code rec;
    std::filesystem::rename(tmp_path, opt.output_path, rec);
    if (rec) {
        banz_c2_pack::detail::set_err(
            err, "atomic rename failed (" + tmp_path + " -> " + opt.output_path + "): " + rec.message());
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

} // namespace banz_dense_fp8
