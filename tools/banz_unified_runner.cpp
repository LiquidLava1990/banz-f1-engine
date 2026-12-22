// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: Spec-Driven Unified Model Runner (`tools/banz_unified_runner.cpp`).
//
// Clean-room Apache-2.0 C++20 spec-driven model compiler, validator, and execution
// planner over Intel Gaudi 2's unified 80+ TPC-C ELFs and `libbanz_f1.so`.
//
// Reads ANY `models/<model>.json` (schema_version=1) OR `tools/synth_presets/*.json`
// (including sibling `variants[]`) and dynamically compiles:
//   - Full per-layer forward execution graph from `layer_schedule` + block specs
//     (GQA, MLA+DSA, SWA+win_lo, Attention/Final Softcap bit 17, QK-Norm, RoPE/NoPE,
//      KDA, GDN, Lightning Attention #80 ELF, Dense SwiGLU/GeGLU clamped/unclamped,
//      Sparse MoE sigmoid/softmax + shared/no-shared + asymmetric prefill/decode top-k
//      + LatentMoE, Standard/Gemma RMSNorm, 4-stream mHC / low-rank HC, Host-RAM Engram,
//      DFlash2/DSpine2/Native MTP drafters, TP1/TP2/TP4/TP8 up to 768 GiB HBM, DP4).
//   - Real HBM memory budget planner (weights FP8/FP4/BF16, paged INT4/Pure3Bit/BF16 KV,
//     recurrent state slots, CoW spec slots sized to exact draft_block_size, DSA arena,
//     and >= 2 GiB safety headroom check).
//   - Real TPC ELF resolver & validator against `--tpc-dir` (`meta4==0x00`, `rodata==0`,
//     `text < 64 KiB` for every ELF required by the model's exact layer schedule).
//   - Real BNZW v2 TOC binder (`--pack-dir` / `--validate-pack`) verifying 100% tensor
//     binding against real packs (GLM-5.3 TP4, Qwen4 TP1) AND zero-download synthetic plans.
//   - Real MME shape planner (`--mme-cache` or synthetic) for prefill & decode phases.
//   - Full canonical Speed Levers registry integration (`--list-levers`, `--lever k=v`).

#include "banz/bnzw_loader.hpp"
#include "banz/compile_report.hpp"
#include "banz/contracts.hpp"
#include "banz/layer_graph.hpp"
#include "banz/mme_cache.hpp"
#include "banz/speed_levers.hpp"
#include "banz/tpc_elf.hpp"
#include "banz_fp4_weight_path.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <optional>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <variant>
#include <vector>

namespace fs = std::filesystem;

namespace banz_unified {

// ============================================================================
// Constants & Hardware Invariants
// ============================================================================

inline constexpr uint64_t kGiB                   = 1024ULL * 1024ULL * 1024ULL;
inline constexpr uint64_t kMiB                   = 1024ULL * 1024ULL;
inline constexpr uint64_t kKiB                   = 1024ULL;
inline constexpr uint64_t kGaudi2RankHbmBytes    = 96ULL * kGiB;
inline constexpr uint64_t kMinSafetyHeadroom     = 2ULL * kGiB;
inline constexpr uint32_t kTpcMaxTextBytes       = 64u * 1024u; // Strictly < 64 KiB
inline constexpr uint32_t kAttnSoftcapFlagBit17  = 1u << 17;    // Attention/Final softcap bit 17
inline constexpr uint64_t kWorkspaceFixedBytes   = 256ULL * kMiB;

static inline uint64_t align_up_u64(uint64_t v, uint64_t a) noexcept {
    return (a <= 1ULL) ? v : ((v + a - 1ULL) & ~(a - 1ULL));
}

static inline uint32_t div_ceil_u32(uint32_t a, uint32_t b) noexcept {
    return (b == 0u) ? 0u : ((a + b - 1u) / b);
}

static inline std::string to_lower_ascii(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    for (unsigned char c : s) {
        out.push_back(static_cast<char>(std::tolower(c)));
    }
    return out;
}

static inline bool contains_u32(const std::vector<uint32_t>& v, uint32_t x) noexcept {
    return std::find(v.begin(), v.end(), x) != v.end();
}

// Module 6 (Card 6 / live trading) belongs to the owner: refused unconditionally, before any device open, with no
// environment override (BANZ_ALLOW_MODULE_6 is not read).
static inline bool check_unified_module_safety_guard(uint32_t module_id, std::string* out_err) {
    if (module_id != 6u) return true;
    if (out_err) *out_err = "Module 6 (Card 6 / live trading) is reserved for the owner: always refused, no override";
    return false;
}

// Selftest helper: module 6 stays refused with BANZ_ALLOW_MODULE_6=1 set (the variable is restored afterwards).
static bool card6_refused_even_with_env(std::string& err) {
    const char*       prev  = std::getenv("BANZ_ALLOW_MODULE_6");
    const std::string saved = prev ? prev : "";
    ::setenv("BANZ_ALLOW_MODULE_6", "1", 1);
    const bool refused = !check_unified_module_safety_guard(6u, &err) && err.find("no override") != std::string::npos;
    if (prev) {
        ::setenv("BANZ_ALLOW_MODULE_6", saved.c_str(), 1);
    } else {
        ::unsetenv("BANZ_ALLOW_MODULE_6");
    }
    return refused;
}

static inline std::string json_escape(std::string_view s) {
    std::string out;
    out.reserve(s.size() + 8);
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

static inline std::string fmt_f64(double v, int prec = 4) {
    if (!std::isfinite(v)) return "0.0";
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(prec) << v;
    return oss.str();
}

static inline double bytes_to_gib(uint64_t b) noexcept {
    return static_cast<double>(b) / static_cast<double>(kGiB);
}

// ============================================================================
// Minimal Zero-Dependency Recursive-Descent JSON DOM Parser
// ============================================================================

struct JsonVal {
    using Array  = std::vector<JsonVal>;
    using Object = std::map<std::string, JsonVal>;
    std::variant<std::nullptr_t, bool, int64_t, double, std::string, Array, Object> v = nullptr;

    bool is_null()   const noexcept { return std::holds_alternative<std::nullptr_t>(v); }
    bool is_bool()   const noexcept { return std::holds_alternative<bool>(v); }
    bool is_i64()    const noexcept { return std::holds_alternative<int64_t>(v); }
    bool is_f64()    const noexcept { return std::holds_alternative<double>(v); }
    bool is_num()    const noexcept { return is_i64() || is_f64(); }
    bool is_string() const noexcept { return std::holds_alternative<std::string>(v); }
    bool is_array()  const noexcept { return std::holds_alternative<Array>(v); }
    bool is_object() const noexcept { return std::holds_alternative<Object>(v); }

    bool as_bool(bool def = false) const noexcept {
        if (const auto* p = std::get_if<bool>(&v)) return *p;
        return def;
    }
    int64_t as_i64(int64_t def = 0) const noexcept {
        if (const auto* p = std::get_if<int64_t>(&v)) return *p;
        if (const auto* d = std::get_if<double>(&v)) return static_cast<int64_t>(*d);
        return def;
    }
    uint32_t as_u32(uint32_t def = 0u) const noexcept {
        if (!is_num()) return def;
        const int64_t x = as_i64(-1);
        return x >= 0 ? static_cast<uint32_t>(x) : def;
    }
    uint64_t as_u64(uint64_t def = 0ULL) const noexcept {
        if (!is_num()) return def;
        const int64_t x = as_i64(-1);
        return x >= 0 ? static_cast<uint64_t>(x) : def;
    }
    double as_f64(double def = 0.0) const noexcept {
        if (const auto* d = std::get_if<double>(&v)) return *d;
        if (const auto* p = std::get_if<int64_t>(&v)) return static_cast<double>(*p);
        return def;
    }
    std::string as_str(const std::string& def = "") const {
        if (const auto* s = std::get_if<std::string>(&v)) return *s;
        return def;
    }
    const Array&  as_arr() const { return std::get<Array>(v); }
    const Object& as_obj() const { return std::get<Object>(v); }

    const JsonVal* get(const std::string& key) const noexcept {
        if (!is_object()) return nullptr;
        const auto& obj = as_obj();
        auto it = obj.find(key);
        return it == obj.end() ? nullptr : &it->second;
    }

    std::string dump() const {
        if (is_null()) return "null";
        if (is_bool()) return as_bool() ? "true" : "false";
        if (is_i64())  return std::to_string(std::get<int64_t>(v));
        if (is_f64()) {
            std::ostringstream oss;
            oss << std::setprecision(12) << std::get<double>(v);
            return oss.str();
        }
        if (is_string()) return "\"" + json_escape(std::get<std::string>(v)) + "\"";
        if (is_array()) {
            std::string out = "[";
            const auto& arr = as_arr();
            for (size_t i = 0; i < arr.size(); ++i) {
                if (i > 0) out += ",";
                out += arr[i].dump();
            }
            out += "]";
            return out;
        }
        std::string out = "{";
        bool first = true;
        for (const auto& kv : as_obj()) {
            if (!first) out += ",";
            first = false;
            out += "\"" + json_escape(kv.first) + "\":" + kv.second.dump();
        }
        out += "}";
        return out;
    }
};

class JsonParser {
public:
    JsonParser(const char* data, size_t len) : p_(data), end_(data + len) {}

    JsonVal parse() {
        skip_ws();
        JsonVal val = parse_value();
        skip_ws();
        if (p_ != end_) {
            throw std::runtime_error("JSON parse error: trailing data after root value");
        }
        return val;
    }

private:
    const char* p_;
    const char* end_;
    size_t      depth_ = 0u;

    struct DepthGuard {
        size_t& d;
        explicit DepthGuard(size_t& depth) : d(depth) {
            if (++d > 64u) throw std::runtime_error("JSON recursion depth limit exceeded");
        }
        ~DepthGuard() { --d; }
    };

    void skip_ws() noexcept {
        while (p_ < end_ && (*p_ == ' ' || *p_ == '\t' || *p_ == '\n' || *p_ == '\r')) ++p_;
    }

    char peek() const {
        if (p_ >= end_) throw std::runtime_error("JSON parse error: unexpected EOF");
        return *p_;
    }

    char take() {
        const char c = peek();
        ++p_;
        return c;
    }

    JsonVal parse_value() {
        skip_ws();
        const char c = peek();
        if (c == '{') return parse_object();
        if (c == '[') return parse_array();
        if (c == '"') return JsonVal{parse_string()};
        if (c == 't' || c == 'f') return parse_bool();
        if (c == 'n') return parse_null();
        if (c == '-' || (c >= '0' && c <= '9')) return parse_number();
        throw std::runtime_error(std::string("JSON parse error: unexpected token '") + c + "'");
    }

    JsonVal parse_object() {
        DepthGuard g(depth_);
        take();
        JsonVal::Object obj;
        skip_ws();
        if (peek() == '}') {
            take();
            return JsonVal{std::move(obj)};
        }
        for (;;) {
            skip_ws();
            std::string key = parse_string();
            skip_ws();
            if (take() != ':') throw std::runtime_error("JSON parse error: expected ':'");
            JsonVal val = parse_value();
            obj.emplace(std::move(key), std::move(val));
            skip_ws();
            const char c = take();
            if (c == '}') break;
            if (c != ',') throw std::runtime_error("JSON parse error: expected ',' or '}'");
        }
        return JsonVal{std::move(obj)};
    }

    JsonVal parse_array() {
        DepthGuard g(depth_);
        take();
        JsonVal::Array arr;
        skip_ws();
        if (peek() == ']') {
            take();
            return JsonVal{std::move(arr)};
        }
        for (;;) {
            arr.push_back(parse_value());
            skip_ws();
            const char c = take();
            if (c == ']') break;
            if (c != ',') throw std::runtime_error("JSON parse error: expected ',' or ']'");
        }
        return JsonVal{std::move(arr)};
    }

    std::string parse_string() {
        if (take() != '"') throw std::runtime_error("JSON parse error: expected '\"'");
        std::string out;
        while (p_ < end_) {
            const char c = take();
            if (c == '"') return out;
            if (c == '\\') {
                const char e = take();
                switch (e) {
                    case '"':  out.push_back('"');  break;
                    case '\\': out.push_back('\\'); break;
                    case '/':  out.push_back('/');  break;
                    case 'b':  out.push_back('\b'); break;
                    case 'f':  out.push_back('\f'); break;
                    case 'n':  out.push_back('\n'); break;
                    case 'r':  out.push_back('\r'); break;
                    case 't':  out.push_back('\t'); break;
                    case 'u': {
                        uint32_t cp = 0u;
                        for (int i = 0; i < 4; ++i) {
                            const char h = take();
                            cp <<= 4u;
                            if (h >= '0' && h <= '9') cp |= static_cast<uint32_t>(h - '0');
                            else if (h >= 'a' && h <= 'f') cp |= static_cast<uint32_t>(10 + h - 'a');
                            else if (h >= 'A' && h <= 'F') cp |= static_cast<uint32_t>(10 + h - 'A');
                            else throw std::runtime_error("JSON parse error: invalid \\u escape");
                        }
                        if (cp < 0x80u) {
                            out.push_back(static_cast<char>(cp));
                        } else if (cp < 0x800u) {
                            out.push_back(static_cast<char>(0xC0u | (cp >> 6u)));
                            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
                        } else {
                            out.push_back(static_cast<char>(0xE0u | (cp >> 12u)));
                            out.push_back(static_cast<char>(0x80u | ((cp >> 6u) & 0x3Fu)));
                            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
                        }
                        break;
                    }
                    default:
                        throw std::runtime_error("JSON parse error: invalid escape");
                }
            } else {
                out.push_back(c);
            }
        }
        throw std::runtime_error("JSON parse error: unterminated string");
    }

    JsonVal parse_bool() {
        if (static_cast<size_t>(end_ - p_) >= 4u && std::memcmp(p_, "true", 4) == 0) {
            p_ += 4;
            return JsonVal{true};
        }
        if (static_cast<size_t>(end_ - p_) >= 5u && std::memcmp(p_, "false", 5) == 0) {
            p_ += 5;
            return JsonVal{false};
        }
        throw std::runtime_error("JSON parse error: invalid boolean");
    }

    JsonVal parse_null() {
        if (static_cast<size_t>(end_ - p_) >= 4u && std::memcmp(p_, "null", 4) == 0) {
            p_ += 4;
            return JsonVal{nullptr};
        }
        throw std::runtime_error("JSON parse error: invalid null");
    }

    JsonVal parse_number() {
        const char* start = p_;
        bool is_float = false;
        if (peek() == '-') ++p_;
        if (p_ >= end_ || !std::isdigit(static_cast<unsigned char>(*p_))) {
            throw std::runtime_error("JSON parse error: invalid number");
        }
        while (p_ < end_ && std::isdigit(static_cast<unsigned char>(*p_))) ++p_;
        if (p_ < end_ && *p_ == '.') {
            is_float = true;
            ++p_;
            while (p_ < end_ && std::isdigit(static_cast<unsigned char>(*p_))) ++p_;
        }
        if (p_ < end_ && (*p_ == 'e' || *p_ == 'E')) {
            is_float = true;
            ++p_;
            if (p_ < end_ && (*p_ == '+' || *p_ == '-')) ++p_;
            while (p_ < end_ && std::isdigit(static_cast<unsigned char>(*p_))) ++p_;
        }
        const std::string num_str(start, static_cast<size_t>(p_ - start));
        if (is_float) {
            return JsonVal{std::stod(num_str)};
        }
        try {
            return JsonVal{static_cast<int64_t>(std::stoll(num_str))};
        } catch (const std::exception&) {
            return JsonVal{std::stod(num_str)};
        }
    }
};

static std::vector<uint32_t> read_u32_array(const JsonVal* obj, const std::string& key) {
    std::vector<uint32_t> out;
    if (!obj) return out;
    const JsonVal* arr = obj->get(key);
    if (!arr || !arr->is_array()) return out;
    out.reserve(arr->as_arr().size());
    for (const auto& item : arr->as_arr()) out.push_back(item.as_u32());
    return out;
}

static std::vector<std::string> read_str_array(const JsonVal* obj, const std::string& key) {
    std::vector<std::string> out;
    if (!obj) return out;
    const JsonVal* arr = obj->get(key);
    if (!arr || !arr->is_array()) return out;
    out.reserve(arr->as_arr().size());
    for (const auto& item : arr->as_arr()) out.push_back(item.as_str());
    return out;
}

// ============================================================================
// Unified Spec Data Model (Covers ALL Q4-2026 Frontier Architectures)
// ============================================================================

struct UnifiedNormSpec {
    std::string type         = "RMSNorm"; // RMSNorm | GemmaRMSNorm | LayerNorm
    double      eps          = 1e-6;
    std::string placement    = "pre";     // pre | pre_and_post
    bool        qk_norm      = false;
    std::string qk_norm_type = "none";
};

struct UnifiedAttentionSpec {
    std::string kind                   = "Causal"; // Causal | Sliding | MLA | MLA_DSA | SparseGQA | BlockDiffusion
    uint32_t    num_attention_heads    = 32u;
    uint32_t    num_key_value_heads    = 8u;
    uint32_t    head_dim               = 128u;
    uint32_t    q_lora_rank            = 0u;
    uint32_t    kv_lora_rank           = 0u;
    uint32_t    qk_nope_head_dim       = 0u;
    uint32_t    qk_rope_head_dim       = 0u;
    uint32_t    v_head_dim             = 0u;
    bool        mla_use_nope           = false;
    bool        attention_bias         = false;
    bool        attention_output_gate  = false;
    std::string output_gate_type;
    uint32_t    sliding_window_size    = 0u;
    double      attn_logit_softcap     = 0.0; // >0 sets bit 17 (kAttnSoftcapFlagBit17)
    // RoPE
    bool        rope_enabled           = true;
    double      rope_theta             = 10000.0;
    uint32_t    rotary_dim             = 0u;
    double      partial_rotary_factor  = 1.0;
    bool        rope_interleaved       = false;
    // Sparse Indexer (DSA / QSA / Block-Max)
    bool        sparse_indexer_enabled = false;
    std::string sparse_indexer_kind    = "dsa_lightning"; // dsa_lightning | qsa_3tensor_index_qk_proj | block_max_pool
    uint32_t    indexer_num_heads      = 32u;
    uint32_t    indexer_num_kv_heads   = 0u;
    uint32_t    indexer_head_dim       = 128u;
    uint32_t    indexer_topk_tokens    = 2048u;
    uint32_t    indexer_kpool          = 4u;
    bool        indexer_kpool_compress = false;
    std::string indexer_k_norm_type    = "none";
    // Block diffusion
    bool        block_diffusion_enabled = false;
    uint32_t    block_diffusion_size    = 32u;

    bool is_mla() const noexcept {
        return q_lora_rank > 0u || kv_lora_rank > 0u ||
               kind == "MLA" || kind == "MLA_DSA";
    }
};

struct UnifiedRecurrentSpec {
    bool        enabled                = false;
    std::string kind                   = "KDA"; // KDA | GDN | Lightning | Mamba
    uint32_t    num_heads              = 0u;
    uint32_t    num_key_heads          = 0u;
    uint32_t    head_dim               = 0u;
    uint32_t    value_head_dim         = 0u;
    uint32_t    short_conv_kernel_size = 4u;
    bool        separate_qkv_conv      = false;
    uint32_t    f_lora_rank            = 0u;
    uint32_t    g_lora_rank            = 0u;
    std::string state_dtype            = "FP32";
    std::string slope_schedule;        // Lightning: "alibi" | "custom"
};

struct UnifiedMoeSpec {
    bool        enabled                      = false;
    uint32_t    n_routed_experts             = 0u;
    uint32_t    n_shared_experts             = 0u;
    bool        shared_expert_gate           = false;
    uint32_t    num_experts_per_tok          = 0u;
    uint32_t    prefill_num_experts_per_tok  = 0u;
    uint32_t    decode_num_experts_per_tok   = 0u;
    uint32_t    moe_intermediate_size        = 0u;
    uint32_t    shared_intermediate_size     = 0u;
    uint32_t    moe_latent_size              = 0u; // >0 for LatentMoE (Mistral Large 4)
    std::string scoring_func                 = "sigmoid"; // sigmoid | softmax
    bool        norm_topk_prob               = true;
    bool        use_routing_bias             = false;
    double      routed_scaling_factor        = 1.0;
    std::string topk_method;
    uint32_t    n_group                      = 1u;
    uint32_t    topk_group                   = 1u;
    std::string expert_weight_dtype          = "F8_E4M3"; // F8_E4M3 | F8_E4M3FNUZ | FP4_E2M1 | BF16
};

struct UnifiedFfnSpec {
    uint32_t       dense_intermediate_size = 0u;
    std::string    activation              = "swiglu"; // silu | swiglu | swigluoai | geglu | gelu_pytorch_tanh
    double         swiglu_alpha            = 1.0;
    double         swiglu_limit            = 0.0; // >0 => clamped SwiGLU
    UnifiedMoeSpec moe{};
};

struct UnifiedResidualSpec {
    std::string kind              = "Std"; // Std | mHC
    uint32_t    hc_mult           = 1u;
    uint32_t    hc_lowrank        = 0u;
    uint32_t    hc_sinkhorn_iters = 0u;
    double      hc_eps            = 1e-6;
    double      post_mult         = 1.0;
    bool        h_res_transpose   = false;
};

struct UnifiedEngramSpec {
    bool                  enabled                 = false;
    std::vector<uint32_t> layers;
    uint32_t              max_ngram               = 3u;
    uint32_t              num_heads               = 8u;
    uint32_t              head_dim                = 128u;
    uint32_t              hash_cols               = 16u;
    uint64_t              total_ngram_rows        = 0ULL;
    uint32_t              packed_row_bytes        = 128u;
    uint32_t              ple_conv_kernel_size    = 0u;
    std::string           host_table_file         = "engram_host_table.bin";
    uint32_t              prefetch_overlap_layers = 1u;
    std::string           fuse_kernel             = "engram_gate_fuse_bf16";
};

struct UnifiedSpeculationSpec {
    std::string                 decode_loop_kind   = "Autoregressive"; // Autoregressive | Speculative | BlockDiffusion
    uint32_t                    async_depth        = 2u;
    uint32_t                    native_mtp_layers  = 0u;
    uint32_t                    max_draft_k        = 0u;
    std::string                 active_drafter     = "off"; // off | mtp | dflash2 | dspine2 | prompt_lookup
    std::vector<std::string>    supported_drafters;
    std::map<std::string, uint32_t> drafter_block_sizes;
    uint32_t                    block_diffusion_size = 32u;

    uint32_t resolved_draft_block_size() const noexcept {
        if (decode_loop_kind == "BlockDiffusion") {
            return std::max(1u, block_diffusion_size);
        }
        if (active_drafter == "off" || active_drafter.empty()) {
            return 1u;
        }
        auto it = drafter_block_sizes.find(active_drafter);
        if (it != drafter_block_sizes.end() && it->second > 0u) {
            return it->second;
        }
        if (active_drafter == "dflash2") return 8u;
        if (active_drafter == "dspine2" || active_drafter == "dspine") return 16u;
        if (active_drafter == "mtp")     return std::max(2u, native_mtp_layers + 1u);
        if (active_drafter == "prompt_lookup") return 4u;
        return std::max(1u, 1u + max_draft_k);
    }
};

struct UnifiedLayerSchedule {
    std::vector<uint32_t> attention_layers;
    std::vector<uint32_t> sliding_attention_layers;
    std::vector<uint32_t> sparse_attention_layers;
    std::vector<uint32_t> recurrent_layers;
    std::vector<uint32_t> ffn_dense_layers;
    std::vector<uint32_t> ffn_moe_layers;
    std::vector<uint32_t> engram_layers;
};

struct UnifiedModelSpec {
    std::string          source_format           = "model_spec_v1"; // model_spec_v1 | synth_preset
    std::string          source_path;
    std::string          model_id;
    std::string          display_name;
    std::string          family;
    std::string          hf_model_type;
    std::string          hf_quantization;
    bool                 multimodal_vision       = false;
    uint64_t             preset_weight_total_bytes = 0ULL; // >0 for synth_presets production-scale HBM sizing

    uint32_t             hidden_size             = 0u;
    uint32_t             num_hidden_layers       = 0u;
    uint32_t             vocab_size              = 0u;
    uint32_t             max_position_embeddings = 0u;
    bool                 tie_word_embeddings     = false;
    double               final_logit_softcap     = 0.0; // >0 sets bit 17 in final logits

    UnifiedNormSpec        norm{};
    UnifiedAttentionSpec   attention{};
    UnifiedRecurrentSpec   recurrent{};
    UnifiedFfnSpec         ffn{};
    UnifiedResidualSpec    residual{};
    UnifiedEngramSpec      engram{};
    UnifiedLayerSchedule   layer_schedule{};
    UnifiedSpeculationSpec speculation{};

    std::vector<uint32_t>  supported_tp;
    uint32_t               default_tp            = 1u;
    std::string            ep_mode               = "none";
    std::string            kv_cache_dtype        = "int4_symmetric_group32";
    uint32_t               kv_block_tokens       = ge::kCanonicalKvBlockTokens;
    bool                   tp8_lane_or_ownership = true;
    bool                   joint_kv_and_recurrent_prefix = false;

    std::string            raw_levers_json;      // optional "levers" JSON object from model spec
    std::map<std::string, std::string> expected_checks; // optional from synth_preset

    bool is_attention_layer(uint32_t L) const noexcept { return contains_u32(layer_schedule.attention_layers, L); }
    bool is_sliding_layer(uint32_t L)   const noexcept { return contains_u32(layer_schedule.sliding_attention_layers, L); }
    bool is_sparse_layer(uint32_t L)    const noexcept { return contains_u32(layer_schedule.sparse_attention_layers, L); }
    bool is_recurrent_layer(uint32_t L) const noexcept { return contains_u32(layer_schedule.recurrent_layers, L); }
    bool is_moe_layer(uint32_t L)       const noexcept { return contains_u32(layer_schedule.ffn_moe_layers, L); }
    bool is_engram_layer(uint32_t L)    const noexcept { return contains_u32(layer_schedule.engram_layers, L); }
};

// ============================================================================
// Parser: Both `models/*.json` (schema v1) AND `tools/synth_presets/*.json`
// ============================================================================

static bool parse_model_spec_v1(const JsonVal& root, UnifiedModelSpec& out, std::string* err) {
    out.source_format = "model_spec_v1";
    out.model_id = root.get("model_id") ? root.get("model_id")->as_str() : "";
    out.display_name = out.model_id;
    out.family = root.get("family") ? root.get("family")->as_str() : "";
    if (out.model_id.empty()) {
        if (err) *err = "Missing required model_id in schema v1 spec";
        return false;
    }

    if (const auto* hf = root.get("hf_reference"); hf && hf->is_object()) {
        if (const auto* v = hf->get("model_type"))       out.hf_model_type     = v->as_str();
        if (const auto* v = hf->get("quantization"))     out.hf_quantization   = v->as_str();
        if (const auto* v = hf->get("multimodal_vision")) out.multimodal_vision = v->as_bool();
    }

    const auto* arch = root.get("architecture");
    if (!arch || !arch->is_object()) {
        if (err) *err = "Missing required architecture block";
        return false;
    }
    out.hidden_size             = arch->get("hidden_size")             ? arch->get("hidden_size")->as_u32()             : 0u;
    out.num_hidden_layers       = arch->get("num_hidden_layers")       ? arch->get("num_hidden_layers")->as_u32()       : 0u;
    out.vocab_size              = arch->get("vocab_size")              ? arch->get("vocab_size")->as_u32()              : 0u;
    out.max_position_embeddings = arch->get("max_position_embeddings") ? arch->get("max_position_embeddings")->as_u32() : 4096u;
    out.tie_word_embeddings     = arch->get("tie_word_embeddings")     ? arch->get("tie_word_embeddings")->as_bool()    : false;
    out.final_logit_softcap     = arch->get("final_logit_softcap")     ? arch->get("final_logit_softcap")->as_f64(0.0)  : 0.0;
    if (out.hidden_size < 128u || out.num_hidden_layers == 0u || out.vocab_size < 256u) {
        if (err) *err = "Invalid architecture dimensions";
        return false;
    }

    const auto* dims = root.get("dimensions");
    if (!dims || !dims->is_object()) {
        if (err) *err = "Missing required dimensions block";
        return false;
    }

    if (const auto* n = dims->get("norm"); n && n->is_object()) {
        if (const auto* v = n->get("type"))         out.norm.type         = v->as_str("RMSNorm");
        if (const auto* v = n->get("eps"))          out.norm.eps          = v->as_f64(1e-6);
        if (const auto* v = n->get("placement"))    out.norm.placement    = v->as_str("pre");
        if (const auto* v = n->get("qk_norm"))      out.norm.qk_norm      = v->as_bool(false);
        if (const auto* v = n->get("qk_norm_type")) out.norm.qk_norm_type = v->as_str("none");
    }

    if (const auto* a = dims->get("attention"); a && a->is_object()) {
        if (const auto* v = a->get("kind"))                  out.attention.kind                  = v->as_str("Causal");
        if (const auto* v = a->get("num_attention_heads"))   out.attention.num_attention_heads   = v->as_u32(32u);
        if (const auto* v = a->get("num_key_value_heads"))   out.attention.num_key_value_heads   = v->as_u32(8u);
        if (const auto* v = a->get("head_dim"))              out.attention.head_dim              = v->as_u32(0u);
        if (const auto* v = a->get("q_lora_rank"))           out.attention.q_lora_rank           = v->as_u32(0u);
        if (const auto* v = a->get("kv_lora_rank"))          out.attention.kv_lora_rank          = v->as_u32(0u);
        if (const auto* v = a->get("qk_nope_head_dim"))      out.attention.qk_nope_head_dim      = v->as_u32(0u);
        if (const auto* v = a->get("qk_rope_head_dim"))      out.attention.qk_rope_head_dim      = v->as_u32(0u);
        if (const auto* v = a->get("v_head_dim"))            out.attention.v_head_dim            = v->as_u32(0u);
        if (const auto* v = a->get("mla_use_nope"))          out.attention.mla_use_nope          = v->as_bool(false);
        if (const auto* v = a->get("attention_bias"))        out.attention.attention_bias        = v->as_bool(false);
        if (const auto* v = a->get("attention_output_gate")) out.attention.attention_output_gate = v->as_bool(false);
        if (const auto* v = a->get("output_gate_type"))      out.attention.output_gate_type      = v->as_str();
        if (const auto* v = a->get("sliding_window_size"))   out.attention.sliding_window_size   = v->as_u32(0u);
        if (const auto* v = a->get("attn_logit_softcap"))    out.attention.attn_logit_softcap    = v->as_f64(0.0);

        if (const auto* r = a->get("rope"); r && r->is_object()) {
            if (const auto* v = r->get("enabled"))               out.attention.rope_enabled          = v->as_bool(true);
            if (const auto* v = r->get("theta"))                 out.attention.rope_theta            = v->as_f64(10000.0);
            if (const auto* v = r->get("rotary_dim"))            out.attention.rotary_dim            = v->as_u32(0u);
            if (const auto* v = r->get("partial_rotary_factor")) out.attention.partial_rotary_factor = v->as_f64(1.0);
            if (const auto* v = r->get("interleaved"))           out.attention.rope_interleaved      = v->as_bool(false);
        }
        if (const auto* si = a->get("sparse_indexer"); si && si->is_object()) {
            if (const auto* v = si->get("enabled"))        out.attention.sparse_indexer_enabled = v->as_bool(false);
            if (const auto* v = si->get("kind"))           out.attention.sparse_indexer_kind    = v->as_str("dsa_lightning");
            if (const auto* v = si->get("num_heads"))      out.attention.indexer_num_heads      = v->as_u32(32u);
            if (const auto* v = si->get("num_kv_heads"))   out.attention.indexer_num_kv_heads   = v->as_u32(0u);
            if (const auto* v = si->get("head_dim"))       out.attention.indexer_head_dim       = v->as_u32(128u);
            if (const auto* v = si->get("topk_tokens"))    out.attention.indexer_topk_tokens    = v->as_u32(2048u);
            if (const auto* v = si->get("kpool"))          out.attention.indexer_kpool          = v->as_u32(4u);
            if (const auto* v = si->get("kpool_compress")) out.attention.indexer_kpool_compress = v->as_bool(false);
            if (const auto* v = si->get("k_norm_type"))    out.attention.indexer_k_norm_type    = v->as_str("none");
        }
        if (const auto* bd = a->get("block_diffusion_mask"); bd && bd->is_object()) {
            out.attention.block_diffusion_enabled = true;
            if (const auto* v = bd->get("block_size")) out.attention.block_diffusion_size = v->as_u32(32u);
        }
    }

    if (const auto* rec = dims->get("recurrent"); rec && rec->is_object()) {
        if (const auto* v = rec->get("enabled"))                out.recurrent.enabled                = v->as_bool(false);
        if (const auto* v = rec->get("kind"))                   out.recurrent.kind                   = v->as_str("KDA");
        if (const auto* v = rec->get("num_heads"))              out.recurrent.num_heads              = v->as_u32(0u);
        if (const auto* v = rec->get("num_key_heads"))          out.recurrent.num_key_heads          = v->as_u32(0u);
        if (const auto* v = rec->get("head_dim"))               out.recurrent.head_dim               = v->as_u32(0u);
        if (const auto* v = rec->get("value_head_dim"))         out.recurrent.value_head_dim         = v->as_u32(0u);
        if (const auto* v = rec->get("short_conv_kernel_size")) out.recurrent.short_conv_kernel_size = v->as_u32(4u);
        if (const auto* v = rec->get("separate_qkv_conv"))      out.recurrent.separate_qkv_conv      = v->as_bool(false);
        if (const auto* v = rec->get("f_lora_rank"))            out.recurrent.f_lora_rank            = v->as_u32(0u);
        if (const auto* v = rec->get("g_lora_rank"))            out.recurrent.g_lora_rank            = v->as_u32(0u);
        if (const auto* v = rec->get("state_dtype"))            out.recurrent.state_dtype            = v->as_str("FP32");
        if (const auto* v = rec->get("slope_schedule"))         out.recurrent.slope_schedule         = v->as_str();
    }

    if (const auto* ffn = dims->get("ffn"); ffn && ffn->is_object()) {
        if (const auto* v = ffn->get("dense_intermediate_size")) out.ffn.dense_intermediate_size = v->as_u32(0u);
        if (const auto* v = ffn->get("activation"))              out.ffn.activation              = v->as_str("swiglu");
        if (const auto* v = ffn->get("swiglu_alpha"))            out.ffn.swiglu_alpha            = v->as_f64(1.0);
        if (const auto* v = ffn->get("swiglu_limit"))            out.ffn.swiglu_limit            = v->as_f64(0.0);
        if (const auto* moe = ffn->get("moe"); moe && moe->is_object()) {
            if (const auto* v = moe->get("enabled"))                     out.ffn.moe.enabled                     = v->as_bool(false);
            if (const auto* v = moe->get("n_routed_experts"))            out.ffn.moe.n_routed_experts            = v->as_u32(0u);
            if (const auto* v = moe->get("n_shared_experts"))            out.ffn.moe.n_shared_experts            = v->as_u32(0u);
            if (const auto* v = moe->get("shared_expert_gate"))          out.ffn.moe.shared_expert_gate          = v->as_bool(false);
            if (const auto* v = moe->get("num_experts_per_tok"))         out.ffn.moe.num_experts_per_tok         = v->as_u32(0u);
            if (const auto* v = moe->get("prefill_num_experts_per_tok")) out.ffn.moe.prefill_num_experts_per_tok = v->as_u32(0u);
            if (const auto* v = moe->get("decode_num_experts_per_tok"))  out.ffn.moe.decode_num_experts_per_tok  = v->as_u32(0u);
            if (const auto* v = moe->get("moe_intermediate_size"))       out.ffn.moe.moe_intermediate_size       = v->as_u32(0u);
            if (const auto* v = moe->get("shared_intermediate_size"))    out.ffn.moe.shared_intermediate_size    = v->as_u32(0u);
            if (const auto* v = moe->get("moe_latent_size"))             out.ffn.moe.moe_latent_size             = v->as_u32(0u);
            if (const auto* v = moe->get("scoring_func"))                out.ffn.moe.scoring_func                = v->as_str("sigmoid");
            if (const auto* v = moe->get("norm_topk_prob"))              out.ffn.moe.norm_topk_prob              = v->as_bool(true);
            if (const auto* v = moe->get("use_routing_bias"))            out.ffn.moe.use_routing_bias            = v->as_bool(false);
            if (const auto* v = moe->get("routed_scaling_factor"))       out.ffn.moe.routed_scaling_factor       = v->as_f64(1.0);
            if (const auto* v = moe->get("topk_method"))                 out.ffn.moe.topk_method                 = v->as_str();
            if (const auto* v = moe->get("n_group"))                     out.ffn.moe.n_group                     = v->as_u32(1u);
            if (const auto* v = moe->get("topk_group"))                  out.ffn.moe.topk_group                  = v->as_u32(1u);
            if (const auto* v = moe->get("expert_weight_dtype"))         out.ffn.moe.expert_weight_dtype         = v->as_str("F8_E4M3");
        }
    }
    if (out.ffn.moe.prefill_num_experts_per_tok == 0u) {
        out.ffn.moe.prefill_num_experts_per_tok = out.ffn.moe.num_experts_per_tok;
    }
    if (out.ffn.moe.decode_num_experts_per_tok == 0u) {
        out.ffn.moe.decode_num_experts_per_tok = out.ffn.moe.num_experts_per_tok;
    }

    if (const auto* res = dims->get("residual"); res && res->is_object()) {
        if (const auto* v = res->get("kind"))              out.residual.kind              = v->as_str("Std");
        if (const auto* v = res->get("hc_mult"))           out.residual.hc_mult           = v->as_u32(1u);
        if (const auto* v = res->get("hc_lowrank"))        out.residual.hc_lowrank        = v->as_u32(0u);
        if (const auto* v = res->get("hc_sinkhorn_iters")) out.residual.hc_sinkhorn_iters = v->as_u32(0u);
        if (const auto* v = res->get("hc_eps"))            out.residual.hc_eps            = v->as_f64(1e-6);
        if (const auto* v = res->get("post_mult"))         out.residual.post_mult         = v->as_f64(1.0);
        if (const auto* v = res->get("h_res_transpose"))   out.residual.h_res_transpose   = v->as_bool(false);
    }

    if (const auto* eng = dims->get("engram_host_prefetch"); eng && eng->is_object()) {
        if (const auto* v = eng->get("enabled"))                 out.engram.enabled                 = v->as_bool(false);
        out.engram.layers = read_u32_array(eng, "layers");
        if (const auto* v = eng->get("max_ngram"))               out.engram.max_ngram               = v->as_u32(3u);
        if (const auto* v = eng->get("num_heads"))               out.engram.num_heads               = v->as_u32(8u);
        if (const auto* v = eng->get("head_dim"))                out.engram.head_dim                = v->as_u32(128u);
        if (const auto* v = eng->get("hash_cols"))               out.engram.hash_cols               = v->as_u32(16u);
        if (const auto* v = eng->get("total_ngram_rows"))        out.engram.total_ngram_rows        = v->as_u64(0ULL);
        if (const auto* v = eng->get("packed_row_bytes"))        out.engram.packed_row_bytes        = v->as_u32(128u);
        if (const auto* v = eng->get("ple_conv_kernel_size"))    out.engram.ple_conv_kernel_size    = v->as_u32(0u);
        if (const auto* v = eng->get("host_table_file"))         out.engram.host_table_file         = v->as_str("engram_host_table.bin");
        if (const auto* v = eng->get("prefetch_overlap_layers")) out.engram.prefetch_overlap_layers = v->as_u32(1u);
        if (const auto* v = eng->get("fuse_kernel"))             out.engram.fuse_kernel             = v->as_str("engram_gate_fuse_bf16");
    }

    if (const auto* ls = root.get("layer_schedule"); ls && ls->is_object()) {
        out.layer_schedule.attention_layers         = read_u32_array(ls, "attention_layers");
        out.layer_schedule.sliding_attention_layers = read_u32_array(ls, "sliding_attention_layers");
        out.layer_schedule.sparse_attention_layers  = read_u32_array(ls, "sparse_attention_layers");
        out.layer_schedule.recurrent_layers         = read_u32_array(ls, "recurrent_layers");
        out.layer_schedule.ffn_dense_layers         = read_u32_array(ls, "ffn_dense_layers");
        out.layer_schedule.ffn_moe_layers           = read_u32_array(ls, "ffn_moe_layers");
        out.layer_schedule.engram_layers            = read_u32_array(ls, "engram_layers");
    }

    if (const auto* sh = root.get("sharding"); sh && sh->is_object()) {
        out.supported_tp = read_u32_array(sh, "supported_tp");
        if (const auto* v = sh->get("default_tp")) out.default_tp = v->as_u32(1u);
        if (const auto* v = sh->get("ep_mode"))    out.ep_mode    = v->as_str("none");
    }
    if (out.supported_tp.empty()) out.supported_tp = {out.default_tp};

    if (const auto* kv = root.get("kv_cache"); kv && kv->is_object()) {
        if (const auto* v = kv->get("dtype"))                 out.kv_cache_dtype        = v->as_str("int4_symmetric_group32");
        if (const auto* v = kv->get("block_tokens"))          out.kv_block_tokens       = v->as_u32(ge::kCanonicalKvBlockTokens);
        if (const auto* v = kv->get("tp8_lane_or_ownership")) out.tp8_lane_or_ownership = v->as_bool(true);
    }

    if (const auto* pc = root.get("prefix_cache"); pc && pc->is_object()) {
        if (const auto* v = pc->get("joint_kv_and_recurrent")) out.joint_kv_and_recurrent_prefix = v->as_bool(false);
    }

    if (const auto* dl = root.get("decode_loop"); dl && dl->is_object()) {
        if (const auto* v = dl->get("kind"))        out.speculation.decode_loop_kind = v->as_str("Autoregressive");
        if (const auto* v = dl->get("async_depth")) out.speculation.async_depth      = v->as_u32(2u);
        if (const auto* sp = dl->get("speculation"); sp && sp->is_object()) {
            if (const auto* v = sp->get("native_mtp_layers")) out.speculation.native_mtp_layers = v->as_u32(0u);
            if (const auto* v = sp->get("max_draft_k"))       out.speculation.max_draft_k       = v->as_u32(0u);
            out.speculation.supported_drafters = read_str_array(sp, "supported_drafters");
            if (const auto* dbs = sp->get("drafter_block_sizes"); dbs && dbs->is_object()) {
                for (const auto& kv : dbs->as_obj()) {
                    out.speculation.drafter_block_sizes[kv.first] = kv.second.as_u32();
                }
            }
        }
        if (const auto* bd = dl->get("block_diffusion"); bd && bd->is_object()) {
            out.speculation.block_diffusion_size = bd->get("block_size") ? bd->get("block_size")->as_u32(32u) : 32u;
        }
    }

    if (const auto* lv = root.get("levers"); lv && lv->is_object()) {
        out.raw_levers_json = lv->dump();
        if (const auto* dm = lv->get("drafter_mode"); dm && dm->is_string()) {
            out.speculation.active_drafter = dm->as_str("off");
        }
    }
    if (out.speculation.active_drafter == "off" && out.speculation.decode_loop_kind == "Speculative") {
        if (!out.speculation.supported_drafters.empty()) {
            // Prefer dflash2 > dspine2 > mtp if listed
            for (const char* pref : {"dflash2", "dspine2", "mtp", "prompt_lookup"}) {
                if (std::find(out.speculation.supported_drafters.begin(),
                              out.speculation.supported_drafters.end(),
                              pref) != out.speculation.supported_drafters.end()) {
                    out.speculation.active_drafter = pref;
                    break;
                }
            }
        } else if (out.speculation.native_mtp_layers > 0u) {
            out.speculation.active_drafter = "mtp";
        }
    }

    return true;
}

static bool parse_synth_preset_entry(const JsonVal& entry,
                                     const std::string& parent_quant,
                                     UnifiedModelSpec& out,
                                     std::string* err) {
    out.source_format = "synth_preset";
    out.model_id      = entry.get("preset_id") ? entry.get("preset_id")->as_str() : "";
    out.display_name  = entry.get("display_name") ? entry.get("display_name")->as_str(out.model_id) : out.model_id;
    out.preset_weight_total_bytes = entry.get("weight_total_size_bytes")
                                        ? entry.get("weight_total_size_bytes")->as_u64(0ULL)
                                        : 0ULL;
    const std::string qmode = entry.get("quant_mode") ? entry.get("quant_mode")->as_str(parent_quant) : parent_quant;
    const auto* cfg = entry.get("config");
    if (!cfg || !cfg->is_object()) {
        if (err) *err = "Synth preset missing config object";
        return false;
    }

    out.hf_model_type   = cfg->get("model_type") ? cfg->get("model_type")->as_str() : out.model_id;
    out.hf_quantization = qmode;
    out.family          = out.hf_model_type;

    out.hidden_size             = cfg->get("hidden_size")             ? cfg->get("hidden_size")->as_u32(256u)            : 256u;
    out.num_hidden_layers       = cfg->get("num_hidden_layers")       ? cfg->get("num_hidden_layers")->as_u32(2u)        : 2u;
    out.vocab_size              = cfg->get("vocab_size")              ? cfg->get("vocab_size")->as_u32(512u)             : 512u;
    out.max_position_embeddings = cfg->get("max_position_embeddings") ? cfg->get("max_position_embeddings")->as_u32(131072u) : 131072u;
    out.tie_word_embeddings     = cfg->get("tie_word_embeddings")     ? cfg->get("tie_word_embeddings")->as_bool(false)  : false;
    out.final_logit_softcap     = cfg->get("final_logit_softcapping") ? cfg->get("final_logit_softcapping")->as_f64(0.0) : 0.0;

    // Norm
    const bool use_gemma = cfg->get("use_gemma_norm") ? cfg->get("use_gemma_norm")->as_bool(false) : false;
    out.norm.type    = use_gemma ? "GemmaRMSNorm" : "RMSNorm";
    out.norm.eps     = cfg->get("rms_norm_eps") ? cfg->get("rms_norm_eps")->as_f64(1e-6) : 1e-6;
    out.norm.qk_norm = cfg->get("use_qk_norm") ? cfg->get("use_qk_norm")->as_bool(false) : false;
    out.norm.qk_norm_type = out.norm.qk_norm ? "per_head" : "none";

    // Attention
    out.attention.num_attention_heads = cfg->get("num_attention_heads") ? cfg->get("num_attention_heads")->as_u32(4u) : 4u;
    out.attention.num_key_value_heads = cfg->get("num_key_value_heads") ? cfg->get("num_key_value_heads")->as_u32(out.attention.num_attention_heads) : out.attention.num_attention_heads;
    out.attention.head_dim            = cfg->get("head_dim") ? cfg->get("head_dim")->as_u32(out.hidden_size / std::max(1u, out.attention.num_attention_heads))
                                                             : (out.hidden_size / std::max(1u, out.attention.num_attention_heads));
    out.attention.q_lora_rank         = cfg->get("q_lora_rank")      ? cfg->get("q_lora_rank")->as_u32(0u)      : 0u;
    out.attention.kv_lora_rank        = cfg->get("kv_lora_rank")     ? cfg->get("kv_lora_rank")->as_u32(0u)     : 0u;
    out.attention.qk_nope_head_dim    = cfg->get("qk_nope_head_dim") ? cfg->get("qk_nope_head_dim")->as_u32(0u) : 0u;
    out.attention.qk_rope_head_dim    = cfg->get("qk_rope_head_dim") ? cfg->get("qk_rope_head_dim")->as_u32(0u) : 0u;
    out.attention.v_head_dim          = cfg->get("v_head_dim")       ? cfg->get("v_head_dim")->as_u32(0u)       : 0u;
    out.attention.sliding_window_size = cfg->get("sliding_window")   ? cfg->get("sliding_window")->as_u32(0u)   : 0u;
    out.attention.attn_logit_softcap  = cfg->get("attn_logit_softcapping") ? cfg->get("attn_logit_softcapping")->as_f64(0.0) : 0.0;
    out.attention.rope_enabled        = true;
    out.attention.rope_theta          = cfg->get("rope_theta") ? cfg->get("rope_theta")->as_f64(1000000.0) : 1000000.0;
    out.attention.rotary_dim          = (out.attention.qk_rope_head_dim > 0u) ? out.attention.qk_rope_head_dim : out.attention.head_dim;

    if (cfg->get("index_n_heads") && cfg->get("index_n_heads")->as_u32(0u) > 0u) {
        out.attention.sparse_indexer_enabled = true;
        out.attention.sparse_indexer_kind    = "dsa_lightning";
        out.attention.indexer_num_heads      = cfg->get("index_n_heads")->as_u32(4u);
        out.attention.indexer_head_dim       = cfg->get("index_head_dim") ? cfg->get("index_head_dim")->as_u32(32u) : 32u;
        out.attention.indexer_topk_tokens    = cfg->get("index_topk") ? cfg->get("index_topk")->as_u32(64u) : 64u;
    }

    // Layer types & recurrent classification
    const auto* lin_cfg = cfg->get("linear_attn_config");
    std::vector<uint32_t> kda_layers;
    if (lin_cfg && lin_cfg->is_object()) {
        kda_layers = read_u32_array(lin_cfg, "kda_layers");
        out.recurrent.enabled                = !kda_layers.empty();
        out.recurrent.kind                   = "KDA";
        out.recurrent.num_heads              = lin_cfg->get("num_heads") ? lin_cfg->get("num_heads")->as_u32(out.attention.num_attention_heads) : out.attention.num_attention_heads;
        out.recurrent.head_dim               = lin_cfg->get("head_dim") ? lin_cfg->get("head_dim")->as_u32(out.attention.head_dim) : out.attention.head_dim;
        out.recurrent.short_conv_kernel_size = lin_cfg->get("short_conv_kernel_size") ? lin_cfg->get("short_conv_kernel_size")->as_u32(4u) : 4u;
    }
    const auto layer_types = read_str_array(cfg, "layer_types");
    const bool has_mla = (out.attention.kv_lora_rank > 0u);
    const std::string mt_low = to_lower_ascii(out.hf_model_type);

    bool any_sliding = false;
    bool any_full    = false;
    for (uint32_t L = 0u; L < out.num_hidden_layers; ++L) {
        if (contains_u32(kda_layers, L)) {
            out.layer_schedule.recurrent_layers.push_back(L);
            continue;
        }
        if (L < layer_types.size()) {
            const std::string lt = to_lower_ascii(layer_types[L]);
            if (lt.find("lightning") != std::string::npos ||
                (lt.find("linear") != std::string::npos && mt_low.find("minimax") != std::string::npos)) {
                out.recurrent.enabled        = true;
                out.recurrent.kind           = "Lightning";
                out.recurrent.num_heads      = out.attention.num_attention_heads;
                out.recurrent.head_dim       = out.attention.head_dim;
                out.recurrent.slope_schedule = cfg->get("lightning_slope_schedule")
                                                   ? cfg->get("lightning_slope_schedule")->as_str("alibi")
                                                   : "alibi";
                out.layer_schedule.recurrent_layers.push_back(L);
                continue;
            }
            if (lt.find("kda") != std::string::npos) {
                out.recurrent.enabled = true;
                out.recurrent.kind = "KDA";
                out.recurrent.num_heads = out.attention.num_attention_heads;
                out.recurrent.head_dim = out.attention.head_dim;
                out.layer_schedule.recurrent_layers.push_back(L);
                continue;
            }
            if (lt.find("deltanet") != std::string::npos || lt.find("gdn") != std::string::npos ||
                lt.find("linear") != std::string::npos) {
                out.recurrent.enabled = true;
                out.recurrent.kind = "GDN";
                out.recurrent.num_heads = out.attention.num_attention_heads;
                out.recurrent.head_dim = out.attention.head_dim;
                out.layer_schedule.recurrent_layers.push_back(L);
                continue;
            }
            if (lt.find("sliding") != std::string::npos) {
                any_sliding = true;
                out.layer_schedule.attention_layers.push_back(L);
                out.layer_schedule.sliding_attention_layers.push_back(L);
                continue;
            }
        }
        any_full = true;
        out.layer_schedule.attention_layers.push_back(L);
        if (out.attention.sparse_indexer_enabled) {
            out.layer_schedule.sparse_attention_layers.push_back(L);
        }
    }

    if (has_mla && out.attention.sparse_indexer_enabled) {
        out.attention.kind = "MLA_DSA";
    } else if (has_mla) {
        out.attention.kind = "MLA";
    } else if (any_sliding && !any_full) {
        out.attention.kind = "Sliding";
    } else {
        out.attention.kind = "Causal";
    }

    // FFN & MoE
    out.ffn.dense_intermediate_size = cfg->get("intermediate_size") ? cfg->get("intermediate_size")->as_u32(128u) : 128u;
    out.ffn.activation              = cfg->get("hidden_act") ? cfg->get("hidden_act")->as_str("silu") : "silu";
    out.ffn.swiglu_limit            = cfg->get("swiglu_limit") ? cfg->get("swiglu_limit")->as_f64(0.0) : 0.0;
    const uint32_t n_exp            = cfg->get("n_routed_experts") ? cfg->get("n_routed_experts")->as_u32(0u) : 0u;
    const uint32_t first_k_dense    = cfg->get("first_k_dense_replace") ? cfg->get("first_k_dense_replace")->as_u32(0u) : 0u;

    if (n_exp > 0u) {
        out.ffn.moe.enabled               = true;
        out.ffn.moe.n_routed_experts      = n_exp;
        out.ffn.moe.n_shared_experts      = cfg->get("n_shared_experts") ? cfg->get("n_shared_experts")->as_u32(0u) : 0u;
        out.ffn.moe.num_experts_per_tok   = cfg->get("num_experts_per_tok") ? cfg->get("num_experts_per_tok")->as_u32(2u) : 2u;
        out.ffn.moe.prefill_num_experts_per_tok = cfg->get("prefill_num_experts_per_tok")
                                                      ? cfg->get("prefill_num_experts_per_tok")->as_u32(out.ffn.moe.num_experts_per_tok)
                                                      : out.ffn.moe.num_experts_per_tok;
        out.ffn.moe.decode_num_experts_per_tok  = cfg->get("decode_num_experts_per_tok")
                                                      ? cfg->get("decode_num_experts_per_tok")->as_u32(out.ffn.moe.num_experts_per_tok)
                                                      : out.ffn.moe.num_experts_per_tok;
        out.ffn.moe.moe_intermediate_size = cfg->get("moe_intermediate_size") ? cfg->get("moe_intermediate_size")->as_u32(out.ffn.dense_intermediate_size) : out.ffn.dense_intermediate_size;
        out.ffn.moe.shared_intermediate_size = cfg->get("shared_expert_intermediate_size") ? cfg->get("shared_expert_intermediate_size")->as_u32(out.ffn.moe.moe_intermediate_size) : out.ffn.moe.moe_intermediate_size;
        out.ffn.moe.moe_latent_size       = cfg->get("moe_latent_size") ? cfg->get("moe_latent_size")->as_u32(0u) : 0u;
        out.ffn.moe.scoring_func          = cfg->get("scoring_func") ? cfg->get("scoring_func")->as_str("sigmoid") : "sigmoid";
        out.ffn.moe.norm_topk_prob        = cfg->get("norm_topk_prob") ? cfg->get("norm_topk_prob")->as_bool(true) : true;
        out.ffn.moe.use_routing_bias      = cfg->get("use_routing_bias") ? cfg->get("use_routing_bias")->as_bool(false) : false;
        out.ffn.moe.routed_scaling_factor = cfg->get("routed_scaling_factor") ? cfg->get("routed_scaling_factor")->as_f64(1.0) : 1.0;
        out.ffn.moe.topk_method           = cfg->get("topk_method") ? cfg->get("topk_method")->as_str() : "";
        out.ffn.moe.n_group               = cfg->get("n_group") ? cfg->get("n_group")->as_u32(1u) : 1u;
        out.ffn.moe.topk_group            = cfg->get("topk_group") ? cfg->get("topk_group")->as_u32(1u) : 1u;
        out.ffn.moe.expert_weight_dtype   = (qmode == "fp8_block") ? "F8_E4M3" : ((qmode == "mxfp4" || qmode == "fp4") ? "FP4_E2M1" : "BF16");
    }
    for (uint32_t L = 0u; L < out.num_hidden_layers; ++L) {
        if (out.ffn.moe.enabled && L >= first_k_dense) {
            out.layer_schedule.ffn_moe_layers.push_back(L);
        } else {
            out.layer_schedule.ffn_dense_layers.push_back(L);
        }
    }

    // Residual (mHC vs Std)
    if (cfg->get("mhc") && cfg->get("mhc")->as_bool(false)) {
        out.residual.kind              = "mHC";
        out.residual.hc_mult           = cfg->get("hc_mult") ? cfg->get("hc_mult")->as_u32(4u) : 4u;
        out.residual.hc_sinkhorn_iters = cfg->get("hc_sinkhorn_iters") ? cfg->get("hc_sinkhorn_iters")->as_u32(20u) : 20u;
    }

    // Engram host-RAM table
    if (const auto* ec = cfg->get("engram_config"); ec && ec->is_object() && ec->get("enabled") && ec->get("enabled")->as_bool(false)) {
        out.engram.enabled   = true;
        out.engram.layers    = read_u32_array(ec, "layers");
        out.engram.max_ngram = ec->get("max_ngram") ? ec->get("max_ngram")->as_u32(4u) : 4u;
        out.engram.num_heads = ec->get("num_heads") ? ec->get("num_heads")->as_u32(4u) : 4u;
        out.engram.head_dim  = ec->get("head_dim")  ? ec->get("head_dim")->as_u32(64u) : 64u;
        out.engram.hash_cols = ec->get("hash_cols") ? ec->get("hash_cols")->as_u32(16u) : 16u;
        out.layer_schedule.engram_layers = out.engram.layers;
    }

    // KV Cache dtype
    if (const auto* kvd = cfg->get("kv_cache_dtype"); kvd && kvd->is_string()) {
        out.kv_cache_dtype = kvd->as_str();
    } else {
        out.kv_cache_dtype = "int4_symmetric_group32";
    }

    // Speculation / MTP
    const uint32_t mtp_layers = cfg->get("num_nextn_predict_layers") ? cfg->get("num_nextn_predict_layers")->as_u32(0u) : 0u;
    out.speculation.native_mtp_layers = mtp_layers;
    if (mtp_layers > 0u) {
        out.speculation.decode_loop_kind = "Speculative";
        out.speculation.active_drafter   = "mtp";
        out.speculation.max_draft_k      = std::max(1u, mtp_layers);
        out.speculation.supported_drafters = {"mtp", "dflash2", "dspine2"};
        out.speculation.drafter_block_sizes = {{"mtp", mtp_layers + 1u}, {"dflash2", 8u}, {"dspine2", 16u}};
    } else {
        out.speculation.decode_loop_kind = "Speculative";
        out.speculation.active_drafter   = "dflash2";
        out.speculation.max_draft_k      = 7u;
        out.speculation.supported_drafters = {"dflash2", "dspine2", "prompt_lookup"};
        out.speculation.drafter_block_sizes = {{"dflash2", 8u}, {"dspine2", 16u}, {"prompt_lookup", 4u}};
    }

    // Sharding / Default TP from expected or weight_total_size_bytes
    uint32_t inferred_tp = 1u;
    if (const auto* exp = entry.get("expected"); exp && exp->is_object()) {
        if (const auto* dtp = exp->get("default_tp")) inferred_tp = dtp->as_u32(1u);
        for (const auto& kv : exp->as_obj()) {
            out.expected_checks[kv.first] = kv.second.dump();
        }
    } else if (out.preset_weight_total_bytes > 320ULL * 1000000000ULL) {
        inferred_tp = 8u;
    } else if (out.preset_weight_total_bytes > 150ULL * 1000000000ULL) {
        inferred_tp = 4u;
    } else if (out.preset_weight_total_bytes > 72ULL * 1000000000ULL) {
        inferred_tp = 2u;
    }
    out.default_tp = inferred_tp;
    out.supported_tp = {1u, 2u, 4u, 8u};
    out.ep_mode = out.ffn.moe.enabled ? "tp_sharded_experts" : "none";
    out.joint_kv_and_recurrent_prefix = out.recurrent.enabled;

    return true;
}

static bool load_unified_spec(const std::string& path,
                              const std::string& variant_id,
                              UnifiedModelSpec& out,
                              std::string* err) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) {
        if (err) *err = "Failed to open spec file: " + path;
        return false;
    }
    std::ostringstream oss;
    oss << ifs.rdbuf();
    const std::string text = oss.str();

    JsonVal root;
    try {
        JsonParser parser(text.data(), text.size());
        root = parser.parse();
    } catch (const std::exception& e) {
        if (err) *err = std::string("JSON parse error in ") + path + ": " + e.what();
        return false;
    }
    if (!root.is_object()) {
        if (err) *err = "Root JSON value is not an object: " + path;
        return false;
    }

    out = UnifiedModelSpec{};
    out.source_path = path;

    if (root.get("schema_version") != nullptr) {
        return parse_model_spec_v1(root, out, err);
    }

    if (root.get("preset_id") != nullptr && root.get("config") != nullptr) {
        const std::string parent_quant = root.get("quant_mode") ? root.get("quant_mode")->as_str("bf16") : "bf16";
        const std::string root_id = root.get("preset_id")->as_str();
        if (variant_id.empty() || variant_id == root_id) {
            return parse_synth_preset_entry(root, parent_quant, out, err);
        }
        if (const auto* vars = root.get("variants"); vars && vars->is_array()) {
            for (const auto& v : vars->as_arr()) {
                if (v.is_object() && v.get("preset_id") && v.get("preset_id")->as_str() == variant_id) {
                    return parse_synth_preset_entry(v, parent_quant, out, err);
                }
            }
        }
        if (err) *err = "Variant '" + variant_id + "' not found in preset " + path;
        return false;
    }

    if (err) *err = "Unrecognized model spec format (neither schema_version=1 nor synth_preset): " + path;
    return false;
}

// ============================================================================
// Execution Plan Structures (Graph, ELF Manifest, HBM, BNZW, MME)
// ============================================================================

struct RunnerConfig {
    uint32_t    tp                 = 0u; // 0 => spec.default_tp
    uint32_t    dp                 = 1u; // 1 (or 4 for DP4)
    uint32_t    context_len        = 4096u;
    uint32_t    max_seqs           = 8u;
    uint32_t    decode_batch_rows  = 16u;
    uint32_t    prefill_chunk_rows = 512u;
    std::string drafter_override;
    std::string tpc_dir;
    std::string pack_dir;
    std::string mme_cache_path;
    bool        allow_experimental = false;
    std::vector<std::string> lever_overrides;
};

struct PlannedOp {
    uint32_t                 op_id = 0u;
    int32_t                  layer_id = -1; // -1 prologue, -2 epilogue
    std::string              stage;
    std::string              engine; // TPC | MME | PDMA_TX0 | FAST_AR_SHM | HCCL
    std::vector<std::string> kernels;
    std::string              detail;
};

struct PlannedLayer {
    uint32_t               layer_id = 0u;
    std::string            mixer_kind;    // GQA | SWA | MLA | MLA_DSA | SparseGQA | KDA | GDN | Lightning
    std::string            ffn_kind;      // Dense | MoE | LatentMoE
    std::string            residual_kind; // Std | mHC | LowRankHC
    bool                   has_engram_fuse = false;
    bool                   has_engram_prefetch = false;
    bool                   has_qk_norm = false;
    bool                   has_rope = false;
    bool                   has_softcap = false;
    uint32_t               softcap_flags = 0u;
    uint32_t               sliding_window = 0u;
    uint32_t               prefill_topk = 0u;
    uint32_t               decode_topk = 0u;
    std::vector<PlannedOp> ops;
};

struct ElfCheckEntry {
    std::string name;
    std::string path;
    bool        exists       = false;
    bool        has_metadata = false;
    uint32_t    text_bytes   = 0u;
    uint32_t    padded_bytes = 0u;
    uint32_t    rodata_bytes = 0u;
    uint8_t     meta4        = 0u;
    bool        passed       = false;
    std::string error;
};

struct ElfValidationSummary {
    bool                       checked        = false;
    std::string                tpc_dir;
    size_t                     required_count = 0u;
    size_t                     passed_count   = 0u;
    bool                       all_passed     = false;
    std::vector<ElfCheckEntry> entries;
    std::vector<std::string>   failed_names;
};

struct HbmBudgetPlan {
    uint32_t tp                     = 1u;
    uint32_t dp                     = 1u;
    uint32_t total_cards            = 1u;
    uint64_t per_rank_capacity_bytes = kGaudi2RankHbmBytes;
    uint64_t cluster_hbm_bytes       = kGaudi2RankHbmBytes;
    uint64_t safety_headroom_min_bytes = kMinSafetyHeadroom;

    std::string weight_sizing_source = "analytical"; // bnzw_pack | preset_scale | analytical
    uint64_t weights_bytes          = 0ULL;
    uint64_t param_analytical_bytes = 0ULL;
    uint64_t kv_cache_bytes         = 0ULL;
    uint64_t recurrent_state_bytes  = 0ULL;
    uint64_t dsa_arena_bytes        = 0ULL;
    uint64_t activations_bytes      = 0ULL;
    uint64_t workspaces_bytes       = kWorkspaceFixedBytes;
    uint64_t total_allocated_bytes  = 0ULL;
    uint64_t free_headroom_bytes    = 0ULL;
    uint64_t engram_host_ram_bytes  = 0ULL; // Strictly 0 bytes HBM!

    std::string kv_dtype;
    double      kv_bytes_per_elem         = 0.5625;
    double      kv_bytes_per_tok_per_rank = 0.0;
    uint64_t    kv_bytes_per_block_128    = 0ULL;
    uint64_t    max_kv_tokens_per_rank    = 0ULL;
    uint64_t    max_kv_blocks_per_rank    = 0ULL;
    uint64_t    max_kv_tokens_cluster     = 0ULL;

    std::string active_drafter;
    uint32_t    draft_block_size   = 1u;
    uint32_t    cow_slots_per_seq  = 1u;
    uint32_t    max_seqs           = 8u;
    uint32_t    planned_ctx_len    = 4096u;
    bool        headroom_ok        = false;
};

struct PackBindingSummary {
    std::string              mode = "synthetic_zero_download"; // bnzw_v2_real | synthetic_zero_download
    std::string              pack_dir;
    uint32_t                 bnzw_version       = 0u;
    uint32_t                 pack_world_size    = 0u;
    uint32_t                 shards_verified    = 0u;
    bool                     cpu_verify_ok      = false;
    bool                     toc_crc32_verified = false;
    uint64_t                 rank0_data_bytes   = 0ULL;
    size_t                   toc_tensor_count   = 0u;
    std::string              detected_prefix;
    size_t                   expected_required_slots = 0u;
    size_t                   bound_required_slots    = 0u;
    size_t                   bound_scale_slots       = 0u;
    size_t                   synthetic_total_tensors = 0u;
    double                   binding_pct             = 0.0;
    bool                     engram_host_table_required = false;
    bool                     engram_host_table_found    = false;
    bool                     all_bound               = false;
    std::vector<std::string> missing_tensors;
    std::string              detail;
};

struct PlannedMmeShape {
    std::string      phase; // "prefill" | "decode"
    std::string      role;
    ge::MmeShapeKey  key{};
    uint32_t         routing_topk = 1u;
    bool             in_cache     = false;
};

struct MmePlanSummary {
    bool                         cache_loaded        = false;
    std::string                  cache_path;
    size_t                       cache_total_entries = 0u;
    size_t                       prefill_shape_count = 0u;
    size_t                       decode_shape_count  = 0u;
    size_t                       unique_shape_count  = 0u;
    size_t                       cache_hit_count     = 0u;
    std::vector<PlannedMmeShape> shapes;
};

struct Fp4WeightPlan {
    bool        active                 = false;
    bool        validated              = false;
    uint32_t    mode                   = banz_fp4::kModeOcpMxfp4;
    uint32_t    sample_k               = 0u;
    uint32_t    sample_n               = 0u;
    uint64_t    hbm_total_bytes        = 0ULL;
    uint64_t    sram_total_bytes       = 0ULL;
    uint32_t    max_cols_per_sram_slab = 0u;
    double      effective_bits_per_w   = 0.0;
    double      compression_vs_fp8     = 1.0;
    double      compression_vs_bf16    = 1.0;
    std::string error;
};

struct Wave16LeverPlan {
    bool        device_topk_sample          = true;   // Safe default ON for all models (banz_topk64_bf16.o)
    bool        device_penalty_mask         = true;   // [Wave 18 Promoted] Safe default ON for all models (banz_apply_penalties_bf16.o; fails closed to host if ELF absent)
    bool        device_penalty_mask_explicit = false; // [Opus W16 P2-21] True if user explicitly passed `device_penalty_mask=...`
    bool        wave_mme_fp8_moe            = false;  // Opt-in experimental default OFF (Path A single_ccb_sched_fence for FP8/FP4 MoE)
    bool        wave_mme_arc_op9            = false;  // [Wave 25] Opt-in experimental default OFF (fw_v1.3 ABI v5 Compact v5 + op9_dedup + v5_dyn_patch)
    bool        dsa_ecb_ptr_swap            = false;  // [Wave 18 Promoted] Enabled by default when dsa_swap_eligible (MLA/DSA sparse models)
    bool        edma_sram_prefetch          = false;  // Opt-in experimental default OFF until silicon proof passes
    bool        wave_mme_eligible           = false;
    std::string wave_mme_dispatch_mode      = "none"; // "single_ccb_sched_fence" | "none"
    std::string wave_mme_arc_fw             = "none"; // "fw_v1.7" | "none"
    uint32_t    wave_mme_arc_abi_version    = 0u;     // 5 when wave_mme_eligible, else 0
    bool        dsa_swap_eligible           = false;
    uint32_t    dsa_swap_budget_mib         = 0u;
    bool        edma_prefetch_eligible      = false;
    uint64_t    edma_estimated_tail_bytes   = 0ULL;
    uint32_t    penalty_vocab_shard         = 0u;
    uint32_t    penalty_cacheline_box_rows  = 1u;
    bool        penalty_elf_present         = false;
};

struct ExecutionPlan {
    UnifiedModelSpec          spec{};
    RunnerConfig              cfg{};
    uint32_t                  tp = 1u;
    uint32_t                  dp = 1u;
    std::string               topology_label;
    std::vector<PlannedOp>    prologue_ops;
    std::vector<PlannedLayer> layers;
    std::vector<PlannedOp>    epilogue_ops;
    std::vector<std::string>  required_elfs;
    ElfValidationSummary      elf_validation{};
    HbmBudgetPlan             hbm{};
    PackBindingSummary        pack{};
    MmePlanSummary            mme{};
    Fp4WeightPlan             fp4{};
    Wave16LeverPlan           wave16{};
    banz::SpeedLevers         levers{};
    bool                      levers_ok = true;
    std::string               levers_error;
    bool                      overall_pass = false;
    std::vector<std::string>  failures;
};

// ============================================================================
// Helpers: DType sizes & KV capacity
// ============================================================================

static double kv_bytes_per_elem(const std::string& dtype) {
    const std::string d = to_lower_ascii(dtype);
    if (d == "pure3bit") return 3.125 / 8.0; // 0.390625 B/elem
    if (d == "int4_symmetric_group256" || d == "turboquant_fwht" || d == "fwht_int4") {
        return 0.5 + (2.0 / 256.0);
    }
    if (d == "int4_symmetric_group32" || d == "int4") {
        return 0.5 + (2.0 / 32.0);
    }
    if (d == "fp8_e4m3" || d == "fp8") return 1.0;
    if (d == "bf16" || d == "fp16")    return 2.0;
    return 0.5625;
}

static double weight_bytes_per_elem(const std::string& dtype) {
    const std::string d = to_lower_ascii(dtype);
    if (d.find("fp4") != std::string::npos || d.find("int4") != std::string::npos || d.find("mxfp4") != std::string::npos) {
        return 0.53125; // 4-bit + block scale overhead
    }
    if (d.find("f8") != std::string::npos || d.find("fp8") != std::string::npos) {
        return 1.03125; // FP8 + 128x128 FP32 scale_inv overhead
    }
    if (d == "fp32" || d == "f32") return 4.0;
    return 2.0; // BF16
}

static ge::MmeDType mme_dtype_from_weight(const std::string& dtype) {
    const std::string d = to_lower_ascii(dtype);
    if (d.find("f8") != std::string::npos || d.find("fp8") != std::string::npos) {
        return ge::MmeDType::FP8_143;
    }
    return ge::MmeDType::BF16;
}

static const char* mme_dtype_name(ge::MmeDType dt) noexcept {
    switch (dt) {
        case ge::MmeDType::BF16:    return "BF16";
        case ge::MmeDType::FP8_143: return "FP8_143";
        case ge::MmeDType::FP8_152: return "FP8_152";
        case ge::MmeDType::FP16:    return "FP16";
        case ge::MmeDType::FP32:    return "FP32";
    }
    return "BF16";
}

// ============================================================================
// Step 1: Dynamic Forward Execution Graph Compiler
// ============================================================================

static void compile_execution_graph(ExecutionPlan& plan) {
    const UnifiedModelSpec& s = plan.spec;
    const uint32_t tp = plan.tp;
    uint32_t next_op = 0u;

    auto make_op = [&](int32_t lid, std::string stage, std::string engine,
                       std::vector<std::string> kernels, std::string detail) -> PlannedOp {
        PlannedOp op{};
        op.op_id    = next_op++;
        op.layer_id = lid;
        op.stage    = std::move(stage);
        op.engine   = std::move(engine);
        op.kernels  = std::move(kernels);
        op.detail   = std::move(detail);
        return op;
    };

    const bool is_mhc        = (to_lower_ascii(s.residual.kind) == "mhc" && s.residual.hc_mult > 1u);
    const bool is_lowrank_hc = (is_mhc && s.residual.hc_lowrank > 0u);
    const bool is_gemma_norm = (to_lower_ascii(s.norm.type) == "gemmarmsnorm");
    const std::string kv_low = to_lower_ascii(s.kv_cache_dtype);
    const bool is_pure3bit   = (kv_low == "pure3bit");
    const bool is_fwht_kv    = (kv_low == "turboquant_fwht" || kv_low == "fwht_int4");

    // Prologue
    plan.prologue_ops.push_back(make_op(
        -1, "embedding_lookup", "TPC", {"embedding_lookup_bf16"},
        std::string("vocab=") + std::to_string(s.vocab_size) +
        ",H=" + std::to_string(s.hidden_size) +
        (is_gemma_norm ? ",gemma_scale=true" : "")));

    // Per-Layer Graph Compilation from `layer_schedule`
    plan.layers.reserve(s.num_hidden_layers);
    for (uint32_t L = 0u; L < s.num_hidden_layers; ++L) {
        PlannedLayer lp{};
        lp.layer_id = L;
        lp.residual_kind = is_lowrank_hc ? "LowRankHC" : (is_mhc ? "mHC" : "Std");
        lp.has_engram_fuse = s.engram.enabled && s.is_engram_layer(L);

        // Check Engram L-lead prefetch scheduling
        if (s.engram.enabled) {
            const uint32_t target = L + s.engram.prefetch_overlap_layers;
            if (target < s.num_hidden_layers && s.is_engram_layer(target)) {
                lp.has_engram_prefetch = true;
                lp.ops.push_back(make_op(
                    static_cast<int32_t>(L), "engram_pdma_lead_prefetch", "PDMA_TX0", {},
                    "target_layer=" + std::to_string(target) + ",host_ram_only=true"));
            }
        }

        // Pre-mixer residual/norm
        if (is_lowrank_hc) {
            lp.ops.push_back(make_op(
                static_cast<int32_t>(L), "hc_pre_attn_mix_norm", "TPC",
                {"qwen4_hc_ops_bf16", "qwen4_hc_pre_fused_bf16"},
                "hc_mult=" + std::to_string(s.residual.hc_mult) +
                ",hc_lowrank=" + std::to_string(s.residual.hc_lowrank)));
        } else if (is_mhc) {
            lp.ops.push_back(make_op(
                static_cast<int32_t>(L), "mhc_pre_attn_collapse_norm", "TPC",
                {"mhc_sinkhorn_f32", "mhc_ms_bf16", "mhc_collapse_bf16", "rms_norm_bf16"},
                "hc_mult=" + std::to_string(s.residual.hc_mult) +
                ",sinkhorn_iters=" + std::to_string(s.residual.hc_sinkhorn_iters)));
        } else {
            lp.ops.push_back(make_op(
                static_cast<int32_t>(L), "pre_mixer_norm", "TPC", {"rms_norm_bf16"},
                "type=" + s.norm.type + (is_gemma_norm ? ",plus_one=true" : "")));
        }

        // Token Mixer
        if (s.is_recurrent_layer(L)) {
            const std::string rkind = s.recurrent.kind;
            const std::string rlow  = to_lower_ascii(rkind);
            lp.mixer_kind = rkind;
            if (rlow == "kda") {
                lp.ops.push_back(make_op(
                    static_cast<int32_t>(L), "kda_qkv_fg_b_proj", "MME", {},
                    "heads=" + std::to_string(s.recurrent.num_heads) + ",head_dim=" + std::to_string(s.recurrent.head_dim)));
                lp.ops.push_back(make_op(
                    static_cast<int32_t>(L), "kda_short_conv_and_recurrence", "TPC",
                    {"causal_conv1d_bf16", "kda_recurrent", "kda_prefill_causal_bf16",
                     "banz_wy_prefill_ops_bf16", "glm53_mhc_kda_fused_bf16"},
                    "conv_k=" + std::to_string(s.recurrent.short_conv_kernel_size) + ",state=" + s.recurrent.state_dtype));
                lp.ops.push_back(make_op(
                    static_cast<int32_t>(L), "kda_out_proj", "MME", {}, "row_parallel"));
            } else if (rlow == "gdn") {
                lp.ops.push_back(make_op(
                    static_cast<int32_t>(L), "gdn_in_proj_qkvzab", "MME", {},
                    "v_heads=" + std::to_string(s.recurrent.num_heads) + ",k_heads=" +
                    std::to_string(s.recurrent.num_key_heads > 0u ? s.recurrent.num_key_heads : s.recurrent.num_heads)));
                lp.ops.push_back(make_op(
                    static_cast<int32_t>(L), "gdn_short_conv_and_recurrence", "TPC",
                    {"causal_conv1d_bf16", "gdn_recurrent", "gdn_diag_inv16_bf16",
                     "banz_wy_prefill_ops_bf16", "banz_qwen4_gdn_mega_bf16"},
                    "conv_k=" + std::to_string(s.recurrent.short_conv_kernel_size) + ",state=" + s.recurrent.state_dtype));
                lp.ops.push_back(make_op(
                    static_cast<int32_t>(L), "gdn_out_proj", "MME", {}, "row_parallel"));
            } else if (rlow == "lightning") {
                lp.ops.push_back(make_op(
                    static_cast<int32_t>(L), "lightning_qkv_proj", "MME", {},
                    "heads=" + std::to_string(s.recurrent.num_heads) + ",head_dim=" + std::to_string(s.recurrent.head_dim)));
                if (s.norm.qk_norm) {
                    lp.has_qk_norm = true;
                    lp.ops.push_back(make_op(
                        static_cast<int32_t>(L), "lightning_qk_norm", "TPC", {"rms_norm_bf16"}, "per_head"));
                }
                lp.ops.push_back(make_op(
                    static_cast<int32_t>(L), "lightning_static_slope_recurrence", "TPC",
                    {"banz_lightning_attn_bf16"},
                    "elf80=true,mode0_decode_mode1_chunked,slopes=" +
                    (s.recurrent.slope_schedule.empty() ? std::string("alibi") : s.recurrent.slope_schedule)));
                lp.ops.push_back(make_op(
                    static_cast<int32_t>(L), "lightning_out_proj", "MME", {}, "row_parallel"));
            } else {
                lp.ops.push_back(make_op(
                    static_cast<int32_t>(L), "recurrent_generic", "TPC",
                    {"causal_conv1d_bf16", "kda_recurrent"}, "kind=" + rkind));
            }
        } else {
            // Attention Layer (GQA / SWA / MLA / MLA+DSA / SparseGQA)
            const bool is_mla     = s.attention.is_mla();
            const bool is_sliding = s.is_sliding_layer(L) || (s.attention.kind == "Sliding");
            const bool is_sparse  = s.is_sparse_layer(L) && s.attention.sparse_indexer_enabled;
            const bool has_rope   = s.attention.rope_enabled && !s.attention.mla_use_nope;

            lp.has_qk_norm    = s.norm.qk_norm;
            lp.has_rope       = has_rope;
            lp.sliding_window = is_sliding ? s.attention.sliding_window_size : 0u;
            lp.has_softcap    = (s.attention.attn_logit_softcap > 0.0);
            lp.softcap_flags  = lp.has_softcap ? kAttnSoftcapFlagBit17 : 0u;

            if (is_mla && is_sparse)      lp.mixer_kind = "MLA_DSA";
            else if (is_mla)              lp.mixer_kind = "MLA";
            else if (is_sparse)           lp.mixer_kind = "SparseGQA";
            else if (is_sliding)          lp.mixer_kind = "SWA";
            else                          lp.mixer_kind = "GQA";

            if (is_mla) {
                lp.ops.push_back(make_op(
                    static_cast<int32_t>(L), "mla_qkv_lora_proj", "MME", {},
                    "q_lora=" + std::to_string(s.attention.q_lora_rank) +
                    ",kv_lora=" + std::to_string(s.attention.kv_lora_rank)));
                lp.ops.push_back(make_op(
                    static_cast<int32_t>(L), "mla_latent_norm", "TPC", {"rms_norm_bf16"},
                    has_rope ? "rope=true" : "nope=true"));
            } else {
                lp.ops.push_back(make_op(
                    static_cast<int32_t>(L), "attn_qkv_proj", "MME", {},
                    "hq=" + std::to_string(s.attention.num_attention_heads) +
                    ",hkv=" + std::to_string(s.attention.num_key_value_heads) +
                    ",hd=" + std::to_string(s.attention.head_dim)));
            }

            if (s.norm.qk_norm) {
                lp.ops.push_back(make_op(
                    static_cast<int32_t>(L), "attn_qk_norm", "TPC", {"rms_norm_bf16"},
                    "qk_norm_type=" + s.norm.qk_norm_type));
            }
            if (has_rope) {
                lp.ops.push_back(make_op(
                    static_cast<int32_t>(L), "attn_rope", "TPC",
                    {"rope_neox_head_bf16", "rope_tail_bf16"},
                    "theta=" + fmt_f64(s.attention.rope_theta, 1) +
                    ",rotary_dim=" + std::to_string(s.attention.rotary_dim)));
            }

            if (is_sparse) {
                std::vector<std::string> idx_kernels = {"indexer_score_bf16", "dsa_kpool_topk_bf16"};
                if (to_lower_ascii(s.attention.indexer_k_norm_type) == "layernorm" ||
                    s.attention.sparse_indexer_kind == "qsa_3tensor_index_qk_proj") {
                    idx_kernels.push_back("layer_norm_bf16");
                }
                if (s.attention.indexer_kpool_compress && s.attention.sparse_indexer_kind == "dsa_lightning") {
                    idx_kernels.push_back("dsa_kpool_softmax_bf16");
                }
                if (is_mla) {
                    idx_kernels.push_back("banz_mme_dsa_softmax_bf16");
                }
                lp.ops.push_back(make_op(
                    static_cast<int32_t>(L), "sparse_dsa_indexer", "TPC", std::move(idx_kernels),
                    "kind=" + s.attention.sparse_indexer_kind +
                    ",topk=" + std::to_string(s.attention.indexer_topk_tokens)));
            }

            // KV Cache + Attention Execution
            std::vector<std::string> attn_kernels;
            if (is_pure3bit) {
                attn_kernels.push_back("banz_kv_pure3bit_bf16");
            } else {
                attn_kernels.push_back("banz_int4_kv_quant_bf16");
                attn_kernels.push_back("banz_int4_kv_dequant_bf16");
            }
            if (is_fwht_kv) {
                attn_kernels.push_back("turboquant_fwht_bf16");
            }
            attn_kernels.push_back("mla_dsa_attn_decode_bf16");
            attn_kernels.push_back("banz_splitkv_int4_attn_bf16");
            attn_kernels.push_back("banz_mme_prefill_flash_bf16");
            attn_kernels.push_back("attn_online_finalize_bf16");

            std::string attn_detail = "mode=" + lp.mixer_kind + ",kv=" + s.kv_cache_dtype;
            if (lp.sliding_window > 0u) {
                attn_detail += ",swa_window=" + std::to_string(lp.sliding_window) + ",win_lo=max(0,pos-W+1)";
            }
            if (lp.has_softcap) {
                attn_detail += ",softcap=" + fmt_f64(s.attention.attn_logit_softcap, 2) + ",flags_bit17=0x20000";
            }
            lp.ops.push_back(make_op(
                static_cast<int32_t>(L), "paged_attention_prefill_decode", "TPC",
                std::move(attn_kernels), std::move(attn_detail)));

            if (s.attention.attention_output_gate) {
                lp.ops.push_back(make_op(
                    static_cast<int32_t>(L), "attn_output_gate", "TPC", {"sigmoid_mul_bf16"},
                    "gate=" + (s.attention.output_gate_type.empty() ? std::string("sigmoid") : s.attention.output_gate_type)));
            }
            lp.ops.push_back(make_op(
                static_cast<int32_t>(L), "attn_o_proj", "MME", {}, "row_parallel"));
        }

        // TP Collective after mixer
        if (tp > 1u) {
            lp.ops.push_back(make_op(
                static_cast<int32_t>(L), "mixer_tp_allreduce", "FAST_AR_SHM",
                {"banz_roce_reduce_bf16"},
                "tp=" + std::to_string(tp) + ",fast_ar_shm_or_roce"));
        }

        // Engram Gate Fuse (0 bytes HBM table)
        if (lp.has_engram_fuse) {
            std::vector<std::string> ek = {s.engram.fuse_kernel};
            if (s.engram.ple_conv_kernel_size > 0u) {
                ek.push_back("qwen4_ple_gate_bf16");
                ek.push_back("qwen4_ple_conv1d_d3_bf16");
            }
            lp.ops.push_back(make_op(
                static_cast<int32_t>(L), "engram_gate_fuse", "TPC", std::move(ek),
                "max_ngram=" + std::to_string(s.engram.max_ngram) + ",host_table=" + s.engram.host_table_file));
        }

        // Post-Mixer Residual + Pre-FFN Norm
        if (is_lowrank_hc) {
            lp.ops.push_back(make_op(
                static_cast<int32_t>(L), "hc_post_mixer_and_pre_ffn_norm", "TPC",
                {"qwen4_hc_post_norm_fused_bf16"}, "hc_lowrank=" + std::to_string(s.residual.hc_lowrank)));
        } else if (is_mhc) {
            lp.ops.push_back(make_op(
                static_cast<int32_t>(L), "mhc_post_mixer_and_pre_ffn_norm", "TPC",
                {"mhc_ms_post_bf16", "mhc_sinkhorn_f32", "mhc_collapse_bf16", "rms_norm_bf16"},
                "hc_mult=" + std::to_string(s.residual.hc_mult)));
        } else {
            lp.ops.push_back(make_op(
                static_cast<int32_t>(L), "residual_add_pre_ffn_norm", "TPC",
                {"residual_add_rms_norm_bf16"}, "type=" + s.norm.type));
        }

        // FFN (Dense vs Sparse MoE vs LatentMoE)
        if (s.is_moe_layer(L) && s.ffn.moe.enabled) {
            lp.ffn_kind     = (s.ffn.moe.moe_latent_size > 0u) ? "LatentMoE" : "MoE";
            lp.prefill_topk = s.ffn.moe.prefill_num_experts_per_tok;
            lp.decode_topk  = s.ffn.moe.decode_num_experts_per_tok;

            lp.ops.push_back(make_op(
                static_cast<int32_t>(L), "moe_router_topk", "TPC", {"moe_router_topk_bf16"},
                "experts=" + std::to_string(s.ffn.moe.n_routed_experts) +
                ",scoring=" + s.ffn.moe.scoring_func +
                ",prefill_topk=" + std::to_string(lp.prefill_topk) +
                ",decode_topk=" + std::to_string(lp.decode_topk) +
                (lp.prefill_topk != lp.decode_topk ? ",asymmetric_topk=true" : "") +
                (s.ffn.moe.n_group > 1u ? (",n_group=" + std::to_string(s.ffn.moe.n_group) + ",topk_group=" + std::to_string(s.ffn.moe.topk_group)) : "")));

            if (s.ffn.moe.moe_latent_size > 0u) {
                lp.ops.push_back(make_op(
                    static_cast<int32_t>(L), "moe_latent_down_proj", "MME", {},
                    "latent_size=" + std::to_string(s.ffn.moe.moe_latent_size)));
            }

            std::vector<std::string> moe_kernels = {"banz_moe_mme_ops_bf16", "swiglu_bf16"};
            const std::string ew_low = to_lower_ascii(s.ffn.moe.expert_weight_dtype);
            if (ew_low.find("fp4") != std::string::npos || ew_low.find("mxfp4") != std::string::npos) {
                moe_kernels.push_back("banz_mxfp4_weight_unpack_sram");
                moe_kernels.push_back("fp4_to_fp8_unpack_sram");
            } else if (ew_low.find("f8") != std::string::npos || ew_low.find("fp8") != std::string::npos) {
                moe_kernels.push_back("banz_prmoe_f8mac_fast");
                moe_kernels.push_back("banz_prmoe_f8mac_gu_swiglu_fp8");
                moe_kernels.push_back("banz_swiglu_f8quant_bf16");
                moe_kernels.push_back("fp8_dequant_bf16");
            } else {
                moe_kernels.push_back("per_route_moe_fp8_bf16");
            }
            lp.ops.push_back(make_op(
                static_cast<int32_t>(L), "moe_routed_experts_ffn", "MME", std::move(moe_kernels),
                "w_dtype=" + s.ffn.moe.expert_weight_dtype +
                ",inter=" + std::to_string(s.ffn.moe.moe_intermediate_size) +
                (s.ffn.swiglu_limit > 0.0 ? (",swiglu_limit=" + fmt_f64(s.ffn.swiglu_limit, 2)) : "")));

            if (s.ffn.moe.moe_latent_size > 0u) {
                lp.ops.push_back(make_op(
                    static_cast<int32_t>(L), "moe_latent_up_proj", "MME", {},
                    "latent_size=" + std::to_string(s.ffn.moe.moe_latent_size)));
            }

            if (s.ffn.moe.n_shared_experts > 0u) {
                std::vector<std::string> sh_k = {"swiglu_bf16"};
                if (s.ffn.moe.shared_expert_gate) sh_k.push_back("sigmoid_mul_bf16");
                lp.ops.push_back(make_op(
                    static_cast<int32_t>(L), "moe_shared_experts_ffn", "MME", std::move(sh_k),
                    "n_shared=" + std::to_string(s.ffn.moe.n_shared_experts) +
                    ",shared_inter=" + std::to_string(s.ffn.moe.shared_intermediate_size)));
            }
        } else {
            lp.ffn_kind = "Dense";
            lp.ops.push_back(make_op(
                static_cast<int32_t>(L), "ffn_dense_gate_up_act", "MME", {"swiglu_bf16"},
                "inter=" + std::to_string(s.ffn.dense_intermediate_size) +
                ",act=" + s.ffn.activation +
                (s.ffn.swiglu_limit > 0.0 ? (",clamped_limit=" + fmt_f64(s.ffn.swiglu_limit, 2)) : ",clamped=false")));
            lp.ops.push_back(make_op(
                static_cast<int32_t>(L), "ffn_dense_down_proj", "MME", {}, "row_parallel"));
        }

        if (tp > 1u) {
            lp.ops.push_back(make_op(
                static_cast<int32_t>(L), "ffn_tp_allreduce", "FAST_AR_SHM",
                {"banz_roce_reduce_bf16"}, "tp=" + std::to_string(tp)));
        }

        if (is_lowrank_hc) {
            lp.ops.push_back(make_op(
                static_cast<int32_t>(L), "hc_post_ffn_inject", "TPC", {"qwen4_hc_ops_bf16"}, "hc_mult=4"));
        } else if (is_mhc) {
            lp.ops.push_back(make_op(
                static_cast<int32_t>(L), "mhc_post_ffn_inject", "TPC", {"mhc_ms_post_bf16"}, "hc_mult=4"));
        }

        plan.layers.push_back(std::move(lp));
    }

    // Epilogue: Final Norm, LM Head (with optional Final Softcap bit 17), Sampler & Drafter
    if (is_lowrank_hc) {
        plan.epilogue_ops.push_back(make_op(
            -2, "final_hc_collapse_norm", "TPC", {"qwen4_hc_ops_bf16", "rms_norm_bf16"}, "lowrank_mixer"));
    } else if (is_mhc) {
        plan.epilogue_ops.push_back(make_op(
            -2, "final_mhc_collapse_norm", "TPC", {"mhc_collapse_bf16", "rms_norm_bf16"}, "hc_mult=4"));
    } else {
        plan.epilogue_ops.push_back(make_op(
            -2, "final_norm", "TPC", {"rms_norm_bf16"}, "type=" + s.norm.type));
    }

    plan.epilogue_ops.push_back(make_op(
        -2, "lm_head_proj", "MME", {},
        "vocab_local=" + std::to_string(div_ceil_u32(s.vocab_size, tp)) +
        (s.final_logit_softcap > 0.0
             ? (",final_softcap=" + fmt_f64(s.final_logit_softcap, 2) + ",flags_bit17=0x20000")
             : "")));

    if (s.speculation.decode_loop_kind == "BlockDiffusion") {
        plan.epilogue_ops.push_back(make_op(
            -2, "diffusion_block_unmask", "TPC", {"diffusion_unmask_step"},
            "block_size=" + std::to_string(s.speculation.block_diffusion_size)));
    } else {
        plan.epilogue_ops.push_back(make_op(
            -2, "sampler_and_penalties", "TPC",
            {"apply_vocab_bitmask", "batched_sampler_penalty_bf16", "argmax_finish_i32", "vocab_seen_bitset_update"},
            "greedy_or_sampled"));

        const std::string& dm = plan.hbm.active_drafter;
        if (dm == "dflash2") {
            plan.epilogue_ops.push_back(make_op(
                -2, "spec_drafter_dflash2", "TPC",
                {"banz_df2_draft_fused_bf16", "dflash2_conv_bf16", "dflash2_selector_bf16", "mtp_verify_advance_bf16"},
                "draft_block_size=" + std::to_string(plan.hbm.draft_block_size)));
        } else if (dm == "dspine2" || dm == "dspine") {
            plan.epilogue_ops.push_back(make_op(
                -2, "spec_drafter_dspine2", "TPC",
                {"dspine2_ops_bf16", "dflash2_conv_bf16", "mtp_verify_advance_bf16"},
                "draft_block_size=" + std::to_string(plan.hbm.draft_block_size)));
        } else if (dm == "mtp") {
            plan.epilogue_ops.push_back(make_op(
                -2, "spec_drafter_native_mtp", "TPC",
                {"mtp_verify_advance_bf16"},
                "native_mtp_layers=" + std::to_string(s.speculation.native_mtp_layers) +
                ",draft_block_size=" + std::to_string(plan.hbm.draft_block_size)));
        }
    }

    // Deduplicated Required TPC ELF list
    std::set<std::string> elf_set;
    auto collect_ops = [&](const std::vector<PlannedOp>& ops) {
        for (const auto& op : ops) {
            for (const auto& k : op.kernels) {
                if (!k.empty()) elf_set.insert(k);
            }
        }
    };
    collect_ops(plan.prologue_ops);
    for (const auto& lp : plan.layers) collect_ops(lp.ops);
    collect_ops(plan.epilogue_ops);
    plan.required_elfs.assign(elf_set.begin(), elf_set.end());
}

// ============================================================================
// Step 2: Real TPC ELF Resolver & Validator (--tpc-dir)
// ============================================================================

static void validate_tpc_elfs(ExecutionPlan& plan) {
    auto& ev = plan.elf_validation;
    ev.tpc_dir        = plan.cfg.tpc_dir;
    ev.required_count = plan.required_elfs.size();
    ev.passed_count   = 0u;
    ev.entries.clear();
    ev.failed_names.clear();

    if (plan.cfg.tpc_dir.empty()) {
        ev.checked    = false;
        ev.all_passed = true; // not requested
        return;
    }

    ev.checked = true;
    for (const auto& kname : plan.required_elfs) {
        ElfCheckEntry e{};
        e.name = kname;
        e.path = (fs::path(plan.cfg.tpc_dir) / (kname + ".o")).string();

        if (!fs::exists(e.path)) {
            e.exists = false;
            e.passed = false;
            e.error  = "ELF file not found";
            ev.failed_names.push_back(kname);
            ev.entries.push_back(std::move(e));
            continue;
        }

        auto img_opt = ge::load_tpc_elf_text(e.path, kname, /*reject_rodata=*/false);
        if (!img_opt.has_value()) {
            e.exists = true;
            e.passed = false;
            e.error  = "ge::load_tpc_elf_text failed to parse ELF";
            ev.failed_names.push_back(kname);
            ev.entries.push_back(std::move(e));
            continue;
        }

        const auto& img = *img_opt;
        e.exists       = true;
        e.has_metadata = img.has_metadata;
        e.text_bytes   = img.raw_size;
        e.padded_bytes = static_cast<uint32_t>(img.text_bytes.size());
        e.rodata_bytes = img.rodata_size;
        e.meta4        = img.special_function_used;

        std::vector<std::string> errs;
        if (!e.has_metadata) {
            errs.push_back("missing .tpc_metadata section");
        }
        if (e.meta4 != 0x00u) {
            errs.push_back("meta4=0x" + std::to_string(e.meta4) + " != 0x00 (small_vlm)");
        }
        if (e.rodata_bytes != 0u) {
            errs.push_back("rodata=" + std::to_string(e.rodata_bytes) + " != 0");
        }
        if (e.text_bytes == 0u || e.text_bytes >= kTpcMaxTextBytes) {
            errs.push_back("text=" + std::to_string(e.text_bytes) + " not in (0, 65536)");
        }

        e.passed = errs.empty();
        if (e.passed) {
            ++ev.passed_count;
        } else {
            for (size_t i = 0; i < errs.size(); ++i) {
                if (i > 0) e.error += "; ";
                e.error += errs[i];
            }
            ev.failed_names.push_back(kname);
        }
        ev.entries.push_back(std::move(e));
    }

    ev.all_passed = (ev.passed_count == ev.required_count);
    if (!ev.all_passed) {
        plan.failures.push_back("TPC ELF validation failed for " +
                                std::to_string(ev.failed_names.size()) + " kernel(s)");
    }
}

// ============================================================================
// Step 3: Real BNZW v2 TOC Binder & Zero-Download Synthetic Plan
// ============================================================================

static void bind_pack_or_synthetic(ExecutionPlan& plan) {
    const UnifiedModelSpec& s = plan.spec;
    auto& pk = plan.pack;
    pk = PackBindingSummary{};
    pk.engram_host_table_required = s.engram.enabled;

    const bool is_mhc        = (to_lower_ascii(s.residual.kind) == "mhc" && s.residual.hc_mult > 1u);
    const bool is_lowrank_hc = (is_mhc && s.residual.hc_lowrank > 0u);

    // Helper: compute expected synthetic tensor count & slots for any architecture
    auto count_synthetic_tensors = [&]() -> size_t {
        size_t total = 1u; // embed_tokens
        if (!s.tie_word_embeddings) ++total; // lm_head
        total += is_lowrank_hc ? 3u : 1u;    // final norm / hc mixer
        for (uint32_t L = 0u; L < s.num_hidden_layers; ++L) {
            total += is_lowrank_hc ? 8u : (is_mhc ? 8u : 2u); // norms + hc
            if (s.is_recurrent_layer(L)) {
                const std::string rl = to_lower_ascii(s.recurrent.kind);
                if (rl == "kda") total += 15u;
                else if (rl == "gdn") total += 9u;
                else if (rl == "lightning") total += (s.norm.qk_norm ? 7u : 5u);
                else total += 6u;
            } else {
                if (s.attention.is_mla()) total += 7u;
                else total += (s.norm.qk_norm ? 6u : 4u);
                if (s.is_sparse_layer(L) && s.attention.sparse_indexer_enabled) {
                    total += (s.attention.sparse_indexer_kind == "qsa_3tensor_index_qk_proj") ? 3u : 7u;
                }
            }
            if (s.engram.enabled && s.is_engram_layer(L)) total += 6u;
            if (s.is_moe_layer(L) && s.ffn.moe.enabled) {
                total += 1u; // router gate
                if (s.ffn.moe.use_routing_bias) ++total;
                if (s.ffn.moe.moe_latent_size > 0u) total += 2u;
                if (s.ffn.moe.n_shared_experts > 0u) total += (s.ffn.moe.shared_expert_gate ? 4u : 3u);
                total += static_cast<size_t>(s.ffn.moe.n_routed_experts) * 3u;
            } else {
                total += 3u;
            }
        }
        return total;
    };

    if (plan.cfg.pack_dir.empty()) {
        pk.mode                    = "synthetic_zero_download";
        pk.pack_world_size         = plan.tp;
        pk.synthetic_total_tensors = count_synthetic_tensors();
        pk.expected_required_slots = pk.synthetic_total_tensors;
        pk.bound_required_slots    = pk.synthetic_total_tensors;
        pk.binding_pct             = 100.0;
        pk.cpu_verify_ok           = true;
        pk.all_bound               = true;
        pk.detail                  = "Synthetic zero-download weight plan verified (0 bytes downloaded)";
        return;
    }

    pk.mode     = "bnzw_v2_real";
    pk.pack_dir = plan.cfg.pack_dir;

    fs::path pdir(plan.cfg.pack_dir);
    fs::path rank0_path = fs::is_regular_file(pdir) ? pdir : (pdir / "rank0.bnzw");
    if (!fs::exists(rank0_path)) {
        pk.detail = "rank0.bnzw not found in " + plan.cfg.pack_dir;
        plan.failures.push_back(pk.detail);
        return;
    }

    ge::BnzwLoader loader;
    std::string err;
    if (!loader.open(rank0_path.string(), /*sequential_hint=*/true, &err)) {
        pk.detail = "BnzwLoader::open failed: " + err;
        plan.failures.push_back(pk.detail);
        return;
    }

    const auto verify = loader.verify_cpu(/*sample_payload_checksum=*/true);
    pk.bnzw_version       = loader.header().version;
    pk.pack_world_size    = loader.header().world_size;
    pk.cpu_verify_ok      = verify.ok;
    pk.toc_crc32_verified = verify.crc32_verified;
    pk.rank0_data_bytes   = loader.header().data_bytes;
    pk.toc_tensor_count   = loader.manifest().tensors.size();

    if (!verify.ok) {
        pk.detail = "BNZW CPU integrity verification failed: " + verify.summary;
        plan.failures.push_back(pk.detail);
        return;
    }

    // Verify all rank shards exist when pack_dir is a directory
    pk.shards_verified = 1u;
    if (fs::is_directory(pdir) && pk.pack_world_size > 1u) {
        for (uint32_t r = 1u; r < pk.pack_world_size; ++r) {
            fs::path rp = pdir / ("rank" + std::to_string(r) + ".bnzw");
            ge::BnzwLoader rload;
            std::string rerr;
            if (!fs::exists(rp) || !rload.open(rp.string(), false, &rerr)) {
                pk.missing_tensors.push_back("rank" + std::to_string(r) + ".bnzw");
            } else {
                const auto rv = rload.verify_cpu(/*sample_payload_checksum=*/false);
                if (rv.ok && rload.header().rank == r && rload.header().world_size == pk.pack_world_size) {
                    ++pk.shards_verified;
                } else {
                    pk.missing_tensors.push_back("rank" + std::to_string(r) + ".bnzw(corrupt)");
                }
            }
        }
    }

    // Check Engram host-RAM table file if required
    if (pk.engram_host_table_required && fs::is_directory(pdir)) {
        fs::path eng_path = pdir / s.engram.host_table_file;
        pk.engram_host_table_found = fs::exists(eng_path);
        if (!pk.engram_host_table_found) {
            pk.missing_tensors.push_back(s.engram.host_table_file);
        }
    }

    // Build mock-VA weight map from real BNZW v2 TOC
    const auto wmap = loader.build_weight_views(0x0000002000000000ULL);

    // Detect tensor prefix present in TOC
    auto has_pfx = [&](const char* pfx) -> bool {
        const size_t n = std::strlen(pfx);
        for (const auto& kv : wmap.by_name) {
            if (kv.first.size() >= n && std::memcmp(kv.first.data(), pfx, n) == 0) return true;
        }
        return false;
    };
    if (has_pfx("model.language_model."))      pk.detected_prefix = "model.language_model.";
    else if (has_pfx("language_model.model.")) pk.detected_prefix = "language_model.model.";
    else if (has_pfx("model."))                pk.detected_prefix = "model.";
    else                                       pk.detected_prefix = "";

    const std::string& pfx = pk.detected_prefix;
    std::unordered_set<std::string> seen_missing;

    auto require_any = [&](const std::vector<std::string>& cands) -> bool {
        ++pk.expected_required_slots;
        for (const auto& c : cands) {
            if (const auto* tv = wmap.find(c)) {
                ++pk.bound_required_slots;
                if (tv->dtype == ge::BnzwDType::F8_E4M3 || tv->dtype == ge::BnzwDType::F8_E4M3FNUZ) {
                    if (wmap.find(c + "_scale_inv") || wmap.find(c + ".scale_inv")) {
                        ++pk.bound_scale_slots;
                    }
                }
                return true;
            }
        }
        if (!cands.empty() && seen_missing.insert(cands.front()).second) {
            pk.missing_tensors.push_back(cands.front());
        }
        return false;
    };

    // Prologue binding
    require_any({pfx + "embed_tokens.weight", "model.embed_tokens.weight", "embed_tokens.weight"});

    // Per-Layer 100% Tensor Binding over `layer_schedule`
    for (uint32_t L = 0u; L < s.num_hidden_layers; ++L) {
        const std::string lp = pfx + "layers." + std::to_string(L) + ".";

        // Norms & Residual HC/mHC
        if (is_lowrank_hc) {
            for (const char* sub : {"attn_hyper_connection", "mlp_hyper_connection"}) {
                const std::string hp = lp + sub + ".";
                require_any({hp + "hc_norm.weight"});
                require_any({hp + "input_mix_weight_down.weight"});
                require_any({hp + "input_mix_weight_up.weight"});
                require_any({hp + "block_inject_weight.weight"});
            }
        } else {
            require_any({lp + "input_layernorm.weight"});
            require_any({lp + "post_attention_layernorm.weight", lp + "pre_feedforward_layernorm.weight"});
            if (is_mhc) {
                require_any({lp + "hc_attn_base"});
                require_any({lp + "hc_attn_fn"});
                require_any({lp + "hc_attn_scale"});
                require_any({lp + "hc_ffn_base"});
                require_any({lp + "hc_ffn_fn"});
                require_any({lp + "hc_ffn_scale"});
            }
        }

        // Token Mixer
        if (s.is_recurrent_layer(L)) {
            const std::string rl = to_lower_ascii(s.recurrent.kind);
            if (rl == "kda") {
                require_any({lp + "self_attn.q_proj.weight", lp + "linear_attn.q_proj.weight"});
                require_any({lp + "self_attn.k_proj.weight", lp + "linear_attn.k_proj.weight"});
                require_any({lp + "self_attn.v_proj.weight", lp + "linear_attn.v_proj.weight"});
                require_any({lp + "self_attn.o_proj.weight", lp + "linear_attn.o_proj.weight"});
                require_any({lp + "self_attn.b_proj.weight", lp + "linear_attn.b_proj.weight"});
                require_any({lp + "self_attn.f_a_proj.weight", lp + "linear_attn.f_a_proj.weight"});
                require_any({lp + "self_attn.f_b_proj.weight", lp + "linear_attn.f_b_proj.weight"});
                require_any({lp + "self_attn.g_a_proj.weight", lp + "linear_attn.g_a_proj.weight"});
                require_any({lp + "self_attn.g_b_proj.weight", lp + "linear_attn.g_b_proj.weight"});
                require_any({lp + "self_attn.q_conv1d.weight", lp + "linear_attn.q_conv1d.weight"});
                require_any({lp + "self_attn.k_conv1d.weight", lp + "linear_attn.k_conv1d.weight"});
                require_any({lp + "self_attn.v_conv1d.weight", lp + "linear_attn.v_conv1d.weight"});
                require_any({lp + "self_attn.A_log", lp + "linear_attn.A_log"});
                require_any({lp + "self_attn.dt_bias", lp + "linear_attn.dt_bias"});
                require_any({lp + "self_attn.o_norm.weight", lp + "linear_attn.o_norm.weight"});
            } else if (rl == "gdn") {
                require_any({lp + "linear_attn.in_proj_qkv.weight"});
                require_any({lp + "linear_attn.in_proj_z.weight"});
                require_any({lp + "linear_attn.in_proj_a.weight"});
                require_any({lp + "linear_attn.in_proj_b.weight"});
                require_any({lp + "linear_attn.out_proj.weight"});
                require_any({lp + "linear_attn.conv1d.weight"});
                require_any({lp + "linear_attn.A_log"});
                require_any({lp + "linear_attn.dt_bias"});
                require_any({lp + "linear_attn.norm.weight"});
            } else if (rl == "lightning") {
                require_any({lp + "self_attn.q_proj.weight"});
                require_any({lp + "self_attn.k_proj.weight"});
                require_any({lp + "self_attn.v_proj.weight"});
                require_any({lp + "self_attn.o_proj.weight"});
                require_any({lp + "self_attn.slope_rate"});
            }
        } else {
            if (s.attention.is_mla()) {
                if (s.attention.q_lora_rank > 0u) {
                    require_any({lp + "self_attn.q_a_proj.weight"});
                    require_any({lp + "self_attn.q_a_layernorm.weight"});
                    require_any({lp + "self_attn.q_b_proj.weight"});
                }
                require_any({lp + "self_attn.kv_a_proj_with_mqa.weight", lp + "self_attn.kv_a_proj.weight"});
                require_any({lp + "self_attn.kv_a_layernorm.weight"});
                require_any({lp + "self_attn.kv_b_proj.weight"});
                require_any({lp + "self_attn.o_proj.weight"});
            } else {
                if (!wmap.find(lp + "self_attn.qkv_proj.weight")) {
                    require_any({lp + "self_attn.q_proj.weight"});
                    require_any({lp + "self_attn.k_proj.weight"});
                    require_any({lp + "self_attn.v_proj.weight"});
                } else {
                    require_any({lp + "self_attn.qkv_proj.weight"});
                }
                require_any({lp + "self_attn.o_proj.weight"});
                if (s.norm.qk_norm) {
                    require_any({lp + "self_attn.q_norm.weight"});
                    require_any({lp + "self_attn.k_norm.weight"});
                }
            }
            if (s.is_sparse_layer(L) && s.attention.sparse_indexer_enabled) {
                if (s.attention.sparse_indexer_kind == "qsa_3tensor_index_qk_proj") {
                    require_any({lp + "self_attn.indexer.index_qk_proj.weight"});
                    require_any({lp + "self_attn.indexer.q_layernorm.weight"});
                    require_any({lp + "self_attn.indexer.k_layernorm.weight"});
                } else if (s.attention.sparse_indexer_kind == "dsa_lightning") {
                    require_any({lp + "self_attn.indexer.wq_b.weight"});
                    require_any({lp + "self_attn.indexer.wk.weight"});
                    require_any({lp + "self_attn.indexer.weights_proj.weight"});
                    require_any({lp + "self_attn.indexer.k_norm.weight"});
                    if (s.attention.indexer_kpool_compress) {
                        require_any({lp + "self_attn.indexer.index_kpool_compress_ape"});
                        require_any({lp + "self_attn.indexer.index_kpool_compress_gate"});
                    }
                }
            }
        }

        // Engram / PLE on-device projections
        if (s.engram.enabled && s.is_engram_layer(L)) {
            require_any({lp + "ple.key_proj.weight"});
            require_any({lp + "ple.value_proj.weight"});
            if (s.engram.ple_conv_kernel_size > 0u) {
                require_any({lp + "ple.conv1d.weight"});
                require_any({lp + "ple.norm_conv.weight"});
                require_any({lp + "ple.norm_key.weight"});
                require_any({lp + "ple.norm_query.weight"});
            }
        }

        // FFN
        if (s.is_moe_layer(L) && s.ffn.moe.enabled) {
            require_any({lp + "mlp.gate.weight"});
            if (s.ffn.moe.use_routing_bias) {
                require_any({lp + "mlp.gate.e_score_correction_bias", lp + "mlp.gate.bias"});
            }
            if (s.ffn.moe.moe_latent_size > 0u) {
                require_any({lp + "mlp.latent_down.weight"});
                require_any({lp + "mlp.latent_up.weight"});
            }
            if (s.ffn.moe.n_shared_experts > 0u) {
                require_any({lp + "mlp.shared_experts.gate_proj.weight", lp + "mlp.shared_expert.gate_proj.weight"});
                require_any({lp + "mlp.shared_experts.up_proj.weight", lp + "mlp.shared_expert.up_proj.weight"});
                require_any({lp + "mlp.shared_experts.down_proj.weight", lp + "mlp.shared_expert.down_proj.weight"});
                if (s.ffn.moe.shared_expert_gate) {
                    require_any({lp + "mlp.shared_expert_gate.weight"});
                }
            }
            for (uint32_t e = 0u; e < s.ffn.moe.n_routed_experts; ++e) {
                const std::string ep = lp + "mlp.experts." + std::to_string(e) + ".";
                require_any({ep + "gate_proj.weight", ep + "w1.weight"});
                require_any({ep + "up_proj.weight", ep + "w3.weight"});
                require_any({ep + "down_proj.weight", ep + "w2.weight"});
            }
        } else {
            if (wmap.find(lp + "mlp.gate_up_proj.weight")) {
                require_any({lp + "mlp.gate_up_proj.weight"});
            } else {
                require_any({lp + "mlp.gate_proj.weight"});
                require_any({lp + "mlp.up_proj.weight"});
            }
            require_any({lp + "mlp.down_proj.weight"});
        }
    }

    // Epilogue binding
    if (is_lowrank_hc) {
        require_any({pfx + "hyper_connection_mixer.hc_norm.weight"});
        require_any({pfx + "hyper_connection_mixer.input_mix_weight_down.weight"});
        require_any({pfx + "hyper_connection_mixer.input_mix_weight_up.weight"});
    } else {
        require_any({pfx + "norm.weight", "model.norm.weight", "norm.weight"});
    }
    if (!s.tie_word_embeddings) {
        require_any({"lm_head.weight", pfx + "lm_head.weight"});
    }

    pk.binding_pct = (pk.expected_required_slots > 0u)
                         ? (100.0 * static_cast<double>(pk.bound_required_slots) /
                            static_cast<double>(pk.expected_required_slots))
                         : 100.0;
    pk.all_bound = pk.cpu_verify_ok &&
                   pk.missing_tensors.empty() &&
                   (pk.bound_required_slots == pk.expected_required_slots) &&
                   (pk.shards_verified == pk.pack_world_size);
    if (!pk.all_bound) {
        pk.detail = "BNZW v2 binding incomplete: missing " + std::to_string(pk.missing_tensors.size()) + " item(s)";
        plan.failures.push_back(pk.detail);
    } else {
        pk.detail = "BNZW v2 100% bound (" + std::to_string(pk.bound_required_slots) + "/" +
                    std::to_string(pk.expected_required_slots) + " slots, " +
                    std::to_string(pk.shards_verified) + "/" + std::to_string(pk.pack_world_size) + " shards verified)";
    }
}

// ============================================================================
// Step 4: Real HBM Memory Budget Planner
// ============================================================================

static uint64_t estimate_analytical_weights_per_rank(const UnifiedModelSpec& s, uint32_t tp) {
    const double H = static_cast<double>(s.hidden_size);
    const double V = static_cast<double>(s.vocab_size);
    const double dense_bpe = (to_lower_ascii(s.hf_quantization).find("fp8") != std::string::npos) ? 1.03125 : 2.0;
    const double moe_bpe   = weight_bytes_per_elem(s.ffn.moe.expert_weight_dtype);

    double total = V * H * 2.0; // replicated embed_tokens BF16
    if (!s.tie_word_embeddings) total += (V / tp) * H * 2.0; // column-parallel lm_head

    for (uint32_t L = 0u; L < s.num_hidden_layers; ++L) {
        if (s.is_recurrent_layer(L)) {
            const double rh = static_cast<double>(s.recurrent.num_heads);
            const double rd = static_cast<double>(s.recurrent.head_dim);
            const double d  = rh * rd;
            total += (4.0 * H * d / tp) * 2.0;
        } else if (s.attention.is_mla()) {
            const double hq  = static_cast<double>(s.attention.num_attention_heads);
            const double ql  = static_cast<double>(s.attention.q_lora_rank);
            const double kvl = static_cast<double>(s.attention.kv_lora_rank);
            const double qkn = static_cast<double>(s.attention.qk_nope_head_dim);
            const double qkr = static_cast<double>(s.attention.qk_rope_head_dim);
            const double vd  = static_cast<double>(s.attention.v_head_dim);
            total += (H * ql + H * (kvl + qkr)) * dense_bpe;
            total += ((ql * hq * (qkn + qkr) + kvl * hq * (qkn + vd) + hq * vd * H) / tp) * dense_bpe;
        } else {
            const double hq  = static_cast<double>(s.attention.num_attention_heads);
            const double hkv = static_cast<double>(s.attention.num_key_value_heads);
            const double hd  = static_cast<double>(s.attention.head_dim);
            total += ((2.0 * H * hq * hd + 2.0 * H * hkv * hd) / tp) * dense_bpe;
        }

        if (s.is_moe_layer(L) && s.ffn.moe.enabled) {
            const double eh = (s.ffn.moe.moe_latent_size > 0u) ? static_cast<double>(s.ffn.moe.moe_latent_size) : H;
            const double mi = static_cast<double>(s.ffn.moe.moe_intermediate_size);
            const double ne = static_cast<double>(s.ffn.moe.n_routed_experts);
            total += (3.0 * ne * eh * mi / tp) * moe_bpe;
            if (s.ffn.moe.moe_latent_size > 0u) {
                total += 2.0 * H * eh * dense_bpe;
            }
            if (s.ffn.moe.n_shared_experts > 0u) {
                const double si = static_cast<double>(s.ffn.moe.shared_intermediate_size);
                total += (3.0 * s.ffn.moe.n_shared_experts * H * si / tp) * dense_bpe;
            }
        } else {
            const double di = static_cast<double>(s.ffn.dense_intermediate_size);
            total += (3.0 * H * di / tp) * dense_bpe;
        }
    }
    return align_up_u64(static_cast<uint64_t>(total), 256ULL);
}

static void plan_hbm_budget(ExecutionPlan& plan) {
    const UnifiedModelSpec& s = plan.spec;
    auto& h = plan.hbm;
    h.tp = plan.tp;
    h.dp = plan.dp;
    h.total_cards = plan.tp * plan.dp;
    h.per_rank_capacity_bytes = kGaudi2RankHbmBytes;
    h.cluster_hbm_bytes       = static_cast<uint64_t>(h.total_cards) * kGaudi2RankHbmBytes;
    h.safety_headroom_min_bytes = kMinSafetyHeadroom;
    h.max_seqs        = std::max(1u, plan.cfg.max_seqs);
    h.planned_ctx_len = std::max(128u, plan.cfg.context_len);

    // Drafter & exact CoW spec slot sizing
    h.active_drafter = !plan.cfg.drafter_override.empty()
                           ? plan.cfg.drafter_override
                           : s.speculation.active_drafter;
    if (h.active_drafter.empty()) h.active_drafter = "off";
    UnifiedSpeculationSpec tmp_sp = s.speculation;
    tmp_sp.active_drafter = h.active_drafter;
    h.draft_block_size  = tmp_sp.resolved_draft_block_size();
    h.cow_slots_per_seq = h.draft_block_size; // Sized to exact draft_block_size!

    // 1) Weights per rank
    h.param_analytical_bytes = estimate_analytical_weights_per_rank(s, plan.tp);
    if (plan.pack.mode == "bnzw_v2_real" && plan.pack.rank0_data_bytes > 0ULL) {
        h.weight_sizing_source = "bnzw_pack";
        h.weights_bytes        = align_up_u64(plan.pack.rank0_data_bytes, 256ULL);
    } else if (s.preset_weight_total_bytes > 0ULL) {
        h.weight_sizing_source = "preset_scale";
        h.weights_bytes        = align_up_u64(s.preset_weight_total_bytes / plan.tp, 256ULL);
    } else {
        h.weight_sizing_source = "analytical";
        h.weights_bytes        = h.param_analytical_bytes;
    }

    // 2) Recurrent State Slots & CoW Spec Slots
    const uint32_t n_rec_layers = static_cast<uint32_t>(s.layer_schedule.recurrent_layers.size());
    if (s.recurrent.enabled && n_rec_layers > 0u) {
        const uint32_t v_heads_local = std::max(1u, div_ceil_u32(s.recurrent.num_heads, plan.tp));
        const uint32_t k_dim         = std::max(16u, s.recurrent.head_dim);
        const uint32_t v_dim         = (s.recurrent.value_head_dim > 0u) ? s.recurrent.value_head_dim : k_dim;
        const uint64_t state_bpe     = (to_lower_ascii(s.recurrent.state_dtype) == "bf16") ? 2ULL : 4ULL;
        const uint64_t mat_bytes     = static_cast<uint64_t>(v_heads_local) * k_dim * v_dim * state_bpe;
        const uint64_t conv_bytes    = (to_lower_ascii(s.recurrent.kind) == "lightning")
                                           ? 0ULL
                                           : (static_cast<uint64_t>(v_heads_local) * k_dim *
                                              s.recurrent.short_conv_kernel_size * 2ULL * 3ULL);
        const uint64_t per_slot = align_up_u64(mat_bytes + conv_bytes, 256ULL);
        h.recurrent_state_bytes = align_up_u64(
            static_cast<uint64_t>(n_rec_layers) * h.max_seqs * h.cow_slots_per_seq * per_slot, 256ULL);
    }

    // 3) DSA Sparse Indexer Arena
    const uint32_t n_sparse_layers = static_cast<uint32_t>(s.layer_schedule.sparse_attention_layers.size());
    if (s.attention.sparse_indexer_enabled && n_sparse_layers > 0u) {
        const uint32_t idx_kv_h = (s.attention.indexer_num_kv_heads > 0u)
                                      ? s.attention.indexer_num_kv_heads
                                      : 1u;
        const uint32_t kpool = std::max(1u, s.attention.indexer_kpool);
        const uint64_t pool_tokens = static_cast<uint64_t>(h.max_seqs) * div_ceil_u32(h.planned_ctx_len, kpool);
        const uint64_t k_idx_bytes = static_cast<uint64_t>(n_sparse_layers) * pool_tokens *
                                     idx_kv_h * s.attention.indexer_head_dim * 2ULL;
        const uint64_t score_ws    = static_cast<uint64_t>(plan.cfg.decode_batch_rows) *
                                     h.planned_ctx_len * sizeof(float);
        h.dsa_arena_bytes = align_up_u64(k_idx_bytes + score_ws, 256ULL);
    }

    // 4) Activations & Workspaces
    const uint32_t hc_mult   = std::max(1u, s.residual.hc_mult);
    const uint32_t peak_rows = std::max(plan.cfg.decode_batch_rows, plan.cfg.prefill_chunk_rows);
    const uint64_t act_h     = static_cast<uint64_t>(peak_rows) * s.hidden_size * 2ULL * (hc_mult + 4ULL);
    const uint64_t logits_b  = static_cast<uint64_t>(plan.cfg.decode_batch_rows) *
                               div_ceil_u32(s.vocab_size, plan.tp) * 2ULL;
    h.activations_bytes = align_up_u64(act_h + logits_b, 256ULL);
    h.workspaces_bytes  = kWorkspaceFixedBytes;

    // 5) Engram Host-RAM Table (0 bytes HBM!)
    if (s.engram.enabled) {
        if (s.engram.total_ngram_rows > 0ULL && s.engram.packed_row_bytes > 0u) {
            h.engram_host_ram_bytes = s.engram.total_ngram_rows * s.engram.packed_row_bytes;
        } else {
            h.engram_host_ram_bytes = static_cast<uint64_t>(std::max<size_t>(1u, s.engram.layers.size())) *
                                      s.engram.num_heads * s.engram.head_dim * s.engram.hash_cols * 4096ULL;
        }
    }

    // 6) Paged KV Cache Sizing & Max Token Capacity
    h.kv_dtype          = s.kv_cache_dtype;
    h.kv_bytes_per_elem = kv_bytes_per_elem(s.kv_cache_dtype);

    double kv_bytes_per_tok = 0.0;
    uint64_t kv_alloc_bytes = 0ULL;
    const uint32_t blk_toks = std::max(1u, s.kv_block_tokens);
    const bool is_mla = s.attention.is_mla();
    const uint32_t hkv_local = std::max(1u, div_ceil_u32(s.attention.num_key_value_heads, plan.tp));
    const double elems_per_tok_layer =
        is_mla ? static_cast<double>(s.attention.kv_lora_rank + (s.attention.mla_use_nope ? 0u : s.attention.qk_rope_head_dim))
               : static_cast<double>(2u * hkv_local * s.attention.head_dim);

    for (uint32_t L : s.layer_schedule.attention_layers) {
        const double layer_bpt = elems_per_tok_layer * h.kv_bytes_per_elem;
        kv_bytes_per_tok += layer_bpt;
        const bool is_swa = s.is_sliding_layer(L) && s.attention.sliding_window_size > 0u;
        const uint32_t eff_ctx = is_swa ? std::min(h.planned_ctx_len, s.attention.sliding_window_size) : h.planned_ctx_len;
        const uint64_t toks_layer = static_cast<uint64_t>(h.max_seqs) * div_ceil_u32(eff_ctx, blk_toks) * blk_toks;
        kv_alloc_bytes += static_cast<uint64_t>(std::ceil(static_cast<double>(toks_layer) * layer_bpt));
    }
    h.kv_bytes_per_tok_per_rank = kv_bytes_per_tok;
    h.kv_bytes_per_block_128    = static_cast<uint64_t>(std::ceil(kv_bytes_per_tok * static_cast<double>(blk_toks)));
    h.kv_cache_bytes            = align_up_u64(kv_alloc_bytes, 256ULL);

    const uint64_t non_kv_bytes = h.weights_bytes + h.recurrent_state_bytes + h.dsa_arena_bytes +
                                  h.activations_bytes + h.workspaces_bytes;
    h.total_allocated_bytes = non_kv_bytes + h.kv_cache_bytes;
    if (h.total_allocated_bytes <= h.per_rank_capacity_bytes) {
        h.free_headroom_bytes = h.per_rank_capacity_bytes - h.total_allocated_bytes;
    } else {
        h.free_headroom_bytes = 0ULL;
    }

    // Compute maximum KV token capacity while preserving >= 2 GiB safety headroom
    if (non_kv_bytes + h.safety_headroom_min_bytes < h.per_rank_capacity_bytes &&
        h.kv_bytes_per_block_128 > 0ULL) {
        const uint64_t avail_for_kv = h.per_rank_capacity_bytes - non_kv_bytes - h.safety_headroom_min_bytes;
        h.max_kv_blocks_per_rank = avail_for_kv / h.kv_bytes_per_block_128;
        h.max_kv_tokens_per_rank = h.max_kv_blocks_per_rank * blk_toks;
        h.max_kv_tokens_cluster  = h.max_kv_tokens_per_rank * plan.dp;
    }

    h.headroom_ok = (h.total_allocated_bytes <= h.per_rank_capacity_bytes) &&
                    (h.free_headroom_bytes >= h.safety_headroom_min_bytes);
    if (!h.headroom_ok) {
        plan.failures.push_back("HBM safety headroom < 2.0 GiB (allocated=" +
                                fmt_f64(bytes_to_gib(h.total_allocated_bytes), 3) +
                                " GiB, free=" + fmt_f64(bytes_to_gib(h.free_headroom_bytes), 3) + " GiB)");
    }
}

// ============================================================================
// Step 5: Real MME Shape Planner (--mme-cache or synthetic)
// ============================================================================

static void plan_mme_shapes(ExecutionPlan& plan) {
    const UnifiedModelSpec& s = plan.spec;
    const uint32_t tp = plan.tp;
    auto& mp = plan.mme;
    mp = MmePlanSummary{};

    ge::MmeDescriptorCache cache;
    if (!plan.cfg.mme_cache_path.empty()) {
        mp.cache_path = plan.cfg.mme_cache_path;
        mp.cache_loaded = cache.load_binary(plan.cfg.mme_cache_path);
        if (mp.cache_loaded) {
            mp.cache_total_entries = cache.size();
        } else {
            plan.failures.push_back("Failed to load MME descriptor cache: " + plan.cfg.mme_cache_path);
        }
    }

    const std::array<uint32_t, 5> decode_ms  = {1u, 8u, 16u, 32u, 64u};
    const std::array<uint32_t, 3> prefill_ms = {128u, 512u, 1024u};

    const ge::MmeDType dense_dt = (to_lower_ascii(s.hf_quantization).find("fp8") != std::string::npos)
                                      ? ge::MmeDType::FP8_143
                                      : ge::MmeDType::BF16;
    const ge::MmeDType moe_dt   = mme_dtype_from_weight(s.ffn.moe.expert_weight_dtype);

    std::set<ge::MmeShapeKey> uniq_keys;
    auto add_shape = [&](const char* phase, const std::string& role, uint32_t m, uint32_t k, uint32_t n,
                         ge::MmeDType dt, uint32_t topk = 1u) {
        if (m == 0u || k == 0u || n == 0u) return;
        PlannedMmeShape ps{};
        ps.phase        = phase;
        ps.role         = role;
        ps.key.m        = m;
        ps.key.k        = k;
        ps.key.n        = n;
        ps.key.dtype    = dt;
        ps.key.trans_a  = 0u;
        ps.key.trans_b  = 1u;
        ps.key.out_dtype = ge::MmeDType::BF16;
        ps.key.batch    = 1u;
        ps.routing_topk = topk;
        ps.in_cache     = mp.cache_loaded && cache.lookup(ps.key).has_value();
        if (ps.in_cache) ++mp.cache_hit_count;
        if (std::strcmp(phase, "prefill") == 0) ++mp.prefill_shape_count;
        else ++mp.decode_shape_count;
        uniq_keys.insert(ps.key);
        mp.shapes.push_back(std::move(ps));
    };

    auto add_both_phases = [&](const std::string& role, uint32_t k, uint32_t n, ge::MmeDType dt) {
        for (uint32_t m : decode_ms)  add_shape("decode", role, m, k, n, dt);
        for (uint32_t m : prefill_ms) add_shape("prefill", role, m, k, n, dt);
    };

    const uint32_t H = s.hidden_size;

    // Attention MME shapes
    if (!s.layer_schedule.attention_layers.empty()) {
        if (s.attention.is_mla()) {
            const uint32_t hq_loc = std::max(1u, div_ceil_u32(s.attention.num_attention_heads, tp));
            if (s.attention.q_lora_rank > 0u) {
                add_both_phases("mla_q_a_proj", H, s.attention.q_lora_rank, dense_dt);
                add_both_phases("mla_q_b_proj", s.attention.q_lora_rank,
                                hq_loc * (s.attention.qk_nope_head_dim + s.attention.qk_rope_head_dim), dense_dt);
            }
            add_both_phases("mla_kv_a_proj", H, s.attention.kv_lora_rank + s.attention.qk_rope_head_dim, dense_dt);
            add_both_phases("mla_kv_b_proj", s.attention.kv_lora_rank,
                            hq_loc * (s.attention.qk_nope_head_dim + s.attention.v_head_dim), ge::MmeDType::BF16);
            add_both_phases("mla_o_proj", hq_loc * s.attention.v_head_dim, H, dense_dt);
        } else {
            const uint32_t hq_loc  = std::max(1u, div_ceil_u32(s.attention.num_attention_heads, tp));
            const uint32_t hkv_loc = std::max(1u, div_ceil_u32(s.attention.num_key_value_heads, tp));
            const uint32_t hd      = s.attention.head_dim;
            add_both_phases("attn_q_proj", H, hq_loc * hd, dense_dt);
            add_both_phases("attn_kv_proj", H, hkv_loc * hd, dense_dt);
            add_both_phases("attn_o_proj", hq_loc * hd, H, dense_dt);
        }
    }

    // Recurrent MME shapes
    if (s.recurrent.enabled && !s.layer_schedule.recurrent_layers.empty()) {
        const uint32_t rh_loc = std::max(1u, div_ceil_u32(s.recurrent.num_heads, tp));
        const uint32_t rd     = s.recurrent.head_dim;
        const std::string rl  = to_lower_ascii(s.recurrent.kind);
        if (rl == "gdn") {
            const uint32_t rkh_loc = std::max(1u, div_ceil_u32(
                s.recurrent.num_key_heads > 0u ? s.recurrent.num_key_heads : s.recurrent.num_heads, tp));
            add_both_phases("gdn_in_proj_qkv", H, (2u * rkh_loc + rh_loc) * rd, ge::MmeDType::BF16);
            add_both_phases("gdn_in_proj_z", H, rh_loc * rd, ge::MmeDType::BF16);
            add_both_phases("gdn_out_proj", rh_loc * rd, H, ge::MmeDType::BF16);
        } else if (rl == "kda") {
            add_both_phases("kda_qkv_proj", H, rh_loc * rd, ge::MmeDType::BF16);
            add_both_phases("kda_o_proj", rh_loc * rd, H, ge::MmeDType::BF16);
        } else if (rl == "lightning") {
            add_both_phases("lightning_qkv_proj", H, rh_loc * rd, ge::MmeDType::BF16);
            add_both_phases("lightning_o_proj", rh_loc * rd, H, ge::MmeDType::BF16);
        }
    }

    // Dense FFN MME shapes
    if (!s.layer_schedule.ffn_dense_layers.empty() && s.ffn.dense_intermediate_size > 0u) {
        const uint32_t di_loc = std::max(1u, div_ceil_u32(s.ffn.dense_intermediate_size, tp));
        add_both_phases("ffn_dense_gate_up", H, 2u * di_loc, dense_dt);
        add_both_phases("ffn_dense_down", di_loc, H, dense_dt);
    }

    // MoE MME shapes (with asymmetric prefill/decode top-k tagging!)
    if (s.ffn.moe.enabled && !s.layer_schedule.ffn_moe_layers.empty()) {
        const uint32_t eh     = (s.ffn.moe.moe_latent_size > 0u) ? s.ffn.moe.moe_latent_size : H;
        const uint32_t mi_loc = std::max(1u, div_ceil_u32(s.ffn.moe.moe_intermediate_size, tp));
        add_both_phases("moe_router", H, s.ffn.moe.n_routed_experts, ge::MmeDType::BF16);
        if (s.ffn.moe.moe_latent_size > 0u) {
            add_both_phases("moe_latent_down", H, eh, ge::MmeDType::BF16);
            add_both_phases("moe_latent_up", eh, H, ge::MmeDType::BF16);
        }
        for (uint32_t m : decode_ms) {
            add_shape("decode", "moe_expert_gate_up_decode", m, eh, 2u * mi_loc, moe_dt,
                      s.ffn.moe.decode_num_experts_per_tok);
            add_shape("decode", "moe_expert_down_decode", m, mi_loc, eh, moe_dt,
                      s.ffn.moe.decode_num_experts_per_tok);
        }
        for (uint32_t m : prefill_ms) {
            add_shape("prefill", "moe_expert_gate_up_prefill", m, eh, 2u * mi_loc, moe_dt,
                      s.ffn.moe.prefill_num_experts_per_tok);
            add_shape("prefill", "moe_expert_down_prefill", m, mi_loc, eh, moe_dt,
                      s.ffn.moe.prefill_num_experts_per_tok);
        }
        if (s.ffn.moe.n_shared_experts > 0u && s.ffn.moe.shared_intermediate_size > 0u) {
            const uint32_t si_loc = std::max(1u, div_ceil_u32(s.ffn.moe.shared_intermediate_size, tp));
            add_both_phases("moe_shared_gate_up", H, 2u * si_loc, dense_dt);
            add_both_phases("moe_shared_down", si_loc, H, dense_dt);
        }
    }

    // LM Head MME shapes
    const uint32_t v_loc = std::max(1u, div_ceil_u32(s.vocab_size, tp));
    for (uint32_t m : decode_ms) {
        add_shape("decode", "lm_head", m, H, v_loc, ge::MmeDType::BF16);
    }

    mp.unique_shape_count = uniq_keys.size();
}

// ============================================================================
// Step 6: Speed Levers Resolution
// ============================================================================

static bool parse_wave16_bool_val(std::string_view raw, bool& out) noexcept {
    const std::string low = to_lower_ascii(raw);
    if (low == "1" || low == "true" || low == "on" || low == "yes")  { out = true;  return true; }
    if (low == "0" || low == "false" || low == "off" || low == "no") { out = false; return true; }
    return false;
}

static uint32_t gcd_u32(uint32_t a, uint32_t b) noexcept {
    while (b != 0u) { const uint32_t t = a % b; a = b; b = t; }
    return a;
}

static void plan_wave16_model_eligibility(ExecutionPlan& plan) {
    const auto& s = plan.spec;
    auto& w = plan.wave16;
    const uint32_t tp = std::max(1u, plan.tp);

    // 1) Penalty masking shard + 256B cache-line safe row packing
    w.penalty_vocab_shard = (s.vocab_size > 0u) ? div_ceil_u32(s.vocab_size, tp) : 0u;
    if (w.penalty_vocab_shard > 0u) {
        const uint32_t g = gcd_u32(w.penalty_vocab_shard, 128u);
        w.penalty_cacheline_box_rows = (g > 0u) ? (128u / g) : 128u;
    } else {
        w.penalty_cacheline_box_rows = 1u;
    }

    // 2) Wave MME FP8/MXFP4 Path A (`single_ccb_sched_fence`) eligibility for Sparse MoE models
    const std::string elow = to_lower_ascii(s.ffn.moe.expert_weight_dtype);
    const std::string qlow = to_lower_ascii(s.hf_quantization);
    const bool fp8_or_fp4_moe =
        s.ffn.moe.enabled &&
        (elow.find("f8") != std::string::npos || elow.find("fp8") != std::string::npos ||
         elow.find("fp4") != std::string::npos || elow.find("mxfp4") != std::string::npos ||
         elow.find("e4m3") != std::string::npos || elow.find("e2m1") != std::string::npos ||
         qlow.find("fp8") != std::string::npos || qlow.find("fp4") != std::string::npos);
    w.wave_mme_eligible        = fp8_or_fp4_moe;
    w.wave_mme_dispatch_mode   = fp8_or_fp4_moe ? "single_ccb_sched_fence" : "none";
    w.wave_mme_arc_fw          = fp8_or_fp4_moe ? "fw_v1.7" : "none";
    w.wave_mme_arc_abi_version = fp8_or_fp4_moe ? 5u : 0u;

    // 3) DSA/MLA working-set-admitted ECB pointer-swap eligibility
    const std::string alow = to_lower_ascii(s.attention.kind);
    const std::string slow = to_lower_ascii(s.attention.sparse_indexer_kind);
    w.dsa_swap_eligible   = s.attention.sparse_indexer_enabled &&
                            (alow.find("mla") != std::string::npos ||
                             alow.find("dsa") != std::string::npos ||
                             slow.find("dsa") != std::string::npos);
    w.dsa_ecb_ptr_swap    = w.dsa_swap_eligible;
    w.dsa_swap_budget_mib = w.dsa_swap_eligible ? 52u : 0u;

    // 4) Non-aliasing 5-EDMA SRAM tail ring prefetch eligibility (>= 4 MiB tail = 2x2 MiB banks)
    constexpr uint64_t kSramUsable = 50329600ULL;
    const uint64_t est_pin = 65536ULL + uint64_t(std::max(1u, s.num_hidden_layers)) *
                                        uint64_t(std::max(256u, s.hidden_size)) * 8ULL;
    const uint64_t est_ovl = std::min<uint64_t>(
        20971520ULL,
        std::max<uint64_t>(8388608ULL, uint64_t(std::max(256u, s.hidden_size)) * 64ULL * 16ULL * 8ULL));
    w.edma_estimated_tail_bytes = (kSramUsable > (est_pin + est_ovl))
                                      ? (kSramUsable - est_pin - est_ovl)
                                      : 0ULL;
    w.edma_prefetch_eligible = (w.edma_estimated_tail_bytes >= (4ULL * kMiB));
}

static void attach_wave16_elfs(ExecutionPlan& plan) {
    auto add_elf = [&](const std::string& name) {
        if (std::find(plan.required_elfs.begin(), plan.required_elfs.end(), name) == plan.required_elfs.end()) {
            plan.required_elfs.push_back(name);
            std::sort(plan.required_elfs.begin(), plan.required_elfs.end());
        }
    };
    const bool has_tpc_dir = !plan.cfg.tpc_dir.empty();
    // [Opus W16 P2-21] Never claim an ELF exists on disk when `tpc_dir` is empty!
    const bool tk_exists = has_tpc_dir &&
                           fs::exists(fs::path(plan.cfg.tpc_dir) / "banz_topk64_bf16.o");
    const bool pen_exists = has_tpc_dir &&
                            fs::exists(fs::path(plan.cfg.tpc_dir) / "banz_apply_penalties_bf16.o");
    plan.wave16.penalty_elf_present = pen_exists;
    if (plan.wave16.device_topk_sample && (!has_tpc_dir || tk_exists)) {
        add_elf("banz_topk64_bf16");
    }
    if (plan.wave16.device_penalty_mask) {
        if (!has_tpc_dir || pen_exists || plan.wave16.device_penalty_mask_explicit) {
            add_elf("banz_apply_penalties_bf16");
        } else {
            // Fail closed to host fallback when tpc_dir is provided, banz_apply_penalties_bf16.o is absent, and not explicitly forced
            plan.wave16.device_penalty_mask = false;
        }
    }
    if (plan.wave16.wave_mme_fp8_moe) {
        add_elf("banz_patch_mme_ecb");
    }
    if (plan.wave16.wave_mme_arc_op9) {
        add_elf("banz_patch_mme_ecb");
        add_elf("banz_moe_gu_scale_swiglu_f8_bf16");
        add_elf("banz_moe_dn_scale_scatter_bf16");
    }
}

static void resolve_speed_levers(ExecutionPlan& plan) {
    plan.levers = banz::SpeedLevers{};
    plan.levers.model_id = plan.spec.model_id;
    plan.wave16 = Wave16LeverPlan{};
    plan_wave16_model_eligibility(plan);

    const auto opts = plan.cfg.allow_experimental
                          ? banz::LeverApplyOptions::permissive()
                          : banz::LeverApplyOptions::strict_production();

    if (!plan.spec.raw_levers_json.empty()) {
        const auto res = plan.levers.merge_levers_json(
            plan.spec.raw_levers_json, banz::LeverSource::ModelSpec, opts);
        if (!res.ok()) {
            plan.levers_ok    = false;
            plan.levers_error = res.error;
            plan.failures.push_back("SpeedLevers model spec merge failed: " + res.error);
            return;
        }
    }

    auto apply_wave16_kv = [&](const std::string& key, const std::string& val, bool& handled) -> bool {
        handled = false;
        const std::string k = to_lower_ascii(key);
        if (k != "device_topk_sample" && k != "device_penalty_mask" &&
            k != "wave_mme_fp8_moe" && k != "wave_mme_arc_op9" &&
            k != "dsa_ecb_ptr_swap" &&
            k != "edma_sram_prefetch" && k != "edma5_sram_prefetch") {
            return true;
        }
        handled = true;
        bool bv = false;
        if (!parse_wave16_bool_val(val, bv)) {
            plan.levers_ok    = false;
            plan.levers_error = "Invalid boolean value for Wave 16 lever '" + k + "': " + val;
            plan.failures.push_back(plan.levers_error);
            return false;
        }
        if (k == "device_topk_sample") {
            plan.wave16.device_topk_sample = bv;
            return true;
        }
        if (k == "device_penalty_mask") {
            plan.wave16.device_penalty_mask          = bv;
            plan.wave16.device_penalty_mask_explicit = true;
            return true;
        }
        if (k == "dsa_ecb_ptr_swap") {
            plan.wave16.dsa_ecb_ptr_swap = bv;
            return true;
        }
        if (bv && !plan.cfg.allow_experimental) {
            plan.levers_ok    = false;
            plan.levers_error = "Experimental Wave 16 lever '" + k + "' requires --allow-experimental";
            plan.failures.push_back(plan.levers_error);
            return false;
        }
        if (k == "wave_mme_fp8_moe") {
            plan.wave16.wave_mme_fp8_moe = bv;
        } else if (k == "wave_mme_arc_op9") {
            plan.wave16.wave_mme_arc_op9 = bv;
        } else if (k == "edma_sram_prefetch" || k == "edma5_sram_prefetch") {
            plan.wave16.edma_sram_prefetch = bv;
        }
        return true;
    };

    for (const auto& ov : plan.cfg.lever_overrides) {
        std::string remaining;
        size_t pos = 0u;
        while (pos <= ov.size()) {
            const size_t comma = ov.find(',', pos);
            const std::string tok = (comma == std::string::npos)
                                        ? ov.substr(pos)
                                        : ov.substr(pos, comma - pos);
            if (!tok.empty()) {
                const size_t eq = tok.find('=');
                bool handled = false;
                if (eq != std::string::npos) {
                    const std::string k = tok.substr(0u, eq);
                    const std::string v = tok.substr(eq + 1u);
                    if (!apply_wave16_kv(k, v, handled)) return;
                }
                if (!handled) {
                    if (!remaining.empty()) remaining.push_back(',');
                    remaining += tok;
                }
            }
            if (comma == std::string::npos) break;
            pos = comma + 1u;
        }
        if (!remaining.empty()) {
            const auto res = plan.levers.parse_overrides(remaining, banz::LeverSource::Cli, opts);
            if (!res.ok()) {
                plan.levers_ok    = false;
                plan.levers_error = res.error;
                plan.failures.push_back("SpeedLevers CLI override failed (" + remaining + "): " + res.error);
                return;
            }
        }
    }

    const auto vres = plan.levers.validate(opts);
    if (!vres.ok()) {
        plan.levers_ok    = false;
        plan.levers_error = vres.error;
        plan.failures.push_back("SpeedLevers validation failed: " + vres.error);
    }
}

// ============================================================================
// Step 6b: FP4 / MXFP4 -> SRAM FP8 Weight Layout & Descriptor Validator (Item #15)
// ============================================================================

static void validate_fp4_weight_path(ExecutionPlan& plan) {
    const auto& s = plan.spec;
    const std::string qlow = to_lower_ascii(s.hf_quantization);
    const std::string elow = to_lower_ascii(s.ffn.moe.expert_weight_dtype);
    const bool sub4_active = (plan.levers.sub4_weight_unpack != banz::Sub4WeightUnpack::Off);
    const bool want_fp4 = sub4_active ||
                          (qlow == "fp4") ||
                          (qlow.find("fp4") != std::string::npos) ||
                          (qlow.find("mxfp4") != std::string::npos) ||
                          (elow.find("fp4") != std::string::npos) ||
                          (elow.find("mxfp4") != std::string::npos);
    if (!want_fp4) return;

    auto& fp = plan.fp4;
    fp.active = true;
    fp.mode = (plan.levers.sub4_weight_unpack == banz::Sub4WeightUnpack::Int4)
                  ? banz_fp4::kModeInt4G256
                  : banz_fp4::kModeOcpMxfp4;

    if (std::find(plan.required_elfs.begin(), plan.required_elfs.end(),
                  "fp4_to_fp8_unpack_sram") == plan.required_elfs.end()) {
        plan.required_elfs.push_back("fp4_to_fp8_unpack_sram");
        std::sort(plan.required_elfs.begin(), plan.required_elfs.end());
    }

    const uint32_t tp = std::max(1u, plan.tp);
    uint32_t sample_k = s.hidden_size;
    uint32_t sample_n = 0u;
    if (s.ffn.moe.enabled && s.ffn.moe.moe_intermediate_size > 0u) {
        if (s.ffn.moe.moe_latent_size > 0u &&
            (s.ffn.moe.moe_latent_size % banz_fp4::kFp4SramTileK) == 0u) {
            sample_k = s.ffn.moe.moe_latent_size;
        }
        sample_n = std::max(1u, 2u * div_ceil_u32(s.ffn.moe.moe_intermediate_size, tp));
    } else {
        const uint32_t inter = (s.ffn.dense_intermediate_size > 0u)
                                   ? s.ffn.dense_intermediate_size
                                   : s.hidden_size;
        sample_n = std::max(1u, div_ceil_u32(inter, tp));
    }
    fp.sample_k = sample_k;
    fp.sample_n = sample_n;

    const auto layout = banz_fp4::compute_fp4_weight_layout(sample_k, sample_n, fp.mode);
    if (layout.hbm_total_bytes == 0ULL || layout.sram_total_bytes == 0ULL ||
        layout.max_cols_per_sram_slab == 0u) {
        fp.validated = false;
        fp.error = "FP4/MXFP4 weight layout invalid for [K=" + std::to_string(sample_k) +
                   ", N=" + std::to_string(sample_n) + "] (K must be multiple of 256 and fit SRAM slab)";
        plan.failures.push_back(fp.error);
        return;
    }

    fp.hbm_total_bytes        = layout.hbm_total_bytes;
    fp.sram_total_bytes       = layout.sram_total_bytes;
    fp.max_cols_per_sram_slab = layout.max_cols_per_sram_slab;
    fp.effective_bits_per_w   = layout.effective_bits_per_weight;
    fp.compression_vs_fp8     = layout.compression_vs_fp8;
    fp.compression_vs_bf16    = layout.compression_vs_bf16;

    ge::TpcLaunchParams lp{};
    std::string derr;
    const uint32_t slab_n = std::min(sample_n, layout.max_cols_per_sram_slab);
    if (!banz_fp4::make_fp4_to_fp8_unpack_sram_params(
            0x10000000ULL, 0xA5A5A5A5ULL,
            0x20000000ULL, 0x30000000ULL, 0x40000000ULL, 0x50000000ULL,
            sample_k, slab_n, fp.mode, lp, &derr) ||
        !banz_fp4::validate_fp4_to_fp8_unpack_sram_params(lp, &derr)) {
        fp.validated = false;
        fp.error = "fp4_to_fp8_unpack_sram descriptor validation failed: " + derr;
        plan.failures.push_back(fp.error);
        return;
    }

    fp.validated = true;
}

// ============================================================================
// Master Planner Entrypoint
// ============================================================================

static bool build_execution_plan(const UnifiedModelSpec& spec,
                                 const RunnerConfig& cfg,
                                 ExecutionPlan& plan) {
    plan = ExecutionPlan{};
    plan.spec = spec;
    plan.cfg  = cfg;
    plan.tp   = (cfg.tp > 0u) ? cfg.tp : std::max(1u, spec.default_tp);
    plan.dp   = std::max(1u, cfg.dp);

    if (!ge::is_valid_world_size(plan.tp)) {
        plan.failures.push_back("Invalid TP world_size: " + std::to_string(plan.tp) + " (must be 1, 2, 4, or 8)");
    }
    if (plan.dp != 1u && plan.dp != 2u && plan.dp != 4u && plan.dp != 8u) {
        plan.failures.push_back("Invalid DP replica count: " + std::to_string(plan.dp));
    }
    if (plan.tp * plan.dp > 8u) {
        plan.failures.push_back("Total cards TP*DP=" + std::to_string(plan.tp * plan.dp) + " exceeds 8-card Gaudi 2 node");
    }

    plan.topology_label = (plan.dp > 1u)
                              ? ("DP" + std::to_string(plan.dp) + "_TP" + std::to_string(plan.tp))
                              : ("TP" + std::to_string(plan.tp));

    resolve_speed_levers(plan);
    bind_pack_or_synthetic(plan);
    plan_hbm_budget(plan);
    compile_execution_graph(plan);
    validate_fp4_weight_path(plan);
    attach_wave16_elfs(plan);
    validate_tpc_elfs(plan);
    plan_mme_shapes(plan);

    plan.overall_pass = plan.failures.empty() &&
                        plan.levers_ok &&
                        plan.hbm.headroom_ok &&
                        plan.pack.all_bound &&
                        (!plan.fp4.active || plan.fp4.validated) &&
                        (!plan.elf_validation.checked || plan.elf_validation.all_passed);
    return plan.overall_pass;
}

// ============================================================================
// Structured JSON Plan Emitter (`--plan-json`)
// ============================================================================

static std::string emit_plan_json(const ExecutionPlan& p) {
    const auto& s = p.spec;
    std::ostringstream o;

    auto emit_str_vec = [&](const std::vector<std::string>& vec) {
        o << "[";
        for (size_t i = 0; i < vec.size(); ++i) {
            if (i > 0) o << ",";
            o << "\"" << json_escape(vec[i]) << "\"";
        }
        o << "]";
    };

    auto emit_ops = [&](const std::vector<PlannedOp>& ops) {
        o << "[";
        for (size_t i = 0; i < ops.size(); ++i) {
            if (i > 0) o << ",";
            const auto& op = ops[i];
            o << "{\"op_id\":" << op.op_id
              << ",\"stage\":\"" << json_escape(op.stage) << "\""
              << ",\"engine\":\"" << json_escape(op.engine) << "\""
              << ",\"kernels\":";
            emit_str_vec(op.kernels);
            o << ",\"detail\":\"" << json_escape(op.detail) << "\"}";
        }
        o << "]";
    };

    o << "{\n";
    o << "  \"runner\": \"banz_unified_runner\",\n";
    o << "  \"schema_version\": 1,\n";
    o << "  \"overall_pass\": " << (p.overall_pass ? "true" : "false") << ",\n";
    o << "  \"failures\": "; emit_str_vec(p.failures); o << ",\n";

    // Model summary & architecture features
    o << "  \"model\": {\n";
    o << "    \"model_id\": \"" << json_escape(s.model_id) << "\",\n";
    o << "    \"display_name\": \"" << json_escape(s.display_name) << "\",\n";
    o << "    \"source_format\": \"" << json_escape(s.source_format) << "\",\n";
    o << "    \"family\": \"" << json_escape(s.family) << "\",\n";
    o << "    \"hf_model_type\": \"" << json_escape(s.hf_model_type) << "\",\n";
    o << "    \"hidden_size\": " << s.hidden_size << ",\n";
    o << "    \"num_hidden_layers\": " << s.num_hidden_layers << ",\n";
    o << "    \"vocab_size\": " << s.vocab_size << ",\n";
    o << "    \"max_position_embeddings\": " << s.max_position_embeddings << ",\n";
    o << "    \"tie_word_embeddings\": " << (s.tie_word_embeddings ? "true" : "false") << ",\n";
    o << "    \"norm_type\": \"" << json_escape(s.norm.type) << "\",\n";
    o << "    \"qk_norm\": " << (s.norm.qk_norm ? "true" : "false") << ",\n";
    o << "    \"residual_kind\": \"" << json_escape(s.residual.kind) << "\",\n";
    o << "    \"hc_mult\": " << s.residual.hc_mult << ",\n";
    o << "    \"attention_kind\": \"" << json_escape(s.attention.kind) << "\",\n";
    o << "    \"rope_enabled\": " << ((s.attention.rope_enabled && !s.attention.mla_use_nope) ? "true" : "false") << ",\n";
    o << "    \"mla_use_nope\": " << (s.attention.mla_use_nope ? "true" : "false") << ",\n";
    o << "    \"sliding_window_size\": " << s.attention.sliding_window_size << ",\n";
    o << "    \"attn_logit_softcap\": " << fmt_f64(s.attention.attn_logit_softcap, 3) << ",\n";
    o << "    \"final_logit_softcap\": " << fmt_f64(s.final_logit_softcap, 3) << ",\n";
    o << "    \"softcap_bit17_active\": " << ((s.attention.attn_logit_softcap > 0.0 || s.final_logit_softcap > 0.0) ? "true" : "false") << ",\n";
    o << "    \"recurrent_enabled\": " << (s.recurrent.enabled ? "true" : "false") << ",\n";
    o << "    \"recurrent_kind\": " << (s.recurrent.enabled ? ("\"" + json_escape(s.recurrent.kind) + "\"") : "null") << ",\n";
    o << "    \"ffn_activation\": \"" << json_escape(s.ffn.activation) << "\",\n";
    o << "    \"swiglu_limit\": " << fmt_f64(s.ffn.swiglu_limit, 3) << ",\n";
    o << "    \"moe_enabled\": " << (s.ffn.moe.enabled ? "true" : "false") << ",\n";
    o << "    \"n_routed_experts\": " << s.ffn.moe.n_routed_experts << ",\n";
    o << "    \"n_shared_experts\": " << s.ffn.moe.n_shared_experts << ",\n";
    o << "    \"moe_latent_size\": " << s.ffn.moe.moe_latent_size << ",\n";
    o << "    \"moe_scoring_func\": \"" << json_escape(s.ffn.moe.scoring_func) << "\",\n";
    o << "    \"prefill_num_experts_per_tok\": " << s.ffn.moe.prefill_num_experts_per_tok << ",\n";
    o << "    \"decode_num_experts_per_tok\": " << s.ffn.moe.decode_num_experts_per_tok << ",\n";
    o << "    \"asymmetric_moe_topk\": " << ((s.ffn.moe.enabled && s.ffn.moe.prefill_num_experts_per_tok != s.ffn.moe.decode_num_experts_per_tok) ? "true" : "false") << ",\n";
    o << "    \"engram_enabled\": " << (s.engram.enabled ? "true" : "false") << "\n";
    o << "  },\n";

    // Topology
    o << "  \"topology\": {\n";
    o << "    \"label\": \"" << json_escape(p.topology_label) << "\",\n";
    o << "    \"tp\": " << p.tp << ",\n";
    o << "    \"dp\": " << p.dp << ",\n";
    o << "    \"total_cards\": " << p.hbm.total_cards << ",\n";
    o << "    \"cluster_hbm_gib\": " << fmt_f64(bytes_to_gib(p.hbm.cluster_hbm_bytes), 2) << "\n";
    o << "  },\n";

    // HBM Budget & KV Capacity
    o << "  \"hbm_budget\": {\n";
    o << "    \"per_rank_capacity_gib\": " << fmt_f64(bytes_to_gib(p.hbm.per_rank_capacity_bytes), 2) << ",\n";
    o << "    \"weight_sizing_source\": \"" << json_escape(p.hbm.weight_sizing_source) << "\",\n";
    o << "    \"weights_bytes\": " << p.hbm.weights_bytes << ",\n";
    o << "    \"weights_gib\": " << fmt_f64(bytes_to_gib(p.hbm.weights_bytes), 4) << ",\n";
    o << "    \"param_analytical_gib\": " << fmt_f64(bytes_to_gib(p.hbm.param_analytical_bytes), 4) << ",\n";
    o << "    \"kv_cache_bytes\": " << p.hbm.kv_cache_bytes << ",\n";
    o << "    \"kv_cache_gib\": " << fmt_f64(bytes_to_gib(p.hbm.kv_cache_bytes), 4) << ",\n";
    o << "    \"recurrent_state_bytes\": " << p.hbm.recurrent_state_bytes << ",\n";
    o << "    \"recurrent_state_gib\": " << fmt_f64(bytes_to_gib(p.hbm.recurrent_state_bytes), 4) << ",\n";
    o << "    \"dsa_arena_bytes\": " << p.hbm.dsa_arena_bytes << ",\n";
    o << "    \"dsa_arena_gib\": " << fmt_f64(bytes_to_gib(p.hbm.dsa_arena_bytes), 4) << ",\n";
    o << "    \"activations_bytes\": " << p.hbm.activations_bytes << ",\n";
    o << "    \"workspaces_bytes\": " << p.hbm.workspaces_bytes << ",\n";
    o << "    \"total_allocated_gib\": " << fmt_f64(bytes_to_gib(p.hbm.total_allocated_bytes), 4) << ",\n";
    o << "    \"free_headroom_gib\": " << fmt_f64(bytes_to_gib(p.hbm.free_headroom_bytes), 4) << ",\n";
    o << "    \"safety_headroom_min_gib\": " << fmt_f64(bytes_to_gib(p.hbm.safety_headroom_min_bytes), 2) << ",\n";
    o << "    \"headroom_ok\": " << (p.hbm.headroom_ok ? "true" : "false") << ",\n";
    o << "    \"engram_host_ram_gib\": " << fmt_f64(bytes_to_gib(p.hbm.engram_host_ram_bytes), 4) << ",\n";
    o << "    \"engram_hbm_bytes\": 0\n";
    o << "  },\n";

    // KV Capacity & Speculation CoW
    o << "  \"kv_capacity\": {\n";
    o << "    \"kv_dtype\": \"" << json_escape(p.hbm.kv_dtype) << "\",\n";
    o << "    \"kv_bytes_per_elem\": " << fmt_f64(p.hbm.kv_bytes_per_elem, 6) << ",\n";
    o << "    \"kv_bytes_per_tok_per_rank\": " << fmt_f64(p.hbm.kv_bytes_per_tok_per_rank, 2) << ",\n";
    o << "    \"kv_bytes_per_block_128\": " << p.hbm.kv_bytes_per_block_128 << ",\n";
    o << "    \"max_kv_blocks_per_rank\": " << p.hbm.max_kv_blocks_per_rank << ",\n";
    o << "    \"max_kv_tokens_per_rank\": " << p.hbm.max_kv_tokens_per_rank << ",\n";
    o << "    \"max_kv_tokens_cluster\": " << p.hbm.max_kv_tokens_cluster << ",\n";
    o << "    \"active_drafter\": \"" << json_escape(p.hbm.active_drafter) << "\",\n";
    o << "    \"draft_block_size\": " << p.hbm.draft_block_size << ",\n";
    o << "    \"cow_slots_per_seq\": " << p.hbm.cow_slots_per_seq << "\n";
    o << "  },\n";

    // Pack / Weight Binding
    o << "  \"weight_binding\": {\n";
    o << "    \"mode\": \"" << json_escape(p.pack.mode) << "\",\n";
    o << "    \"pack_dir\": \"" << json_escape(p.pack.pack_dir) << "\",\n";
    o << "    \"bnzw_version\": " << p.pack.bnzw_version << ",\n";
    o << "    \"pack_world_size\": " << p.pack.pack_world_size << ",\n";
    o << "    \"shards_verified\": " << p.pack.shards_verified << ",\n";
    o << "    \"cpu_verify_ok\": " << (p.pack.cpu_verify_ok ? "true" : "false") << ",\n";
    o << "    \"toc_crc32_verified\": " << (p.pack.toc_crc32_verified ? "true" : "false") << ",\n";
    o << "    \"toc_tensor_count\": " << p.pack.toc_tensor_count << ",\n";
    o << "    \"detected_prefix\": \"" << json_escape(p.pack.detected_prefix) << "\",\n";
    o << "    \"expected_required_slots\": " << p.pack.expected_required_slots << ",\n";
    o << "    \"bound_required_slots\": " << p.pack.bound_required_slots << ",\n";
    o << "    \"bound_scale_slots\": " << p.pack.bound_scale_slots << ",\n";
    o << "    \"binding_pct\": " << fmt_f64(p.pack.binding_pct, 2) << ",\n";
    o << "    \"engram_host_table_required\": " << (p.pack.engram_host_table_required ? "true" : "false") << ",\n";
    o << "    \"engram_host_table_found\": " << (p.pack.engram_host_table_found ? "true" : "false") << ",\n";
    o << "    \"all_bound\": " << (p.pack.all_bound ? "true" : "false") << ",\n";
    o << "    \"missing_tensors\": "; emit_str_vec(p.pack.missing_tensors); o << ",\n";
    o << "    \"detail\": \"" << json_escape(p.pack.detail) << "\"\n";
    o << "  },\n";

    // TPC ELF Manifest & Validation
    o << "  \"elf_manifest\": {\n";
    o << "    \"checked\": " << (p.elf_validation.checked ? "true" : "false") << ",\n";
    o << "    \"tpc_dir\": \"" << json_escape(p.elf_validation.tpc_dir) << "\",\n";
    o << "    \"required_count\": " << p.required_elfs.size() << ",\n";
    o << "    \"passed_count\": " << p.elf_validation.passed_count << ",\n";
    o << "    \"all_passed\": " << (p.elf_validation.all_passed ? "true" : "false") << ",\n";
    o << "    \"required_kernels\": "; emit_str_vec(p.required_elfs); o << ",\n";
    o << "    \"failed_kernels\": "; emit_str_vec(p.elf_validation.failed_names); o << ",\n";
    o << "    \"entries\": [";
    for (size_t i = 0; i < p.elf_validation.entries.size(); ++i) {
        if (i > 0) o << ",";
        const auto& e = p.elf_validation.entries[i];
        o << "{\"name\":\"" << json_escape(e.name) << "\""
          << ",\"exists\":" << (e.exists ? "true" : "false")
          << ",\"text_bytes\":" << e.text_bytes
          << ",\"rodata_bytes\":" << e.rodata_bytes
          << ",\"meta4\":" << static_cast<unsigned>(e.meta4)
          << ",\"passed\":" << (e.passed ? "true" : "false")
          << ",\"error\":\"" << json_escape(e.error) << "\"}";
    }
    o << "]\n";
    o << "  },\n";

    // MME Shape Plan
    o << "  \"mme_plan\": {\n";
    o << "    \"cache_loaded\": " << (p.mme.cache_loaded ? "true" : "false") << ",\n";
    o << "    \"cache_path\": \"" << json_escape(p.mme.cache_path) << "\",\n";
    o << "    \"cache_total_entries\": " << p.mme.cache_total_entries << ",\n";
    o << "    \"prefill_shape_count\": " << p.mme.prefill_shape_count << ",\n";
    o << "    \"decode_shape_count\": " << p.mme.decode_shape_count << ",\n";
    o << "    \"unique_shape_count\": " << p.mme.unique_shape_count << ",\n";
    o << "    \"cache_hit_count\": " << p.mme.cache_hit_count << ",\n";
    o << "    \"shapes\": [";
    for (size_t i = 0; i < p.mme.shapes.size(); ++i) {
        if (i > 0) o << ",";
        const auto& ms = p.mme.shapes[i];
        o << "{\"phase\":\"" << ms.phase << "\""
          << ",\"role\":\"" << json_escape(ms.role) << "\""
          << ",\"m\":" << ms.key.m
          << ",\"k\":" << ms.key.k
          << ",\"n\":" << ms.key.n
          << ",\"dtype\":\"" << mme_dtype_name(ms.key.dtype) << "\""
          << ",\"topk\":" << ms.routing_topk
          << ",\"in_cache\":" << (ms.in_cache ? "true" : "false") << "}";
    }
    o << "]\n";
    o << "  },\n";

    // Speed Levers Summary
    o << "  \"speed_levers\": {\n";
    o << "    \"ok\": " << (p.levers_ok ? "true" : "false") << ",\n";
    o << "    \"catalog_count\": " << banz_levers_count() << ",\n";
    o << "    \"overridden_count\": " << p.levers.overridden_count() << ",\n";
    o << "    \"kv_bits_per_elem\": " << fmt_f64(p.levers.kv_bits_per_elem(), 4) << ",\n";
    o << "    \"error\": \"" << json_escape(p.levers_error) << "\"\n";
    o << "  },\n";

    // Wave-16 Model-Agnostic Upgrades Summary
    o << "  \"wave16_levers\": {\n";
    o << "    \"device_topk_sample\": " << (p.wave16.device_topk_sample ? "true" : "false") << ",\n";
    o << "    \"device_penalty_mask\": " << (p.wave16.device_penalty_mask ? "true" : "false") << ",\n";
    o << "    \"penalty_elf_present\": " << (p.wave16.penalty_elf_present ? "true" : "false") << ",\n";
    o << "    \"penalty_vocab_shard\": " << p.wave16.penalty_vocab_shard << ",\n";
    o << "    \"penalty_cacheline_box_rows\": " << p.wave16.penalty_cacheline_box_rows << ",\n";
    o << "    \"wave_mme_fp8_moe\": " << (p.wave16.wave_mme_fp8_moe ? "true" : "false") << ",\n";
    o << "    \"wave_mme_arc_op9\": " << (p.wave16.wave_mme_arc_op9 ? "true" : "false") << ",\n";
    o << "    \"wave_mme_eligible\": " << (p.wave16.wave_mme_eligible ? "true" : "false") << ",\n";
    o << "    \"wave_mme_dispatch_mode\": \"" << json_escape(p.wave16.wave_mme_dispatch_mode) << "\",\n";
    o << "    \"wave_mme_arc_fw\": \"" << json_escape(p.wave16.wave_mme_arc_fw) << "\",\n";
    o << "    \"wave_mme_arc_abi_version\": " << p.wave16.wave_mme_arc_abi_version << ",\n";
    o << "    \"dsa_ecb_ptr_swap\": " << (p.wave16.dsa_ecb_ptr_swap ? "true" : "false") << ",\n";
    o << "    \"dsa_swap_eligible\": " << (p.wave16.dsa_swap_eligible ? "true" : "false") << ",\n";
    o << "    \"dsa_swap_budget_mib\": " << p.wave16.dsa_swap_budget_mib << ",\n";
    o << "    \"edma_sram_prefetch\": " << (p.wave16.edma_sram_prefetch ? "true" : "false") << ",\n";
    o << "    \"edma_prefetch_eligible\": " << (p.wave16.edma_prefetch_eligible ? "true" : "false") << ",\n";
    o << "    \"edma_estimated_tail_bytes\": " << p.wave16.edma_estimated_tail_bytes << "\n";
    o << "  },\n";

    // FP4 / MXFP4 -> SRAM FP8 Weight Path Summary (Item #15)
    o << "  \"fp4_weight_path\": {\n";
    o << "    \"active\": " << (p.fp4.active ? "true" : "false") << ",\n";
    o << "    \"validated\": " << (p.fp4.validated ? "true" : "false") << ",\n";
    o << "    \"mode\": " << p.fp4.mode << ",\n";
    o << "    \"sample_k\": " << p.fp4.sample_k << ",\n";
    o << "    \"sample_n\": " << p.fp4.sample_n << ",\n";
    o << "    \"hbm_total_bytes\": " << p.fp4.hbm_total_bytes << ",\n";
    o << "    \"sram_total_bytes\": " << p.fp4.sram_total_bytes << ",\n";
    o << "    \"max_cols_per_sram_slab\": " << p.fp4.max_cols_per_sram_slab << ",\n";
    o << "    \"effective_bits_per_weight\": " << fmt_f64(p.fp4.effective_bits_per_w, 4) << ",\n";
    o << "    \"compression_vs_fp8\": " << fmt_f64(p.fp4.compression_vs_fp8, 4) << ",\n";
    o << "    \"compression_vs_bf16\": " << fmt_f64(p.fp4.compression_vs_bf16, 4) << ",\n";
    o << "    \"error\": \"" << json_escape(p.fp4.error) << "\"\n";
    o << "  },\n";

    // Layer Execution Graph
    o << "  \"layer_graph\": {\n";
    o << "    \"num_layers\": " << p.layers.size() << ",\n";
    o << "    \"prologue_ops\": "; emit_ops(p.prologue_ops); o << ",\n";
    o << "    \"layers\": [";
    for (size_t i = 0; i < p.layers.size(); ++i) {
        if (i > 0) o << ",";
        const auto& lp = p.layers[i];
        o << "{\"layer_id\":" << lp.layer_id
          << ",\"mixer\":\"" << json_escape(lp.mixer_kind) << "\""
          << ",\"ffn\":\"" << json_escape(lp.ffn_kind) << "\""
          << ",\"residual\":\"" << json_escape(lp.residual_kind) << "\""
          << ",\"engram_fuse\":" << (lp.has_engram_fuse ? "true" : "false")
          << ",\"engram_prefetch\":" << (lp.has_engram_prefetch ? "true" : "false")
          << ",\"qk_norm\":" << (lp.has_qk_norm ? "true" : "false")
          << ",\"rope\":" << (lp.has_rope ? "true" : "false")
          << ",\"sliding_window\":" << lp.sliding_window
          << ",\"softcap_flags\":" << lp.softcap_flags
          << ",\"prefill_topk\":" << lp.prefill_topk
          << ",\"decode_topk\":" << lp.decode_topk
          << ",\"ops\":";
        emit_ops(lp.ops);
        o << "}";
    }
    o << "],\n";
    o << "    \"epilogue_ops\": "; emit_ops(p.epilogue_ops); o << "\n";
    o << "  }\n";
    o << "}\n";
    return o.str();
}

// ============================================================================
// CLI Command: --list-levers
// ============================================================================

static int cmd_list_levers(bool as_json) {
    const size_t n = banz_levers_count();
    if (as_json) {
        std::ostringstream o;
        o << "{\"lever_count\":" << n << ",\"levers\":[";
        for (size_t i = 0; i < n; ++i) {
            BanzLeverInfoC info{};
            if (banz_levers_get_info(i, &info) == 0) continue;
            if (i > 0) o << ",";
            const auto cat = static_cast<banz::LeverCategory>(info.category);
            const auto ty  = static_cast<banz::LeverType>(info.value_type);
            const auto saf = static_cast<banz::LeverSafety>(info.safety);
            o << "{\"index\":" << i
              << ",\"name\":\"" << json_escape(info.name ? info.name : "") << "\""
              << ",\"env_var\":\"" << json_escape(info.env_var ? info.env_var : "") << "\""
              << ",\"category\":\"" << json_escape(banz::to_string(cat)) << "\""
              << ",\"type\":\"" << json_escape(banz::to_string(ty)) << "\""
              << ",\"safety\":\"" << json_escape(banz::to_string(saf)) << "\""
              << ",\"default\":\"" << json_escape(info.default_value ? info.default_value : "") << "\""
              << ",\"allowed\":\"" << json_escape(info.allowed_values_csv ? info.allowed_values_csv : "") << "\""
              << ",\"description\":\"" << json_escape(info.description ? info.description : "") << "\"}";
        }
        o << "],\"wave16_levers\":["
          << "{\"name\":\"device_topk_sample\",\"safety\":\"safe\",\"default\":\"true\",\"kernel\":\"banz_topk64_bf16.o\"},"
          << "{\"name\":\"device_penalty_mask\",\"safety\":\"safe\",\"default\":\"true\",\"kernel\":\"banz_apply_penalties_bf16.o\"},"
          << "{\"name\":\"wave_mme_fp8_moe\",\"safety\":\"experimental\",\"default\":\"false\",\"dispatch_mode\":\"single_ccb_sched_fence\",\"kernel\":\"banz_patch_mme_ecb.o\"},"
          << "{\"name\":\"wave_mme_arc_op9\",\"safety\":\"experimental\",\"default\":\"false\",\"arc_fw\":\"fw_v1.7\",\"arc_abi_version\":5,\"even_odd_2mme\":true,\"waveloop\":true,\"arc_turbo\":true,\"kernels\":[\"banz_patch_mme_ecb.o\",\"banz_moe_dedup_pack_f8_bf16.o\",\"banz_moe_gu_scale_swiglu_f8_bf16.o\",\"banz_moe_dn_scale_scatter_bf16.o\"]},"
          << "{\"name\":\"dsa_ecb_ptr_swap\",\"safety\":\"safe\",\"default\":\"true\",\"working_set_budget_mib\":52},"
          << "{\"name\":\"edma_sram_prefetch\",\"safety\":\"experimental\",\"default\":\"false\",\"min_tail_mib\":4}"
          << "]}\n";
        std::cout << o.str();
        return 0;
    }

    std::cout << "Banz F1 Unified Runner Canonical Speed Levers (" << n << " levers):\n";
    for (size_t i = 0; i < n; ++i) {
        BanzLeverInfoC info{};
        if (banz_levers_get_info(i, &info) == 0) continue;
        const auto cat = static_cast<banz::LeverCategory>(info.category);
        const auto saf = static_cast<banz::LeverSafety>(info.safety);
        std::cout << "  [" << std::setw(2) << i << "] "
                  << std::left << std::setw(28) << (info.name ? info.name : "")
                  << " cat=" << std::setw(12) << banz::to_string(cat)
                  << " safety=" << std::setw(14) << banz::to_string(saf)
                  << " default=" << (info.default_value ? info.default_value : "") << "\n";
    }
    return 0;
}

// ============================================================================
// CLI Command: --validate-pack <dir> (standalone or paired with --model-spec)
// ============================================================================

static int cmd_validate_pack(const std::string& pack_dir,
                             const std::string& model_spec_path,
                             const std::string& variant_id,
                             const RunnerConfig& base_cfg,
                             bool as_json) {
    if (!model_spec_path.empty()) {
        UnifiedModelSpec spec{};
        std::string err;
        if (!load_unified_spec(model_spec_path, variant_id, spec, &err)) {
            std::cerr << "ERROR: " << err << "\n";
            return 2;
        }
        RunnerConfig cfg = base_cfg;
        cfg.pack_dir = pack_dir;
        ExecutionPlan plan{};
        build_execution_plan(spec, cfg, plan);
        if (as_json) {
            std::cout << emit_plan_json(plan);
        } else {
            std::cout << "Pack Validation (" << spec.model_id << "): "
                      << (plan.pack.all_bound ? "PASS" : "FAIL")
                      << " | " << plan.pack.detail
                      << " | binding=" << fmt_f64(plan.pack.binding_pct, 2) << "%\n";
        }
        return plan.pack.all_bound ? 0 : 1;
    }

    // Standalone BNZW v2 pack integrity validation
    fs::path pdir(pack_dir);
    fs::path rank0 = fs::is_regular_file(pdir) ? pdir : (pdir / "rank0.bnzw");
    ge::BnzwLoader loader;
    std::string err;
    if (!loader.open(rank0.string(), true, &err)) {
        std::cerr << "ERROR: " << err << "\n";
        return 1;
    }
    const auto rep = loader.verify_cpu(true);
    uint32_t shards_ok = rep.ok ? 1u : 0u;
    const uint32_t ws = loader.header().world_size;
    if (fs::is_directory(pdir) && ws > 1u) {
        for (uint32_t r = 1u; r < ws; ++r) {
            ge::BnzwLoader rl;
            if (rl.open((pdir / ("rank" + std::to_string(r) + ".bnzw")).string(), false, nullptr) &&
                rl.verify_cpu(false).ok) {
                ++shards_ok;
            }
        }
    }
    const bool ok = rep.ok && (shards_ok == ws);
    if (as_json) {
        std::cout << "{\"ok\":" << (ok ? "true" : "false")
                  << ",\"model_id\":\"" << json_escape(loader.manifest().model_id) << "\""
                  << ",\"version\":" << loader.header().version
                  << ",\"world_size\":" << ws
                  << ",\"shards_verified\":" << shards_ok
                  << ",\"tensor_count\":" << rep.tensor_count
                  << ",\"data_gib\":" << fmt_f64(bytes_to_gib(rep.data_bytes), 4)
                  << ",\"crc32_verified\":" << (rep.crc32_verified ? "true" : "false")
                  << ",\"summary\":\"" << json_escape(rep.summary) << "\"}\n";
    } else {
        std::cout << "BNZW Pack " << pack_dir << ": " << (ok ? "PASS" : "FAIL")
                  << " v" << loader.header().version
                  << " ws=" << ws << " (" << shards_ok << "/" << ws << " shards)"
                  << " tensors=" << rep.tensor_count
                  << " data=" << fmt_f64(bytes_to_gib(rep.data_bytes), 3) << " GiB\n";
    }
    return ok ? 0 : 1;
}

// ============================================================================
// CLI Command: --selftest (Comprehensive Self-Verification Suite)
// ============================================================================

static int cmd_selftest(const std::string& tpc_dir, bool as_json) {
    struct Check { std::string name; bool pass; std::string detail; };
    std::vector<Check> checks;
    auto record = [&](std::string name, bool pass, std::string detail) {
        checks.push_back({std::move(name), pass, std::move(detail)});
    };

    // 1. SpeedLevers catalog + HwFaultGated + 4-bit KV policy
    {
        const size_t cnt = banz_levers_count();
        banz::SpeedLevers lv{};
        const auto r_edma = lv.set("dynamic_edma_wd_ctxt", "on", banz::LeverSource::Cli, banz::LeverApplyOptions::permissive());
        const auto r_qswz = lv.set("qwen4_swz_f8", "on", banz::LeverSource::Cli, banz::LeverApplyOptions::permissive());
        const auto r_kv   = banz::check_kv_dtype_policy("bf16", true);
        const bool ok = (cnt >= 76u) && !r_edma.ok() && !r_qswz.ok() && !r_kv.ok();
        record("speed_levers_safety_gates", ok,
               "count=" + std::to_string(cnt) + ",edma_rejected=" + std::to_string(!r_edma.ok()) +
               ",qwen4_swz_rejected=" + std::to_string(!r_qswz.ok()) +
               ",bf16_kv_rejected=" + std::to_string(!r_kv.ok()));
    }

    // 2. Hybrid KDA + MLA+DSA + mHC + Clamped SwiGLU + DSpine2 (block=16) on TP4
    {
        UnifiedModelSpec s{};
        s.model_id = "selftest_hybrid_kda_mla_dsa";
        s.hidden_size = 4096u; s.num_hidden_layers = 4u; s.vocab_size = 154880u; s.max_position_embeddings = 262144u;
        s.attention.kind = "MLA_DSA"; s.attention.num_attention_heads = 64u; s.attention.num_key_value_heads = 64u;
        s.attention.q_lora_rank = 1536u; s.attention.kv_lora_rank = 512u; s.attention.qk_nope_head_dim = 256u; s.attention.v_head_dim = 256u;
        s.attention.mla_use_nope = true; s.attention.rope_enabled = false;
        s.attention.sparse_indexer_enabled = true; s.attention.sparse_indexer_kind = "dsa_lightning";
        s.attention.indexer_kpool = 4u; s.attention.indexer_kpool_compress = true; s.attention.indexer_k_norm_type = "layernorm";
        s.recurrent.enabled = true; s.recurrent.kind = "KDA"; s.recurrent.num_heads = 64u; s.recurrent.head_dim = 128u;
        s.ffn.dense_intermediate_size = 12288u; s.ffn.swiglu_limit = 10.0;
        s.ffn.moe.enabled = true; s.ffn.moe.n_routed_experts = 64u; s.ffn.moe.n_shared_experts = 1u;
        s.ffn.moe.num_experts_per_tok = 8u; s.ffn.moe.prefill_num_experts_per_tok = 8u; s.ffn.moe.decode_num_experts_per_tok = 8u;
        s.ffn.moe.moe_intermediate_size = 2048u; s.ffn.moe.shared_intermediate_size = 2048u;
        s.residual.kind = "mHC"; s.residual.hc_mult = 4u; s.residual.hc_sinkhorn_iters = 20u;
        s.layer_schedule.recurrent_layers = {0u, 1u, 2u};
        s.layer_schedule.attention_layers = {3u};
        s.layer_schedule.sparse_attention_layers = {3u};
        s.layer_schedule.ffn_dense_layers = {0u};
        s.layer_schedule.ffn_moe_layers = {1u, 2u, 3u};
        s.default_tp = 4u;
        s.speculation.decode_loop_kind = "Speculative"; s.speculation.active_drafter = "dspine2";
        s.speculation.drafter_block_sizes = {{"dspine2", 16u}, {"dflash2", 8u}};

        RunnerConfig cfg{};
        cfg.tpc_dir = tpc_dir;
        ExecutionPlan plan{};
        const bool ok = build_execution_plan(s, cfg, plan) &&
                        plan.hbm.draft_block_size == 16u &&
                        plan.hbm.cow_slots_per_seq == 16u &&
                        plan.layers[0].mixer_kind == "KDA" &&
                        plan.layers[3].mixer_kind == "MLA_DSA" &&
                        !plan.layers[3].has_rope;
        record("hybrid_kda_mla_dsa_dspine2_tp4", ok,
               "cow_slots=" + std::to_string(plan.hbm.cow_slots_per_seq) +
               ",elfs=" + std::to_string(plan.required_elfs.size()) +
               ",headroom_gib=" + fmt_f64(bytes_to_gib(plan.hbm.free_headroom_bytes), 2));
    }

    // 3. Gemma4 SWA + Attention/Final Softcap (bit 17) + GemmaRMSNorm + QK-Norm + DP4
    {
        UnifiedModelSpec s{};
        s.model_id = "selftest_gemma4_swa_softcap_dp4";
        s.hidden_size = 2048u; s.num_hidden_layers = 2u; s.vocab_size = 256000u; s.max_position_embeddings = 131072u;
        s.tie_word_embeddings = true; s.final_logit_softcap = 30.0;
        s.norm.type = "GemmaRMSNorm"; s.norm.qk_norm = true; s.norm.qk_norm_type = "per_head";
        s.attention.kind = "Causal"; s.attention.num_attention_heads = 16u; s.attention.num_key_value_heads = 4u;
        s.attention.head_dim = 128u; s.attention.sliding_window_size = 1024u; s.attention.attn_logit_softcap = 50.0;
        s.ffn.dense_intermediate_size = 8192u; s.ffn.activation = "geglu";
        s.layer_schedule.attention_layers = {0u, 1u};
        s.layer_schedule.sliding_attention_layers = {0u};
        s.layer_schedule.ffn_dense_layers = {0u, 1u};
        s.default_tp = 1u;

        RunnerConfig cfg{};
        cfg.tp = 1u; cfg.dp = 4u; cfg.tpc_dir = tpc_dir;
        ExecutionPlan plan{};
        const bool ok = build_execution_plan(s, cfg, plan) &&
                        plan.topology_label == "DP4_TP1" &&
                        plan.hbm.total_cards == 4u &&
                        plan.layers[0].mixer_kind == "SWA" &&
                        plan.layers[0].sliding_window == 1024u &&
                        plan.layers[0].softcap_flags == kAttnSoftcapFlagBit17 &&
                        plan.hbm.max_kv_tokens_cluster == 4ULL * plan.hbm.max_kv_tokens_per_rank;
        record("gemma4_swa_softcap_bit17_dp4", ok,
               "topo=" + plan.topology_label + ",softcap_flags=0x20000,swa_win=1024");
    }

    // 4. Lightning Attention (#80 ELF) + Asymmetric MoE + TP8 (768 GiB HBM) + Pure3Bit KV + Native MTP
    {
        UnifiedModelSpec s{};
        s.model_id = "selftest_lightning_asym_moe_tp8";
        s.hidden_size = 4096u; s.num_hidden_layers = 2u; s.vocab_size = 128000u; s.max_position_embeddings = 1048576u;
        s.preset_weight_total_bytes = 480000000000ULL; // 480 GB -> 60 GB/rank on TP8
        s.attention.kind = "MLA_DSA"; s.attention.num_attention_heads = 32u; s.attention.num_key_value_heads = 32u;
        s.attention.q_lora_rank = 1536u; s.attention.kv_lora_rank = 512u; s.attention.qk_nope_head_dim = 128u;
        s.attention.qk_rope_head_dim = 64u; s.attention.v_head_dim = 128u;
        s.attention.sparse_indexer_enabled = true; s.attention.sparse_indexer_kind = "dsa_lightning";
        s.recurrent.enabled = true; s.recurrent.kind = "Lightning"; s.recurrent.num_heads = 32u; s.recurrent.head_dim = 128u;
        s.recurrent.slope_schedule = "alibi";
        s.ffn.moe.enabled = true; s.ffn.moe.n_routed_experts = 128u; s.ffn.moe.n_shared_experts = 1u;
        s.ffn.moe.num_experts_per_tok = 4u; s.ffn.moe.prefill_num_experts_per_tok = 8u; s.ffn.moe.decode_num_experts_per_tok = 4u;
        s.ffn.moe.moe_intermediate_size = 1536u; s.ffn.moe.shared_intermediate_size = 1536u;
        s.ffn.moe.expert_weight_dtype = "FP4_E2M1";
        s.layer_schedule.recurrent_layers = {0u};
        s.layer_schedule.attention_layers = {1u};
        s.layer_schedule.sparse_attention_layers = {1u};
        s.layer_schedule.ffn_moe_layers = {0u, 1u};
        s.kv_cache_dtype = "pure3bit";
        s.default_tp = 8u;
        s.speculation.decode_loop_kind = "Speculative"; s.speculation.active_drafter = "mtp";
        s.speculation.native_mtp_layers = 1u; s.speculation.drafter_block_sizes = {{"mtp", 2u}};

        RunnerConfig cfg{};
        cfg.tp = 8u; cfg.tpc_dir = tpc_dir;
        ExecutionPlan plan{};
        const bool ok = build_execution_plan(s, cfg, plan) &&
                        plan.hbm.cluster_hbm_bytes == 8ULL * kGaudi2RankHbmBytes &&
                        plan.hbm.draft_block_size == 2u &&
                        plan.layers[0].mixer_kind == "Lightning" &&
                        plan.layers[0].prefill_topk == 8u &&
                        plan.layers[0].decode_topk == 4u &&
                        (std::find(plan.required_elfs.begin(), plan.required_elfs.end(),
                                   "banz_lightning_attn_bf16") != plan.required_elfs.end()) &&
                        (std::find(plan.required_elfs.begin(), plan.required_elfs.end(),
                                   "banz_kv_pure3bit_bf16") != plan.required_elfs.end());
        record("lightning_elf80_asym_moe_tp8_768gib", ok,
               "cluster_hbm_gib=" + fmt_f64(bytes_to_gib(plan.hbm.cluster_hbm_bytes), 1) +
               ",prefill_k=8,decode_k=4,mtp_blk=2");
    }

    // 5. HBM Safety Headroom Fail-Closed Check (< 2 GiB MUST fail)
    {
        UnifiedModelSpec s{};
        s.model_id = "selftest_oom_fail_closed";
        s.hidden_size = 4096u; s.num_hidden_layers = 2u; s.vocab_size = 32000u; s.max_position_embeddings = 4096u;
        s.preset_weight_total_bytes = 95ULL * kGiB; // Only 1 GiB free on TP1 -> MUST FAIL!
        s.attention.num_attention_heads = 32u; s.attention.num_key_value_heads = 8u; s.attention.head_dim = 128u;
        s.ffn.dense_intermediate_size = 8192u;
        s.layer_schedule.attention_layers = {0u, 1u};
        s.layer_schedule.ffn_dense_layers = {0u, 1u};
        s.default_tp = 1u;

        RunnerConfig cfg{};
        cfg.tp = 1u;
        ExecutionPlan plan{};
        const bool passed = build_execution_plan(s, cfg, plan);
        record("hbm_headroom_2gib_fail_closed", !passed && !plan.hbm.headroom_ok,
               "correctly_rejected_95gib_weights_on_96gib_rank");
    }

    // 6. GDN + LowRankHC + Engram Host-RAM (0 B HBM) + DFlash2 (block=8) + TP2
    {
        UnifiedModelSpec s{};
        s.model_id = "selftest_gdn_engram_dflash2_tp2";
        s.hidden_size = 2048u; s.num_hidden_layers = 2u; s.vocab_size = 151936u; s.max_position_embeddings = 1048576u;
        s.norm.qk_norm = true; s.norm.qk_norm_type = "per_head";
        s.attention.kind = "SparseGQA"; s.attention.num_attention_heads = 16u; s.attention.num_key_value_heads = 2u;
        s.attention.head_dim = 256u; s.attention.attention_output_gate = true;
        s.attention.sparse_indexer_enabled = true; s.attention.sparse_indexer_kind = "qsa_3tensor_index_qk_proj";
        s.recurrent.enabled = true; s.recurrent.kind = "GDN"; s.recurrent.num_heads = 32u; s.recurrent.num_key_heads = 16u; s.recurrent.head_dim = 128u;
        s.ffn.moe.enabled = true; s.ffn.moe.n_routed_experts = 64u; s.ffn.moe.n_shared_experts = 1u;
        s.ffn.moe.shared_expert_gate = true; s.ffn.moe.num_experts_per_tok = 8u;
        s.ffn.moe.prefill_num_experts_per_tok = 8u; s.ffn.moe.decode_num_experts_per_tok = 8u;
        s.ffn.moe.moe_intermediate_size = 512u; s.ffn.moe.shared_intermediate_size = 512u;
        s.residual.kind = "mHC"; s.residual.hc_mult = 4u; s.residual.hc_lowrank = 256u;
        s.engram.enabled = true; s.engram.layers = {1u}; s.engram.total_ngram_rows = 160000000ULL;
        s.engram.packed_row_bytes = 128u; s.engram.ple_conv_kernel_size = 4u;
        s.layer_schedule.recurrent_layers = {0u};
        s.layer_schedule.attention_layers = {1u};
        s.layer_schedule.sparse_attention_layers = {1u};
        s.layer_schedule.ffn_moe_layers = {0u, 1u};
        s.layer_schedule.engram_layers = {1u};
        s.default_tp = 2u;
        s.speculation.decode_loop_kind = "Speculative"; s.speculation.active_drafter = "dflash2";
        s.speculation.drafter_block_sizes = {{"dflash2", 8u}};

        RunnerConfig cfg{};
        cfg.tp = 2u; cfg.tpc_dir = tpc_dir;
        ExecutionPlan plan{};
        const bool ok = build_execution_plan(s, cfg, plan) &&
                        plan.layers[0].has_engram_prefetch &&
                        plan.layers[1].has_engram_fuse &&
                        plan.hbm.engram_host_ram_bytes > 0ULL &&
                        plan.hbm.draft_block_size == 8u &&
                        plan.hbm.cow_slots_per_seq == 8u;
        record("gdn_lowrank_hc_engram_dflash2_tp2", ok,
               "engram_host_gib=" + fmt_f64(bytes_to_gib(plan.hbm.engram_host_ram_bytes), 2) +
               ",engram_hbm=0,dflash2_blk=8");
    }

    // 7. Item #15: OCP MXFP4 / FP4 -> SRAM FP8 weight layout + fp4_to_fp8_unpack_sram descriptor check
    {
        UnifiedModelSpec s{};
        s.model_id = "selftest_fp4_mxfp4_sram";
        s.hf_quantization = "fp4";
        s.hidden_size = 4096u; s.num_hidden_layers = 2u; s.vocab_size = 128000u; s.max_position_embeddings = 32768u;
        s.attention.num_attention_heads = 32u; s.attention.num_key_value_heads = 8u; s.attention.head_dim = 128u;
        s.ffn.moe.enabled = true; s.ffn.moe.n_routed_experts = 64u; s.ffn.moe.num_experts_per_tok = 4u;
        s.ffn.moe.prefill_num_experts_per_tok = 4u; s.ffn.moe.decode_num_experts_per_tok = 4u;
        s.ffn.moe.moe_intermediate_size = 2048u;
        s.ffn.moe.expert_weight_dtype = "FP4_E2M1";
        s.layer_schedule.attention_layers = {0u, 1u};
        s.layer_schedule.ffn_moe_layers = {0u, 1u};
        s.default_tp = 4u;

        RunnerConfig cfg{};
        cfg.tp = 4u; cfg.tpc_dir = tpc_dir; cfg.allow_experimental = true;
        cfg.lever_overrides.push_back("sub4_weight_unpack=mxfp4");
        ExecutionPlan plan{};
        const bool ok_valid = build_execution_plan(s, cfg, plan) &&
                              plan.fp4.active && plan.fp4.validated &&
                              plan.fp4.mode == banz_fp4::kModeOcpMxfp4 &&
                              plan.fp4.effective_bits_per_w > 4.2 && plan.fp4.effective_bits_per_w < 4.3 &&
                              plan.fp4.compression_vs_fp8 > 1.85 &&
                              (std::find(plan.required_elfs.begin(), plan.required_elfs.end(),
                                         "fp4_to_fp8_unpack_sram") != plan.required_elfs.end());

        // Fail-closed check: non-256-aligned K must be rejected
        UnifiedModelSpec bad = s;
        bad.hidden_size = 384u; // 384 % 256 != 0
        ExecutionPlan bad_plan{};
        const bool ok_reject = !build_execution_plan(bad, cfg, bad_plan) &&
                               bad_plan.fp4.active && !bad_plan.fp4.validated;
        record("fp4_mxfp4_sram_weight_path", ok_valid && ok_reject,
               "bpe=" + fmt_f64(plan.fp4.effective_bits_per_w, 3) +
               ",vs_fp8=" + fmt_f64(plan.fp4.compression_vs_fp8, 2) + "x,bad_k_rejected=" +
               (ok_reject ? "true" : "false"));
    }

    // 8. Wave-16: Model-agnostic lever parser, fail-closed experimental gates & eligibility
    {
        UnifiedModelSpec s{};
        s.model_id = "selftest_wave16_mla_dsa_moe";
        s.hf_quantization = "fp8";
        s.hidden_size = 4096u; s.num_hidden_layers = 45u; s.vocab_size = 154880u; s.max_position_embeddings = 262144u;
        s.attention.kind = "MLA_DSA"; s.attention.num_attention_heads = 32u; s.attention.num_key_value_heads = 32u;
        s.attention.kv_lora_rank = 512u; s.attention.qk_nope_head_dim = 128u; s.attention.v_head_dim = 128u;
        s.attention.sparse_indexer_enabled = true; s.attention.sparse_indexer_kind = "dsa_lightning";
        s.ffn.moe.enabled = true; s.ffn.moe.n_routed_experts = 288u; s.ffn.moe.num_experts_per_tok = 8u;
        s.ffn.moe.prefill_num_experts_per_tok = 8u; s.ffn.moe.decode_num_experts_per_tok = 8u;
        s.ffn.moe.moe_intermediate_size = 2048u; s.ffn.moe.expert_weight_dtype = "F8_E4M3";
        s.layer_schedule.attention_layers = {0u, 1u};
        s.layer_schedule.ffn_moe_layers   = {0u, 1u};
        s.default_tp = 4u;

        RunnerConfig cfg_def{};
        cfg_def.tp = 4u; cfg_def.tpc_dir = tpc_dir;
        ExecutionPlan p_def{};
        const bool pen_on_disk = !tpc_dir.empty() &&
                                 fs::exists(fs::path(tpc_dir) / "banz_apply_penalties_bf16.o");
        const bool expected_pen_def = tpc_dir.empty() || pen_on_disk;
        const bool ok_def = build_execution_plan(s, cfg_def, p_def) &&
                            !p_def.levers.b2b_no_fence &&
                            p_def.wave16.device_topk_sample &&
                            (p_def.wave16.device_penalty_mask == expected_pen_def) &&
                            !p_def.wave16.wave_mme_fp8_moe &&
                            !p_def.wave16.wave_mme_arc_op9 &&
                            p_def.wave16.dsa_ecb_ptr_swap &&
                            !p_def.wave16.edma_sram_prefetch &&
                            p_def.wave16.wave_mme_eligible &&
                            p_def.wave16.wave_mme_dispatch_mode == "single_ccb_sched_fence" &&
                            p_def.wave16.wave_mme_arc_fw == "fw_v1.7" &&
                            p_def.wave16.wave_mme_arc_abi_version == 5u &&
                            p_def.wave16.dsa_swap_eligible &&
                            p_def.wave16.dsa_swap_budget_mib == 52u &&
                            p_def.wave16.penalty_vocab_shard == 38720u &&
                            p_def.wave16.penalty_cacheline_box_rows == 2u;

        // Experimental levers (wave_mme_fp8_moe, edma_sram_prefetch) MUST fail closed without --allow-experimental;
        // HwFaultGated b2b_no_fence=on MUST ALWAYS fail closed even with --allow-experimental!
        RunnerConfig cfg_bad = cfg_def;
        cfg_bad.lever_overrides.push_back("wave_mme_fp8_moe=on");
        ExecutionPlan p_bad{};
        RunnerConfig cfg_bad_op9 = cfg_def;
        cfg_bad_op9.lever_overrides.push_back("wave_mme_arc_op9=on");
        ExecutionPlan p_bad_op9{};
        RunnerConfig cfg_bad_edma = cfg_def;
        cfg_bad_edma.lever_overrides.push_back("edma_sram_prefetch=on");
        ExecutionPlan p_bad_edma{};
        RunnerConfig cfg_bad_b2b = cfg_def;
        cfg_bad_b2b.allow_experimental = true;
        cfg_bad_b2b.lever_overrides.push_back("b2b_no_fence=on");
        ExecutionPlan p_bad_b2b{};
        const bool ok_reject_exp = !build_execution_plan(s, cfg_bad, p_bad) && !p_bad.levers_ok &&
                                   !build_execution_plan(s, cfg_bad_op9, p_bad_op9) && !p_bad_op9.levers_ok &&
                                   !build_execution_plan(s, cfg_bad_edma, p_bad_edma) && !p_bad_edma.levers_ok &&
                                   !build_execution_plan(s, cfg_bad_b2b, p_bad_b2b) && !p_bad_b2b.levers_ok;

        // Card 6 safety guard: module 6 is refused whatever BANZ_ALLOW_MODULE_6 says; other modules pass
        std::string m6err;
        const bool ok_card6 = card6_refused_even_with_env(m6err) && check_unified_module_safety_guard(5u, &m6err);
        record("module6_refused_no_override", ok_card6, m6err);

        // Experimental levers succeed with --allow-experimental; safe levers toggle freely
        RunnerConfig cfg_exp = cfg_def;
        cfg_exp.allow_experimental = true;
        cfg_exp.lever_overrides.push_back("wave_mme_fp8_moe=on,wave_mme_arc_op9=on,dsa_ecb_ptr_swap=on,edma_sram_prefetch=on,device_penalty_mask=on");
        ExecutionPlan p_exp{};
        const bool ok_exp = build_execution_plan(s, cfg_exp, p_exp) &&
                            p_exp.wave16.wave_mme_fp8_moe &&
                            p_exp.wave16.wave_mme_arc_op9 &&
                            p_exp.wave16.dsa_ecb_ptr_swap &&
                            p_exp.wave16.edma_sram_prefetch &&
                            p_exp.wave16.device_penalty_mask &&
                            p_exp.wave16.device_penalty_mask_explicit &&
                            (std::find(p_exp.required_elfs.begin(), p_exp.required_elfs.end(),
                                       "banz_apply_penalties_bf16") != p_exp.required_elfs.end()) &&
                            (std::find(p_exp.required_elfs.begin(), p_exp.required_elfs.end(),
                                       "banz_patch_mme_ecb") != p_exp.required_elfs.end()) &&
                            (std::find(p_exp.required_elfs.begin(), p_exp.required_elfs.end(),
                                       "banz_moe_gu_scale_swiglu_f8_bf16") != p_exp.required_elfs.end()) &&
                            (std::find(p_exp.required_elfs.begin(), p_exp.required_elfs.end(),
                                       "banz_moe_dn_scale_scatter_bf16") != p_exp.required_elfs.end());

        record("wave16_model_agnostic_levers_and_gates", ok_def && ok_reject_exp && ok_card6 && ok_exp,
               "wave_mme=" + p_def.wave16.wave_mme_dispatch_mode +
               ",dsa_mib=" + std::to_string(p_def.wave16.dsa_swap_budget_mib) +
               ",pen_box=" + std::to_string(p_def.wave16.penalty_cacheline_box_rows));
    }

    size_t passed = 0u;
    for (const auto& c : checks) {
        if (c.pass) ++passed;
    }
    const bool all_ok = (passed == checks.size());

    if (as_json) {
        std::cout << "{\"selftest_pass\":" << (all_ok ? "true" : "false")
                  << ",\"passed\":" << passed << ",\"total\":" << checks.size() << ",\"checks\":[";
        for (size_t i = 0; i < checks.size(); ++i) {
            if (i > 0) std::cout << ",";
            std::cout << "{\"name\":\"" << json_escape(checks[i].name)
                      << "\",\"pass\":" << (checks[i].pass ? "true" : "false")
                      << ",\"detail\":\"" << json_escape(checks[i].detail) << "\"}";
        }
        std::cout << "]}\n";
    } else {
        std::cout << "banz_unified_runner --selftest: " << (all_ok ? "PASS" : "FAIL")
                  << " (" << passed << "/" << checks.size() << ")\n";
        for (const auto& c : checks) {
            std::cout << "  [" << (c.pass ? "PASS" : "FAIL") << "] " << c.name
                      << " : " << c.detail << "\n";
        }
    }
    return all_ok ? 0 : 1;
}

static void print_usage(const char* argv0) {
    std::cout
        << "Banz F1 Spec-Driven Unified Model Runner (Apache-2.0)\n"
        << "Usage: " << argv0 << " [options]\n"
        << "Modes:\n"
        << "  --selftest                       Run comprehensive built-in self-tests\n"
        << "  --model-spec <path.json>         Load models/<m>.json or tools/synth_presets/<p>.json\n"
        << "  --validate-pack <dir|file.bnzw>  Validate BNZW v2 pack integrity (and 100% bind if --model-spec given)\n"
        << "  --list-levers                    List all canonical speed levers from libbanz_f1.so\n"
        << "  --engine-compile-json            Engine compile front report for --model-spec (one JSON document;\n"
        << "                                   exit 0 pass, 1 compile gate failed, 2 spec unreadable)\n"
        << "Options:\n"
        << "  --variant <preset_id>            Select sibling variant inside synth_presets/*.json\n"
        << "  --plan-json | --json             Emit structured JSON execution plan / report\n"
        << "  --tpc-dir <dir>                  Validate every required TPC ELF (meta4=0x00, rodata=0, text<64KiB)\n"
        << "  --pack-dir <dir>                 Bind real BNZW v2 pack TOC and verify 100% tensor coverage\n"
        << "  --mme-cache <file.bzf1>          Validate planned MME shapes against offline .bzf1 descriptor cache\n"
        << "  --tp <1|2|4|8>                   Override TP world size\n"
        << "  --dp <1|2|4>                     Set DP replica count (e.g. --dp 4 for DP4)\n"
        << "  --topology <tp1|tp2|tp4|tp8|dp4> Topology shorthand\n"
        << "  --context-len <N>                Active context tokens for KV/DSA sizing (default 4096)\n"
        << "  --max-seqs <N>                   Concurrent sequences for KV/CoW sizing (default 8)\n"
        << "  --drafter <mode>                 Override speculative drafter (off|mtp|dflash2|dspine2|prompt_lookup)\n"
        << "  --lever <k=v>                    Apply speed lever override (repeatable)\n"
        << "  --allow-experimental             Allow experimental speed levers\n"
        << "  --rank <N>                       Rank to compile for --engine-compile-json (default 0)\n"
        << "  --rows <N>                       Decode rows to compile for --engine-compile-json (default 32)\n"
        << "  --strict-spec                    Fail the engine compile on any spec key it does not read\n";
}

struct CliOptions {
    bool         selftest       = false;
    bool         list_levers    = false;
    bool         emit_json      = false;
    bool         engine_compile = false;
    bool         strict_spec    = false;
    uint32_t     rank           = 0u;
    uint32_t     rows           = 32u;
    std::string  model_spec_path;
    std::string  variant_id;
    std::string  validate_pack_path;
    RunnerConfig cfg{};
};

// The whole token as an unsigned decimal that fits 32 bits: no sign, space, hex or trailing characters. Throws
// (parse_cli turns that into usage exit 2) instead of narrowing a wider value.
static uint32_t to_u32(const std::string& v) {
    uint32_t    out = 0u;
    const char* end = v.data() + v.size();
    const auto  r   = std::from_chars(v.data(), end, out, 10);
    if (v.empty() || std::isdigit(static_cast<unsigned char>(v.front())) == 0 || r.ec != std::errc() || r.ptr != end) {
        throw std::runtime_error("'" + v + "' is not an unsigned 32-bit decimal (0..4294967295)");
    }
    return out;
}

static void apply_topology(const std::string& name, RunnerConfig& cfg) {
    static const std::map<std::string, std::pair<uint32_t, uint32_t>> kTopologies = {
        {"tp1", {1u, 1u}}, {"tp2", {2u, 1u}}, {"tp4", {4u, 1u}}, {"tp8", {8u, 1u}}, {"dp4", {1u, 4u}}};
    const std::string topo = to_lower_ascii(name);
    const auto it = kTopologies.find(topo);
    if (it == kTopologies.end()) throw std::runtime_error("unknown --topology '" + topo + "'");
    cfg.tp = it->second.first;
    cfg.dp = it->second.second;
}

using SwitchSetter = void (*)(CliOptions&);
using ValueSetter  = void (*)(CliOptions&, const std::string&);

static const std::map<std::string, SwitchSetter>& switch_setters() {
    static const std::map<std::string, SwitchSetter> kSetters = {
        {"--selftest", [](CliOptions& o) { o.selftest = true; }},
        {"--list-levers", [](CliOptions& o) { o.list_levers = true; }},
        {"--plan-json", [](CliOptions& o) { o.emit_json = true; }},
        {"--json", [](CliOptions& o) { o.emit_json = true; }},
        {"--engine-compile-json", [](CliOptions& o) { o.engine_compile = true; }},
        {"--strict-spec", [](CliOptions& o) { o.strict_spec = true; }},
        {"--allow-experimental", [](CliOptions& o) { o.cfg.allow_experimental = true; }},
    };
    return kSetters;
}

static const std::map<std::string, ValueSetter>& value_setters() {
    static const std::map<std::string, ValueSetter> kSetters = {
        {"--model-spec", [](CliOptions& o, const std::string& v) { o.model_spec_path = v; }},
        {"--variant", [](CliOptions& o, const std::string& v) { o.variant_id = v; }},
        {"--validate-pack", [](CliOptions& o, const std::string& v) { o.validate_pack_path = v; }},
        {"--tpc-dir", [](CliOptions& o, const std::string& v) { o.cfg.tpc_dir = v; }},
        {"--pack-dir", [](CliOptions& o, const std::string& v) { o.cfg.pack_dir = v; }},
        {"--mme-cache", [](CliOptions& o, const std::string& v) { o.cfg.mme_cache_path = v; }},
        {"--tp", [](CliOptions& o, const std::string& v) { o.cfg.tp = to_u32(v); }},
        {"--dp", [](CliOptions& o, const std::string& v) { o.cfg.dp = to_u32(v); }},
        {"--topology", [](CliOptions& o, const std::string& v) { apply_topology(v, o.cfg); }},
        {"--context-len", [](CliOptions& o, const std::string& v) { o.cfg.context_len = to_u32(v); }},
        {"--max-seqs", [](CliOptions& o, const std::string& v) { o.cfg.max_seqs = to_u32(v); }},
        {"--drafter", [](CliOptions& o, const std::string& v) { o.cfg.drafter_override = v; }},
        {"--lever", [](CliOptions& o, const std::string& v) { o.cfg.lever_overrides.push_back(v); }},
        {"--rank", [](CliOptions& o, const std::string& v) { o.rank = to_u32(v); }},
        {"--rows", [](CliOptions& o, const std::string& v) { o.rows = to_u32(v); }},
    };
    return kSetters;
}

// Applies one flag and consumes its value; false for an unknown flag. Throws on a missing or bad value.
static bool apply_flag(const std::string& arg, int argc, char** argv, int& i, CliOptions& o) {
    if (const auto s = switch_setters().find(arg); s != switch_setters().end()) {
        s->second(o);
        return true;
    }
    const auto v = value_setters().find(arg);
    if (v == value_setters().end()) return false;
    if (i + 1 >= argc) throw std::runtime_error("Missing value for " + arg);
    const std::string value = argv[++i];
    try {
        v->second(o, value);
    } catch (const std::exception& e) {
        throw std::runtime_error(arg + ": " + e.what());
    }
    return true;
}

// Parses argv into `o`; returns -1 to go on, else the exit code to stop with (0 for --help, 2 for a usage error).
static int parse_cli(int argc, char** argv, CliOptions& o) {
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "-h" || arg == "--help") {
            print_usage(argv[0]);
            return 0;
        }
        try {
            if (!apply_flag(arg, argc, argv, i, o)) {
                std::cerr << "ERROR: unrecognized argument '" << arg << "'\n";
                print_usage(argv[0]);
                return 2;
            }
        } catch (const std::exception& e) {
            std::cerr << "ERROR: " << e.what() << "\n";
            return 2;
        }
    }
    return -1;
}

static void print_plan_text(const UnifiedModelSpec& spec, const ExecutionPlan& plan) {
    std::cout << "Banz Unified Runner Plan: " << spec.model_id
              << " [" << plan.topology_label << ", " << plan.layers.size() << "L] -> "
              << (plan.overall_pass ? "PASS" : "FAIL") << "\n"
              << "  HBM/rank: weights=" << fmt_f64(bytes_to_gib(plan.hbm.weights_bytes), 3) << " GiB"
              << " kv=" << fmt_f64(bytes_to_gib(plan.hbm.kv_cache_bytes), 3) << " GiB"
              << " rec=" << fmt_f64(bytes_to_gib(plan.hbm.recurrent_state_bytes), 3) << " GiB"
              << " dsa=" << fmt_f64(bytes_to_gib(plan.hbm.dsa_arena_bytes), 3) << " GiB"
              << " free=" << fmt_f64(bytes_to_gib(plan.hbm.free_headroom_bytes), 3) << " GiB"
              << " (max_kv_tok/rank=" << plan.hbm.max_kv_tokens_per_rank << ")\n"
              << "  ELFs: " << plan.elf_validation.passed_count << "/" << plan.required_elfs.size()
              << (plan.elf_validation.checked ? " validated" : " planned") << "\n"
              << "  Pack: " << plan.pack.mode << " (" << fmt_f64(plan.pack.binding_pct, 2) << "% bound)\n"
              << "  MME:  prefill=" << plan.mme.prefill_shape_count
              << " decode=" << plan.mme.decode_shape_count
              << " unique=" << plan.mme.unique_shape_count << "\n";
    for (const auto& f : plan.failures) {
        std::cout << "  FAILURE: " << f << "\n";
    }
}

static int cmd_plan(const CliOptions& o) {
    UnifiedModelSpec spec{};
    std::string err;
    if (!load_unified_spec(o.model_spec_path, o.variant_id, spec, &err)) {
        std::cerr << "ERROR: " << err << "\n";
        return 2;
    }
    ExecutionPlan plan{};
    build_execution_plan(spec, o.cfg, plan);
    if (o.emit_json) {
        std::cout << emit_plan_json(plan);
    } else {
        print_plan_text(spec, plan);
    }
    return plan.overall_pass ? 0 : 1;
}

// Engine compile front report (plan dsv41-tp4 4a, E2): CPU only, one JSON document on stdout.
static int cmd_engine_compile(const CliOptions& o) {
    banz::CompileReportRequest req{};
    req.spec_path   = o.model_spec_path;
    req.tp          = o.cfg.tp;
    req.rank        = o.rank;
    req.batch_rows  = o.rows;
    req.context_len = o.cfg.context_len;
    req.strict_spec = o.strict_spec;
    const banz::CompileReportResult res = banz::build_compile_report(req);
    std::cout << res.json << "\n";
    return res.exit_code;
}

} // namespace banz_unified

int main(int argc, char** argv) {
    using namespace banz_unified;
    CliOptions o{};
    if (const int stop = parse_cli(argc, argv, o); stop >= 0) return stop;
    if (o.list_levers) return cmd_list_levers(o.emit_json);
    if (o.selftest) return cmd_selftest(o.cfg.tpc_dir, o.emit_json);
    if (o.engine_compile) return cmd_engine_compile(o);
    if (!o.validate_pack_path.empty()) {
        return cmd_validate_pack(o.validate_pack_path, o.model_spec_path, o.variant_id, o.cfg, o.emit_json);
    }
    if (o.model_spec_path.empty()) {
        print_usage(argv[0]);
        return 2;
    }
    return cmd_plan(o);
}
