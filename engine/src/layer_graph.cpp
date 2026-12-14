// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: Declarative Layer Graph Compiler & 3-Tier Zero-Reload Turbo Harness.
// Clean-room Apache-2.0 C++20 implementation.

#include "banz/layer_graph.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <set>
#include <sstream>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>

namespace ge {

namespace {

inline constexpr uint64_t kAlign128 = kSramAlignBytes;
inline constexpr uint64_t kAlign256 = 256ull;

inline uint64_t align_up_u64(uint64_t v, uint64_t a) noexcept {
    return (a <= 1ull) ? v : ((v + a - 1ull) & ~(a - 1ull));
}

inline uint32_t div_ceil_u32(uint32_t a, uint32_t b) noexcept {
    return (b == 0u) ? 0u : ((a + b - 1u) / b);
}

inline uint64_t fnv1a_bytes(const uint8_t* p, size_t n) noexcept {
    uint64_t h = 14695981039346656037ull;
    for (size_t i = 0; i < n; ++i) {
        h ^= static_cast<uint64_t>(p[i]);
        h *= 1099511628211ull;
    }
    return h;
}

inline void set_err(std::string* err_msg, const std::string& msg) {
    if (err_msg) *err_msg = msg;
}

inline bool starts_with(const std::string& s, const char* prefix) noexcept {
    const size_t n = std::strlen(prefix);
    return s.size() >= n && std::memcmp(s.data(), prefix, n) == 0;
}

inline bool contains_u32(const std::vector<uint32_t>& vec, uint32_t v) noexcept {
    return std::find(vec.begin(), vec.end(), v) != vec.end();
}

inline std::string to_lower_ascii(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    for (unsigned char c : s) {
        out.push_back(static_cast<char>(std::tolower(c)));
    }
    return out;
}

inline bool iequals_ascii(const std::string& a, const char* b) noexcept {
    const size_t n = std::strlen(b);
    if (a.size() != n) return false;
    for (size_t i = 0; i < n; ++i) {
        if (std::tolower(static_cast<unsigned char>(a[i])) !=
            std::tolower(static_cast<unsigned char>(b[i]))) {
            return false;
        }
    }
    return true;
}

// ELF extraction delegates directly to `ge::load_tpc_elf_text` (`tpc_elf.hpp`)
// so `.tpc_metadata` (`small_vlm`), exact section names, and `.rodata` warnings stay unified.

// ============================================================================
// Minimal Zero-Dependency Recursive-Descent JSON Parser (`bnzw_loader` style)
// ============================================================================

struct JsonVal {
    using Array  = std::vector<JsonVal>;
    using Object = std::map<std::string, JsonVal>;
    std::variant<std::nullptr_t, bool, int64_t, double, std::string, Array, Object> v = nullptr;

    bool is_bool() const noexcept { return std::holds_alternative<bool>(v); }
    bool is_string() const noexcept { return std::holds_alternative<std::string>(v); }
    bool is_array() const noexcept { return std::holds_alternative<Array>(v); }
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
        const int64_t x = as_i64(-1);
        return x >= 0 ? static_cast<uint32_t>(x) : def;
    }
    uint64_t as_u64(uint64_t def = 0ull) const noexcept {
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
    const Array& as_arr() const { return std::get<Array>(v); }
    const Object& as_obj() const { return std::get<Object>(v); }

    const JsonVal* get(const std::string& key) const noexcept {
        if (!is_object()) return nullptr;
        const auto& obj = as_obj();
        auto it = obj.find(key);
        return it == obj.end() ? nullptr : &it->second;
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
            throw std::runtime_error("layer_graph: trailing bytes after JSON document");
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
            if (++d > kBnzwMaxJsonDepth) {
                throw std::runtime_error("layer_graph: JSON recursion depth exceeds limit (32)");
            }
        }
        ~DepthGuard() { --d; }
    };

    void skip_ws() noexcept {
        while (p_ < end_ && (*p_ == ' ' || *p_ == '\t' || *p_ == '\n' || *p_ == '\r')) ++p_;
    }

    char peek() const {
        if (p_ >= end_) throw std::runtime_error("layer_graph: unexpected EOF in JSON");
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
        throw std::runtime_error(std::string("layer_graph: unexpected JSON token '") + c + "'");
    }

    JsonVal parse_object() {
        DepthGuard guard(depth_);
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
            if (take() != ':') throw std::runtime_error("layer_graph: expected ':' in JSON object");
            JsonVal val = parse_value();
            obj.emplace(std::move(key), std::move(val));
            skip_ws();
            const char c = take();
            if (c == '}') break;
            if (c != ',') throw std::runtime_error("layer_graph: expected ',' or '}' in JSON object");
        }
        return JsonVal{std::move(obj)};
    }

    JsonVal parse_array() {
        DepthGuard guard(depth_);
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
            if (c != ',') throw std::runtime_error("layer_graph: expected ',' or ']' in JSON array");
        }
        return JsonVal{std::move(arr)};
    }

    std::string parse_string() {
        if (take() != '"') throw std::runtime_error("layer_graph: expected '\"' in JSON string");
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
                        if (end_ - p_ < 4) throw std::runtime_error("layer_graph: truncated \\u escape");
                        unsigned code = 0u;
                        for (int i = 0; i < 4; ++i) {
                            const char h = take();
                            code <<= 4;
                            if (h >= '0' && h <= '9') code |= static_cast<unsigned>(h - '0');
                            else if (h >= 'a' && h <= 'f') code |= static_cast<unsigned>(10 + h - 'a');
                            else if (h >= 'A' && h <= 'F') code |= static_cast<unsigned>(10 + h - 'A');
                            else throw std::runtime_error("layer_graph: invalid hex in \\u escape");
                        }
                        out.push_back(code < 0x80u ? static_cast<char>(code) : '?');
                        break;
                    }
                    default:
                        throw std::runtime_error("layer_graph: invalid JSON escape sequence");
                }
            } else {
                out.push_back(c);
            }
        }
        throw std::runtime_error("layer_graph: unterminated JSON string");
    }

    JsonVal parse_bool() {
        if (end_ - p_ >= 4 && std::memcmp(p_, "true", 4) == 0) {
            p_ += 4;
            return JsonVal{true};
        }
        if (end_ - p_ >= 5 && std::memcmp(p_, "false", 5) == 0) {
            p_ += 5;
            return JsonVal{false};
        }
        throw std::runtime_error("layer_graph: invalid JSON boolean");
    }

    JsonVal parse_null() {
        if (end_ - p_ >= 4 && std::memcmp(p_, "null", 4) == 0) {
            p_ += 4;
            return JsonVal{nullptr};
        }
        throw std::runtime_error("layer_graph: invalid JSON null");
    }

    JsonVal parse_number() {
        const char* start = p_;
        if (p_ < end_ && *p_ == '-') ++p_;
        bool is_float = false;
        while (p_ < end_ && *p_ >= '0' && *p_ <= '9') ++p_;
        if (p_ < end_ && *p_ == '.') {
            is_float = true;
            ++p_;
            while (p_ < end_ && *p_ >= '0' && *p_ <= '9') ++p_;
        }
        if (p_ < end_ && (*p_ == 'e' || *p_ == 'E')) {
            is_float = true;
            ++p_;
            if (p_ < end_ && (*p_ == '+' || *p_ == '-')) ++p_;
            while (p_ < end_ && *p_ >= '0' && *p_ <= '9') ++p_;
        }
        const std::string token(start, static_cast<size_t>(p_ - start));
        if (token.empty() || token == "-") {
            throw std::runtime_error("layer_graph: malformed JSON number");
        }
        if (is_float) {
            return JsonVal{std::stod(token)};
        }
        return JsonVal{static_cast<int64_t>(std::stoll(token))};
    }
};

std::vector<uint32_t> read_u32_array(const JsonVal* parent, const std::string& key) {
    std::vector<uint32_t> out;
    if (!parent) return out;
    const JsonVal* arr = parent->get(key);
    if (!arr || !arr->is_array()) return out;
    out.reserve(arr->as_arr().size());
    for (const auto& el : arr->as_arr()) {
        out.push_back(el.as_u32());
    }
    return out;
}

std::vector<int32_t> read_i32_array(const JsonVal* parent, const std::string& key) {
    std::vector<int32_t> out;
    if (!parent) return out;
    const JsonVal* arr = parent->get(key);
    if (!arr || !arr->is_array()) return out;
    out.reserve(arr->as_arr().size());
    for (const auto& el : arr->as_arr()) {
        out.push_back(static_cast<int32_t>(el.as_i64()));
    }
    return out;
}

std::vector<std::string> read_str_array(const JsonVal* parent, const std::string& key) {
    std::vector<std::string> out;
    if (!parent) return out;
    const JsonVal* arr = parent->get(key);
    if (!arr || !arr->is_array()) return out;
    out.reserve(arr->as_arr().size());
    for (const auto& el : arr->as_arr()) {
        out.push_back(el.as_str());
    }
    return out;
}

// ============================================================================
// Gaudi 2 Hardware Roofline & Footprint Helpers
// ============================================================================

struct Gaudi2RooflineHw {
    double mme_bf16_tflops       = 180.0;
    double mme_fp8_tflops        = 280.0;
    double hbm_bw_gbps           = 2100.0;
    double hbm_l0cd_gain         = 1.04;  // ~4% effective HBM BW gain when l0cd bypasses L0 thrashing
    double sram_bw_gbps          = 6000.0;
    double tpc_bw_gbps           = 1800.0;
    double tpc_streaming_bw_gbps = 1750.0;
    double tpc_launch_us         = 1.45;
    double tpc_b2b_launch_us     = 0.75;
    double mme_launch_us         = 1.15;
    double mme_b2b_launch_us     = 0.65;
    double moe_mme_setup_us      = 6.0;
    double moe_tpc_setup_us      = 1.2;
    double hccl_base_us          = 65.0;
    double hccl_bw_gbps          = 55.0;
};

double weight_bytes_per_param(const std::string& dtype) noexcept {
    if (dtype == "FP4_E2M1" || dtype == "MXFP4" || dtype == "NVFP4") return 0.5625; // 4-bit packed + block scale
    if (starts_with(dtype, "INT4")) return 0.5625;
    if (starts_with(dtype, "F8_") || starts_with(dtype, "FP8")) return 1.015625; // 8-bit + block scale
    if (dtype == "BF16" || dtype == "FP16") return 2.0;
    if (dtype == "FP32") return 4.0;
    return 2.0;
}

double kv_bytes_per_elem(const std::string& kv_dtype) noexcept {
    if (starts_with(kv_dtype, "int4_symmetric_group32")) return 0.625; // 0.5B nibble + 4B FP32 scale / 32
    if (starts_with(kv_dtype, "int4_symmetric_group256")) return 0.515625;
    if (starts_with(kv_dtype, "fp8")) return 1.0;
    return 2.0;
}

MmeDType select_mme_dtype(const std::string& quant_hint) noexcept {
    const std::string low = to_lower_ascii(quant_hint);
    if (low.find("bf16_dense") != std::string::npos ||
        low.find("bf16_gdn") != std::string::npos ||
        low.find("compressed_tensors") != std::string::npos) {
        return MmeDType::BF16;
    }
    if (low.find("fp8_dense") != std::string::npos) {
        return MmeDType::FP8_143;
    }
    if (low.find("fp8_e4m3_experts") != std::string::npos ||
        low.find("fp8_e4m3fnuz_experts") != std::string::npos) {
        return MmeDType::BF16;
    }
    if (low.find("fp8") != std::string::npos ||
        low.find("f8_") != std::string::npos) {
        return MmeDType::FP8_143;
    }
    return MmeDType::BF16;
}

double estimate_mme_gemm_us(uint32_t m,
                            uint32_t k,
                            uint32_t n,
                            MmeDType dtype,
                            bool weights_in_sram,
                            bool l0cd,
                            bool b2b_no_fence,
                            double* out_flops,
                            uint64_t* out_hbm_bytes) noexcept {
    const Gaudi2RooflineHw hw{};
    const double flops = 2.0 * static_cast<double>(m) * static_cast<double>(k) * static_cast<double>(n);
    const double w_bpp = (dtype == MmeDType::FP8_143 || dtype == MmeDType::FP8_152) ? 1.0 : 2.0;
    const double w_bytes = static_cast<double>(k) * static_cast<double>(n) * w_bpp;
    const double act_bytes =
        static_cast<double>(m) * (static_cast<double>(k) + static_cast<double>(n)) * 2.0;
    const double total_bytes = w_bytes + act_bytes;
    const double peak_tflops =
        (dtype == MmeDType::FP8_143 || dtype == MmeDType::FP8_152) ? hw.mme_fp8_tflops : hw.mme_bf16_tflops;
    const double eff_bw = (weights_in_sram ? hw.sram_bw_gbps : hw.hbm_bw_gbps) *
                          (l0cd ? hw.hbm_l0cd_gain : 1.0);
    const double compute_us = (flops / (peak_tflops * 1e12)) * 1e6;
    const double bw_us      = (total_bytes / (eff_bw * 1e9)) * 1e6;
    const double launch_us  = b2b_no_fence ? hw.mme_b2b_launch_us : hw.mme_launch_us;
    if (out_flops) *out_flops = flops;
    if (out_hbm_bytes) *out_hbm_bytes = static_cast<uint64_t>(total_bytes);
    return std::max(compute_us, bw_us) + launch_us;
}

double estimate_tpc_us(uint64_t bytes_touched,
                       double extra_compute_us,
                       bool l0cd,
                       bool b2b_no_fence) noexcept {
    const Gaudi2RooflineHw hw{};
    const double eff_bw = hw.tpc_bw_gbps * (l0cd ? hw.hbm_l0cd_gain : 1.0);
    const double bw_us = (static_cast<double>(bytes_touched) / (eff_bw * 1e9)) * 1e6;
    const double launch_us = b2b_no_fence ? hw.tpc_b2b_launch_us : hw.tpc_launch_us;
    return std::max(bw_us, extra_compute_us) + launch_us;
}

// Per-layer per-rank weight byte estimator (reflects TP/EP sharding + host_ram_only Engram).
uint64_t estimate_layer_weight_bytes_per_rank(const ModelGraphSpec& spec,
                                              uint32_t layer_id,
                                              uint32_t tp) noexcept {
    const double H = static_cast<double>(spec.hidden_size);
    const MmeDType dense_dt_est = select_mme_dtype(spec.hf_quantization);
    const double dense_bpp = (dense_dt_est == MmeDType::FP8_143) ? 1.015625 : 2.0;

    double total_bytes = 0.0;

    // 1) Token mixer weights
    if (spec.is_recurrent_layer(layer_id)) {
        const double nh_v = static_cast<double>(spec.recurrent.num_heads);
        const double nh_k = static_cast<double>(spec.recurrent.num_key_heads > 0u
                                                    ? spec.recurrent.num_key_heads
                                                    : spec.recurrent.num_heads);
        const double hd_k = static_cast<double>(spec.recurrent.head_dim);
        const double hd_v = static_cast<double>(spec.recurrent.value_head_dim > 0u
                                                    ? spec.recurrent.value_head_dim
                                                    : spec.recurrent.head_dim);
        const double qkv_dim = 2.0 * nh_k * hd_k + nh_v * hd_v;
        const double v_dim   = nh_v * hd_v;
        double sharded = 0.0;
        if (iequals_ascii(spec.recurrent.kind, "gdn")) {
            // Asymmetric GDN: in_proj_qkv + in_proj_z + in_proj_a/b + out_proj
            sharded = (H * (qkv_dim + v_dim + 2.0 * nh_v) + v_dim * H) * dense_bpp / static_cast<double>(tp);
        } else {
            // KDA: q/k/v + b_proj + f_b/g_b (rank 128) + o_proj (f_a/g_a replicated)
            sharded = (H * (3.0 * v_dim + nh_v) + 2.0 * 128.0 * v_dim + v_dim * H) * dense_bpp / static_cast<double>(tp)
                      + (2.0 * 128.0 * H) * dense_bpp;
        }
        const double rep = (qkv_dim * static_cast<double>(spec.recurrent.short_conv_kernel_size) +
                            4.0 * nh_v) *
                           2.0;
        total_bytes += sharded + rep;
    } else if (spec.is_attention_layer(layer_id)) {
        const bool is_mla = (spec.attention.q_lora_rank > 0u || spec.attention.kv_lora_rank > 0u);
        if (is_mla) {
            const double q_lora  = static_cast<double>(spec.attention.q_lora_rank);
            const double kv_lora = static_cast<double>(spec.attention.kv_lora_rank);
            const double n_heads = static_cast<double>(spec.attention.num_attention_heads);
            const double qk_hd   = static_cast<double>(spec.attention.qk_nope_head_dim +
                                                       spec.attention.qk_rope_head_dim);
            const double v_hd    = static_cast<double>(spec.attention.v_head_dim > 0u
                                                           ? spec.attention.v_head_dim
                                                           : qk_hd);
            // Replicated q_a_proj + kv_a_proj
            total_bytes += H * (q_lora + kv_lora + static_cast<double>(spec.attention.qk_rope_head_dim)) * dense_bpp;
            // Sharded q_b_proj + kv_b_proj + o_proj
            const double sharded =
                (q_lora * n_heads * qk_hd + kv_lora * n_heads * (qk_hd + v_hd) + n_heads * v_hd * H) *
                dense_bpp / static_cast<double>(tp);
            total_bytes += sharded;
            if (spec.is_sparse_layer(layer_id) && spec.attention.sparse_indexer.enabled) {
                const double idx_dim = static_cast<double>(spec.attention.sparse_indexer.num_heads) *
                                       static_cast<double>(spec.attention.sparse_indexer.head_dim);
                total_bytes += (2.0 * H * idx_dim) * 2.0;
            }
        } else {
            const double nq = static_cast<double>(spec.attention.num_attention_heads);
            const double nk = static_cast<double>(spec.attention.num_key_value_heads);
            const double hd = static_cast<double>(spec.attention.head_dim);
            const double q_mult = spec.attention.attention_output_gate ? 2.0 : 1.0;
            const double qkv_o = (q_mult * nq * hd * H + 2.0 * nk * hd * H + nq * hd * H) *
                                 dense_bpp / static_cast<double>(tp);
            total_bytes += qkv_o;
        }
    }

    // 2) FFN weights (Dense vs MoE)
    if (spec.is_moe_layer(layer_id) && spec.ffn.moe.enabled) {
        const double e_bpp = weight_bytes_per_param(spec.ffn.moe.expert_weight_dtype);
        const double moe_i = static_cast<double>(spec.ffn.moe.moe_intermediate_size);
        const double n_exp = static_cast<double>(spec.ffn.moe.n_routed_experts);
        // Sharded across TP (either column/row TP sharded experts or EP local experts)
        total_bytes += (n_exp * 3.0 * H * moe_i * e_bpp) / static_cast<double>(tp);
        if (spec.ffn.moe.n_shared_experts > 0u) {
            const double sh_i = static_cast<double>(spec.ffn.moe.shared_intermediate_size > 0u
                                                        ? spec.ffn.moe.shared_intermediate_size
                                                        : spec.ffn.moe.moe_intermediate_size);
            total_bytes +=
                (static_cast<double>(spec.ffn.moe.n_shared_experts) * 3.0 * H * sh_i * dense_bpp) /
                static_cast<double>(tp);
        }
        // Router gate weights (replicated FP32)
        total_bytes += H * n_exp * 4.0;
    } else {
        const double d_i = static_cast<double>(spec.ffn.dense_intermediate_size);
        total_bytes += (3.0 * H * d_i * dense_bpp) / static_cast<double>(tp);
    }

    // 3) Norms, mHC matrices, and small Engram projection weights (host table is 0B HBM!)
    total_bytes += 4.0 * H * 4.0;
    if (spec.residual.kind == "mHC") {
        total_bytes += static_cast<double>(spec.residual.hc_mult) * H * 8.0;
    }
    if (spec.is_engram_layer(layer_id) && spec.engram.enabled) {
        // Small replicated key/value projections only; large N-gram table stays in host RAM!
        const double eng_d = static_cast<double>(spec.engram.num_heads * spec.engram.head_dim);
        total_bytes += (2.0 * eng_d * H) * 2.0;
    }

    return align_up_u64(static_cast<uint64_t>(total_bytes), kAlign256);
}

uint64_t estimate_embed_lm_head_bytes_per_rank(const ModelGraphSpec& spec,
                                               uint32_t tp,
                                               TurboMode mode,
                                               bool synthetic_tie_embed) noexcept {
    const double V = static_cast<double>(spec.vocab_size);
    const double H = static_cast<double>(spec.hidden_size);
    const double full_table = V * H * 2.0; // BF16
    if (mode == TurboMode::Tier1Synthetic2Layer && synthetic_tie_embed) {
        // Compact synthetic benchmark mode: tie sharded vocab table on-card (~0.3-0.5 GiB)
        return align_up_u64(static_cast<uint64_t>(full_table / static_cast<double>(tp)), kAlign256);
    }
    if (spec.tie_word_embeddings) {
        // Replicated embed tied with LM head (or sharded LM head)
        return align_up_u64(static_cast<uint64_t>(full_table / static_cast<double>(tp)), kAlign256);
    }
    // Replicated embed_tokens + TP-sharded column_parallel lm_head
    const double embed_bytes  = full_table;
    const double lmhead_bytes = full_table / static_cast<double>(tp);
    return align_up_u64(static_cast<uint64_t>(embed_bytes + lmhead_bytes), kAlign256);
}

uint64_t estimate_engram_host_ram_bytes(const ModelGraphSpec& spec) noexcept {
    if (!spec.engram.enabled || spec.engram.layers.empty()) return 0ull;
    if (spec.engram.total_ngram_rows > 0ull) {
        return spec.engram.total_ngram_rows * static_cast<uint64_t>(spec.engram.packed_row_bytes);
    }
    // Reference host-RAM N-gram table sizing: layers * hash_cols * 65536 rows * packed_row_bytes
    const uint64_t rows_per_col = 65536ull;
    return static_cast<uint64_t>(spec.engram.layers.size()) *
           static_cast<uint64_t>(spec.engram.hash_cols) *
           rows_per_col *
           static_cast<uint64_t>(spec.engram.packed_row_bytes);
}

void add_timing_category(OpCategoryTimingUs& acc, LayerOpKind kind, double us) noexcept {
    switch (kind) {
        case LayerOpKind::OpEmbed:                 acc.embed_us += us; break;
        case LayerOpKind::OpNorm:                  acc.norm_us += us; break;
        case LayerOpKind::OpMmeGemm:               acc.mme_gemm_us += us; break;
        case LayerOpKind::OpRecurrent:             acc.recurrent_us += us; break;
        case LayerOpKind::OpAttention:             acc.attention_us += us; break;
        case LayerOpKind::OpMoeDispatch:           acc.moe_us += us; break;
        case LayerOpKind::OpEngramPrefetchAndFuse: acc.engram_us += us; break;
        case LayerOpKind::OpMhcResidual:           acc.mhc_us += us; break;
        case LayerOpKind::OpCollective:            acc.collective_us += us; break;
        case LayerOpKind::OpEdmaPrefetch:          acc.edma_us += us; break;
        case LayerOpKind::OpSampleOrUnmask:        acc.sample_or_unmask_us += us; break;
    }
}

uint64_t splitmix64_next(uint64_t& state) noexcept {
    uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

uint16_t float_to_bf16_rne_local(float f) noexcept {
    uint32_t u = 0u;
    std::memcpy(&u, &f, sizeof(u));
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

} // namespace

// ============================================================================
// Canonical 29-Kernel Registry Implementation (+ optional W4 kernels)
// ============================================================================

bool is_canonical_tpc_kernel(const std::string& name) noexcept {
    for (const char* k : kCanonicalTpcKernels) {
        if (name == k) return true;
    }
    return false;
}

bool is_optional_tpc_kernel(const std::string& name) noexcept {
    for (const char* k : kOptionalTpcKernels) {
        if (name == k) return true;
    }
    return false;
}

bool is_known_tpc_kernel(const std::string& name) noexcept {
    return is_canonical_tpc_kernel(name) || is_optional_tpc_kernel(name);
}

TpcKernelRegistry::TpcKernelRegistry() {
    for (const char* k : kCanonicalTpcKernels) {
        TpcKernelSlot slot{};
        slot.name = k;
        slots_.emplace(slot.name, std::move(slot));
    }
}

bool TpcKernelRegistry::contains(const std::string& name) const noexcept {
    return slots_.find(name) != slots_.end();
}

const TpcKernelSlot* TpcKernelRegistry::find(const std::string& name) const noexcept {
    auto it = slots_.find(name);
    return it == slots_.end() ? nullptr : &it->second;
}

size_t TpcKernelRegistry::loaded_count() const noexcept {
    size_t n = 0u;
    for (const auto& kv : slots_) {
        if (kv.second.loaded) ++n;
    }
    return n;
}

uint64_t TpcKernelRegistry::compute_code_hash(const TpcKernelImage& img) noexcept {
    return fnv1a_bytes(img.text_bytes.data(), img.text_bytes.size());
}

bool TpcKernelRegistry::reload_from_dir(const std::string& elf_dir,
                                        const std::vector<std::string>& only_kernels,
                                        uint64_t kernel_hbm_base_va,
                                        size_t* out_reloaded_count,
                                        std::string* err_msg,
                                        DirectScalCard* card) {
    const bool full_reload = only_kernels.empty();
    std::vector<std::string> targets;
    if (full_reload) {
        targets.reserve(slots_.size());
        for (const auto& kv : slots_) targets.push_back(kv.first);
    } else {
        targets = only_kernels;
    }

    // Stage all updates into a temporary copy so partial failures leave slots_ untouched.
    auto staged = slots_;
    uint64_t next_free_va = align_up_u64(kernel_hbm_base_va, kAlign256);
    if (!full_reload) {
        for (const auto& kv : staged) {
            if (kv.second.loaded && kv.second.hbm_va != 0ull) {
                const uint64_t slot_end =
                    align_up_u64(kv.second.hbm_va + kv.second.padded_bytes, kAlign256);
                if (slot_end > next_free_va) {
                    next_free_va = slot_end;
                }
            }
        }
    }

    size_t reloaded = 0u;
    const uint64_t next_epoch = reload_epoch_ + 1ull;

    for (const std::string& name : targets) {
        auto it = staged.find(name);
        if (it == staged.end()) {
            if (is_optional_tpc_kernel(name)) {
                TpcKernelSlot opt_slot{};
                opt_slot.name = name;
                it = staged.emplace(name, std::move(opt_slot)).first;
            } else {
                set_err(err_msg, "Unknown TPC kernel requested for hot-reload: " + name);
                return false;
            }
        }
        const std::string obj_path = elf_dir + "/" + name + ".o";
        auto img = load_tpc_elf_text(obj_path, name);
        if (!img.has_value()) {
            set_err(err_msg, "Failed to extract ELF .text from: " + obj_path);
            return false;
        }
        TpcKernelSlot& slot = it->second;
        const uint32_t new_padded = static_cast<uint32_t>(img->text_bytes.size());
        uint64_t target_va = 0ull;
        if (!full_reload && slot.loaded && slot.hbm_va != 0ull && new_padded <= slot.padded_bytes) {
            // Reuse existing non-overlapping HBM VA slot in-place when new binary fits.
            target_va = slot.hbm_va;
        } else {
            target_va = next_free_va;
            next_free_va = align_up_u64(next_free_va + new_padded, kAlign256);
        }

        const uint64_t hash = compute_code_hash(*img);
        slot.loaded         = true;
        slot.raw_text_bytes = img->raw_size;
        slot.padded_bytes   = new_padded;
        slot.hbm_va         = target_va;
        slot.fnv1a_hash     = hash;
        slot.code_hash      = hash;
        slot.reload_epoch   = next_epoch;
        slot.image          = std::move(*img);
        ++reloaded;
    }

    // On full directory reload, also opportunistically load any optional `.o` ELFs that exist.
    if (full_reload) {
        for (const char* opt_name : kOptionalTpcKernels) {
            const std::string name(opt_name);
            const std::string obj_path = elf_dir + "/" + name + ".o";
            auto img = load_tpc_elf_text(obj_path, name);
            if (!img.has_value()) continue;
            TpcKernelSlot& slot = staged[name];
            const uint64_t hash = compute_code_hash(*img);
            slot.name           = name;
            slot.loaded         = true;
            slot.raw_text_bytes = img->raw_size;
            slot.padded_bytes   = static_cast<uint32_t>(img->text_bytes.size());
            slot.hbm_va         = next_free_va;
            next_free_va        = align_up_u64(next_free_va + slot.padded_bytes, kAlign256);
            slot.fnv1a_hash     = hash;
            slot.code_hash      = hash;
            slot.reload_epoch   = next_epoch;
            slot.image          = std::move(*img);
            ++reloaded;
        }
    }

    slots_ = std::move(staged);
    reload_epoch_ = next_epoch;
    if (card != nullptr && reloaded > 0u) {
        card->invalidate_tpc_icache();
    }
    if (out_reloaded_count) *out_reloaded_count = reloaded;
    return true;
}

bool TpcKernelRegistry::register_image(const TpcKernelImage& img,
                                       uint64_t hbm_va,
                                       std::string* err_msg,
                                       DirectScalCard* card) {
    auto it = slots_.find(img.name);
    if (it == slots_.end()) {
        if (is_optional_tpc_kernel(img.name)) {
            TpcKernelSlot opt_slot{};
            opt_slot.name = img.name;
            it = slots_.emplace(img.name, std::move(opt_slot)).first;
        } else {
            set_err(err_msg, "Cannot register non-canonical TPC kernel: " + img.name);
            return false;
        }
    }
    ++reload_epoch_;
    TpcKernelSlot& slot = it->second;
    const uint64_t hash = compute_code_hash(img);
    slot.loaded         = true;
    slot.raw_text_bytes = img.raw_size;
    slot.padded_bytes   = static_cast<uint32_t>(img.text_bytes.size());
    slot.hbm_va         = align_up_u64(hbm_va, kAlign256);
    slot.fnv1a_hash     = hash;
    slot.code_hash      = hash;
    slot.reload_epoch   = reload_epoch_;
    slot.image          = img;
    if (card != nullptr) {
        card->invalidate_tpc_icache();
    }
    return true;
}

// ============================================================================
// String Format Helpers
// ============================================================================

const char* turbo_mode_name(TurboMode mode) noexcept {
    switch (mode) {
        case TurboMode::Tier1Synthetic2Layer:  return "Tier1Synthetic2Layer";
        case TurboMode::Tier2Real2LayerParity: return "Tier2Real2LayerParity";
        case TurboMode::Tier3FullResident:     return "Tier3FullResident";
    }
    return "UnknownTurboMode";
}

const char* layer_op_kind_name(LayerOpKind kind) noexcept {
    switch (kind) {
        case LayerOpKind::OpEmbed:                 return "OpEmbed";
        case LayerOpKind::OpNorm:                  return "OpNorm";
        case LayerOpKind::OpMmeGemm:               return "OpMmeGemm";
        case LayerOpKind::OpRecurrent:             return "OpRecurrent";
        case LayerOpKind::OpAttention:             return "OpAttention";
        case LayerOpKind::OpMoeDispatch:           return "OpMoeDispatch";
        case LayerOpKind::OpEngramPrefetchAndFuse: return "OpEngramPrefetchAndFuse";
        case LayerOpKind::OpMhcResidual:           return "OpMhcResidual";
        case LayerOpKind::OpCollective:            return "OpCollective";
        case LayerOpKind::OpEdmaPrefetch:          return "OpEdmaPrefetch";
        case LayerOpKind::OpSampleOrUnmask:        return "OpSampleOrUnmask";
    }
    return "UnknownOp";
}

// ============================================================================
// ModelGraphSpec Queries & JSON Parsing
// ============================================================================

bool ModelGraphSpec::is_attention_layer(uint32_t layer_id) const noexcept {
    return contains_u32(layer_schedule.attention_layers, layer_id);
}

bool ModelGraphSpec::is_sliding_layer(uint32_t layer_id) const noexcept {
    return contains_u32(layer_schedule.sliding_attention_layers, layer_id);
}

bool ModelGraphSpec::is_sparse_layer(uint32_t layer_id) const noexcept {
    return contains_u32(layer_schedule.sparse_attention_layers, layer_id);
}

bool ModelGraphSpec::is_recurrent_layer(uint32_t layer_id) const noexcept {
    return contains_u32(layer_schedule.recurrent_layers, layer_id);
}

bool ModelGraphSpec::is_moe_layer(uint32_t layer_id) const noexcept {
    return contains_u32(layer_schedule.ffn_moe_layers, layer_id);
}

bool ModelGraphSpec::is_engram_layer(uint32_t layer_id) const noexcept {
    return contains_u32(layer_schedule.engram_layers, layer_id) ||
           contains_u32(engram.layers, layer_id);
}

bool ModelGraphSpec::supports_tp(uint32_t tp) const noexcept {
    return contains_u32(sharding.supported_tp, tp);
}

bool ModelGraphSpec::parse_json(const std::string& json_text,
                                ModelGraphSpec& out_spec,
                                std::string* err_msg) {
    out_spec = ModelGraphSpec{};
    JsonVal root;
    try {
        JsonParser parser(json_text.data(), json_text.size());
        root = parser.parse();
    } catch (const std::exception& ex) {
        set_err(err_msg, ex.what());
        return false;
    }

    if (!root.is_object()) {
        set_err(err_msg, "layer_graph: root JSON value must be an object");
        return false;
    }

    const JsonVal* sv = root.get("schema_version");
    out_spec.schema_version = sv ? sv->as_u32(0u) : 0u;
    if (out_spec.schema_version != 1u) {
        set_err(err_msg, "layer_graph: unsupported schema_version (expected 1)");
        return false;
    }

    if (const auto* v = root.get("model_id")) out_spec.model_id = v->as_str();
    if (const auto* v = root.get("family"))   out_spec.family   = v->as_str();
    if (out_spec.model_id.empty()) {
        set_err(err_msg, "layer_graph: missing required model_id");
        return false;
    }

    if (const JsonVal* hf = root.get("hf_reference"); hf && hf->is_object()) {
        if (const auto* v = hf->get("model_type"))       out_spec.hf_model_type     = v->as_str();
        if (const auto* v = hf->get("quantization"))     out_spec.hf_quantization   = v->as_str();
        if (const auto* v = hf->get("multimodal_vision")) out_spec.multimodal_vision = v->as_bool();
    }

    const JsonVal* arch = root.get("architecture");
    if (!arch || !arch->is_object()) {
        set_err(err_msg, "layer_graph: missing required architecture block");
        return false;
    }
    if (const auto* v = arch->get("hidden_size"))             out_spec.hidden_size             = v->as_u32();
    if (const auto* v = arch->get("num_hidden_layers"))       out_spec.num_hidden_layers       = v->as_u32();
    if (const auto* v = arch->get("vocab_size"))              out_spec.vocab_size              = v->as_u32();
    if (const auto* v = arch->get("max_position_embeddings")) out_spec.max_position_embeddings = v->as_u32();
    if (const auto* v = arch->get("tie_word_embeddings"))     out_spec.tie_word_embeddings     = v->as_bool();
    if (const auto* v = arch->get("pad_token_id"))            out_spec.pad_token_id            = static_cast<int32_t>(v->as_i64());
    out_spec.eos_token_ids = read_i32_array(arch, "eos_token_ids");

    if (out_spec.hidden_size < 128u || out_spec.num_hidden_layers == 0u || out_spec.vocab_size < 256u) {
        set_err(err_msg, "layer_graph: invalid architecture dimensions");
        return false;
    }

    if (const JsonVal* prim = root.get("primitives"); prim && prim->is_object()) {
        if (const auto* v = prim->get("norm"))        out_spec.prim_norm        = v->as_str();
        out_spec.prim_token_mixer = read_str_array(prim, "token_mixer");
        out_spec.prim_ffn         = read_str_array(prim, "ffn");
        if (const auto* v = prim->get("engram"))      out_spec.prim_engram      = v->as_str("None");
        if (const auto* v = prim->get("residual"))    out_spec.prim_residual    = v->as_str("Residual(Std)");
        if (const auto* v = prim->get("decode_loop")) out_spec.prim_decode_loop = v->as_str("DecodeLoop(Autoregressive)");
    }

    const JsonVal* dims = root.get("dimensions");
    if (!dims || !dims->is_object()) {
        set_err(err_msg, "layer_graph: missing required dimensions block");
        return false;
    }

    if (const JsonVal* n = dims->get("norm"); n && n->is_object()) {
        if (const auto* v = n->get("type"))         out_spec.norm.type         = v->as_str("RMSNorm");
        if (const auto* v = n->get("eps"))          out_spec.norm.eps          = v->as_f64(1e-6);
        if (const auto* v = n->get("placement"))    out_spec.norm.placement    = v->as_str("pre");
        if (const auto* v = n->get("qk_norm"))      out_spec.norm.qk_norm      = v->as_bool(false);
        if (const auto* v = n->get("qk_norm_type")) out_spec.norm.qk_norm_type = v->as_str("none");
    }

    if (const JsonVal* a = dims->get("attention"); a && a->is_object()) {
        if (const auto* v = a->get("kind"))                  out_spec.attention.kind                  = v->as_str("Causal");
        if (const auto* v = a->get("num_attention_heads"))   out_spec.attention.num_attention_heads   = v->as_u32(32u);
        if (const auto* v = a->get("num_key_value_heads"))   out_spec.attention.num_key_value_heads   = v->as_u32(8u);
        if (const auto* v = a->get("head_dim"))              out_spec.attention.head_dim              = v->as_u32(0u);
        if (const auto* v = a->get("q_lora_rank"))           out_spec.attention.q_lora_rank           = v->as_u32(0u);
        if (const auto* v = a->get("kv_lora_rank"))          out_spec.attention.kv_lora_rank          = v->as_u32(0u);
        if (const auto* v = a->get("qk_nope_head_dim"))      out_spec.attention.qk_nope_head_dim      = v->as_u32(0u);
        if (const auto* v = a->get("qk_rope_head_dim"))      out_spec.attention.qk_rope_head_dim      = v->as_u32(0u);
        if (const auto* v = a->get("v_head_dim"))            out_spec.attention.v_head_dim            = v->as_u32(0u);
        if (const auto* v = a->get("mla_use_nope"))          out_spec.attention.mla_use_nope          = v->as_bool(false);
        if (const auto* v = a->get("attention_bias"))        out_spec.attention.attention_bias        = v->as_bool(false);
        if (const auto* v = a->get("attention_output_gate")) out_spec.attention.attention_output_gate = v->as_bool(false);
        if (const auto* v = a->get("output_gate_type"))      out_spec.attention.output_gate_type      = v->as_str();
        else if (const auto* v2 = a->get("output_gate"))     out_spec.attention.output_gate_type      = v2->as_str();
        if (out_spec.attention.attention_output_gate && out_spec.attention.output_gate_type.empty()) {
            out_spec.attention.output_gate_type = "sigmoid";
        }
        if (const auto* v = a->get("sliding_window_size"))   out_spec.attention.sliding_window_size   = v->as_u32(0u);

        if (const JsonVal* r = a->get("rope"); r && r->is_object()) {
            if (const auto* v = r->get("enabled"))               out_spec.attention.rope.enabled               = v->as_bool(true);
            if (const auto* v = r->get("theta"))                 out_spec.attention.rope.theta                 = v->as_f64(10000.0);
            if (const auto* v = r->get("rotary_dim"))            out_spec.attention.rope.rotary_dim            = v->as_u32(0u);
            if (const auto* v = r->get("partial_rotary_factor")) out_spec.attention.rope.partial_rotary_factor = v->as_f64(1.0);
            if (const auto* v = r->get("interleaved"))           out_spec.attention.rope.interleaved           = v->as_bool(false);
        }

        if (const JsonVal* si = a->get("sparse_indexer"); si && si->is_object()) {
            if (const auto* v = si->get("enabled"))                  out_spec.attention.sparse_indexer.enabled                  = v->as_bool(false);
            if (const auto* v = si->get("kind"))                     out_spec.attention.sparse_indexer.kind                     = v->as_str("dsa_lightning");
            if (const auto* v = si->get("num_heads"))                out_spec.attention.sparse_indexer.num_heads                = v->as_u32(32u);
            if (const auto* v = si->get("num_kv_heads"))             out_spec.attention.sparse_indexer.num_kv_heads             = v->as_u32(0u);
            if (const auto* v = si->get("head_dim"))                 out_spec.attention.sparse_indexer.head_dim                 = v->as_u32(128u);
            if (const auto* v = si->get("topk_tokens"))              out_spec.attention.sparse_indexer.topk_tokens              = v->as_u32(0u);
            if (const auto* v = si->get("topk_blocks"))              out_spec.attention.sparse_indexer.topk_blocks              = v->as_u32(0u);
            if (const auto* v = si->get("block_size"))               out_spec.attention.sparse_indexer.block_size               = v->as_u32(128u);
            if (const auto* v = si->get("kpool"))                    out_spec.attention.sparse_indexer.kpool                    = v->as_u32(4u);
            if (const auto* v = si->get("kpool_compress"))           out_spec.attention.sparse_indexer.kpool_compress           = v->as_bool(false);
            if (const auto* v = si->get("kpool_always_select_tail")) out_spec.attention.sparse_indexer.kpool_always_select_tail = v->as_bool(false);
            if (const auto* v = si->get("local_blocks"))             out_spec.attention.sparse_indexer.local_blocks             = v->as_u32(0u);
            if (const auto* v = si->get("init_blocks"))              out_spec.attention.sparse_indexer.init_blocks              = v->as_u32(0u);
            if (const auto* v = si->get("score_type"))               out_spec.attention.sparse_indexer.score_type               = v->as_str("relu_dot");
        }

        if (const JsonVal* bdm = a->get("block_diffusion_mask"); bdm && bdm->is_object()) {
            if (const auto* v = bdm->get("intra_block_bidirectional")) out_spec.attention.block_diffusion_mask.intra_block_bidirectional = v->as_bool(true);
            if (const auto* v = bdm->get("inter_block_causal"))        out_spec.attention.block_diffusion_mask.inter_block_causal        = v->as_bool(true);
            if (const auto* v = bdm->get("block_size"))                out_spec.attention.block_diffusion_mask.block_size                = v->as_u32(32u);
        }
    }

    if (const JsonVal* rec = dims->get("recurrent"); rec && rec->is_object()) {
        if (const auto* v = rec->get("enabled"))                 out_spec.recurrent.enabled                 = v->as_bool(false);
        if (const auto* v = rec->get("kind"))                    out_spec.recurrent.kind                    = v->as_str("KDA");
        if (const auto* v = rec->get("num_heads"))               out_spec.recurrent.num_heads               = v->as_u32(0u);
        if (const auto* v = rec->get("num_key_heads"))           out_spec.recurrent.num_key_heads           = v->as_u32(0u);
        if (const auto* v = rec->get("head_dim"))                out_spec.recurrent.head_dim                = v->as_u32(0u);
        if (const auto* v = rec->get("value_head_dim"))          out_spec.recurrent.value_head_dim          = v->as_u32(0u);
        if (const auto* v = rec->get("short_conv_kernel_size"))  out_spec.recurrent.short_conv_kernel_size  = v->as_u32(4u);
        if (const auto* v = rec->get("gate_lower_bound"))        out_spec.recurrent.gate_lower_bound        = v->as_f64(-5.0);
        if (const auto* v = rec->get("state_dtype"))             out_spec.recurrent.state_dtype             = v->as_str("FP32");
        if (const auto* v = rec->get("cow_state_slots_formula")) out_spec.recurrent.cow_state_slots_formula = v->as_str("1 + max_draft_k");
    }

    if (const JsonVal* ffn = dims->get("ffn"); ffn && ffn->is_object()) {
        if (const auto* v = ffn->get("dense_intermediate_size")) out_spec.ffn.dense_intermediate_size = v->as_u32(0u);
        if (const auto* v = ffn->get("activation"))              out_spec.ffn.activation              = v->as_str("swiglu");
        if (const auto* v = ffn->get("swiglu_alpha"))            out_spec.ffn.swiglu_alpha            = v->as_f64(1.0);
        if (const auto* v = ffn->get("swiglu_limit"))            out_spec.ffn.swiglu_limit            = v->as_f64(0.0);

        if (const JsonVal* moe = ffn->get("moe"); moe && moe->is_object()) {
            if (const auto* v = moe->get("enabled"))                       out_spec.ffn.moe.enabled                       = v->as_bool(false);
            if (const auto* v = moe->get("n_routed_experts"))              out_spec.ffn.moe.n_routed_experts              = v->as_u32(0u);
            if (const auto* v = moe->get("n_shared_experts"))              out_spec.ffn.moe.n_shared_experts              = v->as_u32(0u);
            if (const auto* v = moe->get("num_experts_per_tok"))           out_spec.ffn.moe.num_experts_per_tok           = v->as_u32(0u);
            if (const auto* v = moe->get("moe_intermediate_size"))         out_spec.ffn.moe.moe_intermediate_size         = v->as_u32(0u);
            if (const auto* v = moe->get("shared_intermediate_size"))      out_spec.ffn.moe.shared_intermediate_size      = v->as_u32(0u);
            if (const auto* v = moe->get("scoring_func"))                  out_spec.ffn.moe.scoring_func                  = v->as_str("sigmoid");
            if (const auto* v = moe->get("norm_topk_prob"))                out_spec.ffn.moe.norm_topk_prob                = v->as_bool(true);
            if (const auto* v = moe->get("use_routing_bias"))              out_spec.ffn.moe.use_routing_bias              = v->as_bool(false);
            if (const auto* v = moe->get("routed_scaling_factor"))         out_spec.ffn.moe.routed_scaling_factor         = v->as_f64(1.0);
            if (const auto* v = moe->get("topk_method"))                   out_spec.ffn.moe.topk_method                   = v->as_str();
            if (const auto* v = moe->get("n_group"))                       out_spec.ffn.moe.n_group                       = v->as_u32(1u);
            if (const auto* v = moe->get("topk_group"))                    out_spec.ffn.moe.topk_group                    = v->as_u32(1u);
            if (const auto* v = moe->get("router_dtype"))                  out_spec.ffn.moe.router_dtype                  = v->as_str("FP32");
            if (const auto* v = moe->get("expert_weight_dtype"))           out_spec.ffn.moe.expert_weight_dtype           = v->as_str("BF16");
            if (const auto* v = moe->get("low_row_streaming_max"))         out_spec.ffn.moe.low_row_streaming_max         = v->as_u32(8u);
            if (const auto* v = moe->get("sram_mme_min_rows"))             out_spec.ffn.moe.sram_mme_min_rows             = v->as_u32(12u);
            if (const auto* v = moe->get("forbid_extra_weight_copies_r2")) out_spec.ffn.moe.forbid_extra_weight_copies_r2 = v->as_bool(true);
        }
    }

    if (const JsonVal* res = dims->get("residual"); res && res->is_object()) {
        if (const auto* v = res->get("kind"))              out_spec.residual.kind              = v->as_str("Std");
        if (const auto* v = res->get("hc_mult"))           out_spec.residual.hc_mult           = v->as_u32(1u);
        if (const auto* v = res->get("hc_lowrank"))        out_spec.residual.hc_lowrank        = v->as_u32(0u);
        if (const auto* v = res->get("hc_sinkhorn_iters")) out_spec.residual.hc_sinkhorn_iters = v->as_u32(0u);
        if (const auto* v = res->get("hc_eps"))            out_spec.residual.hc_eps            = v->as_f64(1e-6);
    }

    if (const JsonVal* eng = dims->get("engram_host_prefetch"); eng && eng->is_object()) {
        if (const auto* v = eng->get("enabled"))                 out_spec.engram.enabled                 = v->as_bool(false);
        out_spec.engram.layers               = read_u32_array(eng, "layers");
        if (const auto* v = eng->get("max_ngram"))               out_spec.engram.max_ngram               = v->as_u32(4u);
        if (const auto* v = eng->get("num_heads"))               out_spec.engram.num_heads               = v->as_u32(8u);
        if (const auto* v = eng->get("head_dim"))                out_spec.engram.head_dim                = v->as_u32(128u);
        if (const auto* v = eng->get("hash_cols"))               out_spec.engram.hash_cols               = v->as_u32(24u);
        if (const auto* v = eng->get("total_ngram_rows"))        out_spec.engram.total_ngram_rows        = v->as_u64(0ull);
        if (const auto* v = eng->get("storage_dtype"))           out_spec.engram.storage_dtype           = v->as_str("BF16");
        if (const auto* v = eng->get("packed_row_bytes"))        out_spec.engram.packed_row_bytes        = v->as_u32(256u);
        if (const auto* v = eng->get("host_table_file"))         out_spec.engram.host_table_file         = v->as_str("engram_host_table.bin");
        out_spec.engram.host_tensor_patterns = read_str_array(eng, "host_tensor_patterns");
        if (const auto* v = eng->get("prefetch_overlap_layers")) out_spec.engram.prefetch_overlap_layers = v->as_u32(1u);
        if (const auto* v = eng->get("pdma_stream"))             out_spec.engram.pdma_stream             = v->as_str("direct_scal_pdma_h2d");
        if (const auto* v = eng->get("fuse_kernel"))             out_spec.engram.fuse_kernel             = v->as_str("engram_gate_fuse_bf16");
    }

    if (const JsonVal* ls = root.get("layer_schedule"); ls && ls->is_object()) {
        out_spec.layer_schedule.attention_layers         = read_u32_array(ls, "attention_layers");
        out_spec.layer_schedule.sliding_attention_layers = read_u32_array(ls, "sliding_attention_layers");
        out_spec.layer_schedule.sparse_attention_layers  = read_u32_array(ls, "sparse_attention_layers");
        out_spec.layer_schedule.recurrent_layers         = read_u32_array(ls, "recurrent_layers");
        out_spec.layer_schedule.ffn_dense_layers         = read_u32_array(ls, "ffn_dense_layers");
        out_spec.layer_schedule.ffn_moe_layers           = read_u32_array(ls, "ffn_moe_layers");
        out_spec.layer_schedule.engram_layers            = read_u32_array(ls, "engram_layers");
    }

    if (const JsonVal* sh = root.get("sharding"); sh && sh->is_object()) {
        out_spec.sharding.supported_tp = read_u32_array(sh, "supported_tp");
        if (const auto* v = sh->get("default_tp")) out_spec.sharding.default_tp = v->as_u32(1u);
        if (const auto* v = sh->get("ep_mode"))    out_spec.sharding.ep_mode    = v->as_str("none");
        if (const auto* v = sh->get("fast_ar_shm_max_bytes_per_rank")) {
            out_spec.sharding.fast_ar_shm_max_bytes_per_rank = v->as_u64(kFastArMaxBytesPerRank);
        }
        if (const JsonVal* rules = sh->get("rules"); rules && rules->is_object()) {
            out_spec.sharding.column_parallel = read_str_array(rules, "column_parallel");
            out_spec.sharding.row_parallel    = read_str_array(rules, "row_parallel");
            out_spec.sharding.replicated      = read_str_array(rules, "replicated");
            out_spec.sharding.host_ram_only   = read_str_array(rules, "host_ram_only");
        }
    }

    if (const JsonVal* cr = root.get("context_regimes"); cr && cr->is_object()) {
        auto parse_tier = [](const JsonVal* t, ContextRegimeTier& dst) {
            if (!t || !t->is_object()) return;
            if (const auto* v = t->get("max_tokens"))        dst.max_tokens        = v->as_u32(4096u);
            if (const auto* v = t->get("prefill_tile_rows")) dst.prefill_tile_rows = v->as_u32(0u);
            if (const auto* v = t->get("prefill_mode"))      dst.prefill_mode      = v->as_str();
            if (const auto* v = t->get("kv_dtype"))          dst.kv_dtype          = v->as_str();
            dst.cp_degrees = read_u32_array(t, "cp_degrees");
        };
        parse_tier(cr->get("short"),  out_spec.context_regimes.short_ctx);
        parse_tier(cr->get("medium"), out_spec.context_regimes.medium_ctx);
        parse_tier(cr->get("long"),   out_spec.context_regimes.long_ctx);
    }

    if (const JsonVal* kv = root.get("kv_cache"); kv && kv->is_object()) {
        if (const auto* v = kv->get("dtype"))                    out_spec.kv_cache.dtype                    = v->as_str("int4_symmetric_group32");
        if (const auto* v = kv->get("block_tokens"))             out_spec.kv_cache.block_tokens             = v->as_u32(kCanonicalKvBlockTokens);
        if (const auto* v = kv->get("tp8_lane_or_ownership"))    out_spec.kv_cache.tp8_lane_or_ownership    = v->as_bool(false);
        if (const auto* v = kv->get("host_ram_preempt_by_swap")) out_spec.kv_cache.host_ram_preempt_by_swap = v->as_bool(true);
        if (const auto* v = kv->get("block_causal_commit"))      out_spec.kv_cache.block_causal_commit      = v->as_bool(false);
    }

    if (const JsonVal* pc = root.get("prefix_cache"); pc && pc->is_object()) {
        if (const auto* v = pc->get("joint_kv_and_recurrent"))        out_spec.prefix_cache.joint_kv_and_recurrent        = v->as_bool(false);
        if (const auto* v = pc->get("prompt_end_only"))               out_spec.prefix_cache.prompt_end_only               = v->as_bool(true);
        if (const auto* v = pc->get("end_of_gen_tail_fuse"))          out_spec.prefix_cache.end_of_gen_tail_fuse          = v->as_bool(true);
        if (const auto* v = pc->get("one_row_per_session_supersede")) out_spec.prefix_cache.one_row_per_session_supersede = v->as_bool(true);
    }

    if (const JsonVal* dl = root.get("decode_loop"); dl && dl->is_object()) {
        if (const auto* v = dl->get("kind"))        out_spec.decode_loop.kind        = v->as_str("Autoregressive");
        if (const auto* v = dl->get("async_depth")) out_spec.decode_loop.async_depth = v->as_u32(kAsyncFlightDepth);

        if (const JsonVal* sp = dl->get("speculation"); sp && sp->is_object()) {
            if (const auto* v = sp->get("native_mtp_layers")) out_spec.decode_loop.speculation.native_mtp_layers = v->as_u32(0u);
            if (const auto* v = sp->get("draft_vocab_size"))  out_spec.decode_loop.speculation.draft_vocab_size  = v->as_u32(0u);
            out_spec.decode_loop.speculation.supported_drafters = read_str_array(sp, "supported_drafters");
            if (const JsonVal* ak = sp->get("adaptive_k_targets"); ak && ak->is_object()) {
                for (const auto& kv : ak->as_obj()) {
                    out_spec.decode_loop.speculation.adaptive_k_targets[kv.first] = kv.second.as_u32();
                }
            }
        }

        if (const JsonVal* bd = dl->get("block_diffusion"); bd && bd->is_object()) {
            out_spec.decode_loop.block_diffusion.enabled = true;
            if (const auto* v = bd->get("block_size"))                  out_spec.decode_loop.block_diffusion.block_size                  = v->as_u32(32u);
            if (const auto* v = bd->get("mask_token_id"))               out_spec.decode_loop.block_diffusion.mask_token_id               = static_cast<int32_t>(v->as_i64(0));
            if (const auto* v = bd->get("max_denoise_steps_per_block")) out_spec.decode_loop.block_diffusion.max_denoise_steps_per_block = v->as_u32(16u);
            if (const auto* v = bd->get("confidence_threshold"))        out_spec.decode_loop.block_diffusion.confidence_threshold        = static_cast<float>(v->as_f64(0.90));
            if (const auto* v = bd->get("remask_threshold"))            out_spec.decode_loop.block_diffusion.remask_threshold            = static_cast<float>(v->as_f64(0.0));
            if (const auto* v = bd->get("min_unmask_per_step"))         out_spec.decode_loop.block_diffusion.min_unmask_per_step         = v->as_u32(1u);
            if (const auto* v = bd->get("schedule"))                    out_spec.decode_loop.block_diffusion.schedule                    = v->as_str("confidence_threshold");
            if (const auto* v = bd->get("unmask_kernel"))               out_spec.decode_loop.block_diffusion.unmask_kernel               = v->as_str("diffusion_unmask_step");
            if (const auto* v = bd->get("commit_kv_on_block_converge")) out_spec.decode_loop.block_diffusion.commit_kv_on_block_converge = v->as_bool(true);
        }
    }

    return true;
}

bool ModelGraphSpec::load_file(const std::string& json_path,
                               ModelGraphSpec& out_spec,
                               std::string* err_msg) {
    std::ifstream ifs(json_path, std::ios::binary);
    if (!ifs) {
        set_err(err_msg, "layer_graph: failed to open model spec file: " + json_path);
        return false;
    }
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return parse_json(oss.str(), out_spec, err_msg);
}

// ============================================================================
// LayerOpNode Kernel Reference Extractor
// ============================================================================

std::vector<std::string> LayerOpNode::referenced_kernels() const {
    std::vector<std::string> out;
    auto push_if = [&](const std::string& k) {
        if (!k.empty()) out.push_back(k);
    };

    std::visit([&](const auto& p) {
        using T = std::decay_t<decltype(p)>;
        if constexpr (std::is_same_v<T, OpEmbedPayload>) {
            push_if(p.kernel_name);
        } else if constexpr (std::is_same_v<T, OpNormPayload>) {
            push_if(p.kernel_name);
        } else if constexpr (std::is_same_v<T, OpMmeGemmPayload>) {
            push_if(p.aux_dequant_kernel);
            push_if(p.post_act_kernel);
        } else if constexpr (std::is_same_v<T, OpRecurrentPayload>) {
            push_if(p.conv_kernel);
            push_if(p.recur_kernel);
            push_if(p.prefill_kernel);
        } else if constexpr (std::is_same_v<T, OpAttentionPayload>) {
            for (const auto& k : p.kernels) push_if(k);
        } else if constexpr (std::is_same_v<T, OpMoeDispatchPayload>) {
            push_if(p.router_kernel);
            push_if(p.unpack_or_dequant_kernel);
            push_if(p.act_kernel);
        } else if constexpr (std::is_same_v<T, OpEngramPayload>) {
            if (p.phase == EngramPhase::GateFuse) {
                push_if(p.fuse_kernel);
            }
        } else if constexpr (std::is_same_v<T, OpMhcResidualPayload>) {
            for (const auto& k : p.kernels) push_if(k);
        } else if constexpr (std::is_same_v<T, OpSampleOrUnmaskPayload>) {
            for (const auto& k : p.kernels) push_if(k);
        }
    }, payload);

    return out;
}

// ============================================================================
// LayerGraph Active Layer Selector & Declarative Compiler
// ============================================================================

std::vector<uint32_t> LayerGraph::select_active_layers(const ModelGraphSpec& spec,
                                                       TurboMode mode) {
    std::vector<uint32_t> layers;
    const uint32_t total = spec.num_hidden_layers;
    if (total == 0u) return layers;

    if (mode == TurboMode::Tier3FullResident) {
        layers.reserve(total);
        for (uint32_t l = 0u; l < total; ++l) layers.push_back(l);
        return layers;
    }

    if (mode == TurboMode::Tier2Real2LayerParity) {
        layers.push_back(0u);
        if (total >= 2u) layers.push_back(1u);
        return layers;
    }

    // Tier1Synthetic2Layer: choose 2 representative layers covering distinct primitives.
    if (total == 1u) {
        return {0u};
    }

    // If Engram host prefetch is enabled, select {L_engram - 1, L_engram} so exact
    // L-1 pdma_tx0 lead prefetch -> L gate fuse is exercised in 2 layers!
    if (spec.engram.enabled) {
        const auto& eng_layers = !spec.layer_schedule.engram_layers.empty()
                                     ? spec.layer_schedule.engram_layers
                                     : spec.engram.layers;
        if (!eng_layers.empty()) {
            const uint32_t target = eng_layers.front();
            if (target >= 1u && target < total) {
                return {target - 1u, target};
            }
            return {0u, 1u};
        }
    }

    // Otherwise select L0 + first distinct MoE/Sparse/Global layer
    auto feature_sig = [&](uint32_t l) -> uint32_t {
        uint32_t s = 0u;
        if (spec.is_attention_layer(l)) s |= 1u << 0;
        if (spec.is_sliding_layer(l))   s |= 1u << 1;
        if (spec.is_sparse_layer(l))    s |= 1u << 2;
        if (spec.is_recurrent_layer(l)) s |= 1u << 3;
        if (spec.is_moe_layer(l))       s |= 1u << 4;
        return s;
    };

    const uint32_t sig0 = feature_sig(0u);
    uint32_t best_second = 1u;
    int best_score = -1;
    for (uint32_t l = 1u; l < total; ++l) {
        const uint32_t sig = feature_sig(l);
        if (sig != sig0) {
            int score = 1;
            if (spec.is_moe_layer(l) && !spec.is_moe_layer(0u)) score += 4;
            if (spec.is_sparse_layer(l) && !spec.is_sparse_layer(0u)) score += 3;
            if (spec.is_attention_layer(l) && !spec.is_attention_layer(0u)) score += 2;
            if (score > best_score) {
                best_score  = score;
                best_second = l;
            }
        }
    }

    return {0u, best_second};
}

bool LayerGraph::compile(const ModelGraphSpec& spec,
                         const CompileOptions& opts,
                         LayerGraph& out_graph,
                         CompileVerificationReport* out_report) {
    out_graph = LayerGraph{};
    out_graph.spec_ = spec;
    out_graph.opts_ = opts;

    CompileVerificationReport rep{};
    if (opts.tune.b2b_exec_with_no_fence) {
        rep.errors.push_back("Gaudi 2 requires fenced allocation (b2b_exec_with_no_fence is unsafe)");
        out_graph.verification_ = rep;
        if (out_report) *out_report = rep;
        return false;
    }
    const uint32_t tp = (opts.world_size == 0u) ? spec.sharding.default_tp : opts.world_size;
    out_graph.world_size_ = tp;

    // 1) Validate topology & Day-1 KV contracts
    rep.tp_valid = is_valid_world_size(tp) && (spec.sharding.supported_tp.empty() || spec.supports_tp(tp));
    if (!is_valid_world_size(tp)) {
        rep.errors.push_back("Invalid world_size (must be 1, 2, 4, or 8)");
    } else if (!spec.sharding.supported_tp.empty() && !spec.supports_tp(tp)) {
        rep.errors.push_back("Requested TP=" + std::to_string(tp) +
                             " is not in model supported_tp for " + spec.model_id);
    }

    if (spec.kv_cache.block_tokens != kCanonicalKvBlockTokens) {
        rep.kv_block_128_ok = false;
        rep.errors.push_back("KV block_tokens must equal canonical 128 tokens");
    }

    if (tp == 8u && !spec.kv_cache.tp8_lane_or_ownership) {
        rep.tp8_lane_or_ok = false;
        rep.errors.push_back("Mandatory TP8 lane_or KV ownership rule violated (tp8_lane_or_ownership=false)");
    }

    const bool is_block_diff =
        (spec.decode_loop.kind == "BlockDiffusion") || spec.decode_loop.block_diffusion.enabled;
    const uint32_t rows =
        (opts.batch_rows > 0u)
            ? opts.batch_rows
            : (is_block_diff ? spec.decode_loop.block_diffusion.block_size : 32u);
    out_graph.effective_rows_ = rows;

    out_graph.selected_layer_ids_ = select_active_layers(spec, opts.mode);
    if (out_graph.selected_layer_ids_.empty()) {
        rep.errors.push_back("Model has zero active layers");
    }

    // 2) Fail-closed SRAM base check (never rely on hardcoded 0x1000000000 literal!)
    if (opts.sram_base_addr == 0ull) {
        rep.errors.push_back(
            "sram_base_addr is 0 (fail-closed: supply card-queried SRAM base or use CompileOptions::for_cpu_dry_run())");
        out_graph.verification_ = rep;
        out_graph.compiled_     = false;
        if (out_report) *out_report = rep;
        return false;
    }

    // Initialize SramArena with live queried `opts.sram_size_bytes` (Audit A P0-2)
    // & optional 5-EDMA 2x18 MiB ping-pong banks (default OFF per Audit A R2).
    const uint64_t sram_total = (opts.sram_size_bytes != 0ull) ? opts.sram_size_bytes : kSramTotalBytes;
    if (sram_total <= kSramReservedBottom) {
        rep.errors.push_back("sram_size_bytes (" + std::to_string(sram_total) +
                             ") must exceed kSramReservedBottom (" +
                             std::to_string(kSramReservedBottom) + ")");
        out_graph.verification_ = rep;
        out_graph.compiled_     = false;
        if (out_report) *out_report = rep;
        return false;
    }
    rep.sram.total_sram_bytes      = sram_total;
    rep.sram.reserved_bottom_bytes = kSramReservedBottom;
    rep.sram.usable_sram_bytes     = sram_total - kSramReservedBottom;

    SramArena arena(opts.sram_base_addr, sram_total, kSramReservedBottom);
    EdmaSramPingPong ping_pong;
    bool edma_active = false;
    if (opts.tune.enable_edma_sram_ping_pong) {
        edma_active = ping_pong.init(arena, kSramPingPongBankBytes);
        if (!edma_active) {
            rep.errors.push_back("Failed to initialize 2x18 MiB EdmaSramPingPong inside 48 MiB SramArena");
        } else {
            rep.sram.ping_pong_bytes = 2ull * ping_pong.bank_bytes();
        }
    }

    auto alloc_sram = [&](uint64_t bytes) -> uint64_t {
        if (bytes == 0ull) return arena.usable_base();
        const uint64_t aligned = align_up_u64(bytes, kAlign128);
        auto addr = arena.alloc(aligned, kAlign128);
        if (!addr.has_value()) {
            rep.errors.push_back("SRAM arena overflow allocating " + std::to_string(aligned) + " bytes");
            return 0ull;
        }
        if ((*addr % kAlign128) != 0ull) {
            rep.sram.all_128b_aligned = false;
        }
        return *addr;
    };

    // Persistent activation resident buffers in SRAM above ping-pong banks
    const uint32_t H = spec.hidden_size;
    const uint32_t hc_mult = (spec.residual.kind == "mHC") ? std::max(1u, spec.residual.hc_mult) : 1u;
    const uint64_t act_hidden_bytes = static_cast<uint64_t>(rows) * H * sizeof(uint16_t);
    // Cap resident activation stream in SRAM if rows is huge (prefill tiled into 64-row SRAM tiles)
    const uint32_t sram_tile_rows = std::min<uint32_t>(rows, 64u);
    const uint64_t sram_act_bytes = static_cast<uint64_t>(sram_tile_rows) * H * sizeof(uint16_t);
    const uint64_t sram_res_va    = alloc_sram(sram_act_bytes * hc_mult);
    const uint64_t sram_cur_va    = alloc_sram(sram_act_bytes);

    // 3) Plan Engram L-1 lead prefetch schedule over active layers
    std::unordered_map<uint32_t, size_t> active_slot_of;
    for (size_t i = 0; i < out_graph.selected_layer_ids_.size(); ++i) {
        active_slot_of[out_graph.selected_layer_ids_[i]] = i;
    }

    // Maps scheduler layer_id (-1 = prologue, or logical layer_id) -> list of target Engram layers
    std::unordered_map<int32_t, std::vector<uint32_t>> engram_prefetches_at;
    std::unordered_map<uint32_t, int32_t> engram_scheduled_source;

    if (spec.engram.enabled && opts.tune.enable_engram_lead_prefetch) {
        const uint32_t lead = std::max<uint32_t>(1u, spec.engram.prefetch_overlap_layers);
        for (size_t i = 0; i < out_graph.selected_layer_ids_.size(); ++i) {
            const uint32_t L = out_graph.selected_layer_ids_[i];
            if (!spec.is_engram_layer(L)) continue;
            int32_t sched_layer = -1;
            if (L >= lead && active_slot_of.count(L - lead)) {
                sched_layer = static_cast<int32_t>(L - lead);
            } else if (i > 0u) {
                sched_layer = static_cast<int32_t>(out_graph.selected_layer_ids_[i - 1u]);
            } else {
                sched_layer = -1; // prologue before L=0
            }
            engram_prefetches_at[sched_layer].push_back(L);
            engram_scheduled_source[L] = sched_layer;
        }
    }

    const MmeDType dense_mme_dt = select_mme_dtype(spec.hf_quantization);
    const bool gemma_norm       = (spec.norm.type == "GemmaRMSNorm");
    const bool is_mhc           = (spec.residual.kind == "mHC");
    const bool use_int4_kv      = starts_with(spec.kv_cache.dtype, "int4");
    const uint32_t cow_slots    = cow_slots_per_seq(opts.max_draft_k);
    const uint64_t fast_ar_cap  =
        std::min(opts.tune.fast_ar_max_bytes_per_rank, spec.sharding.fast_ar_shm_max_bytes_per_rank);

    uint32_t next_node_id = 0u;
    std::unordered_set<MmeShapeKey, MmeShapeKeyHash> unique_mme_shapes;
    auto record_mme_shape = [&](const MmeShapeKey& k) {
        if (unique_mme_shapes.insert(k).second) {
            out_graph.required_mme_shapes_.push_back(k);
        }
    };

    auto make_engram_prefetch_node = [&](int32_t at_layer, uint32_t target_layer) -> LayerOpNode {
        LayerOpNode node{};
        node.node_id      = next_node_id++;
        node.layer_id     = at_layer;
        node.kind         = LayerOpKind::OpEngramPrefetchAndFuse;
        node.name         = "engram_pdma_tx0_prefetch_L" + std::to_string(target_layer);
        node.engine       = "PDMA_TX0";
        node.sram_offset  = sram_cur_va;
        node.sram_bytes   = 0ull;
        const uint64_t xfer =
            static_cast<uint64_t>(rows) * spec.engram.hash_cols * spec.engram.packed_row_bytes;
        node.hbm_bytes    = xfer;
        node.flops        = 0.0;
        node.est_us       = 0.6; // async PDMA doorbell only; H2D overlaps lead layer compute!
        node.b2b_no_fence = opts.tune.b2b_exec_with_no_fence;

        OpEngramPayload p{};
        p.phase              = EngramPhase::PrefetchPdmaTx0;
        p.target_layer       = target_layer;
        p.scheduled_at_layer = at_layer;
        p.lead_layers        = std::max<uint32_t>(1u, spec.engram.prefetch_overlap_layers);
        p.pdma_stream        = "pdma_tx0";
        p.fuse_kernel        = spec.engram.fuse_kernel;
        p.transfer_bytes     = xfer;
        p.zero_stall_overlap = true;
        node.payload = std::move(p);
        return node;
    };

    auto make_edma_prefetch_node = [&](int32_t at_layer, uint32_t target_layer, uint8_t bank_idx) -> LayerOpNode {
        const uint64_t w_bytes = std::min<uint64_t>(
            estimate_layer_weight_bytes_per_rank(spec, target_layer, tp),
            ping_pong.bank_bytes());
        const auto ecb = EdmaSramPingPong::build_prefetch_ecb(
            static_cast<uint8_t>(kRecipeBaseIndex0), 0u, static_cast<uint8_t>(bank_idx & 1u), false, true);

        LayerOpNode node{};
        node.node_id      = next_node_id++;
        node.layer_id     = at_layer;
        node.kind         = LayerOpKind::OpEdmaPrefetch;
        node.name         = "edma_pingpong_prefetch_L" + std::to_string(target_layer);
        node.engine       = "EDMA";
        node.sram_offset  = ping_pong.bank_addr(bank_idx);
        node.sram_bytes   = w_bytes;
        node.hbm_bytes    = w_bytes;
        node.flops        = 0.0;
        node.est_us       = 0.4; // Overlapped 5-EDMA dispatch overhead
        node.b2b_no_fence = opts.tune.b2b_exec_with_no_fence;

        OpEdmaPrefetchPayload p{};
        p.target_layer     = target_layer;
        p.bank_idx         = static_cast<uint8_t>(bank_idx & 1u);
        p.prefetch_bytes   = w_bytes;
        p.bank_sram_va     = ping_pong.bank_addr(bank_idx);
        p.num_edma_engines = kEdmaComputeEngines;
        p.ecb_chunks_256   = static_cast<uint32_t>(ecb.size() / kEcbChunkBytes);
        node.payload       = std::move(p);
        return node;
    };

    // 4) Build Prologue Ops (`layer_id = -1`)
    {
        LayerOpNode emb{};
        emb.node_id      = next_node_id++;
        emb.layer_id     = -1;
        emb.kind         = LayerOpKind::OpEmbed;
        emb.name         = "embedding_lookup";
        emb.engine       = "TPC";
        emb.sram_offset  = sram_res_va;
        emb.sram_bytes   = sram_act_bytes;
        emb.hbm_bytes    = act_hidden_bytes * 2ull;
        emb.flops        = static_cast<double>(rows) * H;
        emb.est_us       = estimate_tpc_us(emb.hbm_bytes, 0.5, opts.tune.l0cd_streaming_weights,
                                           opts.tune.b2b_exec_with_no_fence);
        emb.b2b_no_fence = opts.tune.b2b_exec_with_no_fence;

        OpEmbedPayload ep{};
        ep.kernel_name = "embedding_lookup_bf16";
        ep.vocab_size  = spec.vocab_size;
        ep.hidden_size = H;
        ep.gemma_scale = gemma_norm;
        emb.payload    = std::move(ep);
        out_graph.prologue_ops_.push_back(std::move(emb));

        if (auto it = engram_prefetches_at.find(-1); it != engram_prefetches_at.end()) {
            for (uint32_t tgt : it->second) {
                out_graph.prologue_ops_.push_back(make_engram_prefetch_node(-1, tgt));
            }
        }
        if (edma_active && !out_graph.selected_layer_ids_.empty()) {
            out_graph.prologue_ops_.push_back(
                make_edma_prefetch_node(-1, out_graph.selected_layer_ids_.front(),
                                        ping_pong.active_compute_bank()));
        }
    }

    // Helper to build an OpCollective (returns std::nullopt for TP1 => zero collectives!)
    auto maybe_make_collective = [&](int32_t layer_id,
                                     const std::string& tag,
                                     uint32_t gemm_k_local) -> std::optional<LayerOpNode> {
        if (tp <= 1u) return std::nullopt; // TP1: zero collective ops!

        const uint64_t bytes_per_rank = static_cast<uint64_t>(rows) * H * sizeof(uint16_t);
        const bool within_tuned_cap =
            (rows <= std::min(opts.tune.fast_ar_max_rows, kFastArMaxRows)) &&
            (bytes_per_rank <= fast_ar_cap) &&
            FastArShmReducer::eligible(tp, rows, H);

        LayerOpNode col{};
        col.node_id      = next_node_id++;
        col.layer_id     = layer_id;
        col.kind         = LayerOpKind::OpCollective;
        col.name         = tag;
        col.sram_offset  = sram_cur_va;
        col.sram_bytes   = sram_act_bytes;
        col.hbm_bytes    = bytes_per_rank * 2ull;
        col.flops        = static_cast<double>(rows) * H * static_cast<double>(tp - 1u);
        col.b2b_no_fence = opts.tune.b2b_exec_with_no_fence;

        OpCollectivePayload cp{};
        cp.world_size     = tp;
        cp.rows           = rows;
        cp.hidden_size    = H;
        cp.bytes_per_rank = bytes_per_rank;

        if (within_tuned_cap) {
            SplitHalfConfig sh_cfg{};
            sh_cfg.world_size    = tp;
            sh_cfg.rows          = rows;
            sh_cfg.hidden_dim    = H;
            sh_cfg.gemm_k        = std::max(128u, gemm_k_local);
            sh_cfg.elem_bytes    = sizeof(uint16_t);
            sh_cfg.dev_base_addr = align_up_u64(sram_cur_va, kAlign128);
            sh_cfg.host_shm_base = 0x0000004000000000ULL;

            SplitHalfAllReducePlan sh_plan;
            const bool sh_ok = SplitHalfAllReducePlan::build(sh_cfg, sh_plan);
            if (sh_ok && opts.tune.enable_split_half_ar) {
                col.engine            = "FAST_AR_SHM";
                cp.transport          = CollectiveTransport::FastArShmSplitHalf;
                cp.split_half_overlap = true;
                cp.hidden_ar_fraction = sh_plan.estimate().ar_hidden_fraction;
                cp.estimated_ar_us    = std::max(0.5, sh_plan.estimate().serial_ar_us - sh_plan.estimate().hidden_ar_us);
            } else {
                col.engine            = "FAST_AR_SHM";
                cp.transport          = CollectiveTransport::FastArShmSerial;
                cp.split_half_overlap = false;
                cp.hidden_ar_fraction = 0.0;
                cp.estimated_ar_us    = sh_ok ? sh_plan.estimate().serial_ar_us
                                              : (3.0 + static_cast<double>(bytes_per_rank) / 1e4);
            }
            col.est_us = cp.estimated_ar_us;
        } else {
            const Gaudi2RooflineHw hw{};
            col.engine            = "HCCL";
            cp.transport          = CollectiveTransport::HcclNic;
            cp.split_half_overlap = false;
            cp.hidden_ar_fraction = 0.0;
            cp.estimated_ar_us =
                hw.hccl_base_us + (2.0 * static_cast<double>(bytes_per_rank) / (hw.hccl_bw_gbps * 1e9)) * 1e6;
            col.est_us = cp.estimated_ar_us;
        }

        col.payload = std::move(cp);
        return col;
    };

    // 5) Compile Each Active Layer into an Explicit `LayerPlan`
    out_graph.layers_.reserve(out_graph.selected_layer_ids_.size());
    for (size_t slot_idx = 0; slot_idx < out_graph.selected_layer_ids_.size(); ++slot_idx) {
        const uint32_t L = out_graph.selected_layer_ids_[slot_idx];
        const uint64_t layer_sram_mark = arena.checkpoint();

        LayerPlan plan{};
        plan.logical_layer_id = L;
        plan.active_slot_idx  = static_cast<uint32_t>(slot_idx);
        plan.is_attention     = spec.is_attention_layer(L);
        plan.is_sliding       = spec.is_sliding_layer(L);
        plan.is_sparse        = spec.is_sparse_layer(L);
        plan.is_recurrent     = spec.is_recurrent_layer(L);
        plan.is_moe           = spec.is_moe_layer(L);
        plan.is_engram_fuse   = spec.engram.enabled && spec.is_engram_layer(L);

        // (a) Schedule 5-EDMA HBM->SRAM double-buffer prefetch for next active layer
        if (edma_active && slot_idx + 1u < out_graph.selected_layer_ids_.size()) {
            plan.ops.push_back(make_edma_prefetch_node(
                static_cast<int32_t>(L),
                out_graph.selected_layer_ids_[slot_idx + 1u],
                ping_pong.prefetch_bank()));
        }

        // (b) Schedule Engram pdma_tx0 prefetch during L-1 lead layer
        if (auto it = engram_prefetches_at.find(static_cast<int32_t>(L));
            it != engram_prefetches_at.end() && !it->second.empty()) {
            plan.is_engram_prefetch_lead      = true;
            plan.engram_prefetch_target_layer = it->second.front();
            for (uint32_t tgt : it->second) {
                plan.ops.push_back(make_engram_prefetch_node(static_cast<int32_t>(L), tgt));
            }
        }

        // (c) Pre-Mixer Residual / mHC Collapse + Norm
        if (is_mhc) {
            LayerOpNode mhc_pre{};
            mhc_pre.node_id      = next_node_id++;
            mhc_pre.layer_id     = static_cast<int32_t>(L);
            mhc_pre.kind         = LayerOpKind::OpMhcResidual;
            mhc_pre.name         = "mhc_pre_attn_collapse";
            mhc_pre.engine       = "TPC";
            mhc_pre.sram_offset  = sram_res_va;
            mhc_pre.sram_bytes   = sram_act_bytes * hc_mult;
            mhc_pre.hbm_bytes    = act_hidden_bytes * (hc_mult + 1ull);
            mhc_pre.flops        = static_cast<double>(rows) * H * hc_mult * 2.0;
            mhc_pre.est_us       = estimate_tpc_us(mhc_pre.hbm_bytes, 1.5, opts.tune.l0cd_streaming_weights,
                                                   opts.tune.b2b_exec_with_no_fence);
            mhc_pre.b2b_no_fence = opts.tune.b2b_exec_with_no_fence;

            OpMhcResidualPayload mp{};
            mp.hc_mult        = hc_mult;
            mp.sinkhorn_iters = spec.residual.hc_sinkhorn_iters;
            mp.kernels        = {"mhc_sinkhorn_f32", "mhc_collapse_bf16"};
            mhc_pre.payload   = std::move(mp);
            plan.ops.push_back(std::move(mhc_pre));
        }

        {
            const bool fused_res = (!is_mhc && slot_idx > 0u);
            LayerOpNode norm{};
            norm.node_id      = next_node_id++;
            norm.layer_id     = static_cast<int32_t>(L);
            norm.kind         = LayerOpKind::OpNorm;
            norm.name         = "pre_mixer_norm";
            norm.engine       = "TPC";
            norm.sram_offset  = sram_cur_va;
            norm.sram_bytes   = sram_act_bytes;
            norm.hbm_bytes    = act_hidden_bytes * (fused_res ? 3ull : 2ull);
            norm.flops        = static_cast<double>(rows) * H * 4.0;
            norm.est_us       = estimate_tpc_us(norm.hbm_bytes, 0.8, opts.tune.l0cd_streaming_weights,
                                                opts.tune.b2b_exec_with_no_fence);
            norm.b2b_no_fence = opts.tune.b2b_exec_with_no_fence;

            OpNormPayload np{};
            np.kernel_name        = fused_res ? "residual_add_rms_norm_bf16" : "rms_norm_bf16";
            np.rows               = rows;
            np.hidden_size        = H;
            np.eps                = static_cast<float>(spec.norm.eps);
            np.fused_residual_add = fused_res;
            np.gemma_plus_one     = gemma_norm;
            norm.payload          = std::move(np);
            plan.ops.push_back(std::move(norm));
        }

        // (d) Token Mixer (Recurrent KDA/GDN OR Attention MLA/DSA/GQA/Sliding/BlockDiffusion)
        uint32_t out_proj_k_local = div_ceil_u32(H, tp);

        if (plan.is_recurrent) {
            const bool is_gdn = iequals_ascii(spec.recurrent.kind, "gdn");
            const bool is_kda = iequals_ascii(spec.recurrent.kind, "kda");
            const uint32_t rec_v_heads_local = std::max(1u, div_ceil_u32(spec.recurrent.num_heads, tp));
            const uint32_t rec_k_heads_global =
                (spec.recurrent.num_key_heads > 0u) ? spec.recurrent.num_key_heads : spec.recurrent.num_heads;
            const uint32_t rec_k_heads_local = std::max(1u, div_ceil_u32(rec_k_heads_global, tp));
            const uint32_t k_hd = spec.recurrent.head_dim;
            const uint32_t v_hd = (spec.recurrent.value_head_dim > 0u) ? spec.recurrent.value_head_dim : k_hd;
            const uint32_t v_dim_local   = rec_v_heads_local * v_hd;
            const uint32_t qkv_dim_local = 2u * rec_k_heads_local * k_hd + v_dim_local;
            const uint64_t qkvz_scratch_bytes =
                static_cast<uint64_t>(sram_tile_rows) * std::min(qkv_dim_local, H * 2u) * sizeof(uint16_t);
            const uint64_t qkvz_scratch = alloc_sram(qkvz_scratch_bytes);
            out_proj_k_local = v_dim_local;

            auto emit_rec_gemm = [&](const std::string& role, uint32_t k_dim, uint32_t n_dim, MmeDType dt) {
                LayerOpNode g{};
                g.node_id      = next_node_id++;
                g.layer_id     = static_cast<int32_t>(L);
                g.kind         = LayerOpKind::OpMmeGemm;
                g.name         = role;
                g.engine       = "MME";
                g.sram_offset  = qkvz_scratch;
                g.sram_bytes   = std::min<uint64_t>(qkvz_scratch_bytes,
                                                    static_cast<uint64_t>(sram_tile_rows) * n_dim * 2ull);
                g.est_us       = estimate_mme_gemm_us(rows, k_dim, n_dim, dt, edma_active,
                                                      opts.tune.l0cd_streaming_weights,
                                                      opts.tune.b2b_exec_with_no_fence,
                                                      &g.flops, &g.hbm_bytes);
                g.b2b_no_fence = opts.tune.b2b_exec_with_no_fence;

                OpMmeGemmPayload mp{};
                mp.role         = role;
                mp.shape        = MmeShapeKey{rows, k_dim, n_dim, dt, 0u, 1u};
                mp.l0cd_weights = opts.tune.l0cd_streaming_weights;
                if (dt == MmeDType::FP8_143) mp.aux_dequant_kernel = "fp8_dequant_bf16";
                record_mme_shape(mp.shape);
                g.payload = std::move(mp);
                plan.ops.push_back(std::move(g));
            };

            if (is_gdn) {
                // P0-13: Exact asymmetric GDN projections (e.g. Qwen4: qkv=8192, z=4096, a=32, b=32)
                emit_rec_gemm("recurrent_in_proj_qkv", H, qkv_dim_local, dense_mme_dt);
                emit_rec_gemm("recurrent_in_proj_z", H, v_dim_local, dense_mme_dt);
                emit_rec_gemm("recurrent_in_proj_a", H, rec_v_heads_local, MmeDType::BF16);
                emit_rec_gemm("recurrent_in_proj_b", H, rec_v_heads_local, MmeDType::BF16);
            } else if (is_kda) {
                // Exact KDA projections: q/k/v + b_proj + low-rank f_a/g_a (H->128) + f_b/g_b (128->nh_local*hd)
                constexpr uint32_t kKdaGateRank = 128u;
                emit_rec_gemm("recurrent_in_proj", H, qkv_dim_local, dense_mme_dt);
                emit_rec_gemm("recurrent_b_proj", H, rec_v_heads_local, MmeDType::BF16);
                emit_rec_gemm("recurrent_f_a_proj", H, kKdaGateRank, MmeDType::BF16);
                emit_rec_gemm("recurrent_g_a_proj", H, kKdaGateRank, MmeDType::BF16);
                emit_rec_gemm("recurrent_f_b_proj", kKdaGateRank, v_dim_local, MmeDType::BF16);
                emit_rec_gemm("recurrent_g_b_proj", kKdaGateRank, v_dim_local, MmeDType::BF16);
            } else {
                emit_rec_gemm("recurrent_in_proj", H, qkv_dim_local + v_dim_local, dense_mme_dt);
            }

            // Causal Conv1d + KDA/GDN Recurrent Update with (1 + K) CoW slots
            {
                LayerOpNode rec{};
                rec.node_id      = next_node_id++;
                rec.layer_id     = static_cast<int32_t>(L);
                rec.kind         = LayerOpKind::OpRecurrent;
                rec.name         = "recurrent_" + spec.recurrent.kind;
                rec.engine       = "TPC";
                rec.sram_offset  = qkvz_scratch;
                rec.sram_bytes   = static_cast<uint64_t>(sram_tile_rows) * v_dim_local * 2ull;
                const uint64_t state_bytes =
                    static_cast<uint64_t>(rec_v_heads_local) * k_hd * v_hd * 4ull * opts.max_concurrent_seqs;
                rec.hbm_bytes    = state_bytes * 2ull;
                rec.flops        = static_cast<double>(rows) * rec_v_heads_local * k_hd * v_hd * 4.0;
                rec.est_us       = estimate_tpc_us(rec.hbm_bytes, 4.0, opts.tune.l0cd_streaming_weights,
                                                   opts.tune.b2b_exec_with_no_fence);
                rec.b2b_no_fence = opts.tune.b2b_exec_with_no_fence;

                OpRecurrentPayload rp{};
                rp.conv_kernel         = "causal_conv1d_bf16";
                rp.recur_kernel        = is_gdn ? "gdn_recurrent" : "kda_recurrent";
                rp.prefill_kernel      = is_kda ? "kda_prefill_causal_bf16" : "";
                rp.kind                = spec.recurrent.kind;
                rp.num_heads_local     = rec_v_heads_local;
                rp.num_key_heads_local = rec_k_heads_local;
                rp.head_dim            = k_hd;
                rp.value_head_dim      = v_hd;
                rp.conv_kernel_size    = spec.recurrent.short_conv_kernel_size;
                rp.cow_slots           = cow_slots;
                rec.payload            = std::move(rp);
                plan.ops.push_back(std::move(rec));
            }

            // Out-proj MME GEMM
            {
                const bool use_rmw = opts.tune.enable_mme_rmw_residual && (tp == 1u) && !is_mhc;
                LayerOpNode g{};
                g.node_id      = next_node_id++;
                g.layer_id     = static_cast<int32_t>(L);
                g.kind         = LayerOpKind::OpMmeGemm;
                g.name         = "recurrent_out_proj";
                g.engine       = "MME";
                g.sram_offset  = sram_cur_va;
                g.sram_bytes   = sram_act_bytes;
                g.est_us       = estimate_mme_gemm_us(rows, v_dim_local, H, dense_mme_dt, edma_active,
                                                      opts.tune.l0cd_streaming_weights,
                                                      opts.tune.b2b_exec_with_no_fence,
                                                      &g.flops, &g.hbm_bytes);
                g.b2b_no_fence = opts.tune.b2b_exec_with_no_fence;

                OpMmeGemmPayload mp{};
                mp.role             = "recurrent_out_proj";
                mp.shape            = MmeShapeKey{rows, v_dim_local, H, dense_mme_dt, 0u, 1u};
                mp.use_rmw_residual = use_rmw;
                mp.rmw_user_data    = use_rmw ? kGaudi2MmeUserDataRmwBf16Add : 0u;
                mp.l0cd_weights     = opts.tune.l0cd_streaming_weights;
                record_mme_shape(mp.shape);
                g.payload = std::move(mp);
                plan.ops.push_back(std::move(g));
            }
        } else if (plan.is_attention) {
            const bool is_mla = (spec.attention.q_lora_rank > 0u || spec.attention.kv_lora_rank > 0u);
            const uint32_t nq_local = std::max(1u, div_ceil_u32(spec.attention.num_attention_heads, tp));
            const uint32_t nk_local = std::max(1u, div_ceil_u32(spec.attention.num_key_value_heads, tp));
            const uint32_t hd = is_mla
                                    ? (spec.attention.qk_nope_head_dim + spec.attention.qk_rope_head_dim)
                                    : spec.attention.head_dim;
            const uint32_t v_hd = (is_mla && spec.attention.v_head_dim > 0u) ? spec.attention.v_head_dim : hd;
            const uint32_t q_mult = (!is_mla && spec.attention.attention_output_gate) ? 2u : 1u;
            const uint32_t qkv_out_n = is_mla
                                           ? (spec.attention.q_lora_rank + spec.attention.kv_lora_rank +
                                              spec.attention.qk_rope_head_dim)
                                           : ((nq_local * q_mult + 2u * nk_local) * hd);
            out_proj_k_local = nq_local * v_hd;

            const uint64_t attn_scratch_bytes =
                static_cast<uint64_t>(sram_tile_rows) * std::min(qkv_out_n, H * 2u) * sizeof(uint16_t);
            const uint64_t attn_scratch_va = alloc_sram(attn_scratch_bytes);

            // QKV / Latent projection MME GEMM
            {
                LayerOpNode g{};
                g.node_id      = next_node_id++;
                g.layer_id     = static_cast<int32_t>(L);
                g.kind         = LayerOpKind::OpMmeGemm;
                g.name         = is_mla ? "mla_qkv_a_proj" : "attn_qkv_proj";
                g.engine       = "MME";
                g.sram_offset  = attn_scratch_va;
                g.sram_bytes   = attn_scratch_bytes;
                g.est_us       = estimate_mme_gemm_us(rows, H, qkv_out_n, dense_mme_dt, edma_active,
                                                      opts.tune.l0cd_streaming_weights,
                                                      opts.tune.b2b_exec_with_no_fence,
                                                      &g.flops, &g.hbm_bytes);
                g.b2b_no_fence = opts.tune.b2b_exec_with_no_fence;

                OpMmeGemmPayload mp{};
                mp.role         = g.name;
                mp.shape        = MmeShapeKey{rows, H, qkv_out_n, dense_mme_dt, 0u, 1u};
                mp.l0cd_weights = opts.tune.l0cd_streaming_weights;
                if (dense_mme_dt == MmeDType::FP8_143) mp.aux_dequant_kernel = "fp8_dequant_bf16";
                record_mme_shape(mp.shape);
                g.payload = std::move(mp);
                plan.ops.push_back(std::move(g));
            }

            if (is_mla) {
                // Compressed Q/KV latent norm + Q_b projection
                LayerOpNode lnorm{};
                lnorm.node_id      = next_node_id++;
                lnorm.layer_id     = static_cast<int32_t>(L);
                lnorm.kind         = LayerOpKind::OpNorm;
                lnorm.name         = "mla_latent_norm";
                lnorm.engine       = "TPC";
                lnorm.sram_offset  = attn_scratch_va;
                lnorm.sram_bytes   = attn_scratch_bytes;
                lnorm.hbm_bytes    = static_cast<uint64_t>(rows) * qkv_out_n * 4ull;
                lnorm.flops        = static_cast<double>(rows) * qkv_out_n * 4.0;
                lnorm.est_us       = estimate_tpc_us(lnorm.hbm_bytes, 0.5, opts.tune.l0cd_streaming_weights,
                                                     opts.tune.b2b_exec_with_no_fence);
                lnorm.b2b_no_fence = opts.tune.b2b_exec_with_no_fence;

                OpNormPayload np{};
                np.kernel_name    = "rms_norm_bf16";
                np.rows           = rows;
                np.hidden_size    = qkv_out_n;
                np.eps            = static_cast<float>(spec.norm.eps);
                np.gemma_plus_one = gemma_norm;
                lnorm.payload     = std::move(np);
                plan.ops.push_back(std::move(lnorm));

                LayerOpNode qb{};
                qb.node_id      = next_node_id++;
                qb.layer_id     = static_cast<int32_t>(L);
                qb.kind         = LayerOpKind::OpMmeGemm;
                qb.name         = "mla_q_b_proj";
                qb.engine       = "MME";
                qb.sram_offset  = attn_scratch_va;
                qb.sram_bytes   = attn_scratch_bytes;
                qb.est_us       = estimate_mme_gemm_us(rows, spec.attention.q_lora_rank, nq_local * hd,
                                                       dense_mme_dt, edma_active,
                                                       opts.tune.l0cd_streaming_weights,
                                                       opts.tune.b2b_exec_with_no_fence,
                                                       &qb.flops, &qb.hbm_bytes);
                qb.b2b_no_fence = opts.tune.b2b_exec_with_no_fence;

                OpMmeGemmPayload mp{};
                mp.role         = "mla_q_b_proj";
                mp.shape        = MmeShapeKey{rows, spec.attention.q_lora_rank, nq_local * hd, dense_mme_dt, 0u, 1u};
                mp.l0cd_weights = opts.tune.l0cd_streaming_weights;
                record_mme_shape(mp.shape);
                qb.payload = std::move(mp);
                plan.ops.push_back(std::move(qb));
            } else if (spec.norm.qk_norm) {
                LayerOpNode qkn{};
                qkn.node_id      = next_node_id++;
                qkn.layer_id     = static_cast<int32_t>(L);
                qkn.kind         = LayerOpKind::OpNorm;
                qkn.name         = "attn_qk_norm";
                qkn.engine       = "TPC";
                qkn.sram_offset  = attn_scratch_va;
                qkn.sram_bytes   = attn_scratch_bytes;
                qkn.hbm_bytes    = static_cast<uint64_t>(rows) * (nq_local + nk_local) * hd * 4ull;
                qkn.flops        = static_cast<double>(rows) * (nq_local + nk_local) * hd * 4.0;
                qkn.est_us       = estimate_tpc_us(qkn.hbm_bytes, 0.5, opts.tune.l0cd_streaming_weights,
                                                   opts.tune.b2b_exec_with_no_fence);
                qkn.b2b_no_fence = opts.tune.b2b_exec_with_no_fence;

                OpNormPayload np{};
                np.kernel_name    = "rms_norm_bf16";
                np.rows           = rows;
                np.hidden_size    = hd;
                np.eps            = static_cast<float>(spec.norm.eps);
                np.gemma_plus_one = gemma_norm;
                np.is_qk_norm     = true;
                qkn.payload       = std::move(np);
                plan.ops.push_back(std::move(qkn));
            }

            // Attention Kernel Chain (RoPE + Sparse Indexer/TopK + INT4 KV + MLA/DSA Decode + Finalize)
            {
                OpAttentionPayload ap{};
                ap.is_mla               = is_mla;
                ap.has_rope             = spec.attention.rope.enabled;
                ap.has_sparse_indexer   = plan.is_sparse && spec.attention.sparse_indexer.enabled;
                ap.use_int4_kv          = use_int4_kv;
                ap.tp8_lane_or_enforced = (tp == 8u) && spec.kv_cache.tp8_lane_or_ownership;
                ap.num_q_heads_local    = nq_local;
                ap.num_kv_heads_local   = nk_local;
                ap.head_dim             = hd;
                ap.sliding_window       = plan.is_sliding ? spec.attention.sliding_window_size : 0u;
                ap.block_diffusion_size = is_block_diff ? spec.decode_loop.block_diffusion.block_size : 0u;

                if (is_block_diff) {
                    ap.mask_mode = plan.is_sliding ? AttentionMaskMode::Sliding
                                                   : AttentionMaskMode::BlockDiffusion;
                } else if (ap.has_sparse_indexer) {
                    ap.mask_mode = AttentionMaskMode::DSASparse;
                } else if (plan.is_sliding) {
                    ap.mask_mode = AttentionMaskMode::Sliding;
                } else {
                    ap.mask_mode = AttentionMaskMode::Causal;
                }

                if (ap.has_rope) {
                    ap.kernels.push_back("rope_tail_bf16");
                }
                if (ap.has_sparse_indexer) {
                    ap.kernels.push_back("indexer_score_bf16");
                    ap.kernels.push_back("dsa_kpool_topk_bf16");
                    ap.sparse_topk = spec.attention.sparse_indexer.topk_tokens > 0u
                                         ? spec.attention.sparse_indexer.topk_tokens
                                         : (spec.attention.sparse_indexer.topk_blocks *
                                            spec.attention.sparse_indexer.block_size);
                }
                if (ap.use_int4_kv) {
                    ap.kernels.push_back("banz_int4_kv_quant_bf16");
                    ap.kernels.push_back("banz_int4_kv_dequant_bf16");
                }
                ap.emit_unnormalized = opts.tune.split_kv_enabled;
                ap.kernels.push_back("mla_dsa_attn_decode_bf16");
                // P0-6: Only append attn_online_finalize_bf16 when split-KV/CP is active
                // (requires emit_unnormalized=1 FP32 accumulator output from mla_dsa_attn_decode_bf16).
                if (ap.emit_unnormalized) {
                    ap.kernels.push_back("attn_online_finalize_bf16");
                }
                // P0-14: Explicit sigmoid output gate when attention uses output_gate == "sigmoid"
                if (spec.attention.attention_output_gate &&
                    iequals_ascii(spec.attention.output_gate_type, "sigmoid")) {
                    ap.has_output_gate  = true;
                    ap.output_gate_type = "sigmoid";
                    ap.kernels.push_back("sigmoid_mul_bf16");
                }

                uint32_t eff_kv_tokens = opts.context_len;
                if (ap.sliding_window > 0u) eff_kv_tokens = std::min(eff_kv_tokens, ap.sliding_window);
                if (ap.sparse_topk > 0u)    eff_kv_tokens = std::min(eff_kv_tokens, ap.sparse_topk);

                const double kv_bpp = kv_bytes_per_elem(spec.kv_cache.dtype);
                const double kv_dim = is_mla
                                          ? static_cast<double>(spec.attention.kv_lora_rank +
                                                                spec.attention.qk_rope_head_dim)
                                          : static_cast<double>(2u * nk_local * hd);
                const uint64_t kv_read_bytes = static_cast<uint64_t>(
                    static_cast<double>(opts.max_concurrent_seqs) * eff_kv_tokens * kv_dim * kv_bpp);

                LayerOpNode attn{};
                attn.node_id      = next_node_id++;
                attn.layer_id     = static_cast<int32_t>(L);
                attn.kind         = LayerOpKind::OpAttention;
                attn.name         = is_block_diff ? (plan.is_sliding ? "attn_sliding_blockdiff" : "attn_block_diffusion")
                                                  : (ap.has_sparse_indexer ? "attn_mla_dsa_sparse" : "attn_causal_paged");
                attn.engine       = "TPC";
                attn.sram_offset  = attn_scratch_va;
                attn.sram_bytes   = attn_scratch_bytes;
                attn.hbm_bytes    = kv_read_bytes + act_hidden_bytes * 2ull;
                attn.flops        = 4.0 * static_cast<double>(rows) * eff_kv_tokens * nq_local * hd;
                attn.est_us       = estimate_tpc_us(attn.hbm_bytes, 2.5, opts.tune.l0cd_streaming_weights,
                                                    opts.tune.b2b_exec_with_no_fence);
                attn.b2b_no_fence = opts.tune.b2b_exec_with_no_fence;
                attn.payload      = std::move(ap);
                plan.ops.push_back(std::move(attn));
            }

            // O-proj MME GEMM
            {
                const bool use_rmw = opts.tune.enable_mme_rmw_residual && (tp == 1u) && !is_mhc &&
                                     (spec.norm.placement != "pre_and_post");
                LayerOpNode g{};
                g.node_id      = next_node_id++;
                g.layer_id     = static_cast<int32_t>(L);
                g.kind         = LayerOpKind::OpMmeGemm;
                g.name         = "attn_o_proj";
                g.engine       = "MME";
                g.sram_offset  = sram_cur_va;
                g.sram_bytes   = sram_act_bytes;
                g.est_us       = estimate_mme_gemm_us(rows, out_proj_k_local, H, dense_mme_dt, edma_active,
                                                      opts.tune.l0cd_streaming_weights,
                                                      opts.tune.b2b_exec_with_no_fence,
                                                      &g.flops, &g.hbm_bytes);
                g.b2b_no_fence = opts.tune.b2b_exec_with_no_fence;

                OpMmeGemmPayload mp{};
                mp.role             = "attn_o_proj";
                mp.shape            = MmeShapeKey{rows, out_proj_k_local, H, dense_mme_dt, 0u, 1u};
                mp.use_rmw_residual = use_rmw;
                mp.rmw_user_data    = use_rmw ? kGaudi2MmeUserDataRmwBf16Add : 0u;
                mp.l0cd_weights     = opts.tune.l0cd_streaming_weights;
                record_mme_shape(mp.shape);
                g.payload = std::move(mp);
                plan.ops.push_back(std::move(g));
            }
        }

        // (e) Mixer Collective (ZERO ops when TP1!)
        if (auto col = maybe_make_collective(static_cast<int32_t>(L), "mixer_allreduce", out_proj_k_local)) {
            plan.ops.push_back(std::move(*col));
        }

        // (f) Optional Post-Attention Norm (Gemma pre_and_post) or mHC Post-Mix
        if (spec.norm.placement == "pre_and_post") {
            LayerOpNode pnorm{};
            pnorm.node_id      = next_node_id++;
            pnorm.layer_id     = static_cast<int32_t>(L);
            pnorm.kind         = LayerOpKind::OpNorm;
            pnorm.name         = "post_attn_norm";
            pnorm.engine       = "TPC";
            pnorm.sram_offset  = sram_cur_va;
            pnorm.sram_bytes   = sram_act_bytes;
            pnorm.hbm_bytes    = act_hidden_bytes * 2ull;
            pnorm.flops        = static_cast<double>(rows) * H * 4.0;
            pnorm.est_us       = estimate_tpc_us(pnorm.hbm_bytes, 0.7, opts.tune.l0cd_streaming_weights,
                                                 opts.tune.b2b_exec_with_no_fence);
            pnorm.b2b_no_fence = opts.tune.b2b_exec_with_no_fence;

            OpNormPayload np{};
            np.kernel_name    = "rms_norm_bf16";
            np.rows           = rows;
            np.hidden_size    = H;
            np.eps            = static_cast<float>(spec.norm.eps);
            np.gemma_plus_one = gemma_norm;
            np.is_post_norm   = true;
            pnorm.payload     = std::move(np);
            plan.ops.push_back(std::move(pnorm));
        }

        if (is_mhc) {
            LayerOpNode mhc_post{};
            mhc_post.node_id      = next_node_id++;
            mhc_post.layer_id     = static_cast<int32_t>(L);
            mhc_post.kind         = LayerOpKind::OpMhcResidual;
            mhc_post.name         = "mhc_post_mixer_scatter";
            mhc_post.engine       = "TPC";
            mhc_post.sram_offset  = sram_res_va;
            mhc_post.sram_bytes   = sram_act_bytes * hc_mult;
            mhc_post.hbm_bytes    = act_hidden_bytes * (hc_mult + 1ull);
            mhc_post.flops        = static_cast<double>(rows) * H * hc_mult * 2.0;
            mhc_post.est_us       = estimate_tpc_us(mhc_post.hbm_bytes, 1.2, opts.tune.l0cd_streaming_weights,
                                                    opts.tune.b2b_exec_with_no_fence);
            mhc_post.b2b_no_fence = opts.tune.b2b_exec_with_no_fence;

            OpMhcResidualPayload mp{};
            mp.hc_mult        = hc_mult;
            mp.sinkhorn_iters = 0u;
            mp.kernels        = {"mhc_ms_post_bf16"};
            mhc_post.payload  = std::move(mp);
            plan.ops.push_back(std::move(mhc_post));
        }

        // (g) Engram Gate Fuse (zero stall because pdma_tx0 prefetched during L-1!)
        if (plan.is_engram_fuse) {
            const auto src_it = engram_scheduled_source.find(L);
            const bool prefetched_ahead = (src_it != engram_scheduled_source.end());
            const int32_t sched_src = prefetched_ahead ? src_it->second : static_cast<int32_t>(L);
            const uint64_t xfer =
                static_cast<uint64_t>(rows) * spec.engram.hash_cols * spec.engram.packed_row_bytes;

            LayerOpNode fuse{};
            fuse.node_id      = next_node_id++;
            fuse.layer_id     = static_cast<int32_t>(L);
            fuse.kind         = LayerOpKind::OpEngramPrefetchAndFuse;
            fuse.name         = "engram_gate_fuse_L" + std::to_string(L);
            fuse.engine       = "TPC";
            fuse.sram_offset  = sram_cur_va;
            fuse.sram_bytes   = sram_act_bytes;
            fuse.hbm_bytes    = act_hidden_bytes * 2ull + xfer;
            fuse.flops        = static_cast<double>(rows) * H * 6.0;
            // If prefetched during L-1, zero PCIe stall; otherwise add synchronous PCIe penalty
            const double pcie_stall_us =
                prefetched_ahead ? 0.0 : (1.5 + (static_cast<double>(xfer) / (22.0 * 1e9)) * 1e6);
            fuse.est_us       = estimate_tpc_us(fuse.hbm_bytes, 1.0, opts.tune.l0cd_streaming_weights,
                                                opts.tune.b2b_exec_with_no_fence) + pcie_stall_us;
            fuse.b2b_no_fence = opts.tune.b2b_exec_with_no_fence;

            OpEngramPayload ep{};
            ep.phase              = EngramPhase::GateFuse;
            ep.target_layer       = L;
            ep.scheduled_at_layer = sched_src;
            ep.lead_layers        = std::max<uint32_t>(1u, spec.engram.prefetch_overlap_layers);
            ep.pdma_stream        = "pdma_tx0";
            ep.fuse_kernel        = spec.engram.fuse_kernel;
            ep.transfer_bytes     = xfer;
            ep.zero_stall_overlap = prefetched_ahead;
            fuse.payload          = std::move(ep);
            plan.ops.push_back(std::move(fuse));
        }

        // (h) Pre-FFN Norm (+ mHC pre-collapse if mHC)
        if (is_mhc) {
            LayerOpNode mhc_ffn{};
            mhc_ffn.node_id      = next_node_id++;
            mhc_ffn.layer_id     = static_cast<int32_t>(L);
            mhc_ffn.kind         = LayerOpKind::OpMhcResidual;
            mhc_ffn.name         = "mhc_pre_ffn_collapse";
            mhc_ffn.engine       = "TPC";
            mhc_ffn.sram_offset  = sram_res_va;
            mhc_ffn.sram_bytes   = sram_act_bytes * hc_mult;
            mhc_ffn.hbm_bytes    = act_hidden_bytes * (hc_mult + 1ull);
            mhc_ffn.flops        = static_cast<double>(rows) * H * hc_mult * 2.0;
            mhc_ffn.est_us       = estimate_tpc_us(mhc_ffn.hbm_bytes, 1.5, opts.tune.l0cd_streaming_weights,
                                                   opts.tune.b2b_exec_with_no_fence);
            mhc_ffn.b2b_no_fence = opts.tune.b2b_exec_with_no_fence;

            OpMhcResidualPayload mp{};
            mp.hc_mult        = hc_mult;
            mp.sinkhorn_iters = spec.residual.hc_sinkhorn_iters;
            mp.kernels        = {"mhc_sinkhorn_f32", "mhc_collapse_bf16"};
            mhc_ffn.payload   = std::move(mp);
            plan.ops.push_back(std::move(mhc_ffn));
        }

        {
            const bool fused_res = !is_mhc;
            LayerOpNode norm{};
            norm.node_id      = next_node_id++;
            norm.layer_id     = static_cast<int32_t>(L);
            norm.kind         = LayerOpKind::OpNorm;
            norm.name         = "pre_ffn_norm";
            norm.engine       = "TPC";
            norm.sram_offset  = sram_cur_va;
            norm.sram_bytes   = sram_act_bytes;
            norm.hbm_bytes    = act_hidden_bytes * (fused_res ? 3ull : 2ull);
            norm.flops        = static_cast<double>(rows) * H * 4.0;
            norm.est_us       = estimate_tpc_us(norm.hbm_bytes, 0.8, opts.tune.l0cd_streaming_weights,
                                                opts.tune.b2b_exec_with_no_fence);
            norm.b2b_no_fence = opts.tune.b2b_exec_with_no_fence;

            OpNormPayload np{};
            np.kernel_name        = fused_res ? "residual_add_rms_norm_bf16" : "rms_norm_bf16";
            np.rows               = rows;
            np.hidden_size        = H;
            np.eps                = static_cast<float>(spec.norm.eps);
            np.fused_residual_add = fused_res;
            np.gemma_plus_one     = gemma_norm;
            norm.payload          = std::move(np);
            plan.ops.push_back(std::move(norm));
        }

        // (i) FFN: Width-Gated MoE OR Dense FFN
        uint32_t ffn_down_k_local = div_ceil_u32(spec.ffn.dense_intermediate_size, tp);

        if (plan.is_moe && spec.ffn.moe.enabled) {
            const uint32_t width_gate = opts.tune.moe_sram_mme_min_rows;
            const bool use_mme_path   = (rows >= width_gate);
            const bool is_ep          = (spec.sharding.ep_mode == "ep_local_experts");
            const uint32_t n_local_e  = is_ep ? std::max(1u, div_ceil_u32(spec.ffn.moe.n_routed_experts, tp))
                                              : spec.ffn.moe.n_routed_experts;
            const uint32_t moe_inter_local =
                is_ep ? spec.ffn.moe.moe_intermediate_size
                      : std::max(64u, div_ceil_u32(spec.ffn.moe.moe_intermediate_size, tp));
            ffn_down_k_local = moe_inter_local;

            const uint64_t moe_scratch_bytes =
                static_cast<uint64_t>(sram_tile_rows) * std::min(moe_inter_local * 2u, H) * sizeof(uint16_t);
            const uint64_t moe_scratch_va = alloc_sram(moe_scratch_bytes);

            // Build real 256B-aligned ARC conditional_activation ECB list via MoeArcDispatchBuilder
            const uint32_t arc_slots = std::min<uint32_t>(n_local_e, kExpertMappingEntryCount);
            std::vector<MoeDispatchExpertOp> arc_ops(arc_slots);
            for (uint32_t s = 0u; s < arc_slots; ++s) {
                arc_ops[s].slot_index         = static_cast<uint8_t>(s);
                arc_ops[s].wd_ctxt_id         = static_cast<uint8_t>(s % kWdCtxtCount);
                arc_ops[s].wd_ctxt_size_bytes = static_cast<uint16_t>(sizeof(MmeWdCtxt));
                arc_ops[s].wd_ctxt_dccm_off   = static_cast<uint16_t>((s % kWdCtxtCount) * sizeof(MmeWdCtxt));
                arc_ops[s].wd_ctxt_src_off    = s * 64u;
                arc_ops[s].yield              = true;
            }
            MoeArcDispatchBuilder arc_builder;
            arc_builder.begin(true);
            arc_builder.emit_moe_layer_dispatch(static_cast<uint8_t>(kRecipeBaseIndex0),
                                                0u, 0u, arc_ops.data(), arc_ops.size(), true);
            arc_builder.finish_256();

            OpMoeDispatchPayload mp{};
            mp.router_kernel                  = "moe_router_topk_bf16";
            mp.act_kernel                     = "swiglu_bf16";
            mp.exec_path                      = use_mme_path ? MoeExecutionPath::RollingRmwSramMme
                                                             : MoeExecutionPath::TpcStreamingGemv;
            mp.n_routed_experts               = spec.ffn.moe.n_routed_experts;
            mp.n_local_experts                = n_local_e;
            mp.top_k                          = spec.ffn.moe.num_experts_per_tok;
            mp.moe_inter_local                = moe_inter_local;
            mp.rows                           = rows;
            mp.width_gate_threshold           = width_gate;
            mp.use_arc_conditional_activation = true;
            mp.arc_ecb_chunks_256             = arc_builder.num_chunks_256();
            mp.use_mme_rmw_accum              = opts.tune.enable_mme_rmw_residual;
            mp.rmw_user_data                  = opts.tune.enable_mme_rmw_residual
                                                    ? kGaudi2MmeUserDataRmwBf16Add
                                                    : 0u;
            mp.l0cd_weights                   = opts.tune.l0cd_streaming_weights;

            const MmeDType moe_mme_dt =
                starts_with(spec.ffn.moe.expert_weight_dtype, "F8_") ? MmeDType::FP8_143 : MmeDType::BF16;
            if (spec.ffn.moe.expert_weight_dtype == "FP4_E2M1" ||
                spec.ffn.moe.expert_weight_dtype == "MXFP4" ||
                spec.ffn.moe.expert_weight_dtype == "NVFP4") {
                mp.unpack_or_dequant_kernel = "banz_mxfp4_weight_unpack_sram";
            } else if (starts_with(spec.ffn.moe.expert_weight_dtype, "INT4")) {
                mp.unpack_or_dequant_kernel = "banz_int4_weight_unpack_sram";
                // Verify real INT4 SRAM unpack plan against silicon_turbo (#8)
                Int4WeightUnpackSramParams up{};
                up.hbm_packed_w_va  = 0x0000002000000000ULL;
                up.hbm_scales_va    = 0x0000002100000000ULL;
                up.sram_out_bf16_va = edma_active ? ping_pong.active_compute_addr() : moe_scratch_va;
                up.k_dim            = (H >= 256u) ? (H & ~255u) : 256u;
                up.n_dim            = std::min<uint32_t>(moe_inter_local, 1024u);
                up.group_size       = 128u;
                Int4WeightUnpackPlan up_plan{};
                if (!build_int4_weight_unpack_sram_plan(up, up_plan)) {
                    rep.errors.push_back("Failed to build INT4 weight unpack SRAM plan on layer " +
                                         std::to_string(L));
                }
            } else if (starts_with(spec.ffn.moe.expert_weight_dtype, "F8_") ||
                       starts_with(spec.ffn.moe.expert_weight_dtype, "FP8")) {
                mp.unpack_or_dequant_kernel = "fp8_dequant_bf16";
            }

            const uint32_t avg_rows_per_expert = std::max(1u, div_ceil_u32(rows * mp.top_k, std::max(1u, n_local_e)));
            mp.gate_up_shape = MmeShapeKey{avg_rows_per_expert, H, moe_inter_local * 2u, moe_mme_dt, 0u, 1u};
            mp.down_shape    = MmeShapeKey{avg_rows_per_expert, moe_inter_local, H, moe_mme_dt, 0u, 1u};
            if (use_mme_path) {
                record_mme_shape(mp.gate_up_shape);
                record_mme_shape(mp.down_shape);
            }

            // Expected active distinct experts via occupancy formula: E * (1 - ((E-1)/E)^(rows*top_k))
            const double E_d = static_cast<double>(std::max(1u, n_local_e));
            const double expected_active =
                E_d * (1.0 - std::pow(1.0 - 1.0 / E_d, static_cast<double>(rows * mp.top_k)));
            const double e_bpp = weight_bytes_per_param(spec.ffn.moe.expert_weight_dtype);
            const double active_weight_bytes =
                expected_active * 3.0 * static_cast<double>(H) * static_cast<double>(moe_inter_local) * e_bpp;
            const double moe_flops =
                2.0 * static_cast<double>(rows * mp.top_k) * 3.0 * static_cast<double>(H) *
                static_cast<double>(moe_inter_local);

            const Gaudi2RooflineHw hw{};
            double moe_us = 0.0;
            if (use_mme_path) {
                const double bw = hw.hbm_bw_gbps * (opts.tune.l0cd_streaming_weights ? hw.hbm_l0cd_gain : 1.0);
                const double peak_tf = (moe_mme_dt == MmeDType::FP8_143) ? hw.mme_fp8_tflops : hw.mme_bf16_tflops;
                const double comp_us = (moe_flops / (peak_tf * 1e12)) * 1e6;
                const double bw_us   = (active_weight_bytes / (bw * 1e9)) * 1e6;
                const double cold_skip_us = 0.02 * std::max(0.0, E_d - expected_active); // 20ns/cold expert on ARC
                moe_us = std::max(comp_us, bw_us) + hw.moe_mme_setup_us + cold_skip_us +
                         (opts.tune.b2b_exec_with_no_fence ? 1.0 : 2.2);
            } else {
                // TPC streaming GEMV (great for R=1..8, scales linearly with R on compute)
                const double bw = hw.tpc_streaming_bw_gbps * (opts.tune.l0cd_streaming_weights ? hw.hbm_l0cd_gain : 1.0);
                const double bw_us   = (active_weight_bytes / (bw * 1e9)) * 1e6;
                const double comp_us = (moe_flops / (35.0 * 1e12)) * 1e6; // 24 TPC BF16 VPU MAC throughput
                moe_us = std::max(comp_us, bw_us) + hw.moe_tpc_setup_us +
                         (opts.tune.b2b_exec_with_no_fence ? 0.8 : 1.8);
            }

            LayerOpNode moe{};
            moe.node_id      = next_node_id++;
            moe.layer_id     = static_cast<int32_t>(L);
            moe.kind         = LayerOpKind::OpMoeDispatch;
            moe.name         = use_mme_path ? "moe_arc_sram_mme" : "moe_tpc_streaming_gemv";
            moe.engine       = use_mme_path ? "MME" : "TPC";
            moe.sram_offset  = moe_scratch_va;
            moe.sram_bytes   = moe_scratch_bytes;
            moe.hbm_bytes    = static_cast<uint64_t>(active_weight_bytes);
            moe.flops        = moe_flops;
            moe.est_us       = moe_us;
            moe.b2b_no_fence = opts.tune.b2b_exec_with_no_fence;
            moe.payload      = std::move(mp);
            plan.ops.push_back(std::move(moe));

            // Shared expert (if any)
            if (spec.ffn.moe.n_shared_experts > 0u) {
                const uint32_t sh_i = std::max(
                    64u,
                    div_ceil_u32((spec.ffn.moe.shared_intermediate_size > 0u
                                      ? spec.ffn.moe.shared_intermediate_size
                                      : spec.ffn.moe.moe_intermediate_size) *
                                     spec.ffn.moe.n_shared_experts,
                                 tp));
                LayerOpNode sh_up{};
                sh_up.node_id      = next_node_id++;
                sh_up.layer_id     = static_cast<int32_t>(L);
                sh_up.kind         = LayerOpKind::OpMmeGemm;
                sh_up.name         = "moe_shared_gate_up";
                sh_up.engine       = "MME";
                sh_up.sram_offset  = moe_scratch_va;
                sh_up.sram_bytes   = moe_scratch_bytes;
                sh_up.est_us       = estimate_mme_gemm_us(rows, H, sh_i * 2u, dense_mme_dt, edma_active,
                                                          opts.tune.l0cd_streaming_weights,
                                                          opts.tune.b2b_exec_with_no_fence,
                                                          &sh_up.flops, &sh_up.hbm_bytes);
                sh_up.b2b_no_fence = opts.tune.b2b_exec_with_no_fence;

                OpMmeGemmPayload shp{};
                shp.role            = "moe_shared_gate_up";
                shp.shape           = MmeShapeKey{rows, H, sh_i * 2u, dense_mme_dt, 0u, 1u};
                shp.post_act_kernel = "swiglu_bf16";
                shp.l0cd_weights    = opts.tune.l0cd_streaming_weights;
                record_mme_shape(shp.shape);
                sh_up.payload = std::move(shp);
                plan.ops.push_back(std::move(sh_up));

                LayerOpNode sh_dn{};
                sh_dn.node_id      = next_node_id++;
                sh_dn.layer_id     = static_cast<int32_t>(L);
                sh_dn.kind         = LayerOpKind::OpMmeGemm;
                sh_dn.name         = "moe_shared_down";
                sh_dn.engine       = "MME";
                sh_dn.sram_offset  = sram_cur_va;
                sh_dn.sram_bytes   = sram_act_bytes;
                sh_dn.est_us       = estimate_mme_gemm_us(rows, sh_i, H, dense_mme_dt, edma_active,
                                                          opts.tune.l0cd_streaming_weights,
                                                          opts.tune.b2b_exec_with_no_fence,
                                                          &sh_dn.flops, &sh_dn.hbm_bytes);
                sh_dn.b2b_no_fence = opts.tune.b2b_exec_with_no_fence;

                OpMmeGemmPayload sdp{};
                sdp.role             = "moe_shared_down";
                sdp.shape            = MmeShapeKey{rows, sh_i, H, dense_mme_dt, 0u, 1u};
                sdp.use_rmw_residual = opts.tune.enable_mme_rmw_residual;
                sdp.rmw_user_data    = opts.tune.enable_mme_rmw_residual ? kGaudi2MmeUserDataRmwBf16Add : 0u;
                sdp.l0cd_weights     = opts.tune.l0cd_streaming_weights;
                record_mme_shape(sdp.shape);
                sh_dn.payload = std::move(sdp);
                plan.ops.push_back(std::move(sh_dn));
            }
        } else {
            // Dense FFN (Gate+Up -> SwiGLU/GeGLU -> Down)
            const uint32_t inter_local = std::max(128u, div_ceil_u32(spec.ffn.dense_intermediate_size, tp));
            ffn_down_k_local = inter_local;
            const uint64_t ffn_scratch_bytes =
                static_cast<uint64_t>(sram_tile_rows) * std::min(inter_local, H * 2u) * sizeof(uint16_t);
            const uint64_t ffn_scratch_va = alloc_sram(ffn_scratch_bytes);

            LayerOpNode up{};
            up.node_id      = next_node_id++;
            up.layer_id     = static_cast<int32_t>(L);
            up.kind         = LayerOpKind::OpMmeGemm;
            up.name         = "ffn_dense_gate_up";
            up.engine       = "MME";
            up.sram_offset  = ffn_scratch_va;
            up.sram_bytes   = ffn_scratch_bytes;
            up.est_us       = estimate_mme_gemm_us(rows, H, inter_local * 2u, dense_mme_dt, edma_active,
                                                   opts.tune.l0cd_streaming_weights,
                                                   opts.tune.b2b_exec_with_no_fence,
                                                   &up.flops, &up.hbm_bytes);
            up.b2b_no_fence = opts.tune.b2b_exec_with_no_fence;

            OpMmeGemmPayload upp{};
            upp.role            = "ffn_dense_gate_up";
            upp.shape           = MmeShapeKey{rows, H, inter_local * 2u, dense_mme_dt, 0u, 1u};
            upp.post_act_kernel = "swiglu_bf16";
            upp.l0cd_weights    = opts.tune.l0cd_streaming_weights;
            if (dense_mme_dt == MmeDType::FP8_143) upp.aux_dequant_kernel = "fp8_dequant_bf16";
            record_mme_shape(upp.shape);
            up.payload = std::move(upp);
            plan.ops.push_back(std::move(up));

            const bool use_rmw = opts.tune.enable_mme_rmw_residual && (tp == 1u) && !is_mhc &&
                                 (spec.norm.placement != "pre_and_post");
            LayerOpNode dn{};
            dn.node_id      = next_node_id++;
            dn.layer_id     = static_cast<int32_t>(L);
            dn.kind         = LayerOpKind::OpMmeGemm;
            dn.name         = "ffn_dense_down";
            dn.engine       = "MME";
            dn.sram_offset  = sram_cur_va;
            dn.sram_bytes   = sram_act_bytes;
            dn.est_us       = estimate_mme_gemm_us(rows, inter_local, H, dense_mme_dt, edma_active,
                                                   opts.tune.l0cd_streaming_weights,
                                                   opts.tune.b2b_exec_with_no_fence,
                                                   &dn.flops, &dn.hbm_bytes);
            dn.b2b_no_fence = opts.tune.b2b_exec_with_no_fence;

            OpMmeGemmPayload dnp{};
            dnp.role             = "ffn_dense_down";
            dnp.shape            = MmeShapeKey{rows, inter_local, H, dense_mme_dt, 0u, 1u};
            dnp.use_rmw_residual = use_rmw;
            dnp.rmw_user_data    = use_rmw ? kGaudi2MmeUserDataRmwBf16Add : 0u;
            dnp.l0cd_weights     = opts.tune.l0cd_streaming_weights;
            record_mme_shape(dnp.shape);
            dn.payload = std::move(dnp);
            plan.ops.push_back(std::move(dn));
        }

        // (j) FFN Collective (ZERO ops when TP1!)
        if (auto col = maybe_make_collective(static_cast<int32_t>(L), "ffn_allreduce", ffn_down_k_local)) {
            plan.ops.push_back(std::move(*col));
        }

        // (k) Optional Post-FFN Norm or mHC Post-Mix
        if (spec.norm.placement == "pre_and_post") {
            LayerOpNode pnorm{};
            pnorm.node_id      = next_node_id++;
            pnorm.layer_id     = static_cast<int32_t>(L);
            pnorm.kind         = LayerOpKind::OpNorm;
            pnorm.name         = "post_ffn_norm";
            pnorm.engine       = "TPC";
            pnorm.sram_offset  = sram_cur_va;
            pnorm.sram_bytes   = sram_act_bytes;
            pnorm.hbm_bytes    = act_hidden_bytes * 2ull;
            pnorm.flops        = static_cast<double>(rows) * H * 4.0;
            pnorm.est_us       = estimate_tpc_us(pnorm.hbm_bytes, 0.7, opts.tune.l0cd_streaming_weights,
                                                 opts.tune.b2b_exec_with_no_fence);
            pnorm.b2b_no_fence = opts.tune.b2b_exec_with_no_fence;

            OpNormPayload np{};
            np.kernel_name    = "rms_norm_bf16";
            np.rows           = rows;
            np.hidden_size    = H;
            np.eps            = static_cast<float>(spec.norm.eps);
            np.gemma_plus_one = gemma_norm;
            np.is_post_norm   = true;
            pnorm.payload     = std::move(np);
            plan.ops.push_back(std::move(pnorm));
        }

        if (is_mhc) {
            LayerOpNode mhc_post{};
            mhc_post.node_id      = next_node_id++;
            mhc_post.layer_id     = static_cast<int32_t>(L);
            mhc_post.kind         = LayerOpKind::OpMhcResidual;
            mhc_post.name         = "mhc_post_ffn_scatter";
            mhc_post.engine       = "TPC";
            mhc_post.sram_offset  = sram_res_va;
            mhc_post.sram_bytes   = sram_act_bytes * hc_mult;
            mhc_post.hbm_bytes    = act_hidden_bytes * (hc_mult + 1ull);
            mhc_post.flops        = static_cast<double>(rows) * H * hc_mult * 2.0;
            mhc_post.est_us       = estimate_tpc_us(mhc_post.hbm_bytes, 1.2, opts.tune.l0cd_streaming_weights,
                                                    opts.tune.b2b_exec_with_no_fence);
            mhc_post.b2b_no_fence = opts.tune.b2b_exec_with_no_fence;

            OpMhcResidualPayload mp{};
            mp.hc_mult        = hc_mult;
            mp.sinkhorn_iters = 0u;
            mp.kernels        = {"mhc_ms_post_bf16"};
            mhc_post.payload  = std::move(mp);
            plan.ops.push_back(std::move(mhc_post));
        }

        for (const auto& op : plan.ops) {
            plan.est_layer_us += op.est_us;
        }
        plan.sram_peak_bytes = arena.used_bytes();

        arena.rewind(layer_sram_mark);
        if (edma_active) {
            ping_pong.swap_banks();
        }
        out_graph.layers_.push_back(std::move(plan));
    }

    // 6) Build Epilogue Ops (`layer_id = -2`): Final Norm + LM Head (+ 32K SRAM shortlist) + Sample/Unmask
    {
        const uint64_t epi_mark = arena.checkpoint();
        const uint32_t epi_num_seqs = std::max(1u, opts.max_concurrent_seqs);
        const uint64_t epi_max_verify_rows =
            static_cast<uint64_t>(epi_num_seqs) * (1ull + static_cast<uint64_t>(opts.max_draft_k));
        // During autoregressive prefill (`rows > num_seqs * (1 + max_draft_k)`), only the last
        // token row per sequence requires final_norm, lm_head, and sampling; block diffusion
        // models still require all `rows` in the denoised block.
        const uint32_t epi_rows =
            (!is_block_diff && static_cast<uint64_t>(rows) > epi_max_verify_rows)
                ? std::min(rows, epi_num_seqs)
                : rows;
        const uint64_t epi_act_hidden_bytes =
            static_cast<uint64_t>(epi_rows) * H * sizeof(uint16_t);
        const uint64_t epi_sram_act_bytes =
            static_cast<uint64_t>(std::min(epi_rows, sram_tile_rows)) * H * sizeof(uint16_t);

        // Final Norm
        {
            LayerOpNode fn{};
            fn.node_id      = next_node_id++;
            fn.layer_id     = -2;
            fn.kind         = LayerOpKind::OpNorm;
            fn.name         = "final_norm";
            fn.engine       = "TPC";
            fn.sram_offset  = sram_cur_va;
            fn.sram_bytes   = epi_sram_act_bytes;
            fn.hbm_bytes    = epi_act_hidden_bytes * 2ull;
            fn.flops        = static_cast<double>(epi_rows) * H * 4.0;
            fn.est_us       = estimate_tpc_us(fn.hbm_bytes, 0.8, opts.tune.l0cd_streaming_weights,
                                              opts.tune.b2b_exec_with_no_fence);
            fn.b2b_no_fence = opts.tune.b2b_exec_with_no_fence;

            OpNormPayload np{};
            np.kernel_name    = "rms_norm_bf16";
            np.rows           = epi_rows;
            np.hidden_size    = H;
            np.eps            = static_cast<float>(spec.norm.eps);
            np.gemma_plus_one = gemma_norm;
            fn.payload        = std::move(np);
            out_graph.epilogue_ops_.push_back(std::move(fn));
        }

        // LM Head MME GEMM (+ 32K SRAM shortlist buffer)
        {
            const uint32_t vocab_local   = div_ceil_u32(spec.vocab_size, tp);
            const bool use_shortlist     = (spec.vocab_size > kShortlistVocabSize);
            const uint32_t shortlist_v   = use_shortlist ? kShortlistVocabSize : spec.vocab_size;
            const uint32_t sl_tile_rows  = std::min<uint32_t>(epi_rows, 32u);
            const uint64_t shortlist_sz  = static_cast<uint64_t>(sl_tile_rows) * shortlist_v * sizeof(uint16_t);
            const uint64_t shortlist_va  = alloc_sram(shortlist_sz);

            LayerOpNode lm{};
            lm.node_id      = next_node_id++;
            lm.layer_id     = -2;
            lm.kind         = LayerOpKind::OpMmeGemm;
            lm.name         = "lm_head_sram_shortlist";
            lm.engine       = "MME";
            lm.sram_offset  = shortlist_va;
            lm.sram_bytes   = shortlist_sz;
            lm.est_us       = estimate_mme_gemm_us(epi_rows, H, vocab_local, MmeDType::BF16, false,
                                                   opts.tune.l0cd_streaming_weights,
                                                   opts.tune.b2b_exec_with_no_fence,
                                                   &lm.flops, &lm.hbm_bytes);
            lm.b2b_no_fence = opts.tune.b2b_exec_with_no_fence;

            OpMmeGemmPayload mp{};
            mp.role               = "lm_head";
            mp.shape              = MmeShapeKey{epi_rows, H, vocab_local, MmeDType::BF16, 0u, 1u};
            mp.use_sram_shortlist = use_shortlist;
            mp.shortlist_vocab    = shortlist_v;
            mp.l0cd_weights       = opts.tune.l0cd_streaming_weights;
            record_mme_shape(mp.shape);
            lm.payload = std::move(mp);
            out_graph.epilogue_ops_.push_back(std::move(lm));
        }

        // Sample OR Block-Diffusion Unmask
        {
            LayerOpNode smp{};
            smp.node_id      = next_node_id++;
            smp.layer_id     = -2;
            smp.kind         = LayerOpKind::OpSampleOrUnmask;
            smp.engine       = "TPC";
            smp.sram_offset  = sram_cur_va;
            smp.sram_bytes   = epi_sram_act_bytes;
            smp.hbm_bytes    = static_cast<uint64_t>(epi_rows) * spec.vocab_size * sizeof(uint16_t) / tp;
            smp.flops        = static_cast<double>(epi_rows) * spec.vocab_size / static_cast<double>(tp) * 3.0;
            smp.est_us       = estimate_tpc_us(smp.hbm_bytes, 3.0, opts.tune.l0cd_streaming_weights,
                                               opts.tune.b2b_exec_with_no_fence);
            smp.b2b_no_fence = opts.tune.b2b_exec_with_no_fence;

            OpSampleOrUnmaskPayload sp{};
            if (is_block_diff) {
                smp.name                 = "diffusion_block_unmask";
                sp.is_block_diffusion    = true;
                sp.block_size            = spec.decode_loop.block_diffusion.block_size;
                sp.mask_token_id         = spec.decode_loop.block_diffusion.mask_token_id;
                sp.max_denoise_steps     = spec.decode_loop.block_diffusion.max_denoise_steps_per_block;
                sp.confidence_threshold  = spec.decode_loop.block_diffusion.confidence_threshold;
                sp.remask_threshold      = spec.decode_loop.block_diffusion.remask_threshold;
                sp.commit_kv_on_converge = spec.decode_loop.block_diffusion.commit_kv_on_block_converge;
                sp.kernels               = {spec.decode_loop.block_diffusion.unmask_kernel};
            } else {
                smp.name              = "vocab_bitmask_penalty_sampler";
                sp.is_block_diffusion = false;
                sp.kernels            = {"apply_vocab_bitmask", "batched_sampler_penalty_bf16",
                                         "argmax_finish_i32", "vocab_seen_bitset_update"};
            }
            smp.payload = std::move(sp);
            out_graph.epilogue_ops_.push_back(std::move(smp));
        }

        arena.rewind(epi_mark);
    }

    // 7) Static Verification: Kernel Registry, SRAM < 48 MiB, HBM <= 94 GiB, Engram & Diffusion
    std::set<std::string> ref_set;
    std::set<std::string> miss_set;
    std::set<std::string> pending_opt_set;
    auto check_ops = [&](const std::vector<LayerOpNode>& ops) {
        for (const auto& op : ops) {
            for (const auto& k : op.referenced_kernels()) {
                ref_set.insert(k);
                if (is_canonical_tpc_kernel(k)) {
                    continue;
                }
                if (is_optional_tpc_kernel(k)) {
                    pending_opt_set.insert(k);
                } else {
                    miss_set.insert(k);
                }
            }
        }
    };
    check_ops(out_graph.prologue_ops_);
    for (const auto& lp : out_graph.layers_) check_ops(lp.ops);
    check_ops(out_graph.epilogue_ops_);

    rep.referenced_kernels.assign(ref_set.begin(), ref_set.end());
    rep.missing_kernels.assign(miss_set.begin(), miss_set.end());
    rep.pending_optional_kernels.assign(pending_opt_set.begin(), pending_opt_set.end());
    if (!rep.missing_kernels.empty()) {
        rep.errors.push_back("Missing TPC-C kernels from 31-kernel registry: " +
                             std::to_string(rep.missing_kernels.size()));
    }

    // Verify SRAM peak strictly within queried `sram_total` above 64 KiB bottom guard
    rep.sram.peak_used_bytes             = arena.peak_bytes();
    rep.sram.peak_total_with_guard_bytes = kSramReservedBottom + arena.peak_bytes();
    rep.sram.fits_in_sram =
        (rep.sram.peak_used_bytes <= rep.sram.usable_sram_bytes) &&
        (rep.sram.peak_total_with_guard_bytes <= sram_total) &&
        rep.sram.all_128b_aligned;
    if (!rep.sram.fits_in_sram) {
        rep.errors.push_back("SRAM peak allocation exceeds 48 MiB above 64 KiB bottom guard");
    }

    // Verify Engram L-1 lead prefetch pairing for every active Engram fuse node
    if (spec.engram.enabled && opts.tune.enable_engram_lead_prefetch) {
        for (const auto& lp : out_graph.layers_) {
            if (!lp.is_engram_fuse) continue;
            bool found_fuse = false;
            bool zero_stall = false;
            for (const auto& op : lp.ops) {
                if (op.kind == LayerOpKind::OpEngramPrefetchAndFuse) {
                    const auto& ep = std::get<OpEngramPayload>(op.payload);
                    if (ep.phase == EngramPhase::GateFuse) {
                        found_fuse = true;
                        zero_stall = ep.zero_stall_overlap &&
                                     (ep.scheduled_at_layer < static_cast<int32_t>(lp.logical_layer_id));
                    }
                }
            }
            if (!found_fuse || !zero_stall) {
                rep.engram_lead_schedule_ok = false;
                rep.errors.push_back("Engram layer " + std::to_string(lp.logical_layer_id) +
                                     " missing preceding L-1 pdma_tx0 prefetch");
            }
        }
    }

    // Verify Block-Diffusion unmask node if decode_loop is BlockDiffusion
    if (is_block_diff) {
        bool found_unmask = false;
        for (const auto& op : out_graph.epilogue_ops_) {
            if (op.kind == LayerOpKind::OpSampleOrUnmask) {
                const auto& sp = std::get<OpSampleOrUnmaskPayload>(op.payload);
                if (sp.is_block_diffusion && sp.block_size == spec.decode_loop.block_diffusion.block_size) {
                    found_unmask = true;
                }
            }
        }
        if (!found_unmask) {
            rep.diffusion_unmask_ok = false;
            rep.errors.push_back("Block-Diffusion model missing diffusion_unmask_step epilogue node");
        }
    }

    // 8) Compute Per-Rank HBM Budget (Weights + KV + CoW Recurrent + Activations + Workspaces)
    uint64_t weights_bytes =
        estimate_embed_lm_head_bytes_per_rank(spec, tp, opts.mode, opts.tune.synthetic_tie_embed_lm_head);
    uint32_t active_attn_layers = 0u;
    uint32_t active_rec_layers  = 0u;
    for (uint32_t L : out_graph.selected_layer_ids_) {
        weights_bytes += estimate_layer_weight_bytes_per_rank(spec, L, tp);
        if (spec.is_attention_layer(L)) ++active_attn_layers;
        if (spec.is_recurrent_layer(L)) ++active_rec_layers;
    }

    const double kv_bpp = kv_bytes_per_elem(spec.kv_cache.dtype);
    const bool is_mla   = (spec.attention.q_lora_rank > 0u || spec.attention.kv_lora_rank > 0u);
    const uint32_t nk_local = std::max(1u, div_ceil_u32(spec.attention.num_key_value_heads, tp));
    const double kv_elems_per_tok_per_layer =
        is_mla ? static_cast<double>(spec.attention.kv_lora_rank + spec.attention.qk_rope_head_dim)
               : static_cast<double>(2u * nk_local * spec.attention.head_dim);
    const uint32_t blocks_per_seq = div_ceil_u32(opts.context_len, spec.kv_cache.block_tokens);
    const uint64_t kv_tokens_alloc =
        static_cast<uint64_t>(opts.max_concurrent_seqs) * blocks_per_seq * spec.kv_cache.block_tokens;
    const uint64_t kv_bytes = align_up_u64(
        static_cast<uint64_t>(static_cast<double>(active_attn_layers) *
                              static_cast<double>(kv_tokens_alloc) *
                              kv_elems_per_tok_per_layer * kv_bpp),
        kAlign256);

    const uint32_t rec_heads_local =
        spec.recurrent.enabled ? std::max(1u, div_ceil_u32(spec.recurrent.num_heads, tp)) : 0u;
    const uint64_t rec_state_per_slot =
        static_cast<uint64_t>(rec_heads_local) * spec.recurrent.head_dim * spec.recurrent.head_dim * 4ull +
        static_cast<uint64_t>(rec_heads_local) * spec.recurrent.head_dim *
            spec.recurrent.short_conv_kernel_size * 2ull;
    const uint64_t recurrent_cow_bytes = align_up_u64(
        static_cast<uint64_t>(active_rec_layers) * opts.max_concurrent_seqs * cow_slots * rec_state_per_slot,
        kAlign256);

    const uint64_t activations_bytes = align_up_u64(
        act_hidden_bytes * (hc_mult + 4ull) +
            static_cast<uint64_t>(rows) * spec.vocab_size * sizeof(uint16_t) / tp,
        kAlign256);
    const uint64_t workspaces_bytes = 256ULL * 1024ULL * 1024ULL; // 256 MiB SCAL/ECB/kernel text/scratch

    rep.hbm.weights_bytes         = weights_bytes;
    rep.hbm.kv_cache_bytes        = kv_bytes;
    rep.hbm.recurrent_cow_bytes   = recurrent_cow_bytes;
    rep.hbm.activations_bytes     = activations_bytes;
    rep.hbm.workspaces_bytes      = workspaces_bytes;
    rep.hbm.engram_host_ram_bytes = estimate_engram_host_ram_bytes(spec);
    rep.hbm.total_hbm_bytes =
        weights_bytes + kv_bytes + recurrent_cow_bytes + activations_bytes + workspaces_bytes;
    rep.hbm.budget_limit_bytes = opts.hbm_budget_bytes;
    rep.hbm.fits_in_hbm        = (rep.hbm.total_hbm_bytes <= opts.hbm_budget_bytes);
    if (!rep.hbm.fits_in_hbm) {
        rep.errors.push_back("Estimated HBM footprint (" +
                             std::to_string(rep.hbm.total_hbm_bytes / (1024ull * 1024ull)) +
                             " MiB) exceeds budget (" +
                             std::to_string(opts.hbm_budget_bytes / (1024ull * 1024ull)) + " MiB)");
    }

    // 9) Build Deterministic Dry-Run Trace & Roofline Latency Estimate
    double cum_us = 0.0;
    uint32_t step_idx = 0u;
    RooflineEstimate roof{};
    roof.active_layers        = static_cast<uint32_t>(out_graph.layers_.size());
    roof.total_layers         = spec.num_hidden_layers;
    roof.extrapolation_factor =
        (roof.active_layers > 0u)
            ? (static_cast<double>(roof.total_layers) / static_cast<double>(roof.active_layers))
            : 1.0;

    auto emit_trace = [&](const std::vector<LayerOpNode>& ops, bool is_layer_body) {
        for (const auto& op : ops) {
            cum_us += op.est_us;
            DryRunTraceEntry tr{};
            tr.step_idx    = step_idx++;
            tr.layer_id    = op.layer_id;
            tr.kind        = op.kind;
            tr.name        = op.name;
            tr.engine      = op.engine;
            tr.sram_offset = op.sram_offset;
            tr.hbm_bytes   = op.hbm_bytes;
            tr.flops       = op.flops;
            tr.est_us      = op.est_us;
            tr.cum_us      = cum_us;
            out_graph.dry_run_trace_.push_back(std::move(tr));

            add_timing_category(roof.breakdown_us, op.kind, op.est_us);
            if (is_layer_body) roof.active_layers_us += op.est_us;
            else roof.prologue_epilogue_us += op.est_us;
        }
    };

    emit_trace(out_graph.prologue_ops_, false);
    for (const auto& lp : out_graph.layers_) {
        emit_trace(lp.ops, true);
    }
    emit_trace(out_graph.epilogue_ops_, false);

    roof.active_step_us            = roof.prologue_epilogue_us + roof.active_layers_us;
    roof.extrapolated_full_step_us = roof.prologue_epilogue_us + roof.active_layers_us * roof.extrapolation_factor;
    roof.projected_tokens_per_sec =
        (roof.extrapolated_full_step_us > 0.0)
            ? (static_cast<double>(rows) * 1e6 / roof.extrapolated_full_step_us)
            : 0.0;

    out_graph.roofline_ = roof;

    rep.ok = rep.errors.empty() && rep.missing_kernels.empty() && rep.sram.fits_in_sram &&
             rep.hbm.fits_in_hbm && rep.tp_valid && rep.tp8_lane_or_ok &&
             rep.kv_block_128_ok && rep.engram_lead_schedule_ok && rep.diffusion_unmask_ok;
    out_graph.verification_ = rep;
    out_graph.compiled_     = rep.ok;

    if (out_report) *out_report = rep;
    return rep.ok;
}

uint32_t LayerGraph::total_op_count() const noexcept {
    uint32_t n = static_cast<uint32_t>(prologue_ops_.size() + epilogue_ops_.size());
    for (const auto& lp : layers_) n += static_cast<uint32_t>(lp.ops.size());
    return n;
}

uint32_t LayerGraph::collective_op_count() const noexcept {
    uint32_t n = 0u;
    for (const auto& lp : layers_) {
        for (const auto& op : lp.ops) {
            if (op.kind == LayerOpKind::OpCollective) ++n;
        }
    }
    return n;
}

std::vector<std::string> LayerGraph::bnzw_selective_prefixes() const {
    std::vector<std::string> prefixes = {
        "embed_tokens",
        "model.embed_tokens",
        "model.language_model.embed_tokens",
        "norm",
        "model.norm",
        "model.language_model.norm",
        "model.language_model.hyper_connection_mixer",
        "lm_head",
    };
    for (uint32_t L : selected_layer_ids_) {
        prefixes.push_back("layers." + std::to_string(L) + ".");
        prefixes.push_back("model.layers." + std::to_string(L) + ".");
        prefixes.push_back("model.language_model.layers." + std::to_string(L) + ".");
    }
    return prefixes;
}

const WeightSlotBinding* WeightBindingTable::find(uint32_t node_id,
                                                  const std::string& slot_role) const noexcept {
    const auto it = by_node.find(node_id);
    if (it == by_node.end()) return nullptr;
    for (size_t idx : it->second) {
        if (idx < bindings.size() && bindings[idx].slot_role == slot_role) {
            return &bindings[idx];
        }
    }
    return nullptr;
}

std::vector<const WeightSlotBinding*> WeightBindingTable::for_node(uint32_t node_id) const {
    std::vector<const WeightSlotBinding*> out;
    const auto it = by_node.find(node_id);
    if (it == by_node.end()) return out;
    out.reserve(it->second.size());
    for (size_t idx : it->second) {
        if (idx < bindings.size()) out.push_back(&bindings[idx]);
    }
    return out;
}

bool LayerGraph::bind_weights(const BnzwWeightMap& weights,
                              std::vector<std::string>* missing_out,
                              WeightBindingTable* table_out) {
    WeightBindingTable tbl{};
    const std::string mt_low = to_lower_ascii(spec_.hf_model_type);
    const std::string id_low = to_lower_ascii(spec_.model_id);
    const bool is_qwen4 = (mt_low.find("qwen4") != std::string::npos) ||
                          (id_low.find("qwen4") != std::string::npos);
    const bool is_glm5  = (mt_low.find("glm5") != std::string::npos) ||
                          (id_low.find("glm-5") != std::string::npos) ||
                          (id_low.find("glm5") != std::string::npos);
    tbl.family = is_qwen4 ? "qwen4" : (is_glm5 ? "glm5_next" : "hf_standard");

    // Detect tensor namespace prefix present in `.bnzw`
    auto has_prefix = [&](const char* pfx) -> bool {
        const size_t n = std::strlen(pfx);
        for (const auto& kv : weights.by_name) {
            if (kv.first.size() >= n && std::memcmp(kv.first.data(), pfx, n) == 0) {
                return true;
            }
        }
        return false;
    };
    if (has_prefix("model.language_model.")) {
        tbl.prefix = "model.language_model.";
    } else if (has_prefix("language_model.model.")) {
        tbl.prefix = "language_model.model.";
    } else if (has_prefix("model.")) {
        tbl.prefix = "model.";
    } else if (spec_.multimodal_vision && (is_qwen4 || is_glm5)) {
        tbl.prefix = "model.language_model.";
    } else {
        tbl.prefix = "model.";
    }

    std::unordered_set<std::string> seen_missing;
    auto record_missing = [&](const std::string& tname) {
        if (seen_missing.insert(tname).second) {
            tbl.missing.push_back(tname);
        }
    };

    auto attach_view = [&](const LayerOpNode& op,
                           const std::string& role,
                           const std::string& tname,
                           const BnzwTensorView& view) {
        const size_t idx = tbl.bindings.size();
        WeightSlotBinding b{};
        b.node_id     = op.node_id;
        b.layer_id    = op.layer_id;
        b.op_name     = op.name;
        b.slot_role   = role;
        b.tensor_name = tname;
        b.view        = view;
        tbl.bindings.push_back(std::move(b));
        tbl.by_node[op.node_id].push_back(idx);

        // Opportunistically attach paired FP8 block scale if present in weight map.
        const std::string scale_cands[3] = {
            tname + "_scale_inv",
            tname + ".scale_inv",
            tname + "_scale",
        };
        for (const std::string& sc : scale_cands) {
            if (const auto* sv = weights.find(sc)) {
                const size_t sidx = tbl.bindings.size();
                WeightSlotBinding sb{};
                sb.node_id     = op.node_id;
                sb.layer_id    = op.layer_id;
                sb.op_name     = op.name;
                sb.slot_role   = role + ".scale_inv";
                sb.tensor_name = sc;
                sb.view        = *sv;
                tbl.bindings.push_back(std::move(sb));
                tbl.by_node[op.node_id].push_back(sidx);
                break;
            }
        }
    };

    auto bind_any = [&](const LayerOpNode& op,
                        const std::string& role,
                        const std::vector<std::string>& candidates,
                        bool required = true) -> bool {
        for (const std::string& cand : candidates) {
            if (const auto* v = weights.find(cand)) {
                attach_view(op, role, cand, *v);
                return true;
            }
        }
        if (required && !candidates.empty()) {
            record_missing(candidates.front());
        }
        return false;
    };

    const std::string& pfx = tbl.prefix;
    const bool is_ep = (spec_.sharding.ep_mode == "ep_local_experts");
    const uint32_t ws = std::max(1u, weights.world_size > 0u ? weights.world_size : world_size_);
    const uint32_t rk = weights.rank;

    auto bind_op_list = [&](const std::vector<LayerOpNode>& ops) {
        for (const auto& op : ops) {
            const std::string lp = (op.layer_id >= 0)
                                       ? (pfx + "layers." + std::to_string(op.layer_id) + ".")
                                       : pfx;
            switch (op.kind) {
                case LayerOpKind::OpEmbed: {
                    bind_any(op, "embed_tokens", {pfx + "embed_tokens.weight", "embed_tokens.weight"});
                    break;
                }
                case LayerOpKind::OpMhcResidual: {
                    if (op.name == "mhc_pre_attn_collapse" || op.name == "mhc_pre_ffn_collapse") {
                        const std::string sub = (op.name == "mhc_pre_attn_collapse")
                                                    ? "attn_hyper_connection"
                                                    : "mlp_hyper_connection";
                        if (is_qwen4 || spec_.residual.hc_lowrank > 0u) {
                            bind_any(op, "hc_norm", {lp + sub + ".hc_norm.weight"});
                            bind_any(op, "input_mix_down", {lp + sub + ".input_mix_weight_down.weight"});
                            bind_any(op, "input_mix_up", {lp + sub + ".input_mix_weight_up.weight"});
                            bind_any(op, "block_inject", {lp + sub + ".block_inject_weight.weight"});
                        } else if (is_glm5) {
                            // GLM-5.3-Flash optional mHC matrix tensors (bind if present, or standard hc_*)
                            const std::string tag = (op.name == "mhc_pre_attn_collapse") ? "attn" : "ffn";
                            bind_any(op, "hc_alpha_pre", {lp + "hc_" + tag + "_alpha_pre", lp + "hc_" + tag + ".weight"}, false);
                        }
                    }
                    break;
                }
                case LayerOpKind::OpNorm: {
                    if (op.name == "pre_mixer_norm") {
                        if (is_qwen4) {
                            // Qwen4 has NO standalone input_layernorm (norm lives in attn_hyper_connection.hc_norm)
                            bind_any(op, "weight", {lp + "attn_hyper_connection.hc_norm.weight", lp + "input_layernorm.weight"});
                        } else {
                            bind_any(op, "weight", {lp + "input_layernorm.weight"});
                        }
                    } else if (op.name == "pre_ffn_norm") {
                        if (is_qwen4) {
                            bind_any(op, "weight", {lp + "mlp_hyper_connection.hc_norm.weight", lp + "post_attention_layernorm.weight"});
                        } else {
                            bind_any(op, "weight", {lp + "post_attention_layernorm.weight", lp + "pre_feedforward_layernorm.weight"});
                        }
                    } else if (op.name == "post_attn_norm") {
                        bind_any(op, "weight", {lp + "post_attention_layernorm.weight"});
                    } else if (op.name == "post_ffn_norm") {
                        bind_any(op, "weight", {lp + "post_feedforward_layernorm.weight"});
                    } else if (op.name == "mla_latent_norm") {
                        if (spec_.attention.q_lora_rank > 0u) {
                            bind_any(op, "q_a_norm", {lp + "self_attn.q_a_layernorm.weight"});
                        }
                        bind_any(op, "kv_a_norm", {lp + "self_attn.kv_a_layernorm.weight"});
                    } else if (op.name == "attn_qk_norm") {
                        bind_any(op, "q_norm", {lp + "self_attn.q_norm.weight"});
                        bind_any(op, "k_norm", {lp + "self_attn.k_norm.weight"});
                    } else if (op.name == "final_norm") {
                        if (is_qwen4) {
                            bind_any(op, "hc_norm", {pfx + "hyper_connection_mixer.hc_norm.weight"});
                            bind_any(op, "input_mix_down", {pfx + "hyper_connection_mixer.input_mix_weight_down.weight"});
                            bind_any(op, "input_mix_up", {pfx + "hyper_connection_mixer.input_mix_weight_up.weight"});
                        } else {
                            bind_any(op, "weight", {pfx + "norm.weight", "model.norm.weight", "norm.weight"});
                        }
                    }
                    break;
                }
                case LayerOpKind::OpMmeGemm: {
                    const auto& mp = std::get<OpMmeGemmPayload>(op.payload);
                    if (mp.role == "recurrent_in_proj_qkv") {
                        bind_any(op, "weight", {lp + "linear_attn.in_proj_qkv.weight"});
                    } else if (mp.role == "recurrent_in_proj_z") {
                        bind_any(op, "weight", {lp + "linear_attn.in_proj_z.weight"});
                    } else if (mp.role == "recurrent_in_proj_a") {
                        bind_any(op, "weight", {lp + "linear_attn.in_proj_a.weight"});
                    } else if (mp.role == "recurrent_in_proj_b") {
                        bind_any(op, "weight", {lp + "linear_attn.in_proj_b.weight"});
                    } else if (mp.role == "recurrent_in_proj") {
                        if (!bind_any(op, "weight", {lp + "linear_attn.in_proj_qkvz.weight", lp + "self_attn.qkv_proj.weight"}, false)) {
                            bind_any(op, "w_q", {lp + "self_attn.q_proj.weight", lp + "linear_attn.q_proj.weight"});
                            bind_any(op, "w_k", {lp + "self_attn.k_proj.weight", lp + "linear_attn.k_proj.weight"});
                            bind_any(op, "w_v", {lp + "self_attn.v_proj.weight", lp + "linear_attn.v_proj.weight"});
                        }
                    } else if (mp.role == "recurrent_b_proj") {
                        bind_any(op, "weight", {lp + "self_attn.b_proj.weight", lp + "linear_attn.b_proj.weight"});
                    } else if (mp.role == "recurrent_f_a_proj") {
                        bind_any(op, "weight", {lp + "self_attn.f_a_proj.weight", lp + "linear_attn.f_a_proj.weight"});
                    } else if (mp.role == "recurrent_g_a_proj") {
                        bind_any(op, "weight", {lp + "self_attn.g_a_proj.weight", lp + "linear_attn.g_a_proj.weight"});
                    } else if (mp.role == "recurrent_f_b_proj") {
                        bind_any(op, "weight", {lp + "self_attn.f_b_proj.weight", lp + "linear_attn.f_b_proj.weight"});
                    } else if (mp.role == "recurrent_g_b_proj") {
                        bind_any(op, "weight", {lp + "self_attn.g_b_proj.weight", lp + "linear_attn.g_b_proj.weight"});
                    } else if (mp.role == "recurrent_out_proj") {
                        if (is_qwen4) {
                            bind_any(op, "weight", {lp + "linear_attn.out_proj.weight"});
                        } else {
                            bind_any(op, "weight", {lp + "self_attn.o_proj.weight", lp + "linear_attn.out_proj.weight", lp + "linear_attn.o_proj.weight"});
                        }
                    } else if (mp.role == "mla_qkv_a_proj") {
                        if (spec_.attention.q_lora_rank > 0u) {
                            bind_any(op, "w_q_a", {lp + "self_attn.q_a_proj.weight"});
                        }
                        bind_any(op, "w_kv_a", {lp + "self_attn.kv_a_proj_with_mqa.weight", lp + "self_attn.kv_a_proj.weight"});
                    } else if (mp.role == "mla_q_b_proj") {
                        bind_any(op, "weight", {lp + "self_attn.q_b_proj.weight"});
                    } else if (mp.role == "attn_qkv_proj") {
                        if (!bind_any(op, "weight", {lp + "self_attn.qkv_proj.weight"}, false)) {
                            bind_any(op, "w_q", {lp + "self_attn.q_proj.weight"});
                            bind_any(op, "w_k", {lp + "self_attn.k_proj.weight"});
                            bind_any(op, "w_v", {lp + "self_attn.v_proj.weight"});
                        }
                    } else if (mp.role == "attn_o_proj") {
                        bind_any(op, "weight", {lp + "self_attn.o_proj.weight"});
                    } else if (mp.role == "ffn_dense_gate_up") {
                        if (!bind_any(op, "w_gate_up", {lp + "mlp.gate_up_proj.weight"}, false)) {
                            bind_any(op, "w_gate", {lp + "mlp.gate_proj.weight"});
                            bind_any(op, "w_up", {lp + "mlp.up_proj.weight"});
                        }
                    } else if (mp.role == "ffn_dense_down") {
                        bind_any(op, "weight", {lp + "mlp.down_proj.weight"});
                    } else if (mp.role == "moe_shared_gate_up") {
                        if (!bind_any(op, "w_gate_up",
                                      {lp + "mlp.shared_expert.gate_up_proj.weight",
                                       lp + "mlp.shared_experts.gate_up_proj.weight"},
                                      false)) {
                            bind_any(op, "w_gate",
                                     {lp + "mlp.shared_expert.gate_proj.weight",
                                      lp + "mlp.shared_experts.gate_proj.weight"});
                            bind_any(op, "w_up",
                                     {lp + "mlp.shared_expert.up_proj.weight",
                                      lp + "mlp.shared_experts.up_proj.weight"});
                        }
                        bind_any(op, "shared_gate", {lp + "mlp.shared_expert_gate.weight"}, false);
                    } else if (mp.role == "moe_shared_down") {
                        bind_any(op, "weight",
                                 {lp + "mlp.shared_expert.down_proj.weight",
                                  lp + "mlp.shared_experts.down_proj.weight"});
                    } else if (mp.role == "lm_head") {
                        if (spec_.tie_word_embeddings) {
                            bind_any(op, "weight", {"lm_head.weight", pfx + "embed_tokens.weight"});
                        } else {
                            bind_any(op, "weight", {"lm_head.weight", "language_model.lm_head.weight", pfx + "lm_head.weight"});
                        }
                    }
                    break;
                }
                case LayerOpKind::OpRecurrent: {
                    const auto& rp = std::get<OpRecurrentPayload>(op.payload);
                    if (iequals_ascii(rp.kind, "gdn")) {
                        bind_any(op, "conv1d", {lp + "linear_attn.conv1d.weight"});
                        bind_any(op, "A_log", {lp + "linear_attn.A_log"});
                        bind_any(op, "dt_bias", {lp + "linear_attn.dt_bias"});
                        bind_any(op, "norm", {lp + "linear_attn.norm.weight"});
                    } else if (iequals_ascii(rp.kind, "kda")) {
                        bind_any(op, "q_conv1d", {lp + "self_attn.q_conv1d.weight", lp + "linear_attn.q_conv1d.weight"});
                        bind_any(op, "k_conv1d", {lp + "self_attn.k_conv1d.weight", lp + "linear_attn.k_conv1d.weight"});
                        bind_any(op, "v_conv1d", {lp + "self_attn.v_conv1d.weight", lp + "linear_attn.v_conv1d.weight"});
                        bind_any(op, "A_log", {lp + "self_attn.A_log", lp + "linear_attn.A_log"});
                        bind_any(op, "dt_bias", {lp + "self_attn.dt_bias", lp + "linear_attn.dt_bias"});
                        bind_any(op, "o_norm", {lp + "self_attn.o_norm.weight", lp + "linear_attn.o_norm.weight"});
                    }
                    break;
                }
                case LayerOpKind::OpAttention: {
                    const auto& ap = std::get<OpAttentionPayload>(op.payload);
                    if (ap.is_mla) {
                        bind_any(op, "w_kv_b", {lp + "self_attn.kv_b_proj.weight"});
                    }
                    if (ap.has_sparse_indexer && spec_.attention.sparse_indexer.kind == "dsa_lightning") {
                        if (is_qwen4) {
                            bind_any(op, "idx_qk_proj", {lp + "self_attn.indexer.index_qk_proj.weight"});
                            bind_any(op, "idx_q_norm", {lp + "self_attn.indexer.q_layernorm.weight"});
                            bind_any(op, "idx_k_norm", {lp + "self_attn.indexer.k_layernorm.weight"});
                        } else {
                            bind_any(op, "idx_wq_b", {lp + "self_attn.indexer.wq_b.weight"});
                            bind_any(op, "idx_wk", {lp + "self_attn.indexer.wk.weight"});
                            bind_any(op, "idx_k_norm", {lp + "self_attn.indexer.k_norm.weight"}, false);
                            bind_any(op, "idx_weights", {lp + "self_attn.indexer.weights_proj.weight"}, false);
                        }
                    }
                    break;
                }
                case LayerOpKind::OpMoeDispatch: {
                    const auto& mp = std::get<OpMoeDispatchPayload>(op.payload);
                    bind_any(op, "router", {lp + "mlp.gate.weight"});
                    if (spec_.ffn.moe.use_routing_bias) {
                        bind_any(op, "router_bias", {lp + "mlp.gate.e_score_correction_bias", lp + "mlp.gate.bias"});
                    }
                    // Prefer 3D fused experts when present, else bind every owned per-expert 2D tensor.
                    const bool has_3d_fused =
                        bind_any(op, "experts.gate_up_proj",
                                 {lp + "mlp.experts.gate_up_proj", lp + "mlp.experts.gate_up_proj.weight",
                                  lp + "mlp.experts.w13.weight"},
                                 false);
                    if (has_3d_fused) {
                        bind_any(op, "experts.down_proj",
                                 {lp + "mlp.experts.down_proj", lp + "mlp.experts.down_proj.weight",
                                  lp + "mlp.experts.w2.weight"});
                    } else {
                        for (uint32_t e = 0u; e < mp.n_routed_experts; ++e) {
                            if (is_ep && (e % ws) != rk) continue;
                            const std::string epfx = lp + "mlp.experts." + std::to_string(e) + ".";
                            const std::string er   = "e" + std::to_string(e) + ".";
                            if (!bind_any(op, er + "gate_up_proj", {epfx + "gate_up_proj.weight", epfx + "w13.weight"}, false)) {
                                bind_any(op, er + "gate_proj", {epfx + "gate_proj.weight", epfx + "w1.weight"});
                                bind_any(op, er + "up_proj", {epfx + "up_proj.weight", epfx + "w3.weight"});
                            }
                            bind_any(op, er + "down_proj", {epfx + "down_proj.weight", epfx + "w2.weight"});
                        }
                    }
                    break;
                }
                case LayerOpKind::OpEngramPrefetchAndFuse: {
                    const auto& ep = std::get<OpEngramPayload>(op.payload);
                    if (ep.phase == EngramPhase::GateFuse && is_qwen4) {
                        bind_any(op, "ple_key_proj", {lp + "ple.key_proj.weight"});
                        bind_any(op, "ple_value_proj", {lp + "ple.value_proj.weight"});
                        bind_any(op, "ple_conv1d", {lp + "ple.conv1d.weight"});
                        bind_any(op, "ple_norm_conv", {lp + "ple.norm_conv.weight"});
                        bind_any(op, "ple_norm_key", {lp + "ple.norm_key.weight"});
                        bind_any(op, "ple_norm_query", {lp + "ple.norm_query.weight"});
                    }
                    break;
                }
                case LayerOpKind::OpCollective:
                case LayerOpKind::OpEdmaPrefetch:
                case LayerOpKind::OpSampleOrUnmask:
                    break;
            }
        }
    };

    if (!compiled_) {
        record_missing("<graph_not_compiled>");
    } else {
        bind_op_list(prologue_ops_);
        for (const auto& lp : layers_) {
            bind_op_list(lp.ops);
        }
        bind_op_list(epilogue_ops_);
    }

    tbl.complete = compiled_ && tbl.missing.empty();
    if (missing_out) *missing_out = tbl.missing;
    weight_bindings_ = tbl;
    if (table_out) *table_out = std::move(tbl);
    return weight_bindings_.complete;
}

std::string LayerGraph::format_summary() const {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(2);
    oss << "LayerGraph[" << spec_.model_id << "] mode=" << turbo_mode_name(opts_.mode)
        << " TP=" << world_size_
        << " R=" << effective_rows_
        << " layers=" << layers_.size() << "/" << spec_.num_hidden_layers
        << " extrap=" << roofline_.extrapolation_factor << "x"
        << " ops=" << total_op_count()
        << " collectives=" << collective_op_count()
        << " kernels=" << verification_.referenced_kernels.size()
        << " (missing=" << verification_.missing_kernels.size() << ")"
        << " SRAM=" << (static_cast<double>(verification_.sram.peak_total_with_guard_bytes) / (1024.0 * 1024.0))
        << "/48.00 MiB"
        << " HBM=" << (static_cast<double>(verification_.hbm.total_hbm_bytes) / (1024.0 * 1024.0 * 1024.0))
        << "/" << (static_cast<double>(verification_.hbm.budget_limit_bytes) / (1024.0 * 1024.0 * 1024.0)) << " GiB"
        << " step=" << roofline_.extrapolated_full_step_us << " us"
        << " proj=" << roofline_.projected_tokens_per_sec << " tok/s";
    return oss.str();
}

// ============================================================================
// LayerGraphRunner Implementation (3-Tier Zero-Reload Turbo Harness)
// ============================================================================

bool LayerGraphRunner::initialize(const LayerGraph& graph,
                                  uint64_t weight_arena_base_va,
                                  uint64_t synthetic_seed,
                                  std::string* err_msg) {
    if (!graph.compiled() || !graph.verification().ok) {
        set_err(err_msg, "LayerGraphRunner::initialize requires a verified compiled LayerGraph");
        return false;
    }

    graph_ = graph;
    arena_ = WeightArenaState{};
    arena_.mode                  = graph.turbo_mode();
    arena_.resident              = true;
    arena_.zero_disk_io          = (graph.turbo_mode() == TurboMode::Tier1Synthetic2Layer);
    arena_.base_va               = align_up_u64(weight_arena_base_va, kAlign256);
    arena_.bytes                 = graph.verification().hbm.weights_bytes;
    arena_.engram_host_ram_bytes = graph.verification().hbm.engram_host_ram_bytes;
    arena_.generation            = 1ull;
    arena_.synthetic_seed        = synthetic_seed;
    if (graph.turbo_mode() == TurboMode::Tier2Real2LayerParity) {
        arena_.bnzw_prefixes = graph.bnzw_selective_prefixes();
    }

    // Initialize SRAM ping-pong planner matching the compiled graph
    if (graph.options().tune.enable_edma_sram_ping_pong) {
        const uint64_t sram_total =
            (graph.options().sram_size_bytes != 0ull) ? graph.options().sram_size_bytes : kSramTotalBytes;
        SramArena sram(graph.options().sram_base_addr, sram_total, kSramReservedBottom);
        edma_ping_pong_.init(sram, kSramPingPongBankBytes);
    }

    initialized_ = true;
    return true;
}

void LayerGraphRunner::fill_synthetic_weights_bf16(uint16_t* dst,
                                                   size_t count,
                                                   uint64_t seed,
                                                   uint32_t layer_id,
                                                   uint32_t tensor_id) noexcept {
    if (!dst || count == 0u) return;
    uint64_t state = seed ^ (static_cast<uint64_t>(layer_id) << 32) ^
                     (static_cast<uint64_t>(tensor_id) * 0x9E3779B97F4A7C15ULL);
    // Small zero-mean normal-like values in [-0.03125, +0.03125] to avoid overflow in deep layers
    constexpr float kScale = 0.03125f / 32768.0f;
    size_t i = 0u;
    while (i < count) {
        const uint64_t r = splitmix64_next(state);
        for (int lane = 0; lane < 4 && i < count; ++lane, ++i) {
            const int16_t s16 = static_cast<int16_t>((r >> (lane * 16)) & 0xFFFFu);
            dst[i] = float_to_bf16_rne_local(static_cast<float>(s16) * kScale);
        }
    }
}

ParityReport LayerGraphRunner::verify_hidden_state_parity(const float* ref,
                                                          const float* actual,
                                                          size_t n,
                                                          double min_cosine) noexcept {
    ParityReport rep{};
    rep.elements_checked = n;
    if (!ref || !actual || n == 0u) return rep;

    double dot    = 0.0;
    double norm_a = 0.0;
    double norm_b = 0.0;
    double sq_err = 0.0;
    double max_e  = 0.0;

    for (size_t i = 0; i < n; ++i) {
        const double a = static_cast<double>(ref[i]);
        const double b = static_cast<double>(actual[i]);
        const double e = std::abs(a - b);
        dot    += a * b;
        norm_a += a * a;
        norm_b += b * b;
        sq_err += e * e;
        if (e > max_e) max_e = e;
    }

    const double denom = std::sqrt(norm_a) * std::sqrt(norm_b);
    rep.cosine_similarity = (denom > 0.0) ? (dot / denom) : 0.0;
    rep.max_abs_err       = max_e;
    rep.rms_err           = std::sqrt(sq_err / static_cast<double>(n));
    rep.passed            = (rep.cosine_similarity >= min_cosine);
    return rep;
}

HotReloadStats LayerGraphRunner::reload_tpc_elfs(const std::string& elf_dir,
                                                 const std::vector<std::string>& only_kernels,
                                                 uint64_t kernel_hbm_base_va,
                                                 std::string* err_msg,
                                                 DirectScalCard* card) {
    HotReloadStats st{};
    const auto t0 = std::chrono::steady_clock::now();
    st.arena_generation_before = arena_.generation;

    if (!initialized_) {
        set_err(err_msg, "LayerGraphRunner::reload_tpc_elfs called before initialize()");
        return st;
    }

    size_t reloaded = 0u;
    std::string local_err;
    const bool ok = kernel_registry_.reload_from_dir(elf_dir, only_kernels, kernel_hbm_base_va,
                                                     &reloaded, &local_err, card);
    const auto t1 = std::chrono::steady_clock::now();

    st.elapsed_seconds        = std::chrono::duration<double>(t1 - t0).count();
    st.items_reloaded         = reloaded;
    st.arena_generation_after = arena_.generation;
    st.weight_arena_preserved = arena_.resident && (st.arena_generation_before == st.arena_generation_after);
    st.within_500ms_sla       = (st.elapsed_seconds < kHotReloadMaxSeconds);
    st.ok                     = ok && st.weight_arena_preserved && st.within_500ms_sla;
    st.detail                 = ok ? ("Hot-reloaded " + std::to_string(reloaded) + " TPC ELFs (weight arena preserved)")
                                   : local_err;
    if (!ok) set_err(err_msg, local_err);
    return st;
}

HotReloadStats LayerGraphRunner::reload_mme_cache(const std::string& cache_path,
                                                  std::string* err_msg) {
    HotReloadStats st{};
    const auto t0 = std::chrono::steady_clock::now();
    st.arena_generation_before = arena_.generation;

    if (!initialized_) {
        set_err(err_msg, "LayerGraphRunner::reload_mme_cache called before initialize()");
        return st;
    }

    MmeDescriptorCache fresh;
    const bool ok = fresh.load_binary(cache_path);
    if (ok) {
        mme_cache_ = std::move(fresh);
    } else {
        set_err(err_msg, "Failed to load MME descriptor cache binary: " + cache_path);
    }

    const auto t1 = std::chrono::steady_clock::now();
    st.elapsed_seconds        = std::chrono::duration<double>(t1 - t0).count();
    st.items_reloaded         = ok ? mme_cache_.size() : 0u;
    st.arena_generation_after = arena_.generation;
    st.weight_arena_preserved = arena_.resident && (st.arena_generation_before == st.arena_generation_after);
    st.within_500ms_sla       = (st.elapsed_seconds < kHotReloadMaxSeconds);
    st.ok                     = ok && st.weight_arena_preserved && st.within_500ms_sla;
    st.detail                 = ok ? ("Hot-reloaded " + std::to_string(st.items_reloaded) +
                                      " MME templates (weight arena preserved)")
                                   : "MME cache load failed";
    return st;
}

HotReloadStats LayerGraphRunner::reload_mme_cache_from_memory(const MmeDescriptorCache& new_cache) {
    HotReloadStats st{};
    const auto t0 = std::chrono::steady_clock::now();
    st.arena_generation_before = arena_.generation;

    if (!initialized_) {
        st.detail = "Runner not initialized";
        return st;
    }

    mme_cache_ = new_cache;

    const auto t1 = std::chrono::steady_clock::now();
    st.elapsed_seconds        = std::chrono::duration<double>(t1 - t0).count();
    st.items_reloaded         = mme_cache_.size();
    st.arena_generation_after = arena_.generation;
    st.weight_arena_preserved = arena_.resident && (st.arena_generation_before == st.arena_generation_after);
    st.within_500ms_sla       = (st.elapsed_seconds < kHotReloadMaxSeconds);
    st.ok                     = st.weight_arena_preserved && st.within_500ms_sla;
    st.detail                 = "Hot-reloaded " + std::to_string(st.items_reloaded) +
                                " MME templates from memory (weight arena preserved)";
    return st;
}

StepExecutionReport LayerGraphRunner::execute_step_dry_run(uint64_t step_id,
                                                           uint64_t expected_abort_epoch) const {
    StepExecutionReport out{};
    out.step_id = step_id;
    if (!initialized_ || !graph_.compiled()) return out;

    out.mode                 = graph_.turbo_mode();
    out.active_layers        = static_cast<uint32_t>(graph_.layers().size());
    out.total_layers         = graph_.spec().num_hidden_layers;
    out.extrapolation_factor = graph_.extrapolation_factor();

    if (abort_check_ && abort_check_(expected_abort_epoch)) {
        out.aborted = true;
        out.ok      = false;
        return out;
    }

    double pro_epi_us = 0.0;
    double layers_us  = 0.0;

    auto run_ops = [&](const std::vector<LayerOpNode>& ops, bool is_layer_body) -> bool {
        for (const auto& op : ops) {
            if (abort_check_ && abort_check_(expected_abort_epoch)) {
                out.aborted = true;
                return false;
            }
            add_timing_category(out.breakdown_us, op.kind, op.est_us);
            if (is_layer_body) layers_us += op.est_us;
            else pro_epi_us += op.est_us;
            ++out.ops_executed;
        }
        return true;
    };

    if (!run_ops(graph_.prologue_ops(), false)) return out;
    for (const auto& lp : graph_.layers()) {
        if (!run_ops(lp.ops, true)) return out;
    }
    if (!run_ops(graph_.epilogue_ops(), false)) return out;

    out.active_step_us            = pro_epi_us + layers_us;
    out.extrapolated_full_step_us = pro_epi_us + layers_us * out.extrapolation_factor;
    out.projected_tokens_per_sec =
        (out.extrapolated_full_step_us > 0.0)
            ? (static_cast<double>(graph_.effective_rows()) * 1e6 / out.extrapolated_full_step_us)
            : 0.0;
    out.ok = true;
    return out;
}

AutoTuneReport LayerGraphRunner::run_auto_tune(const ModelGraphSpec& spec,
                                               const CompileOptions& base_opts,
                                               const AutoTuneSweepSpec& sweep) {
    AutoTuneReport rep{};
    const auto t0 = std::chrono::steady_clock::now();

    bool have_best = false;
    for (uint32_t far_r : sweep.fast_ar_max_rows_candidates) {
        for (uint32_t moe_gate : sweep.moe_sram_mme_min_rows_candidates) {
            for (bool l0cd : sweep.l0cd_candidates) {
                for (bool b2b : sweep.b2b_no_fence_candidates) {
                    CompileOptions cand_opts = base_opts;
                    cand_opts.mode                        = TurboMode::Tier1Synthetic2Layer;
                    cand_opts.tune.fast_ar_max_rows       = far_r;
                    cand_opts.tune.moe_sram_mme_min_rows  = moe_gate;
                    cand_opts.tune.l0cd_streaming_weights = l0cd;
                    cand_opts.tune.b2b_exec_with_no_fence = b2b;

                    LayerGraph g;
                    CompileVerificationReport vrep;
                    const bool ok = LayerGraph::compile(spec, cand_opts, g, &vrep);

                    AutoTuneCandidateResult res{};
                    res.params                    = cand_opts.tune;
                    res.verified_ok               = ok && vrep.ok;
                    res.active_step_us            = g.roofline().active_step_us;
                    res.extrapolated_full_step_us = g.roofline().extrapolated_full_step_us;
                    res.projected_tokens_per_sec  = g.roofline().projected_tokens_per_sec;

                    rep.candidates.push_back(res);
                    ++rep.evaluated;

                    if (res.verified_ok &&
                        (!have_best || res.extrapolated_full_step_us < rep.best.extrapolated_full_step_us)) {
                        rep.best  = res;
                        have_best = true;
                    }
                }
            }
        }
    }

    const auto t1 = std::chrono::steady_clock::now();
    rep.elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    rep.ok         = have_best;
    return rep;
}

} // namespace ge
