// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: Declarative Layer Graph Compiler & 3-Tier Zero-Reload Turbo Harness.
// Clean-room Apache-2.0 C++20 implementation.

#include "banz/layer_graph.hpp"

#include "banz/dsv41_moe_layout.hpp"
#include "banz/dsv41_mtp_graph.hpp"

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
        if (it == obj.end()) return nullptr;
        it->second.read = true;
        return &it->second;
    }

    // Iterating an object as a map (keys chosen by the spec author) consumes every entry, so none of them is a gap.
    const Object& read_members() const {
        const auto& obj = as_obj();
        for (const auto& entry : obj) entry.second.read = true;
        return obj;
    }

    mutable bool read = false; // set by get() and read_members(): the coverage check names keys no lookup touched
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

void collect_unread_keys(const JsonVal& node, const std::string& prefix, std::vector<std::string>& out);

void collect_unread_in_array(const JsonVal& arr, const std::string& path, std::vector<std::string>& out) {
    const auto& items = arr.as_arr();
    for (size_t i = 0; i < items.size(); ++i) {
        collect_unread_keys(items[i], path + "[" + std::to_string(i) + "]", out);
    }
}

// Dotted paths of object keys no lookup touched; an unread object is named once, not its children.
void collect_unread_keys(const JsonVal& node, const std::string& prefix, std::vector<std::string>& out) {
    if (node.is_array()) {
        collect_unread_in_array(node, prefix, out);
        return;
    }
    if (!node.is_object()) return;
    for (const auto& [key, child] : node.as_obj()) {
        const std::string path = prefix.empty() ? key : prefix + "." + key;
        if (!child.read) {
            out.push_back(path);
            continue;
        }
        collect_unread_keys(child, path, out);
    }
}

// `levers` is read by the engine lever merge (speed_levers.cpp); unread keys under `hf_reference` only describe
// provenance (the parser reads its behavioral keys: model_type, quantization, multimodal_vision).
bool owned_elsewhere(const std::string& path) {
    return path == "levers" || path.rfind("hf_reference.", 0) == 0;
}

std::vector<std::string> unread_spec_keys(const JsonVal& root) {
    std::vector<std::string> out;
    collect_unread_keys(root, std::string(), out);
    out.erase(std::remove_if(out.begin(), out.end(), owned_elsewhere), out.end());
    return out;
}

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

// Per-layer per-rank weight bytes (TP/EP sharding, host_ram_only Engram). The helpers below add into one running
// total in a fixed statement order, so the estimate stays bit-stable.
void add_recurrent_weight_bytes(const ModelGraphSpec& spec, double H, double dense_bpp, uint32_t tp,
                                double& total) noexcept {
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
    total += sharded + rep;
}

// Dense output projection parameters: one o_proj (heads x v_hd to H), or the grouped wo_b (groups x rank to H).
double dense_o_params(const AttentionSpec& a, double n_heads, double v_hd, double H) noexcept {
    return (a.o_lora_rank > 0u) ? static_cast<double>(a.o_groups) * static_cast<double>(a.o_lora_rank) * H
                                : n_heads * v_hd * H;
}

// Grouped wo_a bytes on one rank: BF16 (model.py dtype), heads x v_hd x rank split over TP; 0 without o_lora_rank.
double grouped_wo_a_bytes(const AttentionSpec& a, double n_heads, double v_hd, uint32_t tp) noexcept {
    return (a.o_lora_rank > 0u)
               ? n_heads * v_hd * static_cast<double>(a.o_lora_rank) * 2.0 / static_cast<double>(tp)
               : 0.0;
}

// Columns of the KV projection (kv_a_proj, or wkv for latent_kv) and the KV values one token caches per layer: the
// latent plus its separate rope part, or (latent_kv) the latent row alone, its rope dims inside it.
uint32_t kv_a_width(const AttentionSpec& a) noexcept {
    return a.kv_lora_rank + (a.latent_kv ? 0u : a.qk_rope_head_dim);
}

void add_mla_weight_bytes(const ModelGraphSpec& spec, uint32_t layer_id, double H, double dense_bpp, uint32_t tp,
                          double& total) noexcept {
    const AttentionSpec& a = spec.attention;
    const double q_lora  = static_cast<double>(a.q_lora_rank);
    const double kv_lora = static_cast<double>(a.kv_lora_rank);
    const double n_heads = static_cast<double>(a.num_attention_heads);
    const double qk_hd   = static_cast<double>(a.qk_nope_head_dim + a.qk_rope_head_dim);
    const double v_hd    = static_cast<double>(a.v_head_dim > 0u ? a.v_head_dim : qk_hd);
    // Replicated q_a_proj + kv_a_proj (latent_kv: wq_a + wkv)
    total += H * (q_lora + static_cast<double>(kv_a_width(a))) * dense_bpp;
    // Sharded q_b_proj, kv_b_proj (none for latent_kv: K = V = the latent row) and o_proj (grouped: wo_b here, the
    // BF16 wo_a after)
    const double kv_b = a.latent_kv ? 0.0 : kv_lora * n_heads * (qk_hd + v_hd);
    const double sharded =
        (q_lora * n_heads * qk_hd + kv_b + dense_o_params(a, n_heads, v_hd, H)) * dense_bpp / static_cast<double>(tp);
    total += sharded;
    total += grouped_wo_a_bytes(a, n_heads, v_hd, tp);
    if (spec.is_sparse_layer(layer_id) && a.sparse_indexer.enabled) {
        const double idx_dim = static_cast<double>(a.sparse_indexer.num_heads) *
                               static_cast<double>(a.sparse_indexer.head_dim);
        total += (2.0 * H * idx_dim) * 2.0;
    }
}

void add_mha_weight_bytes(const ModelGraphSpec& spec, double H, double dense_bpp, uint32_t tp,
                          double& total) noexcept {
    const AttentionSpec& a = spec.attention;
    const double nq = static_cast<double>(a.num_attention_heads);
    const double nk = static_cast<double>(a.num_key_value_heads);
    const double hd = static_cast<double>(a.head_dim);
    const double q_mult = a.attention_output_gate ? 2.0 : 1.0;
    const double qkv_o = (q_mult * nq * hd * H + 2.0 * nk * hd * H + dense_o_params(a, nq, hd, H)) *
                         dense_bpp / static_cast<double>(tp);
    total += qkv_o;
    total += grouped_wo_a_bytes(a, nq, hd, tp);
}

void add_ffn_weight_bytes(const ModelGraphSpec& spec, uint32_t layer_id, double H, double dense_bpp, uint32_t tp,
                          double& total) noexcept {
    if (spec.is_moe_layer(layer_id) && spec.ffn.moe.enabled) {
        const double e_bpp = weight_bytes_per_param(spec.ffn.moe.expert_weight_dtype);
        const double moe_i = static_cast<double>(spec.ffn.moe.moe_intermediate_size);
        const double n_exp = static_cast<double>(spec.ffn.moe.n_routed_experts);
        // Sharded across TP (either column/row TP sharded experts or EP local experts)
        total += (n_exp * 3.0 * H * moe_i * e_bpp) / static_cast<double>(tp);
        if (spec.ffn.moe.n_shared_experts > 0u) {
            const double sh_i = static_cast<double>(spec.ffn.moe.shared_intermediate_size > 0u
                                                        ? spec.ffn.moe.shared_intermediate_size
                                                        : spec.ffn.moe.moe_intermediate_size);
            total += (static_cast<double>(spec.ffn.moe.n_shared_experts) * 3.0 * H * sh_i * dense_bpp) /
                     static_cast<double>(tp);
        }
        // Router gate weights (replicated FP32)
        total += H * n_exp * 4.0;
        return;
    }
    const double d_i = static_cast<double>(spec.ffn.dense_intermediate_size);
    total += (3.0 * H * d_i * dense_bpp) / static_cast<double>(tp);
}

// Norms, mHC matrices, and small Engram projection weights (the host table is 0 B of HBM).
void add_layer_extra_weight_bytes(const ModelGraphSpec& spec, uint32_t layer_id, double H, double& total) noexcept {
    total += 4.0 * H * 4.0;
    if (spec.residual.kind == "mHC") {
        total += static_cast<double>(spec.residual.hc_mult) * H * 8.0;
    }
    if (spec.is_engram_layer(layer_id) && spec.engram.enabled) {
        // Small replicated key/value projections only; large N-gram table stays in host RAM!
        const double eng_d = static_cast<double>(spec.engram.num_heads * spec.engram.head_dim);
        total += (2.0 * eng_d * H) * 2.0;
    }
}

uint64_t estimate_layer_weight_bytes_per_rank(const ModelGraphSpec& spec,
                                              uint32_t layer_id,
                                              uint32_t tp) noexcept {
    const double H = static_cast<double>(spec.hidden_size);
    const MmeDType dense_dt_est = select_mme_dtype(spec.hf_quantization);
    const double dense_bpp = (dense_dt_est == MmeDType::FP8_143) ? 1.015625 : 2.0;

    double total_bytes = 0.0;
    if (spec.is_recurrent_layer(layer_id)) {
        add_recurrent_weight_bytes(spec, H, dense_bpp, tp, total_bytes);
    } else if (spec.is_attention_layer(layer_id)) {
        const bool is_mla = (spec.attention.q_lora_rank > 0u || spec.attention.kv_lora_rank > 0u);
        if (is_mla) {
            add_mla_weight_bytes(spec, layer_id, H, dense_bpp, tp, total_bytes);
        } else {
            add_mha_weight_bytes(spec, H, dense_bpp, tp, total_bytes);
        }
    }
    add_ffn_weight_bytes(spec, layer_id, H, dense_bpp, tp, total_bytes);
    add_layer_extra_weight_bytes(spec, layer_id, H, total_bytes);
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
        case LayerOpKind::OpAttention:
        case LayerOpKind::OpRope:
        case LayerOpKind::OpActQuant:
        case LayerOpKind::OpCompressor:
        case LayerOpKind::OpKvWrite:
        case LayerOpKind::OpIndexer:               acc.attention_us += us; break;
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

bool is_attention_decode_kernel(const std::string& name) noexcept {
    return name == kAttnDecodeKernel || name == kAttnDecodeSinkKernel;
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
        if (is_optional_tpc_kernel(img.name) || img.name == kAttnDecodeSinkBf16MtpKernel) {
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
        case LayerOpKind::OpRope:                  return "OpRope";
        case LayerOpKind::OpActQuant:              return "OpActQuant";
        case LayerOpKind::OpCompressor:            return "OpCompressor";
        case LayerOpKind::OpKvWrite:               return "OpKvWrite";
        case LayerOpKind::OpIndexer:               return "OpIndexer";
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

bool ModelGraphSpec::is_kv_source_layer(uint32_t layer_id) const noexcept {
    return contains_u32(layer_schedule.kv_source_layers, layer_id);
}

uint32_t ModelGraphSpec::compress_ratio(uint32_t layer_id) const noexcept {
    const std::vector<uint32_t>& r = layer_schedule.compress_ratios;
    return layer_id < r.size() ? r[layer_id] : 0u;
}

bool ModelGraphSpec::is_index_source_layer(uint32_t layer_id) const noexcept {
    return contains_u32(layer_schedule.index_source_layers, layer_id);
}

// The last layer at or before `layer_id` passing `pred`, on a compressed layer (a ratio above 0); else -1.
template <typename Pred>
int32_t last_compressed_source(const ModelGraphSpec& spec, uint32_t layer_id, Pred pred) {
    if (spec.compress_ratio(layer_id) == 0u) return -1;
    for (int64_t s = layer_id; s >= 0; --s) {
        if (pred(static_cast<uint32_t>(s))) return static_cast<int32_t>(s);
    }
    return -1;
}

int32_t ModelGraphSpec::kv_source_of(uint32_t layer_id) const noexcept {
    return last_compressed_source(*this, layer_id, [this](uint32_t s) { return is_kv_source_layer(s); });
}

int32_t ModelGraphSpec::list_source_of(uint32_t layer_id) const noexcept {
    return last_compressed_source(*this, layer_id, [this](uint32_t s) { return is_index_source_layer(s); });
}

bool ModelGraphSpec::uses_candidates(uint32_t layer_id) const noexcept {
    const int32_t c = attention.sparse_indexer.candidate_source_layer;
    return is_index_source_layer(layer_id) && c >= 0 && static_cast<uint32_t>(c) < layer_id;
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

namespace {

bool parse_header(const JsonVal& root, ModelGraphSpec& out_spec, std::string* err_msg) {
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
        if (const auto* v = hf->get("model_type"))        out_spec.hf_model_type     = v->as_str();
        if (const auto* v = hf->get("quantization"))      out_spec.hf_quantization   = v->as_str();
        if (const auto* v = hf->get("multimodal_vision")) out_spec.multimodal_vision = v->as_bool();
    }
    return true;
}

bool parse_architecture(const JsonVal& root, ModelGraphSpec& out_spec, std::string* err_msg) {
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
    return true;
}

void parse_primitives(const JsonVal& prim, ModelGraphSpec& out_spec) {
    if (const auto* v = prim.get("norm"))        out_spec.prim_norm        = v->as_str();
    out_spec.prim_token_mixer = read_str_array(&prim, "token_mixer");
    out_spec.prim_ffn         = read_str_array(&prim, "ffn");
    if (const auto* v = prim.get("engram"))      out_spec.prim_engram      = v->as_str("None");
    if (const auto* v = prim.get("residual"))    out_spec.prim_residual    = v->as_str("Residual(Std)");
    if (const auto* v = prim.get("decode_loop")) out_spec.prim_decode_loop = v->as_str("DecodeLoop(Autoregressive)");
}

void parse_norm(const JsonVal& n, NormSpec& out) {
    if (const auto* v = n.get("type"))         out.type         = v->as_str("RMSNorm");
    if (const auto* v = n.get("eps"))          out.eps          = v->as_f64(1e-6);
    if (const auto* v = n.get("placement"))    out.placement    = v->as_str("pre");
    if (const auto* v = n.get("qk_norm"))      out.qk_norm      = v->as_bool(false);
    if (const auto* v = n.get("qk_norm_type")) out.qk_norm_type = v->as_str("none");
}

// A non-object value (the class or its yarn) is kept as invalid so the compile refuses it by its key.
void parse_rope_layer(const JsonVal& r, RopeLayerSpec& out) {
    if (!r.is_object()) {
        out.valid = false;
        return;
    }
    if (const auto* v = r.get("theta")) out.theta = v->as_f64(0.0);
    const JsonVal* y = r.get("yarn");
    if (y == nullptr) return;
    if (!y->is_object()) {
        out.valid = false;
        return;
    }
    if (const auto* v = y->get("factor"))           out.yarn.factor           = v->as_f64(1.0);
    if (const auto* v = y->get("original_seq_len")) out.yarn.original_seq_len = v->as_u32(0u);
    if (const auto* v = y->get("beta_fast"))        out.yarn.beta_fast        = v->as_f64(32.0);
    if (const auto* v = y->get("beta_slow"))        out.yarn.beta_slow        = v->as_f64(1.0);
}

void parse_rope(const JsonVal& r, RopeSpec& out) {
    if (const auto* v = r.get("enabled"))               out.enabled               = v->as_bool(true);
    if (const auto* v = r.get("theta"))                 out.theta                 = v->as_f64(10000.0);
    if (const auto* v = r.get("rotary_dim"))            out.rotary_dim            = v->as_u32(0u);
    if (const auto* v = r.get("partial_rotary_factor")) out.partial_rotary_factor = v->as_f64(1.0);
    if (const auto* v = r.get("interleaved"))           out.interleaved           = v->as_bool(false);
    if (const auto* v = r.get("sparse_layers"))         parse_rope_layer(*v, out.sparse_layers);
    if (const auto* v = r.get("output_inverse"))        out.output_inverse        = v->as_bool(false);
}

void parse_sparse_indexer(const JsonVal& si, SparseIndexerSpec& out) {
    if (const auto* v = si.get("enabled"))                  out.enabled                  = v->as_bool(false);
    if (const auto* v = si.get("kind"))                     out.kind                     = v->as_str("dsa_lightning");
    if (const auto* v = si.get("num_heads"))                out.num_heads                = v->as_u32(32u);
    if (const auto* v = si.get("num_kv_heads"))             out.num_kv_heads             = v->as_u32(0u);
    if (const auto* v = si.get("head_dim"))                 out.head_dim                 = v->as_u32(128u);
    if (const auto* v = si.get("topk_tokens"))              out.topk_tokens              = v->as_u32(0u);
    if (const auto* v = si.get("topk_blocks"))              out.topk_blocks              = v->as_u32(0u);
    if (const auto* v = si.get("block_size"))               out.block_size               = v->as_u32(128u);
    if (const auto* v = si.get("kpool"))                    out.kpool                    = v->as_u32(4u);
    if (const auto* v = si.get("kpool_compress"))           out.kpool_compress           = v->as_bool(false);
    if (const auto* v = si.get("kpool_always_select_tail")) out.kpool_always_select_tail = v->as_bool(false);
    if (const auto* v = si.get("local_blocks"))             out.local_blocks             = v->as_u32(0u);
    if (const auto* v = si.get("init_blocks"))              out.init_blocks              = v->as_u32(0u);
    if (const auto* v = si.get("score_type"))               out.score_type               = v->as_str("relu_dot");
    if (const auto* v = si.get("candidate_source_layer")) {
        out.candidate_source_layer = static_cast<int32_t>(v->as_u32(0u));
    }
    if (const auto* v = si.get("candidate_topk_blocks"))    out.candidate_topk_blocks    = v->as_u32(0u);
    if (const auto* v = si.get("candidate_block_size"))     out.candidate_block_size     = v->as_u32(0u);
}

void parse_block_diffusion_mask(const JsonVal& bdm, BlockDiffusionMaskSpec& out) {
    if (const auto* v = bdm.get("intra_block_bidirectional")) out.intra_block_bidirectional = v->as_bool(true);
    if (const auto* v = bdm.get("inter_block_causal"))        out.inter_block_causal        = v->as_bool(true);
    if (const auto* v = bdm.get("block_size"))                out.block_size                = v->as_u32(32u);
}

// A non-object value is kept as an invalid dtype so the compile refuses it by its key (validate_grouped_output).
void parse_act_quant(const JsonVal& q, ActQuantSpec& out) {
    if (!q.is_object()) {
        out.dtype = "(not an object)";
        return;
    }
    if (const auto* v = q.get("dtype"))      out.dtype      = v->as_str();
    if (const auto* v = q.get("block_size")) out.block_size = v->as_u32(0u);
    if (const auto* v = q.get("scale_fmt"))  out.scale_fmt  = v->as_str();
}

void parse_attention(const JsonVal& a, AttentionSpec& out) {
    if (const auto* v = a.get("kind"))                  out.kind                  = v->as_str("Causal");
    if (const auto* v = a.get("num_attention_heads"))   out.num_attention_heads   = v->as_u32(32u);
    if (const auto* v = a.get("num_key_value_heads"))   out.num_key_value_heads   = v->as_u32(8u);
    if (const auto* v = a.get("head_dim"))              out.head_dim              = v->as_u32(0u);
    if (const auto* v = a.get("q_lora_rank"))           out.q_lora_rank           = v->as_u32(0u);
    if (const auto* v = a.get("kv_lora_rank"))          out.kv_lora_rank          = v->as_u32(0u);
    if (const auto* v = a.get("qk_nope_head_dim"))      out.qk_nope_head_dim      = v->as_u32(0u);
    if (const auto* v = a.get("qk_rope_head_dim"))      out.qk_rope_head_dim      = v->as_u32(0u);
    if (const auto* v = a.get("v_head_dim"))            out.v_head_dim            = v->as_u32(0u);
    if (const auto* v = a.get("mla_use_nope"))          out.mla_use_nope          = v->as_bool(false);
    if (const auto* v = a.get("attention_bias"))        out.attention_bias        = v->as_bool(false);
    if (const auto* v = a.get("attention_output_gate")) out.attention_output_gate = v->as_bool(false);
    if (const auto* v = a.get("output_gate_type"))      out.output_gate_type      = v->as_str();
    else if (const auto* v2 = a.get("output_gate"))     out.output_gate_type      = v2->as_str();
    if (out.attention_output_gate && out.output_gate_type.empty()) {
        out.output_gate_type = "sigmoid";
    }
    if (const auto* v = a.get("sliding_window_size"))   out.sliding_window_size   = v->as_u32(0u);
    if (const auto* v = a.get("o_groups"))              out.o_groups              = v->as_u32(1u);
    if (const auto* v = a.get("o_lora_rank"))           out.o_lora_rank           = v->as_u32(0u);
    if (const auto* v = a.get("o_act_quant"))           parse_act_quant(*v, out.o_act_quant);
    if (const auto* v = a.get("attn_sink"))             out.attn_sink             = v->as_bool(false);
    if (const auto* v = a.get("latent_kv"))             out.latent_kv             = v->as_bool(false);
    if (const auto* v = a.get("kv_act_quant"))          parse_act_quant(*v, out.kv_act_quant);

    if (const JsonVal* r = a.get("rope"); r && r->is_object()) parse_rope(*r, out.rope);
    if (const JsonVal* si = a.get("sparse_indexer"); si && si->is_object()) parse_sparse_indexer(*si, out.sparse_indexer);
    if (const JsonVal* bdm = a.get("block_diffusion_mask"); bdm && bdm->is_object()) {
        parse_block_diffusion_mask(*bdm, out.block_diffusion_mask);
    }
}

void parse_recurrent(const JsonVal& rec, RecurrentSpec& out) {
    if (const auto* v = rec.get("enabled"))                 out.enabled                 = v->as_bool(false);
    if (const auto* v = rec.get("kind"))                    out.kind                    = v->as_str("KDA");
    if (const auto* v = rec.get("num_heads"))               out.num_heads               = v->as_u32(0u);
    if (const auto* v = rec.get("num_key_heads"))           out.num_key_heads           = v->as_u32(0u);
    if (const auto* v = rec.get("head_dim"))                out.head_dim                = v->as_u32(0u);
    if (const auto* v = rec.get("value_head_dim"))          out.value_head_dim          = v->as_u32(0u);
    if (const auto* v = rec.get("short_conv_kernel_size"))  out.short_conv_kernel_size  = v->as_u32(4u);
    if (const auto* v = rec.get("gate_lower_bound"))        out.gate_lower_bound        = v->as_f64(-5.0);
    if (const auto* v = rec.get("state_dtype"))             out.state_dtype             = v->as_str("FP32");
    if (const auto* v = rec.get("cow_state_slots_formula")) out.cow_state_slots_formula = v->as_str("1 + max_draft_k");
}

void parse_moe(const JsonVal& moe, MoeSpec& out) {
    if (const auto* v = moe.get("enabled"))                       out.enabled                       = v->as_bool(false);
    if (const auto* v = moe.get("n_routed_experts"))              out.n_routed_experts              = v->as_u32(0u);
    if (const auto* v = moe.get("n_shared_experts"))              out.n_shared_experts              = v->as_u32(0u);
    if (const auto* v = moe.get("num_experts_per_tok"))           out.num_experts_per_tok           = v->as_u32(0u);
    if (const auto* v = moe.get("moe_intermediate_size"))         out.moe_intermediate_size         = v->as_u32(0u);
    if (const auto* v = moe.get("shared_intermediate_size"))      out.shared_intermediate_size      = v->as_u32(0u);
    if (const auto* v = moe.get("scoring_func"))                  out.scoring_func                  = v->as_str("sigmoid");
    if (const auto* v = moe.get("norm_topk_prob"))                out.norm_topk_prob                = v->as_bool(true);
    if (const auto* v = moe.get("use_routing_bias"))              out.use_routing_bias              = v->as_bool(false);
    if (const auto* v = moe.get("routed_scaling_factor"))         out.routed_scaling_factor         = v->as_f64(1.0);
    if (const auto* v = moe.get("topk_method"))                   out.topk_method                   = v->as_str();
    if (const auto* v = moe.get("n_group"))                       out.n_group                       = v->as_u32(1u);
    if (const auto* v = moe.get("topk_group"))                    out.topk_group                    = v->as_u32(1u);
    if (const auto* v = moe.get("router_dtype"))                  out.router_dtype                  = v->as_str("FP32");
    if (const auto* v = moe.get("expert_weight_dtype"))           out.expert_weight_dtype           = v->as_str("BF16");
    if (const auto* v = moe.get("low_row_streaming_max"))         out.low_row_streaming_max         = v->as_u32(8u);
    if (const auto* v = moe.get("sram_mme_min_rows"))             out.sram_mme_min_rows             = v->as_u32(12u);
    if (const auto* v = moe.get("forbid_extra_weight_copies_r2")) out.forbid_extra_weight_copies_r2 = v->as_bool(true);
}

void parse_ffn(const JsonVal& ffn, FfnSpec& out) {
    if (const auto* v = ffn.get("dense_intermediate_size")) out.dense_intermediate_size = v->as_u32(0u);
    if (const auto* v = ffn.get("activation"))              out.activation              = v->as_str("swiglu");
    if (const auto* v = ffn.get("swiglu_alpha"))            out.swiglu_alpha            = v->as_f64(1.0);
    if (const auto* v = ffn.get("swiglu_limit"))            out.swiglu_limit            = v->as_f64(0.0);
    if (const JsonVal* moe = ffn.get("moe"); moe && moe->is_object()) parse_moe(*moe, out.moe);
}

void parse_residual(const JsonVal& res, ResidualSpec& out) {
    if (const auto* v = res.get("kind"))              out.kind              = v->as_str("Std");
    if (const auto* v = res.get("hc_mult"))           out.hc_mult           = v->as_u32(1u);
    if (const auto* v = res.get("hc_lowrank"))        out.hc_lowrank        = v->as_u32(0u);
    if (const auto* v = res.get("hc_sinkhorn_iters")) out.hc_sinkhorn_iters = v->as_u32(0u);
    if (const auto* v = res.get("hc_eps"))            out.hc_eps            = v->as_f64(1e-6);
}

void parse_engram(const JsonVal& eng, EngramSpec& out) {
    if (const auto* v = eng.get("enabled"))                 out.enabled                 = v->as_bool(false);
    out.layers               = read_u32_array(&eng, "layers");
    if (const auto* v = eng.get("max_ngram"))               out.max_ngram               = v->as_u32(4u);
    if (const auto* v = eng.get("num_heads"))               out.num_heads               = v->as_u32(8u);
    if (const auto* v = eng.get("head_dim"))                out.head_dim                = v->as_u32(128u);
    if (const auto* v = eng.get("hash_cols"))               out.hash_cols               = v->as_u32(24u);
    if (const auto* v = eng.get("total_ngram_rows"))        out.total_ngram_rows        = v->as_u64(0ull);
    if (const auto* v = eng.get("storage_dtype"))           out.storage_dtype           = v->as_str("BF16");
    if (const auto* v = eng.get("packed_row_bytes"))        out.packed_row_bytes        = v->as_u32(256u);
    if (const auto* v = eng.get("host_table_file"))         out.host_table_file         = v->as_str("engram_host_table.bin");
    out.host_tensor_patterns = read_str_array(&eng, "host_tensor_patterns");
    if (const auto* v = eng.get("prefetch_overlap_layers")) out.prefetch_overlap_layers = v->as_u32(1u);
    if (const auto* v = eng.get("pdma_stream"))             out.pdma_stream             = v->as_str("direct_scal_pdma_h2d");
    if (const auto* v = eng.get("fuse_kernel"))             out.fuse_kernel             = v->as_str("engram_gate_fuse_bf16");
}

void parse_dimensions(const JsonVal& dims, ModelGraphSpec& out_spec) {
    if (const JsonVal* n = dims.get("norm"); n && n->is_object()) parse_norm(*n, out_spec.norm);
    if (const JsonVal* a = dims.get("attention"); a && a->is_object()) parse_attention(*a, out_spec.attention);
    if (const JsonVal* rec = dims.get("recurrent"); rec && rec->is_object()) parse_recurrent(*rec, out_spec.recurrent);
    if (const JsonVal* ffn = dims.get("ffn"); ffn && ffn->is_object()) parse_ffn(*ffn, out_spec.ffn);
    if (const JsonVal* res = dims.get("residual"); res && res->is_object()) parse_residual(*res, out_spec.residual);
    if (const JsonVal* eng = dims.get("engram_host_prefetch"); eng && eng->is_object()) {
        parse_engram(*eng, out_spec.engram);
    }
}

void parse_layer_schedule(const JsonVal& ls, LayerScheduleSpec& out) {
    out.attention_layers         = read_u32_array(&ls, "attention_layers");
    out.sliding_attention_layers = read_u32_array(&ls, "sliding_attention_layers");
    out.sparse_attention_layers  = read_u32_array(&ls, "sparse_attention_layers");
    out.kv_source_layers         = read_u32_array(&ls, "kv_source_layers");
    out.compress_ratios          = read_u32_array(&ls, "compress_ratios");
    out.index_source_layers      = read_u32_array(&ls, "index_source_layers");
    out.recurrent_layers         = read_u32_array(&ls, "recurrent_layers");
    out.ffn_dense_layers         = read_u32_array(&ls, "ffn_dense_layers");
    out.ffn_moe_layers           = read_u32_array(&ls, "ffn_moe_layers");
    out.engram_layers            = read_u32_array(&ls, "engram_layers");
}

void parse_sharding(const JsonVal& sh, ShardingSpec& out) {
    out.supported_tp = read_u32_array(&sh, "supported_tp");
    if (const auto* v = sh.get("default_tp")) out.default_tp = v->as_u32(1u);
    if (const auto* v = sh.get("ep_mode"))    out.ep_mode    = v->as_str("none");
    if (const auto* v = sh.get("fast_ar_shm_max_bytes_per_rank")) {
        out.fast_ar_shm_max_bytes_per_rank = v->as_u64(kFastArMaxBytesPerRank);
    }
    if (const JsonVal* rules = sh.get("rules"); rules && rules->is_object()) {
        out.column_parallel = read_str_array(rules, "column_parallel");
        out.row_parallel    = read_str_array(rules, "row_parallel");
        out.replicated      = read_str_array(rules, "replicated");
        out.host_ram_only   = read_str_array(rules, "host_ram_only");
    }
}

void parse_context_tier(const JsonVal* t, ContextRegimeTier& dst) {
    if (!t || !t->is_object()) return;
    if (const auto* v = t->get("max_tokens"))        dst.max_tokens        = v->as_u32(4096u);
    if (const auto* v = t->get("prefill_tile_rows")) dst.prefill_tile_rows = v->as_u32(0u);
    if (const auto* v = t->get("prefill_mode"))      dst.prefill_mode      = v->as_str();
    if (const auto* v = t->get("kv_dtype"))          dst.kv_dtype          = v->as_str();
    dst.cp_degrees = read_u32_array(t, "cp_degrees");
}

void parse_context_regimes(const JsonVal& cr, ContextRegimesSpec& out) {
    parse_context_tier(cr.get("short"),  out.short_ctx);
    parse_context_tier(cr.get("medium"), out.medium_ctx);
    parse_context_tier(cr.get("long"),   out.long_ctx);
}

void parse_kv_cache(const JsonVal& kv, KvCacheSpec& out) {
    if (const auto* v = kv.get("dtype"))                    out.dtype                    = v->as_str("int4_symmetric_group32");
    if (const auto* v = kv.get("block_tokens"))             out.block_tokens             = v->as_u32(kCanonicalKvBlockTokens);
    if (const auto* v = kv.get("tp8_lane_or_ownership"))    out.tp8_lane_or_ownership    = v->as_bool(false);
    if (const auto* v = kv.get("host_ram_preempt_by_swap")) out.host_ram_preempt_by_swap = v->as_bool(true);
    if (const auto* v = kv.get("block_causal_commit"))      out.block_causal_commit      = v->as_bool(false);
}

void parse_prefix_cache(const JsonVal& pc, PrefixCacheSpec& out) {
    if (const auto* v = pc.get("joint_kv_and_recurrent"))        out.joint_kv_and_recurrent        = v->as_bool(false);
    if (const auto* v = pc.get("prompt_end_only"))               out.prompt_end_only               = v->as_bool(true);
    if (const auto* v = pc.get("end_of_gen_tail_fuse"))          out.end_of_gen_tail_fuse          = v->as_bool(true);
    if (const auto* v = pc.get("one_row_per_session_supersede")) out.one_row_per_session_supersede = v->as_bool(true);
}

void parse_speculation(const JsonVal& sp, SpeculationSpec& out) {
    if (const auto* v = sp.get("native_mtp_layers")) out.native_mtp_layers = v->as_u32(0u);
    if (const auto* v = sp.get("draft_vocab_size"))  out.draft_vocab_size  = v->as_u32(0u);
    out.supported_drafters = read_str_array(&sp, "supported_drafters");
    const JsonVal* ak = sp.get("adaptive_k_targets");
    if (!ak || !ak->is_object()) return;
    for (const auto& kv : ak->read_members()) {
        out.adaptive_k_targets[kv.first] = kv.second.as_u32();
    }
}

void parse_block_diffusion_decode(const JsonVal& bd, BlockDiffusionDecodeSpec& out) {
    out.enabled = true;
    if (const auto* v = bd.get("block_size"))                  out.block_size                  = v->as_u32(32u);
    if (const auto* v = bd.get("mask_token_id"))               out.mask_token_id               = static_cast<int32_t>(v->as_i64(0));
    if (const auto* v = bd.get("max_denoise_steps_per_block")) out.max_denoise_steps_per_block = v->as_u32(16u);
    if (const auto* v = bd.get("confidence_threshold"))        out.confidence_threshold        = static_cast<float>(v->as_f64(0.90));
    if (const auto* v = bd.get("remask_threshold"))            out.remask_threshold            = static_cast<float>(v->as_f64(0.0));
    if (const auto* v = bd.get("min_unmask_per_step"))         out.min_unmask_per_step         = v->as_u32(1u);
    if (const auto* v = bd.get("schedule"))                    out.schedule                    = v->as_str("confidence_threshold");
    if (const auto* v = bd.get("unmask_kernel"))               out.unmask_kernel               = v->as_str("diffusion_unmask_step");
    if (const auto* v = bd.get("commit_kv_on_block_converge")) out.commit_kv_on_block_converge = v->as_bool(true);
}

void parse_decode_loop(const JsonVal& dl, DecodeLoopSpec& out) {
    if (const auto* v = dl.get("kind"))        out.kind        = v->as_str("Autoregressive");
    if (const auto* v = dl.get("async_depth")) out.async_depth = v->as_u32(kAsyncFlightDepth);
    if (const JsonVal* sp = dl.get("speculation"); sp && sp->is_object()) parse_speculation(*sp, out.speculation);
    if (const JsonVal* bd = dl.get("block_diffusion"); bd && bd->is_object()) {
        parse_block_diffusion_decode(*bd, out.block_diffusion);
    }
}

void parse_runtime_blocks(const JsonVal& root, ModelGraphSpec& out_spec) {
    if (const JsonVal* ls = root.get("layer_schedule"); ls && ls->is_object()) {
        parse_layer_schedule(*ls, out_spec.layer_schedule);
    }
    if (const JsonVal* sh = root.get("sharding"); sh && sh->is_object()) parse_sharding(*sh, out_spec.sharding);
    if (const JsonVal* cr = root.get("context_regimes"); cr && cr->is_object()) {
        parse_context_regimes(*cr, out_spec.context_regimes);
    }
    if (const JsonVal* kv = root.get("kv_cache"); kv && kv->is_object()) parse_kv_cache(*kv, out_spec.kv_cache);
    if (const JsonVal* pc = root.get("prefix_cache"); pc && pc->is_object()) {
        parse_prefix_cache(*pc, out_spec.prefix_cache);
    }
    if (const JsonVal* dl = root.get("decode_loop"); dl && dl->is_object()) parse_decode_loop(*dl, out_spec.decode_loop);
}

} // namespace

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
    if (!parse_header(root, out_spec, err_msg) || !parse_architecture(root, out_spec, err_msg)) return false;
    if (const JsonVal* prim = root.get("primitives"); prim && prim->is_object()) parse_primitives(*prim, out_spec);

    const JsonVal* dims = root.get("dimensions");
    if (!dims || !dims->is_object()) {
        set_err(err_msg, "layer_graph: missing required dimensions block");
        return false;
    }
    parse_dimensions(*dims, out_spec);
    parse_runtime_blocks(root, out_spec);

    out_spec.unhandled_keys = unread_spec_keys(root);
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
        } else if constexpr (std::is_same_v<T, OpRopePayload> || std::is_same_v<T, OpActQuantPayload> ||
                             std::is_same_v<T, OpCompressorPayload> || std::is_same_v<T, OpKvWritePayload> ||
                             std::is_same_v<T, OpIndexerPayload>) {
            push_if(p.kernel_name);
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

namespace {

// Copies the spec keys the parser never read into the report; a strict compile turns them into one error.
void apply_spec_coverage(const ModelGraphSpec& spec, const CompileOptions& opts, CompileVerificationReport& rep) {
    rep.unhandled_spec_keys = spec.unhandled_keys;
    if (!opts.strict_spec || spec.unhandled_keys.empty()) return;
    std::string names;
    for (const auto& key : spec.unhandled_keys) names += (names.empty() ? "" : ", ") + key;
    rep.errors.push_back("Spec keys the engine compile front does not read (strict_spec): " + names +
                         "; teach the compile front these keys or remove them from the spec");
}

} // namespace

// ============================================================================
// LayerGraph::compile: per-stage functions on one compile-state object
// ============================================================================

namespace {

// Topology the compile derives from the spec and options before any SRAM is laid out.
struct CompileGeometry {
    uint32_t tp            = 1u;
    bool     is_block_diff = false;
    uint32_t rows          = 32u;
    uint64_t sram_total    = kSramTotalBytes;
};

CompileGeometry compile_geometry(const ModelGraphSpec& spec, const CompileOptions& opts) {
    CompileGeometry geo{};
    geo.tp            = (opts.world_size == 0u) ? spec.sharding.default_tp : opts.world_size;
    geo.is_block_diff = (spec.decode_loop.kind == "BlockDiffusion") || spec.decode_loop.block_diffusion.enabled;
    geo.rows          = (opts.batch_rows > 0u)
                            ? opts.batch_rows
                            : (geo.is_block_diff ? spec.decode_loop.block_diffusion.block_size : 32u);
    // SramArena sizes from the live queried `opts.sram_size_bytes` (internal A P0-2)
    geo.sram_total    = (opts.sram_size_bytes != 0ull) ? opts.sram_size_bytes : kSramTotalBytes;
    return geo;
}

// SRAM window one op reads or writes.
struct SramSpan {
    uint64_t offset = 0ull;
    uint64_t bytes  = 0ull;
};

// Roofline inputs of one TPC op: HBM bytes touched, flops, and the compute floor in microseconds.
struct TpcCost {
    uint64_t hbm_bytes  = 0ull;
    double   flops      = 0.0;
    double   compute_us = 0.0;
};

// Per-rank dimensions of a recurrent token mixer (KDA, GDN or generic).
struct RecurrentDims {
    bool     is_gdn        = false;
    bool     is_kda        = false;
    uint32_t v_heads_local = 0u;
    uint32_t k_heads_local = 0u;
    uint32_t k_hd          = 0u;
    uint32_t v_hd          = 0u;
    uint32_t v_dim_local   = 0u;
    uint32_t qkv_dim_local = 0u;
};

RecurrentDims recurrent_dims(const RecurrentSpec& rec, uint32_t tp) {
    RecurrentDims d{};
    d.is_gdn        = iequals_ascii(rec.kind, "gdn");
    d.is_kda        = iequals_ascii(rec.kind, "kda");
    d.v_heads_local = std::max(1u, div_ceil_u32(rec.num_heads, tp));
    const uint32_t k_heads_global = (rec.num_key_heads > 0u) ? rec.num_key_heads : rec.num_heads;
    d.k_heads_local = std::max(1u, div_ceil_u32(k_heads_global, tp));
    d.k_hd          = rec.head_dim;
    d.v_hd          = (rec.value_head_dim > 0u) ? rec.value_head_dim : d.k_hd;
    d.v_dim_local   = d.v_heads_local * d.v_hd;
    d.qkv_dim_local = 2u * d.k_heads_local * d.k_hd + d.v_dim_local;
    return d;
}

// One input projection of a recurrent mixer: [rows x k] x [k x n] in dtype `dt`.
struct ProjectionDims {
    const char* role;
    uint32_t    k;
    uint32_t    n;
    MmeDType    dt;
};

// Per-rank dimensions of an attention token mixer (MLA latent or GQA heads).
struct AttentionDims {
    bool     is_mla    = false;
    uint32_t nq_local  = 0u;
    uint32_t nk_local  = 0u;
    uint32_t hd        = 0u;
    uint32_t v_hd      = 0u;
    uint32_t qkv_out_n = 0u;
};

AttentionDims attention_dims(const AttentionSpec& a, uint32_t tp) {
    AttentionDims d{};
    d.is_mla   = (a.q_lora_rank > 0u || a.kv_lora_rank > 0u);
    d.nq_local = std::max(1u, div_ceil_u32(a.num_attention_heads, tp));
    d.nk_local = std::max(1u, div_ceil_u32(a.num_key_value_heads, tp));
    d.hd       = d.is_mla ? (a.qk_nope_head_dim + a.qk_rope_head_dim) : a.head_dim;
    d.v_hd     = (d.is_mla && a.v_head_dim > 0u) ? a.v_head_dim : d.hd;
    const uint32_t q_mult = (!d.is_mla && a.attention_output_gate) ? 2u : 1u;
    d.qkv_out_n = d.is_mla ? (a.q_lora_rank + kv_a_width(a)) : ((d.nq_local * q_mult + 2u * d.nk_local) * d.hd);
    return d;
}

// KV cache elements one token stores per attention layer on this rank.
uint32_t kv_elems_per_token(const AttentionDims& d, const AttentionSpec& a) {
    return d.is_mla ? kv_a_width(a) : 2u * d.nk_local * d.hd;
}

void validate_act_quant(const ActQuantSpec& q, uint32_t width, const std::string& key,
                        std::vector<std::string>& errors) {
    if (q.dtype.empty()) return;
    if (q.dtype != "fp8_e4m3") errors.push_back(key + ".dtype \"" + q.dtype + "\" is not one of: fp8_e4m3");
    if (q.block_size == 0u || width % q.block_size != 0u) {
        errors.push_back(key + ".block_size " + std::to_string(q.block_size) + " must divide the group width " +
                         std::to_string(width));
    }
    if (q.scale_fmt != "ue8m0" && q.scale_fmt != "fp32") {
        errors.push_back(key + ".scale_fmt \"" + q.scale_fmt + "\" is not one of: ue8m0, fp32");
    }
    const std::string kernel = kFp8FakeQuantB32Kernel;
    if (q.block_size != 0u && q.block_size != kFp8FakeQuantBlock) {
        errors.push_back(key + ".block_size " + std::to_string(q.block_size) + " has no kernel: " + kernel +
                         " takes " + std::to_string(kFp8FakeQuantBlock));
    }
    if (q.scale_fmt == "fp32") errors.push_back(key + ".scale_fmt \"fp32\" has no kernel: " + kernel + " takes ue8m0");
}

// The grouped low-rank output (o_groups, o_lora_rank, o_act_quant) lowers only when every rank owns whole groups of
// whole heads (model.py n_local_groups = o_groups / TP); anything else is refused by its key.
void validate_grouped_output(const AttentionSpec& a, uint32_t tp, std::vector<std::string>& errors) {
    const std::string at = "dimensions.attention.";
    if (a.o_lora_rank == 0u) {
        if (a.o_groups != 1u) {
            errors.push_back(at + "o_groups " + std::to_string(a.o_groups) + " needs o_lora_rank > 0");
        }
        if (!a.o_act_quant.dtype.empty()) {
            errors.push_back(at + "o_act_quant applies before the grouped wo_a: set o_lora_rank or drop it");
        }
        return;
    }
    if (a.o_groups == 0u || a.num_attention_heads % a.o_groups != 0u) {
        errors.push_back(at + "o_groups " + std::to_string(a.o_groups) + " must divide num_attention_heads " +
                         std::to_string(a.num_attention_heads));
        return;
    }
    if (tp > 1u && a.o_groups % tp != 0u) {
        errors.push_back(at + "o_groups " + std::to_string(a.o_groups) + " must be a multiple of TP " +
                         std::to_string(tp) + " (each rank owns whole output groups)");
    }
    const uint32_t group_width = a.num_attention_heads / a.o_groups * attention_dims(a, 1u).v_hd;
    validate_act_quant(a.o_act_quant, group_width, at + "o_act_quant", errors);
}

// Keys that act on the latent KV row (kv_act_quant) or on the output it makes (rope.output_inverse) need latent_kv;
// the inverse rotation also needs rope dims to rotate.
void validate_latent_kv_users(const AttentionSpec& a, std::vector<std::string>& errors) {
    const std::string at = "dimensions.attention.";
    if (!a.latent_kv && !a.kv_act_quant.dtype.empty()) {
        errors.push_back(at + "kv_act_quant needs latent_kv (it quantizes the latent KV row)");
    }
    if (!a.latent_kv && a.rope.output_inverse) {
        errors.push_back(at + "rope.output_inverse needs latent_kv (only a value row that carries the RoPE dims "
                              "rotates the output)");
    }
    if (a.rope.output_inverse && (!a.rope.enabled || a.qk_rope_head_dim == 0u)) {
        errors.push_back(at + "rope.output_inverse needs rope.enabled and qk_rope_head_dim > 0");
    }
}

// latent_kv (model.py Attention: wkv to head_dim, kv_norm, RoPE on its tail, K = V = that row, no kv_b) lowers only
// when the row is as wide as a query head and a value head and every query head reads the one shared row; anything
// else is refused by its key.
void validate_latent_kv(const AttentionSpec& a, std::vector<std::string>& errors) {
    validate_latent_kv_users(a, errors);
    if (!a.latent_kv) return;
    const std::string at     = "dimensions.attention.";
    const uint32_t    row    = a.kv_lora_rank;
    const uint32_t    q_head = a.qk_nope_head_dim + a.qk_rope_head_dim;
    if (a.q_lora_rank == 0u || row == 0u) {
        errors.push_back(at + "latent_kv needs q_lora_rank and kv_lora_rank > 0 (wq_a and wkv run as one GEMM)");
    }
    if (q_head != row) {
        errors.push_back(at + "latent_kv: qk_nope_head_dim + qk_rope_head_dim " + std::to_string(q_head) +
                         " must equal kv_lora_rank " + std::to_string(row) + " (K is the latent row)");
    }
    if (a.v_head_dim != 0u && a.v_head_dim != row) {
        errors.push_back(at + "latent_kv: v_head_dim " + std::to_string(a.v_head_dim) + " must equal kv_lora_rank " +
                         std::to_string(row) + " (V is the latent row)");
    }
    if (a.num_key_value_heads != 1u) {
        errors.push_back(at + "latent_kv needs num_key_value_heads 1 (one shared latent row), got " +
                         std::to_string(a.num_key_value_heads));
    }
    validate_act_quant(a.kv_act_quant, row, at + "kv_act_quant", errors);
}

std::string num_text(double v) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%g", v);
    return buf;
}

// rope.sparse_layers re-ropes the sparse attention layers (model.py compressed layers: compress_rope_theta with
// YaRN); window layers keep rope.theta without YaRN. Values that build no valid table, or that no layer would use,
// are refused by key.
// layer_schedule.kv_source_layers: each a sparse attention layer (its compressor feeds the rows sparse layers read)
// whose compressor pools 1 to 8 tokens; layer_schedule.compress_ratios, when given, holds one ratio per layer.
void validate_kv_sources(const ModelGraphSpec& spec, std::vector<std::string>& errors) {
    const size_t ratios = spec.layer_schedule.compress_ratios.size();
    if (ratios != 0u && ratios != spec.num_hidden_layers) {
        errors.push_back("layer_schedule.compress_ratios: " + std::to_string(ratios) + " ratios for " +
                         std::to_string(spec.num_hidden_layers) + " layers (one per layer)");
    }
    for (const uint32_t L : spec.layer_schedule.kv_source_layers) {
        const std::string at = "layer_schedule.kv_source_layers: layer " + std::to_string(L);
        if (!spec.is_sparse_layer(L)) errors.push_back(at + " is not in layer_schedule.sparse_attention_layers");
        const uint32_t r = spec.compress_ratio(L);
        if (r < 1u || r > 8u) {
            errors.push_back(at + " needs a compress ratio of 1 to 8 (layer_schedule.compress_ratios), not " +
                             std::to_string(r));
        }
    }
}

// layer_schedule.index_source_layers: each a compressed sparse layer whose kv source (the index keys it scores) shares
// its ratio; a candidate source must be one of them.
void validate_index_sources(const ModelGraphSpec& spec, std::vector<std::string>& errors) {
    for (const uint32_t L : spec.layer_schedule.index_source_layers) {
        const std::string at  = "layer_schedule.index_source_layers: layer " + std::to_string(L);
        const int32_t     src = spec.kv_source_of(L);
        if (!spec.is_sparse_layer(L) || src < 0 ||
            spec.compress_ratio(static_cast<uint32_t>(src)) != spec.compress_ratio(L)) {
            errors.push_back(at + " needs a compressed sparse layer whose kv source has its ratio");
        }
    }
    const int32_t c = spec.attention.sparse_indexer.candidate_source_layer;
    if (c >= 0 && !spec.is_index_source_layer(static_cast<uint32_t>(c))) {
        errors.push_back("sparse_indexer.candidate_source_layer " + std::to_string(c) + " is not an index source");
    }
}

void validate_sparse_rope(const ModelGraphSpec& spec, std::vector<std::string>& errors) {
    const RopeLayerSpec& s   = spec.attention.rope.sparse_layers;
    const std::string    key = "dimensions.attention.rope.sparse_layers";
    if (!s.valid) {
        errors.push_back(key + " (and its yarn) must be objects");
        return;
    }
    const bool set = s.theta != 0.0 || s.yarn.original_seq_len > 0u;
    if (set && spec.layer_schedule.sparse_attention_layers.empty()) {
        errors.push_back(key + " needs sparse attention layers (layer_schedule.sparse_attention_layers is empty)");
    }
    if (s.theta < 0.0) errors.push_back(key + ".theta " + num_text(s.theta) + " must be > 0");
    if (s.yarn.original_seq_len == 0u) return;
    if (!(s.yarn.factor >= 1.0)) errors.push_back(key + ".yarn.factor " + num_text(s.yarn.factor) + " must be >= 1");
    if (!(s.yarn.beta_fast > s.yarn.beta_slow && s.yarn.beta_slow > 0.0)) {
        errors.push_back(key + ".yarn.beta_fast " + num_text(s.yarn.beta_fast) + " must be greater than beta_slow " +
                         num_text(s.yarn.beta_slow) + " > 0");
    }
}

AttentionMaskMode attention_mask_mode(bool is_block_diff, bool is_sliding, bool has_sparse_indexer) {
    if (is_block_diff) return is_sliding ? AttentionMaskMode::Sliding : AttentionMaskMode::BlockDiffusion;
    if (has_sparse_indexer) return AttentionMaskMode::DSASparse;
    if (is_sliding) return AttentionMaskMode::Sliding;
    return AttentionMaskMode::Causal;
}

// Attention kernel chain in launch order: RoPE, sparse indexer and top-k, INT4 KV, decode, finalize, output gate.
std::vector<std::string> attention_kernels(const OpAttentionPayload& ap) {
    std::vector<std::string> kernels;
    if (ap.has_rope) kernels.push_back(kRopeTailKernel);
    if (ap.has_sparse_indexer && !ap.list_from_model) {
        kernels.push_back("indexer_score_bf16");
        kernels.push_back("dsa_kpool_topk_bf16");
    }
    if (ap.use_int4_kv) {
        kernels.push_back("banz_int4_kv_quant_bf16");
        kernels.push_back("banz_int4_kv_dequant_bf16");
    }
    // The sink variant adds exp(sink[h] - max) to the softmax denominator in both epilogues.
    kernels.push_back(ap.has_attn_sink ? kAttnDecodeSinkKernel : kAttnDecodeKernel);
    // P0-6: Only append attn_online_finalize_bf16 when split-KV/CP is active
    // (requires emit_unnormalized=1 FP32 accumulator output from the decode kernel).
    if (ap.emit_unnormalized) kernels.push_back("attn_online_finalize_bf16");
    // P0-14: Explicit sigmoid output gate when attention uses output_gate == "sigmoid"
    if (ap.has_output_gate) kernels.push_back("sigmoid_mul_bf16");
    return kernels;
}

// model.py: compressed (sparse) layers rotate with compress_rope_theta and YaRN, window layers with rope_theta and
// no YaRN; rope.sparse_layers carries the former.
RopeTableKey rope_table_key(const RopeSpec& rope, bool sparse_layer) {
    RopeTableKey k{};
    k.theta      = rope.theta;
    k.rotary_dim = rope.rotary_dim;
    if (!sparse_layer) return k;
    if (rope.sparse_layers.theta > 0.0) k.theta = rope.sparse_layers.theta;
    k.yarn = rope.sparse_layers.yarn;
    return k;
}

// Width-gated MoE dimensions on this rank.
struct MoeDims {
    uint32_t width_gate      = 0u;
    bool     use_mme_path    = false;
    uint32_t n_local_e       = 0u;
    uint32_t moe_inter_local = 0u;
};

MoeDims moe_dims(const ModelGraphSpec& spec, const CompileOptions& opts, uint32_t rows, uint32_t tp) {
    MoeDims d{};
    d.width_gate   = opts.tune.moe_sram_mme_min_rows;
    d.use_mme_path = (rows >= d.width_gate);
    const bool is_ep = (spec.sharding.ep_mode == "ep_local_experts");
    d.n_local_e = is_ep ? std::max(1u, div_ceil_u32(spec.ffn.moe.n_routed_experts, tp))
                        : spec.ffn.moe.n_routed_experts;
    d.moe_inter_local = is_ep ? spec.ffn.moe.moe_intermediate_size
                              : std::max(64u, div_ceil_u32(spec.ffn.moe.moe_intermediate_size, tp));
    return d;
}

// Roofline of one MoE dispatch: weight bytes of the expected active experts, flops and time.
struct MoeCost {
    double active_weight_bytes = 0.0;
    double flops               = 0.0;
    double us                  = 0.0;
};

// Builds the real 256B-aligned ARC conditional_activation ECB list of one MoE layer via MoeArcDispatchBuilder and
// returns its 256-byte chunk count.
uint32_t moe_arc_ecb_chunks(uint32_t n_local_e) {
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
    return arc_builder.num_chunks_256();
}

// HCCL NIC all-reduce, used past the FastArShm row or byte cap; fills `cp` and returns the engine name.
const char* plan_hccl_nic(OpCollectivePayload& cp) {
    const Gaudi2RooflineHw hw{};
    cp.transport          = CollectiveTransport::HcclNic;
    cp.split_half_overlap = false;
    cp.hidden_ar_fraction = 0.0;
    cp.estimated_ar_us =
        hw.hccl_base_us + (2.0 * static_cast<double>(cp.bytes_per_rank) / (hw.hccl_bw_gbps * 1e9)) * 1e6;
    return "HCCL";
}

// Kernel names the compiled ops reference, split by registry status.
struct KernelCensus {
    std::set<std::string> referenced;
    std::set<std::string> missing;
    std::set<std::string> pending_optional;

    void add(const std::vector<LayerOpNode>& ops) {
        for (const auto& op : ops) {
            for (const auto& k : op.referenced_kernels()) add_kernel(k);
        }
    }

    void add_kernel(const std::string& k) {
        referenced.insert(k);
        if (is_canonical_tpc_kernel(k)) return;
        if (is_optional_tpc_kernel(k)) {
            pending_optional.insert(k);
        } else {
            missing.insert(k);
        }
    }
};

// True when the layer has an Engram gate fuse op whose pdma_tx0 prefetch was scheduled in an earlier layer.
bool engram_fuse_prefetched_ahead(const LayerPlan& lp) {
    bool found_fuse = false;
    bool zero_stall = false;
    for (const auto& op : lp.ops) {
        if (op.kind != LayerOpKind::OpEngramPrefetchAndFuse) continue;
        const auto& ep = std::get<OpEngramPayload>(op.payload);
        if (ep.phase != EngramPhase::GateFuse) continue;
        found_fuse = true;
        zero_stall = ep.zero_stall_overlap && (ep.scheduled_at_layer < static_cast<int32_t>(lp.logical_layer_id));
    }
    return found_fuse && zero_stall;
}

// Appends ops to the dry-run trace in launch order and accumulates their roofline time.
class TraceBuilder {
public:
    TraceBuilder(std::vector<DryRunTraceEntry>& trace, RooflineEstimate& roof) : trace_(trace), roof_(roof) {}

    void emit(const std::vector<LayerOpNode>& ops, bool is_layer_body) {
        for (const auto& op : ops) {
            cum_us_ += op.est_us;
            DryRunTraceEntry tr{};
            tr.step_idx    = step_idx_++;
            tr.layer_id    = op.layer_id;
            tr.kind        = op.kind;
            tr.name        = op.name;
            tr.engine      = op.engine;
            tr.sram_offset = op.sram_offset;
            tr.hbm_bytes   = op.hbm_bytes;
            tr.flops       = op.flops;
            tr.est_us      = op.est_us;
            tr.cum_us      = cum_us_;
            trace_.push_back(std::move(tr));

            add_timing_category(roof_.breakdown_us, op.kind, op.est_us);
            if (is_layer_body) roof_.active_layers_us += op.est_us;
            else roof_.prologue_epilogue_us += op.est_us;
        }
    }

private:
    std::vector<DryRunTraceEntry>& trace_;
    RooflineEstimate&              roof_;
    double                         cum_us_   = 0.0;
    uint32_t                       step_idx_ = 0u;
};

} // namespace

// Compile state shared by the stage functions of `LayerGraph::compile`; one object per compile. Member names are
// the stage variables of the compile, so each stage reads like the single function it was split from.
class LayerGraph::Compiler {
public:
    Compiler(const ModelGraphSpec& model_spec, const CompileOptions& options, LayerGraph& graph,
             CompileVerificationReport& report, const CompileGeometry& geo);

    static void validate_topology(const ModelGraphSpec& spec, const CompileOptions& opts,
                                  const CompileGeometry& geo, LayerGraph& out_graph, CompileVerificationReport& rep);
    static bool validate_sram_window(const CompileOptions& opts, const CompileGeometry& geo,
                                     CompileVerificationReport& rep);
    static bool publish(LayerGraph& out_graph, const CompileVerificationReport& rep,
                        CompileVerificationReport* out_report);

    // Stages 2 to 9 in order, then the verdict; publishes the report and returns `rep.ok`.
    bool run(CompileVerificationReport* out_report);

private:
    // SRAM layout, Engram lead schedule and the MME shape census
    void     init_sram_layout();
    uint64_t alloc_sram(uint64_t bytes);
    void     schedule_engram_lead_prefetch();
    void     record_mme_shape(const MmeShapeKey& k);

    // Op builders shared by the stages
    LayerOpNode      new_op(int32_t layer_id, LayerOpKind kind, std::string name, std::string engine, SramSpan sram);
    LayerOpNode      tpc_op(int32_t layer_id, LayerOpKind kind, std::string name, SramSpan sram,
                            const TpcCost& cost, LayerOpPayload payload);
    LayerOpNode      gemm_op(int32_t layer_id, SramSpan sram, OpMmeGemmPayload mp, bool weights_in_sram);
    OpMmeGemmPayload gemm_payload(std::string role, const MmeShapeKey& shape) const;
    LayerOpNode      residual_down_op(uint32_t L, std::string role, uint32_t k_local, bool use_rmw);
    bool             rmw_residual_ok() const;
    bool             has_post_norms() const;
    OpNormPayload    rms_payload(uint32_t norm_rows, uint32_t hidden_size) const;
    LayerOpNode      residual_norm_op(uint32_t L, std::string name, bool fused_res);
    LayerOpNode      post_norm_op(uint32_t L, std::string name);
    LayerOpNode      mhc_op(uint32_t L, std::string name, double compute_us, OpMhcResidualPayload mp);
    LayerOpNode      mhc_collapse_op(uint32_t L, std::string name);
    LayerOpNode      mhc_scatter_op(uint32_t L, std::string name);
    uint64_t         engram_transfer_bytes() const;
    OpEngramPayload  engram_payload(EngramPhase phase, uint32_t target_layer, int32_t scheduled_at,
                                    bool zero_stall) const;
    LayerOpNode      make_engram_prefetch_node(int32_t at_layer, uint32_t target_layer);
    LayerOpNode      make_edma_prefetch_node(int32_t at_layer, uint32_t target_layer, uint8_t bank_idx);
    std::optional<LayerOpNode> maybe_make_collective(int32_t layer_id, const std::string& tag,
                                                     uint32_t gemm_k_local);
    const char*      plan_fast_ar_shm(OpCollectivePayload& cp, uint32_t gemm_k_local) const;

    // 4) prologue, 5) layers, 6) epilogue
    void      build_prologue();
    void      compile_layers();
    LayerPlan compile_layer(size_t slot_idx);
    LayerPlan compile_commit_layer(size_t slot_idx);
    void      add_commit_main_proj(LayerPlan& plan, SramSpan scratch);
    LayerPlan new_layer_plan(uint32_t L, size_t slot_idx) const;
    void      add_lead_prefetches(LayerPlan& plan, size_t slot_idx);
    void      add_pre_norm(LayerPlan& plan, const char* mhc_name, const char* norm_name, bool fused_res);
    void      add_post_mix(LayerPlan& plan, const char* norm_name, const char* mhc_name);
    void      add_collective(LayerPlan& plan, const std::string& tag, uint32_t gemm_k_local);
    uint32_t  add_token_mixer(LayerPlan& plan);
    uint32_t  add_recurrent_mixer(LayerPlan& plan);
    std::vector<ProjectionDims> recurrent_projections(const RecurrentDims& d) const;
    LayerOpNode recurrent_gemm_op(uint32_t L, SramSpan scratch, const ProjectionDims& p);
    LayerOpNode recurrent_update_op(uint32_t L, const RecurrentDims& d, SramSpan scratch);
    uint32_t  add_attention_mixer(LayerPlan& plan);
    uint32_t  add_attention_output(LayerPlan& plan, const AttentionDims& d, SramSpan scratch);
    void      add_mla_latent_ops(LayerPlan& plan, const AttentionDims& d, SramSpan scratch);
    void      add_latent_kv_ops(LayerPlan& plan, SramSpan scratch);
    void      add_window_kv_ops(LayerPlan& plan, SramSpan scratch);
    void      add_compressed_kv_ops(LayerPlan& plan, SramSpan scratch);
    void      add_compressor(LayerPlan& plan, uint32_t width, SramSpan scratch);
    LayerOpNode compressor_pool_op(int32_t L, uint32_t width, uint32_t ratio, SramSpan scratch);
    LayerOpNode kv_write_op(int32_t L, const char* name, uint32_t mode, uint32_t ratio, SramSpan scratch,
                            uint32_t width = 0u);
    void      add_index_key_ops(LayerPlan& plan, SramSpan scratch);
    void      add_indexer_ops(LayerPlan& plan, SramSpan scratch);
    void      add_indexer_ops_split(LayerPlan& plan, const AttentionDims& d, SramSpan scratch);
    void      add_indexer_select(LayerPlan& plan, const OpIndexerPayload& base, bool candidates, SramSpan scratch);
    OpIndexerPayload indexer_payload(uint32_t L) const;
    LayerOpNode indexer_op(int32_t L, const char* name, const char* kernel, OpIndexerPayload ip, SramSpan scratch);
    LayerOpNode latent_norm_op(int32_t L, const char* name, uint32_t width, SramSpan scratch);
    LayerOpNode rope_op(const LayerPlan& plan, const char* name, uint32_t heads, uint32_t head_dim, bool inverse,
                        SramSpan scratch);
    LayerOpNode act_quant_op(int32_t L, const char* name, uint32_t width, uint32_t rows_per_token, uint32_t block,
                             SramSpan scratch, const char* kernel = kFp8FakeQuantB32Kernel);
    LayerOpNode qk_norm_op(uint32_t L, const AttentionDims& d, SramSpan scratch);
    OpAttentionPayload attention_payload(const LayerPlan& plan, const AttentionDims& d) const;
    LayerOpNode attention_op(const LayerPlan& plan, const AttentionDims& d, SramSpan scratch);
    void      add_engram_fuse(LayerPlan& plan);
    uint32_t  add_ffn(LayerPlan& plan);
    uint32_t  add_dense_ffn(LayerPlan& plan);
    uint32_t  add_moe_ffn(LayerPlan& plan);
    OpMoeDispatchPayload moe_dispatch_payload(const MoeDims& d) const;
    void      set_moe_expert_kernel(OpMoeDispatchPayload& mp, const MoeDims& d, uint64_t moe_scratch_va,
                                    uint32_t L);
    void      verify_int4_unpack_plan(const MoeDims& d, uint64_t moe_scratch_va, uint32_t L);
    MoeCost   moe_cost(const MoeDims& d, uint32_t top_k, MmeDType moe_mme_dt) const;
    void      add_moe_shared_experts(LayerPlan& plan, SramSpan scratch);
    uint32_t  add_dsv41_moe(LayerPlan& plan);
    bool      dsv41_tp_sharded_moe() const;
    LayerOpNode dsv41_moe_node(int32_t L, const char* name, const char* kernel, const MoeDims& d);
    LayerOpNode dsv41_rgemv_node(int32_t L, const char* name, const MoeDims& d, uint32_t k, uint32_t n);
    bool        dsv41_compact_experts();
    void        add_dsv41_engram(LayerPlan& plan);
    void      build_epilogue();
    LayerOpNode final_norm_op(uint32_t epi_rows, uint64_t epi_sram_act_bytes);
    LayerOpNode lm_head_op(uint32_t epi_rows);
    LayerOpNode sample_op(uint32_t epi_rows, uint64_t epi_sram_act_bytes);
    OpSampleOrUnmaskPayload sample_payload() const;

    // 7) static verification, 8) HBM budget, 9) dry-run trace and roofline
    void     verify_kernels();
    void     verify_sram_peak();
    void     verify_engram_schedule();
    void     verify_diffusion_unmask();
    void     compute_hbm_budget();
    uint64_t kv_cache_budget_bytes(uint32_t active_attn_layers) const;
    uint64_t recurrent_cow_budget_bytes(uint32_t active_rec_layers) const;
    void     build_trace_and_roofline();

    // Inputs
    const ModelGraphSpec&      spec;
    const CompileOptions&      opts;
    LayerGraph&                out_graph;
    CompileVerificationReport& rep;
    // Geometry and SRAM. Declaration order matters: later initializers read earlier members.
    const uint32_t   tp;
    const bool       is_block_diff;
    const uint32_t   rows;
    const uint64_t   sram_total;
    SramArena        arena;
    EdmaSramPingPong ping_pong;
    bool             edma_active = false;
    const uint32_t   H;
    const uint32_t   hc_mult;
    const uint64_t   act_hidden_bytes;
    // Cap resident activation stream in SRAM if rows is huge (prefill tiled into 64-row SRAM tiles)
    const uint32_t   sram_tile_rows;
    const uint64_t   sram_act_bytes;
    uint64_t         sram_res_va = 0ull;
    uint64_t         sram_cur_va = 0ull;
    // Maps scheduler layer_id (-1 = prologue, or logical layer_id) -> list of target Engram layers
    std::unordered_map<int32_t, std::vector<uint32_t>> engram_prefetches_at;
    std::unordered_map<uint32_t, int32_t>              engram_scheduled_source;
    // Spec-wide op choices
    const bool     dsv41; // DeepSeek V4.1 1214 (hf model_type deepseek_v41_text): the model.py lowering
    const DsparkGraph dspark; // CompileOptions::dspark_graph (Backbone: every stage below exactly as before)
    int8_t         dsv41_kernel_mode = -1; // BANZ_DSV41_KERNEL_MODE, read once: 0 unpack_sram, 1 rgemv
    const MmeDType dense_mme_dt;
    const bool     gemma_norm;
    const bool     is_mhc;
    const bool     use_int4_kv;
    const uint32_t cow_slots;
    const uint64_t fast_ar_cap;
    // Node ids and the MME shape census
    uint32_t next_node_id = 0u;
    std::unordered_set<MmeShapeKey, MmeShapeKeyHash> unique_mme_shapes;
};

LayerGraph::Compiler::Compiler(const ModelGraphSpec& model_spec, const CompileOptions& options, LayerGraph& graph,
                               CompileVerificationReport& report, const CompileGeometry& geo)
    : spec(model_spec),
      opts(options),
      out_graph(graph),
      rep(report),
      tp(geo.tp),
      is_block_diff(geo.is_block_diff),
      rows(geo.rows),
      sram_total(geo.sram_total),
      arena(options.sram_base_addr, geo.sram_total, kSramReservedBottom),
      H(model_spec.hidden_size),
      hc_mult((model_spec.residual.kind == "mHC") ? std::max(1u, model_spec.residual.hc_mult) : 1u),
      act_hidden_bytes(static_cast<uint64_t>(rows) * H * sizeof(uint16_t)),
      sram_tile_rows(std::min<uint32_t>(rows, 64u)),
      sram_act_bytes(static_cast<uint64_t>(sram_tile_rows) * H * sizeof(uint16_t)),
      dsv41(model_spec.hf_model_type == "deepseek_v41_text"),
      dspark(options.dspark_graph),
      // D1: every 1214 GEMM is BF16 (exact BF16 weights, BF16 inputs on the FP8 grid), so no FP8 GEMM shapes.
      dense_mme_dt(dsv41 ? MmeDType::BF16 : select_mme_dtype(model_spec.hf_quantization)),
      gemma_norm(model_spec.norm.type == "GemmaRMSNorm"),
      is_mhc(model_spec.residual.kind == "mHC"),
      use_int4_kv(starts_with(model_spec.kv_cache.dtype, "int4")),
      cow_slots(cow_slots_per_seq(options.max_draft_k)),
      fast_ar_cap(std::min(options.tune.fast_ar_max_bytes_per_rank,
                           model_spec.sharding.fast_ar_shm_max_bytes_per_rank)) {}

// The compiled layers: CompileOptions::layer_ids when set, checked ascending, unique and inside the model (a bad
// list compiles nothing and names the id); otherwise the turbo mode's choice.
static std::vector<uint32_t> pick_layers(const ModelGraphSpec& spec, const CompileOptions& opts,
                                         std::vector<std::string>& errors) {
    if (opts.layer_ids.empty()) return LayerGraph::select_active_layers(spec, opts.mode);
    for (size_t i = 0u; i < opts.layer_ids.size(); ++i) {
        const bool rising = i == 0u || opts.layer_ids[i - 1u] < opts.layer_ids[i];
        if (!rising || opts.layer_ids[i] >= spec.num_hidden_layers) {
            errors.push_back("layer_ids must be ascending, unique and below num_hidden_layers " +
                             std::to_string(spec.num_hidden_layers) + ": layer " + std::to_string(opts.layer_ids[i]));
            return {};
        }
    }
    return opts.layer_ids;
}

// 1) Validate topology & Day-1 KV contracts, pick the active layers.
void LayerGraph::Compiler::validate_topology(const ModelGraphSpec& spec, const CompileOptions& opts,
                                             const CompileGeometry& geo, LayerGraph& out_graph,
                                             CompileVerificationReport& rep) {
    const uint32_t tp = geo.tp;
    out_graph.world_size_ = tp;
    rep.tp_valid = is_valid_world_size(tp) && (spec.sharding.supported_tp.empty() || spec.supports_tp(tp));
    if (!is_valid_world_size(tp)) {
        rep.errors.push_back("Invalid world_size (must be 1, 2, 4, or 8)");
    } else if (!spec.sharding.supported_tp.empty() && !spec.supports_tp(tp)) {
        rep.errors.push_back("Requested TP=" + std::to_string(tp) +
                             " is not in model supported_tp for " + spec.model_id);
    }
    apply_spec_coverage(spec, opts, rep);
    validate_grouped_output(spec.attention, tp, rep.errors);
    validate_sparse_rope(spec, rep.errors);
    validate_kv_sources(spec, rep.errors);
    validate_index_sources(spec, rep.errors);
    validate_latent_kv(spec.attention, rep.errors);

    if (spec.kv_cache.block_tokens != kCanonicalKvBlockTokens) {
        rep.kv_block_128_ok = false;
        rep.errors.push_back("KV block_tokens must equal canonical 128 tokens");
    }
    if (tp == 8u && !spec.kv_cache.tp8_lane_or_ownership) {
        rep.tp8_lane_or_ok = false;
        rep.errors.push_back("Mandatory TP8 lane_or KV ownership rule violated (tp8_lane_or_ownership=false)");
    }

    out_graph.effective_rows_     = geo.rows;
    out_graph.selected_layer_ids_ = pick_layers(spec, opts, rep.errors);
    if (out_graph.selected_layer_ids_.empty()) {
        rep.errors.push_back("Model has zero active layers");
    }
}

// 2) Fail-closed SRAM base check (never rely on hardcoded 0x1000000000 literal!) and SRAM size check.
bool LayerGraph::Compiler::validate_sram_window(const CompileOptions& opts, const CompileGeometry& geo,
                                                CompileVerificationReport& rep) {
    if (opts.sram_base_addr == 0ull) {
        rep.errors.push_back(
            "sram_base_addr is 0 (fail-closed: supply card-queried SRAM base or use CompileOptions::for_cpu_dry_run())");
        return false;
    }
    const uint64_t sram_total = geo.sram_total;
    if (sram_total <= kSramReservedBottom) {
        rep.errors.push_back("sram_size_bytes (" + std::to_string(sram_total) +
                             ") must exceed kSramReservedBottom (" +
                             std::to_string(kSramReservedBottom) + ")");
        return false;
    }
    rep.sram.total_sram_bytes      = sram_total;
    rep.sram.reserved_bottom_bytes = kSramReservedBottom;
    rep.sram.usable_sram_bytes     = sram_total - kSramReservedBottom;
    return true;
}

bool LayerGraph::Compiler::publish(LayerGraph& out_graph, const CompileVerificationReport& rep,
                                   CompileVerificationReport* out_report) {
    out_graph.verification_ = rep;
    out_graph.compiled_     = rep.ok;
    if (out_report) *out_report = rep;
    return rep.ok;
}

bool LayerGraph::Compiler::run(CompileVerificationReport* out_report) {
    init_sram_layout();
    schedule_engram_lead_prefetch();
    build_prologue();
    compile_layers();
    build_epilogue();
    verify_kernels();
    verify_sram_peak();
    verify_engram_schedule();
    verify_diffusion_unmask();
    compute_hbm_budget();
    build_trace_and_roofline();

    rep.ok = rep.errors.empty() && rep.missing_kernels.empty() && rep.sram.fits_in_sram &&
             rep.hbm.fits_in_hbm && rep.tp_valid && rep.tp8_lane_or_ok &&
             rep.kv_block_128_ok && rep.engram_lead_schedule_ok && rep.diffusion_unmask_ok;
    return publish(out_graph, rep, out_report);
}

// Optional 5-EDMA 2x18 MiB ping-pong banks (default OFF per internal A R2), then the persistent activation buffers.
void LayerGraph::Compiler::init_sram_layout() {
    if (opts.tune.enable_edma_sram_ping_pong) {
        edma_active = ping_pong.init(arena, kSramPingPongBankBytes);
        if (!edma_active) {
            rep.errors.push_back("Failed to initialize 2x18 MiB EdmaSramPingPong inside 48 MiB SramArena");
        } else {
            rep.sram.ping_pong_bytes = 2ull * ping_pong.bank_bytes();
        }
    }
    // Persistent activation resident buffers in SRAM above ping-pong banks
    sram_res_va = alloc_sram(sram_act_bytes * hc_mult);
    sram_cur_va = alloc_sram(sram_act_bytes);
}

uint64_t LayerGraph::Compiler::alloc_sram(uint64_t bytes) {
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
}

// 3) Plan Engram L-1 lead prefetch schedule over active layers.
void LayerGraph::Compiler::schedule_engram_lead_prefetch() {
    // The 1214's engram rows are a step input the host gathers (dsv41_engram.hpp), so it takes no PDMA prefetch.
    if (!spec.engram.enabled || dsv41 || !opts.tune.enable_engram_lead_prefetch) return;
    const std::vector<uint32_t>& ids = out_graph.selected_layer_ids_;
    const std::unordered_set<uint32_t> active_ids(ids.begin(), ids.end());
    const uint32_t lead = std::max<uint32_t>(1u, spec.engram.prefetch_overlap_layers);
    for (size_t i = 0; i < ids.size(); ++i) {
        const uint32_t L = ids[i];
        if (!spec.is_engram_layer(L)) continue;
        int32_t sched_layer = -1; // prologue before L=0
        if (L >= lead && active_ids.count(L - lead)) {
            sched_layer = static_cast<int32_t>(L - lead);
        } else if (i > 0u) {
            sched_layer = static_cast<int32_t>(ids[i - 1u]);
        }
        engram_prefetches_at[sched_layer].push_back(L);
        engram_scheduled_source[L] = sched_layer;
    }
}

void LayerGraph::Compiler::record_mme_shape(const MmeShapeKey& k) {
    if (unique_mme_shapes.insert(k).second) {
        out_graph.required_mme_shapes_.push_back(k);
    }
}

LayerOpNode LayerGraph::Compiler::new_op(int32_t layer_id, LayerOpKind kind, std::string name, std::string engine,
                                         SramSpan sram) {
    LayerOpNode node{};
    node.node_id      = next_node_id++;
    node.layer_id     = layer_id;
    node.kind         = kind;
    node.name         = std::move(name);
    node.engine       = std::move(engine);
    node.sram_offset  = sram.offset;
    node.sram_bytes   = sram.bytes;
    node.b2b_no_fence = opts.tune.b2b_exec_with_no_fence;
    return node;
}

LayerOpNode LayerGraph::Compiler::tpc_op(int32_t layer_id, LayerOpKind kind, std::string name, SramSpan sram,
                                         const TpcCost& cost, LayerOpPayload payload) {
    LayerOpNode node = new_op(layer_id, kind, std::move(name), "TPC", sram);
    node.hbm_bytes = cost.hbm_bytes;
    node.flops     = cost.flops;
    node.est_us    = estimate_tpc_us(node.hbm_bytes, cost.compute_us, opts.tune.l0cd_streaming_weights,
                                     opts.tune.b2b_exec_with_no_fence);
    node.payload   = std::move(payload);
    return node;
}

// MME GEMM op named after its role; records the shape for the MME recipe cache.
LayerOpNode LayerGraph::Compiler::gemm_op(int32_t layer_id, SramSpan sram, OpMmeGemmPayload mp,
                                          bool weights_in_sram) {
    LayerOpNode g = new_op(layer_id, LayerOpKind::OpMmeGemm, mp.role, "MME", sram);
    g.est_us = estimate_mme_gemm_us(mp.shape.m, mp.shape.k, mp.shape.n, mp.shape.dtype, weights_in_sram,
                                    opts.tune.l0cd_streaming_weights, opts.tune.b2b_exec_with_no_fence,
                                    &g.flops, &g.hbm_bytes);
    if (mp.shape.batch > 1u) {  // a BGEMM costs `batch` GEMMs of its shape
        g.est_us *= static_cast<double>(mp.shape.batch);
        g.flops *= static_cast<double>(mp.shape.batch);
        g.hbm_bytes *= mp.shape.batch;
    }
    record_mme_shape(mp.shape);
    g.payload = std::move(mp);
    return g;
}

OpMmeGemmPayload LayerGraph::Compiler::gemm_payload(std::string role, const MmeShapeKey& shape) const {
    OpMmeGemmPayload mp{};
    mp.role         = std::move(role);
    mp.shape        = shape;
    mp.l0cd_weights = opts.tune.l0cd_streaming_weights;
    return mp;
}

// Down projection [rows x k] x [k x H] into the residual stream, optionally as an MME read-modify-write add.
LayerOpNode LayerGraph::Compiler::residual_down_op(uint32_t L, std::string role, uint32_t k_local, bool use_rmw) {
    OpMmeGemmPayload mp = gemm_payload(std::move(role), MmeShapeKey{rows, k_local, H, dense_mme_dt, 0u, 1u});
    mp.use_rmw_residual = use_rmw;
    mp.rmw_user_data    = use_rmw ? kGaudi2MmeUserDataRmwBf16Add : 0u;
    return gemm_op(static_cast<int32_t>(L), SramSpan{sram_cur_va, sram_act_bytes}, std::move(mp), edma_active);
}

// The MME RMW residual add needs TP1 and a plain (non-mHC) residual.
bool LayerGraph::Compiler::rmw_residual_ok() const {
    return opts.tune.enable_mme_rmw_residual && (tp == 1u) && !is_mhc;
}

bool LayerGraph::Compiler::has_post_norms() const {
    return spec.norm.placement == "pre_and_post";
}

OpNormPayload LayerGraph::Compiler::rms_payload(uint32_t norm_rows, uint32_t hidden_size) const {
    OpNormPayload np{};
    np.kernel_name    = "rms_norm_bf16";
    np.rows           = norm_rows;
    np.hidden_size    = hidden_size;
    np.eps            = static_cast<float>(spec.norm.eps);
    np.gemma_plus_one = gemma_norm;
    return np;
}

// Pre-mixer or pre-FFN RMSNorm, fused with the residual add unless mHC owns the residual.
LayerOpNode LayerGraph::Compiler::residual_norm_op(uint32_t L, std::string name, bool fused_res) {
    OpNormPayload np      = rms_payload(rows, H);
    np.kernel_name        = fused_res ? "residual_add_rms_norm_bf16" : "rms_norm_bf16";
    np.fused_residual_add = fused_res;
    return tpc_op(static_cast<int32_t>(L), LayerOpKind::OpNorm, std::move(name), SramSpan{sram_cur_va, sram_act_bytes},
                  TpcCost{act_hidden_bytes * (fused_res ? 3ull : 2ull), static_cast<double>(rows) * H * 4.0, 0.8},
                  std::move(np));
}

// Post-attention or post-FFN norm (Gemma pre_and_post placement).
LayerOpNode LayerGraph::Compiler::post_norm_op(uint32_t L, std::string name) {
    OpNormPayload np = rms_payload(rows, H);
    np.is_post_norm  = true;
    return tpc_op(static_cast<int32_t>(L), LayerOpKind::OpNorm, std::move(name), SramSpan{sram_cur_va, sram_act_bytes},
                  TpcCost{act_hidden_bytes * 2ull, static_cast<double>(rows) * H * 4.0, 0.7}, std::move(np));
}

LayerOpNode LayerGraph::Compiler::mhc_op(uint32_t L, std::string name, double compute_us, OpMhcResidualPayload mp) {
    mp.hc_mult = hc_mult;
    return tpc_op(static_cast<int32_t>(L), LayerOpKind::OpMhcResidual, std::move(name),
                  SramSpan{sram_res_va, sram_act_bytes * hc_mult},
                  TpcCost{act_hidden_bytes * (hc_mult + 1ull), static_cast<double>(rows) * H * hc_mult * 2.0,
                          compute_us},
                  std::move(mp));
}

// mHC Sinkhorn collapse of the residual streams before the mixer or the FFN.
LayerOpNode LayerGraph::Compiler::mhc_collapse_op(uint32_t L, std::string name) {
    OpMhcResidualPayload mp{};
    mp.sinkhorn_iters = spec.residual.hc_sinkhorn_iters;
    // The 1214: FP32 mixes (hc_fn holds FP32 values), the split, then the collapse normed once with its FP8 grid copy.
    mp.kernels = dsv41 ? std::vector<std::string>{"banz_dsv4_hc_mixes_f32", "mhc_sinkhorn_f32",
                                                  "banz_dsv4_hc_norm_q32_bf16"}
                       : std::vector<std::string>{"mhc_sinkhorn_f32", "mhc_collapse_bf16"};
    return mhc_op(L, std::move(name), 1.5, std::move(mp));
}

// mHC scatter of the mixer or FFN output back into the residual streams.
LayerOpNode LayerGraph::Compiler::mhc_scatter_op(uint32_t L, std::string name) {
    OpMhcResidualPayload mp{};
    mp.sinkhorn_iters = 0u;
    mp.kernels        = {"mhc_ms_post_bf16"};
    return mhc_op(L, std::move(name), 1.2, std::move(mp));
}

uint64_t LayerGraph::Compiler::engram_transfer_bytes() const {
    return static_cast<uint64_t>(rows) * spec.engram.hash_cols * spec.engram.packed_row_bytes;
}

OpEngramPayload LayerGraph::Compiler::engram_payload(EngramPhase phase, uint32_t target_layer, int32_t scheduled_at,
                                                     bool zero_stall) const {
    OpEngramPayload p{};
    p.phase              = phase;
    p.target_layer       = target_layer;
    p.scheduled_at_layer = scheduled_at;
    p.lead_layers        = std::max<uint32_t>(1u, spec.engram.prefetch_overlap_layers);
    p.pdma_stream        = "pdma_tx0";
    p.fuse_kernel        = spec.engram.fuse_kernel;
    p.transfer_bytes     = engram_transfer_bytes();
    p.zero_stall_overlap = zero_stall;
    return p;
}

LayerOpNode LayerGraph::Compiler::make_engram_prefetch_node(int32_t at_layer, uint32_t target_layer) {
    LayerOpNode node = new_op(at_layer, LayerOpKind::OpEngramPrefetchAndFuse,
                              "engram_pdma_tx0_prefetch_L" + std::to_string(target_layer), "PDMA_TX0",
                              SramSpan{sram_cur_va, 0ull});
    node.hbm_bytes = engram_transfer_bytes();
    node.flops     = 0.0;
    node.est_us    = 0.6; // async PDMA doorbell only; H2D overlaps lead layer compute!
    node.payload   = engram_payload(EngramPhase::PrefetchPdmaTx0, target_layer, at_layer, true);
    return node;
}

LayerOpNode LayerGraph::Compiler::make_edma_prefetch_node(int32_t at_layer, uint32_t target_layer, uint8_t bank_idx) {
    const uint64_t w_bytes = std::min<uint64_t>(
        estimate_layer_weight_bytes_per_rank(spec, target_layer, tp),
        ping_pong.bank_bytes());
    const auto ecb = EdmaSramPingPong::build_prefetch_ecb(
        static_cast<uint8_t>(kRecipeBaseIndex0), 0u, static_cast<uint8_t>(bank_idx & 1u), false, true);

    LayerOpNode node = new_op(at_layer, LayerOpKind::OpEdmaPrefetch,
                              "edma_pingpong_prefetch_L" + std::to_string(target_layer), "EDMA",
                              SramSpan{ping_pong.bank_addr(bank_idx), w_bytes});
    node.hbm_bytes = w_bytes;
    node.flops     = 0.0;
    node.est_us    = 0.4; // Overlapped 5-EDMA dispatch overhead

    OpEdmaPrefetchPayload p{};
    p.target_layer     = target_layer;
    p.bank_idx         = static_cast<uint8_t>(bank_idx & 1u);
    p.prefetch_bytes   = w_bytes;
    p.bank_sram_va     = ping_pong.bank_addr(bank_idx);
    p.num_edma_engines = kEdmaComputeEngines;
    p.ecb_chunks_256   = static_cast<uint32_t>(ecb.size() / kEcbChunkBytes);
    node.payload       = std::move(p);
    return node;
}

// OpCollective for one all-reduce; std::nullopt at TP1 (zero collective ops).
std::optional<LayerOpNode> LayerGraph::Compiler::maybe_make_collective(int32_t layer_id, const std::string& tag,
                                                                       uint32_t gemm_k_local) {
    if (tp <= 1u) return std::nullopt;

    const uint64_t bytes_per_rank = static_cast<uint64_t>(rows) * H * sizeof(uint16_t);
    const bool within_tuned_cap =
        (rows <= std::min(opts.tune.fast_ar_max_rows, kFastArMaxRows)) &&
        (bytes_per_rank <= fast_ar_cap) &&
        FastArShmReducer::eligible(tp, rows, H);

    LayerOpNode col = new_op(layer_id, LayerOpKind::OpCollective, tag, std::string(),
                             SramSpan{sram_cur_va, sram_act_bytes});
    col.hbm_bytes = bytes_per_rank * 2ull;
    col.flops     = static_cast<double>(rows) * H * static_cast<double>(tp - 1u);

    OpCollectivePayload cp{};
    cp.world_size     = tp;
    cp.rows           = rows;
    cp.hidden_size    = H;
    cp.bytes_per_rank = bytes_per_rank;
    col.engine  = within_tuned_cap ? plan_fast_ar_shm(cp, gemm_k_local) : plan_hccl_nic(cp);
    col.est_us  = cp.estimated_ar_us;
    col.payload = std::move(cp);
    return col;
}

// FastArShm all-reduce inside the tuned row and byte cap: split-half MME overlap when enabled and buildable,
// serial otherwise. Fills `cp` and returns the engine name.
const char* LayerGraph::Compiler::plan_fast_ar_shm(OpCollectivePayload& cp, uint32_t gemm_k_local) const {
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
        cp.transport          = CollectiveTransport::FastArShmSplitHalf;
        cp.split_half_overlap = true;
        cp.hidden_ar_fraction = sh_plan.estimate().ar_hidden_fraction;
        cp.estimated_ar_us    = std::max(0.5, sh_plan.estimate().serial_ar_us - sh_plan.estimate().hidden_ar_us);
    } else {
        cp.transport          = CollectiveTransport::FastArShmSerial;
        cp.split_half_overlap = false;
        cp.hidden_ar_fraction = 0.0;
        cp.estimated_ar_us    = sh_ok ? sh_plan.estimate().serial_ar_us
                                      : (3.0 + static_cast<double>(cp.bytes_per_rank) / 1e4);
    }
    return "FAST_AR_SHM";
}

// 4) Build Prologue Ops (`layer_id = -1`). The DSpark commit graph embeds nothing: its rows are the hidden tap's.
void LayerGraph::Compiler::build_prologue() {
    if (dspark == DsparkGraph::MtpCommit) return;
    OpEmbedPayload ep{};
    ep.kernel_name = "embedding_lookup_bf16";
    ep.vocab_size  = spec.vocab_size;
    ep.hidden_size = H;
    ep.gemma_scale = gemma_norm;
    out_graph.prologue_ops_.push_back(tpc_op(-1, LayerOpKind::OpEmbed, "embedding_lookup",
                                             SramSpan{sram_res_va, sram_act_bytes},
                                             TpcCost{act_hidden_bytes * 2ull, static_cast<double>(rows) * H, 0.5},
                                             std::move(ep)));

    if (auto it = engram_prefetches_at.find(-1); it != engram_prefetches_at.end()) {
        for (uint32_t tgt : it->second) {
            out_graph.prologue_ops_.push_back(make_engram_prefetch_node(-1, tgt));
        }
    }
    if (edma_active && !out_graph.selected_layer_ids_.empty()) {
        out_graph.prologue_ops_.push_back(make_edma_prefetch_node(-1, out_graph.selected_layer_ids_.front(),
                                                                  ping_pong.active_compute_bank()));
    }
}

// 5) Compile Each Active Layer into an Explicit `LayerPlan`.
void LayerGraph::Compiler::compile_layers() {
    out_graph.layers_.reserve(out_graph.selected_layer_ids_.size());
    for (size_t slot_idx = 0; slot_idx < out_graph.selected_layer_ids_.size(); ++slot_idx) {
        const uint64_t layer_sram_mark = arena.checkpoint();
        LayerPlan plan = compile_layer(slot_idx);
        plan.sram_peak_bytes = arena.used_bytes();
        arena.rewind(layer_sram_mark);
        if (edma_active) {
            ping_pong.swap_banks();
        }
        out_graph.layers_.push_back(std::move(plan));
    }
}

LayerPlan LayerGraph::Compiler::compile_layer(size_t slot_idx) {
    if (dspark == DsparkGraph::MtpCommit) return compile_commit_layer(slot_idx);
    LayerPlan plan = new_layer_plan(out_graph.selected_layer_ids_[slot_idx], slot_idx);
    add_lead_prefetches(plan, slot_idx);
    // The 1214 runs its engram before the block (model.py Block.forward), in place of (g).
    if (dsv41) add_dsv41_engram(plan);
    // (c) Pre-Mixer Residual / mHC Collapse + Norm
    add_pre_norm(plan, "mhc_pre_attn_collapse", "pre_mixer_norm", !is_mhc && slot_idx > 0u);
    // (d) Token Mixer, then (e) Mixer Collective (ZERO ops when TP1!)
    const uint32_t out_proj_k_local = add_token_mixer(plan);
    add_collective(plan, "mixer_allreduce", out_proj_k_local);
    // (f) Optional Post-Attention Norm (Gemma pre_and_post) or mHC Post-Mix
    add_post_mix(plan, "post_attn_norm", "mhc_post_mixer_scatter");
    // (g) Engram Gate Fuse (zero stall because pdma_tx0 prefetched during L-1!)
    add_engram_fuse(plan);
    // (h) Pre-FFN Norm (+ mHC pre-collapse if mHC)
    add_pre_norm(plan, "mhc_pre_ffn_collapse", "pre_ffn_norm", !is_mhc);
    // (i) FFN: Width-Gated MoE OR Dense FFN, then (j) FFN Collective (ZERO ops when TP1!)
    const uint32_t ffn_down_k_local = add_ffn(plan);
    add_collective(plan, "ffn_allreduce", ffn_down_k_local);
    // The 1214 adds its replicated shared expert to the all-reduced FP32 routed sum (model.py MoE.forward).
    if (dsv41 && plan.is_moe) {
        plan.ops.push_back(dsv41_moe_node(static_cast<int32_t>(plan.logical_layer_id), "moe_combine_shared",
                                          "banz_dsv4_moe_combine_f32", moe_dims(spec, opts, rows, tp)));
    }
    // (k) Optional Post-FFN Norm or mHC Post-Mix
    add_post_mix(plan, "post_ffn_norm", "mhc_post_ffn_scatter");

    for (const auto& op : plan.ops) {
        plan.est_layer_us += op.est_us;
    }
    return plan;
}

// One DSpark commit stage (MtpCommit, the reference DraftAttention.commit over main_x): kv_a over main_x's FP8 grid
// copy (the fused qkv_a GEMM, its q columns unread), then the window KV row into the stage's ring
// (add_window_kv_ops). The first stage first makes main_x (add_commit_main_proj), which every stage reads.
LayerPlan LayerGraph::Compiler::compile_commit_layer(size_t slot_idx) {
    LayerPlan           plan = new_layer_plan(out_graph.selected_layer_ids_[slot_idx], slot_idx);
    const AttentionDims d    = attention_dims(spec.attention, tp);
    const uint64_t bytes = static_cast<uint64_t>(sram_tile_rows) * std::min(d.qkv_out_n, H * 2u) * sizeof(uint16_t);
    const SramSpan scratch{alloc_sram(bytes), bytes};
    const auto          L = static_cast<int32_t>(plan.logical_layer_id);
    if (slot_idx == 0u) add_commit_main_proj(plan, scratch);
    const MmeShapeKey kv_a{rows, H, d.qkv_out_n, dense_mme_dt, 0u, 1u};
    plan.ops.push_back(gemm_op(L, scratch, gemm_payload("mla_qkv_a_proj", kv_a), edma_active));
    add_window_kv_ops(plan, scratch);
    for (const auto& op : plan.ops) plan.est_layer_us += op.est_us;
    return plan;
}

// Stage 0's projection of the hidden tap (the reference DSpark.commit): the tap rows' FP8 block fake quant (main_proj
// is an FP8 linear), main_proj [rows, taps x hidden] x [taps x hidden, hidden] (its FP8 B expanded on chip per tile),
// then main_norm, whose FP8 grid copy every stage's kv_a reads.
void LayerGraph::Compiler::add_commit_main_proj(LayerPlan& plan, SramSpan scratch) {
    const auto        L   = static_cast<int32_t>(plan.logical_layer_id);
    const uint32_t    tap = H * banz::dsv41::mtp::kDefaultMtpTapCount;
    const MmeShapeKey proj{rows, tap, H, dense_mme_dt, 0u, 1u};
    plan.ops.push_back(act_quant_op(L, "mtp_tap_act_quant", tap, 1u, kFp8FakeQuantBlock, scratch));
    plan.ops.push_back(gemm_op(L, scratch, gemm_payload("mtp_main_proj", proj), edma_active));
    plan.ops.push_back(latent_norm_op(L, "mtp_main_norm", H, scratch));
}

LayerPlan LayerGraph::Compiler::new_layer_plan(uint32_t L, size_t slot_idx) const {
    LayerPlan plan{};
    plan.logical_layer_id = L;
    plan.active_slot_idx  = static_cast<uint32_t>(slot_idx);
    plan.is_attention     = spec.is_attention_layer(L);
    plan.is_sliding       = spec.is_sliding_layer(L);
    plan.is_sparse        = spec.is_sparse_layer(L);
    plan.is_recurrent     = spec.is_recurrent_layer(L);
    plan.is_moe           = spec.is_moe_layer(L);
    plan.is_engram_fuse   = spec.engram.enabled && spec.is_engram_layer(L) && !dsv41; // the 1214: add_dsv41_engram
    return plan;
}

void LayerGraph::Compiler::add_lead_prefetches(LayerPlan& plan, size_t slot_idx) {
    const int32_t layer_id = static_cast<int32_t>(plan.logical_layer_id);
    // (a) Schedule 5-EDMA HBM->SRAM double-buffer prefetch for next active layer
    if (edma_active && slot_idx + 1u < out_graph.selected_layer_ids_.size()) {
        plan.ops.push_back(make_edma_prefetch_node(layer_id, out_graph.selected_layer_ids_[slot_idx + 1u],
                                                   ping_pong.prefetch_bank()));
    }
    // (b) Schedule Engram pdma_tx0 prefetch during L-1 lead layer
    const auto it = engram_prefetches_at.find(layer_id);
    if (it == engram_prefetches_at.end() || it->second.empty()) return;
    plan.is_engram_prefetch_lead      = true;
    plan.engram_prefetch_target_layer = it->second.front();
    for (uint32_t tgt : it->second) {
        plan.ops.push_back(make_engram_prefetch_node(layer_id, tgt));
    }
}

void LayerGraph::Compiler::add_pre_norm(LayerPlan& plan, const char* mhc_name, const char* norm_name,
                                        bool fused_res) {
    if (is_mhc) plan.ops.push_back(mhc_collapse_op(plan.logical_layer_id, mhc_name));
    // The 1214 collapse already norms (banz_dsv4_hc_norm_q32_bf16 in mhc_collapse_op).
    if (!dsv41) plan.ops.push_back(residual_norm_op(plan.logical_layer_id, norm_name, fused_res));
}

void LayerGraph::Compiler::add_post_mix(LayerPlan& plan, const char* norm_name, const char* mhc_name) {
    if (has_post_norms()) plan.ops.push_back(post_norm_op(plan.logical_layer_id, norm_name));
    if (is_mhc) plan.ops.push_back(mhc_scatter_op(plan.logical_layer_id, mhc_name));
}

void LayerGraph::Compiler::add_collective(LayerPlan& plan, const std::string& tag, uint32_t gemm_k_local) {
    if (auto col = maybe_make_collective(static_cast<int32_t>(plan.logical_layer_id), tag, gemm_k_local)) {
        plan.ops.push_back(std::move(*col));
    }
}

// (d) Token Mixer (Recurrent KDA/GDN OR Attention MLA/DSA/GQA/Sliding/BlockDiffusion); returns the out-proj K.
uint32_t LayerGraph::Compiler::add_token_mixer(LayerPlan& plan) {
    if (plan.is_recurrent) return add_recurrent_mixer(plan);
    if (plan.is_attention) return add_attention_mixer(plan);
    return div_ceil_u32(H, tp);
}

uint32_t LayerGraph::Compiler::add_recurrent_mixer(LayerPlan& plan) {
    const uint32_t L = plan.logical_layer_id;
    const RecurrentDims d = recurrent_dims(spec.recurrent, tp);
    const uint64_t qkvz_scratch_bytes =
        static_cast<uint64_t>(sram_tile_rows) * std::min(d.qkv_dim_local, H * 2u) * sizeof(uint16_t);
    const SramSpan scratch{alloc_sram(qkvz_scratch_bytes), qkvz_scratch_bytes};

    for (const ProjectionDims& p : recurrent_projections(d)) {
        plan.ops.push_back(recurrent_gemm_op(L, scratch, p));
    }
    plan.ops.push_back(recurrent_update_op(L, d, scratch));
    // Out-proj MME GEMM
    plan.ops.push_back(residual_down_op(L, "recurrent_out_proj", d.v_dim_local, rmw_residual_ok()));
    return d.v_dim_local;
}

std::vector<ProjectionDims> LayerGraph::Compiler::recurrent_projections(const RecurrentDims& d) const {
    if (d.is_gdn) {
        // P0-13: Exact asymmetric GDN projections (e.g. Qwen4: qkv=8192, z=4096, a=32, b=32)
        return {{"recurrent_in_proj_qkv", H, d.qkv_dim_local, dense_mme_dt},
                {"recurrent_in_proj_z", H, d.v_dim_local, dense_mme_dt},
                {"recurrent_in_proj_a", H, d.v_heads_local, MmeDType::BF16},
                {"recurrent_in_proj_b", H, d.v_heads_local, MmeDType::BF16}};
    }
    if (d.is_kda) {
        // Exact KDA projections: q/k/v + b_proj + low-rank f_a/g_a (H->128) + f_b/g_b (128->nh_local*hd)
        constexpr uint32_t kKdaGateRank = 128u;
        return {{"recurrent_in_proj", H, d.qkv_dim_local, dense_mme_dt},
                {"recurrent_b_proj", H, d.v_heads_local, MmeDType::BF16},
                {"recurrent_f_a_proj", H, kKdaGateRank, MmeDType::BF16},
                {"recurrent_g_a_proj", H, kKdaGateRank, MmeDType::BF16},
                {"recurrent_f_b_proj", kKdaGateRank, d.v_dim_local, MmeDType::BF16},
                {"recurrent_g_b_proj", kKdaGateRank, d.v_dim_local, MmeDType::BF16}};
    }
    return {{"recurrent_in_proj", H, d.qkv_dim_local + d.v_dim_local, dense_mme_dt}};
}

LayerOpNode LayerGraph::Compiler::recurrent_gemm_op(uint32_t L, SramSpan scratch, const ProjectionDims& p) {
    OpMmeGemmPayload mp = gemm_payload(p.role, MmeShapeKey{rows, p.k, p.n, p.dt, 0u, 1u});
    if (p.dt == MmeDType::FP8_143) mp.aux_dequant_kernel = "fp8_dequant_bf16";
    const SramSpan span{scratch.offset,
                        std::min<uint64_t>(scratch.bytes, static_cast<uint64_t>(sram_tile_rows) * p.n * 2ull)};
    return gemm_op(static_cast<int32_t>(L), span, std::move(mp), edma_active);
}

// Causal Conv1d + KDA/GDN Recurrent Update with (1 + K) CoW slots.
LayerOpNode LayerGraph::Compiler::recurrent_update_op(uint32_t L, const RecurrentDims& d, SramSpan scratch) {
    const uint64_t state_bytes =
        static_cast<uint64_t>(d.v_heads_local) * d.k_hd * d.v_hd * 4ull * opts.max_concurrent_seqs;
    OpRecurrentPayload rp{};
    rp.conv_kernel         = "causal_conv1d_bf16";
    rp.recur_kernel        = d.is_gdn ? "gdn_recurrent" : "kda_recurrent";
    rp.prefill_kernel      = d.is_kda ? "kda_prefill_causal_bf16" : "";
    rp.kind                = spec.recurrent.kind;
    rp.num_heads_local     = d.v_heads_local;
    rp.num_key_heads_local = d.k_heads_local;
    rp.head_dim            = d.k_hd;
    rp.value_head_dim      = d.v_hd;
    rp.conv_kernel_size    = spec.recurrent.short_conv_kernel_size;
    rp.cow_slots           = cow_slots;
    return tpc_op(static_cast<int32_t>(L), LayerOpKind::OpRecurrent, "recurrent_" + spec.recurrent.kind,
                  SramSpan{scratch.offset, static_cast<uint64_t>(sram_tile_rows) * d.v_dim_local * 2ull},
                  TpcCost{state_bytes * 2ull, static_cast<double>(rows) * d.v_heads_local * d.k_hd * d.v_hd * 4.0,
                          4.0},
                  std::move(rp));
}

uint32_t LayerGraph::Compiler::add_attention_mixer(LayerPlan& plan) {
    const uint32_t L = plan.logical_layer_id;
    const AttentionDims d = attention_dims(spec.attention, tp);
    const uint64_t attn_scratch_bytes =
        static_cast<uint64_t>(sram_tile_rows) * std::min(d.qkv_out_n, H * 2u) * sizeof(uint16_t);
    const SramSpan scratch{alloc_sram(attn_scratch_bytes), attn_scratch_bytes};

    // QKV / Latent projection MME GEMM
    OpMmeGemmPayload qkv = gemm_payload(d.is_mla ? "mla_qkv_a_proj" : "attn_qkv_proj",
                                        MmeShapeKey{rows, H, d.qkv_out_n, dense_mme_dt, 0u, 1u});
    if (dense_mme_dt == MmeDType::FP8_143) qkv.aux_dequant_kernel = "fp8_dequant_bf16";
    plan.ops.push_back(gemm_op(static_cast<int32_t>(L), scratch, std::move(qkv), edma_active));

    const bool overlap_idx_ar = d.is_mla && dsv41 && spec.attention.latent_kv &&
                                opts.dsv41_indexer_on_card && spec.is_index_source_layer(L);
    if (overlap_idx_ar) {
        // Run latent norms before compressor/indexer so qkv_a dies immediately, then defer
        // mla_q_b_proj + mla_kv_rope/act_quant/kv_win_write between idx_score and idx_allreduce
        // so Direct-RoCE BF16 RDMA overlaps with compute0.
        plan.ops.push_back(latent_norm_op(static_cast<int32_t>(L), "mla_q_norm", spec.attention.q_lora_rank, scratch));
        plan.ops.push_back(latent_norm_op(static_cast<int32_t>(L), "mla_kv_norm", spec.attention.kv_lora_rank, scratch));
        add_compressed_kv_ops(plan, scratch);
        add_indexer_ops_split(plan, d, scratch);
    } else {
        if (d.is_mla) {
            add_mla_latent_ops(plan, d, scratch);
        } else if (spec.norm.qk_norm) {
            plan.ops.push_back(qk_norm_op(L, d, scratch));
        }
        add_compressed_kv_ops(plan, scratch);
        add_indexer_ops(plan, scratch);
    }
    // Attention Kernel Chain (RoPE + Sparse Indexer/TopK + INT4 KV + MLA/DSA Decode + Finalize + output gate)
    plan.ops.push_back(attention_op(plan, d, scratch));
    // rope.output_inverse (model.py:782): o's rope dims rotated back with the query's rotation before the projection.
    if (spec.attention.rope.output_inverse) {
        plan.ops.push_back(rope_op(plan, "attn_o_rope_inverse", d.nq_local, d.v_hd, true, scratch));
    }
    return add_attention_output(plan, d, scratch);
}

// O projection into the residual: one MME GEMM, or the grouped low-rank path: the FP8 block fake quant of o as its own
// node (o_act_quant), wo_a as a BF16 BGEMM over this rank's head groups (block-diagonal, each group projects only its
// own heads), then the wo_b row GEMM. Returns the K of the GEMM that feeds the all-reduce.
uint32_t LayerGraph::Compiler::add_attention_output(LayerPlan& plan, const AttentionDims& d, SramSpan scratch) {
    const uint32_t L = plan.logical_layer_id;
    const bool rmw = rmw_residual_ok() && !has_post_norms();
    const AttentionSpec& a = spec.attention;
    if (a.o_lora_rank == 0u) {
        plan.ops.push_back(residual_down_op(L, "attn_o_proj", d.nq_local * d.v_hd, rmw));
        return d.nq_local * d.v_hd;
    }
    const uint32_t groups_local = std::max(1u, a.o_groups / tp);
    const uint32_t group_k      = a.num_attention_heads / std::max(1u, a.o_groups) * d.v_hd;
    if (!a.o_act_quant.dtype.empty()) {
        plan.ops.push_back(act_quant_op(static_cast<int32_t>(L), "attn_o_act_quant", group_k, groups_local,
                                        a.o_act_quant.block_size, scratch));
    }
    MmeShapeKey wo_a{rows, group_k, a.o_lora_rank, MmeDType::BF16, 0u, 1u, MmeDType::BF16, groups_local};
    // attn_o is [rows, groups_local, group_k] and attn_oa is [rows, groups_local, o_lora_rank] (token-outer).
    wo_a.batch_interleaved = (groups_local > 1u && rows > 1u);
    plan.ops.push_back(gemm_op(static_cast<int32_t>(L), scratch, gemm_payload("attn_o_a_proj", wo_a), edma_active));
    if (dsv41) { // wo_b is an FP8 linear in model.py: its input on the per-32 FP8 grid
        plan.ops.push_back(act_quant_op(static_cast<int32_t>(L), "attn_oa_act_quant", groups_local * a.o_lora_rank, 1u,
                                        kFp8FakeQuantBlock, scratch));
    }
    plan.ops.push_back(residual_down_op(L, "attn_o_b_proj", groups_local * a.o_lora_rank, rmw));
    return groups_local * a.o_lora_rank;
}

// The Q/KV latent norms, then the Q_b projection. latent_kv norms q and the KV row apart and readies the row for the
// cache (add_latent_kv_ops); classic MLA keeps one norm node over the whole latent projection.
void LayerGraph::Compiler::add_mla_latent_ops(LayerPlan& plan, const AttentionDims& d, SramSpan scratch) {
    const int32_t layer_id = static_cast<int32_t>(plan.logical_layer_id);
    if (spec.attention.latent_kv) {
        add_latent_kv_ops(plan, scratch);
    } else {
        plan.ops.push_back(latent_norm_op(layer_id, "mla_latent_norm", d.qkv_out_n, scratch));
    }
    OpMmeGemmPayload qb = gemm_payload(
        "mla_q_b_proj", MmeShapeKey{rows, spec.attention.q_lora_rank, d.nq_local * d.hd, dense_mme_dt, 0u, 1u});
    plan.ops.push_back(gemm_op(layer_id, scratch, std::move(qb), edma_active));
}

LayerOpNode LayerGraph::Compiler::latent_norm_op(int32_t L, const char* name, uint32_t width, SramSpan scratch) {
    OpNormPayload np = rms_payload(rows, width);
    if (dsv41) np.kernel_name = "banz_dsv4_hc_norm_q32_bf16"; // model.py RMSNorm: one rounding, FP8 grid copy
    return tpc_op(L, LayerOpKind::OpNorm, name, scratch,
                  TpcCost{static_cast<uint64_t>(rows) * width * 4ull, static_cast<double>(rows) * width * 4.0, 0.5},
                  std::move(np));
}

// latent_kv (model.py Attention :641-645, _window_kv :704-719): q_norm over the q latent and kv_norm over the KV row
// as their own norms, then the row's RoPE on its last qk_rope_head_dim and its FP8 block fake quant; DeepSeek V4.1
// then writes the row into its window ring (kv_win_write) before the attention reads it.
void LayerGraph::Compiler::add_latent_kv_ops(LayerPlan& plan, SramSpan scratch) {
    plan.ops.push_back(latent_norm_op(static_cast<int32_t>(plan.logical_layer_id), "mla_q_norm",
                                      spec.attention.q_lora_rank, scratch));
    add_window_kv_ops(plan, scratch);
}

// The window KV row of latent_kv: kv_norm over the latent's KV columns, its RoPE and FP8 block fake quant, then
// (DeepSeek V4.1) its window ring write.
void LayerGraph::Compiler::add_window_kv_ops(LayerPlan& plan, SramSpan scratch) {
    const AttentionSpec& a = spec.attention;
    const int32_t        L = static_cast<int32_t>(plan.logical_layer_id);
    plan.ops.push_back(latent_norm_op(L, "mla_kv_norm", a.kv_lora_rank, scratch));
    if (a.rope.enabled && a.qk_rope_head_dim > 0u) {
        plan.ops.push_back(rope_op(plan, "mla_kv_rope", 1u, a.kv_lora_rank, false, scratch));
    }
    if (!a.kv_act_quant.dtype.empty()) {
        plan.ops.push_back(act_quant_op(L, "mla_kv_act_quant", a.kv_lora_rank, 1u, a.kv_act_quant.block_size, scratch));
    }
    if (dsv41) plan.ops.push_back(kv_write_op(L, "kv_win_write", 0u, 1u, scratch));
}

// DeepSeek V4.1 kv source layers (model.py Attention._compress_kv :740-762): the compressor's latent row, roped on its
// last qk_rope_head_dim at its group's first position (csa_positions) with this layer's compressed table, FP4 fake
// quantized in blocks of 16 with E4M3 scales, then written as its compressed row once its group completes
// (csa_kv_write, model.py:762).
void LayerGraph::Compiler::add_compressed_kv_ops(LayerPlan& plan, SramSpan scratch) {
    if (!dsv41 || !spec.is_kv_source_layer(plan.logical_layer_id)) return;
    const uint32_t width = spec.attention.kv_lora_rank;
    const auto     L     = static_cast<int32_t>(plan.logical_layer_id);
    add_compressor(plan, width, scratch);
    add_index_key_ops(plan, scratch); // reads csa_lat before csa_kv_rope rewrites it (model.py Indexer.forward :530)
    plan.ops.push_back(rope_op(plan, "csa_kv_rope", 1u, width, false, scratch));
    plan.ops.push_back(
        act_quant_op(L, "csa_kv_fp4", width, 1u, kDsv4CompressedKvBlock, scratch, kDsv4Fp4FakeQuantKernel));
    plan.ops.push_back(kv_write_op(L, "csa_kv_write", 1u, spec.compress_ratio(plan.logical_layer_id), scratch));
}

// FP4 E2M1 fake quant block of the indexer's q and keys (E8M0 scales per 32 values, model.py:546, :553).
constexpr uint32_t kDsv41IdxFp4Block = 32u;

// model.py Indexer.forward :537-547 on an index source that owns its keys (a kv source): each completed group's index
// key from the compressor's RoPE free latent: wk (BF16), k_norm, RoPE at the group's first position (csa_positions)
// with the compressed table, the FP4 fake quant, then the write into the layer's index key rows (as csa_kv_write).
void LayerGraph::Compiler::add_index_key_ops(LayerPlan& plan, SramSpan scratch) {
    if (!opts.dsv41_indexer_on_card || !spec.is_index_source_layer(plan.logical_layer_id)) return;
    const auto        L  = static_cast<int32_t>(plan.logical_layer_id);
    const uint32_t    hd = spec.attention.sparse_indexer.head_dim;
    const MmeShapeKey wk{rows, spec.attention.kv_lora_rank, hd, MmeDType::BF16, 0u, 1u};
    plan.ops.push_back(gemm_op(L, SramSpan{}, gemm_payload("idx_wk", wk), false));
    plan.ops.push_back(latent_norm_op(L, "idx_k_norm", hd, scratch));
    plan.ops.push_back(rope_op(plan, "idx_k_rope", 1u, hd, false, scratch));
    plan.ops.push_back(act_quant_op(L, "idx_k_fp4", hd, 1u, kDsv41IdxFp4Block, scratch, kDsv4Fp4FakeQuantKernel));
    plan.ops.push_back(kv_write_op(L, "idx_k_write", 1u, spec.compress_ratio(plan.logical_layer_id), scratch, hd));
}

// The indexer launches' shared facts at layer L: this rank's heads, the read ratio, candidates past the candidate
// source, the window ring's list entries, and S, the score slots a row needs at the compiled context (its reach
// (context_len / ratio) compressed rows, or the 8-row blocks of at most the candidate count), on the 128 slot grid.
OpIndexerPayload LayerGraph::Compiler::indexer_payload(uint32_t L) const {
    const SparseIndexerSpec& si = spec.attention.sparse_indexer;
    OpIndexerPayload         ip{};
    ip.heads_local       = std::max(1u, si.num_heads / std::max(1u, tp));
    ip.head_dim          = si.head_dim;
    ip.ratio             = std::max(1u, spec.compress_ratio(L));
    ip.use_cand          = spec.uses_candidates(L) ? 1u : 0u;
    ip.cand              = si.candidate_topk_blocks;
    ip.topk              = si.topk_tokens;
    ip.entry0            = spec.attention.sliding_window_size;
    ip.voff              = spec.attention.sliding_window_size;
    ip.w_scale           = static_cast<float>(1.0 / std::sqrt(static_cast<double>(si.head_dim) * si.num_heads));
    const uint32_t reach = opts.context_len / ip.ratio;
    const uint32_t block = std::max(1u, si.candidate_block_size);
    const uint32_t n     = ip.use_cand ? block * std::min(div_ceil_u32(reach, block), ip.cand) : reach;
    ip.slots             = div_ceil_u32(std::max(1u, n), 128u) * 128u;
    return ip;
}

// One indexer launch: K1 reads each slot's 128-value key and writes a BF16 score; K2 and K3 walk the slots.
LayerOpNode LayerGraph::Compiler::indexer_op(int32_t L, const char* name, const char* kernel, OpIndexerPayload ip,
                                             SramSpan scratch) {
    ip.kernel_name       = kernel;
    const bool     score = ip.kernel_name == kDsv41IdxScoreKernel;
    const uint64_t slots = static_cast<uint64_t>(rows) * ip.slots;
    const uint64_t bytes = score ? slots * (ip.head_dim + 2ull) * 2ull : slots * 4ull;
    const double   flops = static_cast<double>(slots) * (score ? 2.0 * ip.heads_local * ip.head_dim : 9.0);
    return tpc_op(L, LayerOpKind::OpIndexer, name, scratch, TpcCost{bytes, flops, 0.5}, std::move(ip));
}

// K2 then K3 of one selection: the candidate blocks (mode 1, the source's kept 8-row blocks) or the top-k list (mode
// 0, the mode 3 list's entries from the window ring's width on).
void LayerGraph::Compiler::add_indexer_select(LayerPlan& plan, const OpIndexerPayload& base, bool candidates,
                                              SramSpan scratch) {
    const auto       L  = static_cast<int32_t>(plan.logical_layer_id);
    OpIndexerPayload ip = base;
    ip.mode             = candidates ? 1u : 0u;
    ip.topk             = candidates ? base.cand : base.topk;
    ip.entry0           = candidates ? 0u : base.entry0;
    plan.ops.push_back(indexer_op(L, candidates ? "idx_cand_select" : "idx_select", kDsv41IdxSelectKernel, ip, scratch));
    plan.ops.push_back(indexer_op(L, candidates ? "idx_cand_emit" : "idx_emit", kDsv41IdxEmitKernel, ip, scratch));
}

// model.py Indexer.forward :549-581 on an index source, decode rows: q = wq_b(qr) on the q latent's FP8 grid copy,
// RoPE over its heads at the step positions (compressed table) and the FP4 fake quant; w = weights_proj(x) on the BF16
// attention input; K1's per rank scores and their BF16 rank order all-reduce; on the candidate source K2 and K3 in
// mode 1 first; then K2 and K3 in mode 0 write the list this layer and its readers attend (list_source_of).
void LayerGraph::Compiler::add_indexer_ops(LayerPlan& plan, SramSpan scratch) {
    if (!dsv41 || !opts.dsv41_indexer_on_card || !spec.is_index_source_layer(plan.logical_layer_id)) return;
    const auto             L  = static_cast<int32_t>(plan.logical_layer_id);
    const OpIndexerPayload ip = indexer_payload(plan.logical_layer_id);
    const MmeShapeKey qb{rows, spec.attention.q_lora_rank, ip.heads_local * ip.head_dim, dense_mme_dt, 0u, 1u};
    plan.ops.push_back(gemm_op(L, SramSpan{}, gemm_payload("idx_wq_b", qb), false));
    plan.ops.push_back(rope_op(plan, "idx_q_rope", ip.heads_local, ip.head_dim, false, scratch));
    plan.ops.push_back(
        act_quant_op(L, "idx_q_fp4", ip.head_dim, ip.heads_local, kDsv41IdxFp4Block, scratch, kDsv4Fp4FakeQuantKernel));
    const MmeShapeKey wp{rows, H, ip.heads_local, MmeDType::BF16, 0u, 1u};
    plan.ops.push_back(gemm_op(L, SramSpan{}, gemm_payload("idx_wproj", wp), false));
    plan.ops.push_back(indexer_op(L, "idx_score", kDsv41IdxScoreKernel, ip, scratch));
    add_collective(plan, "idx_allreduce", ip.heads_local * ip.head_dim);
    if (L == spec.attention.sparse_indexer.candidate_source_layer) add_indexer_select(plan, ip, true, scratch);
    add_indexer_select(plan, ip, false, scratch);
}

void LayerGraph::Compiler::add_indexer_ops_split(LayerPlan& plan, const AttentionDims& d, SramSpan scratch) {
    const auto             L  = static_cast<int32_t>(plan.logical_layer_id);
    const OpIndexerPayload ip = indexer_payload(plan.logical_layer_id);
    const MmeShapeKey qb_idx{rows, spec.attention.q_lora_rank, ip.heads_local * ip.head_dim, dense_mme_dt, 0u, 1u};
    plan.ops.push_back(gemm_op(L, SramSpan{}, gemm_payload("idx_wq_b", qb_idx), false));
    plan.ops.push_back(rope_op(plan, "idx_q_rope", ip.heads_local, ip.head_dim, false, scratch));
    plan.ops.push_back(
        act_quant_op(L, "idx_q_fp4", ip.head_dim, ip.heads_local, kDsv41IdxFp4Block, scratch, kDsv4Fp4FakeQuantKernel));
    const MmeShapeKey wp{rows, H, ip.heads_local, MmeDType::BF16, 0u, 1u};
    plan.ops.push_back(gemm_op(L, SramSpan{}, gemm_payload("idx_wproj", wp), false));
    plan.ops.push_back(indexer_op(L, "idx_score", kDsv41IdxScoreKernel, ip, scratch));
    // Independent compute0 work placed between idx_score and idx_allreduce for async BF16 RDMA overlap:
    OpMmeGemmPayload qb = gemm_payload(
        "mla_q_b_proj", MmeShapeKey{rows, spec.attention.q_lora_rank, d.nq_local * d.hd, dense_mme_dt, 0u, 1u});
    plan.ops.push_back(gemm_op(L, scratch, std::move(qb), edma_active));
    const AttentionSpec& a = spec.attention;
    if (a.rope.enabled && a.qk_rope_head_dim > 0u) {
        plan.ops.push_back(rope_op(plan, "mla_kv_rope", 1u, a.kv_lora_rank, false, scratch));
    }
    if (!a.kv_act_quant.dtype.empty()) {
        plan.ops.push_back(act_quant_op(L, "mla_kv_act_quant", a.kv_lora_rank, 1u, a.kv_act_quant.block_size, scratch));
    }
    plan.ops.push_back(kv_write_op(L, "kv_win_write", 0u, 1u, scratch));
    add_collective(plan, "idx_allreduce", ip.heads_local * ip.head_dim);
    if (L == spec.attention.sparse_indexer.candidate_source_layer) add_indexer_select(plan, ip, true, scratch);
    add_indexer_select(plan, ip, false, scratch);
}

// model.py Compressor.forward :458-485 over the attention input rows: ratio 1 is one BF16 projection (csa_wkv_r1, the
// checkpoint's dtype); above 1, wkv and wgate with FP32 out (BF16 operands give FP32 Linear's exact products) and the
// pool over each completed group. Then the latent's RMSNorm (model.py:485).
void LayerGraph::Compiler::add_compressor(LayerPlan& plan, uint32_t width, SramSpan scratch) {
    const auto     L     = static_cast<int32_t>(plan.logical_layer_id);
    const uint32_t ratio = spec.compress_ratio(plan.logical_layer_id);
    const auto     gemm  = [&](const char* role, MmeDType out) {
        const MmeShapeKey s{rows, H, width, MmeDType::BF16, 0u, 1u, out, 1u};
        plan.ops.push_back(gemm_op(L, SramSpan{}, gemm_payload(role, s), false));
    };
    if (ratio == 1u) {
        gemm("csa_wkv_r1", MmeDType::BF16);
    } else {
        gemm("csa_wkv", MmeDType::FP32);
        gemm("csa_wgate", MmeDType::FP32);
        plan.ops.push_back(compressor_pool_op(L, width, ratio, scratch));
    }
    plan.ops.push_back(latent_norm_op(L, "csa_norm", width, scratch));
}

// The pool launch (banz_dsv41_csa_pool_f32): each row reads its kv and score rows and writes its slot's two tail rows;
// a row completing its group reads ratio rows of each and writes its BF16 latent row.
LayerOpNode LayerGraph::Compiler::compressor_pool_op(int32_t L, uint32_t width, uint32_t ratio, SramSpan scratch) {
    OpCompressorPayload cp{};
    cp.width              = width;
    cp.ratio              = ratio;
    const uint64_t values = static_cast<uint64_t>(rows) * width;
    return tpc_op(L, LayerOpKind::OpCompressor, "csa_pool", scratch,
                  TpcCost{values * 4ull * (4ull + 2ull * ratio), static_cast<double>(values) * ratio * 6.0, 0.5},
                  std::move(cp));
}

// The KV write launch (banz_dsv41_kv_write_bf16) of the layer's latent rows: mode 0 into the window ring, mode 1 the
// rows completing a group of `ratio` into their compressed rows. Pure data movement: each BF16 value read and written
// at most once.
LayerOpNode LayerGraph::Compiler::kv_write_op(int32_t L, const char* name, uint32_t mode, uint32_t ratio,
                                              SramSpan scratch, uint32_t width) {
    OpKvWritePayload kp{};
    kp.width              = width > 0u ? width : spec.attention.kv_lora_rank;
    kp.mode               = mode;
    kp.ratio              = ratio;
    kp.window             = spec.attention.sliding_window_size;
    const uint64_t values = static_cast<uint64_t>(rows) * kp.width;
    return tpc_op(L, LayerOpKind::OpKvWrite, name, scratch, TpcCost{values * 4ull, 0.0, 0.5}, std::move(kp));
}

// RoPE of `heads` head rows of `head_dim` values on their last qk_rope_head_dim with this layer's table. Each row is
// read and written whole (rope_tail_bf16 also copies the unrotated part).
LayerOpNode LayerGraph::Compiler::rope_op(const LayerPlan& plan, const char* name, uint32_t heads, uint32_t head_dim,
                                          bool inverse, SramSpan scratch) {
    OpRopePayload rp{};
    rp.heads_local = heads;
    rp.head_dim    = head_dim;
    rp.rope_dim    = spec.attention.qk_rope_head_dim;
    rp.inverse     = inverse;
    rp.table       = rope_table_key(spec.attention.rope, plan.is_sparse);
    const uint64_t values = static_cast<uint64_t>(rows) * heads * head_dim;
    const double   flops  = static_cast<double>(rows) * heads * rp.rope_dim * 3.0;
    return tpc_op(static_cast<int32_t>(plan.logical_layer_id), LayerOpKind::OpRope, name, scratch,
                  TpcCost{values * 4ull, flops, 0.5}, std::move(rp));
}

// Block fake quant (FP8 unless `kernel` names another, such as the FP4 one) of `rows_per_token` rows of `width` values
// per token, in place (each value read and written).
LayerOpNode LayerGraph::Compiler::act_quant_op(int32_t L, const char* name, uint32_t width, uint32_t rows_per_token,
                                               uint32_t block, SramSpan scratch, const char* kernel) {
    OpActQuantPayload qp{};
    qp.kernel_name    = kernel;
    qp.width          = width;
    qp.rows_per_token = rows_per_token;
    qp.block          = block;
    const uint64_t values = static_cast<uint64_t>(rows) * width * rows_per_token;
    return tpc_op(L, LayerOpKind::OpActQuant, name, scratch,
                  TpcCost{values * 4ull, static_cast<double>(values) * 4.0, 0.5}, std::move(qp));
}

LayerOpNode LayerGraph::Compiler::qk_norm_op(uint32_t L, const AttentionDims& d, SramSpan scratch) {
    OpNormPayload np = rms_payload(rows, d.hd);
    np.is_qk_norm    = true;
    return tpc_op(static_cast<int32_t>(L), LayerOpKind::OpNorm, "attn_qk_norm", scratch,
                  TpcCost{static_cast<uint64_t>(rows) * (d.nq_local + d.nk_local) * d.hd * 4ull,
                          static_cast<double>(rows) * (d.nq_local + d.nk_local) * d.hd * 4.0, 0.5},
                  std::move(np));
}

OpAttentionPayload LayerGraph::Compiler::attention_payload(const LayerPlan& plan, const AttentionDims& d) const {
    const SparseIndexerSpec& si = spec.attention.sparse_indexer;
    OpAttentionPayload ap{};
    ap.is_mla               = d.is_mla;
    ap.has_rope             = spec.attention.rope.enabled;
    ap.has_sparse_indexer   = plan.is_sparse && si.enabled;
    ap.use_int4_kv          = use_int4_kv;
    ap.tp8_lane_or_enforced = (tp == 8u) && spec.kv_cache.tp8_lane_or_ownership;
    ap.num_q_heads_local    = d.nq_local;
    ap.num_kv_heads_local   = d.nk_local;
    ap.head_dim             = d.hd;
    ap.sliding_window       = plan.is_sliding ? spec.attention.sliding_window_size : 0u;
    ap.block_diffusion_size = is_block_diff ? spec.decode_loop.block_diffusion.block_size : 0u;
    ap.mask_mode            = attention_mask_mode(is_block_diff, plan.is_sliding, ap.has_sparse_indexer);
    if (ap.has_sparse_indexer) {
        ap.sparse_topk = si.topk_tokens > 0u ? si.topk_tokens : (si.topk_blocks * si.block_size);
    }
    // model.py Attention.forward: every layer runs sparse_attn over a list, kv = [window ring | compressed rows] and
    // topk_idxs = [ring list | indexer top-k + ring]; a window layer (no compressor) lists its ring alone
    // (get_window_topk_idxs), so it is DSA mode 3 too, its window in the list and never in sliding_window.
    ap.list_from_model = dsv41 && (ap.has_sparse_indexer || plan.is_sliding);
    ap.list_window     = ap.list_from_model ? spec.attention.sliding_window_size : 0u;
    if (ap.list_from_model) {
        ap.mask_mode      = AttentionMaskMode::DSASparse;
        ap.sliding_window = 0u;
    }
    ap.sparse_topk += ap.list_window;
    // A DSpark draft block attends its window ring rows and every draft row (bidirectional): one list entry a row more.
    if (dspark == DsparkGraph::MtpDraft) ap.sparse_topk += banz::dsv41::mtp::kDefaultMtpBlockSize;
    ap.emit_unnormalized = opts.tune.split_kv_enabled;
    if (spec.attention.attention_output_gate && iequals_ascii(spec.attention.output_gate_type, "sigmoid")) {
        ap.has_output_gate  = true;
        ap.output_gate_type = "sigmoid";
    }
    ap.has_attn_sink = spec.attention.attn_sink;
    ap.latent_kv     = spec.attention.latent_kv;
    ap.kv_row_elems  = kv_elems_per_token(d, spec.attention);
    ap.rope_table    = rope_table_key(spec.attention.rope, plan.is_sparse);
    ap.kernels       = attention_kernels(ap);
    return ap;
}

LayerOpNode LayerGraph::Compiler::attention_op(const LayerPlan& plan, const AttentionDims& d, SramSpan scratch) {
    OpAttentionPayload ap = attention_payload(plan, d);
    uint32_t eff_kv_tokens = opts.context_len;
    if (ap.sliding_window > 0u) eff_kv_tokens = std::min(eff_kv_tokens, ap.sliding_window);
    if (ap.sparse_topk > 0u)    eff_kv_tokens = std::min(eff_kv_tokens, ap.sparse_topk);

    const double kv_bpp = kv_bytes_per_elem(spec.kv_cache.dtype);
    const double kv_dim = static_cast<double>(ap.kv_row_elems);
    const uint64_t kv_read_bytes = static_cast<uint64_t>(
        static_cast<double>(opts.max_concurrent_seqs) * eff_kv_tokens * kv_dim * kv_bpp);
    const char* name = is_block_diff ? (plan.is_sliding ? "attn_sliding_blockdiff" : "attn_block_diffusion")
                                     : (ap.has_sparse_indexer ? "attn_mla_dsa_sparse" : "attn_causal_paged");
    return tpc_op(static_cast<int32_t>(plan.logical_layer_id), LayerOpKind::OpAttention, name, scratch,
                  TpcCost{kv_read_bytes + act_hidden_bytes * 2ull,
                          4.0 * static_cast<double>(rows) * eff_kv_tokens * d.nq_local * d.hd, 2.5},
                  std::move(ap));
}

// (g) Engram Gate Fuse; a fuse whose pdma_tx0 prefetch did not run ahead pays a synchronous PCIe stall.
void LayerGraph::Compiler::add_engram_fuse(LayerPlan& plan) {
    if (!plan.is_engram_fuse) return;
    const uint32_t L = plan.logical_layer_id;
    const auto src_it = engram_scheduled_source.find(L);
    const bool prefetched_ahead = (src_it != engram_scheduled_source.end());
    const int32_t sched_src = prefetched_ahead ? src_it->second : static_cast<int32_t>(L);
    const uint64_t xfer = engram_transfer_bytes();
    // If prefetched during L-1, zero PCIe stall; otherwise add synchronous PCIe penalty
    const double pcie_stall_us =
        prefetched_ahead ? 0.0 : (1.5 + (static_cast<double>(xfer) / (22.0 * 1e9)) * 1e6);
    LayerOpNode fuse = tpc_op(static_cast<int32_t>(L), LayerOpKind::OpEngramPrefetchAndFuse,
                              "engram_gate_fuse_L" + std::to_string(L), SramSpan{sram_cur_va, sram_act_bytes},
                              TpcCost{act_hidden_bytes * 2ull + xfer, static_cast<double>(rows) * H * 6.0, 1.0},
                              engram_payload(EngramPhase::GateFuse, L, sched_src, prefetched_ahead));
    fuse.est_us += pcie_stall_us;
    plan.ops.push_back(std::move(fuse));
}

// (i) FFN: Width-Gated MoE OR Dense FFN; returns the down-proj K for the FFN collective.
uint32_t LayerGraph::Compiler::add_ffn(LayerPlan& plan) {
    if (plan.is_moe && spec.ffn.moe.enabled) return dsv41 ? add_dsv41_moe(plan) : add_moe_ffn(plan);
    return add_dense_ffn(plan);
}

// Dense FFN (Gate+Up -> SwiGLU/GeGLU -> Down).
uint32_t LayerGraph::Compiler::add_dense_ffn(LayerPlan& plan) {
    const uint32_t L = plan.logical_layer_id;
    const uint32_t inter_local = std::max(128u, div_ceil_u32(spec.ffn.dense_intermediate_size, tp));
    const uint64_t ffn_scratch_bytes =
        static_cast<uint64_t>(sram_tile_rows) * std::min(inter_local, H * 2u) * sizeof(uint16_t);
    const SramSpan scratch{alloc_sram(ffn_scratch_bytes), ffn_scratch_bytes};

    OpMmeGemmPayload upp =
        gemm_payload("ffn_dense_gate_up", MmeShapeKey{rows, H, inter_local * 2u, dense_mme_dt, 0u, 1u});
    upp.post_act_kernel = "swiglu_bf16";
    if (dense_mme_dt == MmeDType::FP8_143) upp.aux_dequant_kernel = "fp8_dequant_bf16";
    plan.ops.push_back(gemm_op(static_cast<int32_t>(L), scratch, std::move(upp), edma_active));

    plan.ops.push_back(residual_down_op(L, "ffn_dense_down", inter_local, rmw_residual_ok() && !has_post_norms()));
    return inter_local;
}

uint32_t LayerGraph::Compiler::add_moe_ffn(LayerPlan& plan) {
    const uint32_t L = plan.logical_layer_id;
    const MoeDims d = moe_dims(spec, opts, rows, tp);
    const uint64_t moe_scratch_bytes =
        static_cast<uint64_t>(sram_tile_rows) * std::min(d.moe_inter_local * 2u, H) * sizeof(uint16_t);
    const SramSpan scratch{alloc_sram(moe_scratch_bytes), moe_scratch_bytes};

    OpMoeDispatchPayload mp = moe_dispatch_payload(d);
    set_moe_expert_kernel(mp, d, scratch.offset, L);
    const MmeDType moe_mme_dt =
        starts_with(spec.ffn.moe.expert_weight_dtype, "F8_") ? MmeDType::FP8_143 : MmeDType::BF16;
    const uint32_t avg_rows_per_expert = std::max(1u, div_ceil_u32(rows * mp.top_k, std::max(1u, d.n_local_e)));
    mp.gate_up_shape = MmeShapeKey{avg_rows_per_expert, H, d.moe_inter_local * 2u, moe_mme_dt, 0u, 1u};
    mp.down_shape    = MmeShapeKey{avg_rows_per_expert, d.moe_inter_local, H, moe_mme_dt, 0u, 1u};
    if (d.use_mme_path) {
        record_mme_shape(mp.gate_up_shape);
        record_mme_shape(mp.down_shape);
    }

    const MoeCost cost = moe_cost(d, mp.top_k, moe_mme_dt);
    LayerOpNode moe = new_op(static_cast<int32_t>(L), LayerOpKind::OpMoeDispatch,
                             d.use_mme_path ? "moe_arc_sram_mme" : "moe_tpc_streaming_gemv",
                             d.use_mme_path ? "MME" : "TPC", scratch);
    moe.hbm_bytes = static_cast<uint64_t>(cost.active_weight_bytes);
    moe.flops     = cost.flops;
    moe.est_us    = cost.us;
    moe.payload   = std::move(mp);
    plan.ops.push_back(std::move(moe));

    // Shared expert (if any)
    if (spec.ffn.moe.n_shared_experts > 0u) add_moe_shared_experts(plan, scratch);
    return d.moe_inter_local;
}

OpMoeDispatchPayload LayerGraph::Compiler::moe_dispatch_payload(const MoeDims& d) const {
    OpMoeDispatchPayload mp{};
    mp.router_kernel                  = "moe_router_topk_bf16";
    mp.act_kernel                     = "swiglu_bf16";
    mp.exec_path                      = d.use_mme_path ? MoeExecutionPath::RollingRmwSramMme
                                                       : MoeExecutionPath::TpcStreamingGemv;
    mp.n_routed_experts               = spec.ffn.moe.n_routed_experts;
    mp.n_local_experts                = d.n_local_e;
    mp.top_k                          = spec.ffn.moe.num_experts_per_tok;
    mp.moe_inter_local                = d.moe_inter_local;
    mp.rows                           = rows;
    mp.width_gate_threshold           = d.width_gate;
    mp.use_arc_conditional_activation = true;
    mp.arc_ecb_chunks_256             = moe_arc_ecb_chunks(d.n_local_e);
    mp.use_mme_rmw_accum              = opts.tune.enable_mme_rmw_residual;
    mp.rmw_user_data                  = opts.tune.enable_mme_rmw_residual ? kGaudi2MmeUserDataRmwBf16Add : 0u;
    mp.l0cd_weights                   = opts.tune.l0cd_streaming_weights;
    return mp;
}

// Expert weight unpack or dequant kernel for the expert dtype (FP4, INT4 or FP8).
void LayerGraph::Compiler::set_moe_expert_kernel(OpMoeDispatchPayload& mp, const MoeDims& d,
                                                 uint64_t moe_scratch_va, uint32_t L) {
    const std::string& dt = spec.ffn.moe.expert_weight_dtype;
    if (dt == "FP4_E2M1" || dt == "MXFP4" || dt == "NVFP4") {
        mp.unpack_or_dequant_kernel = "banz_mxfp4_weight_unpack_sram";
    } else if (starts_with(dt, "INT4")) {
        mp.unpack_or_dequant_kernel = "banz_int4_weight_unpack_sram";
        verify_int4_unpack_plan(d, moe_scratch_va, L);
    } else if (starts_with(dt, "F8_") || starts_with(dt, "FP8")) {
        mp.unpack_or_dequant_kernel = "fp8_dequant_bf16";
    }
}

// Verify real INT4 SRAM unpack plan against silicon_turbo (#8).
void LayerGraph::Compiler::verify_int4_unpack_plan(const MoeDims& d, uint64_t moe_scratch_va, uint32_t L) {
    Int4WeightUnpackSramParams up{};
    up.hbm_packed_w_va  = 0x0000002000000000ULL;
    up.hbm_scales_va    = 0x0000002100000000ULL;
    up.sram_out_bf16_va = edma_active ? ping_pong.active_compute_addr() : moe_scratch_va;
    up.k_dim            = (H >= 256u) ? (H & ~255u) : 256u;
    up.n_dim            = std::min<uint32_t>(d.moe_inter_local, 1024u);
    up.group_size       = 128u;
    Int4WeightUnpackPlan up_plan{};
    if (!build_int4_weight_unpack_sram_plan(up, up_plan)) {
        rep.errors.push_back("Failed to build INT4 weight unpack SRAM plan on layer " + std::to_string(L));
    }
}

MoeCost LayerGraph::Compiler::moe_cost(const MoeDims& d, uint32_t top_k, MmeDType moe_mme_dt) const {
    // Expected active distinct experts via occupancy formula: E * (1 - ((E-1)/E)^(rows*top_k))
    const double E_d = static_cast<double>(std::max(1u, d.n_local_e));
    const double expected_active =
        E_d * (1.0 - std::pow(1.0 - 1.0 / E_d, static_cast<double>(rows * top_k)));
    const double e_bpp = weight_bytes_per_param(spec.ffn.moe.expert_weight_dtype);
    MoeCost c{};
    c.active_weight_bytes =
        expected_active * 3.0 * static_cast<double>(H) * static_cast<double>(d.moe_inter_local) * e_bpp;
    c.flops = 2.0 * static_cast<double>(rows * top_k) * 3.0 * static_cast<double>(H) *
              static_cast<double>(d.moe_inter_local);

    const Gaudi2RooflineHw hw{};
    if (d.use_mme_path) {
        const double bw = hw.hbm_bw_gbps * (opts.tune.l0cd_streaming_weights ? hw.hbm_l0cd_gain : 1.0);
        const double peak_tf = (moe_mme_dt == MmeDType::FP8_143) ? hw.mme_fp8_tflops : hw.mme_bf16_tflops;
        const double comp_us = (c.flops / (peak_tf * 1e12)) * 1e6;
        const double bw_us   = (c.active_weight_bytes / (bw * 1e9)) * 1e6;
        const double cold_skip_us = 0.02 * std::max(0.0, E_d - expected_active); // 20ns/cold expert on ARC
        c.us = std::max(comp_us, bw_us) + hw.moe_mme_setup_us + cold_skip_us +
               (opts.tune.b2b_exec_with_no_fence ? 1.0 : 2.2);
    } else {
        // TPC streaming GEMV (great for R=1..8, scales linearly with R on compute)
        const double bw = hw.tpc_streaming_bw_gbps * (opts.tune.l0cd_streaming_weights ? hw.hbm_l0cd_gain : 1.0);
        const double bw_us   = (c.active_weight_bytes / (bw * 1e9)) * 1e6;
        const double comp_us = (c.flops / (35.0 * 1e12)) * 1e6; // 24 TPC BF16 VPU MAC throughput
        c.us = std::max(comp_us, bw_us) + hw.moe_tpc_setup_us + (opts.tune.b2b_exec_with_no_fence ? 0.8 : 1.8);
    }
    return c;
}

void LayerGraph::Compiler::add_moe_shared_experts(LayerPlan& plan, SramSpan scratch) {
    const uint32_t L = plan.logical_layer_id;
    const uint32_t sh_i = std::max(
        64u,
        div_ceil_u32((spec.ffn.moe.shared_intermediate_size > 0u
                          ? spec.ffn.moe.shared_intermediate_size
                          : spec.ffn.moe.moe_intermediate_size) *
                         spec.ffn.moe.n_shared_experts,
                     tp));
    OpMmeGemmPayload shp = gemm_payload("moe_shared_gate_up", MmeShapeKey{rows, H, sh_i * 2u, dense_mme_dt, 0u, 1u});
    shp.post_act_kernel = "swiglu_bf16";
    plan.ops.push_back(gemm_op(static_cast<int32_t>(L), scratch, std::move(shp), edma_active));
    plan.ops.push_back(residual_down_op(L, "moe_shared_down", sh_i, opts.tune.enable_mme_rmw_residual));
}

// DeepSeek V4.1 MoE (model.py MoE.forward) on dense local experts, every GEMM BF16 (D1): FP32 router logits, B11's
// router, this rank's dense route weights and slot rows (expert e on rank e % world), the routed SwiGLU over every
// (token, local expert) row, the batched down projection and the FP32 combine; then the shared expert, whole on every
// rank. compile_layer adds moe_combine_shared after the FFN all-reduce, which sums the FP32 routed partials.
// Under BANZ_DSV41_KERNEL_MODE=rgemv the routed experts run compact instead: K3's sparse dispatch packs this rank's
// picks into rows grouped by local expert, then K2b's FP4 routed GEMV runs up and down over the stored expert window
// (no BF16 expand, idle experts cost nothing); the router, SwiGLU and combine stay as they are.
// Under sharding.ep_mode kTpShardedExperts (a TP-sharded MoE pack) the rank holds every routed expert at its
// 1 / world slice of the intermediate: the routed GEMMs take all experts at that width (384 x 576 at TP4, the same B
// rows as 96 x 2304 on the up projection), and the FFN all-reduce sums the ranks' slices of each expert.
uint32_t LayerGraph::Compiler::add_dsv41_moe(LayerPlan& plan) {
    const auto     L       = static_cast<int32_t>(plan.logical_layer_id);
    const MoeDims  d       = moe_dims(spec, opts, rows, tp);
    const uint32_t whole   = spec.ffn.moe.moe_intermediate_size;
    const uint32_t inter   = dsv41_tp_sharded_moe() ? d.moe_inter_local : whole;
    const uint32_t sh_i    = (spec.ffn.moe.shared_intermediate_size > 0u ? spec.ffn.moe.shared_intermediate_size : whole) *
                          std::max(1u, spec.ffn.moe.n_shared_experts);
    const bool     compact = dsv41_compact_experts();
    const auto gemm = [&](const char* role, uint32_t k, uint32_t n, MmeDType out, uint32_t batch) {
        const MmeShapeKey s{rows, k, n, MmeDType::BF16, 0u, 1u, out, batch};
        plan.ops.push_back(gemm_op(L, SramSpan{}, gemm_payload(role, s), false));
    };
    gemm("dsv4_moe_gate", H, spec.ffn.moe.n_routed_experts, MmeDType::FP32, 1u);
    plan.ops.push_back(dsv41_moe_node(L, "moe_route", "banz_dsv4_router_f32", d));
    if (compact) {
        plan.ops.push_back(dsv41_moe_node(L, "moe_dispatch", "banz_dsv4_moe_dispatch_i32", d));
        plan.ops.push_back(dsv41_rgemv_node(L, "dsv4_moe_up", d, H, inter * 2u));
    } else {
        plan.ops.push_back(dsv41_moe_node(L, "moe_slots", "banz_dsv4_moe_slots_f32", d));
        gemm("dsv4_moe_up", H, d.n_local_e * inter * 2u, MmeDType::BF16, 1u);
    }
    plan.ops.push_back(dsv41_moe_node(L, "moe_act", "banz_dsv4_swiglu_q32_bf16", d));
    if (compact) {
        plan.ops.push_back(dsv41_rgemv_node(L, "dsv4_moe_down", d, inter, H));
    } else {
        gemm("dsv4_moe_down", inter, H, MmeDType::BF16, d.n_local_e);
    }
    plan.ops.push_back(dsv41_moe_node(L, "moe_combine", "banz_dsv4_moe_combine_f32", d));
    gemm("dsv4_shared_up", H, sh_i * 2u, MmeDType::BF16, 1u);
    plan.ops.push_back(dsv41_moe_node(L, "moe_shared_act", "banz_dsv4_swiglu_q32_bf16", d));
    gemm("dsv4_shared_down", sh_i, H, MmeDType::BF16, 1u);
    return whole;
}

// The layers' routed experts are TP-sharded (banz/dsv41_moe_layout.hpp): every rank holds a slice of every expert.
bool LayerGraph::Compiler::dsv41_tp_sharded_moe() const {
    return tp > 1u && spec.sharding.ep_mode == banz::dsv41::kTpShardedExperts;
}

// One TPC launch of the 1214 MoE (router, slots, SwiGLU, combine). Its MoE payload carries what the binder rules
// read: the expert counts, top k, the whole expert width and this rank's place in the expert parallel group.
LayerOpNode LayerGraph::Compiler::dsv41_moe_node(int32_t L, const char* name, const char* kernel, const MoeDims& d) {
    OpMoeDispatchPayload mp = moe_dispatch_payload(d);
    mp.router_kernel                  = kernel;
    mp.act_kernel                     = "";
    mp.moe_inter_local                = dsv41_tp_sharded_moe() ? d.moe_inter_local : spec.ffn.moe.moe_intermediate_size;
    mp.use_arc_conditional_activation = false;
    mp.use_mme_rmw_accum              = false;
    mp.rmw_user_data                  = 0u;
    mp.ep_rank                        = dsv41_tp_sharded_moe() ? 0u : opts.rank; // TP-sharded: one owner world
    mp.dense_local_rows               = true;
    const uint64_t bytes = static_cast<uint64_t>(rows) * H * sizeof(float);
    return tpc_op(L, LayerOpKind::OpMoeDispatch, name, SramSpan{},
                  TpcCost{bytes, static_cast<double>(rows) * H, 0.5}, std::move(mp));
}

// One FP4 routed GEMV launch (banz_dsv4_fp4_rgemv_bf16) of K inputs and N outputs an expert: its cost is the FP4
// weight bytes of the experts the step's picks are expected to reach (occupancy) and two FLOPs a weight a routed row.
LayerOpNode LayerGraph::Compiler::dsv41_rgemv_node(int32_t L, const char* name, const MoeDims& d, uint32_t k,
                                                   uint32_t n) {
    LayerOpNode    node    = dsv41_moe_node(L, name, "banz_dsv4_fp4_rgemv_bf16", d);
    const double   local   = static_cast<double>(std::max(1u, d.n_local_e));
    const double   picks   = static_cast<double>(rows) * spec.ffn.moe.num_experts_per_tok / std::max(1u, tp);
    const double   active  = local * (1.0 - std::pow(1.0 - 1.0 / local, picks));
    const double   weights = static_cast<double>(k) * n;
    node.hbm_bytes         = static_cast<uint64_t>(active * weights * 0.5 * (1.0 + 1.0 / 16.0));  // E2M1 + E8M0
    node.flops             = 2.0 * picks * weights;
    return node;
}

// BANZ_DSV41_KERNEL_MODE, read once a compile: unset, empty or "unpack_sram" keeps the expanded MME experts (the
// parity path); "rgemv" runs them compact. Any other value fails the compile, naming it.
bool LayerGraph::Compiler::dsv41_compact_experts() {
    if (dsv41_kernel_mode >= 0) return dsv41_kernel_mode == 1;
    const char* v     = std::getenv("BANZ_DSV41_KERNEL_MODE");
    const bool  plain = v == nullptr || *v == '\0' || std::strcmp(v, "unpack_sram") == 0;
    dsv41_kernel_mode = (!plain && std::strcmp(v, "rgemv") == 0) ? 1 : 0;
    if (!plain && dsv41_kernel_mode == 0) {
        rep.errors.push_back(std::string("BANZ_DSV41_KERNEL_MODE=") + v + " is neither unpack_sram nor rgemv");
    }
    return dsv41_kernel_mode == 1;
}

// The 1214 engram of an engram layer (model.py Engram.forward, run before the block): `engram_wkv`, the FP8 linear
// wkv over the step's host gathered rows (BF16 [rows, hash_cols x head_dim], dsv41_engram.hpp), expanded on chip like
// every FP8 GEMM, then `engram_gate` (banz_dsv4_engram_gate_bf16), written in place into the block's input streams.
void LayerGraph::Compiler::add_dsv41_engram(LayerPlan& plan) {
    const uint32_t L = plan.logical_layer_id;
    if (!spec.engram.enabled || !spec.is_engram_layer(L)) return;
    const uint32_t hc = std::max<uint32_t>(1u, spec.residual.hc_mult);
    const uint32_t k  = spec.engram.hash_cols * spec.engram.head_dim;
    const uint32_t n  = (hc + 1u) * H;  // hc keys, then the value
    const SramSpan span{sram_cur_va, sram_act_bytes};
    plan.ops.push_back(gemm_op(static_cast<int32_t>(L), span,
                               gemm_payload("engram_wkv", MmeShapeKey{rows, k, n, dense_mme_dt, 0u, 1u}), edma_active));
    OpEngramPayload p = engram_payload(EngramPhase::GateFuse, L, static_cast<int32_t>(L), false);
    p.fuse_kernel     = "banz_dsv4_engram_gate_bf16";
    p.transfer_bytes  = static_cast<uint64_t>(rows) * k * sizeof(uint16_t);
    const uint64_t streams = static_cast<uint64_t>(rows) * hc * H * sizeof(uint16_t);
    const uint64_t kv      = static_cast<uint64_t>(rows) * n * sizeof(uint16_t);
    plan.ops.push_back(tpc_op(static_cast<int32_t>(L), LayerOpKind::OpEngramPrefetchAndFuse, "engram_gate", span,
                              TpcCost{streams * 2ull + kv, static_cast<double>(rows) * hc * H * 6.0, 0.5},
                              std::move(p)));
}

// 6) Build Epilogue Ops (`layer_id = -2`): Final Norm + LM Head (+ 32K SRAM shortlist) + Sample/Unmask.
// The DSpark commit graph has no head; the draft graph's final norm is the last stage's (mtp_final_norm).
void LayerGraph::Compiler::build_epilogue() {
    if (dspark == DsparkGraph::MtpCommit) return;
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
    const uint64_t epi_sram_act_bytes =
        static_cast<uint64_t>(std::min(epi_rows, sram_tile_rows)) * H * sizeof(uint16_t);

    out_graph.epilogue_ops_.push_back(final_norm_op(epi_rows, epi_sram_act_bytes));
    out_graph.epilogue_ops_.push_back(lm_head_op(epi_rows));
    // The 1214 head keeps FP32 logits for a host greedy pick first; its device argmax and sampler come later.
    if (!dsv41) out_graph.epilogue_ops_.push_back(sample_op(epi_rows, epi_sram_act_bytes));
    arena.rewind(epi_mark);
}

LayerOpNode LayerGraph::Compiler::final_norm_op(uint32_t epi_rows, uint64_t epi_sram_act_bytes) {
    const uint64_t epi_act_hidden_bytes = static_cast<uint64_t>(epi_rows) * H * sizeof(uint16_t);
    OpNormPayload np = rms_payload(epi_rows, H);
    if (dsv41) np.kernel_name = "banz_dsv4_hc_norm_q32_bf16"; // model.py head: hc_pre of the last streams, then norm
    const char* name = dspark == DsparkGraph::MtpDraft ? "mtp_final_norm" : "final_norm";
    return tpc_op(-2, LayerOpKind::OpNorm, name, SramSpan{sram_cur_va, epi_sram_act_bytes},
                  TpcCost{epi_act_hidden_bytes * 2ull, static_cast<double>(epi_rows) * H * 4.0, 0.8}, std::move(np));
}

// LM Head MME GEMM (+ 32K SRAM shortlist buffer).
LayerOpNode LayerGraph::Compiler::lm_head_op(uint32_t epi_rows) {
    const uint32_t vocab_local  = div_ceil_u32(spec.vocab_size, tp);
    const bool use_shortlist    = (spec.vocab_size > kShortlistVocabSize);
    const uint32_t shortlist_v  = use_shortlist ? kShortlistVocabSize : spec.vocab_size;
    const uint32_t sl_tile_rows = std::min<uint32_t>(epi_rows, 32u);
    const uint64_t shortlist_sz = static_cast<uint64_t>(sl_tile_rows) * shortlist_v * sizeof(uint16_t);
    const SramSpan shortlist{alloc_sram(shortlist_sz), shortlist_sz};

    OpMmeGemmPayload mp = gemm_payload("lm_head", MmeShapeKey{epi_rows, H, vocab_local, MmeDType::BF16, 0u, 1u});
    if (dsv41) mp.shape.out_dtype = MmeDType::FP32; // model.py ParallelHead: FP32 logits
    mp.use_sram_shortlist = use_shortlist;
    mp.shortlist_vocab    = shortlist_v;
    LayerOpNode lm = gemm_op(-2, shortlist, std::move(mp), false);
    lm.name = "lm_head_sram_shortlist";
    return lm;
}

// Sample OR Block-Diffusion Unmask.
LayerOpNode LayerGraph::Compiler::sample_op(uint32_t epi_rows, uint64_t epi_sram_act_bytes) {
    const uint64_t hbm_bytes = static_cast<uint64_t>(epi_rows) * spec.vocab_size * sizeof(uint16_t) / tp;
    const double flops = static_cast<double>(epi_rows) * spec.vocab_size / static_cast<double>(tp) * 3.0;
    return tpc_op(-2, LayerOpKind::OpSampleOrUnmask,
                  is_block_diff ? "diffusion_block_unmask" : "vocab_bitmask_penalty_sampler",
                  SramSpan{sram_cur_va, epi_sram_act_bytes}, TpcCost{hbm_bytes, flops, 3.0}, sample_payload());
}

OpSampleOrUnmaskPayload LayerGraph::Compiler::sample_payload() const {
    OpSampleOrUnmaskPayload sp{};
    if (!is_block_diff) {
        sp.is_block_diffusion = false;
        sp.kernels            = {"apply_vocab_bitmask", "batched_sampler_penalty_bf16",
                                 "argmax_finish_i32", "vocab_seen_bitset_update"};
        return sp;
    }
    const auto& bd = spec.decode_loop.block_diffusion;
    sp.is_block_diffusion    = true;
    sp.block_size            = bd.block_size;
    sp.mask_token_id         = bd.mask_token_id;
    sp.max_denoise_steps     = bd.max_denoise_steps_per_block;
    sp.confidence_threshold  = bd.confidence_threshold;
    sp.remask_threshold      = bd.remask_threshold;
    sp.commit_kv_on_converge = bd.commit_kv_on_block_converge;
    sp.kernels               = {bd.unmask_kernel};
    return sp;
}

// 7) Static Verification: Kernel Registry, SRAM < 48 MiB, HBM <= 94 GiB, Engram & Diffusion.
void LayerGraph::Compiler::verify_kernels() {
    KernelCensus census;
    census.add(out_graph.prologue_ops_);
    for (const auto& lp : out_graph.layers_) census.add(lp.ops);
    census.add(out_graph.epilogue_ops_);

    rep.referenced_kernels.assign(census.referenced.begin(), census.referenced.end());
    rep.missing_kernels.assign(census.missing.begin(), census.missing.end());
    rep.pending_optional_kernels.assign(census.pending_optional.begin(), census.pending_optional.end());
    if (!rep.missing_kernels.empty()) {
        rep.errors.push_back("Missing TPC-C kernels from 31-kernel registry: " +
                             std::to_string(rep.missing_kernels.size()));
    }
}

// Verify SRAM peak strictly within queried `sram_total` above 64 KiB bottom guard.
void LayerGraph::Compiler::verify_sram_peak() {
    rep.sram.peak_used_bytes             = arena.peak_bytes();
    rep.sram.peak_total_with_guard_bytes = kSramReservedBottom + arena.peak_bytes();
    rep.sram.fits_in_sram =
        (rep.sram.peak_used_bytes <= rep.sram.usable_sram_bytes) &&
        (rep.sram.peak_total_with_guard_bytes <= sram_total) &&
        rep.sram.all_128b_aligned;
    if (!rep.sram.fits_in_sram) {
        rep.errors.push_back("SRAM peak allocation exceeds 48 MiB above 64 KiB bottom guard");
    }
}

// Verify Engram L-1 lead prefetch pairing for every active Engram fuse node.
void LayerGraph::Compiler::verify_engram_schedule() {
    if (!spec.engram.enabled || !opts.tune.enable_engram_lead_prefetch) return;
    for (const auto& lp : out_graph.layers_) {
        if (!lp.is_engram_fuse || engram_fuse_prefetched_ahead(lp)) continue;
        rep.engram_lead_schedule_ok = false;
        rep.errors.push_back("Engram layer " + std::to_string(lp.logical_layer_id) +
                             " missing preceding L-1 pdma_tx0 prefetch");
    }
}

// Verify Block-Diffusion unmask node if decode_loop is BlockDiffusion.
void LayerGraph::Compiler::verify_diffusion_unmask() {
    if (!is_block_diff) return;
    bool found_unmask = false;
    for (const auto& op : out_graph.epilogue_ops_) {
        if (op.kind != LayerOpKind::OpSampleOrUnmask) continue;
        const auto& sp = std::get<OpSampleOrUnmaskPayload>(op.payload);
        if (sp.is_block_diffusion && sp.block_size == spec.decode_loop.block_diffusion.block_size) {
            found_unmask = true;
        }
    }
    if (!found_unmask) {
        rep.diffusion_unmask_ok = false;
        rep.errors.push_back("Block-Diffusion model missing diffusion_unmask_step epilogue node");
    }
}

// 8) Compute Per-Rank HBM Budget (Weights + KV + CoW Recurrent + Activations + Workspaces).
void LayerGraph::Compiler::compute_hbm_budget() {
    uint64_t weights_bytes =
        estimate_embed_lm_head_bytes_per_rank(spec, tp, opts.mode, opts.tune.synthetic_tie_embed_lm_head);
    uint32_t active_attn_layers = 0u;
    uint32_t active_rec_layers  = 0u;
    for (uint32_t L : out_graph.selected_layer_ids_) {
        weights_bytes += estimate_layer_weight_bytes_per_rank(spec, L, tp);
        if (spec.is_attention_layer(L)) ++active_attn_layers;
        if (spec.is_recurrent_layer(L)) ++active_rec_layers;
    }

    HbmBudgetBreakdown& hbm = rep.hbm;
    hbm.weights_bytes       = weights_bytes;
    hbm.kv_cache_bytes      = kv_cache_budget_bytes(active_attn_layers);
    hbm.recurrent_cow_bytes = recurrent_cow_budget_bytes(active_rec_layers);
    hbm.activations_bytes   = align_up_u64(
        act_hidden_bytes * (hc_mult + 4ull) +
            static_cast<uint64_t>(rows) * spec.vocab_size * sizeof(uint16_t) / tp,
        kAlign256);
    hbm.workspaces_bytes      = 256ULL * 1024ULL * 1024ULL; // 256 MiB SCAL/ECB/kernel text/scratch
    hbm.engram_host_ram_bytes = estimate_engram_host_ram_bytes(spec);
    hbm.total_hbm_bytes = hbm.weights_bytes + hbm.kv_cache_bytes + hbm.recurrent_cow_bytes +
                          hbm.activations_bytes + hbm.workspaces_bytes;
    hbm.budget_limit_bytes = opts.hbm_budget_bytes;
    hbm.fits_in_hbm        = (hbm.total_hbm_bytes <= opts.hbm_budget_bytes);
    if (!hbm.fits_in_hbm) {
        rep.errors.push_back("Estimated HBM footprint (" +
                             std::to_string(hbm.total_hbm_bytes / (1024ull * 1024ull)) +
                             " MiB) exceeds budget (" +
                             std::to_string(opts.hbm_budget_bytes / (1024ull * 1024ull)) + " MiB)");
    }
}

uint64_t LayerGraph::Compiler::kv_cache_budget_bytes(uint32_t active_attn_layers) const {
    const double kv_bpp = kv_bytes_per_elem(spec.kv_cache.dtype);
    const double kv_elems_per_tok_per_layer = kv_elems_per_token(attention_dims(spec.attention, tp), spec.attention);
    const uint32_t blocks_per_seq = div_ceil_u32(opts.context_len, spec.kv_cache.block_tokens);
    const uint64_t kv_tokens_alloc =
        static_cast<uint64_t>(opts.max_concurrent_seqs) * blocks_per_seq * spec.kv_cache.block_tokens;
    return align_up_u64(
        static_cast<uint64_t>(static_cast<double>(active_attn_layers) *
                              static_cast<double>(kv_tokens_alloc) *
                              kv_elems_per_tok_per_layer * kv_bpp),
        kAlign256);
}

uint64_t LayerGraph::Compiler::recurrent_cow_budget_bytes(uint32_t active_rec_layers) const {
    const uint32_t rec_heads_local =
        spec.recurrent.enabled ? std::max(1u, div_ceil_u32(spec.recurrent.num_heads, tp)) : 0u;
    const uint64_t rec_state_per_slot =
        static_cast<uint64_t>(rec_heads_local) * spec.recurrent.head_dim * spec.recurrent.head_dim * 4ull +
        static_cast<uint64_t>(rec_heads_local) * spec.recurrent.head_dim *
            spec.recurrent.short_conv_kernel_size * 2ull;
    return align_up_u64(
        static_cast<uint64_t>(active_rec_layers) * opts.max_concurrent_seqs * cow_slots * rec_state_per_slot,
        kAlign256);
}

// 9) Build Deterministic Dry-Run Trace & Roofline Latency Estimate.
void LayerGraph::Compiler::build_trace_and_roofline() {
    RooflineEstimate roof{};
    roof.active_layers        = static_cast<uint32_t>(out_graph.layers_.size());
    roof.total_layers         = spec.num_hidden_layers;
    roof.extrapolation_factor =
        (roof.active_layers > 0u)
            ? (static_cast<double>(roof.total_layers) / static_cast<double>(roof.active_layers))
            : 1.0;

    TraceBuilder trace(out_graph.dry_run_trace_, roof);
    trace.emit(out_graph.prologue_ops_, false);
    for (const auto& lp : out_graph.layers_) {
        trace.emit(lp.ops, true);
    }
    trace.emit(out_graph.epilogue_ops_, false);

    roof.active_step_us            = roof.prologue_epilogue_us + roof.active_layers_us;
    roof.extrapolated_full_step_us = roof.prologue_epilogue_us + roof.active_layers_us * roof.extrapolation_factor;
    roof.projected_tokens_per_sec =
        (roof.extrapolated_full_step_us > 0.0)
            ? (static_cast<double>(rows) * 1e6 / roof.extrapolated_full_step_us)
            : 0.0;
    out_graph.roofline_ = roof;
}

// The DSpark stages' spec (DsparkGraph): the 1214 spec with its stages appended as layers num_hidden_layers + s, each
// a window attention layer (compress ratio 0, no engram) whose MoE has the stages' routed experts and top k. `layers`
// gets every stage layer, the only layers a DSpark graph compiles (opts.layer_ids empty or exactly them); another
// list, or a spec that is not the 1214's, is refused naming it.
static bool dspark_spec(const ModelGraphSpec& spec, const CompileOptions& opts, ModelGraphSpec& out,
                        std::vector<uint32_t>& layers, std::string& why) {
    namespace mtp = banz::dsv41::mtp;
    if (spec.hf_model_type != "deepseek_v41_text") {
        why = "DSpark graphs need the DeepSeek V4.1 spec (hf model_type deepseek_v41_text), not " + spec.hf_model_type;
        return false;
    }
    const uint32_t base = spec.num_hidden_layers;
    out                 = spec;
    LayerScheduleSpec& ls = out.layer_schedule;
    ls.compress_ratios.resize(base, 0u);
    layers.clear();
    for (uint32_t s = 0u; s < mtp::kDefaultMtpStages; ++s) {
        layers.push_back(base + s);
        for (std::vector<uint32_t>* v : {&ls.attention_layers, &ls.sliding_attention_layers, &ls.ffn_moe_layers}) {
            v->push_back(base + s);
        }
        ls.compress_ratios.push_back(0u);
    }
    out.num_hidden_layers += mtp::kDefaultMtpStages;
    out.ffn.moe.n_routed_experts    = mtp::kDefaultMtpRoutedExperts;
    out.ffn.moe.num_experts_per_tok = mtp::kDefaultMtpTopK;
    if (opts.layer_ids.empty() || opts.layer_ids == layers) return true;
    why = "DSpark graphs compile every stage layer (" + std::to_string(base) + " to " +
          std::to_string(base + mtp::kDefaultMtpStages - 1u) + "), not the layer_ids given";
    return false;
}

bool LayerGraph::compile(const ModelGraphSpec& spec,
                         const CompileOptions& opts,
                         LayerGraph& out_graph,
                         CompileVerificationReport* out_report) {
    if (opts.dspark_graph == DsparkGraph::Backbone) return compile_spec(spec, opts, out_graph, out_report);
    ModelGraphSpec stage_spec;
    CompileOptions stage_opts = opts;
    std::string    why;
    if (dspark_spec(spec, opts, stage_spec, stage_opts.layer_ids, why)) {
        return compile_spec(stage_spec, stage_opts, out_graph, out_report);
    }
    out_graph = LayerGraph{};
    CompileVerificationReport rep{};
    rep.errors.push_back(why);
    return Compiler::publish(out_graph, rep, out_report);
}

bool LayerGraph::compile_spec(const ModelGraphSpec& spec, const CompileOptions& opts, LayerGraph& out_graph,
                              CompileVerificationReport* out_report) {
    out_graph = LayerGraph{};
    out_graph.spec_ = spec;
    out_graph.opts_ = opts;

    CompileVerificationReport rep{};
    if (opts.tune.b2b_exec_with_no_fence) {
        rep.errors.push_back("Gaudi 2 requires fenced allocation (b2b_exec_with_no_fence is unsafe)");
        return Compiler::publish(out_graph, rep, out_report);
    }
    const CompileGeometry geo = compile_geometry(spec, opts);
    Compiler::validate_topology(spec, opts, geo, out_graph, rep);
    if (!Compiler::validate_sram_window(opts, geo, rep)) {
        return Compiler::publish(out_graph, rep, out_report);
    }

    Compiler compiler(spec, opts, out_graph, rep, geo);
    return compiler.run(out_report);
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
                    if (ap.is_mla && !ap.latent_kv) {  // latent_kv: K = V = the latent row, no kv_b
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
                case LayerOpKind::OpRope:
                case LayerOpKind::OpActQuant:
                case LayerOpKind::OpCompressor:
                case LayerOpKind::OpKvWrite:
                case LayerOpKind::OpIndexer:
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
