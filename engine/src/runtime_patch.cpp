// SPDX-License-Identifier: Apache-2.0
// Clean-room C++20 runtime vector steering & post-load weight patch engine (`banz-patch-1` / `gaudium-patch-1`).

#include "banz/runtime_patch.hpp"

#include <algorithm>
#include <bit>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <numeric>
#include <sstream>
#include <utility>

namespace banz::patch {

namespace {

void set_err(std::string* err, std::string msg) {
    if (err != nullptr) {
        *err = std::move(msg);
    }
}

std::string to_lower_ascii(std::string_view sv) {
    std::string out;
    out.reserve(sv.size());
    for (unsigned char c : sv) {
        out.push_back(static_cast<char>(std::tolower(c)));
    }
    return out;
}

std::string trim_ascii(std::string_view sv) {
    size_t b = 0u;
    while (b < sv.size() && std::isspace(static_cast<unsigned char>(sv[b])) != 0) ++b;
    size_t e = sv.size();
    while (e > b && std::isspace(static_cast<unsigned char>(sv[e - 1u])) != 0) --e;
    return std::string(sv.substr(b, e - b));
}

bool checked_mul_u64(uint64_t a, uint64_t b, uint64_t& out) noexcept {
    if (a == 0ull || b == 0ull) {
        out = 0ull;
        return true;
    }
    if (a > (std::numeric_limits<uint64_t>::max() / b)) {
        return false;
    }
    out = a * b;
    return true;
}

uint16_t read_u16_le(const uint8_t* p) noexcept {
    return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8u);
}

uint32_t read_u32_le(const uint8_t* p) noexcept {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8u) |
           (static_cast<uint32_t>(p[2]) << 16u) |
           (static_cast<uint32_t>(p[3]) << 24u);
}

uint64_t read_u64_le(const uint8_t* p) noexcept {
    return static_cast<uint64_t>(read_u32_le(p)) |
           (static_cast<uint64_t>(read_u32_le(p + 4)) << 32u);
}

// -----------------------------------------------------------------------------
// Minimal strict zero-dep JSON parser (RFC 8259 subset sufficient for patches & safetensors).
// -----------------------------------------------------------------------------
struct JsonValue {
    enum class Kind : uint8_t { Null, Bool, Number, String, Array, Object };

    Kind                                         kind    = Kind::Null;
    bool                                         bval    = false;
    double                                       nval    = 0.0;
    int64_t                                      ival    = 0;
    bool                                         is_int  = false;
    std::string                                  sval;
    std::vector<JsonValue>                       arr;
    std::vector<std::pair<std::string, JsonValue>> obj;

    const JsonValue* find(std::string_view key) const noexcept {
        if (kind != Kind::Object) return nullptr;
        for (const auto& kv : obj) {
            if (kv.first == key) return &kv.second;
        }
        return nullptr;
    }

    bool as_string(std::string& out) const {
        if (kind != Kind::String) return false;
        out = sval;
        return true;
    }

    bool as_bool(bool& out) const noexcept {
        if (kind != Kind::Bool) return false;
        out = bval;
        return true;
    }

    bool as_double(double& out) const noexcept {
        if (kind != Kind::Number || !std::isfinite(nval)) return false;
        out = nval;
        return true;
    }

    bool as_float(float& out) const noexcept {
        double d = 0.0;
        if (!as_double(d)) return false;
        const float f = static_cast<float>(d);
        if (!std::isfinite(f)) return false;
        out = f;
        return true;
    }

    bool as_u64(uint64_t& out) const noexcept {
        if (kind != Kind::Number || !is_int || ival < 0) return false;
        out = static_cast<uint64_t>(ival);
        return true;
    }

    bool as_u32(uint32_t& out) const noexcept {
        uint64_t v = 0ull;
        if (!as_u64(v) || v > std::numeric_limits<uint32_t>::max()) return false;
        out = static_cast<uint32_t>(v);
        return true;
    }

    bool as_i64(int64_t& out) const noexcept {
        if (kind != Kind::Number || !is_int) return false;
        out = ival;
        return true;
    }
};

class JsonParser {
public:
    explicit JsonParser(std::string_view src) : src_(src) {}

    bool parse(JsonValue& out, std::string* err) {
        skip_ws();
        if (!parse_value(out, 0u, err)) return false;
        skip_ws();
        if (pos_ != src_.size()) {
            set_err(err, "unexpected trailing characters after JSON document");
            return false;
        }
        return true;
    }

private:
    void skip_ws() noexcept {
        while (pos_ < src_.size()) {
            const char c = src_[pos_];
            if (c == ' ' || c == '\t' || c == '\r' || c == '\n') {
                ++pos_;
            } else {
                break;
            }
        }
    }

    bool parse_value(JsonValue& out, size_t depth, std::string* err) {
        if (depth > kMaxJsonDepth) {
            set_err(err, "JSON nesting depth exceeds limit");
            return false;
        }
        skip_ws();
        if (pos_ >= src_.size()) {
            set_err(err, "unexpected end of JSON input");
            return false;
        }
        const char c = src_[pos_];
        if (c == '{') return parse_object(out, depth + 1u, err);
        if (c == '[') return parse_array(out, depth + 1u, err);
        if (c == '"') {
            out = JsonValue{};
            out.kind = JsonValue::Kind::String;
            return parse_string(out.sval, err);
        }
        if (c == 't') return parse_literal("true", JsonValue::Kind::Bool, true, out, err);
        if (c == 'f') return parse_literal("false", JsonValue::Kind::Bool, false, out, err);
        if (c == 'n') return parse_literal("null", JsonValue::Kind::Null, false, out, err);
        if (c == '-' || (c >= '0' && c <= '9')) return parse_number(out, err);
        set_err(err, std::string("unexpected JSON token starting with '") + c + "'");
        return false;
    }

    bool parse_literal(std::string_view lit,
                       JsonValue::Kind kind,
                       bool bval,
                       JsonValue& out,
                       std::string* err) {
        if (src_.substr(pos_, lit.size()) != lit) {
            set_err(err, "invalid JSON literal");
            return false;
        }
        pos_ += lit.size();
        out = JsonValue{};
        out.kind = kind;
        out.bval = bval;
        return true;
    }

    static bool hex_digit(char c, uint32_t& out) noexcept {
        if (c >= '0' && c <= '9') {
            out = static_cast<uint32_t>(c - '0');
            return true;
        }
        if (c >= 'a' && c <= 'f') {
            out = 10u + static_cast<uint32_t>(c - 'a');
            return true;
        }
        if (c >= 'A' && c <= 'F') {
            out = 10u + static_cast<uint32_t>(c - 'A');
            return true;
        }
        return false;
    }

    static void append_utf8(std::string& out, uint32_t cp) {
        if (cp <= 0x7Fu) {
            out.push_back(static_cast<char>(cp));
        } else if (cp <= 0x7FFu) {
            out.push_back(static_cast<char>(0xC0u | (cp >> 6u)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        } else if (cp <= 0xFFFFu) {
            out.push_back(static_cast<char>(0xE0u | (cp >> 12u)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 6u) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        } else {
            out.push_back(static_cast<char>(0xF0u | (cp >> 18u)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 12u) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 6u) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        }
    }

    bool parse_u16_hex(uint32_t& out, std::string* err) {
        if (pos_ + 4u > src_.size()) {
            set_err(err, "truncated \\uXXXX escape in JSON string");
            return false;
        }
        uint32_t v = 0u;
        for (size_t i = 0u; i < 4u; ++i) {
            uint32_t d = 0u;
            if (!hex_digit(src_[pos_ + i], d)) {
                set_err(err, "invalid hex digit in \\uXXXX escape");
                return false;
            }
            v = (v << 4u) | d;
        }
        pos_ += 4u;
        out = v;
        return true;
    }

    bool parse_string(std::string& out, std::string* err) {
        if (pos_ >= src_.size() || src_[pos_] != '"') {
            set_err(err, "expected '\"' for JSON string");
            return false;
        }
        ++pos_;
        out.clear();
        while (pos_ < src_.size()) {
            const unsigned char ch = static_cast<unsigned char>(src_[pos_++]);
            if (ch == '"') {
                return true;
            }
            if (ch < 0x20u) {
                set_err(err, "unescaped control character in JSON string");
                return false;
            }
            if (ch == '\\') {
                if (pos_ >= src_.size()) {
                    set_err(err, "unterminated escape sequence in JSON string");
                    return false;
                }
                const char esc = src_[pos_++];
                switch (esc) {
                    case '"':  out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/':  out.push_back('/'); break;
                    case 'b':  out.push_back('\b'); break;
                    case 'f':  out.push_back('\f'); break;
                    case 'n':  out.push_back('\n'); break;
                    case 'r':  out.push_back('\r'); break;
                    case 't':  out.push_back('\t'); break;
                    case 'u': {
                        uint32_t cp = 0u;
                        if (!parse_u16_hex(cp, err)) return false;
                        if (cp >= 0xD800u && cp <= 0xDBFFu) {
                            if (pos_ + 2u > src_.size() || src_[pos_] != '\\' || src_[pos_ + 1u] != 'u') {
                                set_err(err, "unpaired high surrogate in JSON string");
                                return false;
                            }
                            pos_ += 2u;
                            uint32_t lo = 0u;
                            if (!parse_u16_hex(lo, err)) return false;
                            if (lo < 0xDC00u || lo > 0xDFFFu) {
                                set_err(err, "invalid low surrogate in JSON string");
                                return false;
                            }
                            cp = 0x10000u + (((cp - 0xD800u) << 10u) | (lo - 0xDC00u));
                        } else if (cp >= 0xDC00u && cp <= 0xDFFFu) {
                            set_err(err, "unexpected low surrogate in JSON string");
                            return false;
                        }
                        append_utf8(out, cp);
                        break;
                    }
                    default:
                        set_err(err, std::string("invalid JSON string escape '\\") + esc + "'");
                        return false;
                }
            } else {
                out.push_back(static_cast<char>(ch));
            }
        }
        set_err(err, "unterminated JSON string");
        return false;
    }

    bool parse_number(JsonValue& out, std::string* err) {
        const size_t start = pos_;
        bool neg = false;
        if (pos_ < src_.size() && src_[pos_] == '-') {
            neg = true;
            ++pos_;
        }
        if (pos_ >= src_.size() || src_[pos_] < '0' || src_[pos_] > '9') {
            set_err(err, "invalid JSON number");
            return false;
        }
        if (src_[pos_] == '0') {
            ++pos_;
            if (pos_ < src_.size() && src_[pos_] >= '0' && src_[pos_] <= '9') {
                set_err(err, "leading zero in JSON number");
                return false;
            }
        } else {
            while (pos_ < src_.size() && src_[pos_] >= '0' && src_[pos_] <= '9') ++pos_;
        }
        bool is_float = false;
        if (pos_ < src_.size() && src_[pos_] == '.') {
            is_float = true;
            ++pos_;
            if (pos_ >= src_.size() || src_[pos_] < '0' || src_[pos_] > '9') {
                set_err(err, "malformed fractional part in JSON number");
                return false;
            }
            while (pos_ < src_.size() && src_[pos_] >= '0' && src_[pos_] <= '9') ++pos_;
        }
        if (pos_ < src_.size() && (src_[pos_] == 'e' || src_[pos_] == 'E')) {
            is_float = true;
            ++pos_;
            if (pos_ < src_.size() && (src_[pos_] == '+' || src_[pos_] == '-')) ++pos_;
            if (pos_ >= src_.size() || src_[pos_] < '0' || src_[pos_] > '9') {
                set_err(err, "malformed exponent in JSON number");
                return false;
            }
            while (pos_ < src_.size() && src_[pos_] >= '0' && src_[pos_] <= '9') ++pos_;
        }

        const std::string token(src_.substr(start, pos_ - start));
        out = JsonValue{};
        out.kind = JsonValue::Kind::Number;

        char* end_ptr = nullptr;
        out.nval = std::strtod(token.c_str(), &end_ptr);
        if (end_ptr != token.c_str() + token.size() || !std::isfinite(out.nval)) {
            set_err(err, "JSON number out of finite range: " + token);
            return false;
        }
        if (!is_float) {
            errno = 0;
            char* iend = nullptr;
            const long long iv = std::strtoll(token.c_str(), &iend, 10);
            if (errno == 0 && iend == token.c_str() + token.size()) {
                out.is_int = true;
                out.ival   = static_cast<int64_t>(iv);
            } else if (!neg) {
                out.is_int = false;
            }
        }
        return true;
    }

    bool parse_array(JsonValue& out, size_t depth, std::string* err) {
        ++pos_;  // '['
        out = JsonValue{};
        out.kind = JsonValue::Kind::Array;
        skip_ws();
        if (pos_ < src_.size() && src_[pos_] == ']') {
            ++pos_;
            return true;
        }
        while (true) {
            JsonValue elem;
            if (!parse_value(elem, depth, err)) return false;
            out.arr.push_back(std::move(elem));
            skip_ws();
            if (pos_ >= src_.size()) {
                set_err(err, "unterminated JSON array");
                return false;
            }
            if (src_[pos_] == ']') {
                ++pos_;
                return true;
            }
            if (src_[pos_] != ',') {
                set_err(err, "expected ',' or ']' in JSON array");
                return false;
            }
            ++pos_;
        }
    }

    bool parse_object(JsonValue& out, size_t depth, std::string* err) {
        ++pos_;  // '{'
        out = JsonValue{};
        out.kind = JsonValue::Kind::Object;
        skip_ws();
        if (pos_ < src_.size() && src_[pos_] == '}') {
            ++pos_;
            return true;
        }
        while (true) {
            skip_ws();
            std::string key;
            if (!parse_string(key, err)) return false;
            skip_ws();
            if (pos_ >= src_.size() || src_[pos_] != ':') {
                set_err(err, "expected ':' after JSON object key");
                return false;
            }
            ++pos_;
            JsonValue val;
            if (!parse_value(val, depth, err)) return false;
            // Last key wins if duplicated in input object, replacing in-place.
            bool replaced = false;
            for (auto& kv : out.obj) {
                if (kv.first == key) {
                    kv.second = std::move(val);
                    replaced = true;
                    break;
                }
            }
            if (!replaced) {
                out.obj.emplace_back(std::move(key), std::move(val));
            }
            skip_ws();
            if (pos_ >= src_.size()) {
                set_err(err, "unterminated JSON object");
                return false;
            }
            if (src_[pos_] == '}') {
                ++pos_;
                return true;
            }
            if (src_[pos_] != ',') {
                set_err(err, "expected ',' or '}' in JSON object");
                return false;
            }
            ++pos_;
        }
    }

    std::string_view src_;
    size_t           pos_ = 0u;
};

bool parse_json(std::string_view text, JsonValue& out, std::string* err) {
    JsonParser p(text);
    return p.parse(out, err);
}

bool wildcard_match(std::string_view pattern, std::string_view text) noexcept {
    size_t pi = 0u;
    size_t ti = 0u;
    size_t star_p = std::string_view::npos;
    size_t star_t = 0u;
    while (ti < text.size()) {
        if (pi < pattern.size() && (pattern[pi] == text[ti] || pattern[pi] == '?')) {
            ++pi;
            ++ti;
        } else if (pi < pattern.size() && pattern[pi] == '*') {
            star_p = pi++;
            star_t = ti;
        } else if (star_p != std::string_view::npos) {
            pi = star_p + 1u;
            ti = ++star_t;
        } else {
            return false;
        }
    }
    while (pi < pattern.size() && pattern[pi] == '*') ++pi;
    return pi == pattern.size();
}

// Extracts layer index from common tensor naming schemes such as `model.layers.18.mlp...` or `layers.7...`.
bool extract_layer_index_from_name(std::string_view name, uint32_t& out_layer) noexcept {
    static constexpr std::string_view kMarkers[] = {
        ".layers.", "layers.", ".h.", "h.", ".blocks.", "blocks.", ".layer.", "layer."
    };
    for (std::string_view marker : kMarkers) {
        const size_t pos = name.find(marker);
        if (pos == std::string_view::npos) continue;
        size_t i = pos + marker.size();
        if (i >= name.size() || name[i] < '0' || name[i] > '9') continue;
        uint64_t val = 0ull;
        while (i < name.size() && name[i] >= '0' && name[i] <= '9') {
            val = val * 10ull + static_cast<uint64_t>(name[i] - '0');
            if (val > std::numeric_limits<uint32_t>::max()) return false;
            ++i;
        }
        if (i == name.size() || name[i] == '.') {
            out_layer = static_cast<uint32_t>(val);
            return true;
        }
    }
    return false;
}

bool normalize_vector_inplace(std::vector<float>& vec, std::string* err) {
    if (vec.empty()) {
        set_err(err, "cannot normalize empty vector");
        return false;
    }
    double sum_sq = 0.0;
    for (float v : vec) {
        if (!std::isfinite(v)) {
            set_err(err, "non-finite value in vector");
            return false;
        }
        sum_sq += static_cast<double>(v) * static_cast<double>(v);
    }
    const double norm = std::sqrt(sum_sq);
    if (!(norm > 1e-12) || !std::isfinite(norm)) {
        set_err(err, "zero or degenerate norm vector cannot be normalized");
        return false;
    }
    const double inv = 1.0 / norm;
    for (float& v : vec) {
        v = static_cast<float>(static_cast<double>(v) * inv);
    }
    return true;
}

bool parse_op(std::string_view s, PatchOp& out, std::string* err) {
    const std::string lo = to_lower_ascii(trim_ascii(s));
    if (lo == "project_out" || lo == "project" || lo == "abliterate" || lo == "orthogonalize") {
        out = PatchOp::ProjectOut;
        return true;
    }
    if (lo == "add" || lo == "bias" || lo == "shift") {
        out = PatchOp::Add;
        return true;
    }
    set_err(err, "unsupported patch op: '" + std::string(s) + "'");
    return false;
}

bool parse_axis(std::string_view s, WeightAxis& out, std::string* err) {
    const std::string lo = to_lower_ascii(trim_ascii(s));
    if (lo == "out" || lo == "row" || lo == "rows" || lo == "0") {
        out = WeightAxis::Out;
        return true;
    }
    if (lo == "in" || lo == "col" || lo == "cols" || lo == "1") {
        out = WeightAxis::In;
        return true;
    }
    set_err(err, "unsupported weight axis: '" + std::string(s) + "'");
    return false;
}

bool parse_norm_mode(std::string_view s, NormMode& out, std::string* err) {
    const std::string lo = to_lower_ascii(trim_ascii(s));
    if (lo == "row" || lo == "per_row" || lo == "col") {
        out = NormMode::Row;
        return true;
    }
    if (lo == "frobenius" || lo == "frob" || lo == "tensor" || lo == "matrix") {
        out = NormMode::Frobenius;
        return true;
    }
    set_err(err, "unsupported norm_mode: '" + std::string(s) + "'");
    return false;
}

bool parse_hook(std::string_view s, HookPoint& out, std::string* err) {
    const std::string lo = to_lower_ascii(trim_ascii(s));
    if (lo == "post_ffn" || lo == "post_mlp" || lo == "ffn_out" || lo == "layer_out") {
        out = HookPoint::PostFfn;
        return true;
    }
    if (lo == "post_attn" || lo == "attn_out") {
        out = HookPoint::PostAttn;
        return true;
    }
    if (lo == "pre_norm" || lo == "pre_layer") {
        out = HookPoint::PreNorm;
        return true;
    }
    if (lo == "residual" || lo == "resid") {
        out = HookPoint::Residual;
        return true;
    }
    set_err(err, "unsupported dynamic hook point: '" + std::string(s) + "'");
    return false;
}

bool parse_scope(std::string_view s, RuleScope& out, std::string* err) {
    const std::string lo = to_lower_ascii(trim_ascii(s));
    if (lo == "always" || lo == "all") {
        out = RuleScope::Always;
        return true;
    }
    if (lo == "after_think" || lo == "post_think" || lo == "answer_only") {
        out = RuleScope::AfterThink;
        return true;
    }
    if (lo == "in_think" || lo == "think_only" || lo == "reasoning") {
        out = RuleScope::InThink;
        return true;
    }
    set_err(err, "unsupported dynamic rule scope: '" + std::string(s) + "'");
    return false;
}

bool parse_gate_mode(std::string_view s, GateMode& out, std::string* err) {
    const std::string lo = to_lower_ascii(trim_ascii(s));
    if (lo == "hysteresis_binary" || lo == "hysteresis" || lo == "binary") {
        out = GateMode::HysteresisBinary;
        return true;
    }
    if (lo == "ramp" || lo == "linear" || lo == "smooth") {
        out = GateMode::Ramp;
        return true;
    }
    set_err(err, "unsupported probe gate_mode: '" + std::string(s) + "'");
    return false;
}

std::string resolve_relative_path(const std::string& base_dir, const std::string& p) {
    std::filesystem::path fp(p);
    if (fp.is_absolute() || base_dir.empty()) {
        return fp.string();
    }
    return (std::filesystem::path(base_dir) / fp).string();
}

bool parse_layers_field(const JsonValue& v,
                        std::vector<uint32_t>& out_layers,
                        bool& out_all_layers,
                        std::string* err) {
    out_layers.clear();
    out_all_layers = false;
    if (v.kind == JsonValue::Kind::String) {
        const std::string lo = to_lower_ascii(trim_ascii(v.sval));
        if (lo == "all" || lo == "*") {
            out_all_layers = true;
            return true;
        }
        return parse_layer_range_string(v.sval, out_layers, err);
    }
    if (v.kind == JsonValue::Kind::Number) {
        uint32_t idx = 0u;
        if (!v.as_u32(idx)) {
            set_err(err, "layer index must be a non-negative integer");
            return false;
        }
        out_layers.push_back(idx);
        return true;
    }
    if (v.kind == JsonValue::Kind::Array) {
        if (v.arr.empty()) {
            set_err(err, "layers array must not be empty");
            return false;
        }
        for (const auto& elem : v.arr) {
            uint32_t idx = 0u;
            if (!elem.as_u32(idx)) {
                set_err(err, "layers array element must be a non-negative integer");
                return false;
            }
            out_layers.push_back(idx);
        }
        std::sort(out_layers.begin(), out_layers.end());
        out_layers.erase(std::unique(out_layers.begin(), out_layers.end()), out_layers.end());
        return true;
    }
    set_err(err, "layers must be a range string, integer, or integer array");
    return false;
}

bool decode_raw_buffer(const uint8_t* raw,
                       size_t count,
                       std::string_view dtype_raw,
                       std::vector<float>& out,
                       std::string* err) {
    const std::string dt = to_lower_ascii(trim_ascii(dtype_raw));
    out.resize(count);
    if (dt == "f32" || dt == "fp32" || dt == "float32") {
        for (size_t i = 0u; i < count; ++i) {
            const uint32_t bits = read_u32_le(raw + i * 4u);
            const float v = std::bit_cast<float>(bits);
            if (!std::isfinite(v)) {
                set_err(err, "non-finite FP32 element in vector");
                return false;
            }
            out[i] = v;
        }
        return true;
    }
    if (dt == "bf16" || dt == "bfloat16") {
        for (size_t i = 0u; i < count; ++i) {
            const float v = bf16_to_f32(read_u16_le(raw + i * 2u));
            if (!std::isfinite(v)) {
                set_err(err, "non-finite BF16 element in vector");
                return false;
            }
            out[i] = v;
        }
        return true;
    }
    if (dt == "f16" || dt == "fp16" || dt == "float16") {
        for (size_t i = 0u; i < count; ++i) {
            const float v = fp16_to_f32(read_u16_le(raw + i * 2u));
            if (!std::isfinite(v)) {
                set_err(err, "non-finite FP16 element in vector");
                return false;
            }
            out[i] = v;
        }
        return true;
    }
    if (dt == "f64" || dt == "fp64" || dt == "float64") {
        for (size_t i = 0u; i < count; ++i) {
            const uint64_t bits = read_u64_le(raw + i * 8u);
            const double d = std::bit_cast<double>(bits);
            const float v = static_cast<float>(d);
            if (!std::isfinite(v)) {
                set_err(err, "non-finite FP64 element in vector");
                return false;
            }
            out[i] = v;
        }
        return true;
    }
    set_err(err, "unsupported vector dtype: '" + std::string(dtype_raw) + "'");
    return false;
}

size_t vector_dtype_bytes(std::string_view dtype_raw) noexcept {
    const std::string dt = to_lower_ascii(trim_ascii(dtype_raw));
    if (dt == "f32" || dt == "fp32" || dt == "float32") return 4u;
    if (dt == "bf16" || dt == "bfloat16" || dt == "f16" || dt == "fp16" || dt == "float16") return 2u;
    if (dt == "f64" || dt == "fp64" || dt == "float64") return 8u;
    return 0u;
}

bool static_rule_matches_tensor(const StaticWeightRule& rule, std::string_view tensor_name) noexcept {
    for (const auto& exact : rule.exact_targets) {
        if (exact == tensor_name) return true;
    }
    if (rule.wildcard_targets.empty()) return false;
    bool pattern_ok = false;
    for (const auto& pat : rule.wildcard_targets) {
        if (wildcard_match(pat, tensor_name)) {
            pattern_ok = true;
            break;
        }
    }
    if (!pattern_ok) return false;
    if (rule.layers.empty()) return true;
    uint32_t layer_idx = 0u;
    if (!extract_layer_index_from_name(tensor_name, layer_idx)) return false;
    return std::binary_search(rule.layers.begin(), rule.layers.end(), layer_idx);
}

// Tie-guided 1-ULP BF16 norm polish: preserves each element within <= 1 ULP of its exact
// FP64 value while driving post-quantization L2 norm error below 1e-5 for preserve_norm=true.
void polish_bf16_slice_norm(uint16_t* bf16_out,
                            const double* exact_vals,
                            size_t count,
                            double target_norm2) noexcept {
    if (count == 0u || !(target_norm2 > 1e-24)) return;
    double cur_norm2 = 0.0;
    for (size_t i = 0u; i < count; ++i) {
        const double q = static_cast<double>(bf16_to_f32(bf16_out[i]));
        cur_norm2 += q * q;
    }
    double diff = target_norm2 - cur_norm2;  // > 0 means we need larger magnitude
    if (std::abs(diff) <= target_norm2 * 1e-7) return;

    struct Candidate {
        size_t   idx;
        uint16_t alt_bits;
        double   delta_norm2;
        double   err_cost;
    };

    std::vector<uint8_t> used(count, 0u);
    std::vector<Candidate> cands;
    cands.reserve(count);
    for (size_t i = 0u; i < count; ++i) {
        const uint16_t cur_b = bf16_out[i];
        const uint16_t abs_b = static_cast<uint16_t>(cur_b & 0x7FFFu);
        if (abs_b >= 0x7F7Fu || abs_b == 0x0000u) continue;
        const uint16_t sign_b = static_cast<uint16_t>(cur_b & 0x8000u);
        const uint16_t alt_abs = (diff > 0.0)
            ? static_cast<uint16_t>(abs_b + 1u)
            : static_cast<uint16_t>(abs_b - 1u);
        const uint16_t alt_b = static_cast<uint16_t>(sign_b | alt_abs);
        const double q_cur = static_cast<double>(bf16_to_f32(cur_b));
        const double q_alt = static_cast<double>(bf16_to_f32(alt_b));
        const double dn2 = (q_alt * q_alt) - (q_cur * q_cur);
        if ((diff > 0.0 && dn2 <= 0.0) || (diff < 0.0 && dn2 >= 0.0)) continue;
        const double step = std::abs(q_alt - q_cur);
        if (!(step > 0.0)) continue;
        const double cost = std::abs(q_alt - exact_vals[i]) / step;
        if (cost <= 1.05) {
            cands.push_back(Candidate{i, alt_b, dn2, cost});
        }
    }
    std::sort(cands.begin(), cands.end(), [](const Candidate& a, const Candidate& b) {
        return a.err_cost < b.err_cost;
    });
    for (const auto& c : cands) {
        if (std::abs(diff - c.delta_norm2) < std::abs(diff)) {
            bf16_out[c.idx] = c.alt_bits;
            used[c.idx] = 1u;
            diff -= c.delta_norm2;
            if (std::abs(diff) <= target_norm2 * 1e-7) return;
        }
    }

    // Fine pass: up to 16 greedy 1-ULP bidirectional refinements using small-step elements
    // (still strictly <= 1.05 ULP from exact_vals[i]).
    for (int iter = 0; iter < 16 && std::abs(diff) > target_norm2 * 1e-7; ++iter) {
        size_t   best_idx = count;
        uint16_t best_bits = 0u;
        double   best_dn2 = 0.0;
        double   best_rem = std::abs(diff);
        const bool need_up = (diff > 0.0);
        for (size_t i = 0u; i < count; ++i) {
            if (used[i] != 0u) continue;
            const uint16_t cur_b = bf16_out[i];
            const uint16_t abs_b = static_cast<uint16_t>(cur_b & 0x7FFFu);
            if (abs_b >= 0x7F7Fu || abs_b == 0x0000u) continue;
            const uint16_t sign_b = static_cast<uint16_t>(cur_b & 0x8000u);
            const uint16_t alt_abs = need_up
                ? static_cast<uint16_t>(abs_b + 1u)
                : static_cast<uint16_t>(abs_b - 1u);
            const uint16_t alt_b = static_cast<uint16_t>(sign_b | alt_abs);
            const double q_cur = static_cast<double>(bf16_to_f32(cur_b));
            const double q_alt = static_cast<double>(bf16_to_f32(alt_b));
            const double dn2 = (q_alt * q_alt) - (q_cur * q_cur);
            const double step = std::abs(q_alt - q_cur);
            if (!(step > 0.0)) continue;
            const double cost = std::abs(q_alt - exact_vals[i]) / step;
            if (cost > 1.05) continue;
            const double rem = std::abs(diff - dn2);
            if (rem < best_rem) {
                best_rem  = rem;
                best_idx  = i;
                best_bits = alt_b;
                best_dn2  = dn2;
            }
        }
        if (best_idx == count) break;
        bf16_out[best_idx] = best_bits;
        used[best_idx] = 1u;
        diff -= best_dn2;
    }
}

}  // namespace

// -----------------------------------------------------------------------------
// Numeric conversions (BF16, FP16, FP8 E4M3 / E4M3FNUZ)
// -----------------------------------------------------------------------------
uint16_t f32_to_bf16_rtne(float x) noexcept {
    const uint32_t u = std::bit_cast<uint32_t>(x);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<uint16_t>((u >> 16u) | 0x0040u);  // Quiet NaN
    }
    const uint32_t rounding_bias = 0x00007FFFu + ((u >> 16u) & 1u);
    return static_cast<uint16_t>((u + rounding_bias) >> 16u);
}

float bf16_to_f32(uint16_t b) noexcept {
    const uint32_t u = static_cast<uint32_t>(b) << 16u;
    return std::bit_cast<float>(u);
}

uint16_t f32_to_fp16_rtne(float x) noexcept {
    const uint32_t u = std::bit_cast<uint32_t>(x);
    const uint32_t sign = (u >> 16u) & 0x8000u;
    const uint32_t exp  = (u >> 23u) & 0xFFu;
    const uint32_t frac = u & 0x7FFFFFu;

    if (exp == 0xFFu) {
        if (frac != 0u) return static_cast<uint16_t>(sign | 0x7E00u | (frac >> 13u));
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    const int32_t unbiased = static_cast<int32_t>(exp) - 127;
    if (unbiased > 15) {
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    if (unbiased >= -14) {
        const uint32_t h_exp = static_cast<uint32_t>(unbiased + 15) << 10u;
        const uint32_t mant = frac >> 13u;
        const uint32_t rem  = frac & 0x1FFFu;
        uint32_t res = sign | h_exp | mant;
        if (rem > 0x1000u || (rem == 0x1000u && (mant & 1u) != 0u)) {
            res += 1u;
        }
        return static_cast<uint16_t>(res);
    }
    if (unbiased >= -25) {
        const uint32_t full = 0x800000u | frac;
        const uint32_t shift = static_cast<uint32_t>(-14 - unbiased) + 13u;
        const uint32_t mant = full >> shift;
        const uint32_t half = 1u << (shift - 1u);
        const uint32_t rem  = full & ((1u << shift) - 1u);
        uint32_t res = sign | mant;
        if (rem > half || (rem == half && (mant & 1u) != 0u)) {
            res += 1u;
        }
        return static_cast<uint16_t>(res);
    }
    return static_cast<uint16_t>(sign);
}

float fp16_to_f32(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16u;
    const uint32_t exp  = (h >> 10u) & 0x1Fu;
    const uint32_t frac = h & 0x03FFu;

    uint32_t out = 0u;
    if (exp == 0u) {
        if (frac == 0u) {
            out = sign;
        } else {
            uint32_t f = frac;
            int32_t e = -14;
            while ((f & 0x0400u) == 0u) {
                f <<= 1u;
                --e;
            }
            f &= 0x03FFu;
            out = sign | (static_cast<uint32_t>(e + 127) << 23u) | (f << 13u);
        }
    } else if (exp == 31u) {
        out = sign | 0x7F800000u | (frac << 13u);
    } else {
        out = sign | ((exp + 112u) << 23u) | (frac << 13u);
    }
    return std::bit_cast<float>(out);
}

float fp8_e4m3_to_f32(uint8_t v, bool fnuz) noexcept {
    if (fnuz) {
        if (v == 0x80u) return std::numeric_limits<float>::quiet_NaN();
        if (v == 0x00u) return 0.0f;
        const uint8_t s = static_cast<uint8_t>(v >> 7u);
        const int32_t e = static_cast<int32_t>((v >> 3u) & 0x0Fu);
        const int32_t m = static_cast<int32_t>(v & 0x07u);
        float mag = 0.0f;
        if (e == 0) {
            mag = std::ldexp(static_cast<float>(m), -10);  // 2^-7 * (m/8)
        } else {
            mag = std::ldexp(1.0f + static_cast<float>(m) * 0.125f, e - 8);
        }
        return s ? -mag : mag;
    }
    // Gaudi 2 IEEE FP8_143 (bias=7, max finite=240.0 / 0x77; ALL exp==15 codes 0x78..0x7F/0xF8..0xFF reserved NaN)
    if ((v & 0x7Fu) >= 0x78u) return std::numeric_limits<float>::quiet_NaN();
    const uint8_t s = static_cast<uint8_t>(v >> 7u);
    const int32_t e = static_cast<int32_t>((v >> 3u) & 0x0Fu);
    const int32_t m = static_cast<int32_t>(v & 0x07u);
    if (e == 0 && m == 0) return s ? -0.0f : 0.0f;
    float mag = 0.0f;
    if (e == 0) {
        mag = std::ldexp(static_cast<float>(m), -9);  // 2^-6 * (m/8)
    } else {
        mag = std::ldexp(1.0f + static_cast<float>(m) * 0.125f, e - 7);
    }
    return s ? -mag : mag;
}

uint8_t f32_to_fp8_e4m3(float x, bool fnuz) noexcept {
    if (std::isnan(x)) return fnuz ? 0x80u : 0x7Fu;
    const bool neg = std::signbit(x);
    const float ax = std::fabs(x);
    // Gaudi 2 IEEE FP8_143 (bias=7) and FNUZ (bias=8) BOTH have max finite 240.0f:
    // IEEE FP8_143 reserves ALL exp==15 codes (0x78..0x7F) as NaN -> max_code = 0x77 (240.0f).
    // FNUZ has bias=8 so exp==15,m==7 (0x7F) is finite 240.0f and only 0x80 is NaN.
    const float max_val = 240.0f;
    const uint8_t max_code = fnuz ? 0x7Fu : 0x77u;
    if (ax == 0.0f) return fnuz ? 0x00u : (neg ? 0x80u : 0x00u);
    if (ax >= max_val) return static_cast<uint8_t>((neg ? 0x80u : 0x00u) | max_code);

    const int32_t bias = fnuz ? 8 : 7;
    const int32_t min_norm_exp = 1 - bias;  // -6 (FN) or -7 (FNUZ)
    int32_t exp2 = 0;
    const float frac = std::frexp(ax, &exp2);  // ax = frac * 2^exp2, frac in [0.5, 1.0)
    const int32_t e_unbiased = exp2 - 1;       // ax = (2*frac) * 2^e_unbiased

    uint8_t code = 0u;
    if (e_unbiased < min_norm_exp) {
        // Subnormal: step = 2^(min_norm_exp - 3)
        const double scaled = static_cast<double>(std::ldexp(ax, -(min_norm_exp - 3)));
        const int32_t q = static_cast<int32_t>(std::nearbyint(scaled));
        if (q <= 0) {
            return fnuz ? 0x00u : (neg ? 0x80u : 0x00u);
        }
        if (q >= 8) {
            code = 0x08u;  // Smallest normal (e=1, m=0)
        } else {
            code = static_cast<uint8_t>(q);
        }
    } else {
        const double mant_scaled = static_cast<double>(frac * 2.0 - 1.0) * 8.0;
        int32_t m = static_cast<int32_t>(std::nearbyint(mant_scaled));
        int32_t e_biased = e_unbiased + bias;
        if (m >= 8) {
            m = 0;
            ++e_biased;
        }
        if (fnuz ? (e_biased > 15) : (e_biased >= 15)) {
            code = max_code;
        } else {
            code = static_cast<uint8_t>((e_biased << 3) | (m & 0x07));
        }
    }
    if (code == 0u && fnuz) return 0x00u;
    return static_cast<uint8_t>((neg ? 0x80u : 0x00u) | code);
}

// -----------------------------------------------------------------------------
// Layer range expansion & parsing
// -----------------------------------------------------------------------------
bool expand_layer_pattern(std::string_view pattern,
                          std::vector<std::string>& out,
                          std::string* err) {
    const size_t open = pattern.find('{');
    if (open == std::string_view::npos) {
        if (pattern.find('}') != std::string_view::npos) {
            set_err(err, "unmatched '}' in layer pattern: " + std::string(pattern));
            return false;
        }
        out.emplace_back(pattern);
        return true;
    }
    const size_t close = pattern.find('}', open + 1u);
    if (close == std::string_view::npos) {
        set_err(err, "unmatched '{' in layer pattern: " + std::string(pattern));
        return false;
    }
    const std::string_view prefix = pattern.substr(0u, open);
    const std::string_view body   = pattern.substr(open + 1u, close - open - 1u);
    const std::string_view suffix = pattern.substr(close + 1u);

    std::vector<uint32_t> indices;
    if (!parse_layer_range_string(body, indices, err)) {
        return false;
    }
    if (indices.size() > 65536u) {
        set_err(err, "layer range expansion exceeds 65536 entries");
        return false;
    }
    for (uint32_t idx : indices) {
        std::string expanded;
        expanded.reserve(prefix.size() + 12u + suffix.size());
        expanded.append(prefix);
        expanded.append(std::to_string(idx));
        expanded.append(suffix);
        if (!expand_layer_pattern(expanded, out, err)) {
            return false;
        }
    }
    return true;
}

bool parse_layer_range_string(std::string_view spec,
                              std::vector<uint32_t>& out_layers,
                              std::string* err) {
    out_layers.clear();
    const std::string trimmed = trim_ascii(spec);
    if (trimmed.empty()) {
        set_err(err, "empty layer range specification");
        return false;
    }
    auto parse_u32_tok = [&](std::string_view tok, uint32_t& val) -> bool {
        const std::string t = trim_ascii(tok);
        if (t.empty()) return false;
        uint64_t acc = 0ull;
        for (char c : t) {
            if (c < '0' || c > '9') return false;
            acc = acc * 10ull + static_cast<uint64_t>(c - '0');
            if (acc > std::numeric_limits<uint32_t>::max()) return false;
        }
        val = static_cast<uint32_t>(acc);
        return true;
    };

    size_t start = 0u;
    while (start <= trimmed.size()) {
        const size_t comma = trimmed.find(',', start);
        const std::string_view part = (comma == std::string::npos)
            ? std::string_view(trimmed).substr(start)
            : std::string_view(trimmed).substr(start, comma - start);

        const size_t dots = part.find("..");
        if (dots == std::string_view::npos) {
            uint32_t idx = 0u;
            if (!parse_u32_tok(part, idx)) {
                set_err(err, "invalid layer token: '" + std::string(part) + "'");
                return false;
            }
            out_layers.push_back(idx);
        } else {
            const std::string_view lo_s = part.substr(0u, dots);
            const std::string_view hi_s = part.substr(dots + 2u);
            if (hi_s.find("..") != std::string_view::npos) {
                set_err(err, "malformed layer range: '" + std::string(part) + "'");
                return false;
            }
            uint32_t lo = 0u;
            uint32_t hi = 0u;
            if (!parse_u32_tok(lo_s, lo) || !parse_u32_tok(hi_s, hi)) {
                set_err(err, "invalid layer range endpoints: '" + std::string(part) + "'");
                return false;
            }
            if (lo > hi) {
                set_err(err, "inverted layer range: " + std::to_string(lo) + ".." + std::to_string(hi));
                return false;
            }
            if (static_cast<uint64_t>(hi - lo) + 1ull > 65536ull) {
                set_err(err, "layer range too large: '" + std::string(part) + "'");
                return false;
            }
            for (uint32_t idx = lo; idx <= hi; ++idx) {
                out_layers.push_back(idx);
            }
        }
        if (comma == std::string::npos) break;
        start = comma + 1u;
    }
    std::sort(out_layers.begin(), out_layers.end());
    out_layers.erase(std::unique(out_layers.begin(), out_layers.end()), out_layers.end());
    return !out_layers.empty();
}

// -----------------------------------------------------------------------------
// Zero-dep `.safetensors` and raw `.bin` vector loaders
// -----------------------------------------------------------------------------
bool load_vector_from_safetensors(const std::string& file_path,
                                  std::string_view tensor_name,
                                  std::vector<float>& out_values,
                                  int64_t row_index,
                                  std::string* err) {
    std::ifstream ifs(file_path, std::ios::binary | std::ios::ate);
    if (!ifs) {
        set_err(err, "failed to open safetensors file: " + file_path);
        return false;
    }
    const std::streamoff fsize_off = ifs.tellg();
    if (fsize_off < 8) {
        set_err(err, "safetensors file too small (< 8 bytes): " + file_path);
        return false;
    }
    const uint64_t file_size = static_cast<uint64_t>(fsize_off);
    ifs.seekg(0, std::ios::beg);

    uint8_t hdr_len_bytes[8];
    if (!ifs.read(reinterpret_cast<char*>(hdr_len_bytes), 8)) {
        set_err(err, "failed to read safetensors header length: " + file_path);
        return false;
    }
    const uint64_t header_len = read_u64_le(hdr_len_bytes);
    if (header_len == 0ull || header_len > kMaxSafetensorsHeaderBytes ||
        header_len > file_size - 8ull) {
        set_err(err, "invalid safetensors header length in: " + file_path);
        return false;
    }

    std::string header_json(static_cast<size_t>(header_len), '\0');
    if (!ifs.read(header_json.data(), static_cast<std::streamsize>(header_len))) {
        set_err(err, "failed to read safetensors header JSON: " + file_path);
        return false;
    }

    JsonValue root;
    if (!parse_json(header_json, root, err)) {
        return false;
    }
    if (root.kind != JsonValue::Kind::Object) {
        set_err(err, "safetensors header must be a JSON object");
        return false;
    }

    const JsonValue* meta = root.find(tensor_name);
    if (meta == nullptr || meta->kind != JsonValue::Kind::Object) {
        set_err(err, "tensor '" + std::string(tensor_name) + "' not found in " + file_path);
        return false;
    }

    std::string dtype_str;
    const JsonValue* j_dtype = meta->find("dtype");
    if (j_dtype == nullptr || !j_dtype->as_string(dtype_str)) {
        set_err(err, "missing/invalid 'dtype' in safetensors entry '" + std::string(tensor_name) + "'");
        return false;
    }
    const size_t elem_bytes = vector_dtype_bytes(dtype_str);
    if (elem_bytes == 0u) {
        set_err(err, "unsupported safetensors dtype '" + dtype_str + "' for '" + std::string(tensor_name) + "'");
        return false;
    }

    const JsonValue* j_shape = meta->find("shape");
    if (j_shape == nullptr || j_shape->kind != JsonValue::Kind::Array || j_shape->arr.empty()) {
        set_err(err, "missing/invalid 'shape' in safetensors entry '" + std::string(tensor_name) + "'");
        return false;
    }
    std::vector<uint64_t> shape;
    shape.reserve(j_shape->arr.size());
    uint64_t total_numel = 1ull;
    for (const auto& d : j_shape->arr) {
        uint64_t dv = 0ull;
        if (!d.as_u64(dv) || dv == 0ull) {
            set_err(err, "safetensors shape dimension must be a positive integer");
            return false;
        }
        if (!checked_mul_u64(total_numel, dv, total_numel)) {
            set_err(err, "safetensors shape element count overflow");
            return false;
        }
        shape.push_back(dv);
    }

    const JsonValue* j_offs = meta->find("data_offsets");
    if (j_offs == nullptr || j_offs->kind != JsonValue::Kind::Array || j_offs->arr.size() != 2u) {
        set_err(err, "missing/invalid 'data_offsets' in safetensors entry");
        return false;
    }
    uint64_t off_begin = 0ull;
    uint64_t off_end   = 0ull;
    if (!j_offs->arr[0].as_u64(off_begin) || !j_offs->arr[1].as_u64(off_end) || off_begin > off_end) {
        set_err(err, "invalid safetensors data_offsets range");
        return false;
    }
    const uint64_t data_base = 8ull + header_len;
    if (off_end > file_size - data_base) {
        set_err(err, "safetensors tensor data_offsets out of file bounds");
        return false;
    }
    uint64_t expected_bytes = 0ull;
    if (!checked_mul_u64(total_numel, static_cast<uint64_t>(elem_bytes), expected_bytes) ||
        (off_end - off_begin) != expected_bytes) {
        set_err(err, "safetensors tensor byte length does not match shape * dtype");
        return false;
    }

    uint64_t read_offset = data_base + off_begin;
    uint64_t read_count  = total_numel;
    if (shape.size() == 1u) {
        if (row_index >= 0) {
            set_err(err, "row selector specified for 1D safetensors tensor");
            return false;
        }
    } else if (shape.size() == 2u) {
        const uint64_t rows = shape[0];
        const uint64_t cols = shape[1];
        if (row_index < 0) {
            if (rows != 1ull) {
                set_err(err, "2D safetensors tensor requires explicit 'row' selector when rows > 1");
                return false;
            }
            read_count = cols;
        } else {
            if (static_cast<uint64_t>(row_index) >= rows) {
                set_err(err, "safetensors row selector out of bounds");
                return false;
            }
            uint64_t row_bytes = 0ull;
            uint64_t row_off   = 0ull;
            if (!checked_mul_u64(cols, static_cast<uint64_t>(elem_bytes), row_bytes) ||
                !checked_mul_u64(static_cast<uint64_t>(row_index), row_bytes, row_off)) {
                set_err(err, "safetensors row offset overflow");
                return false;
            }
            read_offset += row_off;
            read_count   = cols;
        }
    } else {
        set_err(err, "safetensors steering vector must be 1D or 2D");
        return false;
    }

    uint64_t read_bytes = 0ull;
    if (!checked_mul_u64(read_count, static_cast<uint64_t>(elem_bytes), read_bytes)) {
        set_err(err, "safetensors vector read size overflow");
        return false;
    }
    std::vector<uint8_t> raw(static_cast<size_t>(read_bytes));
    ifs.seekg(static_cast<std::streamoff>(read_offset), std::ios::beg);
    if (!ifs.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(read_bytes))) {
        set_err(err, "failed to read safetensors tensor payload");
        return false;
    }
    return decode_raw_buffer(raw.data(), static_cast<size_t>(read_count), dtype_str, out_values, err);
}

bool load_vector_from_raw_bin(const std::string& file_path,
                              std::string_view dtype_str,
                              size_t dim,
                              uint64_t offset_bytes,
                              std::vector<float>& out_values,
                              std::string* err) {
    if (dim == 0u) {
        set_err(err, "raw binary vector dim must be > 0");
        return false;
    }
    const size_t elem_bytes = vector_dtype_bytes(dtype_str);
    if (elem_bytes == 0u) {
        set_err(err, "unsupported raw binary vector dtype: '" + std::string(dtype_str) + "'");
        return false;
    }
    uint64_t need_bytes = 0ull;
    if (!checked_mul_u64(static_cast<uint64_t>(dim), static_cast<uint64_t>(elem_bytes), need_bytes)) {
        set_err(err, "raw binary vector size overflow");
        return false;
    }
    std::ifstream ifs(file_path, std::ios::binary | std::ios::ate);
    if (!ifs) {
        set_err(err, "failed to open raw vector file: " + file_path);
        return false;
    }
    const std::streamoff fsize_off = ifs.tellg();
    if (fsize_off < 0) {
        set_err(err, "failed to stat raw vector file: " + file_path);
        return false;
    }
    const uint64_t file_size = static_cast<uint64_t>(fsize_off);
    if (offset_bytes > file_size || need_bytes > file_size - offset_bytes) {
        set_err(err, "raw vector file too small for offset + dim * dtype: " + file_path);
        return false;
    }
    std::vector<uint8_t> raw(static_cast<size_t>(need_bytes));
    ifs.seekg(static_cast<std::streamoff>(offset_bytes), std::ios::beg);
    if (!ifs.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(need_bytes))) {
        set_err(err, "failed to read raw vector payload: " + file_path);
        return false;
    }
    return decode_raw_buffer(raw.data(), dim, dtype_str, out_values, err);
}

// -----------------------------------------------------------------------------
// CompiledPatchPlan
// -----------------------------------------------------------------------------
size_t CompiledPatchPlan::hbm_bytes_required(size_t max_batch) const noexcept {
    if (!active || total_rules == 0u || hidden_size == 0u) return 0u;
    const size_t steer_bytes = packed_steer_bf16.size() * sizeof(uint16_t);
    const size_t probe_bytes = packed_probe_bf16.size() * sizeof(uint16_t);
    const size_t gate_bytes  = max_batch * sizeof(float);
    const size_t hyst_bytes  = max_batch * static_cast<size_t>(total_rules) * sizeof(int32_t);
    return steer_bytes + probe_bytes + gate_bytes + hyst_bytes;
}

// -----------------------------------------------------------------------------
// RuntimePatchEngine
// -----------------------------------------------------------------------------
void RuntimePatchEngine::clear() noexcept {
    loaded_ = false;
    spec_   = RuntimePatchSpec{};
    plan_   = CompiledPatchPlan{};
    exact_static_names_.clear();
    wildcard_static_rule_indices_.clear();
}

bool RuntimePatchEngine::load_from_file(const std::string& json_path, std::string* err) {
    std::ifstream ifs(json_path, std::ios::binary);
    if (!ifs) {
        set_err(err, "failed to open patch JSON file: " + json_path);
        return false;
    }
    std::ostringstream ss;
    ss << ifs.rdbuf();
    if (ifs.bad()) {
        set_err(err, "I/O error reading patch JSON file: " + json_path);
        return false;
    }
    const std::string base_dir = std::filesystem::path(json_path).parent_path().string();
    return load_from_json_string(ss.str(), base_dir, err);
}

bool RuntimePatchEngine::load_from_json_string(std::string_view json_text,
                                               const std::string& base_dir,
                                               std::string* err) {
    clear();
    JsonValue root;
    if (!parse_json(json_text, root, err)) {
        return false;
    }
    if (root.kind != JsonValue::Kind::Object) {
        set_err(err, "patch JSON root must be an object");
        return false;
    }

    RuntimePatchSpec spec{};

    // 1. Validate format (`banz-patch-1` or `gaudium-patch-1`, fail-closed).
    std::string fmt_str;
    const JsonValue* j_fmt = root.find("format");
    if (j_fmt == nullptr || !j_fmt->as_string(fmt_str)) {
        set_err(err, "missing required string field 'format' (expected 'banz-patch-1' or 'gaudium-patch-1')");
        return false;
    }
    if (fmt_str == "banz-patch-1") {
        spec.format = PatchFormat::BanzPatch1;
    } else if (fmt_str == "gaudium-patch-1") {
        spec.format = PatchFormat::GaudiumPatch1;
    } else {
        set_err(err, "unsupported patch format '" + fmt_str + "' (expected 'banz-patch-1' or 'gaudium-patch-1')");
        return false;
    }

    if (const JsonValue* j_ver = root.find("version")) {
        uint32_t ver = 0u;
        if (!j_ver->as_u32(ver) || ver == 0u || ver > kMaxSupportedPatchVersion) {
            set_err(err, "unsupported patch version");
            return false;
        }
        spec.version = ver;
    }
    if (const JsonValue* j_name = root.find("name")) {
        if (!j_name->as_string(spec.name)) {
            set_err(err, "'name' must be a string");
            return false;
        }
    }

    // 2. Optional model_match constraints.
    if (const JsonValue* j_mm = root.find("model_match")) {
        if (j_mm->kind != JsonValue::Kind::Object) {
            set_err(err, "'model_match' must be an object");
            return false;
        }
        if (const JsonValue* j_h = j_mm->find("hidden_size")) {
            if (!j_h->as_u32(spec.model_match.hidden_size) || spec.model_match.hidden_size == 0u) {
                set_err(err, "'model_match.hidden_size' must be a positive integer");
                return false;
            }
            spec.model_match.has_hidden_size = true;
        }
        if (const JsonValue* j_l = j_mm->find("num_layers")) {
            if (!j_l->as_u32(spec.model_match.num_layers) || spec.model_match.num_layers == 0u) {
                set_err(err, "'model_match.num_layers' must be a positive integer");
                return false;
            }
            spec.model_match.has_num_layers = true;
        }
        if (const JsonValue* j_mid = j_mm->find("model_id")) {
            if (!j_mid->as_string(spec.model_match.model_id)) {
                set_err(err, "'model_match.model_id' must be a string");
                return false;
            }
        }
    }

    // 3. Parse named vectors (`vectors` and legacy `directions`).
    auto ingest_vector_entry = [&](const std::string& vec_name, const JsonValue& entry) -> bool {
        if (vec_name.empty()) {
            set_err(err, "vector name must not be empty");
            return false;
        }
        NamedVector nv{};
        nv.name = vec_name;

        // Shorthand: inline numeric array directly as value (`"refusal": [0.1, ...]`).
        if (entry.kind == JsonValue::Kind::Array) {
            if (entry.arr.empty()) {
                set_err(err, "inline vector '" + vec_name + "' must not be empty");
                return false;
            }
            nv.values.reserve(entry.arr.size());
            for (const auto& x : entry.arr) {
                float f = 0.0f;
                if (!x.as_float(f)) {
                    set_err(err, "non-finite/invalid element in inline vector '" + vec_name + "'");
                    return false;
                }
                nv.values.push_back(f);
            }
            spec.vectors[vec_name] = std::move(nv);
            return true;
        }

        if (entry.kind != JsonValue::Kind::Object) {
            set_err(err, "vector '" + vec_name + "' entry must be an object or array");
            return false;
        }

        bool want_normalize = false;
        if (const JsonValue* j_norm = entry.find("normalize")) {
            if (!j_norm->as_bool(want_normalize)) {
                set_err(err, "'normalize' must be a boolean for vector '" + vec_name + "'");
                return false;
            }
        }

        std::string source_str;
        if (const JsonValue* j_src = entry.find("source")) {
            if (!j_src->as_string(source_str)) {
                set_err(err, "'source' must be a string for vector '" + vec_name + "'");
                return false;
            }
            source_str = to_lower_ascii(trim_ascii(source_str));
        }

        const JsonValue* j_vals = entry.find("values");
        if (j_vals == nullptr) j_vals = entry.find("data");

        std::string path_str;
        const JsonValue* j_path = entry.find("path");
        if (j_path == nullptr) j_path = entry.find("file");
        const bool has_path = (j_path != nullptr);
        if (has_path && !j_path->as_string(path_str)) {
            set_err(err, "'path'/'file' must be a string for vector '" + vec_name + "'");
            return false;
        }

        bool is_inline = (source_str == "inline") || (source_str.empty() && j_vals != nullptr);
        bool is_safetensors = (source_str == "safetensors");
        if (!is_inline && !is_safetensors && has_path) {
            const std::string lo_path = to_lower_ascii(path_str);
            if (lo_path.size() >= 12u &&
                lo_path.compare(lo_path.size() - 12u, 12u, ".safetensors") == 0) {
                is_safetensors = true;
            }
        }

        if (is_inline) {
            if (j_vals == nullptr || j_vals->kind != JsonValue::Kind::Array || j_vals->arr.empty()) {
                set_err(err, "inline vector '" + vec_name + "' missing non-empty 'values' array");
                return false;
            }
            nv.values.reserve(j_vals->arr.size());
            for (const auto& x : j_vals->arr) {
                float f = 0.0f;
                if (!x.as_float(f)) {
                    set_err(err, "invalid numeric element in vector '" + vec_name + "'");
                    return false;
                }
                nv.values.push_back(f);
            }
            if (const JsonValue* j_dim = entry.find("dim")) {
                uint64_t dim = 0ull;
                if (!j_dim->as_u64(dim) || dim != nv.values.size()) {
                    set_err(err, "inline vector '" + vec_name + "' length does not match 'dim'");
                    return false;
                }
            }
        } else if (is_safetensors) {
            if (!has_path || path_str.empty()) {
                set_err(err, "safetensors vector '" + vec_name + "' missing 'file'/'path'");
                return false;
            }
            std::string tensor_key = vec_name;
            if (const JsonValue* j_t = entry.find("tensor")) {
                if (!j_t->as_string(tensor_key) || tensor_key.empty()) {
                    set_err(err, "'tensor' must be a non-empty string for vector '" + vec_name + "'");
                    return false;
                }
            } else if (const JsonValue* j_k = entry.find("key")) {
                if (!j_k->as_string(tensor_key) || tensor_key.empty()) {
                    set_err(err, "'key' must be a non-empty string for vector '" + vec_name + "'");
                    return false;
                }
            }
            int64_t row_idx = -1;
            if (const JsonValue* j_row = entry.find("row")) {
                if (!j_row->as_i64(row_idx) || row_idx < 0) {
                    set_err(err, "'row' must be a non-negative integer for vector '" + vec_name + "'");
                    return false;
                }
            } else if (const JsonValue* j_idx = entry.find("index")) {
                if (!j_idx->as_i64(row_idx) || row_idx < 0) {
                    set_err(err, "'index' must be a non-negative integer for vector '" + vec_name + "'");
                    return false;
                }
            }
            const std::string resolved = resolve_relative_path(base_dir, path_str);
            if (!load_vector_from_safetensors(resolved, tensor_key, nv.values, row_idx, err)) {
                return false;
            }
            if (const JsonValue* j_dim = entry.find("dim")) {
                uint64_t dim = 0ull;
                if (!j_dim->as_u64(dim) || dim != nv.values.size()) {
                    set_err(err, "safetensors vector '" + vec_name + "' dim mismatch");
                    return false;
                }
            }
        } else if (has_path) {
            // Raw binary `.bin` vector file.
            std::string dtype_str = "f32";
            if (const JsonValue* j_dt = entry.find("dtype")) {
                if (!j_dt->as_string(dtype_str)) {
                    set_err(err, "'dtype' must be a string for raw vector '" + vec_name + "'");
                    return false;
                }
            }
            uint64_t dim = 0ull;
            if (const JsonValue* j_dim = entry.find("dim")) {
                if (!j_dim->as_u64(dim) || dim == 0ull) {
                    set_err(err, "'dim' must be a positive integer for raw vector '" + vec_name + "'");
                    return false;
                }
            } else if (spec.model_match.has_hidden_size) {
                dim = spec.model_match.hidden_size;
            } else {
                set_err(err, "raw binary vector '" + vec_name + "' requires 'dim' (or model_match.hidden_size)");
                return false;
            }
            uint64_t offset_bytes = 0ull;
            if (const JsonValue* j_off = entry.find("offset_bytes")) {
                if (!j_off->as_u64(offset_bytes)) {
                    set_err(err, "'offset_bytes' must be a non-negative integer");
                    return false;
                }
            }
            const std::string resolved = resolve_relative_path(base_dir, path_str);
            if (!load_vector_from_raw_bin(resolved, dtype_str, static_cast<size_t>(dim),
                                          offset_bytes, nv.values, err)) {
                return false;
            }
        } else {
            set_err(err, "vector '" + vec_name + "' has no 'values', 'file', or 'path'");
            return false;
        }

        if (want_normalize) {
            if (!normalize_vector_inplace(nv.values, err)) return false;
            nv.normalized = true;
        }
        spec.vectors[vec_name] = std::move(nv);
        return true;
    };

    if (const JsonValue* j_vecs = root.find("vectors")) {
        if (j_vecs->kind != JsonValue::Kind::Object) {
            set_err(err, "'vectors' must be a JSON object");
            return false;
        }
        for (const auto& kv : j_vecs->obj) {
            if (!ingest_vector_entry(kv.first, kv.second)) return false;
        }
    }
    if (const JsonValue* j_dirs = root.find("directions")) {
        if (j_dirs->kind != JsonValue::Kind::Object) {
            set_err(err, "'directions' must be a JSON object");
            return false;
        }
        for (const auto& kv : j_dirs->obj) {
            if (spec.vectors.find(kv.first) == spec.vectors.end()) {
                if (!ingest_vector_entry(kv.first, kv.second)) return false;
            }
        }
    }

    // 4. Parse static post-load weight rules (`static_weights` / alias `weight_patches`).
    const JsonValue* j_static = root.find("static_weights");
    if (j_static == nullptr) j_static = root.find("weight_patches");
    if (j_static != nullptr) {
        if (j_static->kind != JsonValue::Kind::Array) {
            set_err(err, "'static_weights' must be an array");
            return false;
        }
        for (size_t ri = 0u; ri < j_static->arr.size(); ++ri) {
            const JsonValue& item = j_static->arr[ri];
            if (item.kind != JsonValue::Kind::Object) {
                set_err(err, "static_weights[" + std::to_string(ri) + "] must be an object");
                return false;
            }
            StaticWeightRule rule{};
            if (const JsonValue* j_id = item.find("id")) {
                if (!j_id->as_string(rule.id)) {
                    set_err(err, "static_weights rule 'id' must be a string");
                    return false;
                }
            } else {
                rule.id = "static_" + std::to_string(ri);
            }

            if (const JsonValue* j_op = item.find("op")) {
                std::string s;
                if (!j_op->as_string(s) || !parse_op(s, rule.op, err)) return false;
            } else if (const JsonValue* j_mode = item.find("mode")) {
                std::string s;
                if (!j_mode->as_string(s) || !parse_op(s, rule.op, err)) return false;
            }

            if (const JsonValue* j_axis = item.find("axis")) {
                std::string s;
                if (!j_axis->as_string(s) || !parse_axis(s, rule.axis, err)) return false;
            }
            if (const JsonValue* j_nm = item.find("norm_mode")) {
                std::string s;
                if (!j_nm->as_string(s) || !parse_norm_mode(s, rule.norm_mode, err)) return false;
            }

            if (const JsonValue* j_t = item.find("target")) {
                std::string pat;
                if (!j_t->as_string(pat) || pat.empty()) {
                    set_err(err, "static_weights rule 'target' must be a non-empty string");
                    return false;
                }
                rule.raw_targets.push_back(std::move(pat));
            }
            if (const JsonValue* j_ts = item.find("targets")) {
                if (j_ts->kind != JsonValue::Kind::Array || j_ts->arr.empty()) {
                    set_err(err, "static_weights rule 'targets' must be a non-empty string array");
                    return false;
                }
                for (const auto& t : j_ts->arr) {
                    std::string pat;
                    if (!t.as_string(pat) || pat.empty()) {
                        set_err(err, "static_weights 'targets' entries must be non-empty strings");
                        return false;
                    }
                    rule.raw_targets.push_back(std::move(pat));
                }
            }
            if (rule.raw_targets.empty()) {
                set_err(err, "static_weights rule '" + rule.id + "' missing 'target' or 'targets'");
                return false;
            }

            for (const auto& raw_pat : rule.raw_targets) {
                std::vector<std::string> expanded;
                if (!expand_layer_pattern(raw_pat, expanded, err)) return false;
                for (auto& name : expanded) {
                    if (name.find('*') != std::string::npos || name.find('?') != std::string::npos) {
                        rule.wildcard_targets.push_back(std::move(name));
                    } else {
                        rule.exact_targets.push_back(std::move(name));
                    }
                }
            }

            if (const JsonValue* j_layers = item.find("layers")) {
                bool all_l = false;
                if (!parse_layers_field(*j_layers, rule.layers, all_l, err)) return false;
                if (all_l) rule.layers.clear();
            }

            const JsonValue* j_vec = item.find("vector");
            if (j_vec == nullptr || !j_vec->as_string(rule.vector_name) || rule.vector_name.empty()) {
                set_err(err, "static_weights rule '" + rule.id + "' missing string 'vector'");
                return false;
            }
            if (spec.vectors.find(rule.vector_name) == spec.vectors.end()) {
                set_err(err, "static_weights rule '" + rule.id + "' references unknown vector '" +
                                 rule.vector_name + "'");
                return false;
            }

            const JsonValue* j_str = item.find("strength");
            if (j_str == nullptr) j_str = item.find("alpha");
            if (j_str == nullptr) j_str = item.find("scale");
            if (j_str != nullptr && !j_str->as_float(rule.strength)) {
                set_err(err, "static_weights rule '" + rule.id + "' has non-finite strength");
                return false;
            }

            if (const JsonValue* j_pn = item.find("preserve_norm")) {
                if (!j_pn->as_bool(rule.preserve_norm)) {
                    set_err(err, "static_weights rule '" + rule.id + "' 'preserve_norm' must be bool");
                    return false;
                }
            }

            spec.static_weights.push_back(std::move(rule));
        }
    }

    // 5. Parse dynamic activation steering rules (`dynamic_rules` / aliases).
    const JsonValue* j_dyn = root.find("dynamic_rules");
    if (j_dyn == nullptr) j_dyn = root.find("dynamic_activations");
    if (j_dyn == nullptr) j_dyn = root.find("activation_patches");
    if (j_dyn == nullptr) j_dyn = root.find("steering");
    if (j_dyn != nullptr) {
        if (j_dyn->kind != JsonValue::Kind::Array) {
            set_err(err, "'dynamic_rules' must be an array");
            return false;
        }
        for (size_t ri = 0u; ri < j_dyn->arr.size(); ++ri) {
            const JsonValue& item = j_dyn->arr[ri];
            if (item.kind != JsonValue::Kind::Object) {
                set_err(err, "dynamic_rules[" + std::to_string(ri) + "] must be an object");
                return false;
            }
            DynamicSteeringRule rule{};
            if (const JsonValue* j_id = item.find("id")) {
                if (!j_id->as_string(rule.id)) {
                    set_err(err, "dynamic rule 'id' must be a string");
                    return false;
                }
            } else {
                rule.id = "dyn_" + std::to_string(ri);
            }

            if (const JsonValue* j_op = item.find("op")) {
                std::string s;
                if (!j_op->as_string(s) || !parse_op(s, rule.op, err)) return false;
            } else if (const JsonValue* j_mode = item.find("mode")) {
                std::string s;
                if (!j_mode->as_string(s) || !parse_op(s, rule.op, err)) return false;
            }

            if (const JsonValue* j_hook = item.find("hook")) {
                std::string s;
                if (!j_hook->as_string(s) || !parse_hook(s, rule.hook, err)) return false;
            }
            if (const JsonValue* j_scope = item.find("scope")) {
                std::string s;
                if (!j_scope->as_string(s) || !parse_scope(s, rule.scope, err)) return false;
            }

            const JsonValue* j_layers = item.find("layers");
            if (j_layers == nullptr) {
                set_err(err, "dynamic rule '" + rule.id + "' missing required 'layers'");
                return false;
            }
            if (!parse_layers_field(*j_layers, rule.layers, rule.all_layers, err)) {
                return false;
            }

            const JsonValue* j_vec = item.find("vector");
            if (j_vec == nullptr || !j_vec->as_string(rule.vector_name) || rule.vector_name.empty()) {
                set_err(err, "dynamic rule '" + rule.id + "' missing string 'vector'");
                return false;
            }
            if (spec.vectors.find(rule.vector_name) == spec.vectors.end()) {
                set_err(err, "dynamic rule '" + rule.id + "' references unknown vector '" +
                                 rule.vector_name + "'");
                return false;
            }

            const JsonValue* j_str = item.find("strength");
            if (j_str == nullptr) j_str = item.find("alpha");
            if (j_str == nullptr) j_str = item.find("scale");
            if (j_str != nullptr && !j_str->as_float(rule.strength)) {
                set_err(err, "dynamic rule '" + rule.id + "' has non-finite strength");
                return false;
            }
            if (const JsonValue* j_def = item.find("default_strength")) {
                if (!j_def->as_float(rule.default_strength)) {
                    set_err(err, "dynamic rule '" + rule.id + "' has non-finite default_strength");
                    return false;
                }
            }
            if (const JsonValue* j_pn = item.find("preserve_norm")) {
                if (!j_pn->as_bool(rule.preserve_norm)) {
                    set_err(err, "dynamic rule '" + rule.id + "' 'preserve_norm' must be bool");
                    return false;
                }
            }
            if (const JsonValue* j_hc = item.find("hc_all_streams")) {
                if (!j_hc->as_bool(rule.hc_all_streams)) {
                    set_err(err, "dynamic rule '" + rule.id + "' 'hc_all_streams' must be bool");
                    return false;
                }
            }

            // Probe condition: supports BOTH `when: { probe, gt|lt, hysteresis }` AND
            // `probe: { vector, bias, threshold_on, threshold_off, gate_mode }`.
            const JsonValue* j_when  = item.find("when");
            const JsonValue* j_probe = item.find("probe");
            if (j_when != nullptr && j_probe != nullptr) {
                set_err(err, "dynamic rule '" + rule.id + "' cannot specify both 'when' and 'probe'");
                return false;
            }
            if (j_when != nullptr) {
                if (j_when->kind != JsonValue::Kind::Object) {
                    set_err(err, "dynamic rule '" + rule.id + "' 'when' must be an object");
                    return false;
                }
                rule.probe.enabled = true;
                const JsonValue* j_pv = j_when->find("probe");
                if (j_pv == nullptr) j_pv = j_when->find("vector");
                if (j_pv == nullptr || !j_pv->as_string(rule.probe.vector_name) ||
                    rule.probe.vector_name.empty()) {
                    set_err(err, "dynamic rule '" + rule.id + "' 'when' missing probe vector name");
                    return false;
                }
                if (spec.vectors.find(rule.probe.vector_name) == spec.vectors.end()) {
                    set_err(err, "dynamic rule '" + rule.id + "' references unknown probe vector '" +
                                     rule.probe.vector_name + "'");
                    return false;
                }
                const JsonValue* j_gt = j_when->find("gt");
                const JsonValue* j_lt = j_when->find("lt");
                if ((j_gt == nullptr) == (j_lt == nullptr)) {
                    set_err(err, "dynamic rule '" + rule.id + "' 'when' must specify exactly one of 'gt' or 'lt'");
                    return false;
                }
                float hyst = 0.0f;
                if (const JsonValue* j_hyst = j_when->find("hysteresis")) {
                    if (!j_hyst->as_float(hyst) || hyst < 0.0f) {
                        set_err(err, "dynamic rule '" + rule.id + "' 'hysteresis' must be finite >= 0");
                        return false;
                    }
                }
                if (const JsonValue* j_bias = j_when->find("bias")) {
                    if (!j_bias->as_float(rule.probe.bias)) {
                        set_err(err, "dynamic rule '" + rule.id + "' 'when.bias' must be finite");
                        return false;
                    }
                }
                if (const JsonValue* j_gm = j_when->find("gate_mode")) {
                    std::string s;
                    if (!j_gm->as_string(s) || !parse_gate_mode(s, rule.probe.gate_mode, err)) {
                        return false;
                    }
                }
                rule.probe.hysteresis = hyst;
                if (j_gt != nullptr) {
                    float thr = 0.0f;
                    if (!j_gt->as_float(thr)) {
                        set_err(err, "dynamic rule '" + rule.id + "' 'when.gt' must be finite");
                        return false;
                    }
                    rule.probe.compare = ProbeCompare::GreaterThan;
                    rule.probe.thr_on  = thr;
                    rule.probe.thr_off = thr - hyst;
                } else {
                    float thr = 0.0f;
                    if (!j_lt->as_float(thr)) {
                        set_err(err, "dynamic rule '" + rule.id + "' 'when.lt' must be finite");
                        return false;
                    }
                    rule.probe.compare = ProbeCompare::LessThan;
                    rule.probe.thr_on  = thr;
                    rule.probe.thr_off = thr + hyst;
                }
            } else if (j_probe != nullptr) {
                if (j_probe->kind != JsonValue::Kind::Object) {
                    set_err(err, "dynamic rule '" + rule.id + "' 'probe' must be an object");
                    return false;
                }
                rule.probe.enabled = true;
                const JsonValue* j_pv = j_probe->find("vector");
                if (j_pv == nullptr) j_pv = j_probe->find("probe");
                if (j_pv == nullptr || !j_pv->as_string(rule.probe.vector_name) ||
                    rule.probe.vector_name.empty()) {
                    set_err(err, "dynamic rule '" + rule.id + "' 'probe' missing 'vector'");
                    return false;
                }
                if (spec.vectors.find(rule.probe.vector_name) == spec.vectors.end()) {
                    set_err(err, "dynamic rule '" + rule.id + "' references unknown probe vector '" +
                                     rule.probe.vector_name + "'");
                    return false;
                }
                if (const JsonValue* j_bias = j_probe->find("bias")) {
                    if (!j_bias->as_float(rule.probe.bias)) {
                        set_err(err, "dynamic rule '" + rule.id + "' 'probe.bias' must be finite");
                        return false;
                    }
                }
                const JsonValue* j_on  = j_probe->find("threshold_on");
                const JsonValue* j_off = j_probe->find("threshold_off");
                if (j_on == nullptr || !j_on->as_float(rule.probe.thr_on)) {
                    set_err(err, "dynamic rule '" + rule.id + "' 'probe' missing finite 'threshold_on'");
                    return false;
                }
                if (j_off != nullptr) {
                    if (!j_off->as_float(rule.probe.thr_off)) {
                        set_err(err, "dynamic rule '" + rule.id + "' 'probe.threshold_off' must be finite");
                        return false;
                    }
                } else {
                    rule.probe.thr_off = rule.probe.thr_on;
                }
                if (rule.probe.thr_off > rule.probe.thr_on) {
                    set_err(err, "dynamic rule '" + rule.id + "' probe threshold_off > threshold_on");
                    return false;
                }
                rule.probe.compare    = ProbeCompare::GreaterThanOrEqual;
                rule.probe.hysteresis = rule.probe.thr_on - rule.probe.thr_off;
                if (const JsonValue* j_gm = j_probe->find("gate_mode")) {
                    std::string s;
                    if (!j_gm->as_string(s) || !parse_gate_mode(s, rule.probe.gate_mode, err)) {
                        return false;
                    }
                }
            }

            spec.dynamic_rules.push_back(std::move(rule));
        }
    }

    // Build fast O(1) lookup index for static weight matching.
    for (size_t i = 0u; i < spec.static_weights.size(); ++i) {
        const auto& r = spec.static_weights[i];
        for (const auto& exact : r.exact_targets) {
            exact_static_names_.insert(exact);
        }
        if (!r.wildcard_targets.empty()) {
            wildcard_static_rule_indices_.push_back(i);
        }
    }

    spec_   = std::move(spec);
    loaded_ = true;
    return true;
}

bool RuntimePatchEngine::validate_for_model(uint32_t hidden_size,
                                            uint32_t num_layers,
                                            std::string* err) const {
    if (!loaded_) return true;
    if (hidden_size == 0u || num_layers == 0u) {
        set_err(err, "model hidden_size and num_layers must be > 0");
        return false;
    }
    if (spec_.model_match.has_hidden_size && spec_.model_match.hidden_size != hidden_size) {
        set_err(err, "patch model_match.hidden_size (" + std::to_string(spec_.model_match.hidden_size) +
                         ") does not match model (" + std::to_string(hidden_size) + ")");
        return false;
    }
    if (spec_.model_match.has_num_layers && spec_.model_match.num_layers != num_layers) {
        set_err(err, "patch model_match.num_layers (" + std::to_string(spec_.model_match.num_layers) +
                         ") does not match model (" + std::to_string(num_layers) + ")");
        return false;
    }
    for (const auto& rule : spec_.dynamic_rules) {
        const auto it = spec_.vectors.find(rule.vector_name);
        if (it == spec_.vectors.end() || it->second.values.size() != hidden_size) {
            set_err(err, "dynamic rule '" + rule.id + "' vector '" + rule.vector_name +
                             "' dimension mismatch (expected " + std::to_string(hidden_size) + ")");
            return false;
        }
        if (rule.probe.enabled) {
            const auto pit = spec_.vectors.find(rule.probe.vector_name);
            if (pit == spec_.vectors.end() || pit->second.values.size() != hidden_size) {
                set_err(err, "dynamic rule '" + rule.id + "' probe vector '" +
                                 rule.probe.vector_name + "' dimension mismatch");
                return false;
            }
        }
        if (!rule.all_layers) {
            for (uint32_t l : rule.layers) {
                if (l >= num_layers) {
                    set_err(err, "dynamic rule '" + rule.id + "' layer " + std::to_string(l) +
                                     " out of range [0, " + std::to_string(num_layers) + ")");
                    return false;
                }
            }
        }
    }
    return true;
}

bool RuntimePatchEngine::compile_for_model(uint32_t hidden_size,
                                           uint32_t num_layers,
                                           std::string* err) {
    plan_ = CompiledPatchPlan{};
    if (!loaded_) {
        return true;  // 0.00 ms, 0 bytes HBM when no patch is loaded.
    }
    if (!validate_for_model(hidden_size, num_layers, err)) {
        return false;
    }
    if (spec_.dynamic_rules.empty()) {
        return true;  // Static-only patch: zero dynamic kernel dispatches!
    }

    CompiledPatchPlan plan{};
    plan.active      = true;
    plan.hidden_size = hidden_size;
    plan.num_layers  = num_layers;
    plan.by_layer.resize(num_layers);

    std::unordered_map<std::string, uint32_t> steer_vec_map;
    std::unordered_map<std::string, uint32_t> probe_vec_map;

    auto intern_vector = [&](const std::string& name,
                             bool force_unit,
                             std::unordered_map<std::string, uint32_t>& table,
                             std::vector<float>& packed_f32,
                             std::vector<uint16_t>& packed_bf16,
                             uint32_t& out_idx) -> bool {
        const std::string key = (force_unit ? "U:" : "R:") + name;
        const auto it = table.find(key);
        if (it != table.end()) {
            out_idx = it->second;
            return true;
        }
        const auto vit = spec_.vectors.find(name);
        if (vit == spec_.vectors.end() || vit->second.values.size() != hidden_size) {
            set_err(err, "missing or wrong-sized vector '" + name + "' during compile");
            return false;
        }
        std::vector<float> vals = vit->second.values;
        if (force_unit && !vit->second.normalized) {
            if (!normalize_vector_inplace(vals, err)) return false;
        }
        const uint32_t idx = static_cast<uint32_t>(packed_f32.size() / hidden_size);
        packed_f32.insert(packed_f32.end(), vals.begin(), vals.end());
        packed_bf16.reserve(packed_bf16.size() + hidden_size);
        for (float f : vals) {
            packed_bf16.push_back(f32_to_bf16_rtne(f));
        }
        table.emplace(key, idx);
        out_idx = idx;
        return true;
    };

    uint32_t next_rule_slot = 0u;
    for (const auto& rule : spec_.dynamic_rules) {
        uint32_t steer_idx = 0u;
        const bool need_unit = (rule.op == PatchOp::ProjectOut);
        if (!intern_vector(rule.vector_name, need_unit, steer_vec_map,
                           plan.packed_steer_f32, plan.packed_steer_bf16, steer_idx)) {
            return false;
        }
        int32_t probe_idx = -1;
        if (rule.probe.enabled) {
            uint32_t pidx = 0u;
            if (!intern_vector(rule.probe.vector_name, false, probe_vec_map,
                               plan.packed_probe_f32, plan.packed_probe_bf16, pidx)) {
                return false;
            }
            probe_idx = static_cast<int32_t>(pidx);
        }

        uint32_t flags = 0u;
        if (rule.op == PatchOp::Add) flags |= kSteerFlagOpAdd;
        if (rule.preserve_norm) flags |= kSteerFlagPreserveNorm;
        if (rule.probe.enabled) flags |= kSteerFlagUseProbe;
        if (rule.probe.enabled && rule.probe.gate_mode == GateMode::Ramp) flags |= kSteerFlagRampGate;
        if (rule.probe.enabled && rule.probe.compare == ProbeCompare::LessThan) flags |= kSteerFlagCmpLessThan;
        if (rule.hc_all_streams) flags |= kSteerFlagHcAllStreams;

        float inv_span = 0.0f;
        if (rule.probe.enabled) {
            const float span = std::fabs(rule.probe.thr_on - rule.probe.thr_off);
            if (span > 1e-12f) inv_span = 1.0f / span;
        }

        std::vector<uint32_t> target_layers;
        if (rule.all_layers) {
            target_layers.resize(num_layers);
            std::iota(target_layers.begin(), target_layers.end(), 0u);
        } else {
            target_layers = rule.layers;
        }

        for (uint32_t l : target_layers) {
            CompiledLayerDispatch d{};
            d.layer_idx        = l;
            d.rule_slot_idx    = next_rule_slot++;
            d.hook             = rule.hook;
            d.op               = rule.op;
            d.scope            = rule.scope;
            d.probe_compare    = rule.probe.compare;
            d.gate_mode        = rule.probe.gate_mode;
            d.steer_vec_idx    = steer_idx;
            d.probe_vec_idx    = probe_idx;
            d.kernel_flags     = flags;
            d.strength         = rule.strength;
            d.default_strength = rule.default_strength;
            d.probe_bias       = rule.probe.bias;
            d.thr_on           = rule.probe.thr_on;
            d.thr_off          = rule.probe.thr_off;
            d.inv_span         = inv_span;
            plan.by_layer[l].push_back(d);
        }
    }
    plan.total_rules = next_rule_slot;
    plan_ = std::move(plan);
    return true;
}

bool RuntimePatchEngine::matches_static_weight(std::string_view tensor_name) const noexcept {
    if (!loaded_ || spec_.static_weights.empty()) return false;
    if (!exact_static_names_.empty() &&
        exact_static_names_.find(std::string(tensor_name)) != exact_static_names_.end()) {
        return true;
    }
    for (size_t idx : wildcard_static_rule_indices_) {
        if (static_rule_matches_tensor(spec_.static_weights[idx], tensor_name)) {
            return true;
        }
    }
    return false;
}

bool RuntimePatchEngine::apply_static_weight(const StaticWeightView& view,
                                             StaticPatchStats* out_stats,
                                             std::string* err) const {
    if (out_stats != nullptr) *out_stats = StaticPatchStats{};
    if (!loaded_ || spec_.static_weights.empty()) return true;

    std::vector<const StaticWeightRule*> matched;
    for (const auto& rule : spec_.static_weights) {
        if (static_rule_matches_tensor(rule, view.name)) {
            matched.push_back(&rule);
        }
    }
    if (matched.empty()) return true;

    if (view.data == nullptr || view.rows == 0u || view.cols == 0u) {
        set_err(err, "invalid StaticWeightView buffer or zero dimensions");
        return false;
    }
    const size_t global_rows = (view.global_rows == 0u) ? view.rows : view.global_rows;
    const size_t global_cols = (view.global_cols == 0u) ? view.cols : view.global_cols;
    if (view.row_offset + view.rows > global_rows || view.col_offset + view.cols > global_cols) {
        set_err(err, "StaticWeightView shard offset + local size exceeds global shape");
        return false;
    }

    const bool is_fp8 = (view.dtype == WeightDType::FP8_E4M3 || view.dtype == WeightDType::FP8_E4M3FNUZ);
    const bool fnuz   = (view.dtype == WeightDType::FP8_E4M3FNUZ);
    const size_t bsz  = (view.block_size == 0u) ? 128u : static_cast<size_t>(view.block_size);
    const size_t n_br = (view.rows + bsz - 1u) / bsz;
    const size_t n_bc = (view.cols + bsz - 1u) / bsz;

    if (is_fp8 && view.scale_mode != ScaleMode::None) {
        if (view.scale_inv == nullptr) {
            set_err(err, "FP8 static weight requires non-null scale_inv buffer");
            return false;
        }
        size_t need_scales = 0u;
        if (view.scale_mode == ScaleMode::PerTensor) need_scales = 1u;
        else if (view.scale_mode == ScaleMode::PerRowN) need_scales = view.rows;
        else if (view.scale_mode == ScaleMode::Block128x128) need_scales = n_br * n_bc;
        if (view.scale_count < need_scales) {
            set_err(err, "FP8 scale_inv count too small for matrix shape");
            return false;
        }
    }

    const size_t numel = view.rows * view.cols;
    std::vector<double> w(numel, 0.0);

    // 1. Dequantize host staging tensor into FP64 working buffer.
    switch (view.dtype) {
        case WeightDType::BF16: {
            const auto* src = static_cast<const uint16_t*>(view.data);
            for (size_t i = 0u; i < numel; ++i) w[i] = static_cast<double>(bf16_to_f32(src[i]));
            break;
        }
        case WeightDType::FP16: {
            const auto* src = static_cast<const uint16_t*>(view.data);
            for (size_t i = 0u; i < numel; ++i) w[i] = static_cast<double>(fp16_to_f32(src[i]));
            break;
        }
        case WeightDType::FP32: {
            const auto* src = static_cast<const float*>(view.data);
            for (size_t i = 0u; i < numel; ++i) w[i] = static_cast<double>(src[i]);
            break;
        }
        case WeightDType::FP8_E4M3:
        case WeightDType::FP8_E4M3FNUZ: {
            const auto* src = static_cast<const uint8_t*>(view.data);
            for (size_t r = 0u; r < view.rows; ++r) {
                const size_t br = r / bsz;
                for (size_t c = 0u; c < view.cols; ++c) {
                    double sc = 1.0;
                    if (view.scale_mode == ScaleMode::PerTensor) {
                        sc = static_cast<double>(view.scale_inv[0]);
                    } else if (view.scale_mode == ScaleMode::PerRowN) {
                        sc = static_cast<double>(view.scale_inv[r]);
                    } else if (view.scale_mode == ScaleMode::Block128x128) {
                        sc = static_cast<double>(view.scale_inv[br * n_bc + (c / bsz)]);
                    }
                    const size_t idx = r * view.cols + c;
                    w[idx] = static_cast<double>(fp8_e4m3_to_f32(src[idx], fnuz)) * sc;
                }
            }
            break;
        }
    }

    // Track original norms for verification & post-quantization norm calibration.
    std::vector<double> orig_row_norms(view.rows, 0.0);
    double orig_frob_norm2 = 0.0;
    for (size_t r = 0u; r < view.rows; ++r) {
        double rn2 = 0.0;
        const size_t base = r * view.cols;
        for (size_t c = 0u; c < view.cols; ++c) {
            rn2 += w[base + c] * w[base + c];
        }
        orig_row_norms[r] = std::sqrt(rn2);
        orig_frob_norm2 += rn2;
    }
    const double orig_frob_norm = std::sqrt(orig_frob_norm2);

    bool any_preserve_row  = false;
    bool any_preserve_frob = false;
    double max_pre_err = 0.0;

    // 2. Apply each matching static weight rule in order.
    for (const StaticWeightRule* rule : matched) {
        const auto vit = spec_.vectors.find(rule->vector_name);
        if (vit == spec_.vectors.end()) {
            set_err(err, "static rule references missing vector '" + rule->vector_name + "'");
            return false;
        }
        const std::vector<float>& raw_vec = vit->second.values;
        const size_t expected_dim = (rule->axis == WeightAxis::Out) ? global_rows : global_cols;
        if (raw_vec.size() != expected_dim) {
            set_err(err, "vector '" + rule->vector_name + "' length (" + std::to_string(raw_vec.size()) +
                             ") != weight axis dimension (" + std::to_string(expected_dim) +
                             ") for tensor '" + std::string(view.name) + "'");
            return false;
        }

        // Snapshot pre-rule norms for exact preserve_norm.
        std::vector<double> pre_row_norm(view.rows, 0.0);
        std::vector<double> pre_col_norm(view.cols, 0.0);
        double pre_frob = 0.0;
        if (rule->preserve_norm) {
            if (rule->norm_mode == NormMode::Frobenius) {
                any_preserve_frob = true;
                double s2 = 0.0;
                for (double v : w) s2 += v * v;
                pre_frob = std::sqrt(s2);
            } else if (rule->axis == WeightAxis::Out) {
                any_preserve_row = true;
                for (size_t r = 0u; r < view.rows; ++r) {
                    double s2 = 0.0;
                    const size_t base = r * view.cols;
                    for (size_t c = 0u; c < view.cols; ++c) s2 += w[base + c] * w[base + c];
                    pre_row_norm[r] = std::sqrt(s2);
                }
            } else {
                for (size_t c = 0u; c < view.cols; ++c) {
                    double s2 = 0.0;
                    for (size_t r = 0u; r < view.rows; ++r) {
                        const double v = w[r * view.cols + c];
                        s2 += v * v;
                    }
                    pre_col_norm[c] = std::sqrt(s2);
                }
            }
        }

        // Prepare vector in FP64 (unit-normalized for ProjectOut).
        std::vector<double> v(raw_vec.size());
        double v_norm2 = 0.0;
        for (size_t i = 0u; i < raw_vec.size(); ++i) {
            v[i] = static_cast<double>(raw_vec[i]);
            v_norm2 += v[i] * v[i];
        }
        if (rule->op == PatchOp::ProjectOut) {
            const double vn = std::sqrt(v_norm2);
            if (!(vn > 1e-12) || !std::isfinite(vn)) {
                set_err(err, "zero-norm vector in project_out rule '" + rule->id + "'");
                return false;
            }
            const double inv_vn = 1.0 / vn;
            for (double& x : v) x *= inv_vn;
        }

        const double s = static_cast<double>(rule->strength);
        if (rule->op == PatchOp::ProjectOut) {
            if (rule->axis == WeightAxis::Out) {
                // W' = (I - s * v * v^T) * W
                std::vector<double> col_dots(view.cols, 0.0);
                for (size_t r = 0u; r < view.rows; ++r) {
                    const double vr = v[view.row_offset + r];
                    const size_t base = r * view.cols;
                    for (size_t c = 0u; c < view.cols; ++c) {
                        col_dots[c] += vr * w[base + c];
                    }
                }
                for (size_t r = 0u; r < view.rows; ++r) {
                    const double sv = s * v[view.row_offset + r];
                    const size_t base = r * view.cols;
                    for (size_t c = 0u; c < view.cols; ++c) {
                        w[base + c] -= sv * col_dots[c];
                    }
                }
            } else {
                // W' = W * (I - s * v * v^T)
                for (size_t r = 0u; r < view.rows; ++r) {
                    const size_t base = r * view.cols;
                    double dot = 0.0;
                    for (size_t c = 0u; c < view.cols; ++c) {
                        dot += w[base + c] * v[view.col_offset + c];
                    }
                    const double sdot = s * dot;
                    for (size_t c = 0u; c < view.cols; ++c) {
                        w[base + c] -= sdot * v[view.col_offset + c];
                    }
                }
            }
        } else {
            // PatchOp::Add
            if (rule->axis == WeightAxis::Out) {
                for (size_t r = 0u; r < view.rows; ++r) {
                    const double delta = s * v[view.row_offset + r];
                    const size_t base = r * view.cols;
                    for (size_t c = 0u; c < view.cols; ++c) w[base + c] += delta;
                }
            } else {
                for (size_t r = 0u; r < view.rows; ++r) {
                    const size_t base = r * view.cols;
                    for (size_t c = 0u; c < view.cols; ++c) {
                        w[base + c] += s * v[view.col_offset + c];
                    }
                }
            }
        }

        // Exact FP64 norm preservation.
        if (rule->preserve_norm) {
            if (rule->norm_mode == NormMode::Frobenius) {
                double s2 = 0.0;
                for (double val : w) s2 += val * val;
                const double post = std::sqrt(s2);
                if (post > 1e-12 && pre_frob > 1e-12) {
                    const double gain = pre_frob / post;
                    for (double& val : w) val *= gain;
                    double chk2 = 0.0;
                    for (double val : w) chk2 += val * val;
                    const double rel = std::abs(std::sqrt(chk2) - pre_frob) / pre_frob;
                    max_pre_err = std::max(max_pre_err, rel);
                }
            } else if (rule->axis == WeightAxis::Out) {
                for (size_t r = 0u; r < view.rows; ++r) {
                    const size_t base = r * view.cols;
                    double s2 = 0.0;
                    for (size_t c = 0u; c < view.cols; ++c) s2 += w[base + c] * w[base + c];
                    const double post = std::sqrt(s2);
                    if (post > 1e-12 && pre_row_norm[r] > 1e-12) {
                        const double gain = pre_row_norm[r] / post;
                        double chk2 = 0.0;
                        for (size_t c = 0u; c < view.cols; ++c) {
                            w[base + c] *= gain;
                            chk2 += w[base + c] * w[base + c];
                        }
                        const double rel = std::abs(std::sqrt(chk2) - pre_row_norm[r]) / pre_row_norm[r];
                        max_pre_err = std::max(max_pre_err, rel);
                    }
                }
            } else {
                for (size_t c = 0u; c < view.cols; ++c) {
                    double s2 = 0.0;
                    for (size_t r = 0u; r < view.rows; ++r) {
                        const double val = w[r * view.cols + c];
                        s2 += val * val;
                    }
                    const double post = std::sqrt(s2);
                    if (post > 1e-12 && pre_col_norm[c] > 1e-12) {
                        const double gain = pre_col_norm[c] / post;
                        double chk2 = 0.0;
                        for (size_t r = 0u; r < view.rows; ++r) {
                            w[r * view.cols + c] *= gain;
                            chk2 += w[r * view.cols + c] * w[r * view.cols + c];
                        }
                        const double rel = std::abs(std::sqrt(chk2) - pre_col_norm[c]) / pre_col_norm[c];
                        max_pre_err = std::max(max_pre_err, rel);
                    }
                }
            }
        }
    }

    // 3. Requantize back into host staging buffer (updating FP8 scale_inv in-place!).
    double max_post_err = 0.0;
    const double fp8_max = 240.0;  // Gaudi 2 FP8_143 & FNUZ max finite (exp==15 reserved on IEEE FP8_143)

    switch (view.dtype) {
        case WeightDType::FP32: {
            auto* dst = static_cast<float*>(view.data);
            for (size_t i = 0u; i < numel; ++i) dst[i] = static_cast<float>(w[i]);
            if (any_preserve_row) {
                for (size_t r = 0u; r < view.rows; ++r) {
                    if (!(orig_row_norms[r] > 1e-12)) continue;
                    double s2 = 0.0;
                    for (size_t c = 0u; c < view.cols; ++c) {
                        const double v = static_cast<double>(dst[r * view.cols + c]);
                        s2 += v * v;
                    }
                    max_post_err = std::max(max_post_err,
                                            std::abs(std::sqrt(s2) - orig_row_norms[r]) / orig_row_norms[r]);
                }
            } else if (any_preserve_frob && orig_frob_norm > 1e-12) {
                double s2 = 0.0;
                for (size_t i = 0u; i < numel; ++i) {
                    const double v = static_cast<double>(dst[i]);
                    s2 += v * v;
                }
                max_post_err = std::abs(std::sqrt(s2) - orig_frob_norm) / orig_frob_norm;
            }
            break;
        }
        case WeightDType::BF16: {
            auto* dst = static_cast<uint16_t*>(view.data);
            for (size_t i = 0u; i < numel; ++i) {
                dst[i] = f32_to_bf16_rtne(static_cast<float>(w[i]));
            }
            if (any_preserve_row) {
                for (size_t r = 0u; r < view.rows; ++r) {
                    if (!(orig_row_norms[r] > 1e-12)) continue;
                    const size_t base = r * view.cols;
                    polish_bf16_slice_norm(dst + base, w.data() + base, view.cols,
                                           orig_row_norms[r] * orig_row_norms[r]);
                    double s2 = 0.0;
                    for (size_t c = 0u; c < view.cols; ++c) {
                        const double q = static_cast<double>(bf16_to_f32(dst[base + c]));
                        s2 += q * q;
                    }
                    max_post_err = std::max(max_post_err,
                                            std::abs(std::sqrt(s2) - orig_row_norms[r]) / orig_row_norms[r]);
                }
            } else if (any_preserve_frob && orig_frob_norm > 1e-12) {
                polish_bf16_slice_norm(dst, w.data(), numel, orig_frob_norm * orig_frob_norm);
                double s2 = 0.0;
                for (size_t i = 0u; i < numel; ++i) {
                    const double q = static_cast<double>(bf16_to_f32(dst[i]));
                    s2 += q * q;
                }
                max_post_err = std::abs(std::sqrt(s2) - orig_frob_norm) / orig_frob_norm;
            }
            break;
        }
        case WeightDType::FP16: {
            auto* dst = static_cast<uint16_t*>(view.data);
            for (size_t i = 0u; i < numel; ++i) {
                dst[i] = f32_to_fp16_rtne(static_cast<float>(w[i]));
            }
            if (any_preserve_row) {
                for (size_t r = 0u; r < view.rows; ++r) {
                    if (!(orig_row_norms[r] > 1e-12)) continue;
                    double s2 = 0.0;
                    for (size_t c = 0u; c < view.cols; ++c) {
                        const double q = static_cast<double>(fp16_to_f32(dst[r * view.cols + c]));
                        s2 += q * q;
                    }
                    max_post_err = std::max(max_post_err,
                                            std::abs(std::sqrt(s2) - orig_row_norms[r]) / orig_row_norms[r]);
                }
            } else if (any_preserve_frob && orig_frob_norm > 1e-12) {
                double s2 = 0.0;
                for (size_t i = 0u; i < numel; ++i) {
                    const double q = static_cast<double>(fp16_to_f32(dst[i]));
                    s2 += q * q;
                }
                max_post_err = std::abs(std::sqrt(s2) - orig_frob_norm) / orig_frob_norm;
            }
            break;
        }
        case WeightDType::FP8_E4M3:
        case WeightDType::FP8_E4M3FNUZ: {
            auto* dst = static_cast<uint8_t*>(view.data);
            if (view.scale_mode == ScaleMode::PerRowN) {
                for (size_t r = 0u; r < view.rows; ++r) {
                    const size_t base = r * view.cols;
                    double amax = 0.0;
                    for (size_t c = 0u; c < view.cols; ++c) {
                        amax = std::max(amax, std::abs(w[base + c]));
                    }
                    double sc = (amax > 0.0) ? (amax / fp8_max) : 1.0;
                    const double inv_sc = (amax > 0.0) ? (fp8_max / amax) : 0.0;
                    double q_norm2 = 0.0;
                    for (size_t c = 0u; c < view.cols; ++c) {
                        const uint8_t q8 = f32_to_fp8_e4m3(static_cast<float>(w[base + c] * inv_sc), fnuz);
                        dst[base + c] = q8;
                        const double dq = static_cast<double>(fp8_e4m3_to_f32(q8, fnuz)) * sc;
                        q_norm2 += dq * dq;
                    }
                    const double q_norm = std::sqrt(q_norm2);
                    if (any_preserve_row && orig_row_norms[r] > 1e-12 && q_norm > 1e-12) {
                        // Exact FP32 per-row scale calibration preserves dequantized row norm < 1e-6!
                        sc *= (orig_row_norms[r] / q_norm);
                    }
                    view.scale_inv[r] = static_cast<float>(sc);
                    if (any_preserve_row && orig_row_norms[r] > 1e-12) {
                        double chk2 = 0.0;
                        const double sc_f = static_cast<double>(view.scale_inv[r]);
                        for (size_t c = 0u; c < view.cols; ++c) {
                            const double dq = static_cast<double>(fp8_e4m3_to_f32(dst[base + c], fnuz)) * sc_f;
                            chk2 += dq * dq;
                        }
                        max_post_err = std::max(max_post_err,
                                                std::abs(std::sqrt(chk2) - orig_row_norms[r]) / orig_row_norms[r]);
                    }
                }
            } else if (view.scale_mode == ScaleMode::Block128x128) {
                for (size_t br = 0u; br < n_br; ++br) {
                    const size_t r0 = br * bsz;
                    const size_t r1 = std::min(r0 + bsz, view.rows);
                    for (size_t bc = 0u; bc < n_bc; ++bc) {
                        const size_t c0 = bc * bsz;
                        const size_t c1 = std::min(c0 + bsz, view.cols);
                        double amax = 0.0;
                        double blk_target_n2 = 0.0;
                        for (size_t r = r0; r < r1; ++r) {
                            const size_t base = r * view.cols;
                            for (size_t c = c0; c < c1; ++c) {
                                const double val = w[base + c];
                                amax = std::max(amax, std::abs(val));
                                blk_target_n2 += val * val;
                            }
                        }
                        double sc = (amax > 0.0) ? (amax / fp8_max) : 1.0;
                        const double inv_sc = (amax > 0.0) ? (fp8_max / amax) : 0.0;
                        double blk_q_n2 = 0.0;
                        for (size_t r = r0; r < r1; ++r) {
                            const size_t base = r * view.cols;
                            for (size_t c = c0; c < c1; ++c) {
                                const uint8_t q8 = f32_to_fp8_e4m3(static_cast<float>(w[base + c] * inv_sc), fnuz);
                                dst[base + c] = q8;
                                const double dq = static_cast<double>(fp8_e4m3_to_f32(q8, fnuz)) * sc;
                                blk_q_n2 += dq * dq;
                            }
                        }
                        if ((any_preserve_frob || any_preserve_row) &&
                            blk_target_n2 > 1e-24 && blk_q_n2 > 1e-24) {
                            sc *= std::sqrt(blk_target_n2 / blk_q_n2);
                        }
                        view.scale_inv[br * n_bc + bc] = static_cast<float>(sc);
                    }
                }
                if ((any_preserve_frob || any_preserve_row) && orig_frob_norm > 1e-12) {
                    double chk2 = 0.0;
                    for (size_t r = 0u; r < view.rows; ++r) {
                        const size_t br = r / bsz;
                        const size_t base = r * view.cols;
                        for (size_t c = 0u; c < view.cols; ++c) {
                            const double sc_f = static_cast<double>(view.scale_inv[br * n_bc + (c / bsz)]);
                            const double dq = static_cast<double>(fp8_e4m3_to_f32(dst[base + c], fnuz)) * sc_f;
                            chk2 += dq * dq;
                        }
                    }
                    max_post_err = std::abs(std::sqrt(chk2) - orig_frob_norm) / orig_frob_norm;
                }
            } else if (view.scale_mode == ScaleMode::PerTensor) {
                double amax = 0.0;
                for (double val : w) amax = std::max(amax, std::abs(val));
                double sc = (amax > 0.0) ? (amax / fp8_max) : 1.0;
                const double inv_sc = (amax > 0.0) ? (fp8_max / amax) : 0.0;
                double q_n2 = 0.0;
                for (size_t i = 0u; i < numel; ++i) {
                    const uint8_t q8 = f32_to_fp8_e4m3(static_cast<float>(w[i] * inv_sc), fnuz);
                    dst[i] = q8;
                    const double dq = static_cast<double>(fp8_e4m3_to_f32(q8, fnuz)) * sc;
                    q_n2 += dq * dq;
                }
                const double q_norm = std::sqrt(q_n2);
                if ((any_preserve_frob || any_preserve_row) && orig_frob_norm > 1e-12 && q_norm > 1e-12) {
                    sc *= (orig_frob_norm / q_norm);
                }
                view.scale_inv[0] = static_cast<float>(sc);
                if ((any_preserve_frob || any_preserve_row) && orig_frob_norm > 1e-12) {
                    double chk2 = 0.0;
                    const double sc_f = static_cast<double>(view.scale_inv[0]);
                    for (size_t i = 0u; i < numel; ++i) {
                        const double dq = static_cast<double>(fp8_e4m3_to_f32(dst[i], fnuz)) * sc_f;
                        chk2 += dq * dq;
                    }
                    max_post_err = std::abs(std::sqrt(chk2) - orig_frob_norm) / orig_frob_norm;
                }
            } else {
                for (size_t i = 0u; i < numel; ++i) {
                    dst[i] = f32_to_fp8_e4m3(static_cast<float>(w[i]), fnuz);
                }
            }
            break;
        }
    }

    if (out_stats != nullptr) {
        out_stats->rules_applied               = matched.size();
        out_stats->max_pre_quant_norm_rel_err  = max_pre_err;
        out_stats->max_post_quant_norm_rel_err = max_post_err;
    }
    return true;
}

bool RuntimePatchEngine::apply_static_weight_bf16(std::string_view tensor_name,
                                                  uint16_t* data,
                                                  size_t rows,
                                                  size_t cols,
                                                  size_t row_offset,
                                                  size_t global_rows,
                                                  StaticPatchStats* out_stats,
                                                  std::string* err) const {
    StaticWeightView view{};
    view.name        = tensor_name;
    view.dtype       = WeightDType::BF16;
    view.data        = data;
    view.rows        = rows;
    view.cols        = cols;
    view.row_offset  = row_offset;
    view.global_rows = global_rows;
    return apply_static_weight(view, out_stats, err);
}

bool RuntimePatchEngine::apply_static_weight_fp8(std::string_view tensor_name,
                                                 uint8_t* data,
                                                 size_t rows,
                                                 size_t cols,
                                                 ScaleMode scale_mode,
                                                 float* scale_inv,
                                                 size_t scale_count,
                                                 bool fnuz,
                                                 size_t row_offset,
                                                 size_t global_rows,
                                                 StaticPatchStats* out_stats,
                                                 std::string* err) const {
    StaticWeightView view{};
    view.name        = tensor_name;
    view.dtype       = fnuz ? WeightDType::FP8_E4M3FNUZ : WeightDType::FP8_E4M3;
    view.data        = data;
    view.rows        = rows;
    view.cols        = cols;
    view.row_offset  = row_offset;
    view.global_rows = global_rows;
    view.scale_mode  = scale_mode;
    view.scale_inv   = scale_inv;
    view.scale_count = scale_count;
    return apply_static_weight(view, out_stats, err);
}

const std::vector<CompiledLayerDispatch>& RuntimePatchEngine::layer_dispatches(
    uint32_t layer_idx) const noexcept {
    static const std::vector<CompiledLayerDispatch> kEmpty;
    if (!plan_.active || layer_idx >= plan_.by_layer.size()) {
        return kEmpty;
    }
    return plan_.by_layer[layer_idx];
}

SlotGateUpload RuntimePatchEngine::build_slot_gates(const CompiledLayerDispatch& dispatch,
                                                    const std::vector<SlotSteeringInput>& slots) {
    SlotGateUpload up{};
    up.d_slot_gate.resize(slots.size(), 0.0f);
    up.active_mask = 0ull;
    for (size_t b = 0u; b < slots.size(); ++b) {
        const auto& s = slots[b];
        if (!s.steer_enabled || !std::isfinite(s.strength_scale) || s.strength_scale == 0.0f) {
            continue;
        }
        if (dispatch.scope == RuleScope::AfterThink && !s.think_finished) {
            continue;
        }
        if (dispatch.scope == RuleScope::InThink && !s.in_think) {
            continue;
        }
        up.d_slot_gate[b] = s.strength_scale;
        if (b < 64u) {
            up.active_mask |= (1ull << b);
        }
    }
    return up;
}

float RuntimePatchEngine::evaluate_probe_gate(const CompiledLayerDispatch& dispatch,
                                              float probe_dot,
                                              int32_t& hyst_state) noexcept {
    if ((dispatch.kernel_flags & kSteerFlagUseProbe) == 0u) {
        return dispatch.strength;
    }
    const float score = probe_dot + dispatch.probe_bias;
    if (dispatch.gate_mode == GateMode::Ramp) {
        float t = 0.0f;
        if (dispatch.probe_compare == ProbeCompare::LessThan) {
            if (dispatch.inv_span > 0.0f) {
                t = std::clamp((dispatch.thr_off - score) * dispatch.inv_span, 0.0f, 1.0f);
            } else {
                t = (score < dispatch.thr_on) ? 1.0f : 0.0f;
            }
        } else {
            if (dispatch.inv_span > 0.0f) {
                t = std::clamp((score - dispatch.thr_off) * dispatch.inv_span, 0.0f, 1.0f);
            } else {
                t = (score >= dispatch.thr_on) ? 1.0f : 0.0f;
            }
        }
        hyst_state = (t > 0.0f) ? 1 : 0;
        return dispatch.default_strength + t * (dispatch.strength - dispatch.default_strength);
    }

    int32_t next = 0;
    const bool prev_on = (hyst_state != 0);
    switch (dispatch.probe_compare) {
        case ProbeCompare::GreaterThan:
            next = prev_on ? ((score >= dispatch.thr_off) ? 1 : 0)
                           : ((score > dispatch.thr_on) ? 1 : 0);
            break;
        case ProbeCompare::GreaterThanOrEqual:
            next = prev_on ? ((score >= dispatch.thr_off) ? 1 : 0)
                           : ((score >= dispatch.thr_on) ? 1 : 0);
            break;
        case ProbeCompare::LessThan:
            next = prev_on ? ((score <= dispatch.thr_off) ? 1 : 0)
                           : ((score < dispatch.thr_on) ? 1 : 0);
            break;
    }
    hyst_state = next;
    return (next != 0) ? dispatch.strength : dispatch.default_strength;
}

bool RuntimePatchEngine::apply_dynamic_dispatch_cpu_f32(
    const CompiledLayerDispatch& dispatch,
    float* hidden_bh,
    size_t batch_size,
    const std::vector<SlotSteeringInput>& slots,
    std::vector<int32_t>& hyst_states,
    std::string* err) const {
    if (!plan_.active || plan_.hidden_size == 0u) {
        return true;
    }
    if (hidden_bh == nullptr || slots.size() != batch_size) {
        set_err(err, "invalid hidden buffer or slots size mismatch");
        return false;
    }
    const size_t H = plan_.hidden_size;
    const size_t need_hyst = batch_size * static_cast<size_t>(plan_.total_rules);
    if (hyst_states.size() < need_hyst) {
        hyst_states.resize(need_hyst, 0);
    }

    const SlotGateUpload gate_up = build_slot_gates(dispatch, slots);
    const float* steer_v = plan_.packed_steer_f32.data() +
                           static_cast<size_t>(dispatch.steer_vec_idx) * H;
    const float* probe_v = (dispatch.probe_vec_idx >= 0)
        ? (plan_.packed_probe_f32.data() + static_cast<size_t>(dispatch.probe_vec_idx) * H)
        : nullptr;

    for (size_t b = 0u; b < batch_size; ++b) {
        const float slot_g = gate_up.d_slot_gate[b];
        if (slot_g == 0.0f) continue;

        float* h = hidden_bh + b * H;
        double dot_v  = 0.0;
        double dot_p  = 0.0;
        double norm2  = 0.0;
        for (size_t c = 0u; c < H; ++c) {
            const double hc = static_cast<double>(h[c]);
            dot_v += hc * static_cast<double>(steer_v[c]);
            if (probe_v != nullptr) dot_p += hc * static_cast<double>(probe_v[c]);
            norm2 += hc * hc;
        }

        int32_t& hyst = hyst_states[b * static_cast<size_t>(plan_.total_rules) +
                                    static_cast<size_t>(dispatch.rule_slot_idx)];
        const float raw_s = evaluate_probe_gate(dispatch, static_cast<float>(dot_p), hyst);
        const double eff_s = static_cast<double>(slot_g) * static_cast<double>(raw_s);
        if (eff_s == 0.0) continue;

        if (dispatch.op == PatchOp::ProjectOut) {
            const double alpha = eff_s * dot_v;
            double scale = 1.0;
            if ((dispatch.kernel_flags & kSteerFlagPreserveNorm) != 0u && norm2 > 1e-12) {
                double new_norm2 = 0.0;
                for (size_t c = 0u; c < H; ++c) {
                    const double hc = static_cast<double>(h[c]) - alpha * static_cast<double>(steer_v[c]);
                    new_norm2 += hc * hc;
                }
                if (new_norm2 > 1e-12) {
                    scale = std::sqrt(norm2 / new_norm2);
                }
            }
            for (size_t c = 0u; c < H; ++c) {
                const double hc = static_cast<double>(h[c]) - alpha * static_cast<double>(steer_v[c]);
                h[c] = static_cast<float>(scale * hc);
            }
        } else {
            double scale = 1.0;
            if ((dispatch.kernel_flags & kSteerFlagPreserveNorm) != 0u && norm2 > 1e-12) {
                double new_norm2 = 0.0;
                for (size_t c = 0u; c < H; ++c) {
                    const double hc = static_cast<double>(h[c]) + eff_s * static_cast<double>(steer_v[c]);
                    new_norm2 += hc * hc;
                }
                if (new_norm2 > 1e-12) {
                    scale = std::sqrt(norm2 / new_norm2);
                }
            }
            for (size_t c = 0u; c < H; ++c) {
                const double hc = static_cast<double>(h[c]) + eff_s * static_cast<double>(steer_v[c]);
                h[c] = static_cast<float>(scale * hc);
            }
        }
    }
    return true;
}

}  // namespace banz::patch
