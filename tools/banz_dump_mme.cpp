// SPDX-License-Identifier: Apache-2.0
// Banz F1 Offline MME Descriptor Cache Generator (`tools/banz_dump_mme.cpp`).
// banz_compile_mme uses the native CPU compiler. With --reference it accepts
// only full template matches and preserves all other entries from the input.
// The legacy banz_dump_mme target runs on CPU using stock Synapse 1.24.2
// `synGraphCompile(..., synDeviceGaudi2)` with PRINT_MME_DESCRIPTORS=1 to emit
// exact 182-dword Gaudi 2 MME hardware descriptor templates into a compact BZF1
// binary cache (`build/mme_cache.bzf1`). Runtime serving NEVER links or calls Synapse.
//
// Usage:
//   banz_dump_mme [--list] [--out <file.bzf1>]
//   banz_dump_mme --shapes-json <mme_plan.json> [--tp <1|2|4|8>] [--list] [--out <file.bzf1>]

#include "banz/mme_cache.hpp"
#ifdef BANZ_NATIVE_OFFLINE
#include "banz/native_mme_desc.hpp"
#endif

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <unordered_set>
#include <vector>

#if defined(__unix__)
#include <unistd.h>
#endif

#if defined(BANZ_HAS_SYNAPSE_OFFLINE)
#include <synapse_api.h>
#include <synapse_common_types.hpp>
#include <synapse_types.h>
#endif

namespace fs = std::filesystem;

namespace {

struct TargetShape {
    std::string name;
    ge::MmeShapeKey key;
    ge::MmeDType out_dtype;
    uint32_t geometry = 0;
    uint8_t compact_tail = 0;
};

template <typename KeyT>
inline void maybe_set_out_dtype(KeyT& sk, ge::MmeDType out_dt) noexcept {
    if constexpr (requires(KeyT& k) { k.out_dtype = out_dt; }) {
        sk.out_dtype = out_dt;
    } else {
        (void)sk;
        (void)out_dt;
    }
}

struct DedupShapeKey {
    ge::MmeShapeKey key;
    ge::MmeDType    out_dtype;

    bool operator==(const DedupShapeKey& o) const noexcept {
        return key == o.key && out_dtype == o.out_dtype;
    }
};

struct DedupShapeKeyHash {
    size_t operator()(const DedupShapeKey& s) const noexcept {
        const size_t h1 = ge::MmeShapeKeyHash{}(s.key);
        const size_t h2 = static_cast<size_t>(s.out_dtype) * 0x9E3779B97F4A7C15ULL;
        return h1 ^ (h2 + 0x9E3779B97F4A7C15ULL + (h1 << 6) + (h1 >> 2));
    }
};

const char* dtype_to_str(ge::MmeDType dt) {
    switch (dt) {
        case ge::MmeDType::BF16:    return "BF16";
        case ge::MmeDType::FP8_143: return "FP8_143";
        case ge::MmeDType::FP8_152: return "FP8_152";
        case ge::MmeDType::FP16:    return "FP16";
        case ge::MmeDType::FP32:    return "FP32";
    }
    return "BF16";
}

bool parse_dtype(const std::string& raw, ge::MmeDType& out) {
    std::string s;
    s.reserve(raw.size());
    for (unsigned char c : raw) {
        s.push_back(static_cast<char>(std::toupper(c)));
    }
    if (s == "BF16" || s == "BFLOAT16") {
        out = ge::MmeDType::BF16;
        return true;
    }
    if (s == "FP8_143" || s == "F8_E4M3" || s == "FP8_E4M3" || s == "FP8") {
        out = ge::MmeDType::FP8_143;
        return true;
    }
    if (s == "FP8_152" || s == "F8_E5M2" || s == "FP8_E5M2") {
        out = ge::MmeDType::FP8_152;
        return true;
    }
    if (s == "FP16" || s == "FLOAT16") {
        out = ge::MmeDType::FP16;
        return true;
    }
    if (s == "FP32" || s == "FLOAT32" || s == "FLOAT") {
        out = ge::MmeDType::FP32;
        return true;
    }
    return false;
}

std::string sanitize_ident(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    for (unsigned char c : s) {
        if (std::isalnum(c) || c == '_') {
            out.push_back(static_cast<char>(c));
        } else {
            out.push_back('_');
        }
    }
    if (out.empty()) out = "gemm";
    return out;
}

#if defined(BANZ_HAS_SYNAPSE_OFFLINE)
std::string read_file_str(const fs::path& p) {
    std::ifstream ifs(p);
    if (!ifs) return {};
    std::ostringstream ss;
    ss << ifs.rdbuf();
    return ss.str();
}
#endif

// ---------------------------------------------------------------------------
// Minimal zero-dependency RFC 8259 JSON parser (for `banz_forge.py mme-plan`)
// ---------------------------------------------------------------------------

struct JsonVal {
    enum class Kind { Null, Bool, Number, String, Array, Object };
    Kind kind = Kind::Null;
    bool b = false;
    double num = 0.0;
    int64_t i64 = 0;
    bool is_int = false;
    std::string str;
    std::vector<JsonVal> arr;
    std::map<std::string, JsonVal> obj;

    const JsonVal* get(const std::string& k) const {
        if (kind != Kind::Object) return nullptr;
        auto it = obj.find(k);
        return (it == obj.end()) ? nullptr : &it->second;
    }
};

class JsonParser {
public:
    explicit JsonParser(const std::string& src) : s_(src) {}

    bool parse(JsonVal& out, std::string& err) {
        skip_ws();
        if (!parse_value(out, err)) return false;
        skip_ws();
        if (pos_ != s_.size()) {
            err = "trailing garbage at byte " + std::to_string(pos_);
            return false;
        }
        return true;
    }

private:
    const std::string& s_;
    size_t pos_ = 0;

    void skip_ws() {
        while (pos_ < s_.size() && (s_[pos_] == ' ' || s_[pos_] == '\t' || s_[pos_] == '\r' || s_[pos_] == '\n')) {
            ++pos_;
        }
    }

    bool parse_value(JsonVal& out, std::string& err) {
        skip_ws();
        if (pos_ >= s_.size()) {
            err = "unexpected end of input";
            return false;
        }
        const char c = s_[pos_];
        if (c == '{') return parse_object(out, err);
        if (c == '[') return parse_array(out, err);
        if (c == '"') {
            out = JsonVal{};
            out.kind = JsonVal::Kind::String;
            return parse_string(out.str, err);
        }
        if (c == 't') {
            if (s_.compare(pos_, 4, "true") == 0) {
                pos_ += 4;
                out = JsonVal{};
                out.kind = JsonVal::Kind::Bool;
                out.b = true;
                return true;
            }
            err = "invalid token at byte " + std::to_string(pos_);
            return false;
        }
        if (c == 'f') {
            if (s_.compare(pos_, 5, "false") == 0) {
                pos_ += 5;
                out = JsonVal{};
                out.kind = JsonVal::Kind::Bool;
                out.b = false;
                return true;
            }
            err = "invalid token at byte " + std::to_string(pos_);
            return false;
        }
        if (c == 'n') {
            if (s_.compare(pos_, 4, "null") == 0) {
                pos_ += 4;
                out = JsonVal{};
                out.kind = JsonVal::Kind::Null;
                return true;
            }
            err = "invalid token at byte " + std::to_string(pos_);
            return false;
        }
        if (c == '-' || (c >= '0' && c <= '9')) {
            return parse_number(out, err);
        }
        err = std::string("unexpected char '") + c + "' at byte " + std::to_string(pos_);
        return false;
    }

    bool parse_string(std::string& out, std::string& err) {
        if (pos_ >= s_.size() || s_[pos_] != '"') {
            err = "expected '\"' at byte " + std::to_string(pos_);
            return false;
        }
        ++pos_;
        out.clear();
        while (pos_ < s_.size()) {
            const char c = s_[pos_++];
            if (c == '"') return true;
            if (c == '\\') {
                if (pos_ >= s_.size()) {
                    err = "unterminated escape sequence";
                    return false;
                }
                const char e = s_[pos_++];
                switch (e) {
                    case '"':  out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/':  out.push_back('/'); break;
                    case 'b':  out.push_back('\b'); break;
                    case 'f':  out.push_back('\f'); break;
                    case 'n':  out.push_back('\n'); break;
                    case 'r':  out.push_back('\r'); break;
                    case 't':  out.push_back('\t'); break;
                    case 'u': {
                        if (pos_ + 4 > s_.size()) {
                            err = "truncated \\uXXXX escape";
                            return false;
                        }
                        unsigned code = 0;
                        for (int i = 0; i < 4; ++i) {
                            const char h = s_[pos_++];
                            code <<= 4;
                            if (h >= '0' && h <= '9') code |= static_cast<unsigned>(h - '0');
                            else if (h >= 'a' && h <= 'f') code |= static_cast<unsigned>(10 + h - 'a');
                            else if (h >= 'A' && h <= 'F') code |= static_cast<unsigned>(10 + h - 'A');
                            else {
                                err = "invalid hex in \\uXXXX escape";
                                return false;
                            }
                        }
                        if (code < 0x80u) out.push_back(static_cast<char>(code));
                        else out.push_back('?');
                        break;
                    }
                    default:
                        err = std::string("invalid escape '\\") + e + "'";
                        return false;
                }
            } else {
                out.push_back(c);
            }
        }
        err = "unterminated string";
        return false;
    }

    bool parse_number(JsonVal& out, std::string& err) {
        const size_t start = pos_;
        if (s_[pos_] == '-') ++pos_;
        if (pos_ >= s_.size() || !std::isdigit(static_cast<unsigned char>(s_[pos_]))) {
            err = "invalid number at byte " + std::to_string(start);
            return false;
        }
        while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) ++pos_;
        bool is_float = false;
        if (pos_ < s_.size() && s_[pos_] == '.') {
            is_float = true;
            ++pos_;
            if (pos_ >= s_.size() || !std::isdigit(static_cast<unsigned char>(s_[pos_]))) {
                err = "invalid fraction at byte " + std::to_string(pos_);
                return false;
            }
            while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) ++pos_;
        }
        if (pos_ < s_.size() && (s_[pos_] == 'e' || s_[pos_] == 'E')) {
            is_float = true;
            ++pos_;
            if (pos_ < s_.size() && (s_[pos_] == '+' || s_[pos_] == '-')) ++pos_;
            if (pos_ >= s_.size() || !std::isdigit(static_cast<unsigned char>(s_[pos_]))) {
                err = "invalid exponent at byte " + std::to_string(pos_);
                return false;
            }
            while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) ++pos_;
        }
        const std::string tok = s_.substr(start, pos_ - start);
        out = JsonVal{};
        out.kind = JsonVal::Kind::Number;
        try {
            out.num = std::stod(tok);
            if (!is_float) {
                out.i64 = std::stoll(tok);
                out.is_int = true;
            } else {
                out.i64 = static_cast<int64_t>(out.num);
                out.is_int = false;
            }
        } catch (...) {
            err = "number out of range: " + tok;
            return false;
        }
        return true;
    }

    bool parse_array(JsonVal& out, std::string& err) {
        ++pos_; // '['
        out = JsonVal{};
        out.kind = JsonVal::Kind::Array;
        skip_ws();
        if (pos_ < s_.size() && s_[pos_] == ']') {
            ++pos_;
            return true;
        }
        while (true) {
            JsonVal elem;
            if (!parse_value(elem, err)) return false;
            out.arr.push_back(std::move(elem));
            skip_ws();
            if (pos_ >= s_.size()) {
                err = "unterminated array";
                return false;
            }
            if (s_[pos_] == ']') {
                ++pos_;
                return true;
            }
            if (s_[pos_] != ',') {
                err = "expected ',' or ']' in array at byte " + std::to_string(pos_);
                return false;
            }
            ++pos_;
        }
    }

    bool parse_object(JsonVal& out, std::string& err) {
        ++pos_; // '{'
        out = JsonVal{};
        out.kind = JsonVal::Kind::Object;
        skip_ws();
        if (pos_ < s_.size() && s_[pos_] == '}') {
            ++pos_;
            return true;
        }
        while (true) {
            skip_ws();
            std::string key;
            if (!parse_string(key, err)) return false;
            skip_ws();
            if (pos_ >= s_.size() || s_[pos_] != ':') {
                err = "expected ':' after object key at byte " + std::to_string(pos_);
                return false;
            }
            ++pos_;
            JsonVal val;
            if (!parse_value(val, err)) return false;
            out.obj[std::move(key)] = std::move(val);
            skip_ws();
            if (pos_ >= s_.size()) {
                err = "unterminated object";
                return false;
            }
            if (s_[pos_] == '}') {
                ++pos_;
                return true;
            }
            if (s_[pos_] != ',') {
                err = "expected ',' or '}' in object at byte " + std::to_string(pos_);
                return false;
            }
            ++pos_;
        }
    }
};

struct JsonLoadStats {
    size_t raw_entries = 0;
    size_t tp_filtered = 0;
    size_t dedup_skipped = 0;
    std::string model_id;
};

bool load_shapes_from_json(const std::string& path,
                           int tp_filter,
                           std::vector<TargetShape>& out_shapes,
                           JsonLoadStats& stats,
                           std::string& err) {
    std::ifstream ifs(path);
    if (!ifs) {
        err = "cannot open shapes JSON file: " + path;
        return false;
    }
    std::ostringstream ss;
    ss << ifs.rdbuf();
    const std::string raw = ss.str();

    JsonVal root;
    JsonParser parser(raw);
    if (!parser.parse(root, err)) {
        err = "JSON parse error in " + path + ": " + err;
        return false;
    }

    const JsonVal* arr_val = nullptr;
    if (root.kind == JsonVal::Kind::Object) {
        if (const JsonVal* mid = root.get("model_id"); mid && mid->kind == JsonVal::Kind::String) {
            stats.model_id = mid->str;
        }
        arr_val = root.get("shapes");
        if (!arr_val || arr_val->kind != JsonVal::Kind::Array) {
            err = "JSON object missing 'shapes' array in " + path;
            return false;
        }
    } else if (root.kind == JsonVal::Kind::Array) {
        arr_val = &root;
    } else {
        err = "top-level JSON must be an object with 'shapes' or an array";
        return false;
    }

    auto read_u32 = [](const JsonVal& obj, const char* key, uint32_t& out_v, bool required) -> bool {
        const JsonVal* v = obj.get(key);
        if (!v) return !required;
        if (v->kind != JsonVal::Kind::Number || v->i64 < 0 || v->i64 > 0xFFFFFFFFLL) return false;
        out_v = static_cast<uint32_t>(v->i64);
        return true;
    };
    auto read_flag = [](const JsonVal& obj, const char* key, uint8_t def_v, uint8_t& out_v) -> bool {
        const JsonVal* v = obj.get(key);
        if (!v) {
            out_v = def_v;
            return true;
        }
        if (v->kind == JsonVal::Kind::Bool) {
            out_v = v->b ? 1u : 0u;
            return true;
        }
        if (v->kind == JsonVal::Kind::Number && (v->i64 == 0 || v->i64 == 1)) {
            out_v = (v->i64 != 0) ? 1u : 0u;
            return true;
        }
        return false;
    };

    out_shapes.clear();
    std::unordered_set<DedupShapeKey, DedupShapeKeyHash> seen;

    for (size_t idx = 0; idx < arr_val->arr.size(); ++idx) {
        const JsonVal& item = arr_val->arr[idx];
        ++stats.raw_entries;
        if (item.kind != JsonVal::Kind::Object) {
            err = "shapes[" + std::to_string(idx) + "] is not an object";
            return false;
        }

        // Optional --tp filter against shape's `tp_degrees` array
        if (tp_filter > 0) {
            if (const JsonVal* tps = item.get("tp_degrees"); tps && tps->kind == JsonVal::Kind::Array && !tps->arr.empty()) {
                bool match = false;
                for (const auto& tv : tps->arr) {
                    if (tv.kind == JsonVal::Kind::Number && tv.i64 == tp_filter) {
                        match = true;
                        break;
                    }
                }
                if (!match) {
                    ++stats.tp_filtered;
                    continue;
                }
            }
        }

        uint32_t m = 0, k = 0, n = 0;
        if (!read_u32(item, "m", m, true) || !read_u32(item, "k", k, true) || !read_u32(item, "n", n, true) ||
            m == 0u || k == 0u || n == 0u) {
            err = "shapes[" + std::to_string(idx) + "] missing or invalid positive m/k/n";
            return false;
        }

        ge::MmeDType dt = ge::MmeDType::BF16;
        if (const JsonVal* dtv = item.get("dtype")) {
            if (dtv->kind != JsonVal::Kind::String || !parse_dtype(dtv->str, dt)) {
                err = "shapes[" + std::to_string(idx) + "] invalid dtype";
                return false;
            }
        }

        ge::MmeDType out_dt = ge::MmeDType::BF16;
        if (const JsonVal* odtv = item.get("out_dtype")) {
            if (odtv->kind != JsonVal::Kind::String || !parse_dtype(odtv->str, out_dt)) {
                err = "shapes[" + std::to_string(idx) + "] invalid out_dtype";
                return false;
            }
        }

        uint8_t ta = 0, tb = 1;
        if (!read_flag(item, "trans_a", 0u, ta) || !read_flag(item, "trans_b", 1u, tb)) {
            err = "shapes[" + std::to_string(idx) + "] invalid trans_a/trans_b";
            return false;
        }

        ge::MmeShapeKey key{};
        if (!read_u32(item, "batch", key.batch, false) || !key.batch) {
            err = "shapes[" + std::to_string(idx) + "] invalid batch";
            return false;
        }
#ifndef BANZ_NATIVE_OFFLINE
        if (key.batch != 1) {
            err = "The 2D Synapse exporter cannot encode BGEMM. Use banz_compile_mme.";
            return false;
        }
#endif
        key.m       = m;
        key.k       = k;
        key.n       = n;
        key.dtype   = dt;
        key.trans_a = ta;
        key.trans_b = tb;
        // Forward-compatible if MmeShapeKey gains an `out_dtype` field.
        maybe_set_out_dtype(key, out_dt);
        uint32_t geometry = 0;
        uint8_t compact_tail = 0;
        if (!read_u32(item, "native_geometry", geometry, false) || geometry > 7 ||
            !read_flag(item, "compact_tail", 0, compact_tail)) {
            err = "Invalid native geometry or compact tail policy";
            return false;
        }
#ifndef BANZ_NATIVE_OFFLINE
        if (geometry || compact_tail) {
            err = "Native layout options require banz_compile_mme";
            return false;
        }
#endif
        const DedupShapeKey dedup_key{key, out_dt};
        if (!seen.insert(dedup_key).second) {
            for (const auto& existing : out_shapes) {
                if (existing.key == key && existing.out_dtype == out_dt &&
                    (existing.geometry != geometry || existing.compact_tail != compact_tail)) {
                    err = "Conflicting native layouts for the same shape";
                    return false;
                }
            }
            ++stats.dedup_skipped;
            continue;
        }

        std::string role_tag = "gemm";
        if (const JsonVal* nv = item.get("name"); nv && nv->kind == JsonVal::Kind::String && !nv->str.empty()) {
            role_tag = sanitize_ident(nv->str);
        } else if (const JsonVal* rv = item.get("roles"); rv && rv->kind == JsonVal::Kind::Array && !rv->arr.empty()) {
            if (rv->arr[0].kind == JsonVal::Kind::String && !rv->arr[0].str.empty()) {
                role_tag = sanitize_ident(rv->arr[0].str);
            }
        }
        std::string shape_name = role_tag + "_m" + std::to_string(m) +
                                 "_k" + std::to_string(k) +
                                 "_n" + std::to_string(n) +
                                 "_" + dtype_to_str(dt) +
                                 "_out" + dtype_to_str(out_dt);

        out_shapes.push_back(TargetShape{std::move(shape_name), key, out_dt, geometry, compact_tail});
    }

    return true;
}

std::vector<TargetShape> default_shapes() {
    return {
        {"gate1_gemm_128",    {128,  256,  256,  ge::MmeDType::BF16,    0, 1}, ge::MmeDType::BF16},
        {"decode_qkv_r16",    {16,   4096, 4096, ge::MmeDType::BF16,    0, 1}, ge::MmeDType::BF16},
        {"decode_qkv_r32",    {32,   4096, 4096, ge::MmeDType::BF16,    0, 1}, ge::MmeDType::BF16},
        {"decode_qkv_r64",    {64,   4096, 4096, ge::MmeDType::BF16,    0, 1}, ge::MmeDType::BF16},
        {"verify_qkv_r128",   {128,  4096, 4096, ge::MmeDType::BF16,    0, 1}, ge::MmeDType::BF16},
        {"moe_rmw_r32_fp8",   {32,   4096, 1536, ge::MmeDType::FP8_143, 0, 1}, ge::MmeDType::BF16},
        {"moe_rmw_r64_fp8",   {64,   4096, 1536, ge::MmeDType::FP8_143, 0, 1}, ge::MmeDType::BF16},
        {"moe_rmw_r128_fp8",  {128,  4096, 1536, ge::MmeDType::FP8_143, 0, 1}, ge::MmeDType::BF16},
        {"prefill_tile_r512", {512,  4096, 4096, ge::MmeDType::BF16,    0, 1}, ge::MmeDType::BF16},
    };
}

#if defined(BANZ_HAS_SYNAPSE_OFFLINE)
synDataType to_syn_dt(ge::MmeDType dt) {
    switch (dt) {
        case ge::MmeDType::BF16:    return syn_type_bf16;
        case ge::MmeDType::FP8_143: return syn_type_fp8_143;
        case ge::MmeDType::FP8_152: return syn_type_fp8_152;
        case ge::MmeDType::FP16:    return syn_type_fp16;
        case ge::MmeDType::FP32:    return syn_type_float;
    }
    return syn_type_bf16;
}

synTensor make_tensor(synGraphHandle g,
                      std::vector<synSectionHandle>& secs,
                      std::vector<synFpQuantParam>& fp8_params,
                      const char* name,
                      uint64_t rows,
                      uint64_t cols,
                      ge::MmeDType dt) {
    synTensor t = nullptr;
    if (synTensorHandleCreate(&t, g, DATA_TENSOR, name) != synSuccess) return nullptr;
    synTensorGeometry geo{};
    geo.dims = 2;
    geo.sizes[0] = cols; // FCD first in Synapse
    geo.sizes[1] = rows;
    if (synTensorSetGeometry(t, &geo, synGeometrySizes) != synSuccess) return nullptr;
    if (synTensorSetDeviceDataType(t, to_syn_dt(dt)) != synSuccess) return nullptr;
    if (dt == ge::MmeDType::FP8_143) {
        fp8_params.push_back(synFpQuantParam{1.0, 7});
        synFpQuantMetadata meta{syn_type_fp8_143, &fp8_params.back(), 1};
        (void)synTensorSetQuantizationData(t, SYN_FP_QUANT_METADATA, &meta, sizeof(meta));
    } else if (dt == ge::MmeDType::FP8_152) {
        fp8_params.push_back(synFpQuantParam{1.0, 15});
        synFpQuantMetadata meta{syn_type_fp8_152, &fp8_params.back(), 1};
        (void)synTensorSetQuantizationData(t, SYN_FP_QUANT_METADATA, &meta, sizeof(meta));
    }
    synSectionHandle sec = nullptr;
    if (synSectionCreate(&sec, 0, g) != synSuccess) return nullptr;
    (void)synSectionSetPersistent(sec, true);
    if (synTensorAssignToSection(t, sec, 0) != synSuccess) return nullptr;
    secs.push_back(sec);
    return t;
}
#endif

void print_usage(const char* prog) {
#ifdef BANZ_NATIVE_OFFLINE
    std::printf("Usage: %s [--list] [--shapes-json plan.json [--tp N] | --reference cache.bzf1] "
                "[--out new.bzf1] [--coalesce-wide]\n"
                "--coalesce-wide combines eligible BF16 decode tiles in standalone plans.\n"
                "With a reference, retain original entries on any descriptor mismatch.\n"
                "Without one, generate experimental native descriptors for validation.\n", prog);
#else
    std::printf(
        "Usage: %s [--list] [--allow-partial] [--out <path.bzf1>] "
        "[--shapes-json <plan.json>] [--tp <1|2|4|8>]\n",
        prog);
#endif
}

void log_fp8_block_scale_notice(const std::vector<TargetShape>& shapes) {
    size_t fp8_count = 0u;
    for (const auto& s : shapes) {
        if (s.key.dtype == ge::MmeDType::FP8_143 || s.key.dtype == ge::MmeDType::FP8_152) {
            ++fp8_count;
        }
    }
    if (fp8_count > 0u) {
        std::fprintf(
            stderr,
            "[NOTICE] Block-FP8 [128,128] contract (%zu FP8 shape(s)): baked FP8 MME descriptors use "
            "per-tensor synFpQuantParam{scale=1.0, bias=7/15} and cannot apply [128,128] block scales "
            "inside a single GEMM. Runtime MUST either run fp8_dequant_bf16 -> BF16 MME descriptor, "
            "or execute K-128 tiled FP8 GEMMs with per-block scale epilogues.\n",
            fp8_count);
    }
}

} // namespace

int main(int argc, char** argv) {
#ifdef BANZ_NATIVE_OFFLINE
    std::string out_path, reference_path;
    bool coalesce_wide = false;
    ge::MmeDescriptorCache reference;
#else
    std::string out_path = "build/mme_cache.bzf1";
#endif
    std::string shapes_json_path;
    int tp_filter = 0;
    bool list_only = false;
#ifndef BANZ_NATIVE_OFFLINE
    bool allow_partial = false;
#endif

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--list") {
            list_only = true;
#ifdef BANZ_NATIVE_OFFLINE
        } else if (a == "--reference" && i + 1 < argc) {
            reference_path = argv[++i];
        } else if (a == "--coalesce-wide") {
            coalesce_wide = true;
#else
        } else if (a == "--allow-partial") {
            allow_partial = true;
#endif
        } else if (a == "--out" && i + 1 < argc) {
            out_path = argv[++i];
        } else if (a == "--shapes-json" && i + 1 < argc) {
            shapes_json_path = argv[++i];
        } else if (a == "--tp" && i + 1 < argc) {
            tp_filter = std::atoi(argv[++i]);
            if (tp_filter != 1 && tp_filter != 2 && tp_filter != 4 && tp_filter != 8) {
                std::fprintf(stderr, "ERROR: --tp must be one of 1, 2, 4, 8 (got %d)\n", tp_filter);
                return 2;
            }
        } else if (a == "--help" || a == "-h") {
            print_usage(argv[0]);
            return 0;
        } else {
            std::fprintf(stderr, "ERROR: unknown or incomplete argument: %s\n", a.c_str());
            print_usage(argv[0]);
            return 2;
        }
    }

    std::vector<TargetShape> shapes;
    JsonLoadStats load_stats{};
#ifdef BANZ_NATIVE_OFFLINE
    if (coalesce_wide && (shapes_json_path.empty() || !reference_path.empty() || list_only)) {
        std::fprintf(stderr, "--coalesce-wide requires a standalone shape plan build\n");
        return 2;
    }
    if (!reference_path.empty()) {
        if (!shapes_json_path.empty() || tp_filter || !reference.load_binary(reference_path) || !reference.size()) {
            std::fprintf(stderr, "Expected a nonempty reference cache without shape or TP filters\n");
            return 2;
        }
        auto keys = reference.keys();
        std::sort(keys.begin(), keys.end());
        for (const auto& key : keys) shapes.push_back({"reference", key, key.out_dtype});
    } else
#endif
    if (!shapes_json_path.empty()) {
        std::string err;
        if (!load_shapes_from_json(shapes_json_path, tp_filter, shapes, load_stats, err)) {
            std::fprintf(stderr, "ERROR: %s\n", err.c_str());
            return 1;
        }
        if (shapes.empty()) {
            std::fprintf(stderr, "ERROR: 0 shapes selected from %s (raw=%zu tp_filtered=%zu)\n",
                         shapes_json_path.c_str(), load_stats.raw_entries, load_stats.tp_filtered);
            return 1;
        }
    } else {
        shapes = default_shapes();
    }

    // P1-27: Always surface the per-tensor vs [128,128] block-FP8 descriptor contract.
    log_fp8_block_scale_notice(shapes);

    if (list_only) {
        if (!shapes_json_path.empty()) {
            std::printf("Banz F1 Offline MME Cache Manifest (%zu unique shapes from %s, model=%s, tp_filter=%d, raw=%zu, filtered=%zu, dedup=%zu):\n",
                        shapes.size(), shapes_json_path.c_str(),
                        load_stats.model_id.empty() ? "unknown" : load_stats.model_id.c_str(),
                        tp_filter, load_stats.raw_entries, load_stats.tp_filtered, load_stats.dedup_skipped);
        } else {
            std::printf("Banz F1 Offline MME Cache Manifest (%zu shapes):\n", shapes.size());
        }
        for (const auto& s : shapes) {
            std::printf("  %-44s M=%-4u K=%-5u N=%-6u dtype=%-7s out=%-4s ta=%u tb=%u batch=%u\n",
                        s.name.c_str(), s.key.m, s.key.k, s.key.n,
                        dtype_to_str(s.key.dtype), dtype_to_str(s.out_dtype),
                        static_cast<unsigned>(s.key.trans_a), static_cast<unsigned>(s.key.trans_b), s.key.batch);
        }
        return 0;
    }

#if defined(BANZ_NATIVE_OFFLINE)
    if (out_path.empty() || fs::exists(out_path)) {
        std::fprintf(stderr, "Specify an unused output file with --out\n");
        return 2;
    }
    ge::MmeDescriptorCache cache;
    size_t retained = 0, recovered = 0;
    for (const auto& shape : shapes) {
        auto key = shape.key;
        key.out_dtype = shape.out_dtype;
        ge::NativeMmeOptions native_options;
        native_options.geometry = static_cast<ge::MmeGeometry>(shape.geometry);
        auto result = coalesce_wide
            ? ge::compile_gaudi2_mme_wide_decode(key, native_options, shape.compact_tail)
            : (shape.compact_tail ? ge::compile_gaudi2_mme_compact_tail(key, native_options)
                                  : ge::compile_gaudi2_mme_descriptor(key, native_options));
        const bool valid = result.ok && result.tmpl.key == key &&
                           ge::validate_gaudi2_mme_desc(result.tmpl, &result.error);
        if (!reference_path.empty()) {
            auto original = reference.lookup(key);
            if (!original) return 1;
            if (!valid || result.tmpl != *original) {
                // Layout selection can differ even for the same matrix shape.
                // Never execute a speculative layout to resolve this difference.
                using G = ge::MmeGeometry;
                bool matched = false;
                for (G layout : {G::Sym2x2_W, G::Sym2x2_H, G::Wide4x1, G::Tall1x4,
                                 G::Small2x1_Bgemm4x, G::Sym2x2_Bgemm2x, G::Tall1x2}) {
                    ge::NativeMmeOptions options;
                    options.geometry = layout;
                    for (bool compact : {false, true}) {
                        if (!compact && layout == result.selected_geometry) continue;
                        auto alt = compact ? ge::compile_gaudi2_mme_compact_tail(key, options)
                                           : ge::compile_gaudi2_mme_descriptor(key, options);
                        if (alt.ok && alt.tmpl == *original &&
                            ge::validate_gaudi2_mme_desc(alt.tmpl, &alt.error)) {
                            cache.insert(alt.tmpl);
                            ++recovered;
                            matched = true;
                            break;
                        }
                    }
                    if (matched) break;
                }
                if (matched) continue;
                cache.insert(*original);
                ++retained;
                continue;
            }
        } else if (!valid) {
            std::fprintf(stderr, "Cannot compile %s: %s\n", shape.name.c_str(), result.error.c_str());
            return 1;
        }
        cache.insert(result.tmpl);
    }
    if (cache.size() != shapes.size() || !cache.save_binary(out_path)) return 1;
    ge::MmeDescriptorCache loaded;
    if (!loaded.load_binary(out_path) || loaded.size() != cache.size()) return 1;
    for (const auto& key : cache.keys())
        if (loaded.lookup(key) != cache.lookup(key)) return 1;
    if (!reference_path.empty()) std::printf("Alternate layout matches=%zu\n", recovered);
    std::printf("BZF1 shapes=%zu native=%zu retained=%zu roundtrip=exact reference=%s\n",
                cache.size(), cache.size() - retained, retained, reference_path.empty() ? "none" : "exact");
    return 0;
#elif !defined(BANZ_HAS_SYNAPSE_OFFLINE)
    (void)allow_partial;
    std::fprintf(stderr, "banz_dump_mme built without BANZ_HAS_SYNAPSE_OFFLINE\n");
    return 1;
#else
    const fs::path out_file = fs::absolute(fs::path(out_path));
    if (!out_file.parent_path().empty()) {
        fs::create_directories(out_file.parent_path());
    }
    const fs::path stage = out_file.parent_path() / ("_banz_mme_stage_" + std::to_string(getpid()));
    fs::create_directories(stage / "mme_debug");

    auto set_env = [&]() {
        setenv("ENABLE_EXPERIMENTAL_FLAGS", "true", 1);
        setenv("PRINT_MME_DESCRIPTORS", "1", 1);
        setenv("MME_DESCRIPTORS_CACHE_SIZE", "0", 1);
        setenv("LOG_LEVEL_MME_STACK", "0", 1);
        setenv("HABANA_LOGS", stage.c_str(), 1);
        setenv("ENABLE_LAYERED_PIPELINE_BRAIN", "false", 1);
        setenv("ENABLE_PIPELINE_MANAGEMENT", "false", 1);
        setenv("ENABLE_HUGE_TENSOR_SLICING", "false", 1);
        setenv("ENABLE_HUGE_TENSOR_NON_BATCH_SLICING", "false", 1);
        setenv("SRAM_SLICER_MAX_CAPACITY_BYTES", "0", 1);
        setenv("GC_KERNEL_PATH", "/usr/lib/habanalabs/libtpc_kernels.so", 1);
    };
    if (std::getenv("_BANZ_MME_REEXEC") == nullptr) {
        set_env();
        setenv("_BANZ_MME_REEXEC", "1", 1);
        if (execv("/proc/self/exe", argv) != 0) {
            std::perror("ERROR: execv(/proc/self/exe) failed");
            return 1;
        }
    } else {
        set_env();
    }

    const auto t0 = std::chrono::steady_clock::now();
    if (synInitialize() != synSuccess) {
        std::fprintf(stderr, "synInitialize failed\n");
        return 1;
    }
    (void)synConfigurationSet("PRINT_MME_DESCRIPTORS", "1");
    (void)synConfigurationSet("MME_DESCRIPTORS_CACHE_SIZE", "0");
    (void)synConfigurationSet("ENABLE_LAYERED_PIPELINE_BRAIN", "false");
    (void)synConfigurationSet("ENABLE_PIPELINE_MANAGEMENT", "false");
    (void)synConfigurationSet("ENABLE_HUGE_TENSOR_SLICING", "false");
    (void)synConfigurationSet("ENABLE_HUGE_TENSOR_NON_BATCH_SLICING", "false");
    (void)synConfigurationSet("SRAM_SLICER_MAX_CAPACITY_BYTES", "0");

    ge::MmeDescriptorCache cache;
    const fs::path dbg_dir = stage / "mme_debug";
    // Restrict deletion strictly to our private stage directories (HABANA_LOGS points to stage).
    const std::vector<fs::path> private_clean_dirs = {
        dbg_dir,
        stage,
    };
    const std::vector<fs::path> search_dirs = {
        dbg_dir,
        stage,
    };

    size_t dumped = 0;
    size_t total_descs = 0;
    std::vector<std::string> failed_shapes;
    auto record_failure = [&](const TargetShape& s, const std::string& reason) {
        std::ostringstream oss;
        oss << s.name << " M=" << s.key.m << " K=" << s.key.k << " N=" << s.key.n
            << " dtype=" << dtype_to_str(s.key.dtype)
            << " out=" << dtype_to_str(s.out_dtype)
            << " reason=" << reason;
        failed_shapes.push_back(oss.str());
    };

    for (const auto& s : shapes) {
        std::error_code ec;
        for (const auto& d : private_clean_dirs) {
            if (fs::exists(d, ec)) {
                for (const auto& e : fs::directory_iterator(d, ec)) {
                    if (e.path().filename().string().find("mme_descriptor_dump") != std::string::npos) {
                        fs::remove(e.path(), ec);
                    }
                }
            }
        }

        synGraphHandle g = nullptr;
        synRecipeHandle rec = nullptr;
        std::vector<synSectionHandle> secs;
        std::vector<synFpQuantParam> fp8_params;
        fp8_params.reserve(4);
        if (synGraphCreate(&g, synDeviceGaudi2) != synSuccess) {
            std::fprintf(stderr, "[FAIL] synGraphCreate for %s\n", s.name.c_str());
            record_failure(s, "synGraphCreate_failed");
            continue;
        }
        const uint64_t a_r = s.key.trans_a ? s.key.k : s.key.m;
        const uint64_t a_c = s.key.trans_a ? s.key.m : s.key.k;
        const uint64_t b_r = s.key.trans_b ? s.key.n : s.key.k;
        const uint64_t b_c = s.key.trans_b ? s.key.k : s.key.n;
        synTensor ta = make_tensor(g, secs, fp8_params, "A", a_r, a_c, s.key.dtype);
        synTensor tb = make_tensor(g, secs, fp8_params, "B", b_r, b_c, s.key.dtype);
        synTensor tc = make_tensor(g, secs, fp8_params, "C", s.key.m, s.key.n, s.out_dtype);
        synTensor ins[2] = {ta, tb};
        synGEMMParams gp(s.key.trans_a != 0, s.key.trans_b != 0);
        synStatus st_node = synNodeCreate(g, ins, &tc, 2, 1, &gp, sizeof(gp), "gemm", s.name.c_str(), nullptr, nullptr);
        synStatus st_comp = (st_node == synSuccess) ? synGraphCompile(&rec, g, s.name.c_str(), nullptr) : st_node;
        if (st_node != synSuccess || st_comp != synSuccess) {
            std::fprintf(stderr, "[FAIL] compile %s (node=%d comp=%d)\n", s.name.c_str(), int(st_node), int(st_comp));
            record_failure(s, "compile_failed(node=" + std::to_string(int(st_node)) +
                                  ",comp=" + std::to_string(int(st_comp)) + ")");
        } else {
            std::vector<fs::path> hits;
            std::unordered_set<std::string> seen_paths;
            for (const auto& d : search_dirs) {
                if (fs::exists(d, ec)) {
                    for (const auto& e : fs::directory_iterator(d, ec)) {
                        if (e.path().filename().string().find("mme_descriptor_dump") != std::string::npos) {
                            const std::string canon = fs::weakly_canonical(e.path(), ec).string();
                            if (seen_paths.insert(canon).second) {
                                hits.push_back(e.path());
                            }
                        }
                    }
                }
            }
            if (!hits.empty()) {
                ge::MmeDescriptorTemplate tmpl{};
                tmpl.key = s.key;
                tmpl.a_addr_lo_idx = 4;  // 0x40CB018 (ARCH_BASE_ADDR_A_LOW)
                tmpl.b_addr_lo_idx = 6;  // 0x40CB020 (ARCH_BASE_ADDR_B_LOW)
                tmpl.c_addr_lo_idx = 2;  // 0x40CB010 (ARCH_BASE_ADDR_COUT0_LOW)
                tmpl.sob_addr_idx  = 81; // 0x40CB14C (ARCH_SYNC_OBJ_ADDR0)
                for (const auto& hp : hits) {
                    auto parsed = ge::parse_mme_desc_text(read_file_str(hp));
                    if (!parsed.has_value()) continue;
                    uint16_t act = 0, eng = 0;
                    const std::string fn = hp.filename().string();
                    std::sscanf(fn.c_str(), "act_%hu_mme_descriptor_dump_%hu.txt", &act, &eng);
                    tmpl.descs.push_back(ge::MmeEngineDesc{act, eng, *parsed});
                }
                std::sort(tmpl.descs.begin(), tmpl.descs.end(),
                          [](const ge::MmeEngineDesc& x, const ge::MmeEngineDesc& y) {
                              if (x.activation != y.activation) return x.activation < y.activation;
                              return x.engine_id < y.engine_id;
                          });
                if (!tmpl.descs.empty()) {
                    tmpl.dwords = tmpl.descs.front().dwords;
                    cache.insert(tmpl);
                    ++dumped;
                    total_descs += tmpl.descs.size();
                    std::printf("[MME_DUMP_OK] %-44s M=%-4u K=%-5u N=%-6u dt=%-7s descs=%-3zu hdr=0x%08x\n",
                                s.name.c_str(), s.key.m, s.key.k, s.key.n,
                                dtype_to_str(s.key.dtype), tmpl.descs.size(), tmpl.dwords[10]);
                } else {
                    std::fprintf(stderr, "[WARN] parse_mme_desc_text failed for %s\n", s.name.c_str());
                    record_failure(s, "parse_mme_desc_text_failed");
                }
            } else {
                std::fprintf(stderr, "[WARN] no mme_descriptor_dump emitted for %s\n", s.name.c_str());
                record_failure(s, "no_descriptor_dump_emitted");
            }
        }
        if (rec) (void)synRecipeDestroy(rec);
        if (g) (void)synGraphDestroy(g);
        for (auto sec : secs) (void)synSectionDestroy(sec);
    }

    (void)synDestroy();
    std::error_code ec;
    fs::remove_all(stage, ec);

    // P1-26: Write missing-shape report beside output and fail closed on partial bakes
    // unless `--allow-partial` was explicitly specified.
    const fs::path missing_file = fs::path(out_file.string() + ".missing.txt");
    if (dumped < shapes.size()) {
        std::ofstream mofs(missing_file, std::ios::trunc);
        for (const auto& line : failed_shapes) {
            mofs << line << "\n";
        }
        mofs.close();
        if (!allow_partial) {
            std::fprintf(
                stderr,
                "ERROR: partial MME bake rejected (dumped=%zu/%zu, missing=%zu). "
                "Missing shapes written to %s. Pass --allow-partial to accept partial output.\n",
                dumped, shapes.size(), shapes.size() - dumped, missing_file.c_str());
            return 1;
        }
        std::fprintf(
            stderr,
            "[WARN] --allow-partial accepted partial MME bake (dumped=%zu/%zu, missing=%zu; see %s)\n",
            dumped, shapes.size(), shapes.size() - dumped, missing_file.c_str());
    } else {
        fs::remove(missing_file, ec);
    }

    if (dumped == 0 || !cache.save_binary(out_file.string())) {
        std::fprintf(stderr, "ERROR: dumped=%zu, failed to save %s\n", dumped, out_file.c_str());
        return 1;
    }
    const uintmax_t file_bytes = fs::file_size(out_file, ec);
    const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("=== BANZ_F1_MME_CACHE_OK shapes=%zu/%zu total_descs=%zu bytes=%ju saved=%s (%.2fs) ===\n",
                dumped, shapes.size(), total_descs, file_bytes, out_file.c_str(), sec);
    return 0;
#endif
}
