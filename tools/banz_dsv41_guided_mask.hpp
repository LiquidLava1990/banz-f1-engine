// SPDX-License-Identifier: Apache-2.0
// banz_dsv41_guided_mask: self-contained vocabulary bitmask decoder and FP32 logit-masking engine
// for DeepSeek-V4.1 structured JSON / tool-call guided generation.
//
// Matches the exact packed little-endian INT32 bitmask ABI of `server/src/vocab_bitmask.rs`
// (`VocabBitmaskMetadata`), `server/src/runner_bridge.rs`, and `kernels/src/apply_vocab_bitmask.c`:
//   - `mask_words = ceil(active_cols / 32)`
//   - For token `tok in [0, active_cols)`, word index is `tok >> 5`, bit index is `tok & 31`.
//   - Bit `1` = token allowed; bit `0` = token masked to `-inf`.
//   - `mask_tail == true` masks columns `[active_cols, vocab_size)` to `-inf`.
//   - `defer_until_think_close == true` bypasses masking while `in_thinking == true`.
//   - Zero performance overhead when no mask is supplied (`mask == nullptr` or `empty()` or
//     all-allowed fast bypass).
#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace banz::dsv41::guided {

inline constexpr uint32_t kTopkMax = 64u;

struct VocabBitmask {
    std::vector<uint32_t> words;
    uint32_t              active_cols             = 0u;
    bool                  mask_tail               = true;
    bool                  defer_until_think_close = false;
    bool                  enforced_via_vocab_scan = true;
    std::string           mode;

    // Cached fast-bypass flag: true iff every token bit in [0, active_cols) is 1.
    bool                  all_active_bits_set     = false;

    bool empty() const noexcept { return active_cols == 0u || words.empty(); }

    uint32_t expected_words() const noexcept {
        return active_cols == 0u ? 0u : static_cast<uint32_t>((uint64_t(active_cols) + 31ull) >> 5u);
    }

    bool valid(size_t vocab_size) const noexcept {
        if (active_cols == 0u || static_cast<size_t>(active_cols) > vocab_size) return false;
        return words.size() >= static_cast<size_t>(expected_words());
    }

    // Recomputes `all_active_bits_set` once after populating `words` / `active_cols`.
    void recompute_fast_flags() noexcept {
        all_active_bits_set = false;
        if (active_cols == 0u || words.empty()) return;
        const size_t full_words = static_cast<size_t>(active_cols >> 5u);
        const uint32_t rem_bits = active_cols & 31u;
        const size_t need_words = full_words + (rem_bits != 0u ? 1u : 0u);
        if (words.size() < need_words) return;
        for (size_t wi = 0u; wi < full_words; ++wi) {
            if (words[wi] != 0xFFFFFFFFu) return;
        }
        if (rem_bits != 0u) {
            const uint32_t tail_mask = (1u << rem_bits) - 1u;
            if ((words[full_words] & tail_mask) != tail_mask) return;
        }
        all_active_bits_set = true;
    }

    // Fast single-branch check: returns false when masking is a mathematical no-op.
    bool should_mask(size_t vocab_size, bool in_thinking = false) const noexcept {
        if (empty()) return false;
        if (defer_until_think_close && in_thinking) return false;
        if (all_active_bits_set && (!mask_tail || static_cast<size_t>(active_cols) >= vocab_size)) {
            return false;
        }
        return true;
    }

    // Exact match to `VocabBitmaskMetadata::is_allowed` and `apply_vocab_bitmask.c`.
    bool is_allowed(uint32_t tok) const noexcept {
        if (tok >= active_cols) return !mask_tail;
        const size_t wi = static_cast<size_t>(tok >> 5u);
        if (wi >= words.size()) return false;
        return ((words[wi] >> (tok & 31u)) & 1u) != 0u;
    }

    uint32_t allowed_count(size_t vocab_size) const noexcept {
        const size_t limit = std::min<size_t>(vocab_size, static_cast<size_t>(active_cols));
        uint32_t count = 0u;
        const size_t full_words = limit >> 5u;
        const uint32_t rem_bits = static_cast<uint32_t>(limit & 31u);
        const size_t avail_full = std::min(full_words, words.size());
        for (size_t wi = 0u; wi < avail_full; ++wi) {
            count += static_cast<uint32_t>(std::popcount(words[wi]));
        }
        if (rem_bits != 0u && full_words < words.size()) {
            const uint32_t tail_mask = (1u << rem_bits) - 1u;
            count += static_cast<uint32_t>(std::popcount(words[full_words] & tail_mask));
        }
        if (!mask_tail && vocab_size > limit) {
            count += static_cast<uint32_t>(vocab_size - limit);
        }
        return count;
    }

    static VocabBitmask all_allowed(uint32_t active_cols,
                                    bool mask_tail = true,
                                    bool defer_until_think_close = false,
                                    std::string mode = {}) {
        VocabBitmask bm{};
        bm.active_cols             = active_cols;
        bm.mask_tail               = mask_tail;
        bm.defer_until_think_close = defer_until_think_close;
        bm.enforced_via_vocab_scan = false;
        bm.mode                    = std::move(mode);
        const size_t nw = active_cols == 0u ? 0u : static_cast<size_t>((uint64_t(active_cols) + 31ull) >> 5u);
        bm.words.assign(nw, 0xFFFFFFFFu);
        const uint32_t rem = active_cols & 31u;
        if (rem != 0u && !bm.words.empty()) {
            bm.words.back() = (1u << rem) - 1u;
        }
        bm.recompute_fast_flags();
        return bm;
    }

    static VocabBitmask from_u32_words(std::span<const uint32_t> words_in,
                                       uint32_t active_cols,
                                       bool mask_tail = true,
                                       bool defer_until_think_close = false,
                                       std::string mode = {}) {
        VocabBitmask bm{};
        bm.active_cols             = active_cols;
        bm.mask_tail               = mask_tail;
        bm.defer_until_think_close = defer_until_think_close;
        bm.enforced_via_vocab_scan = true;
        bm.mode                    = std::move(mode);
        bm.words.assign(words_in.begin(), words_in.end());
        bm.recompute_fast_flags();
        return bm;
    }

    // Unpacks little-endian u64 words so bit (tok & 63) of words64[tok >> 6] matches
    // bit (tok & 31) of words[tok >> 5] byte-for-byte.
    static VocabBitmask from_u64_words(std::span<const uint64_t> words64,
                                       uint32_t active_cols,
                                       bool mask_tail = true,
                                       bool defer_until_think_close = false,
                                       std::string mode = {}) {
        VocabBitmask bm{};
        bm.active_cols             = active_cols;
        bm.mask_tail               = mask_tail;
        bm.defer_until_think_close = defer_until_think_close;
        bm.enforced_via_vocab_scan = true;
        bm.mode                    = std::move(mode);
        const size_t need_u32 = active_cols == 0u ? 0u : static_cast<size_t>((uint64_t(active_cols) + 31ull) >> 5u);
        bm.words.reserve(std::max(need_u32, words64.size() * 2u));
        for (const uint64_t w64 : words64) {
            if (need_u32 > 0u && bm.words.size() >= need_u32) break;
            bm.words.push_back(static_cast<uint32_t>(w64 & 0xFFFFFFFFull));
            if (need_u32 == 0u || bm.words.size() < need_u32) {
                bm.words.push_back(static_cast<uint32_t>(w64 >> 32u));
            }
        }
        bm.recompute_fast_flags();
        return bm;
    }

    // Converts a parsed `banz_glm53_p3::VocabBitmaskPayload` (or compatible struct) cleanly.
    template <typename PayloadT>
    static VocabBitmask from_p3_payload(const PayloadT& p, bool defer_until_think_close = false) {
        if (!p.present || p.active_cols == 0u || p.words.empty()) return VocabBitmask{};
        return from_u32_words(p.words, p.active_cols, p.mask_tail, defer_until_think_close, p.mode);
    }
};

// Unpacks raw little-endian bytes into `VocabBitmask::words` (byte `tok >> 3`, bit `tok & 7`).
inline bool decode_bytes_le(std::span<const uint8_t> bytes,
                            uint32_t active_cols,
                            VocabBitmask& out,
                            std::string* err = nullptr,
                            bool mask_tail = true,
                            bool defer_until_think_close = false,
                            std::string mode = {}) {
    out = VocabBitmask{};
    if (active_cols == 0u) {
        if (err) *err = "vocab_bitmask: active_cols must be > 0";
        return false;
    }
    const size_t need_bytes = static_cast<size_t>((uint64_t(active_cols) + 7ull) >> 3u);
    if (bytes.size() < need_bytes) {
        if (err) {
            *err = "vocab_bitmask: decoded " + std::to_string(bytes.size()) + " bytes, need at least " +
                   std::to_string(need_bytes);
        }
        return false;
    }
    const size_t need_u32 = static_cast<size_t>((uint64_t(active_cols) + 31ull) >> 5u);
    out.words.assign(need_u32, 0u);
    for (size_t wi = 0u; wi < need_u32; ++wi) {
        const size_t off = wi * 4u;
        uint32_t w = 0u;
        for (size_t b = 0u; b < 4u && (off + b) < bytes.size(); ++b) {
            w |= static_cast<uint32_t>(bytes[off + b]) << (b * 8u);
        }
        out.words[wi] = w;
    }
    out.active_cols             = active_cols;
    out.mask_tail               = mask_tail;
    out.defer_until_think_close = defer_until_think_close;
    out.enforced_via_vocab_scan = true;
    out.mode                    = std::move(mode);
    out.recompute_fast_flags();
    return true;
}

namespace detail {

inline int base64_sextet(unsigned char c) noexcept {
    if (c >= 'A' && c <= 'Z') return static_cast<int>(c - 'A');
    if (c >= 'a' && c <= 'z') return static_cast<int>(c - 'a') + 26;
    if (c >= '0' && c <= '9') return static_cast<int>(c - '0') + 52;
    if (c == '+' || c == '-') return 62;
    if (c == '/' || c == '_') return 63;
    return -1;
}

inline int hex_nibble(unsigned char c) noexcept {
    if (c >= '0' && c <= '9') return static_cast<int>(c - '0');
    if (c >= 'a' && c <= 'f') return static_cast<int>(c - 'a') + 10;
    if (c >= 'A' && c <= 'F') return static_cast<int>(c - 'A') + 10;
    return -1;
}

} // namespace detail

// Decodes RFC 4648 base64 (standard or URL-safe) little-endian bitmask bytes into `VocabBitmask`.
inline bool decode_base64(std::string_view b64,
                          uint32_t active_cols,
                          VocabBitmask& out,
                          std::string* err = nullptr,
                          bool mask_tail = true,
                          bool defer_until_think_close = false,
                          std::string mode = {}) {
    out = VocabBitmask{};
    std::vector<uint8_t> bytes;
    bytes.reserve((b64.size() * 3u) / 4u + 3u);

    uint32_t quad[4] = {0u, 0u, 0u, 0u};
    uint32_t qlen    = 0u;
    uint32_t pad     = 0u;
    bool     saw_pad = false;

    for (const char ch : b64) {
        const unsigned char uc = static_cast<unsigned char>(ch);
        if (uc == ' ' || uc == '\t' || uc == '\r' || uc == '\n') continue;
        if (uc == '=') {
            if (qlen < 2u || pad >= 2u) {
                if (err) *err = "vocab_bitmask: malformed base64 padding";
                return false;
            }
            saw_pad     = true;
            quad[qlen++] = 0u;
            ++pad;
        } else {
            if (saw_pad) {
                if (err) *err = "vocab_bitmask: trailing data after base64 padding";
                return false;
            }
            const int v = detail::base64_sextet(uc);
            if (v < 0) {
                if (err) *err = "vocab_bitmask: invalid base64 character";
                return false;
            }
            quad[qlen++] = static_cast<uint32_t>(v);
        }
        if (qlen == 4u) {
            const uint32_t triple = (quad[0] << 18u) | (quad[1] << 12u) | (quad[2] << 6u) | quad[3];
            bytes.push_back(static_cast<uint8_t>((triple >> 16u) & 0xFFu));
            if (pad < 2u) bytes.push_back(static_cast<uint8_t>((triple >> 8u) & 0xFFu));
            if (pad == 0u) bytes.push_back(static_cast<uint8_t>(triple & 0xFFu));
            qlen = 0u;
            pad  = 0u;
        }
    }
    if (qlen == 1u) {
        if (err) *err = "vocab_bitmask: truncated base64 quantum";
        return false;
    }
    if (qlen == 2u) {
        if (saw_pad) {
            if (err) *err = "vocab_bitmask: incomplete base64 padded quantum";
            return false;
        }
        const uint32_t triple = (quad[0] << 18u) | (quad[1] << 12u);
        bytes.push_back(static_cast<uint8_t>((triple >> 16u) & 0xFFu));
    } else if (qlen == 3u) {
        if (saw_pad) {
            if (err) *err = "vocab_bitmask: incomplete base64 padded quantum";
            return false;
        }
        const uint32_t triple = (quad[0] << 18u) | (quad[1] << 12u) | (quad[2] << 6u);
        bytes.push_back(static_cast<uint8_t>((triple >> 16u) & 0xFFu));
        bytes.push_back(static_cast<uint8_t>((triple >> 8u) & 0xFFu));
    }
    return decode_bytes_le(bytes, active_cols, out, err, mask_tail, defer_until_think_close, std::move(mode));
}

// Decodes a hex byte string (optional `0x`/`0X` prefix) of little-endian bitmask bytes.
inline bool decode_hex(std::string_view hex,
                       uint32_t active_cols,
                       VocabBitmask& out,
                       std::string* err = nullptr,
                       bool mask_tail = true,
                       bool defer_until_think_close = false,
                       std::string mode = {}) {
    out = VocabBitmask{};
    size_t i = 0u;
    while (i < hex.size() && std::isspace(static_cast<unsigned char>(hex[i]))) ++i;
    if (i + 1u < hex.size() && hex[i] == '0' && (hex[i + 1u] == 'x' || hex[i + 1u] == 'X')) {
        i += 2u;
    }
    std::vector<uint8_t> bytes;
    bytes.reserve((hex.size() - i) / 2u);
    int hi = -1;
    for (; i < hex.size(); ++i) {
        const unsigned char uc = static_cast<unsigned char>(hex[i]);
        if (std::isspace(uc)) continue;
        const int nib = detail::hex_nibble(uc);
        if (nib < 0) {
            if (err) *err = "vocab_bitmask: invalid hex character";
            return false;
        }
        if (hi < 0) {
            hi = nib;
        } else {
            bytes.push_back(static_cast<uint8_t>((hi << 4) | nib));
            hi = -1;
        }
    }
    if (hi >= 0) {
        if (err) *err = "vocab_bitmask: odd number of hex digits";
        return false;
    }
    return decode_bytes_le(bytes, active_cols, out, err, mask_tail, defer_until_think_close, std::move(mode));
}

namespace detail {

class MiniJsonCursor {
public:
    explicit MiniJsonCursor(std::string_view s) noexcept : s_(s) {}

    void skip_ws() noexcept {
        while (pos_ < s_.size() &&
               (s_[pos_] == ' ' || s_[pos_] == '\t' || s_[pos_] == '\r' || s_[pos_] == '\n')) {
            ++pos_;
        }
    }

    bool eof() noexcept {
        skip_ws();
        return pos_ >= s_.size();
    }

    bool consume(char c) noexcept {
        skip_ws();
        if (pos_ < s_.size() && s_[pos_] == c) {
            ++pos_;
            return true;
        }
        return false;
    }

    bool parse_null() noexcept {
        skip_ws();
        if (s_.substr(pos_, 4u) == "null") {
            pos_ += 4u;
            return true;
        }
        return false;
    }

    bool parse_bool(bool& out) noexcept {
        skip_ws();
        if (s_.substr(pos_, 4u) == "true") {
            pos_ += 4u;
            out = true;
            return true;
        }
        if (s_.substr(pos_, 5u) == "false") {
            pos_ += 5u;
            out = false;
            return true;
        }
        return false;
    }

    bool parse_u64(uint64_t& out) noexcept {
        skip_ws();
        if (pos_ >= s_.size() || s_[pos_] < '0' || s_[pos_] > '9') return false;
        uint64_t v = 0ull;
        while (pos_ < s_.size() && s_[pos_] >= '0' && s_[pos_] <= '9') {
            const uint64_t d = static_cast<uint64_t>(s_[pos_] - '0');
            if (v > (std::numeric_limits<uint64_t>::max() - d) / 10ull) return false;
            v = v * 10ull + d;
            ++pos_;
        }
        out = v;
        return true;
    }

    bool parse_string(std::string& out) {
        skip_ws();
        if (pos_ >= s_.size() || s_[pos_] != '"') return false;
        ++pos_;
        out.clear();
        while (pos_ < s_.size()) {
            const char c = s_[pos_++];
            if (c == '"') return true;
            if (c == '\\') {
                if (pos_ >= s_.size()) return false;
                const char e = s_[pos_++];
                switch (e) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u': {
                        if (pos_ + 4u > s_.size()) return false;
                        uint32_t cp = 0u;
                        for (int k = 0; k < 4; ++k) {
                            const int n = hex_nibble(static_cast<unsigned char>(s_[pos_++]));
                            if (n < 0) return false;
                            cp = (cp << 4u) | static_cast<uint32_t>(n);
                        }
                        out.push_back(cp < 0x80u ? static_cast<char>(cp) : '?');
                        break;
                    }
                    default: return false;
                }
            } else {
                out.push_back(c);
            }
        }
        return false;
    }

    bool skip_value(uint32_t depth = 0u) {
        if (depth > 64u) return false;
        skip_ws();
        if (pos_ >= s_.size()) return false;
        const char c = s_[pos_];
        if (c == '"') {
            std::string tmp;
            return parse_string(tmp);
        }
        if (c == '{') {
            ++pos_;
            if (consume('}')) return true;
            for (;;) {
                std::string k;
                if (!parse_string(k) || !consume(':') || !skip_value(depth + 1u)) return false;
                if (consume('}')) return true;
                if (!consume(',')) return false;
            }
        }
        if (c == '[') {
            ++pos_;
            if (consume(']')) return true;
            for (;;) {
                if (!skip_value(depth + 1u)) return false;
                if (consume(']')) return true;
                if (!consume(',')) return false;
            }
        }
        if (parse_null()) return true;
        bool b = false;
        if (parse_bool(b)) return true;
        // JSON number
        if (c == '-') ++pos_;
        if (pos_ >= s_.size() || s_[pos_] < '0' || s_[pos_] > '9') return false;
        while (pos_ < s_.size() && s_[pos_] >= '0' && s_[pos_] <= '9') ++pos_;
        if (pos_ < s_.size() && s_[pos_] == '.') {
            ++pos_;
            if (pos_ >= s_.size() || s_[pos_] < '0' || s_[pos_] > '9') return false;
            while (pos_ < s_.size() && s_[pos_] >= '0' && s_[pos_] <= '9') ++pos_;
        }
        if (pos_ < s_.size() && (s_[pos_] == 'e' || s_[pos_] == 'E')) {
            ++pos_;
            if (pos_ < s_.size() && (s_[pos_] == '+' || s_[pos_] == '-')) ++pos_;
            if (pos_ >= s_.size() || s_[pos_] < '0' || s_[pos_] > '9') return false;
            while (pos_ < s_.size() && s_[pos_] >= '0' && s_[pos_] <= '9') ++pos_;
        }
        return true;
    }

private:
    std::string_view s_;
    size_t           pos_ = 0u;
};

} // namespace detail

// Parses a `VocabBitmaskMetadata` JSON object (or `null`) matching `server/src/runner_bridge.rs`.
// Accepts `words` (u32 array), `words_u64` (u64 array), `words_b64`/`bitmask_b64` (base64),
// or `words_hex`/`bitmask_hex` (hex).
inline bool parse_vocab_bitmask_json(std::string_view json_obj,
                                     VocabBitmask& out,
                                     std::string* err = nullptr) {
    out = VocabBitmask{};
    detail::MiniJsonCursor cur(json_obj);
    if (cur.parse_null()) {
        if (!cur.eof()) {
            if (err) *err = "vocab_bitmask: trailing characters after null";
            return false;
        }
        return true;
    }
    if (!cur.consume('{')) {
        if (err) *err = "vocab_bitmask: expected JSON object or null";
        return false;
    }
    uint32_t              active_cols             = 0u;
    uint32_t              mask_words              = 0u;
    bool                  mask_tail               = true;
    bool                  defer_until_think_close = false;
    bool                  enforced_via_vocab_scan = true;
    std::string           mode;
    std::vector<uint32_t> words_u32;
    std::vector<uint64_t> words_u64;
    std::string           words_b64;
    std::string           words_hex;
    bool                  has_u32 = false;
    bool                  has_u64 = false;
    bool                  has_b64 = false;
    bool                  has_hex = false;

    if (!cur.consume('}')) {
        for (;;) {
            std::string k;
            if (!cur.parse_string(k) || !cur.consume(':')) {
                if (err) *err = "vocab_bitmask: malformed JSON key";
                return false;
            }
            if (k == "active_cols") {
                uint64_t v = 0ull;
                if (!cur.parse_u64(v) || v > 0xFFFFFFFFull) {
                    if (err) *err = "vocab_bitmask: invalid active_cols";
                    return false;
                }
                active_cols = static_cast<uint32_t>(v);
            } else if (k == "mask_words") {
                uint64_t v = 0ull;
                if (!cur.parse_u64(v) || v > 0xFFFFFFFFull) {
                    if (err) *err = "vocab_bitmask: invalid mask_words";
                    return false;
                }
                mask_words = static_cast<uint32_t>(v);
            } else if (k == "mask_tail") {
                if (!cur.parse_bool(mask_tail)) {
                    if (err) *err = "vocab_bitmask: invalid mask_tail";
                    return false;
                }
            } else if (k == "defer_until_think_close") {
                if (!cur.parse_bool(defer_until_think_close)) {
                    if (err) *err = "vocab_bitmask: invalid defer_until_think_close";
                    return false;
                }
            } else if (k == "enforced_via_vocab_scan") {
                if (!cur.parse_bool(enforced_via_vocab_scan)) {
                    if (err) *err = "vocab_bitmask: invalid enforced_via_vocab_scan";
                    return false;
                }
            } else if (k == "mode") {
                if (!cur.parse_string(mode)) {
                    if (err) *err = "vocab_bitmask: invalid mode";
                    return false;
                }
            } else if (k == "words") {
                if (!cur.consume('[')) {
                    if (err) *err = "vocab_bitmask: expected array for words";
                    return false;
                }
                words_u32.clear();
                if (!cur.consume(']')) {
                    for (;;) {
                        uint64_t w = 0ull;
                        if (!cur.parse_u64(w) || w > 0xFFFFFFFFull) {
                            if (err) *err = "vocab_bitmask: invalid u32 entry in words";
                            return false;
                        }
                        words_u32.push_back(static_cast<uint32_t>(w));
                        if (cur.consume(']')) break;
                        if (!cur.consume(',')) {
                            if (err) *err = "vocab_bitmask: malformed words array";
                            return false;
                        }
                    }
                }
                has_u32 = true;
            } else if (k == "words_u64") {
                if (!cur.consume('[')) {
                    if (err) *err = "vocab_bitmask: expected array for words_u64";
                    return false;
                }
                words_u64.clear();
                if (!cur.consume(']')) {
                    for (;;) {
                        uint64_t w = 0ull;
                        if (!cur.parse_u64(w)) {
                            if (err) *err = "vocab_bitmask: invalid u64 entry in words_u64";
                            return false;
                        }
                        words_u64.push_back(w);
                        if (cur.consume(']')) break;
                        if (!cur.consume(',')) {
                            if (err) *err = "vocab_bitmask: malformed words_u64 array";
                            return false;
                        }
                    }
                }
                has_u64 = true;
            } else if (k == "words_b64" || k == "bitmask_b64") {
                if (!cur.parse_string(words_b64)) {
                    if (err) *err = "vocab_bitmask: invalid base64 string";
                    return false;
                }
                has_b64 = true;
            } else if (k == "words_hex" || k == "bitmask_hex") {
                if (!cur.parse_string(words_hex)) {
                    if (err) *err = "vocab_bitmask: invalid hex string";
                    return false;
                }
                has_hex = true;
            } else {
                if (!cur.skip_value()) {
                    if (err) *err = "vocab_bitmask: malformed field value";
                    return false;
                }
            }
            if (cur.consume('}')) break;
            if (!cur.consume(',')) {
                if (err) *err = "vocab_bitmask: expected ',' or '}'";
                return false;
            }
        }
    }
    if (!cur.eof()) {
        if (err) *err = "vocab_bitmask: trailing characters after JSON object";
        return false;
    }
    if (active_cols == 0u) {
        if (err) *err = "vocab_bitmask: missing or zero active_cols";
        return false;
    }
    if (has_u32) {
        out = VocabBitmask::from_u32_words(words_u32, active_cols, mask_tail, defer_until_think_close, mode);
    } else if (has_u64) {
        out = VocabBitmask::from_u64_words(words_u64, active_cols, mask_tail, defer_until_think_close, mode);
    } else if (has_b64) {
        if (!decode_base64(words_b64, active_cols, out, err, mask_tail, defer_until_think_close, mode)) return false;
    } else if (has_hex) {
        if (!decode_hex(words_hex, active_cols, out, err, mask_tail, defer_until_think_close, mode)) return false;
    } else {
        if (err) *err = "vocab_bitmask: missing bitmask payload (words / words_u64 / words_b64 / words_hex)";
        return false;
    }
    out.enforced_via_vocab_scan = enforced_via_vocab_scan;
    const uint32_t need_words   = out.expected_words();
    if (out.words.size() < static_cast<size_t>(need_words)) {
        if (err) *err = "vocab_bitmask: word count shorter than ceil(active_cols / 32)";
        out = VocabBitmask{};
        return false;
    }
    if (mask_words != 0u && mask_words != need_words) {
        if (err) *err = "vocab_bitmask: mask_words disagrees with ceil(active_cols / 32)";
        out = VocabBitmask{};
        return false;
    }
    return true;
}

// Inserts `,"per_step_vocab_bitmask":true|false` before the closing `}` of a `ready` JSON line
// unless already present.
inline std::string inject_per_step_vocab_bitmask_cap(std::string ready_json, bool enabled) {
    if (ready_json.find("\"per_step_vocab_bitmask\"") != std::string::npos) return ready_json;
    const size_t close = ready_json.rfind('}');
    if (close == std::string::npos) return ready_json;
    const std::string field = std::string(",\"per_step_vocab_bitmask\":") + (enabled ? "true" : "false");
    ready_json.insert(close, field);
    return ready_json;
}

// ============================================================================
// High-speed FP32 logit masking & selection (full-vocab and TP-sharded)
// ============================================================================

// Applies `mask` in-place to `logits`, setting every disallowed token to `-inf`.
// Exact zero-overhead no-op when `mask == nullptr` or `!mask->should_mask(...)`.
inline void apply_vocab_bitmask_inplace(std::span<float> logits,
                                        const VocabBitmask* mask,
                                        bool in_thinking = false) noexcept {
    if (mask == nullptr || logits.empty() || !mask->should_mask(logits.size(), in_thinking)) return;
    const float    neg_inf = -std::numeric_limits<float>::infinity();
    const size_t   n       = logits.size();
    const size_t   active  = std::min<size_t>(n, static_cast<size_t>(mask->active_cols));
    const size_t   n_words = mask->words.size();
    const uint32_t* wptr   = mask->words.data();
    float*         dst     = logits.data();

    size_t idx = 0u;
    const size_t full_words = active >> 5u;
    for (size_t wi = 0u; wi < full_words; ++wi, idx += 32u) {
        const uint32_t w = wi < n_words ? wptr[wi] : 0u;
        if (w == 0xFFFFFFFFu) continue;
        if (w == 0u) {
            for (size_t b = 0u; b < 32u; ++b) dst[idx + b] = neg_inf;
            continue;
        }
        uint32_t forbid = ~w;
        while (forbid != 0u) {
            const uint32_t b = static_cast<uint32_t>(std::countr_zero(forbid));
            dst[idx + b]     = neg_inf;
            forbid &= (forbid - 1u);
        }
    }
    if (idx < active) {
        const size_t wi  = idx >> 5u;
        const uint32_t w = wi < n_words ? wptr[wi] : 0u;
        for (size_t b = 0u; idx + b < active; ++b) {
            if (((w >> b) & 1u) == 0u) dst[idx + b] = neg_inf;
        }
    }
    if (mask->mask_tail && active < n) {
        for (size_t i = active; i < n; ++i) dst[i] = neg_inf;
    }
}

// Non-mutating copy + mask (preserves cached prompt-end logits for prefix reuse).
inline void apply_vocab_bitmask_copy(std::span<const float> src,
                                     std::vector<float>& dst,
                                     const VocabBitmask* mask,
                                     bool in_thinking = false) {
    dst.assign(src.begin(), src.end());
    apply_vocab_bitmask_inplace(dst, mask, in_thinking);
}

// Applies `mask` in-place to a single TP rank shard covering global tokens `[vocab_offset, vocab_offset + shard.size())`.
inline void apply_vocab_bitmask_shard_inplace(std::span<float> shard,
                                              size_t vocab_offset,
                                              const VocabBitmask* mask,
                                              bool in_thinking = false) noexcept {
    if (mask == nullptr || shard.empty()) return;
    const size_t total_end = vocab_offset + shard.size();
    if (!mask->should_mask(total_end, in_thinking)) return;
    const float     neg_inf = -std::numeric_limits<float>::infinity();
    const size_t    n       = shard.size();
    const size_t    n_words = mask->words.size();
    const uint32_t* wptr    = mask->words.data();
    float*          dst     = shard.data();

    for (size_t i = 0u; i < n;) {
        const size_t g = vocab_offset + i;
        if (g >= static_cast<size_t>(mask->active_cols)) {
            if (mask->mask_tail) {
                for (; i < n; ++i) dst[i] = neg_inf;
            }
            return;
        }
        if ((g & 31u) == 0u && i + 32u <= n && g + 32u <= static_cast<size_t>(mask->active_cols)) {
            const size_t wi  = g >> 5u;
            const uint32_t w = wi < n_words ? wptr[wi] : 0u;
            if (w == 0xFFFFFFFFu) {
                i += 32u;
                continue;
            }
            if (w == 0u) {
                for (size_t b = 0u; b < 32u; ++b) dst[i + b] = neg_inf;
                i += 32u;
                continue;
            }
            uint32_t forbid = ~w;
            while (forbid != 0u) {
                const uint32_t b = static_cast<uint32_t>(std::countr_zero(forbid));
                dst[i + b]       = neg_inf;
                forbid &= (forbid - 1u);
            }
            i += 32u;
            continue;
        }
        const size_t wi  = g >> 5u;
        const uint32_t w = wi < n_words ? wptr[wi] : 0u;
        if (((w >> (g & 31u)) & 1u) == 0u) dst[i] = neg_inf;
        ++i;
    }
}

struct MaskedArgmaxResult {
    int32_t token_id = -1;
    float   best_val = -std::numeric_limits<float>::infinity();
    bool    any_nan  = false;
};

namespace detail {

inline void consider_argmax_lane(float v, int32_t id, MaskedArgmaxResult& acc) noexcept {
    if (std::isnan(v) || (std::isinf(v) && v > 0.0f)) {
        acc.any_nan = true;
        return;
    }
    if (!std::isfinite(v)) return;
    if (acc.token_id < 0 || v > acc.best_val || (v == acc.best_val && id < acc.token_id)) {
        acc.best_val = v;
        acc.token_id = id;
    }
}

inline void scan_argmax_range(std::span<const float> shard,
                              size_t vocab_offset,
                              const VocabBitmask* mask,
                              bool use_mask,
                              MaskedArgmaxResult& acc) noexcept {
    const float* p = shard.data();
    const size_t n = shard.size();
    if (!use_mask) {
        for (size_t i = 0u; i < n; ++i) {
            consider_argmax_lane(p[i], static_cast<int32_t>(vocab_offset + i), acc);
        }
        return;
    }
    const size_t    n_words = mask->words.size();
    const uint32_t* wptr    = mask->words.data();
    const size_t    ac      = static_cast<size_t>(mask->active_cols);
    for (size_t i = 0u; i < n;) {
        const size_t g = vocab_offset + i;
        if (g >= ac) {
            if (!mask->mask_tail) {
                for (; i < n; ++i) {
                    consider_argmax_lane(p[i], static_cast<int32_t>(vocab_offset + i), acc);
                }
            }
            return;
        }
        if ((g & 31u) == 0u && i + 32u <= n && g + 32u <= ac) {
            const size_t wi  = g >> 5u;
            uint32_t     w   = wi < n_words ? wptr[wi] : 0u;
            while (w != 0u) {
                const uint32_t b = static_cast<uint32_t>(std::countr_zero(w));
                consider_argmax_lane(p[i + b], static_cast<int32_t>(g + b), acc);
                w &= (w - 1u);
            }
            i += 32u;
            continue;
        }
        const size_t wi  = g >> 5u;
        const uint32_t w = wi < n_words ? wptr[wi] : 0u;
        if (((w >> (g & 31u)) & 1u) != 0u) {
            consider_argmax_lane(p[i], static_cast<int32_t>(g), acc);
        }
        ++i;
    }
}

} // namespace detail

// Exact greedy argmax over allowed tokens (lowest token ID on ties, fail-closed `-1` on allowed
// NaN/+inf or when zero finite allowed tokens exist). Disallowed tokens are skipped word-by-word.
inline MaskedArgmaxResult masked_argmax(std::span<const float> logits,
                                        const VocabBitmask* mask,
                                        bool in_thinking = false) noexcept {
    MaskedArgmaxResult acc{};
    if (logits.empty()) return acc;
    const bool use_mask = (mask != nullptr && mask->should_mask(logits.size(), in_thinking));
    detail::scan_argmax_range(logits, 0u, mask, use_mask, acc);
    if (acc.any_nan) acc.token_id = -1;
    return acc;
}

// Zero-copy masked argmax directly across TP rank shards `shards[0..world-1]`.
inline bool masked_argmax_shards(const std::vector<std::vector<float>>& shards,
                                 const VocabBitmask* mask,
                                 int32_t& tok_out,
                                 size_t expected_vocab,
                                 std::string& err,
                                 bool in_thinking = false) {
    tok_out            = -1;
    const bool use_mask = (mask != nullptr && mask->should_mask(expected_vocab, in_thinking));
    MaskedArgmaxResult acc{};
    size_t vocab_off = 0u;
    for (const std::vector<float>& s : shards) {
        detail::scan_argmax_range(s, vocab_off, mask, use_mask, acc);
        vocab_off += s.size();
    }
    if (vocab_off != expected_vocab) {
        err = "masked argmax reduced " + std::to_string(vocab_off) + " logits, not the vocab " +
              std::to_string(expected_vocab);
        return false;
    }
    tok_out = acc.any_nan ? -1 : acc.token_id;
    return true;
}

// Zero-copy masked argmax directly across a single row of `batch_shards[rank][row]`.
inline bool masked_argmax_batch_row(const std::vector<std::vector<std::vector<float>>>& batch_shards,
                                    size_t row,
                                    const VocabBitmask* mask,
                                    int32_t& tok_out,
                                    size_t expected_vocab,
                                    std::string& err,
                                    bool in_thinking = false) {
    tok_out            = -1;
    const bool use_mask = (mask != nullptr && mask->should_mask(expected_vocab, in_thinking));
    MaskedArgmaxResult acc{};
    size_t vocab_off = 0u;
    for (size_t rank = 0u; rank < batch_shards.size(); ++rank) {
        if (row >= batch_shards[rank].size()) {
            err = "rank " + std::to_string(rank) + " returned " + std::to_string(batch_shards[rank].size()) +
                  " batch logit rows, needed row " + std::to_string(row);
            return false;
        }
        const std::vector<float>& s = batch_shards[rank][row];
        detail::scan_argmax_range(s, vocab_off, mask, use_mask, acc);
        vocab_off += s.size();
    }
    if (vocab_off != expected_vocab) {
        err = "masked batch argmax reduced " + std::to_string(vocab_off) + " logits, not the vocab " +
              std::to_string(expected_vocab);
        return false;
    }
    tok_out = acc.any_nan ? -1 : acc.token_id;
    return true;
}

struct MaskedCand {
    float   val = -std::numeric_limits<float>::infinity();
    int32_t id  = -1;
};

namespace detail {

struct Topk64Acc {
    std::array<MaskedCand, kTopkMax> heap{};
    uint32_t                         size    = 0u;
    bool                             any_nan = false;

    static bool better(const MaskedCand& a, const MaskedCand& b) noexcept {
        return a.val > b.val || (a.val == b.val && a.id < b.id);
    }

    void consider(float v, int32_t id) noexcept {
        if (std::isnan(v) || (std::isinf(v) && v > 0.0f)) {
            any_nan = true;
            return;
        }
        if (!std::isfinite(v)) return;
        const MaskedCand c{v, id};
        if (size < kTopkMax) {
            heap[size++] = c;
            if (size == kTopkMax) std::make_heap(heap.begin(), heap.end(), better);
            return;
        }
        if (better(c, heap[0])) {
            std::pop_heap(heap.begin(), heap.end(), better);
            heap[kTopkMax - 1u] = c;
            std::push_heap(heap.begin(), heap.end(), better);
        }
    }

    bool finish(std::array<MaskedCand, kTopkMax>& out, uint32_t& out_count) noexcept {
        out_count = 0u;
        if (any_nan || size == 0u) return false;
        std::sort(heap.begin(), heap.begin() + static_cast<std::ptrdiff_t>(size), better);
        for (uint32_t i = 0u; i < size; ++i) out[i] = heap[i];
        out_count = size;
        return true;
    }
};

inline void scan_topk64_range(std::span<const float> shard,
                              size_t vocab_offset,
                              const VocabBitmask* mask,
                              bool use_mask,
                              Topk64Acc& acc) noexcept {
    const float* p = shard.data();
    const size_t n = shard.size();
    if (!use_mask) {
        for (size_t i = 0u; i < n; ++i) {
            acc.consider(p[i], static_cast<int32_t>(vocab_offset + i));
        }
        return;
    }
    const size_t    n_words = mask->words.size();
    const uint32_t* wptr    = mask->words.data();
    const size_t    ac      = static_cast<size_t>(mask->active_cols);
    for (size_t i = 0u; i < n;) {
        const size_t g = vocab_offset + i;
        if (g >= ac) {
            if (!mask->mask_tail) {
                for (; i < n; ++i) acc.consider(p[i], static_cast<int32_t>(vocab_offset + i));
            }
            return;
        }
        if ((g & 31u) == 0u && i + 32u <= n && g + 32u <= ac) {
            const size_t wi = g >> 5u;
            uint32_t     w  = wi < n_words ? wptr[wi] : 0u;
            while (w != 0u) {
                const uint32_t b = static_cast<uint32_t>(std::countr_zero(w));
                acc.consider(p[i + b], static_cast<int32_t>(g + b));
                w &= (w - 1u);
            }
            i += 32u;
            continue;
        }
        const size_t wi  = g >> 5u;
        const uint32_t w = wi < n_words ? wptr[wi] : 0u;
        if (((w >> (g & 31u)) & 1u) != 0u) {
            acc.consider(p[i], static_cast<int32_t>(g));
        }
        ++i;
    }
}

} // namespace detail

// Extracts up to 64 highest finite allowed candidates sorted by `(val desc, id asc)`.
// Returns false (fail-closed) when no finite allowed candidate exists or an allowed candidate is NaN/+inf.
inline bool masked_topk64(std::span<const float> logits,
                          const VocabBitmask* mask,
                          std::array<MaskedCand, kTopkMax>& out,
                          uint32_t& out_count,
                          bool in_thinking = false) noexcept {
    out_count = 0u;
    if (logits.empty()) return false;
    const bool use_mask = (mask != nullptr && mask->should_mask(logits.size(), in_thinking));
    detail::Topk64Acc acc{};
    detail::scan_topk64_range(logits, 0u, mask, use_mask, acc);
    return acc.finish(out, out_count);
}

// Zero-copy masked top-64 directly across TP rank shards `shards[0..world-1]`.
inline bool masked_topk64_shards(const std::vector<std::vector<float>>& shards,
                                 const VocabBitmask* mask,
                                 std::array<MaskedCand, kTopkMax>& out,
                                 uint32_t& out_count,
                                 size_t expected_vocab,
                                 std::string& err,
                                 bool in_thinking = false) {
    out_count          = 0u;
    const bool use_mask = (mask != nullptr && mask->should_mask(expected_vocab, in_thinking));
    detail::Topk64Acc acc{};
    size_t vocab_off = 0u;
    for (const std::vector<float>& s : shards) {
        detail::scan_topk64_range(s, vocab_off, mask, use_mask, acc);
        vocab_off += s.size();
    }
    if (vocab_off != expected_vocab) {
        err = "masked topk reduced " + std::to_string(vocab_off) + " logits, not the vocab " +
              std::to_string(expected_vocab);
        return false;
    }
    (void)acc.finish(out, out_count);
    return true;
}

// Zero-copy masked top-64 directly across a single row of `batch_shards[rank][row]`.
inline bool masked_topk64_batch_row(const std::vector<std::vector<std::vector<float>>>& batch_shards,
                                    size_t row,
                                    const VocabBitmask* mask,
                                    std::array<MaskedCand, kTopkMax>& out,
                                    uint32_t& out_count,
                                    size_t expected_vocab,
                                    std::string& err,
                                    bool in_thinking = false) {
    out_count          = 0u;
    const bool use_mask = (mask != nullptr && mask->should_mask(expected_vocab, in_thinking));
    detail::Topk64Acc acc{};
    size_t vocab_off = 0u;
    for (size_t rank = 0u; rank < batch_shards.size(); ++rank) {
        if (row >= batch_shards[rank].size()) {
            err = "rank " + std::to_string(rank) + " returned " + std::to_string(batch_shards[rank].size()) +
                  " batch logit rows, needed row " + std::to_string(row);
            return false;
        }
        const std::vector<float>& s = batch_shards[rank][row];
        detail::scan_topk64_range(s, vocab_off, mask, use_mask, acc);
        vocab_off += s.size();
    }
    if (vocab_off != expected_vocab) {
        err = "masked batch topk reduced " + std::to_string(vocab_off) + " logits, not the vocab " +
              std::to_string(expected_vocab);
        return false;
    }
    (void)acc.finish(out, out_count);
    return true;
}

// ============================================================================
// Per-slot active bitmask table with single-branch zero-cost idle fast path
// ============================================================================

class SlotMaskTable {
public:
    explicit SlotMaskTable(size_t max_slots = 1u) : entries_(std::max<size_t>(1u, max_slots)) {}

    void resize(size_t max_slots) {
        entries_.assign(std::max<size_t>(1u, max_slots), Entry{});
        active_count_ = 0u;
    }

    bool any_active() const noexcept { return active_count_ != 0u; }

    void set(uint32_t slot_id, VocabBitmask mask) {
        if (slot_id >= entries_.size()) return;
        Entry& e = entries_[slot_id];
        const bool was = !e.mask.empty();
        e.mask         = std::move(mask);
        const bool now = !e.mask.empty();
        if (!was && now) ++active_count_;
        else if (was && !now && active_count_ > 0u) --active_count_;
    }

    template <typename PayloadT>
    void set_from_p3(uint32_t slot_id, const PayloadT& payload, bool defer_until_think_close = false) {
        set(slot_id, VocabBitmask::from_p3_payload(payload, defer_until_think_close));
    }

    void set_thinking(uint32_t slot_id, bool in_thinking) noexcept {
        if (slot_id < entries_.size()) entries_[slot_id].in_thinking = in_thinking;
    }

    bool in_thinking(uint32_t slot_id) const noexcept {
        return slot_id < entries_.size() && entries_[slot_id].in_thinking;
    }

    void clear(uint32_t slot_id) noexcept {
        if (slot_id >= entries_.size()) return;
        Entry& e = entries_[slot_id];
        if (!e.mask.empty() && active_count_ > 0u) --active_count_;
        e.mask        = VocabBitmask{};
        e.in_thinking = false;
    }

    // Returns nullptr immediately (zero overhead) unless `slot_id` has an active non-bypassed mask.
    const VocabBitmask* active_for(uint32_t slot_id, size_t vocab_size) const noexcept {
        if (active_count_ == 0u || slot_id >= entries_.size()) return nullptr;
        const Entry& e = entries_[slot_id];
        return e.mask.should_mask(vocab_size, e.in_thinking) ? &e.mask : nullptr;
    }

private:
    struct Entry {
        VocabBitmask mask{};
        bool         in_thinking = false;
    };

    std::vector<Entry> entries_;
    size_t             active_count_ = 0u;
};

} // namespace banz::dsv41::guided
