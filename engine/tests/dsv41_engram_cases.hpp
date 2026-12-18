#pragma once
// Readers of the P6 oracle files (tests/engram_oracle.py): hash_cases.bin and rows_w<world>.bin. Shared by
// test_dsv41_engram and the engram bench.
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

namespace banz::dsv41::engram_cases {

struct HashCall {
    uint32_t             seq = 0, start = 0;
    std::vector<int64_t> tokens;
    std::vector<uint8_t> keep;  // empty: every position takes part
    std::vector<int64_t> ids;   // [n][layers][cols]
};

struct Rows {
    uint32_t              tokens = 0, layers = 0, width = 0, world = 0;
    std::vector<uint16_t> bf16;  // [tokens][layers][width]
};

inline bool read_file(const std::string& path, std::vector<uint8_t>& out) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    out.assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
    return true;
}

class Cursor {
public:
    explicit Cursor(const std::vector<uint8_t>& b) : b_(b) {}
    template <typename T>
    bool get(T* dst, size_t count) {
        const size_t bytes = count * sizeof(T);
        if (pos_ + bytes > b_.size()) return false;
        std::memcpy(dst, b_.data() + pos_, bytes);
        pos_ += bytes;
        return true;
    }
    bool magic(const char* m) {
        char got[8];
        return get(got, 8) && std::memcmp(got, m, 8) == 0;
    }

private:
    const std::vector<uint8_t>& b_;
    size_t                      pos_ = 0;
};

inline bool read_call(Cursor& c, size_t ids_per_token, HashCall& call) {
    uint32_t head[4];
    if (!c.get(head, 4)) return false;
    call.seq   = head[0];
    call.start = head[1];
    call.tokens.resize(head[2]);
    call.keep.resize(head[3] ? head[2] : 0u);
    call.ids.resize(size_t(head[2]) * ids_per_token);
    return c.get(call.tokens.data(), call.tokens.size()) && c.get(call.keep.data(), call.keep.size()) &&
           c.get(call.ids.data(), call.ids.size());
}

// `ids_per_token` = layers x cols of the tables the oracle used.
inline bool read_hash_cases(const std::string& path, size_t ids_per_token, std::vector<HashCall>& out) {
    std::vector<uint8_t> blob;
    if (!read_file(path, blob)) return false;
    Cursor   c(blob);
    uint32_t calls = 0;
    if (!c.magic("BZEC0001") || !c.get(&calls, 1)) return false;
    out.assign(calls, HashCall{});
    for (auto& call : out) {
        if (!read_call(c, ids_per_token, call)) return false;
    }
    return true;
}

inline bool read_rows(const std::string& path, Rows& out) {
    std::vector<uint8_t> blob;
    if (!read_file(path, blob)) return false;
    Cursor   c(blob);
    uint32_t head[4];
    if (!c.magic("BZER0001") || !c.get(head, 4)) return false;
    out.tokens = head[0];
    out.layers = head[1];
    out.width  = head[2];
    out.world  = head[3];
    out.bf16.resize(size_t(out.tokens) * out.layers * out.width);
    return c.get(out.bf16.data(), out.bf16.size());
}

}  // namespace banz::dsv41::engram_cases
