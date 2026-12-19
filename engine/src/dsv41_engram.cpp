// Banz F1 Engine: the DeepSeek V4.1 Flash 1214 engram host side (banz/dsv41_engram.hpp).
#include "banz/dsv41_engram.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <iterator>
#include <limits>
#include <sys/mman.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <unordered_set>

namespace banz::dsv41 {
namespace {

constexpr uint32_t kTablesVersion        = 1u;
constexpr uint32_t kBlock                = 32u;        // values per E8M0 scale and per act_quant group
constexpr float    kFp8Max               = 448.0f;
constexpr float    kInvFp8Max            = static_cast<float>(1.0 / 448.0);
constexpr float    kAmaxFloor            = 1e-4f;      // kernel.py act_quant clamps amax here
constexpr size_t   kParallelMinPositions = 64u;        // fewer positions run on the calling thread
constexpr size_t   kPositionsPerThread   = 16u;
constexpr size_t   kWarmChunk            = 1ull << 30u; // warm() hands out 1 GiB spans
constexpr int      kMadvPopulateRead     = 22;          // MADV_POPULATE_READ (Linux 5.14), absent from older headers

bool fail(std::string* err, const std::string& msg) {
    if (err != nullptr) *err = msg;
    return false;
}

uint32_t crc32(const uint8_t* p, size_t n) noexcept {
    static const auto table = [] {
        std::array<uint32_t, 256> t{};
        for (uint32_t i = 0; i < 256u; ++i) {
            uint32_t c = i;
            for (int k = 0; k < 8; ++k) c = (c & 1u) ? 0xEDB88320u ^ (c >> 1u) : c >> 1u;
            t[i] = c;
        }
        return t;
    }();
    uint32_t c = 0xFFFFFFFFu;
    for (size_t i = 0; i < n; ++i) c = table[(c ^ p[i]) & 0xFFu] ^ (c >> 8u);
    return c ^ 0xFFFFFFFFu;
}

// Bounded little endian reads over [0, end) of a byte buffer.
class Reader {
public:
    Reader(const std::vector<uint8_t>& b, size_t end) : b_(b), end_(end) {}
    template <typename T>
    bool get(T* dst, size_t count) {
        const size_t bytes = count * sizeof(T);
        if (count > end_ / sizeof(T) || pos_ + bytes > end_) return false;
        std::memcpy(dst, b_.data() + pos_, bytes);
        pos_ += bytes;
        return true;
    }
    bool at_end() const noexcept { return pos_ == end_; }

private:
    const std::vector<uint8_t>& b_;
    size_t                      end_ = 0u, pos_ = 0u;
};

bool is_prime(int64_t n) noexcept {
    if (n < 2) return false;
    if (n % 2 == 0) return n == 2;
    for (int64_t f = 3; f * f <= n; f += 2) {
        if (n % f == 0) return false;
    }
    return true;
}

bool read_header(Reader& r, EngramTables& t, uint32_t& vocab, std::string* err) {
    char     magic[8];
    uint32_t h[6];
    if (!r.get(magic, 8) || std::memcmp(magic, "BZEG0001", 8) != 0 || !r.get(h, 6) || !r.get(&t.pad, 1)) {
        return fail(err, "engram tables: not an engram_hash_tables.bin (magic BZEG0001)");
    }
    if (h[0] != kTablesVersion) return fail(err, "engram tables: version " + std::to_string(h[0]) + ", want 1");
    t.max_ngram        = h[2];
    t.heads            = h[3];
    vocab              = h[4];
    t.compressed_vocab = h[5];
    const bool ok = h[1] >= 1u && h[1] <= 64u && t.max_ngram >= 2u && t.max_ngram <= kEngramMaxNgram &&
                    t.heads >= 1u && t.heads <= 64u && vocab >= 1u && t.compressed_vocab >= 1u && t.pad >= 0 &&
                    t.pad < int64_t(t.compressed_vocab);
    if (!ok) return fail(err, "engram tables: header out of range (layers 1..64, max_ngram 2..8, heads 1..64, pad)");
    t.layer_ids.resize(h[1]);
    return true;
}

bool read_arrays(Reader& r, EngramTables& t, uint32_t vocab, std::string* err) {
    const size_t layers = t.layer_ids.size(), per_layer = t.cols();
    t.token_map.resize(vocab);
    t.multipliers.resize(layers * t.max_ngram);
    t.primes.resize(layers * per_layer);
    t.offsets.resize(layers * per_layer);
    const bool ok = r.get(t.layer_ids.data(), layers) && r.get(t.token_map.data(), vocab) &&
                    r.get(t.multipliers.data(), t.multipliers.size()) && r.get(t.primes.data(), t.primes.size()) &&
                    r.get(t.offsets.data(), t.offsets.size());
    return ok || fail(err, "engram tables: the file ends inside the hash tables");
}

bool read_layout(Reader& r, EngramTables& t, std::string* err) {
    uint32_t h[3];
    if (!r.get(h, 3) || h[2] == 0u || h[2] > 4096u) return fail(err, "engram tables: bad host table layout header");
    t.row_bytes = h[0];
    t.head_dim  = h[1];
    t.table_file.resize(h[2]);
    t.tables.resize(t.layer_ids.size());
    if (!r.get(t.table_file.data(), h[2])) return fail(err, "engram tables: the file ends inside the table name");
    for (size_t l = 0; l < t.tables.size(); ++l) {
        uint64_t v[2];
        if (!r.get(v, 2)) return fail(err, "engram tables: the file ends inside the table layout");
        t.tables[l] = EngramLayerTable{t.layer_ids[l], v[0], v[1]};
    }
    if (t.table_file.find('/') != std::string::npos) return fail(err, "engram tables: the table name has a '/'");
    const bool rows_ok = t.head_dim > 0u && t.head_dim % kBlock == 0u && t.row_bytes == t.head_dim + t.head_dim / kBlock;
    return rows_ok || fail(err, "engram tables: a row must be head_dim E4M3 codes then head_dim / 32 E8M0 scales");
}

// Multipliers odd and inside int64 for any compressed id; primes prime and never reused; offsets their running sums;
// each layer's rows their sum; every compressed id inside the compressed vocab.
bool check_tables(const EngramTables& t, std::string* err) {
    const auto limit = std::numeric_limits<int64_t>::max() / int64_t(t.compressed_vocab);
    for (int64_t m : t.multipliers) {
        if (m <= 0 || m % 2 == 0 || m > limit) return fail(err, "engram tables: a multiplier is not odd or overflows");
    }
    std::unordered_set<int64_t> seen;
    for (uint32_t l = 0; l < t.layers(); ++l) {
        int64_t sum = 0;
        for (uint32_t j = 0; j < t.cols(); ++j) {
            const int64_t p = t.primes[l * t.cols() + j];
            if (!is_prime(p) || !seen.insert(p).second || t.offsets[l * t.cols() + j] != sum) {
                return fail(err, "engram tables: layer " + std::to_string(t.layer_ids[l]) + " bucket " +
                                     std::to_string(j) + " prime or offset is wrong");
            }
            sum += p;
        }
        if (uint64_t(sum) != t.tables[l].rows) return fail(err, "engram tables: layer rows differ from the primes");
    }
    const bool ids_ok = std::all_of(t.token_map.begin(), t.token_map.end(),
                                    [&](uint32_t c) { return c < t.compressed_vocab; });
    return ids_ok || fail(err, "engram tables: a compressed id is outside the compressed vocab");
}

bool read_bytes(const std::string& path, std::vector<uint8_t>& out) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    out.assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
    return true;
}

float f32_of(uint32_t bits) noexcept {
    float f = 0.0f;
    std::memcpy(&f, &bits, 4);
    return f;
}

uint32_t bits_of(float f) noexcept {
    uint32_t b = 0;
    std::memcpy(&b, &f, 4);
    return b;
}

float bf16_value(uint16_t b) noexcept { return f32_of(uint32_t(b) << 16u); }

// Round half to even onto the E4M3 grid (|x| <= 448, as torch's float8_e4m3fn cast): 3 mantissa bits, and under
// 2^-6 a fixed 2^-9 step, which adding 2^14 rounds to (the FP32 step there is 2^-9; no -ffast-math in this file).
float round_e4m3(float x) noexcept {
    const float a = std::fabs(x);
    if (a < 0x1p-6f) return std::copysign((a + 16384.0f) - 16384.0f, x);
    uint32_t b = bits_of(a);  // a NaN keeps a NaN payload through the rounding
    b += 0x7FFFFu + ((b >> 20u) & 1u);
    return std::copysign(f32_of(b & 0xFFF00000u), x);
}

// kernel.py fast_round_scale (fast_log2_ceil then fast_pow2) of a normal r; a NaN or infinite r gives 1, as P2's
// frexp port does.
float pow2_ceil(float r) noexcept {
    const uint32_t b = bits_of(r), e = (b >> 23u) & 0xFFu;
    if (e == 0xFFu) return 1.0f;
    return f32_of((e + ((b & 0x7FFFFFu) != 0u ? 1u : 0u)) << 23u);
}

// act_quant(x, 32, ue8m0) of one BF16 block as P2's port computes it: amax floor 1e-4 (a NaN amax stays NaN, as
// torch's clamp_min), a power of two scale (so 1 / s is exact), E4M3 round half to even within +-448, back to BF16.
void requant_block(uint16_t* io, bool nan, float amax) noexcept {
    const float s   = pow2_ceil(nan ? std::numeric_limits<float>::quiet_NaN() : std::max(amax, kAmaxFloor) * kInvFp8Max);
    const float inv = 1.0f / s;
    for (uint32_t i = 0; i < kBlock; ++i) {
        io[i] = engram_bf16(round_e4m3(std::clamp(bf16_value(io[i]) * inv, -kFp8Max, kFp8Max)) * s);
    }
}

const std::array<float, 256>& e4m3_table() {
    static const auto t = [] {
        std::array<float, 256> v{};
        for (uint32_t c = 0; c < 256u; ++c) v[c] = engram_e4m3_value(static_cast<uint8_t>(c));
        return v;
    }();
    return t;
}

int64_t compressed_id(const EngramTables& t, int64_t token, bool keep) noexcept {
    if (token < 0 || uint64_t(token) >= t.token_map.size()) return std::numeric_limits<int64_t>::min();
    return keep ? int64_t(t.token_map[size_t(token)]) : kEngramDead;
}

void push_recent(NgramState& s, int64_t c, uint32_t max_ngram) noexcept {
    for (uint32_t k = max_ngram - 2u; k > 0u; --k) s.recent[k] = s.recent[k - 1u];
    s.recent[0] = c;
    ++s.seen;
}

void bucket_ids(const EngramTables& t, uint32_t l, uint32_t size_idx, uint64_t rolling, int64_t* out_layer) noexcept {
    for (uint32_t h = 0; h < t.heads; ++h) {
        const uint32_t j = size_idx * t.heads + h;
        const int64_t  p = t.primes[l * t.cols() + j];
        int64_t        m = int64_t(rolling % uint64_t(p));  // rolling is a non-negative int64 (XOR of products)
        out_layer[j]     = m + t.offsets[l * t.cols() + j];
    }
}

// engram.py NgramHashState for one position whose own compressed id is `c` (DEAD for an image position).
void hash_one(const EngramTables& t, const NgramState& s, int64_t c, int64_t* out) noexcept {
    std::array<uint64_t, kEngramMaxNgram> tok{};
    bool                                  blocked = false;
    for (uint32_t shift = 0; shift < t.max_ngram; ++shift) {
        const int64_t src = shift == 0u ? c : s.recent[shift - 1u];
        blocked           = blocked || s.seen < shift || src == kEngramDead;
        tok[shift]        = static_cast<uint64_t>(blocked ? t.pad : src);
    }
    for (uint32_t l = 0; l < t.layers(); ++l) {
        const int64_t* mult    = t.multipliers.data() + size_t(l) * t.max_ngram;
        uint64_t       rolling = tok[0] * uint64_t(mult[0]);
        for (uint32_t i = 1; i < t.max_ngram; ++i) {
            rolling ^= tok[i] * uint64_t(mult[i]);
            bucket_ids(t, l, i - 1u, rolling, out + size_t(l) * t.cols());
        }
    }
}

bool map_tokens(const EngramTables& t, const int64_t* tokens, const uint8_t* keep, size_t n,
                std::vector<int64_t>& out, std::string* err) {
    out.resize(n);
    for (size_t i = 0; i < n; ++i) {
        out[i] = compressed_id(t, tokens[i], keep == nullptr || keep[i] != 0u);
        if (out[i] == std::numeric_limits<int64_t>::min()) {
            return fail(err, "engram hash: token " + std::to_string(tokens[i]) + " at " + std::to_string(i) +
                                 " is outside the tokenizer's " + std::to_string(t.token_map.size()) + " ids");
        }
    }
    return true;
}

// One gather call: layer index `li` of the tables, its rows at `table`, ids [n][layers][cols], out [n][width].
struct GatherJob {
    const EngramTables* t     = nullptr;
    const uint8_t*      table = nullptr;
    const int64_t*      ids   = nullptr;
    uint32_t            li    = 0u;
    bool                plus_zero = false;
    uint16_t*           out   = nullptr;

    int64_t id(size_t pos, uint32_t col) const noexcept {
        return ids[pos * size_t(t->layers()) * t->cols() + size_t(li) * t->cols() + col];
    }
};

bool rows_inside(const GatherJob& g, size_t n, std::string* err) {
    const uint64_t rows = g.t->tables[g.li].rows;
    const uint32_t cols = g.t->cols();
    for (size_t pos = 0; pos < n; ++pos) {
        for (uint32_t col = 0; col < cols; ++col) {
            const int64_t id = g.id(pos, col);
            if (id < 0 || uint64_t(id) >= rows) {
                return fail(err, "engram gather: row " + std::to_string(id) + " of layer " +
                                     std::to_string(g.t->layer_ids[g.li]) + " is outside its " + std::to_string(rows) +
                                     " rows");
            }
        }
    }
    return true;
}

void gather_row(const GatherJob& g, size_t pos, uint32_t col) noexcept {
    const EngramTables& t   = *g.t;
    const uint8_t*      row = g.table + uint64_t(g.id(pos, col)) * t.row_bytes;
    uint16_t*           dst = g.out + pos * t.width() + size_t(col) * t.head_dim;
    for (uint32_t k = 0; k < t.head_dim / kBlock; ++k) {
        engram_block(row + k * kBlock, row[t.head_dim + k], g.plus_zero, dst + k * kBlock);
    }
}

void gather_range(const GatherJob& g, size_t b, size_t e) noexcept {
    const EngramTables& t = *g.t;
    const uint32_t cols = t.cols();
    const size_t rb = t.row_bytes;
    const size_t total = (e - b) * size_t(cols);
    constexpr size_t kPrefetchDist = 24u;
    for (size_t idx = 0; idx < total; ++idx) {
#if defined(__GNUC__) || defined(__clang__)
        if (idx + kPrefetchDist < total) {
            const size_t p_idx = idx + kPrefetchDist;
            const size_t p_pos = b + p_idx / cols;
            const uint32_t p_col = static_cast<uint32_t>(p_idx % cols);
            const uint8_t* pf = g.table + uint64_t(g.id(p_pos, p_col)) * rb;
            for (size_t off = 0; off < rb; off += 64u) __builtin_prefetch(pf + off, 0, 0);
        }
#endif
        const size_t pos = b + idx / cols;
        const uint32_t col = static_cast<uint32_t>(idx % cols);
        gather_row(g, pos, col);
    }
}

// Pages of one span into the page cache and the mapping: MADV_POPULATE_READ (Linux 5.14), else a read a page.
// The mapping is MADV_RANDOM for the gathers (no readahead of 264 B rows), so a warm span turns readahead back on
// (MADV_SEQUENTIAL; 4 KiB reads ran at about 120 MB/s on 12-17) and restores MADV_RANDOM after.
void warm_span(const uint8_t* p, size_t bytes, size_t page) noexcept {
    void* a = const_cast<uint8_t*>(p);
    madvise(a, bytes, MADV_SEQUENTIAL);
    if (madvise(a, bytes, kMadvPopulateRead) != 0) {
        volatile uint8_t sink = 0;
        for (size_t off = 0; off < bytes; off += page) sink = sink + p[off];
    }
    madvise(a, bytes, MADV_RANDOM);
}

// fn(begin, end) over [0, n) on up to `threads` threads; fewer than `min_items` items run on the calling thread.
template <typename Fn>
void for_chunks(size_t n, uint32_t threads, Fn fn, size_t min_items = kParallelMinPositions) {
    const size_t workers = (threads > 1u && n >= min_items)
                               ? std::min<size_t>(threads, (n + kPositionsPerThread - 1u) / kPositionsPerThread)
                               : 1u;
    if (workers == 1u) return fn(size_t(0), n);
    std::vector<std::thread> pool;
    const size_t             step = (n + workers - 1u) / workers;
    for (size_t b = 0; b < n; b += step) pool.emplace_back(fn, b, std::min(n, b + step));
    for (auto& th : pool) th.join();
}

}  // namespace

int EngramTables::layer_index(uint32_t layer_id) const noexcept {
    const auto it = std::find(layer_ids.begin(), layer_ids.end(), layer_id);
    return it == layer_ids.end() ? -1 : static_cast<int>(it - layer_ids.begin());
}

bool load_engram_tables(const std::string& path, EngramTables& out, std::string* err) {
    out = EngramTables{};
    std::vector<uint8_t> b;
    if (!read_bytes(path, b) || b.size() < 48u) return fail(err, "engram tables: cannot read " + path);
    uint32_t want = 0, vocab = 0;
    std::memcpy(&want, b.data() + b.size() - 4u, 4);
    if (crc32(b.data(), b.size() - 4u) != want) return fail(err, "engram tables: crc mismatch in " + path);
    Reader r(b, b.size() - 4u);
    EngramTables t;
    if (!read_header(r, t, vocab, err) || !read_arrays(r, t, vocab, err) || !read_layout(r, t, err)) return false;
    if (!r.at_end()) return fail(err, "engram tables: trailing bytes before the crc in " + path);
    if (!check_tables(t, err)) return false;
    out = std::move(t);
    return true;
}

bool engram_hash(const EngramTables& t, NgramState& state, const int64_t* tokens, const uint8_t* keep, size_t n,
                 int64_t* out, std::string* err) {
    if (n == 1u) {
        const int64_t cid = compressed_id(t, tokens[0], keep == nullptr || keep[0] != 0u);
        if (cid == std::numeric_limits<int64_t>::min()) {
            return fail(err, "engram hash: token " + std::to_string(tokens[0]) + " at 0 is outside the tokenizer's " +
                                 std::to_string(t.token_map.size()) + " ids");
        }
        hash_one(t, state, cid, out);
        push_recent(state, cid, t.max_ngram);
        return true;
    }
    std::vector<int64_t> ids;
    if (!map_tokens(t, tokens, keep, n, ids, err)) return false;
    const size_t per_pos = size_t(t.layers()) * t.cols();
    for (size_t i = 0; i < n; ++i) {
        hash_one(t, state, ids[i], out + i * per_pos);
        push_recent(state, ids[i], t.max_ngram);
    }
    return true;
}

bool engram_state_at(const EngramTables& t, const int64_t* tokens, const uint8_t* keep, size_t n, NgramState& out,
                     std::string* err) {
    const size_t         back  = std::min<size_t>(n, t.max_ngram - 1u);
    const size_t         first = n - back;
    std::vector<int64_t> ids;
    if (!map_tokens(t, tokens + first, keep == nullptr ? nullptr : keep + first, back, ids, err)) return false;
    out = NgramState{};
    for (int64_t c : ids) push_recent(out, c, t.max_ngram);
    out.seen = n;
    return true;
}

EngramHost::~EngramHost() {
    if (base_ != nullptr) munmap(const_cast<uint8_t*>(base_), bytes_);
}

bool EngramHost::open(const std::string& tables_path, std::string* err, const std::string& table_path) {
    if (base_ != nullptr) return fail(err, "engram host: already open");
    if (!load_engram_tables(tables_path, t_, err)) return false;
    const size_t      slash = tables_path.rfind('/');
    const std::string dir   = slash == std::string::npos ? std::string(".") : tables_path.substr(0, slash);
    const std::string path  = table_path.empty() ? dir + "/" + t_.table_file : table_path;
    uint64_t need = 0u;
    for (const auto& lt : t_.tables) need = std::max(need, lt.offset + lt.rows * t_.row_bytes);
    const int   fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    struct stat st{};
    if (fd < 0 || fstat(fd, &st) != 0 || uint64_t(st.st_size) < need) {
        if (fd >= 0) ::close(fd);
        return fail(err, "engram host: " + path + " is missing or shorter than the layout's " + std::to_string(need) +
                             " bytes");
    }
    void* p = mmap(nullptr, size_t(st.st_size), PROT_READ, MAP_SHARED, fd, 0);
    ::close(fd);
    if (p == MAP_FAILED) return fail(err, "engram host: mmap of " + path + " failed");
    madvise(p, size_t(st.st_size), MADV_RANDOM);
    base_  = static_cast<const uint8_t*>(p);
    bytes_ = size_t(st.st_size);
    return true;
}

bool EngramHost::warm(uint32_t threads, std::string* err) const {
    if (base_ == nullptr) return fail(err, "engram warm: the host is not open");
    const size_t page = size_t(sysconf(_SC_PAGESIZE));
    const size_t n    = (bytes_ + kWarmChunk - 1u) / kWarmChunk;
    for_chunks(n, std::max(1u, threads), [&](size_t b, size_t e) {
        for (size_t c = b; c < e; ++c) warm_span(base_ + c * kWarmChunk, std::min(kWarmChunk, bytes_ - c * kWarmChunk), page);
    }, 1u);
    return true;
}

bool EngramHost::gather(uint32_t li, const int64_t* ids, size_t n, uint32_t world, uint32_t threads, uint16_t* out,
                        std::string* err) const {
    if (base_ == nullptr || li >= t_.layers() || world == 0u) {
        return fail(err, "engram gather: the host is not open, the layer index is past the tables, or world is 0");
    }
    const GatherJob job{&t_, base_ + t_.tables[li].offset, ids, li, world > 1u, out};
    if (!rows_inside(job, n, err)) return false;
    for_chunks(n, threads, [&job](size_t b, size_t e) { gather_range(job, b, e); });
    return true;
}

// model.py ParallelEngramEmbedding (FP32 code x scale, one rounding to BF16; the all-reduce's +0 when TP > 1), then
// act_quant(x, 32, ue8m0) of the FP8 linear wkv as P2's port computes it (amax floor 1e-4, power of two scale, E4M3
// round half to even within +-448, back to BF16).
void engram_block(const uint8_t* codes, uint8_t e8m0, bool plus_zero, uint16_t* out) noexcept {
    // 2 x 256 x 256 exact BF16 lookup table (256 KiB, fits in L2) indexed by [plus_zero][e8m0][code].
    struct EngramBf16Lut {
        uint16_t tbl[2][256][256];
        EngramBf16Lut() noexcept {
            const auto& lut = e4m3_table();
            for (uint32_t e = 0u; e < 256u; ++e) {
                const float scale = engram_e8m0_value(static_cast<uint8_t>(e));
                for (uint32_t c = 0u; c < 256u; ++c) {
                    const uint16_t b0 = engram_bf16(lut[c] * scale);
                    tbl[0][e][c]      = b0;
                    tbl[1][e][c]      = (b0 == 0x8000u) ? 0u : b0;
                }
            }
        }
    };
    static const EngramBf16Lut kBf16Lut{};
    const uint16_t* const      row     = kBf16Lut.tbl[plus_zero ? 1 : 0][e8m0];
    uint16_t                   max_abs = 0u;
    for (uint32_t i = 0; i < kBlock; ++i) {
        const uint16_t b  = row[codes[i]];
        out[i]            = b;
        const uint16_t ab = static_cast<uint16_t>(b & 0x7FFFu);
        if (ab > max_abs) max_abs = ab;
    }
    // act_quant is the identity here: every value is an E4M3 code times 2^k, exact in BF16 when amax >= 1e-4, and
    // s = 2^ceil(log2(amax * fl(1/448))) <= 2^k (448 * fl(1/448) rounds to 1), so x / s keeps its 3 mantissa bits
    // and stays within +-448. BF16 0x38D2 = 1.00136e-4 >= 1e-4, and < 0x7F80 guarantees finite & non-NaN.
    if (max_abs >= 0x38D2u && max_abs < 0x7F80u) return;
    float amax = 0.0f;
    bool  nan  = false;
    for (uint32_t i = 0; i < kBlock; ++i) {
        const float m = std::fabs(bf16_value(out[i]));
        nan           = nan || (m != m);
        if (m > amax) amax = m;
    }
    if (!nan && amax >= kAmaxFloor && amax <= std::numeric_limits<float>::max()) return;
    requant_block(out, nan, amax);
}

float engram_e4m3_value(uint8_t code) noexcept {
    const uint32_t e = (code >> 3u) & 0xFu, m = code & 7u;
    if (e == 15u && m == 7u) return std::numeric_limits<float>::quiet_NaN();
    const float mag = e == 0u ? std::ldexp(float(m), -9) : std::ldexp(float(8u + m), int(e) - 10);
    return (code & 0x80u) ? -mag : mag;
}

float engram_e8m0_value(uint8_t code) noexcept {
    if (code == 255u) return std::numeric_limits<float>::quiet_NaN();
    const uint32_t bits = code == 0u ? 0x00400000u : uint32_t(code) << 23u;
    float          f    = 0.0f;
    std::memcpy(&f, &bits, 4);
    return f;
}

uint16_t engram_bf16(float v) noexcept {
    uint32_t b = 0;
    std::memcpy(&b, &v, 4);
    if ((b & 0x7FFFFFFFu) > 0x7F800000u) return 0x7FC0u;
    b += 0x7FFFu + ((b >> 16u) & 1u);
    return static_cast<uint16_t>(b >> 16u);
}

}  // namespace banz::dsv41
