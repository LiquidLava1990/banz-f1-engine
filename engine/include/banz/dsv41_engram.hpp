#pragma once
// DeepSeek V4.1 Flash 1214 engram, host side (e2 HANDOFF C3d2, lane P6): the n-gram hash and the row gather that
// feed the engram step of layers 1 and 14.
//
// Per position the hash looks back max_ngram - 1 compressed token ids (the tokenizer normalized map), stopping at the
// sequence start and at any image position (DEAD); each n-gram size i + 1 hashes as the XOR of id x multiplier over
// its ids, modulo one prime per head, plus that head's bucket offset: `cols` = (max_ngram - 1) x heads row ids per
// layer. A row is head_dim FP8 E4M3 codes then one E8M0 scale per 32 (264 B), read in place from the shared host
// table; the gather writes the wkv input: each value dequantized into BF16 exactly, -0.0 made +0.0 when TP > 1 (the
// rank order all-reduce of one owner rank adds +0), then fake quantized per 32 on the FP8 grid with a power of two
// scale (the FP8 linear's act_quant). The tables come from tools/banz_dsv41_engram_tables.py.
#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace banz::dsv41 {

inline constexpr int64_t  kEngramDead     = -1;  // a position that takes no part in an n-gram (image span)
inline constexpr uint32_t kEngramMaxNgram = 8u;

struct EngramLayerTable {
    uint32_t layer_id = 0u;
    uint64_t offset   = 0u;  // byte offset of row 0 in the host table file
    uint64_t rows     = 0u;  // the sum of the layer's primes
};

struct EngramTables {
    std::vector<uint32_t>         layer_ids;
    uint32_t                      max_ngram = 0u, heads = 0u, compressed_vocab = 0u;
    int64_t                       pad       = 0;
    std::vector<uint32_t>         token_map;    // tokenizer id to compressed id
    std::vector<int64_t>          multipliers;  // [layers][max_ngram]
    std::vector<int64_t>          primes;       // [layers][cols]
    std::vector<int64_t>          offsets;      // [layers][cols]
    uint32_t                      row_bytes = 0u, head_dim = 0u;
    std::string                   table_file;   // next to the tables file
    std::vector<EngramLayerTable> tables;       // per layer, in layer_ids order

    uint32_t layers() const noexcept { return static_cast<uint32_t>(layer_ids.size()); }
    uint32_t cols() const noexcept { return (max_ngram - 1u) * heads; }
    uint32_t width() const noexcept { return cols() * head_dim; }  // values of one position's wkv input
    int      layer_index(uint32_t layer_id) const noexcept;        // -1 when the layer has no engram
};

// Loads and checks engram_hash_tables.bin: magic, crc, sizes, primes (recomputed), offsets and the table layout.
bool load_engram_tables(const std::string& path, EngramTables& out, std::string* err);

// One sequence's look-back: the compressed ids of its last positions (recent[0] the latest, DEAD for an image
// position) and how many positions it holds.
struct NgramState {
    std::array<int64_t, kEngramMaxNgram> recent{};
    uint64_t                             seen = 0u;
};

// Hash ids of the next `n` positions of a sequence: out [n][layers][cols], each a row of its layer's table. `keep`
// (nullable) 0 marks an image position. Advances `state`; refuses a token outside the token map.
bool engram_hash(const EngramTables& t, NgramState& state, const int64_t* tokens, const uint8_t* keep, size_t n,
                 int64_t* out, std::string* err);

// The state after `n` positions of a sequence (a prefix cache hit, a rollback or a fork): only the last
// max_ngram - 1 of them matter.
bool engram_state_at(const EngramTables& t, const int64_t* tokens, const uint8_t* keep, size_t n, NgramState& out,
                     std::string* err);

// The shared host table mapped read only, plus the tables. Rows are read in place, never copied whole.
class EngramHost {
public:
    EngramHost() = default;
    ~EngramHost();
    EngramHost(const EngramHost&)            = delete;
    EngramHost& operator=(const EngramHost&) = delete;

    // Loads the tables and maps the host table read only: `table_path`, else the tables' file name next to them.
    bool                open(const std::string& tables_path, std::string* err, const std::string& table_path = {});
    const EngramTables& tables() const noexcept { return t_; }

    // Reads every table row into the page cache and this mapping's page tables (MADV_POPULATE_READ, else one read a
    // page) over `threads` threads. A cold row costs a disk read (about 85 us on the host's NVMe, 12-17), so the
    // runner warms once at boot; the page cache is the shared host RAM copy, no other copy is made.
    bool warm(uint32_t threads, std::string* err) const;

    // The BF16 wkv input of engram layer `li` (index into layer_ids) for `n` positions: out [n][width] from ids
    // [n][layers][cols] (engram_hash). `world` is the TP degree (its all-reduce turns -0.0 into +0.0). Splits the
    // positions over up to `threads` threads. Refuses a row outside the layer's table.
    bool gather(uint32_t li, const int64_t* ids, size_t n, uint32_t world, uint32_t threads, uint16_t* out,
                std::string* err) const;

private:
    EngramTables   t_;
    const uint8_t* base_  = nullptr;
    size_t         bytes_ = 0u;
};

// Exposed for the tests: one 32 value block of a stored row into the wkv input (dequant, zero rule, act_quant).
void engram_block(const uint8_t* codes, uint8_t e8m0, bool plus_zero, uint16_t* out) noexcept;
float    engram_e4m3_value(uint8_t code) noexcept;
float    engram_e8m0_value(uint8_t code) noexcept;
uint16_t engram_bf16(float v) noexcept;

}  // namespace banz::dsv41
