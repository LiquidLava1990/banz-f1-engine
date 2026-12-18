// GLM v1.10 serving helpers: how the engine shares its time between reading prompts and writing replies,
// which attention kernel reads a long prompt, and which path every engine pass took.
#pragma once

#include "banz/spec_goodput.hpp"

#include <algorithm>
#include <array>
#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <future>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

namespace banz_glm53_v110 {

// Reads a whole number from the environment; text, negatives and empty values keep `def`, large values clamp.
inline uint32_t read_u32_env(const char* name, uint32_t def, uint32_t max_value) noexcept {
    const char* v = std::getenv(name);
    if (v == nullptr || *v == '\0' || *v == '-') return def;
    char* end = nullptr;
    errno = 0;
    const unsigned long long n = std::strtoull(v, &end, 10);
    if (errno != 0 || end == v || *end != '\0') return def;
    return static_cast<uint32_t>(std::min<unsigned long long>(n, max_value));
}

// Time owed to replies being written while prompts are read. The engine loop reads one prompt slice and then
// runs one write step; with a share of S percent each slice also owes the writers S / (100 - S) of the slice's
// time, and while anything is owed the loop skips reading and only writes. Share 0 keeps one write step per slice.
class WriteShareGate {
public:
    static constexpr uint32_t kMaxSharePct = 90u;
    static constexpr double   kMaxOwedMs   = 20000.0; // a long slice never stops reading for more than 20 s

    explicit WriteShareGate(uint32_t share_pct) noexcept : ratio_(ratio_for(share_pct)) {}

    bool   enabled() const noexcept { return ratio_ > 0.0; }
    double owed_ms() const noexcept { return owed_ms_; }

    // True when this pass may read a prompt slice; nothing is owed once no reply is being written.
    bool may_read(uint32_t n_writing) noexcept {
        if (n_writing == 0u) owed_ms_ = 0.0;
        return owed_ms_ <= 0.0;
    }

    // This pass read for `slice_ms` while `n_writing` replies were being written.
    void after_read(double slice_ms, uint32_t n_writing) noexcept {
        if (n_writing == 0u || !(slice_ms > 0.0)) return;
        owed_ms_ = std::min(kMaxOwedMs, owed_ms_ + slice_ms * ratio_);
    }

    // This pass spent `step_ms` writing.
    void after_write(double step_ms) noexcept {
        if (step_ms > 0.0) owed_ms_ = std::max(0.0, owed_ms_ - step_ms);
    }

    static double ratio_for(uint32_t share_pct) noexcept {
        const uint32_t share = std::min(share_pct, kMaxSharePct);
        return double(share) / double(100u - share);
    }

private:
    double ratio_   = 0.0;
    double owed_ms_ = 0.0;
};

// The masked attention kernel reads every key of the chat and needs one command plan per slice. For a 2,048 row
// slice that plan fits the cards' 124 MiB command memory up to 49,152 keys; the slice ending at 51,200 keys
// already misses and rebuilds plans per layer (3.7 to 7 s per slice from 51K to 100K), while the sparse kernel
// reads only the 2,176 picked keys per row at a flat cost (about 3.3 s per slice from 51K to 100K).
// Chats longer than `max_ctx` keys read with the sparse kernel; 0 keeps the masked kernel at every length.
inline bool keep_mme_dsa_prefill(uint32_t kv_tokens, uint32_t max_ctx) noexcept {
    return max_ctx == 0u || kv_tokens <= max_ctx;
}

// Index pick split. Every card holds the whole key index, so each card can pick keys for any row. Without the
// split all cards score every row of the slice against every key pool (400 to 450 ms per 2,048 rows at 100K);
// with it each card scores one contiguous share of the rows and the cards swap their picks through host memory.
// A row's picks depend only on that row, so the swapped table holds the same picks as the unsplit one.
struct RowSpan {
    uint32_t begin = 0u;
    uint32_t end   = 0u;
    uint32_t size() const noexcept { return end - begin; }
};

// Rows [begin, end) of a `rows` row slice that card `rank` of `ranks` scores.
inline RowSpan index_rows_for_rank(uint32_t rows, uint32_t rank, uint32_t ranks) noexcept {
    if (ranks == 0u || rank >= ranks) return {};
    const uint32_t per = (rows + ranks - 1u) / ranks;
    const uint32_t begin = std::min(rows, rank * per);
    return {begin, std::min(rows, begin + per)};
}

// True when a slice of `rows` rows on a chat whose last row sees `max_pools` key pools should split its index pick:
// asked for, more than one card, at least one row per card, more pools than the pick keeps (a shorter chat picks
// every pool and scores nothing), and a swap table of `swap_rows` rows large enough for the slice.
inline bool split_index_pick(bool enabled, uint32_t ranks, uint32_t rows, uint32_t max_pools,
                             uint32_t picked_pools, size_t swap_rows) noexcept {
    return enabled && ranks > 1u && rows >= ranks && max_pools > picked_pools && rows <= swap_rows;
}

// Guess depth for a group of replies written with guessed tokens. At temperature above 0 one lane at 100K keeps
// about 2.1 tokens per 8 row step (46 vs 26 t/s without guesses), but 8 lanes write 90 t/s with 32 row guess steps
// and 156 t/s without. A group with a sampled reply and more than `max_sampled_lanes` lanes writes one token per lane
// (block 0, which still feeds the guesser so a lane can guess again once the group is small); 0 keeps every depth.
inline uint32_t sampled_group_block(uint32_t block, uint32_t lanes, bool any_sampled,
                                    uint32_t max_sampled_lanes) noexcept {
    if (max_sampled_lanes == 0u || !any_sampled || lanes <= max_sampled_lanes) return block;
    return 0u;
}

// Whether a decode step of `rows` rows over `chats` chats may take the device DSA chain (one chain row per new
// token, at most `max_rows`): a verify step needs the verify chain on, a plain step one row per chat. A single row
// step (one chat writing alone, which every chat past the guesser's 131,072 position table does) takes the host path
// unless `single_row` is on: on the host path one chat at 100K with guesses off wrote a repeating loop (window 12,
// 12-16: recall 0 of 4; with guesses, whose verify rows ride the chain, 4 of 4).
inline bool decode_chain_rows_ok(uint32_t rows, uint32_t chats, uint32_t max_rows, bool verify,
                                 bool verify_chain_on, bool single_row) noexcept {
    const uint32_t min_rows = single_row ? 1u : 2u;
    return rows >= min_rows && rows <= max_rows && (verify ? verify_chain_on : (rows == chats));
}

// Block for a guess group once goodput has picked a guess count per lane. `capped_block` is the block the sampled
// cap allows (0 stops guessing). Goodput may stop guessing (all counts 0) but never restart it past the cap (window
// 4, 12-16: 8 and 12 sampled chats wrote 134 and 141 t/s with goodput past the cap, 309 and 270 without); a guessing
// group keeps the capped block and its counts are padded to whole blocks inside it (`align_guess_counts`).
inline uint32_t group_guess_block(uint32_t capped_block, bool goodput_on, uint32_t goodput_max_k) noexcept {
    if (!goodput_on || capped_block == 0u) return capped_block;
    return goodput_max_k == 0u ? 0u : capped_block;
}

// Per reply guess counts give every step its own verify row count, and each new count builds new layer command
// buffers that evict each other (window 4: 390 builds vs 71, greedy 8 and 12 chat steps about 3x slower). This pads
// the counts so the rows fill whole blocks of `align` rows, the uniform path's shapes; each extra guess goes where it
// is most likely kept, each reply up to its cap. Rows stop short of a whole block only when every reply is capped.
inline void align_guess_counts(std::vector<uint32_t>& ks, const std::vector<uint32_t>& caps,
                               const std::vector<double>& accepts, uint32_t align) {
    if (align == 0u || ks.empty() || caps.size() != ks.size() || accepts.size() != ks.size()) return;
    uint32_t rows = 0u;
    uint32_t max_rows = 0u;
    for (size_t b = 0u; b < ks.size(); ++b) {
        rows += ks[b] + 1u;
        max_rows += std::max(ks[b], caps[b]) + 1u;
    }
    const uint32_t target = std::min(max_rows, (rows + align - 1u) / align * align);
    for (; rows < target; ++rows) {
        const size_t best = banz::spec::likeliest_lane(ks, accepts, caps);
        if (best >= ks.size()) return;
        ++ks[best];
    }
}

// First token time of one reply, split by where it went: restoring its cached prefix, waiting for its first read
// slice (other replies' reads and write steps), its own read slices, other work between them, and the time from the
// end of its read to its first token. The end-of-prompt save runs after the token and is reported apart. Engine ms.
struct FirstTokenClock {
    double   admit_ms    = 0.0;
    double   restore_ms  = 0.0;
    double   first_start = -1.0;
    double   last_end    = 0.0;
    double   read_ms     = 0.0;
    uint32_t slices      = 0u;

    void slice(double start_ms, double end_ms) noexcept {
        if (!(end_ms >= start_ms)) return;
        if (first_start < 0.0) first_start = start_ms;
        last_end = end_ms;
        read_ms += end_ms - start_ms;
        ++slices;
    }
    double wait_ms() const noexcept {
        return first_start < 0.0 ? 0.0 : std::max(0.0, first_start - admit_ms - restore_ms);
    }
    double between_ms() const noexcept { return first_start < 0.0 ? 0.0 : (last_end - first_start) - read_ms; }

    std::string line(uint64_t req, uint32_t slot, size_t prompt, size_t cached, double token_at_ms,
                     double save_ms) const {
        char buf[320];
        std::snprintf(buf, sizeof(buf),
                      "[V110-TTFT] req=%llu slot=%u new=%zu cached=%zu restore_ms=%.0f wait_ms=%.0f read_ms=%.0f "
                      "slices=%u between_ms=%.0f after_ms=%.0f save_ms=%.0f first_token_ms=%.0f",
                      static_cast<unsigned long long>(req), slot, prompt > cached ? prompt - cached : 0u, cached,
                      restore_ms, wait_ms(), read_ms, slices, between_ms(),
                      first_start < 0.0 ? 0.0 : token_at_ms - last_end, save_ms, token_at_ms - admit_ms);
        return buf;
    }
};

// Byte spans of one run of consecutive physical KV blocks: the card side starts at the physical block, the
// checkpoint side at the logical block (checkpoints store blocks in logical order), so a save or restore moves a
// run in one copy instead of one copy per 128 token block.
struct KvRunBytes {
    uint64_t card_off = 0u;
    uint64_t host_off = 0u;
    uint64_t bytes    = 0u;
};

inline KvRunBytes kv_run_bytes(uint32_t logical_start, uint32_t phys_start, uint32_t count,
                               uint64_t block_bytes) noexcept {
    return {uint64_t(phys_start) * block_bytes, uint64_t(logical_start) * block_bytes, uint64_t(count) * block_bytes};
}

// Distinct key pools a block of `rows` consecutive rows reads: each row's `per_row` picked pool ids (negative =
// none) plus the pools under its `tail_toks` token tail. Row r sees `first_row_len + r` keys. `bits` is scratch.
inline uint32_t block_union_pools(const int32_t* picks, uint32_t rows, uint32_t per_row, uint32_t first_row_len,
                                  uint32_t pool_toks, uint32_t tail_toks, std::vector<uint64_t>& bits) {
    if (picks == nullptr || rows == 0u || pool_toks == 0u) return 0u;
    const uint32_t pools = (first_row_len + rows + pool_toks - 1u) / pool_toks + 1u;
    bits.assign((pools + 63u) / 64u, 0u);
    uint32_t count = 0u;
    auto mark = [&](uint32_t p) {
        if (p >= pools) return;
        const uint64_t bit = uint64_t(1u) << (p % 64u);
        if ((bits[p / 64u] & bit) == 0u) ++count;
        bits[p / 64u] |= bit;
    };
    for (uint32_t r = 0u; r < rows; ++r) {
        for (uint32_t k = 0u; k < per_row; ++k) {
            if (picks[size_t(r) * per_row + k] >= 0) mark(static_cast<uint32_t>(picks[size_t(r) * per_row + k]));
        }
        const uint32_t len = first_row_len + r;
        for (uint32_t p = (len > tail_toks ? len - tail_toks : 0u) / pool_toks; len > 0u && p <= (len - 1u) / pool_toks; ++p) {
            mark(p);
        }
    }
    return count;
}

// Pick unions of a read slice for blocks of 32, 64, 128 and 256 rows: mean, max and the share of blocks within the
// union gather cap, which says whether the union gather attention can serve long reads and at what block size.
class UnionStats {
public:
    static constexpr std::array<uint32_t, 4> kBlockRows = {32u, 64u, 128u, 256u};

    void add_slice(const int32_t* picks, uint32_t rows, uint32_t per_row, uint32_t first_row_len, uint32_t pool_toks,
                   uint32_t tail_toks, uint32_t cap_pools) {
        cap_ = cap_pools;
        for (size_t i = 0u; i < kBlockRows.size(); ++i) {
            for (uint32_t r0 = 0u; r0 < rows; r0 += kBlockRows[i]) {
                const uint32_t n = std::min(kBlockRows[i], rows - r0);
                const uint32_t u = block_union_pools(picks + size_t(r0) * per_row, n, per_row, first_row_len + r0,
                                                     pool_toks, tail_toks, bits_);
                sum_[i] += u;
                max_[i] = std::max(max_[i], u);
                ++blocks_[i];
                if (u <= cap_pools) ++fits_[i];
            }
        }
    }
    uint32_t blocks_of(uint32_t rows) const noexcept { return at(blocks_, rows); }
    uint32_t max_of(uint32_t rows) const noexcept { return at(max_, rows); }
    uint32_t fits_of(uint32_t rows) const noexcept { return at(fits_, rows); }

    std::string line(uint32_t ctx, uint32_t rows) const {
        std::string s = "[V110-UNION] ctx=" + std::to_string(ctx) + " rows=" + std::to_string(rows) +
                        " cap=" + std::to_string(cap_);
        for (size_t i = 0u; i < kBlockRows.size(); ++i) {
            const uint32_t b = std::max(blocks_[i], 1u);
            s += " b" + std::to_string(kBlockRows[i]) + "=" + std::to_string(sum_[i] / b) + "/" +
                 std::to_string(max_[i]) + "/" + std::to_string(100u * fits_[i] / b) + "%";
        }
        return s;
    }

private:
    static uint32_t at(const std::array<uint32_t, 4>& v, uint32_t rows) noexcept {
        for (size_t i = 0u; i < kBlockRows.size(); ++i) {
            if (kBlockRows[i] == rows) return v[i];
        }
        return 0u;
    }
    std::array<uint64_t, 4> sum_{};
    std::array<uint32_t, 4> max_{};
    std::array<uint32_t, 4> blocks_{};
    std::array<uint32_t, 4> fits_{};
    uint32_t cap_ = 0u;
    std::vector<uint64_t> bits_;
};

// Long union attention reads keys up to the union gather kernel's context limit.
inline constexpr uint32_t kUnionLongMaxKeys = 262144u;
inline constexpr uint32_t kUnionChunkToks   = 4096u;

// True when a read slice is past the dense MME cap and inside the gather kernel's limit: the rows that would take
// the sparse path can take the long union path instead.
inline bool union_long_ctx_ok(uint32_t max_sl, uint32_t mme_max_ctx) noexcept {
    return mme_max_ctx > 0u && max_sl > mme_max_ctx && max_sl <= kUnionLongMaxKeys;
}

// Rows per block of the union tree and the most row groups a microbatch splits into.
inline constexpr uint32_t kUnionBlockRows = 32u;
inline constexpr uint32_t kUnionMaxGroups = 8u;

// Layout asked of a union plan: the rows split into `groups` equal row groups (1, 2, 4 or 8; fewer when the rows
// do not split that far or the layout would pass `max_toks`), each group reading its own union segment; every
// segment is padded to the widest group's union rounded up to whole `bucket`s.
struct UnionPlanShape {
    uint32_t groups   = 1u;
    uint32_t bucket   = 4096u;
    uint32_t max_toks = 65536u;
};

// One microbatch of read rows planned over the unions of their sparse keys. Group g (rows [g * rows / groups,
// (g + 1) * rows / groups)) owns union positions [g * seg, (g + 1) * seg): its tokens ascending, then -1 padding.
// Bit j of a row's mask says the row attends token tok_ids[j]. `widest` holds the largest group union with 1, 2, 4
// and 8 groups (0 where the rows do not split that far); `pair_union` is the union of this microbatch with the
// planner's previous one when the two are adjacent rows of one read (0 otherwise), `pair_sum` their two unions.
struct UnionAttnPlan {
    uint32_t rows   = 0u;
    uint32_t toks   = 0u;
    uint32_t padded = 0u;
    uint32_t stride = 0u;
    uint32_t groups = 1u;
    uint32_t seg    = 0u;
    std::array<uint32_t, 4> widest{};
    uint32_t pair_union = 0u;
    uint32_t pair_sum   = 0u;
    std::vector<int32_t>  tok_ids;
    std::vector<uint32_t> mask;
};

// Builds union plans with the sparse path's key rule (pool size 4): row r sees sl = first_sl + r keys and attends
// the 4 tokens of every pick p with 0 <= p < sl / 4, plus its sl % 4 tail tokens. Keys are marked per block of 32
// rows and blocks are merged pairwise into the unions of 2, 4 and 8 blocks. Refuses (the caller keeps the sparse
// path) when a row is dense or has no keys, the context passes 262,144 keys, or no layout fits max_toks.
class UnionAttnPlanner {
public:
    bool plan(const int32_t* picks, uint32_t rows, uint32_t k_pools, uint32_t first_sl, const UnionPlanShape& shape,
              UnionAttnPlan& out) {
        if (!inputs_ok(picks, rows, k_pools, first_sl, shape)) return false;
        if (!mark_blocks(picks, rows, k_pools, first_sl)) return false;
        merge_levels();
        const std::array<uint32_t, 4> widest = level_widest();
        const uint32_t groups = fitting_groups(shape, widest);
        if (groups == 0u) return false;
        out.rows = rows;
        out.groups = groups;
        out.seg = round_up(widest[log2_groups(groups)], shape.bucket);
        out.padded = groups * out.seg;
        out.stride = out.padded / 32u;
        out.widest = widest;
        out.toks = 0u;
        fill_tok_ids(out);
        fill_mask(picks, k_pools, first_sl, out);
        track_pair(first_sl, out);
        return true;
    }

private:
    static uint32_t round_up(uint32_t n, uint32_t to) noexcept { return (n + to - 1u) / to * to; }
    static uint32_t log2_groups(uint32_t g) noexcept { return g >= 8u ? 3u : (g >= 4u ? 2u : (g >= 2u ? 1u : 0u)); }

    static bool inputs_ok(const int32_t* picks, uint32_t rows, uint32_t k_pools, uint32_t first_sl,
                          const UnionPlanShape& shape) noexcept {
        if (picks == nullptr || rows == 0u || k_pools == 0u || shape.bucket == 0u || (shape.bucket % 128u) != 0u) {
            return false;
        }
        return first_sl / 4u > k_pools && first_sl + rows - 1u <= kUnionLongMaxKeys;
    }

    uint64_t* node(uint32_t i) noexcept { return tree_.data() + size_t(i) * words_; }
    const uint64_t* node(uint32_t i) const noexcept { return tree_.data() + size_t(i) * words_; }

    // First node of a level: level 0 holds the blocks, each next level half as many merged nodes.
    uint32_t level_start(uint32_t level) const noexcept {
        uint32_t start = 0u;
        for (uint32_t l = 0u; l < level; ++l) start += blocks_ >> l;
        return start;
    }

    // Marks every key of every row in its block's bitmap; false when a row has no keys at all.
    bool mark_blocks(const int32_t* picks, uint32_t rows, uint32_t k_pools, uint32_t first_sl) {
        blocks_ = 1u;
        while (blocks_ < kUnionMaxGroups && rows % (kUnionBlockRows * blocks_ * 2u) == 0u) blocks_ *= 2u;
        levels_ = log2_groups(blocks_) + 1u;
        rows_per_block_ = rows / blocks_;
        words_ = (first_sl + rows + 63u) / 64u;
        tree_.assign(size_t(2u * blocks_ - 1u) * words_, 0u);
        for (uint32_t r = 0u; r < rows; ++r) {
            if (!mark_row(picks + size_t(r) * k_pools, k_pools, first_sl + r, node(r / rows_per_block_))) return false;
        }
        return true;
    }

    static bool mark_row(const int32_t* row, uint32_t k_pools, uint32_t sl, uint64_t* bits) noexcept {
        const uint32_t n_full = sl / 4u;
        uint32_t keys = sl - n_full * 4u;
        for (uint32_t k = 0u; k < k_pools; ++k) {
            if (row[k] < 0 || uint32_t(row[k]) >= n_full) continue;
            bits[uint32_t(row[k]) >> 4] |= uint64_t(0xFu) << ((uint32_t(row[k]) & 15u) * 4u);
            ++keys;
        }
        for (uint32_t t = n_full * 4u; t < sl; ++t) bits[t >> 6] |= uint64_t(1u) << (t & 63u);
        return keys > 0u;
    }

    // Level l + 1 node i is the union of level l nodes 2i and 2i + 1.
    void merge_levels() {
        for (uint32_t l = 0u; l + 1u < levels_; ++l) {
            const uint32_t src = level_start(l), dst = level_start(l + 1u);
            for (uint32_t i = 0u; i < (blocks_ >> (l + 1u)); ++i) {
                const uint64_t* a = node(src + 2u * i);
                const uint64_t* b = node(src + 2u * i + 1u);
                uint64_t* d = node(dst + i);
                for (uint32_t w = 0u; w < words_; ++w) d[w] = a[w] | b[w];
            }
        }
    }

    uint32_t node_toks(uint32_t i) const noexcept {
        uint32_t n = 0u;
        const uint64_t* bits = node(i);
        for (uint32_t w = 0u; w < words_; ++w) n += static_cast<uint32_t>(__builtin_popcountll(bits[w]));
        return n;
    }

    // Largest group union with 1, 2, 4 and 8 groups (index log2 of the group count).
    std::array<uint32_t, 4> level_widest() const {
        std::array<uint32_t, 4> widest{};
        for (uint32_t l = 0u; l < levels_; ++l) {
            const uint32_t groups = blocks_ >> l;
            uint32_t most = 0u;
            for (uint32_t i = 0u; i < groups; ++i) most = std::max(most, node_toks(level_start(l) + i));
            widest[log2_groups(groups)] = most;
        }
        return widest;
    }

    // The most groups (a power of 2, up to the shape's) whose padded layout fits max_toks; 0 when none does.
    uint32_t fitting_groups(const UnionPlanShape& shape, const std::array<uint32_t, 4>& widest) const noexcept {
        uint32_t most = 1u;
        while (most * 2u <= std::min(shape.groups, blocks_)) most *= 2u;
        for (uint32_t g = most; g >= 1u; g /= 2u) {
            const uint32_t seg = round_up(widest[log2_groups(g)], shape.bucket);
            if (seg > 0u && uint64_t(g) * seg <= shape.max_toks) return g;
        }
        return 0u;
    }

    // Union position (inside its own segment) of each 64-token word's first token of one group bitmap.
    uint32_t rank_words(const uint64_t* bits) {
        base_.resize(words_);
        uint32_t n = 0u;
        for (uint32_t w = 0u; w < words_; ++w) {
            base_[w] = n;
            n += static_cast<uint32_t>(__builtin_popcountll(bits[w]));
        }
        return n;
    }

    uint32_t union_pos(const uint64_t* bits, uint32_t t) const noexcept {
        const uint64_t below = bits[t >> 6] & ((uint64_t(1u) << (t & 63u)) - 1u);
        return base_[t >> 6] + static_cast<uint32_t>(__builtin_popcountll(below));
    }

    uint32_t group_node(uint32_t groups, uint32_t g) const noexcept {
        return level_start(log2_groups(blocks_) - log2_groups(groups)) + g;
    }

    void fill_tok_ids(UnionAttnPlan& out) const {
        out.tok_ids.assign(out.padded, -1);
        for (uint32_t g = 0u; g < out.groups; ++g) {
            const uint64_t* bits = node(group_node(out.groups, g));
            int32_t* dst = out.tok_ids.data() + size_t(g) * out.seg;
            uint32_t j = 0u;
            for (uint32_t w = 0u; w < words_; ++w) {
                for (uint64_t m = bits[w]; m != 0u; m &= m - 1u) {
                    dst[j++] = static_cast<int32_t>(w * 64u + uint32_t(__builtin_ctzll(m)));
                }
            }
            out.toks += j;
        }
    }

    // Sets `n` consecutive union positions from `pos` in one row mask (picked pools and tails are contiguous in
    // the union because every token between their ends is a union token).
    static void set_run(uint32_t* row, uint32_t pos, uint32_t n) noexcept {
        for (uint32_t i = 0u; i < n; ++i) row[(pos + i) >> 5] |= 1u << ((pos + i) & 31u);
    }

    void fill_mask(const int32_t* picks, uint32_t k_pools, uint32_t first_sl, UnionAttnPlan& out) {
        out.mask.assign(size_t(out.rows) * out.stride, 0u);
        const uint32_t group_rows = out.rows / out.groups;
        for (uint32_t g = 0u; g < out.groups; ++g) {
            const uint64_t* bits = node(group_node(out.groups, g));
            rank_words(bits);
            for (uint32_t r = g * group_rows; r < (g + 1u) * group_rows; ++r) {
                fill_row(picks + size_t(r) * k_pools, k_pools, first_sl + r, bits, g * out.seg,
                         out.mask.data() + size_t(r) * out.stride);
            }
        }
    }

    void fill_row(const int32_t* row, uint32_t k_pools, uint32_t sl, const uint64_t* bits, uint32_t seg_off,
                  uint32_t* dst) const {
        const uint32_t n_full = sl / 4u;
        for (uint32_t k = 0u; k < k_pools; ++k) {
            if (row[k] >= 0 && uint32_t(row[k]) < n_full) {
                set_run(dst, seg_off + union_pos(bits, uint32_t(row[k]) * 4u), 4u);
            }
        }
        if (sl > n_full * 4u) set_run(dst, seg_off + union_pos(bits, n_full * 4u), sl - n_full * 4u);
    }

    // Union of this microbatch with the previous one this planner made, when the rows follow on directly.
    void track_pair(uint32_t first_sl, UnionAttnPlan& out) {
        const uint64_t* top = node(level_start(levels_ - 1u));
        out.pair_union = 0u;
        out.pair_sum = 0u;
        if (first_sl == prev_end_sl_ && !prev_top_.empty()) {
            for (uint32_t w = 0u; w < words_; ++w) {
                const uint64_t prev = (w < prev_top_.size()) ? prev_top_[w] : 0u;
                out.pair_union += static_cast<uint32_t>(__builtin_popcountll(top[w] | prev));
            }
            out.pair_sum = prev_toks_ + out.widest[0];
        }
        prev_top_.assign(top, top + words_);
        prev_end_sl_ = first_sl + out.rows;
        prev_toks_ = out.widest[0];
    }

    std::vector<uint64_t> tree_;
    std::vector<uint32_t> base_;
    std::vector<uint64_t> prev_top_;
    uint32_t blocks_ = 1u;
    uint32_t levels_ = 1u;
    uint32_t rows_per_block_ = 0u;
    uint32_t words_ = 0u;
    uint32_t prev_end_sl_ = 0u;
    uint32_t prev_toks_ = 0u;
};

// Key tiles each query tile of a grouped union flash must visit, as PrefillFlashBuffers::dsa_qt_tile_masks wants
// them: `rows` = ceil(t_q / bq) query tiles of `words` = ceil(ceil(groups * seg / bk) / 64) words. A query tile
// visits the key tiles overlapping the segments of the row groups it holds (a tile across two groups visits both),
// so the flash skips every other group's segment. Empty when the inputs do not describe a grouped layout.
struct QtTileMasks {
    uint32_t rows  = 0u;
    uint32_t words = 0u;
    std::vector<uint64_t> bits;
};

inline QtTileMasks union_qt_tile_masks(uint32_t t_q, uint32_t groups, uint32_t seg, uint32_t bq, uint32_t bk) {
    QtTileMasks m;
    if (t_q == 0u || groups == 0u || seg == 0u || bq == 0u || bk == 0u || (t_q % groups) != 0u) return m;
    const uint32_t n_bk = (groups * seg + bk - 1u) / bk;
    const uint32_t group_rows = t_q / groups;
    m.rows = (t_q + bq - 1u) / bq;
    m.words = (n_bk + 63u) / 64u;
    m.bits.assign(size_t(m.rows) * m.words, 0u);
    for (uint32_t qb = 0u; qb < m.rows; ++qb) {
        const uint32_t g_lo = qb * bq / group_rows;
        const uint32_t g_hi = (std::min(t_q, (qb + 1u) * bq) - 1u) / group_rows;
        const uint32_t kb_end = ((g_hi + 1u) * seg + bk - 1u) / bk;
        for (uint32_t kb = g_lo * seg / bk; kb < kb_end; ++kb) {
            m.bits[size_t(qb) * m.words + (kb >> 6)] |= uint64_t(1u) << (kb & 63u);
        }
    }
    return m;
}

enum class PlanTake { kNone, kPlanned, kRefused };

// Plans the next microbatch's union on a helper thread while the card runs the current one. The helper works on its
// own copy of the picks, so the caller's buffers may change once start() returns; take() hands the plan (or the
// refusal) only to the rows it was made for, and wait() joins the helper and drops a plan nobody took. When no
// thread can be started, nothing is prefetched and the caller plans in place.
class UnionPlanPrefetch {
public:
    UnionPlanPrefetch() = default;
    UnionPlanPrefetch(const UnionPlanPrefetch&) = delete;
    UnionPlanPrefetch& operator=(const UnionPlanPrefetch&) = delete;
    ~UnionPlanPrefetch() { wait(); }

    void start(const int32_t* picks, uint32_t rows, uint32_t k_pools, uint32_t first_sl, const UnionPlanShape& shape) {
        wait();
        if (picks == nullptr || rows == 0u || k_pools == 0u) return;
        picks_.assign(picks, picks + size_t(rows) * k_pools);
        first_sl_ = first_sl;
        rows_ = rows;
        try {
            job_ = std::async(std::launch::async, [this, k_pools, shape] {
                return planner_.plan(picks_.data(), rows_, k_pools, first_sl_, shape, plan_);
            });
        } catch (const std::system_error&) {
            job_ = std::future<bool>{};
        }
    }

    PlanTake take(uint32_t first_sl, uint32_t rows, UnionAttnPlan& out) {
        if (!job_.valid()) return PlanTake::kNone;
        const bool planned = job_.get();
        if (first_sl != first_sl_ || rows != rows_) return PlanTake::kNone;
        if (!planned) return PlanTake::kRefused;
        std::swap(out, plan_);
        return PlanTake::kPlanned;
    }

    void wait() {
        if (job_.valid()) job_.get();
    }

private:
    UnionAttnPlanner planner_;
    UnionAttnPlan plan_;
    std::vector<int32_t> picks_;
    uint32_t first_sl_ = 0u;
    uint32_t rows_ = 0u;
    std::future<bool> job_;
};

// Cumulative long union counters for the timing line: microbatches tried, run and refused, keys gathered, padded
// layout tokens and groups of the ones that ran, the widest group union with 1, 2, 4 and 8 groups, and adjacent
// microbatch pairs (their joint union against their two unions summed), which says what 512 row unions would read.
// Host milliseconds of the absorbed Q and O steps around each union flash, and the part of each spent waiting for
// the card (the rest is building and sending the launches).
struct UnionQoTimes {
    double q_ms = 0.0;
    double q_wait_ms = 0.0;
    double o_ms = 0.0;
    double o_wait_ms = 0.0;

    void add(double q, double q_wait, double o, double o_wait) noexcept {
        q_ms += q;
        q_wait_ms += q_wait;
        o_ms += o;
        o_wait_ms += o_wait;
    }
};

struct UnionRunStats {
    uint64_t tries = 0u;
    uint64_t ok    = 0u;
    uint64_t big   = 0u;
    uint64_t toks  = 0u;
    uint64_t pad   = 0u;
    uint64_t groups = 0u;
    std::array<uint64_t, 4> widest{};
    uint64_t pair_union = 0u;
    uint64_t pair_sum   = 0u;
    UnionQoTimes qo{};

    void add_run(const UnionAttnPlan& p) noexcept {
        ++ok;
        toks += p.toks;
        pad += p.padded;
        groups += p.groups;
        for (size_t i = 0u; i < widest.size(); ++i) widest[i] += p.widest[i];
        pair_union += p.pair_union;
        pair_sum += p.pair_sum;
    }

    std::string fields() const {
        char buf[384];
        std::snprintf(buf, sizeof(buf),
                      " ul_ok=%llu ul_tries=%llu ul_big=%llu ul_toks=%llu ul_pad=%llu ul_g=%llu "
                      "ul_w=%llu/%llu/%llu/%llu ul_pair=%llu/%llu ul_qo=%.1f/%.1f/%.1f/%.1f",
                      static_cast<unsigned long long>(ok), static_cast<unsigned long long>(tries),
                      static_cast<unsigned long long>(big), static_cast<unsigned long long>(toks),
                      static_cast<unsigned long long>(pad), static_cast<unsigned long long>(groups),
                      static_cast<unsigned long long>(widest[0]), static_cast<unsigned long long>(widest[1]),
                      static_cast<unsigned long long>(widest[2]), static_cast<unsigned long long>(widest[3]),
                      static_cast<unsigned long long>(pair_union), static_cast<unsigned long long>(pair_sum),
                      qo.q_ms, qo.q_wait_ms, qo.o_ms, qo.o_wait_ms);
        return buf;
    }
};

// Gather metas for a padded union, one {count, count, 0, 0} per launch of at most 4,096 tokens.
inline std::vector<int32_t> union_chunk_metas(uint32_t padded) {
    std::vector<int32_t> metas;
    for (uint32_t off = 0u; off < padded; off += kUnionChunkToks) {
        const int32_t n = static_cast<int32_t>(std::min(kUnionChunkToks, padded - off));
        metas.insert(metas.end(), {n, n, 0, 0});
    }
    return metas;
}

struct Bf16Diff {
    double l2_rel  = 0.0;
    float  max_abs = 0.0f;
    float  max_ref = 0.0f;
};

inline float bf16_value(uint16_t h) noexcept {
    const uint32_t u = uint32_t(h) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

// Relative L2 error of `got` against `ref` plus the largest absolute error and reference value; a size mismatch
// or a non-finite result reads as 1e30 so a check can never pass by accident.
inline Bf16Diff compare_bf16(const std::vector<uint16_t>& got, const std::vector<uint16_t>& ref) {
    Bf16Diff d;
    if (got.size() != ref.size() || ref.empty()) {
        d.l2_rel = 1e30;
        return d;
    }
    double err2 = 0.0, ref2 = 0.0;
    for (size_t i = 0u; i < ref.size(); ++i) {
        const float g = bf16_value(got[i]), r = bf16_value(ref[i]);
        err2 += double(g - r) * double(g - r);
        ref2 += double(r) * double(r);
        d.max_abs = std::max(d.max_abs, std::fabs(g - r));
        d.max_ref = std::max(d.max_ref, std::fabs(r));
    }
    d.l2_rel = (ref2 > 0.0) ? std::sqrt(err2 / ref2) : (err2 > 0.0 ? 1e30 : 0.0);
    if (!std::isfinite(d.l2_rel) || !std::isfinite(d.max_abs)) d.l2_rel = 1e30;
    return d;
}

inline std::string union_check_line(uint32_t layer, uint32_t row0, uint32_t rows, uint32_t ctx, uint32_t union_toks,
                                    const Bf16Diff& d) {
    char buf[224];
    std::snprintf(buf, sizeof(buf),
                  "[V110-UL-CHECK] layer=%u row0=%u rows=%u ctx=%u union=%u l2_rel=%.3e max_abs=%.3e max_ref=%.3e",
                  layer, row0, rows, ctx, union_toks, d.l2_rel, double(d.max_abs), double(d.max_ref));
    return buf;
}

// Which path each engine pass took: a dual pass read a prompt slice and wrote replies, the others did one of them.
// Guess steps add how many replies they wrote for, how many rows they verified (one per reply plus its guesses)
// and how many guesses were kept, so every arm reports kept guesses and verify rows per step the same way.
struct StepPathStats {
    uint64_t dual          = 0u;
    uint64_t plain_decode  = 0u;
    uint64_t plain_prefill = 0u;
    uint64_t spec_steps    = 0u;
    uint64_t spec_lanes    = 0u;
    uint64_t verify_rows   = 0u;
    uint64_t accepted      = 0u;
    uint64_t nospec_steps  = 0u; // write steps without the guess path (the plain decode batch)
    uint64_t nospec_lanes  = 0u;
    uint64_t idle_mark     = 0u;

    // True once each time the engine falls idle after work, so a load made of separate bursts reads its counts per
    // burst from the line printed then.
    bool idle_line_due(uint32_t active_chats) noexcept {
        if (active_chats != 0u || total() == idle_mark) return false;
        idle_mark = total();
        return true;
    }
    void record(bool did_read, bool did_write) noexcept {
        if (did_read && did_write) ++dual;
        else if (did_write) ++plain_decode;
        else if (did_read) ++plain_prefill;
    }
    void record_spec(uint32_t lanes, uint32_t rows, uint32_t kept_guesses) noexcept {
        if (lanes == 0u) return;
        ++spec_steps;
        spec_lanes += lanes;
        verify_rows += rows;
        accepted += kept_guesses;
    }
    void record_nospec(uint32_t lanes) noexcept {
        if (lanes == 0u) return;
        ++nospec_steps;
        nospec_lanes += lanes;
    }
    uint64_t total() const noexcept { return dual + plain_decode + plain_prefill; }
    std::string line() const {
        return "[V110-PATH] dual=" + std::to_string(dual) + " plain_decode=" + std::to_string(plain_decode) +
               " plain_prefill=" + std::to_string(plain_prefill) + " spec_steps=" + std::to_string(spec_steps) +
               " spec_lanes=" + std::to_string(spec_lanes) + " verify_rows=" + std::to_string(verify_rows) +
               " accepted=" + std::to_string(accepted) + " nospec_steps=" + std::to_string(nospec_steps) +
               " nospec_lanes=" + std::to_string(nospec_lanes);
    }
};

} // namespace banz_glm53_v110
