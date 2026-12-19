// SPDX-License-Identifier: Apache-2.0
// banz_dsv41_session: one DeepSeek V4.1 1214 sequence on the cards, a rank at a time (e2 HANDOFF C3e9a), shared by
// banz_dsv41_chain (golden runs) and banz_dsv41_runner (serving). A Rank owns its card from the thread that opened
// it (DirectScalCard accepts launches only there). setup compiles every layer, uploads the rank's weights and
// kernels, the RoPE tables, one KV pool (every sink layer's window ring of ring_rows rows, each kv source's compressed
// rows; dw::kv_pool_layout, widen_rings) and the compressor tails (tail_rows), then plans the step once (every step
// reuses the plan, its MME templates and its arena). A step runs one row: every sink layer's seq_meta and model.py
// list (dw::decode_list), the
// step inputs, then the live step with the collectives summed in rank order on the host (banz::RankOrderReduce).
// reset puts a rank back at a sequence's start: KV zeros, the compressor tails at model.py's start, no n-gram history.
// While a source's compressed rows fit the indexer's top-k, the indexer is the identity (model.py re-sorts its picks
// into position order); past it a step refuses, unless Config::indexer runs P9's indexer on the cards (P9W): then the
// host writes each list's window ring part and seq_meta, the card its top-k part, and readers share their source's list.
// Config::max_slots chat slots share the plan and its bound launches: the KV pool, key pools and compressor tails hold
// a slice a slot (dw::page_slots), step_slot points the block tables at its slot and reset_slot clears its slice alone.
// Every sink layer's seq_meta and list live in one slab (meta::MetaSlab), copied to the card in one H2D copy a step;
// they are step state, rewritten every step for the slot being stepped, so no slot's state lives there.
// step_batch runs several rows in one launch (BANZ_DSV41_BATCH_STEP=1): a plan a padded row bucket (BucketPlan, made
// on first use) shares the rank's weights, kernels, KV pool, key pools and compressor tails and holds its own tables,
// seq_meta, lists and arena; every launch row reaches its own slot, padding rows none. One row stays on step_slot.
// Row buckets go up to BANZ_DSV41_MAX_BATCH_BUCKET (max_batch_bucket); BANZ_DSV41_KERNEL_MODE=hybrid mixes the routed
// expert kernels by bucket (Kernels, bucket_kernels).
#pragma once

#include "banz_dsv41_card.hpp"
#include "banz_dsv41_compact_moe.hpp"
#include "banz_dsv41_engram_pool.hpp"
#include "banz_dsv41_mme_attn.hpp"
#include "banz_dsv41_meta_batch.hpp"
#include "banz_dsv41_mtp.hpp"
#include "banz_dsv41_roce_fp32.hpp"

#include "banz/dsv41_engram.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#if defined(__linux__)
#include <sys/mman.h>
#endif
#if defined(__AVX2__)
#include <immintrin.h>
#endif
#include <optional>
#include <span>
#include <tuple>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace banz::dsv41::session {

namespace act  = banz::act;
namespace dw   = banz::dsv41;
namespace ct   = banz::dsv41::cardtool;
namespace meta = banz::dsv41::meta;
using ct::Bytes;
using ct::Inputs;
using ct::raw_bytes;

constexpr uint32_t kWindow   = 128u; // window list entries of every sink layer (the 1214's window)
constexpr uint32_t kTailRows = 18u;  // compressor tail rows a chat slot at least (B12 INTERFACE.md section 3)
constexpr uint32_t kTailAlign = 4u;  // tail rows round up to the largest pooling ratio of the 1214 family
constexpr uint32_t kTopK     = 512u; // the indexer's top-k: a list past it needs the indexer
constexpr uint32_t kPrefillChunk    = 32u;                             // default prefill chunk rows when unset
constexpr uint32_t kMaxPrefillChunk = banz::kPaddedRowBuckets.back();  // largest padded row bucket (128)
constexpr uint32_t kIndexedPositions = 65536u; // positions a sequence may reach with the indexer on the cards
constexpr size_t   kSeqMetaBytes     = 16u;    // a sink layer's seq_meta (dw::compressed_seq_meta: 4 int32)

// The routed expert kernels of a rank's plans (BANZ_DSV41_KERNEL_MODE):
//   UnpackSram  unset, empty or "unpack_sram": the expanded MME experts on every plan;
//   Rgemv       "rgemv": the compact experts on every plan;
//   Hybrid      "hybrid" (opt-in): the expanded MME experts on the one row plan and the 16 row bucket (one row decode
//               and the 16 row MME prefill chunk, the fast ones live), the compact experts on the 4 and 8 row decode
//               buckets (2,544 records each instead of 37,024 and 52,384) and on 24 and 32 when
//               BANZ_DSV41_MAX_BATCH_BUCKET allows them.
enum class Kernels : uint8_t { UnpackSram, Rgemv, Hybrid };

inline const char* kernels_name(Kernels k) {
    return k == Kernels::Rgemv ? "rgemv" : k == Kernels::Hybrid ? "hybrid" : "unpack_sram";
}

// BANZ_DSV41_KERNEL_MODE as Kernels; another value is refused naming it.
inline bool kernels_from_env(Kernels& out, std::string& err) {
    const char* v = std::getenv("BANZ_DSV41_KERNEL_MODE");
    out           = Kernels::UnpackSram;
    if (v == nullptr || *v == '\0' || std::strcmp(v, "unpack_sram") == 0) return true;
    if (std::strcmp(v, "rgemv") == 0 || std::strcmp(v, "hybrid") == 0) {
        out = v[0] == 'r' ? Kernels::Rgemv : Kernels::Hybrid;
        return true;
    }
    return (err = std::string("BANZ_DSV41_KERNEL_MODE=") + v + " is neither unpack_sram, rgemv nor hybrid", false);
}

// The kernel mode a plan of `rows` launch rows compiles with: as the environment says outside hybrid; under hybrid the
// compact experts on the 4, 8, 24 and 32 row buckets, the expanded MME experts on the one row plan and the 16 row
// bucket.
inline dw::KernelMode bucket_kernels(Kernels k, uint32_t rows) {
    if (k != Kernels::Hybrid) return dw::KernelMode::Env;
    return rows == 1u || rows == 16u ? dw::KernelMode::UnpackSram : dw::KernelMode::Rgemv;
}

// The largest padded row bucket a launch may take unless BANZ_DSV41_MAX_BATCH_BUCKET says: 32 under rgemv, 16 under
// unpack_sram and hybrid (unpack_sram plans 37,024 to 144,544 records a bucket from 4 to 32 rows; every bucket to 32
// overflowed the card's SCAL pool live on the first B=4 step).
inline uint32_t default_max_bucket(Kernels k) {
    return k == Kernels::Rgemv ? kPrefillChunk : 16u;
}

// The largest padded row bucket at most `rows` (1 when none above 1 fits).
inline uint32_t bucket_at_most(uint32_t rows) {
    uint32_t out = 1u;
    for (const uint32_t b : banz::kPaddedRowBuckets) out = b <= rows ? b : out;
    return out;
}

// BANZ_DSV41_MAX_BATCH_BUCKET: the rows of the largest launch (a whole count from 1, its largest padded row bucket at
// most it, capped at 32), default_max_bucket(k) when unset; 0 or anything else is refused naming it.
inline bool max_batch_bucket(Kernels k, uint32_t& out, std::string& err) {
    out             = default_max_bucket(k);
    const char* raw = std::getenv("BANZ_DSV41_MAX_BATCH_BUCKET");
    if (raw == nullptr) return true;
    const bool               digits = raw[0] != '\0' && std::strspn(raw, "0123456789") == std::strlen(raw);
    const unsigned long long rows   = digits ? std::strtoull(raw, nullptr, 10) : 0u;  // saturates, then caps
    if (rows == 0u) {
        return (err = std::string("BANZ_DSV41_MAX_BATCH_BUCKET=") + raw + " is not a whole row count from 1 (unset it " +
                      "for " + std::to_string(default_max_bucket(k)) + " under " + kernels_name(k) + ")",
                false);
    }
    out = bucket_at_most(static_cast<uint32_t>(std::min<unsigned long long>(rows, banz::kPaddedRowBuckets.back())));
    return true;
}

// What every rank of a run reads and none writes; the caller fills it before the rank threads start.
struct Config {
    std::string           spec_path;         // the 1214 model spec
    std::string           pack;              // the TP pack folder (rank<r>.bnzw)
    std::string           elfs;              // the DeepSeek TPC ELF folder
    uint32_t              world     = 4u;
    uint32_t              layers    = 0u;    // the spec's layer count
    uint32_t              first     = 0u;    // above 0: a suffix run from layer `first` (no embedding)
    uint32_t              positions = 0u;    // KV room: the positions one sequence reaches
    bool                  split     = false; // P8's read split
    const dw::EngramHost* engram    = nullptr;
    bool                  indexer   = false; // P9's indexer on the cards (CompileOptions::dsv41_indexer_on_card)
    uint32_t              max_slots = 1u;    // chat slots of KV room (reset_slot, step_slot); 0 counts as 1
    bool                  mtp       = false; // BANZ_DSV41_NEXTN above 0: every plan pins the DSpark hidden tap
                                             // (dw::kMtpTapLayers); false: every plan and step exactly as before
};

// One row of a batched step (the scheduler's BatchRow): its chat slot, position, token and whether its logits come
// back.
struct BatchRow {
    uint32_t slot_id     = 0u;
    int32_t  position    = 0;
    int32_t  token       = 0;
    bool     want_logits = false;
    bool     want_greedy = false;
    bool     want_topk   = false;
    bool     want_tap    = true;
};

struct RankTopkCand {
    float   val = -std::numeric_limits<float>::infinity();
    int32_t id  = -1;
};

// Per-rank partial top-64 over one vocab shard (lowest local ID on ties, matches std::max_element + best_ids).
struct RankTopkRow {
    static constexpr uint32_t    kMaxK = 64u;
    std::array<RankTopkCand, 64> cands{};
    uint32_t                     count        = 0u;
    uint32_t                     shard_elems  = 0u;
    bool                         first_is_nan = false;
};

inline RankTopkRow scan_topk64_shard(const float* p, size_t n) noexcept {
    RankTopkRow out{};
    out.shard_elems  = static_cast<uint32_t>(n);
    out.first_is_nan = (n > 0u && std::isnan(p[0]));
    if (n == 0u) return out;
    const auto worse = [](const RankTopkCand& a, const RankTopkCand& b) noexcept {
        return a.val > b.val || (a.val == b.val && a.id < b.id);
    };
    RankTopkCand* h = out.cands.data();
    size_t        sz = 0u;
    size_t        i  = 0u;
    for (; i < n && sz < RankTopkRow::kMaxK; ++i) {
        const float x = p[i];
        if (std::isnan(x)) continue;
        h[sz++] = RankTopkCand{x, static_cast<int32_t>(i)};
    }
    if (sz == RankTopkRow::kMaxK) {
        std::make_heap(h, h + sz, worse);
        float min_val = h[0].val;
#if defined(__AVX2__)
        __m256 vmin = _mm256_set1_ps(min_val);
        for (; i + 8u <= n; i += 8u) {
            const __m256 v = _mm256_loadu_ps(p + i);
            int mask = _mm256_movemask_ps(_mm256_cmp_ps(v, vmin, _CMP_GE_OQ));
            while (mask != 0) {
                const int bit = __builtin_ctz(static_cast<unsigned>(mask));
                mask &= (mask - 1);
                const size_t idx = i + static_cast<size_t>(bit);
                const float  x   = p[idx];
                const int32_t id = static_cast<int32_t>(idx);
                if (x > h[0].val || (x == h[0].val && id < h[0].id)) {
                    std::pop_heap(h, h + sz, worse);
                    h[sz - 1u] = RankTopkCand{x, id};
                    std::push_heap(h, h + sz, worse);
                    min_val = h[0].val;
                    vmin    = _mm256_set1_ps(min_val);
                }
            }
        }
#endif
        for (; i < n; ++i) {
            const float x = p[i];
            if (!(x >= min_val)) continue;
            const int32_t id = static_cast<int32_t>(i);
            if (x > h[0].val || (x == h[0].val && id < h[0].id)) {
                std::pop_heap(h, h + sz, worse);
                h[sz - 1u] = RankTopkCand{x, id};
                std::push_heap(h, h + sz, worse);
                min_val = h[0].val;
            }
        }
    }
    out.count = static_cast<uint32_t>(sz);
    return out;
}

// Per-rank partial greedy argmax over one vocab shard (lowest local ID on ties, fail-closed on NaN/+inf).
struct RankArgmax {
    float    best_val      = -std::numeric_limits<float>::infinity();
    int32_t  best_local_id = -1;
    bool     any_nan       = false;
    uint32_t shard_elems   = 0u;
};

inline RankArgmax scan_argmax_shard(const float* p, size_t n) noexcept {
    RankArgmax out{};
    out.shard_elems = static_cast<uint32_t>(n);
    float best = -std::numeric_limits<float>::infinity();
    size_t i = 0u;
#if defined(__AVX2__)
    __m256 vbest = _mm256_set1_ps(best);
    for (; i + 8u <= n; i += 8u) {
        const __m256 vx  = _mm256_loadu_ps(p + i);
        // _CMP_LE_OQ is true iff x <= best AND neither is NaN; all 8 bits set skips 99.9% of chunks.
        const int mask = _mm256_movemask_ps(_mm256_cmp_ps(vx, vbest, _CMP_LE_OQ));
        if (mask == 0xFF) continue;
        for (size_t j = 0u; j < 8u; ++j) {
            const float v = p[i + j];
            if (v <= best) continue;
            if (std::isnan(v) || (std::isinf(v) && v > 0.0f)) {
                out.any_nan = true;
                continue;
            }
            if (!std::isfinite(v)) continue;
            best              = v;
            out.best_val      = v;
            out.best_local_id = static_cast<int32_t>(i + j);
            vbest             = _mm256_set1_ps(best);
        }
    }
#endif
    for (; i < n; ++i) {
        const float v = p[i];
        if (v <= best) continue;
        if (std::isnan(v) || (std::isinf(v) && v > 0.0f)) {
            out.any_nan = true;
            continue;
        }
        if (!std::isfinite(v)) continue;
        best              = v;
        out.best_val      = v;
        out.best_local_id = static_cast<int32_t>(i);
    }
    return out;
}

// One padded row bucket's step on a rank (step_batch): its own driver compiled at the bucket's launch rows with the
// rank's kernels (RankDriver::share_kernels), its views (the rank's KV pool, index key pools, compressor tails and
// RoPE tables, with its own read and write tables, seq_meta, lists and candidates of the bucket's rows), its arena and
// the launch row slots its tables were last written for.
struct BucketPlan {
    dw::StepViews                   views;   // before the driver: its External provider points here, so it outlives it
    dw::RankDriver                  driver;
    std::unique_ptr<meta::MetaSlab> slab;        // each sink layer's {4, rows} seq_meta and own {list_width, rows} list
    uint64_t                        slab_dev_va = 0u; // PMMU host mapping of slab->data() for zero-copy H2D DMA
    uint64_t                        meta_va     = 0u;
    uint64_t                        arena       = 0u;
    bool                            meta_h2d_deferred = false; // skipped H2D when mme_attn covers all sink layers
    std::vector<int32_t>            table_slots;  // a slot a launch row, -1 a padding row; empty before the first write
    std::vector<dw::TableWrite>     table_bufs;   // persistent host staging buffers (zero mmap/munmap on slot switch)
};

// The TP4 Direct-RoCE FP32 collective the ranks of one Config share (BANZ_DSV41_ROCE_FP32=1, open_roce_fp32): every
// rank brings its card and setup verdict, the last to arrive opens the collective over all cards when every verdict is
// yes, then each rank loads its FP32 sum kernel on its own thread and votes again. A rank takes the collective only
// when every rank's second vote is yes, so no rank ever waits at an RDMA barrier a peer will not reach.
struct RoceFp32Mesh {
    std::mutex                                 mu;
    std::condition_variable                    cv;
    std::vector<ge::DirectScalCard*>           cards;               // by rank
    uint32_t                                   arrived = 0u;
    uint32_t                                   voted   = 0u;
    bool                                       all_set    = true;   // every setup verdict so far was yes
    bool                                       all_hooked = true;   // every kernel load so far succeeded
    bool                                       opened     = false;  // the last arrival tried the open
    std::string                                why;                 // the first failure
    std::unique_ptr<banz::RoceOrShmCollective> coll;                // nullptr unless Direct-RoCE came up
};

// ---- DSpark / MTP on the cards (Config::mtp; BANZ_DSV41_NEXTN above 0) ----

// The commit plans' launch rows (a commit of n rows runs on the smallest that holds it) and the draft plans'
// (5 rows for single-slot, plus batched multi-slot plans 20 and 40 for up to 8 concurrent decode slots).
inline constexpr std::array<uint32_t, 6> kMtpCommitRows     = {1u, 4u, 8u, 16u, 32u, 64u};
inline constexpr std::array<uint32_t, 2> kMtpDraftBatchRows = {20u, 40u};
inline constexpr uint32_t                kMtpDraftRows      = dw::mtp::kDefaultMtpBlockSize;
// The draft list (dw::MtpRing::draft_lists): the window's ring rows, then every draft row.
inline constexpr uint32_t kMtpListWidth = dw::mtp::kDefaultMtpSlidingWindow + kMtpDraftRows;

// One DSpark plan of a rank: its driver (a commit or the draft graph), its views (the rank's rings with this plan's own
// read tables, seq_meta and list), its arena and the chat slot(s) its tables were last written for.
struct MtpPlan {
    dw::StepViews  views;  // before the driver: its External provider points here, so it outlives it
    dw::RankDriver driver;
    uint64_t       arena      = 0u;
    uint32_t       rows       = 0u;
    int64_t        table_slot = -1;
    std::vector<int32_t>                                      table_slots;
    std::vector<dw::TableWrite>                               table_bufs;
    std::unordered_map<uint32_t, std::vector<dw::TableWrite>> slot_tables_cache;
    Inputs                                                    cached_in;
    std::vector<int32_t>                                      scratch_slots;
    std::vector<int32_t>                                      scratch_meta;
    std::vector<int32_t>                                      scratch_list;
    std::vector<uint8_t>                                      scratch_mask;
    std::vector<ct::Card::PutSlice>                           scratch_slices;
};

// A rank's DSpark state: the three stages' rings of every chat slot (one pool, mtp_kv_layout paged), the commit plans
// by kMtpCommitRows, the single-slot draft plan (5 rows), and batched multi-slot draft plans (20, 40 rows).
struct MtpRank {
    dw::StepViews                         views;  // the rings' views paged for every slot; tables, meta and lists unset
    dw::KvPoolLayout                      pool;   // one slot's layout
    uint64_t                              pool_va = 0u;
    std::vector<std::unique_ptr<MtpPlan>> commits;
    std::unique_ptr<MtpPlan>              draft;
    std::vector<std::unique_ptr<MtpPlan>> batch_drafts;
};

struct MtpCommitRow {
    uint32_t        slot     = 0u;
    int32_t         position = 0;
    const uint16_t* tap      = nullptr;
};

struct MtpDraftItem {
    uint32_t slot     = 0u;
    int32_t  position = 0;
    int32_t  anchor   = 0;
    uint32_t depth    = kMtpDraftRows;
};

// One launch row of a backbone step the DSpark hidden tap logs: its launch row, chat slot and position.
struct TapRow {
    uint32_t row      = 0u;
    uint32_t slot     = 0u;
    int32_t  position = 0;
};

// Called after every backbone step that has a sink (rank 0 of a DSpark run): the step's driver and arena and the rows
// it fed. Empty: no step reads its tap.
using TapSink = std::function<bool(const dw::RankDriver&, uint64_t arena, const std::vector<TapRow>&, std::string&)>;

// Dynamic active-slot indexer trimming (BANZ_DSV41_ACTIVE_IDX_SLOTS=1, default on).
// Both banz_dsv41_idx_score_bf16 and banz_dsv41_idx_select_bf16 read S = get_dim_size(scores, 0)
// dynamically (multiple of 128), while bits/summ only require >= the size for S. Shrinking scores
// from full compiled ip.slots (up to 65536) to the smallest power-of-2 multiple of 128 covering
// the launch's max active compressed slot cuts idx_allreduce bytes and packs idx_score onto all 24 TPCs.
inline bool active_idx_on() noexcept {
    static const bool on = []() noexcept {
        const char* v = std::getenv("BANZ_DSV41_ACTIVE_IDX_SLOTS");
        return v == nullptr || v[0] != '0';
    }();
    return on;
}

inline bool skip_slot_zero_on() noexcept {
    static const bool on = []() noexcept {
        const char* v = std::getenv("BANZ_DSV41_SKIP_SLOT_ZERO");
        return v == nullptr || v[0] != '0';
    }();
    return on;
}

struct ActiveIdxLayerOps {
    const banz::OpDispatchRecord* score       = nullptr;
    const banz::OpDispatchRecord* allreduce   = nullptr;
    const banz::OpDispatchRecord* cand_select = nullptr;
    const banz::OpDispatchRecord* select      = nullptr;
    uint64_t                      scores_va   = 0u;
    uint32_t                      full_slots  = 0u;
    uint32_t                      rows        = 0u;
    uint32_t                      ratio       = 1u;
    uint32_t                      cand        = 0u;
    bool                          use_cand    = false;
};

struct ActiveIdxPlanIndex {
    std::unordered_map<int32_t, ActiveIdxLayerOps> layers;
};

struct ActiveIdxCache {
    struct LaunchEntry {
        ::ge::PreparedLaunch pl{};
        uint64_t             last_use = 0ULL;
    };
    std::unordered_map<uint64_t, ActiveIdxPlanIndex> plans;
    std::unordered_map<uint64_t, LaunchEntry>        launches;
    uint64_t                                         use_tick = 0ULL;
    bool                                             logged_active = false;
    bool                                             logged_skip_zero = false;

    static uint64_t mix(uint64_t h, uint64_t v) noexcept {
        return (h ^ v) * 1099511628211ULL;
    }

    void clear(::ge::DirectScalCard& dev) noexcept {
        if (dev.is_open()) {
            for (auto& kv : launches) {
                if (kv.second.pl.valid()) dev.free_prepared_launch(kv.second.pl);
            }
        }
        launches.clear();
        plans.clear();
    }

    const ActiveIdxPlanIndex& index_for(const dw::RankDriver& d, uint64_t arena) {
        uint64_t key = 14695981039346656037ULL;
        key = mix(key, static_cast<uint64_t>(reinterpret_cast<uintptr_t>(&d)));
        key = mix(key, arena);
        key = mix(key, static_cast<uint64_t>(d.trace().ops.size()));
        if (const auto it = plans.find(key); it != plans.end()) return it->second;

        ActiveIdxPlanIndex out;
        const auto& spec = d.graph().spec();
        const auto& plan = d.activation_plan();
        const uint32_t cand = spec.attention.sparse_indexer.candidate_topk_blocks;
        std::unordered_map<int32_t, ActiveIdxLayerOps> tmp;
        for (const banz::OpDispatchRecord& op : d.trace().ops) {
            if (op.layer_idx < 0 || !spec.is_index_source_layer(static_cast<uint32_t>(op.layer_idx))) continue;
            if (op.op_name == "idx_score") {
                tmp[op.layer_idx].score = &op;
            } else if (op.op_name == "idx_allreduce") {
                tmp[op.layer_idx].allreduce = &op;
            } else if (op.op_name == "idx_cand_select") {
                tmp[op.layer_idx].cand_select = &op;
            } else if (op.op_name == "idx_select") {
                tmp[op.layer_idx].select = &op;
            }
        }
        for (auto& [lid, lo] : tmp) {
            if (lo.score == nullptr || lo.allreduce == nullptr || lo.select == nullptr) continue;
            const act::PlannedBuffer* x = dw::collective_x(plan, *lo.allreduce);
            const uint32_t rows = lo.score->rows;
            if (x == nullptr || x->dtype != ge::kTpcDtBf16 || rows == 0u) continue;
            const uint64_t row_bytes = uint64_t(rows) * sizeof(uint16_t);
            if (x->bytes == 0u || (x->bytes % row_bytes) != 0u) continue;
            const uint64_t full = x->bytes / row_bytes;
            if (full == 0u || full > 0xFFFFFFFFull || (full % 128u) != 0u) continue;
            lo.scores_va  = arena + x->offset;
            lo.full_slots = static_cast<uint32_t>(full);
            lo.rows       = rows;
            lo.ratio      = std::max(1u, spec.compress_ratio(static_cast<uint32_t>(lid)));
            lo.use_cand   = spec.uses_candidates(static_cast<uint32_t>(lid));
            lo.cand       = cand;
            out.layers.emplace(lid, lo);
        }
        return plans.emplace(key, std::move(out)).first->second;
    }
};

struct AsyncFfnArPlan {
    std::array<uint64_t, 128> va{};
    std::array<size_t, 128>   count{};
    bool                      has_any = false;
};

struct Rank {
    Rank() = default;
    Rank(const Rank&)            = delete;
    Rank& operator=(const Rank&) = delete;
    // The FP32 hook slot is let go first (it reads the collective), then this rank's share of the collective: the last
    // rank's share closes it.
    ~Rank() {
        mme_attn.clear(card.dev());
        compact_moe.clear(card.dev());
        active_idx.clear(card.dev());
        if (card.dev().is_open()) {
            for (auto& kv : buckets) {
                if (kv.second && kv.second->slab_dev_va != 0ULL) {
                    card.dev().unmap_host(kv.second->slab_dev_va);
                    kv.second->slab_dev_va = 0ULL;
                }
            }
        }
        if (wb_ar_dev_va != 0ULL && card.dev().is_open()) {
            card.dev().unmap_host(wb_ar_dev_va);
            wb_ar_dev_va = 0ULL;
        }
        if (shared_eg_dev_va != 0ULL && card.dev().is_open()) {
            card.dev().unmap_host(shared_eg_dev_va);
            shared_eg_dev_va = 0ULL;
        }
#if defined(__linux__)
        if (wb_ar_host != nullptr && wb_ar_bytes > 0u) {
            ::munmap(wb_ar_host, wb_ar_bytes);
            wb_ar_host  = nullptr;
            wb_ar_bytes = 0u;
        }
#endif
        roce_fp32.reset();
        roce = nullptr;
        roce_mesh.reset();
    }

    const Config*          cfg    = nullptr;
    uint32_t               rank   = 0u;
    banz::RankOrderReduce* reduce = nullptr;
    ct::Card               card;
    dw::RankDriver         driver;
    dw::WeightAddrs        addrs;
    dw::StepViews          views;
    dw::KvPoolLayout       pool;
    std::vector<dw::NgramState> ngram;      // one n-gram history a chat slot (slots_of)
    uint32_t               table_slot = 0u; // the chat slot the block tables point at (step_slot)
    uint32_t               chunk      = kPrefillChunk; // a slot's rows one launch holds at most (prefill_chunk)
    Kernels                kernels    = Kernels::UnpackSram;  // the routed expert kernels of the plans (setup)
    uint32_t               max_bucket = kPrefillChunk;  // the largest padded row bucket a launch takes (max_batch_bucket)
    uint64_t               arena                    = 0u;
    uint64_t               shared_bucket_arena      = 0u;
    uint64_t               shared_bucket_arena_size = 0u;
    uint64_t               pool_va    = 0u; // the KV pool, zeros at a sequence's start
    uint64_t               pool_bytes = 0u; // every slot's
    uint64_t               slot_bytes = 0u; // one slot's slice: slot s at pool_va + s * slot_bytes
    std::vector<std::pair<uint64_t, uint64_t>> key_pools; // each index key pool's VA and bytes (every slot's)
    std::unique_ptr<meta::MetaSlab> meta_slab;  // every sink layer's seq_meta and list on the host (write_meta)
    uint64_t               meta_va    = 0u;     // the slab on the card
    std::vector<size_t>    list_slice;          // the slab slice holding sink layer i's list (its source's if shared)
    std::unordered_map<uint32_t, std::unique_ptr<BucketPlan>> buckets;  // step_batch's plans by padded row bucket
    banz::RoceOrShmCollective*    roce = nullptr;  // FP32 collectives' Direct-RoCE (BANZ_DSV41_ROCE_FP32=1), else none
    dw::RoceFp32State             roce_fp32;       // this rank's resident FP32 sum kernel and hook slot
    std::shared_ptr<RoceFp32Mesh> roce_mesh;       // keeps the shared collective open while the rank may use it
    std::unique_ptr<MtpRank>      mtp;             // Config::mtp: the DSpark plans and rings (setup_mtp), else none
    TapSink                       tap_sink;        // the DSpark hidden tap logger, set on rank 0 of a DSpark run
    std::unique_ptr<dw::EngramGatherPool> engram_pool;  // persistent gather workers for batched engram_rows
    ActiveIdxCache                        active_idx;   // cached active-slot indexer prepared launches
    dw::CompactMoeCache                   compact_moe;  // cached bucketed compact MoE MME chains (prefill)
    dw::MmeAttnCache                      mme_attn;     // cached MME FlashAttention chains (prefill)
    std::unordered_map<uint64_t, AsyncFfnArPlan> async_ffn_ar_plans; // per-arena async ffn_allreduce map
    void*                                 wb_ar_host   = nullptr; // NUMA-local WB-cached THP host AR staging
    uint64_t                              wb_ar_dev_va = 0ULL;    // card device VA mapped via map_host()
    size_t                                wb_ar_bytes  = 0u;
    Inputs                                cached_batch_in;        // persistent StepIn buffers (zero mmap/munmap churn)
    std::vector<int64_t>                  cached_eg_ids;          // persistent Engram hash ids (zero 256 KiB mmap churn)
    void*                                 shared_eg_host_ptr = nullptr; // borrowed from SharedEngramState
    uint64_t                              shared_eg_dev_va   = 0ULL;    // card device VA mapped via map_host()
    size_t                                shared_eg_bytes    = 0u;
    bool                                  shared_eg_map_fail = false;
    std::unordered_map<std::string, uint64_t> step_in_dev_va;     // optional zero-copy dev VA overrides for fill_inputs
    std::function<bool(uint64_t, std::string*)> deferred_l14_hook; // optional mid-step L14.eg_rows H2D hook after L13
};

// Chat slots of a rank's KV room (Config::max_slots, at least 1).
inline uint32_t slots_of(const Rank& r) {
    return std::max(1u, r.cfg->max_slots);
}

// BANZ_DSV41_PREFILL_CHUNK: the rows of one slot a launch holds at most (a prefill chunk), kPrefillChunk when unset,
// a whole count above kPrefillChunk capped there (no padded row bucket holds more); 0 or anything else is refused.
inline bool prefill_chunk(uint32_t& out, std::string& err) {
    out             = kPrefillChunk;
    const char* raw = std::getenv("BANZ_DSV41_PREFILL_CHUNK");
    if (raw == nullptr) return true;
    const bool               digits = raw[0] != '\0' && std::strspn(raw, "0123456789") == std::strlen(raw);
    const unsigned long long rows   = digits ? std::strtoull(raw, nullptr, 10) : 0u;  // saturates, then caps
    if (rows == 0u) {
        return (err = std::string("BANZ_DSV41_PREFILL_CHUNK=") + raw + " is not a whole row count from 1 (unset it for " +
                      std::to_string(kPrefillChunk) + ")",
                false);
    }
    out = static_cast<uint32_t>(std::min<unsigned long long>(rows, kMaxPrefillChunk));
    return true;
}

// Window ring rows of every sink layer: with the read split (mla_dsa_attn_decode_sink_bf16 reads window keys from the
// ring at row p mod ring) the window plus one chunk, so no row of a chunk overwrites a key an earlier row of it still
// reads; without it the window itself (the reader takes ring rows as list entries p mod window).
inline uint32_t ring_rows(const Rank& r) {
    return r.cfg->split ? kWindow + r.chunk : kWindow;
}

// Compressor tail rows a chat slot: room for a chunk from an unaligned start (banz_dsv41_csa_pool_f32 needs
// S >= chunk + ratio - 1), rounded up to kTailAlign, at least kTailRows (36 at the 32 row chunk).
inline uint32_t tail_rows(uint32_t chunk) {
    const uint32_t want = (chunk + kTailAlign - 1u + kTailAlign - 1u) / kTailAlign * kTailAlign;
    return std::max(kTailRows, want);
}

// A suffix run's record pass: no embedding (the golden streams come in) and, on an engram first layer, no engram.
inline banz::StepExecutor::RecordPass suffix_pass(int32_t first) {
    return [first](banz::StepExecTrace& trace, std::string*) {
        const auto out = [first](const banz::OpDispatchRecord& r) {
            return r.op_name.rfind("embedding_lookup", 0) == 0u ||
                   (r.layer_idx == first && r.op_name.rfind("engram_", 0) == 0u);
        };
        trace.ops.erase(std::remove_if(trace.ops.begin(), trace.ops.end(), out), trace.ops.end());
        return true;
    };
}

// The driver options of the rank's plan of `rows` launch rows (its kernels by bucket_kernels).
inline dw::DriverOptions options(const Rank& r, const ge::SramWindow& sram, uint32_t rows = 1u) {
    dw::DriverOptions o;
    o.spec_path  = r.cfg->spec_path;
    o.world      = r.cfg->world;
    o.rank       = r.rank;
    o.rows       = rows;
    o.kernel_mode = bucket_kernels(r.kernels, rows);
    o.sram_base  = sram.base;
    o.sram_bytes = sram.bytes;
    o.budget.buffer_bytes = 0u;  // the auto tile buffer of the card's window (dw::tile_buffer_bytes)
    o.indexer_on_card = r.cfg->indexer;
    if (r.cfg->indexer) o.context_len = std::max(o.context_len, r.cfg->positions); // the indexer's score slots
    for (uint32_t l = r.cfg->first; l < r.cfg->layers; ++l) o.layers.push_back(l);
    if (r.cfg->mtp) o.hidden_tap.assign(dw::kMtpTapLayers.begin(), dw::kMtpTapLayers.end());
    if (r.cfg->first > 0u) {
        o.window      = suffix_pass(int32_t(r.cfg->first));
        o.step_inputs = {"step.hc"};
    }
    return o;
}

inline dw::CardUpload upload_of(const Rank& r) {
    dw::CardUpload up;
    up.pack                  = r.cfg->pack;
    up.rank                  = r.rank;
    up.world                 = r.cfg->world;
    up.budget.capacity_bytes = ge::kGaudi2UsableHbmBytes;
    for (uint32_t l = r.cfg->first; l < r.cfg->layers; ++l) up.layers.push_back(static_cast<int32_t>(l));
    return up;
}

// With the indexer on the cards, the list a compressed layer attends is its index source's (model.py: the source's
// top-k serves the layers up to the next source): for each sink layer, the index of the layer whose list it reads,
// its own when it has a list of its own (no indexer, its own source, or a source not among the earlier layers).
inline std::vector<size_t> list_slices(const ge::LayerGraph& graph, bool indexer, const std::vector<dw::DenseKvVa>& kv) {
    std::vector<size_t> at(kv.size());
    for (size_t i = 0; i < kv.size(); ++i) {
        const int32_t src = indexer ? graph.spec().list_source_of(uint32_t(kv[i].layer)) : -1;
        at[i]             = i;
        for (size_t j = 0; j < i && src >= 0 && src != kv[i].layer; ++j) {
            if (kv[j].layer == src) at[i] = at[j];
        }
    }
    return at;
}

// The slab parts of the sink layers (meta::MetaSlab, each part 256 B aligned): a layer's seq_meta, then its list of
// list_width int32 entries, none for a layer reading another's list.
inline std::vector<meta::LayerBytes> meta_layout(const std::vector<dw::DenseKvVa>& kv, const std::vector<size_t>& lists) {
    std::vector<meta::LayerBytes> out;
    out.reserve(kv.size());
    for (size_t i = 0; i < kv.size() && i < lists.size(); ++i) {
        out.push_back({kv[i].layer, kSeqMetaBytes, lists[i] == i ? size_t(kv[i].list_width) * 4u : 0u});
    }
    return out;
}

// One slab on the card for every sink layer's seq_meta and list, zeros as each buffer was alone: write_meta then
// copies one step's metadata in one H2D copy instead of two a layer.
inline bool alloc_meta(Rank& r, const std::vector<dw::DenseKvVa>& kv, std::string& err) {
    r.list_slice                              = list_slices(r.driver.graph(), r.cfg->indexer, kv);
    const std::vector<meta::LayerBytes> parts = meta_layout(kv, r.list_slice);
    r.meta_slab = std::make_unique<meta::MetaSlab>(std::span<const meta::LayerBytes>(parts));
    r.meta_va   = ct::put_new(r.card, Bytes(r.meta_slab->size(), 0u), err);
    return r.meta_va != 0u || (err = "seq_meta and list slab of " + std::to_string(kv.size()) + " layers: " + err, false);
}

// Sink layer i of the pool: its ring, its one launch row's read and write tables, its seq_meta and list in the slab
// (rewritten every step, write_meta; shared with its index source's under the card indexer). Every 1214 sink layer
// attends a list (mode 3).
inline bool alloc_layer_kv(Rank& r, dw::DenseKvVa kv, size_t i, uint64_t pool_va, std::string& err) {
    if (kv.list_width == 0u) return (err = "layer " + std::to_string(kv.layer) + " attends no list (mode 3)", false);
    kv.ring         = ring_rows(r);
    kv.pool_va      = pool_va;
    kv.pool_rows    = r.pool.rows;
    kv.cache_va     = pool_va + uint64_t(r.pool.ring_row[i]) * kv.kv_row * 2u;
    kv.read_blocks  = static_cast<uint32_t>(r.pool.read[i].size());
    kv.write_blocks = static_cast<uint32_t>(r.pool.write[i].size());
    kv.table_rows   = 1u;
    kv.block_va = ct::put_new(r.card, raw_bytes(r.pool.read[i]), err);
    kv.table_va = r.pool.write[i].empty() ? 0u : ct::put_new(r.card, raw_bytes(r.pool.write[i]), err);
    kv.meta_va  = r.meta_va + r.meta_slab->slice(i).seq_meta_offset;
    kv.mask_va  = r.meta_va + r.meta_slab->slice(r.list_slice.at(i)).mask_offset;
    if (kv.block_va == 0u || (!r.pool.write[i].empty() && kv.table_va == 0u)) {
        return (err = "test KV of layer " + std::to_string(kv.layer) + ": " + err, false);
    }
    r.views.kv.push_back(kv);
    return true;
}

// The rows a pool row moves when every ring region (one 128 row block at each `ring_row`) grows by `extra` rows: the
// rings wholly before it.
inline uint32_t ring_shift(const std::vector<uint32_t>& ring_row, uint32_t row, uint32_t extra) {
    uint32_t before = 0u;
    for (const uint32_t at : ring_row) before += at + ge::kDsv41KvBlockTokens <= row ? 1u : 0u;
    return before * extra;
}

// Table entries (blocks of `block` rows, -1 none) moved with their rows.
inline void shift_blocks(std::vector<int32_t>& table, const std::vector<uint32_t>& ring_row, uint32_t block,
                         uint32_t extra) {
    for (int32_t& b : table) {
        if (b >= 0) b += static_cast<int32_t>(ring_shift(ring_row, uint32_t(b) * block, extra) / block);
    }
}

// dw::kv_pool_layout gives each sink layer's ring one 128 row block; a ring of `ring` rows (ring_rows) gets whole
// blocks enough, every later region and its read and write table entries moving down with it (a shift of whole
// blocks, so every table's block rows divide it). A ring of at most 128 rows keeps the layout as it is.
inline bool widen_rings(dw::KvPoolLayout& pool, const std::vector<dw::DenseKvVa>& layers, uint32_t ring,
                        std::string& err) {
    const uint32_t block = ge::kDsv41KvBlockTokens;
    if (ring <= block) return true;
    if (pool.ring_row.size() != layers.size() || pool.read.size() != layers.size() ||
        pool.write.size() != layers.size()) {
        return (err = "KV pool layout of " + std::to_string(pool.ring_row.size()) + " rings for " +
                      std::to_string(layers.size()) + " sink layers",
                false);
    }
    const uint32_t              extra = (ring + block - 1u) / block * block - block;
    const std::vector<uint32_t> rings = pool.ring_row;
    for (size_t i = 0; i < layers.size(); ++i) {
        shift_blocks(pool.read[i], rings, dw::read_block_rows(layers[i]), extra);
        if (layers[i].ratio > 0u) shift_blocks(pool.write[i], rings, block / layers[i].ratio, extra);
        pool.ring_row[i] += ring_shift(rings, rings[i], extra);
    }
    pool.rows += extra * static_cast<uint32_t>(rings.size());
    return true;
}

// The KV of every sink layer in one paged pool, zeros at the sequence start, room for a compressed row a position
// (ratio 1) over every position of a sequence, each ring ring_rows rows, a slice a chat slot (slots_of; setup pages
// the views over them).
inline bool alloc_kv(Rank& r, std::string& err) {
    std::vector<dw::DenseKvVa> layers = dw::sink_layers(r.driver.graph());
    const uint32_t             groups = std::max(r.cfg->positions, kWindow);
    for (dw::DenseKvVa& kv : layers) kv.read_split = r.cfg->split;
    if (!dw::kv_pool_layout(layers, groups, false, r.pool, &err) || !widen_rings(r.pool, layers, ring_rows(r), err)) {
        return false;
    }
    r.slot_bytes = uint64_t(r.pool.rows) * layers.front().kv_row * 2u;
    r.pool_bytes = r.slot_bytes * slots_of(r);
    r.pool_va    = ct::put_new(r.card, Bytes(size_t(r.pool_bytes), 0u), err);
    if (r.pool_va == 0u) return (err = "test KV pool of " + std::to_string(r.pool.rows) + " rows: " + err, false);
    if (!alloc_meta(r, layers, err)) return false;
    for (size_t i = 0; i < layers.size(); ++i) {
        if (!alloc_layer_kv(r, layers[i], i, r.pool_va, err)) return false;
    }
    std::printf("[INFO] rank %u test KV pool: %zu sink layers, %u rows, %s read, %u row rings, %u row chunks\n", r.rank,
                layers.size(), r.pool.rows, r.cfg->split ? "split" : "combined", ring_rows(r), r.chunk);
    return true;
}

// Index source x's index key pool (a kv source's own, zeros, room for `groups` compressed rows in blocks of 128 /
// ratio rows, an identity block table); a source past it reads its key source's pool.
inline bool alloc_key_pool(Rank& r, dw::IndexerVa& x, uint32_t groups, std::string& err) {
    for (const dw::IndexerVa& s : r.views.indexer) {
        if (s.layer != x.key_source || x.key_source == x.layer) continue;
        std::tie(x.blocks, x.keys_va, x.table_va) = std::tuple(s.blocks, s.keys_va, s.table_va);
        return true;
    }
    if (x.key_source != x.layer) return (err = "index source " + std::to_string(x.layer) + " has no key pool", false);
    x.blocks = dw::compressed_blocks(groups, x.ratio);
    std::vector<int32_t> table(x.blocks);
    for (uint32_t b = 0; b < x.blocks; ++b) table[b] = int32_t(b);
    const uint64_t slot  = uint64_t(x.blocks) * (ge::kDsv41KvBlockTokens / x.ratio) * x.head_dim * 2u;
    const uint64_t bytes = slot * slots_of(r);  // a slice a chat slot, slot 0's first
    x.keys_va            = ct::put_new(r.card, Bytes(size_t(bytes), 0u), err);
    x.table_va           = ct::put_new(r.card, raw_bytes(table), err);
    r.key_pools.emplace_back(x.keys_va, bytes);
    return x.blocks > 0u && x.keys_va != 0u && x.table_va != 0u;
}

// The indexer's views (P9W): each index source's key pool, its own list (the sink layer's) and the step's candidate
// blocks, one launch row a table.
inline bool alloc_indexer(Rank& r, std::string& err) {
    if (!r.cfg->indexer) return true;
    std::vector<dw::IndexerVa> xs     = dw::indexer_layers(r.driver.graph());
    const uint32_t             groups = std::max(r.cfg->positions, kWindow);
    uint64_t                   cand   = 0u;
    for (dw::IndexerVa& x : xs) {
        x.table_rows = 1u;
        if (cand == 0u) cand = ct::put_new(r.card, Bytes(size_t(x.cand) * 4u, 0u), err);
        x.cand_va = cand;
        for (const dw::DenseKvVa& kv : r.views.kv) {
            if (kv.layer == x.layer) std::tie(x.list_va, x.list_width) = std::tuple(kv.mask_va, kv.list_width);
        }
        if (!alloc_key_pool(r, x, groups, err) || x.list_va == 0u || cand == 0u) {
            return (err = "indexer views of layer " + std::to_string(x.layer) + ": " + err, false);
        }
        r.views.indexer.push_back(x);
    }
    std::printf("[INFO] rank %u indexer on the card: %zu index sources\n", r.rank, xs.size());
    return true;
}

// The compressor tails of every chat slot: one tail of S x slots rows (S = tail_rows) is the same bytes as slots tails
// of S rows, slot-major ({W, S, 1, C}), so the card tool's one slot allocation serves; page_slots sets C.
inline bool alloc_slot_tails(Rank& r, std::string& err) {
    const uint32_t rows = tail_rows(r.chunk);
    if (!ct::alloc_tails(r.card, r.driver.graph(), rows * slots_of(r), r.views.tails, err)) return false;
    for (dw::CompressorTailsVa& t : r.views.tails) t.ring = rows;
    return true;
}

// The rank's launch shape from the environment: its kernels (kernels_from_env), its largest row bucket
// (max_batch_bucket) and its prefill chunk (prefill_chunk), at most that bucket: a chunk fills a launch of its own.
inline bool launch_shape(Rank& r, std::string& err) {
    if (!prefill_chunk(r.chunk, err) || !kernels_from_env(r.kernels, err) ||
        !max_batch_bucket(r.kernels, r.max_bucket, err)) {
        return false;
    }
    r.chunk = std::min(r.chunk, r.max_bucket);
    std::printf("[INFO] rank %u kernels %s, row buckets up to %u, %u row prefill chunks\n", r.rank,
                kernels_name(r.kernels), r.max_bucket, r.chunk);
    return true;
}

// The options of a DSpark plan of `kind` at `rows` launch rows from the rank's one row options `one`: every stage
// layer, no tap, no record window, the expanded MME experts whatever BANZ_DSV41_KERNEL_MODE says (the stages' experts
// bind from the one upload as stored pieces; their compact windows are never uploaded).
inline dw::DriverOptions mtp_options(const dw::DriverOptions& one, dw::GraphKind kind, uint32_t rows) {
    dw::DriverOptions o = one;
    o.graph             = kind;
    o.rows              = rows;
    o.kernel_mode       = dw::KernelMode::UnpackSram;
    o.layers.clear();
    o.hidden_tap.clear();
    o.step_inputs.clear();
    o.window = banz::StepExecutor::RecordPass{};
    return o;
}

// Config::mtp: every slot of the DSpark commit and draft graphs (dw::mtp_weight_slots), bound from the rank's one
// upload; none otherwise.
inline bool mtp_slots(const Rank& r, const dw::DriverOptions& one, std::vector<dw::WeightSlot>& out, std::string& err) {
    out.clear();
    if (!r.cfg->mtp) return true;
    for (const dw::GraphKind kind : {dw::GraphKind::MtpCommit, dw::GraphKind::MtpDraft}) {
        ge::LayerGraph g;
        if (!dw::compile_graph(mtp_options(one, kind, 1u), g, &err)) return (err = "DSpark graph: " + err, false);
        const std::vector<dw::WeightSlot> s = dw::mtp_weight_slots(g);
        out.insert(out.end(), s.begin(), s.end());
    }
    return true;
}

// The rank's weights on the card, bound for the one row plan; under hybrid also for the compact experts' buckets (a
// compact graph of the same layers binds its expert windows and owner table from the same upload); under Config::mtp
// also every DSpark slot (mtp_slots).
inline bool upload_weights(Rank& r, const dw::DriverOptions& one, std::string& err) {
    std::optional<ge::LayerGraph> compact;
    if (r.kernels == Kernels::Hybrid) {
        dw::DriverOptions o = one;
        o.kernel_mode       = dw::KernelMode::Rgemv;
        compact.emplace();
        if (!dw::compile_graph(o, *compact, &err)) return (err = "hybrid compact expert graph: " + err, false);
    }
    std::vector<dw::WeightSlot> mtp;
    if (!mtp_slots(r, one, mtp, err)) return false;
    const ge::LayerGraph*              extra = compact.has_value() ? &*compact : nullptr;
    const std::vector<dw::WeightSlot>* more  = mtp.empty() ? nullptr : &mtp;
    if (!dw::upload_card_weights(r.card.dev(), upload_of(r), r.driver.graph(), r.addrs, r.card.held(), &err, extra,
                                 more)) {
        return false;
    }
    std::printf("[INFO] rank %u weights on the card, %zu pieces\n", r.rank, r.addrs.sources.size());
    return true;
}

// The DSpark hidden tap of the one row plan (Config::mtp only): the pinned buffers and their arena bytes.
inline void log_tap(const Rank& r) {
    if (!r.cfg->mtp) return;
    std::string names;
    uint64_t    bytes = 0u;
    for (const std::string& n : r.driver.tap_buffers()) {
        const act::PlannedBuffer* b = r.driver.activation_plan().find(n);
        names += (names.empty() ? "" : " ") + n;
        bytes += b == nullptr ? 0u : b->bytes;
    }
    std::printf("[INFO] rank %u DSpark hidden tap pinned: %s (%llu B a launch row)\n", r.rank, names.c_str(),
                static_cast<unsigned long long>(bytes / std::max(1u, r.driver.rows())));
}


// Pre-expand dense Fp8Block32 GEMMs into contiguous BF16 HBM weights once at boot using the exact
// banz_dsv4_fp8b32_expand_bf16 kernel (eliminates ~960 expand + split-MME ops per token, ~5 GiB HBM).
inline bool cache_dense_bf16_on() noexcept {
    const char* v = std::getenv("BANZ_DSV41_CACHE_DENSE_BF16");
    return v != nullptr && std::strcmp(v, "1") == 0;
}

inline bool is_cached_dense_op_key(const std::string& key) noexcept {
    const size_t dot = key.find('.');
    if (dot == std::string::npos || dot + 1u >= key.size()) return false;
    const std::string_view op(key.data() + dot + 1u, key.size() - dot - 1u);
    return op == "dsv4_shared_up" || op == "dsv4_shared_down" || op == "mla_qkv_a_proj" ||
           op == "mla_q_b_proj" || op == "attn_o_b_proj" || op == "engram_wkv" || op == "idx_wq_b";
}

inline bool preexpand_dense_bf16(Rank& r, std::string& err) {
    if (!cache_dense_bf16_on()) return true;
    const auto t0 = std::chrono::steady_clock::now();
    const ge::TpcKernelSlot* slot = r.driver.registry().find(dw::kFp8ExpandKernel);
    if (slot == nullptr || !slot->loaded || slot->hbm_va == 0ull) {
        return (err = std::string("BANZ_DSV41_CACHE_DENSE_BF16: missing kernel ") + dw::kFp8ExpandKernel, false);
    }
    size_t   count       = 0u;
    size_t   launches    = 0u;
    uint64_t total_bytes = 0u;
    for (const dw::GemmSource& g : dw::gemm_sources(r.driver.graph())) {
        if (g.expand != dw::Expand::Fp8Block32 || !is_cached_dense_op_key(g.key)) continue;
        if (g.n <= 0 || g.k <= 0) continue;
        const uint64_t bytes = static_cast<uint64_t>(g.n) * static_cast<uint64_t>(g.k) * 2u;
        const uint64_t dst_va = r.card.alloc(bytes, err);
        if (dst_va == 0u) return (err = "BANZ_DSV41_CACHE_DENSE_BF16 alloc " + g.key + ": " + err, false);
        for (const dw::BPiece& p : g.pieces) {
            const auto wit = r.addrs.sources.find(p.weight);
            const auto sit = r.addrs.sources.find(p.scale);
            if (wit == r.addrs.sources.end() || sit == r.addrs.sources.end()) {
                return (err = "BANZ_DSV41_CACHE_DENSE_BF16: missing source for " + g.key, false);
            }
            const uint32_t cols = static_cast<uint32_t>(p.cols);
            const uint32_t rows = static_cast<uint32_t>(p.rows);
            const uint32_t k    = static_cast<uint32_t>(g.k);
            const uint64_t out  = dst_va + (static_cast<uint64_t>(p.row) * static_cast<uint64_t>(g.k) +
                                            static_cast<uint64_t>(p.col)) * 2u;
            const uint32_t g0   = (cols + 127u) / 128u;
            const uint32_t g1   = rows / 32u;
            ge::TpcLaunchParams lp{};
            lp.kernel_text_hbm_va = slot->hbm_va;
            lp.code_hash          = slot->code_hash;
            lp.small_vlm          = slot->image.small_vlm;
            lp.grid_size[0]       = g0;
            lp.grid_size[1]       = g1;
            lp.box_size[0]        = std::max(1u, (g0 + 3u) / 4u);
            lp.box_size[1]        = std::max(1u, (g1 + 5u) / 6u);
            lp.tensors            = {
                banz::binders::to_block(banz::binders::tensor_2d(wit->second, ge::kTpcDtUint8, cols, rows)),
                banz::binders::to_block(banz::binders::tensor_2d(sit->second, ge::kTpcDtUint8, cols / 32u, rows / 32u)),
                banz::binders::to_block(banz::binders::tensor_2d_strided(out, ge::kTpcDtBf16, cols, rows, k)),
            };
            if (!r.card.dev().launch_tpc_sync(lp, nullptr, &err)) {
                return (err = "BANZ_DSV41_CACHE_DENSE_BF16 expand " + g.key + ": " + err, false);
            }
            ++launches;
        }
        r.addrs.op_weight_vas[g.key] = dst_va;
        total_bytes += bytes;
        ++count;
    }
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::printf("[INFO] rank %u pre-expanded %zu dense FP8 GEMMs (%zu pieces) to BF16 HBM (%.2f GiB, %.1f ms)\n",
                r.rank, count, launches, static_cast<double>(total_bytes) / double(1ull << 30u), ms);
    return true;
}

inline bool swz_weights_on() noexcept {
    const char* v = std::getenv("BANZ_DSV41_SWZ_WEIGHTS");
    return v != nullptr && std::strcmp(v, "1") == 0;
}

inline bool swizzle_graph_fp4(Rank& r, const ge::LayerGraph& graph, const dw::RoceFp32Kernel& kern,
                              std::unordered_set<uint64_t>& seen, size_t& count, size_t& launches,
                              uint64_t& total_bytes, std::string& err) {
    for (const dw::GemmSource& g : dw::gemm_sources(graph)) {
        if (g.expand != dw::Expand::Fp4K32) continue;
        const size_t dot = g.key.rfind('.');
        const std::string_view op = (dot != std::string::npos && dot + 1u < g.key.size())
            ? std::string_view(g.key.data() + dot + 1u, g.key.size() - dot - 1u)
            : std::string_view(g.key);
        if (op != "dsv4_moe_up" && op != "dsv4_moe_down") continue;
        bool touched = false;
        for (const dw::BPiece& p : g.pieces) {
            const auto wit = r.addrs.sources.find(p.weight);
            if (wit == r.addrs.sources.end()) continue;
            if (!seen.insert(wit->second).second) continue;
            const uint32_t cols = static_cast<uint32_t>(p.cols);
            const uint32_t rows = static_cast<uint32_t>(p.rows);
            if (cols == 0u || (cols & 255u) != 0u || rows == 0u) {
                return (err = "BANZ_DSV41_SWZ_WEIGHTS: unaligned piece " + g.key, false);
            }
            const uint32_t bytes_k = cols / 2u;
            ge::TpcLaunchParams lp{};
            lp.kernel_text_hbm_va = kern.dev_va();
            lp.code_hash          = kern.code_hash;
            lp.small_vlm          = kern.small_vlm;
            lp.grid_size[0]       = 1u;
            lp.grid_size[1]       = rows;
            lp.grid_size[2]       = 1u;
            lp.box_size[0]        = 1u;
            lp.box_size[1]        = std::max(1u, (rows + 23u) / 24u);
            lp.box_size[2]        = 1u;
            lp.tensors            = {
                banz::binders::to_block(banz::binders::tensor_2d(wit->second, ge::kTpcDtUint8, bytes_k, rows)),
            };
            if (!r.card.dev().launch_tpc_sync(lp, nullptr, &err)) {
                return (err = "BANZ_DSV41_SWZ_WEIGHTS swizzle " + g.key + ": " + err, false);
            }
            total_bytes += uint64_t(bytes_k) * uint64_t(rows);
            ++launches;
            touched = true;
        }
        if (touched) ++count;
    }
    return true;
}

inline bool swizzle_routed_fp4_weights(Rank& r, std::string& err) {
    if (!swz_weights_on()) return true;
    if (r.kernels != Kernels::UnpackSram) {
        return (err = "BANZ_DSV41_SWZ_WEIGHTS=1 requires BANZ_DSV41_KERNEL_MODE=unpack_sram (rgemv reads linear nibbles)", false);
    }
    if (r.cfg == nullptr) return true;
    const auto t0 = std::chrono::steady_clock::now();
    dw::RoceFp32Kernel kern{};
    if (!dw::load_roce_kernel_file(r.card.dev(), r.cfg->elfs, "banz_mxfp4_swizzle_inplace_u8.o", kern, err)) {
        return (err = "BANZ_DSV41_SWZ_WEIGHTS: " + err, false);
    }
    std::unordered_set<uint64_t> seen;
    size_t count = 0u, launches = 0u;
    uint64_t total_bytes = 0u;
    bool ok = swizzle_graph_fp4(r, r.driver.graph(), kern, seen, count, launches, total_bytes, err);
    if (ok && r.mtp != nullptr) {
        const auto& spec = r.driver.graph().spec();
        const uint32_t H = spec.hidden_size;
        const uint32_t MI = spec.ffn.moe.moe_intermediate_size > 0u ? spec.ffn.moe.moe_intermediate_size : H;
        size_t mtp_pieces = 0u;
        auto ew = [](const std::string& s, const char* suf) {
            const size_t sl = std::strlen(suf);
            return s.size() >= sl && s.compare(s.size() - sl, sl, suf) == 0;
        };
        for (const auto& [name, va] : r.addrs.sources) {
            if (name.find(".ffn.experts.") == std::string::npos) continue;
            uint32_t cols = 0u, rows = 0u;
            if (ew(name, ".w1.weight") || ew(name, ".w3.weight")) { cols = H; rows = MI; }
            else if (ew(name, ".w2.weight")) { cols = MI; rows = H; }
            else continue;
            if (!seen.insert(va).second) continue;
            const uint32_t bytes_k = cols / 2u;
            ge::TpcLaunchParams lp{};
            lp.kernel_text_hbm_va = kern.dev_va();
            lp.code_hash          = kern.code_hash;
            lp.small_vlm          = kern.small_vlm;
            lp.grid_size[0]       = 1u;
            lp.grid_size[1]       = rows;
            lp.grid_size[2]       = 1u;
            lp.box_size[0]        = 1u;
            lp.box_size[1]        = std::max(1u, (rows + 23u) / 24u);
            lp.box_size[2]        = 1u;
            lp.tensors            = {
                banz::binders::to_block(banz::binders::tensor_2d(va, ge::kTpcDtUint8, bytes_k, rows)),
            };
            if (!r.card.dev().launch_tpc_sync(lp, nullptr, &err)) {
                ok = false;
                err = "BANZ_DSV41_SWZ_WEIGHTS swizzle MTP " + name + ": " + err;
                break;
            }
            total_bytes += uint64_t(bytes_k) * uint64_t(rows);
            ++launches;
            ++mtp_pieces;
        }
        if (r.rank == 0u) std::printf("[INFO] rank 0 swizzle MTP added %zu FP4 pieces\n", mtp_pieces);
    }
    if (kern.text_alloc.valid()) r.card.dev().free_hbm(kern.text_alloc);
    if (!ok) return false;
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::printf("[INFO] rank %u swizzled %zu FP4 GEMMs (%zu pieces) to SWZ 0x100 in-place (%.2f GiB, %.1f ms)\n",
                r.rank, count, launches, static_cast<double>(total_bytes) / double(1ull << 30u), ms);
    return true;
}

inline bool setup_mtp(Rank& r, const ge::SramWindow& win, std::string& err);

// Compiles every layer, uploads the rank's weights and kernels, the RoPE tables, the KV and the compressor tails of
// every chat slot (paged: one slot keeps every view as it was), then plans the step once; under Config::mtp then the
// DSpark plans and rings (setup_mtp).
inline bool setup_rank(Rank& r, std::string& err) {
    if (!launch_shape(r, err)) return false;
    const std::optional<ge::SramWindow> win = r.card.dev().query_sram_window();
    if (!win.has_value() || !win->valid()) return (err = "the card reports no SRAM window", false);
    const dw::DriverOptions o = options(r, *win);
    if (!r.driver.compile(o, &err) || !upload_weights(r, o, err)) return false;
    r.card.held().emplace_back();
    if (!dw::load_card_kernels(r.card.dev(), r.cfg->elfs, r.driver.registry(), r.card.held().back(), &err)) return false;
    if (!preexpand_dense_bf16(r, err)) return false;
    if (!ct::upload_rope(r.card, r.driver.graph(), o.context_len, r.views.rope, err) || !alloc_kv(r, err) ||
        !alloc_indexer(r, err) || !alloc_slot_tails(r, err)) {
        return false;
    }
    dw::page_slots(r.views, slots_of(r));
    r.ngram.assign(slots_of(r), dw::NgramState{});
    if (!r.driver.plan(r.addrs, dw::external_views(r.views), &err) || !r.driver.cache_mme(&err)) return false;
    r.arena = r.card.alloc(r.driver.activation_plan().arena_bytes, err);
    if (r.arena == 0u) return (err = "arena: " + err, false);
    std::printf("[INFO] rank %u planned: %zu records, arena %llu B, tile buffers 2 x %llu KiB, tile overlap %s\n",
                r.rank, r.driver.trace().ops.size(),
                static_cast<unsigned long long>(r.driver.activation_plan().arena_bytes),
                static_cast<unsigned long long>(r.driver.budget().buffer_bytes >> 10u),
                r.driver.tile_overlap() ? "on" : "off");
    log_tap(r);
    if (r.cfg->mtp && !setup_mtp(r, *win, err)) return false;
    return swizzle_routed_fp4_weights(r, err);
}

// Chained launches are wanted unless BANZ_DSV41_CHAIN=0 (dw::FastPath::chained reads the same switch).
inline bool chain_wanted() {
    const char* v = std::getenv("BANZ_DSV41_CHAIN");
    return v == nullptr || std::strcmp(v, "0") != 0;
}

// ---- FP32 collectives on Direct-RoCE (BANZ_DSV41_ROCE_FP32=1) ----

// How long a rank waits at either RoCE vote for its peers before it gives up (and every peer with it).
inline constexpr std::chrono::seconds kRoceMeshWait{600};

// BANZ_DSV41_ROCE_FP32=1 asks for FP32 collectives on Direct-RoCE; unset, empty, 0 or anything else leaves every
// collective on the host rank order reduce, untouched.
inline bool roce_fp32_on() {
    const char* v = std::getenv("BANZ_DSV41_ROCE_FP32");
    return v != nullptr && std::strcmp(v, "1") == 0;
}

// The mesh every rank of `cfg` shares, made by the first rank to ask; alive while a rank holds it.
inline std::shared_ptr<RoceFp32Mesh> roce_mesh_of(const Config* cfg) {
    static std::mutex                                                       mu;
    static std::unordered_map<const Config*, std::weak_ptr<RoceFp32Mesh>> meshes;
    const std::lock_guard<std::mutex>                                       lock(mu);
    std::shared_ptr<RoceFp32Mesh> mesh = meshes[cfg].lock();
    if (mesh == nullptr) {
        mesh = std::make_shared<RoceFp32Mesh>();
        mesh->cards.assign(std::max(1u, cfg->world), nullptr);
        meshes[cfg] = mesh;
    }
    return mesh;
}

// `all` turned false by a no vote, the first failure's reason kept (under the mesh lock).
inline void roce_mesh_note(RoceFp32Mesh& m, bool& all, bool yes, const std::string& why) {
    if (yes) return;
    all = false;
    if (m.why.empty()) m.why = why;
}

// The collective over every rank's card when it comes up on Direct-RoCE, else nullptr with the reason in `why` (a
// FastArShm fallback is refused: the FP32 rank order reduce runs on DirectHblRoce alone). Called on the last rank to
// arrive, after every card is open; it maps each card's receive slots and opens the NIC ports of those cards only.
inline std::unique_ptr<banz::RoceOrShmCollective> open_roce_mesh(const std::vector<ge::DirectScalCard*>& cards,
                                                                 std::string& why) {
    banz::RoceCollectiveConfig cfg{};
    for (const ge::DirectScalCard* c : cards) cfg.module_ids.push_back(c->module_id());
    cfg.roce_scratch_bytes = 16u * 1024u * 1024u;
    cfg.prefer_direct_roce = true;
    auto        coll = std::make_unique<banz::RoceOrShmCollective>();
    std::string ierr;
    if (!coll->init(cfg, cards, &ierr)) {
        why = "RoceOrShmCollective::init failed: " + ierr;
        return nullptr;
    }
    if (coll->active_backend() != banz::RoceBackendKind::DirectHblRoce) {
        why = "no Direct-RoCE mesh, the collective fell back (" + coll->fallback_reason() + ")";
        coll->shutdown();
        return nullptr;
    }
    return coll;
}

// Vote 1: rank `rank`'s card and verdict `yes`; the last of the world opens the collective when every verdict is yes.
// True once the open was tried (then m.coll is the collective or nullptr); false when the peers never all arrived.
inline bool roce_mesh_arrive(RoceFp32Mesh& m, uint32_t rank, ge::DirectScalCard* card, bool yes) {
    std::unique_lock<std::mutex> lock(m.mu);
    m.cards[rank] = card;
    roce_mesh_note(m, m.all_set, yes, "rank " + std::to_string(rank) + " is not ready (setup failed or world != 4)");
    if (++m.arrived == m.cards.size()) {
        if (m.all_set) m.coll = open_roce_mesh(m.cards, m.why);
        m.opened = true;
        m.cv.notify_all();
    }
    if (m.cv.wait_for(lock, kRoceMeshWait, [&m] { return m.opened; })) return true;
    roce_mesh_note(m, m.all_set, false, "rank " + std::to_string(rank) + " timed out waiting for its peers to arrive");
    return false;
}

// Vote 2: whether this rank's FP32 kernel and hook are in; true only when every rank's vote is yes. `why` gets the
// first failure otherwise.
inline bool roce_mesh_vote(RoceFp32Mesh& m, uint32_t rank, bool yes, std::string& why) {
    std::unique_lock<std::mutex> lock(m.mu);
    roce_mesh_note(m, m.all_hooked, yes, why.empty() ? "rank " + std::to_string(rank) + " has no collective" : why);
    if (++m.voted == m.cards.size()) m.cv.notify_all();
    const bool all = m.cv.wait_for(lock, kRoceMeshWait, [&m] { return m.voted == m.cards.size(); });
    roce_mesh_note(m, m.all_hooked, all, "rank " + std::to_string(rank) + " timed out waiting for its peers' votes");
    why = m.why;
    return m.all_hooked && m.all_set && m.coll != nullptr;
}

// BANZ_DSV41_ROCE_FP32=1 only: the shared collective and this rank's FP32 sum kernel (banz_fp32_sum4_ordered.o from
// the ELF folder), r.roce set only when all 4 ranks have both. Every rank of the world calls it once, setup ok or
// not, so no peer waits out the timeout. A failure leaves r.roce nullptr with a [WARN]: FP32 collectives then fail
// closed (collective_on), never run on the host by surprise.
inline void open_roce_fp32(Rank& r, bool setup_ok) {
    if (!roce_fp32_on() || r.cfg == nullptr || r.rank >= std::max(1u, r.cfg->world)) return;
    r.roce_mesh     = roce_mesh_of(r.cfg);
    RoceFp32Mesh& m = *r.roce_mesh;
    const bool    ready  = setup_ok && r.cfg->world == dw::kRoceFp32WorldSize && r.card.dev().is_open();
    const bool    opened = roce_mesh_arrive(m, r.rank, &r.card.dev(), ready);
    std::string   why;
    const bool    hooked = opened && m.coll != nullptr &&
                        dw::init_roce_fp32_hook(r.roce_fp32, r.card.dev(), r.cfg->elfs, *m.coll, r.rank, why);
    if (!hooked && !why.empty()) why = "rank " + std::to_string(r.rank) + " FP32 kernel: " + why;
    if (roce_mesh_vote(m, r.rank, hooked, why)) {
        r.roce = m.coll.get();
        std::printf(m.coll->has_deterministic_reduce_hook() ? "[INFO] rank %u FP32+BF16 collectives on Direct-RoCE (%u links a peer, rank order sum on the card)\n" : "[INFO] rank %u FP32 collectives on Direct-RoCE (%u links a peer, rank order sum on the card)\n",
                    r.rank, m.coll->active_links_per_peer());
        return;
    }
    r.roce_fp32.reset();
    std::fprintf(stderr, "[WARN] rank %u BANZ_DSV41_ROCE_FP32=1 but Direct-RoCE is off (%s): FP32 collectives fail "
                         "closed; unset it for the host rank order reduce\n", r.rank, why.c_str());
}

// setup_rank, then (BANZ_DSV41_ROCE_FP32=1 only) the FP32 Direct-RoCE vote every rank takes part in.
inline bool setup(Rank& r, std::string& err) {
    const bool ok = setup_rank(r, err);
    if (ok && r.card.dev().is_open()) {
        const char* wb_env = std::getenv("BANZ_DSV41_WB_AR");
        const bool  wb_on  = (wb_env == nullptr || wb_env[0] != '0');
#if defined(__linux__)
        if (wb_on && r.wb_ar_host == nullptr) {
            constexpr size_t kWbArBytes = 2u * 1024u * 1024u;
            void* p = ::mmap(nullptr, kWbArBytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
            if (p != MAP_FAILED) {
                (void)::madvise(p, kWbArBytes, MADV_HUGEPAGE);
                std::memset(p, 0, kWbArBytes);
                std::string merr;
                const uint64_t dva = r.card.dev().map_host(p, kWbArBytes, &merr);
                if (dva != 0ULL) {
                    r.wb_ar_host   = p;
                    r.wb_ar_dev_va = dva;
                    r.wb_ar_bytes  = kWbArBytes;
                    if (r.rank == 0u) {
                        std::fprintf(stderr, "[INFO] dsv41 wb_ar: enabled (2 MiB NUMA-local WB THP via map_host)\n");
                    }
                } else {
                    ::munmap(p, kWbArBytes);
                }
            }
        }
#else
        (void)wb_on;
#endif
    }
    open_roce_fp32(r, ok);
    return ok;
}

// The card's QMAN chain sync, so the executor may chain launches (the Qwen4 and GLM-5.3 runners do the same right
// after open); without it every chain request falls back to single launches and counts no_chain_sync.
inline bool init_chain(Rank& r, std::string& err) {
    if (!chain_wanted() || r.card.dev().has_qman_chain_sync()) return true;
    if (!r.card.dev().init_chain_sync(&err)) {
        return (err = "rank " + std::to_string(r.rank) + " init_chain_sync: " + err, false);
    }
    std::printf("[INFO] rank %u QMAN chain sync ready\n", r.rank);
    if (const char* sm = std::getenv("BANZ_DSV41_CHAIN_SLAB_MIB"); sm != nullptr && sm[0] != '\0') {
        char* end = nullptr;
        const unsigned long mib = std::strtoul(sm, &end, 10);
        if (end != sm && *end == '\0' && mib > 0ul) {
            constexpr uint64_t kArcRegionBytes = 1ULL << 28;  // 256 MiB ARC window
            std::string serr;
            if (!r.card.dev().reserve_chain_slabs(uint64_t(mib) << 20u, kArcRegionBytes, &serr)) {
                return (err = "rank " + std::to_string(r.rank) + " reserve_chain_slabs(" + std::to_string(mib) +
                              " MiB): " + serr,
                        false);
            }
            std::printf("[INFO] rank %u reserved %lu MiB chain slab in hbm_shared\n", r.rank, mib);
        }
    }
    return true;
}

// The rank's card on its module (one open at a time across ranks) with its chain sync; the calling thread owns it
// until shut.
inline bool open_card(Rank& r, std::string& err) {
    static std::mutex                 open_mu;
    const std::lock_guard<std::mutex> lock(open_mu);
    return r.card.open(r.rank, err) && init_chain(r, err);
}

// `bytes` zeros at device `va`.
inline bool zero_device(Rank& r, uint64_t va, uint64_t bytes, std::string& err) {
    if (bytes == 0u) return true;
    auto& dev = r.card.dev();
    if (dev.is_open() && dev.scratch_host_ptr() != nullptr && dev.scratch_bytes() > 0u) {
        const size_t chunk = static_cast<size_t>(std::min<uint64_t>(bytes, dev.scratch_bytes()));
        std::memset(dev.scratch_host_ptr(), 0, chunk);
        uint64_t off = 0u;
        while (off < bytes) {
            const size_t n = static_cast<size_t>(std::min<uint64_t>(bytes - off, chunk));
            if (!dev.memcpy_h2d(va + off, dev.scratch_dev_va(), n, nullptr, &err)) return false;
            off += n;
        }
        return true;
    }
    const Bytes zeros(size_t(bytes), 0u);
    return r.card.put(va, zeros.data(), zeros.size(), err);
}

// A new sequence: every KV row to zeros, the compressor tails to model.py's start, no n-gram history.
inline bool reset(Rank& r, std::string& err) {
    if (r.pool_va == 0u || !zero_device(r, r.pool_va, r.pool_bytes, err)) {
        return (err = "KV pool reset: " + (r.pool_va == 0u ? std::string("not set up") : err), false);
    }
    for (const auto& [va, bytes] : r.key_pools) {
        if (!zero_device(r, va, bytes, err)) return (err = "index key pool reset: " + err, false);
    }
    r.ngram.assign(slots_of(r), dw::NgramState{});
    return ct::reset_tails(r.card, r.views.tails, err);
}

// Chat slot `slot`'s compressor tails to model.py's start (kv_state zeros, score_state -inf), every other slot's
// untouched: slot s is the s-th slice of W x S values of each tail ({W, S, 1, C}).
inline bool reset_slot_tails(Rank& r, uint32_t slot, std::string& err) {
    for (const dw::CompressorTailsVa& t : r.views.tails) {
        const size_t             n   = size_t(t.width) * t.ring;
        const uint64_t           off = uint64_t(slot) * n * 4u;
        const std::vector<float> kv(n, 0.0f), score(n, -std::numeric_limits<float>::infinity());
        if (slot >= t.slots || !r.card.put(t.kv_state_va + off, kv.data(), n * 4u, err) ||
            !r.card.put(t.score_state_va + off, score.data(), n * 4u, err)) {
            return (err = "compressor tails of layer " + std::to_string(t.layer) + ", slot " + std::to_string(slot) +
                          ": " + err, false);
        }
    }
    return true;
}

// A new sequence on chat slot `slot` alone: its KV pool, index key pool and compressor tail slices to their start and
// its n-gram history cleared; no other slot's state moves. One slot: reset.
inline bool reset_slot(Rank& r, uint32_t slot, std::string& err) {
    const uint32_t slots = slots_of(r);
    if (slot >= slots) {
        return (err = "slot " + std::to_string(slot) + " is past max_slots " + std::to_string(slots), false);
    }
    if (slots == 1u) return reset(r, err);
    if (r.pool_va == 0u || r.slot_bytes == 0u) return (err = "KV slot reset: not set up", false);
    if (!skip_slot_zero_on()) {
        if (!zero_device(r, r.pool_va + uint64_t(slot) * r.slot_bytes, r.slot_bytes, err)) {
            return (err = "KV slot " + std::to_string(slot) + " reset: " + err, false);
        }
        for (const auto& [va, bytes] : r.key_pools) {
            const uint64_t each = bytes / slots;
            if (!zero_device(r, va + uint64_t(slot) * each, each, err)) {
                return (err = "index key slot reset: " + err, false);
            }
        }
    } else if (r.rank == 0u && !r.active_idx.logged_skip_zero) {
        r.active_idx.logged_skip_zero = true;
        std::fprintf(stderr, "[INFO] dsv41 reset_slot: skipping KV/key_pool H2D zero (BANZ_DSV41_SKIP_SLOT_ZERO=1)\n");
    }
    if (slot < r.ngram.size()) r.ngram[slot] = dw::NgramState{};
    return reset_slot_tails(r, slot, err);
}

// seq_meta and the attention list of sink layer `kv` at decode position `p` (dw::decode_list): a window layer lists
// its ring (its newest 128 positions); a compressed layer its ring and every complete group of its source,
// (p + 1) / ratio of them (model.py _compress_kv compress_len), inside the indexer's top-k. With the card's indexer
// (`card_topk`) a compressed layer's mask is its ring part alone (the card writes the rest) and its meta counts
// min(top-k, groups) indexer entries.
inline bool kv_meta(const dw::DenseKvVa& kv, int32_t p, bool card_topk, std::vector<int32_t>& meta,
                    std::vector<int32_t>& mask, std::string& err) {
    const uint32_t groups = dw::reads_compressed(kv) ? uint32_t(p + 1) / kv.read_ratio : 0u;
    if (card_topk && dw::reads_compressed(kv)) {
        mask = dw::window_ring_list(kv.window, p);
        meta = dw::compressed_seq_meta(kv.window, groups, p, std::min(groups, kTopK));
        return true;
    }
    if (groups > kTopK) return (err = "past the top-k " + std::to_string(kTopK) + " a step needs the indexer", false);
    std::vector<int32_t> rows(groups);
    for (uint32_t g = 0; g < groups; ++g) rows[g] = int32_t(kv.window + g);
    return dw::decode_list(kv, p, groups, rows, meta, mask, &err);
}

// The whole slab goes to the card in one copy unless BANZ_DSV41_META_SLAB=0 (a copy a buffer, as before).
inline bool meta_slab_on() {
    const char* v = std::getenv("BANZ_DSV41_META_SLAB");
    return v == nullptr || std::strcmp(v, "0") != 0;
}

inline std::span<const uint8_t> int_bytes(const std::vector<int32_t>& v) {
    return {reinterpret_cast<const uint8_t*>(v.data()), v.size() * sizeof(int32_t)};
}

// Sink layer i's seq_meta into its slice and its list into the slice it reads (`lists`: a shared list's source's).
// Packed in layer order as the per-buffer copies land, the host slab holds the bytes those copies leave on the card.
inline bool pack_meta(meta::MetaSlab& slab, const std::vector<size_t>& lists, size_t i,
                      const std::vector<int32_t>& seq, const std::vector<int32_t>& list) {
    return i < lists.size() && slab.pack(i, int_bytes(seq), {}) && slab.pack(lists[i], {}, int_bytes(list));
}

// Every sink layer's seq_meta and list at position `p`, packed into the host slab, then on the card in one H2D copy
// of the slab. The card's indexer writes the top-k part of its lists, so with it on (or BANZ_DSV41_META_SLAB=0) each
// buffer is copied alone and the card's part is never overwritten.
inline bool write_meta(Rank& r, int32_t p, std::string& err) {
    if (r.meta_slab == nullptr || r.list_slice.size() != r.views.kv.size()) {
        return (err = "seq_meta and list slab: not set up", false);
    }
    const bool whole = meta_slab_on();
    std::vector<int32_t> seq, list;
    const std::vector<int32_t> empty_list;
    for (size_t i = 0; i < r.views.kv.size(); ++i) {
        const dw::DenseKvVa& kv = r.views.kv[i];
        seq.clear();
        list.clear();
        if (!kv_meta(kv, p, r.cfg->indexer, seq, list, err)) {
            return (err = "layer " + std::to_string(kv.layer) + ": " + err, false);
        }
        const bool owns_list = r.list_slice[i] == i;
        if (whole && !pack_meta(*r.meta_slab, r.list_slice, i, seq, owns_list ? list : empty_list)) {
            return (err = "layer " + std::to_string(kv.layer) + ": seq_meta or list past its slab part", false);
        }
        if (!whole && (!r.card.put(kv.meta_va, seq.data(), seq.size() * 4u, err) ||
                       (owns_list && !r.card.put(kv.mask_va, list.data(), list.size() * 4u, err)))) {
            return false;
        }
    }
    return !whole || r.card.put(r.meta_va, r.meta_slab->data(), r.meta_slab->size(), err);
}

// The engram rows of `token` for every engram layer (L<n>.eg_rows): the n-gram hash of chat slot `slot`'s sequence so
// far, then the BF16 wkv input gathered from the host table.
inline bool engram_rows(Rank& r, int32_t token, uint32_t slot, Inputs& in, std::string& err) {
    if (slot >= r.ngram.size()) return (err = "no n-gram history for slot " + std::to_string(slot), false);
    const dw::EngramTables& t = r.cfg->engram->tables();
    std::vector<int64_t>    ids(size_t(t.layers()) * t.cols());
    const int64_t           tok = token;
    if (!dw::engram_hash(t, r.ngram[slot], &tok, nullptr, 1u, ids.data(), &err)) return false;
    for (uint32_t li = 0; li < t.layers(); ++li) {
        std::vector<uint16_t> row(t.width());
        if (!r.cfg->engram->gather(li, ids.data(), 1u, r.cfg->world, 1u, row.data(), &err)) return false;
        in["L" + std::to_string(t.layer_ids[li]) + ".eg_rows"] = raw_bytes(row);
    }
    return true;
}

// The step inputs of one text row at position `p` but its engram rows: the token, the position, its chat slot
// (step.row_slots: the window ring slot of kv_win_write and the compressor tails' slot; step_slot), the identity pre
// mix of `hc` copies (model.py make_identity_pre_mix: copy 0) and each kv source of `views` its compressor RoPE
// position (the group's first token, clamped at 0 for a group not yet complete, which writes nothing).
inline Inputs text_row(const dw::StepViews& views, uint32_t hc, int32_t p, int32_t token, uint32_t slot) {
    std::vector<float> pre(std::max(1u, hc), 0.0f);
    pre[0]    = 1.0f;
    Inputs in = {{"step.token_ids", raw_bytes(std::vector<int32_t>{token})},
                 {"step.positions", raw_bytes(std::vector<int32_t>{p})},
                 {"step.row_slots", raw_bytes(std::vector<int32_t>{int32_t(slot)})},
                 {"step.is_image", raw_bytes(std::vector<int32_t>{0})},
                 {"step.eg_keep", raw_bytes(std::vector<int32_t>{1})},
                 {"step.ffn_pre", raw_bytes(pre)}};
    for (const dw::DenseKvVa& kv : views.kv) {
        if (kv.ratio == 0u) continue;
        const int32_t first = std::max(0, p + 1 - int32_t(kv.ratio));
        in["L" + std::to_string(kv.layer) + ".csa_positions"] = raw_bytes(std::vector<int32_t>{first});
    }
    return in;
}

// The step inputs of one text row at position `p` on chat slot `slot`: text_row, then the engram rows.
inline bool step_inputs(Rank& r, int32_t p, int32_t token, Inputs& in, std::string& err, uint32_t slot = 0u) {
    in = text_row(r.views, r.driver.graph().spec().residual.hc_mult, p, token, slot);
    return engram_rows(r, token, slot, in, err);
}

// The block tables pointed at chat slot `slot` (dw::slot_tables: every sink layer's read and write tables, every owned
// index key pool's), written only when the slot changes, so one slot never writes them.
inline bool point_tables(Rank& r, uint32_t slot, std::string& err) {
    if (slot == r.table_slot) return true;
    std::vector<dw::TableWrite> writes;
    if (!dw::slot_tables(r.views, r.pool, slot, writes, &err)) return false;
    for (const dw::TableWrite& w : writes) {
        if (!r.card.put(w.va, w.values.data(), w.values.size() * 4u, err)) {
            return (err = "slot " + std::to_string(slot) + " tables: " + err, false);
        }
    }
    r.table_slot = slot;
    return true;
}

// One text row's attention lists and step inputs on chat slot `slot` at position `p`. The plan and its bound launches
// serve every slot: step.row_slots picks the slot's window ring and compressor tails on the card (their views carry
// the slot dim), the block tables point at its compressed rows and index keys (point_tables), and its n-gram history
// feeds the engram. Slot 0 of one slot is write_meta then step_inputs, as before. With several slots step every slot
// here (a direct write_meta or step_inputs runs on the slot the tables last pointed at).
inline bool step_slot(Rank& r, uint32_t slot, int32_t p, int32_t token, Inputs& in, std::string& err) {
    if (slot >= slots_of(r)) {
        return (err = "slot " + std::to_string(slot) + " is past max_slots " + std::to_string(slots_of(r)), false);
    }
    return point_tables(r, slot, err) && write_meta(r, p, err) && step_inputs(r, p, token, in, err, slot);
}

// Direct-RoCE's wait for one FP32 collective (its entry barrier, each chunk's peers and the exit barrier).
inline constexpr double kRoceFp32TimeoutMs = 2000.0;

// `host` with every FP32 collective record of `plan` at `arena` moved to the rank's Direct-RoCE: each rank's partial
// RDMA written to every peer's receive slot, then summed on the card as ((r0 + r1) + r2) + r3 in place (the host rank
// order reduce's order and dtype). BF16 records stay on `host`. A rank with no Direct-RoCE fails the FP32 record
// closed (the step fails and aborts the reduce); it never falls back to the host.
inline dw::CollectiveCb roce_fp32_collective(Rank& r, const act::ActivationPlan& plan, uint64_t arena,
                                             dw::CollectiveCb host) {
    const act::ActivationPlan* p = &plan;
    return [&r, p, arena, host = std::move(host)](const banz::OpDispatchRecord& rec, uint64_t token,
                                                  std::string* err) mutable {
        const act::PlannedBuffer* x = dw::collective_x(*p, rec);
        if (x == nullptr) return host(rec, token, err);
        static const size_t roce_min_bytes = []() -> size_t {
            const char* v = std::getenv("BANZ_DSV41_ROCE_MIN_BYTES");
            if (v == nullptr || v[0] == '\0') return 0u;
            char* end = nullptr;
            const unsigned long long n = std::strtoull(v, &end, 10);
            return (end != v && *end == '\0') ? static_cast<size_t>(n) : 0u;
        }();
        if (x->bytes < roce_min_bytes) return host(rec, token, err);
        if (x->dtype == ge::kTpcDtBf16) {
            if (r.roce != nullptr && r.roce->has_deterministic_reduce_hook() &&
                x->bytes > 0u && (x->bytes % sizeof(uint16_t)) == 0u) {
                const uint64_t va = arena + x->offset;
                return r.roce->allreduce_device_bf16_deterministic_rank(
                    r.rank, va, va, x->bytes / sizeof(uint16_t), kRoceFp32TimeoutMs, err);
            }
            return host(rec, token, err);
        }
        if (x->dtype != ge::kTpcDtFp32) return host(rec, token, err);
        if (r.roce == nullptr || x->bytes == 0u || x->bytes % sizeof(float) != 0u) {
            if (err != nullptr) {
                *err = "collective " + rec.op_name +
                       ": BANZ_DSV41_ROCE_FP32=1 but FP32 Direct-RoCE is not ready on rank " + std::to_string(r.rank) +
                       " (its setup [WARN] says why; unset it for the host reduce)";
            }
            return false;
        }
        const uint64_t va = arena + x->offset;
        return r.roce->allreduce_device_fp32_deterministic_rank(r.rank, va, va, x->bytes / sizeof(float),
                                                                kRoceFp32TimeoutMs, err);
    };
}

// The collective of driver `d`'s plan at `arena` on the rank: every all-reduce summed in rank order on the host
// through the card's staging buffer; under BANZ_DSV41_ROCE_FP32=1 the FP32 ones on Direct-RoCE instead
// (roce_fp32_collective). Unset, the host callback is returned as it always was.
inline dw::CollectiveCb collective_on(Rank& r, const dw::RankDriver& d, uint64_t arena) {
    const act::ActivationPlan* p = &d.activation_plan();
    dw::CollectiveCb fallback =
        dw::rank_order_collective(*p, arena, r.rank, *r.reduce, ct::host_copy(r.card));
    dw::CollectiveCb host = [&r, p, arena, fallback = std::move(fallback)](
                                const banz::OpDispatchRecord& rec, uint64_t token, std::string* err) mutable {
        const act::PlannedBuffer* x = dw::collective_x(*p, rec);
        auto& dev = r.card.dev();
        if (x == nullptr || (x->dtype != ge::kTpcDtBf16 && x->dtype != ge::kTpcDtFp32) || !dev.is_open()) {
            return fallback(rec, token, err);
        }
        const bool use_wb = (r.wb_ar_host != nullptr && r.wb_ar_dev_va != 0ULL && x->bytes <= r.wb_ar_bytes);
        if (!use_wb && (x->bytes > dev.scratch_bytes() || dev.scratch_host_ptr() == nullptr)) {
            return fallback(rec, token, err);
        }
        const uint64_t dst_dev_va = use_wb ? r.wb_ar_dev_va : dev.scratch_dev_va();
        void* const    host_ptr   = use_wb ? r.wb_ar_host : dev.scratch_host_ptr();
        const uint64_t va = arena + x->offset;
        const banz::ReduceDtype dt = x->dtype == ge::kTpcDtBf16 ? banz::ReduceDtype::Bf16 : banz::ReduceDtype::Fp32;
        if (!dev.memcpy_d2h(dst_dev_va, va, x->bytes, nullptr, err)) {
            r.reduce->abort();
            return false;
        }
        if (!r.reduce->all_reduce(r.rank, host_ptr, x->bytes, dt, err)) return false;
        return dev.memcpy_h2d(va, dst_dev_va, x->bytes, nullptr, err);
    };
    if (!roce_fp32_on()) return host;
    return roce_fp32_collective(r, d.activation_plan(), arena, std::move(host));
}

// The rank's collective (its one row plan's).
inline dw::CollectiveCb collective(Rank& r) {
    return collective_on(r, r.driver, r.arena);
}

// The step inputs to driver `d`'s arena, then one live step of its plan with `cb` as its collective; a failed step
// aborts the collective, so no other rank waits on this one. The buffers are the driver's kept ones (built once an
// arena), so a step builds no binder and the executor reuses its bound launches, kept chains and pre-flight
// (LiveStepBuffers::tpc_bind_key). The step runs the executor's kept plan in place (execute_live_step_status): no
// per-step copy of its records.
inline bool launch_active_idx_op(
    Rank& r, dw::RankDriver& d, uint64_t arena,
    const std::function<bool(const banz::OpDispatchRecord&, ::ge::TpcLaunchParams&, std::string*)>& tpc_cb,
    const ActiveIdxLayerOps& lo, uint32_t kind, uint32_t s_act, std::string* err,
    bool async_launch = false) {
    const banz::OpDispatchRecord* op = kind == 0u ? lo.score : (kind == 1u ? lo.cand_select : lo.select);
    if (op == nullptr) {
        if (err != nullptr) *err = "active_idx: missing op record for kind " + std::to_string(kind);
        return false;
    }
    auto& dev = r.card.dev();
    const uint64_t epoch = dev.kernel_epoch();
    uint64_t key = 14695981039346656037ULL;
    key = ActiveIdxCache::mix(key, arena);
    key = ActiveIdxCache::mix(key, static_cast<uint64_t>(op->layer_idx));
    key = ActiveIdxCache::mix(key, static_cast<uint64_t>(kind));
    key = ActiveIdxCache::mix(key, static_cast<uint64_t>(lo.rows));
    key = ActiveIdxCache::mix(key, static_cast<uint64_t>(s_act));
    key = ActiveIdxCache::mix(key, epoch);
    auto it = r.active_idx.launches.find(key);
    if (it == r.active_idx.launches.end() || !it->second.pl.valid()) {
        const ::ge::TpcKernelSlot* slot = d.executor().tpc_registry().find(op->tpc_kernel_name);
        if (slot == nullptr) {
            if (err != nullptr) *err = "active_idx: kernel not loaded: " + op->tpc_kernel_name;
            return false;
        }
        ::ge::TpcLaunchParams params{};
        params.kernel_text_hbm_va = slot->hbm_va;
        params.small_vlm          = slot->image.small_vlm;
        params.code_hash          = slot->code_hash != 0ull ? slot->code_hash : slot->fnv1a_hash;
        params.grid_size[0]       = op->tpc_grid_x;
        params.box_size[0]        = 1u;
        if (!tpc_cb || !tpc_cb(*op, params, err)) return false;
        bool patched = false;
        for (::ge::BlockTpcTensor& t : params.tensors) {
            const uint64_t t_va = uint64_t(t.base_addr_low) | (uint64_t(t.base_addr_high) << 32u);
            if (t_va == lo.scores_va && t.dim_0_size == lo.full_slots && t.dim_1_size == lo.rows) {
                const uint32_t orig_cfg = t.tensor_config;
                const uint32_t orig_pad = t.padding_value;
                t = ::ge::make_tpc_tensor_2d(lo.scores_va, ::ge::kTpcDtBf16, s_act, lo.rows);
                t.tensor_config = orig_cfg;
                t.padding_value = orig_pad;
                patched = true;
                break;
            }
        }
        if (!patched) {
            if (err != nullptr) *err = "active_idx: failed to locate scores tensor for " + op->op_name;
            return false;
        }
        constexpr uint32_t kTpcs = 24u;
        if (kind == 0u) {
            const uint32_t st = s_act / 128u;
            const uint32_t d1 = std::min(lo.rows, kTpcs);
            const uint32_t d0 = std::max(1u, kTpcs / d1);
            params.grid_size[0] = st;
            params.grid_size[1] = lo.rows;
            params.grid_size[2] = 1u;
            params.box_size[0]  = std::max(1u, (st + d0 - 1u) / d0);
            params.box_size[1]  = std::max(1u, (lo.rows + d1 - 1u) / d1);
            params.box_size[2]  = 1u;
        } else {
            params.grid_size[0] = 1u;
            params.grid_size[1] = lo.rows;
            params.grid_size[2] = 1u;
            params.box_size[0]  = 1u;
            params.box_size[1]  = std::max(1u, (lo.rows + kTpcs - 1u) / kTpcs);
            params.box_size[2]  = 1u;
        }
        bool drained_for_evict = false;
        auto evict_one_lru = [&]() -> bool {
            if (r.active_idx.launches.empty()) return false;
            if (!drained_for_evict && dev.has_async_chain()) {
                if (!dev.wait_chain(err, 5000.0)) return false;
                drained_for_evict = true;
            }
            auto victim = r.active_idx.launches.begin();
            for (auto vit = r.active_idx.launches.begin(); vit != r.active_idx.launches.end(); ++vit) {
                if (vit->second.last_use < victim->second.last_use) victim = vit;
            }
            if (victim->second.pl.valid()) dev.free_prepared_launch(victim->second.pl);
            if (victim == it) it = r.active_idx.launches.end();
            r.active_idx.launches.erase(victim);
            return true;
        };
        if (r.active_idx.launches.size() >= 512u) {
            if (!evict_one_lru()) return false;
        }
        ::ge::PreparedLaunch pl{};
        std::string perr;
        while (!dev.prepare_tpc_launch(params, pl, &perr, /*invalidate_icache=*/true)) {
            if (r.active_idx.launches.empty()) {
                return dev.launch_tpc_sync(params, nullptr, err);
            }
            if (!evict_one_lru()) return false;
        }
        if (it != r.active_idx.launches.end() && it->second.pl.valid()) {
            if (!drained_for_evict && dev.has_async_chain()) {
                if (!dev.wait_chain(err, 5000.0)) return false;
                drained_for_evict = true;
            }
            dev.free_prepared_launch(it->second.pl);
        }
        ActiveIdxCache::LaunchEntry ent{};
        ent.pl       = std::move(pl);
        ent.last_use = ++r.active_idx.use_tick;
        it = r.active_idx.launches.insert_or_assign(key, std::move(ent)).first;
    } else {
        it->second.last_use = ++r.active_idx.use_tick;
    }
    return (async_launch && dev.has_async_chain())
               ? dev.launch_prepared_async(it->second.pl, err, it->second.pl.code_hash)
               : dev.launch_prepared_sync(it->second.pl, nullptr, err, it->second.pl.code_hash);
}

inline bool execute_on(Rank& r, dw::RankDriver& d, uint64_t arena, const Inputs& in, dw::CollectiveCb cb,
                       std::string& err) {
    if (!ct::fill_inputs(r.card, d.activation_plan(), arena, in, err,
                         r.step_in_dev_va.empty() ? nullptr : &r.step_in_dev_va)) {
        return false;
    }
    banz::LiveStepBuffers& bufs = d.step_buffers(arena);
    banz::StepOpHooks      saved_hooks{};
    bool                   wrapped_hooks = false;
    struct AsyncIdxArState {
        banz::AsyncFp32ArHandle handle{};
        int32_t                 layer_idx = -1;
        uint32_t                s_act     = 0u;
        bool                    trimmed   = false;
    };
    AsyncIdxArState async_idx{};
    if (active_idx_on() && r.cfg != nullptr && r.cfg->indexer && r.card.dev().is_open()) {
        const ActiveIdxPlanIndex& idx = r.active_idx.index_for(d, arena);
        if (!idx.layers.empty()) {
            int32_t max_pos = -1;
            if (const auto pit = in.find("step.positions"); pit != in.end() && (pit->second.size() % 4u) == 0u) {
                const size_t npos = pit->second.size() / 4u;
                for (size_t j = 0; j < npos; ++j) {
                    int32_t pv = -1;
                    std::memcpy(&pv, pit->second.data() + j * 4u, 4u);
                    if (pv > max_pos) max_pos = pv;
                }
            }
            const bool has_roce_bf16 = r.roce != nullptr && r.roce->has_deterministic_reduce_hook();
            static const bool async_idx_ar_enabled = []() noexcept {
                const char* v = std::getenv("BANZ_DSV41_ASYNC_IDX_AR");
                return v == nullptr || v[0] != '0';
            }();
            static const size_t async_idx_min_bytes = []() noexcept -> size_t {
                size_t base = 4096u;
                if (const char* v = std::getenv("BANZ_DSV41_ASYNC_IDX_MIN_BYTES"); v != nullptr && v[0] != '\0') {
                    char* end = nullptr;
                    const unsigned long long n = std::strtoull(v, &end, 10);
                    if (end != v && *end == '\0' && n >= 1024ull) base = static_cast<size_t>(n);
                }
                return base;
            }();
            static const bool roce_bf16_enabled = []() noexcept {
                const char* v = std::getenv("BANZ_DSV41_ROCE_BF16");
                return v == nullptr || v[0] != '0';
            }();
            const bool can_async_idx = async_idx_ar_enabled && roce_bf16_enabled && r.roce != nullptr &&
                                       r.cfg->world > 1u &&
                                       r.roce->active_backend() == banz::RoceBackendKind::DirectHblRoce &&
                                       has_roce_bf16;
            std::array<uint8_t, 128> split_idx_layers{};
            {
                std::array<uint8_t, 128> seen_score{};
                std::array<uint8_t, 128> seen_qb_after{};
                for (const banz::OpDispatchRecord& op : d.trace().ops) {
                    if (op.layer_idx < 0 || op.layer_idx >= 128) continue;
                    const size_t lid = static_cast<size_t>(op.layer_idx);
                    if (op.op_name == "idx_score") {
                        seen_score[lid] = 1u;
                    } else if (seen_score[lid] != 0u && op.op_name.rfind("mla_q_b_proj", 0) == 0u) {
                        seen_qb_after[lid] = 1u;
                    } else if (seen_qb_after[lid] != 0u && op.op_name == "idx_allreduce") {
                        split_idx_layers[lid] = 1u;
                    }
                }
            }
            const uint64_t scratch_cap =
                r.card.dev().scratch_host_ptr() != nullptr ? r.card.dev().scratch_bytes() : 0u;
            std::array<uint32_t, 128> active_slots{};
            std::array<uint8_t, 128>  cand_layers{};
            std::array<uint8_t, 128>  async_idx_kick{};
            bool any_trimmed = false;
            bool any_async_idx = false;
            uint32_t sample_full = 0u, sample_act = 0u;
            for (const auto& [lid, lo] : idx.layers) {
                if (lid < 0 || static_cast<size_t>(lid) >= active_slots.size()) continue;
                const uint32_t C = max_pos < 0 ? 0u : static_cast<uint32_t>(max_pos + 1) / lo.ratio;
                const uint32_t nb = (C + 7u) / 8u;
                const uint32_t need_n = lo.use_cand ? 8u * std::min(nb, lo.cand) : C;
                uint32_t s_act = 128u;
                if (need_n <= 2048u) {
                    while (s_act < need_n && s_act < lo.full_slots) s_act <<= 1u;
                } else {
                    s_act = ((need_n + 511u) / 512u) * 512u;
                }
                s_act = std::min(s_act, lo.full_slots);
                const uint64_t bytes = uint64_t(s_act) * uint64_t(lo.rows) * sizeof(uint16_t);
                if (s_act < lo.full_slots && (has_roce_bf16 || bytes <= scratch_cap)) {
                    active_slots[static_cast<size_t>(lid)] = s_act;
                    cand_layers[static_cast<size_t>(lid)]  = lo.cand_select != nullptr ? 1u : 0u;
                    if (!any_trimmed) {
                        sample_full = lo.full_slots;
                        sample_act  = s_act;
                    }
                    any_trimmed = true;
                }
                if (can_async_idx && split_idx_layers[static_cast<size_t>(lid)] != 0u) {
                    const uint32_t eff_s = active_slots[static_cast<size_t>(lid)] > 0u
                                               ? active_slots[static_cast<size_t>(lid)]
                                               : lo.full_slots;
                    const uint64_t eff_bytes = uint64_t(eff_s) * uint64_t(lo.rows) * sizeof(uint16_t);
                    if (eff_bytes >= async_idx_min_bytes && lo.scores_va != 0ULL) {
                        async_idx_kick[static_cast<size_t>(lid)] =
                            active_slots[static_cast<size_t>(lid)] > 0u ? 2u : 1u;
                        any_async_idx = true;
                    }
                }
            }
            if (any_trimmed || any_async_idx) {
                if (any_trimmed && r.rank == 0u && !r.active_idx.logged_active) {
                    r.active_idx.logged_active = true;
                    std::fprintf(stderr,
                                 "[INFO] dsv41 active_idx: trimming indexer scores (max_pos=%d, e.g. %u -> %u slots, "
                                 "BANZ_DSV41_ACTIVE_IDX_SLOTS=1)\n",
                                 max_pos, sample_full, sample_act);
                }
                saved_hooks   = bufs.op_hooks;
                wrapped_hooks = true;
                const auto* tpc_cb = &bufs.tpc_params_cb;
                auto orig_skip  = saved_hooks.skip;
                auto orig_sync  = saved_hooks.sync_after;
                auto orig_async = saved_hooks.async_after;
                auto orig_after = saved_hooks.after;
                AsyncIdxArState* aidx_ptr = &async_idx;
                bufs.op_hooks.skip = [orig_skip, active_slots](const banz::OpDispatchRecord& rec) -> bool {
                    if (orig_skip && orig_skip(rec)) return true;
                    if (rec.layer_idx >= 0 && static_cast<size_t>(rec.layer_idx) < active_slots.size() &&
                        active_slots[static_cast<size_t>(rec.layer_idx)] != 0u) {
                        return rec.op_name == "idx_score" || rec.op_name == "idx_cand_select" ||
                               rec.op_name == "idx_select";
                    }
                    return false;
                };
                bufs.op_hooks.sync_after = [orig_sync, active_slots, split_idx_layers, async_idx_kick](
                                               const banz::OpDispatchRecord& rec) -> bool {
                    if (orig_sync && orig_sync(rec)) return true;
                    if (rec.layer_idx >= 0 && static_cast<size_t>(rec.layer_idx) < active_slots.size()) {
                        const size_t lid = static_cast<size_t>(rec.layer_idx);
                        if (active_slots[lid] != 0u && split_idx_layers[lid] != 0u && rec.op_name == "idx_wproj") {
                            return true;
                        }
                        if (async_idx_kick[lid] == 1u && rec.op_name == "idx_score") return true;
                    }
                    return false;
                };
                bufs.op_hooks.async_after = [orig_async, active_slots, cand_layers](
                                                const banz::OpDispatchRecord& rec) -> bool {
                    if (orig_async && orig_async(rec)) return true;
                    if (rec.layer_idx >= 0 && static_cast<size_t>(rec.layer_idx) < active_slots.size()) {
                        const size_t lid = static_cast<size_t>(rec.layer_idx);
                        if (active_slots[lid] != 0u && cand_layers[lid] != 0u && rec.op_name == "idx_cand_emit") {
                            return true;
                        }
                    }
                    return false;
                };
                bufs.op_hooks.after = [&r, &d, arena, tpc_cb, &idx, orig_after, active_slots, cand_layers,
                                       split_idx_layers, async_idx_kick, aidx_ptr](
                                          const banz::OpDispatchRecord& rec, std::string* e) -> bool {
                    if (orig_after && !orig_after(rec, e)) return false;
                    if (rec.layer_idx >= 0 && static_cast<size_t>(rec.layer_idx) < active_slots.size()) {
                        const size_t lid = static_cast<size_t>(rec.layer_idx);
                        if (active_slots[lid] != 0u && cand_layers[lid] != 0u && rec.op_name == "idx_cand_emit") {
                            return launch_active_idx_op(r, d, arena, *tpc_cb, idx.layers.at(rec.layer_idx), 2u,
                                                        active_slots[lid], e, /*async_launch=*/true);
                        }
                        if (active_slots[lid] != 0u && split_idx_layers[lid] != 0u && rec.op_name == "idx_wproj") {
                            const auto& lo = idx.layers.at(rec.layer_idx);
                            const uint32_t s_act = active_slots[lid];
                            const bool score_async = (async_idx_kick[lid] == 0u);
                            if (!launch_active_idx_op(r, d, arena, *tpc_cb, lo, 0u, s_act, e, score_async)) {
                                r.reduce->abort();
                                return false;
                            }
                            if (async_idx_kick[lid] == 2u) {
                                if (aidx_ptr->handle.active) {
                                    r.roce->abort_inflight_bf16_deterministic_rank(aidx_ptr->handle);
                                    if (e) *e = "async idx_allreduce: overlapping inflight handle";
                                    return false;
                                }
                                aidx_ptr->layer_idx = rec.layer_idx;
                                aidx_ptr->s_act     = s_act;
                                aidx_ptr->trimmed   = true;
                                const size_t numel  = size_t(s_act) * size_t(lo.rows);
                                return r.roce->kick_allreduce_device_bf16_deterministic_rank(
                                    r.rank, lo.scores_va, lo.scores_va, numel, kRoceFp32TimeoutMs, &aidx_ptr->handle, e);
                            }
                            return true;
                        }
                        if (async_idx_kick[lid] == 1u && rec.op_name == "idx_score") {
                            const auto& lo = idx.layers.at(rec.layer_idx);
                            if (aidx_ptr->handle.active) {
                                r.roce->abort_inflight_bf16_deterministic_rank(aidx_ptr->handle);
                                if (e) *e = "async idx_allreduce: overlapping inflight handle";
                                return false;
                            }
                            aidx_ptr->layer_idx = rec.layer_idx;
                            aidx_ptr->s_act     = lo.full_slots;
                            aidx_ptr->trimmed   = false;
                            const size_t numel  = size_t(lo.full_slots) * size_t(lo.rows);
                            return r.roce->kick_allreduce_device_bf16_deterministic_rank(
                                r.rank, lo.scores_va, lo.scores_va, numel, kRoceFp32TimeoutMs, &aidx_ptr->handle, e);
                        }
                    }
                    return true;
                };
                dw::CollectiveCb inner_cb = std::move(cb);
                cb = [&r, &d, arena, tpc_cb, &idx, active_slots, split_idx_layers, has_roce_bf16, aidx_ptr,
                      inner_cb = std::move(inner_cb)](const banz::OpDispatchRecord& rec, uint64_t token,
                                                      std::string* e) mutable -> bool {
                    if (rec.op_name == "idx_allreduce" && aidx_ptr->handle.active &&
                        rec.layer_idx == aidx_ptr->layer_idx) {
                        if (!r.roce->finish_allreduce_device_bf16_deterministic_rank(aidx_ptr->handle, e)) {
                            return false;
                        }
                        if (aidx_ptr->trimmed) {
                            const auto& lo = idx.layers.at(rec.layer_idx);
                            const uint32_t next_kind = lo.cand_select != nullptr ? 1u : 2u;
                            if (!launch_active_idx_op(r, d, arena, *tpc_cb, lo, next_kind, aidx_ptr->s_act, e,
                                                      /*async_launch=*/true)) {
                                r.reduce->abort();
                                return false;
                            }
                        }
                        return true;
                    }
                    if (rec.op_name == "idx_allreduce" && rec.layer_idx >= 0 &&
                        static_cast<size_t>(rec.layer_idx) < active_slots.size() &&
                        active_slots[static_cast<size_t>(rec.layer_idx)] != 0u) {
                        const uint32_t s_act = active_slots[static_cast<size_t>(rec.layer_idx)];
                        const auto&    lo    = idx.layers.at(rec.layer_idx);
                        if (split_idx_layers[static_cast<size_t>(rec.layer_idx)] == 0u) {
                            if (!launch_active_idx_op(r, d, arena, *tpc_cb, lo, 0u, s_act, e)) {
                                r.reduce->abort();
                                return false;
                            }
                        }
                        const size_t numel = size_t(s_act) * size_t(lo.rows);
                        const size_t bytes = numel * sizeof(uint16_t);
                        if (has_roce_bf16) {
                            if (!r.roce->allreduce_device_bf16_deterministic_rank(
                                    r.rank, lo.scores_va, lo.scores_va, numel, kRoceFp32TimeoutMs, e)) {
                                return false;
                            }
                        } else {
                            auto& dev = r.card.dev();
                            if (!dev.memcpy_d2h(dev.scratch_dev_va(), lo.scores_va, bytes, nullptr, e)) {
                                r.reduce->abort();
                                return false;
                            }
                            if (!r.reduce->all_reduce(r.rank, dev.scratch_host_ptr(), bytes,
                                                      banz::ReduceDtype::Bf16, e)) {
                                return false;
                            }
                            if (!dev.memcpy_h2d(lo.scores_va, dev.scratch_dev_va(), bytes, nullptr, e)) {
                                r.reduce->abort();
                                return false;
                            }
                        }
                        const uint32_t next_kind = lo.cand_select != nullptr ? 1u : 2u;
                        if (!launch_active_idx_op(r, d, arena, *tpc_cb, lo, next_kind, s_act, e,
                                                  /*async_launch=*/true)) {
                            r.reduce->abort();
                            return false;
                        }
                        return true;
                    }
                    return inner_cb(rec, token, e);
                };
            }
        }
    }
    // Plan mme_attn BEFORE compact_moe so any freshly loaded TPC ELFs bump kernel_epoch
    // before compact_moe calls prepare_chain (otherwise compact_moe sees stale kernel_epoch).
    BucketPlan* active_bp = nullptr;
    for (auto& bkv : r.buckets) {
        if (bkv.second != nullptr && &bkv.second->driver == &d) {
            active_bp = bkv.second.get();
            break;
        }
    }
    bool mme_attn_all_kv = false;
    if (dw::mme_attn_on() && r.cfg != nullptr && r.card.dev().is_open()) {
        if (dw::MmeAttnPlanIndex* ma = r.mme_attn.plan_for(
                r.card.dev(), d, arena, bufs, r.cfg->elfs, r.rank)) {
            if (active_bp != nullptr && ma->layers.size() == active_bp->views.kv.size()) {
                mme_attn_all_kv = true;
            }
            if (!wrapped_hooks) {
                saved_hooks   = bufs.op_hooks;
                wrapped_hooks = true;
            }
            uint32_t ma_active_rows = ma->rows;
            if (const auto pit = in.find("step.positions"); pit != in.end() && (pit->second.size() % 4u) == 0u) {
                const size_t npos = pit->second.size() / 4u;
                size_t last_real = 0u;
                for (size_t j = 0u; j < npos; ++j) {
                    int32_t pv = -1;
                    std::memcpy(&pv, pit->second.data() + j * 4u, 4u);
                    if (pv >= 0) last_real = j + 1u;
                }
                ma_active_rows = static_cast<uint32_t>(std::min<size_t>(last_real, ma->rows));
            }
            r.mme_attn.begin_step();
            if (const auto rit = in.find("step.row_slots"); rit != in.end() && (rit->second.size() % 4u) == 0u) {
                r.mme_attn.set_host_row_slots(
                    reinterpret_cast<const int32_t*>(rit->second.data()),
                    rit->second.size() / sizeof(int32_t));
            }
            std::array<uint8_t, 128> ma_source_mask{};
            if (active_bp != nullptr && active_bp->slab != nullptr) {
                for (size_t i = 0u; i < active_bp->views.kv.size(); ++i) {
                    const auto& sl = active_bp->slab->slice(i);
                    r.mme_attn.set_host_seq_meta(
                        active_bp->views.kv[i].meta_va,
                        reinterpret_cast<const int32_t*>(active_bp->slab->data() + sl.seq_meta_offset),
                        sl.seq_meta_bytes / sizeof(int32_t));
                    const bool is_src = (i < r.list_slice.size() && r.list_slice[i] == i);
                    const int32_t kl = active_bp->views.kv[i].layer;
                    if ((is_src || kl == 0) && kl >= 0 && static_cast<size_t>(kl) < ma_source_mask.size()) {
                        ma_source_mask[static_cast<size_t>(kl)] = 1u;
                    }
                    if (is_src && sl.mask_bytes > 0u) {
                        r.mme_attn.set_host_mask_list(
                            active_bp->views.kv[i].mask_va,
                            reinterpret_cast<const int32_t*>(active_bp->slab->data() + sl.mask_offset),
                            sl.mask_bytes / sizeof(int32_t));
                    }
                }
            } else {
                ma_source_mask.fill(1u);
            }
            const auto lmask   = ma->layer_mask;
            auto orig_skip     = bufs.op_hooks.skip;
            auto orig_sync     = bufs.op_hooks.sync_after;
            auto orig_async    = bufs.op_hooks.async_after;
            auto orig_after    = bufs.op_hooks.after;
            bufs.op_hooks.skip = [orig_skip, lmask](const banz::OpDispatchRecord& rec) -> bool {
                if (orig_skip && orig_skip(rec)) return true;
                return rec.layer_idx >= 0 && static_cast<size_t>(rec.layer_idx) < lmask.size() &&
                       lmask[static_cast<size_t>(rec.layer_idx)] != 0u &&
                       dw::MmeAttnCache::is_sink_attn_op(rec.op_name);
            };
            bufs.op_hooks.sync_after = [orig_sync, lmask, ma_source_mask](const banz::OpDispatchRecord& rec) -> bool {
                if (orig_sync && orig_sync(rec)) return true;
                return rec.layer_idx >= 0 && static_cast<size_t>(rec.layer_idx) < lmask.size() &&
                       lmask[static_cast<size_t>(rec.layer_idx)] != 0u &&
                       ma_source_mask[static_cast<size_t>(rec.layer_idx)] != 0u &&
                       dw::MmeAttnCache::is_q_rope_op(rec.op_name);
            };
            bufs.op_hooks.async_after = [orig_async, lmask, ma_source_mask](const banz::OpDispatchRecord& rec) -> bool {
                if (orig_async && orig_async(rec)) return true;
                return rec.layer_idx >= 0 && static_cast<size_t>(rec.layer_idx) < lmask.size() &&
                       lmask[static_cast<size_t>(rec.layer_idx)] != 0u &&
                       ma_source_mask[static_cast<size_t>(rec.layer_idx)] == 0u &&
                       dw::MmeAttnCache::is_q_rope_op(rec.op_name);
            };
            bufs.op_hooks.after = [&r, ma, lmask, ma_source_mask, ma_active_rows, orig_after](
                                      const banz::OpDispatchRecord& rec, std::string* e) -> bool {
                if (orig_after && !orig_after(rec, e)) return false;
                if (rec.layer_idx >= 0 && static_cast<size_t>(rec.layer_idx) < lmask.size() &&
                    lmask[static_cast<size_t>(rec.layer_idx)] != 0u &&
                    dw::MmeAttnCache::is_q_rope_op(rec.op_name)) {
                    const bool prior_async = (ma_source_mask[static_cast<size_t>(rec.layer_idx)] == 0u);
                    return r.mme_attn.run_layer(r.card.dev(), *ma, rec.layer_idx, ma_active_rows, e, r.reduce, r.rank,
                                                r.cfg->world, prior_async);
                }
                return true;
            };
        }
    }
    if (active_bp != nullptr && active_bp->meta_h2d_deferred) {
        active_bp->meta_h2d_deferred = false;
        if (!mme_attn_all_kv && active_bp->slab != nullptr) {
            // Fallback path when mme_attn did not cover all sink layers: populate ring prefix before H2D.
            if (const auto pit = in.find("step.positions"); pit != in.end() && (pit->second.size() % 4u) == 0u) {
                const size_t nrows = pit->second.size() / 4u;
                const auto*  posp  = reinterpret_cast<const int32_t*>(pit->second.data());
                for (size_t i = 0u; i < active_bp->views.kv.size(); ++i) {
                    const dw::DenseKvVa& kv = active_bp->views.kv[i];
                    const auto&          sl = active_bp->slab->slice(i);
                    const uint32_t       w  = kv.window;
                    if (i < r.list_slice.size() && r.list_slice[i] == i && w > 0u &&
                        sl.mask_bytes >= nrows * size_t(kv.list_width) * 4u) {
                        int32_t* mdst = reinterpret_cast<int32_t*>(active_bp->slab->data() + sl.mask_offset);
                        const bool     w_pow2 = (w & (w - 1u)) == 0u;
                        const uint32_t w_mask = w - 1u;
                        for (size_t j = 0u; j < nrows; ++j) {
                            const int32_t p    = posp[j];
                            int32_t*      mrow = mdst + j * kv.list_width;
                            if (p < 0) {
                                std::memset(mrow, 0xFF, size_t(w) * 4u);
                            } else {
                                const uint32_t oldest =
                                    (w_pow2 ? (static_cast<uint32_t>(p) & w_mask) : (static_cast<uint32_t>(p) % w)) + 1u;
                                for (uint32_t k = 0u; k < w; ++k) {
                                    uint32_t s = oldest + k;
                                    if (s >= w) s -= w;
                                    mrow[k] = static_cast<int32_t>(s) > p ? -1 : static_cast<int32_t>(s);
                                }
                            }
                        }
                    }
                }
            }
            const bool flush_ok = (active_bp->slab_dev_va != 0ULL)
                                      ? r.card.dev().memcpy_h2d(active_bp->meta_va, active_bp->slab_dev_va,
                                                                active_bp->slab->size(), nullptr, &err)
                                      : r.card.put(active_bp->meta_va, active_bp->slab->data(),
                                                   active_bp->slab->size(), err);
            if (!flush_ok) return false;
        }
    }
    if (dw::compact_moe_mme_on() && r.cfg != nullptr && r.card.dev().is_open()) {
        if (dw::CompactMoePlanIndex* cmp = r.compact_moe.plan_for(
                r.card.dev(), d, arena, bufs, r.cfg->elfs, r.rank, r.cfg->world)) {
            if (!wrapped_hooks) {
                saved_hooks   = bufs.op_hooks;
                wrapped_hooks = true;
            }
            uint32_t active_rows = cmp->rows;
            if (const auto pit = in.find("step.positions"); pit != in.end() && (pit->second.size() % 4u) == 0u) {
                const size_t npos = pit->second.size() / 4u;
                size_t last_real = 0u;
                for (size_t j = 0u; j < npos; ++j) {
                    int32_t pv = -1;
                    std::memcpy(&pv, pit->second.data() + j * 4u, 4u);
                    if (pv >= 0) last_real = j + 1u;
                }
                active_rows = static_cast<uint32_t>(std::min<size_t>(last_real, cmp->rows));
            }
            const auto lmask   = cmp->layer_mask;
            auto orig_skip     = bufs.op_hooks.skip;
            auto orig_sync     = bufs.op_hooks.sync_after;
            auto orig_after    = bufs.op_hooks.after;
            bufs.op_hooks.skip = [orig_skip, lmask](const banz::OpDispatchRecord& rec) -> bool {
                if (orig_skip && orig_skip(rec)) return true;
                if (rec.layer_idx >= 0 && static_cast<size_t>(rec.layer_idx) < lmask.size() &&
                    lmask[static_cast<size_t>(rec.layer_idx)] != 0u) {
                    return dw::CompactMoeCache::is_routed_skip_op(rec.op_name);
                }
                return false;
            };
            bufs.op_hooks.sync_after = [orig_sync, lmask](const banz::OpDispatchRecord& rec) -> bool {
                if (orig_sync && orig_sync(rec)) return true;
                return rec.layer_idx >= 0 && static_cast<size_t>(rec.layer_idx) < lmask.size() &&
                       lmask[static_cast<size_t>(rec.layer_idx)] != 0u && rec.op_name == "moe_route";
            };
            bufs.op_hooks.after = [&r, &d, cmp, lmask, active_rows, orig_after](const banz::OpDispatchRecord& rec,
                                                                                std::string* e) -> bool {
                if (orig_after && !orig_after(rec, e)) return false;
                if (rec.layer_idx >= 0 && static_cast<size_t>(rec.layer_idx) < lmask.size() &&
                    lmask[static_cast<size_t>(rec.layer_idx)] != 0u && rec.op_name == "moe_route") {
                    return r.compact_moe.run_layer(r.card.dev(), d, *cmp, rec.layer_idx, r.rank, r.cfg->world,
                                                   active_rows, e);
                }
                return true;
            };
        }
    }
    // Overlapped FP32 Direct-RoCE ffn_allreduce: kick moe_y RDMA immediately after moe_combine
    // so NIC transfers overlap with dsv4_shared_up -> moe_shared_act -> dsv4_shared_down on compute0.
    struct AsyncFfnArState {
        banz::AsyncFp32ArHandle handle{};
        int32_t                 layer_idx = -1;
    };
    AsyncFfnArState async_ar{};
    static const bool async_ffn_ar_enabled = []() noexcept {
        const char* v = std::getenv("BANZ_DSV41_ASYNC_FFN_AR");
        return v == nullptr || v[0] != '0';
    }();
    if (async_ffn_ar_enabled && roce_fp32_on() && r.roce != nullptr && r.cfg != nullptr &&
        r.cfg->world > 1u && r.roce->active_backend() == banz::RoceBackendKind::DirectHblRoce &&
        r.roce->has_deterministic_reduce_fp32_hook()) {
        static const size_t async_min_bytes = []() noexcept -> size_t {
            const char* v = std::getenv("BANZ_DSV41_ASYNC_FFN_AR_MIN_BYTES");
            if (v == nullptr || v[0] == '\0') return 131072u;
            char* end = nullptr;
            const unsigned long long n = std::strtoull(v, &end, 10);
            return (end != v && *end == '\0') ? static_cast<size_t>(n) : 131072u;
        }();
        static const size_t roce_min_bytes = []() noexcept -> size_t {
            const char* v = std::getenv("BANZ_DSV41_ROCE_MIN_BYTES");
            if (v == nullptr || v[0] == '\0') return 0u;
            char* end = nullptr;
            const unsigned long long n = std::strtoull(v, &end, 10);
            return (end != v && *end == '\0') ? static_cast<size_t>(n) : 0u;
        }();
        const size_t min_bytes = std::max(async_min_bytes, roce_min_bytes);
        const uint64_t ffn_ar_key = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(&d)) ^ arena;
        auto it = r.async_ffn_ar_plans.find(ffn_ar_key);
        if (it == r.async_ffn_ar_plans.end()) {
            AsyncFfnArPlan ap{};
            std::array<uint8_t, 128> seen_combine{};
            const auto& plan = d.activation_plan();
            for (const banz::OpDispatchRecord& op : d.trace().ops) {
                if (op.layer_idx < 0 || op.layer_idx >= 128) continue;
                const size_t lid = static_cast<size_t>(op.layer_idx);
                if (op.op_name == "moe_combine") {
                    seen_combine[lid] = 1u;
                } else if (op.op_name == "ffn_allreduce" && seen_combine[lid] != 0u) {
                    const act::PlannedBuffer* x = dw::collective_x(plan, op);
                    if (x != nullptr && x->dtype == ge::kTpcDtFp32 && x->bytes >= min_bytes &&
                        x->bytes > 0u && (x->bytes % sizeof(float)) == 0u) {
                        ap.va[lid]    = arena + x->offset;
                        ap.count[lid] = x->bytes / sizeof(float);
                        ap.has_any    = true;
                    }
                }
            }
            it = r.async_ffn_ar_plans.emplace(ffn_ar_key, std::move(ap)).first;
        }
        const AsyncFfnArPlan& ap = it->second;
        if (ap.has_any) {
            if (!wrapped_hooks) {
                saved_hooks   = bufs.op_hooks;
                wrapped_hooks = true;
            }
            auto orig_sync  = bufs.op_hooks.sync_after;
            auto orig_after = bufs.op_hooks.after;
            const AsyncFfnArPlan* ap_ptr = &ap;
            AsyncFfnArState* ar_ptr      = &async_ar;
            bufs.op_hooks.sync_after = [orig_sync, ap_ptr](const banz::OpDispatchRecord& rec) -> bool {
                if (orig_sync && orig_sync(rec)) return true;
                return rec.layer_idx >= 0 && rec.layer_idx < 128 &&
                       rec.op_name == "moe_combine" &&
                       ap_ptr->va[static_cast<size_t>(rec.layer_idx)] != 0ULL;
            };
            bufs.op_hooks.after = [&r, orig_after, ap_ptr, ar_ptr](const banz::OpDispatchRecord& rec,
                                                                   std::string* e) -> bool {
                if (orig_after && !orig_after(rec, e)) return false;
                if (rec.layer_idx >= 0 && rec.layer_idx < 128 && rec.op_name == "moe_combine") {
                    const size_t lid = static_cast<size_t>(rec.layer_idx);
                    const uint64_t va = ap_ptr->va[lid];
                    if (va != 0ULL) {
                        if (ar_ptr->handle.active) {
                            r.roce->abort_inflight_fp32_deterministic_rank(ar_ptr->handle);
                            if (e) *e = "async ffn_allreduce: overlapping inflight handle";
                            return false;
                        }
                        ar_ptr->layer_idx = rec.layer_idx;
                        return r.roce->kick_allreduce_device_fp32_deterministic_rank(
                            r.rank, va, va, ap_ptr->count[lid], kRoceFp32TimeoutMs, &ar_ptr->handle, e);
                    }
                }
                return true;
            };
            auto inner_cb = std::move(cb);
            cb = [&r, inner_cb = std::move(inner_cb), ap_ptr, ar_ptr](
                     const banz::OpDispatchRecord& rec, uint64_t token, std::string* e) mutable -> bool {
                if (ar_ptr->handle.active && rec.op_name == "ffn_allreduce" &&
                    rec.layer_idx == ar_ptr->layer_idx) {
                    const size_t lid = static_cast<size_t>(rec.layer_idx);
                    if (ap_ptr->va[lid] == ar_ptr->handle.src_va &&
                        ap_ptr->count[lid] == ar_ptr->handle.count) {
                        return r.roce->finish_allreduce_device_fp32_deterministic_rank(ar_ptr->handle, e);
                    }
                    r.roce->abort_inflight_fp32_deterministic_rank(ar_ptr->handle);
                    if (e) *e = "async ffn_allreduce: VA/count mismatch at finish";
                    return false;
                }
                return inner_cb(rec, token, e);
            };
        }
    }
    if (r.deferred_l14_hook) {
        if (!wrapped_hooks) {
            saved_hooks   = bufs.op_hooks;
            wrapped_hooks = true;
        }
        auto orig_sync  = bufs.op_hooks.sync_after;
        auto orig_after = bufs.op_hooks.after;
        auto l14_fn     = std::move(r.deferred_l14_hook);
        r.deferred_l14_hook = nullptr;
        bufs.op_hooks.sync_after = [orig_sync](const banz::OpDispatchRecord& rec) -> bool {
            if (orig_sync && orig_sync(rec)) return true;
            return rec.layer_idx == 13 && rec.op_name == "ffn_allreduce";
        };
        bufs.op_hooks.after = [orig_after, arena, l14_fn = std::move(l14_fn)](const banz::OpDispatchRecord& rec,
                                                                               std::string* e) -> bool {
            if (orig_after && !orig_after(rec, e)) return false;
            if (rec.layer_idx == 13 && rec.op_name == "ffn_allreduce") {
                return l14_fn(arena, e);
            }
            return true;
        };
    }
    bufs.collective_cb          = std::move(cb);
    d.executor().set_card(&r.card.dev());
    banz::LiveStepStatus st;
    d.executor().execute_live_step_status(d.request(), bufs, &st);
    d.executor().set_card(nullptr);
    bufs.collective_cb = nullptr;  // the kept buffers hold no step's collective between steps
    if (wrapped_hooks) bufs.op_hooks = std::move(saved_hooks);
    if (!st.ok) {
        if (async_idx.handle.active && r.roce != nullptr) {
            r.roce->abort_inflight_bf16_deterministic_rank(async_idx.handle);
        }
        if (async_ar.handle.active && r.roce != nullptr) {
            r.roce->abort_inflight_fp32_deterministic_rank(async_ar.handle);
        }
        r.reduce->abort();
        return (err = "live step: " + (st.error.empty() ? std::string("refused") : st.error), false);
    }
    if (async_idx.handle.active && r.roce != nullptr) {
        r.roce->abort_inflight_bf16_deterministic_rank(async_idx.handle);
        r.reduce->abort();
        return (err = "live step: async idx_allreduce handle was never finished", false);
    }
    if (async_ar.handle.active && r.roce != nullptr) {
        r.roce->abort_inflight_fp32_deterministic_rank(async_ar.handle);
        r.reduce->abort();
        return (err = "live step: async ffn_allreduce handle was never finished", false);
    }
    return true;
}

// One live step of the rank's one row plan (execute_on).
inline bool execute(Rank& r, const Inputs& in, dw::CollectiveCb cb, std::string& err) {
    return execute_on(r, r.driver, r.arena, in, std::move(cb), err);
}

// The rank's FP32 logits shard of the last step (vocab ids rank x shard size up).
inline bool read_logits(Rank& r, std::vector<float>& logits, std::string& err) {
    Bytes raw;
    if (!ct::read_buffer(r.card, r.driver.activation_plan(), r.arena, "step.logits", raw, err)) return false;
    logits.resize(raw.size() / 4u);
    std::memcpy(logits.data(), raw.data(), logits.size() * 4u);
    return true;
}

// ---- Batched steps of several rows (step_batch) ----

// Several rows in one launch only under BANZ_DSV41_BATCH_STEP=1; otherwise every row steps alone (step_slot).
inline bool batch_step_on() {
    const char* v = std::getenv("BANZ_DSV41_BATCH_STEP");
    return v != nullptr && std::strcmp(v, "1") == 0;
}

// The padded row bucket of one launch of `n` rows: the smallest of banz::kPaddedRowBuckets holding both `n` and the
// scheduler's `padded`; 0 when none does up to `cap` (the rank's max_bucket, a padded row bucket).
// Optional BANZ_DSV41_BUCKETS (e.g. "1,8,32") restricts active buckets to a sorted subset of kPaddedRowBuckets
// so every cached bucket fits simultaneously in hbm_shared with zero SCAL evictions.
inline const std::vector<uint32_t>& allowed_buckets() {
    static const std::vector<uint32_t> vals = []() {
        std::vector<uint32_t> out;
        const char* raw = std::getenv("BANZ_DSV41_BUCKETS");
        if (raw != nullptr && raw[0] != '\0') {
            const char* cur = raw;
            while (*cur != '\0') {
                char* end = nullptr;
                const unsigned long v = std::strtoul(cur, &end, 10);
                if (end != cur && v > 0ul) {
                    const uint32_t u = static_cast<uint32_t>(v);
                    for (uint32_t kb : banz::kPaddedRowBuckets) {
                        if (kb == u) { out.push_back(u); break; }
                    }
                }
                if (end == cur) { ++cur; continue; }
                cur = (*end == ',') ? (end + 1) : end;
            }
            std::sort(out.begin(), out.end());
            out.erase(std::unique(out.begin(), out.end()), out.end());
        }
        return out;
    }();
    return vals;
}

inline uint32_t bucket_for(size_t n, uint32_t padded, uint32_t cap = banz::kPaddedRowBuckets.back()) {
    const size_t want = std::max<size_t>(n, padded);
    const uint32_t hi = std::min(cap, banz::kPaddedRowBuckets.back());
    if (want == 0u || want > hi) return 0u;
    const auto& allowed = allowed_buckets();
    if (!allowed.empty()) {
        for (uint32_t b : allowed) {
            if (b >= want && b <= hi) return b;
        }
        return 0u;
    }
    return banz::padded_row_bucket(static_cast<uint32_t>(want));
}

// How many rows of one slot a launch may hold (a prefill chunk; one row always may):
//   chunk      BANZ_DSV41_PREFILL_CHUNK (Rank::chunk), at most the largest padded row bucket;
//   tail_room  banz_dsv41_csa_pool_f32 reads a group member from its slot's tail ring unless the launch holds it and
//              must not write a tail row it also reads, so a slot's rows run at most S - ratio + 1 positions past an
//              unaligned start (the tightest of the rank's compressor tails);
//   ring       mla_dsa_attn_decode_sink_bf16 reads window keys from the slot's ring (row p mod ring) after
//              banz_dsv41_kv_write_bf16 (mode 0) landed every launch row: rows that never reach position `ring` wrap
//              nothing, and a chunk wrapping it overwrites no key an earlier row reads while it holds at most
//              ring_room = ring - window + 1 rows (the tightest sink layer's);
//   launch     the rows of one launch at most, every slot's together: the rank's largest row bucket (max_bucket),
//              which also bounds the chunk.
// banz_dsv41_idx_score_bf16 bounds every row's candidate reads by its own causal reach (Wave 7: an invalid offset of
// the last rounded group reads offset 0 of that group), so the card indexer needs no limit of its own.
struct ChunkLimits {
    uint32_t chunk     = 1u;
    uint32_t tail_room = 1u;
    uint32_t ring      = kWindow;
    uint32_t ring_room = 1u;
    uint32_t launch    = kPrefillChunk;
};

inline ChunkLimits chunk_limits(const dw::StepViews& v, uint32_t chunk, uint32_t launch = kMaxPrefillChunk) {
    ChunkLimits l;
    l.launch    = bucket_at_most(std::clamp(launch, 1u, kMaxPrefillChunk));
    l.chunk     = std::clamp(chunk, 1u, l.launch);
    l.tail_room = l.chunk;
    for (const dw::CompressorTailsVa& t : v.tails) {
        if (t.ratio > 0u && t.ring >= t.ratio) l.tail_room = std::min(l.tail_room, t.ring - t.ratio + 1u);
    }
    l.ring      = v.kv.empty() ? kWindow : std::numeric_limits<uint32_t>::max();
    l.ring_room = l.ring == kWindow ? 1u : l.chunk;
    for (const dw::DenseKvVa& kv : v.kv) {
        l.ring      = std::min(l.ring, kv.ring);
        l.ring_room = std::min(l.ring_room, kv.ring > kv.window ? kv.ring - kv.window + 1u : 1u);
    }
    l.tail_room = std::max(1u, l.tail_room);
    return l;
}

// The rows of one slot's next launch from position `first` with `remaining` rows left: at most the chunk and the tail
// room, and at most the ring room once the rows reach position `ring` (rows wholly below it wrap nothing).
inline size_t piece_rows(const ChunkLimits& l, int32_t first, size_t remaining) {
    const size_t  n     = std::min<size_t>({remaining, l.chunk, l.tail_room});
    const int64_t below = int64_t(l.ring) - int64_t(first);
    const size_t  wraps = std::max<size_t>(l.ring_room, below > 0 ? size_t(below) : 0u);
    return std::max<size_t>(1u, std::min(n, wraps));
}

// Why one slot's rows `at` (launch order) may not run batched; empty when they may. Several rows are prefill chunks,
// exact only at consecutive positions in launch order (banz_dsv41_csa_pool_f32 and banz_dsv41_kv_write_bf16 pair
// launch rows by position); launches cuts them into pieces within ChunkLimits.
inline std::string chunk_refusal(const BatchRow* rows, const std::vector<size_t>& at) {
    for (size_t k = 1; k < at.size(); ++k) {
        if (rows[at[k]].position != rows[at[k - 1u]].position + 1) {
            return "rows at non consecutive positions (banz_dsv41_csa_pool_f32 and banz_dsv41_kv_write_bf16 pair "
                   "launch rows by position)";
        }
    }
    return {};
}

// Every row on a chat slot below `slots` at a position from 0 below `positions` (the KV room); false naming the first
// that is not.
inline bool check_rows(const BatchRow* rows, size_t n, uint32_t slots, uint32_t positions, std::string& err) {
    for (size_t i = 0; i < n; ++i) {
        const BatchRow& w = rows[i];
        if (w.slot_id >= slots || w.position < 0 || uint32_t(w.position) >= positions) {
            return (err = "batched row " + std::to_string(i) + ": slot " + std::to_string(w.slot_id) + " of " +
                          std::to_string(slots) + ", position " + std::to_string(w.position) + " of " +
                          std::to_string(positions),
                    false);
        }
    }
    return true;
}

// A batched step's rows by exactness: `batched` (each slot's rows together in their order, slots in order of first
// appearance) for every slot whose rows may run batched (chunk_refusal), `serial` the rest in their order, `why` the
// first refusal.
struct BatchSplit {
    std::vector<size_t> batched, serial;
    std::string         why;
};

inline BatchSplit split_rows(const BatchRow* rows, size_t n, uint32_t slots) {
    std::vector<std::vector<size_t>> by_slot(slots);
    std::vector<uint32_t>            order;
    for (size_t i = 0; i < n; ++i) {
        if (rows[i].slot_id >= slots) continue;  // check_rows refuses these first
        if (by_slot[rows[i].slot_id].empty()) order.push_back(rows[i].slot_id);
        by_slot[rows[i].slot_id].push_back(i);
    }
    BatchSplit out;
    for (const uint32_t slot : order) {
        const std::string    why = chunk_refusal(rows, by_slot[slot]);
        std::vector<size_t>& to  = why.empty() ? out.batched : out.serial;
        to.insert(to.end(), by_slot[slot].begin(), by_slot[slot].end());
        if (!why.empty() && out.why.empty()) out.why = "slot " + std::to_string(slot) + ": " + why;
    }
    std::sort(out.serial.begin(), out.serial.end());
    return out;
}

// One launch: rows `at` (launch order) in a padded row bucket of `bucket` launch rows (1: the one row step).
struct Launch {
    std::vector<size_t> at;
    uint32_t            bucket = 0u;
};

// A slot's consecutive rows of one launch: batched[begin .. end).
struct Piece {
    size_t   begin = 0u, end = 0u;
    uint32_t slot  = 0u;
};

// `batched` (split_rows: each slot's rows together) cut into pieces of at most piece_rows rows, in order.
inline std::vector<Piece> pieces(const BatchRow* rows, const std::vector<size_t>& batched, const ChunkLimits& l) {
    std::vector<Piece> out;
    for (size_t k = 0; k < batched.size();) {
        const uint32_t slot = rows[batched[k]].slot_id;
        size_t         end  = k + 1u;
        while (end < batched.size() && rows[batched[end]].slot_id == slot) ++end;
        for (size_t at = k; at < end;) {
            const size_t n = piece_rows(l, rows[batched[at]].position, end - at);
            out.push_back({at, at + n, slot});
            at += n;
        }
        k = end;
    }
    return out;
}

// `batched` in launches of at most l.launch rows (the rank's largest bucket): each piece joins the first launch with
// room after its slot's previous piece (one piece a slot a launch, a slot's pieces in order); the first launch pads to
// the scheduler's `padded` (at most l.launch) when it holds its rows.
inline std::vector<Launch> launches(const BatchRow* rows, const std::vector<size_t>& batched, uint32_t padded,
                                    const ChunkLimits& l) {
    const uint32_t                       cap = l.launch;
    std::vector<Launch>                  out;
    std::unordered_map<uint32_t, size_t> next;  // a slot's first launch its next piece may join
    for (const Piece& p : pieces(rows, batched, l)) {
        const auto it = next.find(p.slot);
        size_t     li = it == next.end() ? 0u : it->second;
        while (li < out.size() && out[li].at.size() + (p.end - p.begin) > cap) ++li;
        if (li == out.size()) out.emplace_back();
        std::vector<size_t>& at = out[li].at;
        at.insert(at.end(), batched.begin() + std::ptrdiff_t(p.begin), batched.begin() + std::ptrdiff_t(p.end));
        next[p.slot] = li + 1u;
    }
    for (size_t i = 0; i < out.size(); ++i) {
        out[i].bucket = bucket_for(out[i].at.size(), i == 0u ? std::min(padded, cap) : 0u, cap);
    }
    return out;
}

// Each launch row's chat slot (-1 for a padding row) or position (-1 for a padding row).
inline std::vector<int32_t> launch_slots(const BatchRow* rows, const Launch& l) {
    std::vector<int32_t> s(l.bucket, -1);
    for (size_t j = 0; j < l.at.size() && j < s.size(); ++j) s[j] = static_cast<int32_t>(rows[l.at[j]].slot_id);
    return s;
}

inline std::vector<int32_t> launch_positions(const BatchRow* rows, const Launch& l) {
    std::vector<int32_t> p(l.bucket, -1);
    for (size_t j = 0; j < l.at.size() && j < p.size(); ++j) p[j] = rows[l.at[j]].position;
    return p;
}

// A new zeroed device buffer of `bytes` bytes; 0 on failure.
using TakeFn = std::function<uint64_t(uint64_t bytes)>;

// The bucket's sink layer views of `rows` launch rows: the rank's (b.views on entry) with their own read and write
// tables, and their seq_meta and lists in one slab (`lists`: the slab part each layer's list reads, list_slices).
inline bool bucket_kv(BucketPlan& b, const std::vector<size_t>& lists, uint32_t rows, const TakeFn& take,
                      std::string& err) {
    if (lists.size() != b.views.kv.size()) return (err = "bucket views: no list slice a sink layer", false);
    std::vector<meta::LayerBytes> parts;
    for (size_t i = 0; i < lists.size(); ++i) {
        const size_t list = lists[i] == i ? size_t(b.views.kv[i].list_width) * 4u * rows : 0u;
        parts.push_back({b.views.kv[i].layer, kSeqMetaBytes * rows, list});
    }
    b.slab    = std::make_unique<meta::MetaSlab>(std::span<const meta::LayerBytes>(parts));
    for (size_t i = 0; i < lists.size(); ++i) {
        const auto& sl = b.slab->slice(i);
        if (sl.mask_bytes > 0u) std::memset(b.slab->data() + sl.mask_offset, 0xFF, sl.mask_bytes);
    }
    b.meta_va = take(b.slab->size());
    for (size_t i = 0; i < lists.size() && b.meta_va != 0u; ++i) {
        dw::DenseKvVa& kv = b.views.kv[i];
        kv.table_rows     = rows;
        uint64_t shared_blk = 0u;
        if (kv.read_split && kv.list_width > 0u && kv.read_ratio > 0u) {
            for (size_t j = 0; j < i; ++j) {
                const dw::DenseKvVa& prev = b.views.kv[j];
                if (prev.read_split && prev.list_width > 0u && prev.kv_source == kv.kv_source &&
                    prev.read_ratio == kv.read_ratio && prev.read_blocks == kv.read_blocks && prev.slots == kv.slots) {
                    shared_blk = prev.block_va;
                    break;
                }
            }
        }
        kv.block_va       = shared_blk != 0u ? shared_blk : take(uint64_t(kv.read_blocks) * 4u * rows);
        const bool share_wt = kv.write_blocks > 0u && kv.read_split && kv.list_width > 0u &&
                              kv.write_blocks == kv.read_blocks && kv.kv_source == kv.layer && kv.read_ratio == kv.ratio;
        kv.table_va       = kv.write_blocks == 0u ? 0u : (share_wt ? kv.block_va : take(uint64_t(kv.write_blocks) * 4u * rows));
        kv.meta_va        = b.meta_va + b.slab->slice(i).seq_meta_offset;
        kv.mask_va        = b.meta_va + b.slab->slice(lists[i]).mask_offset;
        if (kv.block_va == 0u || (kv.write_blocks > 0u && kv.table_va == 0u)) {
            return (err = "bucket tables of layer " + std::to_string(kv.layer) + ": " + err, false);
        }
    }
    return b.meta_va != 0u || (err = "bucket seq_meta and list slab: " + err, false);
}

// The bucket table of index source i's key source (an earlier owned key pool), 0 when none.
inline uint64_t source_table(const std::vector<dw::IndexerVa>& xs, size_t i) {
    for (size_t j = 0; j < i; ++j) {
        if (xs[j].layer == xs[i].key_source) return xs[j].table_va;
    }
    return 0u;
}

// The bucket's indexer views of `rows` launch rows: its own candidates and owned key pools' tables (readers share
// their source's), each list the bucket's own (its sink layer's), the rank's key pools.
inline bool bucket_indexer(BucketPlan& b, uint32_t rows, const TakeFn& take, std::string& err) {
    uint64_t cand = 0u;
    for (size_t i = 0; i < b.views.indexer.size(); ++i) {
        dw::IndexerVa& x = b.views.indexer[i];
        if (cand == 0u) cand = take(uint64_t(x.cand) * 4u * rows);
        x.table_rows = rows;
        x.cand_va    = cand;
        for (const dw::DenseKvVa& kv : b.views.kv) {
            if (kv.layer == x.layer) x.list_va = kv.mask_va;
        }
        x.table_va = x.key_source == x.layer ? take(uint64_t(x.blocks) * 4u * rows) : source_table(b.views.indexer, i);
        if (cand == 0u || x.table_va == 0u) {
            return (err = "bucket indexer views of layer " + std::to_string(x.layer) + ": " + err, false);
        }
    }
    return true;
}

// The views of a bucket of `rows` launch rows from the rank's one row views `one` (paged for its slots).
inline bool bucket_views(const dw::StepViews& one, const std::vector<size_t>& lists, uint32_t rows,
                         const TakeFn& take, BucketPlan& b, std::string& err) {
    if (rows == 0u) return (err = "a bucket of no rows", false);
    b.views = one;
    b.table_slots.clear();
    return bucket_kv(b, lists, rows, take, err) && bucket_indexer(b, rows, take, err);
}

// A new bucket plan of `rows` launch rows on the rank's card: its driver compiled like the rank's, the rank's kernels,
// its views, the step planned over the rank's weights, MME templates, the serving fast path, then its arena.
inline std::unique_ptr<BucketPlan> make_bucket(Rank& r, uint32_t rows, std::string& err) {
    const std::optional<ge::SramWindow> win = r.card.dev().query_sram_window();
    if (!win.has_value() || !win->valid()) return (err = "the card reports no SRAM window", nullptr);
    const dw::DriverOptions o    = options(r, *win, rows);
    auto                    b    = std::make_unique<BucketPlan>();
    const TakeFn take = [&r, &err](uint64_t bytes) { return ct::put_new(r.card, Bytes(size_t(bytes), 0u), err); };
    const bool   ok   = b->driver.compile(o, &err) && b->driver.share_kernels(r.driver, &err) &&
                    bucket_views(r.views, r.list_slice, rows, take, *b, err) &&
                    b->driver.plan(r.addrs, dw::external_views(b->views), &err) && b->driver.cache_mme(&err) &&
                    b->driver.enable_fast_path(dw::fast_path_from_env(ct::host_copy(r.card)), &err);
    if (!ok) return (err = std::to_string(rows) + " row bucket: " + err, nullptr);
    const uint64_t need_arena = b->driver.activation_plan().arena_bytes;
    static const bool share_arena_on = []() noexcept {
        const char* v = std::getenv("BANZ_DSV41_SHARED_BUCKET_ARENA");
        return v == nullptr || v[0] != '0';
    }();
    if (share_arena_on && r.shared_bucket_arena != 0u && need_arena <= r.shared_bucket_arena_size) {
        b->arena = r.shared_bucket_arena;
    } else {
        b->arena = r.card.alloc(need_arena, err);
        if (b->arena == 0u) return (err = std::to_string(rows) + " row bucket arena: " + err, nullptr);
        if (share_arena_on && need_arena > r.shared_bucket_arena_size) {
            r.shared_bucket_arena      = b->arena;
            r.shared_bucket_arena_size = need_arena;
        }
    }
    if (b->slab != nullptr && b->slab->mapped_size() > 0u) {
        std::string merr;
        b->slab_dev_va = r.card.dev().map_host(b->slab->data(), b->slab->mapped_size(), &merr);
    }
    const bool compact = o.kernel_mode == dw::KernelMode::Rgemv;
    std::printf("[INFO] rank %u planned the %u row bucket: %zu records, arena %llu B%s\n", r.rank, rows,
                b->driver.trace().ops.size(), static_cast<unsigned long long>(b->driver.activation_plan().arena_bytes),
                r.kernels != Kernels::Hybrid ? "" : compact ? ", rgemv experts" : ", unpack_sram experts");
    return b;
}

// The rank's plan of padded row bucket `rows`, made on first use; nullptr with the reason on failure (a bucket past
// the rank's max_bucket is refused, naming BANZ_DSV41_MAX_BATCH_BUCKET).
inline BucketPlan* bucket_of(Rank& r, uint32_t rows, std::string& err) {
    const auto it = r.buckets.find(rows);
    if (it != r.buckets.end()) return it->second.get();
    if (rows > r.max_bucket) {
        return (err = "a " + std::to_string(rows) + " row bucket is past BANZ_DSV41_MAX_BATCH_BUCKET's " +
                      std::to_string(r.max_bucket) + " rows",
                nullptr);
    }
    std::unique_ptr<BucketPlan> b = make_bucket(r, rows, err);
    return b == nullptr ? nullptr : (r.buckets[rows] = std::move(b)).get();
}

// The rows of the largest launch a rank planned for `max_rows` decode rows runs: a prefill chunk of `chunk` rows fills
// a launch of its own, so the larger of the two.
inline uint32_t launch_rows_max(uint32_t max_rows, uint32_t chunk) {
    return std::max({max_rows, chunk, 1u});
}

// The largest bucket plan_buckets plans for `max_rows` decode rows: the one holding launch_rows_max, at most
// `max_bucket` (more decode rows than it run in several launches).
inline uint32_t top_bucket(uint32_t max_rows, uint32_t chunk, uint32_t max_bucket) {
    return bucket_for(std::min(launch_rows_max(max_rows, chunk), max_bucket), 0u, max_bucket);
}

// A session failure on stderr as an [ERROR] line naming the rank, so a runner that exits on it leaves the reason in
// its log.
inline void log_error(const Rank& r, const std::string& what, const std::string& err) {
    std::fprintf(stderr, "[ERROR] rank %u %s: %s\n", r.rank, what.c_str(), err.c_str());
    std::fflush(stderr);
}

// Every padded row bucket above 1 up to top_bucket (decode rows and prefill chunks), planned now: the serving hook
// calls it after setup and before the rank reports its free HBM, so no bucket compiles or takes card memory mid
// request. A failure is logged as an [ERROR] line.
inline bool plan_buckets(Rank& r, uint32_t max_rows, std::string& err) {
    const auto& allowed = allowed_buckets();
    uint32_t top = top_bucket(max_rows, r.chunk, r.max_bucket);
    if (!allowed.empty()) {
        for (const uint32_t ab : allowed) {
            if (ab <= r.max_bucket && ab > top) top = ab;
        }
    }
    bool ok = top > 0u || (err = std::to_string(max_rows) + " rows fit no padded row bucket", false);
    // Plan largest bucket first so smaller buckets alias its transient activation arena (zero concurrent overlap).
    for (auto rit = banz::kPaddedRowBuckets.rbegin(); rit != banz::kPaddedRowBuckets.rend(); ++rit) {
        const uint32_t rows = *rit;
        if (!allowed.empty() && std::find(allowed.begin(), allowed.end(), rows) == allowed.end()) continue;
        if (ok && rows > 1u && rows <= top) ok = bucket_of(r, rows, err) != nullptr;
    }
    if (!ok) log_error(r, "row bucket plans up to " + std::to_string(top) + " rows", err);
    return ok;
}

// The bucket's tables pointed at each launch row's slot (dw::batch_slot_tables; padding rows reach no block), written
// only when the launch's slots change.
inline bool point_batch_tables(Rank& r, BucketPlan& b, const std::vector<int32_t>& slots, std::string& err) {
    const size_t nrows = slots.size();
    size_t active_end = 0u;
    for (size_t j = 0; j < nrows; ++j) {
        if (slots[j] >= 0) active_end = j + 1u;
    }
    if (b.table_slots.size() == nrows) {
        bool all_match = true;
        for (size_t j = 0; j < active_end; ++j) {
            if (slots[j] >= 0 && b.table_slots[j] != slots[j]) { all_match = false; break; }
        }
        if (all_match) return true;
    }
    const bool first_init = b.table_slots.empty();
    if (!dw::batch_slot_tables(b.views, r.pool, slots, b.table_bufs, &err)) return false;
    std::vector<int32_t> prev_slots = std::move(b.table_slots);
    b.table_slots.clear();  // a write failing part way leaves no slot pattern that would skip the rewrite
    const size_t copy_rows = (first_init || active_end == 0u) ? nrows : active_end;
    std::vector<ct::Card::PutSlice> slices;
    slices.reserve(b.table_bufs.size());
    for (const dw::TableWrite& w : b.table_bufs) {
        const size_t per_row = nrows > 0u ? (w.values.size() / nrows) : 0u;
        const size_t bytes   = copy_rows * per_row * 4u;
        if (bytes > 0u) slices.push_back(ct::Card::PutSlice{w.va, w.values.data(), bytes});
    }
    if (!r.card.put_batch(slices, err)) return (err = "batch tables: " + err, false);
    if (!first_init && prev_slots.size() == nrows && copy_rows < nrows) {
        for (size_t j = 0; j < copy_rows; ++j) prev_slots[j] = slots[j];
        b.table_slots = std::move(prev_slots);
    } else {
        b.table_slots = slots;
    }
    return true;
}

// One launch row's seq_meta and list of sink layer `kv`: a real row's at its position (kv_meta), a padding row's
// {0, -1, 0, 0} with as many -1 entries as a real row's list.
inline bool row_meta(const dw::DenseKvVa& kv, int32_t p, bool card_topk, std::vector<int32_t>& seq,
                     std::vector<int32_t>& list, std::string& err) {
    if (p >= 0) return kv_meta(kv, p, card_topk, seq, list, err);
    seq = {0, -1, 0, 0};
    list.assign(card_topk && dw::reads_compressed(kv) ? kv.window : kv.list_width, -1);
    return true;
}

// Sink layer `kv`'s seq_meta {4, rows} and list {list_width, rows} over launch rows at `positions` (-1: padding),
// -1 past each row's entries; `host_len` gets the entries the host gives a row (with the card's top-k, its ring part).
inline bool layer_meta(const dw::DenseKvVa& kv, const std::vector<int32_t>& positions, bool card_topk,
                       std::vector<int32_t>& seq, std::vector<int32_t>& list, size_t& host_len, std::string& err,
                       bool need_list = true) {
    seq.assign(positions.size() * 4u, 0);
    if (need_list) list.assign(positions.size() * kv.list_width, -1);
    std::vector<int32_t> s, l;
    for (size_t j = 0; j < positions.size(); ++j) {
        if (!need_list) {
            const int32_t p = positions[j];
            if (p < 0) {
                seq[j * 4u + 1u] = -1;
            } else if (card_topk && dw::reads_compressed(kv)) {
                const uint32_t groups = uint32_t(p + 1) / kv.read_ratio;
                const auto cs = dw::compressed_seq_meta(kv.window, groups, p, std::min(groups, kTopK));
                std::copy(cs.begin(), cs.end(), seq.begin() + std::ptrdiff_t(j * 4u));
            } else {
                const bool ok = row_meta(kv, p, card_topk, s, l, err);
                if (!ok || s.size() != 4u) return false;
                std::copy(s.begin(), s.end(), seq.begin() + std::ptrdiff_t(j * 4u));
            }
            continue;
        }
        const bool ok = row_meta(kv, positions[j], card_topk, s, l, err);
        if (!ok || s.size() != 4u || l.size() > kv.list_width) {
            const std::string why = ok ? "seq_meta or list off its shape" : err;
            return (err = "layer " + std::to_string(kv.layer) + ", launch row " + std::to_string(j) + ": " + why, false);
        }
        std::copy(s.begin(), s.end(), seq.begin() + std::ptrdiff_t(j * 4u));
        std::copy(l.begin(), l.end(), list.begin() + std::ptrdiff_t(j * kv.list_width));
        host_len = l.size();
    }
    return true;
}

// The copies of a {width, rows} list the host makes: {first entry, entries} of each launch row's first `host_len`
// entries (the card's top-k writes the rest), or the whole list in one copy when the host gives every entry.
inline std::vector<std::pair<size_t, size_t>> list_copies(size_t width, size_t rows, size_t host_len) {
    if (host_len >= width) return {{0u, width * rows}};
    std::vector<std::pair<size_t, size_t>> out;
    for (size_t j = 0; j < rows; ++j) out.emplace_back(j * width, host_len);
    return out;
}

inline bool put_lists(Rank& r, const dw::DenseKvVa& kv, const std::vector<int32_t>& list, size_t host_len,
                      std::string& err) {
    const size_t rows = kv.list_width == 0u ? 0u : list.size() / kv.list_width;
    for (const auto& [at, n] : list_copies(kv.list_width, rows, host_len)) {
        if (!r.card.put(kv.mask_va + at * 4u, list.data() + at, n * 4u, err)) return false;
    }
    return true;
}

// Every sink layer's seq_meta and list at the launch rows' `positions` (write_meta a row each): one H2D copy of the
// bucket's slab, or with the card's indexer (or BANZ_DSV41_META_SLAB=0) each buffer alone, the card's part untouched.
inline bool write_batch_meta(Rank& r, BucketPlan& b, const std::vector<int32_t>& positions, std::string& err,
                             bool defer_h2d = false) {
    b.meta_h2d_deferred = false;
    const bool card_topk = r.cfg->indexer, whole = meta_slab_on();
    if (whole && card_topk && b.slab != nullptr && b.views.kv.size() == r.list_slice.size()) {
        const size_t nrows = positions.size();
        const int32_t* first_ring_mdst = nullptr;
        uint32_t       first_ring_w    = 0u;
        uint32_t       first_ring_lw   = 0u;
        for (size_t i = 0; i < b.views.kv.size(); ++i) {
            const dw::DenseKvVa& kv = b.views.kv[i];
            const auto& sl = b.slab->slice(i);
            if (sl.seq_meta_bytes < nrows * 16u) {
                return (err = "layer " + std::to_string(kv.layer) + ": batched seq_meta past its slab part", false);
            }
            int32_t* sdst = reinterpret_cast<int32_t*>(b.slab->data() + sl.seq_meta_offset);
            const bool comp = dw::reads_compressed(kv);
            const uint32_t w = kv.window;
            for (size_t j = 0; j < nrows; ++j) {
                const int32_t p = positions[j];
                int32_t* sj = sdst + j * 4u;
                if (p < 0) {
                    sj[0] = 0; sj[1] = -1; sj[2] = 0; sj[3] = 0;
                } else if (comp) {
                    const uint32_t groups = uint32_t(p + 1) / kv.read_ratio;
                    sj[0] = static_cast<int32_t>(w + groups);
                    sj[1] = p;
                    sj[2] = 0;
                    sj[3] = static_cast<int32_t>(w + std::min(groups, kTopK));
                } else {
                    sj[0] = static_cast<int32_t>(w);
                    sj[1] = p;
                    sj[2] = 0;
                    sj[3] = static_cast<int32_t>(w);
                }
            }
            const bool owns_list = r.list_slice[i] == i;
            if (!defer_h2d && owns_list && w > 0u) {
                if (sl.mask_bytes < nrows * size_t(kv.list_width) * 4u) {
                    return (err = "layer " + std::to_string(kv.layer) + ": batched list past its slab part", false);
                }
                int32_t* mdst = reinterpret_cast<int32_t*>(b.slab->data() + sl.mask_offset);
                if (first_ring_mdst != nullptr && first_ring_w == w) {
                    const size_t w_bytes = size_t(w) * 4u;
                    for (size_t j = 0; j < nrows; ++j) {
                        std::memcpy(mdst + j * kv.list_width, first_ring_mdst + j * first_ring_lw, w_bytes);
                    }
                } else {
                    const bool w_pow2 = (w & (w - 1u)) == 0u;
                    const uint32_t w_mask = w - 1u;
                    for (size_t j = 0; j < nrows; ++j) {
                        const int32_t p = positions[j];
                        int32_t* mrow = mdst + j * kv.list_width;
                        if (p < 0) {
                            std::memset(mrow, 0xFF, size_t(w) * 4u);
                        } else {
                            const uint32_t oldest = (w_pow2 ? (static_cast<uint32_t>(p) & w_mask)
                                                            : (static_cast<uint32_t>(p) % w)) + 1u;
                            for (uint32_t k = 0; k < w; ++k) {
                                uint32_t s = oldest + k;
                                if (s >= w) s -= w;
                                mrow[k] = static_cast<int32_t>(s) > p ? -1 : static_cast<int32_t>(s);
                            }
                        }
                    }
                    if (first_ring_mdst == nullptr) {
                        first_ring_mdst = mdst;
                        first_ring_w    = w;
                        first_ring_lw   = kv.list_width;
                    }
                }
            }
        }
        if (defer_h2d) {
            b.meta_h2d_deferred = true;
            return true;
        }
        if (b.slab_dev_va != 0ULL) {
            return r.card.dev().memcpy_h2d(b.meta_va, b.slab_dev_va, b.slab->size(), nullptr, &err);
        }
        return r.card.put(b.meta_va, b.slab->data(), b.slab->size(), err);
    }
    static const std::vector<int32_t> kEmptyList;
    std::vector<int32_t> seq, list;
    for (size_t i = 0; i < b.views.kv.size(); ++i) {
        const dw::DenseKvVa& kv = b.views.kv[i];
        seq.clear();
        list.clear();
        size_t               host_len = 0u;
        const bool owns_list = i < r.list_slice.size() && r.list_slice[i] == i;
        if (!layer_meta(kv, positions, card_topk, seq, list, host_len, err, owns_list)) return false;
        if (whole && !pack_meta(*b.slab, r.list_slice, i, seq, owns_list ? list : kEmptyList)) {
            return (err = "layer " + std::to_string(kv.layer) + ": batched seq_meta or list past its slab part", false);
        }
        if (!whole && (!r.card.put(kv.meta_va, seq.data(), seq.size() * 4u, err) ||
                       (owns_list && !put_lists(r, kv, list, host_len, err)))) {
            return false;
        }
    }
    return !whole || r.card.put(b.meta_va, b.slab->data(), b.slab->size(), err);
}

// A padding launch row's step inputs shaped as `real` (one real row's): position -1 and chat slot `slots` (past every
// view's slots), which every KV, tail and index key writer leaves untouched and no attention reads a key for; the
// identity pre mix as a real row's; zeros elsewhere (engram keep 0: the gate passes the row through).
inline Inputs padding_row(const Inputs& real, uint32_t slots) {
    Inputs pad;
    for (const auto& [name, bytes] : real) pad[name] = Bytes(bytes.size(), 0u);
    pad["step.positions"] = raw_bytes(std::vector<int32_t>{-1});
    pad["step.row_slots"] = raw_bytes(std::vector<int32_t>{static_cast<int32_t>(slots)});
    if (const auto it = real.find("step.ffn_pre"); it != real.end()) pad["step.ffn_pre"] = it->second;
    return pad;
}

// Step inputs a kernel reads with the row fastest, F32 {rows, values}: step.ffn_pre, the first layer's attention
// collapse pre mix (banz_dsv4_hc_norm_q32_bf16 binds pre {R, 4}: value c of row j at j + R * c). Merged row after
// row, launch row 0 read {1, 1, 1, 1} and every other row zeros, so batched rows past the first ran layer 0 on a zero
// stream and wrote zero keys.
inline bool row_fastest(const std::string& name) {
    return name == "step.ffn_pre";
}

// `by_row` (`rows` rows of 4 byte values, one row after another) with the row fastest: value c of row j at
// c * rows + j.
inline Bytes rows_fastest(const Bytes& by_row, size_t rows) {
    const size_t per = rows == 0u ? 0u : by_row.size() / (rows * 4u);
    Bytes        out(by_row.size(), 0u);
    for (size_t j = 0; j < rows; ++j) {
        for (size_t c = 0; c < per; ++c) std::memcpy(&out[(c * rows + j) * 4u], &by_row[(j * per + c) * 4u], 4u);
    }
    return out;
}

// One launch's step inputs from its rows' (`per_row`, launch order, one row each): each step input `plan` holds, the
// rows' bytes in row order (row fastest for a row_fastest input) when it holds a row each, or their common bytes when
// it holds one row's and every row agrees; refused naming the input otherwise.
inline bool merge_rows(const std::vector<Inputs>& per_row, const act::ActivationPlan& plan, Inputs& in,
                       std::string& err) {
    in.clear();
    if (per_row.empty()) return (err = "a launch of no rows", false);
    for (const act::PlannedBuffer& b : plan.buffers) {
        if (b.kind != act::Role::StepIn) continue;
        Bytes all;
        all.reserve(b.bytes);
        bool  same = true;
        for (const Inputs& row : per_row) {
            const auto it = row.find(b.name);
            if (it == row.end()) return (err = "no host bytes for step input " + b.name, false);
            same = same && it->second == per_row.front().at(b.name);
            all.insert(all.end(), it->second.begin(), it->second.end());
        }
        const Bytes& first = per_row.front().at(b.name);
        if (row_fastest(b.name) && first.size() % 4u != 0u) {
            return (err = b.name + ": a row of " + std::to_string(first.size()) + " B is not whole F32 values", false);
        }
        if (all.size() != b.bytes && (!same || first.size() != b.bytes)) {
            return (err = b.name + ": plan " + std::to_string(b.bytes) + " B, " + std::to_string(per_row.size()) +
                          " rows of " + std::to_string(first.size()) + " B",
                    false);
        }
        if (all.size() != b.bytes) {
            in[b.name] = first;
        } else {
            in[b.name] = row_fastest(b.name) ? rows_fastest(all, per_row.size()) : std::move(all);
        }
    }
    return true;
}

// The launch's step inputs: each real row's (step_inputs on its slot, so its n-gram history moves as a one row step
// moves it, rows of one slot in order), each padding row's (padding_row), merged for the bucket's plan.
inline bool shared_engram_on() {
    const char* v = std::getenv("BANZ_DSV41_SHARED_ENGRAM");
    return v == nullptr || v[0] != '0';
}

// Single-flight 4-rank shared engram gather: L1.eg_rows and L14.eg_rows are strictly rank-invariant,
// so rank 0 gathers once (12,288 random mmap lookups instead of 49,152 across 4 ranks) and publishes
// a shared_ptr for ranks 1..3. Keyed by FNV-1a of (n, world, ids); 10s timeout falls back locally.
using SharedEngramRows = std::vector<std::vector<uint16_t>>;
struct SharedEngramState {
    std::mutex                                mu;
    std::condition_variable                   cv;
    uint64_t                                  last_key = 0ull;
    uint64_t                                  gen      = 0ull;
    bool                                      ok       = false;
    std::string                               err;
    std::shared_ptr<const SharedEngramRows>   rows;
    std::unique_ptr<dw::EngramGatherPool>     pool;
    // Zero-copy 2-slot ping-pong THP host buffer mapped once per rank via dev.map_host().
    void*                                     dma_host_ptr     = nullptr;
    size_t                                    dma_bytes        = 0u;
    size_t                                    dma_slot_stride  = 0u;
    size_t                                    dma_layer_stride = 0u;
    uint32_t                                  dma_layers       = 0u;
    uint32_t                                  active_slot      = 0u;
    bool                                      dma_ready        = false;
    bool                                      dma_failed       = false;
    // Background next-chunk Engram prefetch & chunk-0 L14 overlap (rank 0 only).
    std::thread                               pf_th;
    uint64_t                                  pf_key           = 0ull;
    uint32_t                                  pf_slot          = 0u;
    size_t                                    pf_bkt           = 0u;
    bool                                      pf_ok            = false;
    bool                                      pf_valid         = false;
    std::string                               pf_err;
    std::thread                               l14_th;
    uint64_t                                  l14_key          = 0ull;
    bool                                      l14_ok           = false;
    bool                                      l14_ready        = true;
    bool                                      l14_deferred     = false;
    std::string                               l14_err;
    std::function<void()>                     deferred_pf_starter;

    void join_l14() {
        if (l14_th.joinable()) l14_th.join();
    }

    void join_prefetch() {
        join_l14();
        deferred_pf_starter = nullptr;
        if (pf_th.joinable()) pf_th.join();
    }

    ~SharedEngramState() {
        join_prefetch();
#if defined(__linux__)
        if (dma_host_ptr != nullptr && dma_bytes > 0u) {
            ::munmap(dma_host_ptr, dma_bytes);
            dma_host_ptr = nullptr;
            dma_bytes    = 0u;
        }
#endif
    }

    static std::shared_ptr<SharedEngramState> for_crew(const void* crew_key) {
        static std::mutex g_mu;
        static std::unordered_map<const void*, std::shared_ptr<SharedEngramState>> g_map;
        const std::lock_guard<std::mutex> lk(g_mu);
        auto& sp = g_map[crew_key];
        if (!sp) sp = std::make_shared<SharedEngramState>();
        return sp;
    }

    static uint64_t hash_ids(const int64_t* ids, size_t count, uint32_t world) noexcept {
        uint64_t h = 14695981039346656037ULL;
        h = (h ^ count) * 1099511628211ULL;
        h = (h ^ world) * 1099511628211ULL;
        for (size_t i = 0; i < count; ++i) {
            h = (h ^ static_cast<uint64_t>(ids[i])) * 1099511628211ULL;
        }
        return h | 1ull;
    }
};

inline uint32_t engram_threads() {
    if (const char* v = std::getenv("BANZ_DSV41_ENGRAM_THREADS")) {
        const unsigned long n = std::strtoul(v, nullptr, 10);
        return n == 0ul ? 1u : uint32_t(std::min<unsigned long>(n, 32ul));
    }
    return 4u;
}

inline bool batch_inputs(Rank& r, const BatchRow* rows, const Launch& l, const act::ActivationPlan& plan, Inputs& in,
                         std::string& err, const Launch* next_l = nullptr) {
    r.step_in_dev_va.clear();
    r.deferred_l14_hook = nullptr;
    const size_t        n = l.at.size();
    if (n >= 2u && r.cfg != nullptr && r.cfg->engram != nullptr && r.cfg->engram->tables().layers() > 0u) {
        const uint32_t          hc     = std::max(1u, r.driver.graph().spec().residual.hc_mult);
        const dw::EngramTables& t      = r.cfg->engram->tables();
        const uint32_t          layers = t.layers();
        const size_t            stride = size_t(layers) * t.cols();
        r.cached_eg_ids.resize(n * stride);
        auto& ids = r.cached_eg_ids;
        for (size_t j = 0; j < n; ++j) {
            const BatchRow& w = rows[l.at[j]];
            if (w.slot_id >= r.ngram.size()) {
                return (err = "no n-gram history for slot " + std::to_string(w.slot_id), false);
            }
            const int64_t tok = w.token;
            if (!dw::engram_hash(t, r.ngram[w.slot_id], &tok, nullptr, 1u, &ids[j * stride], &err)) return false;
        }
        const size_t width     = t.width();
        const size_t row_bytes = width * sizeof(uint16_t);
        const size_t bkt       = l.bucket;
        std::shared_ptr<const SharedEngramRows> gathered_sp;
        std::shared_ptr<SharedEngramState>      st_shared;
        uint64_t                                shared_key    = 0ull;
        bool                                    defer_l14_on  = false;
        const uint8_t*                          dma_slot_host = nullptr;
        uint64_t                                dma_slot_dev  = 0ULL;
        size_t                                  dma_lstride   = 0u;
        if (shared_engram_on() && r.cfg->world > 1u && r.reduce != nullptr && n >= 4u) {
            const auto st = SharedEngramState::for_crew(r.reduce);
            st_shared = st;
            const uint64_t key = SharedEngramState::hash_ids(ids.data(), ids.size(), r.cfg->world);
            shared_key = key;
            const bool can_defer_l14 = (layers == 2u && t.layer_ids.size() == 2u && t.layer_ids[1] == 14u &&
                                        r.driver.graph().spec().num_hidden_layers >= 15u && bkt >= 256u);
            if (r.rank == 0u) {
#if defined(__linux__)
                const size_t max_bkt_bytes = size_t(std::max<uint32_t>(kPrefillChunk, l.bucket)) * row_bytes;
                const size_t lstride       = (max_bkt_bytes + 4095u) & ~size_t(4095u);
                const size_t sstride       = lstride * size_t(layers);
                if (!st->dma_failed && st->dma_host_ptr == nullptr && bkt * row_bytes <= lstride) {
                    const size_t total_b = (2u * sstride + ((2ULL << 20u) - 1u)) & ~((2ULL << 20u) - 1u);
                    void* p = ::mmap(nullptr, total_b, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
                    if (p != MAP_FAILED) {
                        (void)::madvise(p, total_b, MADV_HUGEPAGE);
                        std::memset(p, 0, total_b);
                        st->dma_host_ptr     = p;
                        st->dma_bytes        = total_b;
                        st->dma_slot_stride  = sstride;
                        st->dma_layer_stride = lstride;
                        st->dma_layers       = layers;
                    } else {
                        st->dma_failed = true;
                    }
                }
#endif
                const bool use_dma = (st->dma_host_ptr != nullptr && st->dma_layers == layers &&
                                      bkt * row_bytes <= st->dma_layer_stride);
                st->join_prefetch();
                std::shared_ptr<SharedEngramRows> buf;
                std::vector<uint16_t*> out_ptrs(layers);
                uint32_t slot = 0u;
                bool gok = false;
                std::string gerr;
                const bool pf_hit = use_dma && st->pf_valid && st->pf_key == key && st->pf_bkt == bkt && st->pf_ok;
                st->pf_valid = false;
                bool did_defer_l14 = false;
                if (pf_hit) {
                    slot = st->pf_slot;
                    gok  = true;
                } else {
                    if (use_dma) {
                        slot = (st->active_slot ^ 1u) & 1u;
                        uint8_t* base = static_cast<uint8_t*>(st->dma_host_ptr) + size_t(slot) * st->dma_slot_stride;
                        for (uint32_t li = 0; li < layers; ++li) {
                            out_ptrs[li] = reinterpret_cast<uint16_t*>(base + size_t(li) * st->dma_layer_stride);
                        }
                    } else {
                        {
                            const std::lock_guard<std::mutex> lk(st->mu);
                            if (st->rows && st->rows.use_count() == 1) {
                                buf = std::const_pointer_cast<SharedEngramRows>(st->rows);
                                st->rows.reset();
                            }
                        }
                        if (!buf || buf->size() != layers) {
                            buf = std::make_shared<SharedEngramRows>(layers);
                        }
                        for (uint32_t li = 0; li < layers; ++li) {
                            if ((*buf)[li].size() < n * width) (*buf)[li].resize(n * width);
                            out_ptrs[li] = (*buf)[li].data();
                        }
                    }
                    const uint32_t workers = std::max(engram_threads(), 24u);
                    if (!st->pool || st->pool->workers() != workers) {
                        st->pool = std::make_unique<dw::EngramGatherPool>(*r.cfg->engram, workers);
                    }
                    if (use_dma && can_defer_l14) {
                        gok = st->pool->gather_layer(0u, ids.data(), n, r.cfg->world, out_ptrs[0], &gerr);
                        if (gok && n < bkt) {
                            std::memset(reinterpret_cast<uint8_t*>(out_ptrs[0]) + n * row_bytes, 0, (bkt - n) * row_bytes);
                        }
                        did_defer_l14 = gok;
                    } else {
                        gok = st->pool->gather(ids.data(), n, r.cfg->world, out_ptrs.data(), &gerr);
                        if (gok && use_dma && n < bkt) {
                            const size_t copy_b = n * row_bytes;
                            const size_t pad_b  = (bkt - n) * row_bytes;
                            for (uint32_t li = 0; li < layers; ++li) {
                                std::memset(reinterpret_cast<uint8_t*>(out_ptrs[li]) + copy_b, 0, pad_b);
                            }
                        }
                    }
                }
                {
                    const std::lock_guard<std::mutex> lk(st->mu);
                    st->last_key     = key;
                    st->ok           = gok;
                    st->err          = gerr;
                    st->rows         = (gok && !use_dma) ? buf : nullptr;
                    st->active_slot  = slot;
                    st->dma_ready    = (gok && use_dma);
                    st->l14_key      = key;
                    st->l14_deferred = did_defer_l14;
                    st->l14_ready    = !did_defer_l14;
                    st->l14_ok       = gok;
                    st->l14_err.clear();
                    ++st->gen;
                }
                st->cv.notify_all();
                if (!gok) { err = std::move(gerr); return false; }
                defer_l14_on = did_defer_l14;
                if (did_defer_l14) {
                    std::vector<int64_t> l14_ids = ids;
                    uint16_t* const l14_out      = out_ptrs[1];
                    const uint32_t  world        = r.cfg->world;
                    st->l14_th = std::thread([st_raw = st.get(), l14_ids = std::move(l14_ids), n, bkt, row_bytes,
                                              world, l14_out, key]() mutable {
                        std::string perr;
                        const bool pok = st_raw->pool->gather_layer(1u, l14_ids.data(), n, world, l14_out, &perr);
                        if (pok && n < bkt) {
                            std::memset(reinterpret_cast<uint8_t*>(l14_out) + n * row_bytes, 0, (bkt - n) * row_bytes);
                        }
                        {
                            const std::lock_guard<std::mutex> lk(st_raw->mu);
                            st_raw->l14_ok    = pok;
                            st_raw->l14_err   = std::move(perr);
                            st_raw->l14_ready = true;
                            st_raw->l14_key   = key;
                        }
                        st_raw->cv.notify_all();
                    });
                }
                if (use_dma) {
                    dma_slot_host = static_cast<const uint8_t*>(st->dma_host_ptr) + size_t(slot) * st->dma_slot_stride;
                    dma_lstride   = st->dma_layer_stride;
                    // Overlap next prefill chunk's Engram gather into the idle ping-pong slot while silicon executes!
                    if (next_l != nullptr && next_l->at.size() >= 4u &&
                        size_t(next_l->bucket) * row_bytes <= st->dma_layer_stride) {
                        const size_t next_n   = next_l->at.size();
                        const size_t next_bkt = next_l->bucket;
                        std::unordered_map<uint32_t, dw::NgramState> snap;
                        bool snap_ok = true;
                        for (size_t j = 0; j < next_n; ++j) {
                            const uint32_t sid = rows[next_l->at[j]].slot_id;
                            if (sid >= r.ngram.size()) { snap_ok = false; break; }
                            if (snap.find(sid) == snap.end()) snap.emplace(sid, r.ngram[sid]);
                        }
                        if (snap_ok) {
                            std::vector<int64_t> next_ids(next_n * stride);
                            std::string herr;
                            for (size_t j = 0; j < next_n; ++j) {
                                const BatchRow& w = rows[next_l->at[j]];
                                const int64_t tok = w.token;
                                if (!dw::engram_hash(t, snap[w.slot_id], &tok, nullptr, 1u, &next_ids[j * stride], &herr)) {
                                    snap_ok = false;
                                    break;
                                }
                            }
                            if (snap_ok) {
                                const uint32_t workers = std::max(engram_threads(), 24u);
                                if (!st->pool || st->pool->workers() != workers) {
                                    st->pool = std::make_unique<dw::EngramGatherPool>(*r.cfg->engram, workers);
                                }
                                const uint32_t pf_slot = (slot ^ 1u) & 1u;
                                const uint64_t pf_key  = SharedEngramState::hash_ids(next_ids.data(), next_ids.size(), r.cfg->world);
                                const uint32_t world   = r.cfg->world;
                                auto start_pf = [st_raw = st.get(), next_ids = std::move(next_ids),
                                                 next_n, next_bkt, layers, row_bytes, pf_slot, pf_key, world]() mutable {
                                    st_raw->pf_key   = pf_key;
                                    st_raw->pf_slot  = pf_slot;
                                    st_raw->pf_bkt   = next_bkt;
                                    st_raw->pf_ok    = false;
                                    st_raw->pf_valid = true;
                                    st_raw->pf_err.clear();
                                    st_raw->pf_th = std::thread([st_raw, next_ids = std::move(next_ids),
                                                                 next_n, next_bkt, layers, row_bytes, pf_slot, world]() mutable {
                                        std::vector<uint16_t*> ptrs(layers);
                                        uint8_t* base = static_cast<uint8_t*>(st_raw->dma_host_ptr) +
                                                        size_t(pf_slot) * st_raw->dma_slot_stride;
                                        for (uint32_t li = 0; li < layers; ++li) {
                                            ptrs[li] = reinterpret_cast<uint16_t*>(base + size_t(li) * st_raw->dma_layer_stride);
                                        }
                                        std::string perr;
                                        const bool pok = st_raw->pool->gather(next_ids.data(), next_n, world, ptrs.data(), &perr);
                                        if (pok && next_n < next_bkt) {
                                            const size_t copy_b = next_n * row_bytes;
                                            const size_t pad_b  = (next_bkt - next_n) * row_bytes;
                                            for (uint32_t li = 0; li < layers; ++li) {
                                                std::memset(reinterpret_cast<uint8_t*>(ptrs[li]) + copy_b, 0, pad_b);
                                            }
                                        }
                                        st_raw->pf_ok  = pok;
                                        st_raw->pf_err = std::move(perr);
                                    });
                                };
                                if (did_defer_l14) {
                                    // Launch chunk-1 prefetch right after l14_th joins at L13 (avoids st->pool contention).
                                    st->deferred_pf_starter = std::move(start_pf);
                                } else {
                                    start_pf();
                                }
                            }
                        }
                    }
                } else {
                    gathered_sp = std::move(buf);
                }
            } else {
                std::unique_lock<std::mutex> lk(st->mu);
                if (st->cv.wait_for(lk, std::chrono::seconds(10), [&] { return st->last_key == key; })) {
                    if (!st->ok) { err = st->err; return false; }
                    if (st->dma_ready && st->dma_host_ptr != nullptr && st->dma_layers == layers &&
                        bkt * row_bytes <= st->dma_layer_stride) {
                        dma_slot_host =
                            static_cast<const uint8_t*>(st->dma_host_ptr) + size_t(st->active_slot) * st->dma_slot_stride;
                        dma_lstride  = st->dma_layer_stride;
                        defer_l14_on = st->l14_deferred && st->l14_key == key;
                    } else {
                        gathered_sp = st->rows;
                    }
                }
            }
            if (dma_slot_host != nullptr && !r.shared_eg_map_fail && r.card.dev().is_open()) {
                if (r.shared_eg_host_ptr != st->dma_host_ptr || r.shared_eg_bytes != st->dma_bytes) {
                    if (r.shared_eg_dev_va != 0ULL) {
                        r.card.dev().unmap_host(r.shared_eg_dev_va);
                        r.shared_eg_dev_va = 0ULL;
                    }
                    std::string merr;
                    const uint64_t dva = r.card.dev().map_host(st->dma_host_ptr, st->dma_bytes, &merr);
                    if (dva != 0ULL) {
                        r.shared_eg_host_ptr = st->dma_host_ptr;
                        r.shared_eg_dev_va   = dva;
                        r.shared_eg_bytes    = st->dma_bytes;
                    } else {
                        r.shared_eg_map_fail = true;
                    }
                }
                if (r.shared_eg_dev_va != 0ULL) {
                    const size_t off = static_cast<size_t>(dma_slot_host - static_cast<const uint8_t*>(st->dma_host_ptr));
                    dma_slot_dev = r.shared_eg_dev_va + static_cast<uint64_t>(off);
                }
            }
        }
        if (dma_slot_host == nullptr && !gathered_sp) {
            auto buf = std::make_shared<SharedEngramRows>(layers, std::vector<uint16_t>(n * width));
            std::vector<uint16_t*> out_ptrs(layers);
            for (uint32_t li = 0; li < layers; ++li) out_ptrs[li] = (*buf)[li].data();
            const uint32_t workers = engram_threads();
            if (workers > 1u) {
                if (!r.engram_pool || r.engram_pool->workers() != workers) {
                    r.engram_pool = std::make_unique<dw::EngramGatherPool>(*r.cfg->engram, workers);
                }
                if (!r.engram_pool->gather(ids.data(), n, r.cfg->world, out_ptrs.data(), &err)) return false;
            } else {
                for (uint32_t li = 0; li < layers; ++li) {
                    if (!r.cfg->engram->gather(li, ids.data(), n, r.cfg->world, 1u, out_ptrs[li], &err)) return false;
                }
            }
            gathered_sp = std::move(buf);
        }
        const int32_t pad_slot = static_cast<int32_t>(slots_of(r));
        auto make_i32 = [&](const std::string& name, size_t expected, int32_t pad_val, auto fn) -> bool {
            if (bkt * 4u != expected) return false;
            Bytes& buf = in[name];
            if (buf.size() != expected) buf.resize(expected);
            int32_t* p = reinterpret_cast<int32_t*>(buf.data());
            for (size_t j = 0; j < n; ++j) p[j] = fn(rows[l.at[j]]);
            for (size_t j = n; j < bkt; ++j) p[j] = pad_val;
            return true;
        };
        bool direct_ok = true;
        for (const act::PlannedBuffer& pb : plan.buffers) {
            if (pb.kind != act::Role::StepIn) continue;
            if (pb.name == "step.token_ids") {
                direct_ok = direct_ok && make_i32(pb.name, pb.bytes, 0, [](const BatchRow& w) { return w.token; });
            } else if (pb.name == "step.positions") {
                direct_ok = direct_ok && make_i32(pb.name, pb.bytes, -1, [](const BatchRow& w) { return w.position; });
            } else if (pb.name == "step.row_slots") {
                direct_ok = direct_ok && make_i32(pb.name, pb.bytes, pad_slot, [](const BatchRow& w) { return int32_t(w.slot_id); });
            } else if (pb.name == "step.is_image") {
                direct_ok = direct_ok && make_i32(pb.name, pb.bytes, 0, [](const BatchRow&) { return 0; });
            } else if (pb.name == "step.eg_keep") {
                direct_ok = direct_ok && make_i32(pb.name, pb.bytes, 0, [](const BatchRow&) { return 1; });
            } else if (pb.name == "step.ffn_pre") {
                const size_t need = bkt * hc * 4u;
                if (pb.bytes == need) {
                    Bytes& buf = in[pb.name];
                    if (buf.size() != need) buf.resize(need);
                    std::memset(buf.data(), 0, need);
                    float* p = reinterpret_cast<float*>(buf.data());
                    for (size_t j = 0; j < bkt; ++j) p[j] = 1.0f;
                } else if (pb.bytes == hc * 4u) {
                    Bytes& buf = in[pb.name];
                    if (buf.size() != hc * 4u) buf.resize(hc * 4u);
                    std::memset(buf.data(), 0, hc * 4u);
                    float* p = reinterpret_cast<float*>(buf.data());
                    p[0] = 1.0f;
                } else {
                    direct_ok = false;
                }
            } else {
                bool matched = false;
                for (uint32_t li = 0; li < layers; ++li) {
                    if (pb.name == ("L" + std::to_string(t.layer_ids[li]) + ".eg_rows")) {
                        if (pb.bytes != bkt * row_bytes) { direct_ok = false; break; }
                        if (dma_slot_dev != 0ULL) {
                            if (defer_l14_on && li == 1u && st_shared) {
                                r.step_in_dev_va[pb.name] = ~0ULL;
                                const uint64_t src_va = dma_slot_dev + static_cast<uint64_t>(li) * dma_lstride;
                                const uint64_t dst_off = pb.offset;
                                const size_t   nbytes  = pb.bytes;
                                const uint32_t rk      = r.rank;
                                r.deferred_l14_hook = [st_shared, shared_key, dst_off, src_va, nbytes, rk,
                                                       &dev = r.card.dev()](uint64_t arena_va, std::string* e) -> bool {
                                    {
                                        std::unique_lock<std::mutex> lk(st_shared->mu);
                                        if (!st_shared->cv.wait_for(lk, std::chrono::seconds(10), [&] {
                                                return st_shared->l14_ready && st_shared->l14_key == shared_key;
                                            })) {
                                            if (e) *e = "deferred L14.eg_rows timed out";
                                            return false;
                                        }
                                        if (!st_shared->l14_ok) {
                                            if (e) *e = st_shared->l14_err.empty() ? "deferred L14.eg_rows failed" : st_shared->l14_err;
                                            return false;
                                        }
                                    }
                                    if (rk == 0u) {
                                        st_shared->join_l14();
                                        if (st_shared->deferred_pf_starter) {
                                            auto fn = std::move(st_shared->deferred_pf_starter);
                                            st_shared->deferred_pf_starter = nullptr;
                                            fn();
                                        }
                                    }
                                    return dev.memcpy_h2d(arena_va + dst_off, src_va, nbytes, nullptr, e);
                                };
                            } else {
                                r.step_in_dev_va[pb.name] = dma_slot_dev + static_cast<uint64_t>(li) * dma_lstride;
                            }
                        } else {
                            if (defer_l14_on && li == 1u && st_shared) {
                                std::unique_lock<std::mutex> lk(st_shared->mu);
                                if (!st_shared->cv.wait_for(lk, std::chrono::seconds(10), [&] {
                                        return st_shared->l14_ready && st_shared->l14_key == shared_key;
                                    }) || !st_shared->l14_ok) {
                                    return (err = "deferred L14.eg_rows fallback failed", false);
                                }
                            }
                            Bytes& buf = in[pb.name];
                            if (buf.size() != pb.bytes) buf.resize(pb.bytes);
                            const size_t copy_b = n * row_bytes;
                            if (dma_slot_host != nullptr) {
                                std::memcpy(buf.data(), dma_slot_host + size_t(li) * dma_lstride, copy_b);
                            } else {
                                std::memcpy(buf.data(), (*gathered_sp)[li].data(), copy_b);
                            }
                            if (copy_b < pb.bytes) std::memset(buf.data() + copy_b, 0, pb.bytes - copy_b);
                        }
                        matched = true;
                        break;
                    }
                }
                if (!matched && direct_ok) {
                    for (const dw::DenseKvVa& kv : r.views.kv) {
                        if (kv.ratio > 0u && pb.name == ("L" + std::to_string(kv.layer) + ".csa_positions")) {
                            const int32_t ratio = int32_t(kv.ratio);
                            direct_ok = direct_ok && make_i32(pb.name, pb.bytes, 0, [ratio](const BatchRow& w) {
                                return std::max(0, w.position + 1 - ratio);
                            });
                            matched = true;
                            break;
                        }
                    }
                }
                if (!matched) direct_ok = false;
            }
            if (!direct_ok) break;
        }
        if (direct_ok) return true;
        // Fallback if a custom plan introduces an unexpected StepIn buffer.
        std::vector<Inputs> per_row(l.bucket);
        for (size_t j = 0; j < n; ++j) {
            const BatchRow& w = rows[l.at[j]];
            per_row[j] = text_row(r.views, hc, w.position, w.token, w.slot_id);
        }
        for (uint32_t li = 0; li < layers; ++li) {
            const std::string key = "L" + std::to_string(t.layer_ids[li]) + ".eg_rows";
            const uint8_t*    base = reinterpret_cast<const uint8_t*>((*gathered_sp)[li].data());
            for (size_t j = 0; j < n; ++j) {
                per_row[j][key].assign(base + j * row_bytes, base + (j + 1u) * row_bytes);
            }
        }
        for (size_t j = n; j < per_row.size(); ++j) per_row[j] = padding_row(per_row.front(), slots_of(r));
        return merge_rows(per_row, plan, in, err);
    }
    std::vector<Inputs> per_row(l.bucket);
    for (size_t j = 0; j < n; ++j) {
        const BatchRow& w = rows[l.at[j]];
        if (!step_inputs(r, w.position, w.token, per_row[j], err, w.slot_id)) return false;
    }
    for (size_t j = n; j < per_row.size(); ++j) per_row[j] = padding_row(per_row.front(), slots_of(r));
    return merge_rows(per_row, plan, in, err);
}

// Launch row j's logits in a step.logits buffer of `bytes` over `rows` launch rows (row major: a vocab shard a row):
// its byte offset and length; false when the buffer does not split into rows of whole FP32 values.
inline bool logit_row(uint64_t bytes, uint32_t rows, uint32_t j, uint64_t& off, uint64_t& len) {
    if (rows == 0u || j >= rows || bytes % (uint64_t(rows) * 4u) != 0u) return false;
    len = bytes / rows;
    off = len * j;
    return true;
}

// The runs of consecutive launch rows that want logits or greedy argmax: {first launch row, rows}; rows without
// either (a prefill chunk's earlier rows) are never read back.
inline std::vector<std::pair<size_t, size_t>> logit_runs(const BatchRow* rows, const Launch& l,
                                                         bool include_greedy = false, bool include_topk = false) {
    std::vector<std::pair<size_t, size_t>> runs;
    for (size_t j = 0; j < l.at.size(); ++j) {
        const BatchRow& w = rows[l.at[j]];
        if (!w.want_logits && !(include_greedy && w.want_greedy) && !(include_topk && w.want_topk)) continue;
        if (!runs.empty() && runs.back().first + runs.back().second == j) {
            ++runs.back().second;
        } else {
            runs.emplace_back(j, 1u);
        }
    }
    return runs;
}

// Each wanted row's logits shard (and/or local argmax / top-64 when requested), a run of wanted launch rows in one
// copy; every other row's cleared.
inline bool read_batch_logits(Rank& r, const BucketPlan& b, const BatchRow* rows, const Launch& l,
                              std::vector<std::vector<float>>& out, std::string& err,
                              std::vector<RankArgmax>* argmax_out = nullptr,
                              std::vector<RankTopkRow>* topk_out = nullptr) {
    const act::PlannedBuffer* buf = b.driver.activation_plan().find("step.logits");
    uint64_t                  off = 0u, len = 0u;
    if (buf == nullptr || !logit_row(buf->bytes, l.bucket, 0u, off, len)) {
        return (err = "step.logits of " + std::to_string(l.bucket) + " launch rows is not planned a row each", false);
    }
    const size_t shard_elems = static_cast<size_t>(len / 4u);
    for (const size_t i : l.at) {
        out[i].clear();
        if (argmax_out != nullptr && i < argmax_out->size()) (*argmax_out)[i] = RankArgmax{};
        if (topk_out != nullptr && i < topk_out->size()) (*topk_out)[i] = RankTopkRow{};
    }
    for (const auto& [first, count] : logit_runs(rows, l, argmax_out != nullptr, topk_out != nullptr)) {
        const uint64_t total_bytes = uint64_t(count) * len;
        const float*   run_data    = nullptr;
        std::vector<float> run_heap;
        auto& dev = r.card.dev();
        if (dev.scratch_host_ptr() != nullptr && dev.scratch_dev_va() != 0ULL && total_bytes <= dev.scratch_bytes()) {
            if (!dev.memcpy_d2h(dev.scratch_dev_va(), b.arena + buf->offset + first * len, total_bytes, nullptr, &err)) {
                return (err = "step.logits read back: " + err, false);
            }
            run_data = reinterpret_cast<const float*>(dev.scratch_host_ptr());
        } else {
            run_heap.resize(count * shard_elems);
            if (!r.card.get(b.arena + buf->offset + first * len, run_heap.data(), total_bytes, err)) {
                return (err = "step.logits read back: " + err, false);
            }
            run_data = run_heap.data();
        }
        for (size_t k = 0; k < count; ++k) {
            const size_t    idx     = l.at[first + k];
            const float*    row_ptr = run_data + k * shard_elems;
            const BatchRow& w       = rows[idx];
            if (w.want_greedy && argmax_out != nullptr && idx < argmax_out->size()) {
                (*argmax_out)[idx] = scan_argmax_shard(row_ptr, shard_elems);
            }
            if (w.want_topk && topk_out != nullptr && idx < topk_out->size()) {
                (*topk_out)[idx] = scan_topk64_shard(row_ptr, shard_elems);
            }
            if (w.want_logits) {
                out[idx].assign(row_ptr, row_ptr + shard_elems);
            }
        }
    }
    return true;
}

// One row on the rank's one row plan (step_slot, the live step, the tap sink when set, its logits shard when wanted):
// the m = 1 path.
inline bool step_row(Rank& r, const BatchRow& w, std::vector<float>& logits, std::string& err,
                     RankArgmax* argmax_out = nullptr, RankTopkRow* topk_out = nullptr) {
    r.step_in_dev_va.clear();
    r.deferred_l14_hook = nullptr;
    Inputs in;
    if (!step_slot(r, w.slot_id, w.position, w.token, in, err) || !execute(r, in, collective(r), err)) return false;
    if (r.tap_sink && !r.tap_sink(r.driver, r.arena, {TapRow{0u, w.slot_id, w.position}}, err)) return false;
    if (argmax_out != nullptr) *argmax_out = RankArgmax{};
    if (topk_out != nullptr) *topk_out = RankTopkRow{};
    const bool need_read = w.want_logits || (w.want_greedy && argmax_out != nullptr) ||
                           (w.want_topk && topk_out != nullptr);
    if (need_read) {
        auto& dev = r.card.dev();
        const act::PlannedBuffer* buf = r.driver.activation_plan().find("step.logits");
        if (!w.want_logits && buf != nullptr && dev.scratch_host_ptr() != nullptr && dev.scratch_dev_va() != 0ULL &&
            buf->bytes <= dev.scratch_bytes() && (buf->bytes % 4u) == 0u) {
            if (!dev.memcpy_d2h(dev.scratch_dev_va(), r.arena + buf->offset, buf->bytes, nullptr, &err)) {
                return (err = "step.logits read back: " + err, false);
            }
            const float* row_ptr = reinterpret_cast<const float*>(dev.scratch_host_ptr());
            const size_t elems   = static_cast<size_t>(buf->bytes / 4u);
            if (w.want_greedy && argmax_out != nullptr) *argmax_out = scan_argmax_shard(row_ptr, elems);
            if (w.want_topk && topk_out != nullptr) *topk_out = scan_topk64_shard(row_ptr, elems);
            logits.clear();
            return true;
        }
        if (!read_logits(r, logits, err)) return false;
        if (w.want_greedy && argmax_out != nullptr) {
            *argmax_out = scan_argmax_shard(logits.data(), logits.size());
        }
        if (w.want_topk && topk_out != nullptr) {
            *topk_out = scan_topk64_shard(logits.data(), logits.size());
        }
        if (!w.want_logits) logits.clear();
        return true;
    }
    logits.clear();
    return true;
}

// Rows `at` one at a time on the one row plan, in order.
inline bool step_rows(Rank& r, const BatchRow* rows, const std::vector<size_t>& at,
                      std::vector<std::vector<float>>& out, std::string& err,
                      std::vector<RankArgmax>* argmax_out = nullptr,
                      std::vector<RankTopkRow>* topk_out = nullptr) {
    for (const size_t i : at) {
        RankArgmax*  am = (argmax_out != nullptr && i < argmax_out->size()) ? &(*argmax_out)[i] : nullptr;
        RankTopkRow* tk = (topk_out != nullptr && i < topk_out->size()) ? &(*topk_out)[i] : nullptr;
        if (!step_row(r, rows[i], out[i], err, am, tk)) return false;
    }
    return true;
}

// The launch rows BANZ_DSV41_TRACE_BATCH_DIFF compares (dw::TraceRows): the first real row of the bucket's lower half
// and the last real row of its upper half with the same token at the same position (chat slots in lockstep, as in the
// B=4 and B=8 drain tails); none for a launch without such a pair (a prefill chunk, a bucket under 4 rows).
inline dw::TraceRows trace_rows(const BatchRow* rows, const Launch& l) {
    const size_t half = l.bucket / 2u;
    for (size_t lo = 0; l.bucket >= 4u && lo < half && lo < l.at.size(); ++lo) {
        const BatchRow& a = rows[l.at[lo]];
        for (size_t hi = l.at.size(); hi-- > std::max(half, lo + 1u);) {
            const BatchRow& b = rows[l.at[hi]];
            if (a.token == b.token && a.position == b.position) {
                return dw::TraceRows{true, uint32_t(lo), uint32_t(hi), a.token, a.position};
            }
        }
    }
    return dw::TraceRows{};
}

// The rows of launch `l` the DSpark tap log keeps, launch row j being rows[l.at[j]] as batch_inputs feeds it: a slot's
// rows within the ring (mtp::kDefaultMtpRingSize) of its newest position in the launch, ascending launch rows.
inline std::vector<TapRow> launch_tap_rows(const BatchRow* rows, const Launch& l) {
    std::unordered_map<uint32_t, int32_t> newest;
    for (const size_t i : l.at) {
        const auto [it, fresh] = newest.emplace(rows[i].slot_id, rows[i].position);
        if (!fresh) it->second = std::max(it->second, rows[i].position);
    }
    std::vector<TapRow> out;
    for (size_t j = 0; j < l.at.size(); ++j) {
        const BatchRow& w = rows[l.at[j]];
        if (!w.want_tap) continue;
        if (int64_t(w.position) + dw::mtp::kDefaultMtpRingSize > newest[w.slot_id]) {
            out.push_back({uint32_t(j), w.slot_id, w.position});
        }
    }
    return out;
}

// One launch on its bucket's plan (a one row bucket on the one row plan): tables, seq_meta and lists, step inputs,
// the live step with one collective a layer for every row, the tap sink when set, then the wanted rows' logits.
inline bool step_launch(Rank& r, const BatchRow* rows, const Launch& l, std::vector<std::vector<float>>& out,
                        std::string& err, std::vector<RankArgmax>* argmax_out = nullptr,
                        std::vector<RankTopkRow>* topk_out = nullptr, const Launch* next_l = nullptr) {
    if (l.bucket == 0u || l.at.empty() || l.at.size() > l.bucket) {
        return (err = std::to_string(l.at.size()) + " rows fit no padded row bucket", false);
    }
    if (l.bucket == 1u) {
        const size_t idx = l.at[0];
        RankArgmax*  am  = (argmax_out != nullptr && idx < argmax_out->size()) ? &(*argmax_out)[idx] : nullptr;
        RankTopkRow* tk  = (topk_out != nullptr && idx < topk_out->size()) ? &(*topk_out)[idx] : nullptr;
        return step_row(r, rows[idx], out[idx], err, am, tk);
    }
    static const bool sl_prof = []() { const char* v = std::getenv("BANZ_DSV41_PROF_STEP"); return v && v[0] == '1'; }();
    const bool do_p = sl_prof && r.rank == 0u;
    using clk = std::chrono::steady_clock;
    auto pms = [](clk::time_point a, clk::time_point b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
    const auto t0 = do_p ? clk::now() : clk::time_point{};
    BucketPlan* b = bucket_of(r, l.bucket, err);
    if (b != nullptr && b->driver.traces_batch_diff()) b->driver.set_trace_rows(trace_rows(rows, l));
    Inputs& in = r.cached_batch_in;
    if (b == nullptr || !point_batch_tables(r, *b, launch_slots(rows, l), err)) return false;
    const auto t1 = do_p ? clk::now() : t0;
    const bool defer_meta_h2d = dw::mme_attn_on() && l.bucket >= 256u && r.cfg != nullptr && r.cfg->indexer;
    if (!write_batch_meta(r, *b, launch_positions(rows, l), err, defer_meta_h2d)) return false;
    const auto t2 = do_p ? clk::now() : t0;
    if (!batch_inputs(r, rows, l, b->driver.activation_plan(), in, err, next_l)) return false;
    const auto t3 = do_p ? clk::now() : t0;
    if (!execute_on(r, b->driver, b->arena, in, collective_on(r, b->driver, b->arena), err)) return false;
    const auto t4 = do_p ? clk::now() : t0;
    if (r.tap_sink && !r.tap_sink(b->driver, b->arena, launch_tap_rows(rows, l), err)) return false;
    const auto t5 = do_p ? clk::now() : t0;
    const bool ok = read_batch_logits(r, *b, rows, l, out, err, argmax_out, topk_out);
    if (do_p) {
        const auto t6 = clk::now();
        std::fprintf(stderr, "[PROF_SL] b=%u rows=%zu tbl=%.1f meta=%.1f in=%.1f exec=%.1f tap=%.1f log=%.1f tot=%.1f ms\n",
                     l.bucket, l.at.size(), pms(t0, t1), pms(t1, t2), pms(t2, t3), pms(t3, t4),
                     pms(t4, t5), pms(t5, t6), pms(t0, t6));
    }
    return ok;
}

// Launch `i` of `count` as the error of a failing step names it: "launch 3 of 128 (16 rows in the 16 row bucket)".
inline std::string launch_label(const Launch& l, size_t i, size_t count) {
    return "launch " + std::to_string(i + 1u) + " of " + std::to_string(count) + " (" + std::to_string(l.at.size()) +
           " rows in the " + std::to_string(l.bucket) + " row bucket)";
}

// The step header of a failing batched step: its rows, the scheduler's padded bucket (0: none, the rows run in
// launches of at most the rank's largest bucket), that largest bucket and the kernels.
inline std::string batch_label(const Rank& r, size_t n_rows, uint32_t padded_bucket) {
    return "batched step of " + std::to_string(n_rows) + " rows (scheduler bucket " + std::to_string(padded_bucket) +
           ", launches of up to " + std::to_string(r.max_bucket) + " rows, " + kernels_name(r.kernels) + ")";
}

// Several rows in batched launches, each slot's prefill rows in pieces within chunk_limits (with or without the card
// indexer, at any position): rows whose slot may not run batched (chunk_refusal) step alone after the launches (slots
// are independent, each slot's rows keep their order) and count one fallback a step.
inline bool step_batched(Rank& r, const BatchRow* rows, size_t n, uint32_t padded, std::vector<std::vector<float>>& out,
                         std::string& err, std::vector<RankArgmax>* argmax_out = nullptr,
                         std::vector<RankTopkRow>* topk_out = nullptr) {
    const uint32_t positions = std::max(r.cfg->positions, kWindow);
    if (!check_rows(rows, n, slots_of(r), positions, err)) return false;
    const BatchSplit          split = split_rows(rows, n, slots_of(r));
    const std::vector<Launch> all   = launches(rows, split.batched, padded, chunk_limits(r.views, r.chunk, r.max_bucket));
    if (!split.serial.empty()) banz::note_fallback("batch_step", split.why);
    for (size_t i = 0; i < all.size(); ++i) {
        const Launch* next_l = (i + 1u < all.size()) ? &all[i + 1u] : nullptr;
        if (!step_launch(r, rows, all[i], out, err, argmax_out, topk_out, next_l)) {
            if (r.rank == 0u && r.reduce != nullptr) SharedEngramState::for_crew(r.reduce)->join_prefetch();
            return (err = launch_label(all[i], i, all.size()) + ": " + err, false);
        }
    }
    if (r.rank == 0u && r.reduce != nullptr) SharedEngramState::for_crew(r.reduce)->join_prefetch();
    return step_rows(r, rows, split.serial, out, err, argmax_out, topk_out);
}

// The rows of step_batch, run: one row with no bucket past 1 on step_slot as is; under BANZ_DSV41_BATCH_STEP=1 in
// batched launches (step_batched), else one at a time.
inline bool run_batch(Rank& r, const BatchRow* rows, size_t n_rows, uint32_t padded_bucket,
                      std::vector<std::vector<float>>& logits_shards, std::string& err,
                      std::vector<RankArgmax>* argmax_out = nullptr,
                      std::vector<RankTopkRow>* topk_out = nullptr) {
    if (n_rows == 1u && padded_bucket <= 1u) {
        RankArgmax*  am = (argmax_out != nullptr && !argmax_out->empty()) ? &(*argmax_out)[0] : nullptr;
        RankTopkRow* tk = (topk_out != nullptr && !topk_out->empty()) ? &(*topk_out)[0] : nullptr;
        return step_row(r, rows[0], logits_shards[0], err, am, tk);
    }
    if (!batch_step_on()) {
        std::vector<size_t> all(n_rows);
        for (size_t i = 0; i < n_rows; ++i) all[i] = i;
        return step_rows(r, rows, all, logits_shards, err, argmax_out, topk_out);
    }
    return step_batched(r, rows, n_rows, padded_bucket, logits_shards, err, argmax_out, topk_out);
}

// `n_rows` rows (the scheduler's batch) on the rank: logits_shards gets a shard a row, empty for a row without
// want_logits (run_batch: launches padded to `padded_bucket`, at most the rank's max_bucket). A failure is logged as
// an [ERROR] line naming the rank, the rows and the bucket before it returns. `zero_overhead_sync` is the scheduler's
// hint; the launches sync as the one row step does (BANZ_ASYNC_CHAIN).
inline bool step_batch(Rank& r, const BatchRow* rows, size_t n_rows, uint32_t padded_bucket, bool zero_overhead_sync,
                       std::vector<std::vector<float>>& logits_shards, std::string& err,
                       std::vector<RankArgmax>* argmax_out = nullptr,
                       std::vector<RankTopkRow>* topk_out = nullptr) {
    (void)zero_overhead_sync;
    if (rows == nullptr || n_rows == 0u) err = "a batched step needs at least one row";
    if (rows != nullptr && n_rows > 0u) {
        logits_shards.resize(n_rows);
        if (argmax_out != nullptr) argmax_out->assign(n_rows, RankArgmax{});
        if (topk_out != nullptr) topk_out->assign(n_rows, RankTopkRow{});
    }
    const bool ok = rows != nullptr && n_rows > 0u &&
                    run_batch(r, rows, n_rows, padded_bucket, logits_shards, err, argmax_out, topk_out);
    if (!ok) log_error(r, batch_label(r, n_rows, padded_bucket), err);
    return ok;
}

// ---- DSpark / MTP verify: the rollback seam and the hidden tap read (Config::mtp) ----
//
// A verify launch feeds a slot's anchor and `depth` drafts at consecutive positions p .. p + depth (a prefill piece,
// exact as any chunk) and keeps rows p .. p + accepted. The rejected rows wrote card state the kept sequence must
// never read:
//   window ring  row q mod ring of position q (mla_dsa_attn_decode_sink_bf16) overwrote position q - ring, which a
//                later step reads only while q - ring >= c - window + 2 (c the last kept position): never when
//                depth <= ring - window + 1 (ChunkLimits::ring_room);
//   tails        one row a position, row q mod S, overwrote position q - S, read only while it is a member of the
//                incomplete group at c + 1 (q - S >= c + 2 - ratio): never when depth <= S - ratio + 1 (tail_room);
//   compressed   a group a rejected row completed is written again, from kept rows, when the kept sequence
//   rows, keys   completes it; no step reads a group before it completes;
//   n-gram       host state, moved back by rollback_slot.
// So a slot takes back a verify of at most max_verify_depth drafts with no card write.

// The deepest verify every slot takes back exactly with no card write: the tightest ring and tail room.
inline uint32_t max_verify_depth(const Rank& r) {
    const ChunkLimits l = chunk_limits(r.views, r.chunk, r.max_bucket);
    return std::min(l.ring_room, l.tail_room);
}

// The n-gram history after `committed` positions whose last ones are `tail` (min(committed, max_ngram - 1) tokens,
// the latest last): dw::engram_state_at over them, with every position counted.
inline bool ngram_after(const dw::EngramTables& t, std::span<const int32_t> tail, uint64_t committed,
                        dw::NgramState& out, std::string& err) {
    const size_t want = size_t(std::min<uint64_t>(committed, t.max_ngram > 0u ? t.max_ngram - 1u : 0u));
    if (t.max_ngram > 0u && tail.size() > want) tail = tail.last(want);
    if (t.max_ngram == 0u || tail.size() != want) {
        return (err = "n-gram rollback: " + std::to_string(tail.size()) + " tail tokens for " +
                      std::to_string(committed) + " positions (want " + std::to_string(want) + ")",
                false);
    }
    const std::vector<int64_t> ids(tail.begin(), tail.end());
    if (!dw::engram_state_at(t, ids.data(), nullptr, ids.size(), out, &err)) return false;
    out.seen = committed;
    return true;
}

// Chat slot `slot` back at `committed` positions after a verify launch (`tail` its last kept tokens, ngram_after):
// the n-gram history alone moves; the card state needs no write (max_verify_depth).
inline bool rollback_slot(Rank& r, uint32_t slot, std::span<const int32_t> tail, uint64_t committed,
                          std::string& err) {
    if (slot >= r.ngram.size() || r.cfg == nullptr || r.cfg->engram == nullptr) {
        return (err = "rollback of slot " + std::to_string(slot) + ": no n-gram history or engram tables", false);
    }
    return ngram_after(r.cfg->engram->tables(), tail, committed, r.ngram[slot], err);
}

// Launch rows [first, first + n) of driver `d`'s pinned tap at `arena`, read through `copy`: each tap buffer's rows
// collapsed (dw::collapse_hc_rows) and placed a row at a time in target order, {n, taps * hidden} BF16 (main_proj's
// input). Refuses a driver with no tap, rows past its launch rows or a buffer not hc x hidden BF16 a row.
inline bool read_hidden_tap(const dw::RankDriver& d, uint64_t arena, uint32_t first, uint32_t n,
                            const dw::HostCopy& copy, std::vector<uint16_t>& out, std::string& err) {
    const uint32_t hc = d.graph().spec().residual.hc_mult, hidden = d.graph().spec().hidden_size;
    const size_t   taps = d.tap_buffers().size(), row = size_t(hc) * hidden * 2u;
    if (taps == 0u || !copy || n == 0u || first + n > d.rows()) {
        return (err = "hidden tap rows " + std::to_string(first) + " + " + std::to_string(n) + " of " +
                      std::to_string(d.rows()) + " (" + std::to_string(taps) + " taps)",
                false);
    }
    out.assign(size_t(n) * taps * hidden, 0u);
    for (size_t t = 0; t < taps; ++t) {
        const act::PlannedBuffer* b = d.activation_plan().find(d.tap_buffers()[t]);
        if (b == nullptr || b->bytes != row * d.rows()) return (err = "tap " + d.tap_buffers()[t] + " off shape", false);
        std::vector<uint8_t>  raw(row * n);
        std::vector<uint16_t> one;
        if (!copy(arena + b->offset + row * first, raw.data(), raw.size(), false, &err) ||
            !dw::collapse_hc_rows(raw.data(), raw.size(), n, hc, hidden, one, &err)) {
            return (err = "tap " + d.tap_buffers()[t] + ": " + err, false);
        }
        for (size_t j = 0; j < n; ++j) {
            std::copy_n(one.begin() + std::ptrdiff_t(j * hidden), hidden,
                        out.begin() + std::ptrdiff_t((j * taps + t) * hidden));
        }
    }
    return true;
}

// Fast double-buffered card path for read_hidden_tap: pipelines <=8 MiB async D2H PDMAs into the two halves of
// pinned 16 MiB scratch_host_ptr() with AVX-512 collapse_hc_rows for all chunk sizes (n=1..2048+), avoiding heap
// allocs and pageable memcpy even when a full tap exceeds scratch_bytes().
inline bool read_hidden_tap_card(ct::Card& card, const dw::RankDriver& d, uint64_t arena, uint32_t first, uint32_t n,
                                 std::vector<uint16_t>& out, std::string& err) {
    const uint32_t hc = d.graph().spec().residual.hc_mult, hidden = d.graph().spec().hidden_size;
    const size_t   taps = d.tap_buffers().size(), row = size_t(hc) * hidden * 2u;
    if (taps == 0u || n == 0u || first + n > d.rows()) {
        return (err = "hidden tap rows " + std::to_string(first) + " + " + std::to_string(n) + " of " +
                      std::to_string(d.rows()) + " (" + std::to_string(taps) + " taps)",
                false);
    }
    const size_t total_bytes = row * n;
    auto&        dev         = card.dev();
    out.resize(size_t(n) * taps * hidden);
    thread_local std::vector<uint16_t> one;

    const size_t half_bytes = (dev.scratch_bytes() / 2u) & ~size_t(4095u);
    const bool   can_pipe   = dev.scratch_host_ptr() != nullptr && dev.scratch_dev_va() != 0ULL && half_bytes >= row;
    if (can_pipe) {
        const uint32_t chunk_rows = std::min<uint32_t>(n, static_cast<uint32_t>(half_bytes / row));
        struct TapJob {
            size_t   tap_idx = 0u;
            uint32_t row_off = 0u;
            uint32_t cnt     = 0u;
            uint64_t src_va  = 0ULL;
            size_t   bytes   = 0u;
        };
        std::vector<TapJob> jobs;
        jobs.reserve(taps * ((size_t(n) + chunk_rows - 1u) / chunk_rows));
        for (size_t t = 0u; t < taps; ++t) {
            const act::PlannedBuffer* b = d.activation_plan().find(d.tap_buffers()[t]);
            if (b == nullptr || b->bytes != row * d.rows()) {
                return (err = "tap " + d.tap_buffers()[t] + " off shape", false);
            }
            for (uint32_t off = 0u; off < n; off += chunk_rows) {
                const uint32_t cnt = std::min<uint32_t>(chunk_rows, n - off);
                jobs.push_back(TapJob{t, off, cnt, arena + b->offset + row * (first + off), row * cnt});
            }
        }
        const auto*    sb         = static_cast<const uint8_t*>(dev.scratch_host_ptr());
        const uint64_t s_dev      = dev.scratch_dev_va();
        const size_t   buf_off[2] = {0u, half_bytes};
        uint64_t       tgt[2]     = {0ULL, 0ULL};
        if (!dev.submit_pdma_async(::ge::kPdmaDev2Host, s_dev + buf_off[0], jobs[0].src_va, jobs[0].bytes, &tgt[0],
                                   &err)) {
            return (err = "tap " + d.tap_buffers()[jobs[0].tap_idx] + ": " + err, false);
        }
        for (size_t i = 0u; i < jobs.size(); ++i) {
            const size_t cur = i & 1u;
            if (!dev.wait_pdma_cg(::ge::kPdmaDev2Host, tgt[cur], 5000.0, &err)) {
                return (err = "tap " + d.tap_buffers()[jobs[i].tap_idx] + ": " + err, false);
            }
            bool next_inflight = false;
            if (i + 1u < jobs.size()) {
                const size_t nxt = (i + 1u) & 1u;
                if (!dev.submit_pdma_async(::ge::kPdmaDev2Host, s_dev + buf_off[nxt], jobs[i + 1u].src_va,
                                           jobs[i + 1u].bytes, &tgt[nxt], &err)) {
                    return (err = "tap " + d.tap_buffers()[jobs[i + 1u].tap_idx] + ": " + err, false);
                }
                next_inflight = true;
            }
            if (!dw::collapse_hc_rows(sb + buf_off[cur], jobs[i].bytes, jobs[i].cnt, hc, hidden, one, &err)) {
                if (next_inflight) {
                    std::string drain_err;
                    (void)dev.wait_pdma_cg(::ge::kPdmaDev2Host, tgt[(i + 1u) & 1u], 5000.0, &drain_err);
                }
                return (err = "tap " + d.tap_buffers()[jobs[i].tap_idx] + ": " + err, false);
            }
            const size_t t = jobs[i].tap_idx;
            for (uint32_t j = 0u; j < jobs[i].cnt; ++j) {
                std::memcpy(out.data() + ((size_t(jobs[i].row_off) + j) * taps + t) * hidden,
                            one.data() + size_t(j) * hidden, size_t(hidden) * 2u);
            }
        }
        return true;
    }

    std::vector<uint8_t> raw(total_bytes);
    for (size_t t = 0; t < taps; ++t) {
        const act::PlannedBuffer* b = d.activation_plan().find(d.tap_buffers()[t]);
        if (b == nullptr || b->bytes != row * d.rows()) return (err = "tap " + d.tap_buffers()[t] + " off shape", false);
        if (!card.get(arena + b->offset + row * first, raw.data(), total_bytes, err)) {
            return (err = "tap " + d.tap_buffers()[t] + ": " + err, false);
        }
        if (!dw::collapse_hc_rows(raw.data(), total_bytes, n, hc, hidden, one, &err)) {
            return (err = "tap " + d.tap_buffers()[t] + ": " + err, false);
        }
        for (size_t j = 0; j < n; ++j) {
            std::memcpy(out.data() + (j * taps + t) * hidden, one.data() + j * hidden, size_t(hidden) * 2u);
        }
    }
    return true;
}

// ---- DSpark / MTP plans and steps (Config::mtp; setup_mtp, mtp_commit, mtp_draft) ----
//
// Every stage keeps its own window ring a chat slot (mtp::kDefaultMtpRingSize rows, position p at row p % ring), its
// KV committed from the hidden tap of kept positions (mtp_commit) and read by the draft block (mtp_draft) through a
// mode 3 list of ring rows (dw::MtpRing::draft_lists): the window's committed rows, then every draft row, whose KV
// the draft step writes into the ring before its attention reads it. A draft row never commits: the host ring
// (dw::MtpRing) leaves its row out of every later list until a commit of that position overwrites it, so taking a
// rejected draft back writes nothing on the card.

// The rings of every chat slot on the stage layers of `draft` (dw::mtp_kv_layout), one pool from `take`, paged
// (dw::page_slots), with the rank's RoPE tables (the stages read the window rope class the backbone uploaded).
inline bool mtp_rings(const Rank& r, const ge::LayerGraph& draft, const TakeFn& take, MtpRank& m, std::string& err) {
    std::vector<dw::DenseKvVa> layers;
    if (!dw::mtp_kv_layout(draft, dw::mtp::kDefaultMtpRingSize, layers, m.pool, &err)) return false;
    const uint64_t bytes = uint64_t(m.pool.rows) * layers.front().kv_row * 2u * slots_of(r);
    m.pool_va            = take(bytes);
    if (m.pool_va == 0u) return (err = "DSpark rings of " + std::to_string(bytes) + " B: " + err, false);
    m.views      = dw::StepViews{};
    m.views.rope = r.views.rope;
    for (size_t i = 0; i < layers.size(); ++i) {
        dw::DenseKvVa kv = layers[i];
        kv.pool_va       = m.pool_va;
        kv.cache_va      = m.pool_va + uint64_t(m.pool.ring_row[i]) * kv.kv_row * 2u;
        m.views.kv.push_back(kv);
    }
    dw::page_slots(m.views, slots_of(r));
    return true;
}

// A plan's views of `rows` launch rows from the rings' `m.views`: its own read tables a stage, and one seq_meta and one
// list buffer every stage reads (the stages attend the same ring rows).
inline bool mtp_plan_views(const MtpRank& m, uint32_t rows, const TakeFn& take, dw::StepViews& out, std::string& err) {
    out = m.views;
    if (out.kv.empty() || rows == 0u) return (err = "DSpark plan views: no rings or no rows", false);
    const uint64_t meta = take(kSeqMetaBytes * rows), list = take(uint64_t(out.kv.front().list_width) * 4u * rows);
    for (dw::DenseKvVa& kv : out.kv) {
        kv.table_rows = rows;
        kv.block_va   = take(uint64_t(kv.read_blocks) * 4u * rows);
        kv.meta_va    = meta;
        kv.mask_va    = list;
        if (kv.block_va == 0u || meta == 0u || list == 0u) return (err = "DSpark plan tables: " + err, false);
    }
    return true;
}

// Plan `p` (its driver compiled) on the rank: the rank's kernels, its views, the step planned over the rank's weights
// (every DSpark slot bound at upload, mtp_slots) and MME templates.
inline bool plan_mtp(const Rank& r, const MtpRank& m, const TakeFn& take, MtpPlan& p, std::string& err) {
    p.rows = p.driver.rows();
    return p.driver.share_kernels(r.driver, &err) && mtp_plan_views(m, p.rows, take, p.views, err) &&
           p.driver.plan(r.addrs, dw::external_views(p.views), &err) && p.driver.cache_mme(&err);
}

// The rings as the host drafter reads them (dw::MtpRing defaults, kMtpListWidth): every stage's window, ring rows and
// list width; refused naming the stage layer otherwise, at setup instead of on the first draft.
inline bool mtp_shape_ok(const MtpRank& m, std::string& err) {
    const dw::MtpRing host;
    for (const dw::DenseKvVa& kv : m.views.kv) {
        if (kv.window != host.window() || kv.ring != host.ring() || kv.list_width != kMtpListWidth) {
            return (err = "DSpark stage layer " + std::to_string(kv.layer) + ": window " + std::to_string(kv.window) +
                          ", ring " + std::to_string(kv.ring) + ", list " + std::to_string(kv.list_width) +
                          "; the host drafter reads " + std::to_string(host.window()) + ", " +
                          std::to_string(host.ring()) + ", " + std::to_string(kMtpListWidth),
                    false);
        }
    }
    return !m.views.kv.empty() || (err = "DSpark: no stage ring", false);
}

// Every DSpark plan of the rank (`one` its one row options): the draft plan first (its graph lays out the rings, then
// mtp_rings, checked by mtp_shape_ok), then the commit plans by kMtpCommitRows, each planned (plan_mtp). `take` gives
// zeroed device memory.
inline bool build_mtp(Rank& r, const dw::DriverOptions& one, const TakeFn& take, MtpRank& m, std::string& err) {
    m.draft = std::make_unique<MtpPlan>();
    if (!m.draft->driver.compile(mtp_options(one, dw::GraphKind::MtpDraft, kMtpDraftRows), &err) ||
        !mtp_rings(r, m.draft->driver.graph(), take, m, err) || !mtp_shape_ok(m, err) ||
        !plan_mtp(r, m, take, *m.draft, err)) {
        return (err = "DSpark draft plan: " + err, false);
    }
    for (const uint32_t rows : kMtpDraftBatchRows) {
        m.batch_drafts.push_back(std::make_unique<MtpPlan>());
        if (!m.batch_drafts.back()->driver.compile(mtp_options(one, dw::GraphKind::MtpDraft, rows), &err) ||
            !plan_mtp(r, m, take, *m.batch_drafts.back(), err)) {
            return (err = "DSpark " + std::to_string(rows) + " row batch draft plan: " + err, false);
        }
    }
    for (const uint32_t rows : kMtpCommitRows) {
        m.commits.push_back(std::make_unique<MtpPlan>());
        if (!m.commits.back()->driver.compile(mtp_options(one, dw::GraphKind::MtpCommit, rows), &err) ||
            !plan_mtp(r, m, take, *m.commits.back(), err)) {
            return (err = "DSpark " + std::to_string(rows) + " row commit plan: " + err, false);
        }
    }
    return true;
}

// The serving fast path and an arena on the card for plan `p`.
inline bool arm_mtp(Rank& r, MtpPlan& p, std::string& err) {
    if (!p.driver.enable_fast_path(dw::fast_path_from_env(ct::host_copy(r.card)), &err)) return false;
    p.arena = r.card.alloc(p.driver.activation_plan().arena_bytes, err);
    return p.arena != 0u || (err = "DSpark arena: " + err, false);
}

inline bool setup_mtp(Rank& r, const ge::SramWindow& win, std::string& err) {
    auto         m    = std::make_unique<MtpRank>();
    const TakeFn take = [&r, &err](uint64_t bytes) { return ct::put_new(r.card, Bytes(size_t(bytes), 0u), err); };
    if (!build_mtp(r, options(r, win), take, *m, err) || !arm_mtp(r, *m->draft, err)) return false;
    for (const std::unique_ptr<MtpPlan>& bd : m->batch_drafts) {
        if (!arm_mtp(r, *bd, err)) return false;
    }
    for (const std::unique_ptr<MtpPlan>& c : m->commits) {
        if (!arm_mtp(r, *c, err)) return false;
    }
    std::printf("[INFO] rank %u DSpark planned: draft %zu records (arena %llu B, batch drafts up to %u rows), commits of %u to %u rows, rings %llu "
                "B for %u slots\n",
                r.rank, m->draft->driver.trace().ops.size(),
                static_cast<unsigned long long>(m->draft->driver.activation_plan().arena_bytes),
                kMtpDraftBatchRows.back(), kMtpCommitRows.front(),
                kMtpCommitRows.back(),
                static_cast<unsigned long long>(uint64_t(m->pool.rows) * m->views.kv.front().kv_row * 2u * slots_of(r)),
                slots_of(r));
    r.mtp = std::move(m);
    return true;
}

// The draft plan of the fewest rows holding `total_rows`; nullptr past the largest.
inline MtpPlan* draft_plan(MtpRank& m, uint32_t total_rows) {
    if (m.draft != nullptr && m.draft->rows >= total_rows) return m.draft.get();
    for (const std::unique_ptr<MtpPlan>& p : m.batch_drafts) {
        if (p->rows >= total_rows) return p.get();
    }
    return nullptr;
}

// The commit plan of the fewest rows holding `n` rows; nullptr past the largest.
inline MtpPlan* commit_plan(MtpRank& m, uint32_t n) {
    for (const std::unique_ptr<MtpPlan>& p : m.commits) {
        if (p->rows >= n) return p.get();
    }
    return nullptr;
}

// The identity pre mix of one row (model.py make_identity_pre_mix: copy 0), as text_row gives it.
inline Bytes identity_pre(uint32_t hc) {
    std::vector<float> pre(std::max(1u, hc), 0.0f);
    pre[0] = 1.0f;
    return raw_bytes(pre);
}

// The step inputs of a commit of `n` rows (n >= 1) of chat slot `slot` from position `first` on plan `p`: direct flat
// packing (avoids per-row Inputs maps and merge_rows allocations).
inline bool mtp_commit_inputs(const MtpPlan& p, uint32_t hc, uint32_t slot, int32_t first, uint32_t n,
                              const uint16_t* tap, Inputs& in, std::string& err) {
    const size_t width = dw::mtp::kDefaultMtpConcatHidden;
    if (n == 0u || n > p.rows || tap == nullptr) {
        return (err = "DSpark commit of " + std::to_string(n) + " rows on a plan of " + std::to_string(p.rows), false);
    }
    const uint32_t rows   = p.rows;
    const uint32_t hc_eff = std::max(1u, hc);
    const act::PlannedBuffer* pre_pb = p.driver.activation_plan().find("step.ffn_pre");
    const size_t pre_rows = (pre_pb != nullptr && pre_pb->bytes == size_t(hc_eff) * 4u) ? 1u : size_t(rows);
    Bytes tap_b(size_t(rows) * width * 2u);
    Bytes pos_b(size_t(rows) * 4u);
    Bytes slot_b(size_t(rows) * 4u);
    Bytes pre_b(pre_rows * hc_eff * 4u, 0u);
    auto* pos_i  = reinterpret_cast<int32_t*>(pos_b.data());
    auto* slot_i = reinterpret_cast<int32_t*>(slot_b.data());
    auto* pre_f  = reinterpret_cast<float*>(pre_b.data());
    for (uint32_t j = 0; j < rows; ++j) {
        const uint32_t k = std::min(j, n - 1u);
        std::memcpy(tap_b.data() + size_t(j) * width * 2u, tap + size_t(k) * width, width * 2u);
        pos_i[j]  = first + int32_t(k);
        slot_i[j] = int32_t(slot);
    }
    // step.ffn_pre is row-fastest {pre_rows, hc} (copy 0 = 1.0f, copies 1..hc-1 = 0.0f).
    for (size_t j = 0; j < pre_rows; ++j) pre_f[j] = 1.0f;
    in.clear();
    in["step.tap"]       = std::move(tap_b);
    in["step.positions"] = std::move(pos_b);
    in["step.row_slots"] = std::move(slot_b);
    in["step.ffn_pre"]   = std::move(pre_b);
    return true;
}

// The step inputs of the draft block at position `p` of chat slot `slot` on plan `d`: the anchor then the noise ids
// (mtp::build_draft_input_tokens), at positions p .. p + rows - 1, each a text row (text_row).
inline bool mtp_draft_inputs(const MtpPlan& d, uint32_t hc, uint32_t slot, int32_t p, int32_t anchor, Inputs& in,
                             std::string& err) {
    std::vector<int32_t> tokens;
    mtp::build_draft_input_tokens(anchor, d.rows, tokens);
    std::vector<Inputs> per_row(d.rows);
    for (uint32_t j = 0; j < d.rows; ++j) per_row[j] = text_row(d.views, hc, p + int32_t(j), tokens[j], slot);
    return merge_rows(per_row, d.driver.activation_plan(), in, err);
}

// Plan `p`'s read tables pointed at chat slot `slot` for every launch row (dw::batch_slot_tables), cached per slot and
// uploaded via batched async PDMA (fixes 100% miss rate and 48 sync PDMAs/step on B=8 MTP).
inline bool mtp_tables(Rank& r, MtpPlan& p, uint32_t slot, std::string& err) {
    if (p.table_slot == int64_t(slot)) return true;
    auto it = p.slot_tables_cache.find(slot);
    if (it == p.slot_tables_cache.end()) {
        std::vector<dw::TableWrite> writes;
        if (!dw::batch_slot_tables(p.views, r.mtp->pool, std::vector<int32_t>(p.rows, int32_t(slot)), writes, &err)) {
            return false;
        }
        it = p.slot_tables_cache.emplace(slot, std::move(writes)).first;
    }
    std::vector<ct::Card::PutSlice> slices;
    slices.reserve(it->second.size());
    for (const dw::TableWrite& w : it->second) {
        if (!w.values.empty()) slices.push_back(ct::Card::PutSlice{w.va, w.values.data(), w.values.size() * 4u});
    }
    if (!r.card.put_batch(slices, err)) return (err = "DSpark tables: " + err, false);
    p.table_slot = slot;
    p.table_slots.clear();
    return true;
}

// Mixed-slot read tables for a batched DSpark draft plan (caches last `row_slots` pattern, uploads via 1 async PDMA).
inline bool mtp_batch_tables(Rank& r, MtpPlan& p, const std::vector<int32_t>& row_slots, std::string& err) {
    if (p.table_slots == row_slots) return true;
    if (!dw::batch_slot_tables(p.views, r.mtp->pool, row_slots, p.table_bufs, &err)) return false;
    std::vector<ct::Card::PutSlice> slices;
    slices.reserve(p.table_bufs.size());
    for (const dw::TableWrite& w : p.table_bufs) {
        if (!w.values.empty()) slices.push_back(ct::Card::PutSlice{w.va, w.values.data(), w.values.size() * 4u});
    }
    if (!r.card.put_batch(slices, err)) return (err = "DSpark batch tables: " + err, false);
    p.table_slots = row_slots;
    p.table_slot  = -1;
    return true;
}

// Batched multi-slot hidden tap commit: packs up to `kMtpCommitRows.back()` (64) mixed-slot `{slot, pos, tap}` rows
// into one flat launch (padding rows get pos=-1, slot=-1 so kv_win_write and rope skip them safely).
inline bool mtp_commit_batch(Rank& r, const std::vector<MtpCommitRow>& items, std::string& err) {
    if (items.empty()) return true;
    MtpPlan* p = r.mtp == nullptr ? nullptr : commit_plan(*r.mtp, uint32_t(items.size()));
    if (p == nullptr) {
        return (err = "DSpark batch commit of " + std::to_string(items.size()) + " rows has no plan", false);
    }
    const size_t width  = dw::mtp::kDefaultMtpConcatHidden;
    const uint32_t rows = p->rows;
    const uint32_t hc_eff = std::max(1u, p->driver.graph().spec().residual.hc_mult);
    const act::PlannedBuffer* pre_pb = p->driver.activation_plan().find("step.ffn_pre");
    const size_t pre_rows = (pre_pb != nullptr && pre_pb->bytes == size_t(hc_eff) * 4u) ? 1u : size_t(rows);
    Inputs& in = p->cached_in;
    Bytes& tap_b  = in["step.tap"];
    Bytes& pos_b  = in["step.positions"];
    Bytes& slot_b = in["step.row_slots"];
    Bytes& pre_b  = in["step.ffn_pre"];
    const size_t tap_need  = size_t(rows) * width * 2u;
    const size_t pos_need  = size_t(rows) * 4u;
    const size_t pre_need  = pre_rows * hc_eff * 4u;
    if (tap_b.size() != tap_need) tap_b.assign(tap_need, 0u);
    if (pos_b.size() != pos_need) pos_b.resize(pos_need);
    if (slot_b.size() != pos_need) slot_b.resize(pos_need);
    if (pre_b.size() != pre_need) {
        pre_b.assign(pre_need, 0u);
        auto* pre_f = reinterpret_cast<float*>(pre_b.data());
        for (size_t j = 0; j < pre_rows; ++j) pre_f[j] = 1.0f;
    }
    auto* pos_i  = reinterpret_cast<int32_t*>(pos_b.data());
    auto* slot_i = reinterpret_cast<int32_t*>(slot_b.data());
    for (uint32_t j = 0; j < rows; ++j) {
        if (j < items.size()) {
            if (items[j].tap == nullptr) return (err = "DSpark batch commit missing tap pointer", false);
            std::memcpy(tap_b.data() + size_t(j) * width * 2u, items[j].tap, width * 2u);
            pos_i[j]  = items[j].position;
            slot_i[j] = int32_t(items[j].slot);
        } else {
            pos_i[j]  = -1;
            slot_i[j] = -1;
        }
    }
    return execute_on(r, p->driver, p->arena, in, collective_on(r, p->driver, p->arena), err);
}

// Direct flat step input packing for a batched multi-slot DSpark draft launch (avoids per-row maps & merge_rows).
inline bool mtp_draft_batch_inputs(const MtpPlan& d, uint32_t hc, uint32_t slots,
                                   const std::vector<MtpDraftItem>& items, Inputs& in, std::string& err) {
    const uint32_t rows   = d.rows;
    const uint32_t hc_eff = std::max(1u, hc);
    const size_t   active = items.size() * size_t(kMtpDraftRows);
    if (active == 0u || active > rows) {
        return (err = "DSpark batch draft of " + std::to_string(active) + " rows past plan " + std::to_string(rows),
                false);
    }
    const auto& plan = d.driver.activation_plan();
    Bytes tok_b(size_t(rows) * 4u, 0u);
    Bytes pos_b(size_t(rows) * 4u);
    Bytes slot_b(size_t(rows) * 4u);
    auto* tok_i  = reinterpret_cast<int32_t*>(tok_b.data());
    auto* pos_i  = reinterpret_cast<int32_t*>(pos_b.data());
    auto* slot_i = reinterpret_cast<int32_t*>(slot_b.data());
    for (size_t idx = 0u; idx < items.size(); ++idx) {
        const size_t base = idx * size_t(kMtpDraftRows);
        for (uint32_t j = 0u; j < kMtpDraftRows; ++j) {
            tok_i[base + j]  = (j == 0u) ? items[idx].anchor : mtp::kDefaultNoiseId;
            pos_i[base + j]  = items[idx].position + int32_t(j);
            slot_i[base + j] = int32_t(items[idx].slot);
        }
    }
    for (size_t r = active; r < rows; ++r) {
        tok_i[r]  = 0;
        pos_i[r]  = -1;
        slot_i[r] = int32_t(slots);
    }
    in.clear();
    for (const act::PlannedBuffer& pb : plan.buffers) {
        if (pb.kind != act::Role::StepIn) continue;
        if (pb.name == "step.token_ids") {
            in[pb.name] = std::move(tok_b);
        } else if (pb.name == "step.positions") {
            in[pb.name] = std::move(pos_b);
        } else if (pb.name == "step.row_slots") {
            in[pb.name] = std::move(slot_b);
        } else if (pb.name == "step.ffn_pre") {
            const size_t pre_rows = (pb.bytes == size_t(hc_eff) * 4u) ? 1u : size_t(rows);
            Bytes pre_b(pre_rows * hc_eff * 4u, 0u);
            auto* pre_f = reinterpret_cast<float*>(pre_b.data());
            for (size_t j = 0u; j < pre_rows; ++j) pre_f[j] = 1.0f;
            in[pb.name] = std::move(pre_b);
        } else {
            in[pb.name] = Bytes(pb.bytes, 0u);
        }
    }
    return true;
}

// `n` hidden tap rows (`tap`, {n, taps x hidden} BF16) of chat slot `slot` from position `first` committed into
// every stage's ring: one launch of the smallest commit plan holding them (at most the largest).
inline bool mtp_commit(Rank& r, uint32_t slot, int32_t first, uint32_t n, const uint16_t* tap, std::string& err) {
    MtpPlan* p = r.mtp == nullptr ? nullptr : commit_plan(*r.mtp, n);
    if (p == nullptr) return (err = "DSpark commit of " + std::to_string(n) + " rows has no plan", false);
    Inputs         in;
    const uint32_t hc = p->driver.graph().spec().residual.hc_mult;
    return mtp_tables(r, *p, slot, err) && mtp_commit_inputs(*p, hc, slot, first, n, tap, in, err) &&
           execute_on(r, p->driver, p->arena, in, collective_on(r, p->driver, p->arena), err);
}

// Every rank's draft logits shard (`shards` in rank order, kMtpDraftRows rows of its vocab shard, row major as
// step.logits holds them, logit_row) joined into each draft row's whole vocab of `vocab` logits.
inline bool gather_draft_rows(const std::vector<std::vector<float>>& shards, size_t vocab,
                              std::vector<std::vector<float>>& out, std::string& err) {
    out.assign(kMtpDraftRows, {});
    for (size_t rank = 0; rank < shards.size(); ++rank) {
        const std::vector<float>& s   = shards[rank];
        uint64_t                  off = 0u, len = 0u;
        if (s.empty() || !logit_row(s.size() * 4u, kMtpDraftRows, 0u, off, len)) {
            return (err = "rank " + std::to_string(rank) + " returned " + std::to_string(s.size()) +
                          " draft logits, not " + std::to_string(kMtpDraftRows) + " rows",
                    false);
        }
        for (size_t j = 0; j < kMtpDraftRows; ++j) {
            const auto from = s.begin() + std::ptrdiff_t(j * len / 4u);
            out[j].insert(out[j].end(), from, from + std::ptrdiff_t(len / 4u));
        }
    }
    return out.front().size() == vocab ||
           (err = "draft rows gathered " + std::to_string(out.front().size()) + " logits, not the vocab " +
                  std::to_string(vocab),
            false);
}

// The greedy Markov walk (mtp::greedy_markov_walk_candidates) of up to `depth` drafts after `anchor` over the top `k`
// logits of each draft row of `rows` (whole vocab rows): the reference's argmax of a row's logits plus the Markov
// head's pair term, over its candidates.
inline std::vector<int32_t> mtp_walk(const mtp::MtpConfig& cfg, const banz::spec::PairTables& pairs,
                                     const std::vector<std::vector<float>>& rows, int32_t anchor, uint32_t depth,
                                     uint32_t k) {
    const uint32_t       steps = std::min(depth, uint32_t(rows.size()));
    std::vector<int32_t> ids(size_t(steps) * k, -1), top;
    std::vector<float>   unary(size_t(steps) * k, -std::numeric_limits<float>::infinity()), vals;
    for (uint32_t s = 0u; s < steps; ++s) {
        dw::top_candidates(rows[s], k, top, vals);
        std::copy(top.begin(), top.end(), ids.begin() + std::ptrdiff_t(size_t(s) * k));
        std::copy(vals.begin(), vals.end(), unary.begin() + std::ptrdiff_t(size_t(s) * k));
    }
    if (steps == 0u || k == 0u) return {};
    return mtp::greedy_markov_walk_candidates(cfg, pairs, ids.data(), unary.data(), k, steps, anchor).tokens;
}

// Zero-copy sharded Markov walk directly over per-rank draft logit shards (bit-identical to
// gather_draft_rows + mtp_walk without allocating/copying 5.2 MiB per draft step).
inline bool mtp_walk_sharded(const mtp::MtpConfig& cfg, const banz::spec::PairTables& pairs,
                             const std::vector<std::vector<float>>& shards, size_t vocab, int32_t anchor,
                             uint32_t depth, uint32_t k, std::vector<int32_t>& out, std::string& err) {
    out.clear();
    if (shards.empty()) return (err = "no draft shards", false);
    std::vector<size_t> shard_elems(shards.size(), 0u);
    size_t total_vocab = 0u;
    for (size_t rank = 0u; rank < shards.size(); ++rank) {
        const std::vector<float>& s = shards[rank];
        uint64_t off = 0u, len = 0u;
        if (s.empty() || !logit_row(s.size() * 4u, kMtpDraftRows, 0u, off, len)) {
            return (err = "rank " + std::to_string(rank) + " returned " + std::to_string(s.size()) +
                          " draft logits, not " + std::to_string(kMtpDraftRows) + " rows",
                    false);
        }
        shard_elems[rank] = size_t(len / 4u);
        total_vocab += shard_elems[rank];
    }
    if (total_vocab != vocab) {
        return (err = "draft rows gathered " + std::to_string(total_vocab) + " logits, not the vocab " +
                      std::to_string(vocab),
                false);
    }
    const uint32_t steps = std::min(depth, kMtpDraftRows);
    if (steps == 0u || k == 0u) return true;

    struct Cand {
        float   val;
        int32_t id;
    };
    const auto worse = [](const Cand& a, const Cand& b) noexcept {
        return a.val > b.val || (a.val == b.val && a.id < b.id);
    };
    const auto better = [](const Cand& a, const Cand& b) noexcept {
        return a.val > b.val || (a.val == b.val && a.id < b.id);
    };
    std::vector<int32_t> ids(size_t(steps) * k, -1);
    std::vector<float>   unary(size_t(steps) * k, -std::numeric_limits<float>::infinity());
    std::vector<Cand>    heap;
    heap.reserve(k);

    for (uint32_t s = 0u; s < steps; ++s) {
        heap.clear();
        size_t base_id = 0u;
        for (size_t rank = 0u; rank < shards.size(); ++rank) {
            const size_t n = shard_elems[rank];
            const float* row = shards[rank].data() + size_t(s) * n;
            for (size_t i = 0u; i < n; ++i) {
                const float x = row[i];
                if (!std::isfinite(x)) continue;
                const int32_t id = static_cast<int32_t>(base_id + i);
                if (heap.size() < k) {
                    heap.push_back(Cand{x, id});
                    if (heap.size() == k) std::make_heap(heap.begin(), heap.end(), worse);
                } else {
                    const Cand& worst = heap.front();
                    if (x > worst.val || (x == worst.val && id < worst.id)) {
                        std::pop_heap(heap.begin(), heap.end(), worse);
                        heap.back() = Cand{x, id};
                        std::push_heap(heap.begin(), heap.end(), worse);
                    }
                }
            }
            base_id += n;
        }
        std::sort(heap.begin(), heap.end(), better);
        const size_t row_off = size_t(s) * k;
        for (size_t i = 0u; i < heap.size(); ++i) {
            ids[row_off + i]   = heap[i].id;
            unary[row_off + i] = heap[i].val;
        }
    }
    out = mtp::greedy_markov_walk_candidates(cfg, pairs, ids.data(), unary.data(), k, steps, anchor).tokens;
    return true;
}

// Per-rank top-k draft candidates (computed in parallel across TP rank threads directly over the pinned
// scratch_host_ptr() D2H buffer, avoiding full 5.2 MiB host gather & single-threaded 5.17M-float scan).
struct MtpCand {
    float   val = -std::numeric_limits<float>::infinity();
    int32_t id  = -1;
};

struct RankMtpTopK {
    uint32_t             shard_elems = 0u;
    uint32_t             k           = 0u;
    uint32_t             num_rows    = kMtpDraftRows;
    std::vector<MtpCand> rows;  // [num_rows * k], padded with id = -1 when < k finite entries
};

inline void extract_rank_mtp_topk_rows(const float* logits, uint32_t num_rows, size_t shard_elems, uint32_t k,
                                       RankMtpTopK& out, const uint8_t* row_mask = nullptr) {
    out.shard_elems = static_cast<uint32_t>(shard_elems);
    out.k           = k;
    out.num_rows    = num_rows;
    out.rows.assign(size_t(num_rows) * k, MtpCand{});
    if (k == 0u || shard_elems == 0u || num_rows == 0u) return;
    const auto worse = [](const MtpCand& a, const MtpCand& b) noexcept {
        return a.val > b.val || (a.val == b.val && a.id < b.id);
    };
    std::vector<MtpCand> heap;
    heap.reserve(k);
    for (uint32_t s = 0u; s < num_rows; ++s) {
        if (row_mask != nullptr && row_mask[s] == 0u) continue;
        heap.clear();
        const float* row = logits + size_t(s) * shard_elems;
        size_t i = 0u;
        for (; i < shard_elems && heap.size() < k; ++i) {
            const float x = row[i];
            if (!std::isfinite(x)) continue;
            heap.push_back(MtpCand{x, static_cast<int32_t>(i)});
        }
        if (heap.size() == k) {
            std::make_heap(heap.begin(), heap.end(), worse);
            float min_val = heap.front().val;
#if defined(__AVX2__)
            __m256 vmin = _mm256_set1_ps(min_val);
            for (; i + 8u <= shard_elems; i += 8u) {
                const __m256 v = _mm256_loadu_ps(row + i);
                // Ordered >= (GE_OQ) selects only finite/inf lanes with x >= min_val (skips x < min_val, -inf, NaN).
                int mask = _mm256_movemask_ps(_mm256_cmp_ps(v, vmin, _CMP_GE_OQ));
                while (mask != 0) {
                    const int bit = __builtin_ctz(static_cast<unsigned>(mask));
                    mask &= (mask - 1);
                    const size_t idx = i + static_cast<size_t>(bit);
                    const float x = row[idx];
                    if (!std::isfinite(x)) continue;
                    const int32_t id = static_cast<int32_t>(idx);
                    const MtpCand& worst = heap.front();
                    if (x > worst.val || (x == worst.val && id < worst.id)) {
                        std::pop_heap(heap.begin(), heap.end(), worse);
                        heap.back() = MtpCand{x, id};
                        std::push_heap(heap.begin(), heap.end(), worse);
                        min_val = heap.front().val;
                        vmin = _mm256_set1_ps(min_val);
                    }
                }
            }
#endif
            for (; i < shard_elems; ++i) {
                const float x = row[i];
                // Single-compare fast reject skips x < min_val, -inf, and NaN (~99.8% of vocab).
                if (!(x >= min_val)) continue;
                if (!std::isfinite(x)) continue;
                const int32_t id = static_cast<int32_t>(i);
                const MtpCand& worst = heap.front();
                if (x > worst.val || (x == worst.val && id < worst.id)) {
                    std::pop_heap(heap.begin(), heap.end(), worse);
                    heap.back() = MtpCand{x, id};
                    std::push_heap(heap.begin(), heap.end(), worse);
                    min_val = heap.front().val;
                }
            }
        }
        MtpCand* dst = out.rows.data() + size_t(s) * k;
        for (size_t j = 0u; j < heap.size(); ++j) dst[j] = heap[j];
    }
}

inline void extract_rank_mtp_topk(const float* logits, size_t shard_elems, uint32_t k, RankMtpTopK& out) {
    extract_rank_mtp_topk_rows(logits, kMtpDraftRows, shard_elems, k, out);
}

inline bool mtp_walk_topk_slice(const mtp::MtpConfig& cfg, const banz::spec::PairTables& pairs,
                                const std::vector<RankMtpTopK>& parts, uint32_t row_offset, size_t vocab,
                                int32_t anchor, uint32_t depth, uint32_t k, const banz::spec::SampleShape& shape,
                                banz::spec::DrawKey key, uint64_t base_pos, mtp::MarkovWalkResult& out,
                                std::string& err) {
    out = mtp::MarkovWalkResult{};
    if (parts.empty()) return (err = "no draft topk parts", false);
    const uint32_t steps = std::min(depth, kMtpDraftRows);
    size_t total_vocab = 0u;
    for (size_t rank = 0u; rank < parts.size(); ++rank) {
        if (parts[rank].shard_elems == 0u || parts[rank].k != k ||
            row_offset + kMtpDraftRows > parts[rank].num_rows ||
            parts[rank].rows.size() != size_t(parts[rank].num_rows) * k) {
            return (err = "rank " + std::to_string(rank) + " returned malformed draft topk", false);
        }
        total_vocab += parts[rank].shard_elems;
    }
    if (total_vocab != vocab) {
        return (err = "draft topk covered " + std::to_string(total_vocab) + " logits, not the vocab " +
                      std::to_string(vocab),
                false);
    }
    if (steps == 0u || k == 0u) return true;
    const auto better = [](const MtpCand& a, const MtpCand& b) noexcept {
        return a.val > b.val || (a.val == b.val && a.id < b.id);
    };
    std::vector<int32_t> ids(size_t(steps) * k, -1);
    std::vector<float>   unary(size_t(steps) * k, -std::numeric_limits<float>::infinity());
    std::vector<MtpCand> merged;
    merged.reserve(parts.size() * k);
    for (uint32_t s = 0u; s < steps; ++s) {
        merged.clear();
        size_t base_id = 0u;
        for (size_t rank = 0u; rank < parts.size(); ++rank) {
            const MtpCand* src = parts[rank].rows.data() + size_t(row_offset + s) * k;
            for (uint32_t j = 0u; j < k; ++j) {
                if (src[j].id < 0) continue;
                merged.push_back(MtpCand{src[j].val, static_cast<int32_t>(base_id) + src[j].id});
            }
            base_id += parts[rank].shard_elems;
        }
        const size_t take = std::min<size_t>(k, merged.size());
        std::partial_sort(merged.begin(), merged.begin() + std::ptrdiff_t(take), merged.end(), better);
        const size_t row_off = size_t(s) * k;
        for (size_t i = 0u; i < take; ++i) {
            ids[row_off + i]   = merged[i].id;
            unary[row_off + i] = merged[i].val;
        }
    }
    out = mtp::sample_markov_walk_candidates(cfg, pairs, ids.data(), unary.data(), k, steps, anchor, shape, key,
                                             base_pos);
    return true;
}

inline bool mtp_walk_topk(const mtp::MtpConfig& cfg, const banz::spec::PairTables& pairs,
                          const std::vector<RankMtpTopK>& parts, size_t vocab, int32_t anchor,
                          uint32_t depth, uint32_t k, std::vector<int32_t>& out, std::string& err) {
    mtp::MarkovWalkResult res;
    if (!mtp_walk_topk_slice(cfg, pairs, parts, 0u, vocab, anchor, depth, k, banz::spec::SampleShape{},
                             banz::spec::DrawKey{}, 0u, res, err)) {
        return false;
    }
    out = std::move(res.tokens);
    return true;
}

// Batched multi-slot DSpark draft block: runs K slots (5*K active rows) in a single batched draft launch
// (20 or 40 rows), D2Hs only the 5*K active logit rows into scratch_host_ptr(), and extracts per-rank top-k.
inline bool mtp_draft_batch_topk(Rank& r, const std::vector<MtpDraftItem>& items, const std::vector<int32_t>& meta,
                                 const std::vector<int32_t>& list, uint32_t k, RankMtpTopK& topk_out,
                                 std::string& err) {
    if (items.empty()) return (err = "DSpark batch draft: no items", false);
    const uint32_t active_rows = uint32_t(items.size()) * kMtpDraftRows;
    MtpPlan* d = r.mtp == nullptr ? nullptr : draft_plan(*r.mtp, active_rows);
    if (d == nullptr || d->views.kv.empty()) {
        return (err = "DSpark batch draft: no plan for " + std::to_string(active_rows) + " rows", false);
    }
    const dw::DenseKvVa& kv = d->views.kv.front();
    if (meta.size() != 4u * size_t(active_rows) || list.size() != size_t(kv.list_width) * active_rows) {
        return (err = "DSpark batch draft: seq_meta or list off " + std::to_string(active_rows) + " rows", false);
    }
    auto& row_slots = d->scratch_slots;
    row_slots.assign(d->rows, -1);
    for (size_t idx = 0u; idx < items.size(); ++idx) {
        for (uint32_t j = 0u; j < kMtpDraftRows; ++j) row_slots[idx * kMtpDraftRows + j] = int32_t(items[idx].slot);
    }
    auto& pad_meta = d->scratch_meta;
    pad_meta.assign(4u * size_t(d->rows), 0);
    std::memcpy(pad_meta.data(), meta.data(), meta.size() * 4u);
    for (uint32_t row = active_rows; row < d->rows; ++row) {
        pad_meta[size_t(row) * 4u + 1u] = -1;
    }
    auto& pad_list = d->scratch_list;
    pad_list.assign(size_t(kv.list_width) * d->rows, -1);
    std::memcpy(pad_list.data(), list.data(), list.size() * 4u);

    auto& ml_slices = d->scratch_slices;
    ml_slices.clear();
    if (d->table_slots != row_slots) {
        if (!dw::batch_slot_tables(d->views, r.mtp->pool, row_slots, d->table_bufs, &err)) return false;
        for (const dw::TableWrite& w : d->table_bufs) {
            if (!w.values.empty()) ml_slices.push_back(ct::Card::PutSlice{w.va, w.values.data(), w.values.size() * 4u});
        }
    }
    ml_slices.push_back(ct::Card::PutSlice{kv.meta_va, pad_meta.data(), pad_meta.size() * 4u});
    ml_slices.push_back(ct::Card::PutSlice{kv.mask_va, pad_list.data(), pad_list.size() * 4u});
    Inputs& in = d->cached_in;
    const bool put_ok = r.card.put_batch(ml_slices, err);
    if (put_ok && d->table_slots != row_slots) {
        d->table_slots = row_slots;
        d->table_slot  = -1;
    }
    const bool ok = put_ok &&
                    mtp_draft_batch_inputs(*d, d->driver.graph().spec().residual.hc_mult, slots_of(r), items, in, err) &&
                    execute_on(r, d->driver, d->arena, in, collective_on(r, d->driver, d->arena), err);
    if (!ok) return false;
    const act::PlannedBuffer* buf = d->driver.activation_plan().find("step.logits");
    uint64_t off = 0u, len = 0u;
    if (buf == nullptr || !logit_row(buf->bytes, d->rows, 0u, off, len)) {
        return (err = "DSpark batch draft: step.logits not planned for " + std::to_string(d->rows) + " rows", false);
    }
    const size_t   shard_elems = size_t(len / 4u);
    const uint64_t copy_bytes  = uint64_t(active_rows) * len;
    auto& row_mask = d->scratch_mask;
    row_mask.assign(active_rows, 0u);
    for (size_t idx = 0u; idx < items.size(); ++idx) {
        const uint32_t keep = std::min(items[idx].depth, kMtpDraftRows);
        for (uint32_t j = 0u; j < keep; ++j) row_mask[idx * kMtpDraftRows + j] = 1u;
    }
    auto&          dev         = r.card.dev();
    if (dev.scratch_host_ptr() != nullptr && dev.scratch_dev_va() != 0ULL && copy_bytes <= dev.scratch_bytes()) {
        if (!dev.memcpy_d2h(dev.scratch_dev_va(), d->arena + buf->offset, copy_bytes, nullptr, &err)) {
            return (err = "DSpark batch draft logits read back: " + err, false);
        }
        extract_rank_mtp_topk_rows(reinterpret_cast<const float*>(dev.scratch_host_ptr()), active_rows, shard_elems, k,
                                   topk_out, row_mask.data());
        return true;
    }
    std::vector<float> tmp(size_t(copy_bytes / 4u));
    if (!r.card.get(d->arena + buf->offset, tmp.data(), copy_bytes, err)) {
        return (err = "DSpark batch draft logits read back: " + err, false);
    }
    extract_rank_mtp_topk_rows(tmp.data(), active_rows, shard_elems, k, topk_out, row_mask.data());
    return true;
}

// The draft block of chat slot `slot` at position `p` after `anchor`: runs on-card and extracts each rank's
// top-k candidates directly from the pinned scratch_host_ptr() D2H buffer (zero full-shard heap copies).
inline bool mtp_draft_topk(Rank& r, uint32_t slot, int32_t p, int32_t anchor, const std::vector<int32_t>& meta,
                           const std::vector<int32_t>& list, uint32_t k, RankMtpTopK& topk_out, std::string& err) {
    MtpPlan* d = r.mtp == nullptr ? nullptr : r.mtp->draft.get();
    if (d == nullptr || d->views.kv.empty()) return (err = "DSpark: the rank has no draft plan", false);
    const dw::DenseKvVa& kv = d->views.kv.front();
    if (meta.size() != 4u * size_t(d->rows) || list.size() != size_t(kv.list_width) * d->rows) {
        return (err = "DSpark draft: seq_meta or list off " + std::to_string(d->rows) + " rows", false);
    }
    Inputs in;
    const std::vector<ct::Card::PutSlice> mtp_slices = {
        ct::Card::PutSlice{kv.meta_va, meta.data(), meta.size() * 4u, 0ULL},
        ct::Card::PutSlice{kv.mask_va, list.data(), list.size() * 4u, 0ULL},
    };
    const bool ok = mtp_tables(r, *d, slot, err) && r.card.put_batch(mtp_slices, err) &&
                    mtp_draft_inputs(*d, d->driver.graph().spec().residual.hc_mult, slot, p, anchor, in, err) &&
                    execute_on(r, d->driver, d->arena, in, collective_on(r, d->driver, d->arena), err);
    if (!ok) return false;
    const act::PlannedBuffer* buf = d->driver.activation_plan().find("step.logits");
    uint64_t off = 0u, len = 0u;
    if (buf == nullptr || !logit_row(buf->bytes, kMtpDraftRows, 0u, off, len)) {
        return (err = "DSpark draft: step.logits not planned for " + std::to_string(kMtpDraftRows) + " rows", false);
    }
    const size_t shard_elems = size_t(len / 4u);
    auto& dev = r.card.dev();
    if (dev.scratch_host_ptr() != nullptr && dev.scratch_dev_va() != 0ULL && buf->bytes <= dev.scratch_bytes()) {
        if (!dev.memcpy_d2h(dev.scratch_dev_va(), d->arena + buf->offset, buf->bytes, nullptr, &err)) {
            return (err = "DSpark draft logits read back: " + err, false);
        }
        extract_rank_mtp_topk(reinterpret_cast<const float*>(dev.scratch_host_ptr()), shard_elems, k, topk_out);
        return true;
    }
    std::vector<float> tmp(size_t(buf->bytes / 4u));
    if (!r.card.get(d->arena + buf->offset, tmp.data(), buf->bytes, err)) {
        return (err = "DSpark draft logits read back: " + err, false);
    }
    extract_rank_mtp_topk(tmp.data(), shard_elems, k, topk_out);
    return true;
}

// The draft block of chat slot `slot` at position `p` after `anchor`: every row's seq_meta and list (`meta`, `list`:
// dw::MtpRing::draft_lists, rows of 4 and list width values), its step inputs, the live step (collectives in rank
// order) and the rank's logits shard of every draft row (`logits`, row major).
inline bool mtp_draft(Rank& r, uint32_t slot, int32_t p, int32_t anchor, const std::vector<int32_t>& meta,
                      const std::vector<int32_t>& list, std::vector<float>& logits, std::string& err) {
    MtpPlan* d = r.mtp == nullptr ? nullptr : r.mtp->draft.get();
    if (d == nullptr || d->views.kv.empty()) return (err = "DSpark: the rank has no draft plan", false);
    const dw::DenseKvVa& kv = d->views.kv.front();
    if (meta.size() != 4u * size_t(d->rows) || list.size() != size_t(kv.list_width) * d->rows) {
        return (err = "DSpark draft: seq_meta or list off " + std::to_string(d->rows) + " rows", false);
    }
    Inputs in;
    Bytes  raw;
    const bool ok = mtp_tables(r, *d, slot, err) && r.card.put(kv.meta_va, meta.data(), meta.size() * 4u, err) &&
                    r.card.put(kv.mask_va, list.data(), list.size() * 4u, err) &&
                    mtp_draft_inputs(*d, d->driver.graph().spec().residual.hc_mult, slot, p, anchor, in, err) &&
                    execute_on(r, d->driver, d->arena, in, collective_on(r, d->driver, d->arena), err) &&
                    ct::read_buffer(r.card, d->driver.activation_plan(), d->arena, "step.logits", raw, err);
    if (!ok) return false;
    logits.resize(raw.size() / 4u);
    std::memcpy(logits.data(), raw.data(), logits.size() * 4u);
    return true;
}

} // namespace banz::dsv41::session



