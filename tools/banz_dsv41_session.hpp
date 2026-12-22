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
#include "banz_dsv41_cp4_direct_chain.hpp"
#include "banz_dsv41_cp4_prefill.hpp"
#include "banz_dsv41_dense_fp8.hpp"
#include "banz_dsv41_direct_decode.hpp"
#include "banz_dsv41_dd_mme_attn.hpp"
#include "banz_dsv41_direct_mtp.hpp"
#include "banz_dsv41_engram_pool.hpp"
#include "banz_dsv41_fast_logits.hpp"
#include "banz_dsv41_hc_mixes_mme.hpp"
#include "banz_dsv41_kv_prep_fused.hpp"
#include "banz_dsv41_layer_major_prefill.hpp"
#include "banz_dsv41_mhc_pre_fused.hpp"
#include "banz_dsv41_mme_attn.hpp"
#include "banz_dsv41_mme_idx.hpp"
#include "banz_dsv41_mme_indexer.hpp"
#include "banz_dsv41_meta_batch.hpp"
#include "banz_dsv41_mtp.hpp"
#include "banz_dsv41_roce_fp32.hpp"
#include "banz_dsv41_roce_ksob.hpp"
#include "banz_dsv41_shared_mid_fused.hpp"
#include "banz_dsv41_tp4_moe.hpp"
#include "banz_dsv41_vision.hpp"
#include "banz_dsv41_vmoe.hpp"
#include "banz_dsv41_kv_host.hpp"
#include "banz_dsv41_kv_pages.hpp"

#include "banz/dsv41_engram.hpp"
#include "banz/dsv41_kv_quant.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <thread>
#if defined(__linux__)
#include <sys/mman.h>
#endif
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#include <immintrin.h>
#endif
#include <optional>
#include <span>
#include <system_error>
#include <tuple>
#include <type_traits>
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
    dw::KvPages*          kv_pages  = nullptr; // BANZ_UNIFIED_KV_POOL=1: the pages every slot shares; else slot slices
    uint64_t              host_kv_bytes = 0u;  // BANZ_DSV41_HOST_KV_GIB: pinned host RAM for KV pages, over all ranks
};

// One row of a batched step (the scheduler's BatchRow): its chat slot, position, token and whether its logits come
// back.
struct BatchRow {
    uint32_t slot_id       = 0u;
    int32_t  position      = 0;
    int32_t  token         = 0;
    bool     want_logits   = false;
    bool     want_greedy   = false;
    bool     want_topk     = false;
    bool     want_tap      = true;
    int32_t  rope_position = -1;
    uint32_t tree_meta     = 0u;
    const uint16_t* embed  = nullptr; // optional BF16 [hidden] vision token override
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
    return dw::fast_logits::scan_topk64_row_fast<RankTopkRow>(p, n);
}

// Per-rank partial greedy argmax over one vocab shard (lowest local ID on ties, fail-closed on NaN/+inf).
struct RankArgmax {
    float    best_val      = -std::numeric_limits<float>::infinity();
    int32_t  best_local_id = -1;
    bool     any_nan       = false;
    uint32_t shard_elems   = 0u;
};

inline RankArgmax scan_argmax_shard(const float* p, size_t n) noexcept {
    return dw::fast_logits::scan_argmax_row_fast<RankArgmax>(p, n);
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
    std::vector<uint32_t>           slot_epochs;  // KvPages::epoch of each slot when its rows were last written
    std::vector<dw::TableWrite>     table_bufs;   // fallback host staging buffers when map_host() is unavailable
    std::unordered_map<uint32_t, std::vector<dw::TableWrite>> slot_tables_cache; // per-slot 1-row table templates
    void*                           table_host_ptr   = nullptr; // pinned THP host staging for all tables
    uint64_t                        table_dev_va     = 0ULL;    // card device VA mapped via map_host()
    size_t                          table_host_bytes = 0u;
    bool                            table_map_failed = false;
    std::vector<uint64_t>           table_vas;      // HBM destination VA per table
    std::vector<size_t>             table_offsets;  // 64B-aligned byte offset inside table_host_ptr per table
    std::vector<size_t>             table_per_row;  // int32 entries per row per table

    BucketPlan() = default;
    BucketPlan(const BucketPlan&)            = delete;
    BucketPlan& operator=(const BucketPlan&) = delete;
    ~BucketPlan() {
#if defined(__linux__)
        if (table_host_ptr != nullptr && table_host_bytes > 0u) {
            ::munmap(table_host_ptr, table_host_bytes);
            table_host_ptr   = nullptr;
            table_host_bytes = 0u;
        }
#endif
    }
};

struct TapWbBuf {
    void*              host                = nullptr;
    uint64_t           dev_va              = 0ULL;
    size_t             bytes               = 0u;
    bool               failed              = false;
    std::string        elf_dir;
    dw::RoceFp32Kernel collapse_kern{};
    ge::HbmAlloc       collapse_pre_buf{};
    ge::HbmAlloc       collapse_out_buf{};
    uint32_t           collapse_hidden     = 0u;
    uint32_t           collapse_chunk_rows = 0u;
    size_t             collapse_slot_bytes = 0u;
    bool               collapse_failed     = false;

    static constexpr uint32_t kCollapseMaxChunkRows = 1024u;

    void clear(ge::DirectScalCard& dev) noexcept {
        if (dev.is_open()) {
            if (collapse_kern.text_alloc.valid()) dev.free_hbm(collapse_kern.text_alloc);
            if (collapse_pre_buf.valid()) dev.free_hbm(collapse_pre_buf);
            if (collapse_out_buf.valid()) dev.free_hbm(collapse_out_buf);
            if (dev_va != 0ULL) dev.unmap_host(dev_va);
        }
        collapse_kern       = {};
        collapse_pre_buf    = {};
        collapse_out_buf    = {};
        collapse_hidden     = 0u;
        collapse_chunk_rows = 0u;
        collapse_slot_bytes = 0u;
        dev_va              = 0ULL;
#if defined(__linux__)
        if (host != nullptr && bytes > 0u) {
            ::munmap(host, bytes);
            host  = nullptr;
            bytes = 0u;
        }
#endif
    }

    bool ensure(ge::DirectScalCard& dev) noexcept {
#if defined(__linux__)
        if (!failed && host == nullptr && dev.is_open()) {
            constexpr size_t kTapWbBytes = 32u * 1024u * 1024u;
            void* p = ::mmap(nullptr, kTapWbBytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
            if (p != MAP_FAILED) {
                (void)::madvise(p, kTapWbBytes, MADV_HUGEPAGE);
                std::memset(p, 0, kTapWbBytes);
                std::string merr;
                const uint64_t dva = dev.map_host(p, kTapWbBytes, &merr);
                if (dva != 0ULL) {
                    host   = p;
                    dev_va = dva;
                    bytes  = kTapWbBytes;
                } else {
                    ::munmap(p, kTapWbBytes);
                    failed = true;
                }
            } else {
                failed = true;
            }
        }
#else
        (void)dev;
#endif
        return host != nullptr && dev_va != 0ULL && bytes > 0u;
    }

    // Initializes on-card 4-stream mHC collapse (mhc_collapse_bf16.o + 0.25f pre_t + 2-slot HBM staging)
    // so multi-row DSpark tap reads transfer 1x collapsed BF16 over PCIe instead of 4x raw streams.
    bool ensure_collapse(ct::Card& card, const dw::RankDriver& d, uint32_t hidden) noexcept {
        auto& dev = card.dev();
        if (collapse_failed || hidden == 0u || (hidden % 128u) != 0u || !dev.is_open() || dev.poisoned()) {
            return false;
        }
        const ge::TpcKernelSlot* reg_slot = const_cast<dw::RankDriver&>(d).registry().find("mhc_collapse_bf16");
        const bool reg_loaded = (reg_slot != nullptr && reg_slot->loaded && reg_slot->hbm_va != 0ULL);
        if (collapse_pre_buf.valid() && collapse_out_buf.valid() && collapse_hidden == hidden &&
            (collapse_kern.valid() || reg_loaded)) {
            return true;
        }
        if (!reg_loaded && !collapse_kern.valid()) {
            if (elf_dir.empty()) {
                collapse_failed = true;
                return false;
            }
            std::string kerr;
            if (!dw::load_roce_kernel_file(dev, elf_dir, "mhc_collapse_bf16.o", collapse_kern, kerr)) {
                collapse_failed = true;
                return false;
            }
        }
        const size_t half_wb = (bytes / 2u) & ~size_t(4095u);
        const size_t row_b   = size_t(hidden) * sizeof(uint16_t);
        if (half_wb < row_b) {
            collapse_failed = true;
            return false;
        }
        const uint32_t chunk_rows =
            std::min<uint32_t>(kCollapseMaxChunkRows, static_cast<uint32_t>(half_wb / row_b));
        if (chunk_rows == 0u) {
            collapse_failed = true;
            return false;
        }
        if (!collapse_pre_buf.valid()) {
            const uint64_t pre_bytes =
                (static_cast<uint64_t>(kCollapseMaxChunkRows) * 4ULL * sizeof(float) + 255ULL) & ~255ULL;
            std::string aerr;
            collapse_pre_buf = dev.alloc_hbm(std::max<uint64_t>(pre_bytes, 4096ULL), &aerr);
            if (!collapse_pre_buf.valid()) {
                collapse_failed = true;
                return false;
            }
            std::vector<float> pre_vals(size_t(kCollapseMaxChunkRows) * 4u, 0.25f);
            std::string perr;
            if (!card.put(collapse_pre_buf.dev_va, pre_vals.data(), pre_vals.size() * sizeof(float), perr)) {
                dev.free_hbm(collapse_pre_buf);
                collapse_pre_buf = {};
                collapse_failed  = true;
                return false;
            }
        }
        if (!collapse_out_buf.valid() || collapse_hidden != hidden || collapse_chunk_rows != chunk_rows) {
            if (collapse_out_buf.valid()) {
                dev.free_hbm(collapse_out_buf);
                collapse_out_buf = {};
            }
            const size_t   slot_b  = (size_t(chunk_rows) * row_b + 4095u) & ~size_t(4095u);
            const uint64_t total_b = static_cast<uint64_t>(slot_b) * 2ULL;
            std::string aerr;
            collapse_out_buf = dev.alloc_hbm(total_b, &aerr);
            if (!collapse_out_buf.valid()) {
                collapse_failed = true;
                return false;
            }
            collapse_hidden     = hidden;
            collapse_chunk_rows = chunk_rows;
            collapse_slot_bytes = slot_b;
        }
        return true;
    }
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
    std::shared_ptr<dw::Cp4MeshSync>           cp4_mesh;            // shared 4-rank CP4 prefill sync mesh
};

// ---- DSpark / MTP on the cards (Config::mtp; BANZ_DSV41_NEXTN above 0) ----

// The commit plans' launch rows (a commit of n rows runs on the smallest that holds it) and the draft plans'
// (5 rows for single-slot, plus batched multi-slot plans 20 and 40 for up to 8 concurrent decode slots).
inline constexpr std::array<uint32_t, 7> kMtpCommitRows     = {1u, 4u, 8u, 16u, 32u, 64u, 128u};
inline constexpr std::array<uint32_t, 6> kMtpDraftBatchRows = {20u, 40u, 48u, 72u, 80u, 120u};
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
    std::array<uint32_t, 128> hidden{};
    std::array<uint8_t, 128>  use_bf16{};
    bool                      has_any = false;
};

struct PrefillArBf16Cache {
    struct PrepKey {
        uint64_t fp32_va = 0ULL;
        uint64_t bf16_va = 0ULL;
        uint32_t hidden  = 0u;
        uint32_t rows    = 0u;
        uint8_t  to_bf16 = 0u;
        uint64_t epoch   = 0ULL;
        bool operator==(const PrepKey& o) const noexcept {
            return fp32_va == o.fp32_va && bf16_va == o.bf16_va && hidden == o.hidden && rows == o.rows &&
                   to_bf16 == o.to_bf16 && epoch == o.epoch;
        }
    };
    struct PrepKeyHash {
        size_t operator()(const PrepKey& k) const noexcept {
            uint64_t h = 14695981039346656037ULL;
            const uint64_t vs[5] = {k.fp32_va, k.bf16_va,
                                    (static_cast<uint64_t>(k.hidden) << 32u) | static_cast<uint64_t>(k.rows),
                                    static_cast<uint64_t>(k.to_bf16), k.epoch};
            for (uint64_t v : vs) {
                h ^= v;
                h *= 1099511628211ULL;
            }
            return static_cast<size_t>(h);
        }
    };

    ::ge::HbmAlloc                                                bf16_buf{};
    size_t                                                        bf16_cap_bytes = 0u;
    ::ge::HbmAlloc                                                id_zero_buf{};
    uint64_t                                                      id_va   = 0ULL;
    uint64_t                                                      zero_va = 0ULL;
    uint32_t                                                      id_rows = 0u;
    std::unordered_map<PrepKey, ::ge::PreparedLaunch, PrepKeyHash> launches;
    bool                                                          logged_active = false;

    void clear_launches(::ge::DirectScalCard& dev) noexcept {
        if (dev.is_open()) {
            for (auto& kv : launches) {
                if (kv.second.valid()) dev.free_prepared_launch(kv.second);
            }
        }
        launches.clear();
    }

    void clear(::ge::DirectScalCard& dev) noexcept {
        clear_launches(dev);
        if (dev.is_open()) {
            if (bf16_buf.valid()) dev.free_hbm(bf16_buf);
            if (id_zero_buf.valid()) dev.free_hbm(id_zero_buf);
        }
        bf16_buf       = {};
        bf16_cap_bytes = 0u;
        id_zero_buf    = {};
        id_va          = 0ULL;
        zero_va        = 0ULL;
        id_rows        = 0u;
    }

    bool ensure_buffers(ct::Card& card, size_t need_bf16_bytes, uint32_t rows, std::string* err) {
        auto& dev = card.dev();
        if (!dev.is_open() || dev.poisoned()) {
            if (err != nullptr) *err = "prefill_ar_bf16: card is not open or is poisoned";
            return false;
        }
        if (!bf16_buf.valid() || bf16_cap_bytes < need_bf16_bytes) {
            clear_launches(dev);
            if (bf16_buf.valid()) {
                dev.free_hbm(bf16_buf);
                bf16_buf       = {};
                bf16_cap_bytes = 0u;
            }
            const uint64_t alloc_b = std::max<uint64_t>((static_cast<uint64_t>(need_bf16_bytes) + 255ULL) & ~255ULL,
                                                        4096ULL);
            bf16_buf = dev.alloc_hbm(alloc_b, err);
            if (!bf16_buf.valid()) {
                if (err != nullptr && err->empty()) *err = "prefill_ar_bf16: HBM alloc failed for BF16 staging";
                return false;
            }
            bf16_cap_bytes = static_cast<size_t>(alloc_b);
        }
        if (!id_zero_buf.valid() || id_rows < rows) {
            clear_launches(dev);
            if (id_zero_buf.valid()) {
                dev.free_hbm(id_zero_buf);
                id_zero_buf = {};
                id_va       = 0ULL;
                zero_va     = 0ULL;
                id_rows     = 0u;
            }
            const uint64_t id_bytes   = (static_cast<uint64_t>(rows) * sizeof(int32_t) + 255ULL) & ~255ULL;
            const uint64_t zero_bytes = std::max<uint64_t>(id_bytes, 256ULL);
            const uint64_t total_b    = std::max<uint64_t>(id_bytes + zero_bytes, 4096ULL);
            id_zero_buf = dev.alloc_hbm(total_b, err);
            if (!id_zero_buf.valid()) {
                if (err != nullptr && err->empty()) *err = "prefill_ar_bf16: HBM alloc failed for cast tables";
                return false;
            }
            std::vector<uint8_t> host_tbl(static_cast<size_t>(total_b), 0u);
            auto*                ip = reinterpret_cast<int32_t*>(host_tbl.data());
            for (uint32_t i = 0u; i < rows; ++i) ip[i] = static_cast<int32_t>(i);
            std::string perr;
            if (!card.put(id_zero_buf.dev_va, host_tbl.data(), static_cast<size_t>(total_b), perr)) {
                dev.free_hbm(id_zero_buf);
                id_zero_buf = {};
                if (err != nullptr) *err = "prefill_ar_bf16: upload cast tables failed: " + perr;
                return false;
            }
            id_va   = id_zero_buf.dev_va;
            zero_va = id_zero_buf.dev_va + id_bytes;
            id_rows = rows;
        }
        return true;
    }

    bool run_cast(::ge::DirectScalCard& dev, const ::ge::TpcKernelSlot& slot, uint64_t fp32_va,
                  uint32_t hidden, uint32_t rows, bool to_bf16, std::string* err) {
        const uint64_t epoch = dev.kernel_epoch();
        const PrepKey  key{fp32_va, bf16_buf.dev_va, hidden, rows, to_bf16 ? uint8_t(1u) : uint8_t(0u), epoch};
        auto           it = launches.find(key);
        if (it == launches.end() || !it->second.valid()) {
            const uint32_t c_tiles = hidden / 128u;
            ::ge::TpcLaunchParams params{};
            params.kernel_text_hbm_va = slot.hbm_va;
            params.small_vlm          = slot.image.small_vlm;
            params.code_hash          = slot.code_hash != 0ULL ? slot.code_hash : slot.fnv1a_hash;
            params.grid_size[0]       = c_tiles;
            params.grid_size[1]       = rows;
            params.grid_size[2]       = 1u;
            params.box_size[0]        = c_tiles;
            params.box_size[1]        = std::max<uint32_t>(1u, (rows + 23u) / 24u);
            params.box_size[2]        = 1u;

            const auto y_t         = ::ge::make_tpc_tensor_2d(fp32_va, ::ge::kTpcDtFp32, hidden, rows, false);
            const auto bf_t        = ::ge::make_tpc_tensor_2d(bf16_buf.dev_va, ::ge::kTpcDtBf16, hidden, rows, false);
            const auto id_t        = ::ge::make_tpc_tensor_2d(id_va, ::ge::kTpcDtInt32, 1u, rows, false);
            const auto zero_i32_t  = ::ge::make_tpc_tensor_2d(zero_va, ::ge::kTpcDtInt32, 1u, rows, false);
            // 1x2 zeroed BF16 descriptor (last_dim=1, padding_value=0) so every (col, tok) reads exact +0.0.
            const auto zero_bf16_t = ::ge::make_tpc_tensor_2d(zero_va, ::ge::kTpcDtBf16, 1u, 2u, false);
            if (to_bf16) {
                params.tensors = {bf_t, id_t, zero_i32_t, y_t, zero_bf16_t, bf_t};
                params.srfs    = {1u, 1u};
            } else {
                params.tensors = {bf_t, id_t, zero_i32_t, y_t, zero_bf16_t, zero_bf16_t};
                params.srfs    = {0u, 1u};
            }
            if (launches.size() >= 128u) {
                clear_launches(dev);
                it = launches.end();
            }
            ::ge::PreparedLaunch pl{};
            std::string          perr;
            if (!dev.prepare_tpc_launch(params, pl, &perr, /*invalidate_icache=*/true)) {
                return dev.launch_tpc_sync(params, nullptr, err);
            }
            if (it != launches.end() && it->second.valid()) dev.free_prepared_launch(it->second);
            it = launches.insert_or_assign(key, std::move(pl)).first;
        }
        return dev.launch_prepared_sync(it->second, nullptr, err, it->second.code_hash);
    }
};

// Controls epilogue (`final_norm` + `lm_head_sram_shortlist`) pruning when no rows or only a narrow
// subset of rows request logits/greedy/topk (`BANZ_DSV41_SKIP_PREFILL_LM_HEAD`, default 1).
inline bool skip_prefill_lm_head_on() noexcept {
    const char* v = std::getenv("BANZ_DSV41_SKIP_PREFILL_LM_HEAD");
    return v == nullptr || std::strcmp(v, "0") != 0;
}

struct LmHeadHint {
    bool                                   active = false; // false: always run full planned epilogue
    std::vector<std::pair<size_t, size_t>> runs;           // ascending {first_row, count} needing logits/greedy/topk
};

struct SlimLmHeadKey {
    uint32_t m = 0u;
    uint32_t k = 0u;
    uint32_t n = 0u;

    bool operator==(const SlimLmHeadKey& o) const noexcept {
        return m == o.m && k == o.k && n == o.n;
    }
};

struct SlimLmHeadKeyHash {
    size_t operator()(const SlimLmHeadKey& x) const noexcept {
        uint64_t h = 14695981039346656037ULL;
        h = (h ^ uint64_t(x.m)) * 1099511628211ULL;
        h = (h ^ uint64_t(x.k)) * 1099511628211ULL;
        h = (h ^ uint64_t(x.n)) * 1099511628211ULL;
        return static_cast<size_t>(h);
    }
};

struct SlimLmHeadSlice {
    uint32_t first_row = 0u;
    uint32_t rows      = 0u;
};

// Selects slim `lm_head_sram_shortlist` row slice(s) for large buckets where only a small subset of rows
// need logits (e.g. final prefill chunk last row or mixed decode + chunked-prefill piggyback).
// Returns empty when full in-chain `lm_head` should run (decode batches, prompt logprobs, or invalid runs).
inline std::vector<SlimLmHeadSlice> plan_slim_lm_head_slices(
    uint32_t bucket_rows,
    const std::vector<std::pair<size_t, size_t>>& runs) {
    if (bucket_rows < 64u || runs.empty()) return {};
    size_t total_wanted = 0u;
    size_t prev_end     = 0u;
    for (size_t i = 0u; i < runs.size(); ++i) {
        const size_t first = runs[i].first;
        const size_t count = runs[i].second;
        if (count == 0u || first > bucket_rows || count > bucket_rows - first) return {};
        if (i > 0u && first < prev_end) return {};
        prev_end = first + count;
        total_wanted += count;
    }
    const size_t span_first = runs.front().first;
    const size_t span_rows  = prev_end - span_first;
    if (span_rows > 0u && span_rows * 4u <= bucket_rows) {
        return {SlimLmHeadSlice{static_cast<uint32_t>(span_first), static_cast<uint32_t>(span_rows)}};
    }
    if (bucket_rows >= 128u && runs.size() <= 4u && total_wanted > 0u && total_wanted * 4u <= bucket_rows) {
        std::vector<SlimLmHeadSlice> out;
        out.reserve(runs.size());
        for (const auto& [first, count] : runs) {
            out.push_back(SlimLmHeadSlice{static_cast<uint32_t>(first), static_cast<uint32_t>(count)});
        }
        return out;
    }
    return {};
}

// Decides whether CompactMoE should claim `rows` ahead of VMOE when both are enabled, preventing VMOE's
// default max_rows (32) from stealing buckets >= compact_moe_min_rows (e.g. b=24/32 with MIN_ROWS=24).
inline bool compact_moe_claims_rows(uint32_t rows) noexcept {
    return dw::compact_moe_mme_on() && rows >= dw::compact_moe_min_rows();
}

// Enables CompactMoE / VMOE routed-expert acceleration on DSpark MtpDraft graphs (`rows` in 5..120)
// using isolated per-rank caches (`r.mtp_compact_moe` / `r.mtp_vmoe`) so backbone caches (`n_local=96`,
// L0..L39) and MTP stage caches (`n_local=32`, L40..L42) never share FP8 scale or scratch allocations.
// Default ON (`1`); set `BANZ_DSV41_MTP_COMPACT_MOE=0` to revert MtpDraft to sparse host-skip MoE.
inline bool mtp_compact_moe_on() noexcept {
    static const bool on = []() noexcept {
        const char* v = std::getenv("BANZ_DSV41_MTP_COMPACT_MOE");
        return v == nullptr || std::strcmp(v, "0") != 0;
    }();
    return on;
}

// Opt-in Direct PCIe-SHM AVX-512/AVX2 Fast AllReduce threshold (`BANZ_DSV41_FAST_SHM_AR_MAX_BYTES`,
// default `0` = off; e.g. `131072` routes `b <= 6` payloads <= 128 KiB onto a single 2 MiB THP
// shared arena with lock-free atomic spin-barrier and 4-way parallel canonical rank-order reduction,
// bypassing NIC doorbells while keeping larger payloads on 900G RoCEv2 kSob).
inline constexpr size_t kFastShmArSlotBytes = 384u * 1024u; // 384 KiB/slot (header + 5 slots <= 2 MiB THP)

inline size_t fast_shm_ar_max_bytes() noexcept {
    const char* v = std::getenv("BANZ_DSV41_FAST_SHM_AR_MAX_BYTES");
    if (v == nullptr || v[0] == '\0') return 0u;
    char* end = nullptr;
    const unsigned long long n = std::strtoull(v, &end, 10);
    if (end == v || *end != '\0') return 0u;
    return std::min<size_t>(static_cast<size_t>(n), kFastShmArSlotBytes);
}

inline void fast_ar_cpu_relax() noexcept {
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
    _mm_pause();
#endif
}

inline float fast_ar_bf16_to_f32(uint16_t h) noexcept {
    const uint32_t u = static_cast<uint32_t>(h) << 16u;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline uint16_t fast_ar_f32_to_bf16_rtne(float x) noexcept {
    uint32_t u = 0u;
    std::memcpy(&u, &x, sizeof(u));
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((u >> 16u) | 0x0040u);
    const uint32_t lsb = (u >> 16u) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16u);
}

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
__attribute__((noinline, target("avx512f,avx512bw,avx512vl")))
inline void fast_ar_sum4_bf16_rank_order_avx512(const uint16_t* __restrict r0,
                                                const uint16_t* __restrict r1,
                                                const uint16_t* __restrict r2,
                                                const uint16_t* __restrict r3,
                                                uint16_t* __restrict dst,
                                                size_t n) noexcept {
    const __m512i v_abs_mask = _mm512_set1_epi32(0x7FFFFFFF);
    const __m512i v_inf      = _mm512_set1_epi32(0x7F800000);
    const __m512i v_one      = _mm512_set1_epi32(1);
    const __m512i v_bias     = _mm512_set1_epi32(0x7FFF);
    const __m512i v_hi16     = _mm512_set1_epi32(static_cast<int>(0xFFFF0000u));
    const __m512i v_qnan_hi  = _mm512_set1_epi32(0x00400000);
#define BANZ_FAR_LOAD16_BF16(PTR)                                                                        \
    _mm512_castsi512_ps(_mm512_slli_epi32(                                                               \
        _mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(PTR))), 16))
#define BANZ_FAR_RTNE16_HI(X, OUT_I)                                                                     \
    do {                                                                                                 \
        const __m512i   _u   = _mm512_castps_si512(X);                                                   \
        const __m512i   _ab  = _mm512_and_si512(_u, v_abs_mask);                                         \
        const __mmask16 _nan = _mm512_cmpgt_epu32_mask(_ab, v_inf);                                      \
        const __m512i   _lsb = _mm512_and_si512(_mm512_srli_epi32(_u, 16), v_one);                       \
        const __m512i   _rnd = _mm512_and_si512(                                                         \
            _mm512_add_epi32(_u, _mm512_add_epi32(v_bias, _lsb)), v_hi16);                               \
        const __m512i   _qn  = _mm512_or_si512(_mm512_and_si512(_u, v_hi16), v_qnan_hi);                 \
        (OUT_I)              = _mm512_mask_mov_epi32(_rnd, _nan, _qn);                                   \
    } while (0)
    size_t i = 0u;
    for (; i + 16u <= n; i += 16u) {
        const __m512 f0 = BANZ_FAR_LOAD16_BF16(r0 + i);
        const __m512 f1 = BANZ_FAR_LOAD16_BF16(r1 + i);
        const __m512 f2 = BANZ_FAR_LOAD16_BF16(r2 + i);
        const __m512 f3 = BANZ_FAR_LOAD16_BF16(r3 + i);
        __m512i acc_i;
        BANZ_FAR_RTNE16_HI(_mm512_add_ps(f0, f1), acc_i);
        BANZ_FAR_RTNE16_HI(_mm512_add_ps(_mm512_castsi512_ps(acc_i), f2), acc_i);
        BANZ_FAR_RTNE16_HI(_mm512_add_ps(_mm512_castsi512_ps(acc_i), f3), acc_i);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i),
                            _mm512_cvtepi32_epi16(_mm512_srli_epi32(acc_i, 16)));
    }
#undef BANZ_FAR_RTNE16_HI
#undef BANZ_FAR_LOAD16_BF16
    for (; i < n; ++i) {
        uint16_t a = fast_ar_f32_to_bf16_rtne(fast_ar_bf16_to_f32(r0[i]) + fast_ar_bf16_to_f32(r1[i]));
        a          = fast_ar_f32_to_bf16_rtne(fast_ar_bf16_to_f32(a) + fast_ar_bf16_to_f32(r2[i]));
        dst[i]     = fast_ar_f32_to_bf16_rtne(fast_ar_bf16_to_f32(a) + fast_ar_bf16_to_f32(r3[i]));
    }
}

__attribute__((noinline, target("avx2")))
inline void fast_ar_sum4_bf16_rank_order_avx2(const uint16_t* __restrict r0,
                                              const uint16_t* __restrict r1,
                                              const uint16_t* __restrict r2,
                                              const uint16_t* __restrict r3,
                                              uint16_t* __restrict dst,
                                              size_t n) noexcept {
    const __m256i v_abs_mask = _mm256_set1_epi32(0x7FFFFFFF);
    const __m256i v_inf      = _mm256_set1_epi32(0x7F800000);
    const __m256i v_one      = _mm256_set1_epi32(1);
    const __m256i v_bias     = _mm256_set1_epi32(0x7FFF);
    const __m256i v_hi16     = _mm256_set1_epi32(static_cast<int>(0xFFFF0000u));
    const __m256i v_qnan_hi  = _mm256_set1_epi32(0x00400000);
#define BANZ_FAR_LOAD8_BF16(PTR)                                                                         \
    _mm256_castsi256_ps(_mm256_slli_epi32(                                                               \
        _mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(PTR))), 16))
#define BANZ_FAR_RTNE8_HI(X, OUT_I)                                                                      \
    do {                                                                                                 \
        const __m256i _u   = _mm256_castps_si256(X);                                                     \
        const __m256i _ab  = _mm256_and_si256(_u, v_abs_mask);                                           \
        const __m256i _nan = _mm256_cmpgt_epi32(_ab, v_inf);                                             \
        const __m256i _lsb = _mm256_and_si256(_mm256_srli_epi32(_u, 16), v_one);                         \
        const __m256i _rnd = _mm256_and_si256(                                                           \
            _mm256_add_epi32(_u, _mm256_add_epi32(v_bias, _lsb)), v_hi16);                               \
        const __m256i _qn  = _mm256_or_si256(_mm256_and_si256(_u, v_hi16), v_qnan_hi);                   \
        (OUT_I)            = _mm256_blendv_epi8(_rnd, _qn, _nan);                                        \
    } while (0)
    size_t i = 0u;
    for (; i + 8u <= n; i += 8u) {
        const __m256 f0 = BANZ_FAR_LOAD8_BF16(r0 + i);
        const __m256 f1 = BANZ_FAR_LOAD8_BF16(r1 + i);
        const __m256 f2 = BANZ_FAR_LOAD8_BF16(r2 + i);
        const __m256 f3 = BANZ_FAR_LOAD8_BF16(r3 + i);
        __m256i acc_i;
        BANZ_FAR_RTNE8_HI(_mm256_add_ps(f0, f1), acc_i);
        BANZ_FAR_RTNE8_HI(_mm256_add_ps(_mm256_castsi256_ps(acc_i), f2), acc_i);
        BANZ_FAR_RTNE8_HI(_mm256_add_ps(_mm256_castsi256_ps(acc_i), f3), acc_i);
        const __m256i sh = _mm256_srli_epi32(acc_i, 16);
        const __m128i lo = _mm256_castsi256_si128(sh);
        const __m128i hi = _mm256_extracti128_si256(sh, 1);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i), _mm_packus_epi32(lo, hi));
    }
#undef BANZ_FAR_RTNE8_HI
#undef BANZ_FAR_LOAD8_BF16
    for (; i < n; ++i) {
        uint16_t a = fast_ar_f32_to_bf16_rtne(fast_ar_bf16_to_f32(r0[i]) + fast_ar_bf16_to_f32(r1[i]));
        a          = fast_ar_f32_to_bf16_rtne(fast_ar_bf16_to_f32(a) + fast_ar_bf16_to_f32(r2[i]));
        dst[i]     = fast_ar_f32_to_bf16_rtne(fast_ar_bf16_to_f32(a) + fast_ar_bf16_to_f32(r3[i]));
    }
}

__attribute__((noinline, target("avx512f")))
inline void fast_ar_sum4_fp32_rank_order_avx512(const float* __restrict r0,
                                                const float* __restrict r1,
                                                const float* __restrict r2,
                                                const float* __restrict r3,
                                                float* __restrict dst,
                                                size_t n) noexcept {
    size_t i = 0u;
    for (; i + 16u <= n; i += 16u) {
        const __m512 s = _mm512_add_ps(
            _mm512_add_ps(_mm512_add_ps(_mm512_loadu_ps(r0 + i), _mm512_loadu_ps(r1 + i)),
                          _mm512_loadu_ps(r2 + i)),
            _mm512_loadu_ps(r3 + i));
        _mm512_storeu_ps(dst + i, s);
    }
    for (; i < n; ++i) dst[i] = ((r0[i] + r1[i]) + r2[i]) + r3[i];
}

__attribute__((noinline, target("avx2")))
inline void fast_ar_sum4_fp32_rank_order_avx2(const float* __restrict r0,
                                              const float* __restrict r1,
                                              const float* __restrict r2,
                                              const float* __restrict r3,
                                              float* __restrict dst,
                                              size_t n) noexcept {
    size_t i = 0u;
    for (; i + 8u <= n; i += 8u) {
        const __m256 s = _mm256_add_ps(
            _mm256_add_ps(_mm256_add_ps(_mm256_loadu_ps(r0 + i), _mm256_loadu_ps(r1 + i)),
                          _mm256_loadu_ps(r2 + i)),
            _mm256_loadu_ps(r3 + i));
        _mm256_storeu_ps(dst + i, s);
    }
    for (; i < n; ++i) dst[i] = ((r0[i] + r1[i]) + r2[i]) + r3[i];
}
#endif

inline void fast_ar_sum4_bf16_rank_order(const uint16_t* r0, const uint16_t* r1,
                                         const uint16_t* r2, const uint16_t* r3,
                                         uint16_t* dst, size_t n) noexcept {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    static const bool has_avx512 = __builtin_cpu_supports("avx512f") &&
                                   __builtin_cpu_supports("avx512bw") &&
                                   __builtin_cpu_supports("avx512vl");
    if (has_avx512) {
        fast_ar_sum4_bf16_rank_order_avx512(r0, r1, r2, r3, dst, n);
        return;
    }
    static const bool has_avx2 = __builtin_cpu_supports("avx2");
    if (has_avx2) {
        fast_ar_sum4_bf16_rank_order_avx2(r0, r1, r2, r3, dst, n);
        return;
    }
#endif
    for (size_t i = 0u; i < n; ++i) {
        uint16_t a = fast_ar_f32_to_bf16_rtne(fast_ar_bf16_to_f32(r0[i]) + fast_ar_bf16_to_f32(r1[i]));
        a          = fast_ar_f32_to_bf16_rtne(fast_ar_bf16_to_f32(a) + fast_ar_bf16_to_f32(r2[i]));
        dst[i]     = fast_ar_f32_to_bf16_rtne(fast_ar_bf16_to_f32(a) + fast_ar_bf16_to_f32(r3[i]));
    }
}

inline void fast_ar_sum4_fp32_rank_order(const float* r0, const float* r1,
                                         const float* r2, const float* r3,
                                         float* dst, size_t n) noexcept {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    static const bool has_avx512 = __builtin_cpu_supports("avx512f");
    if (has_avx512) {
        fast_ar_sum4_fp32_rank_order_avx512(r0, r1, r2, r3, dst, n);
        return;
    }
    static const bool has_avx2 = __builtin_cpu_supports("avx2");
    if (has_avx2) {
        fast_ar_sum4_fp32_rank_order_avx2(r0, r1, r2, r3, dst, n);
        return;
    }
#endif
    for (size_t i = 0u; i < n; ++i) dst[i] = ((r0[i] + r1[i]) + r2[i]) + r3[i];
}

// Single 2 MiB THP shared PCIe-SHM arena for 4-card ultra-low-latency small-payload AllReduce.
struct alignas(64) FastShmArArena {
    static constexpr uint32_t kWorld     = 4u;
    static constexpr size_t   kSlotBytes = kFastShmArSlotBytes;
    struct alignas(64) SeqSlot {
        std::atomic<uint64_t> v{0ULL};
    };
    struct alignas(64) MetaSlot {
        size_t            bytes = 0u;
        banz::ReduceDtype dtype = banz::ReduceDtype::Fp32;
    };
    alignas(64) std::atomic<uint32_t> ready_mask{0u};
    alignas(64) std::atomic<uint32_t> failed{0u};
    alignas(64) std::atomic<bool>     aborted{false};
    SeqSlot  ready_seq[kWorld];
    SeqSlot  done_seq[kWorld];
    MetaSlot meta[kWorld];
    alignas(4096) uint8_t send_buf[kWorld][kSlotBytes];
    alignas(4096) uint8_t recv_buf[kSlotBytes];
};
static_assert(sizeof(FastShmArArena) <= 2u * 1024u * 1024u,
              "FastShmArArena must fit in a single 2 MiB Transparent Huge Page");

struct FastShmArState {
    static constexpr size_t kArenaBytes = 2u * 1024u * 1024u;
    std::mutex      mu;
    FastShmArArena* arena = nullptr;
    bool            tried = false;

    FastShmArArena* ensure_arena() {
        const std::lock_guard<std::mutex> lk(mu);
        if (arena != nullptr || tried) return arena;
        tried = true;
#if defined(__linux__)
        void* p = ::mmap(nullptr, kArenaBytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p != MAP_FAILED) {
            (void)::madvise(p, kArenaBytes, MADV_HUGEPAGE);
            std::memset(p, 0, kArenaBytes);
            arena = new (p) FastShmArArena();
        }
#endif
        return arena;
    }

    ~FastShmArState() {
#if defined(__linux__)
        if (arena != nullptr) {
            arena->~FastShmArArena();
            ::munmap(static_cast<void*>(arena), kArenaBytes);
            arena = nullptr;
        }
#endif
    }

    static std::shared_ptr<FastShmArState> for_crew(const void* crew_key) {
        static std::mutex g_mu;
        static std::unordered_map<const void*, std::weak_ptr<FastShmArState>> g_map;
        const std::lock_guard<std::mutex> lk(g_mu);
        std::shared_ptr<FastShmArState> sp = g_map[crew_key].lock();
        if (!sp) {
            sp = std::make_shared<FastShmArState>();
            g_map[crew_key] = sp;
        }
        return sp;
    }
};

struct Cp4LiveRuntime {
    bool                                                  ready = false;
    std::shared_ptr<dw::Cp4MeshSync>                      mesh;
    std::unordered_map<uint64_t, ::ge::HbmAlloc>          hbm_allocs;
    dw::RoceFp32Kernel                                    bf16_reduce_kern{};
    dw::RoceFp32Kernel                                    moe_ops_kern{};
    bool                                                  moe_ops_borrowed = false;
    uint64_t                                              moe_ops_va       = 0ULL;
    uint64_t                                              moe_ops_hash     = 0ULL;
    bool                                                  moe_ops_svlm     = false;
    ::ge::HbmAlloc                                        scratch_slab{};
    std::array<uint64_t, dw::kCp4WorldSize>               shard_attn_out_va{};
    uint64_t                                              moe_slot_row_va  = 0ULL;
    uint64_t                                              copy_iota_va     = 0ULL;
    uint32_t                                              copy_iota_cap    = 0u;
    uint64_t                                              comp_r2_idx_va   = 0ULL;
    uint32_t                                              comp_r2_idx_cap  = 0u;
    uint64_t                                              dummy_sc_va      = 0ULL;
    uint32_t                                              max_tp           = 0u;
    uint32_t                                              hidden           = 0u;
    std::unordered_map<uint32_t, std::array<dw::MmeAttnPlanIndex, dw::kCp4WorldSize>> ma_plans;
    std::unordered_map<uint64_t, ::ge::MmeDescriptorTemplate>                         bf16_mme_tmpls;

    dw::Cp4HbmAllocator make_allocator(::ge::DirectScalCard& dev) {
        dw::Cp4HbmAllocator alloc{};
        alloc.alloc = [this, &dev](uint64_t bytes, std::string* err) -> uint64_t {
            if (!dev.is_open() || bytes == 0ULL) {
                if (err != nullptr) *err = "cp4_alloc: device closed or zero size";
                return 0ULL;
            }
            ::ge::HbmAlloc a = dev.alloc_hbm(bytes, err);
            if (!a.valid()) return 0ULL;
            const uint64_t va = a.dev_va;
            hbm_allocs.emplace(va, a);
            return va;
        };
        alloc.free = [this, &dev](uint64_t va) {
            auto it = hbm_allocs.find(va);
            if (it == hbm_allocs.end()) return;
            if (dev.is_open() && it->second.valid()) dev.free_hbm(it->second);
            hbm_allocs.erase(it);
        };
        return alloc;
    }

    void clear(::ge::DirectScalCard& dev, dw::Cp4PrefillEngine& eng) noexcept {
        dw::Cp4HbmAllocator alloc = make_allocator(dev);
        eng.shutdown(&alloc);
        if (dev.is_open()) {
            for (auto& kv : hbm_allocs) {
                if (kv.second.valid()) dev.free_hbm(kv.second);
            }
            if (scratch_slab.valid()) dev.free_hbm(scratch_slab);
            if (bf16_reduce_kern.text_alloc.valid()) dev.free_hbm(bf16_reduce_kern.text_alloc);
            if (!moe_ops_borrowed && moe_ops_kern.text_alloc.valid()) dev.free_hbm(moe_ops_kern.text_alloc);
        }
        hbm_allocs.clear();
        scratch_slab     = {};
        bf16_reduce_kern = {};
        moe_ops_kern     = {};
        moe_ops_borrowed = false;
        moe_ops_va       = 0ULL;
        moe_ops_hash     = 0ULL;
        moe_ops_svlm     = false;
        shard_attn_out_va.fill(0ULL);
        moe_slot_row_va  = 0ULL;
        copy_iota_va     = 0ULL;
        copy_iota_cap    = 0u;
        comp_r2_idx_va   = 0ULL;
        comp_r2_idx_cap  = 0u;
        dummy_sc_va      = 0ULL;
        max_tp           = 0u;
        hidden           = 0u;
        ma_plans.clear();
        bf16_mme_tmpls.clear();
        mesh.reset();
        ready = false;
    }
};

// One staged Direct-Decode hook chain (Engram, KV-source / indexer, embedding, final norm + LM head): the
// exact op list it was compiled from and its persistent chain image. A hook re-launches the image whenever it
// builds the same op list again, so the per-step chain compile + ECB staging is paid once per distinct chain.
struct DdStagedHookChain {
    std::vector<::ge::ChainOpSpec>           ops;       // Compared field by field on a hit (never by hash alone)
    std::deque<::ge::MmeDescriptorTemplate>  templates; // Owned copies `ops[i].mme_tmpl` points into
    ::ge::PreparedChain                      chain{};
    uint64_t                                 last_use = 0ULL;
};

enum class DdHookKind : uint8_t {
    kEmbed       = 0u,
    kEngram      = 1u,
    kKvPre       = 2u,
    kKvPost      = 3u,
    kAfterFull   = 4u,
    kAfterSkipLm = 5u,
    kTargetTap   = 6u,
};

struct DdDirectHookKey {
    uint64_t bind_key    = 0ULL;
    uint64_t extra_va    = 0ULL;
    uint32_t bucket_rows = 0u;
    uint32_t layer_idx   = 0u;
    uint32_t s_act       = 0u;
    uint8_t  kind        = 0u;
    uint8_t  flags       = 0u;

    bool operator==(const DdDirectHookKey& o) const noexcept {
        return bind_key == o.bind_key && extra_va == o.extra_va &&
               bucket_rows == o.bucket_rows && layer_idx == o.layer_idx &&
               s_act == o.s_act && kind == o.kind && flags == o.flags;
    }
};

struct DdDirectHookKeyHash {
    size_t operator()(const DdDirectHookKey& k) const noexcept {
        uint64_t h = 14695981039346656037ULL;
        auto mix = [&](uint64_t v) noexcept {
            h ^= v;
            h *= 1099511628211ULL;
        };
        mix(k.bind_key);
        mix(k.extra_va);
        mix((uint64_t(k.bucket_rows) << 32u) | uint64_t(k.layer_idx));
        mix((uint64_t(k.s_act) << 16u) | (uint64_t(k.kind) << 8u) | uint64_t(k.flags));
        return static_cast<size_t>(h);
    }
};

struct DdBucketKvLayerIndex {
    std::vector<const banz::OpDispatchRecord*> pre_full;
    std::vector<const banz::OpDispatchRecord*> pre_skip;
    const banz::OpDispatchRecord*              ar_rec        = nullptr;
    uint64_t                                   ar_full_va    = 0ULL;
    size_t                                     ar_full_elems = 0u;
    bool                                       ar_full_valid = false;
    std::vector<const banz::OpDispatchRecord*> post_full;
    std::vector<const banz::OpDispatchRecord*> post_skip;
};

struct DdBucketEngramLayerIndex {
    const banz::OpDispatchRecord* wkv_op  = nullptr;
    const banz::OpDispatchRecord* gate_op = nullptr;
};

struct DdBucketHookIndex {
    uint64_t                                               bind_key      = 0ULL;
    uint64_t                                               arena_va      = 0ULL;
    const banz::OpDispatchRecord*                          trace_data    = nullptr;
    size_t                                                 trace_size    = 0u;
    uint64_t                                               step_hc_va    = 0ULL;
    bool                                                   has_step_hc   = false;
    std::vector<const act::PlannedBuffer*>                 step_in_bufs;
    std::vector<const banz::OpDispatchRecord*>             emb_ops;
    std::unordered_map<uint32_t, DdBucketEngramLayerIndex> engram_layers;
    std::vector<DdBucketKvLayerIndex>                      kv_layers;
    const banz::OpDispatchRecord*                          final_norm_op = nullptr;
    const banz::OpDispatchRecord*                          lm_head_op    = nullptr;
};

struct DdHookChainCache {
    static constexpr size_t kMaxChains = 256u; // ~20 chains per bucket step; LRU beyond that

    std::unordered_map<uint64_t, DdStagedHookChain>                        chains;      // Keyed by op-list hash
    std::unordered_map<DdDirectHookKey, DdStagedHookChain*, DdDirectHookKeyHash> direct_map; // O(1) per-hook lookup
    uint64_t                                        epoch       = 0ULL; // Kernel epoch the images were built for
    uint64_t                                        tick        = 0ULL;
    uint64_t                                        hits        = 0ULL;
    uint64_t                                        misses      = 0ULL;
    bool                                            pool_closed = false; // A prepare failed: stay on temp chains

    void clear(::ge::DirectScalCard& dev) noexcept {
        if (dev.is_open()) {
            for (auto& kv : chains) dev.free_prepared_chain(kv.second.chain);
        }
        direct_map.clear();
        chains.clear();
        pool_closed = false;
    }
};

struct DirectDecodeLiveRuntime {
    bool                              ready               = false;
    ::ge::HbmAlloc                    ws_slab{};
    void*                             host_mailbox_ptr    = nullptr;
    uint64_t                          host_mailbox_dev_va = 0ULL;
    size_t                            host_mailbox_bytes  = 0u;
    std::vector<dw::RoceFp32Kernel>   loaded_kernels;
    dw::MoeChanScaleTable             fp8_scales;
    std::unordered_map<uint64_t, ::ge::MmeDescriptorTemplate> aux_bf16_tmpls;
    std::unordered_map<uint32_t, uint64_t>                    paged_bucket_epoch;
    DdHookChainCache                  hook_chains;
    std::unordered_map<uint32_t, DdBucketHookIndex>           bucket_hook_indices;
    std::vector<ct::Card::PutSlice>                           hook_put_slices;
    uint64_t                          route_abi_epoch     = 0ULL; // Kernel epoch `dev_route_meta[2]` was cleared for
    ::ge::HbmAlloc                    vmoe_scratch{};                 // Inline Vector-MoE plan + `mid` slab
    bool                              vmoe_on             = false;    // BANZ_DSV41_DD_VMOE attached to a bucket
    bool                              vmoe_logged         = false;    // `[DIRECT] vmoe=on` printed for its first launch
    ::ge::HbmAlloc                    vmoe_a2_scratch{};              // VMoE A2 split two-ELF plan + `mid` slab
    dw::DirectDecodeKernelEntry       vmoe_a2_unpack_kern{};          // A2-native FP8 SRAM unpacker for backbone CompactMoE
    bool                              vmoe_a2_on          = false;    // BANZ_DSV41_DD_VMOE_A2 attached to a bucket
    bool                              vmoe_a2_logged      = false;    // `[DIRECT] vmoe_a2=on` printed for its first launch
    ::ge::HbmAlloc                    shared_tp4_slab{};              // TP4-sharded shared expert FP8 weights + scales (~338 MiB)
    bool                              shared_tp4_on       = false;    // BANZ_DSV41_DD_SHARED_TP4 active
    ::ge::HbmAlloc                    tp4_pp_slab{};                  // TP4 SRAM Ping-Pong MoE workspace tensors (~5.05 MiB global_hbm)
    void*                             tp4_pp_qman_scal_buf  = nullptr; // 64 KiB dynamic HBM QMAN buffer in hbm_shared (matches mme_exec_dev_va hi32)
    ::ge::ChainSlabAllocator::Block   tp4_pp_qman_slab_blk{};          // ChainSlabAllocator block if hbm_shared_pool_ fell back to chain_slab_
    uint64_t                          tp4_pp_qman_dev_va    = 0ULL;    // 256B-aligned VA in hbm_shared (recipe_base[1])
    uint32_t                          tp4_pp_qman_core_addr = 0u;
    uint64_t                          tp4_pp_tok_active_va  = 0ULL;    // I32 [6] per-step active-token mask in HBM
    bool                              tp4_pp_on             = false;   // BANZ_DSV41_DD_TP4_PINGPONG attached (rows <= 6)
    bool                              tp4_pp_logged         = false;   // `[DIRECT] tp4_pingpong=on` printed once
    ::ge::HbmAlloc                    ep4_pp_slab{};                  // EP4 SRAM Ping-Pong MoE workspace tensors (~7.43 MiB global_hbm)
    void*                             ep4_pp_qman_scal_buf  = nullptr; // 192 KiB dynamic HBM QMAN buffer in hbm_shared (matches mme_exec_dev_va hi32)
    ::ge::ChainSlabAllocator::Block   ep4_pp_qman_slab_blk{};          // ChainSlabAllocator block if hbm_shared_pool_ fell back to chain_slab_
    uint64_t                          ep4_pp_qman_dev_va    = 0ULL;    // 256B-aligned VA in hbm_shared (recipe_base[1])
    uint32_t                          ep4_pp_qman_core_addr = 0u;
    uint64_t                          ep4_pp_tok_active_va    = 0ULL;    // I32 [6] per-step active-token mask in HBM
    uint64_t                          ep4_pp_overflow_flag_va = 0ULL;    // I32 [64] sticky overflow latch (1 if any layer n_act > k_sram)
    bool                              ep4_pp_on               = false;   // BANZ_DSV41_DD_EP4_PINGPONG attached (rows <= 6)
    bool                              ep4_pp_logged           = false;   // `[DIRECT] ep4_pingpong=on` printed once
    ::ge::HbmAlloc                    ep4_pp_fb_cfg_slab{};              // Optional wider k_sram fallback cfg_u32[256] (4 KiB)
    void*                             ep4_pp_fb_qman_scal_buf  = nullptr; // Optional wider k_sram fallback dynamic HBM QMAN
    ::ge::ChainSlabAllocator::Block   ep4_pp_fb_qman_slab_blk{};
    uint64_t                          ep4_pp_fb_qman_dev_va    = 0ULL;
    uint32_t                          ep4_pp_fb_qman_core_addr = 0u;
    bool                              ep4_pp_fb_on             = false;
    uint32_t                          mme_attn_keys_per_row = 0u;     // Planned keys_per_row for BANZ_DSV41_DD_MME_ATTN
    std::vector<int32_t>              mme_attn_pb_host;               // Reusable host staging [rows * keys]
    std::vector<int32_t>              mme_attn_sl_host;               // Reusable host staging [rows * keys]
    std::vector<uint32_t>             mme_attn_mask_host;             // Reusable host staging [rows * (keys / 32)]
    std::vector<int32_t>              mme_attn_idx_tmp;               // D2H scratch for on-card indexer sparse list

    void clear(::ge::DirectScalCard& dev, dw::DirectDecodeEngine& eng) noexcept {
        eng.clear();
        hook_chains.clear(dev);
        bucket_hook_indices.clear();
        hook_put_slices.clear();
        route_abi_epoch = 0ULL;
        fp8_scales.clear(dev);
        aux_bf16_tmpls.clear();
        paged_bucket_epoch.clear();
        mme_attn_keys_per_row = 0u;
        mme_attn_pb_host.clear();
        mme_attn_sl_host.clear();
        mme_attn_mask_host.clear();
        mme_attn_idx_tmp.clear();
        if (dev.is_open() && vmoe_scratch.valid()) dev.free_hbm(vmoe_scratch);
        vmoe_scratch = {};
        vmoe_on      = false;
        vmoe_logged  = false;
        if (dev.is_open() && vmoe_a2_scratch.valid()) dev.free_hbm(vmoe_a2_scratch);
        vmoe_a2_scratch     = {};
        vmoe_a2_unpack_kern = {};
        vmoe_a2_on          = false;
        vmoe_a2_logged      = false;
        if (dev.is_open() && shared_tp4_slab.valid()) dev.free_hbm(shared_tp4_slab);
        shared_tp4_slab = {};
        shared_tp4_on   = false;
        if (dev.is_open()) {
            if (tp4_pp_qman_scal_buf != nullptr || tp4_pp_qman_slab_blk.valid()) {
                dev.free_hbm_shared_qman(tp4_pp_qman_scal_buf, tp4_pp_qman_slab_blk);
            }
            if (tp4_pp_slab.valid()) dev.free_hbm(tp4_pp_slab);
        }
        tp4_pp_slab           = {};
        tp4_pp_qman_scal_buf  = nullptr;
        tp4_pp_qman_slab_blk  = {};
        tp4_pp_qman_dev_va    = 0ULL;
        tp4_pp_qman_core_addr = 0u;
        tp4_pp_tok_active_va  = 0ULL;
        tp4_pp_on             = false;
        tp4_pp_logged         = false;
        if (dev.is_open()) {
            if (ep4_pp_qman_scal_buf != nullptr || ep4_pp_qman_slab_blk.valid()) {
                dev.free_hbm_shared_qman(ep4_pp_qman_scal_buf, ep4_pp_qman_slab_blk);
            }
            if (ep4_pp_slab.valid()) dev.free_hbm(ep4_pp_slab);
            if (ep4_pp_fb_qman_scal_buf != nullptr || ep4_pp_fb_qman_slab_blk.valid()) {
                dev.free_hbm_shared_qman(ep4_pp_fb_qman_scal_buf, ep4_pp_fb_qman_slab_blk);
            }
            if (ep4_pp_fb_cfg_slab.valid()) dev.free_hbm(ep4_pp_fb_cfg_slab);
        }
        ep4_pp_slab             = {};
        ep4_pp_qman_scal_buf    = nullptr;
        ep4_pp_qman_slab_blk    = {};
        ep4_pp_qman_dev_va      = 0ULL;
        ep4_pp_qman_core_addr   = 0u;
        ep4_pp_tok_active_va    = 0ULL;
        ep4_pp_overflow_flag_va = 0ULL;
        ep4_pp_on               = false;
        ep4_pp_logged           = false;
        ep4_pp_fb_cfg_slab      = {};
        ep4_pp_fb_qman_scal_buf = nullptr;
        ep4_pp_fb_qman_slab_blk = {};
        ep4_pp_fb_qman_dev_va   = 0ULL;
        ep4_pp_fb_qman_core_addr = 0u;
        ep4_pp_fb_on            = false;
        if (dev.is_open()) {
            if (ws_slab.valid()) dev.free_hbm(ws_slab);
            for (auto& k : loaded_kernels) {
                if (k.text_alloc.valid()) dev.free_hbm(k.text_alloc);
            }
            if (host_mailbox_dev_va != 0ULL) {
                dev.unmap_host(host_mailbox_dev_va);
            }
        }
        ws_slab             = {};
        loaded_kernels.clear();
        host_mailbox_dev_va = 0ULL;
#if defined(__linux__)
        if (host_mailbox_ptr != nullptr && host_mailbox_bytes > 0u) {
            ::munmap(host_mailbox_ptr, host_mailbox_bytes);
        }
#endif
        host_mailbox_ptr   = nullptr;
        host_mailbox_bytes = 0u;
        ready              = false;
    }
};

struct DirectMtpLiveRuntime {
    bool                            ready               = false;
    ::ge::HbmAlloc                  ws_slab{};
    dw::MoeChanScaleTable           fp8_scales{};
    std::vector<dw::RoceFp32Kernel> loaded_kernels;
    void*                           host_mailbox_ptr    = nullptr;
    uint64_t                        host_mailbox_dev_va = 0ULL;
    size_t                          host_mailbox_bytes  = 0u;
    uint64_t                        commit_tap_va[2]    = {0ULL, 0ULL};
    uint64_t                        commit_pos_va[2]    = {0ULL, 0ULL};
    uint64_t                        commit_slots_va[2]  = {0ULL, 0ULL};
    uint32_t                        commit_buf_idx      = 0u;
    uint32_t                        commit_inflight     = 0u;
    std::vector<uint16_t>           scratch_tap;
    std::vector<int32_t>            scratch_tok;
    std::vector<int32_t>            scratch_pos;
    std::vector<int32_t>            scratch_slots;
    std::vector<uint16_t>           scratch_win_mask;
    std::vector<float>              scratch_pre_mix;
    std::vector<float>              scratch_id_comb;

    void clear(::ge::DirectScalCard& dev, dw::direct_mtp::DirectMtpEngine& eng) noexcept {
        eng.clear();
        fp8_scales.clear(dev);
        if (dev.is_open()) {
            if (ws_slab.valid()) dev.free_hbm(ws_slab);
            for (auto& k : loaded_kernels) {
                if (k.text_alloc.valid()) dev.free_hbm(k.text_alloc);
            }
            if (host_mailbox_dev_va != 0ULL) {
                dev.unmap_host(host_mailbox_dev_va);
            }
        }
        ws_slab = {};
        loaded_kernels.clear();
        host_mailbox_dev_va = 0ULL;
#if defined(__linux__)
        if (host_mailbox_ptr != nullptr && host_mailbox_bytes > 0u) {
            ::munmap(host_mailbox_ptr, host_mailbox_bytes);
        }
#endif
        host_mailbox_ptr   = nullptr;
        host_mailbox_bytes = 0u;
        commit_tap_va[0]   = 0ULL;
        commit_tap_va[1]   = 0ULL;
        commit_pos_va[0]   = 0ULL;
        commit_pos_va[1]   = 0ULL;
        commit_slots_va[0] = 0ULL;
        commit_slots_va[1] = 0ULL;
        commit_buf_idx     = 0u;
        commit_inflight    = 0u;
        scratch_tap.clear();
        scratch_tok.clear();
        scratch_pos.clear();
        scratch_slots.clear();
        scratch_win_mask.clear();
        scratch_pre_mix.clear();
        ready = false;
    }
};

struct Cp4DirectChainLiveRuntime {
    bool                            ready = false;
    ::ge::HbmAlloc                  ws_slab{};
    std::vector<dw::RoceFp32Kernel> loaded_kernels;

    void clear(::ge::DirectScalCard& dev, dw::cp4_chain::Cp4DirectChainExecutor& eng) noexcept {
        eng.shutdown();
        if (dev.is_open()) {
            if (ws_slab.valid()) dev.free_hbm(ws_slab);
            for (auto& k : loaded_kernels) {
                if (k.text_alloc.valid()) dev.free_hbm(k.text_alloc);
            }
        }
        ws_slab = {};
        loaded_kernels.clear();
        ready = false;
    }
};

struct Tp4MoeLiveRuntime {
    bool                            ready = false;
    ::ge::HbmAlloc                  ws_slab{};
    std::vector<dw::RoceFp32Kernel> loaded_kernels;

    void clear(::ge::DirectScalCard& dev) noexcept {
        if (dev.is_open()) {
            if (ws_slab.valid()) dev.free_hbm(ws_slab);
            for (auto& k : loaded_kernels) {
                if (k.text_alloc.valid()) dev.free_hbm(k.text_alloc);
            }
        }
        ws_slab = {};
        loaded_kernels.clear();
        ready = false;
    }
};

struct SharedEngramState;

struct AsyncEngramH2dSlot {
    std::shared_ptr<SharedEngramState> st; // non-null only while background CPU gather is running
    uint64_t key       = 0ULL;
    uint64_t gen       = 0ULL;
    uint64_t dst_off   = 0ULL;
    uint64_t src_va    = 0ULL;
    size_t   nbytes    = 0u;
    uint32_t rank      = 0u;
    bool     is_l14    = false;
    bool     has_l14   = false;
    bool     armed     = false;
    bool     cpu_ready = false;
    bool     submitted = false;
    bool     completed = false;
    uint64_t pdma_tgt  = 0ULL;

    void reset() noexcept {
        st.reset();
        key = gen = dst_off = src_va = pdma_tgt = 0ULL;
        nbytes = 0u;
        armed = cpu_ready = submitted = completed = false;
    }
};

struct Rank;
inline bool async_engram_try_submit(Rank& r, AsyncEngramH2dSlot& slot, uint64_t arena_va, std::string* err);
inline bool async_engram_finish(Rank& r, AsyncEngramH2dSlot& slot, uint64_t arena_va, std::string* err);
inline void async_engram_drain_all(Rank& r) noexcept;

// A rank's pinned host RAM for KV pages (map_host_frames), in chunks of 1 GiB mapped on its card, freed with the rank.
struct HostFrames {
    static constexpr uint64_t kChunk = 1ull << 30u;
    std::vector<std::pair<void*, uint64_t>> chunks;  // host address, device address
    uint32_t                                per_chunk = 0u;  // whole frames a chunk holds

    HostFrames()                             = default;
    HostFrames(const HostFrames&)            = delete;
    HostFrames& operator=(const HostFrames&) = delete;
    ~HostFrames() {
#if defined(__linux__)
        for (const auto& [host, va] : chunks) ::munmap(host, kChunk);  // the card closed first: nothing copies any more
#endif
    }
    uint32_t count() const noexcept { return uint32_t(chunks.size()) * per_chunk; }
    uint64_t va(uint32_t frame, uint64_t bytes) const noexcept {
        return chunks[frame / per_chunk].second + uint64_t(frame % per_chunk) * bytes;
    }
};

struct Rank {
    Rank() = default;
    Rank(const Rank&)            = delete;
    Rank& operator=(const Rank&) = delete;
    // The FP32 hook slot is let go first (it reads the collective), then this rank's share of the collective: the last
    // rank's share closes it.
    ~Rank() {
        if (rank == 0u && reduce != nullptr && shared_engram_join_hook) {
            shared_engram_join_hook(reduce);
        }
        cp4_direct_chain_live.clear(card.dev(), cp4_direct_chain);
        cp4_live.clear(card.dev(), cp4_prefill);
        direct_mtp_live.clear(card.dev(), direct_mtp);
        direct_decode_live.clear(card.dev(), direct_decode);
        tp4_moe_live.clear(card.dev());
        mme_idx.clear(card.dev());
        mme_indexer.clear(card.dev());
        mme_attn.clear(card.dev());
        layer_major_prefill.free(card.dev());
        kv_prep_fused.clear(card.dev());
        mhc_pre_fused.clear(card.dev());
        shared_mid_fused.clear(card.dev());
        hc_mixes_mme.clear(card.dev());
        dense_fp8.clear(card.dev());
        vmoe.clear(card.dev());
        compact_moe.clear(card.dev());
        mtp_vmoe.clear(card.dev());
        mtp_compact_moe.clear(card.dev());
        active_idx.clear(card.dev());
        prefill_ar_bf16.clear(card.dev());
        direct_rx_cache.clear(card.dev());
        slim_lm_head_tmpls.clear();
        if (card.dev().is_open()) {
            if (rope_pos_buf.valid()) {
                card.dev().free_hbm(rope_pos_buf);
                rope_pos_buf      = {};
                rope_pos_cap_rows = 0u;
            }
            for (auto& kv : buckets) {
                if (kv.second && kv.second->slab_dev_va != 0ULL) {
                    card.dev().unmap_host(kv.second->slab_dev_va);
                    kv.second->slab_dev_va = 0ULL;
                }
                if (kv.second && kv.second->table_dev_va != 0ULL) {
                    card.dev().unmap_host(kv.second->table_dev_va);
                    kv.second->table_dev_va = 0ULL;
                }
            }
        }
        if (wb_ar_dev_va != 0ULL && card.dev().is_open()) {
            card.dev().unmap_host(wb_ar_dev_va);
            wb_ar_dev_va = 0ULL;
        }
        if (fast_ar_dev_va != 0ULL && card.dev().is_open()) {
            card.dev().unmap_host(fast_ar_dev_va);
            fast_ar_dev_va  = 0ULL;
            fast_ar_send_va = 0ULL;
            fast_ar_recv_va = 0ULL;
        }
        fast_ar_state.reset();
        tap_wb.clear(card.dev());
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
        roce_ksob.clear();
        roce_fp32.reset();
        roce = nullptr;
        roce_mesh.reset();
    }

    const Config*          cfg    = nullptr;
    uint32_t               rank   = 0u;
    dw::MoePackLayout      moe_layout;  // the pack's routed expert layout (detect_moe_layout; EP until read)
    banz::RankOrderReduce* reduce = nullptr;
    ct::Card               card;
    dw::RankDriver         driver;
    dw::WeightAddrs        addrs;
    dw::StepViews          views;
    dw::KvPoolLayout       pool;
    std::vector<dw::NgramState> ngram;      // one n-gram history a chat slot (slots_of)
    uint32_t               table_slot = 0u; // the chat slot the block tables point at (step_slot)
    uint32_t               table_epoch = 0u; // that slot's KvPages::epoch when they were written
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
    dw::KvPageLayout       page;            // BANZ_DSV41_KV_QUANT=1: one FP4 page (every kv source's latents and keys)
    uint64_t               page_va    = 0u; // page 0 on the card; page p is p * page.bytes further on
    uint32_t               page_count = 0u; // every slot's
    HostFrames             host_frames;     // BANZ_DSV41_HOST_KV_GIB: this rank's share of the host tier
    uint32_t               host_misses = 0u; // orders in a row that found the card still computing (HostIo::idle)
    std::unique_ptr<meta::MetaSlab> meta_slab;  // every sink layer's seq_meta and list on the host (write_meta)
    uint64_t               meta_va    = 0u;     // the slab on the card
    std::vector<size_t>    list_slice;          // the slab slice holding sink layer i's list (its source's if shared)
    std::unordered_map<uint32_t, std::unique_ptr<BucketPlan>> buckets;  // step_batch's plans by padded row bucket
    banz::RoceOrShmCollective*    roce = nullptr;  // FP32 collectives' Direct-RoCE (BANZ_DSV41_ROCE_FP32=1), else none
    dw::RoceFp32State             roce_fp32;       // this rank's resident FP32 sum kernel and hook slot
    std::shared_ptr<RoceFp32Mesh> roce_mesh;       // keeps the shared collective open while the rank may use it
    dw::Dsv41KsobAllReduce        roce_ksob;       // opt-in in-chain HW kSob RoCEv2 driver (BANZ_DSV41_ROCE_KSOB=1)
    std::unique_ptr<MtpRank>      mtp;             // Config::mtp: the DSpark plans and rings (setup_mtp), else none
    TapSink                       tap_sink;        // the DSpark hidden tap logger, set on rank 0 of a DSpark run
    std::unique_ptr<dw::EngramGatherPool> engram_pool;  // persistent gather workers for batched engram_rows
    ActiveIdxCache                        active_idx;   // cached active-slot indexer prepared launches
    dw::CompactMoeCache                   compact_moe;  // cached bucketed compact MoE MME chains (prefill)
    dw::Cp4PrefillEngine                  cp4_prefill;  // opt-in 4-way context-parallel prefill (BANZ_DSV41_CP4_PREFILL=1)
    Cp4LiveRuntime                        cp4_live;     // Gaudi 2 live CP4 runtime scratch, kernels & HBM tracking
    dw::cp4_chain::Cp4DirectChainExecutor cp4_direct_chain;      // opt-in unbroken-chain CP4 prefill (BANZ_DSV41_CP4_DIRECT_CHAIN=1)
    Cp4DirectChainLiveRuntime             cp4_direct_chain_live; // Gaudi 2 live CP4 direct-chain kernels & scratch
    dw::DirectDecodeEngine                direct_decode;      // opt-in unbroken-chain Direct-SCAL decode (BANZ_DSV41_DIRECT_DECODE=1)
    DirectDecodeLiveRuntime               direct_decode_live; // Gaudi 2 live Direct-Decode kernels, workspace & PCIe mailbox
    dw::direct_mtp::DirectMtpEngine       direct_mtp;         // opt-in 1-layer Direct-SCAL MTP drafter (BANZ_DSV41_DIRECT_MTP=1)
    DirectMtpLiveRuntime                  direct_mtp_live;    // Gaudi 2 live Direct-MTP kernels & scratch
    dw::tp4moe::Tp4MoeEngine              tp4_moe;            // opt-in TP4 intermediate-sharded MoE (BANZ_DSV41_TP4_MOE=1)
    Tp4MoeLiveRuntime                     tp4_moe_live;       // Gaudi 2 live TP4 MoE kernels & scratch
    dw::VmoeCache                         vmoe;         // opt-in zero-host-sync C=1..8 Vector-MoE (BANZ_DSV41_VMOE=1)
    dw::CompactMoeCache                   mtp_compact_moe; // isolated MtpDraft (L40..L42, n_local=32) CompactMoE cache
    dw::VmoeCache                         mtp_vmoe;        // isolated MtpDraft (L40..L42, n_local=32) VMOE cache
    dw::DenseFp8Cache                     dense_fp8;    // opt-in boot-time PoT FP8_143 dense GEMMs (BANZ_DSV41_DENSE_FP8=1)
    dw::HcMixesMmeCache                   hc_mixes_mme; // opt-in MME hc_mixes_f32 replacement (BANZ_DSV41_HC_MIXES_MME=1)
    dw::KvPrepFusedCache                  kv_prep_fused; // fused KV norm+rope+quant & attn_o inv-rope+quant (BANZ_DSV41_KV_PREP_FUSED=1)
    dw::MhcPreFusedCache                  mhc_pre_fused; // fused 3-in-1 mhc_pre (BANZ_DSV41_MHC_PRE_FUSED=1)
    dw::SharedMidFusedCache               shared_mid_fused; // fused shared-expert rescale+SwiGLU/Q32+FP8 quant (BANZ_DSV41_SHARED_MID_FUSED=1)
    dw::MmeAttnCache                      mme_attn;     // cached MME FlashAttention chains (prefill)
    dw::MmeIdxCache                       mme_idx;      // cached FP8 MME DSA indexer chains (prefill)
    dw::MmeIndexerCache                   mme_indexer;  // opt-in exact BF16 MME DSA indexer (BANZ_DSV41_MME_INDEXER=1)
    dw::LayerMajorPrefillCache            layer_major_prefill; // opt-in layer-major multi-chunk prefill (BANZ_DSV41_LAYER_MAJOR_PREFILL=1)
    std::unordered_map<uint64_t, AsyncFfnArPlan> async_ffn_ar_plans; // per-arena async ffn_allreduce map
    PrefillArBf16Cache                           prefill_ar_bf16;    // opt-in prefill BF16 ffn_allreduce staging
    struct DirectRxReduceCache {
        uint64_t kernel_epoch = 0ULL;
        std::unordered_map<uint64_t, ::ge::PreparedChain> chains;
        void clear(::ge::DirectScalCard& dev) noexcept {
            if (dev.is_open()) {
                for (auto& kv : chains) dev.free_prepared_chain(kv.second);
            }
            chains.clear();
            kernel_epoch = 0ULL;
        }
    };
    DirectRxReduceCache                          direct_rx_cache;    // cached Direct-RX fused consumer chains (W19B)
    ge::HbmAlloc                                 rope_pos_buf{};     // logical RoPE positions for branched MTP_TREE steps
    uint32_t                                     rope_pos_cap_rows = 0u;
    void*                                 wb_ar_host   = nullptr; // NUMA-local WB-cached THP host AR staging
    uint64_t                              wb_ar_dev_va = 0ULL;    // card device VA mapped via map_host()
    size_t                                wb_ar_bytes  = 0u;
    std::shared_ptr<FastShmArState>       fast_ar_state;          // shared 2 MiB THP PCIe-SHM Fast-AR arena
    uint64_t                              fast_ar_dev_va  = 0ULL; // card device VA of FastShmArArena base
    uint64_t                              fast_ar_send_va = 0ULL; // card device VA of send_buf[rank]
    uint64_t                              fast_ar_recv_va = 0ULL; // card device VA of shared recv_buf
    uint64_t                              fast_ar_seq     = 0ULL; // monotonic sequence counter for spin-barrier
    TapWbBuf                              tap_wb;                 // NUMA-local WB-cached THP host D2H tap staging
    Inputs                                cached_batch_in;        // persistent StepIn buffers (zero mmap/munmap churn)
    std::vector<int64_t>                  cached_eg_ids;          // persistent Engram hash ids (zero 256 KiB mmap churn)
    void*                                 shared_eg_host_ptr = nullptr; // borrowed from SharedEngramState
    uint64_t                              shared_eg_dev_va   = 0ULL;    // card device VA mapped via map_host()
    size_t                                shared_eg_bytes    = 0u;
    uint64_t                              shared_eg_gen      = 0ull;    // last SharedEngramState generation seen
    bool                                  shared_eg_map_fail = false;
    void (*shared_engram_join_hook)(const void*) = nullptr;
    std::unordered_map<std::string, uint64_t> step_in_dev_va;     // optional zero-copy dev VA overrides for fill_inputs
    AsyncEngramH2dSlot                        async_eg_l1;        // async PDMA H2D overlap state for L1.eg_rows
    AsyncEngramH2dSlot                        async_eg_l14;       // async PDMA H2D overlap state for L14.eg_rows
    std::function<bool(uint64_t, std::string*)> deferred_l1_hook;  // optional mid-step L1.eg_rows H2D hook after L0
    std::function<bool(uint64_t, std::string*)> deferred_l14_hook; // optional mid-step L14.eg_rows H2D hook after L13
    std::unordered_map<SlimLmHeadKey, ::ge::MmeDescriptorTemplate, SlimLmHeadKeyHash> slim_lm_head_tmpls;
    const banz::OpDispatchRecord*             engram_ar_trace_data = nullptr;
    size_t                                    engram_ar_trace_size = 0u;
    bool                                      engram_has_l0_ar     = false;
    bool                                      engram_has_l13_ar    = false;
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
// ring at row p mod ring) the window plus one chunk (or the CP4 per-rank macro-chunk when BANZ_DSV41_CP4_PREFILL=1),
// so no row of a chunk overwrites a key an earlier row of it still reads; without it the window itself.
inline uint32_t ring_rows(const Rank& r) {
    if (!r.cfg->split) return kWindow;
    uint32_t room = r.chunk;
    if (dw::cp4_prefill_on() && r.cfg->world == dw::kCp4WorldSize) {
        const uint32_t cp4_tp = std::min<uint32_t>(
            std::min<uint32_t>(dw::cp4_max_tp_per_rank(), dw::kCp4MaxTpPerRank), r.max_bucket);
        room = std::max(room, cp4_tp);
    }
    return kWindow + room;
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
    o.tp_sharded_moe  = r.moe_layout.tp_sharded_moe;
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
    return dw::with_moe_layout(std::move(up), r.moe_layout);
}

// Reads how the pack stores the routed experts of the layers into `r.moe_layout`, before anything is compiled: the
// graph, the upload check and Direct Decode all follow it. A pack given as one .bnzw file has no manifest to tag it
// and is read as B4 writes it (EP). Refuses a tag it does not know: such a pack must never be read as EP.
inline bool detect_moe_layout(Rank& r, std::string& err) {
    ge::ModelGraphSpec spec{};
    if (!ge::ModelGraphSpec::load_file(r.cfg->spec_path, spec, &err)) return (err = "spec: " + err, false);
    const dw::MoeModelDims m = dw::moe_model_dims(spec, r.cfg->world);
    std::error_code        ec;
    const bool             ok = std::filesystem::is_directory(r.cfg->pack, ec)
                                    ? dw::read_moe_pack_layout(r.cfg->pack, m, r.moe_layout, &err, int32_t(r.rank))
                                    : dw::parse_moe_layout({}, m, r.moe_layout, &err);
    if (ok && r.rank == 0u) {
        std::printf("[INFO] dsv41 pack moe_layout=%s: %s, %lld experts x %lld a rank%s\n",
                    r.moe_layout.tag.empty() ? "(none)" : r.moe_layout.tag.c_str(),
                    r.moe_layout.tp_sharded_moe ? "TP-sharded" : "EP",
                    static_cast<long long>(r.moe_layout.moe_local_experts),
                    static_cast<long long>(r.moe_layout.moe_local_inter),
                    r.moe_layout.contiguous_w13 ? ", contiguous w1||w3" : "");
    }
    return ok;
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

// The 128 token pages a slot slice holds in every pool: its share of the shared pages, or a whole chat's room.
inline uint32_t slice_pages(const Rank& r) {
    return r.cfg->kv_pages != nullptr ? r.cfg->kv_pages->slice_pages()
                                      : dw::KvPages::pages(std::max(r.cfg->positions, kWindow));
}

// One launch row's compressed block table as first written: the slot slice's own blocks, or a whole chat's entries
// with none mapped under the shared pages.
inline std::vector<int32_t> first_table(const Rank& r, const std::vector<int32_t>& slice, bool compressed) {
    if (r.cfg->kv_pages == nullptr || !compressed || slice.empty()) return slice;
    return std::vector<int32_t>(r.cfg->kv_pages->slot_pages(), -1);
}

// Chat slot `slot`'s block tables over `views` (dw::slot_tables): its shared pages, or its own slice.
inline bool chat_tables(const Rank& r, const dw::StepViews& views, uint32_t slot, std::vector<dw::TableWrite>& out,
                        std::string& err) {
    const dw::KvPages* kp = r.cfg->kv_pages;
    if (kp == nullptr) return dw::slot_tables(views, r.pool, slot, out, &err);
    const dw::SlotPages pages{kp->map(slot), kp->slot_pages()};
    return dw::slot_tables(views, r.pool, slot, out, &err, &pages);
}

// True when chat slot `slot` may feed position `p`: always on its own slice, else only on a page it holds.
inline bool position_mapped(const Rank& r, uint32_t slot, int32_t p, std::string& err) {
    if (r.cfg->kv_pages == nullptr || r.cfg->kv_pages->holds(slot, p)) return true;
    return (err = "slot " + std::to_string(slot) + " holds no KV page for position " + std::to_string(p), false);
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
    const std::vector<int32_t> read  = first_table(r, r.pool.read[i], dw::reads_compressed(kv));
    const std::vector<int32_t> write = first_table(r, r.pool.write[i], true);
    kv.read_blocks  = static_cast<uint32_t>(read.size());
    kv.write_blocks = static_cast<uint32_t>(write.size());
    kv.table_rows   = 1u;
    kv.block_va = ct::put_new(r.card, raw_bytes(read), err);
    kv.table_va = write.empty() ? 0u : ct::put_new(r.card, raw_bytes(write), err);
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

inline bool zero_device(Rank& r, uint64_t va, uint64_t bytes, std::string& err);

// Every slot's FP4 pages (dsv41_kv_quant.hpp), zeros, and each compressed layer's block and tables over them.
inline bool alloc_pages(Rank& r, std::vector<dw::DenseKvVa>& layers, std::string& err) {
    if (!dw::kv_page_layout(layers, r.page, &err)) return false;
    const uint32_t slice = slice_pages(r);
    r.page_count         = slice * slots_of(r);
    const uint64_t bytes = uint64_t(r.page_count) * r.page.bytes;
    r.page_va            = r.card.alloc(bytes, err);
    if (r.page_va == 0u || !zero_device(r, r.page_va, bytes, err)) {
        return (err = std::to_string(r.page_count) + " FP4 KV pages of " + std::to_string(r.page.bytes) + " B: " + err,
                false);
    }
    for (dw::DenseKvVa& kv : layers) {
        const dw::KvPageLayout::Source* src = r.page.find(kv.kv_source);
        if (src == nullptr) continue;  // a window layer: its list never leaves its ring
        kv.comp_va    = r.page_va + src->latent;
        kv.comp_pages = r.page_count;
        kv.page_bytes = r.page.bytes;
    }
    dw::page_tables(layers, slice, r.pool);
    return true;
}

// The KV of every sink layer in one paged pool, zeros at the sequence start, room for slice_pages pages a kv source
// (a page is 128 / ratio compressed rows), each ring ring_rows rows, a slice a chat slot (slots_of; setup pages the
// views over them). Under BANZ_DSV41_KV_QUANT=1 the pool holds the rings alone and the pages are FP4 (alloc_pages).
inline bool alloc_kv(Rank& r, std::string& err) {
    std::vector<dw::DenseKvVa> layers = dw::sink_layers(r.driver.graph());
    const bool                 fp4    = dw::kv_quant_on();
    const uint32_t             tokens = fp4 ? 0u : slice_pages(r) * ge::kDsv41KvBlockTokens;
    for (dw::DenseKvVa& kv : layers) kv.read_split = r.cfg->split;
    if (!dw::kv_pool_layout(layers, tokens, false, r.pool, &err, dw::KvRoom::Tokens) ||
        !widen_rings(r.pool, layers, ring_rows(r), err) || (fp4 && !alloc_pages(r, layers, err))) {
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

// Index source x's index key pool (a kv source's own, zeros, slice_pages blocks of 128 / ratio rows a slot slice, an
// identity block table or an unmapped one under the shared pages); a source past it reads its key source's pool.
inline bool alloc_key_pool(Rank& r, dw::IndexerVa& x, std::string& err) {
    for (const dw::IndexerVa& s : r.views.indexer) {
        if (s.layer != x.key_source || x.key_source == x.layer) continue;
        std::tie(x.blocks, x.slice_blocks, x.keys_va, x.table_va, x.pages, x.page_bytes) =
            std::tuple(s.blocks, s.slice_blocks, s.keys_va, s.table_va, s.pages, s.page_bytes);
        return true;
    }
    if (x.key_source != x.layer) return (err = "index source " + std::to_string(x.layer) + " has no key pool", false);
    x.slice_blocks = slice_pages(r);
    std::vector<int32_t> slice(x.slice_blocks);
    for (uint32_t b = 0; b < x.slice_blocks; ++b) slice[b] = int32_t(b);
    const std::vector<int32_t> table = first_table(r, slice, true);
    x.blocks             = static_cast<uint32_t>(table.size());
    if (const dw::KvPageLayout::Source* src = r.page.find(x.layer); src != nullptr) {  // its block of the FP4 pages
        x.keys_va    = r.page_va + src->key;
        x.pages      = r.page_count;
        x.page_bytes = r.page.bytes;
        x.table_va   = ct::put_new(r.card, raw_bytes(table), err);
        return x.table_va != 0u;
    }
    const uint64_t slot  = uint64_t(x.slice_blocks) * (ge::kDsv41KvBlockTokens / x.ratio) * x.head_dim * 2u;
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
    uint64_t                   cand   = 0u;
    for (dw::IndexerVa& x : xs) {
        x.table_rows = 1u;
        if (cand == 0u) cand = ct::put_new(r.card, Bytes(size_t(x.cand) * 4u, 0u), err);
        x.cand_va = cand;
        for (const dw::DenseKvVa& kv : r.views.kv) {
            if (kv.layer == x.layer) std::tie(x.list_va, x.list_width) = std::tuple(kv.mask_va, kv.list_width);
        }
        if (!alloc_key_pool(r, x, err) || x.list_va == 0u || cand == 0u) {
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
    uint32_t tail_chunk = r.chunk;
    if (dw::cp4_prefill_on() && r.cfg->world == dw::kCp4WorldSize) {
        const uint32_t cp4_tp = std::min<uint32_t>(
            std::min<uint32_t>(dw::cp4_max_tp_per_rank(), dw::kCp4MaxTpPerRank), r.max_bucket);
        tail_chunk = std::max(tail_chunk, cp4_tp);
    }
    const uint32_t rows = tail_rows(tail_chunk);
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
    if (dw::dense_fp8_on()) return true;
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
            // Whole 256 wide tiles, or those plus the 64 wide tail of a TP4-sharded w2 (K = 576, bytes_k = 288): the
            // kernel swizzles `bytes_k & ~127` and leaves the 32 B tail in linear nibbles, as its readers expect.
            if (!dw::swizzle_k_ok(cols) || rows == 0u) {
                return (err = "BANZ_DSV41_SWZ_WEIGHTS: piece of " + g.key + " is " + std::to_string(cols) +
                              " wide, not n x 256 or n x 256 + 64", false);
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
    const bool keep_backbone_linear = dw::a2_sram_unpack_on();
    const bool use_fast_swz_compact = !keep_backbone_linear && dw::fast5_swz_on() && !dw::fast5_swz_ep4_only_on();
    r.compact_moe.fp8_scales.prefer_fast_linear_unpack = keep_backbone_linear;
    r.compact_moe.fp8_scales.prefer_fast_swz_unpack    = use_fast_swz_compact;
    r.mtp_compact_moe.fp8_scales.prefer_fast_swz_unpack = use_fast_swz_compact;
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
    bool ok = true;
    if (keep_backbone_linear) {
        // Reserve every backbone routed FP4 VA in `seen` without launching the SWZ-0x100 kernel
        // so the MTP swizzle loop below ONLY swizzles MTP experts (~288 pieces) and NEVER touches
        // the 40-layer backbone routed experts (which stay native linear `.bnzw`).
        size_t skipped_backbone_pieces = 0u;
        for (const dw::GemmSource& g : dw::gemm_sources(r.driver.graph())) {
            if (g.expand != dw::Expand::Fp4K32) continue;
            const size_t dot = g.key.rfind('.');
            const std::string_view op = (dot != std::string::npos && dot + 1u < g.key.size())
                ? std::string_view(g.key.data() + dot + 1u, g.key.size() - dot - 1u)
                : std::string_view(g.key);
            if (op != "dsv4_moe_up" && op != "dsv4_moe_down") continue;
            for (const dw::BPiece& p : g.pieces) {
                const auto wit = r.addrs.sources.find(p.weight);
                if (wit != r.addrs.sources.end() && seen.insert(wit->second).second) {
                    ++skipped_backbone_pieces;
                }
            }
        }
        if (r.rank == 0u) {
            std::printf("[INFO] rank 0 BANZ_DSV41_A2_SRAM_UNPACK=1: kept %zu backbone routed FP4 pieces native linear (0 ms repack, 0 extra HBM)\n",
                        skipped_backbone_pieces);
        }
    } else {
        ok = swizzle_graph_fp4(r, r.driver.graph(), kern, seen, count, launches, total_bytes, err);
    }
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
    if (!detect_moe_layout(r, err)) return false;
    const dw::DriverOptions o = options(r, *win);
    if (!r.driver.compile(o, &err) || !upload_weights(r, o, err)) return false;
    r.card.held().emplace_back();
    if (!dw::load_card_kernels(r.card.dev(), r.cfg->elfs, r.driver.registry(), r.card.held().back(), &err,
                               dw::kv_quant_on())) {
        return false;
    }
    if (!preexpand_dense_bf16(r, err)) return false;
    if (dw::dense_fp8_on()) {
        if (!r.dense_fp8.init(r.card.dev(), r.driver, r.addrs, r.cfg->elfs, r.rank, &err)) {
            return false;
        }
        if (!r.dense_fp8.ensure_scratch(r.card.dev(), std::max<uint32_t>(r.max_bucket, 2048u), 0u, &err)) {
            return false;
        }
        for (const auto& [k, e] : r.dense_fp8.entries) {
            r.addrs.op_weight_vas[k] = e.weight_f8_va;
        }
        if (dw::step_shared_tp4_on() && r.cfg != nullptr && r.cfg->world == 4u) {
            std::string st_err;
            if (!r.dense_fp8.ensure_shared_tp4(r.card.dev(), r.cfg->elfs, r.rank, r.cfg->world, &st_err) &&
                r.rank == 0u && !st_err.empty()) {
                std::fprintf(stderr, "[WARN] %s\n", st_err.c_str());
            }
        }
    }
    if (dw::hc_mixes_mme_on()) {
        if (!r.hc_mixes_mme.init(r.card.dev(), r.driver, r.addrs, r.cfg->elfs, r.rank, &err)) {
            return false;
        }
    }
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

// Minimum payload bytes for in-chain HW `kSob` RoCEv2 AllReduce (`BANZ_DSV41_ROCE_KSOB_MIN_BYTES`).
// Defaults to 4096 B when `BANZ_DSV41_ROCE_KSOB=1` so `b=1` decode (`10 KiB` BF16 `mixer_allreduce`,
// `20 KiB` FP32 `ffn_allreduce`) stays on in-chain `kSob` even when `BANZ_DSV41_ROCE_MIN_BYTES=65536`
// guards host-doorbell Direct-RoCE.
inline size_t roce_ksob_min_bytes() noexcept {
    if (const char* v = std::getenv("BANZ_DSV41_ROCE_KSOB_MIN_BYTES"); v != nullptr && v[0] != '\0') {
        char* end = nullptr;
        const unsigned long long n = std::strtoull(v, &end, 10);
        if (end != v && *end == '\0') return static_cast<size_t>(n);
    }
    return dw::roce_ksob_on() ? 4096u : 0u;
}

inline bool fast_shm_ar_ready(const Rank& r) noexcept {
    if (r.cfg == nullptr || r.cfg->world != FastShmArArena::kWorld) return false;
    if (r.fast_ar_state == nullptr || r.fast_ar_state->arena == nullptr) return false;
    if (r.fast_ar_send_va == 0ULL || r.fast_ar_recv_va == 0ULL || r.rank >= FastShmArArena::kWorld) return false;
    const FastShmArArena* a = r.fast_ar_state->arena;
    return a->ready_mask.load(std::memory_order_acquire) == ((1u << FastShmArArena::kWorld) - 1u) &&
           a->failed.load(std::memory_order_acquire) == 0u &&
           !a->aborted.load(std::memory_order_acquire);
}

inline size_t fast_shm_ar_effective_max_bytes(const Rank& r) noexcept {
    const size_t cap = fast_shm_ar_max_bytes();
    if (cap == 0u || !fast_shm_ar_ready(r)) return 0u;
    return cap;
}

inline size_t effective_ksob_min_bytes(const Rank& r) noexcept {
    const size_t base = roce_ksob_min_bytes();
    const size_t fmax = fast_shm_ar_effective_max_bytes(r);
    return (fmax > 0u) ? std::max(base, fmax + 1u) : base;
}

inline bool fast_shm_all_reduce(Rank& r, uint64_t dev_va, size_t bytes, banz::ReduceDtype dtype,
                                std::string* err) {
    FastShmArArena* arena = r.fast_ar_state ? r.fast_ar_state->arena : nullptr;
    const size_t elem_b   = (dtype == banz::ReduceDtype::Bf16) ? sizeof(uint16_t) : sizeof(float);
    if (arena == nullptr || r.fast_ar_send_va == 0ULL || r.fast_ar_recv_va == 0ULL ||
        r.rank >= FastShmArArena::kWorld || bytes > FastShmArArena::kSlotBytes || (bytes % elem_b) != 0u) {
        if (err != nullptr) *err = "fast_shm_ar: invalid state or payload size";
        return false;
    }
    if (arena->aborted.load(std::memory_order_acquire)) {
        if (err != nullptr) *err = "fast_shm_ar: aborted";
        return false;
    }
    auto& dev = r.card.dev();
    if (!dev.memcpy_d2h(r.fast_ar_send_va, dev_va, bytes, nullptr, err)) {
        arena->aborted.store(true, std::memory_order_release);
        if (r.reduce != nullptr) r.reduce->abort();
        return false;
    }
    const uint64_t seq        = ++r.fast_ar_seq;
    arena->meta[r.rank].bytes = bytes;
    arena->meta[r.rank].dtype = dtype;
    arena->ready_seq[r.rank].v.store(seq, std::memory_order_release);

    constexpr uint32_t kSpinBeforeYield = 131072u;
    for (uint32_t k = 0u; k < FastShmArArena::kWorld; ++k) {
        uint32_t iters = 0u;
        while (arena->ready_seq[k].v.load(std::memory_order_acquire) < seq) {
            if (arena->aborted.load(std::memory_order_acquire)) {
                if (err != nullptr) *err = "fast_shm_ar: peer aborted during ready barrier";
                return false;
            }
            if (iters < kSpinBeforeYield) {
                fast_ar_cpu_relax();
                ++iters;
            } else {
                std::this_thread::yield();
            }
        }
    }

    bool meta_ok = true;
    for (uint32_t k = 0u; k < FastShmArArena::kWorld; ++k) {
        if (arena->meta[k].bytes != bytes || arena->meta[k].dtype != dtype) {
            meta_ok = false;
            break;
        }
    }
    if (!meta_ok) {
        arena->aborted.store(true, std::memory_order_release);
        if (r.reduce != nullptr) r.reduce->abort();
        if (err != nullptr) *err = "fast_shm_ar: ranks disagree on payload size or dtype";
        return false;
    }

    if (bytes > 0u) {
        if (dtype == banz::ReduceDtype::Bf16) {
            const size_t elems = bytes / sizeof(uint16_t);
            const size_t chunk = (elems / FastShmArArena::kWorld) & ~size_t(15u);
            const size_t beg   = size_t(r.rank) * chunk;
            const size_t cnt   = (r.rank + 1u == FastShmArArena::kWorld) ? (elems - beg) : chunk;
            const auto*  s0    = reinterpret_cast<const uint16_t*>(arena->send_buf[0]) + beg;
            const auto*  s1    = reinterpret_cast<const uint16_t*>(arena->send_buf[1]) + beg;
            const auto*  s2    = reinterpret_cast<const uint16_t*>(arena->send_buf[2]) + beg;
            const auto*  s3    = reinterpret_cast<const uint16_t*>(arena->send_buf[3]) + beg;
            auto*        dst   = reinterpret_cast<uint16_t*>(arena->recv_buf) + beg;
            fast_ar_sum4_bf16_rank_order(s0, s1, s2, s3, dst, cnt);
        } else {
            const size_t elems = bytes / sizeof(float);
            const size_t chunk = (elems / FastShmArArena::kWorld) & ~size_t(15u);
            const size_t beg   = size_t(r.rank) * chunk;
            const size_t cnt   = (r.rank + 1u == FastShmArArena::kWorld) ? (elems - beg) : chunk;
            const auto*  s0    = reinterpret_cast<const float*>(arena->send_buf[0]) + beg;
            const auto*  s1    = reinterpret_cast<const float*>(arena->send_buf[1]) + beg;
            const auto*  s2    = reinterpret_cast<const float*>(arena->send_buf[2]) + beg;
            const auto*  s3    = reinterpret_cast<const float*>(arena->send_buf[3]) + beg;
            auto*        dst   = reinterpret_cast<float*>(arena->recv_buf) + beg;
            fast_ar_sum4_fp32_rank_order(s0, s1, s2, s3, dst, cnt);
        }
    }

    arena->done_seq[r.rank].v.store(seq, std::memory_order_release);
    for (uint32_t k = 0u; k < FastShmArArena::kWorld; ++k) {
        uint32_t iters = 0u;
        while (arena->done_seq[k].v.load(std::memory_order_acquire) < seq) {
            if (arena->aborted.load(std::memory_order_acquire)) {
                if (err != nullptr) *err = "fast_shm_ar: peer aborted during done barrier";
                return false;
            }
            if (iters < kSpinBeforeYield) {
                fast_ar_cpu_relax();
                ++iters;
            } else {
                std::this_thread::yield();
            }
        }
    }
    std::atomic_thread_fence(std::memory_order_seq_cst);

    if (!dev.memcpy_h2d(dev_va, r.fast_ar_recv_va, bytes, nullptr, err)) {
        arena->aborted.store(true, std::memory_order_release);
        if (r.reduce != nullptr) r.reduce->abort();
        return false;
    }
    return true;
}

// Opt-out lever (`BANZ_DSV41_MME_IDX_KSOB_AR`, default ON = `1`):
// Routes BF16 `idx_allreduce` (both trimmed `active_slots` and untrimmed full slots) through
// in-chain hardware `kSob` RoCEv2 (`roce_ksob.kick_allreduce_async` + `finish_allreduce_async`
// on split layers for RDMA overlap behind `mla_q_b_proj` + `kv_prep`, or `roce_ksob.allreduce_bf16`
// on non-split layers), allowing `mme_idx` (`score_async=true`) to launch with zero host drain.
inline bool mme_idx_ksob_ar_on() noexcept {
    const char* v = std::getenv("BANZ_DSV41_MME_IDX_KSOB_AR");
    return v == nullptr || std::strcmp(v, "0") != 0;
}

// Opt-in prefill BF16 AllReduce for FP32 `ffn_allreduce` (`moe_y`) on large prefill buckets:
// casts FP32 `moe_y` -> BF16 staging (`banz_dsv4_moe_combine_f32` mode 1), runs canonical TP4 BF16
// Direct-RoCE AllReduce (halving wire bytes), and casts BF16 -> FP32 `moe_y` (mode 0). Default off (`0`).
inline bool prefill_ar_bf16_on() noexcept {
    const char* v = std::getenv("BANZ_DSV41_PREFILL_AR_BF16");
    return v != nullptr && std::strcmp(v, "1") == 0;
}

inline uint32_t prefill_ar_bf16_min_rows() noexcept {
    if (const char* v = std::getenv("BANZ_DSV41_PREFILL_AR_BF16_MIN_ROWS"); v != nullptr && v[0] != '\0') {
        char* end = nullptr;
        const unsigned long n = std::strtoul(v, &end, 10);
        if (end != v && *end == '\0' && n >= 1ul) return static_cast<uint32_t>(n);
    }
    return 256u;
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
        if (cfg->world == dw::kCp4WorldSize) {
            mesh->cp4_mesh = std::make_shared<dw::Cp4MeshSync>(dw::kCp4WorldSize);
        }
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
    if (dw::roce_ksob_on()) cfg.provision_ksob_qps = true;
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
        if (dw::roce_ksob_on()) {
            std::string kerr;
            if (r.roce_ksob.init(r.card.dev(), *r.roce, r.cfg->elfs, r.rank, r.cfg->world, &kerr)) {
                if (r.rank == 0u) {
                    std::fprintf(stderr,
                                 "[INFO] dsv41 roce_ksob: enabled in-chain HW kSob RoCEv2 AllReduce "
                                 "(tx_sync=%d async=%d tx_stage=%d rs_ag_cache=%d bf16_wire=%d small_ring128=%d min_bytes=%zu no_host_wait_max_bytes=%zu)\n",
                                 dw::roce_ksob_tx_sync_on() ? 1 : 0, dw::roce_ksob_async_on() ? 1 : 0,
                                 r.roce_ksob.tx_stage_enabled() ? 1 : 0, r.roce_ksob.rs_ag_dst_cache_enabled() ? 1 : 0,
                                 r.roce_ksob.bf16_wire_ready() ? 1 : 0,
                                 r.roce_ksob.small_ring128_active() ? 1 : 0,
                                 roce_ksob_min_bytes(), r.roce_ksob.no_host_wait_max_bytes());
                }
            } else if (r.rank == 0u) {
                std::fprintf(stderr, "[WARN] dsv41 roce_ksob: init failed (%s); falling back to host-doorbell Direct-RoCE\n",
                             kerr.c_str());
            }
        }
        return;
    }
    r.roce_fp32.reset();
    std::fprintf(stderr, "[WARN] rank %u BANZ_DSV41_ROCE_FP32=1 but Direct-RoCE is off (%s): FP32 collectives fail "
                         "closed; unset it for the host rank order reduce\n", r.rank, why.c_str());
}

// ---- 4-Way Context-Parallel (CP4) Prefill Setup & Live Gaudi 2 Collectives (BANZ_DSV41_CP4_PREFILL=1) ----

inline std::shared_ptr<dw::Cp4MeshSync> cp4_mesh_of(const Config* cfg) {
    if (cfg == nullptr) return nullptr;
    if (auto rm = roce_mesh_of(cfg); rm != nullptr && rm->cp4_mesh != nullptr) {
        return rm->cp4_mesh;
    }
    static std::mutex                                                          mu;
    static std::unordered_map<const Config*, std::weak_ptr<dw::Cp4MeshSync>> meshes;
    const std::lock_guard<std::mutex>                                          lock(mu);
    std::shared_ptr<dw::Cp4MeshSync> m = meshes[cfg].lock();
    if (m == nullptr) {
        m = std::make_shared<dw::Cp4MeshSync>(dw::kCp4WorldSize);
        meshes[cfg] = m;
    }
    return m;
}

// Fast HBM->HBM copy on Gaudi 2: uses 24-TPC `banz_moe_mme_ops_bf16.o` Mode 0 (`flags=4`, 2 TB/s) for
// 256B-aligned multi-row buffers and falls back seamlessly to PDMA scratch bounce for small/odd sizes.
inline bool cp4_copy_hbm(Rank& r, uint64_t dst_va, uint64_t src_va, uint64_t bytes, std::string* err) {
    if (bytes == 0ULL || dst_va == src_va) return true;
    auto& dev = r.card.dev();
    if (!dev.is_open()) {
        if (err != nullptr) *err = "cp4_copy_hbm: device closed";
        return false;
    }
    if (r.cp4_live.moe_ops_va != 0ULL && r.cp4_live.copy_iota_va != 0ULL && r.cp4_live.dummy_sc_va != 0ULL &&
        bytes >= 4096ULL && (bytes % 256ULL) == 0ULL) {
        uint32_t row_b = 10240u;
        if ((bytes % 10240ULL) == 0ULL) {
            row_b = 10240u;
        } else if ((bytes % 5120ULL) == 0ULL) {
            row_b = 5120u;
        } else if ((bytes % 4096ULL) == 0ULL) {
            row_b = 4096u;
        } else if ((bytes % 1024ULL) == 0ULL) {
            row_b = 1024u;
        } else {
            row_b = 256u;
        }
        const uint64_t total_rows = bytes / uint64_t(row_b);
        const uint32_t max_rows   = r.cp4_live.copy_iota_cap;
        uint64_t       done_rows  = 0ULL;
        while (done_rows < total_rows) {
            const uint32_t n_rows = static_cast<uint32_t>(std::min<uint64_t>(total_rows - done_rows, max_rows));
            const uint64_t byte_off = done_rows * uint64_t(row_b);
            const uint32_t tpcs   = std::min<uint32_t>(std::max<uint32_t>(1u, n_rows), banz::kG2DefaultTpcCores);
            const uint32_t box0   = std::max<uint32_t>(1u, (n_rows + tpcs - 1u) / tpcs);
            ::ge::TpcLaunchParams p{};
            p.kernel_text_hbm_va = r.cp4_live.moe_ops_va;
            p.code_hash          = r.cp4_live.moe_ops_hash;
            p.small_vlm          = r.cp4_live.moe_ops_svlm;
            p.grid_size[0]       = n_rows;
            p.grid_size[1]       = 1u;
            p.box_size[0]        = box0;
            p.box_size[1]        = 1u;
            p.tensors = {
                ::ge::make_tpc_tensor_2d(src_va + byte_off, ::ge::kTpcDtUint8, row_b, n_rows),
                ::ge::make_tpc_tensor_2d(r.cp4_live.copy_iota_va, ::ge::kTpcDtInt32, n_rows, 1u),
                ::ge::make_tpc_tensor_2d(r.cp4_live.dummy_sc_va, ::ge::kTpcDtFp32, 1u, 1u),
                ::ge::make_tpc_tensor_2d(dst_va + byte_off, ::ge::kTpcDtUint8, row_b, n_rows),
                ::ge::make_tpc_tensor_2d(r.cp4_live.dummy_sc_va, ::ge::kTpcDtFp32, 1u, 1u),
                ::ge::make_tpc_tensor_2d(r.cp4_live.dummy_sc_va, ::ge::kTpcDtFp32, 1u, 1u),
            };
            p.srfs = {0u, row_b, n_rows, 0u, 4u, 0u};
            if (!dev.launch_tpc_sync(p, nullptr, err)) return false;
            done_rows += n_rows;
        }
        return true;
    }
    if (dev.scratch_host_ptr() == nullptr || dev.scratch_dev_va() == 0ULL || dev.scratch_bytes() == 0ULL) {
        if (err != nullptr) *err = "cp4_copy_hbm: missing PDMA scratch buffer";
        return false;
    }
    const uint64_t cap = dev.scratch_bytes();
    for (uint64_t off = 0ULL; off < bytes; off += cap) {
        const uint64_t chunk = std::min<uint64_t>(cap, bytes - off);
        if (!dev.memcpy_d2h(dev.scratch_dev_va(), src_va + off, chunk, nullptr, err)) return false;
        if (!dev.memcpy_h2d(dst_va + off, dev.scratch_dev_va(), chunk, nullptr, err)) return false;
    }
    return true;
}

// Canonical left-to-right BF16 reduction (`banz_roce_reduce_bf16.o`) for 2..4 input buffers.
inline bool cp4_reduce_bf16_n(Rank& r, uint32_t world_n, const uint64_t* slot_vas, uint64_t dst_va,
                              size_t numel, std::string* err) {
    if (numel == 0u) return true;
    if (world_n < 2u || world_n > 4u || !r.cp4_live.bf16_reduce_kern.valid()) {
        if (err != nullptr) *err = "cp4_reduce_bf16_n: invalid world_n or bf16_reduce kernel not loaded";
        return false;
    }
    banz::DeterministicReduceDesc desc{};
    desc.world_size = world_n;
    desc.local_rank = (r.rank < world_n) ? r.rank : 0u;
    desc.numel      = numel;
    desc.elem_bytes = sizeof(uint16_t);
    desc.dst_hbm_va = dst_va;
    for (uint32_t i = 0u; i < world_n; ++i) desc.slot_hbm_vas[i] = slot_vas[i];
    ::ge::TpcLaunchParams params{};
    if (!banz::build_roce_reduce_tpc_params(banz::RoceReduceKernelKind::BanzRoceReduceBf16,
                                            r.cp4_live.bf16_reduce_kern.dev_va(),
                                            r.cp4_live.bf16_reduce_kern.code_hash,
                                            desc, params, 0ULL, banz::kG2DefaultTpcCores, err)) {
        return false;
    }
    params.small_vlm = r.cp4_live.bf16_reduce_kern.small_vlm;
    return r.card.dev().launch_tpc_sync(params, nullptr, err);
}

inline dw::Cp4CollectiveOps make_rank_cp4_collectives(Rank& r, dw::Cp4MeshSync& mesh) {
    auto local_copy = [&r](uint32_t /*rank*/, uint64_t dst_va, uint64_t src_va, uint64_t bytes,
                           std::string* err) -> bool {
        return cp4_copy_hbm(r, dst_va, src_va, bytes, err);
    };
    auto reduce4 = [&r](uint32_t /*rank*/, const std::array<uint64_t, dw::kCp4WorldSize>& slot_vas,
                        uint64_t dst_va, size_t elems, std::string* err) -> bool {
        return cp4_reduce_bf16_n(r, dw::kCp4WorldSize, slot_vas.data(), dst_va, elems, err);
    };
    return dw::make_roce_cp4_collectives(*r.roce, mesh, std::move(local_copy), std::move(reduce4), 10000.0);
}

inline dw::Cp4ModelDims build_cp4_dims_from_spec(const ::ge::ModelGraphSpec& spec, const Rank& r) {
    dw::Cp4ModelDims d{};
    d.num_layers         = spec.num_hidden_layers;
    d.hidden_size        = spec.hidden_size;
    d.hc_mult            = std::max<uint32_t>(1u, spec.residual.hc_mult);
    d.num_heads          = spec.attention.num_attention_heads;
    d.head_dim           = spec.attention.head_dim;
    d.q_lora_rank        = spec.attention.q_lora_rank;
    d.kv_lora_rank       = spec.attention.kv_lora_rank;
    d.o_groups           = std::max<uint32_t>(1u, spec.attention.o_groups);
    d.o_lora_rank        = spec.attention.o_lora_rank;
    d.shared_inter       = (spec.ffn.moe.shared_intermediate_size > 0u)
                               ? spec.ffn.moe.shared_intermediate_size
                               : spec.ffn.moe.moe_intermediate_size;
    d.moe_inter          = spec.ffn.moe.moe_intermediate_size;
    d.num_routed_experts = spec.ffn.moe.n_routed_experts;
    d.top_k              = spec.ffn.moe.num_experts_per_tok;
    d.sliding_window     = (spec.attention.sliding_window_size > 0u) ? spec.attention.sliding_window_size : kWindow;
    d.sparse_topk        = (spec.attention.sparse_indexer.topk_tokens > 0u)
                               ? spec.attention.sparse_indexer.topk_tokens
                               : kTopK;
    d.idx_num_heads      = spec.attention.sparse_indexer.num_heads;
    d.idx_head_dim       = spec.attention.sparse_indexer.head_dim;
    d.kv_block_tokens    = ::ge::kDsv41KvBlockTokens;
    d.vocab_size         = spec.vocab_size;
    d.compressor_tail_ring = r.views.tails.empty() ? tail_rows(r.chunk) : r.views.tails.front().ring;

    d.kv_source_layers.clear();
    d.kv_source_ratios.clear();
    d.index_source_layers.clear();
    d.engram_layers.clear();
    for (uint32_t li = 0u; li < d.num_layers; ++li) {
        if (spec.is_kv_source_layer(li)) {
            d.kv_source_layers.push_back(li);
            d.kv_source_ratios.push_back(std::max<uint32_t>(1u, spec.compress_ratio(li)));
        }
        if (spec.is_index_source_layer(li)) {
            d.index_source_layers.push_back(li);
        }
        if (spec.is_engram_layer(li)) {
            d.engram_layers.push_back(li);
        }
    }
    return d;
}

inline void init_cp4_prefill(Rank& r, bool setup_ok) {
    if (!dw::cp4_prefill_on()) return;
    if (r.cfg == nullptr || r.cfg->world != dw::kCp4WorldSize) {
        if (r.rank == 0u) {
            std::fprintf(stderr, "[WARN] dsv41 cp4_prefill: disabled (requires world == 4)\n");
        }
        return;
    }

    auto mesh = cp4_mesh_of(r.cfg);
    if (mesh == nullptr) return;
    r.cp4_live.mesh = mesh;

    std::string why;
    bool local_ok = setup_ok && r.card.dev().is_open() && r.roce != nullptr && r.dense_fp8.ready &&
                    r.cfg->first == 0u && r.cfg->split && r.card.dev().has_qman_chain_sync();
    if (!local_ok) {
        if (!setup_ok) why = "rank setup failed";
        else if (r.roce == nullptr) why = "requires BANZ_DSV41_ROCE_FP32=1 Direct-RoCE mesh";
        else if (!r.dense_fp8.ready) why = "requires BANZ_DSV41_DENSE_FP8=1";
        else if (!r.cfg->split) why = "requires read_split KV layout";
        else if (r.cfg->first != 0u) why = "requires full backbone (first == 0)";
        else why = "device or QMAN chain sync not ready";
    }

    const auto& spec = r.driver.graph().spec();
    const dw::Cp4ModelDims dims = build_cp4_dims_from_spec(spec, r);
    dw::Cp4Config cfg = dw::Cp4Config::from_env();
    // Resolve max_tp_per_rank from requested cap, largest row bucket, and window-ring headroom (2176 => full 2048).
    const uint32_t clamped_tp = dw::resolve_cp4_max_tp_per_rank(
        cfg.max_tp_per_rank, r.max_bucket, ring_rows(r), dims.sliding_window);
    if (clamped_tp < dw::kCp4ShardAlignTokens) {
        local_ok = false;
        if (why.empty()) why = "ring_rows / r.max_bucket too small for CP4 shard alignment (64)";
    } else {
        cfg.max_tp_per_rank = clamped_tp;
    }
    cfg.shared_weights_replicated = true;
    cfg.attn_oa_fp8 = (r.dense_fp8.find(0, "attn_o_a_proj") != nullptr);
    // Reserve extra margin because `plan_buckets` runs after `setup` (~1.2 GiB bucket arena + caches).
    cfg.hbm_safety_margin_bytes = 1536ULL * 1024ULL * 1024ULL;

    std::vector<dw::Cp4LocalLayerWeights> local_layers;
    if (local_ok) {
        local_layers.resize(dims.num_layers);
        for (uint32_t li = 0u; li < dims.num_layers && local_ok; ++li) {
            dw::Cp4LocalLayerWeights& lw = local_layers[li];
            const auto* qb   = r.dense_fp8.find(static_cast<int32_t>(li), "mla_q_b_proj");
            const auto* wob  = r.dense_fp8.find(static_cast<int32_t>(li), "attn_o_b_proj");
            const auto* shup = r.dense_fp8.find(static_cast<int32_t>(li), "dsv4_shared_up");
            const auto* shdn = r.dense_fp8.find(static_cast<int32_t>(li), "dsv4_shared_down");
            if (qb == nullptr || wob == nullptr || shup == nullptr || shdn == nullptr) {
                local_ok = false;
                why      = "missing DenseFp8 weights on layer " + std::to_string(li);
                break;
            }
            lw.qb_f8_va           = qb->weight_f8_va;
            lw.qb_scale_va        = qb->c_scale_va;
            lw.wo_b_f8_va         = wob->weight_f8_va;
            lw.wo_b_scale_va      = wob->c_scale_va;
            lw.shared_up_f8_va    = shup->weight_f8_va;
            lw.shared_up_scale_va = shup->c_scale_va;
            lw.shared_dn_f8_va    = shdn->weight_f8_va;
            lw.shared_dn_scale_va = shdn->c_scale_va;

            if (cfg.attn_oa_fp8) {
                const auto* woa = r.dense_fp8.find(static_cast<int32_t>(li), "attn_o_a_proj");
                if (woa == nullptr) {
                    local_ok = false;
                    why      = "missing DenseFp8 attn_o_a_proj on layer " + std::to_string(li);
                    break;
                }
                lw.wo_a_f8_va    = woa->weight_f8_va;
                lw.wo_a_scale_va = woa->c_scale_va;
            } else {
                const std::string key = "L" + std::to_string(li) + ".attn_o_a_proj";
                const auto it = r.addrs.op_weight_vas.find(key);
                if (it == r.addrs.op_weight_vas.end() || it->second == 0ULL) {
                    local_ok = false;
                    why      = "missing BF16 " + key;
                    break;
                }
                lw.wo_a_f8_va    = it->second;
                lw.wo_a_scale_va = 0ULL;
            }

            const std::string p_win = "L" + std::to_string(li) + ".attn_causal_paged|attn_sink";
            const std::string p_dsa = "L" + std::to_string(li) + ".attn_mla_dsa_sparse|attn_sink";
            if (const auto it = r.addrs.params.find(p_win); it != r.addrs.params.end()) {
                lw.attn_sink_va = it->second;
            } else if (const auto it2 = r.addrs.params.find(p_dsa); it2 != r.addrs.params.end()) {
                lw.attn_sink_va = it2->second;
            } else {
                local_ok = false;
                why      = "missing attn_sink param on layer " + std::to_string(li);
                break;
            }

            if (dims.is_index_source(li)) {
                const auto* iqb = r.dense_fp8.find(static_cast<int32_t>(li), "idx_wq_b");
                const std::string wp_key = "L" + std::to_string(li) + ".idx_wproj";
                const auto wpit = r.addrs.op_weight_vas.find(wp_key);
                if (iqb == nullptr || wpit == r.addrs.op_weight_vas.end() || wpit->second == 0ULL) {
                    local_ok = false;
                    why      = "missing indexer weights on layer " + std::to_string(li);
                    break;
                }
                lw.idx_wq_b_f8_va    = iqb->weight_f8_va;
                lw.idx_wq_b_scale_va = iqb->c_scale_va;
                lw.idx_wproj_bf16_va = wpit->second;
            }
        }
    }

    // Load CP4 auxiliary TPC kernels (`banz_roce_reduce_bf16.o` & `banz_moe_mme_ops_bf16.o`) and scratch slab.
    if (local_ok) {
        auto& dev = r.card.dev();
        std::string kerr;
        if (!dw::load_roce_kernel_file(dev, r.cfg->elfs, dw::kRoceBf16KernelFile, r.cp4_live.bf16_reduce_kern, kerr)) {
            local_ok = false;
            why      = "load " + std::string(dw::kRoceBf16KernelFile) + ": " + kerr;
        }
        if (local_ok) {
            if (const ::ge::TpcKernelSlot* slot = r.driver.executor().tpc_registry().find("banz_moe_mme_ops_bf16")) {
                r.cp4_live.moe_ops_borrowed = true;
                r.cp4_live.moe_ops_va       = slot->hbm_va;
                r.cp4_live.moe_ops_hash     = (slot->code_hash != 0ULL) ? slot->code_hash : slot->fnv1a_hash;
                r.cp4_live.moe_ops_svlm     = slot->image.small_vlm;
            } else if (dw::load_roce_kernel_file(dev, r.cfg->elfs, dw::kCompactMoeGatherFile,
                                                 r.cp4_live.moe_ops_kern, kerr)) {
                r.cp4_live.moe_ops_borrowed = false;
                r.cp4_live.moe_ops_va       = r.cp4_live.moe_ops_kern.dev_va();
                r.cp4_live.moe_ops_hash     = r.cp4_live.moe_ops_kern.code_hash;
                r.cp4_live.moe_ops_svlm     = r.cp4_live.moe_ops_kern.small_vlm;
            } else {
                local_ok = false;
                why      = "load " + std::string(dw::kCompactMoeGatherFile) + ": " + kerr;
            }
        }
        if (local_ok) {
            const uint64_t tp_max = cfg.max_tp_per_rank;
            const uint64_t n_all  = uint64_t(dw::kCp4WorldSize) * tp_max;
            const uint64_t sh_b   = dw::cp4_align_up(tp_max * dims.hidden_size * 2ULL, dw::kCp4PageAlignBytes);
            const uint64_t sh_all = uint64_t(dw::kCp4WorldSize) * sh_b;
            const uint64_t sr_b   = dw::cp4_align_up(n_all * dims.top_k * sizeof(int32_t), dw::kCp4PageAlignBytes);
            const uint32_t iota_n = 8192u;
            const uint64_t io_b   = dw::cp4_align_up(uint64_t(iota_n) * sizeof(int32_t), dw::kCp4PageAlignBytes);
            const uint64_t r2_b   = dw::cp4_align_up(tp_max * sizeof(int32_t), dw::kCp4PageAlignBytes);
            const uint64_t dum_b  = dw::kCp4PageAlignBytes;
            const uint64_t tot_b  = sh_all + sr_b + io_b + r2_b + dum_b;
            r.cp4_live.scratch_slab = dev.alloc_hbm(tot_b, &kerr);
            if (!r.cp4_live.scratch_slab.valid()) {
                local_ok = false;
                why      = "scratch slab alloc failed: " + kerr;
            } else {
                uint64_t cur = r.cp4_live.scratch_slab.dev_va;
                for (uint32_t s = 0u; s < dw::kCp4WorldSize; ++s) {
                    r.cp4_live.shard_attn_out_va[s] = cur + uint64_t(s) * sh_b;
                }
                cur += sh_all;
                r.cp4_live.moe_slot_row_va = cur; cur += sr_b;
                r.cp4_live.copy_iota_va    = cur; cur += io_b;
                r.cp4_live.copy_iota_cap   = iota_n;
                r.cp4_live.comp_r2_idx_va  = cur; cur += r2_b;
                r.cp4_live.comp_r2_idx_cap = static_cast<uint32_t>(tp_max);
                r.cp4_live.dummy_sc_va     = cur;
                r.cp4_live.max_tp          = static_cast<uint32_t>(tp_max);
                r.cp4_live.hidden          = dims.hidden_size;

                std::vector<int32_t> iota_h(iota_n);
                for (uint32_t i = 0u; i < iota_n; ++i) iota_h[i] = static_cast<int32_t>(i);
                std::vector<int32_t> r2_h(tp_max);
                for (uint32_t i = 0u; i < tp_max; ++i) r2_h[i] = static_cast<int32_t>(2u * i + 1u);
                const float one_f = 1.0f;
                if (!r.card.put(r.cp4_live.copy_iota_va, iota_h.data(), iota_h.size() * sizeof(int32_t), kerr) ||
                    !r.card.put(r.cp4_live.comp_r2_idx_va, r2_h.data(), r2_h.size() * sizeof(int32_t), kerr) ||
                    !r.card.put(r.cp4_live.dummy_sc_va, &one_f, sizeof(one_f), kerr)) {
                    local_ok = false;
                    why      = "upload CP4 index tables failed: " + kerr;
                }
            }
        }
    }

    // Estimate free HBM + physically probe `total_cp4_hbm_bytes + safety_margin` before allocating.
    uint64_t free_hbm = 0ULL;
    if (local_ok) {
        uint64_t used = 0ULL;
        for (const ::ge::HbmAlloc& a : r.card.held()) used += a.bytes;
        used += r.dense_fp8.total_alloc_bytes();
        used += r.dense_fp8.scratch_alloc.bytes;
        used += r.cp4_live.scratch_slab.bytes;
        free_hbm = (used < ::ge::kGaudi2UsableHbmBytes) ? (::ge::kGaudi2UsableHbmBytes - used) : 0ULL;
        const dw::Cp4HbmBudgetReport rep =
            dw::Cp4WeightBank::estimate_hbm_footprint(dims, cfg, r.cfg->world, free_hbm);
        if (!rep.fits) {
            local_ok = false;
            why      = rep.reason;
        } else {
            ::ge::HbmAlloc probe = r.card.dev().alloc_hbm(rep.total_cp4_hbm_bytes + rep.safety_margin_bytes, nullptr);
            if (probe.valid()) {
                r.card.dev().free_hbm(probe);
            } else {
                local_ok = false;
                why      = "physical HBM probe failed for " +
                           std::to_string((rep.total_cp4_hbm_bytes + rep.safety_margin_bytes) >> 20u) + " MiB";
            }
        }
    }

    if (!mesh->barrier_all_ok(r.rank, local_ok, &why)) {
        r.cp4_live.clear(r.card.dev(), r.cp4_prefill);
        if (r.rank == 0u) {
            std::fprintf(stderr, "[WARN] dsv41 cp4_prefill: disabled (%s); using TP4\n",
                         why.empty() ? "peer rank declined" : why.c_str());
        }
        return;
    }

    dw::Cp4HbmAllocator alloc = r.cp4_live.make_allocator(r.card.dev());
    dw::Cp4CollectiveOps coll = make_rank_cp4_collectives(r, *mesh);
    std::string ierr;
    if (!r.cp4_prefill.init(dims, cfg, r.rank, r.cfg->world, free_hbm, local_layers, alloc, coll, *mesh, &ierr)) {
        r.cp4_live.clear(r.card.dev(), r.cp4_prefill);
        if (r.rank == 0u) {
            std::fprintf(stderr, "[WARN] dsv41 cp4_prefill: disabled (%s); using TP4\n",
                         ierr.empty() ? "init failed" : ierr.c_str());
        }
        return;
    }
    r.cp4_live.ready = true;
    if (r.rank == 0u) {
        const auto& b = r.cp4_prefill.weight_bank().budget;
        std::fprintf(stderr,
                     "[INFO] dsv41 cp4_prefill: enabled (world=4, min_tokens=%u, max_tp=%u, slice_rows=%u, "
                     "attn_oa_fp8=%d, weight_bank=%.1f MiB, workspace=%.1f MiB, live_scratch=%.1f MiB)\n",
                     cfg.min_tokens, cfg.max_tp_per_rank, cfg.slice_rows, cfg.attn_oa_fp8 ? 1 : 0,
                     double(b.total_weight_bank_bytes) / double(1ULL << 20u),
                     double(r.cp4_prefill.workspace().slab_bytes) / double(1ULL << 20u),
                     double(r.cp4_live.scratch_slab.bytes) / double(1ULL << 20u));
    }
}

// ---- Direct Decode inline on-card Vector-MoE (`BANZ_DSV41_DD_VMOE=1`) ----
// The engine binds the StepExecutor Vector-MoE ELFs with the same flag bits and metadata width.
static_assert(dw::detail_dag::kDdVmoeFlagAccumY == dw::kVmoeFlagAccumY &&
                  dw::detail_dag::kDdVmoeFlagQ32Act == dw::kVmoeFlagQ32Act &&
                  dw::detail_dag::kDdVmoeFlagMulWInMid == dw::kVmoeFlagMulWInMid &&
                  dw::detail_dag::kDdVmoeFlagBalancedN == dw::kVmoeFlagBalancedN &&
                  dw::detail_dag::kDdVmoeFlagM1SplitRem == dw::kVmoeFlagM1SplitRem &&
                  dw::detail_dag::kDdVmoeFlagFp8Mac == dw::kVmoeFlagFp8Mac &&
                  dw::detail_dag::kDdVmoeFlagHotFp8 == dw::kVmoeFlagHotFp8 &&
                  dw::detail_dag::kDdVmoeFlagLinearW == dw::kVmoeFlagLinearW &&
                  dw::detail_dag::kDdVmoeWorkerShift == dw::kVmoeWorkerCountShift &&
                  dw::detail_dag::kDdVmoeMetaInts == dw::kVmoeMetaInts,
              "Direct Decode's Vector-MoE flags must stay the StepExecutor Vector-MoE's");

inline bool zero_device(Rank& r, uint64_t va, uint64_t bytes, std::string& err);

// Says once why the inline Vector-MoE stays off (Direct Decode then keeps its RMW-MoE path).
inline void log_direct_decode_vmoe_off(const Rank& r, const char* layout, const std::string& why) {
    if (r.rank != 0u) return;
    std::fprintf(stderr, "[DIRECT] vmoe=off layout=%s reason=%s\n", layout, why.c_str());
}

// Binds the planner and FP8 MAC ELFs in `b`, a zeroed scratch slab and the expert windows of `layers` (weights
// stay MXFP4 in HBM, no extra copy), and attaches them to every Direct Decode bucket of at most 16 rows. The
// layout follows the pack: EP4 (96 whole experts a rank, one planner set) or TP4-sharded (all 384 experts 576
// wide, four strided planner sets of 96, the down projection's K ending in the 64 wide tail).
inline void attach_direct_decode_vmoe(Rank& r, const dw::DirectDecodeDims& dims,
                                      const std::vector<dw::DirectDecodeLayerWeights>& layers,
                                      dw::DirectDecodeVmoeBinding b) {
    namespace dag = dw::detail_dag;
    b.layout      = dw::DdVmoeLayout::of(dims);
    b.weights_swz = true; // Direct Decode refuses linear nibbles at init (BANZ_DSV41_SWZ_WEIGHTS=0)
    b.f8_k_tail64 = true;
    b.layers.resize(dims.num_layers);
    std::string why;
    bool ok = b.kernels_loaded();
    if (!ok) why = "banz_dsv4_moe_active_plan_i32.o / banz_dsv4_mxfp4_vmoe_f8.o not loaded";
    for (uint32_t li = 0u; ok && li < dims.num_layers; ++li) {
        ok = dag::build_vmoe_layer_weights(layers[li], dims, b.layout, b.layers[li], &why);
    }
    if (ok) {
        const uint64_t bytes = dag::dd_vmoe_scratch_bytes(b.layout, dag::kDdVmoeMaxRows, dims.topk);
        r.direct_decode_live.vmoe_scratch = r.card.dev().alloc_hbm(bytes, &why);
        ok = r.direct_decode_live.vmoe_scratch.valid() &&
             zero_device(r, r.direct_decode_live.vmoe_scratch.dev_va, bytes, why);
        b.scratch_va    = r.direct_decode_live.vmoe_scratch.dev_va;
        b.scratch_bytes = bytes;
    }
    ok = ok && r.direct_decode.attach_vmoe(b, &why);
    r.direct_decode_live.vmoe_on = ok;
    if (ok) return;
    if (r.direct_decode_live.vmoe_scratch.valid()) r.card.dev().free_hbm(r.direct_decode_live.vmoe_scratch);
    r.direct_decode_live.vmoe_scratch = {};
    log_direct_decode_vmoe_off(r, b.layout.name(), why);
}

inline void log_direct_decode_vmoe_a2_off(const Rank& r, const std::string& why) {
    if (r.rank != 0u) return;
    std::fprintf(stderr, "[DIRECT] vmoe_a2=off reason=%s\n", why.c_str());
}

// Boot-time in-place MXFP4 -> VMoE "A2" weight repack + split two-ELF attachment (`BANZ_DSV41_DD_VMOE_A2=1`).
// Repacks all 40 layers' EP4 routed expert weights IN-PLACE (0 extra weight HBM) only after verifying
// every kernel, weight window, and scratch buffer is valid.
inline void attach_direct_decode_vmoe_a2(Rank& r,
                                         const dw::DirectDecodeDims& dims,
                                         const std::vector<dw::DirectDecodeLayerWeights>& layers,
                                         dw::DirectDecodeVmoeA2Binding b) {
    namespace dag = dw::detail_dag;
    std::string why;
    if (dims.moe_tp_sharded || dims.hidden_size != dw::kDdVmoeA2W13K ||
        dims.rank_moe_inter() != dw::kDdVmoeA2W2K) {
        log_direct_decode_vmoe_a2_off(r, "requires EP4 MoE pack (H=5120, I_rank=2304)");
        return;
    }
    if (!b.kernels_loaded() || !b.repack_a2.valid() || !b.unpack_sram_a2.valid()) {
        log_direct_decode_vmoe_a2_off(
            r, "missing VMoE A2 ELFs (active_plan / repack_a2 / unpack_sram_f8_a2 / vmoe_a2_m0 / vmoe_a2_m1)");
        return;
    }
    b.layers.resize(dims.num_layers);
    bool ok = true;
    for (uint32_t li = 0u; ok && li < dims.num_layers; ++li) {
        ok = dag::build_vmoe_ep4_layer_weights(layers[li], dims, b.layers[li], &why);
    }
    if (ok) {
        const uint64_t bytes =
            dag::dd_vmoe_scratch_bytes(dw::DdVmoeLayout::ep4(dims), dw::kDdVmoeA2MaxRows, dims.topk);
        r.direct_decode_live.vmoe_a2_scratch = r.card.dev().alloc_hbm(bytes, &why);
        ok = r.direct_decode_live.vmoe_a2_scratch.valid() &&
             zero_device(r, r.direct_decode_live.vmoe_a2_scratch.dev_va, bytes, why);
        b.scratch_va    = r.direct_decode_live.vmoe_a2_scratch.dev_va;
        b.scratch_bytes = bytes;
    }
    // Verify at least one eligible prepared bucket + collapse kernel BEFORE mutating HBM weights in-place.
    if (ok) {
        bool has_eligible = false;
        for (uint32_t cand : dw::kDirectDecodeSupportedBuckets) {
            if (cand > dw::kDdVmoeA2MaxRows) continue;
            const auto* bs = r.direct_decode.bucket_state(cand);
            const auto* mb = r.direct_decode.mme_bank(cand);
            if (bs != nullptr && bs->ready && mb != nullptr && bs->attn_sram.ffn_x_q32 != 0ULL &&
                !bs->tp4_pp_ready && !bs->ep4_pp_ready && !bs->vmoe_ready) {
                has_eligible = true;
                break;
            }
        }
        if (!has_eligible || !r.direct_decode.kernels().hc_norm_q32.valid()) {
            ok  = false;
            why = !has_eligible ? "no eligible prepared bucket R<=16 with ffn_x_q32"
                                : "banz_dsv4_hc_norm_q32_bf16.o required for VMoE A2";
        }
    }
    // Boot-time in-place repack of all 40 layers' routed expert weights (SWZ-0x100 -> A2).
    if (ok) {
        const uint32_t n_tpc = r.card.dev().chain_num_tpc();
        for (uint32_t li = 0u; ok && li < dims.num_layers; ++li) {
            const auto p_up = dag::make_vmoe_a2_repack_launch(b.repack_a2, b.layers[li].up_w, true, n_tpc);
            const auto p_dn = dag::make_vmoe_a2_repack_launch(b.repack_a2, b.layers[li].dn_w, true, n_tpc);
            if (!r.card.dev().launch_tpc_sync(p_up, nullptr, &why) ||
                !r.card.dev().launch_tpc_sync(p_dn, nullptr, &why)) {
                ok = false;
                why = "in-place A2 repack failed at L" + std::to_string(li) + ": " + why;
            }
        }
        b.repacked_in_place = ok;
    }
    ok = ok && r.direct_decode.attach_vmoe_a2(b, &why);
    r.direct_decode_live.vmoe_a2_on = ok;
    if (ok) {
        // Unified A2 weight compatibility: bind A2-native FP8 SRAM unpacker for backbone CompactMoE
        // (`b=8..2048` prefill/decode) AND A2 split M0/M1 for backbone `r.vmoe` (`b=1, 5`), leaving
        // MTP (`r.mtp_compact_moe` / `r.mtp_vmoe`) untouched on SWZ-0x100!
        r.direct_decode_live.vmoe_a2_unpack_kern = b.unpack_sram_a2;
        if (dw::compact_moe_mme_on() && dw::fp8_moe_mme_on()) {
            std::string ign;
            (void)r.compact_moe.fp8_scales.ensure_kernels(r.card.dev(), r.driver, r.cfg->elfs, &ign);
            r.compact_moe.fp8_scales.unpack_va        = b.unpack_sram_a2.hbm_va;
            r.compact_moe.fp8_scales.unpack_hash      = b.unpack_sram_a2.code_hash;
            r.compact_moe.fp8_scales.unpack_small_vlm = b.unpack_sram_a2.small_vlm;
        }
        r.vmoe.enable_a2_mode(b.vmoe_a2_m0.hbm_va, b.vmoe_a2_m0.code_hash, b.vmoe_a2_m0.small_vlm,
                              b.vmoe_a2_m1.hbm_va, b.vmoe_a2_m1.code_hash, b.vmoe_a2_m1.small_vlm);
        if (r.rank == 0u) {
            std::fprintf(stderr,
                         "[INFO] dsv41 vmoe_a2: attached (EP4 3-VPU-op split M0/M1 + unified A2 CompactMoE/b1, "
                         "R<=%u, repacked_40L_inplace=1, scratch=%.2f MiB)\n",
                         dw::kDdVmoeA2MaxRows, double(b.scratch_bytes) / double(1ULL << 20u));
        }
        return;
    }
    if (r.direct_decode_live.vmoe_a2_scratch.valid()) r.card.dev().free_hbm(r.direct_decode_live.vmoe_a2_scratch);
    r.direct_decode_live.vmoe_a2_scratch = {};
    log_direct_decode_vmoe_a2_off(r, why);
}

inline void log_direct_decode_tp4_pp_off(const Rank& r, const std::string& why) {
    if (r.rank != 0u) return;
    std::fprintf(stderr, "[DIRECT] tp4_pingpong=off reason=%s\n", why.c_str());
}

// Allocates the ~5.05 MiB global_hbm workspace slab + 64 KiB hbm_shared dynamic QMAN buffer
// (matching `mme_exec_dev_va` hi32 for `recipe_base[1]`), builds and uploads the static W13/W2 QMAN
// stage headers + `cfg_u32[64]`, and attaches all 40 unbroken per-layer chains for `rows <= 6`.
inline void attach_direct_decode_tp4_pingpong(Rank& r,
                                              const dw::DirectDecodeDims& dims,
                                              dw::Tp4PingPongKernels kernels) {
    std::string why;
    if (!dims.moe_tp_sharded || dims.rank_moe_inter() != dw::kTp4PingPongInter ||
        dims.rank_experts() != dw::kTp4PingPongExperts) {
        log_direct_decode_tp4_pp_off(r, "requires TP4-sharded MoE pack (I_rank=576, E=384)");
        return;
    }
    if (!kernels.complete()) {
        log_direct_decode_tp4_pp_off(
            r, "missing Phase 2 ELFs (pack_qman / deq_tp4_batched_f8 / sram_swiglu_f8 / mme_reduce_f8)");
        return;
    }
    const dw::DirectDecodeBucketState* bs = r.direct_decode.bucket_state(dw::kTp4PingPongMaxRows);
    const dw::DirectDecodeMmeBank*     mb = r.direct_decode.mme_bank(dw::kTp4PingPongMaxRows);
    if (bs == nullptr || !bs->ready || mb == nullptr || !mb->moe_cap8_ready()) {
        log_direct_decode_tp4_pp_off(r, "bucket R=6 or cap=8 MME templates not prepared");
        return;
    }

    dw::DirectDecodeTp4PingPongBinding bind{};
    bind.kernels = std::move(kernels);
    // Keep ~5.05 MiB workspace tensors in global_hbm and allocate ONLY the 64 KiB qman_hbm in hbm_shared
    // so recipe_base[0] (mme_exec_dev_va) and recipe_base[1] (qman_hbm_va) share exact hi32 (CQ_PTR_HI_4).
    const dw::Tp4PingPongWorkspaceLayout lay =
        dw::Tp4PingPongWorkspaceLayout::compute(bs->rows, /*include_qman_in_slab=*/false);

    bool ok = dw::Tp4PingPongSramLayout::build(r.card.dev().sram_base_addr(),
                                               r.card.dev().sram_size_bytes(),
                                               bs->attn_sram, bind.sram, &why);
    if (ok) {
        r.direct_decode_live.tp4_pp_slab = r.card.dev().alloc_hbm(lay.total_bytes, &why);
        ok = r.direct_decode_live.tp4_pp_slab.valid();
    }
    if (ok) {
        ok = r.card.dev().alloc_hbm_shared_qman(dw::kTp4PingPongQmanCapBytes,
                                                r.direct_decode_live.tp4_pp_qman_scal_buf,
                                                r.direct_decode_live.tp4_pp_qman_slab_blk,
                                                r.direct_decode_live.tp4_pp_qman_dev_va,
                                                r.direct_decode_live.tp4_pp_qman_core_addr,
                                                &why);
    }
    if (ok) {
        bind.ws = lay.bind(r.direct_decode_live.tp4_pp_slab.dev_va, /*with_tok_active=*/true,
                           r.direct_decode_live.tp4_pp_qman_dev_va);
        ok = dw::Tp4PingPongQmanPlan::build(mb->moe_w13_cap8, mb->moe_w2_cap8,
                                            bind.ws, bind.sram, bind.plan, &why);
    }
    if (ok) {
        ok = zero_device(r, r.direct_decode_live.tp4_pp_slab.dev_va, lay.total_bytes, why) &&
             zero_device(r, bind.ws.qman_hbm_va, bind.ws.qman_hbm_bytes, why) &&
             r.card.put(bind.ws.qman_hbm_va, bind.plan.qman_init_bytes.data(),
                        bind.plan.qman_init_bytes.size(), why) &&
             r.card.put(bind.ws.cfg_u32_va, bind.plan.cfg_u32.data(),
                        bind.plan.cfg_u32.size() * sizeof(uint32_t), why);
    }
    ok = ok && r.direct_decode.attach_tp4_pingpong(bind, &why);
    r.direct_decode_live.tp4_pp_on            = ok;
    r.direct_decode_live.tp4_pp_tok_active_va = ok ? bind.ws.tok_active_va : 0ULL;
    if (ok) {
        if (r.rank == 0u) {
            const uint64_t mme_base0_va =
                (!bs->tp4_pp_chains.empty()) ? bs->tp4_pp_chains[0].prepared.mme_exec_dev_va : 0ULL;
            std::fprintf(stderr,
                         "[INFO] dsv41 tp4_pingpong: attached (R<=%u, hbm=%.2f MiB, qman=%zu B, "
                         "sram_disjoint=%d, mme_base0_hi32=0x%08x recipe_base1=0x%llx)\n",
                         dw::kTp4PingPongMaxRows,
                         double(lay.total_bytes) / double(1ULL << 20u),
                         bind.plan.qman_init_bytes.size(),
                         bind.sram.disjoint_from_attn ? 1 : 0,
                         static_cast<unsigned int>(mme_base0_va >> 32u),
                         static_cast<unsigned long long>(bind.ws.qman_hbm_va));
        }
        return;
    }
    if (r.direct_decode_live.tp4_pp_qman_scal_buf != nullptr ||
        r.direct_decode_live.tp4_pp_qman_slab_blk.valid()) {
        r.card.dev().free_hbm_shared_qman(r.direct_decode_live.tp4_pp_qman_scal_buf,
                                          r.direct_decode_live.tp4_pp_qman_slab_blk);
    }
    r.direct_decode_live.tp4_pp_qman_dev_va    = 0ULL;
    r.direct_decode_live.tp4_pp_qman_core_addr = 0u;
    if (r.direct_decode_live.tp4_pp_slab.valid()) r.card.dev().free_hbm(r.direct_decode_live.tp4_pp_slab);
    r.direct_decode_live.tp4_pp_slab = {};
    log_direct_decode_tp4_pp_off(r, why);
}

inline void log_direct_decode_ep4_pp_off(const Rank& r, const std::string& why) {
    if (r.rank != 0u) return;
    std::fprintf(stderr, "[DIRECT] ep4_pingpong=off reason=%s\n", why.c_str());
}

// Allocates the ~7.43 MiB global_hbm workspace slab + 192 KiB hbm_shared dynamic QMAN buffer
// (matching `mme_exec_dev_va` hi32 for `recipe_base[1]`), builds and uploads the static W13/W2 QMAN
// stage headers + `cfg_u32[256]`, and attaches all 40 unbroken per-layer chains for `rows <= 6`.
inline void attach_direct_decode_ep4_pingpong(Rank& r,
                                              const dw::DirectDecodeDims& dims,
                                              dw::Ep4PingPongKernels kernels) {
    std::string why;
    if (dims.moe_tp_sharded || dims.rank_moe_inter() != dw::kEp4PingPongInter ||
        dims.rank_experts() != dw::kEp4PingPongLocalExperts) {
        log_direct_decode_ep4_pp_off(r, "requires EP4 MoE pack (I_rank=2304, E_local=96)");
        return;
    }
    if (!kernels.complete()) {
        log_direct_decode_ep4_pp_off(
            r, "missing EP4 Ping-Pong ELFs (pack_qman / deq_ep4_batched_f8 / sram_swiglu_f8 / mme_reduce_f8)");
        return;
    }
    const dw::DirectDecodeBucketState* bs = nullptr;
    const dw::DirectDecodeMmeBank*     mb = nullptr;
    for (uint32_t cand = dw::kEp4PingPongMaxRows; cand >= 1u; --cand) {
        const dw::DirectDecodeBucketState* cand_bs = r.direct_decode.bucket_state(cand);
        const dw::DirectDecodeMmeBank*     cand_mb = r.direct_decode.mme_bank(cand);
        if (cand_bs != nullptr && cand_bs->ready && cand_mb != nullptr && cand_mb->moe_cap8_ready()) {
            bs = cand_bs;
            mb = cand_mb;
            break;
        }
    }
    if (bs == nullptr || mb == nullptr) {
        log_direct_decode_ep4_pp_off(r, "no prepared bucket R<=6 with cap=8 MME templates");
        return;
    }

    dw::DirectDecodeEp4PingPongBinding bind{};
    bind.kernels = std::move(kernels);
    const dw::Ep4PingPongWorkspaceLayout lay =
        dw::Ep4PingPongWorkspaceLayout::compute(bs->rows, /*include_qman_in_slab=*/false);

    bool ok = dw::Ep4PingPongSramLayout::build(r.card.dev().sram_base_addr(),
                                               r.card.dev().sram_size_bytes(),
                                               bs->attn_sram, bind.sram, &why);
    if (ok) {
        r.direct_decode_live.ep4_pp_slab = r.card.dev().alloc_hbm(lay.total_bytes, &why);
        ok = r.direct_decode_live.ep4_pp_slab.valid();
    }
    if (ok) {
        ok = r.card.dev().alloc_hbm_shared_qman(dw::kEp4PingPongQmanCapBytes,
                                                r.direct_decode_live.ep4_pp_qman_scal_buf,
                                                r.direct_decode_live.ep4_pp_qman_slab_blk,
                                                r.direct_decode_live.ep4_pp_qman_dev_va,
                                                r.direct_decode_live.ep4_pp_qman_core_addr,
                                                &why);
    }
    if (ok) {
        bind.ws = lay.bind(r.direct_decode_live.ep4_pp_slab.dev_va, /*with_tok_active=*/true,
                           r.direct_decode_live.ep4_pp_qman_dev_va);
        ok = dw::Ep4PingPongQmanPlan::build(mb->moe_w13_cap8, mb->moe_w2_cap8,
                                            bind.ws, bind.sram, r.rank, bind.plan, &why, /*ep_strided=*/true);
    }
    if (ok) {
        ok = zero_device(r, r.direct_decode_live.ep4_pp_slab.dev_va, lay.total_bytes, why) &&
             zero_device(r, bind.ws.qman_hbm_va, bind.ws.qman_hbm_bytes, why) &&
             r.card.put(bind.ws.qman_hbm_va, bind.plan.qman_init_bytes.data(),
                        bind.plan.qman_init_bytes.size(), why) &&
             r.card.put(bind.ws.cfg_u32_va, bind.plan.cfg_u32.data(),
                        bind.plan.cfg_u32.size() * sizeof(uint32_t), why);
    }
    ok = ok && r.direct_decode.attach_ep4_pingpong(bind, &why);
    r.direct_decode_live.ep4_pp_on               = ok;
    r.direct_decode_live.ep4_pp_tok_active_va    = ok ? bind.ws.tok_active_va : 0ULL;
    r.direct_decode_live.ep4_pp_overflow_flag_va = ok ? bind.ws.overflow_flag_va : 0ULL;
    if (ok) {
        // Optional overflow-safe dual-tier fallback (`BANZ_DSV41_DD_EP4_PP_FALLBACK_KSRAM=24` etc.).
        const uint32_t fb_k = dw::ep4_pingpong_fallback_ksram(bind.plan.k_sram);
        if (fb_k > bind.plan.k_sram) {
            std::string fb_why;
            bool fb_ok = true;
            r.direct_decode_live.ep4_pp_fb_cfg_slab = r.card.dev().alloc_hbm(4096ULL, &fb_why);
            fb_ok = r.direct_decode_live.ep4_pp_fb_cfg_slab.valid();
            if (fb_ok) {
                fb_ok = r.card.dev().alloc_hbm_shared_qman(dw::kEp4PingPongQmanCapBytes,
                                                           r.direct_decode_live.ep4_pp_fb_qman_scal_buf,
                                                           r.direct_decode_live.ep4_pp_fb_qman_slab_blk,
                                                           r.direct_decode_live.ep4_pp_fb_qman_dev_va,
                                                           r.direct_decode_live.ep4_pp_fb_qman_core_addr,
                                                           &fb_why);
            }
            dw::DirectDecodeEp4PingPongBinding fb_bind = bind;
            if (fb_ok) {
                fb_bind.ws.qman_hbm_va = r.direct_decode_live.ep4_pp_fb_qman_dev_va;
                fb_bind.ws.cfg_u32_va  = r.direct_decode_live.ep4_pp_fb_cfg_slab.dev_va;
                fb_ok = dw::Ep4PingPongQmanPlan::build(mb->moe_w13_cap8, mb->moe_w2_cap8,
                                                       fb_bind.ws, fb_bind.sram, r.rank, fb_bind.plan, &fb_why,
                                                       /*ep_strided=*/true, dims.world_size, /*k_sram_override=*/fb_k);
            }
            if (fb_ok) {
                fb_ok = zero_device(r, fb_bind.ws.qman_hbm_va, fb_bind.ws.qman_hbm_bytes, fb_why) &&
                        r.card.put(fb_bind.ws.qman_hbm_va, fb_bind.plan.qman_init_bytes.data(),
                                   fb_bind.plan.qman_init_bytes.size(), fb_why) &&
                        r.card.put(fb_bind.ws.cfg_u32_va, fb_bind.plan.cfg_u32.data(),
                                   fb_bind.plan.cfg_u32.size() * sizeof(uint32_t), fb_why) &&
                        r.direct_decode.attach_ep4_pingpong_fallback(fb_bind, &fb_why);
            }
            r.direct_decode_live.ep4_pp_fb_on = fb_ok;
            if (!fb_ok) {
                if (r.direct_decode_live.ep4_pp_fb_qman_scal_buf != nullptr ||
                    r.direct_decode_live.ep4_pp_fb_qman_slab_blk.valid()) {
                    r.card.dev().free_hbm_shared_qman(r.direct_decode_live.ep4_pp_fb_qman_scal_buf,
                                                      r.direct_decode_live.ep4_pp_fb_qman_slab_blk);
                }
                r.direct_decode_live.ep4_pp_fb_qman_dev_va    = 0ULL;
                r.direct_decode_live.ep4_pp_fb_qman_core_addr = 0u;
                if (r.direct_decode_live.ep4_pp_fb_cfg_slab.valid()) {
                    r.card.dev().free_hbm(r.direct_decode_live.ep4_pp_fb_cfg_slab);
                }
                r.direct_decode_live.ep4_pp_fb_cfg_slab = {};
                if (r.rank == 0u) {
                    std::fprintf(stderr, "[WARN] dsv41 ep4_pingpong: fallback k_sram=%u declined (%s)\n",
                                 fb_k, fb_why.c_str());
                }
            }
        }
        if (r.rank == 0u) {
            const uint64_t mme_base0_va =
                (!bs->ep4_pp_chains.empty()) ? bs->ep4_pp_chains[0].prepared.mme_exec_dev_va : 0ULL;
            std::fprintf(stderr,
                         "[INFO] dsv41 ep4_pingpong: attached (R<=%u, k_sram=%u, fb_k=%u, deq=%s, slim_qman=%d, hbm=%.2f MiB, "
                         "qman=%zu B, sram_disjoint=%d, mme_base0_hi32=0x%08x recipe_base1=0x%llx)\n",
                         bs->rows,
                         bind.plan.k_sram,
                         r.direct_decode_live.ep4_pp_fb_on ? fb_k : 0u,
                         dw::a2_sram_unpack_on()
                             ? "fast5_lin"
                             : (dw::fast5_swz_on() ? "fast5_swz" : "swz_batched"),
                         dw::ep4_pingpong_slim_qman_on() ? 1 : 0,
                         double(lay.total_bytes) / double(1ULL << 20u),
                         bind.plan.qman_init_bytes.size(),
                         bind.sram.disjoint_from_attn ? 1 : 0,
                         static_cast<unsigned int>(mme_base0_va >> 32u),
                         static_cast<unsigned long long>(bind.ws.qman_hbm_va));
        }
        return;
    }
    if (r.direct_decode_live.ep4_pp_qman_scal_buf != nullptr ||
        r.direct_decode_live.ep4_pp_qman_slab_blk.valid()) {
        r.card.dev().free_hbm_shared_qman(r.direct_decode_live.ep4_pp_qman_scal_buf,
                                          r.direct_decode_live.ep4_pp_qman_slab_blk);
    }
    r.direct_decode_live.ep4_pp_qman_dev_va    = 0ULL;
    r.direct_decode_live.ep4_pp_qman_core_addr = 0u;
    if (r.direct_decode_live.ep4_pp_slab.valid()) r.card.dev().free_hbm(r.direct_decode_live.ep4_pp_slab);
    r.direct_decode_live.ep4_pp_slab = {};
    log_direct_decode_ep4_pp_off(r, why);
}

// ---- Clean Unbroken-Chain Direct-SCAL Decode Setup (`BANZ_DSV41_DIRECT_DECODE=1`) ----
// Route publish block of the Direct-Decode workspace: the tile counts (`dev_route_meta`), the cap=8 tile table
// `[9, 96]` and the cap=32 tile table `[33, 96]`, back to back in HBM and mirrored byte for byte at the head of
// the host mailbox. One PDMA D2H of the block's head therefore brings the counts and every tile's `local_eid`
// to the host (two transfers per layer before). All three sizes are 256 B multiples, so the workspace bump
// allocator (256 B aligned) lays them out at exactly these offsets.
inline constexpr uint64_t kDdRouteCountsBytes    = 256ULL;
inline constexpr uint64_t kDdRouteMetaCap8Raw    = uint64_t(dw::kDirectDecodeCapSmall + 1u) * dw::kDirectDecodeMaxM8Slots * 4ULL;
inline constexpr uint64_t kDdRouteMetaCap32Raw   = uint64_t(dw::kDirectDecodeCapLarge + 1u) * dw::kDirectDecodeMaxM32Slots * 4ULL;
inline constexpr uint64_t kDdRouteMetaCap8Bytes  = dw::dd_align_up(kDdRouteMetaCap8Raw, 256ULL);
inline constexpr uint64_t kDdRouteMetaCap32Bytes = dw::dd_align_up(kDdRouteMetaCap32Raw, 256ULL);
inline constexpr uint64_t kDdRouteMetaCap8Off    = kDdRouteCountsBytes;
inline constexpr uint64_t kDdRouteMetaCap32Off   = kDdRouteMetaCap8Off + kDdRouteMetaCap8Bytes;
inline constexpr size_t   kDdRouteMailboxBytes   = 32768u;
inline constexpr size_t   kDdRoutePublishWords   = 3u; // {n_cap8 | n_used, n_cap32 | total_rows, route ABI tag}
static_assert(dw::DirectDecodeDims{}.local_experts == dw::kDirectDecodeMaxM8Slots,
              "the cap=8 route tile table holds one tile per local expert");
static_assert(kDdRouteMetaCap32Off + kDdRouteMetaCap32Bytes <= kDdRouteMailboxBytes,
              "the host mailbox must mirror the whole route publish block");
static_assert(dw::kDirectDecodeMaxRouteSets * dw::kDirectDecodeRouteSetCountBytes <= kDdRouteCountsBytes &&
                  kDdRoutePublishWords * sizeof(int32_t) <= dw::kDirectDecodeRouteSetCountBytes,
              "the counts block holds every route set's published words");
static_assert(kDdRouteMetaCap8Bytes == dw::dd_route_meta_table_bytes(dw::kDirectDecodeCapSmall, dw::kDirectDecodeMaxM8Slots) &&
                  kDdRouteMetaCap32Bytes ==
                      dw::dd_route_meta_table_bytes(dw::kDirectDecodeCapLarge, dw::kDirectDecodeMaxM32Slots),
              "a route set's tile tables are spaced by the engine's table sizes");

// The published counts of every route set out of the head of the route publish block.
inline void dd_parse_route_publish(const uint8_t* block, uint32_t sets, dw::DirectDecodeBackend::RoutePublish& out) {
    const auto set_counts = [block](uint32_t set) {
        uint32_t words[kDdRoutePublishWords] = {};
        std::memcpy(words, block + size_t(set) * dw::kDirectDecodeRouteSetCountBytes, sizeof(words));
        return dw::DirectDecodeBackend::RouteSetCounts{words[0], words[1], words[2]};
    };
    const dw::DirectDecodeBackend::RouteSetCounts first = set_counts(0u);
    out.n_cap8  = first.n_cap8;
    out.n_cap32 = first.n_cap32;
    out.abi_tag = first.abi_tag;
    for (uint32_t set = 1u; set < std::min<uint32_t>(sets, dw::kDirectDecodeMaxRouteSets); ++set) {
        out.more[set - 1u] = set_counts(set);
    }
}

// Bytes of the route publish block the host needs: the two counts alone, or the counts plus the tile tables
// whose `local_eid` column drives per-expert FP4 Host-ECB patching.
inline constexpr uint64_t dd_route_read_bytes(const dw::DirectDecodeBackend::RouteReadRequest& rq) noexcept {
    // Every route set's counts, 16 B apart (one set on an EP4 pack: its three words).
    if (!rq.need_host_eids) {
        return uint64_t(std::max(1u, rq.sets) - 1u) * dw::kDirectDecodeRouteSetCountBytes +
               kDdRoutePublishWords * sizeof(int32_t);
    }
    return rq.two_tier ? (kDdRouteMetaCap32Off + kDdRouteMetaCap32Raw) : (kDdRouteMetaCap8Off + kDdRouteMetaCap8Raw);
}

inline void init_direct_decode(Rank& r, bool setup_ok) {
    if (!dw::direct_decode_on()) return;
    r.direct_decode_live.clear(r.card.dev(), r.direct_decode);

    const dw::DirectDecodeConfig cfg = dw::DirectDecodeConfig::from_env();
    std::string why;
    bool local_ok = setup_ok && r.cfg != nullptr && r.card.dev().is_open() &&
                    r.cfg->world == dw::kDirectDecodeWorldSize &&
                    r.rank < dw::kDirectDecodeWorldSize;
    if (!local_ok) {
        why = !setup_ok ? "rank setup failed"
                        : (r.cfg == nullptr || r.cfg->world != dw::kDirectDecodeWorldSize)
                              ? "requires TP4 (world=4)"
                              : "device closed";
    }
    if (local_ok && (!r.dense_fp8.ready || !r.hc_mixes_mme.ready)) {
        local_ok = false;
        why      = "requires BANZ_DSV41_DENSE_FP8=1 and BANZ_DSV41_HC_MIXES_MME=1";
    }
    const bool oa_is_fp8 = (r.dense_fp8.find(0, "attn_o_a_proj") != nullptr);
    if (local_ok && !oa_is_fp8 && r.addrs.op_weight_vas.find("L0.attn_o_a_proj") == r.addrs.op_weight_vas.end()) {
        local_ok = false;
        why      = "missing attn_o_a_proj weight VA (neither FP8 nor BF16 present)";
    }
    if (local_ok) {
        const char* swz_env = std::getenv("BANZ_DSV41_SWZ_WEIGHTS");
        const bool fast_lin = dw::a2_sram_unpack_on();
        if (!fast_lin && swz_env != nullptr && std::strcmp(swz_env, "0") == 0) {
            local_ok = false;
            why      = "requires SWZ-0x100 FP4 routed expert weights (BANZ_DSV41_SWZ_WEIGHTS!=0)";
        }
        if (fast_lin && cfg.vmoe_a2) {
            local_ok = false;
            why      = "BANZ_DSV41_A2_SRAM_UNPACK=1 is mutually exclusive with BANZ_DSV41_DD_VMOE_A2=1";
        }
    }

    const auto& spec = r.driver.graph().spec();
    dw::DirectDecodeDims dims{};
    if (local_ok) {
        if (spec.num_hidden_layers != dw::kDirectDecodeNumLayers || spec.hidden_size != 5120u ||
            spec.residual.hc_mult != 4u || r.views.rope.empty() || r.views.kv.empty()) {
            local_ok = false;
            why      = "model geometry mismatch (requires 40L H=5120 hc=4 with RoPE+KV views)";
        } else {
            dims.num_layers   = spec.num_hidden_layers;
            dims.hidden_size  = spec.hidden_size;
            dims.hc_mult      = spec.residual.hc_mult;
            dims.world_size   = r.cfg->world;
            // The pack's routed expert layout: 96 whole experts a rank (EP4) or all 384 at 576 (TP4-sharded).
            dims.moe_tp_sharded = r.moe_layout.tp_sharded_moe;
            dims.max_rope_seq = std::max<uint32_t>(1u, r.views.rope[0].positions);
            dims.kv_ring      = std::max<uint32_t>(1u, r.views.kv[0].ring);
            dims.kv_slots     = std::max<uint32_t>(1u, r.views.kv[0].slots);
        }
    }
    if (local_ok && dw::a2_sram_unpack_on() && (!cfg.ep4_pingpong || dims.moe_tp_sharded)) {
        local_ok = false;
        why      = "BANZ_DSV41_A2_SRAM_UNPACK=1 direct decode requires EP4 pack with BANZ_DSV41_DD_EP4_PINGPONG=1";
    }
    if (local_ok && (int64_t(dims.rank_moe_inter()) != r.moe_layout.moe_local_inter ||
                     int64_t(dims.rank_experts()) != r.moe_layout.moe_local_experts)) {
        local_ok = false;
        why      = "pack moe_layout '" + r.moe_layout.tag + "' is not " + std::to_string(dims.rank_experts()) +
                   " experts x " + std::to_string(dims.rank_moe_inter()) + " a rank";
    }

    // 1. Load all 10 required core decode TPC ELFs (+ 3 optional aux ELFs) directly from `tpc_elfs/`.
    dw::DirectDecodeKernelBank    kbank{};
    dw::DirectDecodeVmoeBinding   vmoe_bind{};
    dw::DirectDecodeVmoeA2Binding vmoe_a2_bind{};
    dw::DirectDecodeKernelEntry   slice_shared_tp4_kern{};
    dw::Tp4PingPongKernels        tp4_pp_kernels{};
    dw::Ep4PingPongKernels        ep4_pp_kernels{};
    // kernels/src/banz_dsv4_dec_rmw_2op_f8.c takes an intermediate ending in a 64 wide tail (Mode 1 SwiGLU and the
    // `w2` unpack). An ELF built before that must not be deployed next to a TP4-sharded pack.
    kbank.rmw_inter_tail64 = true;
    auto load_kern = [&](const char* sym, dw::DirectDecodeKernelEntry& dst, bool required) -> bool {
        if (const ::ge::TpcKernelSlot* slot = r.driver.executor().tpc_registry().find(sym)) {
            dst.hbm_va    = slot->hbm_va;
            dst.code_hash = (slot->code_hash != 0ULL) ? slot->code_hash : slot->fnv1a_hash;
            dst.small_vlm = slot->image.small_vlm;
#ifdef BANZ_DEVICE_TIMELINE
            if (std::getenv("BANZ_DEVICE_PROBE") != nullptr) {
                std::fprintf(stderr, "DEVICE_SYMBOL,%u,TPC_%llx,%s\n", r.card.dev().module_id(),
                             static_cast<unsigned long long>(slot->hbm_va), sym);
            }
#endif
            return true;
        }
        dw::RoceFp32Kernel loaded{};
        std::string kerr;
        const std::string file = std::string(sym) + ".o";
        if (dw::load_roce_kernel_file(r.card.dev(), r.cfg->elfs, file.c_str(), loaded, kerr)) {
            dst.hbm_va    = loaded.dev_va();
            dst.code_hash = loaded.code_hash;
            dst.small_vlm = loaded.small_vlm;
            r.direct_decode_live.loaded_kernels.push_back(std::move(loaded));
            return true;
        }
        if (required) {
            why = "missing required decode kernel " + file + ": " + kerr;
            return false;
        }
        return true;
    };

    if (local_ok) {
        using KN = dw::DirectDecodeKernelNames;
        local_ok = load_kern(KN::kHcFusedFp8,     kbank.hc_fused_fp8,     true) &&
                   load_kern(KN::kAttnGlueBf16,   kbank.attn_glue_bf16,   true) &&
                   load_kern(KN::kDqPcieSendBf16, kbank.dq_pcie_send_bf16, true) &&
                   load_kern(KN::kMlaPvOqBf16,    kbank.mla_pv_oq_bf16,   true) &&
                   load_kern(KN::kRouteRmwI32,    kbank.route_rmw_i32,    true) &&
                   load_kern(KN::kRmw2OpF8,       kbank.rmw_2op_f8,       true) &&
                   load_kern(KN::kBf16ToF8Row,    kbank.bf16_to_f8_row,   true) &&
                   load_kern(KN::kHcSinkhornF32,  kbank.hc_sinkhorn_f32,  true) &&
                   load_kern(KN::kSharedMidF8,    kbank.shared_mid_f8,    true) &&
                   load_kern(KN::kRouterF32,      kbank.router_f32,       true);
        if (local_ok) {
            (void)load_kern(KN::kCsaPoolF32,      kbank.csa_pool_f32,      false);
            (void)load_kern(KN::kKvWriteBf16,     kbank.kv_write_bf16,     false);
            (void)load_kern(KN::kEngramGateBf16,  kbank.engram_gate_bf16,  false);
            local_ok = load_kern(KN::kKvPrepFusedBf16, kbank.kv_prep_fused_bf16, true);
        }
        // Floor cuts (optional ELFs, each behind its bisect flag): the StepExecutor's collapse kernel folds the
        // stage input quant into the collapse launch, and its planner + FP8 MAC pair run the routed MoE on card.
        if (local_ok && (cfg.attn_compact || cfg.inline_vmoe || cfg.vmoe_a2)) {
            (void)load_kern(KN::kHcNormQ32Bf16, kbank.hc_norm_q32, false);
        }
        if (local_ok && cfg.fused_tpc_ops) {
            (void)load_kern(KN::kHcStageQ32Bf16, kbank.hc_stage_q32, false);
        }
        if (local_ok && cfg.fused_sinkhorn) {
            (void)load_kern(KN::kDqSinkhornBf16, kbank.dq_sinkhorn_bf16, false);
        }
        if (local_ok && cfg.shared_tp4) {
            (void)load_kern(KN::kSliceSharedTp4, slice_shared_tp4_kern, false);
        }
        if (local_ok && cfg.vmoe_a2 && !dims.moe_tp_sharded) {
            (void)load_kern(KN::kMoeActivePlanI32, vmoe_a2_bind.active_plan, false);
            (void)load_kern(KN::kRepackVmoeA2, vmoe_a2_bind.repack_a2, false);
            (void)load_kern(KN::kUnpackSramF8A2, vmoe_a2_bind.unpack_sram_a2, false);
            (void)load_kern(KN::kVmoeA2M0, vmoe_a2_bind.vmoe_a2_m0, false);
            (void)load_kern(KN::kVmoeA2M1, vmoe_a2_bind.vmoe_a2_m1, false);
        }
        if (local_ok && cfg.inline_vmoe && !cfg.vmoe_a2) {
            (void)load_kern(KN::kMoeActivePlanI32, vmoe_bind.active_plan, false);
            (void)load_kern(KN::kVmoeF8, vmoe_bind.vmoe_f8, false);
        }
        if (local_ok && cfg.batched_mme_attn) {
            (void)load_kern(KN::kKvGatherBf16, kbank.kv_gather_bf16, false);
            (void)load_kern(KN::kMmeDsaSoftmaxBf16, kbank.mme_dsa_softmax_bf16, false);
            (void)load_kern(KN::kMmePrefillFlashSink, kbank.mme_prefill_flash_sink, false);
            (void)load_kern(KN::kDdKvKeylist, kbank.dd_kv_keylist, false);
        }
        if (local_ok && cfg.tp4_pingpong) {
            (void)load_kern(KN::kTp4SramPackQman, tp4_pp_kernels.pack_qman, false);
            (void)load_kern(KN::kTp4DeqBatchedF8, tp4_pp_kernels.deq_batched_f8, false);
            (void)load_kern(KN::kTp4SramSwigluF8, tp4_pp_kernels.sram_swiglu_f8, false);
            (void)load_kern(KN::kTp4MmeReduceF8, tp4_pp_kernels.mme_reduce_f8, false);
        }
        if (local_ok && cfg.ep4_pingpong && !cfg.vmoe_a2 && !dims.moe_tp_sharded) {
            using EKN = dw::Ep4PingPongKernelNames;
            (void)load_kern(EKN::kPackQman, ep4_pp_kernels.pack_qman, false);
            if (dw::a2_sram_unpack_on()) {
                (void)load_kern(EKN::kDeqFastF8, ep4_pp_kernels.deq_batched_f8, false);
            } else if (dw::fast5_swz_on()) {
                (void)load_kern(EKN::kDeqFastSwzF8, ep4_pp_kernels.deq_batched_f8, false);
            } else {
                (void)load_kern(EKN::kDeqBatchedF8, ep4_pp_kernels.deq_batched_f8, false);
            }
            (void)load_kern(EKN::kSramSwigluF8, ep4_pp_kernels.sram_swiglu_f8, false);
            (void)load_kern(EKN::kMmeReduceF8, ep4_pp_kernels.mme_reduce_f8, false);
            if (cfg.fused_router_pack) {
                (void)load_kern(EKN::kRouterPackQman, ep4_pp_kernels.router_pack_qman, false);
            }
            if (cfg.fused_sinkhorn) {
                (void)load_kern(EKN::kReduceSinkhorn, ep4_pp_kernels.reduce_sinkhorn_f8, false);
            }
        }
    }

    // 2. Build PoT per-channel `c_code` / `c_scale` table for all 40 layers x the routed experts this rank holds
    //    (96 x 2304 on an EP4 pack, 384 x 576 on a TP4-sharded one: code stride 576, 18 scale blocks along w2's K).
    const uint32_t rank_experts = dims.rank_experts();
    const uint32_t rank_inter   = dims.rank_moe_inter();
    std::vector<dw::MoeChanScaleTable::LayerScaleSource> scale_sources;
    if (local_ok) {
        scale_sources.resize(dims.num_layers);
        for (uint32_t li = 0u; li < dims.num_layers && local_ok; ++li) {
            auto& src = scale_sources[li];
            src.layer_idx = static_cast<int32_t>(li);
            src.up_scale_vas.resize(size_t(2u * rank_experts), 0ULL);
            src.dn_scale_vas.resize(size_t(rank_experts), 0ULL);
            const std::string pfx = "layers." + std::to_string(li) + ".ffn.experts.";
            for (uint32_t l = 0u; l < rank_experts; ++l) {
                const uint32_t gid = dims.expert_id(r.rank, l);
                const std::string e = pfx + std::to_string(gid) + ".";
                const auto s1 = r.addrs.sources.find(e + "w1.scale");
                const auto s3 = r.addrs.sources.find(e + "w3.scale");
                const auto s2 = r.addrs.sources.find(e + "w2.scale");
                if (s1 == r.addrs.sources.end() || s3 == r.addrs.sources.end() || s2 == r.addrs.sources.end() ||
                    s1->second == 0ULL || s3->second == 0ULL || s2->second == 0ULL) {
                    local_ok = false;
                    why      = "missing routed expert FP4 scale VA at L" + std::to_string(li) + " e=" + std::to_string(gid);
                    break;
                }
                src.up_scale_vas[2u * l]      = s1->second;
                src.up_scale_vas[2u * l + 1u] = s3->second;
                src.dn_scale_vas[l]           = s2->second;
            }
        }
        if (local_ok) {
            std::string serr;
            if (!r.direct_decode_live.fp8_scales.ensure_initialized(
                    r.card.dev(), r.driver, r.cfg->elfs, rank_experts, dims.hidden_size, rank_inter,
                    scale_sources, r.rank, &serr)) {
                local_ok = false;
                why      = "MoeChanScaleTable init failed: " + serr;
            }
        }
    }

    // 3. Populate all 40 `DirectDecodeLayerWeights` strictly from live session VAs (zero dummy VAs).
    std::vector<dw::DirectDecodeLayerWeights> layers(dims.num_layers);
    if (local_ok) {
        auto find_param = [&](const std::string& key) -> uint64_t {
            const auto it = r.addrs.params.find(key);
            return (it != r.addrs.params.end()) ? it->second : 0ULL;
        };
        auto find_kv = [&](uint32_t li) -> const dw::DenseKvVa* {
            for (const auto& kv : r.views.kv) {
                if (kv.layer == static_cast<int32_t>(li)) return &kv;
            }
            return nullptr;
        };
        auto find_tail = [&](uint32_t li) -> const dw::CompressorTailsVa* {
            for (const auto& t : r.views.tails) {
                if (t.layer == static_cast<int32_t>(li)) return &t;
            }
            return nullptr;
        };

        const uint64_t kW1Bytes = uint64_t(rank_inter) * (uint64_t(dims.hidden_size) / 2ULL);
        const uint64_t kS1Bytes = uint64_t(rank_inter) * (uint64_t(dims.hidden_size) / 32ULL);
        bool all_fp4_contiguous = true;

        // The chains read an expert's codes as one dense U8 [2 x inter, E] tensor: w3's follow w1's with no gap.
        if (r.direct_decode_live.fp8_scales.w_up_code_stride != rank_inter ||
            r.direct_decode_live.fp8_scales.w2_k_blocks != rank_inter / 32u) {
            local_ok = false;
            why      = "MoeChanScaleTable was not built at this rank's intermediate " + std::to_string(rank_inter);
        }

        for (uint32_t li = 0u; li < dims.num_layers && local_ok; ++li) {
            dw::DirectDecodeLayerWeights& lw = layers[li];
            const int32_t lid = static_cast<int32_t>(li);
            const std::string lp = "L" + std::to_string(li) + ".";

            const auto* qa = r.dense_fp8.find(lid, "mla_qkv_a_proj");
            const auto* qb = r.dense_fp8.find(lid, "mla_q_b_proj");
            const auto* oa = oa_is_fp8 ? r.dense_fp8.find(lid, "attn_o_a_proj") : nullptr;
            const auto  oa_bf16_it = r.addrs.op_weight_vas.find(lp + "attn_o_a_proj");
            const auto* ob = r.dense_fp8.find(lid, "attn_o_b_proj");
            const auto* su = r.dense_fp8.find(lid, "dsv4_shared_up");
            const auto* sd = r.dense_fp8.find(lid, "dsv4_shared_down");
            const auto* hc_a = r.hc_mixes_mme.find(lid, dw::kHcMixesPreAttnOpName);
            const auto* hc_f = r.hc_mixes_mme.find(lid, dw::kHcMixesPreFfnOpName);
            const auto  gt_it = r.addrs.op_weight_vas.find(lp + "dsv4_moe_gate");
            const dw::DenseKvVa* kv = find_kv(li);

            if (qa == nullptr || qb == nullptr || ob == nullptr ||
                su == nullptr || sd == nullptr || hc_a == nullptr || hc_f == nullptr ||
                gt_it == r.addrs.op_weight_vas.end() || kv == nullptr ||
                (oa_is_fp8 ? (oa == nullptr) : (oa_bf16_it == r.addrs.op_weight_vas.end() || oa_bf16_it->second == 0ULL))) {
                local_ok = false;
                why      = "missing dense/hc/gate/kv VA on layer " + std::to_string(li);
                break;
            }

            lw.attn_norm_va     = find_param(lp + "mhc_pre_attn_collapse|weight");
            lw.q_norm_va        = find_param(lp + "mla_q_norm|weight");
            lw.kv_norm_va       = find_param(lp + "mla_kv_norm|weight");
            lw.attn_sink_va     = find_param(lp + "attn_causal_paged|attn_sink");
            if (lw.attn_sink_va == 0ULL) lw.attn_sink_va = find_param(lp + "attn_mla_dsa_sparse|attn_sink");

            lw.qkv_a_w_va       = qa->weight_f8_va;
            lw.qkv_a_s_va       = qa->c_scale_va;
            lw.q_b_w_va         = qb->weight_f8_va;
            lw.q_b_s_va         = qb->c_scale_va;
            lw.o_a_is_fp8       = oa_is_fp8;
            if (oa_is_fp8) {
                lw.o_a_w_va     = oa->weight_f8_va;
                lw.o_a_s_va     = oa->c_scale_va;
            } else {
                lw.o_a_w_va     = oa_bf16_it->second;
                lw.o_a_s_va     = 0ULL;
            }
            lw.o_b_w_va         = ob->weight_f8_va;
            lw.o_b_s_va         = ob->c_scale_va;

            lw.hc_attn_fn_va    = hc_a->weight_bf16_va;
            lw.hc_attn_scale_va = find_param(lp + "mhc_pre_attn_collapse|scale");
            lw.hc_attn_base_va  = find_param(lp + "mhc_pre_attn_collapse|base");
            lw.hc_ffn_fn_va     = hc_f->weight_bf16_va;
            lw.hc_ffn_scale_va  = find_param(lp + "mhc_pre_ffn_collapse|scale");
            lw.hc_ffn_base_va   = find_param(lp + "mhc_pre_ffn_collapse|base");

            lw.ffn_norm_va      = find_param(lp + "mhc_pre_ffn_collapse|weight");
            lw.gate_weight_va   = gt_it->second;
            lw.gate_bias_va     = find_param(lp + "moe_route|bias");
            lw.gate_bias_vl_va  = find_param(lp + "moe_route|bias_vl");
            if (lw.gate_bias_vl_va == 0ULL) lw.gate_bias_vl_va = lw.gate_bias_va;
            lw.shared_up_w_va   = su->weight_f8_va;
            lw.shared_up_s_va   = su->c_scale_va;
            lw.shared_down_w_va = sd->weight_f8_va;
            lw.shared_down_s_va = sd->c_scale_va;

            lw.expert_start_idx = dims.expert_id(r.rank, 0u);
            lw.local_n_experts  = rank_experts;
            lw.fp4_cc13_va      = r.direct_decode_live.fp8_scales.w1_code_va(lid, 0u);
            lw.fp4_cs13_va      = r.direct_decode_live.fp8_scales.up_scale_va(lid, 0u);
            lw.fp4_cc2_va       = r.direct_decode_live.fp8_scales.w2_code_va(lid, 0u);
            lw.fp4_cs2_va       = r.direct_decode_live.fp8_scales.w2_scale_va(lid, 0u);

            // Resolve the `.bnzw` FP4 weight & scale VAs of every routed expert this rank holds (96 or 384).
            // Supports BOTH contiguous uniform-stride layouts AND real live `.bnzw` separate per-expert layouts
            // (patched in-place via Host-ECB with zero extra HBM!).
            const std::string epfx = "layers." + std::to_string(li) + ".ffn.experts.";
            uint64_t w1_0 = 0ULL, s1_0 = 0ULL, w2_0 = 0ULL, s2_0 = 0ULL;
            uint64_t w1_st = 0ULL, s1_st = 0ULL, w2_st = 0ULL, s2_st = 0ULL;
            bool layer_contig = true;
            for (uint32_t l = 0u; l < rank_experts; ++l) {
                const uint32_t gid = dims.expert_id(r.rank, l);
                const std::string e = epfx + std::to_string(gid) + ".";
                const auto iw1 = r.addrs.sources.find(e + "w1.weight");
                const auto iw3 = r.addrs.sources.find(e + "w3.weight");
                const auto is1 = r.addrs.sources.find(e + "w1.scale");
                const auto is3 = r.addrs.sources.find(e + "w3.scale");
                const auto iw2 = r.addrs.sources.find(e + "w2.weight");
                const auto is2 = r.addrs.sources.find(e + "w2.scale");
                if (iw1 == r.addrs.sources.end() || iw3 == r.addrs.sources.end() ||
                    is1 == r.addrs.sources.end() || is3 == r.addrs.sources.end() ||
                    iw2 == r.addrs.sources.end() || is2 == r.addrs.sources.end() ||
                    iw1->second == 0ULL || iw3->second == 0ULL || is1->second == 0ULL ||
                    is3->second == 0ULL || iw2->second == 0ULL || is2->second == 0ULL) {
                    local_ok = false;
                    why      = "missing FP4 expert tensor at L" + std::to_string(li) + " l=" + std::to_string(l);
                    break;
                }
                lw.w1_pk_va[l] = iw1->second;
                lw.w1_st_va[l] = is1->second;
                lw.w3_pk_va[l] = iw3->second;
                lw.w3_st_va[l] = is3->second;
                lw.w2_pk_va[l] = iw2->second;
                lw.w2_st_va[l] = is2->second;
                if (iw3->second != iw1->second + kW1Bytes || is3->second != is1->second + kS1Bytes) {
                    layer_contig = false;
                }
                if (l == 0u) {
                    w1_0 = iw1->second;
                    s1_0 = is1->second;
                    w2_0 = iw2->second;
                    s2_0 = is2->second;
                } else if (l == 1u) {
                    if (iw1->second <= w1_0 || is1->second <= s1_0 || iw2->second <= w2_0 || is2->second <= s2_0) {
                        layer_contig = false;
                    } else {
                        w1_st = iw1->second - w1_0;
                        s1_st = is1->second - s1_0;
                        w2_st = iw2->second - w2_0;
                        s2_st = is2->second - s2_0;
                        if (w1_st > std::numeric_limits<uint32_t>::max() ||
                            s1_st > std::numeric_limits<uint32_t>::max() ||
                            w2_st > std::numeric_limits<uint32_t>::max() ||
                            s2_st > std::numeric_limits<uint32_t>::max()) {
                            layer_contig = false;
                        }
                    }
                } else if (layer_contig) {
                    if (iw1->second != w1_0 + uint64_t(l) * w1_st ||
                        is1->second != s1_0 + uint64_t(l) * s1_st ||
                        iw2->second != w2_0 + uint64_t(l) * w2_st ||
                        is2->second != s2_0 + uint64_t(l) * s2_st) {
                        layer_contig = false;
                    }
                }
            }
            if (!local_ok) break;

            lw.fp4_contiguous_w13 = layer_contig;
            if (!layer_contig) all_fp4_contiguous = false;
            lw.fp4_pk13_va    = w1_0;
            lw.fp4_st13_va    = s1_0;
            lw.fp4_pk2_va     = w2_0;
            lw.fp4_st2_va     = s2_0;
            lw.fp4_w13_stride = layer_contig ? static_cast<uint32_t>(w1_st) : 0u;
            lw.fp4_s13_stride = layer_contig ? static_cast<uint32_t>(s1_st) : 0u;
            lw.fp4_w2_stride  = layer_contig ? static_cast<uint32_t>(w2_st) : 0u;
            lw.fp4_s2_stride  = layer_contig ? static_cast<uint32_t>(s2_st) : 0u;

            lw.kv_ring             = std::max<uint32_t>(1u, kv->ring);
            lw.kv_slots            = std::max<uint32_t>(1u, kv->slots);
            // `dw::page_slots` scales `kv->pool_rows` to `slots * rows_per_slot`, so divide by `kv->slots`
            // (matching `ring_view` in `dsv41_views.cpp:65-70`) to get one chat slot's element stride.
            lw.kv_slot_elem_stride = (kv->slots > 1u) ? ((kv->pool_rows / kv->slots) * kv->kv_row)
                                                      : (kv->kv_row * lw.kv_ring);
            lw.win_kv_base_va      = kv->cache_va;
            lw.comp_kv_base_va     = kv->pool_va;
            if (const dw::CompressorTailsVa* tail = find_tail(li)) {
                lw.comp_kv_state_va = tail->kv_state_va;
                lw.comp_sc_state_va = tail->score_state_va;
            }
            if (!lw.valid()) {
                local_ok = false;
                why      = "incomplete DirectDecodeLayerWeights on layer " + std::to_string(li);
                break;
            }
        }
        (void)all_fp4_contiguous;

        // Optional D1: Boot-time TP4 Shared-Expert weight slicing (`BANZ_DSV41_DD_SHARED_TP4=1`).
        // Copies rank `r.rank`'s 1/4 slice of `dsv4_shared_up` + `shared_up_s` + `dsv4_shared_down`
        // into a separate ~337.7 MiB HBM slab without mutating `DenseFp8Cache`, so all 4 ranks
        // compute 1/4 of the shared expert in parallel and the existing FFN AllReduce sums it for free.
        if (local_ok && cfg.shared_tp4) {
            std::string sh_why;
            bool sh_ok = slice_shared_tp4_kern.valid();
            if (!sh_ok) sh_why = "banz_dsv4_slice_shared_tp4.o not loaded";
            const dw::SharedTp4SliceLayout slay = dw::SharedTp4SliceLayout::compute(dims);
            if (sh_ok) {
                r.direct_decode_live.shared_tp4_slab = r.card.dev().alloc_hbm(slay.total_bytes, &sh_why);
                sh_ok = r.direct_decode_live.shared_tp4_slab.valid();
            }
            if (sh_ok) {
                const uint64_t sbase = r.direct_decode_live.shared_tp4_slab.dev_va;
                const uint32_t n_tpc = r.card.dev().chain_num_tpc();
                for (uint32_t li = 0u; sh_ok && li < dims.num_layers; ++li) {
                    const uint64_t dst_uw = slay.up_w_va(sbase, li);
                    const uint64_t dst_us = slay.up_s_va(sbase, li);
                    const uint64_t dst_dw = slay.down_w_va(sbase, li);
                    const auto p0 = dw::detail_dag::make_slice_shared_tp4_launch(
                        slice_shared_tp4_kern, 0u, r.rank, dims, layers[li].shared_up_w_va, dst_uw,
                        layers[li].shared_up_s_va, dst_us, n_tpc);
                    const auto p1 = dw::detail_dag::make_slice_shared_tp4_launch(
                        slice_shared_tp4_kern, 1u, r.rank, dims, layers[li].shared_down_w_va, dst_dw,
                        0ULL, 0ULL, n_tpc);
                    if (!r.card.dev().launch_tpc_sync(p0, nullptr, &sh_why) ||
                        !r.card.dev().launch_tpc_sync(p1, nullptr, &sh_why)) {
                        sh_ok = false;
                        sh_why = "slice_shared_tp4 failed at L" + std::to_string(li) + ": " + sh_why;
                    }
                }
                if (sh_ok) {
                    for (uint32_t li = 0u; li < dims.num_layers; ++li) {
                        layers[li].shared_up_w_va   = slay.up_w_va(sbase, li);
                        layers[li].shared_up_s_va   = slay.up_s_va(sbase, li);
                        layers[li].shared_down_w_va = slay.down_w_va(sbase, li);
                    }
                    dims.shared_tp_sharded = true;
                    r.direct_decode_live.shared_tp4_on = true;
                }
            }
            if (!sh_ok) {
                if (r.direct_decode_live.shared_tp4_slab.valid()) {
                    r.card.dev().free_hbm(r.direct_decode_live.shared_tp4_slab);
                }
                r.direct_decode_live.shared_tp4_slab = {};
                if (r.rank == 0u) {
                    std::fprintf(stderr, "[DIRECT] shared_tp4=off reason=%s\n", sh_why.c_str());
                }
            }
        }
    }

    // 4. Allocate contiguous HBM workspace slab + PCIe host `n_used` mailbox.
    dw::DirectDecodeWorkspaceVas ws{};
    const uint32_t max_r = std::min<uint32_t>(cfg.max_rows, std::max<uint32_t>(dw::kDirectDecodeFastArMaxRows, r.max_bucket));
    uint32_t dd_mme_attn_keys = 0u;
    if (local_ok && cfg.batched_mme_attn && r.cfg->split && kbank.mme_attn_complete()) {
        uint32_t max_lw = 0u;
        for (const auto& kv : r.views.kv) max_lw = std::max(max_lw, kv.list_width);
        uint32_t req_keys = 0u;
        if (const char* kenv = std::getenv("BANZ_DSV41_DD_MME_ATTN_KEYS"); kenv != nullptr && kenv[0] != '\0') {
            char* endp = nullptr;
            const unsigned long parsed = std::strtoul(kenv, &endp, 10);
            if (endp != kenv && *endp == '\0' && parsed >= dw::kDdMmeAttnKeyStep &&
                parsed <= dw::kDdMmeAttnMaxKeys && (parsed % dw::kDdMmeAttnKeyStep) == 0ul) {
                req_keys = static_cast<uint32_t>(parsed);
            }
        }
        if (req_keys > 0u) {
            dd_mme_attn_keys = req_keys;
        } else if (max_lw > 0u) {
            dd_mme_attn_keys = dw::DdMmeAttnShape::select_key_bucket(max_lw);
        } else {
            dd_mme_attn_keys = dw::kDdMmeAttnLongKeys;
        }
    }
    if (local_ok) {
        auto bump = [](uint64_t& cursor, uint64_t bytes) -> uint64_t {
            const uint64_t off = dw::dd_align_up(cursor, 256ULL);
            cursor = dw::dd_align_up(off + std::max<uint64_t>(256ULL, bytes), 256ULL);
            return off;
        };
        uint64_t cur = 0ULL;
        const uint64_t off_x_res      = bump(cur, uint64_t(max_r) * dims.hc_mult * dims.hidden_size * 2ULL);
        const uint64_t off_hc_raw     = bump(cur, uint64_t(max_r) * 24ULL * 4ULL);
        const uint64_t off_hc_ms      = bump(cur, uint64_t(max_r) * 4ULL);
        const uint64_t off_pre_mix    = bump(cur, uint64_t(max_r) * 4ULL * 4ULL);
        const uint64_t off_a_pre      = bump(cur, uint64_t(max_r) * 4ULL * 4ULL);
        const uint64_t off_a_post     = bump(cur, uint64_t(max_r) * 4ULL * 4ULL);
        const uint64_t off_a_comb     = bump(cur, uint64_t(max_r) * 16ULL * 4ULL);
        const uint64_t off_f_post     = bump(cur, uint64_t(max_r) * 4ULL * 4ULL);
        const uint64_t off_f_comb     = bump(cur, uint64_t(max_r) * 16ULL * 4ULL);
        const uint64_t off_rope_pos   = bump(cur, uint64_t(max_r) * 4ULL);
        const uint64_t off_kv_pos     = bump(cur, uint64_t(max_r) * 4ULL);
        const uint64_t off_row_slots  = bump(cur, uint64_t(max_r) * 4ULL);
        const uint64_t off_is_image   = bump(cur, uint64_t(max_r) * 4ULL);
        const uint64_t off_win_mask   = bump(cur, uint64_t(max_r) * dims.window_buf_cap * 2ULL);
        const uint64_t off_comp_m1    = bump(cur, uint64_t(max_r) * dims.comp_tile_w * 2ULL);
        const uint64_t off_comp_m2    = bump(cur, uint64_t(max_r) * dims.comp_tile_w * 2ULL);
        const uint64_t off_ffn_x_f8   = bump(cur, uint64_t(max_r) * dims.hidden_size);
        const uint64_t off_ffn_x_sc   = bump(cur, uint64_t(max_r) * 4ULL);
        const uint64_t off_se_out     = bump(cur, uint64_t(max_r) * dims.hidden_size * 2ULL);
        const uint64_t off_se_hs      = bump(cur, uint64_t(max_r) * 4ULL);
        const uint64_t off_topk_idx   = bump(cur, uint64_t(max_r) * dims.topk * 4ULL);
        const uint64_t off_topk_w     = bump(cur, uint64_t(max_r) * dims.topk * 4ULL);
        // Route publish block: tile counts, cap=8 tile table, cap=32 tile table, back to back (see `kDdRoute*`).
        // A TP4-sharded rank plans four route sets, each with tables of its own behind set 0's (one set on EP4).
        const uint64_t route_sets     = dims.route_sets();
        const uint64_t off_dev_meta   = bump(cur, kDdRouteCountsBytes);
        const uint64_t off_meta_c8    = bump(cur, route_sets * kDdRouteMetaCap8Bytes);
        const uint64_t off_meta_c32   = bump(cur, route_sets * kDdRouteMetaCap32Bytes);
        const uint64_t off_w_c8       = bump(cur, route_sets * dw::dd_route_w_table_bytes(dw::kDirectDecodeCapSmall,
                                                                                         dims.local_experts));
        const uint64_t off_w_c32      = bump(cur, route_sets * dw::dd_route_w_table_bytes(dw::kDirectDecodeCapLarge,
                                                                                         dw::kDirectDecodeMaxM32Slots));
        const uint64_t off_comm_acc   = bump(cur, uint64_t(max_r) * dims.hidden_size * 4ULL);
        const uint64_t off_comm_tx    = bump(cur, uint64_t(max_r) * dims.hidden_size * 2ULL);
        const uint64_t off_comm_rx    = bump(cur, uint64_t(max_r) * dims.hidden_size * 2ULL);
        const uint64_t off_zero_post  = bump(cur, uint64_t(max_r) * dims.hc_mult * 4ULL);
        uint64_t       off_dd_attn_pb = 0ULL, off_dd_attn_sl = 0ULL, off_dd_attn_mask = 0ULL;
        if (dd_mme_attn_keys > 0u) {
            const uint64_t list_bytes = uint64_t(max_r) * dd_mme_attn_keys * sizeof(int32_t);
            const uint64_t mask_bytes = uint64_t(max_r) * (dd_mme_attn_keys / 32u) * sizeof(uint32_t);
            off_dd_attn_pb   = bump(cur, list_bytes);
            off_dd_attn_sl   = bump(cur, list_bytes);
            off_dd_attn_mask = bump(cur, mask_bytes);
        }

        std::string aerr;
        r.direct_decode_live.ws_slab = r.card.dev().alloc_hbm(cur, &aerr);
        if (!r.direct_decode_live.ws_slab.valid()) {
            local_ok = false;
            why      = "workspace HBM alloc failed: " + aerr;
        } else {
            const uint64_t base = r.direct_decode_live.ws_slab.dev_va;
            ws.x_res_va          = base + off_x_res;
            ws.hc_raw_mixes_va   = base + off_hc_raw;
            ws.hc_ms_va          = base + off_hc_ms;
            ws.pre_mix_va        = base + off_pre_mix;
            ws.attn_hc_pre_va    = base + off_a_pre;
            ws.attn_hc_post_va   = base + off_a_post;
            ws.attn_hc_comb_va   = base + off_a_comb;
            ws.ffn_hc_post_va    = base + off_f_post;
            ws.ffn_hc_comb_va    = base + off_f_comb;
            ws.rope_pos_va       = base + off_rope_pos;
            ws.kv_pos_va         = base + off_kv_pos;
            ws.row_slots_va      = base + off_row_slots;
            ws.is_image_va       = base + off_is_image;
            ws.rope_base_tab_va  = r.views.rope[0].va;
            ws.rope_yarn_tab_va  = (r.views.rope.size() > 1u && r.views.rope[1].va != 0ULL)
                                       ? r.views.rope[1].va
                                       : r.views.rope[0].va;
            ws.win_mask_va       = base + off_win_mask;
            ws.comp_mask_r1_va   = base + off_comp_m1;
            ws.comp_mask_r2_va   = base + off_comp_m2;
            ws.ffn_x_fp8_va      = base + off_ffn_x_f8;
            ws.ffn_x_scale_va    = base + off_ffn_x_sc;
            ws.se_out_hbm_va     = base + off_se_out;
            ws.se_hs_hbm_va      = base + off_se_hs;
            ws.topk_idx_va       = base + off_topk_idx;
            ws.topk_w_va         = base + off_topk_w;
            ws.rmw_meta_cap8_va  = base + off_meta_c8;
            ws.rmw_w_cap8_va     = base + off_w_c8;
            ws.rmw_meta_cap32_va = base + off_meta_c32;
            ws.rmw_w_cap32_va    = base + off_w_c32;
            ws.dev_route_meta_va = base + off_dev_meta;
            ws.comm_acc_f32_va   = base + off_comm_acc;
            ws.comm_tx_hbm_va    = base + off_comm_tx;
            ws.comm_rx_hbm_va    = base + off_comm_rx;
            ws.zero_post_va      = base + off_zero_post;
            if (dd_mme_attn_keys > 0u) {
                ws.dd_mme_attn_pb_va    = base + off_dd_attn_pb;
                ws.dd_mme_attn_sl_va    = base + off_dd_attn_sl;
                ws.dd_mme_attn_mask_va  = base + off_dd_attn_mask;
                ws.dd_mme_attn_max_keys = dd_mme_attn_keys;
                r.direct_decode_live.mme_attn_keys_per_row = dd_mme_attn_keys;
            }

            // Zero `comm_acc_f32` and `zero_post_va` once at boot (Mode 2 zeroes `comm_acc_f32` each layer), and
            // the route counts block, so the ABI tag word only ever holds what this boot's route kernel wrote.
            const std::vector<uint8_t> zeros(size_t(max_r) * dims.hidden_size * 4u, 0u);
            const std::vector<uint8_t> zpost(size_t(max_r) * dims.hc_mult * 4u, 0u);
            std::string zerr;
            if (!r.card.put(ws.comm_acc_f32_va, zeros.data(), zeros.size(), zerr) ||
                !r.card.put(ws.dev_route_meta_va, zeros.data(), kDdRouteCountsBytes, zerr) ||
                !r.card.put(ws.zero_post_va, zpost.data(), zpost.size(), zerr)) {
                local_ok = false;
                why      = "zero workspace buffers failed: " + zerr;
            }
        }
    }

    if (local_ok) {
#if defined(__linux__)
        // 32 KiB PCIe-coherent host mailbox mirroring the route publish block (`kDdRoute*`):
        //   +0     : route tile counts {n_cap8 | n_used, n_cap32 | total_rows} (2 x 4 B)
        //   +256   : rmw_meta_cap8  (9 * 96 * 4 = 3,456 B -> local_eid lookup for Host-ECB patching)
        //   +3840  : rmw_meta_cap32 (33 * 96 * 4 = 12,672 B -> local_eid lookup of the cap=32 tier on R>=24)
        constexpr size_t kMailboxBytes       = kDdRouteMailboxBytes;
        constexpr size_t kMetaCap8Off        = static_cast<size_t>(kDdRouteMetaCap8Off);
        constexpr size_t kMetaCap32Off       = static_cast<size_t>(kDdRouteMetaCap32Off);
        void* mp = ::mmap(nullptr, kMailboxBytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (mp == MAP_FAILED) {
            local_ok = false;
            why      = "mmap failed for host_n_used PCIe mailbox";
        } else {
            std::memset(mp, 0, kMailboxBytes);
            std::string merr;
            const uint64_t dva = r.card.dev().map_host(mp, kMailboxBytes, &merr);
            if (dva == 0ULL) {
                ::munmap(mp, kMailboxBytes);
                local_ok = false;
                why      = "map_host failed for host_n_used PCIe mailbox: " + merr;
            } else {
                auto* mp_bytes = static_cast<uint8_t*>(mp);
                r.direct_decode_live.host_mailbox_ptr    = mp;
                r.direct_decode_live.host_mailbox_dev_va = dva;
                r.direct_decode_live.host_mailbox_bytes  = kMailboxBytes;
                ws.host_n_used_ptr                       = reinterpret_cast<volatile uint32_t*>(mp_bytes);
                ws.host_n_used_dev_va                    = dva;
                ws.host_n_used_c32_ptr                   = reinterpret_cast<volatile uint32_t*>(mp_bytes + sizeof(uint32_t));
                ws.host_n_used_c32_va                    = dva + sizeof(uint32_t);
                ws.host_route_abi_ptr                    = reinterpret_cast<volatile uint32_t*>(mp_bytes + 2u * sizeof(uint32_t));
                ws.host_rmw_meta_cap8_ptr                = reinterpret_cast<const volatile int32_t*>(mp_bytes + kMetaCap8Off);
                ws.host_rmw_meta_cap32_ptr               = reinterpret_cast<const volatile int32_t*>(mp_bytes + kMetaCap32Off);
                // Only point TPC kernels directly at PCIe map_host() when explicitly opted in via
                // BANZ_DSV41_DIRECT_DECODE_PCIE_IO=1; default keeps rmw_meta on HBM and copies via PDMA D2H.
                if (cfg.use_pcie_tpc_io) {
                    ws.rmw_meta_cap8_va  = dva + kMetaCap8Off;
                    ws.rmw_meta_cap32_va = dva + kMetaCap32Off;
                }
            }
        }
#else
        local_ok = false;
        why      = "direct_decode PCIe host mailbox requires Linux host";
#endif
    }

    // 5. Compile exact per-bucket Gaudi 2 MME templates (strictly BF16 for MLA QK/PV per BANZ_DSV41_MME_ATTN_FP8=0).
    std::vector<uint32_t> buckets_to_prep;
    std::unordered_map<uint32_t, dw::DirectDecodeMmeBank> mme_banks;
    if (local_ok) {
        const bool has_fast_ar = fast_shm_ar_ready(r);
        const bool has_roce_ar = r.roce_ksob.ready() && r.roce_ksob.bf16_wire_ready();
        for (uint32_t rows : dw::kDirectDecodeSupportedBuckets) {
            if (rows > max_r) continue;
            const bool want_fast_ar = cfg.use_pcie_tpc_io && dw::direct_decode_uses_fast_ar(rows);
            if (want_fast_ar && !has_fast_ar) continue;
            if (!want_fast_ar && !has_roce_ar) continue;
            buckets_to_prep.push_back(rows);
        }
        if (buckets_to_prep.empty()) {
            local_ok = false;
            why      = "no eligible decode buckets with ready Fast-AR (R<=8) or RoCE kSob BF16 (R>=24)";
        }
    }

    if (local_ok) {
        auto compile_mme = [](const ::ge::MmeShapeKey& key,
                              ::ge::MmeMemorySpace ma,
                              ::ge::MmeMemorySpace mb,
                              ::ge::MmeMemorySpace mc,
                              ::ge::MmeDescriptorTemplate& dst,
                              std::string* err) -> bool {
            ::ge::NativeMmeOptions opts{};
            opts.mem_a = ma;
            opts.mem_b = mb;
            opts.mem_c = mc;
            if (key.dtype == ::ge::MmeDType::FP8_143) {
                opts.fp8_bias_a = 7u;
                opts.fp8_bias_b = 7u;
            }
            auto res = ::ge::compile_gaudi2_mme_descriptor(key, opts);
            if (!res.ok || res.tmpl.descs.empty()) {
                if (err != nullptr) *err = res.error;
                return false;
            }
            std::string verr;
            if (!::ge::validate_gaudi2_mme_desc(res.tmpl, &verr, false)) {
                if (err != nullptr) *err = verr;
                return false;
            }
            dst = std::move(res.tmpl);
            return true;
        };

        constexpr auto kHbm  = ::ge::MmeMemorySpace::HBM;
        constexpr auto kSram = ::ge::MmeMemorySpace::SRAM;

        // Shared RMW-MoE cap8/cap32 MME templates (independent of outer bucket R).
        ::ge::MmeDescriptorTemplate w13_c8{}, w2_c8{}, w13_c32{}, w2_c32{};
        std::string merr;
        auto mk_fp8 = [](uint32_t m, uint32_t k, uint32_t n, uint32_t batch = 1u) {
            ::ge::MmeShapeKey key{};
            key.m = m; key.k = k; key.n = n; key.batch = batch;
            key.dtype = ::ge::MmeDType::FP8_143; key.out_dtype = ::ge::MmeDType::BF16;
            key.trans_a = 0u; key.trans_b = 1u;
            return key;
        };
        auto mk_bf16 = [](uint32_t m, uint32_t k, uint32_t n, uint32_t batch, uint8_t tb, ::ge::MmeDType out_dt) {
            ::ge::MmeShapeKey key{};
            key.m = m; key.k = k; key.n = n; key.batch = batch;
            key.dtype = ::ge::MmeDType::BF16; key.out_dtype = out_dt;
            key.trans_a = 0u; key.trans_b = tb;
            return key;
        };

        local_ok = compile_mme(mk_fp8(8u,  dims.hidden_size, 2u * rank_inter), kSram, kSram, kSram, w13_c8,  &merr) &&
                   compile_mme(mk_fp8(8u,  rank_inter,       dims.hidden_size), kSram, kSram, kSram, w2_c8,   &merr) &&
                   compile_mme(mk_fp8(32u, dims.hidden_size, 2u * rank_inter), kSram, kSram, kSram, w13_c32, &merr) &&
                   compile_mme(mk_fp8(32u, rank_inter,       dims.hidden_size), kSram, kSram, kSram, w2_c32,  &merr);
        if (!local_ok) {
            why = "RMW-MoE MME template compile failed at intermediate " + std::to_string(rank_inter) + ": " + merr;
        }

        for (uint32_t rows : buckets_to_prep) {
            if (!local_ok) break;
            dw::DirectDecodeMmeBank bank{};
            bank.moe_w13_cap8  = w13_c8;
            bank.moe_w2_cap8   = w2_c8;
            bank.moe_w13_cap32 = w13_c32;
            bank.moe_w2_cap32  = w2_c32;

            auto oa_fp8_key = mk_fp8(rows, dims.o_group_in, dims.o_lora_rank, dims.o_local_groups);
            oa_fp8_key.batch_interleaved = (dims.o_local_groups > 1u && rows > 1u);
            auto oa_bf16_key = mk_bf16(rows, dims.o_group_in, dims.o_lora_rank, dims.o_local_groups, 1u, ::ge::MmeDType::BF16);
            oa_bf16_key.batch_interleaved = (dims.o_local_groups > 1u && rows > 1u);

            bool ok_b =
                compile_mme(mk_fp8(rows, dims.hidden_size, dims.qa_kv_dim), kSram, kHbm, kSram, bank.qkv_a, &merr) &&
                compile_mme(mk_fp8(rows, dims.q_lora_rank, dims.qb_dim),    kSram, kHbm, kSram, bank.q_b,   &merr) &&
                (oa_is_fp8 ? compile_mme(oa_fp8_key,  kSram, kHbm, kSram, bank.o_a,      &merr)
                           : compile_mme(oa_bf16_key, kSram, kHbm, kSram, bank.o_a_bf16, &merr)) &&
                compile_mme(mk_fp8(rows, dims.wob_in,      dims.hidden_size), kSram, kHbm, kSram, bank.o_b, &merr) &&
                compile_mme(mk_fp8(rows, dims.hidden_size, 2u * dims.rank_shared_inter()), kHbm, kHbm, kSram, bank.shared_up, &merr) &&
                compile_mme(mk_fp8(rows, dims.rank_shared_inter(), dims.hidden_size), kSram, kHbm, kHbm, bank.shared_down, &merr) &&
                compile_mme(mk_bf16(rows, dims.hidden_size, dims.num_routed_experts, 1u, 1u, ::ge::MmeDType::FP32),
                            kSram, kHbm, kSram, bank.router_bf16, &merr) &&
                compile_mme(mk_bf16(dims.num_local_heads, dims.head_dim, dims.window_buf_cap, rows, 1u, ::ge::MmeDType::BF16),
                            kSram, kHbm, kSram, bank.mla_qk_w256_bf16, &merr) &&
                compile_mme(mk_bf16(dims.num_local_heads, dims.window_buf_cap, dims.head_dim, rows, 0u, ::ge::MmeDType::FP32),
                            kSram, kHbm, kSram, bank.mla_pv_w256_bf16, &merr) &&
                compile_mme(mk_bf16(dims.num_local_heads, dims.head_dim, dims.comp_tile_w, rows, 1u, ::ge::MmeDType::BF16),
                            kSram, kHbm, kSram, bank.mla_qk_w512_bf16, &merr) &&
                compile_mme(mk_bf16(dims.num_local_heads, dims.comp_tile_w, dims.head_dim, rows, 0u, ::ge::MmeDType::FP32),
                            kSram, kHbm, kSram, bank.mla_pv_w512_bf16, &merr);
            if (ok_b) {
                auto hc_tmpl = dw::compile_hc_mixes_mme_template(24u, dims.hc_mult * dims.hidden_size, rows, &merr);
                if (!hc_tmpl.has_value()) {
                    ok_b = false;
                } else {
                    bank.hc_proj_bf16 = std::move(*hc_tmpl);
                }
            }
            // Optional batched MME paged-attention BGEMMs (`BANZ_DSV41_DD_MME_ATTN=1`, rows >= 24, fail-closed).
            if (ok_b && dd_mme_attn_keys > 0u && rows >= dw::kDdMmeAttnMinRows &&
                dw::DdMmeAttnShape::is_bucket(rows)) {
                dw::DirectDecodeAttnSramLayout tmp_attn_sram{};
                dw::DdMmeAttnShape             attn_shape{};
                if (dw::DirectDecodeAttnSramLayout::build(r.card.dev().sram_base_addr(),
                                                          r.card.dev().sram_size_bytes(), rows, dims, tmp_attn_sram,
                                                          nullptr, /*with_ffn_x_q32=*/false) &&
                    dw::DdMmeAttnShape::plan(rows, dd_mme_attn_keys,
                                             dw::DdMmeAttnSramLayout::free_after(tmp_attn_sram), attn_shape)) {
                    ::ge::MmeDescriptorTemplate qk_t{}, pv_t{};
                    std::string                 aerr;
                    if (compile_mme(attn_shape.qk_key(), kSram, kSram, kSram, qk_t, &aerr) &&
                        compile_mme(attn_shape.pv_key(), kSram, kSram, kSram, pv_t, &aerr)) {
                        bank.dd_mme_attn_keys = dd_mme_attn_keys;
                        bank.dd_mme_attn_qk   = std::move(qk_t);
                        bank.dd_mme_attn_pv   = std::move(pv_t);
                    } else if (r.rank == 0u) {
                        std::fprintf(stderr,
                                     "[WARN] dsv41 direct_decode: batched MME attn BGEMM declined for R=%u K=%u (%s); "
                                     "keeping TPC paged attn\n",
                                     rows, dd_mme_attn_keys, aerr.c_str());
                    }
                }
            }
            if (!ok_b) {
                local_ok = false;
                why      = "MME template compile failed for bucket R=" + std::to_string(rows) + ": " + merr;
                break;
            }
            mme_banks.emplace(rows, std::move(bank));
        }
    }

    // 6. Bind live DirectScalCard backend + Fast-AR (b<=8) + RoCE kSob BF16 (b>=24) and compile Host-ECB chains.
    if (local_ok) {
        dw::DirectPcieFastArHandle fast_ar{};
        if (fast_shm_ar_ready(r)) {
            fast_ar = dw::DirectPcieFastArHandle::bind_session_arena(
                *r.fast_ar_state->arena, r.rank, r.fast_ar_send_va, r.fast_ar_recv_va);
        }
        constexpr double kDirectDecodeRoceTimeoutMs = 30000.0;
        dw::DirectDecodeRoceArFn roce_fn{};
        if (r.roce_ksob.ready() && r.roce_ksob.bf16_wire_ready()) {
            roce_fn = [&r](uint64_t src_va, uint64_t dst_va, size_t elems, std::string* e) -> bool {
                return r.roce_ksob.allreduce_bf16(src_va, dst_va, elems, kDirectDecodeRoceTimeoutMs, e);
            };
        }
        dw::DirectDecodeBackend backend = dw::DirectDecodeBackend::from_direct_scal_card(r.card.dev());
        // `Dsv41KsobAllReduce::prepare_bank_for_submit` orders every doorbell behind compute0 work already
        // submitted on this card (hardware `pre_sig` fence, else its own `wait_chain`), and the kSob wire is the
        // only AllReduce bound below, so the engine does not drain ahead of it.
        backend.collective_orders_after_chains = true;
        const uint64_t mb_dev_va    = r.direct_decode_live.host_mailbox_dev_va;
        auto*          mb_host_ptr  = static_cast<uint8_t*>(r.direct_decode_live.host_mailbox_ptr);
        const uint64_t route_pub_va = ws.dev_route_meta_va;
        // HBM-only route read (default): ONE PDMA D2H of the route publish block head into the host mailbox.
        // With TPC PCIe I/O opted in the tile tables live in the mailbox itself and the engine spins on it.
        if (!cfg.use_pcie_tpc_io && mb_dev_va != 0ULL && mb_host_ptr != nullptr && route_pub_va != 0ULL) {
            backend.read_route_meta_fn = [&r, mb_dev_va, mb_host_ptr, route_pub_va](
                                             const dw::DirectDecodeBackend::RouteReadRequest& rq,
                                             dw::DirectDecodeBackend::RoutePublish& out, std::string* e) -> bool {
                if (!r.card.dev().memcpy_d2h(mb_dev_va, route_pub_va, dd_route_read_bytes(rq), nullptr, e)) {
                    return false;
                }
                dd_parse_route_publish(mb_host_ptr, rq.sets, out);
                return true;
            };
        }
        std::string ierr;
        if (!r.direct_decode.init_multi_bucket(cfg, dims, backend, kbank, mme_banks, layers, ws, fast_ar,
                                               std::move(roce_fn), buckets_to_prep, r.rank, &ierr)) {
            local_ok = false;
            why      = ierr.empty() ? "DirectDecodeEngine init failed" : ierr;
        }
    }

    if (!local_ok) {
        r.direct_decode_live.clear(r.card.dev(), r.direct_decode);
        if (r.rank == 0u) {
            std::fprintf(stderr, "[WARN] dsv41 direct_decode: disabled (%s); falling back to StepExecutor\n",
                         why.empty() ? "init declined" : why.c_str());
        }
        return;
    }

    r.direct_decode_live.ready = true;
    if (cfg.tp4_pingpong) attach_direct_decode_tp4_pingpong(r, dims, std::move(tp4_pp_kernels));
    if (cfg.vmoe_a2) {
        attach_direct_decode_vmoe_a2(r, dims, layers, std::move(vmoe_a2_bind));
    } else {
        if (cfg.ep4_pingpong) attach_direct_decode_ep4_pingpong(r, dims, std::move(ep4_pp_kernels));
        if (dw::a2_sram_unpack_on() && !r.direct_decode_live.ep4_pp_on) {
            r.direct_decode_live.clear(r.card.dev(), r.direct_decode);
            if (r.rank == 0u) {
                std::fprintf(stderr,
                             "[WARN] dsv41 direct_decode: disabled (BANZ_DSV41_A2_SRAM_UNPACK=1 requires ep4_pingpong; "
                             "refusing SWZ-only RMW fallback on linear weights)\n");
            }
            return;
        }
        if (cfg.inline_vmoe) attach_direct_decode_vmoe(r, dims, layers, std::move(vmoe_bind));
    }
    if (r.rank == 0u) {
        const auto* bs0 = buckets_to_prep.empty() ? nullptr : r.direct_decode.bucket_state(buckets_to_prep.front());
        std::fprintf(stderr,
                     "[INFO] dsv41 direct_decode: initialized (world=4, moe=%s %ux%u, shared=%s %u, max_rows=%u, "
                     "buckets=%zu, ws=%.2f MiB, fp4=%s, oa=%s, pcie_tpc_io=%d, fast_ar=%d, roce_ksob_bf16=%d, "
                     "mme_attn_k=%u, ondev_kl=%d, fused_tpc=%d, fused_sink=%d, fused_rp=%d, late_sh=%d)\n",
                     dims.moe_tp_sharded ? "tp4_sharded" : "ep4", rank_experts, rank_inter,
                     dims.shared_tp_sharded ? "tp4_sharded" : "replicated", dims.rank_shared_inter(),
                     max_r, buckets_to_prep.size(),
                     double(r.direct_decode_live.ws_slab.bytes) / double(1ULL << 20u),
                     (bs0 != nullptr && bs0->use_per_expert_fp4) ? "per_expert_bnzw" : "contiguous",
                     oa_is_fp8 ? "fp8" : "bf16",
                     cfg.use_pcie_tpc_io ? 1 : 0,
                     fast_shm_ar_ready(r) ? 1 : 0,
                     (r.roce_ksob.ready() && r.roce_ksob.bf16_wire_ready()) ? 1 : 0,
                     dd_mme_attn_keys,
                     kbank.dd_kv_keylist.valid() ? 1 : 0,
                     cfg.fused_tpc_ops ? 1 : 0,
                     cfg.fused_sinkhorn ? 1 : 0,
                     cfg.fused_router_pack ? 1 : 0,
                     cfg.late_shared ? 1 : 0);
    }
}

// ---- Opt-In Unbroken-Chain CP4 Direct-SCAL Prefill Setup (`BANZ_DSV41_CP4_DIRECT_CHAIN=1`) ----
inline void init_cp4_direct_chain(Rank& r, bool setup_ok) {
    r.cp4_direct_chain_live.clear(r.card.dev(), r.cp4_direct_chain);
    if (!dw::cp4_chain::cp4_direct_chain_on()) return;
    if (!setup_ok || !r.cp4_prefill.is_ready() || !r.cp4_live.ready || !r.card.dev().is_open() ||
        r.cfg == nullptr || r.cfg->world != dw::cp4_chain::kCp4ChainWorldSize ||
        r.rank >= dw::cp4_chain::kCp4ChainWorldSize) {
        if (r.rank == 0u) {
            std::fprintf(stderr,
                         "[WARN] dsv41 cp4_direct_chain: disabled (requires BANZ_DSV41_CP4_PREFILL=1 and world=4); "
                         "using CP4 layer ops\n");
        }
        return;
    }
    if (dw::cp4_chain::cp4_mme_attn_fp8_forbidden_env_set()) {
        if (r.rank == 0u) {
            std::fprintf(stderr,
                         "[WARN] dsv41 cp4_direct_chain: disabled (BANZ_DSV41_MME_ATTN_FP8=1 violates BF16 attn law)\n");
        }
        return;
    }
    const dw::cp4_chain::Cp4DirectChainConfig cfg = dw::cp4_chain::Cp4DirectChainConfig::from_env();
    const dw::cp4_chain::Cp4DirectBackend backend =
        dw::cp4_chain::Cp4DirectBackend::from_direct_scal_card(r.card.dev());
    const dw::Cp4ModelDims dims = build_cp4_dims_from_spec(r.driver.graph().spec(), r);
    dw::cp4_chain::Cp4DirectKernelBank kbank{};
    dw::cp4_chain::Cp4DirectMmeBank    mme_bank{};
    std::vector<dw::cp4_chain::Cp4DirectLayerWeights> layers;
    dw::cp4_chain::Cp4DirectWorkspaceVas ws{};
    std::string ierr;
    if (!r.cp4_direct_chain.init(cfg, dims, r.rank, r.cfg->world, r.cp4_prefill.config().slice_rows,
                                 backend, kbank, mme_bank, layers, ws, &ierr)) {
        r.cp4_direct_chain_live.clear(r.card.dev(), r.cp4_direct_chain);
        if (r.rank == 0u) {
            std::fprintf(stderr, "[WARN] dsv41 cp4_direct_chain: disabled (%s); using CP4 layer ops\n",
                         ierr.empty() ? "init declined" : ierr.c_str());
        }
        return;
    }
    r.cp4_direct_chain_live.ready = true;
    if (r.rank == 0u) {
        std::fprintf(stderr,
                     "[INFO] dsv41 cp4_direct_chain: enabled (world=4, slice_rows=%u, tight_m=%u)\n",
                     cfg.slice_rows, cfg.moe_tight_m);
    }
}

// ---- Opt-In Direct-SCAL 3-Stage DSpark MTP Drafter Setup (`BANZ_DSV41_DIRECT_MTP=1`) ----
inline void init_direct_mtp(Rank& r, bool setup_ok) {
    r.direct_mtp_live.clear(r.card.dev(), r.direct_mtp);
    if (!dw::direct_mtp::direct_mtp_on()) return;
    if (!setup_ok || !r.card.dev().is_open() || r.cfg == nullptr || !r.cfg->mtp || r.mtp == nullptr ||
        r.cfg->world != dw::direct_mtp::kDirectMtpWorldSize || r.rank >= dw::direct_mtp::kDirectMtpWorldSize ||
        r.views.rope.empty() || r.mtp->views.kv.size() != dw::direct_mtp::kDirectMtpDSparkStages) {
        if (r.rank == 0u) {
            std::fprintf(stderr,
                         "[WARN] dsv41 direct_mtp: disabled (requires BANZ_DSV41_NEXTN>0, 3 DSpark stages, and "
                         "world=4); using DSpark StepExecutor\n");
        }
        return;
    }
    if (!r.dense_fp8.ready) {
        if (r.rank == 0u) {
            std::fprintf(stderr,
                         "[WARN] dsv41 direct_mtp: disabled (requires BANZ_DSV41_DENSE_FP8=1); "
                         "using DSpark StepExecutor\n");
        }
        return;
    }

    const auto& spec = r.driver.graph().spec();
    const uint32_t base_layer = spec.num_hidden_layers;
    dw::direct_mtp::DirectMtpConfig cfg = dw::direct_mtp::DirectMtpConfig::from_env();
    dw::direct_mtp::DirectMtpDims dims = dw::direct_mtp::DirectMtpDims::make_dspark_defaults();
    dims.world_size    = r.cfg->world;
    dims.hidden_size   = spec.hidden_size;
    dims.vocab_size    = spec.vocab_size;
    dims.hc_mult       = spec.residual.hc_mult;
    dims.max_rope_seq  = std::max<uint32_t>(1u, r.views.rope[0].positions);
    dims.kv_ring       = std::max<uint32_t>(1u, r.mtp->views.kv[0].ring);
    dims.kv_slots      = std::max<uint32_t>(1u, r.mtp->views.kv[0].slots);
    dims.concat_hidden = dims.hidden_size * dims.tap_count;
    if (const auto* su0 = r.dense_fp8.find(static_cast<int32_t>(base_layer), "dsv4_shared_up");
        su0 != nullptr && su0->n > 0u) {
        dims.shared_inter = static_cast<uint32_t>(su0->n / 2u);
    }

    bool local_ok = dims.supported_dspark_topology();
    std::string why;
    if (!local_ok) {
        why = "unsupported 3-stage DSpark topology (hidden=" + std::to_string(dims.hidden_size) +
              ", shared_inter=" + std::to_string(dims.shared_inter) +
              ", kv_ring=" + std::to_string(dims.kv_ring) + ")";
    }

    // 1. Load DSpark commit + draft TPC kernel ELFs from resident registry or `tpc_elfs/`.
    dw::direct_mtp::DirectMtpKernelBank kbank{};
    auto load_kern = [&](const char* sym, dw::DirectDecodeKernelEntry& dst, bool required) -> bool {
        if (const ::ge::TpcKernelSlot* slot = r.driver.executor().tpc_registry().find(sym)) {
            dst.hbm_va    = slot->hbm_va;
            dst.code_hash = (slot->code_hash != 0ULL) ? slot->code_hash : slot->fnv1a_hash;
            dst.small_vlm = slot->image.small_vlm;
#ifdef BANZ_DEVICE_TIMELINE
            if (std::getenv("BANZ_DEVICE_PROBE") != nullptr) {
                std::fprintf(stderr, "DEVICE_SYMBOL,%u,TPC_%llx,%s\n", r.card.dev().module_id(),
                             static_cast<unsigned long long>(slot->hbm_va), sym);
            }
#endif
            return true;
        }
        dw::RoceFp32Kernel loaded{};
        std::string kerr;
        const std::string file = std::string(sym) + ".o";
        if (dw::load_roce_kernel_file(r.card.dev(), r.cfg->elfs, file.c_str(), loaded, kerr)) {
            dst.hbm_va    = loaded.dev_va();
            dst.code_hash = loaded.code_hash;
            dst.small_vlm = loaded.small_vlm;
            r.direct_mtp_live.loaded_kernels.push_back(std::move(loaded));
            return true;
        }
        if (required) {
            why = "missing required DSpark kernel " + file + ": " + kerr;
            return false;
        }
        return true;
    };

    if (local_ok) {
        using KN = dw::direct_mtp::DirectMtpKernelNames;
        local_ok = load_kern(KN::kBf16ToF8Row,   kbank.bf16_to_f8_row,   true) &&
                   load_kern(KN::kHcNormQ32Bf16, kbank.hc_norm_q32_bf16, true) &&
                   load_kern(KN::kAttnGlueBf16,  kbank.attn_glue_bf16,   true) &&
                   load_kern(KN::kKvWriteBf16,   kbank.kv_write_bf16,    true);
        if (local_ok) {
            (void)load_kern(KN::kEmbeddingLookupBf16, kbank.embedding_lookup_bf16, false);
            (void)load_kern(KN::kHcFusedFp8,          kbank.hc_fused_fp8,          false);
            (void)load_kern(KN::kDqPcieSendBf16,      kbank.dq_pcie_send_bf16,     false);
            (void)load_kern(KN::kMlaPvOqBf16,         kbank.mla_pv_oq_bf16,        false);
            (void)load_kern(KN::kKvPrepFusedBf16,     kbank.kv_prep_fused_bf16,    false);
            (void)load_kern(KN::kSharedMidF8,         kbank.shared_mid_f8,         false);
            (void)load_kern(KN::kHcSinkhornF32,       kbank.hc_sinkhorn_f32,       false);
            (void)load_kern(KN::kRouterF32,           kbank.router_f32,            false);
            (void)load_kern(KN::kRouteRmwI32,         kbank.route_rmw_i32,         false);
            (void)load_kern(KN::kRmw2OpF8,            kbank.rmw_2op_f8,            false);
            (void)load_kern(KN::kTopk64FastF32,       kbank.topk64_f32,            false);
            (void)load_kern(KN::kTopk64FastBf16,      kbank.topk64_bf16,           false);
            if (!kbank.topk64_bf16.valid()) {
                (void)load_kern(KN::kTopk64Bf16, kbank.topk64_bf16, false);
            }
        }
    }

    // 2. Populate 3-stage DSpark weight VAs strictly from live session tables.
    dw::direct_mtp::DirectMtpDSparkWeights weights{};
    bool draft_eligible = false;
    std::string draft_skip_reason;
    bool any_stage_oa_fp8 = false;
    bool any_stage_oa_bf16 = false;
    if (local_ok) {
        auto find_param = [&](const std::string& key) -> uint64_t {
            const auto it = r.addrs.params.find(key);
            return (it != r.addrs.params.end()) ? it->second : 0ULL;
        };
        auto find_op_w = [&](const std::string& key) -> uint64_t {
            const auto it = r.addrs.op_weight_vas.find(key);
            return (it != r.addrs.op_weight_vas.end()) ? it->second : 0ULL;
        };
        auto find_stage_kv = [&](uint32_t stage, int32_t lid) -> const dw::DenseKvVa* {
            for (const auto& kv : r.mtp->views.kv) {
                if (kv.layer == lid) return &kv;
            }
            return (stage < r.mtp->views.kv.size()) ? &r.mtp->views.kv[stage] : nullptr;
        };

        const auto* mp = r.dense_fp8.find(static_cast<int32_t>(base_layer), "mtp_main_proj");
        weights.embed_table_va    = find_param("embedding_lookup|emb_table");
        weights.main_proj_w_va    = (mp != nullptr) ? mp->weight_f8_va : 0ULL;
        weights.main_proj_s_va    = (mp != nullptr) ? mp->c_scale_va : 0ULL;
        weights.main_norm_va      = find_param("L" + std::to_string(base_layer) + ".mtp_main_norm|weight");
        weights.mtp_final_norm_va = find_param("mtp_final_norm|weight");
        weights.lm_head_w_va      = find_op_w("lm_head_sram_shortlist");

        const uint32_t local_e  = dims.local_routed_experts();
        const uint64_t kW1Bytes = uint64_t(dims.moe_inter) * (uint64_t(dims.hidden_size) / 2ULL);
        const uint64_t kS1Bytes = uint64_t(dims.moe_inter) * (uint64_t(dims.hidden_size) / 32ULL);

        bool scales_ok = true;
        std::vector<dw::MoeChanScaleTable::LayerScaleSource> scale_sources(dw::direct_mtp::kDirectMtpDSparkStages);
        for (uint32_t s = 0u; s < dw::direct_mtp::kDirectMtpDSparkStages && scales_ok; ++s) {
            auto& src = scale_sources[s];
            src.layer_idx = static_cast<int32_t>(s);
            src.up_scale_vas.resize(size_t(2u * local_e), 0ULL);
            src.dn_scale_vas.resize(size_t(local_e), 0ULL);
            const std::string epfx = "mtp." + std::to_string(s) + ".ffn.experts.";
            for (uint32_t l = 0u; l < local_e; ++l) {
                const uint32_t gid = dims.world_size * l + r.rank;
                const std::string e = epfx + std::to_string(gid) + ".";
                const auto s1 = r.addrs.sources.find(e + "w1.scale");
                const auto s3 = r.addrs.sources.find(e + "w3.scale");
                const auto s2 = r.addrs.sources.find(e + "w2.scale");
                if (s1 == r.addrs.sources.end() || s3 == r.addrs.sources.end() || s2 == r.addrs.sources.end() ||
                    s1->second == 0ULL || s3->second == 0ULL || s2->second == 0ULL) {
                    scales_ok = false;
                    draft_skip_reason = "missing DSpark FP4 expert scale VA at mtp." + std::to_string(s) +
                                        " e=" + std::to_string(gid);
                    break;
                }
                src.up_scale_vas[2u * l]      = s1->second;
                src.up_scale_vas[2u * l + 1u] = s3->second;
                src.dn_scale_vas[l]           = s2->second;
            }
        }
        if (scales_ok && cfg.dspark_use_routed_moe) {
            std::string serr;
            if (!r.direct_mtp_live.fp8_scales.ensure_initialized(
                    r.card.dev(), r.driver, r.cfg->elfs, local_e, dims.hidden_size, dims.moe_inter,
                    scale_sources, r.rank, &serr)) {
                scales_ok = false;
                draft_skip_reason = "DSpark MoeChanScaleTable init failed: " + serr;
            }
        }

        bool all_stages_fp4_found  = true;
        for (uint32_t s = 0u; s < dw::direct_mtp::kDirectMtpDSparkStages && local_ok; ++s) {
            const int32_t lid = static_cast<int32_t>(base_layer + s);
            const std::string lp = "L" + std::to_string(lid) + ".";
            auto& lw = weights.stages[s];

            const dw::DenseKvVa* kv = find_stage_kv(s, lid);
            const auto* qa = r.dense_fp8.find(lid, "mla_qkv_a_proj");
            const auto* qb = r.dense_fp8.find(lid, "mla_q_b_proj");
            const auto* oa = r.dense_fp8.find(lid, "attn_o_a_proj");
            const auto* ob = r.dense_fp8.find(lid, "attn_o_b_proj");
            const auto* su = r.dense_fp8.find(lid, "dsv4_shared_up");
            const auto* sd = r.dense_fp8.find(lid, "dsv4_shared_down");
            const auto* hc_a = r.hc_mixes_mme.ready ? r.hc_mixes_mme.find(lid, dw::kHcMixesPreAttnOpName) : nullptr;
            const auto* hc_f = r.hc_mixes_mme.ready ? r.hc_mixes_mme.find(lid, dw::kHcMixesPreFfnOpName) : nullptr;

            if (kv == nullptr || qa == nullptr) {
                local_ok = false;
                why = "missing DSpark stage " + std::to_string(s) + " KV ring or dense_fp8 mla_qkv_a_proj";
                break;
            }

            const uint32_t slot_pool_rows   = kv->pool_rows / std::max<uint32_t>(1u, kv->slots);
            const uint32_t stage_alloc_rows = kv->read_blocks * ::ge::kDsv41KvBlockTokens;
            lw.kv_ring                      = std::max<uint32_t>(1u, kv->ring);
            lw.kv_slots                     = std::max<uint32_t>(1u, kv->slots);
            lw.kv_slot_elem_stride          = (slot_pool_rows > 0u)
                                                  ? (slot_pool_rows * kv->kv_row)
                                                  : (kv->kv_row * std::max(lw.kv_ring, stage_alloc_rows));
            lw.kv_ring_tail_zeroed          = (stage_alloc_rows >= dims.window_buf_cap);
            lw.win_kv_base_va               = kv->cache_va;

            lw.qkv_a_w_va = qa->weight_f8_va;
            lw.qkv_a_s_va = qa->c_scale_va;
            lw.q_norm_va  = find_param(lp + "mla_q_norm|weight");
            lw.kv_norm_va = find_param(lp + "mla_kv_norm|weight");

            lw.attn_norm_va     = find_param(lp + "mhc_pre_attn_collapse|weight");
            lw.attn_sink_va     = find_param(lp + "attn_causal_paged|attn_sink");
            if (lw.attn_sink_va == 0ULL) lw.attn_sink_va = find_param(lp + "attn_mla_dsa_sparse|attn_sink");
            lw.hc_attn_fn_va    = (hc_a != nullptr) ? hc_a->weight_bf16_va : 0ULL;
            lw.hc_attn_scale_va = find_param(lp + "mhc_pre_attn_collapse|scale");
            lw.hc_attn_base_va  = find_param(lp + "mhc_pre_attn_collapse|base");
            lw.hc_ffn_fn_va     = (hc_f != nullptr) ? hc_f->weight_bf16_va : 0ULL;
            lw.hc_ffn_scale_va  = find_param(lp + "mhc_pre_ffn_collapse|scale");
            lw.hc_ffn_base_va   = find_param(lp + "mhc_pre_ffn_collapse|base");

            lw.q_b_w_va         = (qb != nullptr) ? qb->weight_f8_va : 0ULL;
            lw.q_b_s_va         = (qb != nullptr) ? qb->c_scale_va : 0ULL;
            if (oa != nullptr) {
                lw.o_a_is_fp8   = true;
                lw.o_a_w_va     = oa->weight_f8_va;
                lw.o_a_s_va     = oa->c_scale_va;
                any_stage_oa_fp8 = true;
            } else {
                lw.o_a_is_fp8   = false;
                lw.o_a_w_va     = find_op_w(lp + "attn_o_a_proj");
                lw.o_a_s_va     = 0ULL;
                any_stage_oa_bf16 = true;
            }
            lw.o_b_w_va         = (ob != nullptr) ? ob->weight_f8_va : 0ULL;
            lw.o_b_s_va         = (ob != nullptr) ? ob->c_scale_va : 0ULL;
            lw.ffn_norm_va      = find_param(lp + "mhc_pre_ffn_collapse|weight");
            lw.shared_up_w_va   = (su != nullptr) ? su->weight_f8_va : 0ULL;
            lw.shared_up_s_va   = (su != nullptr) ? su->c_scale_va : 0ULL;
            lw.shared_down_w_va = (sd != nullptr) ? sd->weight_f8_va : 0ULL;
            lw.shared_down_s_va = (sd != nullptr) ? sd->c_scale_va : 0ULL;
            lw.gate_weight_va   = find_op_w(lp + "dsv4_moe_gate");
            lw.gate_bias_va     = find_param(lp + "moe_route|bias");
            lw.gate_bias_vl_va  = find_param(lp + "moe_route|bias_vl");
            if (lw.gate_bias_vl_va == 0ULL) lw.gate_bias_vl_va = lw.gate_bias_va;

            lw.expert_start_idx = r.rank;
            lw.local_n_experts  = local_e;
            if (scales_ok && cfg.dspark_use_routed_moe) {
                const int32_t sid = static_cast<int32_t>(s);
                lw.fp4_cc13_va = r.direct_mtp_live.fp8_scales.w1_code_va(sid, 0u);
                lw.fp4_cs13_va = r.direct_mtp_live.fp8_scales.up_scale_va(sid, 0u);
                lw.fp4_cc2_va  = r.direct_mtp_live.fp8_scales.w2_code_va(sid, 0u);
                lw.fp4_cs2_va  = r.direct_mtp_live.fp8_scales.w2_scale_va(sid, 0u);
            }

            const std::string epfx = "mtp." + std::to_string(s) + ".ffn.experts.";
            uint64_t w1_0 = 0ULL, s1_0 = 0ULL, w2_0 = 0ULL, s2_0 = 0ULL;
            uint64_t w1_st = 0ULL, s1_st = 0ULL, w2_st = 0ULL, s2_st = 0ULL;
            bool layer_contig = true;
            bool all_e_found  = true;
            for (uint32_t l = 0u; l < local_e; ++l) {
                const uint32_t gid = dims.world_size * l + r.rank;
                const std::string e = epfx + std::to_string(gid) + ".";
                const auto iw1 = r.addrs.sources.find(e + "w1.weight");
                const auto iw3 = r.addrs.sources.find(e + "w3.weight");
                const auto is1 = r.addrs.sources.find(e + "w1.scale");
                const auto is3 = r.addrs.sources.find(e + "w3.scale");
                const auto iw2 = r.addrs.sources.find(e + "w2.weight");
                const auto is2 = r.addrs.sources.find(e + "w2.scale");
                if (iw1 == r.addrs.sources.end() || iw3 == r.addrs.sources.end() ||
                    is1 == r.addrs.sources.end() || is3 == r.addrs.sources.end() ||
                    iw2 == r.addrs.sources.end() || is2 == r.addrs.sources.end() ||
                    iw1->second == 0ULL || iw3->second == 0ULL || is1->second == 0ULL ||
                    is3->second == 0ULL || iw2->second == 0ULL || is2->second == 0ULL) {
                    all_e_found  = false;
                    layer_contig = false;
                    break;
                }
                lw.w1_pk_va[l] = iw1->second;
                lw.w1_st_va[l] = is1->second;
                lw.w3_pk_va[l] = iw3->second;
                lw.w3_st_va[l] = is3->second;
                lw.w2_pk_va[l] = iw2->second;
                lw.w2_st_va[l] = is2->second;
                if (iw3->second != iw1->second + kW1Bytes || is3->second != is1->second + kS1Bytes) {
                    layer_contig = false;
                }
                if (l == 0u) {
                    w1_0 = iw1->second;
                    s1_0 = is1->second;
                    w2_0 = iw2->second;
                    s2_0 = is2->second;
                } else if (l == 1u) {
                    if (iw1->second <= w1_0 || is1->second <= s1_0 || iw2->second <= w2_0 || is2->second <= s2_0) {
                        layer_contig = false;
                    } else {
                        w1_st = iw1->second - w1_0;
                        s1_st = is1->second - s1_0;
                        w2_st = iw2->second - w2_0;
                        s2_st = is2->second - s2_0;
                        if (w1_st > std::numeric_limits<uint32_t>::max() ||
                            s1_st > std::numeric_limits<uint32_t>::max() ||
                            w2_st > std::numeric_limits<uint32_t>::max() ||
                            s2_st > std::numeric_limits<uint32_t>::max()) {
                            layer_contig = false;
                        }
                    }
                } else if (layer_contig) {
                    if (iw1->second != w1_0 + uint64_t(l) * w1_st ||
                        is1->second != s1_0 + uint64_t(l) * s1_st ||
                        iw2->second != w2_0 + uint64_t(l) * w2_st ||
                        is2->second != s2_0 + uint64_t(l) * s2_st) {
                        layer_contig = false;
                    }
                }
            }
            lw.fp4_contiguous_w13 = all_e_found && layer_contig;
            if (!all_e_found) all_stages_fp4_found = false;
            lw.fp4_pk13_va    = w1_0;
            lw.fp4_st13_va    = s1_0;
            lw.fp4_pk2_va     = w2_0;
            lw.fp4_st2_va     = s2_0;
            lw.fp4_w13_stride = lw.fp4_contiguous_w13 ? static_cast<uint32_t>(w1_st) : 0u;
            lw.fp4_s13_stride = lw.fp4_contiguous_w13 ? static_cast<uint32_t>(s1_st) : 0u;
            lw.fp4_w2_stride  = lw.fp4_contiguous_w13 ? static_cast<uint32_t>(w2_st) : 0u;
            lw.fp4_s2_stride  = lw.fp4_contiguous_w13 ? static_cast<uint32_t>(s2_st) : 0u;
        }

        if (local_ok && !weights.valid_for_commit()) {
            local_ok = false;
            why      = "missing DSpark MtpCommit weight VAs (main_proj / main_norm / stage qkv_a)";
        }

        if (local_ok) {
            const bool swz_ok        = swz_weights_on();
            cfg.swz_weights_verified = swz_ok;
            if (!kbank.dspark_draft_complete(cfg.dspark_use_routed_moe, cfg.dspark_use_inline_hc,
                                             cfg.dspark_use_topk64, any_stage_oa_fp8, any_stage_oa_bf16)) {
                draft_skip_reason = "missing draft TPC kernel ELF(s)";
            } else if (!weights.valid_for_draft(cfg.dspark_use_routed_moe, cfg.dspark_use_inline_hc)) {
                draft_skip_reason = "incomplete 3-stage draft weight VAs";
            } else if (cfg.dspark_use_routed_moe && (!swz_ok || !all_stages_fp4_found)) {
                draft_skip_reason = !swz_ok ? "BANZ_DSV41_SWZ_WEIGHTS=0"
                                            : "missing DSpark routed FP4 expert weight VAs in pack";
            } else {
                draft_eligible = true;
            }
        }
    }

    // 3. Allocate 256B-aligned HBM workspace slab + DMAR-safe pinned PCIe host bounce/mailbox.
    dw::direct_mtp::DirectMtpDSparkWorkspaceVas ws{};
    const uint32_t max_commit_r = std::min<uint32_t>(cfg.dspark_max_commit_rows,
                                                     dw::direct_mtp::kDirectMtpDSparkDefaultMaxCommitRows);
    const uint32_t max_draft_r  = std::min<uint32_t>(cfg.dspark_max_draft_rows,
                                                     dw::direct_mtp::kDirectMtpDSparkDefaultMaxDraftRows);
    const uint32_t max_ctrl_r   = std::max(max_commit_r, max_draft_r);
    if (local_ok) {
        auto bump = [](uint64_t& cursor, uint64_t bytes) -> uint64_t {
            const uint64_t off = dw::dd_align_up(cursor, 256ULL);
            cursor = dw::dd_align_up(off + std::max<uint64_t>(256ULL, bytes), 256ULL);
            return off;
        };
        uint64_t cur = 0ULL;
        const uint64_t off_x_res        = bump(cur, uint64_t(max_draft_r) * dims.hc_mult * dims.hidden_size * 2ULL);
        const uint64_t off_hc_raw       = bump(cur, uint64_t(max_draft_r) * 24ULL * 4ULL);
        const uint64_t off_hc_ms        = bump(cur, uint64_t(max_draft_r) * 4ULL);
        const uint64_t off_pre_mix      = bump(cur, uint64_t(max_ctrl_r) * dims.hc_mult * 4ULL);
        const uint64_t off_a_pre        = bump(cur, uint64_t(max_draft_r) * dims.hc_mult * 4ULL);
        const uint64_t off_a_post       = bump(cur, uint64_t(max_draft_r) * dims.hc_mult * 4ULL);
        const uint64_t off_a_comb       = bump(cur, uint64_t(max_draft_r) * dims.hc_mult * dims.hc_mult * 4ULL);
        const uint64_t off_f_post       = bump(cur, uint64_t(max_draft_r) * dims.hc_mult * 4ULL);
        const uint64_t off_f_comb       = bump(cur, uint64_t(max_draft_r) * dims.hc_mult * dims.hc_mult * 4ULL);
        const uint64_t off_zero_post    = bump(cur, uint64_t(max_draft_r) * dims.hc_mult * 4ULL);
        const uint64_t off_tok_ids      = bump(cur, uint64_t(max_draft_r) * 4ULL);
        const uint64_t off_pos          = bump(cur, uint64_t(max_ctrl_r) * 4ULL);
        const uint64_t off_slots        = bump(cur, uint64_t(max_ctrl_r) * 4ULL);
        const uint64_t off_is_img       = bump(cur, uint64_t(max_draft_r) * 4ULL);
        const uint64_t off_win_mask     = bump(cur, uint64_t(max_draft_r) * dims.window_buf_cap * 2ULL);
        // Ping-pong commit input slots (disjoint from draft control buffers so async commit has 0 PDMA races).
        const uint64_t off_ctap0        = bump(cur, uint64_t(max_commit_r) * dims.concat_hidden * 2ULL);
        const uint64_t off_ctap1        = bump(cur, uint64_t(max_commit_r) * dims.concat_hidden * 2ULL);
        const uint64_t off_cpos0        = bump(cur, uint64_t(max_commit_r) * 4ULL);
        const uint64_t off_cpos1        = bump(cur, uint64_t(max_commit_r) * 4ULL);
        const uint64_t off_cslots0      = bump(cur, uint64_t(max_commit_r) * 4ULL);
        const uint64_t off_cslots1      = bump(cur, uint64_t(max_commit_r) * 4ULL);
        const uint64_t off_sig          = bump(cur, 256ULL);
        const uint64_t off_ones_f32     = bump(cur, uint64_t(dims.head_dim) * 4ULL);
        const uint64_t off_ffn_x_f8     = bump(cur, uint64_t(max_draft_r) * dims.hidden_size);
        const uint64_t off_ffn_x_sc     = bump(cur, uint64_t(max_draft_r) * 4ULL);
        const uint64_t off_se_out       = bump(cur, uint64_t(max_draft_r) * dims.hidden_size * 2ULL);
        const uint64_t off_se_hs        = bump(cur, uint64_t(max_draft_r) * 4ULL);
        const uint64_t off_topk_idx     = bump(cur, uint64_t(max_draft_r) * dims.topk * 4ULL);
        const uint64_t off_topk_w       = bump(cur, uint64_t(max_draft_r) * dims.topk * 4ULL);
        // Keep `off_meta_c8` immediately behind `off_dev_meta` at offset `kDdRouteMetaCap8Off` with full
        // `kDdRouteMetaCap8Bytes` capacity so `dd_route_read_bytes(rq)` matches the host mailbox layout byte-for-byte.
        const uint64_t off_dev_meta     = bump(cur, kDdRouteCountsBytes);
        const uint64_t off_meta_c8      = bump(cur, kDdRouteMetaCap8Bytes);
        const uint64_t off_w_c8         = bump(cur, uint64_t(dw::direct_mtp::kDirectMtpDSparkRmwCap) *
                                                        dw::direct_mtp::kDirectMtpDSparkRouteSlots * 4ULL);
        const uint64_t off_comm_acc     = bump(cur, uint64_t(max_draft_r) * dims.hidden_size * 4ULL);
        const uint64_t off_comm_tx      = bump(cur, uint64_t(max_draft_r) * dims.hidden_size * 2ULL);
        const uint64_t off_comm_rx      = bump(cur, uint64_t(max_draft_r) * dims.hidden_size * 2ULL);
        const uint64_t tk64_val_bytes   = kbank.topk64_f32.valid() ? 4ULL : 2ULL;
        const uint64_t off_tk64_vals    = bump(cur, uint64_t(max_draft_r) * dw::direct_mtp::kDirectMtpDSparkTopk64 * tk64_val_bytes);
        const uint64_t off_tk64_ids     = bump(cur, uint64_t(max_draft_r) * dw::direct_mtp::kDirectMtpDSparkTopk64 * 4ULL);
        const uint64_t off_tk64_dummy   = bump(cur, 256ULL);
        const uint64_t off_logits_hbm   = cfg.dspark_use_topk64
                                              ? 0ULL
                                              : bump(cur, uint64_t(max_draft_r) * dims.vocab_local() * 4ULL);

        std::string aerr;
        r.direct_mtp_live.ws_slab = r.card.dev().alloc_hbm(cur, &aerr);
        if (!r.direct_mtp_live.ws_slab.valid()) {
            local_ok = false;
            why      = "DSpark workspace HBM alloc failed: " + aerr;
        } else {
            const uint64_t base = r.direct_mtp_live.ws_slab.dev_va;
            ws.x_res_va           = base + off_x_res;
            ws.hc_raw_mixes_va    = base + off_hc_raw;
            ws.hc_ms_va           = base + off_hc_ms;
            ws.pre_mix_va         = base + off_pre_mix;
            ws.attn_hc_pre_va     = base + off_a_pre;
            ws.attn_hc_post_va    = base + off_a_post;
            ws.attn_hc_comb_va    = base + off_a_comb;
            ws.ffn_hc_post_va     = base + off_f_post;
            ws.ffn_hc_comb_va     = base + off_f_comb;
            ws.zero_post_va       = base + off_zero_post;
            ws.token_ids_va       = base + off_tok_ids;
            ws.positions_va       = base + off_pos;
            ws.row_slots_va       = base + off_slots;
            ws.is_image_va        = base + off_is_img;
            ws.rope_base_tab_va   = r.views.rope[0].va;
            ws.win_mask_va        = base + off_win_mask;
            ws.tap_hbm_va         = base + off_ctap0;
            ws.sig_scratch_va     = base + off_sig;
            ws.ones_f32_va        = base + off_ones_f32;
            ws.ffn_x_fp8_va       = base + off_ffn_x_f8;
            ws.ffn_x_scale_va     = base + off_ffn_x_sc;
            ws.se_out_hbm_va      = base + off_se_out;
            ws.se_hs_hbm_va       = base + off_se_hs;
            ws.topk_idx_va        = base + off_topk_idx;
            ws.topk_w_va          = base + off_topk_w;
            ws.rmw_meta_cap8_va   = base + off_meta_c8;
            ws.rmw_w_cap8_va      = base + off_w_c8;
            ws.dev_route_meta_va  = base + off_dev_meta;
            ws.comm_acc_f32_va    = base + off_comm_acc;
            ws.comm_tx_hbm_va     = base + off_comm_tx;
            ws.comm_rx_hbm_va     = base + off_comm_rx;
            ws.topk64_vals_hbm_va = base + off_tk64_vals;
            ws.topk64_ids_hbm_va  = base + off_tk64_ids;
            ws.topk64_dummy_id_va = base + off_tk64_dummy;
            ws.logits_hbm_va      = cfg.dspark_use_topk64 ? 0ULL : (base + off_logits_hbm);

            r.direct_mtp_live.commit_tap_va[0]   = base + off_ctap0;
            r.direct_mtp_live.commit_tap_va[1]   = base + off_ctap1;
            r.direct_mtp_live.commit_pos_va[0]   = base + off_cpos0;
            r.direct_mtp_live.commit_pos_va[1]   = base + off_cpos1;
            r.direct_mtp_live.commit_slots_va[0] = base + off_cslots0;
            r.direct_mtp_live.commit_slots_va[1] = base + off_cslots1;

            const std::vector<uint8_t> zeros(size_t(max_draft_r) * dims.hidden_size * 4u, 0u);
            const std::vector<float>   ones_f32(dims.head_dim, 1.0f);
            std::vector<float> id_pre(size_t(max_ctrl_r) * dims.hc_mult, 0.0f);
            for (uint32_t j = 0u; j < max_ctrl_r; ++j) id_pre[j] = 1.0f;
            // Identity 4x4 mHC combination matrix (token-fastest `[R, hc*hc]`): seed both `ffn_hc_comb_va`
            // and `attn_hc_comb_va` so Stage-0 Mode-2 never observes uninitialized/stale Sinkhorn state.
            std::vector<float> id_comb(size_t(max_draft_r) * dims.hc_mult * dims.hc_mult, 0.0f);
            for (uint32_t c = 0u; c < dims.hc_mult; ++c) {
                const size_t base_c = size_t(c * dims.hc_mult + c) * max_draft_r;
                for (uint32_t j = 0u; j < max_draft_r; ++j) id_comb[base_c + j] = 1.0f;
            }
            std::string zerr;
            const std::vector<ct::Card::PutSlice> zslices = {
                {ws.comm_acc_f32_va,    zeros.data(),    zeros.size(),                                   0ULL},
                {ws.dev_route_meta_va,  zeros.data(),    kDdRouteCountsBytes,                            0ULL},
                {ws.zero_post_va,       zeros.data(),    uint64_t(max_draft_r) * dims.hc_mult * 4ULL,    0ULL},
                {ws.is_image_va,        zeros.data(),    uint64_t(max_draft_r) * 4ULL,                   0ULL},
                {ws.topk64_dummy_id_va, zeros.data(),    256ULL,                                         0ULL},
                {ws.ones_f32_va,        ones_f32.data(), ones_f32.size() * sizeof(float),                0ULL},
                {ws.pre_mix_va,         id_pre.data(),   id_pre.size() * sizeof(float),                  0ULL},
                {ws.ffn_hc_comb_va,     id_comb.data(),  id_comb.size() * sizeof(float),                 0ULL},
                {ws.attn_hc_comb_va,    id_comb.data(),  id_comb.size() * sizeof(float),                 0ULL},
            };
            if (!r.card.put_batch(zslices, zerr)) {
                local_ok = false;
                why      = "zero DSpark workspace buffers failed: " + zerr;
            }
        }
    }

    // 4. Allocate DMAR-safe pinned host bounce buffer (32 KiB) for route counts & top-64 D2H readback.
    if (local_ok && draft_eligible) {
#if defined(__linux__)
        constexpr size_t kMtpMailboxBytes = 32768u;
        void* mp = ::mmap(nullptr, kMtpMailboxBytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (mp != MAP_FAILED) {
            std::memset(mp, 0, kMtpMailboxBytes);
            std::string merr;
            const uint64_t dva = r.card.dev().map_host(mp, kMtpMailboxBytes, &merr);
            if (dva != 0ULL) {
                r.direct_mtp_live.host_mailbox_ptr    = mp;
                r.direct_mtp_live.host_mailbox_dev_va = dva;
                r.direct_mtp_live.host_mailbox_bytes  = kMtpMailboxBytes;
                ws.host_rmw_meta_cap8_ptr             = reinterpret_cast<const volatile int32_t*>(
                    static_cast<uint8_t*>(mp) + static_cast<size_t>(kDdRouteMetaCap8Off));
            } else {
                ::munmap(mp, kMtpMailboxBytes);
                draft_eligible    = false;
                draft_skip_reason = "map_host failed for DSpark bounce mailbox: " + merr;
            }
        } else {
            draft_eligible    = false;
            draft_skip_reason = "mmap failed for DSpark bounce mailbox";
        }
#else
        draft_eligible    = false;
        draft_skip_reason = "DSpark pinned host mailbox requires Linux host";
#endif
    }

    // 5. Compile per-bucket Gaudi 2 MME templates for Commit {1..128} and Draft {5..40}.
    const bool has_fast_ar = fast_shm_ar_ready(r);
    const bool has_roce_ar = r.roce_ksob.ready() && r.roce_ksob.bf16_wire_ready();
    std::vector<uint32_t> commit_buckets;
    std::vector<uint32_t> draft_buckets;
    std::unordered_map<uint32_t, dw::direct_mtp::DirectMtpMmeBank> commit_mme_banks;
    std::unordered_map<uint32_t, dw::direct_mtp::DirectMtpMmeBank> draft_mme_banks;

    if (local_ok) {
        auto compile_mme = [](const ::ge::MmeShapeKey& key,
                              ::ge::MmeMemorySpace ma,
                              ::ge::MmeMemorySpace mb,
                              ::ge::MmeMemorySpace mc,
                              ::ge::MmeDescriptorTemplate& dst,
                              std::string* err) -> bool {
            ::ge::NativeMmeOptions opts{};
            opts.mem_a = ma;
            opts.mem_b = mb;
            opts.mem_c = mc;
            if (key.dtype == ::ge::MmeDType::FP8_143) {
                opts.fp8_bias_a = 7u;
                opts.fp8_bias_b = 7u;
            }
            auto res = ::ge::compile_gaudi2_mme_descriptor(key, opts);
            if (!res.ok || res.tmpl.descs.empty()) {
                if (err != nullptr) *err = res.error;
                return false;
            }
            std::string verr;
            if (!::ge::validate_gaudi2_mme_desc(res.tmpl, &verr, false)) {
                if (err != nullptr) *err = verr;
                return false;
            }
            dst = std::move(res.tmpl);
            return true;
        };

        constexpr auto kHbm  = ::ge::MmeMemorySpace::HBM;
        constexpr auto kSram = ::ge::MmeMemorySpace::SRAM;

        auto mk_fp8 = [](uint32_t m, uint32_t k, uint32_t n, uint32_t batch = 1u) {
            ::ge::MmeShapeKey key{};
            key.m = m; key.k = k; key.n = n; key.batch = batch;
            key.dtype = ::ge::MmeDType::FP8_143; key.out_dtype = ::ge::MmeDType::BF16;
            key.trans_a = 0u; key.trans_b = 1u;
            return key;
        };
        auto mk_bf16 = [](uint32_t m, uint32_t k, uint32_t n, uint32_t batch, uint8_t tb, ::ge::MmeDType out_dt) {
            ::ge::MmeShapeKey key{};
            key.m = m; key.k = k; key.n = n; key.batch = batch;
            key.dtype = ::ge::MmeDType::BF16; key.out_dtype = out_dt;
            key.trans_a = 0u; key.trans_b = tb;
            return key;
        };

        std::string merr;
        for (uint32_t rows : dw::direct_mtp::kDirectMtpDSparkCommitBuckets) {
            if (rows > max_commit_r) continue;
            dw::direct_mtp::DirectMtpMmeBank bank{};
            if (!compile_mme(mk_fp8(rows, dims.concat_hidden, dims.hidden_size), kSram, kHbm, kSram, bank.main_proj,
                             &merr) ||
                !compile_mme(mk_fp8(rows, dims.hidden_size, dims.qa_kv_dim), kSram, kHbm, kSram, bank.qkv_a, &merr)) {
                local_ok = false;
                why      = "DSpark commit MME compile failed for R=" + std::to_string(rows) + ": " + merr;
                break;
            }
            commit_buckets.push_back(rows);
            commit_mme_banks.emplace(rows, std::move(bank));
        }

        if (local_ok && draft_eligible) {
            ::ge::MmeDescriptorTemplate w13_c8{}, w2_c8{};
            bool draft_mme_ok = true;
            if (cfg.dspark_use_routed_moe) {
                draft_mme_ok =
                    compile_mme(mk_fp8(dw::direct_mtp::kDirectMtpDSparkRmwCap, dims.hidden_size, 2u * dims.moe_inter),
                                kSram, kSram, kSram, w13_c8, &merr) &&
                    compile_mme(mk_fp8(dw::direct_mtp::kDirectMtpDSparkRmwCap, dims.moe_inter, dims.hidden_size),
                                kSram, kSram, kSram, w2_c8, &merr);
                if (!draft_mme_ok) {
                    draft_skip_reason = "DSpark RMW-MoE MME compile failed: " + merr;
                }
            }
            for (uint32_t rows : dw::direct_mtp::kDirectMtpDSparkDraftBuckets) {
                if (!draft_mme_ok) break;
                if (rows > max_draft_r) continue;
                const bool use_roce_ksob = has_roce_ar && !cfg.drain_before_roce_ar;
                const bool need_fast_ar  = !use_roce_ksob && dw::direct_mtp::direct_mtp_uses_fast_ar(rows);
                if (need_fast_ar && !has_fast_ar) continue;
                if (!need_fast_ar && !has_roce_ar) continue;

                dw::direct_mtp::DirectMtpMmeBank bank{};
                bank.moe_w13_cap8 = w13_c8;
                bank.moe_w2_cap8  = w2_c8;

                auto oa_fp8_key = mk_fp8(rows, dims.o_group_in, dims.o_lora_rank, dims.o_local_groups);
                oa_fp8_key.batch_interleaved = (dims.o_local_groups > 1u && rows > 1u);
                auto oa_bf16_key = mk_bf16(rows, dims.o_group_in, dims.o_lora_rank, dims.o_local_groups, 1u,
                                           ::ge::MmeDType::BF16);
                oa_bf16_key.batch_interleaved = (dims.o_local_groups > 1u && rows > 1u);

                // Exact `kv_ring` width (160) with FP32 QK scores: zero KV ring OOB rows (passes
                // `kv_ring_safe_for_width` unconditionally) and matches `mla_dsa_attn_decode_sink_bf16`
                // FP32 QK precision via `banz_dsv4_dec_dq_pcie_send_bf16` Mode 1 `SM_FLAG_S_F32`.
                const uint32_t mla_w = dims.kv_ring;
                bool ok_b =
                    compile_mme(mk_fp8(rows, dims.hidden_size, dims.qa_kv_dim), kSram, kHbm, kSram, bank.qkv_a, &merr) &&
                    compile_mme(mk_fp8(rows, dims.q_lora_rank, dims.qb_dim), kSram, kHbm, kSram, bank.q_b, &merr) &&
                    (!any_stage_oa_fp8 || compile_mme(oa_fp8_key, kSram, kHbm, kSram, bank.o_a, &merr)) &&
                    (!any_stage_oa_bf16 || compile_mme(oa_bf16_key, kSram, kHbm, kSram, bank.o_a_bf16, &merr)) &&
                    compile_mme(mk_fp8(rows, dims.wob_in, dims.hidden_size), kSram, kHbm, kSram, bank.o_b, &merr) &&
                    compile_mme(mk_fp8(rows, dims.hidden_size, 2u * dims.shared_inter), kHbm, kHbm, kSram,
                                bank.shared_up, &merr) &&
                    compile_mme(mk_fp8(rows, dims.shared_inter, dims.hidden_size), kSram, kHbm, kHbm,
                                bank.shared_down, &merr) &&
                    compile_mme(mk_bf16(rows * dims.num_local_heads, dims.head_dim, mla_w, 1u, 1u,
                                        ::ge::MmeDType::FP32),
                                kSram, kHbm, kSram, bank.mla_qk_w256_f32, &merr) &&
                    compile_mme(mk_bf16(rows * dims.num_local_heads, mla_w, dims.head_dim, 1u, 0u,
                                        ::ge::MmeDType::FP32),
                                kSram, kHbm, kSram, bank.mla_pv_w256_bf16, &merr);
                if (ok_b && cfg.dspark_use_inline_hc) {
                    auto hc_tmpl = dw::compile_hc_mixes_mme_template(24u, dims.hc_mult * dims.hidden_size, rows, &merr);
                    if (!hc_tmpl.has_value()) {
                        ok_b = false;
                    } else {
                        bank.hc_proj_bf16 = std::move(*hc_tmpl);
                    }
                }
                if (ok_b && cfg.dspark_use_routed_moe) {
                    ok_b = compile_mme(mk_bf16(rows, dims.hidden_size, dims.num_routed_experts, 1u, 1u,
                                               ::ge::MmeDType::FP32),
                                       kSram, kHbm, kSram, bank.router_bf16, &merr);
                }
                if (ok_b) {
                    if (cfg.dspark_use_topk64) {
                        bool f32_ok = false;
                        if (kbank.topk64_f32.valid()) {
                            std::string f32_err;
                            f32_ok = compile_mme(mk_bf16(rows, dims.hidden_size, dims.vocab_local(), 1u, 1u,
                                                         ::ge::MmeDType::FP32),
                                                 kSram, kHbm, kSram, bank.lm_head_shortlist_f32, &f32_err);
                        }
                        const bool bf16_ok = compile_mme(mk_bf16(rows, dims.hidden_size, dims.vocab_local(), 1u, 1u,
                                                                 ::ge::MmeDType::BF16),
                                                         kSram, kHbm, kSram, bank.lm_head_shortlist_bf16, &merr);
                        ok_b = f32_ok || bf16_ok;
                    } else {
                        ok_b = compile_mme(mk_bf16(rows, dims.hidden_size, dims.vocab_local(), 1u, 1u,
                                                   ::ge::MmeDType::FP32),
                                           kSram, kHbm, kHbm, bank.lm_head_bf16, &merr);
                    }
                }
                if (!ok_b) {
                    draft_mme_ok      = false;
                    draft_skip_reason = "DSpark draft MME compile failed for R=" + std::to_string(rows) + ": " + merr;
                    break;
                }
                draft_buckets.push_back(rows);
                draft_mme_banks.emplace(rows, std::move(bank));
            }
            if (!draft_mme_ok || draft_buckets.empty()) {
                draft_buckets.clear();
                draft_mme_banks.clear();
                if (draft_skip_reason.empty()) draft_skip_reason = "no eligible draft buckets with ready collective";
            }
        }
    }

    // 6. Bind DirectScalCard backend, DMAR-safe route readback, RoCEv2 BF16 AllReduce, and compact D2H.
    if (local_ok) {
        dw::DirectDecodeBackend backend = dw::DirectDecodeBackend::from_direct_scal_card(r.card.dev());
        backend.collective_orders_after_chains = has_roce_ar;

        const uint64_t mb_dev_va    = r.direct_mtp_live.host_mailbox_dev_va;
        auto*          mb_host_ptr  = static_cast<uint8_t*>(r.direct_mtp_live.host_mailbox_ptr);
        const size_t   mb_bytes     = r.direct_mtp_live.host_mailbox_bytes;
        const uint64_t route_pub_va = ws.dev_route_meta_va;
        if (mb_dev_va != 0ULL && mb_host_ptr != nullptr && route_pub_va != 0ULL) {
            backend.read_route_meta_fn = [&r, mb_dev_va, mb_host_ptr, route_pub_va](
                                             const dw::DirectDecodeBackend::RouteReadRequest& rq,
                                             dw::DirectDecodeBackend::RoutePublish& out, std::string* e) -> bool {
                if (!r.card.dev().memcpy_d2h(mb_dev_va, route_pub_va, dd_route_read_bytes(rq), nullptr, e)) {
                    return false;
                }
                dd_parse_route_publish(mb_host_ptr, rq.sets, out);
                return true;
            };
        }

        dw::DirectPcieFastArHandle fast_ar{};
        if (has_fast_ar) {
            fast_ar = dw::DirectPcieFastArHandle::bind_session_arena(
                *r.fast_ar_state->arena, r.rank, r.fast_ar_send_va, r.fast_ar_recv_va);
        }
        dw::direct_mtp::DirectMtpRoceArFn roce_fn{};
        if (has_roce_ar) {
            roce_fn = [&r](uint64_t src_va, uint64_t dst_va, size_t bytes, std::string* e) -> bool {
                return r.roce_ksob.allreduce_bf16(src_va, dst_va, bytes / sizeof(uint16_t), 30000.0, e);
            };
        }
        dw::direct_mtp::DirectMtpD2hFn d2h_fn{};
        if (mb_dev_va != 0ULL && mb_host_ptr != nullptr && mb_bytes > 0u) {
            d2h_fn = [&r, mb_dev_va, mb_host_ptr, mb_bytes](uint64_t src_va, void* dst, size_t bytes,
                                                            std::string* e) -> bool {
                auto* out_b = static_cast<uint8_t*>(dst);
                size_t done = 0u;
                while (done < bytes) {
                    const size_t chunk = std::min(bytes - done, mb_bytes);
                    if (!r.card.dev().memcpy_d2h(mb_dev_va, src_va + done, chunk, nullptr, e)) {
                        return false;
                    }
                    std::memcpy(out_b + done, mb_host_ptr, chunk);
                    done += chunk;
                }
                return true;
            };
        }

        std::string ierr;
        if (!r.direct_mtp.init_dspark_multi_bucket(cfg, dims, backend, kbank, commit_mme_banks, draft_mme_banks,
                                                   weights, ws, fast_ar, std::move(roce_fn), commit_buckets,
                                                   draft_buckets, r.rank, std::move(d2h_fn), &ierr)) {
            local_ok = false;
            why = r.direct_mtp.last_decline_reason().empty()
                      ? (ierr.empty() ? "init_dspark_multi_bucket declined" : ierr)
                      : r.direct_mtp.last_decline_reason();
        }
    }

    if (!local_ok) {
        r.direct_mtp_live.clear(r.card.dev(), r.direct_mtp);
        if (r.rank == 0u) {
            std::fprintf(stderr,
                         "[WARN] dsv41 direct_mtp: disabled (%s); using DSpark StepExecutor\n",
                         why.empty() ? "init declined" : why.c_str());
        }
        return;
    }

    r.direct_mtp_live.ready = true;
    const bool uses_per_exp_fp4 = std::any_of(
        weights.stages.begin(), weights.stages.end(),
        [](const dw::direct_mtp::DirectMtpLayerWeights& lw) { return !lw.fp4_contiguous_w13; });
    if (r.rank == 0u) {
        const uint32_t log_mla_w = draft_buckets.empty() ? 0u : r.direct_mtp.dspark_draft_mla_win_width(draft_buckets.front());
        const bool log_mla_f32   = !draft_buckets.empty() && r.direct_mtp.dspark_draft_bucket_state(draft_buckets.front()) != nullptr &&
                                   r.direct_mtp.dspark_draft_bucket_state(draft_buckets.front())->mla_s_is_f32;
        std::fprintf(stderr,
                     "[INFO] dsv41 direct_mtp: dspark 3-stage ready (world=4, commit_buckets=%zu, draft_buckets=%zu, "
                     "ws=%.2f MiB, roce_ksob_bf16=%d, topk64=%d, topk64_f32=%d, mla_w=%u, mla_f32=%d, "
                     "oa_bf16=%d, per_exp_fp4=%d%s%s)\n",
                     commit_buckets.size(), draft_buckets.size(),
                     double(r.direct_mtp_live.ws_slab.bytes) / double(1ULL << 20u),
                     has_roce_ar ? 1 : 0, cfg.dspark_use_topk64 ? 1 : 0,
                     kbank.topk64_f32.valid() ? 1 : 0, log_mla_w, log_mla_f32 ? 1 : 0,
                     any_stage_oa_bf16 ? 1 : 0, uses_per_exp_fp4 ? 1 : 0,
                     draft_buckets.empty() && !draft_skip_reason.empty() ? ", draft_fallback=" : "",
                     draft_buckets.empty() && !draft_skip_reason.empty() ? draft_skip_reason.c_str() : "");
    }
}

// ---- Opt-In TP4 Intermediate-Sharded MoE Setup (`BANZ_DSV41_TP4_MOE=1`) ----
inline void init_tp4_moe(Rank& r, bool setup_ok) {
    r.tp4_moe_live.clear(r.card.dev());
    if (!dw::tp4moe::tp4_moe_enabled()) return;
    if (!setup_ok || !r.card.dev().is_open() || r.cfg == nullptr ||
        r.cfg->world != dw::tp4moe::kTp4MoeWorldSize || r.rank >= dw::tp4moe::kTp4MoeWorldSize) {
        if (r.rank == 0u) {
            std::fprintf(stderr, "[WARN] dsv41 tp4_moe: disabled (requires world=4); using EP4 MoE\n");
        }
        return;
    }
    const dw::tp4moe::Tp4MoeConfig cfg = dw::tp4moe::Tp4MoeConfig::from_env();
    dw::tp4moe::Tp4MoeDims dims{};
    const auto& spec = r.driver.graph().spec();
    dims.num_layers  = spec.num_hidden_layers;
    dims.world_size  = r.cfg->world;
    dims.hidden_size = spec.hidden_size;
    // Fail-closed unless TP4-repacked weights (384 experts x 576 local_inter) are loaded on this pack.
    const bool has_tp4_pack =
        r.direct_decode_live.fp8_scales.ready &&
        r.direct_decode_live.fp8_scales.w_up_code_stride == dims.local_inter;
    if (!has_tp4_pack || !cfg.should_use_tp4(1u, r.cfg->world, /*is_prefill=*/false, has_tp4_pack)) {
        if (r.rank == 0u) {
            std::fprintf(stderr,
                         "[WARN] dsv41 tp4_moe: disabled (max_rows=%u; requires TP4-sharded 384x%u weights); "
                         "using EP4 MoE\n",
                         cfg.max_rows, dims.local_inter);
        }
        return;
    }
    dw::tp4moe::Tp4MoeBackend                 backend{};
    dw::tp4moe::Tp4KernelEntry                rmw_k{};
    dw::tp4moe::Tp4MmeTemplates               mme{};
    std::vector<dw::tp4moe::Tp4LayerWeights>  layers;
    dw::tp4moe::Tp4WorkspaceVas               ws{};
    std::vector<uint32_t>                     row_buckets;
    for (uint32_t b : {1u, 2u, 4u, 6u, 8u}) {
        if (b <= cfg.max_rows) row_buckets.push_back(b);
    }
    std::string ierr;
    if (!r.tp4_moe.init(cfg, dims, r.rank, backend, rmw_k, mme, layers, ws, row_buckets, &ierr)) {
        r.tp4_moe_live.clear(r.card.dev());
        if (r.rank == 0u) {
            std::fprintf(stderr, "[WARN] dsv41 tp4_moe: disabled (%s); using EP4 MoE\n",
                         ierr.empty() ? "init declined" : ierr.c_str());
        }
        return;
    }
    r.tp4_moe_live.ready = true;
    if (r.rank == 0u) {
        std::fprintf(stderr, "[INFO] dsv41 tp4_moe: enabled (world=4, max_rows=%u, local_inter=%u)\n",
                     cfg.max_rows, dims.local_inter);
    }
}

// Opt-in Direct-SCAL 1-layer MTP k-step drafter dispatch hook (fail-closed decline when inactive).
inline bool try_direct_mtp_draft_k_steps(Rank& r,
                                         const dw::direct_mtp::DirectMtpDraftRequest& req,
                                         dw::direct_mtp::DirectMtpDraftResult& out,
                                         std::string& err) {
    err.clear();
    if (!r.direct_mtp.ready() || !r.direct_mtp_live.ready) return false;
    r.direct_mtp.sync_kernel_epoch(r.card.dev().kernel_epoch());
    return r.direct_mtp.try_draft_k_steps(req, out, &err);
}

// Opt-in TP4 MoE layer dispatch hook for low-batch decode (fail-closed decline to EP4 when inactive).
inline bool try_tp4_moe_dispatch_layer(Rank& r,
                                       uint32_t layer,
                                       uint32_t rows,
                                       bool is_prefill,
                                       const int32_t* topk_ids_kr,
                                       const float* topk_w_kr,
                                       uint64_t fast_ar_send_va,
                                       dw::tp4moe::Tp4MoeDispatchStats* stats,
                                       std::string& err) {
    err.clear();
    if (!r.tp4_moe_live.ready || r.cfg == nullptr ||
        !r.tp4_moe.can_dispatch(rows, r.cfg->world, is_prefill)) {
        return false;
    }
    return r.tp4_moe.dispatch_layer(layer, rows, r.cfg->world, is_prefill,
                                    topk_ids_kr, topk_w_kr, fast_ar_send_va, stats, &err);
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
        const size_t fast_ar_cap  = fast_shm_ar_max_bytes();
        const bool   need_fast_ar = (fast_ar_cap > 0u || dw::direct_decode_on() ||
                                     dw::direct_mtp::direct_mtp_on() || dw::tp4moe::tp4_moe_enabled());
        if (need_fast_ar && r.fast_ar_dev_va == 0ULL && r.cfg != nullptr &&
            r.cfg->world == FastShmArArena::kWorld && r.rank < FastShmArArena::kWorld && r.reduce != nullptr) {
            auto st = FastShmArState::for_crew(r.reduce);
            if (FastShmArArena* arena = st->ensure_arena()) {
                std::string ferr;
                const uint64_t dva = r.card.dev().map_host(static_cast<void*>(arena), FastShmArState::kArenaBytes, &ferr);
                if (dva != 0ULL) {
                    const auto base_u   = reinterpret_cast<uintptr_t>(arena);
                    const auto send_off = reinterpret_cast<uintptr_t>(arena->send_buf[r.rank]) - base_u;
                    const auto recv_off = reinterpret_cast<uintptr_t>(arena->recv_buf) - base_u;
                    r.fast_ar_state     = std::move(st);
                    r.fast_ar_dev_va    = dva;
                    r.fast_ar_send_va   = dva + static_cast<uint64_t>(send_off);
                    r.fast_ar_recv_va   = dva + static_cast<uint64_t>(recv_off);
                    arena->ready_mask.fetch_or(1u << r.rank, std::memory_order_release);
                    if (r.rank == 0u) {
                        std::fprintf(stderr,
                                     "[INFO] dsv41 fast_shm_ar: enabled (2 MiB shared THP PCIe-SHM AVX-512/AVX2 Fast-AR, "
                                     "world=%u, max_bytes=%zu, direct_decode=%d, slot_bytes=%zu)\n",
                                     FastShmArArena::kWorld, fast_ar_cap, dw::direct_decode_on() ? 1 : 0,
                                     FastShmArArena::kSlotBytes);
                    }
                } else {
                    arena->failed.store(1u, std::memory_order_release);
                    if (r.rank == 0u) {
                        std::fprintf(stderr, "[WARN] dsv41 fast_shm_ar: map_host failed (%s); falling back\n",
                                     ferr.c_str());
                    }
                }
            }
        }
#else
        (void)wb_on;
#endif
        if (r.rank == 0u && r.cfg != nullptr && r.cfg->mtp) {
            r.tap_wb.elf_dir = r.cfg->elfs;
            if (r.tap_wb.ensure(r.card.dev())) {
                (void)r.tap_wb.ensure_collapse(r.card, r.driver, r.driver.graph().spec().hidden_size);
            }
        }
    }
    open_roce_fp32(r, ok);
    init_cp4_prefill(r, ok);
    init_cp4_direct_chain(r, ok);
    init_direct_decode(r, ok);
    init_direct_mtp(r, ok);
    init_tp4_moe(r, ok);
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

// ---- Host RAM tier (banz_dsv41_kv_host.hpp): this rank's memory and addresses ----

// `bytes` of pinned host RAM mapped on the card, whole chunks. Touched here, on the rank's thread, so it lands on the
// card's own NUMA node.
inline bool map_host_frames(Rank& r, uint64_t bytes, std::string& err) {
    if (bytes == 0u) return true;
#if defined(__linux__)
    r.host_frames.per_chunk = uint32_t(HostFrames::kChunk / std::max(1u, r.page.bytes));
    for (uint64_t at = 0u; at + HostFrames::kChunk <= bytes; at += HostFrames::kChunk) {
        void* p = ::mmap(nullptr, HostFrames::kChunk, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p == MAP_FAILED) return (err = "host KV: no memory for GiB " + std::to_string(at >> 30u), false);
        r.host_frames.chunks.emplace_back(p, 0u);
        (void)::madvise(p, HostFrames::kChunk, MADV_HUGEPAGE);
        std::memset(p, 0, HostFrames::kChunk);
        r.host_frames.chunks.back().second = r.card.dev().map_host(p, HostFrames::kChunk, &err);
        if (r.host_frames.chunks.back().second == 0u) return (err = "host KV: " + err, false);
    }
    std::printf("[INFO] rank %u host KV: %u pages of %u B pinned\n", r.rank, r.host_frames.count(), r.page.bytes);
    return r.host_frames.count() > 0u || (err = "host KV: less than 1 GiB a rank", false);
#else
    (void)r;
    return (err = "host KV needs Linux", false);
#endif
}

// Host frames one window takes: kWindow ring rows of every sink layer.
inline uint32_t window_frames(const Rank& r) {
    uint64_t bytes = 0u;
    for (const dw::DenseKvVa& kv : r.views.kv) bytes += uint64_t(kWindow) * kv.kv_row * 2u;
    return uint32_t((bytes + r.page.bytes - 1u) / r.page.bytes);
}

// Ring rows [first, first + n) of `kv` for slot `slot` as pieces of job `j`, from byte `off` of its frames on.
inline void ring_pieces(const Rank& r, const dw::kvhost::Job& j, const dw::DenseKvVa& kv, uint32_t first, uint32_t n,
                        uint64_t& off, std::vector<dw::kvhost::Piece>& out) {
    const uint64_t frame = r.page.bytes, row = uint64_t(kv.kv_row) * 2u;
    uint64_t       va   = kv.cache_va + (uint64_t(j.slot) * (kv.pool_rows / kv.slots) + first) * row;
    for (uint64_t left = n * row; left > 0u;) {
        const uint64_t take = std::min(left, frame - off % frame);
        out.push_back({va, r.host_frames.va(j.frames[size_t(off / frame)], frame) + off % frame, take});
        va += take;
        off += take;
        left -= take;
    }
}

// The rank's card as the host tier's lanes drive it (dw::kvhost::Lane).
struct HostIo {
    Rank& r;

    // A page may be read once nothing that writes it still runs. A card that always has work queued is waited for every
    // 32nd order, so a long prefill cannot hold back every save.
    bool idle() {
        constexpr uint32_t kPatience = 32u;
        ge::DirectScalCard& dev      = r.card.dev();
        if (dev.compute_busy() && ++r.host_misses < kPatience) return false;
        r.host_misses = 0u;
        std::string why;
        return dev.wait_compute_cg(dev.compute_cg_target(), 5000.0, &why);
    }
    void pieces(const dw::kvhost::Job& j, std::vector<dw::kvhost::Piece>& out) const {
        const uint64_t frame = r.page.bytes;
        if (j.end == 0u) {
            out.push_back({r.page_va + uint64_t(j.page) * frame, r.host_frames.va(j.frames.front(), frame), frame});
            return;
        }
        uint64_t off = 0u;
        for (const dw::DenseKvVa& kv : r.views.kv) {
            const uint32_t first = (j.end - kWindow) % kv.ring, head = std::min(kWindow, kv.ring - first);
            ring_pieces(r, j, kv, first, head, off, out);
            ring_pieces(r, j, kv, 0u, kWindow - head, off, out);  // the rest where the ring wraps
        }
    }
    bool submit(dw::kvhost::Dir d, const dw::kvhost::Piece& p, uint64_t& target, std::string& err) {
        const bool save = d == dw::kvhost::kSpill;
        return r.card.dev().submit_pdma_async(stream(d), save ? p.host_va : p.card_va, save ? p.card_va : p.host_va,
                                              p.bytes, &target, &err);
    }
    bool reached(dw::kvhost::Dir d, uint64_t target) { return r.card.dev().pdma_cg_reached(stream(d), target); }
    bool wait(dw::kvhost::Dir d, uint64_t target, std::string& err) {
        return r.card.dev().wait_pdma_cg(stream(d), target, 5000.0, &err);
    }
    static ge::SchedPdmaDir stream(dw::kvhost::Dir d) {
        return d == dw::kvhost::kSpill ? ge::kPdmaDev2Host : ge::kPdmaHost2Dev;
    }
};

// A new sequence: every KV row to zeros, the compressor tails to model.py's start, no n-gram history.
inline bool reset(Rank& r, std::string& err) {
    if (r.pool_va == 0u || !zero_device(r, r.pool_va, r.pool_bytes, err)) {
        return (err = "KV pool reset: " + (r.pool_va == 0u ? std::string("not set up") : err), false);
    }
    for (const auto& [va, bytes] : r.key_pools) {
        if (!zero_device(r, va, bytes, err)) return (err = "index key pool reset: " + err, false);
    }
    if (r.page_va != 0u && !zero_device(r, r.page_va, uint64_t(r.page_count) * r.page.bytes, err)) {
        return (err = "FP4 KV page reset: " + err, false);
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
    // Under the shared pages a slice holds other chats' rows, so it is never zeroed: every reader stops at its row's
    // reach, and the chat rewrites each page before it reads it.
    if (!skip_slot_zero_on() && r.cfg->kv_pages == nullptr) {
        if (!zero_device(r, r.pool_va + uint64_t(slot) * r.slot_bytes, r.slot_bytes, err)) {
            return (err = "KV slot " + std::to_string(slot) + " reset: " + err, false);
        }
        for (const auto& [va, bytes] : r.key_pools) {
            const uint64_t each = bytes / slots;
            if (!zero_device(r, va + uint64_t(slot) * each, each, err)) {
                return (err = "index key slot reset: " + err, false);
            }
        }
        const uint64_t slice = uint64_t(r.page_count / slots) * r.page.bytes;  // 0 without FP4 pages
        if (!zero_device(r, r.page_va + uint64_t(slot) * slice, slice, err)) {
            return (err = "FP4 KV slot reset: " + err, false);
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
    const uint32_t epoch = r.cfg->kv_pages != nullptr ? r.cfg->kv_pages->epoch(slot) : 0u;
    if (slot == r.table_slot && epoch == r.table_epoch) return true;
    std::vector<dw::TableWrite> writes;
    if (!chat_tables(r, r.views, slot, writes, err)) return false;
    for (const dw::TableWrite& w : writes) {
        if (!r.card.put(w.va, w.values.data(), w.values.size() * 4u, err)) {
            return (err = "slot " + std::to_string(slot) + " tables: " + err, false);
        }
    }
    r.table_slot  = slot;
    r.table_epoch = epoch;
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
    return position_mapped(r, slot, p, err) && point_tables(r, slot, err) && write_meta(r, p, err) &&
           step_inputs(r, p, token, in, err, slot);
}

// Direct-RoCE's wait for one FP32 collective (its entry barrier, each chunk's peers and the exit barrier).
inline constexpr double kRoceFp32TimeoutMs = 30000.0;

// `host` with every FP32 collective record of `plan` at `arena` moved to the rank's Direct-RoCE: each rank's partial
// RDMA written to every peer's receive slot, then summed on the card as ((r0 + r1) + r2) + r3 in place (the host rank
// order reduce's order and dtype). BF16 records stay on `host`. A rank with no Direct-RoCE fails the FP32 record
// closed (the step fails and aborts the reduce); it never falls back to the host.
inline dw::CollectiveCb roce_fp32_collective(Rank& r, const act::ActivationPlan& plan, uint64_t arena,
                                             dw::CollectiveCb host) {
    const act::ActivationPlan* p              = &plan;
    const size_t               ksob_min_bytes = effective_ksob_min_bytes(r);
    const size_t               fast_ar_max_b  = fast_shm_ar_effective_max_bytes(r);
    return [&r, p, arena, ksob_min_bytes, fast_ar_max_b, host = std::move(host)](
               const banz::OpDispatchRecord& rec, uint64_t token, std::string* err) mutable {
        const act::PlannedBuffer* x = dw::collective_x(*p, rec);
        if (x == nullptr) return host(rec, token, err);
        static const size_t roce_min_bytes = []() -> size_t {
            const char* v = std::getenv("BANZ_DSV41_ROCE_MIN_BYTES");
            if (v == nullptr || v[0] == '\0') return 0u;
            char* end = nullptr;
            const unsigned long long n = std::strtoull(v, &end, 10);
            return (end != v && *end == '\0') ? static_cast<size_t>(n) : 0u;
        }();
        if (fast_ar_max_b > 0u && x->bytes <= fast_ar_max_b &&
            (x->dtype == ge::kTpcDtBf16 || x->dtype == ge::kTpcDtFp32)) {
            if (r.roce_ksob.has_inflight() && !r.roce_ksob.wait_inflight(kRoceFp32TimeoutMs, err)) {
                return false;
            }
            return host(rec, token, err);
        }
        if (x->bytes >= ksob_min_bytes &&
            (rec.op_name != "idx_allreduce" || mme_idx_ksob_ar_on()) &&
            r.roce_ksob.supports_op(rec.op_name, x->dtype, x->bytes)) {
            const uint64_t va = arena + x->offset;
            if (x->dtype == ge::kTpcDtBf16) {
                return r.roce_ksob.allreduce_bf16(va, va, x->bytes / sizeof(uint16_t), kRoceFp32TimeoutMs, err);
            }
            if (x->dtype == ge::kTpcDtFp32) {
                return r.roce_ksob.allreduce_fp32(va, va, x->bytes / sizeof(float), kRoceFp32TimeoutMs, err);
            }
        }
        if (r.roce_ksob.has_inflight() && !r.roce_ksob.wait_inflight(kRoceFp32TimeoutMs, err)) {
            return false;
        }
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
    const size_t fast_ar_max_b   = fast_shm_ar_effective_max_bytes(r);
    dw::CollectiveCb fallback =
        dw::rank_order_collective(*p, arena, r.rank, *r.reduce, ct::host_copy(r.card));
    dw::CollectiveCb host = [&r, p, arena, fast_ar_max_b, fallback = std::move(fallback)](
                                const banz::OpDispatchRecord& rec, uint64_t token, std::string* err) mutable {
        const act::PlannedBuffer* x = dw::collective_x(*p, rec);
        auto& dev = r.card.dev();
        if (x == nullptr || (x->dtype != ge::kTpcDtBf16 && x->dtype != ge::kTpcDtFp32) || !dev.is_open()) {
            return fallback(rec, token, err);
        }
        const uint64_t va = arena + x->offset;
        const banz::ReduceDtype dt = x->dtype == ge::kTpcDtBf16 ? banz::ReduceDtype::Bf16 : banz::ReduceDtype::Fp32;
        if (fast_ar_max_b > 0u && x->bytes <= fast_ar_max_b && fast_shm_ar_ready(r)) {
            return fast_shm_all_reduce(r, va, x->bytes, dt, err);
        }
        const bool use_wb = (r.wb_ar_host != nullptr && r.wb_ar_dev_va != 0ULL && x->bytes <= r.wb_ar_bytes);
        if (!use_wb && (x->bytes > dev.scratch_bytes() || dev.scratch_host_ptr() == nullptr)) {
            return fallback(rec, token, err);
        }
        const uint64_t dst_dev_va = use_wb ? r.wb_ar_dev_va : dev.scratch_dev_va();
        void* const    host_ptr   = use_wb ? r.wb_ar_host : dev.scratch_host_ptr();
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
    bool async_launch = false,
    const dw::MmeIdxPlanIndex* mi = nullptr,
    uint32_t mi_active_rows = 0u,
    bool fuse_wproj = false,
    const dw::MmeIndexerPlanIndex* mmi = nullptr,
    uint32_t mmi_active_rows = 0u,
    const int32_t* mmi_row_slots = nullptr,
    size_t mmi_row_slots_count = 0u,
    const int32_t* mmi_positions = nullptr,
    size_t mmi_positions_count = 0u) {
    const banz::OpDispatchRecord* op = kind == 0u ? lo.score : (kind == 1u ? lo.cand_select : lo.select);
    if (op == nullptr) {
        if (err != nullptr) *err = "active_idx: missing op record for kind " + std::to_string(kind);
        return false;
    }
    if (kind == 0u && mmi != nullptr && !fuse_wproj && mmi->covers_layer(op->layer_idx)) {
        std::string mmi_err;
        if (r.mme_indexer.run_layer(r.card.dev(), *mmi, op->layer_idx, s_act, mmi_active_rows,
                                    mmi_row_slots, mmi_row_slots_count, mmi_positions, mmi_positions_count,
                                    r.rank, &mmi_err, async_launch)) {
            return true;
        }
        if (!mmi_err.empty()) {
            if (err != nullptr) *err = std::move(mmi_err);
            return false;
        }
    }
    if (kind == 0u && mi != nullptr) {
        std::string mi_err;
        const bool want_fuse_wproj = fuse_wproj && mi->can_fuse_wproj(op->layer_idx);
        if (r.mme_idx.run_layer(r.card.dev(), *mi, op->layer_idx, s_act, mi_active_rows, &mi_err, async_launch,
                                /*bt_uniform_hint=*/false, want_fuse_wproj)) {
            return true;
        }
        if (!mi_err.empty()) {
            if (err != nullptr) *err = std::move(mi_err);
            return false;
        }
        // Fail-closed fallback: `idx_wproj` was replaced expecting fused MME+indexer execution, so run
        // standalone `idx_wproj` before falling back to TPC `idx_score_bf16`.
        if (want_fuse_wproj) {
            const auto lit = mi->layers.find(op->layer_idx);
            if (lit == mi->layers.end() || !lit->second.has_wproj) {
                if (err != nullptr) *err = "active_idx: fused idx_wproj fallback missing layer plan";
                return false;
            }
            const auto& lp = lit->second;
            if (!r.card.dev().launch_mme_sync(mi->tmpl_wproj, lp.wproj_a_va, lp.wproj_b_va, lp.wproj_c_va,
                                              nullptr, err)) {
                return false;
            }
        }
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

// Per-chunk dynamic state for Layer-Major multi-chunk prefill inside `execute_on`.
struct LayerMajorChunkExec {
    std::vector<size_t>       at;
    uint32_t                  bucket      = 0u;
    Inputs                    in{};
    std::vector<int32_t>      positions;
    std::vector<int32_t>      row_slots;
    uint32_t                  active_rows = 0u;
    int32_t                   max_pos     = -1;
    bool                      want_logits = false;
    std::array<uint32_t, 128> active_slots{};
    std::array<uint8_t, 128>  idx_ar_handled{};
    std::array<uint8_t, 128>  ksob_idx_mode{};
    std::array<uint8_t, 128>  async_idx_kick{};
    std::array<uint8_t, 128>  mme_idx_untrimmed{};
    std::array<uint8_t, 128>  fuse_wproj_layers{};
};

struct LayerMajorExecState {
    const dw::LayerMajorOpSlices*     slices = nullptr;
    const dw::LayerMajorBufferLayout* layout = nullptr;
    dw::CompactMoePlanIndex*          cmp    = nullptr;
    std::vector<LayerMajorChunkExec>  chunks;
    std::vector<uint32_t>             chunk_active_rows;
    uint32_t                          cur_c                 = 0u;
    uint64_t                          cur_moe_rout_va       = 0ULL;
    uint32_t                          cur_packed_rows       = 0u;
    uint64_t                          cur_chunk_slot_row_va = 0ULL;
    bool                              want_tap              = false;
    std::function<bool(int32_t, std::string*)>                              kick_split_ffn_fn;
    std::function<bool(uint32_t, std::string*)>                             upload_prologue_fn;
    std::function<bool(uint32_t, const dw::LayerMajorLayerBufs&, bool, std::string*)> prepare_phase1_fn;
    std::function<bool(uint32_t, std::string*)>                             read_logits_fn;
    std::function<bool(std::string*)>                                       finish_tap_fn;

    const LayerMajorChunkExec& cur() const noexcept { return chunks[cur_c]; }
};

inline bool execute_on(Rank& r, dw::RankDriver& d, uint64_t arena, const Inputs& in, dw::CollectiveCb cb,
                       std::string& err, const LmHeadHint* lm_hint = nullptr,
                       const std::vector<int32_t>* rope_positions = nullptr, bool has_tree_meta = false,
                       const std::vector<std::pair<uint32_t, const uint16_t*>>* vision_embeds = nullptr,
                       LayerMajorExecState* lm = nullptr) {
    struct AsyncEngramDrainGuard {
        Rank& rank;
        ~AsyncEngramDrainGuard() { async_engram_drain_all(rank); }
    } async_eg_guard{r};
    if (lm == nullptr) {
        if (!ct::fill_inputs(r.card, d.activation_plan(), arena, in, err,
                             r.step_in_dev_va.empty() ? nullptr : &r.step_in_dev_va)) {
            return false;
        }
        if (!async_engram_try_submit(r, r.async_eg_l1, arena, &err) ||
            !async_engram_try_submit(r, r.async_eg_l14, arena, &err)) {
            return false;
        }
    }
    banz::LiveStepBuffers& bufs = d.step_buffers(arena);
    banz::StepOpHooks      saved_hooks{};
    bool                   wrapped_hooks = false;
    struct AsyncIdxArState {
        banz::AsyncFp32ArHandle handle{};
        dw::KsobInflightToken   ksob_tok{};
        int32_t                 layer_idx = -1;
        uint32_t                s_act     = 0u;
        bool                    trimmed   = false;
    };
    AsyncIdxArState async_idx{};
    // Plan FP8 MME indexer before active_idx hooks and compact_moe so any freshly loaded ELFs
    // bump kernel_epoch before compact_moe calls prepare_chain.
    dw::MmeIdxPlanIndex*     mi                  = nullptr;
    uint32_t                 mi_active_rows      = 0u;
    dw::MmeIndexerPlanIndex* mmi                 = nullptr;
    uint32_t                 mmi_active_rows     = 0u;
    const int32_t*           mmi_row_slots       = nullptr;
    size_t                   mmi_row_slots_count = 0u;
    const int32_t*           mmi_positions       = nullptr;
    size_t                   mmi_positions_count = 0u;
    if (dw::mme_indexer_on() && r.cfg != nullptr && r.cfg->indexer && r.card.dev().is_open()) {
        mmi = r.mme_indexer.plan_for(r.card.dev(), d, arena, bufs, r.cfg->elfs);
        if (mmi != nullptr) {
            r.mme_indexer.begin_step();
            mmi_active_rows = mmi->rows;
            if (const auto pit = in.find("step.positions"); pit != in.end() && (pit->second.size() % 4u) == 0u) {
                mmi_positions       = reinterpret_cast<const int32_t*>(pit->second.data());
                mmi_positions_count = pit->second.size() / sizeof(int32_t);
                size_t last_real    = 0u;
                for (size_t j = 0u; j < mmi_positions_count; ++j) {
                    if (mmi_positions[j] >= 0) last_real = j + 1u;
                }
                mmi_active_rows = static_cast<uint32_t>(std::min<size_t>(last_real, mmi->rows));
            }
            if (const auto rit = in.find("step.row_slots"); rit != in.end() && (rit->second.size() % 4u) == 0u) {
                mmi_row_slots       = reinterpret_cast<const int32_t*>(rit->second.data());
                mmi_row_slots_count = rit->second.size() / sizeof(int32_t);
            }
        }
    }
    if (dw::mme_idx_on() && r.cfg != nullptr && r.cfg->indexer && r.card.dev().is_open()) {
        mi = r.mme_idx.plan_for(r.card.dev(), d, arena, bufs, r.cfg->elfs, r.rank);
        if (mi != nullptr) {
            mi_active_rows = mi->rows;
            if (const auto pit = in.find("step.positions"); pit != in.end() && (pit->second.size() % 4u) == 0u) {
                const size_t npos = pit->second.size() / 4u;
                size_t last_real = 0u;
                for (size_t j = 0u; j < npos; ++j) {
                    int32_t pv = -1;
                    std::memcpy(&pv, pit->second.data() + j * 4u, 4u);
                    if (pv >= 0) last_real = j + 1u;
                }
                mi_active_rows = static_cast<uint32_t>(std::min<size_t>(last_real, mi->rows));
            }
            r.mme_idx.begin_step();
            if (const auto rit = in.find("step.row_slots"); rit != in.end() && (rit->second.size() % 4u) == 0u) {
                r.mme_idx.set_host_row_slots(
                    reinterpret_cast<const int32_t*>(rit->second.data()),
                    rit->second.size() / sizeof(int32_t));
            }
        }
    }
    const bool use_active_idx = active_idx_on();
    std::array<uint8_t, 128> idx_ar_handled{};
    std::array<uint8_t, 128> ksob_idx_mode{};
    if ((use_active_idx || mi != nullptr || mmi != nullptr) && r.cfg != nullptr && r.cfg->indexer &&
        r.card.dev().is_open()) {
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
            const bool ksob_idx_enabled =
                mme_idx_ksob_ar_on() && roce_fp32_on() && r.roce_ksob.ready() && r.cfg->world > 1u;
            const size_t fast_idx_max_bytes = fast_shm_ar_effective_max_bytes(r);
            const size_t ksob_idx_min_bytes = effective_ksob_min_bytes(r);
            const size_t eff_async_idx_min  =
                (fast_idx_max_bytes > 0u) ? std::max(async_idx_min_bytes, fast_idx_max_bytes + 1u) : async_idx_min_bytes;
            const bool ksob_idx_can_split =
                ksob_idx_enabled && dw::roce_ksob_async_on() && !dw::ksob_detail::step_family_timing_on();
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
            std::array<uint8_t, 128>  mme_idx_untrimmed{};
            std::array<uint8_t, 128>  fuse_wproj_layers{};
            bool any_trimmed = false;
            bool any_async_idx = false;
            bool any_mme_untrimmed = false;
            bool any_ksob_idx = false;
            bool any_fuse_wproj = false;
            uint32_t sample_full = 0u, sample_act = 0u;
            for (const auto& [lid, lo] : idx.layers) {
                if (lid < 0 || static_cast<size_t>(lid) >= active_slots.size()) continue;
                const size_t ulid = static_cast<size_t>(lid);
                auto compute_s_act = [&](int32_t mp) noexcept -> uint32_t {
                    const uint32_t C = mp < 0 ? 0u : static_cast<uint32_t>(mp + 1) / lo.ratio;
                    const uint32_t nb = (C + 7u) / 8u;
                    const uint32_t need_n = lo.use_cand ? 8u * std::min(nb, lo.cand) : C;
                    uint32_t sa = 128u;
                    if (need_n <= 2048u) {
                        while (sa < need_n && sa < lo.full_slots) sa <<= 1u;
                    } else {
                        sa = ((need_n + 511u) / 512u) * 512u;
                    }
                    return std::min(sa, lo.full_slots);
                };
                if (lm != nullptr) {
                    for (auto& ck : lm->chunks) {
                        const uint32_t ck_s = use_active_idx ? compute_s_act(ck.max_pos) : lo.full_slots;
                        const uint64_t ck_bytes = uint64_t(ck_s) * uint64_t(lo.rows) * sizeof(uint16_t);
                        if (use_active_idx && (has_roce_bf16 || ck_bytes <= scratch_cap)) {
                            ck.active_slots[ulid]   = ck_s;
                            ck.idx_ar_handled[ulid] = 1u;
                            any_trimmed             = true;
                            if (!any_trimmed || sample_act == 0u) {
                                sample_full = lo.full_slots;
                                sample_act  = ck_s;
                            }
                        }
                        const uint32_t ck_eff = ck.active_slots[ulid] > 0u ? ck.active_slots[ulid] : lo.full_slots;
                        const uint64_t ck_eff_b = uint64_t(ck_eff) * uint64_t(lo.rows) * sizeof(uint16_t);
                        const bool ck_ksob_ok =
                            ksob_idx_enabled && lo.scores_va != 0ULL && ck_eff_b >= ksob_idx_min_bytes &&
                            r.roce_ksob.supports_op("idx_allreduce", ::ge::kTpcDtBf16, ck_eff_b);
                        if (ck_ksob_ok) {
                            ck.ksob_idx_mode[ulid]  = (ksob_idx_can_split && split_idx_layers[ulid] != 0u) ? 2u : 1u;
                            ck.idx_ar_handled[ulid] = 0u;
                            any_ksob_idx            = true;
                        } else if (use_active_idx && can_async_idx && split_idx_layers[ulid] != 0u &&
                                   ck_eff_b >= eff_async_idx_min && lo.scores_va != 0ULL) {
                            ck.async_idx_kick[ulid] = ck.active_slots[ulid] > 0u ? 2u : 1u;
                            ck.idx_ar_handled[ulid] = 1u;
                            any_async_idx           = true;
                        }
                        const bool mmi_handles_ck = (mmi != nullptr && mmi->covers_layer(lid));
                        if (((mi != nullptr && mi->covers_layer(lid)) || mmi_handles_ck) && ck.active_slots[ulid] == 0u) {
                            ck.mme_idx_untrimmed[ulid] = 1u;
                            any_mme_untrimmed          = true;
                        }
                    }
                    // Populate base arrays from chunk 0 so invariant skip/async_after hooks cover all chunks.
                    if (!lm->chunks.empty()) {
                        active_slots[ulid]      = lm->chunks[0].active_slots[ulid];
                        idx_ar_handled[ulid]    = lm->chunks[0].idx_ar_handled[ulid];
                        ksob_idx_mode[ulid]     = lm->chunks[0].ksob_idx_mode[ulid];
                        async_idx_kick[ulid]    = lm->chunks[0].async_idx_kick[ulid];
                        mme_idx_untrimmed[ulid] = lm->chunks[0].mme_idx_untrimmed[ulid];
                        cand_layers[ulid]       = lo.cand_select != nullptr ? 1u : 0u;
                    }
                    continue;
                }
                if (use_active_idx) {
                    const uint32_t s_act = compute_s_act(max_pos);
                    const uint64_t bytes = uint64_t(s_act) * uint64_t(lo.rows) * sizeof(uint16_t);
                    if (s_act < lo.full_slots && (has_roce_bf16 || bytes <= scratch_cap)) {
                        active_slots[ulid]   = s_act;
                        idx_ar_handled[ulid] = 1u;
                        cand_layers[ulid]    = lo.cand_select != nullptr ? 1u : 0u;
                        if (!any_trimmed) {
                            sample_full = lo.full_slots;
                            sample_act  = s_act;
                        }
                        any_trimmed = true;
                    }
                }
                const uint32_t eff_s     = active_slots[ulid] > 0u ? active_slots[ulid] : lo.full_slots;
                const uint64_t eff_bytes = uint64_t(eff_s) * uint64_t(lo.rows) * sizeof(uint16_t);
                const bool     layer_ksob_ok =
                    ksob_idx_enabled && lo.scores_va != 0ULL && eff_bytes >= ksob_idx_min_bytes &&
                    r.roce_ksob.supports_op("idx_allreduce", ::ge::kTpcDtBf16, eff_bytes);
                if (layer_ksob_ok) {
                    ksob_idx_mode[ulid]  = (ksob_idx_can_split && split_idx_layers[ulid] != 0u) ? 2u : 1u;
                    idx_ar_handled[ulid] = 0u;
                    any_ksob_idx         = true;
                } else if (use_active_idx && can_async_idx && split_idx_layers[ulid] != 0u) {
                    if (eff_bytes >= eff_async_idx_min && lo.scores_va != 0ULL) {
                        async_idx_kick[ulid] = active_slots[ulid] > 0u ? 2u : 1u;
                        idx_ar_handled[ulid] = 1u;
                        any_async_idx        = true;
                    }
                }
                const bool mmi_handles_lid = (mmi != nullptr && mmi->covers_layer(lid));
                if (((mi != nullptr && mi->covers_layer(lid)) || mmi_handles_lid) && active_slots[ulid] == 0u) {
                    mme_idx_untrimmed[ulid] = 1u;
                    any_mme_untrimmed       = true;
                }
                if (!mmi_handles_lid && mi != nullptr && mi->can_fuse_wproj(lid) &&
                    (active_slots[ulid] != 0u || mme_idx_untrimmed[ulid] != 0u)) {
                    fuse_wproj_layers[ulid] = 1u;
                    any_fuse_wproj          = true;
                }
            }
            if (any_trimmed || any_async_idx || any_mme_untrimmed || any_ksob_idx) {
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
                bufs.op_hooks.skip = [orig_skip, active_slots, mme_idx_untrimmed, mi](const banz::OpDispatchRecord& rec) -> bool {
                    if (orig_skip && orig_skip(rec)) return true;
                    if (rec.layer_idx >= 0 && static_cast<size_t>(rec.layer_idx) < active_slots.size()) {
                        const size_t lid = static_cast<size_t>(rec.layer_idx);
                        if (active_slots[lid] != 0u) {
                            if (rec.op_name == "idx_score" || rec.op_name == "idx_cand_select" ||
                                rec.op_name == "idx_select") {
                                return true;
                            }
                            if (mi != nullptr && mi->can_fuse_post_ar(rec.layer_idx) &&
                                (rec.op_name == "idx_cand_emit" || rec.op_name == "idx_emit")) {
                                return true;
                            }
                            return false;
                        }
                        if (mme_idx_untrimmed[lid] != 0u) {
                            return rec.op_name == "idx_score";
                        }
                    }
                    return false;
                };
                bufs.op_hooks.sync_after = [orig_sync, active_slots, async_idx_kick, mme_idx_untrimmed](
                                               const banz::OpDispatchRecord& rec) -> bool {
                    if (orig_sync && orig_sync(rec)) return true;
                    if (rec.layer_idx >= 0 && static_cast<size_t>(rec.layer_idx) < active_slots.size()) {
                        const size_t lid = static_cast<size_t>(rec.layer_idx);
                        if (mme_idx_untrimmed[lid] == 0u && async_idx_kick[lid] == 1u && rec.op_name == "idx_score") {
                            return true;
                        }
                    }
                    return false;
                };
                bufs.op_hooks.async_after = [orig_async, active_slots, cand_layers, split_idx_layers,
                                             mme_idx_untrimmed, fuse_wproj_layers, ksob_idx_mode](
                                                const banz::OpDispatchRecord& rec) -> bool {
                    if (orig_async && orig_async(rec)) return true;
                    if (rec.layer_idx >= 0 && static_cast<size_t>(rec.layer_idx) < active_slots.size()) {
                        const size_t lid = static_cast<size_t>(rec.layer_idx);
                        if (active_slots[lid] != 0u && cand_layers[lid] != 0u && rec.op_name == "idx_cand_emit") {
                            return true;
                        }
                        if (fuse_wproj_layers[lid] == 0u && active_slots[lid] != 0u &&
                            split_idx_layers[lid] != 0u && rec.op_name == "idx_wproj") {
                            return true;
                        }
                        if (fuse_wproj_layers[lid] == 0u && mme_idx_untrimmed[lid] != 0u &&
                            rec.op_name == "idx_wproj") {
                            return true;
                        }
                        if (mme_idx_untrimmed[lid] == 0u && active_slots[lid] == 0u &&
                            ksob_idx_mode[lid] == 2u && rec.op_name == "idx_score") {
                            return true;
                        }
                    }
                    return false;
                };
                const bool ksob_async_on = dw::roce_ksob_async_on();
                auto run_idx_score_and_kick = [&r, &d, arena, tpc_cb, &idx, active_slots, split_idx_layers,
                                               async_idx_kick, ksob_idx_mode, ksob_async_on, aidx_ptr,
                                               mi, mi_active_rows, mmi, mmi_active_rows,
                                               mmi_row_slots, mmi_row_slots_count,
                                               mmi_positions, mmi_positions_count, lm](int32_t layer_idx, bool do_fuse_wproj,
                                                                                       std::string* e) -> bool {
                    const size_t   lid         = static_cast<size_t>(layer_idx);
                    const auto&    lo          = idx.layers.at(layer_idx);
                    const uint32_t cur_as      = (lm != nullptr) ? lm->cur().active_slots[lid] : active_slots[lid];
                    const uint8_t  cur_ksob    = (lm != nullptr) ? lm->cur().ksob_idx_mode[lid] : ksob_idx_mode[lid];
                    const uint8_t  cur_akick   = (lm != nullptr) ? lm->cur().async_idx_kick[lid] : async_idx_kick[lid];
                    const uint32_t cur_mi_act  = (lm != nullptr) ? lm->cur().active_rows : mi_active_rows;
                    const uint32_t cur_mmi_act = (lm != nullptr) ? lm->cur().active_rows : mmi_active_rows;
                    const int32_t* cur_rs      = (lm != nullptr) ? lm->cur().row_slots.data() : mmi_row_slots;
                    const size_t   cur_rs_cnt  = (lm != nullptr) ? lm->cur().row_slots.size() : mmi_row_slots_count;
                    const int32_t* cur_pos     = (lm != nullptr) ? lm->cur().positions.data() : mmi_positions;
                    const size_t   cur_pos_cnt = (lm != nullptr) ? lm->cur().positions.size() : mmi_positions_count;
                    const bool     is_trimmed  = (cur_as != 0u);
                    const uint32_t eff_s       = is_trimmed ? cur_as : lo.full_slots;
                    const bool     score_async = (cur_akick == 0u) &&
                                                 (split_idx_layers[lid] != 0u ||
                                                  (cur_ksob != 0u && ksob_async_on));
                    if (!launch_active_idx_op(r, d, arena, *tpc_cb, lo, 0u, eff_s, e, score_async,
                                              mi, cur_mi_act, do_fuse_wproj,
                                              mmi, cur_mmi_act, cur_rs, cur_rs_cnt,
                                              cur_pos, cur_pos_cnt)) {
                        r.reduce->abort();
                        return false;
                    }
                    if (cur_ksob == 2u) {
                        if (aidx_ptr->ksob_tok.active) {
                            r.roce_ksob.abort_split_inflight();
                            aidx_ptr->ksob_tok.reset();
                            if (e) *e = "ksob split idx_allreduce: overlapping inflight token";
                            return false;
                        }
                        aidx_ptr->layer_idx = layer_idx;
                        aidx_ptr->s_act     = eff_s;
                        aidx_ptr->trimmed   = is_trimmed;
                        const size_t bytes  = size_t(eff_s) * size_t(lo.rows) * sizeof(uint16_t);
                        return r.roce_ksob.kick_allreduce_async(
                            lo.scores_va, lo.scores_va, bytes, /*is_fp32=*/false,
                            aidx_ptr->ksob_tok, e, kRoceFp32TimeoutMs);
                    }
                    if (cur_akick != 0u) {
                        if (aidx_ptr->handle.active) {
                            r.roce->abort_inflight_bf16_deterministic_rank(aidx_ptr->handle);
                            if (e) *e = "async idx_allreduce: overlapping inflight handle";
                            return false;
                        }
                        if (r.roce_ksob.has_inflight() && !r.roce_ksob.wait_inflight(kRoceFp32TimeoutMs, e)) {
                            return false;
                        }
                        aidx_ptr->layer_idx = layer_idx;
                        aidx_ptr->s_act     = eff_s;
                        aidx_ptr->trimmed   = is_trimmed;
                        const size_t numel  = size_t(eff_s) * size_t(lo.rows);
                        return r.roce->kick_allreduce_device_bf16_deterministic_rank(
                            r.rank, lo.scores_va, lo.scores_va, numel, kRoceFp32TimeoutMs, &aidx_ptr->handle, e);
                    }
                    return true;
                };
                if (any_fuse_wproj) {
                    auto orig_rpred = bufs.op_hooks.replace_pred;
                    auto orig_rfn   = bufs.op_hooks.replace_fn;
                    bufs.op_hooks.replace_pred = [orig_rpred, fuse_wproj_layers](
                                                     const banz::OpDispatchRecord& rec) -> bool {
                        if (orig_rpred && orig_rpred(rec)) return true;
                        return rec.op_name == "idx_wproj" && rec.layer_idx >= 0 &&
                               static_cast<size_t>(rec.layer_idx) < fuse_wproj_layers.size() &&
                               fuse_wproj_layers[static_cast<size_t>(rec.layer_idx)] != 0u;
                    };
                    bufs.op_hooks.replace_fn = [orig_rpred, orig_rfn, fuse_wproj_layers, run_idx_score_and_kick](
                                                   const banz::OpDispatchRecord& rec, std::string* e) -> bool {
                        if (orig_rpred && orig_rfn && orig_rpred(rec)) {
                            return orig_rfn(rec, e);
                        }
                        if (rec.op_name == "idx_wproj" && rec.layer_idx >= 0 &&
                            static_cast<size_t>(rec.layer_idx) < fuse_wproj_layers.size() &&
                            fuse_wproj_layers[static_cast<size_t>(rec.layer_idx)] != 0u) {
                            return run_idx_score_and_kick(rec.layer_idx, /*do_fuse_wproj=*/true, e);
                        }
                        if (e) *e = "mme_idx fuse_wproj: unexpected op in replace_fn: " + rec.op_name;
                        return false;
                    };
                }
                bufs.op_hooks.after = [&r, &d, arena, tpc_cb, &idx, orig_after, active_slots, cand_layers,
                                       split_idx_layers, async_idx_kick, mme_idx_untrimmed, fuse_wproj_layers,
                                       ksob_idx_mode, aidx_ptr, run_idx_score_and_kick, lm](
                                          const banz::OpDispatchRecord& rec, std::string* e) -> bool {
                    if (orig_after && !orig_after(rec, e)) return false;
                    if (rec.layer_idx >= 0 && static_cast<size_t>(rec.layer_idx) < active_slots.size()) {
                        const size_t lid = static_cast<size_t>(rec.layer_idx);
                        const uint32_t cur_as = (lm != nullptr) ? lm->cur().active_slots[lid] : active_slots[lid];
                        if (cur_as != 0u && cand_layers[lid] != 0u && rec.op_name == "idx_cand_emit") {
                            return launch_active_idx_op(r, d, arena, *tpc_cb, idx.layers.at(rec.layer_idx), 2u,
                                                        cur_as, e, /*async_launch=*/true);
                        }
                        if (fuse_wproj_layers[lid] == 0u && rec.op_name == "idx_wproj" &&
                            ((active_slots[lid] != 0u && split_idx_layers[lid] != 0u) ||
                             mme_idx_untrimmed[lid] != 0u)) {
                            return run_idx_score_and_kick(rec.layer_idx, /*do_fuse_wproj=*/false, e);
                        }
                        if (mme_idx_untrimmed[lid] == 0u && active_slots[lid] == 0u &&
                            ksob_idx_mode[lid] == 2u && rec.op_name == "idx_score") {
                            const auto& lo = idx.layers.at(rec.layer_idx);
                            if (aidx_ptr->ksob_tok.active) {
                                r.roce_ksob.abort_split_inflight();
                                aidx_ptr->ksob_tok.reset();
                                if (e) *e = "ksob split idx_allreduce: overlapping inflight token";
                                return false;
                            }
                            aidx_ptr->layer_idx = rec.layer_idx;
                            aidx_ptr->s_act     = lo.full_slots;
                            aidx_ptr->trimmed   = false;
                            const size_t bytes  = size_t(lo.full_slots) * size_t(lo.rows) * sizeof(uint16_t);
                            return r.roce_ksob.kick_allreduce_async(
                                lo.scores_va, lo.scores_va, bytes, /*is_fp32=*/false,
                                aidx_ptr->ksob_tok, e, kRoceFp32TimeoutMs);
                        }
                        if (mme_idx_untrimmed[lid] == 0u && async_idx_kick[lid] == 1u && rec.op_name == "idx_score") {
                            const auto& lo = idx.layers.at(rec.layer_idx);
                            if (aidx_ptr->handle.active) {
                                r.roce->abort_inflight_bf16_deterministic_rank(aidx_ptr->handle);
                                if (e) *e = "async idx_allreduce: overlapping inflight handle";
                                return false;
                            }
                            if (r.roce_ksob.has_inflight() && !r.roce_ksob.wait_inflight(kRoceFp32TimeoutMs, e)) {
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
                cb = [&r, &d, arena, tpc_cb, &idx, active_slots, split_idx_layers, fuse_wproj_layers,
                      ksob_idx_mode, ksob_async_on, has_roce_bf16, fast_idx_max_bytes, aidx_ptr, mi, mi_active_rows,
                      lm, inner_cb = std::move(inner_cb)](const banz::OpDispatchRecord& rec, uint64_t token,
                                                          std::string* e) mutable -> bool {
                    auto launch_post_ar = [&](int32_t lid_i32, uint32_t s_act_post) -> bool {
                        const auto& lo = idx.layers.at(lid_i32);
                        if (mi != nullptr && mi->can_fuse_post_ar(lid_i32)) {
                            if (!r.mme_idx.run_post_ar_emit(r.card.dev(), *mi, lid_i32, s_act_post, e,
                                                            /*async_launch=*/true)) {
                                r.reduce->abort();
                                return false;
                            }
                            if (dw::mme_attn_on()) {
                                r.mme_attn.record_mask_ready_target(lid_i32, r.card.dev().last_async_chain_target());
                            }
                            return true;
                        }
                        const uint32_t next_kind = lo.cand_select != nullptr ? 1u : 2u;
                        if (!launch_active_idx_op(r, d, arena, *tpc_cb, lo, next_kind, s_act_post, e,
                                                  /*async_launch=*/true)) {
                            r.reduce->abort();
                            return false;
                        }
                        if (dw::mme_attn_on() && next_kind == 2u) {
                            r.mme_attn.record_mask_ready_target(lid_i32, r.card.dev().last_async_chain_target());
                        }
                        return true;
                    };
                    if (rec.op_name == "idx_allreduce" && aidx_ptr->ksob_tok.active &&
                        rec.layer_idx == aidx_ptr->layer_idx) {
                        const bool ok = r.roce_ksob.finish_allreduce_async(aidx_ptr->ksob_tok, e, kRoceFp32TimeoutMs);
                        aidx_ptr->ksob_tok.reset();
                        if (!ok) return false;
                        if (aidx_ptr->trimmed && !launch_post_ar(rec.layer_idx, aidx_ptr->s_act)) {
                            return false;
                        }
                        return true;
                    }
                    if (rec.op_name == "idx_allreduce" && aidx_ptr->handle.active &&
                        rec.layer_idx == aidx_ptr->layer_idx) {
                        if (!r.roce->finish_allreduce_device_bf16_deterministic_rank(aidx_ptr->handle, e)) {
                            return false;
                        }
                        if (aidx_ptr->trimmed && !launch_post_ar(rec.layer_idx, aidx_ptr->s_act)) {
                            return false;
                        }
                        return true;
                    }
                    if (rec.op_name == "idx_allreduce" && rec.layer_idx >= 0 &&
                        static_cast<size_t>(rec.layer_idx) < active_slots.size()) {
                        const size_t   ulid  = static_cast<size_t>(rec.layer_idx);
                        const uint32_t s_act = (lm != nullptr) ? lm->cur().active_slots[ulid] : active_slots[ulid];
                        if (s_act != 0u) {
                        const uint8_t  cur_km = (lm != nullptr) ? lm->cur().ksob_idx_mode[ulid] : ksob_idx_mode[ulid];
                        const uint32_t cur_mi = (lm != nullptr) ? lm->cur().active_rows : mi_active_rows;
                        const auto&    lo    = idx.layers.at(rec.layer_idx);
                        if (split_idx_layers[ulid] == 0u && fuse_wproj_layers[ulid] == 0u) {
                            const bool score_async = (cur_km != 0u && ksob_async_on);
                            if (!launch_active_idx_op(r, d, arena, *tpc_cb, lo, 0u, s_act, e,
                                                      score_async, mi, cur_mi)) {
                                r.reduce->abort();
                                return false;
                            }
                        } else if (cur_km == 0u) {
                            r.mme_idx.drain_async(r.card.dev());
                        }
                        const size_t numel = size_t(s_act) * size_t(lo.rows);
                        const size_t bytes = numel * sizeof(uint16_t);
                        if (cur_km != 0u) {
                            if (!r.roce_ksob.allreduce_bf16(lo.scores_va, lo.scores_va, numel,
                                                            kRoceFp32TimeoutMs, e)) {
                                return false;
                            }
                        } else if (fast_idx_max_bytes > 0u && bytes <= fast_idx_max_bytes && fast_shm_ar_ready(r)) {
                            if (r.roce_ksob.has_inflight() && !r.roce_ksob.wait_inflight(kRoceFp32TimeoutMs, e)) {
                                return false;
                            }
                            if (!fast_shm_all_reduce(r, lo.scores_va, bytes, banz::ReduceDtype::Bf16, e)) {
                                return false;
                            }
                        } else if (has_roce_bf16) {
                            if (r.roce_ksob.has_inflight() && !r.roce_ksob.wait_inflight(kRoceFp32TimeoutMs, e)) {
                                return false;
                            }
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
                        return launch_post_ar(rec.layer_idx, s_act);
                        }
                    }
                    if (rec.op_name == "idx_allreduce") {
                        const bool handled_by_ksob =
                            rec.layer_idx >= 0 && static_cast<size_t>(rec.layer_idx) < ksob_idx_mode.size() &&
                            ksob_idx_mode[static_cast<size_t>(rec.layer_idx)] != 0u;
                        if (!handled_by_ksob) {
                            r.mme_idx.drain_async(r.card.dev());
                        }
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
    bool step_has_tree_meta = has_tree_meta;
    if (!step_has_tree_meta && active_bp != nullptr && active_bp->slab != nullptr && !active_bp->views.kv.empty()) {
        const auto&  sl0       = active_bp->slab->slice(0u);
        const size_t n_rows_sm = std::min<size_t>(sl0.seq_meta_bytes / 16u, static_cast<size_t>(d.rows()));
        const auto*  sm0       = reinterpret_cast<const int32_t*>(active_bp->slab->data() + sl0.seq_meta_offset);
        for (size_t j = 0u; j < n_rows_sm; ++j) {
            if (sm0[j * 4u + 2u] != 0) {
                step_has_tree_meta = true;
                break;
            }
        }
    }
    bool mme_attn_all_kv = false;
    if (!step_has_tree_meta && dw::mme_attn_on() && r.cfg != nullptr && r.card.dev().is_open()) {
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
            if (active_bp != nullptr && active_bp->slab != nullptr) {
                for (size_t i = 0u; i < active_bp->views.kv.size(); ++i) {
                    const auto& sl = active_bp->slab->slice(i);
                    r.mme_attn.set_host_seq_meta(
                        active_bp->views.kv[i].meta_va,
                        reinterpret_cast<const int32_t*>(active_bp->slab->data() + sl.seq_meta_offset),
                        sl.seq_meta_bytes / sizeof(int32_t));
                    const bool is_src = (i < r.list_slice.size() && r.list_slice[i] == i);
                    if (is_src && sl.mask_bytes > 0u) {
                        r.mme_attn.set_host_mask_list(
                            active_bp->views.kv[i].mask_va,
                            reinterpret_cast<const int32_t*>(active_bp->slab->data() + sl.mask_offset),
                            sl.mask_bytes / sizeof(int32_t));
                    }
                }
            }
            const auto lmask   = ma->layer_mask;
            auto orig_skip     = bufs.op_hooks.skip;
            auto orig_async    = bufs.op_hooks.async_after;
            auto orig_after    = bufs.op_hooks.after;
            bufs.op_hooks.skip = [orig_skip, lmask](const banz::OpDispatchRecord& rec) -> bool {
                if (orig_skip && orig_skip(rec)) return true;
                return rec.layer_idx >= 0 && static_cast<size_t>(rec.layer_idx) < lmask.size() &&
                       lmask[static_cast<size_t>(rec.layer_idx)] != 0u &&
                       dw::MmeAttnCache::is_sink_attn_op(rec.op_name);
            };
            // All covered attention layers launch asynchronously behind q_rope; MmeAttnCache::run_layer
            // receives prior_async=true and drains inside read_mask_direct only on the owner rank when
            // device mask D2H is actually required (needs_bt).
            bufs.op_hooks.async_after = [orig_async, lmask](const banz::OpDispatchRecord& rec) -> bool {
                if (orig_async && orig_async(rec)) return true;
                return rec.layer_idx >= 0 && static_cast<size_t>(rec.layer_idx) < lmask.size() &&
                       lmask[static_cast<size_t>(rec.layer_idx)] != 0u &&
                       dw::MmeAttnCache::is_q_rope_op(rec.op_name);
            };
            bufs.op_hooks.after = [&r, ma, lmask, ma_active_rows, lm, orig_after](
                                      const banz::OpDispatchRecord& rec, std::string* e) -> bool {
                if (orig_after && !orig_after(rec, e)) return false;
                if (rec.layer_idx >= 0 && static_cast<size_t>(rec.layer_idx) < lmask.size() &&
                    lmask[static_cast<size_t>(rec.layer_idx)] != 0u &&
                    dw::MmeAttnCache::is_q_rope_op(rec.op_name)) {
                    const uint32_t act_r = (lm != nullptr) ? lm->cur().active_rows : ma_active_rows;
                    return r.mme_attn.run_layer(r.card.dev(), *ma, rec.layer_idx, act_r, e, r.reduce, r.rank,
                                                r.cfg->world, /*prior_async=*/true);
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
    const bool is_backbone_graph  = (d.graph().options().dspark_graph == ::ge::DsparkGraph::Backbone);
    const bool is_mtp_draft_graph = (d.graph().options().dspark_graph == ::ge::DsparkGraph::MtpDraft);
    const bool moe_accel_graph    = is_backbone_graph || (is_mtp_draft_graph && mtp_compact_moe_on());
    dw::VmoeCache&       active_vmoe        = is_backbone_graph ? r.vmoe : r.mtp_vmoe;
    dw::CompactMoeCache& active_compact_moe = is_backbone_graph ? r.compact_moe : r.mtp_compact_moe;
    const bool compact_claims = moe_accel_graph && compact_moe_claims_rows(d.rows());
    if (dw::kv_prep_fused_on() && r.cfg != nullptr && r.card.dev().is_open()) {
        if (dw::KvPrepFusedPlanIndex* kp = r.kv_prep_fused.plan_for(
                r.card.dev(), d, arena, bufs, r.cfg->elfs, r.rank)) {
            r.kv_prep_fused.install_hooks(bufs, *kp, saved_hooks, wrapped_hooks);
        }
    }
    bool mhc_pre_fused_active = false;
    if (is_backbone_graph && dw::mhc_pre_fused_on() && r.cfg != nullptr && r.card.dev().is_open()) {
        if (auto* mp = r.mhc_pre_fused.plan_for(r.card.dev(), d, arena, bufs, r.cfg->elfs, r.rank)) {
            r.mhc_pre_fused.install_hooks(bufs, *mp, saved_hooks, wrapped_hooks);
            mhc_pre_fused_active = true;
        }
    }
    if (dw::shared_mid_fused_on() && dw::dense_fp8_on() && r.dense_fp8.ready &&
        r.cfg != nullptr && r.card.dev().is_open()) {
        (void)r.shared_mid_fused.init(r.card.dev(), d, r.cfg->elfs, std::max(d.rows(), dw::kSharedMidPreallocRows));
    }
    bool vmoe_active = false;
    const dw::VmoePlanIndex* active_vp = nullptr;
    if (!compact_claims && moe_accel_graph && dw::vmoe_on() && r.cfg != nullptr && r.card.dev().is_open()) {
        dw::DenseFp8Cache* vmoe_df8 = (dw::dense_fp8_on() && r.dense_fp8.ready) ? &r.dense_fp8 : nullptr;
        if (dw::VmoePlanIndex* vp = active_vmoe.plan_for(
                r.card.dev(), d, arena, bufs, r.cfg->elfs, r.rank, r.cfg->world, vmoe_df8)) {
            active_vmoe.install_hooks(r.card.dev(), bufs, *vp, saved_hooks, wrapped_hooks);
            active_vp   = vp;
            vmoe_active = true;
        }
    }
    bool direct_rx_ffn_planned = false;
    if (r.roce_ksob.fused_reduce_enabled() && r.roce_ksob.ready() && roce_fp32_on() &&
        !dw::ksob_detail::step_family_timing_on() && !d.traces_batch_diff() &&
        r.cfg != nullptr && r.cfg->world == 4u && r.card.dev().is_open() && bufs.tpc_params_cb) {
        const size_t ksob_min_b_pre = effective_ksob_min_bytes(r);
        const auto&  ar_plan_pre    = d.activation_plan();
        const auto&  ops_pre        = d.trace().ops;
        dw::DeferredReduceInfo probe_df{};
        for (size_t oi = 0u; oi + 1u < ops_pre.size(); ++oi) {
            if (ops_pre[oi].op_name == "ffn_allreduce" && ops_pre[oi + 1u].op_name == "moe_combine_shared") {
                const act::PlannedBuffer* x = dw::collective_x(ar_plan_pre, ops_pre[oi]);
                if (x != nullptr && x->dtype == ge::kTpcDtFp32 && x->bytes >= ksob_min_b_pre &&
                    r.roce_ksob.supports_op(ops_pre[oi].op_name, x->dtype, x->bytes) &&
                    r.roce_ksob.can_defer_reduce(/*is_fp32=*/true, x->bytes / sizeof(float), &probe_df)) {
                    direct_rx_ffn_planned = true;
                }
                break;
            }
        }
    }
    const bool want_step_tp4 = dw::shared_mid_fused_on() && dw::dense_fp8_on() && r.dense_fp8.ready &&
                               dw::step_shared_tp4_on() && !dw::ksob_detail::step_family_timing_on() &&
                               !d.traces_batch_diff() && !vmoe_active &&
                               r.cfg != nullptr && r.cfg->world == 4u && r.card.dev().is_open() &&
                               r.dense_fp8.ensure_shared_tp4(r.card.dev(), r.cfg->elfs, r.rank, r.cfg->world, nullptr);
    dw::CompactMoePlanIndex* pre_cmp = nullptr;
    if (dw::step_shared_overlap_on() && !vmoe_active && moe_accel_graph && dw::compact_moe_mme_on() &&
        !dw::ksob_detail::step_family_timing_on() && !d.traces_batch_diff() &&
        r.cfg != nullptr && r.card.dev().is_open()) {
        pre_cmp = active_compact_moe.plan_for(r.card.dev(), d, arena, bufs, r.cfg->elfs, r.rank, r.cfg->world);
    }
    const bool want_step_overlap = (lm == nullptr) && dw::shared_mid_fused_on() && dw::dense_fp8_on() && r.dense_fp8.ready &&
                                   dw::step_shared_overlap_on() && pre_cmp != nullptr &&
                                   !pre_cmp->layer_mask.empty();
    if ((want_step_tp4 || want_step_overlap) && r.card.dev().is_open()) {
        const uint32_t max_sh_inter  = want_step_tp4 ? 576u : 2304u;
        const uint32_t max_sh_hidden = std::max<uint32_t>(5120u, r.dense_fp8.max_k);
        (void)r.shared_mid_fused.ensure_disjoint_io(r.card.dev(), d.rows(), max_sh_inter, max_sh_hidden, nullptr);
    }
    const dw::DenseFp8Cache::SkipQuantPlan* active_sq_plan = nullptr;
    if (dw::dense_fp8_on() && r.dense_fp8.ready && r.card.dev().is_open() && bufs.mme_addrs_cb) {
        const uint64_t ext_shdown_rs_va =
            (dw::shared_mid_fused_on() && r.shared_mid_fused.out_row_scale_va != 0ULL)
                ? r.shared_mid_fused.out_row_scale_va
                : 0ULL;
        const uint64_t ext_shdown_out_va =
            (want_step_overlap && !want_step_tp4 && r.shared_mid_fused.shared_out_va != 0ULL)
                ? r.shared_mid_fused.shared_out_va
                : 0ULL;
        const int direct_rx_comb_mode = direct_rx_ffn_planned ? 1 : 0;
        const dw::DenseFp8Cache::SkipQuantPlan* sq_plan =
            dw::dense_fp8_skip_in_quant_on()
                ? r.dense_fp8.plan_skip_quant(r.card.dev(), d, arena, bufs, r.rank, mhc_pre_fused_active,
                                              direct_rx_comb_mode, ext_shdown_rs_va, false, nullptr,
                                              ext_shdown_out_va, /*disable_shdown_combine=*/want_step_tp4,
                                              /*disable_ffn_dual_f8=*/lm != nullptr)
                : nullptr;
        active_sq_plan = sq_plan;
        if (sq_plan != nullptr) {
            r.dense_fp8.install_skip_quant_hooks(bufs, *sq_plan, saved_hooks, wrapped_hooks);
        }
    }
    const dw::SharedMidFusedPlanIndex* active_smp = nullptr;
    if (dw::shared_mid_fused_on() && dw::dense_fp8_on() && r.dense_fp8.ready &&
        r.cfg != nullptr && r.card.dev().is_open()) {
        const auto* ext_ffn_f8 =
            (lm == nullptr && active_sq_plan != nullptr) ? active_sq_plan->ffn_dual_f8_map() : nullptr;
        if (dw::SharedMidFusedPlanIndex* smp = r.shared_mid_fused.plan_for(
                r.card.dev(), d, arena, bufs, &r.dense_fp8, active_vp, r.cfg->elfs, r.rank,
                ext_ffn_f8, want_step_tp4, want_step_overlap,
                pre_cmp != nullptr ? pre_cmp->layer_mask.data() : nullptr,
                pre_cmp != nullptr ? pre_cmp->layer_mask.size() : 0u,
                direct_rx_ffn_planned)) {
            r.shared_mid_fused.install_hooks(bufs, *smp, saved_hooks, wrapped_hooks);
            active_smp = smp;
        }
    }
    if (dw::dense_fp8_on() && r.dense_fp8.ready && r.card.dev().is_open() && bufs.mme_addrs_cb) {
        const dw::DenseFp8Cache::SkipQuantPlan* sq_plan = active_sq_plan;
        if (!wrapped_hooks) {
            saved_hooks   = bufs.op_hooks;
            wrapped_hooks = true;
        }
        const uint64_t df8_plan_key = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(&d)) ^ arena;
        const uint32_t df8_rows     = d.rows();
        const bool     df8_dual     = dw::dual_mme_on();
        auto           orig_epred   = std::move(bufs.op_hooks.expand_pred);
        auto           orig_efn     = std::move(bufs.op_hooks.expand_fn);
        auto           orig_rpred   = std::move(bufs.op_hooks.replace_pred);
        auto           orig_rfn     = std::move(bufs.op_hooks.replace_fn);
        const auto*    mme_cb       = &bufs.mme_addrs_cb;
        auto           is_df8       = [&r](const banz::OpDispatchRecord& rec) -> bool {
            return rec.op_kind == banz::StepOpKind::MME && !rec.rmw_fused &&
                   rec.layer_idx >= 0 && r.dense_fp8.find(rec.layer_idx, rec.op_name) != nullptr;
        };
        bufs.op_hooks.expand_pred = [orig_epred, is_df8, df8_rows](const banz::OpDispatchRecord& rec) -> bool {
            if (orig_epred && orig_epred(rec)) return true;
            return dw::should_inline_expand(rec.mme_shape.m > 0u ? rec.mme_shape.m : df8_rows) && is_df8(rec);
        };
        bufs.op_hooks.expand_fn =
            [&r, df8_rows, df8_dual, sq_plan, orig_epred = std::move(orig_epred), orig_efn = std::move(orig_efn), mme_cb](
                const banz::OpDispatchRecord& rec,
                uint8_t prev_group,
                std::vector<::ge::MmeDescriptorTemplate>& owned_tmpls,
                std::vector<::ge::ChainOpSpec>& out_ops,
                uint64_t& seg_sig,
                uint8_t& out_last_group,
                std::string* e) -> bool {
                if (orig_epred && orig_efn && orig_epred(rec)) {
                    return orig_efn(rec, prev_group, owned_tmpls, out_ops, seg_sig, out_last_group, e);
                }
                uint64_t a_va = 0ULL;
                uint64_t c_va = 0ULL;
                if (!(*mme_cb)(rec, a_va, c_va, e)) return false;
                dw::DenseFp8Cache::DispatchArgs da{};
                da.rows           = rec.mme_shape.m > 0u ? rec.mme_shape.m : df8_rows;
                da.a_bf16_va      = a_va;
                da.c_bf16_va      = c_va;
                da.allow_dual_mme = df8_dual;
                if (sq_plan != nullptr) sq_plan->apply_to_dispatch(rec, da);
                return r.dense_fp8.expand_op_into_chain(r.card.dev(), rec.layer_idx, rec.op_name, da,
                                                        prev_group, out_ops, seg_sig, out_last_group, e);
            };
        bufs.op_hooks.replace_pred = [orig_rpred, is_df8](const banz::OpDispatchRecord& rec) -> bool {
            if (orig_rpred && orig_rpred(rec)) return true;
            return is_df8(rec);
        };
        bufs.op_hooks.replace_fn = [&r, df8_plan_key, df8_rows, df8_dual, sq_plan, orig_rpred = std::move(orig_rpred),
                                    orig_rfn = std::move(orig_rfn), mme_cb](
                                       const banz::OpDispatchRecord& rec, std::string* e) -> bool {
            if (orig_rpred && orig_rfn && orig_rpred(rec)) {
                return orig_rfn(rec, e);
            }
            uint64_t a_va = 0ULL;
            uint64_t c_va = 0ULL;
            if (!(*mme_cb)(rec, a_va, c_va, e)) return false;
            dw::DenseFp8Cache::DispatchArgs da{};
            da.rows           = rec.mme_shape.m > 0u ? rec.mme_shape.m : df8_rows;
            da.a_bf16_va      = a_va;
            da.c_bf16_va      = c_va;
            da.allow_dual_mme = df8_dual;
            if (sq_plan != nullptr) sq_plan->apply_to_dispatch(rec, da);
            return r.dense_fp8.run_op(r.card.dev(), df8_plan_key, rec.layer_idx, rec.op_name, da, e,
                                      /*async_launch=*/true);
        };
    }
    // W19C / W23D: Install hc_mixes_mme + fused Sinkhorn + Super-Kernel AFTER dense_fp8.install_skip_quant_hooks so
    // hc_mixes_mme absorbs dense_fp8's flags|8 launch on mhc_pre_attn_collapse and stacks flags|=16!
    if (!mhc_pre_fused_active && dw::hc_mixes_mme_on() && r.hc_mixes_mme.ready && r.card.dev().is_open()) {
        r.hc_mixes_mme.install_hooks(r.card.dev(), d, arena, bufs, saved_hooks, wrapped_hooks,
                                     dw::hc_mixes_mme_min_rows(), /*direct_rx_mixer_aware=*/true);
    }
    if (bufs.op_hooks.replace_pred) {
        bufs.op_hooks.replace_async_pred = bufs.op_hooks.replace_pred;
    }
    // Epilogue pruning (`BANZ_DSV41_SKIP_PREFILL_LM_HEAD`, default 1):
    //   1. When no rows in the launch want logits/greedy/topk (e.g. non-final prefill chunks), skip both
    //      `final_norm` and `lm_head_sram_shortlist` (epilogue layer -2 has zero KV/CSA/tap side effects).
    //   2. When only a narrow subset of rows need logits on a large bucket (e.g. final 2K prefill chunk's
    //      last row or mixed decode + chunked-prefill piggyback), replace `lm_head_sram_shortlist` with
    //      synchronous MME GEMM(s) over only the needed row slice(s), installed after `replace_async_pred`
    //      so StepExecutor drains `final_norm` cleanly before launching.
    if (lm_hint != nullptr && lm_hint->active && skip_prefill_lm_head_on() && !d.traces_batch_diff()) {
        if (lm_hint->runs.empty()) {
            if (!wrapped_hooks) {
                saved_hooks   = bufs.op_hooks;
                wrapped_hooks = true;
            }
            auto orig_skip = bufs.op_hooks.skip;
            bufs.op_hooks.skip = [orig_skip](const banz::OpDispatchRecord& rec) -> bool {
                if (orig_skip && orig_skip(rec)) return true;
                return rec.layer_idx == -2 &&
                       (rec.op_name == "lm_head_sram_shortlist" || rec.op_name == "final_norm");
            };
        } else if (r.card.dev().is_open() && bufs.mme_addrs_cb) {
            const banz::OpDispatchRecord* lm_op = nullptr;
            const auto& trace_ops = d.trace().ops;
            for (size_t i = trace_ops.size(); i-- > 0u;) {
                if (trace_ops[i].layer_idx == -2 && trace_ops[i].op_name == "lm_head_sram_shortlist") {
                    lm_op = &trace_ops[i];
                    break;
                }
            }
            if (lm_op != nullptr && lm_op->op_kind == banz::StepOpKind::MME && !lm_op->rmw_fused) {
                const ge::MmeShapeKey& s = lm_op->mme_shape;
                uint64_t w_va = 0ULL;
                if (const auto wit = bufs.op_weight_vas.find(lm_op->op_name);
                    wit != bufs.op_weight_vas.end() && wit->second != 0ULL) {
                    w_va = wit->second;
                } else if (bufs.weights != nullptr) {
                    if (const auto* tv = bufs.weights->find(lm_op->op_name); tv != nullptr && tv->valid()) {
                        w_va = tv->addr;
                    }
                }
                const uint64_t row_a_bytes = uint64_t(s.k) * sizeof(uint16_t);
                const uint64_t row_c_bytes = uint64_t(s.n) * sizeof(float);
                const bool shape_ok = s.m == d.rows() && s.k > 0u && s.n > 0u && s.batch <= 1u &&
                                      s.trans_a == 0u && s.trans_b == 1u &&
                                      s.dtype == ge::MmeDType::BF16 && s.out_dtype == ge::MmeDType::FP32 &&
                                      w_va != 0ULL && (row_a_bytes % 128u) == 0u && (row_c_bytes % 128u) == 0u;
                const std::vector<SlimLmHeadSlice> slices =
                    shape_ok ? plan_slim_lm_head_slices(s.m, lm_hint->runs) : std::vector<SlimLmHeadSlice>{};
                if (!slices.empty()) {
                    struct SlimLmHeadJob {
                        uint32_t                            first_row = 0u;
                        const ::ge::MmeDescriptorTemplate*  tmpl      = nullptr;
                    };
                    std::vector<SlimLmHeadJob> slim_jobs;
                    slim_jobs.reserve(slices.size());
                    bool all_compiled = true;
                    for (const SlimLmHeadSlice& sl : slices) {
                        const SlimLmHeadKey sk{sl.rows, s.k, s.n};
                        const ::ge::MmeDescriptorTemplate* tmpl = nullptr;
                        if (const auto tit = r.slim_lm_head_tmpls.find(sk); tit != r.slim_lm_head_tmpls.end()) {
                            tmpl = &tit->second;
                        } else {
                            ::ge::MmeShapeKey key{};
                            key.m         = sl.rows;
                            key.k         = s.k;
                            key.n         = s.n;
                            key.batch     = 1u;
                            key.dtype     = ::ge::MmeDType::BF16;
                            key.out_dtype = ::ge::MmeDType::FP32;
                            key.trans_a   = 0u;
                            key.trans_b   = 1u;
                            ::ge::NativeMmeOptions opts{};
                            opts.mem_a           = ::ge::MmeMemorySpace::HBM;
                            opts.mem_b           = ::ge::MmeMemorySpace::HBM;
                            opts.mem_c           = ::ge::MmeMemorySpace::HBM;
                            opts.enable_sb_reuse = true;
                            auto res = ::ge::compile_gaudi2_mme_descriptor(key, opts);
                            std::string verr;
                            if (!res.ok || res.tmpl.descs.empty() ||
                                !::ge::validate_gaudi2_mme_desc(res.tmpl, &verr, /*single_engine_independent=*/false)) {
                                all_compiled = false;
                                break;
                            }
                            auto [ins, ok_ins] = r.slim_lm_head_tmpls.emplace(sk, std::move(res.tmpl));
                            (void)ok_ins;
                            tmpl = &ins->second;
                        }
                        slim_jobs.push_back(SlimLmHeadJob{sl.first_row, tmpl});
                    }
                    if (all_compiled && !slim_jobs.empty()) {
                        if (!wrapped_hooks) {
                            saved_hooks   = bufs.op_hooks;
                            wrapped_hooks = true;
                        }
                        auto orig_rpred = bufs.op_hooks.replace_pred;
                        auto orig_rfn   = bufs.op_hooks.replace_fn;
                        auto mme_cb     = bufs.mme_addrs_cb;
                        bufs.op_hooks.replace_pred = [orig_rpred](const banz::OpDispatchRecord& rec) -> bool {
                            if (orig_rpred && orig_rpred(rec)) return true;
                            return rec.layer_idx == -2 && rec.op_name == "lm_head_sram_shortlist";
                        };
                        bufs.op_hooks.replace_fn = [&r, orig_rpred, orig_rfn, mme_cb, w_va, row_a_bytes, row_c_bytes,
                                                    slim_jobs = std::move(slim_jobs)](
                                                       const banz::OpDispatchRecord& rec, std::string* e) -> bool {
                            if (orig_rpred && orig_rfn && orig_rpred(rec)) {
                                return orig_rfn(rec, e);
                            }
                            if (rec.layer_idx == -2 && rec.op_name == "lm_head_sram_shortlist") {
                                uint64_t a_va = 0ULL;
                                uint64_t c_va = 0ULL;
                                if (!mme_cb(rec, a_va, c_va, e)) return false;
                                if (a_va == 0ULL || c_va == 0ULL || w_va == 0ULL) {
                                    if (e != nullptr) *e = "slim_lm_head: zero tensor VA";
                                    return false;
                                }
                                for (const SlimLmHeadJob& job : slim_jobs) {
                                    const uint64_t sub_a = a_va + uint64_t(job.first_row) * row_a_bytes;
                                    const uint64_t sub_c = c_va + uint64_t(job.first_row) * row_c_bytes;
                                    if (!r.card.dev().launch_mme_sync(*job.tmpl, sub_a, w_va, sub_c, nullptr, e)) {
                                        return false;
                                    }
                                }
                                return true;
                            }
                            if (e != nullptr) *e = "slim_lm_head: unexpected op in replace_fn: " + rec.op_name;
                            return false;
                        };
                    }
                }
            }
        }
    }
    // When native in-kSob BF16 wire transport is active (`BANZ_DSV41_KSOB_FFN_AR_BF16=1`, default),
    // bypass the synchronous host-RoCE `prefill_ar_bf16` fallback so `roce_ksob` handles `ffn_allreduce`
    // in-chain across all buckets (`b=1..2048`). Setting `BANZ_DSV41_KSOB_FFN_AR_BF16=0` restores
    // `prefill_ar_bf16` intact as fallback.
    const bool ksob_ffn_bf16_active =
        dw::roce_ksob_ffn_ar_bf16_on() && r.roce_ksob.ready() && r.roce_ksob.bf16_wire_ready() &&
        roce_fp32_on() && r.cfg != nullptr && r.cfg->world == 4u;
    const ::ge::TpcKernelSlot* prefill_combine_slot =
        (!ksob_ffn_bf16_active && prefill_ar_bf16_on() && roce_fp32_on() &&
         d.rows() >= prefill_ar_bf16_min_rows() &&
         r.roce != nullptr && r.roce->has_deterministic_reduce_hook() &&
         r.card.dev().is_open() && !r.card.dev().poisoned())
            ? d.executor().tpc_registry().find("banz_dsv4_moe_combine_f32")
            : nullptr;
    const bool prefill_ar_bf16_active = (prefill_combine_slot != nullptr);
    if (prefill_ar_bf16_active) {
        const act::ActivationPlan* pf_plan = &d.activation_plan();
        const uint32_t             pf_rows = d.rows();
        static const size_t        pf_roce_min_bytes = []() noexcept -> size_t {
            const char* v = std::getenv("BANZ_DSV41_ROCE_MIN_BYTES");
            if (v == nullptr || v[0] == '\0') return 0u;
            char* end = nullptr;
            const unsigned long long n = std::strtoull(v, &end, 10);
            return (end != v && *end == '\0') ? static_cast<size_t>(n) : 0u;
        }();
        auto inner_cb = std::move(cb);
        cb = [&r, pf_plan, arena, pf_rows, prefill_combine_slot, inner_cb = std::move(inner_cb)](
                 const banz::OpDispatchRecord& rec, uint64_t token, std::string* e) mutable -> bool {
            if (rec.op_name == "ffn_allreduce") {
                const act::PlannedBuffer* x = dw::collective_x(*pf_plan, rec);
                if (x != nullptr && x->dtype == ge::kTpcDtFp32 && x->bytes >= pf_roce_min_bytes &&
                    x->bytes > 0u && (x->bytes % sizeof(float)) == 0u) {
                    const size_t numel = x->bytes / sizeof(float);
                    if ((numel % pf_rows) == 0u) {
                        const uint32_t hidden = static_cast<uint32_t>(numel / pf_rows);
                        if (hidden >= 128u && (hidden % 128u) == 0u) {
                            const size_t bf16_bytes = numel * sizeof(uint16_t);
                            if (!r.prefill_ar_bf16.ensure_buffers(r.card, bf16_bytes, pf_rows, e)) {
                                if (r.reduce != nullptr) r.reduce->abort();
                                return false;
                            }
                            if (r.rank == 0u && !r.prefill_ar_bf16.logged_active) {
                                r.prefill_ar_bf16.logged_active = true;
                                std::fprintf(stderr,
                                             "[INFO] dsv41 prefill_ar_bf16: active for ffn_allreduce "
                                             "(rows=%u hidden=%u, %.2f MiB FP32 -> %.2f MiB BF16, "
                                             "BANZ_DSV41_PREFILL_AR_BF16=1)\n",
                                             pf_rows, hidden,
                                             static_cast<double>(x->bytes) / (1024.0 * 1024.0),
                                             static_cast<double>(bf16_bytes) / (1024.0 * 1024.0));
                            }
                            const uint64_t va  = arena + x->offset;
                            auto&          dev = r.card.dev();
                            if (!r.prefill_ar_bf16.run_cast(dev, *prefill_combine_slot, va, hidden, pf_rows,
                                                            /*to_bf16=*/true, e)) {
                                if (r.reduce != nullptr) r.reduce->abort();
                                return false;
                            }
                            if (r.roce_ksob.has_inflight() && !r.roce_ksob.wait_inflight(kRoceFp32TimeoutMs, e)) {
                                return false;
                            }
                            const uint64_t bf16_va = r.prefill_ar_bf16.bf16_buf.dev_va;
                            const bool use_ksob_pf =
                                r.roce_ksob.ready() && r.roce_ksob.supports_payload(bf16_bytes);
                            const bool pf_ar_ok =
                                use_ksob_pf
                                    ? r.roce_ksob.allreduce_bf16(bf16_va, bf16_va, numel, kRoceFp32TimeoutMs, e)
                                    : r.roce->allreduce_device_bf16_deterministic_rank(
                                          r.rank, bf16_va, bf16_va, numel, kRoceFp32TimeoutMs, e);
                            if (!pf_ar_ok) {
                                return false;
                            }
                            if (!r.prefill_ar_bf16.run_cast(dev, *prefill_combine_slot, va, hidden, pf_rows,
                                                            /*to_bf16=*/false, e)) {
                                if (r.reduce != nullptr) r.reduce->abort();
                                return false;
                            }
                            return true;
                        }
                    }
                }
            }
            return inner_cb(rec, token, e);
        };
    }
    if (r.roce_ksob.ready() && dw::roce_ksob_async_on() && roce_fp32_on()) {
        if (!wrapped_hooks) {
            saved_hooks   = bufs.op_hooks;
            wrapped_hooks = true;
        }
        const size_t               ksob_roce_min_bytes = effective_ksob_min_bytes(r);
        const act::ActivationPlan* ksob_plan           = &d.activation_plan();
        auto                       orig_acpred         = bufs.op_hooks.async_collective_pred;
        bufs.op_hooks.async_collective_pred =
            [&r, ksob_plan, ksob_roce_min_bytes, prefill_ar_bf16_active, idx_ar_handled, ksob_idx_mode, lm, orig_acpred](
                const banz::OpDispatchRecord& rec) -> bool {
                if (orig_acpred && orig_acpred(rec)) return true;
                if (rec.op_kind != banz::StepOpKind::ALLREDUCE_SHM && rec.op_kind != banz::StepOpKind::ALLREDUCE_NIC) {
                    return false;
                }
                if (prefill_ar_bf16_active && rec.op_name == "ffn_allreduce") return false;
                if (rec.op_name == "idx_allreduce") {
                    if (!mme_idx_ksob_ar_on()) return false;
                    if (rec.layer_idx >= 0 && static_cast<size_t>(rec.layer_idx) < ksob_idx_mode.size()) {
                        const size_t lid = static_cast<size_t>(rec.layer_idx);
                        const uint8_t km = (lm != nullptr) ? lm->cur().ksob_idx_mode[lid] : ksob_idx_mode[lid];
                        const uint8_t ih = (lm != nullptr) ? lm->cur().idx_ar_handled[lid] : idx_ar_handled[lid];
                        if (km != 0u) return true;
                        if (ih != 0u) return false;
                    }
                }
                const act::PlannedBuffer* x = dw::collective_x(*ksob_plan, rec);
                if (x == nullptr || x->bytes < ksob_roce_min_bytes) return false;
                return r.roce_ksob.supports_op(rec.op_name, x->dtype, x->bytes);
            };
    }
    bool compact_moe_active = false;
    dw::CompactMoePlanIndex* active_cmp = nullptr;
    if (!vmoe_active && moe_accel_graph && dw::compact_moe_mme_on() && r.cfg != nullptr && r.card.dev().is_open()) {
        dw::CompactMoePlanIndex* cmp = (pre_cmp != nullptr)
                                           ? pre_cmp
                                           : active_compact_moe.plan_for(
                                                 r.card.dev(), d, arena, bufs, r.cfg->elfs, r.rank, r.cfg->world);
        if (cmp != nullptr) {
            compact_moe_active = true;
            active_cmp         = cmp;
            if (!wrapped_hooks) {
                saved_hooks   = bufs.op_hooks;
                wrapped_hooks = true;
            }
            if (lm != nullptr) {
                // Layer-Major prefill: Phase 2 runs ONE unpack-once CompactMoE pass across all C chunks,
                // and Phase 3 replaces `moe_combine` to read `lm->cur_moe_rout_va` + `lm->cur_chunk_slot_row_va`
                // directly from the Layer-Major MoE slab (composing seamlessly with Plan B STEP_SHARED_TP4=1).
                lm->cmp = cmp;
                const auto lmask = cmp->layer_mask;
                const dw::SharedMidFusedPlanIndex* lm_smp = active_smp;
                const auto* tpc_cb_ptr = &bufs.tpc_params_cb;
                auto orig_epred = std::move(bufs.op_hooks.expand_pred);
                auto orig_rpred = std::move(bufs.op_hooks.replace_pred);
                auto orig_rfn   = std::move(bufs.op_hooks.replace_fn);
                auto orig_rap   = std::move(bufs.op_hooks.replace_async_pred);
                auto is_lm_comb = [lmask](const banz::OpDispatchRecord& rec) -> bool {
                    return rec.layer_idx >= 0 && static_cast<size_t>(rec.layer_idx) < lmask.size() &&
                           lmask[static_cast<size_t>(rec.layer_idx)] != 0u && rec.op_name == "moe_combine";
                };
                bufs.op_hooks.expand_pred = [orig_epred = std::move(orig_epred), is_lm_comb](
                                                const banz::OpDispatchRecord& rec) -> bool {
                    if (is_lm_comb(rec)) return false;
                    return orig_epred && orig_epred(rec);
                };
                bufs.op_hooks.replace_pred = [orig_rpred, is_lm_comb](const banz::OpDispatchRecord& rec) -> bool {
                    return is_lm_comb(rec) || (orig_rpred && orig_rpred(rec));
                };
                bufs.op_hooks.replace_async_pred = [orig_rap = std::move(orig_rap), is_lm_comb](
                                                       const banz::OpDispatchRecord& rec) -> bool {
                    return is_lm_comb(rec) || (orig_rap && orig_rap(rec));
                };
                bufs.op_hooks.replace_fn =
                    [&r, &d, lm, lm_smp, tpc_cb_ptr, is_lm_comb, orig_rpred = std::move(orig_rpred),
                     orig_rfn = std::move(orig_rfn)](const banz::OpDispatchRecord& rec, std::string* e) -> bool {
                        if (!is_lm_comb(rec)) {
                            return (orig_rpred && orig_rfn && orig_rpred(rec)) ? orig_rfn(rec, e) : false;
                        }
                        auto& dev = r.card.dev();
                        ::ge::TpcLaunchParams tp{};
                        bool wait_mme = false;
                        if (lm_smp != nullptr && lm_smp->tp4_active) {
                            if (rec.dispatch_idx >= lm_smp->actions.size() ||
                                lm_smp->actions[rec.dispatch_idx].ops.empty()) {
                                if (e) *e = "layer_major: missing tp4 moe_combine action at L" + std::to_string(rec.layer_idx);
                                return false;
                            }
                            if (!r.shared_mid_fused.launch_layer_shared_async(dev, *lm_smp, rec.layer_idx, e)) {
                                return false;
                            }
                            tp       = lm_smp->actions[rec.dispatch_idx].ops.back().tpc;
                            wait_mme = true;
                        } else {
                            const ::ge::TpcKernelSlot* slot = d.executor().tpc_registry().find(rec.tpc_kernel_name);
                            if (slot == nullptr || !slot->loaded || slot->hbm_va == 0ULL) {
                                if (e) *e = "layer_major: missing moe_combine kernel " + rec.tpc_kernel_name;
                                return false;
                            }
                            tp.kernel_text_hbm_va = slot->hbm_va;
                            tp.code_hash          = (slot->code_hash != 0ULL) ? slot->code_hash : slot->fnv1a_hash;
                            tp.small_vlm          = slot->image.small_vlm;
                            tp.grid_size[0]       = rec.tpc_grid_x;
                            tp.box_size[0]        = 1u;
                            if (!tpc_cb_ptr || !(*tpc_cb_ptr)(rec, tp, e)) return false;
                        }
                        if (!dw::LayerMajorPrefillCache::patch_moe_combine_for_chunk(
                                tp, lm->cur_moe_rout_va, lm->cur_packed_rows, lm->cur_chunk_slot_row_va)) {
                            if (e) *e = "layer_major: failed to patch moe_combine tensors";
                            return false;
                        }
                        ::ge::ChainOpSpec cop{};
                        cop.engine_group = ::ge::kScalGroupTpc;
                        cop.wait_before  = wait_mme ? ::ge::ChainBarrierMode::kWaitMme : ::ge::ChainBarrierMode::kNone;
                        cop.signal_after = true;
                        cop.tpc          = std::move(tp);
                        std::vector<::ge::ChainOpSpec> one{std::move(cop)};
                        ::ge::ChainBuildOptions opts{};
                        opts.in_chain_sob_reset           = true;
                        opts.enable_qman_delta_compaction = false;
                        opts.enable_qman_compaction       = true;
                        const bool comb_ok = dev.has_async_chain()
                                                 ? dev.launch_temp_chain_async(one, opts, e, 5000.0)
                                                 : dev.launch_temp_chain_sync(one, opts, e, 5000.0);
                        if (!comb_ok) return false;
                        if (lm->kick_split_ffn_fn && !lm->kick_split_ffn_fn(rec.layer_idx, e)) {
                            return false;
                        }
                        return true;
                    };
            } else {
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
            const auto lmask = cmp->layer_mask;
            const bool use_sh_ov = (active_smp != nullptr && active_smp->overlap_active);
            const dw::SharedMidFusedPlanIndex* ov_smp = active_smp;
            auto orig_skip  = bufs.op_hooks.skip;
            auto orig_sync  = bufs.op_hooks.sync_after;
            auto orig_after = bufs.op_hooks.after;
            bufs.op_hooks.skip = [orig_skip, lmask](const banz::OpDispatchRecord& rec) -> bool {
                if (orig_skip && orig_skip(rec)) return true;
                if (rec.layer_idx >= 0 && static_cast<size_t>(rec.layer_idx) < lmask.size() &&
                    lmask[static_cast<size_t>(rec.layer_idx)] != 0u) {
                    return dw::CompactMoeCache::is_routed_skip_op(rec.op_name);
                }
                return false;
            };
            bufs.op_hooks.sync_after = [orig_sync, lmask, use_sh_ov, ov_smp](const banz::OpDispatchRecord& rec) -> bool {
                if (orig_sync && orig_sync(rec)) return true;
                if (rec.layer_idx >= 0 && static_cast<size_t>(rec.layer_idx) < lmask.size() &&
                    lmask[static_cast<size_t>(rec.layer_idx)] != 0u && rec.op_name == "moe_route") {
                    if (use_sh_ov && static_cast<size_t>(rec.layer_idx) < ov_smp->overlap_layer_mask.size() &&
                        ov_smp->overlap_layer_mask[static_cast<size_t>(rec.layer_idx)] != 0u) {
                        return false; // Plan A: non-blocking async_after launches shared_expert before wait_compute_cg!
                    }
                    return true;
                }
                return false;
            };
            if (use_sh_ov) {
                auto orig_async = bufs.op_hooks.async_after;
                bufs.op_hooks.async_after = [orig_async, lmask, ov_smp](const banz::OpDispatchRecord& rec) -> bool {
                    if (orig_async && orig_async(rec)) return true;
                    return rec.layer_idx >= 0 && static_cast<size_t>(rec.layer_idx) < lmask.size() &&
                           lmask[static_cast<size_t>(rec.layer_idx)] != 0u &&
                           static_cast<size_t>(rec.layer_idx) < ov_smp->overlap_layer_mask.size() &&
                           ov_smp->overlap_layer_mask[static_cast<size_t>(rec.layer_idx)] != 0u &&
                           rec.op_name == "moe_route";
                };
            }
            bufs.op_hooks.after = [&r, &d, &active_compact_moe, cmp, lmask, active_rows, use_sh_ov, ov_smp, orig_after](
                                      const banz::OpDispatchRecord& rec, std::string* e) -> bool {
                if (rec.layer_idx >= 0 && static_cast<size_t>(rec.layer_idx) < lmask.size() &&
                    lmask[static_cast<size_t>(rec.layer_idx)] != 0u && rec.op_name == "moe_route") {
                    if (use_sh_ov && static_cast<size_t>(rec.layer_idx) < ov_smp->overlap_layer_mask.size() &&
                        ov_smp->overlap_layer_mask[static_cast<size_t>(rec.layer_idx)] != 0u) {
                        auto& dev = r.card.dev();
                        const uint64_t route_cg_tgt = dev.compute_cg_target();
                        // Enqueue cached shared_expert chain (route_cg_tgt + 1) BEFORE waiting on moe_route!
                        if (!r.shared_mid_fused.launch_layer_shared_async(dev, *ov_smp, rec.layer_idx, e)) {
                            return false;
                        }
                        // Unblock the instant moe_route finishes while shared_expert executes on device!
                        if (!dev.wait_compute_cg(route_cg_tgt, 10000.0, e)) {
                            return false;
                        }
                    }
                    return active_compact_moe.run_layer(r.card.dev(), d, *cmp, rec.layer_idx, r.rank, r.cfg->world,
                                                        active_rows, e);
                }
                if (orig_after && !orig_after(rec, e)) return false;
                return true;
            };
            } // end else (standard chunk-major CompactMoE)
        }
    }
    // Fail-closed fallback: if CompactMoE claimed `rows` but declined this plan, allow VMOE if eligible.
    if (!vmoe_active && !compact_moe_active && compact_claims && moe_accel_graph && dw::vmoe_on() &&
        r.cfg != nullptr && r.card.dev().is_open()) {
        dw::DenseFp8Cache* vmoe_df8 = (dw::dense_fp8_on() && r.dense_fp8.ready) ? &r.dense_fp8 : nullptr;
        if (dw::VmoePlanIndex* vp = active_vmoe.plan_for(
                r.card.dev(), d, arena, bufs, r.cfg->elfs, r.rank, r.cfg->world, vmoe_df8)) {
            active_vmoe.install_hooks(r.card.dev(), bufs, *vp, saved_hooks, wrapped_hooks);
            vmoe_active = true;
        }
    }
    // Overlapped FP32 / prefill-BF16 Direct-RoCE ffn_allreduce: kick moe_y RDMA immediately after
    // moe_combine so NIC transfers overlap with dsv4_shared_up -> moe_shared_act -> dsv4_shared_down
    // on compute0. When BANZ_DSV41_ROCE_KSOB=1 is enabled for small decode buckets, per-op
    // `roce_ksob.supports_op("ffn_allreduce", FP32, x->bytes)` keeps small buckets on in-chain kSob
    // while allowing oversized prefill buckets (>kSob slot limit) and `BANZ_DSV41_PREFILL_AR_BF16=1`
    // to overlap host Direct-RoCE with shared expert compute.
    struct AsyncFfnArState {
        banz::AsyncFp32ArHandle handle{};
        int32_t                 layer_idx = -1;
        uint64_t                fp32_va   = 0ULL;
        uint32_t                hidden    = 0u;
        uint32_t                rows      = 0u;
        bool                    use_bf16  = false;
    };
    AsyncFfnArState async_ar{};
    static const bool async_ffn_ar_enabled = []() noexcept {
        const char* v = std::getenv("BANZ_DSV41_ASYNC_FFN_AR");
        return v == nullptr || v[0] != '0';
    }();
    const bool async_ffn_hook_ok =
        r.roce != nullptr &&
        (prefill_ar_bf16_active ? r.roce->has_deterministic_reduce_hook()
                                : r.roce->has_deterministic_reduce_fp32_hook());
    const bool shared_moved_before_ar =
        (active_smp != nullptr && (active_smp->tp4_active || active_smp->overlap_active));
    if (lm == nullptr && !shared_moved_before_ar && async_ffn_ar_enabled && roce_fp32_on() &&
        r.roce != nullptr && r.cfg != nullptr &&
        r.cfg->world > 1u && r.roce->active_backend() == banz::RoceBackendKind::DirectHblRoce &&
        async_ffn_hook_ok) {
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
        const size_t   fast_ar_floor  = fast_shm_ar_effective_max_bytes(r);
        const size_t   min_bytes      = std::max({async_min_bytes, roce_min_bytes,
                                                  fast_ar_floor > 0u ? (fast_ar_floor + 1u) : 0u});
        const size_t   ksob_min_bytes = effective_ksob_min_bytes(r);
        const uint32_t pf_rows        = d.rows();
        const uint64_t ffn_ar_key =
            static_cast<uint64_t>(reinterpret_cast<uintptr_t>(&d)) ^ arena ^
            static_cast<uint64_t>(fast_ar_floor) ^
            (prefill_ar_bf16_active ? 0x1000000000000000ULL : 0ULL) ^
            (r.roce_ksob.ready() ? 0x2000000000000000ULL : 0ULL);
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
                        const size_t numel = x->bytes / sizeof(float);
                        if (prefill_ar_bf16_active) {
                            if (pf_rows > 0u && (numel % pf_rows) == 0u) {
                                const uint32_t hidden = static_cast<uint32_t>(numel / pf_rows);
                                if (hidden >= 128u && (hidden % 128u) == 0u) {
                                    ap.va[lid]       = arena + x->offset;
                                    ap.count[lid]    = numel;
                                    ap.hidden[lid]   = hidden;
                                    ap.use_bf16[lid] = 1u;
                                    ap.has_any       = true;
                                }
                            }
                        } else {
                            const bool ksob_handles =
                                x->bytes >= ksob_min_bytes &&
                                r.roce_ksob.supports_op("ffn_allreduce", ::ge::kTpcDtFp32, x->bytes);
                            if (!ksob_handles) {
                                ap.va[lid]       = arena + x->offset;
                                ap.count[lid]    = numel;
                                ap.hidden[lid]   = 0u;
                                ap.use_bf16[lid] = 0u;
                                ap.has_any       = true;
                            }
                        }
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
            bufs.op_hooks.after = [&r, orig_after, ap_ptr, ar_ptr, pf_rows, prefill_combine_slot](
                                      const banz::OpDispatchRecord& rec, std::string* e) -> bool {
                if (orig_after && !orig_after(rec, e)) return false;
                if (rec.layer_idx >= 0 && rec.layer_idx < 128 && rec.op_name == "moe_combine") {
                    const size_t lid = static_cast<size_t>(rec.layer_idx);
                    const uint64_t va = ap_ptr->va[lid];
                    if (va != 0ULL) {
                        if (ar_ptr->handle.active) {
                            if (ar_ptr->use_bf16) {
                                r.roce->abort_inflight_bf16_deterministic_rank(ar_ptr->handle);
                            } else {
                                r.roce->abort_inflight_fp32_deterministic_rank(ar_ptr->handle);
                            }
                            if (e) *e = "async ffn_allreduce: overlapping inflight handle";
                            return false;
                        }
                        if (ap_ptr->use_bf16[lid] != 0u) {
                            if (prefill_combine_slot == nullptr) {
                                if (e) *e = "async ffn_allreduce (bf16): missing combine cast kernel";
                                return false;
                            }
                            const size_t   numel      = ap_ptr->count[lid];
                            const uint32_t hidden     = ap_ptr->hidden[lid];
                            const size_t   bf16_bytes = numel * sizeof(uint16_t);
                            if (!r.prefill_ar_bf16.ensure_buffers(r.card, bf16_bytes, pf_rows, e)) {
                                if (r.reduce != nullptr) r.reduce->abort();
                                return false;
                            }
                            if (r.rank == 0u && !r.prefill_ar_bf16.logged_active) {
                                r.prefill_ar_bf16.logged_active = true;
                                std::fprintf(stderr,
                                             "[INFO] dsv41 prefill_ar_bf16: active for ffn_allreduce "
                                             "(rows=%u hidden=%u, %.2f MiB FP32 -> %.2f MiB BF16, async=1, "
                                             "BANZ_DSV41_PREFILL_AR_BF16=1)\n",
                                             pf_rows, hidden,
                                             static_cast<double>(numel * sizeof(float)) / (1024.0 * 1024.0),
                                             static_cast<double>(bf16_bytes) / (1024.0 * 1024.0));
                            }
                            if (!r.prefill_ar_bf16.run_cast(r.card.dev(), *prefill_combine_slot, va, hidden, pf_rows,
                                                            /*to_bf16=*/true, e)) {
                                if (r.reduce != nullptr) r.reduce->abort();
                                return false;
                            }
                            if (r.roce_ksob.has_inflight() && !r.roce_ksob.wait_inflight(kRoceFp32TimeoutMs, e)) {
                                return false;
                            }
                            const uint64_t bf16_va = r.prefill_ar_bf16.bf16_buf.dev_va;
                            ar_ptr->layer_idx = rec.layer_idx;
                            ar_ptr->fp32_va   = va;
                            ar_ptr->hidden    = hidden;
                            ar_ptr->rows      = pf_rows;
                            ar_ptr->use_bf16  = true;
                            return r.roce->kick_allreduce_device_bf16_deterministic_rank(
                                r.rank, bf16_va, bf16_va, numel, kRoceFp32TimeoutMs, &ar_ptr->handle, e);
                        }
                        if (r.roce_ksob.has_inflight() && !r.roce_ksob.wait_inflight(kRoceFp32TimeoutMs, e)) {
                            return false;
                        }
                        ar_ptr->layer_idx = rec.layer_idx;
                        ar_ptr->fp32_va   = va;
                        ar_ptr->hidden    = 0u;
                        ar_ptr->rows      = 0u;
                        ar_ptr->use_bf16  = false;
                        return r.roce->kick_allreduce_device_fp32_deterministic_rank(
                            r.rank, va, va, ap_ptr->count[lid], kRoceFp32TimeoutMs, &ar_ptr->handle, e);
                    }
                }
                return true;
            };
            auto inner_cb = std::move(cb);
            cb = [&r, inner_cb = std::move(inner_cb), ap_ptr, ar_ptr, prefill_combine_slot](
                     const banz::OpDispatchRecord& rec, uint64_t token, std::string* e) mutable -> bool {
                if (ar_ptr->handle.active && rec.op_name == "ffn_allreduce" &&
                    rec.layer_idx == ar_ptr->layer_idx) {
                    const size_t lid = static_cast<size_t>(rec.layer_idx);
                    if (ar_ptr->use_bf16) {
                        const uint64_t bf16_va = r.prefill_ar_bf16.bf16_buf.dev_va;
                        if (ap_ptr->va[lid] == ar_ptr->fp32_va &&
                            bf16_va == ar_ptr->handle.src_va &&
                            ap_ptr->count[lid] == ar_ptr->handle.count &&
                            prefill_combine_slot != nullptr) {
                            if (!r.roce->finish_allreduce_device_bf16_deterministic_rank(ar_ptr->handle, e)) {
                                return false;
                            }
                            if (!r.prefill_ar_bf16.run_cast(r.card.dev(), *prefill_combine_slot,
                                                            ar_ptr->fp32_va, ar_ptr->hidden, ar_ptr->rows,
                                                            /*to_bf16=*/false, e)) {
                                if (r.reduce != nullptr) r.reduce->abort();
                                return false;
                            }
                            return true;
                        }
                        r.roce->abort_inflight_bf16_deterministic_rank(ar_ptr->handle);
                        if (e) *e = "async ffn_allreduce (bf16): VA/count mismatch at finish";
                        return false;
                    }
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
    // Overlapped in-chain HW kSob RoCEv2 ffn_allreduce (`BANZ_DSV41_ROCE_KSOB_SPLIT_FFN`):
    //   - `0`: disabled everywhere
    //   - unset or `1` (default): enabled only when `vmoe_active` (e.g. `b=1..24`, where `moe_combine` is
    //     skipped and overlapping NIC RDMA with `dsv4_shared_up/act/down` cuts -3.1 ms/step on `b=8`,
    //     while larger `!vmoe_active` buckets `b=48/64/96` keep their faster unified chain)
    //   - `2`: forced on all buckets (override)
    // Skipped under `BANZ_STEP_FAMILY_TIMING=1` and `prefill_ar_bf16_active`.
    dw::KsobInflightToken ksob_ffn_tok{};
    dw::DeferredReduceInfo deferred_mixer_ar{};
    dw::DeferredReduceInfo deferred_ffn_ar{};
    bool direct_rx_mixer_ok = false;
    bool direct_rx_ffn_ok   = false;
    if (r.roce_ksob.fused_reduce_enabled() && r.roce_ksob.ready() && roce_fp32_on() &&
        !prefill_ar_bf16_active && !dw::ksob_detail::step_family_timing_on() && !d.traces_batch_diff() &&
        r.cfg != nullptr && r.cfg->world == 4u && r.card.dev().is_open() && bufs.tpc_params_cb) {
        const size_t ksob_min_bytes_rx = effective_ksob_min_bytes(r);
        const auto&  ar_plan           = d.activation_plan();
        const auto&  ops               = d.trace().ops;
        for (size_t oi = 0u; oi + 1u < ops.size(); ++oi) {
            const auto& op   = ops[oi];
            const auto& next = ops[oi + 1u];
            if (!direct_rx_mixer_ok && op.op_name == "mixer_allreduce" &&
                (next.op_name == "mhc_post_mixer_scatter/mhc_ms_post_bf16" ||
                 next.op_name == "mhc_post_attn_scatter/mhc_ms_post_bf16")) {
                const act::PlannedBuffer* x = dw::collective_x(ar_plan, op);
                if (x != nullptr && x->dtype == ge::kTpcDtBf16 && x->bytes >= ksob_min_bytes_rx &&
                    r.roce_ksob.supports_op(op.op_name, x->dtype, x->bytes) &&
                    r.roce_ksob.can_defer_reduce(/*is_fp32=*/false, x->bytes / sizeof(uint16_t), &deferred_mixer_ar)) {
                    direct_rx_mixer_ok = true;
                }
            }
            if (!direct_rx_ffn_ok && op.op_name == "ffn_allreduce" && next.op_name == "moe_combine_shared") {
                const act::PlannedBuffer* x = dw::collective_x(ar_plan, op);
                if (x != nullptr && x->dtype == ge::kTpcDtFp32 && x->bytes >= ksob_min_bytes_rx &&
                    r.roce_ksob.supports_op(op.op_name, x->dtype, x->bytes) &&
                    r.roce_ksob.can_defer_reduce(/*is_fp32=*/true, x->bytes / sizeof(float), &deferred_ffn_ar)) {
                    direct_rx_ffn_ok = true;
                }
            }
            if (direct_rx_mixer_ok && direct_rx_ffn_ok) break;
        }
    }
    const bool ksob_split_ffn_active =
        !shared_moved_before_ar && dw::roce_ksob_split_ffn_active(d.rows(), vmoe_active);
    if (ksob_split_ffn_active && !prefill_ar_bf16_active && !dw::ksob_detail::step_family_timing_on() &&
        r.roce_ksob.ready() && dw::roce_ksob_async_on() && roce_fp32_on() &&
        r.cfg != nullptr && r.cfg->world > 1u) {
        const size_t ksob_min_bytes = effective_ksob_min_bytes(r);
        const uint64_t ksob_split_key =
            static_cast<uint64_t>(reinterpret_cast<uintptr_t>(&d)) ^ arena ^
            static_cast<uint64_t>(ksob_min_bytes) ^
            (vmoe_active ? 0x4000000000000000ULL : 0x8000000000000000ULL);
        auto kit = r.async_ffn_ar_plans.find(ksob_split_key);
        if (kit == r.async_ffn_ar_plans.end()) {
            AsyncFfnArPlan kp{};
            std::array<uint8_t, 128> seen_kick{};
            const auto& plan = d.activation_plan();
            const char* kick_name = vmoe_active ? "moe_route" : "moe_combine";
            for (const banz::OpDispatchRecord& op : d.trace().ops) {
                if (op.layer_idx < 0 || op.layer_idx >= 128) continue;
                const size_t lid = static_cast<size_t>(op.layer_idx);
                if (op.op_name == kick_name) {
                    seen_kick[lid] = 1u;
                } else if (op.op_name == "ffn_allreduce" && seen_kick[lid] != 0u) {
                    const act::PlannedBuffer* x = dw::collective_x(plan, op);
                    if (x != nullptr && (x->dtype == ge::kTpcDtFp32 || x->dtype == ge::kTpcDtBf16) &&
                        x->bytes >= ksob_min_bytes &&
                        r.roce_ksob.supports_op("ffn_allreduce", x->dtype, x->bytes)) {
                        kp.va[lid]       = arena + x->offset;
                        kp.count[lid]    = x->bytes; // store exact byte count for kick_allreduce_async
                        kp.use_bf16[lid] = (x->dtype == ge::kTpcDtBf16) ? 1u : 0u;
                        kp.has_any       = true;
                    }
                }
            }
            kit = r.async_ffn_ar_plans.emplace(ksob_split_key, std::move(kp)).first;
        }
        const AsyncFfnArPlan& kp = kit->second;
        if (kp.has_any) {
            if (!wrapped_hooks) {
                saved_hooks   = bufs.op_hooks;
                wrapped_hooks = true;
            }
            const AsyncFfnArPlan* kp_ptr    = &kp;
            dw::KsobInflightToken* tok_ptr  = &ksob_ffn_tok;
            dw::DeferredReduceInfo* df_ptr  = direct_rx_ffn_ok ? &deferred_ffn_ar : nullptr;
            const char* kick_name           = vmoe_active ? "moe_route" : "moe_combine";
            if (lm != nullptr) {
                // Layer-Major Phase 3 replaces `moe_combine` via `replace_fn`; kick `roce_ksob`
                // split-FFN directly from `lm->kick_split_ffn_fn` so `ffn_allreduce` overlaps behind
                // `dsv4_shared_up/act/down` inside Layer-Major prefill too!
                lm->kick_split_ffn_fn = [&r, kp_ptr, tok_ptr, direct_rx_ffn_ok](int32_t layer_idx,
                                                                                std::string* e) -> bool {
                    if (layer_idx < 0 || layer_idx >= 128) return true;
                    const size_t lid = static_cast<size_t>(layer_idx);
                    const uint64_t va = kp_ptr->va[lid];
                    if (va == 0ULL) return true;
                    if (tok_ptr->active) {
                        r.roce_ksob.abort_split_inflight();
                        tok_ptr->reset();
                        if (e) *e = "ksob split ffn_allreduce: overlapping inflight token";
                        return false;
                    }
                    const bool is_f32 = (kp_ptr->use_bf16[lid] == 0u);
                    return r.roce_ksob.kick_allreduce_async_maybe_defer(
                        va, va, kp_ptr->count[lid], is_f32, /*allow_defer=*/(direct_rx_ffn_ok && is_f32),
                        *tok_ptr, e, kRoceFp32TimeoutMs);
                };
            } else {
                auto orig_async                 = bufs.op_hooks.async_after;
                auto orig_after                 = bufs.op_hooks.after;
                bufs.op_hooks.async_after = [orig_async, kp_ptr, kick_name](const banz::OpDispatchRecord& rec) -> bool {
                    if (orig_async && orig_async(rec)) return true;
                    return rec.layer_idx >= 0 && rec.layer_idx < 128 &&
                           rec.op_name == kick_name &&
                           kp_ptr->va[static_cast<size_t>(rec.layer_idx)] != 0ULL;
                };
                bufs.op_hooks.after = [&r, orig_after, kp_ptr, tok_ptr, kick_name, direct_rx_ffn_ok](
                                          const banz::OpDispatchRecord& rec, std::string* e) -> bool {
                    if (orig_after && !orig_after(rec, e)) return false;
                    if (rec.layer_idx >= 0 && rec.layer_idx < 128 && rec.op_name == kick_name) {
                        const size_t lid = static_cast<size_t>(rec.layer_idx);
                        const uint64_t va = kp_ptr->va[lid];
                        if (va != 0ULL) {
                            if (tok_ptr->active) {
                                r.roce_ksob.abort_split_inflight();
                                tok_ptr->reset();
                                if (e) *e = "ksob split ffn_allreduce: overlapping inflight token";
                                return false;
                            }
                            const bool is_f32 = (kp_ptr->use_bf16[lid] == 0u);
                            return r.roce_ksob.kick_allreduce_async_maybe_defer(
                                va, va, kp_ptr->count[lid], is_f32, /*allow_defer=*/(direct_rx_ffn_ok && is_f32),
                                *tok_ptr, e, kRoceFp32TimeoutMs);
                        }
                    }
                    return true;
                };
            }
            auto inner_cb = std::move(cb);
            cb = [&r, inner_cb = std::move(inner_cb), kp_ptr, tok_ptr, df_ptr](
                     const banz::OpDispatchRecord& rec, uint64_t token, std::string* e) mutable -> bool {
                if (tok_ptr->active && rec.op_name == "ffn_allreduce" &&
                    rec.layer_idx >= 0 && rec.layer_idx < 128 &&
                    kp_ptr->va[static_cast<size_t>(rec.layer_idx)] != 0ULL) {
                    const bool ok = r.roce_ksob.finish_allreduce_async_maybe_defer(*tok_ptr, df_ptr, e, kRoceFp32TimeoutMs);
                    tok_ptr->reset();
                    return ok;
                }
                return inner_cb(rec, token, e);
            };
        }
    }
    // W19B: Direct-RX Fused RoCE AllReduce wrapper + O(1) cached consumer hooks.
    if (direct_rx_mixer_ok || direct_rx_ffn_ok) {
        if (!wrapped_hooks) {
            saved_hooks   = bufs.op_hooks;
            wrapped_hooks = true;
        }
        const act::ActivationPlan* rx_plan_ptr = &d.activation_plan();
        const size_t               rx_min_b    = effective_ksob_min_bytes(r);
        dw::DeferredReduceInfo*    dm_ptr      = &deferred_mixer_ar;
        dw::DeferredReduceInfo*    df_ptr      = &deferred_ffn_ar;
        const dw::KsobInflightToken* ffn_tok_p = &ksob_ffn_tok;
        auto inner_rx_cb = std::move(cb);
        cb = [&r, rx_plan_ptr, arena, rx_min_b, direct_rx_mixer_ok, direct_rx_ffn_ok, dm_ptr, df_ptr, ffn_tok_p,
              inner_rx_cb = std::move(inner_rx_cb)](const banz::OpDispatchRecord& rec, uint64_t token,
                                                    std::string* e) mutable -> bool {
            if (direct_rx_mixer_ok && rec.op_name == "mixer_allreduce") {
                const act::PlannedBuffer* x = dw::collective_x(*rx_plan_ptr, rec);
                if (x != nullptr && x->dtype == ge::kTpcDtBf16 && x->bytes >= rx_min_b &&
                    r.roce_ksob.supports_op(rec.op_name, x->dtype, x->bytes)) {
                    const uint64_t va = arena + x->offset;
                    dm_ptr->reset();
                    return r.roce_ksob.allreduce_bf16_maybe_defer(va, va, x->bytes / sizeof(uint16_t),
                                                                  kRoceFp32TimeoutMs, dm_ptr, e);
                }
            }
            if (direct_rx_ffn_ok && rec.op_name == "ffn_allreduce" && !ffn_tok_p->active && !df_ptr->active) {
                const act::PlannedBuffer* x = dw::collective_x(*rx_plan_ptr, rec);
                if (x != nullptr && x->dtype == ge::kTpcDtFp32 && x->bytes >= rx_min_b &&
                    r.roce_ksob.supports_op(rec.op_name, x->dtype, x->bytes)) {
                    const uint64_t va = arena + x->offset;
                    df_ptr->reset();
                    return r.roce_ksob.allreduce_fp32_maybe_defer(va, va, x->bytes / sizeof(float),
                                                                  kRoceFp32TimeoutMs, df_ptr, e);
                }
            }
            return inner_rx_cb(rec, token, e);
        };
        const uint64_t rx_plan_key = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(&d)) ^ arena;
        const auto*    rx_tpc_cb   = &bufs.tpc_params_cb;
        const auto*    rx_reg_ptr  = &d.registry();
        auto           orig_ep     = std::move(bufs.op_hooks.expand_pred);
        auto           orig_rp     = std::move(bufs.op_hooks.replace_pred);
        auto           orig_rap    = std::move(bufs.op_hooks.replace_async_pred);
        auto           orig_rf     = std::move(bufs.op_hooks.replace_fn);
        auto           is_rx_mixer_op = [](std::string_view name) noexcept -> bool {
            return name == "mhc_post_mixer_scatter/mhc_ms_post_bf16" ||
                   name == "mhc_post_attn_scatter/mhc_ms_post_bf16";
        };
        auto           is_rx_cons  = [direct_rx_mixer_ok, direct_rx_ffn_ok, is_rx_mixer_op](const banz::OpDispatchRecord& rec) -> bool {
            if (rec.op_kind != banz::StepOpKind::TPC) return false;
            if (direct_rx_mixer_ok && is_rx_mixer_op(rec.op_name)) return true;
            if (direct_rx_ffn_ok && rec.op_name == "moe_combine_shared") return true;
            return false;
        };
        if (orig_ep) {
            bufs.op_hooks.expand_pred = [orig_ep = std::move(orig_ep), is_rx_cons](const banz::OpDispatchRecord& rec) -> bool {
                if (is_rx_cons(rec)) return false;
                return orig_ep(rec);
            };
        }
        bufs.op_hooks.replace_pred = [orig_rp, is_rx_cons](const banz::OpDispatchRecord& rec) -> bool {
            if (is_rx_cons(rec)) return true;
            return orig_rp ? orig_rp(rec) : false;
        };
        bufs.op_hooks.replace_async_pred = [orig_rap, orig_rp, is_rx_cons](const banz::OpDispatchRecord& rec) -> bool {
            if (is_rx_cons(rec)) return true;
            if (orig_rp && orig_rp(rec)) return orig_rap ? orig_rap(rec) : false;
            return false;
        };
        const bool     rx_sh_tp4_active = (active_smp != nullptr && active_smp->tp4_active);
        const uint64_t rx_tp4_comb_va   = r.shared_mid_fused.combine_tp4_va;
        const uint64_t rx_tp4_comb_hash = r.shared_mid_fused.combine_tp4_hash;
        const bool     rx_tp4_comb_svlm = r.shared_mid_fused.combine_tp4_small_vlm;
        bufs.op_hooks.replace_fn = [&r, rx_plan_key, rx_tpc_cb, rx_reg_ptr, dm_ptr, df_ptr, active_sq_plan,
                                    rx_sh_tp4_active, rx_tp4_comb_va, rx_tp4_comb_hash, rx_tp4_comb_svlm,
                                    is_rx_cons, is_rx_mixer_op,
                                    orig_rp = std::move(orig_rp), orig_rf = std::move(orig_rf)](
                                       const banz::OpDispatchRecord& rec, std::string* e) -> bool {
            if (!is_rx_cons(rec)) {
                return (orig_rp && orig_rf) ? orig_rf(rec, e) : false;
            }
            auto& dev = r.card.dev();
            const uint64_t cur_epoch = dev.kernel_epoch();
            if (r.direct_rx_cache.kernel_epoch != cur_epoch) {
                r.direct_rx_cache.clear(dev);
                r.direct_rx_cache.kernel_epoch = cur_epoch;
            }
            const bool is_mixer = is_rx_mixer_op(rec.op_name);
            dw::DeferredReduceInfo info{};
            if (is_mixer) {
                info = *dm_ptr;
                dm_ptr->reset();
            } else {
                info = *df_ptr;
                df_ptr->reset();
            }
            const auto* super_post =
                is_mixer ? r.hc_mixes_mme.super_post_entry_for_post_op(rec.dispatch_idx) : nullptr;
            const uint64_t fused_ms_va =
                (is_mixer && super_post == nullptr) ? r.hc_mixes_mme.ms_out_va_for_post_op(rec.dispatch_idx) : 0ULL;
            const dw::DenseFp8Cache::ShdownCombineInfo* shc =
                (!is_mixer && !rx_sh_tp4_active && active_sq_plan != nullptr)
                    ? active_sq_plan->find_shdown_combine(rec)
                    : nullptr;
            const uint64_t bank_tag = info.active ? static_cast<uint64_t>(info.bank) : 0xFFULL;
            const uint64_t ckey = rx_plan_key ^
                                  (static_cast<uint64_t>(static_cast<uint32_t>(rec.layer_idx + 16)) << 16u) ^
                                  bank_tag ^ (is_mixer ? 0x1111000000000000ULL : 0x2222000000000000ULL) ^
                                  (fused_ms_va != 0ULL ? 0x0100ULL : 0ULL) ^
                                  (super_post != nullptr ? 0x0200ULL : 0ULL) ^
                                  (info.is_bf16 ? 0x0400ULL : 0ULL) ^
                                  ((!is_mixer && rx_sh_tp4_active) ? 0x0800ULL : 0ULL) ^
                                  ((shc != nullptr && shc->shared_va_override != 0ULL) ? 0x1000ULL : 0ULL) ^
                                  (shc != nullptr ? 0x4000000000000000ULL : 0ULL);
            auto it = r.direct_rx_cache.chains.find(ckey);
            if (it == r.direct_rx_cache.chains.end()) {
                const ::ge::TpcKernelSlot* kslot = rx_reg_ptr->find(rec.tpc_kernel_name);
                if (kslot == nullptr || !kslot->loaded || kslot->hbm_va == 0ULL) {
                    if (e != nullptr) *e = "direct_rx: missing loaded kernel slot for " + rec.tpc_kernel_name;
                    return false;
                }
                ::ge::TpcLaunchParams tp{};
                if (super_post != nullptr) {
                    tp = super_post->tpc;
                } else {
                    tp.kernel_text_hbm_va = kslot->hbm_va;
                    tp.small_vlm          = kslot->image.small_vlm;
                    tp.code_hash          = (kslot->code_hash != 0ULL) ? kslot->code_hash : kslot->fnv1a_hash;
                    if (!(*rx_tpc_cb)(rec, tp, e)) return false;
                    if (is_mixer && fused_ms_va != 0ULL && tp.tensors.size() >= 5u && tp.srfs.size() >= 2u) {
                        tp.tensors.resize(5u);
                        tp.tensors.push_back(::ge::make_tpc_tensor_2d(fused_ms_va, ::ge::kTpcDtFp32, rec.rows, 1u));
                        tp.srfs[0]      = (tp.srfs[0] & ~0x0Fu) | 3u;
                        tp.srfs[1]      = 0u;
                        tp.grid_size[0] = 1u;
                        tp.grid_size[1] = rec.rows;
                        tp.grid_size[2] = 1u;
                        tp.box_size[0]  = 1u;
                        tp.box_size[1]  = std::max(1u, (rec.rows + 23u) / 24u);
                        tp.box_size[2]  = 1u;
                    }
                }
                if (info.active && info.world == 4u) {
                    if (super_post != nullptr) {
                        dw::HcMixesMmeCache::patch_super_post_direct_rx(tp, info.rank_va);
                    } else if (is_mixer && tp.tensors.size() >= 5u && tp.srfs.size() >= 1u) {
                        const int32_t base_mode = static_cast<int32_t>(tp.srfs[0]) & 0x0F;
                        auto set_va = [](::ge::BlockTpcTensor& t, uint64_t va) {
                            t.base_addr_low  = static_cast<uint32_t>(va & 0xFFFFFFFFULL);
                            t.base_addr_high = static_cast<uint32_t>(va >> 32u);
                        };
                        const ::ge::BlockTpcTensor t_hsub = tp.tensors[1];
                        set_va(tp.tensors[1], info.rank_va[0]);
                        if (tp.tensors.size() == 5u) {
                            ::ge::BlockTpcTensor dummy_ms = tp.tensors[3];
                            dummy_ms.dim_0_size           = 1u;
                            dummy_ms.dim_1_size           = 1u;
                            set_va(dummy_ms, info.rank_va[0]);
                            tp.tensors.push_back(dummy_ms);
                        }
                        tp.tensors.resize(6u);
                        for (uint32_t ri = 1u; ri < 4u; ++ri) {
                            ::ge::BlockTpcTensor rx = t_hsub;
                            set_va(rx, info.rank_va[ri]);
                            tp.tensors.push_back(rx);
                        }
                        tp.srfs[0] = static_cast<uint32_t>(base_mode | (3 << 4));
                    } else if (!is_mixer && tp.tensors.size() >= 6u && tp.srfs.size() >= 1u) {
                        auto set_va = [](::ge::BlockTpcTensor& t, uint64_t va) {
                            t.base_addr_low  = static_cast<uint32_t>(va & 0xFFFFFFFFULL);
                            t.base_addr_high = static_cast<uint32_t>(va >> 32u);
                        };
                        ::ge::BlockTpcTensor t_y = info.is_bf16
                            ? ::ge::make_tpc_tensor_2d(info.rank_va[0], ::ge::kTpcDtBf16,
                                                       tp.tensors[3].dim_0_size, tp.tensors[3].dim_1_size, false)
                            : tp.tensors[3];
                        set_va(t_y, info.rank_va[0]);
                        tp.tensors[3] = t_y;
                        tp.tensors.resize(6u);
                        for (uint32_t ri = 1u; ri < 4u; ++ri) {
                            ::ge::BlockTpcTensor rx = t_y;
                            set_va(rx, info.rank_va[ri]);
                            tp.tensors.push_back(rx);
                        }
                        tp.srfs[0] = static_cast<uint32_t>((static_cast<int32_t>(tp.srfs[0]) & 0x0F) | 16 |
                                                           (info.is_bf16 ? 64 : 0));
                    }
                }
                if (!is_mixer && rx_sh_tp4_active && rx_tp4_comb_va != 0ULL) {
                    dw::SharedMidFusedCache::patch_moe_combine_shared_tp4_post(
                        tp, rx_tp4_comb_va, rx_tp4_comb_hash, rx_tp4_comb_svlm);
                } else if (shc != nullptr) {
                    dw::DenseFp8Cache::SkipQuantPlan::patch_moe_combine_rescale(tp, *shc);
                }
                ::ge::ChainOpSpec cop{};
                cop.engine_group = ::ge::kScalGroupTpc;
                cop.wait_before  = ::ge::ChainBarrierMode::kNone;
                cop.signal_after = true;
                cop.tpc          = std::move(tp);
                ::ge::ChainBuildOptions copts{};
                copts.in_chain_sob_reset           = true;
                copts.enable_qman_delta_compaction = false;
                copts.enable_qman_compaction       = true;
                ::ge::PreparedChain ch{};
                if (!dev.prepare_chain({std::move(cop)}, ch, copts, e)) return false;
                it = r.direct_rx_cache.chains.emplace(ckey, std::move(ch)).first;
            }
            return dev.launch_chain_async(it->second, e);
        };
    }
    if (r.deferred_l1_hook || r.deferred_l14_hook) {
        if (!wrapped_hooks) {
            saved_hooks   = bufs.op_hooks;
            wrapped_hooks = true;
        }
        auto orig_async = bufs.op_hooks.async_after;
        auto orig_after = bufs.op_hooks.after;
        auto l1_fn      = std::move(r.deferred_l1_hook);
        auto l14_fn     = std::move(r.deferred_l14_hook);
        r.deferred_l1_hook  = nullptr;
        r.deferred_l14_hook = nullptr;
        const bool has_l1   = static_cast<bool>(l1_fn);
        const bool has_l14  = static_cast<bool>(l14_fn);
        // L1.eg_rows and L14.eg_rows are independent StepIn buffers unread before L1/L14; H2D needs no compute drain.
        bufs.op_hooks.async_after = [orig_async, has_l1, has_l14](const banz::OpDispatchRecord& rec) -> bool {
            if (orig_async && orig_async(rec)) return true;
            if (has_l1 && rec.layer_idx == 0 && rec.op_name == "ffn_allreduce") return true;
            if (has_l14 && rec.layer_idx == 13 && rec.op_name == "ffn_allreduce") return true;
            return false;
        };
        bufs.op_hooks.after = [orig_after, arena, l1_fn = std::move(l1_fn), l14_fn = std::move(l14_fn)](
                                  const banz::OpDispatchRecord& rec, std::string* e) -> bool {
            if (orig_after && !orig_after(rec, e)) return false;
            if (l1_fn && rec.layer_idx == 0 && rec.op_name == "ffn_allreduce") {
                return l1_fn(arena, e);
            }
            if (l14_fn && rec.layer_idx == 13 && rec.op_name == "ffn_allreduce") {
                return l14_fn(arena, e);
            }
            return true;
        };
    }
    // Decoupled logical RoPE positions for branched `MTP_TREE=1` verify steps:
    // keeps `step.positions` at physical KV write slot `P + j` (for `kv_write`, `csa_pool`, `idx_*`,
    // and `seq_meta`) while redirecting every RoPE kernel (`rope_tail_bf16` and `banz_dsv4_kv_prep_fused_bf16`,
    // including fused `dense_fp8` / `kv_prep_fused` expansions) to read `r.rope_pos_buf` (`P + nd.depth`).
    // Zero overhead when `rope_positions == nullptr` (all linear steps).
    if (rope_positions != nullptr && !rope_positions->empty() && r.card.dev().is_open() && !r.card.dev().poisoned()) {
        const act::PlannedBuffer* pos_pb = d.activation_plan().find("step.positions");
        if (pos_pb != nullptr && rope_positions->size() * sizeof(int32_t) == pos_pb->bytes) {
            auto& dev = r.card.dev();
            const uint32_t nrows = static_cast<uint32_t>(rope_positions->size());
            if (!r.rope_pos_buf.valid() || r.rope_pos_cap_rows < nrows) {
                if (r.rope_pos_buf.valid()) {
                    dev.free_hbm(r.rope_pos_buf);
                    r.rope_pos_buf      = {};
                    r.rope_pos_cap_rows = 0u;
                }
                const uint64_t alloc_b = std::max<uint64_t>((uint64_t(nrows) * 4ULL + 4095ULL) & ~4095ULL, 4096ULL);
                r.rope_pos_buf = dev.alloc_hbm(alloc_b, &err);
                if (!r.rope_pos_buf.valid()) {
                    if (err.empty()) err = "rope_positions: HBM alloc failed";
                    if (wrapped_hooks) bufs.op_hooks = std::move(saved_hooks);
                    return false;
                }
                r.rope_pos_cap_rows = static_cast<uint32_t>(alloc_b / sizeof(int32_t));
            }
            if (!r.card.put(r.rope_pos_buf.dev_va, rope_positions->data(),
                            rope_positions->size() * sizeof(int32_t), err)) {
                if (wrapped_hooks) bufs.op_hooks = std::move(saved_hooks);
                return false;
            }
            const uint64_t step_pos_va = arena + pos_pb->offset;
            const uint64_t rope_pos_va = r.rope_pos_buf.dev_va;
            const auto*    rope_slot   = d.registry().find("rope_tail_bf16");
            const auto*    kvp_slot    = d.registry().find("banz_dsv4_kv_prep_fused_bf16");
            const uint64_t rope_kva    = (rope_slot != nullptr && rope_slot->loaded) ? rope_slot->hbm_va : 0ULL;
            const uint64_t kvp_kva     = (kvp_slot != nullptr && kvp_slot->loaded) ? kvp_slot->hbm_va : 0ULL;
            if (rope_kva != 0ULL || kvp_kva != 0ULL) {
                if (!wrapped_hooks) {
                    saved_hooks   = bufs.op_hooks;
                    wrapped_hooks = true;
                }
                auto patch_rope_tp = [step_pos_va, rope_pos_va, rope_kva, kvp_kva](::ge::TpcLaunchParams& tp) -> bool {
                    auto get_va = [](const ::ge::BlockTpcTensor& t) noexcept -> uint64_t {
                        return uint64_t(t.base_addr_low) | (uint64_t(t.base_addr_high) << 32u);
                    };
                    auto set_va = [](::ge::BlockTpcTensor& t, uint64_t va) noexcept {
                        t.base_addr_low  = static_cast<uint32_t>(va & 0xFFFFFFFFULL);
                        t.base_addr_high = static_cast<uint32_t>(va >> 32u);
                    };
                    if (rope_kva != 0ULL && tp.kernel_text_hbm_va == rope_kva && tp.tensors.size() >= 2u &&
                        get_va(tp.tensors[1]) == step_pos_va) {
                        set_va(tp.tensors[1], rope_pos_va);
                        return true;
                    }
                    if (kvp_kva != 0ULL && tp.kernel_text_hbm_va == kvp_kva && tp.tensors.size() >= 3u &&
                        get_va(tp.tensors[2]) == step_pos_va) {
                        set_va(tp.tensors[2], rope_pos_va);
                        return true;
                    }
                    return false;
                };
                auto is_plain_rope = [](const banz::OpDispatchRecord& rec) noexcept -> bool {
                    return rec.op_kind == banz::StepOpKind::TPC && rec.tpc_kernel_name == "rope_tail_bf16";
                };
                if (dev.has_qman_chain_sync() && bufs.tpc_params_cb) {
                    auto        orig_ep     = std::move(bufs.op_hooks.expand_pred);
                    auto        orig_ef     = std::move(bufs.op_hooks.expand_fn);
                    const auto* tpc_cb_ptr  = &bufs.tpc_params_cb;
                    const auto* reg_ptr     = &d.registry();
                    bufs.op_hooks.expand_pred = [orig_ep, is_plain_rope](const banz::OpDispatchRecord& rec) -> bool {
                        return (orig_ep && orig_ep(rec)) || is_plain_rope(rec);
                    };
                    bufs.op_hooks.expand_fn = [orig_ep, orig_ef, tpc_cb_ptr, reg_ptr, rope_pos_va,
                                               patch_rope_tp, is_plain_rope](
                                                  const banz::OpDispatchRecord& sop,
                                                  uint8_t prev_group,
                                                  std::vector<::ge::MmeDescriptorTemplate>& owned_tmpls,
                                                  std::vector<::ge::ChainOpSpec>& chain_ops,
                                                  uint64_t& seg_sig,
                                                  uint8_t& out_last_group,
                                                  std::string* e) -> bool {
                        if (orig_ep && orig_ef && orig_ep(sop)) {
                            const size_t pre = chain_ops.size();
                            if (!orig_ef(sop, prev_group, owned_tmpls, chain_ops, seg_sig, out_last_group, e)) {
                                return false;
                            }
                            bool patched = false;
                            for (size_t k = pre; k < chain_ops.size(); ++k) {
                                if (chain_ops[k].engine_group == ::ge::kScalGroupTpc &&
                                    patch_rope_tp(chain_ops[k].tpc)) {
                                    patched = true;
                                }
                            }
                            if (patched) {
                                seg_sig = (seg_sig ^ rope_pos_va ^ 0x524F5045504F5331ULL) * 1099511628211ULL;
                            }
                            return true;
                        }
                        if (is_plain_rope(sop)) {
                            const ::ge::TpcKernelSlot* ks = reg_ptr->find(sop.tpc_kernel_name);
                            if (ks == nullptr || !ks->loaded || ks->hbm_va == 0ULL) {
                                if (e != nullptr) *e = "rope_positions: missing loaded slot for " + sop.tpc_kernel_name;
                                return false;
                            }
                            ::ge::TpcLaunchParams tp{};
                            tp.kernel_text_hbm_va = ks->hbm_va;
                            tp.small_vlm          = ks->image.small_vlm;
                            tp.code_hash          = (ks->code_hash != 0ULL) ? ks->code_hash : ks->fnv1a_hash;
                            if (!(*tpc_cb_ptr)(sop, tp, e)) return false;
                            (void)patch_rope_tp(tp);
                            ::ge::ChainOpSpec cop{};
                            cop.engine_group = ::ge::kScalGroupTpc;
                            cop.wait_before  = (prev_group == ::ge::kScalGroupMme)
                                                   ? ::ge::ChainBarrierMode::kWaitMme
                                                   : (prev_group == ::ge::kScalGroupTpc)
                                                         ? ::ge::ChainBarrierMode::kWaitTpc
                                                         : (prev_group != 0xFFu)
                                                               ? ::ge::ChainBarrierMode::kWaitAll
                                                               : ::ge::ChainBarrierMode::kNone;
                            cop.signal_after = true;
                            cop.tpc          = std::move(tp);
                            chain_ops.push_back(std::move(cop));
                            out_last_group = ::ge::kScalGroupTpc;
                            seg_sig = (seg_sig ^ rope_pos_va ^ static_cast<uint64_t>(sop.dispatch_idx) ^
                                       0x524F5045504F5332ULL) *
                                      1099511628211ULL;
                            return true;
                        }
                        if (e != nullptr) *e = "rope_positions: unexpected op in expand_fn: " + sop.op_name;
                        return false;
                    };
                } else if (bufs.tpc_params_cb) {
                    auto        orig_rp    = std::move(bufs.op_hooks.replace_pred);
                    auto        orig_rf    = std::move(bufs.op_hooks.replace_fn);
                    const auto* tpc_cb_ptr = &bufs.tpc_params_cb;
                    const auto* reg_ptr    = &d.registry();
                    bufs.op_hooks.replace_pred = [orig_rp, is_plain_rope](const banz::OpDispatchRecord& rec) -> bool {
                        return (orig_rp && orig_rp(rec)) || is_plain_rope(rec);
                    };
                    bufs.op_hooks.replace_fn = [&dev, orig_rp, orig_rf, tpc_cb_ptr, reg_ptr,
                                                patch_rope_tp, is_plain_rope](
                                                   const banz::OpDispatchRecord& rec, std::string* e) -> bool {
                        if (orig_rp && orig_rf && orig_rp(rec)) return orig_rf(rec, e);
                        if (is_plain_rope(rec)) {
                            const ::ge::TpcKernelSlot* ks = reg_ptr->find(rec.tpc_kernel_name);
                            if (ks == nullptr || !ks->loaded || ks->hbm_va == 0ULL) {
                                if (e != nullptr) *e = "rope_positions: missing loaded slot for " + rec.tpc_kernel_name;
                                return false;
                            }
                            ::ge::TpcLaunchParams tp{};
                            tp.kernel_text_hbm_va = ks->hbm_va;
                            tp.small_vlm          = ks->image.small_vlm;
                            tp.code_hash          = (ks->code_hash != 0ULL) ? ks->code_hash : ks->fnv1a_hash;
                            if (!(*tpc_cb_ptr)(rec, tp, e)) return false;
                            (void)patch_rope_tp(tp);
                            return dev.launch_tpc_sync(tp, nullptr, e);
                        }
                        return false;
                    };
                }
            }
        }
    }
    if (vision_embeds != nullptr && !vision_embeds->empty() && r.card.dev().is_open() && bufs.tpc_params_cb) {
        const act::PlannedBuffer* step_hc_pb = d.activation_plan().find("step.hc");
        if (step_hc_pb != nullptr) {
            if (!wrapped_hooks) {
                saved_hooks   = bufs.op_hooks;
                wrapped_hooks = true;
            }
            const uint64_t step_hc_va = arena + step_hc_pb->offset;
            const uint32_t vis_hidden = d.graph().spec().hidden_size;
            const uint32_t vis_hc     = d.graph().spec().residual.hc_mult;
            auto           orig_rp    = std::move(bufs.op_hooks.replace_pred);
            auto           orig_rf    = std::move(bufs.op_hooks.replace_fn);
            const auto*    tpc_cb_ptr = &bufs.tpc_params_cb;
            const auto*    reg_ptr    = &d.registry();
            auto           is_last_emb = [](const banz::OpDispatchRecord& rec) -> bool {
                return rec.layer_idx == -1 && rec.op_kind == banz::StepOpKind::TPC &&
                       rec.op_name == "embedding_lookup/hc3";
            };
            bufs.op_hooks.replace_pred = [orig_rp, is_last_emb](const banz::OpDispatchRecord& rec) -> bool {
                return (orig_rp && orig_rp(rec)) || is_last_emb(rec);
            };
            bufs.op_hooks.replace_fn = [&r, orig_rp, orig_rf, tpc_cb_ptr, reg_ptr, is_last_emb,
                                        vision_embeds, step_hc_va, vis_hidden, vis_hc](
                                           const banz::OpDispatchRecord& rec, std::string* e) -> bool {
                if (orig_rp && orig_rf && orig_rp(rec)) return orig_rf(rec, e);
                if (is_last_emb(rec)) {
                    const ::ge::TpcKernelSlot* ks = reg_ptr->find(rec.tpc_kernel_name);
                    if (ks == nullptr || !ks->loaded || ks->hbm_va == 0ULL) {
                        if (e != nullptr) *e = "vision splice: missing loaded slot for " + rec.tpc_kernel_name;
                        return false;
                    }
                    ::ge::TpcLaunchParams tp{};
                    tp.kernel_text_hbm_va = ks->hbm_va;
                    tp.small_vlm          = ks->image.small_vlm;
                    tp.code_hash          = (ks->code_hash != 0ULL) ? ks->code_hash : ks->fnv1a_hash;
                    if (!(*tpc_cb_ptr)(rec, tp, e)) return false;
                    if (!r.card.dev().launch_tpc_sync(tp, nullptr, e)) return false;
                    std::vector<std::vector<uint16_t>> payloads;
                    std::vector<ct::Card::PutSlice>    slices;
                    payloads.reserve(vision_embeds->size());
                    slices.reserve(vision_embeds->size());
                    const uint64_t row_bytes = uint64_t(vis_hc) * vis_hidden * sizeof(uint16_t);
                    for (const auto& [row_j, ptr] : *vision_embeds) {
                        if (ptr == nullptr) continue;
                        payloads.push_back(banz::dsv41::vision_cpu::hc_payload(ptr, 1u, vis_hidden, vis_hc));
                        const auto& p = payloads.back();
                        slices.push_back(ct::Card::PutSlice{step_hc_va + uint64_t(row_j) * row_bytes,
                                                            p.data(), p.size() * sizeof(uint16_t), 0ULL});
                    }
                    std::string verr;
                    if (!slices.empty() && !r.card.put_batch(slices, verr)) {
                        if (e != nullptr) *e = "vision splice put_batch: " + verr;
                        return false;
                    }
                    return true;
                }
                return false;
            };
        }
    }
    bufs.collective_cb          = std::move(cb);
    if (r.roce_ksob.ready()) r.roce_ksob.reset_step_fused_stats();
    d.executor().set_card(&r.card.dev());
    banz::LiveStepStatus st;
    if (lm == nullptr) {
        d.executor().execute_live_step_status(d.request(), bufs, &st);
    } else {
        // Layer-Major Multi-Chunk Prefill Loop:
        //   1. Prologue (descending c = C-1..0 so c=0 stays hot in arena)
        //   2. Per layer li = 0..N-1:
        //        Phase 1 (ascending c = 0..C-1 for bit-exact KV & Engram causality)
        //        Phase 2 (ONE unpack-once multi-chunk CompactMoE across all C chunks!)
        //        Phase 3 (descending c = C-1..0 so c=C-1 starts hot & c=0 ends hot for li+1!)
        //   3. Epilogue (only chunks requesting logits/greedy/topk) + optional MTP tap restore.
        st.ok = true;
        auto& dev = r.card.dev();
        auto& lmc = r.layer_major_prefill;
        const auto& sl = *lm->slices;
        const auto& bl = *lm->layout;
        const uint32_t C = static_cast<uint32_t>(lm->chunks.size());
        auto run_slice = [&](size_t beg, size_t end) -> bool {
            if (beg >= end) return true;
            bufs.op_hooks.op_range_begin = beg;
            bufs.op_hooks.op_range_end   = end;
            banz::LiveStepStatus sub{};
            d.executor().execute_live_step_status(d.request(), bufs, &sub);
            st.sync_flush_count       += sub.sync_flush_count;
            st.async_flush_count      += sub.async_flush_count;
            st.chain_host_spill_count += sub.chain_host_spill_count;
            if (!sub.ok) {
                st.ok    = false;
                st.error = sub.error;
                return false;
            }
            return true;
        };
        auto d2h_chunk_topk = [&](uint32_t c, const dw::LayerMajorLayerBufs& lb, std::string* e) -> bool {
            const uint32_t act = lm->chunks[c].active_rows;
            const size_t n_tk_c = size_t(act) * size_t(lmc.top_k);
            if (n_tk_c == 0u) return true;
            const size_t ids_b = n_tk_c * sizeof(int32_t);
            const size_t w_b   = n_tk_c * sizeof(float);
            const size_t w_off = (ids_b + 63u) & ~size_t(63u);
            const size_t tk_off = size_t(c) * size_t(lmc.chunk_rows) * size_t(lmc.top_k);
            if (dev.scratch_host_ptr() == nullptr || dev.scratch_dev_va() == 0ULL ||
                w_off + w_b > dev.scratch_bytes()) {
                if (e) *e = "layer_major: scratch too small for topk D2H";
                return false;
            }
            uint64_t tgt = 0u;
            if (!dev.submit_pdma_async(::ge::kPdmaDev2Host, dev.scratch_dev_va(), arena + lb.topk_ids_off, ids_b,
                                       &tgt, e) ||
                !dev.submit_pdma_async(::ge::kPdmaDev2Host, dev.scratch_dev_va() + w_off, arena + lb.topk_w_off, w_b,
                                       &tgt, e) ||
                !dev.wait_pdma_cg(::ge::kPdmaDev2Host, tgt, 5000.0, e)) {
                return false;
            }
            __atomic_thread_fence(__ATOMIC_ACQUIRE);
            const auto* sb = static_cast<const uint8_t*>(dev.scratch_host_ptr());
            std::memcpy(lmc.host_topk_ids.data() + tk_off, sb, ids_b);
            std::memcpy(lmc.host_topk_w.data() + tk_off, sb + w_off, w_b);
            return true;
        };

        const auto lm_t0 = std::chrono::steady_clock::now();
        double ms_p1 = 0.0, ms_p2 = 0.0, ms_p3 = 0.0, ms_copy = 0.0;
        uint64_t total_act_e = 0ULL, total_p2_calls = 0ULL;
        auto dt_ms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };

        // 1. Prologue (descending c = C-1..0 so c=0 remains hot in arena + step.hc).
        int32_t arena_hc_chunk = -1;
        std::string lerr;
        for (uint32_t rev = 0u; rev < C && st.ok; ++rev) {
            const uint32_t c = C - 1u - rev;
            lm->cur_c = c;
            if (!lm->upload_prologue_fn(c, &lerr)) {
                st.ok = false; st.error = lerr; break;
            }
            if (!run_slice(sl.prologue_begin, sl.prologue_end)) break;
            if (c > 0u) {
                const auto tc0 = std::chrono::steady_clock::now();
                const std::vector<dw::LayerMajorCopyJob> jobs{{lmc.park_hc_va[c], arena + bl.step_hc_off, bl.hc_bytes}};
                if (!lmc.copy_hbm_batch(dev, jobs, /*async_launch=*/false, &lerr)) {
                    st.ok = false; st.error = lerr; break;
                }
                ms_copy += dt_ms(tc0, std::chrono::steady_clock::now());
            } else {
                arena_hc_chunk = 0;
            }
        }

        // 2. Layers 0..N-1.
        for (size_t li = 0u; li < sl.layers.size() && st.ok; ++li) {
            const auto& lo = sl.layers[li];
            const auto& lb = bl.layers[li];
            int32_t arena_attn_chunk = -1;

            // Phase 1: chunks c = 0..C-1 ascending (bit-exact KV & Engram causality).
            const auto tp1_0 = std::chrono::steady_clock::now();
            for (uint32_t c = 0u; c < C && st.ok; ++c) {
                lm->cur_c = c;
                if (!lm->prepare_phase1_fn(c, lb, mme_attn_all_kv, &lerr)) {
                    st.ok = false; st.error = lerr; break;
                }
                if (arena_hc_chunk != static_cast<int32_t>(c)) {
                    const auto tc0 = std::chrono::steady_clock::now();
                    std::vector<dw::LayerMajorCopyJob> jobs;
                    jobs.reserve(2u);
                    jobs.push_back({arena + lb.prev_hc_off, lmc.park_hc_va[c], bl.hc_bytes});
                    if (li > 0u) {
                        jobs.push_back({arena + lb.prev_ffn_pre_off, lmc.park_ffn_pre_va[c], bl.ffn_pre_bytes});
                    }
                    if (!lmc.copy_hbm_batch(dev, jobs, /*async_launch=*/true, &lerr)) {
                        st.ok = false; st.error = lerr; break;
                    }
                    ms_copy += dt_ms(tc0, std::chrono::steady_clock::now());
                }
                if (!run_slice(lo.begin_op, lo.moe_route_end)) break;
                if (!d2h_chunk_topk(c, lb, &lerr)) {
                    st.ok = false; st.error = lerr; break;
                }
                const auto tc0 = std::chrono::steady_clock::now();
                std::vector<dw::LayerMajorCopyJob> save_jobs;
                save_jobs.reserve(6u);
                const uint64_t ffn_in_dst =
                    lmc.ffn_in_va + uint64_t(c) * uint64_t(lmc.chunk_rows) * uint64_t(lmc.hidden) * 2ULL;
                save_jobs.push_back({ffn_in_dst, arena + lb.ffn_in_q8_off, bl.ffn_in_bytes});
                if (c + 1u < C) {
                    save_jobs.push_back({lmc.park_hc_va[c], arena + lb.attn_hc_off, bl.hc_bytes});
                    save_jobs.push_back({lmc.park_ffn_post_va[c], arena + lb.ffn_post_off, bl.ffn_post_bytes});
                    save_jobs.push_back({lmc.park_ffn_comb_va[c], arena + lb.ffn_comb_off, bl.ffn_comb_bytes});
                    save_jobs.push_back({lmc.park_ffn_pre_va[c], arena + lb.ffn_pre_off, bl.ffn_pre_bytes});
                    save_jobs.push_back({lmc.park_topk_ids_va[c], arena + lb.topk_ids_off, bl.topk_ids_bytes});
                } else {
                    // Save chunk C-1's ffn_pre (32 KiB) so it survives Phase 3 c = C-2..0 for L(li+1) / Epilogue.
                    save_jobs.push_back({lmc.park_ffn_pre_va[c], arena + lb.ffn_pre_off, bl.ffn_pre_bytes});
                }
                if (!lmc.copy_hbm_batch(dev, save_jobs, /*async_launch=*/true, &lerr)) {
                    st.ok = false; st.error = lerr; break;
                }
                ms_copy += dt_ms(tc0, std::chrono::steady_clock::now());
                arena_attn_chunk = static_cast<int32_t>(c);
                arena_hc_chunk   = -1;
            }
            if (!st.ok) break;
            ms_p1 += dt_ms(tp1_0, std::chrono::steady_clock::now());

            // Phase 2 + Phase 3 helper for chunk sub-range `[cbeg, cbeg + ccnt)` (normally `[0, C)` in 1 pass!).
            auto run_p2_p3_subrange = [&](uint32_t cbeg, uint32_t ccnt, bool is_final_sub) -> bool {
                const auto tp2_0 = std::chrono::steady_clock::now();
                uint32_t packed_rows = 0u, act_e = 0u;
                const auto mc_args = lmc.make_mc_moe_args(
                    cbeg, ccnt, lm->chunk_active_rows.data(), &packed_rows, &act_e, /*force_sync_chain=*/false);
                std::string p2_err;
                if (!active_compact_moe.run_layer(dev, d, *active_cmp, lo.layer_idx, r.rank, r.cfg->world,
                                                  mc_args.total_rows, &p2_err, &mc_args)) {
                    lerr = std::move(p2_err);
                    return false;
                }
                total_act_e += act_e;
                ++total_p2_calls;
                ms_p2 += dt_ms(tp2_0, std::chrono::steady_clock::now());

                // Phase 3: chunks descending from `cbeg + ccnt - 1` down to `cbeg`.
                const auto tp3_0 = std::chrono::steady_clock::now();
                for (uint32_t rev = 0u; rev < ccnt; ++rev) {
                    const uint32_t c = cbeg + ccnt - 1u - rev;
                    lm->cur_c                 = c;
                    lm->cur_moe_rout_va       = mc_args.moe_rout_va;
                    lm->cur_packed_rows       = packed_rows;
                    lm->cur_chunk_slot_row_va = lmc.slot_row_va +
                        uint64_t(c) * uint64_t(lmc.chunk_rows) * uint64_t(lmc.top_k) * sizeof(int32_t);

                    if (arena_attn_chunk != static_cast<int32_t>(c)) {
                        const auto tc0 = std::chrono::steady_clock::now();
                        const uint64_t ffn_in_src =
                            lmc.ffn_in_va + uint64_t(c) * uint64_t(lmc.chunk_rows) * uint64_t(lmc.hidden) * 2ULL;
                        const std::vector<dw::LayerMajorCopyJob> rest_jobs{
                            {arena + lb.attn_hc_off, lmc.park_hc_va[c], bl.hc_bytes},
                            {arena + lb.ffn_in_q8_off, ffn_in_src, bl.ffn_in_bytes},
                            {arena + lb.ffn_post_off, lmc.park_ffn_post_va[c], bl.ffn_post_bytes},
                            {arena + lb.ffn_comb_off, lmc.park_ffn_comb_va[c], bl.ffn_comb_bytes},
                            {arena + lb.topk_ids_off, lmc.park_topk_ids_va[c], bl.topk_ids_bytes},
                        };
                        if (!lmc.copy_hbm_batch(dev, rest_jobs, /*async_launch=*/true, &lerr)) {
                            st.ok = false; st.error = lerr; return false;
                        }
                        ms_copy += dt_ms(tc0, std::chrono::steady_clock::now());
                    }
                    if (!run_slice(lo.moe_combine_beg, lo.end_op)) return false;
                    if (r.roce_ksob.ready() && dw::roce_ksob_async_on() && r.roce_ksob.has_inflight()) {
                        if (!r.roce_ksob.wait_inflight(kRoceFp32TimeoutMs, &lerr)) {
                            st.ok = false; st.error = lerr; return false;
                        }
                    }
                    arena_attn_chunk = -1;

                    const auto tc0 = std::chrono::steady_clock::now();
                    std::vector<dw::LayerMajorCopyJob> out_jobs;
                    out_jobs.reserve(2u);
                    if (lm->want_tap && c + 1u == C &&
                        (lo.layer_idx == 36 || lo.layer_idx == 37 || lo.layer_idx == 38)) {
                        const uint64_t tap_dst = lmc.park_tap_hc_va[static_cast<size_t>(lo.layer_idx - 36)];
                        if (tap_dst != 0ULL) out_jobs.push_back({tap_dst, arena + lb.hc_off, bl.hc_bytes});
                    }
                    if (c == 0u && is_final_sub) {
                        // Keep chunk 0's L(li).hc hot in arena for L(li+1) Phase 1, and restore chunk 0's ffn_pre!
                        out_jobs.push_back({arena + lb.ffn_pre_off, lmc.park_ffn_pre_va[0], bl.ffn_pre_bytes});
                        arena_hc_chunk = 0;
                    } else {
                        out_jobs.push_back({lmc.park_hc_va[c], arena + lb.hc_off, bl.hc_bytes});
                    }
                    if (!out_jobs.empty() && !lmc.copy_hbm_batch(dev, out_jobs, /*async_launch=*/true, &lerr)) {
                        st.ok = false; st.error = lerr; return false;
                    }
                    ms_copy += dt_ms(tc0, std::chrono::steady_clock::now());
                }
                ms_p3 += dt_ms(tp3_0, std::chrono::steady_clock::now());
                return true;
            };

            // Try 1 single unpack-once pass over all C chunks; if extreme routing skew exceeds slab cap,
            // fail-closed split into two sub-batches `[C/2, C)` then `[0, C/2)`.
            if (!run_p2_p3_subrange(0u, C, /*is_final_sub=*/true)) {
                if (st.ok && !dev.poisoned() && C >= 2u &&
                    lerr.find("exceeded slab cap") != std::string::npos) {
                    lerr.clear();
                    const uint32_t mid = C / 2u;
                    if (!run_p2_p3_subrange(mid, C - mid, /*is_final_sub=*/false) ||
                        !run_p2_p3_subrange(0u, mid, /*is_final_sub=*/true)) {
                        if (st.ok) { st.ok = false; st.error = lerr; }
                        break;
                    }
                } else {
                    if (st.ok) { st.ok = false; st.error = lerr; }
                    break;
                }
            }
        }

        // 3. Epilogue (only chunks requesting logits/greedy/topk) + optional MTP hidden tap restore.
        if (st.ok) {
            const auto& last_lb = bl.layers.back();
            for (uint32_t c = 0u; c < C && st.ok; ++c) {
                if (!lm->chunks[c].want_logits) continue;
                lm->cur_c = c;
                if (arena_hc_chunk != static_cast<int32_t>(c)) {
                    const std::vector<dw::LayerMajorCopyJob> ep_jobs{
                        {arena + last_lb.hc_off, lmc.park_hc_va[c], bl.hc_bytes},
                        {arena + last_lb.ffn_pre_off, lmc.park_ffn_pre_va[c], bl.ffn_pre_bytes},
                    };
                    if (!lmc.copy_hbm_batch(dev, ep_jobs, /*async_launch=*/true, &lerr)) {
                        st.ok = false; st.error = lerr; break;
                    }
                    arena_hc_chunk = static_cast<int32_t>(c);
                }
                if (!run_slice(sl.epilogue_begin, sl.epilogue_end)) break;
                if (!lm->read_logits_fn(c, &lerr)) {
                    st.ok = false; st.error = lerr; break;
                }
            }
            if (st.ok && lm->want_tap && lm->finish_tap_fn) {
                std::vector<dw::LayerMajorCopyJob> tap_jobs;
                tap_jobs.reserve(3u);
                for (const auto& lb : bl.layers) {
                    if (lb.layer_idx == 36 || lb.layer_idx == 37 || lb.layer_idx == 38) {
                        const uint64_t src = lmc.park_tap_hc_va[static_cast<size_t>(lb.layer_idx - 36)];
                        if (src != 0ULL) tap_jobs.push_back({arena + lb.hc_off, src, bl.hc_bytes});
                    }
                }
                if (!lmc.copy_hbm_batch(dev, tap_jobs, /*async_launch=*/false, &lerr) ||
                    !lm->finish_tap_fn(&lerr)) {
                    st.ok = false; st.error = lerr;
                }
            }
        }
        bufs.op_hooks.op_range_begin = 0u;
        bufs.op_hooks.op_range_end   = 0u;
        if (st.ok && r.rank == 0u && dw::layer_major_prof_on()) {
            const double tot_ms = dt_ms(lm_t0, std::chrono::steady_clock::now());
            std::fprintf(stderr,
                         "[PROF_LM] chunks=%u layers=%zu p2_calls=%llu avg_act_e=%.1f p1=%.1f p2=%.1f p3=%.1f copy=%.1f tot=%.1f ms\n",
                         C, sl.layers.size(), static_cast<unsigned long long>(total_p2_calls),
                         total_p2_calls > 0ULL ? (double(total_act_e) / double(total_p2_calls)) : 0.0,
                         ms_p1, ms_p2, ms_p3, ms_copy, tot_ms);
        }
    }
    d.executor().set_card(nullptr);
    if (st.ok && r.roce_ksob.ready()) r.roce_ksob.log_step_fused_stats_once(d.rows());
    if (mi != nullptr) r.mme_idx.drain_async(r.card.dev());
    if (async_idx.ksob_tok.active) {
        r.roce_ksob.abort_split_inflight();
        async_idx.ksob_tok.reset();
        if (st.ok) {
            st.ok    = false;
            st.error = "ksob split idx_allreduce token was never finished";
        }
    }
    if (ksob_ffn_tok.active) {
        r.roce_ksob.abort_split_inflight();
        ksob_ffn_tok.reset();
        if (st.ok) {
            st.ok    = false;
            st.error = "ksob split ffn_allreduce token was never finished";
        }
    }
    if (r.roce_ksob.ready() && dw::roce_ksob_async_on()) {
        std::string kerr;
        if (!r.roce_ksob.wait_inflight(kRoceFp32TimeoutMs, &kerr) && st.ok) {
            st.ok    = false;
            st.error = "roce_ksob wait_inflight: " + kerr;
        }
    }
    bufs.collective_cb = nullptr;  // the kept buffers hold no step's collective between steps
    if (wrapped_hooks) bufs.op_hooks = std::move(saved_hooks);
    if (!st.ok) {
        if (async_idx.handle.active && r.roce != nullptr) {
            r.roce->abort_inflight_bf16_deterministic_rank(async_idx.handle);
        }
        if (async_ar.handle.active && r.roce != nullptr) {
            if (async_ar.use_bf16) {
                r.roce->abort_inflight_bf16_deterministic_rank(async_ar.handle);
            } else {
                r.roce->abort_inflight_fp32_deterministic_rank(async_ar.handle);
            }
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
        if (async_ar.use_bf16) {
            r.roce->abort_inflight_bf16_deterministic_rank(async_ar.handle);
        } else {
            r.roce->abort_inflight_fp32_deterministic_rank(async_ar.handle);
        }
        r.reduce->abort();
        return (err = "live step: async ffn_allreduce handle was never finished", false);
    }
    return true;
}

// One live step of the rank's one row plan (execute_on).
inline bool execute(Rank& r, const Inputs& in, dw::CollectiveCb cb, std::string& err,
                    const LmHeadHint* lm_hint = nullptr,
                    const std::vector<int32_t>* rope_positions = nullptr,
                    const std::vector<std::pair<uint32_t, const uint16_t*>>* vision_embeds = nullptr) {
    return execute_on(r, r.driver, r.arena, in, std::move(cb), err, lm_hint, rope_positions, false, vision_embeds);
}

// The rank's FP32 logits shard of the last step (vocab ids rank x shard size up).
inline bool read_logits(Rank& r, std::vector<float>& logits, std::string& err) {
    auto& dev = r.card.dev();
    if (const act::PlannedBuffer* buf = r.driver.activation_plan().find("step.logits");
        buf != nullptr && (buf->bytes % 4u) == 0u && r.tap_wb.ensure(dev) && buf->bytes <= r.tap_wb.bytes) {
        if (!dev.memcpy_d2h(r.tap_wb.dev_va, r.arena + buf->offset, buf->bytes, nullptr, &err)) {
            return (err = "step.logits read back: " + err, false);
        }
        logits.resize(static_cast<size_t>(buf->bytes / 4u));
        std::memcpy(logits.data(), r.tap_wb.host, static_cast<size_t>(buf->bytes));
        return true;
    }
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

// Logical RoPE positions of launch `l` (`rope_position >= 0 ? rope_position : position`, `-1` for padding).
// Sets `out_differs = true` iff at least one real row has `rope_position >= 0 && rope_position != position`.
inline std::vector<int32_t> launch_rope_positions(const BatchRow* rows, const Launch& l, bool& out_differs) {
    out_differs = false;
    std::vector<int32_t> p(l.bucket, -1);
    for (size_t j = 0; j < l.at.size() && j < p.size(); ++j) {
        const BatchRow& w  = rows[l.at[j]];
        const int32_t   rp = (w.rope_position >= 0) ? w.rope_position : w.position;
        p[j]               = rp;
        if (rp != w.position) out_differs = true;
    }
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

// W19A: Unified HotExpertFp8Cache provider bridging VmoeCache::HotFp8Bank to CompactMoeCache (0 duplicate HBM).
inline dw::ExternalHotFp8Provider make_vmoe_hot_fp8_provider(dw::VmoeCache& vmoe) noexcept {
    dw::ExternalHotFp8Provider p{};
    p.ctx                 = &vmoe;
    p.is_enabled          = [](const void*) noexcept -> bool { return dw::VmoeCache::hot_bank_feature_enabled(); };
    p.is_active           = [](const void* c) noexcept -> bool { return static_cast<const dw::VmoeCache*>(c)->hot_bank.active(); };
    p.k_per_layer         = [](const void* c) noexcept -> uint32_t { return static_cast<const dw::VmoeCache*>(c)->hot_bank.k_slots; };
    p.ensure_ready        = [](void* c, ::ge::DirectScalCard& dev, dw::RankDriver& d, const banz::LiveStepBuffers& bufs,
                               const std::string& elfs_dir, uint32_t rank, uint32_t world, std::string* err) -> bool {
        return static_cast<dw::VmoeCache*>(c)->ensure_hot_bank_initialized(dev, d, bufs, elfs_dir, rank, world, err);
    };
    p.lookup              = [](const void* c, int32_t lid, uint32_t e, dw::HotFp8ExpertSlot* out) noexcept -> bool {
        if (out == nullptr) return false;
        out->local_e = static_cast<int32_t>(e);
        return static_cast<const dw::VmoeCache*>(c)->hot_bank.lookup_for_compact(lid, e, &out->w1_va, &out->w3_va, &out->w2_va);
    };
    p.layer_view          = [](const void* c, int32_t lid, dw::ExternalHotFp8LayerView* v) noexcept -> bool {
        return v != nullptr && static_cast<const dw::VmoeCache*>(c)->hot_bank.get_layer_view_for_compact(
            lid, &v->slot_of, &v->n_local, &v->k_slots, &v->w_va, &v->slot_bytes, &v->mat_bytes);
    };
    p.record_layer_counts = [](void* c, int32_t lid, const uint32_t* cnt, uint32_t n) noexcept {
        static_cast<dw::VmoeCache*>(c)->hot_bank.record_external_layer_counts(lid, cnt, n);
    };
    p.on_step_complete    = [](void* c) noexcept { static_cast<dw::VmoeCache*>(c)->hot_bank.on_external_step_complete(); };
    p.maybe_adapt         = [](void* c, ::ge::DirectScalCard& dev, uint32_t rank, std::string* err) -> bool {
        return static_cast<dw::VmoeCache*>(c)->maybe_adapt_hot_bank_external(dev, rank, err);
    };
    return p;
}

// Preload all optional accelerator TPC ELFs once per rank BEFORE any `plan_for()` or `prepare_chain()`
// runs so `DirectScalCard::kernel_epoch()` stabilizes permanently at boot and never invalidates cached
// `PreparedChain`s mid-request. Allocates zero `chain_slab` bytes.
inline void prewarm_rank_kernels(Rank& r, uint32_t top_rows) {
    auto& dev = r.card.dev();
    if (!dev.is_open() || r.cfg == nullptr) return;
    std::string ign;
    if (dw::mme_idx_on() && r.cfg->indexer) {
        (void)r.mme_idx.ensure_resources(dev, r.driver, r.cfg->elfs, &ign);
    }
    if (dw::mme_attn_on()) {
        (void)r.mme_attn.ensure_resources(dev, r.driver, r.cfg->elfs, &ign);
    }
    if (dw::kv_prep_fused_on()) {
        (void)r.kv_prep_fused.ensure_kernel(dev, r.driver, r.cfg->elfs, &ign);
    }
    if (dw::shared_mid_fused_on() && dw::dense_fp8_on() && r.dense_fp8.ready) {
        (void)r.shared_mid_fused.init(dev, r.driver, r.cfg->elfs,
                                      std::max(top_rows, dw::kSharedMidPreallocRows), &ign);
    }
    if (dw::compact_moe_mme_on()) {
        (void)r.compact_moe.ensure_gather_kernel(dev, r.driver, r.cfg->elfs, &ign);
        if (dw::fp8_moe_mme_on()) {
            const bool use_fast_lin = dw::a2_sram_unpack_on() && !r.direct_decode_live.vmoe_a2_on;
            const bool use_fast_swz = !use_fast_lin && dw::fast5_swz_on() && !dw::fast5_swz_ep4_only_on() &&
                                      !r.direct_decode_live.vmoe_a2_on;
            r.compact_moe.fp8_scales.prefer_fast_linear_unpack = use_fast_lin;
            r.compact_moe.fp8_scales.prefer_fast_swz_unpack    = use_fast_swz;
            (void)r.compact_moe.fp8_scales.ensure_kernels(dev, r.driver, r.cfg->elfs, &ign);
            if (r.direct_decode_live.vmoe_a2_on && r.direct_decode_live.vmoe_a2_unpack_kern.valid()) {
                r.compact_moe.fp8_scales.unpack_va        = r.direct_decode_live.vmoe_a2_unpack_kern.hbm_va;
                r.compact_moe.fp8_scales.unpack_hash      = r.direct_decode_live.vmoe_a2_unpack_kern.code_hash;
                r.compact_moe.fp8_scales.unpack_small_vlm = r.direct_decode_live.vmoe_a2_unpack_kern.small_vlm;
            }
        }
    }
    if (dw::vmoe_on()) {
        (void)r.vmoe.ensure_kernels(dev, r.driver, r.cfg->elfs, &ign);
        r.compact_moe.hot_fp8_cache.attach_external(make_vmoe_hot_fp8_provider(r.vmoe));
    }
    if (r.mtp != nullptr && mtp_compact_moe_on()) {
        if (dw::compact_moe_mme_on()) {
            (void)r.mtp_compact_moe.ensure_gather_kernel(dev, r.driver, r.cfg->elfs, &ign);
            if (dw::fp8_moe_mme_on()) {
                r.mtp_compact_moe.fp8_scales.prefer_fast_swz_unpack =
                    !dw::a2_sram_unpack_on() && dw::fast5_swz_on() && !dw::fast5_swz_ep4_only_on();
                (void)r.mtp_compact_moe.fp8_scales.ensure_kernels(dev, r.driver, r.cfg->elfs, &ign);
            }
        }
        if (dw::vmoe_on()) {
            (void)r.mtp_vmoe.ensure_kernels(dev, r.driver, r.cfg->elfs, &ign);
            r.mtp_compact_moe.hot_fp8_cache.attach_external(make_vmoe_hot_fp8_provider(r.mtp_vmoe));
        }
    }
}

inline bool ensure_direct_decode_paged_bucket(Rank& r, uint32_t rows, dw::RankDriver& d, uint64_t arena,
                                              std::string* err = nullptr);

// Stage-1 boot prewarm for one planned bucket (`rows`, `d`, `arena`): precompiles CPU-side MME
// descriptor templates (`dense_fp8`, `hc_mixes_mme`, `slim_lm_head_tmpls`) and non-chain plan indices
// (`mme_idx`, `mme_attn`, `kv_prep_fused`). Uses zero `chain_slab` bytes so large prefill buckets
// (`b >= 512`) never evict decode chains while eliminating cold-bucket MME compile stalls.
inline void prewarm_bucket_plans(Rank& r, uint32_t rows, dw::RankDriver& d, uint64_t arena) {
    auto& dev = r.card.dev();
    if (!dev.is_open()) return;
    std::string ign;
    if (dw::dense_fp8_on() && r.dense_fp8.ready) {
        (void)r.dense_fp8.precompile_bucket(rows, ::ge::MmeMemorySpace::HBM, dw::dual_mme_on(), &ign);
    }
    if (dw::hc_mixes_mme_on() && r.hc_mixes_mme.ready && rows >= dw::hc_mixes_mme_min_rows()) {
        (void)r.hc_mixes_mme.precompile_bucket(rows, &ign);
    }
    if (skip_prefill_lm_head_on() && r.slim_lm_head_tmpls.empty()) {
        const auto& trace_ops = d.trace().ops;
        for (size_t i = trace_ops.size(); i-- > 0u;) {
            const auto& op = trace_ops[i];
            if (op.layer_idx == -2 && op.op_name == "lm_head_sram_shortlist" &&
                op.op_kind == banz::StepOpKind::MME && !op.rmw_fused) {
                const ge::MmeShapeKey& s = op.mme_shape;
                if (s.k > 0u && s.n > 0u && s.batch <= 1u && s.trans_a == 0u && s.trans_b == 1u &&
                    s.dtype == ge::MmeDType::BF16 && s.out_dtype == ge::MmeDType::FP32) {
                    for (const uint32_t sr : {1u, 2u, 4u, 8u}) {
                        const SlimLmHeadKey sk{sr, s.k, s.n};
                        if (r.slim_lm_head_tmpls.find(sk) != r.slim_lm_head_tmpls.end()) continue;
                        ::ge::MmeShapeKey key{};
                        key.m         = sr;
                        key.k         = s.k;
                        key.n         = s.n;
                        key.batch     = 1u;
                        key.dtype     = ::ge::MmeDType::BF16;
                        key.out_dtype = ::ge::MmeDType::FP32;
                        key.trans_a   = 0u;
                        key.trans_b   = 1u;
                        ::ge::NativeMmeOptions opts{};
                        opts.mem_a           = ::ge::MmeMemorySpace::HBM;
                        opts.mem_b           = ::ge::MmeMemorySpace::HBM;
                        opts.mem_c           = ::ge::MmeMemorySpace::HBM;
                        opts.enable_sb_reuse = true;
                        auto res = ::ge::compile_gaudi2_mme_descriptor(key, opts);
                        std::string verr;
                        if (res.ok && !res.tmpl.descs.empty() &&
                            ::ge::validate_gaudi2_mme_desc(res.tmpl, &verr, /*single_engine_independent=*/false)) {
                            r.slim_lm_head_tmpls.emplace(sk, std::move(res.tmpl));
                        }
                    }
                }
                break;
            }
        }
    }
    if (r.cfg != nullptr && arena != 0ULL) {
        banz::LiveStepBuffers& bufs = d.step_buffers(arena);
        if (dw::mme_idx_on() && r.cfg->indexer) {
            (void)r.mme_idx.plan_for(dev, d, arena, bufs, r.cfg->elfs, r.rank);
        }
        if (dw::mme_attn_on()) {
            (void)r.mme_attn.plan_for(dev, d, arena, bufs, r.cfg->elfs, r.rank);
        }
        if (dw::kv_prep_fused_on()) {
            (void)r.kv_prep_fused.plan_for(dev, d, arena, bufs, r.cfg->elfs, r.rank);
        }
        if (r.direct_decode_live.ready && r.direct_decode.supports_bucket(rows)) {
            (void)ensure_direct_decode_paged_bucket(r, rows, d, arena, &ign);
        }
    }
}

inline void prewarm_shared_engram(Rank& r, uint32_t top);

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
    if (ok) {
        const auto t_pw = std::chrono::steady_clock::now();
        prewarm_rank_kernels(r, top);
        prewarm_shared_engram(r, top);
        size_t warmed_plans = 1u;
        prewarm_bucket_plans(r, 1u, r.driver, r.arena);
        for (const uint32_t rows : banz::kPaddedRowBuckets) {
            const auto it = r.buckets.find(rows);
            if (it == r.buckets.end() || it->second == nullptr) continue;
            prewarm_bucket_plans(r, rows, it->second->driver, it->second->arena);
            ++warmed_plans;
        }
        if (r.rank == 0u) {
            const double pw_ms =
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_pw).count();
            std::fprintf(stderr,
                         "[INFO] rank 0 prewarm_bucket_plans: %zu buckets (1..%u) templates/plans ready in %.1f ms\n",
                         warmed_plans, top, pw_ms);
        }
    }
    if (!ok) log_error(r, "row bucket plans up to " + std::to_string(top) + " rows", err);
    return ok;
}

// Drops what bucket `b` keeps of every slot whose shared pages moved since it wrote them: the slot's table template,
// and the slot of its launch rows (-2: no slot, so the next launch writes them again).
inline void expire_moved_slots(const Rank& r, BucketPlan& b) {
    const dw::KvPages* kp = r.cfg->kv_pages;
    if (kp == nullptr) return;
    b.slot_epochs.resize(slots_of(r), 0u);
    for (uint32_t s = 0u; s < slots_of(r); ++s) {
        if (b.slot_epochs[s] == kp->epoch(s)) continue;
        b.slot_epochs[s] = kp->epoch(s);
        b.slot_tables_cache.erase(s);
        std::replace(b.table_slots.begin(), b.table_slots.end(), static_cast<int32_t>(s), -2);
    }
}

// The bucket's tables pointed at each launch row's slot (dw::batch_slot_tables; padding rows reach no block), written
// only when the launch's slots change. Tracks dirty row ranges, caches per-slot 1-row templates, and stages directly
// into a persistent map_host() pinned THP buffer when available for zero-copy direct PDMA.
inline bool point_batch_tables(Rank& r, BucketPlan& b, const std::vector<int32_t>& slots, std::string& err) {
    const size_t nrows = slots.size();
    if (nrows == 0u) return (err = "batch tables: empty slot list", false);
    expire_moved_slots(r, b);

    const bool first_init = (b.table_slots.size() != nrows) || b.table_vas.empty();
    if (!first_init) {
        bool all_match = true;
        for (size_t j = 0u; j < nrows; ++j) {
            if (slots[j] >= 0 && b.table_slots[j] != slots[j]) {
                all_match = false;
                break;
            }
        }
        if (all_match) return true;
    }

    int64_t last_sl = -1;
    const std::vector<dw::TableWrite>* last_one = nullptr;
    auto get_slot_tpl = [&](uint32_t sl, const std::vector<dw::TableWrite>*& ptr) -> bool {
        if (static_cast<int64_t>(sl) == last_sl && last_one != nullptr) {
            ptr = last_one;
            return true;
        }
        auto it = b.slot_tables_cache.find(sl);
        if (it == b.slot_tables_cache.end()) {
            std::vector<dw::TableWrite> raw;
            if (!chat_tables(r, b.views, sl, raw, err)) return false;
            it = b.slot_tables_cache.emplace(sl, std::move(raw)).first;
        }
        last_sl  = static_cast<int64_t>(sl);
        last_one = &it->second;
        ptr      = last_one;
        return true;
    };

    if (first_init) {
        const std::vector<dw::TableWrite>* tpl0 = nullptr;
        if (!get_slot_tpl(slots[0] < 0 ? 0u : static_cast<uint32_t>(slots[0]), tpl0)) return false;
        const size_t nt = tpl0->size();
        b.table_vas.resize(nt);
        b.table_per_row.resize(nt);
        b.table_offsets.resize(nt);
        size_t total_bytes = 0u;
        for (size_t t = 0u; t < nt; ++t) {
            b.table_vas[t]     = (*tpl0)[t].va;
            b.table_per_row[t] = (*tpl0)[t].values.size();
            b.table_offsets[t] = total_bytes;
            const size_t tbytes = b.table_per_row[t] * nrows * sizeof(int32_t);
            total_bytes         = (total_bytes + tbytes + 63u) & ~size_t(63u);
        }
#if defined(__linux__)
        if (!b.table_map_failed && b.table_host_ptr == nullptr && total_bytes > 0u && r.card.dev().is_open()) {
            const size_t map_bytes = (total_bytes + 4095u) & ~size_t(4095u);
            void* p = ::mmap(nullptr, map_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
            if (p != MAP_FAILED) {
                (void)::madvise(p, map_bytes, MADV_HUGEPAGE);
                std::memset(p, 0xFF, map_bytes);
                std::string merr;
                const uint64_t dva = r.card.dev().map_host(p, map_bytes, &merr);
                if (dva != 0ULL) {
                    b.table_host_ptr   = p;
                    b.table_dev_va     = dva;
                    b.table_host_bytes = map_bytes;
                } else {
                    ::munmap(p, map_bytes);
                    b.table_map_failed = true;
                }
            } else {
                b.table_map_failed = true;
            }
        }
#endif
        if (b.table_dev_va == 0ULL) {
            b.table_bufs.resize(nt);
            for (size_t t = 0u; t < nt; ++t) {
                b.table_bufs[t].va = b.table_vas[t];
                b.table_bufs[t].values.assign(b.table_per_row[t] * nrows, -1);
            }
        }
    }

    const size_t nt = b.table_vas.size();
    const bool use_pinned = (b.table_host_ptr != nullptr && b.table_dev_va != 0ULL);

    // Collect dirty row runs [rb, re) coalescing small clean gaps (<= 16 rows) to avoid PDMA fragmentation.
    struct RowRun { size_t b = 0u, e = 0u; };
    std::vector<RowRun> runs;
    if (first_init) {
        runs.push_back(RowRun{0u, nrows});
    } else {
        constexpr size_t kGapCoalesce = 16u;
        for (size_t j = 0u; j < nrows; ++j) {
            if (slots[j] >= 0 && b.table_slots[j] != slots[j]) {
                if (!runs.empty() && j <= runs.back().e + kGapCoalesce) {
                    runs.back().e = j + 1u;
                } else {
                    runs.push_back(RowRun{j, j + 1u});
                }
            }
        }
    }

    auto tbl_dst_ptr = [&](size_t t, size_t row) noexcept -> int32_t* {
        if (use_pinned) {
            return reinterpret_cast<int32_t*>(static_cast<uint8_t*>(b.table_host_ptr) + b.table_offsets[t]) +
                   row * b.table_per_row[t];
        }
        return b.table_bufs[t].values.data() + row * b.table_per_row[t];
    };

    std::vector<int32_t> prev_slots = std::move(b.table_slots);
    b.table_slots.clear();  // fail-closed: a partial write leaves no slot pattern that would skip the rewrite

    // Build contiguous dirty sub-runs once and pre-resolve per-slot templates before any PDMA submission.
    struct DirtySubRun {
        size_t                             begin = 0u;
        size_t                             end   = 0u;
        int32_t                            slot  = -1;
        const std::vector<dw::TableWrite>* tpl   = nullptr;
    };
    std::vector<DirtySubRun> sub_runs;
    sub_runs.reserve(runs.size() * 2u);
    for (const RowRun& run : runs) {
        for (size_t j = run.b; j < run.e;) {
            const int32_t sl = slots[j];
            if (sl < 0) {
                size_t sub_e = j + 1u;
                while (sub_e < run.e && slots[sub_e] < 0) ++sub_e;
                if (first_init) sub_runs.push_back(DirtySubRun{j, sub_e, -1, nullptr});
                j = sub_e;
                continue;
            }
            if (!first_init && prev_slots[j] == sl) {
                ++j;
                continue;
            }
            size_t sub_e = j + 1u;
            while (sub_e < run.e && slots[sub_e] == sl && (first_init || prev_slots[sub_e] != sl)) ++sub_e;
            const std::vector<dw::TableWrite>* one = nullptr;
            if (!get_slot_tpl(static_cast<uint32_t>(sl), one)) return false;
            if (one->size() != nt) return (err = "batch tables: slot table count mismatch", false);
            sub_runs.push_back(DirtySubRun{j, sub_e, sl, one});
            if (!first_init) {
                for (size_t k = j; k < sub_e; ++k) prev_slots[k] = sl;
            }
            j = sub_e;
        }
    }

    auto fill_table_rows = [&](size_t t) {
        const size_t per_row = b.table_per_row[t];
        if (per_row == 0u) return;
        const size_t row_bytes = per_row * sizeof(int32_t);
        for (const DirtySubRun& sr : sub_runs) {
            const size_t cnt = sr.end - sr.begin;
            int32_t*     dst = tbl_dst_ptr(t, sr.begin);
            if (sr.tpl == nullptr) {
                std::memset(dst, 0xFF, cnt * row_bytes);
                continue;
            }
            const auto& vals = (*sr.tpl)[t].values;
            // Power-of-2 doubling memcpy keeps large same-slot runs on L1/L2-warm wide ERMS copies.
            std::memcpy(dst, vals.data(), row_bytes);
            size_t copied = 1u;
            while (copied < cnt) {
                const size_t chunk = std::min(copied, cnt - copied);
                std::memcpy(dst + copied * per_row, dst, chunk * row_bytes);
                copied += chunk;
            }
        }
    };

    if (use_pinned) {
        // Table-major pipelined fill + async H2D PDMA: overlaps PCIe transfer of table t with CPU fill of table t+1.
        auto&    dev         = r.card.dev();
        uint64_t last_target = 0ULL;
        bool     pending     = false;
        for (size_t t = 0u; t < nt; ++t) {
            const size_t per_row = b.table_per_row[t];
            if (per_row == 0u) continue;
            fill_table_rows(t);
            for (const RowRun& run : runs) {
                const size_t   rcnt      = run.e - run.b;
                const size_t   bytes     = rcnt * per_row * sizeof(int32_t);
                if (bytes == 0u) continue;
                const uint64_t row_off_b = static_cast<uint64_t>(run.b) * per_row * sizeof(int32_t);
                const uint64_t dst_va    = b.table_vas[t] + row_off_b;
                const uint64_t src_va    = b.table_dev_va + b.table_offsets[t] + row_off_b;
                if (!dev.submit_pdma_async(ge::kPdmaHost2Dev, dst_va, src_va, bytes, &last_target, &err)) {
                    if (pending) {
                        std::string drain_err;
                        (void)dev.wait_pdma_cg(ge::kPdmaHost2Dev, last_target, 5000.0, &drain_err);
                    }
                    return (err = "batch tables: " + err, false);
                }
                pending = true;
            }
        }
        if (pending && !dev.wait_pdma_cg(ge::kPdmaHost2Dev, last_target, 5000.0, &err)) {
            return (err = "batch tables: " + err, false);
        }
    } else {
        for (size_t t = 0u; t < nt; ++t) fill_table_rows(t);
        std::vector<ct::Card::PutSlice> slices;
        slices.reserve(nt * runs.size());
        for (const RowRun& run : runs) {
            const size_t rcnt = run.e - run.b;
            for (size_t t = 0u; t < nt; ++t) {
                const size_t per_row = b.table_per_row[t];
                const size_t bytes   = rcnt * per_row * sizeof(int32_t);
                if (bytes == 0u) continue;
                const uint64_t row_off_b = static_cast<uint64_t>(run.b) * per_row * sizeof(int32_t);
                const uint64_t dst_va    = b.table_vas[t] + row_off_b;
                slices.push_back(ct::Card::PutSlice{dst_va, b.table_bufs[t].values.data() + run.b * per_row,
                                                    bytes, 0ULL});
            }
        }
        if (!r.card.put_batch(slices, err)) return (err = "batch tables: " + err, false);
    }
    if (first_init) {
        b.table_slots = slots;
    } else {
        b.table_slots = std::move(prev_slots);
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
                             bool defer_h2d = false, const std::vector<uint32_t>* tree_metas = nullptr) {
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
                const int32_t  p  = positions[j];
                const int32_t  tm = (tree_metas != nullptr && j < tree_metas->size())
                                        ? static_cast<int32_t>((*tree_metas)[j])
                                        : 0;
                int32_t* sj = sdst + j * 4u;
                if (p < 0) {
                    sj[0] = 0; sj[1] = -1; sj[2] = 0; sj[3] = 0;
                } else if (comp) {
                    const uint32_t groups = uint32_t(p + 1) / kv.read_ratio;
                    sj[0] = static_cast<int32_t>(w + groups);
                    sj[1] = p;
                    sj[2] = tm;
                    sj[3] = static_cast<int32_t>(w + std::min(groups, kTopK));
                } else {
                    sj[0] = static_cast<int32_t>(w);
                    sj[1] = p;
                    sj[2] = tm;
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
        if (tree_metas != nullptr) {
            for (size_t j = 0; j < positions.size() && j < tree_metas->size(); ++j) {
                if (positions[j] >= 0) seq[j * 4u + 2u] = static_cast<int32_t>((*tree_metas)[j]);
            }
        }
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
    // Background next-chunk Engram prefetch & deferred L1/L14 overlap (rank 0 only) on one persistent worker.
    std::mutex                                bg_mu;
    std::condition_variable                   bg_cv;
    std::thread                               bg_th;
    std::function<void()>                     bg_task;
    bool                                      bg_busy          = false;
    bool                                      bg_stop          = false;
    bool                                      bg_started       = false;
    std::vector<int64_t>                      bg_ids;
    std::vector<uint32_t>                     bg_row_slots;
    std::vector<int64_t>                      bg_row_toks;
    uint64_t                                  pf_key           = 0ull;
    uint32_t                                  pf_slot          = 0u;
    size_t                                    pf_bkt           = 0u;
    bool                                      pf_ok            = false;
    bool                                      pf_valid         = false;
    std::string                               pf_err;
    uint64_t                                  l1_key           = 0ull;
    uint64_t                                  l1_gen           = 0ull;
    bool                                      l1_ok            = false;
    bool                                      l1_ready         = true;
    bool                                      l1_deferred      = false;
    std::string                               l1_err;
    uint64_t                                  l14_key          = 0ull;
    uint64_t                                  l14_gen          = 0ull;
    bool                                      l14_ok           = false;
    bool                                      l14_ready        = true;
    bool                                      l14_deferred     = false;
    std::string                               l14_err;
    std::function<void()>                     deferred_pf_starter;

    void start_bg_worker_locked() {
        if (bg_started) return;
        bg_stop = false;
        bg_th = std::thread([this] {
            for (;;) {
                std::function<void()> fn;
                {
                    std::unique_lock<std::mutex> lk(bg_mu);
                    bg_cv.wait(lk, [&] { return bg_stop || bg_task != nullptr; });
                    if (bg_stop && bg_task == nullptr) return;
                    fn      = std::move(bg_task);
                    bg_task = nullptr;
                }
                fn();
                {
                    const std::lock_guard<std::mutex> lk(bg_mu);
                    bg_busy = false;
                }
                bg_cv.notify_all();
            }
        });
        bg_started = true;
    }

    void ensure_bg_worker() {
        const std::lock_guard<std::mutex> lk(bg_mu);
        start_bg_worker_locked();
    }

    void dispatch_bg(std::function<void()> fn) {
        {
            std::unique_lock<std::mutex> lk(bg_mu);
            bg_cv.wait(lk, [&] { return !bg_busy; });
            start_bg_worker_locked();
            bg_task = std::move(fn);
            bg_busy = true;
        }
        bg_cv.notify_one();
    }

    void ensure_dma(uint32_t cap_rows, uint32_t layers, size_t row_bytes) noexcept {
#if defined(__linux__)
        const std::lock_guard<std::mutex> lk(mu);
        if (dma_failed || dma_host_ptr != nullptr || cap_rows == 0u || layers == 0u || row_bytes == 0u) return;
        const size_t max_bkt_bytes = size_t(cap_rows) * row_bytes;
        const size_t lstride       = (max_bkt_bytes + 4095u) & ~size_t(4095u);
        const size_t sstride       = lstride * size_t(layers);
        const size_t total_b       = (2u * sstride + ((2ULL << 20u) - 1u)) & ~((2ULL << 20u) - 1u);
        void* p = ::mmap(nullptr, total_b, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p != MAP_FAILED) {
            (void)::madvise(p, total_b, MADV_HUGEPAGE);
            std::memset(p, 0, total_b);
            dma_host_ptr     = p;
            dma_bytes        = total_b;
            dma_slot_stride  = sstride;
            dma_layer_stride = lstride;
            dma_layers       = layers;
        } else {
            dma_failed = true;
        }
#else
        (void)cap_rows;
        (void)layers;
        (void)row_bytes;
#endif
    }

    void join_eg() {
        std::unique_lock<std::mutex> lk(bg_mu);
        bg_cv.wait(lk, [&] { return !bg_busy; });
    }

    void join_prefetch() {
        join_eg();
        deferred_pf_starter = nullptr;
    }

    void shutdown_bg() {
        std::thread to_join;
        {
            std::unique_lock<std::mutex> lk(bg_mu);
            bg_cv.wait(lk, [&] { return !bg_busy; });
            if (bg_started) {
                bg_stop    = true;
                bg_started = false;
                to_join    = std::move(bg_th);
            }
        }
        if (to_join.joinable()) {
            bg_cv.notify_all();
            to_join.join();
        }
    }

    static void join_for_crew(const void* crew_key) {
        if (crew_key != nullptr) {
            auto sp = for_crew(crew_key);
            sp->join_prefetch();
            sp->shutdown_bg();
        }
    }

    ~SharedEngramState() {
        join_prefetch();
        shutdown_bg();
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

    static uint64_t hash_launch(const BatchRow* rows, const Launch& l, const std::vector<dw::NgramState>& ngram,
                                uint32_t world) noexcept {
        uint64_t h = 14695981039346656037ULL;
        const auto mix = [&](uint64_t v) noexcept { h = (h ^ v) * 1099511628211ULL; };
        mix(l.at.size());
        mix(l.bucket);
        mix(world);
        std::array<uint32_t, 64> seen_slots{};
        size_t seen_cnt = 0u;
        for (size_t j = 0u; j < l.at.size(); ++j) {
            const BatchRow& w = rows[l.at[j]];
            bool found = false;
            for (size_t k = 0u; k < seen_cnt; ++k) {
                if (seen_slots[k] == w.slot_id) { found = true; break; }
            }
            if (!found) {
                if (seen_cnt < seen_slots.size()) seen_slots[seen_cnt++] = w.slot_id;
                mix(0x9E3779B97F4A7C15ULL ^ w.slot_id);
                if (w.slot_id < ngram.size()) {
                    const dw::NgramState& st = ngram[w.slot_id];
                    mix(st.seen);
                    for (size_t r = 0u; r < dw::kEngramMaxNgram; ++r) mix(static_cast<uint64_t>(st.recent[r]));
                }
            }
            mix((static_cast<uint64_t>(w.slot_id) << 32u) ^ static_cast<uint32_t>(w.token));
        }
        return h | 1ull;
    }
};

inline bool has_layer_op(const dw::RankDriver& d, int32_t layer_idx, std::string_view op_name) noexcept {
    for (const banz::OpDispatchRecord& op : d.trace().ops) {
        if (op.layer_idx == layer_idx && op.op_name == op_name) return true;
    }
    return false;
}

inline bool engram_async_h2d_on() noexcept {
    static const bool on = []() noexcept {
        const char* v = std::getenv("BANZ_DSV41_ENGRAM_ASYNC_H2D");
        return v == nullptr || std::strcmp(v, "0") != 0;
    }();
    return on;
}

// Non-blocking kick of an armed L1/L14 Engram H2D onto the independent PDMA H2D stream (`kPdmaHost2Dev`).
// Only submits once the background CPU gather has populated the THP host slot; never drains `compute0`.
inline bool async_engram_try_submit(Rank& r, AsyncEngramH2dSlot& slot, uint64_t arena_va, std::string* err) {
    if (!slot.armed || slot.submitted || slot.completed) return true;
    if (!slot.cpu_ready) {
        if (!slot.st) {
            slot.cpu_ready = true;
        } else {
            bool ready = false;
            bool ok    = false;
            std::string gerr;
            {
                const std::lock_guard<std::mutex> lk(slot.st->mu);
                if (slot.is_l14) {
                    ready = slot.st->l14_ready && slot.st->l14_key == slot.key && slot.st->l14_gen == slot.gen;
                    if (ready) {
                        ok   = slot.st->l14_ok;
                        gerr = slot.st->l14_err;
                    }
                } else {
                    ready = slot.st->l1_ready && slot.st->l1_key == slot.key && slot.st->l1_gen == slot.gen;
                    if (ready) {
                        ok   = slot.st->l1_ok;
                        gerr = slot.st->l1_err;
                    }
                }
            }
            if (!ready) return true;
            if (!ok) {
                if (err != nullptr) {
                    *err = !gerr.empty() ? gerr
                                         : (slot.is_l14 ? "deferred L14.eg_rows failed" : "deferred L1.eg_rows failed");
                }
                return false;
            }
            slot.cpu_ready = true;
            if (slot.rank == 0u && (slot.is_l14 || !slot.has_l14)) {
                slot.st->join_eg();
                if (slot.st->deferred_pf_starter) {
                    auto fn = std::move(slot.st->deferred_pf_starter);
                    slot.st->deferred_pf_starter = nullptr;
                    fn();
                }
            }
        }
    }
    auto& dev = r.card.dev();
    constexpr uint64_t kMaxChunk = 64ULL * 1024ULL * 1024ULL;
    uint64_t off = 0ULL;
    uint64_t tgt = 0ULL;
    while (off < slot.nbytes) {
        const uint64_t chunk = std::min<uint64_t>(kMaxChunk, slot.nbytes - off);
        if (!dev.submit_pdma_async(::ge::kPdmaHost2Dev, arena_va + slot.dst_off + off,
                                   slot.src_va + off, chunk, &tgt, err)) {
            if (off > 0ULL) {
                std::string drain_err;
                (void)dev.wait_pdma_cg(::ge::kPdmaHost2Dev, tgt, 5000.0, &drain_err);
            }
            return false;
        }
        off += chunk;
    }
    slot.pdma_tgt  = tgt;
    slot.submitted = true;
    return true;
}

// Completes an armed L1/L14 Engram H2D right before `engram_wkv` runs on `compute0`:
// waits for CPU gather only if still unfinished, submits async PDMA if not already kicked,
// then waits solely on the `kPdmaHost2Dev` CG target (never drains `compute0`).
inline bool async_engram_finish(Rank& r, AsyncEngramH2dSlot& slot, uint64_t arena_va, std::string* err) {
    if (!slot.armed || slot.completed) {
        slot.reset();
        return true;
    }
    if (!slot.cpu_ready && slot.st) {
        {
            std::unique_lock<std::mutex> lk(slot.st->mu);
            const bool done = slot.st->cv.wait_for(lk, std::chrono::seconds(10), [&] {
                return slot.is_l14
                           ? (slot.st->l14_ready && slot.st->l14_key == slot.key && slot.st->l14_gen == slot.gen)
                           : (slot.st->l1_ready && slot.st->l1_key == slot.key && slot.st->l1_gen == slot.gen);
            });
            if (!done) {
                if (err != nullptr) {
                    *err = slot.is_l14 ? "deferred L14.eg_rows timed out" : "deferred L1.eg_rows timed out";
                }
                return false;
            }
            const bool ok = slot.is_l14 ? slot.st->l14_ok : slot.st->l1_ok;
            if (!ok) {
                if (err != nullptr) {
                    const std::string& gerr = slot.is_l14 ? slot.st->l14_err : slot.st->l1_err;
                    *err = !gerr.empty() ? gerr
                                         : (slot.is_l14 ? "deferred L14.eg_rows failed" : "deferred L1.eg_rows failed");
                }
                return false;
            }
        }
        slot.cpu_ready = true;
        if (slot.rank == 0u && (slot.is_l14 || !slot.has_l14)) {
            slot.st->join_eg();
            if (slot.st->deferred_pf_starter) {
                auto fn = std::move(slot.st->deferred_pf_starter);
                slot.st->deferred_pf_starter = nullptr;
                fn();
            }
        }
    }
    if (!slot.submitted) {
        if (!async_engram_try_submit(r, slot, arena_va, err)) return false;
    }
    if (slot.submitted && !slot.completed) {
        if (!r.card.dev().wait_pdma_cg(::ge::kPdmaHost2Dev, slot.pdma_tgt, 5000.0, err)) {
            return false;
        }
        slot.completed = true;
    }
    slot.reset();
    return true;
}

inline void async_engram_drain_all(Rank& r) noexcept {
    auto drain_one = [&](AsyncEngramH2dSlot& slot) noexcept {
        if (slot.submitted && !slot.completed && r.card.dev().is_open()) {
            std::string ign;
            (void)r.card.dev().wait_pdma_cg(::ge::kPdmaHost2Dev, slot.pdma_tgt, 5000.0, &ign);
        }
        slot.reset();
    };
    drain_one(r.async_eg_l1);
    drain_one(r.async_eg_l14);
}

// Advances per-slot NgramState for every row in `l` in O(1) per contiguous same-slot run, preserving exact token
// validation and bit-identical NgramState (recent[] + seen) without running the 64-bit modulo hash.
inline bool advance_ngram_fast(const dw::EngramTables& t, std::vector<dw::NgramState>& ngram,
                               const BatchRow* rows, const Launch& l, std::string& err) {
    const size_t n = l.at.size();
    const uint32_t max_ng = t.max_ngram;
    const uint32_t keep_back = max_ng > 1u ? (max_ng - 1u) : 0u;
    const size_t vocab_sz = t.token_map.size();
    for (size_t j = 0u; j < n;) {
        const uint32_t sid = rows[l.at[j]].slot_id;
        if (sid >= ngram.size()) {
            return (err = "no n-gram history for slot " + std::to_string(sid), false);
        }
        size_t run_end = j + 1u;
        while (run_end < n && rows[l.at[run_end]].slot_id == sid) ++run_end;
        for (size_t k = j; k < run_end; ++k) {
            const int32_t tok = rows[l.at[k]].token;
            if (tok < 0 || static_cast<size_t>(tok) >= vocab_sz) {
                return (err = "engram hash: token " + std::to_string(tok) + " at " + std::to_string(k - j) +
                              " is outside the tokenizer's " + std::to_string(vocab_sz) + " ids",
                        false);
            }
        }
        dw::NgramState& st = ngram[sid];
        const size_t run_len = run_end - j;
        if (keep_back == 0u) {
            st.seen += run_len;
        } else if (run_len >= keep_back) {
            for (uint32_t b = 0u; b < keep_back; ++b) {
                const int32_t tok = rows[l.at[run_end - 1u - b]].token;
                st.recent[b] = static_cast<int64_t>(t.token_map[static_cast<size_t>(tok)]);
            }
            st.seen += run_len;
        } else {
            for (size_t k = j; k < run_end; ++k) {
                const int64_t c = static_cast<int64_t>(t.token_map[static_cast<size_t>(rows[l.at[k]].token)]);
                for (uint32_t b = keep_back - 1u; b > 0u; --b) st.recent[b] = st.recent[b - 1u];
                st.recent[0] = c;
                ++st.seen;
            }
        }
        j = run_end;
    }
    return true;
}

// Batches contiguous same-slot runs into multi-position dw::engram_hash calls.
inline bool engram_hash_runs(const dw::EngramTables& t, std::unordered_map<uint32_t, dw::NgramState>& states,
                             const uint32_t* slot_ids, const int64_t* tokens, size_t n,
                             int64_t* out_ids, std::string* err) {
    const size_t stride = size_t(t.layers()) * t.cols();
    for (size_t j = 0u; j < n;) {
        const uint32_t sid = slot_ids[j];
        size_t run_end = j + 1u;
        while (run_end < n && slot_ids[run_end] == sid) ++run_end;
        auto it = states.find(sid);
        if (it == states.end()) {
            if (err) *err = "engram hash: missing snapshot for slot " + std::to_string(sid);
            return false;
        }
        if (!dw::engram_hash(t, it->second, tokens + j, nullptr, run_end - j, out_ids + j * stride, err)) {
            return false;
        }
        j = run_end;
    }
    return true;
}

inline uint32_t engram_threads() {
    if (const char* v = std::getenv("BANZ_DSV41_ENGRAM_THREADS")) {
        const unsigned long n = std::strtoul(v, nullptr, 10);
        return n == 0ul ? 1u : uint32_t(std::min<unsigned long>(n, 32ul));
    }
    return 4u;
}

// Pre-allocates the 2-slot ping-pong THP host buffer at full `max_bucket` capacity and maps it into every rank's
// card IOMMU during boot (`plan_buckets`), preventing small warmup buckets from locking `dma_layer_stride` too small
// and eliminating first-chunk page-fault / map_host / thread-pool startup latency.
inline void prewarm_shared_engram(Rank& r, uint32_t top) {
    if (!shared_engram_on() || r.cfg == nullptr || r.cfg->world <= 1u || r.reduce == nullptr ||
        r.cfg->engram == nullptr || r.cfg->engram->tables().layers() == 0u) {
        return;
    }
    const dw::EngramTables& t = r.cfg->engram->tables();
    const uint32_t layers     = t.layers();
    const size_t   row_bytes  = size_t(t.width()) * sizeof(uint16_t);
    const uint32_t cap_rows   =
        std::max<uint32_t>(std::max<uint32_t>(top, r.max_bucket), std::max<uint32_t>(r.chunk, kPrefillChunk));
    r.shared_engram_join_hook = &SharedEngramState::join_for_crew;
    const auto st             = SharedEngramState::for_crew(r.reduce);
    st->ensure_dma(cap_rows, layers, row_bytes);
    if (r.rank == 0u) {
        const uint32_t workers = std::max(engram_threads(), 24u);
        {
            const std::lock_guard<std::mutex> lk(st->mu);
            if (!st->pool || st->pool->workers() != workers) {
                st->pool = std::make_unique<dw::EngramGatherPool>(*r.cfg->engram, workers);
            }
        }
        st->ensure_bg_worker();
    }
    void*  dma_ptr = nullptr;
    size_t dma_b   = 0u;
    {
        const std::lock_guard<std::mutex> lk(st->mu);
        dma_ptr = st->dma_host_ptr;
        dma_b   = st->dma_bytes;
    }
    if (dma_ptr != nullptr && dma_b > 0u && !r.shared_eg_map_fail && r.card.dev().is_open() &&
        (r.shared_eg_host_ptr != dma_ptr || r.shared_eg_bytes != dma_b)) {
        if (r.shared_eg_dev_va != 0ULL) {
            r.card.dev().unmap_host(r.shared_eg_dev_va);
            r.shared_eg_dev_va = 0ULL;
        }
        std::string merr;
        const uint64_t dva = r.card.dev().map_host(dma_ptr, dma_b, &merr);
        if (dva != 0ULL) {
            r.shared_eg_host_ptr = dma_ptr;
            r.shared_eg_dev_va   = dva;
            r.shared_eg_bytes    = dma_b;
        } else {
            r.shared_eg_map_fail = true;
        }
    }
}

inline bool batch_inputs(Rank& r, const BatchRow* rows, const Launch& l, const act::ActivationPlan& plan, Inputs& in,
                         std::string& err, const BatchRow* next_rows = nullptr, const Launch* next_l = nullptr,
                         bool materialize_in_host = false) {
    async_engram_drain_all(r);
    r.step_in_dev_va.clear();
    r.deferred_l1_hook  = nullptr;
    r.deferred_l14_hook = nullptr;
    const size_t        n = l.at.size();
    if (n >= 2u && r.cfg != nullptr && r.cfg->engram != nullptr && r.cfg->engram->tables().layers() > 0u) {
        const uint32_t          hc     = std::max(1u, r.driver.graph().spec().residual.hc_mult);
        const dw::EngramTables& t      = r.cfg->engram->tables();
        const uint32_t          layers = t.layers();
        const size_t            stride = size_t(layers) * t.cols();
        const size_t            width     = t.width();
        const size_t            row_bytes = width * sizeof(uint16_t);
        const size_t            bkt       = l.bucket;
        std::shared_ptr<const SharedEngramRows> gathered_sp;
        std::shared_ptr<SharedEngramState>      st_shared;
        uint64_t                                shared_key    = 0ull;
        uint64_t                                shared_gen    = 0ull;
        bool                                    defer_l1_on   = false;
        bool                                    defer_l14_on  = false;
        const uint8_t*                          dma_slot_host = nullptr;
        uint64_t                                dma_slot_dev  = 0ULL;
        size_t                                  dma_lstride   = 0u;
        bool                                    hashed_local  = false;
        std::unordered_map<uint32_t, dw::NgramState> init_snap;

        const auto& drv_ops = r.driver.trace().ops;
        if (r.engram_ar_trace_data != drv_ops.data() || r.engram_ar_trace_size != drv_ops.size()) {
            r.engram_ar_trace_data = drv_ops.data();
            r.engram_ar_trace_size = drv_ops.size();
            r.engram_has_l0_ar     = has_layer_op(r.driver, 0, "ffn_allreduce");
            r.engram_has_l13_ar    = has_layer_op(r.driver, 13, "ffn_allreduce");
        }
        const bool has_l0_ffn_ar  = r.engram_has_l0_ar;
        const bool has_l13_ffn_ar = r.engram_has_l13_ar;

        if (shared_engram_on() && r.cfg->world > 1u && r.reduce != nullptr && n >= 4u) {
            r.shared_engram_join_hook = &SharedEngramState::join_for_crew;
            const auto st = SharedEngramState::for_crew(r.reduce);
            st_shared = st;
            // Snapshot initial per-slot NgramState (<= max_slots) before fast O(1) advancement.
            for (size_t j = 0u; j < n; ++j) {
                const uint32_t sid = rows[l.at[j]].slot_id;
                if (sid >= r.ngram.size()) {
                    return (err = "no n-gram history for slot " + std::to_string(sid), false);
                }
                if (init_snap.find(sid) == init_snap.end()) init_snap.emplace(sid, r.ngram[sid]);
            }
            const uint64_t key = SharedEngramState::hash_launch(rows, l, r.ngram, r.cfg->world);
            shared_key = key;
            if (!advance_ngram_fast(t, r.ngram, rows, l, err)) return false;

            // For small decode buckets (`bkt < 32`, e.g. b=4/6/8/16), gather L1 eagerly on the 24-thread
            // pool (~50 us) so `L1.eg_rows` rides inside `before_layers_fn`'s single merged `put_batch`
            // with zero L1 `cv.wait_for` or extra `wait_pdma_cg`, while keeping L14 fully async on `bg_th`.
            const size_t min_defer_l1_bkt  = engram_async_h2d_on() ? 32u : 128u;
            const size_t min_defer_l14_bkt = engram_async_h2d_on() ? 4u : 128u;
            const bool can_defer_l1 = !materialize_in_host &&
                                      (layers >= 1u && !t.layer_ids.empty() && t.layer_ids[0] == 1u &&
                                       r.driver.graph().spec().num_hidden_layers >= 2u && bkt >= min_defer_l1_bkt &&
                                       has_l0_ffn_ar);
            const bool can_defer_l14 = !materialize_in_host &&
                                       (layers == 2u && t.layer_ids.size() == 2u && t.layer_ids[1] == 14u &&
                                        r.driver.graph().spec().num_hidden_layers >= 15u && bkt >= min_defer_l14_bkt &&
                                        has_l13_ffn_ar);

            if (r.rank == 0u) {
                const uint32_t cap_rows = std::max<uint32_t>(
                    std::max<uint32_t>(r.max_bucket, r.chunk), std::max<uint32_t>(kPrefillChunk, l.bucket));
                st->ensure_dma(cap_rows, layers, row_bytes);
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
                bool did_defer_l1  = false;
                bool did_defer_l14 = false;
                if (pf_hit) {
                    slot = st->pf_slot;
                    gok  = true;
                } else if (use_dma && can_defer_l1) {
                    slot = (st->active_slot ^ 1u) & 1u;
                    uint8_t* base = static_cast<uint8_t*>(st->dma_host_ptr) + size_t(slot) * st->dma_slot_stride;
                    for (uint32_t li = 0; li < layers; ++li) {
                        out_ptrs[li] = reinterpret_cast<uint16_t*>(base + size_t(li) * st->dma_layer_stride);
                    }
                    const uint32_t workers = std::max(engram_threads(), 24u);
                    if (!st->pool || st->pool->workers() != workers) {
                        st->pool = std::make_unique<dw::EngramGatherPool>(*r.cfg->engram, workers);
                    }
                    did_defer_l1  = true;
                    did_defer_l14 = can_defer_l14;
                    gok           = true;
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
                    std::vector<uint32_t> row_slots(n);
                    std::vector<int64_t>  row_toks(n);
                    for (size_t j = 0u; j < n; ++j) {
                        row_slots[j] = rows[l.at[j]].slot_id;
                        row_toks[j]  = rows[l.at[j]].token;
                    }
                    r.cached_eg_ids.resize(n * stride);
                    auto snap_copy = init_snap;
                    if (!engram_hash_runs(t, snap_copy, row_slots.data(), row_toks.data(), n,
                                          r.cached_eg_ids.data(), &gerr)) {
                        gok = false;
                    } else {
                        hashed_local = true;
                        const uint32_t workers = std::max(engram_threads(), 24u);
                        if (!st->pool || st->pool->workers() != workers) {
                            st->pool = std::make_unique<dw::EngramGatherPool>(*r.cfg->engram, workers);
                        }
                        if (use_dma && can_defer_l14) {
                            gok = st->pool->gather_layer(0u, r.cached_eg_ids.data(), n, r.cfg->world, out_ptrs[0], &gerr);
                            if (gok && n < bkt) {
                                std::memset(reinterpret_cast<uint8_t*>(out_ptrs[0]) + n * row_bytes, 0,
                                            (bkt - n) * row_bytes);
                            }
                            did_defer_l14 = gok;
                        } else {
                            gok = st->pool->gather(r.cached_eg_ids.data(), n, r.cfg->world, out_ptrs.data(), &gerr);
                            if (gok && use_dma && n < bkt) {
                                const size_t copy_b = n * row_bytes;
                                const size_t pad_b  = (bkt - n) * row_bytes;
                                for (uint32_t li = 0; li < layers; ++li) {
                                    std::memset(reinterpret_cast<uint8_t*>(out_ptrs[li]) + copy_b, 0, pad_b);
                                }
                            }
                        }
                    }
                }
                uint64_t launch_gen = 0ull;
                {
                    const std::lock_guard<std::mutex> lk(st->mu);
                    launch_gen       = ++st->gen;
                    st->last_key     = key;
                    st->ok           = gok;
                    st->err          = gerr;
                    st->rows         = (gok && !use_dma) ? buf : nullptr;
                    st->active_slot  = slot;
                    st->dma_ready    = (gok && use_dma);
                    st->l1_key       = key;
                    st->l1_gen       = launch_gen;
                    st->l1_deferred  = did_defer_l1;
                    st->l1_ready     = !did_defer_l1;
                    st->l1_ok        = gok;
                    st->l1_err.clear();
                    st->l14_key      = key;
                    st->l14_gen      = launch_gen;
                    st->l14_deferred = did_defer_l14;
                    st->l14_ready    = !did_defer_l14;
                    st->l14_ok       = gok;
                    st->l14_err.clear();
                }
                r.shared_eg_gen = launch_gen;
                shared_gen      = launch_gen;
                st->cv.notify_all();
                if (!gok) { err = std::move(gerr); return false; }
                defer_l1_on  = did_defer_l1;
                defer_l14_on = did_defer_l14;
                if (did_defer_l1) {
                    st->bg_row_slots.resize(n);
                    st->bg_row_toks.resize(n);
                    for (size_t j = 0u; j < n; ++j) {
                        st->bg_row_slots[j] = rows[l.at[j]].slot_id;
                        st->bg_row_toks[j]  = rows[l.at[j]].token;
                    }
                    uint16_t* const l1_out  = out_ptrs[0];
                    uint16_t* const l14_out = did_defer_l14 ? out_ptrs[1] : nullptr;
                    const uint32_t  world   = r.cfg->world;
                    st->dispatch_bg([st_raw = st.get(), tp = &t, snap = init_snap, n, bkt, stride, row_bytes, world,
                                     l1_out, l14_out, did_defer_l14, key, launch_gen]() mutable {
                        std::string perr;
                        st_raw->bg_ids.resize(n * stride);
                        bool pok = engram_hash_runs(*tp, snap, st_raw->bg_row_slots.data(),
                                                    st_raw->bg_row_toks.data(), n, st_raw->bg_ids.data(), &perr);
                        if (pok) {
                            pok = st_raw->pool->gather_layer(0u, st_raw->bg_ids.data(), n, world, l1_out, &perr);
                            if (pok && n < bkt) {
                                std::memset(reinterpret_cast<uint8_t*>(l1_out) + n * row_bytes, 0,
                                            (bkt - n) * row_bytes);
                            }
                        }
                        {
                            const std::lock_guard<std::mutex> lk(st_raw->mu);
                            st_raw->l1_ok    = pok;
                            st_raw->l1_err   = pok ? std::string{} : perr;
                            st_raw->l1_ready = true;
                            st_raw->l1_key   = key;
                            st_raw->l1_gen   = launch_gen;
                        }
                        st_raw->cv.notify_all();
                        if (did_defer_l14) {
                            bool pok14 = pok;
                            std::string perr14 = pok ? std::string{} : perr;
                            if (pok14) {
                                pok14 = st_raw->pool->gather_layer(1u, st_raw->bg_ids.data(), n, world, l14_out,
                                                                   &perr14);
                                if (pok14 && n < bkt) {
                                    std::memset(reinterpret_cast<uint8_t*>(l14_out) + n * row_bytes, 0,
                                                (bkt - n) * row_bytes);
                                }
                            }
                            {
                                const std::lock_guard<std::mutex> lk(st_raw->mu);
                                st_raw->l14_ok    = pok14;
                                st_raw->l14_err   = std::move(perr14);
                                st_raw->l14_ready = true;
                                st_raw->l14_key   = key;
                                st_raw->l14_gen   = launch_gen;
                            }
                            st_raw->cv.notify_all();
                        }
                    });
                } else if (did_defer_l14) {
                    st->bg_ids = r.cached_eg_ids;
                    uint16_t* const l14_out = out_ptrs[1];
                    const uint32_t  world   = r.cfg->world;
                    st->dispatch_bg([st_raw = st.get(), n, bkt, row_bytes, world, l14_out, key, launch_gen]() mutable {
                        std::string perr;
                        const bool pok =
                            st_raw->pool->gather_layer(1u, st_raw->bg_ids.data(), n, world, l14_out, &perr);
                        if (pok && n < bkt) {
                            std::memset(reinterpret_cast<uint8_t*>(l14_out) + n * row_bytes, 0, (bkt - n) * row_bytes);
                        }
                        {
                            const std::lock_guard<std::mutex> lk(st_raw->mu);
                            st_raw->l14_ok    = pok;
                            st_raw->l14_err   = std::move(perr);
                            st_raw->l14_ready = true;
                            st_raw->l14_key   = key;
                            st_raw->l14_gen   = launch_gen;
                        }
                        st_raw->cv.notify_all();
                    });
                }
                if (use_dma) {
                    dma_slot_host = static_cast<const uint8_t*>(st->dma_host_ptr) + size_t(slot) * st->dma_slot_stride;
                    dma_lstride   = st->dma_layer_stride;
                    // Overlap next prefill chunk's Engram hash + gather into the idle ping-pong slot while silicon runs.
                    const BatchRow* nxt_rows_src = (next_rows != nullptr) ? next_rows : rows;
                    if (next_l != nullptr && next_l->at.size() >= 4u &&
                        size_t(next_l->bucket) * row_bytes <= st->dma_layer_stride) {
                        const size_t next_n   = next_l->at.size();
                        const size_t next_bkt = next_l->bucket;
                        std::unordered_map<uint32_t, dw::NgramState> snap;
                        std::vector<uint32_t> next_slots(next_n);
                        std::vector<int64_t>  next_toks(next_n);
                        bool snap_ok = true;
                        for (size_t j = 0u; j < next_n; ++j) {
                            const BatchRow& nw = nxt_rows_src[next_l->at[j]];
                            if (nw.slot_id >= r.ngram.size() || nw.token < 0 ||
                                static_cast<size_t>(nw.token) >= t.token_map.size()) {
                                snap_ok = false;
                                break;
                            }
                            if (snap.find(nw.slot_id) == snap.end()) snap.emplace(nw.slot_id, r.ngram[nw.slot_id]);
                            next_slots[j] = nw.slot_id;
                            next_toks[j]  = nw.token;
                        }
                        if (snap_ok) {
                            const uint32_t workers = std::max(engram_threads(), 24u);
                            if (!st->pool || st->pool->workers() != workers) {
                                st->pool = std::make_unique<dw::EngramGatherPool>(*r.cfg->engram, workers);
                            }
                            const uint32_t pf_slot = (slot ^ 1u) & 1u;
                            const uint64_t pf_key  = SharedEngramState::hash_launch(nxt_rows_src, *next_l, r.ngram,
                                                                                    r.cfg->world);
                            const uint32_t world   = r.cfg->world;
                            auto start_pf = [st_raw = st.get(), tp = &t, snap = std::move(snap),
                                             next_slots = std::move(next_slots), next_toks = std::move(next_toks),
                                             next_n, next_bkt, layers, stride, row_bytes, pf_slot, pf_key,
                                             world]() mutable {
                                st_raw->pf_key   = pf_key;
                                st_raw->pf_slot  = pf_slot;
                                st_raw->pf_bkt   = next_bkt;
                                st_raw->pf_ok    = false;
                                st_raw->pf_valid = true;
                                st_raw->pf_err.clear();
                                st_raw->dispatch_bg([st_raw, tp, snap = std::move(snap),
                                                     next_slots = std::move(next_slots),
                                                     next_toks = std::move(next_toks), next_n, next_bkt,
                                                     layers, stride, row_bytes, pf_slot, world]() mutable {
                                    std::string perr;
                                    st_raw->bg_ids.resize(next_n * stride);
                                    bool pok = engram_hash_runs(*tp, snap, next_slots.data(), next_toks.data(),
                                                                next_n, st_raw->bg_ids.data(), &perr);
                                    if (pok) {
                                        std::vector<uint16_t*> ptrs(layers);
                                        uint8_t* base = static_cast<uint8_t*>(st_raw->dma_host_ptr) +
                                                        size_t(pf_slot) * st_raw->dma_slot_stride;
                                        for (uint32_t li = 0u; li < layers; ++li) {
                                            ptrs[li] = reinterpret_cast<uint16_t*>(
                                                base + size_t(li) * st_raw->dma_layer_stride);
                                        }
                                        pok = st_raw->pool->gather(st_raw->bg_ids.data(), next_n, world, ptrs.data(),
                                                                   &perr);
                                        if (pok && next_n < next_bkt) {
                                            const size_t copy_b = next_n * row_bytes;
                                            const size_t pad_b  = (next_bkt - next_n) * row_bytes;
                                            for (uint32_t li = 0u; li < layers; ++li) {
                                                std::memset(reinterpret_cast<uint8_t*>(ptrs[li]) + copy_b, 0, pad_b);
                                            }
                                        }
                                    }
                                    st_raw->pf_ok  = pok;
                                    st_raw->pf_err = std::move(perr);
                                });
                            };
                            if (did_defer_l1 || did_defer_l14) {
                                st->deferred_pf_starter = std::move(start_pf);
                            } else {
                                start_pf();
                            }
                        }
                    }
                } else {
                    gathered_sp = std::move(buf);
                }
            } else {
                std::unique_lock<std::mutex> lk(st->mu);
                if (st->cv.wait_for(lk, std::chrono::seconds(10),
                                    [&] { return st->gen != r.shared_eg_gen && st->last_key == key; })) {
                    r.shared_eg_gen = st->gen;
                    shared_gen      = st->gen;
                    if (!st->ok) { err = st->err; return false; }
                    if (st->dma_ready && st->dma_host_ptr != nullptr && st->dma_layers == layers &&
                        bkt * row_bytes <= st->dma_layer_stride) {
                        dma_slot_host =
                            static_cast<const uint8_t*>(st->dma_host_ptr) + size_t(st->active_slot) * st->dma_slot_stride;
                        dma_lstride  = st->dma_layer_stride;
                        defer_l1_on  = st->l1_deferred && st->l1_key == key && st->l1_gen == shared_gen;
                        defer_l14_on = st->l14_deferred && st->l14_key == key && st->l14_gen == shared_gen;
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
            if (!hashed_local) {
                r.cached_eg_ids.resize(n * stride);
                std::vector<uint32_t> row_slots(n);
                std::vector<int64_t>  row_toks(n);
                const bool had_snap = !init_snap.empty();
                for (size_t j = 0u; j < n; ++j) {
                    const BatchRow& w = rows[l.at[j]];
                    if (w.slot_id >= r.ngram.size()) {
                        return (err = "no n-gram history for slot " + std::to_string(w.slot_id), false);
                    }
                    if (!had_snap && init_snap.find(w.slot_id) == init_snap.end()) {
                        init_snap.emplace(w.slot_id, r.ngram[w.slot_id]);
                    }
                    row_slots[j] = w.slot_id;
                    row_toks[j]  = w.token;
                }
                if (!engram_hash_runs(t, init_snap, row_slots.data(), row_toks.data(), n,
                                      r.cached_eg_ids.data(), &err)) {
                    return false;
                }
                if (!had_snap) {
                    for (const auto& [sid, st_val] : init_snap) r.ngram[sid] = st_val;
                }
            }
            auto buf = std::make_shared<SharedEngramRows>(layers, std::vector<uint16_t>(n * width));
            std::vector<uint16_t*> out_ptrs(layers);
            for (uint32_t li = 0; li < layers; ++li) out_ptrs[li] = (*buf)[li].data();
            const uint32_t workers = engram_threads();
            if (workers > 1u) {
                if (!r.engram_pool || r.engram_pool->workers() != workers) {
                    r.engram_pool = std::make_unique<dw::EngramGatherPool>(*r.cfg->engram, workers);
                }
                if (!r.engram_pool->gather(r.cached_eg_ids.data(), n, r.cfg->world, out_ptrs.data(), &err)) return false;
            } else {
                for (uint32_t li = 0; li < layers; ++li) {
                    if (!r.cfg->engram->gather(li, r.cached_eg_ids.data(), n, r.cfg->world, 1u, out_ptrs[li], &err)) {
                        return false;
                    }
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
                direct_ok = direct_ok && make_i32(pb.name, pb.bytes, 0, [](const BatchRow& w) { return w.embed != nullptr ? 1 : 0; });
            } else if (pb.name == "step.eg_keep") {
                direct_ok = direct_ok && make_i32(pb.name, pb.bytes, 0, [](const BatchRow& w) { return w.embed != nullptr ? 0 : 1; });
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
                        if (!materialize_in_host && dma_slot_dev != 0ULL) {
                            const bool async_eg = engram_async_h2d_on() && r.card.dev().is_open();
                            const bool use_l1_async =
                                async_eg && li == 0u && t.layer_ids[0] == 1u &&
                                r.driver.graph().spec().num_hidden_layers >= 2u &&
                                has_l0_ffn_ar &&
                                (defer_l1_on || (st_shared != nullptr && bkt >= 32u));
                            const bool use_l14_async =
                                async_eg && li == 1u && layers == 2u && t.layer_ids[1] == 14u &&
                                r.driver.graph().spec().num_hidden_layers >= 15u &&
                                has_l13_ffn_ar &&
                                (defer_l14_on || st_shared != nullptr);
                            if (use_l1_async) {
                                r.step_in_dev_va[pb.name] = ~0ULL;
                                auto& sl     = r.async_eg_l1;
                                sl.reset();
                                sl.st        = defer_l1_on ? st_shared : nullptr;
                                sl.key       = shared_key;
                                sl.gen       = shared_gen;
                                sl.dst_off   = pb.offset;
                                sl.src_va    = dma_slot_dev;
                                sl.nbytes    = pb.bytes;
                                sl.rank      = r.rank;
                                sl.is_l14    = false;
                                sl.has_l14   = defer_l14_on;
                                sl.armed     = true;
                                sl.cpu_ready = !defer_l1_on;
                                r.deferred_l1_hook = [&r](uint64_t arena_va, std::string* e) -> bool {
                                    return async_engram_finish(r, r.async_eg_l1, arena_va, e);
                                };
                            } else if (use_l14_async) {
                                r.step_in_dev_va[pb.name] = ~0ULL;
                                auto& sl     = r.async_eg_l14;
                                sl.reset();
                                sl.st        = defer_l14_on ? st_shared : nullptr;
                                sl.key       = shared_key;
                                sl.gen       = shared_gen;
                                sl.dst_off   = pb.offset;
                                sl.src_va    = dma_slot_dev + static_cast<uint64_t>(li) * dma_lstride;
                                sl.nbytes    = pb.bytes;
                                sl.rank      = r.rank;
                                sl.is_l14    = true;
                                sl.has_l14   = true;
                                sl.armed     = true;
                                sl.cpu_ready = !defer_l14_on;
                                r.deferred_l14_hook = [&r](uint64_t arena_va, std::string* e) -> bool {
                                    return async_engram_finish(r, r.async_eg_l14, arena_va, e);
                                };
                            } else if (defer_l1_on && li == 0u && st_shared) {
                                r.step_in_dev_va[pb.name] = ~0ULL;
                                const uint64_t src_va  = dma_slot_dev;
                                const uint64_t dst_off = pb.offset;
                                const size_t   nbytes  = pb.bytes;
                                const uint32_t rk      = r.rank;
                                const bool     l14_on  = defer_l14_on;
                                r.deferred_l1_hook = [st_shared, shared_key, shared_gen, dst_off, src_va, nbytes, rk,
                                                      l14_on, &dev = r.card.dev()](uint64_t arena_va,
                                                                                   std::string* e) -> bool {
                                    {
                                        std::unique_lock<std::mutex> lk(st_shared->mu);
                                        if (!st_shared->cv.wait_for(lk, std::chrono::seconds(10), [&] {
                                                return st_shared->l1_ready && st_shared->l1_key == shared_key &&
                                                       st_shared->l1_gen == shared_gen;
                                            })) {
                                            if (e) *e = "deferred L1.eg_rows timed out";
                                            return false;
                                        }
                                        if (!st_shared->l1_ok) {
                                            if (e) *e = st_shared->l1_err.empty() ? "deferred L1.eg_rows failed" : st_shared->l1_err;
                                            return false;
                                        }
                                    }
                                    if (rk == 0u && !l14_on) {
                                        st_shared->join_eg();
                                        if (st_shared->deferred_pf_starter) {
                                            auto fn = std::move(st_shared->deferred_pf_starter);
                                            st_shared->deferred_pf_starter = nullptr;
                                            fn();
                                        }
                                    }
                                    return dev.memcpy_h2d(arena_va + dst_off, src_va, nbytes, nullptr, e);
                                };
                            } else if (defer_l14_on && li == 1u && st_shared) {
                                r.step_in_dev_va[pb.name] = ~0ULL;
                                const uint64_t src_va = dma_slot_dev + static_cast<uint64_t>(li) * dma_lstride;
                                const uint64_t dst_off = pb.offset;
                                const size_t   nbytes  = pb.bytes;
                                const uint32_t rk      = r.rank;
                                r.deferred_l14_hook = [st_shared, shared_key, shared_gen, dst_off, src_va, nbytes, rk,
                                                       &dev = r.card.dev()](uint64_t arena_va, std::string* e) -> bool {
                                    {
                                        std::unique_lock<std::mutex> lk(st_shared->mu);
                                        if (!st_shared->cv.wait_for(lk, std::chrono::seconds(10), [&] {
                                                return st_shared->l14_ready && st_shared->l14_key == shared_key &&
                                                       st_shared->l14_gen == shared_gen;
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
                                        st_shared->join_eg();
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
                            if (defer_l1_on && li == 0u && st_shared) {
                                std::unique_lock<std::mutex> lk(st_shared->mu);
                                if (!st_shared->cv.wait_for(lk, std::chrono::seconds(10), [&] {
                                        return st_shared->l1_ready && st_shared->l1_key == shared_key &&
                                               st_shared->l1_gen == shared_gen;
                                    }) || !st_shared->l1_ok) {
                                    return (err = "deferred L1.eg_rows fallback failed", false);
                                }
                            }
                            if (defer_l14_on && li == 1u && st_shared) {
                                std::unique_lock<std::mutex> lk(st_shared->mu);
                                if (!st_shared->cv.wait_for(lk, std::chrono::seconds(10), [&] {
                                        return st_shared->l14_ready && st_shared->l14_key == shared_key &&
                                               st_shared->l14_gen == shared_gen;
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
    return dw::fast_logits::read_batch_logits_fast(r, b, rows, l, out, err, argmax_out, topk_out);
}

// One row on the rank's one row plan (step_slot, the live step, the tap sink when set, its logits shard when wanted):
// the m = 1 path.
inline bool step_row(Rank& r, const BatchRow& w, std::vector<float>& logits, std::string& err,
                     RankArgmax* argmax_out = nullptr, RankTopkRow* topk_out = nullptr) {
    async_engram_drain_all(r);
    r.step_in_dev_va.clear();
    r.deferred_l1_hook  = nullptr;
    r.deferred_l14_hook = nullptr;
    Inputs in;
    const bool need_read = w.want_logits || (w.want_greedy && argmax_out != nullptr) ||
                           (w.want_topk && topk_out != nullptr);
    const LmHeadHint lm_hint{!need_read && skip_prefill_lm_head_on(), {}};
    std::vector<int32_t> single_rope_pos;
    if (w.rope_position >= 0 && w.rope_position != w.position) {
        single_rope_pos.push_back(w.rope_position);
    }
    std::vector<std::pair<uint32_t, const uint16_t*>> single_vis;
    if (!step_slot(r, w.slot_id, w.position, w.token, in, err)) return false;
    if (w.embed != nullptr) {
        in["step.is_image"] = raw_bytes(std::vector<int32_t>{1});
        in["step.eg_keep"]  = raw_bytes(std::vector<int32_t>{0});
        single_vis.emplace_back(0u, w.embed);
    }
    if (!execute(r, in, collective(r), err, lm_hint.active ? &lm_hint : nullptr,
                 single_rope_pos.empty() ? nullptr : &single_rope_pos,
                 single_vis.empty() ? nullptr : &single_vis)) return false;
    if (r.tap_sink && !r.tap_sink(r.driver, r.arena, {TapRow{0u, w.slot_id, w.position}}, err)) return false;
    if (argmax_out != nullptr) *argmax_out = RankArgmax{};
    if (topk_out != nullptr) *topk_out = RankTopkRow{};
    if (need_read) {
        auto& dev = r.card.dev();
        const act::PlannedBuffer* buf = r.driver.activation_plan().find("step.logits");
        if (!w.want_logits && buf != nullptr && (buf->bytes % 4u) == 0u) {
            const float* row_ptr = nullptr;
            if (r.tap_wb.ensure(dev) && buf->bytes <= r.tap_wb.bytes) {
                if (!dev.memcpy_d2h(r.tap_wb.dev_va, r.arena + buf->offset, buf->bytes, nullptr, &err)) {
                    return (err = "step.logits read back: " + err, false);
                }
                row_ptr = reinterpret_cast<const float*>(r.tap_wb.host);
            } else if (dev.scratch_host_ptr() != nullptr && dev.scratch_dev_va() != 0ULL &&
                       buf->bytes <= dev.scratch_bytes()) {
                if (!dev.memcpy_d2h(dev.scratch_dev_va(), r.arena + buf->offset, buf->bytes, nullptr, &err)) {
                    return (err = "step.logits read back: " + err, false);
                }
                row_ptr = reinterpret_cast<const float*>(dev.scratch_host_ptr());
            }
            if (row_ptr != nullptr) {
                const size_t elems = static_cast<size_t>(buf->bytes / 4u);
                if (w.want_greedy && argmax_out != nullptr) *argmax_out = scan_argmax_shard(row_ptr, elems);
                if (w.want_topk && topk_out != nullptr) *topk_out = scan_topk64_shard(row_ptr, elems);
                logits.clear();
                return true;
            }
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

// ---- Direct-SCAL Decode Boundary Hook Helpers (`BANZ_DSV41_DIRECT_DECODE=1`) ----

inline uint64_t dd_get_tensor_va(const ::ge::BlockTpcTensor& t) noexcept {
    return (static_cast<uint64_t>(t.base_addr_high) << 32u) | static_cast<uint64_t>(t.base_addr_low);
}

inline void dd_set_tensor_va(::ge::BlockTpcTensor& t, uint64_t va) noexcept {
    t.base_addr_low  = static_cast<uint32_t>(va & 0xFFFFFFFFULL);
    t.base_addr_high = static_cast<uint32_t>(va >> 32u);
}

inline ::ge::ChainBarrierMode dd_wait_mode_for(uint8_t prev_group) noexcept {
    if (prev_group == 0xFFu) return ::ge::ChainBarrierMode::kNone;
    if (prev_group == ::ge::kScalGroupTpc) return ::ge::ChainBarrierMode::kWaitTpc;
    if (prev_group == ::ge::kScalGroupMme) return ::ge::ChainBarrierMode::kWaitMme;
    return ::ge::ChainBarrierMode::kWaitAll;
}

inline bool dd_bind_tpc_op(dw::RankDriver& drv, const banz::LiveStepBuffers& bufs,
                           const banz::OpDispatchRecord& rec, ::ge::TpcLaunchParams& out_p,
                           std::string* err = nullptr) {
    if (!bufs.tpc_params_cb) {
        if (err != nullptr) *err = "direct_decode: missing tpc_params_cb for " + rec.op_name;
        return false;
    }
    const ::ge::TpcKernelSlot* slot = drv.registry().find(rec.tpc_kernel_name);
    if (slot == nullptr || !slot->loaded || slot->hbm_va == 0ULL) {
        if (err != nullptr) *err = "direct_decode: kernel not loaded: " + rec.tpc_kernel_name;
        return false;
    }
    out_p                    = {};
    out_p.kernel_text_hbm_va = slot->hbm_va;
    out_p.small_vlm          = slot->image.small_vlm;
    out_p.code_hash          = (slot->code_hash != 0ULL) ? slot->code_hash : slot->fnv1a_hash;
    out_p.grid_size[0]       = rec.tpc_grid_x;
    out_p.box_size[0]        = 1u;
    return bufs.tpc_params_cb(rec, out_p, err);
}

inline uint64_t dd_resolve_mme_weight_va(const banz::LiveStepBuffers& bufs,
                                         const banz::OpDispatchRecord& rec) noexcept {
    if (rec.layer_idx >= 0) {
        const std::string scoped = "L" + std::to_string(rec.layer_idx) + "." + rec.op_name;
        if (const auto it = bufs.op_weight_vas.find(scoped); it != bufs.op_weight_vas.end() && it->second != 0ULL) {
            return it->second;
        }
        if (bufs.weights != nullptr) {
            if (const auto* tv = bufs.weights->find(scoped); tv != nullptr && tv->valid()) {
                return tv->addr;
            }
        }
    }
    if (const auto it = bufs.op_weight_vas.find(rec.op_name); it != bufs.op_weight_vas.end() && it->second != 0ULL) {
        return it->second;
    }
    if (bufs.weights != nullptr) {
        if (const auto* tv = bufs.weights->find(rec.op_name); tv != nullptr && tv->valid()) {
            return tv->addr;
        }
    }
    return 0ULL;
}

inline const ::ge::MmeDescriptorTemplate* dd_get_bf16_mme_tmpl(Rank& r, const ::ge::MmeShapeKey& shape,
                                                               std::string* err = nullptr) {
    uint64_t key = 14695981039346656037ULL;
    auto mix = [&](uint64_t v) noexcept {
        key ^= v;
        key *= 1099511628211ULL;
    };
    mix(shape.m);
    mix(shape.k);
    mix(shape.n);
    mix(shape.batch);
    mix(static_cast<uint64_t>(shape.dtype));
    mix(static_cast<uint64_t>(shape.out_dtype));
    mix((static_cast<uint64_t>(shape.trans_a) << 8u) | static_cast<uint64_t>(shape.trans_b));
    auto& cache = r.direct_decode_live.aux_bf16_tmpls;
    if (const auto it = cache.find(key); it != cache.end()) {
        return &it->second;
    }
    ::ge::NativeMmeOptions opts{};
    opts.mem_a           = ::ge::MmeMemorySpace::HBM;
    opts.mem_b           = ::ge::MmeMemorySpace::HBM;
    opts.mem_c           = ::ge::MmeMemorySpace::HBM;
    opts.enable_sb_reuse = true;
    auto res = ::ge::compile_gaudi2_mme_descriptor(shape, opts);
    std::string verr;
    if (!res.ok || res.tmpl.descs.empty() ||
        !::ge::validate_gaudi2_mme_desc(res.tmpl, &verr, /*single_engine_independent=*/false)) {
        if (err != nullptr) {
            *err = "direct_decode: MME compile failed: " + (!res.error.empty() ? res.error : verr);
        }
        return nullptr;
    }
    auto [ins, ok] = cache.emplace(key, std::move(res.tmpl));
    (void)ok;
    return &ins->second;
}

inline void dd_append_tpc_op(std::vector<::ge::ChainOpSpec>& ops, uint8_t& last_group,
                             ::ge::TpcLaunchParams tp) {
    ::ge::ChainOpSpec cop{};
    cop.engine_group = ::ge::kScalGroupTpc;
    cop.wait_before  = dd_wait_mode_for(last_group);
    cop.signal_after = true;
    cop.tpc          = std::move(tp);
    ops.push_back(std::move(cop));
    last_group = ::ge::kScalGroupTpc;
}

inline bool dd_append_bf16_mme_op(Rank& r, const banz::LiveStepBuffers& bufs,
                                  const banz::OpDispatchRecord& rec,
                                  std::vector<::ge::ChainOpSpec>& ops, uint8_t& last_group,
                                  std::string* err = nullptr) {
    if (!bufs.mme_addrs_cb) {
        if (err != nullptr) *err = "direct_decode: missing mme_addrs_cb for " + rec.op_name;
        return false;
    }
    uint64_t a_va = 0ULL;
    uint64_t c_va = 0ULL;
    if (!bufs.mme_addrs_cb(rec, a_va, c_va, err)) return false;
    const uint64_t b_va = dd_resolve_mme_weight_va(bufs, rec);
    if (a_va == 0ULL || b_va == 0ULL || c_va == 0ULL) {
        if (err != nullptr) *err = "direct_decode: zero MME VA for " + rec.op_name;
        return false;
    }
    const ::ge::MmeDescriptorTemplate* tmpl = dd_get_bf16_mme_tmpl(r, rec.mme_shape, err);
    if (tmpl == nullptr) return false;
    ::ge::ChainOpSpec cop{};
    cop.engine_group = ::ge::kScalGroupMme;
    cop.wait_before  = dd_wait_mode_for(last_group);
    cop.signal_after = true;
    cop.mme_tmpl     = tmpl;
    cop.mme_addr_a   = a_va;
    cop.mme_addr_b   = b_va;
    cop.mme_addr_c   = c_va;
    ops.push_back(std::move(cop));
    last_group = ::ge::kScalGroupMme;
    return true;
}

inline bool dd_append_dense_fp8_op(Rank& r, const banz::OpDispatchRecord& rec, uint32_t rows,
                                   uint64_t a_bf16_va, uint64_t c_bf16_va, uint64_t a_f8_va,
                                   uint64_t row_scale_va, ::ge::MmeMemorySpace mem_a,
                                   bool skip_input_quant, std::vector<::ge::ChainOpSpec>& ops,
                                   uint8_t& last_group, std::string* err = nullptr) {
    const dw::DenseFp8Cache::WeightEntry* we = r.dense_fp8.find(rec.layer_idx, rec.op_name);
    if (we == nullptr) {
        if (err != nullptr) *err = "direct_decode: missing dense_fp8 entry for " + rec.op_name;
        return false;
    }
    dw::DenseFp8Cache::DispatchArgs da{};
    da.rows             = (rec.mme_shape.m > 0u) ? rec.mme_shape.m : rows;
    da.a_bf16_va        = a_bf16_va;
    da.c_bf16_va        = c_bf16_va;
    da.a_f8_va          = a_f8_va;
    da.row_scale_va     = row_scale_va;
    da.mem_a            = mem_a;
    da.allow_dual_mme   = dw::dual_mme_on();
    da.skip_input_quant = skip_input_quant;
    da.entry_wait       = dd_wait_mode_for(last_group);
    const size_t before = ops.size();
    if (!r.dense_fp8.append_gemm_ops(*we, da, ops, err)) return false;
    if (ops.size() > before) {
        last_group = ops.back().engine_group;
    }
    return true;
}

inline ::ge::ChainBuildOptions dd_hook_chain_options() noexcept {
    ::ge::ChainBuildOptions copts{};
    copts.in_chain_sob_reset           = true;
    copts.enable_qman_delta_compaction = false;
    copts.enable_qman_compaction       = true;
    return copts;
}

// `BlockTpcTensor` descriptors are compared as raw bytes below, which is exact only without padding.
static_assert(std::has_unique_object_representations_v<::ge::BlockTpcTensor>,
              "BlockTpcTensor must have no padding for byte-wise hook chain matching");

inline bool dd_same_tpc_params(const ::ge::TpcLaunchParams& a, const ::ge::TpcLaunchParams& b) noexcept {
    return a.kernel_text_hbm_va == b.kernel_text_hbm_va && a.code_hash == b.code_hash &&
           a.small_vlm == b.small_vlm && a.wr_rate_limit_rst_token == b.wr_rate_limit_rst_token &&
           a.rd_rate_limit_rst_token == b.rd_rate_limit_rst_token && a.srfs == b.srfs &&
           std::equal(std::begin(a.base_cord), std::end(a.base_cord), std::begin(b.base_cord)) &&
           std::equal(std::begin(a.grid_size), std::end(a.grid_size), std::begin(b.grid_size)) &&
           std::equal(std::begin(a.box_size), std::end(a.box_size), std::begin(b.box_size)) &&
           a.tensors.size() == b.tensors.size() &&
           (a.tensors.empty() ||
            std::memcmp(a.tensors.data(), b.tensors.data(), a.tensors.size() * sizeof(::ge::BlockTpcTensor)) == 0);
}

inline bool dd_same_mme_params(const ::ge::ChainOpSpec& a, const ::ge::ChainOpSpec& b) noexcept {
    auto same_ranges = [](const std::array<::ge::ChainOpSpec::MmeVaRange, 4>& x,
                          const std::array<::ge::ChainOpSpec::MmeVaRange, 4>& y) noexcept {
        return std::equal(x.begin(), x.end(), y.begin(), [](const auto& p, const auto& q) noexcept {
            return p.lo == q.lo && p.hi == q.hi;
        });
    };
    const bool same_tmpl = (a.mme_tmpl == nullptr || b.mme_tmpl == nullptr) ? (a.mme_tmpl == b.mme_tmpl)
                                                                            : (*a.mme_tmpl == *b.mme_tmpl);
    return same_tmpl && a.mme_addr_a == b.mme_addr_a && a.mme_addr_b == b.mme_addr_b &&
           a.mme_addr_c == b.mme_addr_c && a.mme_addr_cout1 == b.mme_addr_cout1 &&
           a.mme_b2b_footprint_valid == b.mme_b2b_footprint_valid &&
           a.mme_b2b_read_count == b.mme_b2b_read_count && a.mme_b2b_write_count == b.mme_b2b_write_count &&
           same_ranges(a.mme_b2b_reads, b.mme_b2b_reads) && same_ranges(a.mme_b2b_writes, b.mme_b2b_writes);
}

// True when the chain compiler would emit the same image for both ops: every field it reads is compared,
// with the MME descriptor template compared by content (the staged side owns its own copy).
inline bool dd_same_chain_op(const ::ge::ChainOpSpec& a, const ::ge::ChainOpSpec& b) noexcept {
    return a.engine_group == b.engine_group && a.wait_before == b.wait_before &&
           a.signal_after == b.signal_after && a.tpc_start_engine == b.tpc_start_engine &&
           a.flags == b.flags && a.kind == b.kind && a.signal_sob_slot == b.signal_sob_slot &&
           a.wait_sob_mask == b.wait_sob_mask && a.wave_op9 == b.wave_op9 &&
           a.row_balance.lane == b.row_balance.lane && a.row_balance.peer_rows == b.row_balance.peer_rows &&
           a.row_balance.mode == b.row_balance.mode && dd_same_tpc_params(a.tpc, b.tpc) &&
           dd_same_mme_params(a, b);
}

// FNV-1a over the fields that tell hook chains apart (bucket key only; `dd_same_chain_op` decides a hit).
inline uint64_t dd_hook_chain_hash(const std::vector<::ge::ChainOpSpec>& ops) noexcept {
    uint64_t h = 14695981039346656037ULL;
    auto mix = [&h](uint64_t v) noexcept {
        h ^= v;
        h *= 1099511628211ULL;
    };
    mix(ops.size());
    for (const ::ge::ChainOpSpec& op : ops) {
        mix((uint64_t(op.engine_group) << 16u) | (uint64_t(op.flags) << 8u) | uint64_t(op.wait_before));
        mix(op.tpc.kernel_text_hbm_va);
        mix((uint64_t(op.tpc.grid_size[0]) << 32u) | uint64_t(op.tpc.grid_size[1]));
        for (const ::ge::BlockTpcTensor& t : op.tpc.tensors) {
            mix(dd_get_tensor_va(t));
            mix((uint64_t(t.dim_0_size) << 32u) | uint64_t(t.dim_1_size));
        }
        for (uint32_t s : op.tpc.srfs) mix(s);
        mix(op.mme_addr_a);
        mix(op.mme_addr_b);
        mix(op.mme_addr_c);
        if (op.mme_tmpl != nullptr) {
            mix((uint64_t(op.mme_tmpl->key.m) << 32u) | uint64_t(op.mme_tmpl->key.k));
            mix(op.mme_tmpl->key.n);
        }
    }
    return h;
}

inline DdStagedHookChain* dd_find_staged_hook_chain(DdHookChainCache& cache, uint64_t key,
                                                    const std::vector<::ge::ChainOpSpec>& ops) {
    const auto it = cache.chains.find(key);
    if (it == cache.chains.end()) return nullptr;
    const std::vector<::ge::ChainOpSpec>& have = it->second.ops;
    const bool same = have.size() == ops.size() && std::equal(have.begin(), have.end(), ops.begin(), dd_same_chain_op);
    return same ? &it->second : nullptr;
}

// Frees the slot `key` needs: a colliding image under the same key, or the least recently used one when full.
inline void dd_make_room_for_hook_chain(::ge::DirectScalCard& dev, DdHookChainCache& cache, uint64_t key) {
    auto victim = cache.chains.find(key);
    if (victim == cache.chains.end() && cache.chains.size() >= DdHookChainCache::kMaxChains) {
        victim = std::min_element(cache.chains.begin(), cache.chains.end(), [](const auto& x, const auto& y) {
            return x.second.last_use < y.second.last_use;
        });
    }
    if (victim == cache.chains.end()) return;
    if (dev.has_async_chain()) (void)dev.wait_chain(nullptr, 10000.0);
    DdStagedHookChain* const victim_ptr = &victim->second;
    for (auto dit = cache.direct_map.begin(); dit != cache.direct_map.end();) {
        if (dit->second == victim_ptr) dit = cache.direct_map.erase(dit);
        else ++dit;
    }
    dev.free_prepared_chain(victim->second.chain);
    cache.chains.erase(victim);
}

inline bool dd_hook_stage_enabled() noexcept {
    static const bool stage_on = []() noexcept {
        const char* v = std::getenv("BANZ_DSV41_DIRECT_DECODE_HOOK_STAGE");
        return v == nullptr || std::strcmp(v, "0") != 0;
    }();
    return stage_on;
}

inline void dd_sync_hook_cache_epoch(::ge::DirectScalCard& dev, DdHookChainCache& cache,
                                     double timeout_ms = 10000.0) noexcept {
    if (cache.epoch != dev.kernel_epoch()) { // Images of an older kernel epoch can never launch again
        if (dev.has_async_chain()) (void)dev.wait_chain(nullptr, timeout_ms);
        cache.clear(dev);
        cache.epoch = dev.kernel_epoch();
    }
}

// Fast O(1) lookup & launch of a previously staged hook chain without re-binding TPC/MME params or hashing ops.
inline bool dd_try_exec_direct_hook(Rank& r, const DdDirectHookKey& dkey, bool async,
                                    bool& launch_ok, std::string* err = nullptr) {
    constexpr double kHookChainTimeoutMs = 10000.0;
    auto&             dev   = r.card.dev();
    DdHookChainCache& cache = r.direct_decode_live.hook_chains;
    dd_sync_hook_cache_epoch(dev, cache, kHookChainTimeoutMs);
    if (!dd_hook_stage_enabled() || cache.pool_closed) return false;
    const auto it = cache.direct_map.find(dkey);
    if (it == cache.direct_map.end() || it->second == nullptr) return false;
    DdStagedHookChain* staged = it->second;
    ++cache.hits;
    staged->last_use = ++cache.tick;
    if (async && dev.has_async_chain()) {
        launch_ok = dev.launch_chain_async(staged->chain, err);
    } else {
        launch_ok = dev.launch_chain_sync(staged->chain, nullptr, err, kHookChainTimeoutMs);
    }
    return true;
}

// Compiles `ops` once into a persistent chain image. Returns nullptr when the card cannot stage it.
inline DdStagedHookChain* dd_stage_hook_chain(Rank& r, uint64_t key, const std::vector<::ge::ChainOpSpec>& ops,
                                              std::string* err) {
    auto&             dev   = r.card.dev();
    DdHookChainCache& cache = r.direct_decode_live.hook_chains;
    dd_make_room_for_hook_chain(dev, cache, key);
    DdStagedHookChain staged{};
    staged.ops = ops;
    for (::ge::ChainOpSpec& op : staged.ops) {
        if (op.mme_tmpl == nullptr) continue;
        staged.templates.push_back(*op.mme_tmpl);
        op.mme_tmpl = &staged.templates.back();
    }
    if (!dev.prepare_chain(staged.ops, staged.chain, dd_hook_chain_options(), err)) return nullptr;
    return &cache.chains.emplace(key, std::move(staged)).first->second;
}

// Runs one Direct-Decode hook chain (synchronously or async on force-ordered `compute0`). The op list a hook
// builds is the same from step to step (the trace binds fixed arena, workspace and weight VAs; per-step values
// travel as tensor contents), so its compiled image is staged once and re-launched on an exact op-list match
// with no chain compile and no ECB staging. Anything that changes an op (a kernel reload, a wider trimmed index
// window) simply stages one more image. Should the card refuse to stage or lack async chain support, the chain
// falls back cleanly to the synchronous path.
inline bool dd_exec_chain_impl(Rank& r, const std::vector<::ge::ChainOpSpec>& ops, bool async,
                               std::string* err = nullptr, const DdDirectHookKey* dkey = nullptr) {
    constexpr double kHookChainTimeoutMs = 10000.0;
    if (ops.empty()) return true;
    auto&             dev   = r.card.dev();
    DdHookChainCache& cache = r.direct_decode_live.hook_chains;
    dd_sync_hook_cache_epoch(dev, cache, kHookChainTimeoutMs);
    // `BANZ_DSV41_DIRECT_DECODE_HOOK_STAGE=0` keeps every hook on the transient compile path (silicon A/B).
    const bool stageable = dd_hook_stage_enabled() && !cache.pool_closed &&
                           std::none_of(ops.begin(), ops.end(), [](const ::ge::ChainOpSpec& op) {
                               return op.wave_op9 != nullptr;
                           });
    if (stageable) {
        const uint64_t     key    = dd_hook_chain_hash(ops);
        DdStagedHookChain* staged = dd_find_staged_hook_chain(cache, key, ops);
        std::string        stage_err;
        if (staged != nullptr) {
            ++cache.hits;
        } else {
            ++cache.misses;
            staged = dd_stage_hook_chain(r, key, ops, &stage_err);
        }
        if (staged != nullptr) {
            if (dkey != nullptr) cache.direct_map[*dkey] = staged;
            staged->last_use = ++cache.tick;
            if (async && dev.has_async_chain()) {
                return dev.launch_chain_async(staged->chain, err);
            }
            return dev.launch_chain_sync(staged->chain, nullptr, err, kHookChainTimeoutMs);
        }
        cache.pool_closed = true;
        if (r.rank == 0u) {
            std::fprintf(stderr, "[WARN] rank 0 direct_decode hook chain staging off for this kernel epoch (%s); "
                                 "hooks compile transient chains\n", stage_err.c_str());
        }
    }
    return dev.launch_temp_chain_sync(ops, dd_hook_chain_options(), err, kHookChainTimeoutMs);
}

inline bool dd_exec_chain_sync(Rank& r, const std::vector<::ge::ChainOpSpec>& ops, std::string* err = nullptr,
                               const DdDirectHookKey* dkey = nullptr) {
    return dd_exec_chain_impl(r, ops, /*async=*/false, err, dkey);
}

inline bool dd_exec_chain_async(Rank& r, const std::vector<::ge::ChainOpSpec>& ops, std::string* err = nullptr,
                                const DdDirectHookKey* dkey = nullptr) {
    return dd_exec_chain_impl(r, ops, /*async=*/true, err, dkey);
}

inline bool dd_copy_hbm(Rank& r, uint64_t dst_va, uint64_t src_va, uint64_t bytes,
                        std::string* err = nullptr) {
    if (bytes == 0ULL || dst_va == src_va) return true;
    auto& dev = r.card.dev();
    if (r.tap_wb.ensure(dev) && bytes <= r.tap_wb.bytes) {
        if (!dev.memcpy_d2h(r.tap_wb.dev_va, src_va, bytes, nullptr, err)) return false;
        return dev.memcpy_h2d(dst_va, r.tap_wb.dev_va, bytes, nullptr, err);
    }
    const uint64_t sc_va    = dev.scratch_dev_va();
    const uint64_t sc_bytes = dev.scratch_bytes();
    if (sc_va == 0ULL || sc_bytes == 0ULL) {
        if (err != nullptr) *err = "direct_decode: no staging buffer for HBM copy";
        return false;
    }
    uint64_t done = 0ULL;
    while (done < bytes) {
        const uint64_t chunk = std::min(bytes - done, sc_bytes);
        if (!dev.memcpy_d2h(sc_va, src_va + done, chunk, nullptr, err)) return false;
        if (!dev.memcpy_h2d(dst_va + done, sc_va, chunk, nullptr, err)) return false;
        done += chunk;
    }
    return true;
}

// 1-op bit-exact HBM->HBM BF16 copy on force-ordered `compute0` via the loaded `banz_dsv41_kv_write_bf16`
// kernel (`mode=0`, `d1=1, d3=1`, permanently zeroed `ws.zero_post_va` as `{pos=0, slot=0}`), eliminating
// the blocking D2H->H2D PCIe bounce for MTP target hidden taps. Falls back fail-closed to PDMA `dd_copy_hbm`.
inline bool dd_copy_hbm_tpc(Rank& r, BucketPlan& bp, uint64_t dst_va, uint64_t src_va, uint64_t bytes,
                            bool async, std::string* err = nullptr, const DdDirectHookKey* dkey = nullptr) {
    if (bytes == 0ULL || dst_va == src_va) return true;
    const auto& ws = r.direct_decode.workspace();
    const uint64_t bf16_elems = bytes / sizeof(uint16_t);
    if (dkey != nullptr && ws.zero_post_va != 0ULL && (bytes % 256ULL) == 0ULL &&
        bf16_elems > 0ULL && bf16_elems <= 0x7FFFFFFFULL) {
        bool launch_ok = false;
        if (dd_try_exec_direct_hook(r, *dkey, async, launch_ok, err)) return launch_ok;
    }
    const ::ge::TpcKernelSlot* slot = bp.driver.registry().find(::ge::kDsv41KvWriteKernel);
    if (slot != nullptr && slot->loaded && slot->hbm_va != 0ULL && ws.zero_post_va != 0ULL &&
        (bytes % 256ULL) == 0ULL && bf16_elems > 0ULL && bf16_elems <= 0x7FFFFFFFULL) {
        const uint32_t W      = static_cast<uint32_t>(bf16_elems);
        const uint32_t chunks = W / 128u;
        constexpr uint32_t kTpcs = dw::kDirectDecodeDefaultTpcCores;
        ::ge::TpcLaunchParams tp{};
        tp.kernel_text_hbm_va = slot->hbm_va;
        tp.code_hash          = slot->code_hash;
        tp.small_vlm          = slot->image.small_vlm;
        tp.grid_size[0]       = chunks;
        tp.grid_size[1]       = 1u;
        tp.grid_size[2]       = 1u;
        tp.box_size[0]        = std::max(1u, (chunks + kTpcs - 1u) / kTpcs);
        tp.box_size[1]        = 1u;
        tp.box_size[2]        = 1u;
        tp.tensors = {
            dw::dd_make_tpc_tensor_2d(src_va, ::ge::kTpcDtBf16, W, 1u),
            dw::dd_make_tpc_tensor_1d(ws.zero_post_va, ::ge::kTpcDtInt32, 1u),
            dw::dd_make_tpc_tensor_1d(ws.zero_post_va, ::ge::kTpcDtInt32, 1u),
            dw::dd_make_tpc_tensor_2d(ws.zero_post_va, ::ge::kTpcDtInt32, 1u, 1u),
            dw::dd_make_tpc_tensor_4d(dst_va, ::ge::kTpcDtBf16, W, 1u, 1u, 1u),
        };
        tp.srfs = {0u /*mode=0: direct copy*/, 1u /*ratio*/};
        std::vector<::ge::ChainOpSpec> copy_ops;
        copy_ops.reserve(1u);
        uint8_t last_group = 0xFFu;
        dd_append_tpc_op(copy_ops, last_group, std::move(tp));
        return async ? dd_exec_chain_async(r, copy_ops, err, dkey) : dd_exec_chain_sync(r, copy_ops, err, dkey);
    }
    if (async && r.card.dev().has_async_chain() && !r.card.dev().wait_chain(err, 10000.0)) return false;
    return dd_copy_hbm(r, dst_va, src_va, bytes, err);
}

// Appends the post-FFN residual scatter (`banz_dsv4_dec_hc_fused_fp8` Mode 0, no ms) of the layer that just
// finished to `ops`, so the caller's own ops (Engram wkv + gate, or final_norm + lm_head) ride the same chain
// instead of paying a second compile + launch + host wait.
inline bool dd_append_mhc_post_ffn_op(Rank& r, uint32_t rows, uint64_t comm_rx_va,
                                      std::vector<::ge::ChainOpSpec>& ops, uint8_t& last_group,
                                      std::string* err = nullptr) {
    const auto& kb = r.direct_decode.kernels();
    const auto& ws = r.direct_decode.workspace();
    const auto& d  = r.direct_decode.dims();
    if (!kb.hc_fused_fp8.valid() || ws.x_res_va == 0ULL || comm_rx_va == 0ULL) {
        if (err != nullptr) *err = "direct_decode: mhc_post_ffn missing kernel or VA";
        return false;
    }
    const uint32_t box0 = std::max(1u, (rows + dw::kDirectDecodeDefaultTpcCores - 1u) /
                                       dw::kDirectDecodeDefaultTpcCores);
    ::ge::TpcLaunchParams tp{};
    tp.kernel_text_hbm_va = kb.hc_fused_fp8.hbm_va;
    tp.code_hash          = kb.hc_fused_fp8.code_hash;
    tp.small_vlm          = kb.hc_fused_fp8.small_vlm;
    tp.grid_size[0]       = rows;
    tp.box_size[0]        = box0;
    tp.tensors = {
        dw::dd_make_tpc_tensor_3d(ws.x_res_va, ::ge::kTpcDtBf16, d.hidden_size, d.hc_mult, rows),
        dw::dd_make_tpc_tensor_2d(comm_rx_va, ::ge::kTpcDtBf16, d.hidden_size, rows),
        dw::dd_make_tpc_tensor_2d(ws.ffn_hc_post_va, ::ge::kTpcDtFp32, rows, d.hc_mult),
        dw::dd_make_tpc_tensor_2d(ws.ffn_hc_comb_va, ::ge::kTpcDtFp32, rows, d.hc_mult * d.hc_mult),
        dw::dd_make_tpc_tensor_2d(ws.pre_mix_va, ::ge::kTpcDtFp32, rows, d.hc_mult),
        dw::dd_make_tpc_tensor_1d(ws.x_res_va, ::ge::kTpcDtBf16, d.hidden_size),
        dw::dd_make_tpc_tensor_1d(ws.hc_ms_va, ::ge::kTpcDtFp32, rows),
        dw::dd_make_tpc_tensor_2d(ws.x_res_va, ::ge::kTpcDtBf16, d.hidden_size, rows),
        dw::dd_make_tpc_tensor_2d(ws.x_res_va, ::ge::kTpcDtFp8_143, d.hidden_size, rows),
        dw::dd_make_tpc_tensor_1d(ws.hc_ms_va, ::ge::kTpcDtFp32, rows),
    };
    tp.srfs = {
        0u /*mode=0: post-residual scatter only*/,
        16u /*HCF_FLAG_SKIP_MS*/,
        dw::dd_f32_bits(d.hc_rms_eps),
        dw::dd_f32_bits(d.rms_norm_eps),
        rows,
    };
    dd_append_tpc_op(ops, last_group, std::move(tp));
    return true;
}

// Canonical rank-order BF16 AllReduce for `idx_allreduce` inside `kv_source_layer_fn`.
// Deliberately avoids `fast_shm_all_reduce` so `r.fast_ar_seq` never collides with `DirectDecodeEngine::fast_ar_.seq`.
inline bool dd_allreduce_bf16_safe(Rank& r, uint64_t va, size_t elems, std::string* err = nullptr) {
    if (r.cfg == nullptr || r.cfg->world <= 1u || elems == 0u) return true;
    const size_t bytes = elems * sizeof(uint16_t);
    if (r.roce_ksob.ready() && r.roce_ksob.bf16_wire_ready() && r.roce_ksob.supports_payload(bytes)) {
        return r.roce_ksob.allreduce_bf16(va, va, elems, kRoceFp32TimeoutMs, err);
    }
    if (r.roce != nullptr && r.roce->has_deterministic_reduce_hook() &&
        r.roce->active_backend() == banz::RoceBackendKind::DirectHblRoce) {
        return r.roce->allreduce_device_bf16_deterministic_rank(r.rank, va, va, elems, kRoceFp32TimeoutMs, err);
    }
    if (r.reduce == nullptr) {
        if (err != nullptr) *err = "direct_decode: idx_allreduce missing collective backend";
        return false;
    }
    auto& dev = r.card.dev();
    if (dev.scratch_host_ptr() != nullptr && bytes <= dev.scratch_bytes()) {
        if (!dev.memcpy_d2h(dev.scratch_dev_va(), va, bytes, nullptr, err)) {
            r.reduce->abort();
            return false;
        }
        if (!r.reduce->all_reduce(r.rank, dev.scratch_host_ptr(), bytes, banz::ReduceDtype::Bf16, err)) {
            return false;
        }
        if (!dev.memcpy_h2d(va, dev.scratch_dev_va(), bytes, nullptr, err)) {
            r.reduce->abort();
            return false;
        }
        return true;
    }
    if (r.tap_wb.ensure(dev) && bytes <= r.tap_wb.bytes) {
        if (!dev.memcpy_d2h(r.tap_wb.dev_va, va, bytes, nullptr, err)) {
            r.reduce->abort();
            return false;
        }
        if (!r.reduce->all_reduce(r.rank, r.tap_wb.host, bytes, banz::ReduceDtype::Bf16, err)) {
            return false;
        }
        if (!dev.memcpy_h2d(va, r.tap_wb.dev_va, bytes, nullptr, err)) {
            r.reduce->abort();
            return false;
        }
        return true;
    }
    if (err != nullptr) *err = "direct_decode: idx_allreduce payload exceeds host staging buffer";
    return false;
}

// Pre-compiles every kSob ring bank's CCB + reduction launch for one bucket's HBM AllReduce shape
// (`comm_tx_hbm_va -> comm_rx_hbm_va`, `rows * hidden` BF16). Left to the lazy path, the first 16 AllReduce
// calls of a bucket each compile one bank inline (measured: 1.9 s of `ar_ms` on the first b=96 step). The kSob
// cache is keyed by kernel epoch, so the caller repeats this whenever the epoch moves. A decline is not fatal:
// the lazy path still compiles on first use.
inline void dd_precompile_roce_ar(Rank& r, uint32_t rows) {
    if (r.direct_decode.uses_pcie_fast_ar(rows) || !r.roce_ksob.ready() || !r.roce_ksob.bf16_wire_ready()) return;
    const auto&  ws    = r.direct_decode.workspace();
    const size_t elems = size_t(rows) * size_t(r.direct_decode.dims().hidden_size);
    std::string  perr;
    if (!r.roce_ksob.precompile_entry(/*is_fp32=*/false, ws.comm_tx_hbm_va, ws.comm_rx_hbm_va, elems, &perr) &&
        r.rank == 0u) {
        std::fprintf(stderr, "[WARN] rank 0 direct_decode b=%u kSob AllReduce precompile declined: %s\n",
                     rows, perr.c_str());
    }
}

inline bool ensure_direct_decode_paged_bucket(Rank& r, uint32_t rows, dw::RankDriver& d, uint64_t arena,
                                              std::string* err) {
    if (!r.direct_decode_live.ready || !r.direct_decode.supports_bucket(rows) ||
        !r.card.dev().is_open() || r.cfg == nullptr || arena == 0ULL) {
        if (err != nullptr) *err = "direct_decode runtime or bucket unavailable";
        return false;
    }
    const uint64_t cur_epoch = r.card.dev().kernel_epoch();
    r.direct_decode.sync_kernel_epoch(cur_epoch);
    const dw::DirectDecodeBucketState* bs = r.direct_decode.bucket_state(rows);
    if (bs != nullptr && bs->paged_attn_attached) {
        uint64_t& ar_epoch = r.direct_decode_live.paged_bucket_epoch[rows];
        if (ar_epoch != cur_epoch) {
            dd_precompile_roce_ar(r, rows);
            ar_epoch = cur_epoch;
        }
        return true;
    }
    const uint32_t n_layers = r.direct_decode.dims().num_layers;
    std::vector<dw::DirectDecodePagedAttnLayer> paged_layers(n_layers);
    banz::LiveStepBuffers& bufs = d.step_buffers(arena);
    const auto&            plan = d.activation_plan();
    const bool             has_idx = r.cfg->indexer;
    for (const banz::OpDispatchRecord& op : d.trace().ops) {
        if (op.layer_idx < 0 || static_cast<uint32_t>(op.layer_idx) >= n_layers) continue;
        if (op.op_kind != banz::StepOpKind::TPC || op.tpc_kernel_name != "mla_dsa_attn_decode_sink_bf16") continue;
        const uint32_t li = static_cast<uint32_t>(op.layer_idx);
        dw::DirectDecodePagedAttnLayer& pa = paged_layers[li];
        if (!dd_bind_tpc_op(d, bufs, op, pa.mla_attn, err)) return false;
        pa.split_for_idx = dw::DirectDecodeTopology::is_kv_source(li) ||
                           (has_idx && dw::DirectDecodeTopology::is_index_source(li));
        if (pa.split_for_idx) {
            const act::PlannedBuffer* pb = plan.find("L" + std::to_string(li) + ".attn_in");
            if (pb == nullptr) {
                if (err != nullptr) *err = "direct_decode: missing L" + std::to_string(li) + ".attn_in buffer";
                return false;
            }
            pa.attn_in_va = arena + pb->offset;
            if (has_idx && dw::DirectDecodeTopology::is_index_source(li) &&
                r.dense_fp8.find(static_cast<int32_t>(li), "idx_wq_b") == nullptr) {
                if (err != nullptr) *err = "direct_decode: missing dense_fp8 idx_wq_b on L" + std::to_string(li);
                return false;
            }
        }
    }
    for (uint32_t li = 0u; li < n_layers; ++li) {
        if (!paged_layers[li].valid()) {
            if (err != nullptr) *err = "direct_decode: missing mla_dsa_attn_decode_sink_bf16 on L" + std::to_string(li);
            return false;
        }
    }
    if (!r.direct_decode.attach_paged_bucket(rows, paged_layers, err)) {
        return false;
    }
    // Opt-in Single-Chain In-Chain RoCEv2 AllReduce (`BANZ_DSV41_DD_SINGLE_CHAIN_AR=1`, default 0):
    // Collapses Attn + RoCE AR + EP4 Ping-Pong FFN + RoCE AR across contiguous spans into minimal
    // unbroken PreparedChains with all 80 RoCEv2 ARs in-chain (fail-closed to per-layer on any guard).
    if (r.direct_decode.config().single_chain_ar && rows <= dw::kDdSingleChainMaxRows &&
        r.roce_ksob.small_ring128_active() && r.direct_decode.ep4_pingpong_active(rows)) {
        dw::Dsv41KsobAllReduce::KsobInChainHardwareSpec hw{};
        if (r.roce_ksob.export_inchain_hw_spec(hw)) {
            dw::DirectDecodeSingleChainArBinding scb{};
            scb.rank                       = hw.rank;
            scb.world_size                 = hw.world_size;
            scb.sm_dcore                   = hw.sm_dcore;
            scb.provisioned_links          = hw.provisioned_links;
            scb.single_link_bytes          = hw.single_link_bytes;
            scb.small_ring128_ready        = hw.small_ring128_ready;
            scb.tx_sync_cfg                = hw.tx_sync_cfg;
            scb.has_rwq                    = hw.has_rwq;
            scb.num_endpoints              = hw.num_endpoints;
            scb.min_fifo_usable_credits    = hw.min_fifo_usable_credits;
            for (uint32_t i = 0u; i < hw.num_endpoints && i < dw::kDdSingleChainMaxDoorbells; ++i) {
                scb.ep_db_fifo_lbw64[i] = hw.ep_db_fifo_lbw64[i];
                scb.ep_db_dw1[i]        = hw.ep_db_dw1[i];
            }
            for (uint32_t b = 0u; b < dw::kDdSingleChainSmallRingBanks; ++b) {
                scb.small_sob_id[b]    = hw.small_sob_id[b];
                scb.small_sob_lbw64[b] = hw.small_sob_lbw64[b];
            }
            scb.small_rx_peer_stride_bytes = hw.small_rx_peer_stride_bytes;
            if (hw.bf16_reduce_kernel.valid()) {
                scb.bf16_reduce_kernel.hbm_va    = hw.bf16_reduce_kernel.dev_va();
                scb.bf16_reduce_kernel.code_hash = hw.bf16_reduce_kernel.code_hash;
                scb.bf16_reduce_kernel.small_vlm = hw.bf16_reduce_kernel.small_vlm;
            }
            scb.has_engram           = true;
            scb.has_kv_sources       = true;
            scb.has_index_sources    = r.cfg->indexer;
            scb.has_target_taps      = static_cast<bool>(r.tap_sink);
            scb.max_layers_per_chain = r.direct_decode.config().single_chain_max_layers;
            scb.prepare_batch_fn = [&r](const uint64_t* src_vas,
                                        const uint64_t* dst_vas,
                                        uint32_t num_ars,
                                        size_t elems_bf16,
                                        bool direct_rx_mode,
                                        std::vector<dw::SingleChainArSlotPatch>& out_patches,
                                        std::string* e) -> bool {
                std::vector<dw::Dsv41KsobAllReduce::KsobInChainArSlotPatch> raw;
                if (!r.roce_ksob.prepare_inchain_ar_batch(
                        src_vas, dst_vas, num_ars, elems_bf16, direct_rx_mode, raw, e)) {
                    return false;
                }
                out_patches.resize(raw.size());
                for (size_t k = 0u; k < raw.size(); ++k) {
                    out_patches[k].bank          = raw[k].bank;
                    out_patches[k].rx_sob_id     = raw[k].rx_sob_id;
                    out_patches[k].wait_target   = raw[k].wait_target;
                    out_patches[k].rx_sob_lbw64  = raw[k].rx_sob_lbw64;
                    out_patches[k].num_doorbells = raw[k].num_doorbells;
                    for (uint32_t di = 0u; di < raw[k].num_doorbells && di < dw::kDdSingleChainMaxDoorbells; ++di) {
                        out_patches[k].dw0[di] = raw[k].dw0[di];
                    }
                    for (uint32_t rr = 0u; rr < 4u; ++rr) {
                        out_patches[k].rank_rx_va[rr] = raw[k].rank_rx_va[rr];
                    }
                    out_patches[k].peers_base_va = raw[k].peers_base_va;
                }
                return true;
            };
            scb.commit_target_fn = [&r](const std::vector<dw::SingleChainArSlotPatch>& patches) {
                std::vector<dw::Dsv41KsobAllReduce::KsobInChainArSlotPatch> raw(patches.size());
                for (size_t k = 0u; k < patches.size(); ++k) raw[k].bank = patches[k].bank;
                r.roce_ksob.record_inchain_ar_batch_target(raw, r.card.dev().last_async_chain_target());
            };
            scb.abort_collective_fn = [&r](const std::string& why) {
                r.roce_ksob.signal_external_abort(why);
            };
            std::string sc_err;
            if (r.direct_decode.attach_single_chain_ar(scb, &sc_err, rows)) {
                if (r.rank == 0u) {
                    std::fprintf(stderr,
                                 "[DIRECT] single_chain_ar=on b=%u segments=%u inchain_ars=80 "
                                 "mme_hbm_kib=%.1f tpc_host_kib=%.1f direct_rx=%d\n",
                                 rows,
                                 r.direct_decode.single_chain_segment_count(rows),
                                 static_cast<double>(r.direct_decode.single_chain_mme_hbm_bytes(rows)) / 1024.0,
                                 static_cast<double>(r.direct_decode.single_chain_tpc_host_bytes(rows)) / 1024.0,
                                 r.direct_decode.config().direct_rx_ar ? 1 : 0);
                }
            } else if (r.rank == 0u) {
                std::fprintf(stderr,
                             "[DIRECT] single_chain_ar=off b=%u reason=%s\n",
                             rows, sc_err.empty() ? "attach declined" : sc_err.c_str());
            }
        }
    }
    if (const dw::DirectDecodeBucketState* attached = r.direct_decode.bucket_state(rows);
        attached != nullptr && attached->mme_attn_active && r.rank == 0u) {
        const auto& sh = attached->mme_attn_plan.shape;
        std::fprintf(stderr,
                     "[INFO] dsv41 direct_decode: batched MME paged attn active on b=%u "
                     "(keys=%u, groups=%u x %u, banks=%u, sram=%.2f MiB, ondev_kl=%d, mode=%s)\n",
                     rows, sh.keys_per_row, sh.groups(), sh.group_rows, sh.banks,
                     double(attached->mme_attn_plan.sram.combined_bytes()) / double(1ULL << 20u),
                     attached->mme_attn_ondev_keylist ? 1 : 0,
                     (attached->mme_attn_keylist_mode == dw::kDdKvKeylistModeDense) ? "dense" : "sparse");
    }
    dd_precompile_roce_ar(r, rows);
    r.direct_decode_live.paged_bucket_epoch[rows] = cur_epoch;
    return true;
}

inline const int32_t* dd_bucket_table_host_ptr(const BucketPlan& bp, uint64_t block_va, size_t& out_stride) noexcept {
    for (size_t t = 0u; t < bp.table_vas.size(); ++t) {
        if (bp.table_vas[t] != block_va) continue;
        out_stride = bp.table_per_row[t];
        if (bp.table_host_ptr != nullptr && bp.table_dev_va != 0ULL) {
            return reinterpret_cast<const int32_t*>(static_cast<const uint8_t*>(bp.table_host_ptr) +
                                                    bp.table_offsets[t]);
        }
        if (t < bp.table_bufs.size()) return bp.table_bufs[t].values.data();
        return nullptr;
    }
    return nullptr;
}

// Fail-closed pre-check before launching `try_step`: verifies host metadata buffers are present and every
// active row's key count on every sink layer fits inside the bucket's planned `keys_per_row`.
inline bool dd_check_mme_attn_step_fits(const Rank& r, const BucketPlan& bp, const dw::DirectDecodeBucketState& bs,
                                        const int32_t* row_slots) noexcept {
    if (!meta_slab_on() || bp.slab == nullptr || row_slots == nullptr || r.cfg == nullptr || !r.cfg->split) {
        return false;
    }
    const uint32_t R        = bs.rows;
    const uint32_t K        = bs.mme_attn_plan.shape.keys_per_row;
    const bool     dense_kl = bs.mme_attn_ondev_keylist &&
                              bs.mme_attn_keylist_mode == dw::kDdKvKeylistModeDense;
    if (R == 0u || K == 0u || bp.views.kv.empty()) return false;
    for (size_t i = 0u; i < bp.views.kv.size(); ++i) {
        const dw::DenseKvVa& kv = bp.views.kv[i];
        const auto&          sl = bp.slab->slice(i);
        if (sl.seq_meta_bytes < size_t(R) * kSeqMetaBytes) return false;
        const int32_t* sm = reinterpret_cast<const int32_t*>(bp.slab->data() + sl.seq_meta_offset);
        bool           need_bt = false;
        for (uint32_t q = 0u; q < R; ++q) {
            const int32_t kv_len = sm[size_t(q) * 4u + 0u];
            const int32_t q_pos  = sm[size_t(q) * 4u + 1u];
            if (q_pos < 0 || kv_len <= 0) continue;
            if (dense_kl) {
                if (kv_len > static_cast<int32_t>(K)) return false;
            } else {
                const int32_t sc = std::min<int32_t>(sm[size_t(q) * 4u + 3u], static_cast<int32_t>(kv.list_width));
                if (sc > static_cast<int32_t>(K)) return false;
                if (!bs.mme_attn_ondev_keylist && dw::reads_compressed(kv) &&
                    kv_len > static_cast<int32_t>(kv.window) && sc > static_cast<int32_t>(kv.window)) {
                    need_bt = true;
                }
            }
        }
        if (need_bt) {
            size_t bt_stride = 0u;
            if (dd_bucket_table_host_ptr(bp, kv.block_va, bt_stride) == nullptr || bt_stride < kv.read_blocks) {
                return false;
            }
        }
    }
    return true;
}

// Builds per-row `(pb, sl)` + bitmask words in `banz_dsv4_kv_gather_bf16` / `banz_mme_dsa_softmax_bf16` ABI
// for `layer_id` (and every reader layer sharing its KV pool & sparse list) and stages them to HBM via `put_batch`.
inline bool dd_stage_mme_attn_key_lists(Rank& r, const BucketPlan& bp, const dw::DirectDecodeBucketState& bs,
                                        uint32_t layer_id, const int32_t* row_slots, std::string* err) {
    size_t kv_idx = bp.views.kv.size();
    for (size_t i = 0u; i < bp.views.kv.size(); ++i) {
        if (bp.views.kv[i].layer == static_cast<int32_t>(layer_id)) {
            kv_idx = i;
            break;
        }
    }
    if (kv_idx >= bp.views.kv.size() || bp.slab == nullptr || row_slots == nullptr) {
        if (err != nullptr) *err = "dd_mme_attn: missing KV view or metadata slab at L" + std::to_string(layer_id);
        return false;
    }
    const dw::DenseKvVa& kv     = bp.views.kv[kv_idx];
    const auto&          ws     = r.direct_decode.workspace();
    const uint32_t       R      = bs.rows;
    const uint32_t       K      = bs.mme_attn_plan.shape.keys_per_row;
    const uint32_t       mask_w = K / 32u;
    if (ws.dd_mme_attn_pb_va == 0ULL || ws.dd_mme_attn_sl_va == 0ULL || ws.dd_mme_attn_mask_va == 0ULL || K == 0u) {
        if (err != nullptr) *err = "dd_mme_attn: workspace key-list buffers not allocated";
        return false;
    }

    const int32_t* seq_meta = reinterpret_cast<const int32_t*>(bp.slab->data() + bp.slab->slice(kv_idx).seq_meta_offset);
    const int32_t  w        = static_cast<int32_t>(kv.window);
    const int32_t  rr       = static_cast<int32_t>(kv.ring);
    const int32_t  rs       = static_cast<int32_t>(kv.slots);
    const int32_t  bt_tok   = static_cast<int32_t>(dw::read_block_rows(kv));
    const int32_t  rb       = static_cast<int32_t>(kv.read_blocks);
    const int32_t  n_cb     = (bt_tok > 0) ? static_cast<int32_t>(kv.pool_rows / static_cast<uint32_t>(bt_tok)) : 0;
    const bool     comp     = dw::reads_compressed(kv);

    bool any_comp = false;
    if (comp) {
        for (uint32_t q = 0u; q < R; ++q) {
            const int32_t kv_len = seq_meta[size_t(q) * 4u + 0u];
            const int32_t q_pos  = seq_meta[size_t(q) * 4u + 1u];
            const int32_t sc     = std::min<int32_t>(seq_meta[size_t(q) * 4u + 3u], static_cast<int32_t>(kv.list_width));
            if (q_pos >= 0 && kv_len > w && sc > w) {
                any_comp = true;
                break;
            }
        }
    }

    size_t         bt_stride = 0u;
    const int32_t* bt_base   = nullptr;
    const int32_t* lst_base  = nullptr;
    if (any_comp) {
        bt_base = dd_bucket_table_host_ptr(bp, kv.block_va, bt_stride);
        if (bt_base == nullptr || bt_stride < kv.read_blocks) {
            if (err != nullptr) *err = "dd_mme_attn: missing host block_tables at L" + std::to_string(layer_id);
            return false;
        }
        if (r.cfg != nullptr && r.cfg->indexer) {
            const size_t n_ints = size_t(R) * kv.list_width;
            r.direct_decode_live.mme_attn_idx_tmp.resize(n_ints);
            std::string gerr;
            if (!r.card.get(kv.mask_va, r.direct_decode_live.mme_attn_idx_tmp.data(), n_ints * sizeof(int32_t), gerr)) {
                if (err != nullptr) *err = "dd_mme_attn: sparse list D2H failed at L" + std::to_string(layer_id) + ": " + gerr;
                return false;
            }
            lst_base = r.direct_decode_live.mme_attn_idx_tmp.data();
        } else if (kv_idx < r.list_slice.size()) {
            const auto& lsl = bp.slab->slice(r.list_slice[kv_idx]);
            if (lsl.mask_bytes >= size_t(R) * kv.list_width * sizeof(int32_t)) {
                lst_base = reinterpret_cast<const int32_t*>(bp.slab->data() + lsl.mask_offset);
            }
        }
    }

    auto& pb_buf   = r.direct_decode_live.mme_attn_pb_host;
    auto& sl_buf   = r.direct_decode_live.mme_attn_sl_host;
    auto& mask_buf = r.direct_decode_live.mme_attn_mask_host;
    pb_buf.resize(size_t(R) * K);
    sl_buf.resize(size_t(R) * K);
    mask_buf.resize(size_t(R) * mask_w);
    const dw::DdMmeAttnKeyLists lists{R, K, pb_buf.data(), sl_buf.data(), mask_buf.data()};

    std::vector<int32_t> row_pb(K);
    std::vector<int32_t> row_sl(K);
    for (uint32_t q = 0u; q < R; ++q) {
        const int32_t kv_len = seq_meta[size_t(q) * 4u + 0u];
        const int32_t q_pos  = seq_meta[size_t(q) * 4u + 1u];
        const int32_t sc     = std::min<int32_t>(seq_meta[size_t(q) * 4u + 3u], static_cast<int32_t>(kv.list_width));
        const int32_t slot   = row_slots[q];
        uint32_t      cnt    = 0u;
        if (q_pos >= 0 && sc > 0 && kv_len > 0) {
            if (w > 0 && rr > 0 && slot >= 0 && slot < rs) {
                const int32_t qw      = q_pos % w;
                const int32_t qr      = q_pos % rr;
                const int32_t oldest  = qw + 1;
                const int32_t ring_pb = dw::DdMmeAttnKeyLists::ring_block(static_cast<uint32_t>(slot));
                const int32_t w_sc    = std::min<int32_t>(w, sc);
                for (int32_t s = 0; s < w_sc; ++s) {
                    int32_t e = oldest + s;
                    if (e >= w) e -= w;
                    if (e > q_pos || e >= kv_len) continue;
                    int32_t back = qw - e;
                    if (back < 0) back += w;
                    int32_t rrow = qr - back;
                    if (rrow < 0) rrow += rr;
                    if (cnt >= K) {
                        if (err != nullptr) *err = "dd_mme_attn: window key count exceeds keys_per_row";
                        return false;
                    }
                    row_pb[cnt] = ring_pb;
                    row_sl[cnt] = rrow;
                    ++cnt;
                }
            }
            if (any_comp && sc > w && kv_len > w && bt_base != nullptr && bt_tok > 0) {
                const int32_t* bt_row = bt_base + size_t(q) * bt_stride;
                const int32_t* lst    = (lst_base != nullptr) ? (lst_base + size_t(q) * kv.list_width) : nullptr;
                for (int32_t s = w; s < sc; ++s) {
                    const int32_t e = (lst != nullptr) ? lst[s] : s;
                    if (e < w || e >= kv_len) continue;
                    const int32_t ci = e - w;
                    const int32_t lb = ci / bt_tok;
                    if (lb < 0 || lb >= rb) continue;
                    const int32_t phys = bt_row[lb];
                    if (phys < 0 || phys >= n_cb) continue;
                    if (cnt >= K) {
                        if (err != nullptr) *err = "dd_mme_attn: sparse key count exceeds keys_per_row";
                        return false;
                    }
                    row_pb[cnt] = phys;
                    row_sl[cnt] = ci - lb * bt_tok;
                    ++cnt;
                }
            }
        }
        if (!lists.set_row(q, row_pb.data(), row_sl.data(), cnt)) {
            if (err != nullptr) *err = "dd_mme_attn: set_row failed at L" + std::to_string(layer_id);
            return false;
        }
    }

    std::string perr;
    const std::vector<ct::Card::PutSlice> slices = {
        {ws.dd_mme_attn_pb_va,   pb_buf.data(),   pb_buf.size() * sizeof(int32_t),    0ULL},
        {ws.dd_mme_attn_sl_va,   sl_buf.data(),   sl_buf.size() * sizeof(int32_t),    0ULL},
        {ws.dd_mme_attn_mask_va, mask_buf.data(), mask_buf.size() * sizeof(uint32_t), 0ULL},
    };
    if (!r.card.put_batch(slices, perr)) {
        if (err != nullptr) *err = "dd_mme_attn: key-list H2D failed at L" + std::to_string(layer_id) + ": " + perr;
        return false;
    }
    return true;
}

inline bool dd_is_idx_query_op(std::string_view name) noexcept {
    return name == "idx_wq_b" || name == "idx_q_rope" || name == "idx_q_fp4" || name == "idx_wproj" ||
           name == "idx_score" || name == "idx_allreduce" || name == "idx_cand_select" ||
           name == "idx_cand_emit" || name == "idx_select" || name == "idx_emit";
}

inline bool dd_is_kv_idx_hook_op(std::string_view name) noexcept {
    return name == "csa_wkv_r1" || name == "csa_wkv" || name == "csa_wgate" || name == "csa_pool" ||
           name == "csa_norm" || name == "idx_wk" || name == "idx_k_norm" || name == "idx_k_rope" ||
           name == "idx_k_fp4" || name == "idx_k_write" || name == "csa_kv_rope" || name == "csa_kv_fp4" ||
           name == "csa_kv_write" || dd_is_idx_query_op(name);
}

// Pre-indexes all DirectDecode hook op records and StepIn buffers once per (bucket, bind_key, arena) so
// steady-state decode steps do O(1) lookups with zero `trace_ops` linear scans.
inline const DdBucketHookIndex& dd_bucket_hook_index_for(Rank& r, uint32_t R, const BucketPlan& bp,
                                                         const banz::LiveStepBuffers& bufs) {
    const auto& plan      = bp.driver.activation_plan();
    const auto& trace_ops = bp.driver.trace().ops;
    auto&       idx       = r.direct_decode_live.bucket_hook_indices[R];
    if (idx.bind_key == bufs.tpc_bind_key && idx.arena_va == bp.arena &&
        idx.trace_data == trace_ops.data() && idx.trace_size == trace_ops.size()) {
        return idx;
    }
    idx            = {};
    idx.bind_key   = bufs.tpc_bind_key;
    idx.arena_va   = bp.arena;
    idx.trace_data = trace_ops.data();
    idx.trace_size = trace_ops.size();
    for (const act::PlannedBuffer& pb : plan.buffers) {
        if (pb.kind == act::Role::StepIn) idx.step_in_bufs.push_back(&pb);
    }
    if (const act::PlannedBuffer* hc_pb = plan.find("step.hc"); hc_pb != nullptr) {
        idx.has_step_hc = true;
        idx.step_hc_va  = bp.arena + hc_pb->offset;
    }
    const uint32_t n_layers =
        std::max<uint32_t>(r.direct_decode.dims().num_layers, bp.driver.graph().spec().num_hidden_layers);
    idx.kv_layers.resize(n_layers);
    for (const banz::OpDispatchRecord& op : trace_ops) {
        if (op.layer_idx == -1) {
            if (op.op_kind == banz::StepOpKind::TPC && op.op_name.rfind("embedding_lookup/hc", 0u) == 0u) {
                idx.emb_ops.push_back(&op);
            }
        } else if (op.layer_idx == -2) {
            if (op.op_name == "final_norm") idx.final_norm_op = &op;
            else if (op.op_name == "lm_head_sram_shortlist") idx.lm_head_op = &op;
        } else if (op.layer_idx >= 0) {
            const uint32_t li = static_cast<uint32_t>(op.layer_idx);
            if (op.op_name == "engram_wkv") {
                idx.engram_layers[li].wkv_op = &op;
            } else if (op.op_name == "engram_gate") {
                idx.engram_layers[li].gate_op = &op;
            }
            if (li < idx.kv_layers.size() && dd_is_kv_idx_hook_op(op.op_name)) {
                auto& kv = idx.kv_layers[li];
                if (op.op_name == "idx_allreduce") {
                    kv.ar_rec = &op;
                } else if (kv.ar_rec == nullptr) {
                    kv.pre_full.push_back(&op);
                } else {
                    kv.post_full.push_back(&op);
                }
                if (!dd_is_idx_query_op(op.op_name)) {
                    kv.pre_skip.push_back(&op);
                }
            }
        }
    }
    for (auto& kv : idx.kv_layers) {
        if (kv.ar_rec != nullptr) {
            const act::PlannedBuffer* x = dw::collective_x(plan, *kv.ar_rec);
            if (x != nullptr && x->dtype == ::ge::kTpcDtBf16 && (x->bytes % sizeof(uint16_t)) == 0u) {
                kv.ar_full_valid = true;
                kv.ar_full_va    = bp.arena + x->offset;
                kv.ar_full_elems = x->bytes / sizeof(uint16_t);
            }
        }
    }
    return idx;
}

// Opt-in unbroken-chain Direct-SCAL decode dispatch hook (`BANZ_DSV41_DIRECT_DECODE=1`).
// Fails closed (returns `false` with empty `err`) for any unsupported bucket, tree/MTP/custom-RoPE
// request, or unattached paged bucket so standard `execute_on` runs without altering coherence.
inline bool try_step_launch_direct_decode(Rank& r, BucketPlan& bp, const Inputs& in, const BatchRow* rows,
                                          const Launch& l, const LmHeadHint* lm_hint, bool has_tree_meta,
                                          bool has_custom_rope_pos, const std::vector<int32_t>* rope_positions,
                                          std::string& err) {
    if (!r.direct_decode_live.ready || !r.direct_decode.supports_bucket(l.bucket) || r.cfg == nullptr) {
        return false;
    }
    if (bp.driver.traces_batch_diff() || r.cfg->world != dw::kDirectDecodeWorldSize) {
        return false;
    }
    // Direct Decode covers decode and speculative verify trees (<= 16 tokens per slot);
    // route multi-token prefill chunks through the dedicated prefill path (avoids cap=32 expert clamping).
    if (rows != nullptr && l.at.size() > 16u) {
        std::unordered_map<uint32_t, uint32_t> slot_counts;
        for (size_t idx : l.at) {
            if (++slot_counts[rows[idx].slot_id] > 16u) {
                return false;
            }
        }
    }
    std::string p_err;
    if (!ensure_direct_decode_paged_bucket(r, l.bucket, bp.driver, bp.arena, &p_err)) {
        static std::atomic<uint64_t> logged_declined{0ULL};
        if (r.rank == 0u && logged_declined.exchange(1ULL) == 0ULL) {
            std::fprintf(stderr, "[WARN] rank 0 direct_decode declined b=%u (fallback to StepExecutor): %s\n",
                         l.bucket, p_err.c_str());
        }
        return false;
    }
    const dw::DirectDecodeBucketState* bs = r.direct_decode.bucket_state(l.bucket);
    if (bs == nullptr || !bs->paged_attn_attached) {
        return false;
    }
    const int32_t* dd_row_slots = nullptr;
    if (const auto rs_it = in.find("step.row_slots");
        rs_it != in.end() && rs_it->second.size() >= size_t(l.bucket) * sizeof(int32_t)) {
        dd_row_slots = reinterpret_cast<const int32_t*>(rs_it->second.data());
    }
    const bool use_dd_mme_attn        = bs->mme_attn_active;
    if (has_tree_meta && use_dd_mme_attn) {
        return false; // Tree bitmask verify requires TPC mla_dsa_attn_decode_sink_bf16
    }
    const bool dd_mme_attn_host_stage = use_dd_mme_attn && !bs->mme_attn_ondev_keylist;
    if (use_dd_mme_attn && !dd_check_mme_attn_step_fits(r, bp, *bs, dd_row_slots)) {
        return false; // Fail-closed: row exceeds planned keys_per_row or host metadata unavailable
    }
    if (!r.dense_fp8.ensure_scratch(r.card.dev(), l.bucket, 6144u, &p_err)) {
        return false;
    }

    static const int sl_prof_lvl = []() noexcept {
        const char* v = std::getenv("BANZ_DSV41_PROF_STEP");
        if (v == nullptr || v[0] == '\0') return 0;
        if (v[0] == '2') return 2;
        return (v[0] == '1') ? 1 : 0;
    }();
    const bool sl_prof = (sl_prof_lvl >= 1);
    const uint32_t R          = l.bucket;
    const auto&    ws         = r.direct_decode.workspace();
    const bool     use_fast_ar = r.direct_decode.uses_pcie_fast_ar(R);
    const uint64_t comm_rx_va = use_fast_ar ? r.fast_ar_recv_va : ws.comm_rx_hbm_va;
    banz::LiveStepBuffers&    bufs = bp.driver.step_buffers(bp.arena);
    const auto&               plan = bp.driver.activation_plan();
    const DdBucketHookIndex&  bidx = dd_bucket_hook_index_for(r, R, bp, bufs);

    int32_t max_pos = -1;
    std::vector<int32_t> step_positions;
    if (const auto pit = in.find("step.positions"); pit != in.end() && (pit->second.size() % 4u) == 0u) {
        const size_t npos = pit->second.size() / 4u;
        step_positions.resize(npos, -1);
        for (size_t j = 0u; j < npos; ++j) {
            int32_t pv = -1;
            std::memcpy(&pv, pit->second.data() + j * 4u, 4u);
            step_positions[j] = pv;
            if (pv > max_pos) max_pos = pv;
        }
    }
    // Short-context indexer skip (`BANZ_DSV41_DD_SHORT_IDX_SKIP`, default 1): when every active row's
    // compressed key count `C = (pos + 1) / ratio` fits inside `topk_tokens`, every compressed key
    // `[0..C-1]` is selected unconditionally. Keep all KV/indexer-key writes (`csa_*`, `idx_k_*`) intact
    // for future turns, skip the redundant query scoring + AllReduce + select/emit ops, and populate the
    // exact contiguous `[voff..voff+C-1, -1..]` sparse list tail via the existing `before_layers_fn` H2D.
    static const bool short_idx_skip_on = dw::dd_env_flag("BANZ_DSV41_DD_SHORT_IDX_SKIP", true);
    uint64_t          short_idx_skip_mask = 0ULL;
    const auto&       graph_spec          = bp.driver.graph().spec();
    const uint32_t    idx_entry0          = graph_spec.attention.sliding_window_size;
    if (short_idx_skip_on && r.cfg->indexer && step_positions.size() >= R) {
        const auto&    si           = graph_spec.attention.sparse_indexer;
        const uint32_t topk         = si.topk_tokens;
        const uint32_t cand_blocks  = si.candidate_topk_blocks;
        const uint32_t cand_blk_sz  = std::max(1u, si.candidate_block_size);
        const int32_t  cand_src_lid = si.candidate_source_layer;
        if (topk > 0u) {
            for (const dw::IndexerVa& ix : bp.views.indexer) {
                if (ix.layer < 0 || ix.layer >= 64 || ix.list_va == 0ULL || ix.list_width <= idx_entry0) continue;
                const uint32_t li = static_cast<uint32_t>(ix.layer);
                if (!graph_spec.is_index_source_layer(li)) continue;
                const uint32_t ratio  = std::max(1u, graph_spec.compress_ratio(li));
                const uint32_t c_max  = (max_pos < 0) ? 0u : (static_cast<uint32_t>(max_pos + 1) / ratio);
                const uint32_t nb_max = (c_max + cand_blk_sz - 1u) / cand_blk_sz;
                const uint32_t cap    = std::min(topk, ix.list_width - idx_entry0);
                if (c_max <= cap && (ix.layer != cand_src_lid || nb_max <= cand_blocks)) {
                    short_idx_skip_mask |= (1ULL << li);
                }
            }
            // Only skip the candidate source layer when every downstream candidate-consuming index layer
            // also skips (ensuring `cand_va` is never left stale for a non-skipped layer).
            if (cand_src_lid >= 0 && cand_src_lid < 64 &&
                (short_idx_skip_mask & (1ULL << static_cast<uint32_t>(cand_src_lid))) != 0ULL) {
                const uint32_t n_layers = r.direct_decode.dims().num_layers;
                for (uint32_t li = 0u; li < n_layers && li < 64u; ++li) {
                    if (graph_spec.is_index_source_layer(li) && graph_spec.uses_candidates(li) &&
                        (short_idx_skip_mask & (1ULL << li)) == 0ULL) {
                        short_idx_skip_mask &= ~(1ULL << static_cast<uint32_t>(cand_src_lid));
                        break;
                    }
                }
            }
        }
    }
    const ActiveIdxPlanIndex* active_idx_ptr =
        (r.cfg->indexer && active_idx_on()) ? &r.active_idx.index_for(bp.driver, bp.arena) : nullptr;
    const uint64_t scratch_cap =
        (r.card.dev().scratch_host_ptr() != nullptr) ? r.card.dev().scratch_bytes() : 0ULL;
    const bool has_device_bf16_ar =
        (r.roce_ksob.ready() && r.roce_ksob.bf16_wire_ready()) ||
        (r.roce != nullptr && r.roce->has_deterministic_reduce_hook() &&
         r.roce->active_backend() == banz::RoceBackendKind::DirectHblRoce);

    // Optional 1-shot Layer-0 + Logits oracle (`BANZ_DSV41_PROF_STEP=2`): runs DirectDecode on first REAL b=6 step
    // (`max_pos >= 0`), dumps L0 intermediate norms + compares `step.final` and logits against gold StepExecutor!
    static std::atomic<uint32_t> oracle_hits{0u};
    const bool do_oracle =
        (sl_prof_lvl >= 2 && R == 6u && max_pos >= 0 && oracle_hits.load(std::memory_order_relaxed) < 4u);
    const bool use_async_hooks =
        !use_fast_ar && !dd_mme_attn_host_stage && !do_oracle &&
        r.card.dev().has_async_chain() &&
        r.direct_decode.backend_collective_orders_after_chains() &&
        r.direct_decode.config().async_ordered_hooks &&
        !r.direct_decode.config().drain_before_roce_ar;

    dw::DirectDecodeStepRequest req{};
    req.bucket_rows             = R;
    req.active_rows             = static_cast<uint32_t>(l.at.size());
    req.world_size              = r.cfg->world;
    req.rank                    = r.rank;
    req.has_tree_meta           = has_tree_meta;
    req.has_custom_rope_pos     = has_custom_rope_pos;
    req.is_mtp_graph            = false;
    req.require_full_step_hooks = true;
    req.has_engram              = true;
    req.has_kv_sources          = true;
    req.has_index_sources       = r.cfg->indexer;
    req.has_target_taps         = static_cast<bool>(r.tap_sink);
    req.profile_timing          = sl_prof && r.rank == 0u;
    req.hooks.async_ordered_hooks = use_async_hooks;

    // Hook 1: Step inputs H2D (bp.arena + DirectDecodeEngine workspace + any short-ctx skipped sparse list tails)
    // coalesced into ONE single `put_batch` (`wait_pdma_cg`), then O(1) staged 4-stream embedding into `ws.x_res_va`.
    req.hooks.before_layers_fn = [&r, &bp, &in, &bufs, &bidx, &ws, bs, rows, &l, &step_positions,
                                  &graph_spec, R, idx_entry0, short_idx_skip_mask, use_async_hooks,
                                  dd_mme_attn_host_stage, dd_row_slots, has_custom_rope_pos,
                                  rope_positions](std::string* e) -> bool {
        std::string ferr;
        auto& slices = r.direct_decode_live.hook_put_slices;
        slices.clear();
        slices.reserve(bidx.step_in_bufs.size() + 6u + (short_idx_skip_mask != 0ULL ? size_t(R) * 8u : 0u));
        const auto* dev_va_overrides = r.step_in_dev_va.empty() ? nullptr : &r.step_in_dev_va;
        for (const act::PlannedBuffer* pb_ptr : bidx.step_in_bufs) {
            const act::PlannedBuffer& b = *pb_ptr;
            if (dev_va_overrides != nullptr) {
                if (const auto oit = dev_va_overrides->find(b.name);
                    oit != dev_va_overrides->end() && oit->second != 0ULL) {
                    if (oit->second == ~0ULL) continue;
                    slices.push_back(ct::Card::PutSlice{bp.arena + b.offset, nullptr, b.bytes, oit->second});
                    continue;
                }
            }
            const auto it = in.find(b.name);
            if (it == in.end()) {
                if (e != nullptr) {
                    *e = "direct_decode before_layers fill_inputs: no host bytes for step input " + b.name;
                }
                return false;
            }
            if (!it->second.empty() && it->second.size() != b.bytes) {
                if (e != nullptr) {
                    *e = "direct_decode before_layers fill_inputs: " + b.name + ": host " +
                         std::to_string(it->second.size()) + " B, plan " + std::to_string(b.bytes) + " B";
                }
                return false;
            }
            slices.push_back(ct::Card::PutSlice{
                bp.arena + b.offset, it->second.empty() ? nullptr : it->second.data(), b.bytes, 0ULL});
        }
        auto add_slice = [&](const char* name, uint64_t dst_va) -> bool {
            if (dst_va == 0ULL) return true;
            const auto it = in.find(name);
            if (it == in.end() || it->second.empty()) {
                if (e != nullptr) *e = std::string("direct_decode before_layers missing input ") + name;
                return false;
            }
            slices.push_back(ct::Card::PutSlice{dst_va, it->second.data(), it->second.size(), 0ULL});
            return true;
        };
        if (has_custom_rope_pos && rope_positions != nullptr && rope_positions->size() == R) {
            slices.push_back(ct::Card::PutSlice{ws.rope_pos_va, rope_positions->data(),
                                                rope_positions->size() * sizeof(int32_t), 0ULL});
        } else {
            if (!add_slice("step.positions", ws.rope_pos_va)) return false;
        }
        if (ws.kv_pos_va != 0ULL && ws.kv_pos_va != ws.rope_pos_va) {
            if (!add_slice("step.positions", ws.kv_pos_va)) return false;
        }
        if (!add_slice("step.row_slots", ws.row_slots_va)) return false;
        if (!add_slice("step.is_image", ws.is_image_va)) return false;
        if (!add_slice("step.ffn_pre", ws.pre_mix_va)) return false;
        std::array<int32_t, dw::kTp4PingPongMaxRows> tp4_tok_active{};
        if (r.direct_decode_live.tp4_pp_on && r.direct_decode_live.tp4_pp_tok_active_va != 0ULL &&
            r.direct_decode.tp4_pingpong_active(bs->rows)) {
            for (uint32_t t = 0u; t < bs->rows && t < tp4_tok_active.size(); ++t) {
                tp4_tok_active[t] = (t < l.at.size()) ? 1 : 0;
            }
            slices.push_back(ct::Card::PutSlice{r.direct_decode_live.tp4_pp_tok_active_va, tp4_tok_active.data(),
                                                size_t(bs->rows) * sizeof(int32_t), 0ULL});
        }
        std::array<int32_t, dw::kEp4PingPongMaxRows> ep4_tok_active{};
        static constexpr int32_t kEp4OvfZero = 0;
        if (r.direct_decode_live.ep4_pp_on && r.direct_decode_live.ep4_pp_tok_active_va != 0ULL &&
            r.direct_decode.ep4_pingpong_active(bs->rows)) {
            for (uint32_t t = 0u; t < bs->rows && t < ep4_tok_active.size(); ++t) {
                ep4_tok_active[t] = (t < l.at.size()) ? 1 : 0;
            }
            slices.push_back(ct::Card::PutSlice{r.direct_decode_live.ep4_pp_tok_active_va, ep4_tok_active.data(),
                                                size_t(bs->rows) * sizeof(int32_t), 0ULL});
            if (r.direct_decode_live.ep4_pp_overflow_flag_va != 0ULL) {
                slices.push_back(ct::Card::PutSlice{r.direct_decode_live.ep4_pp_overflow_flag_va, &kEp4OvfZero,
                                                    sizeof(kEp4OvfZero), 0ULL});
            }
        }
        // Populate exact contiguous `[voff..voff+C-1, -1..]` sparse list tails for short-context skipped layers
        // inside the same single batched PDMA H2D (deque guarantees pointer stability across pushes).
        std::deque<std::pair<uint64_t, std::vector<int32_t>>> short_idx_tails;
        if (short_idx_skip_mask != 0ULL) {
            for (const dw::IndexerVa& ix : bp.views.indexer) {
                if (ix.layer < 0 || ix.layer >= 64) continue;
                const uint32_t li = static_cast<uint32_t>(ix.layer);
                if ((short_idx_skip_mask & (1ULL << li)) == 0ULL) continue;
                const uint32_t tail_len = ix.list_width - idx_entry0;
                const uint32_t ratio    = std::max(1u, graph_spec.compress_ratio(li));
                const uint64_t tkey     = (uint64_t(ratio) << 32u) | uint64_t(tail_len);
                std::vector<int32_t>* tbuf_ptr = nullptr;
                for (auto& kv : short_idx_tails) {
                    if (kv.first == tkey) { tbuf_ptr = &kv.second; break; }
                }
                if (tbuf_ptr == nullptr) {
                    short_idx_tails.emplace_back(tkey, std::vector<int32_t>(size_t(R) * tail_len, -1));
                    tbuf_ptr = &short_idx_tails.back().second;
                    for (uint32_t j = 0u; j < R; ++j) {
                        const int32_t pos = step_positions[j];
                        if (pos < 0) continue;
                        const uint32_t c_cnt = std::min(tail_len, static_cast<uint32_t>(pos + 1) / ratio);
                        int32_t*       dst   = tbuf_ptr->data() + size_t(j) * tail_len;
                        for (uint32_t k = 0u; k < c_cnt; ++k) {
                            dst[k] = static_cast<int32_t>(idx_entry0 + k);
                        }
                    }
                }
                for (uint32_t j = 0u; j < R; ++j) {
                    if (step_positions[j] < 0) continue;
                    const uint64_t dst_va =
                        ix.list_va + (uint64_t(j) * ix.list_width + idx_entry0) * sizeof(int32_t);
                    slices.push_back(ct::Card::PutSlice{
                        dst_va, tbuf_ptr->data() + size_t(j) * tail_len, uint64_t(tail_len) * sizeof(int32_t), 0ULL});
                }
            }
        }
        if (!r.card.put_batch(slices, ferr)) {
            if (e != nullptr) *e = "direct_decode before_layers put_batch: " + ferr;
            return false;
        }
        if (dd_mme_attn_host_stage && !dd_stage_mme_attn_key_lists(r, bp, *bs, 0u, dd_row_slots, e)) {
            return false;
        }

        std::vector<std::vector<uint16_t>> vis_payloads;
        std::vector<ct::Card::PutSlice>    vis_slices;
        for (size_t j = 0u; j < l.at.size(); ++j) {
            const uint16_t* emb = rows[l.at[j]].embed;
            if (emb == nullptr) continue;
            const uint32_t vis_hidden = bp.driver.graph().spec().hidden_size;
            const uint32_t vis_hc     = bp.driver.graph().spec().residual.hc_mult;
            const uint64_t vis_row_b  = uint64_t(vis_hc) * vis_hidden * sizeof(uint16_t);
            vis_payloads.push_back(banz::dsv41::vision_cpu::hc_payload(emb, 1u, vis_hidden, vis_hc));
            const auto& p = vis_payloads.back();
            vis_slices.push_back(ct::Card::PutSlice{ws.x_res_va + uint64_t(j) * vis_row_b,
                                                    p.data(), p.size() * sizeof(uint16_t), 0ULL});
        }
        const bool            emb_async = use_async_hooks && vis_slices.empty();
        const DdDirectHookKey emb_key{
            bufs.tpc_bind_key, ws.x_res_va, R, 0u, 0u, static_cast<uint8_t>(DdHookKind::kEmbed), 0u};
        bool emb_ok = false;
        if (!dd_try_exec_direct_hook(r, emb_key, emb_async, emb_ok, e)) {
            if (!bidx.has_step_hc) {
                if (e != nullptr) *e = "direct_decode before_layers: missing step.hc buffer";
                return false;
            }
            if (bidx.emb_ops.empty()) {
                if (e != nullptr) *e = "direct_decode before_layers: no embedding_lookup ops found";
                return false;
            }
            std::vector<::ge::ChainOpSpec> emb_ops;
            emb_ops.reserve(bidx.emb_ops.size());
            uint8_t last_group = 0xFFu;
            for (const banz::OpDispatchRecord* op : bidx.emb_ops) {
                ::ge::TpcLaunchParams tp{};
                if (!dd_bind_tpc_op(bp.driver, bufs, *op, tp, e)) return false;
                if (tp.tensors.size() < 3u) {
                    if (e != nullptr) *e = "direct_decode before_layers: embedding_lookup missing out tensor";
                    return false;
                }
                const uint64_t orig_va = dd_get_tensor_va(tp.tensors[2]);
                const uint64_t hc_off  = (orig_va >= bidx.step_hc_va) ? (orig_va - bidx.step_hc_va) : 0ULL;
                dd_set_tensor_va(tp.tensors[2], ws.x_res_va + hc_off);
                dd_append_tpc_op(emb_ops, last_group, std::move(tp));
            }
            emb_ok = emb_async ? dd_exec_chain_async(r, emb_ops, e, &emb_key)
                               : dd_exec_chain_sync(r, emb_ops, e, &emb_key);
        }
        if (!emb_ok) return false;
        if (!vis_slices.empty() && !r.card.put_batch(vis_slices, ferr)) {
            if (e != nullptr) *e = "direct_decode before_layers vision put_batch: " + ferr;
            return false;
        }
        // Kick non-blocking PDMA H2D for L1/L14 Engram rows as soon as CPU gather completes,
        // overlapping PCIe transfer with `emb_ops` and L0..L13 compute chains on `compute0`.
        if (!async_engram_try_submit(r, r.async_eg_l1, bp.arena, e)) return false;
        if (!async_engram_try_submit(r, r.async_eg_l14, bp.arena, e)) return false;
        return true;
    };

    // Hook 2: deferred Engram H2D, then ONE chain: L0/L13 post-FFN residual update + L1/L14 Engram wkv & gate
    // into `ws.x_res_va`. The `eg_rows` H2D runs on the independent PDMA H2D stream (`kPdmaHost2Dev`), so it
    // needs zero `compute0` drain and only syncs its PDMA CG target right before submitting `engram_wkv`.
    req.hooks.engram_layer_fn = [&r, &bp, &bufs, &bidx, &ws, R, comm_rx_va,
                                 use_async_hooks](uint32_t li, std::string* e) -> bool {
        if (li == 1u) {
            if (r.deferred_l1_hook) {
                auto fn = std::move(r.deferred_l1_hook);
                r.deferred_l1_hook = nullptr;
                if (!fn(bp.arena, e)) return false;
            }
            if (!async_engram_try_submit(r, r.async_eg_l14, bp.arena, e)) return false;
        } else if (li == 14u && r.deferred_l14_hook) {
            auto fn = std::move(r.deferred_l14_hook);
            r.deferred_l14_hook = nullptr;
            if (!fn(bp.arena, e)) return false;
        }
        const bool            has_eg_cfg = (r.cfg->engram != nullptr);
        const bool            has_eg_fp8 =
            has_eg_cfg && (r.dense_fp8.find(static_cast<int32_t>(li), "engram_wkv") != nullptr);
        const DdDirectHookKey eg_key{bufs.tpc_bind_key,
                                     comm_rx_va,
                                     R,
                                     li,
                                     0u,
                                     static_cast<uint8_t>(DdHookKind::kEngram),
                                     static_cast<uint8_t>((has_eg_cfg ? 1u : 0u) | (has_eg_fp8 ? 2u : 0u))};
        bool eg_ok = false;
        if (dd_try_exec_direct_hook(r, eg_key, use_async_hooks, eg_ok, e)) return eg_ok;

        std::vector<::ge::ChainOpSpec> eg_ops;
        eg_ops.reserve(7u);
        uint8_t last_group = 0xFFu;
        if (!dd_append_mhc_post_ffn_op(r, R, comm_rx_va, eg_ops, last_group, e)) return false;
        const banz::OpDispatchRecord* wkv_op  = nullptr;
        const banz::OpDispatchRecord* gate_op = nullptr;
        if (has_eg_cfg) {
            if (const auto eit = bidx.engram_layers.find(li); eit != bidx.engram_layers.end()) {
                wkv_op  = eit->second.wkv_op;
                gate_op = eit->second.gate_op;
            }
        }
        if (wkv_op == nullptr || gate_op == nullptr) {
            return use_async_hooks ? dd_exec_chain_async(r, eg_ops, e, &eg_key)
                                   : dd_exec_chain_sync(r, eg_ops, e, &eg_key);
        }
        if (has_eg_fp8) {
            uint64_t a_va = 0ULL;
            uint64_t c_va = 0ULL;
            if (!bufs.mme_addrs_cb || !bufs.mme_addrs_cb(*wkv_op, a_va, c_va, e)) return false;
            if (!dd_append_dense_fp8_op(r, *wkv_op, R, a_va, c_va, 0ULL, 0ULL,
                                        ::ge::MmeMemorySpace::HBM, /*skip_input_quant=*/false,
                                        eg_ops, last_group, e)) {
                return false;
            }
        } else {
            if (!dd_append_bf16_mme_op(r, bufs, *wkv_op, eg_ops, last_group, e)) return false;
        }
        ::ge::TpcLaunchParams gtp{};
        if (!dd_bind_tpc_op(bp.driver, bufs, *gate_op, gtp, e)) return false;
        if (gtp.tensors.size() < 5u) {
            if (e != nullptr) *e = "direct_decode engram_gate: expected >= 5 tensors";
            return false;
        }
        dd_set_tensor_va(gtp.tensors[0], ws.x_res_va);
        dd_set_tensor_va(gtp.tensors[4], ws.x_res_va);
        dd_append_tpc_op(eg_ops, last_group, std::move(gtp));
        return use_async_hooks ? dd_exec_chain_async(r, eg_ops, e, &eg_key)
                               : dd_exec_chain_sync(r, eg_ops, e, &eg_key);
    };

    // Hook 3: KV-source compression (`csa_*`, `idx_k_*`) + DSA sparse indexer (`idx_wq_b`..`idx_emit`)
    // executed in exact topological trace order between `attn_pre` and `attn_post`.
    req.hooks.kv_source_layer_fn = [&r, &bp, &bufs, &bidx, &ws, bs, R, max_pos,
                                    active_idx_ptr, scratch_cap, has_device_bf16_ar,
                                    short_idx_skip_mask, use_async_hooks,
                                    dd_mme_attn_host_stage, dd_row_slots,
                                    has_custom_rope_pos](uint32_t li, std::string* e) -> bool {
        if (li < 1u && !async_engram_try_submit(r, r.async_eg_l1, bp.arena, e)) return false;
        if (li < 14u && !async_engram_try_submit(r, r.async_eg_l14, bp.arena, e)) return false;
        const int32_t lid            = static_cast<int32_t>(li);
        const bool    skip_idx_query = (li < 64u) && ((short_idx_skip_mask & (1ULL << li)) != 0ULL);
        uint32_t      s_act          = 0u;
        uint32_t      full_s         = 0u;
        uint64_t      scores_va      = 0ULL;
        if (!skip_idx_query && active_idx_ptr != nullptr) {
            if (const auto lit = active_idx_ptr->layers.find(lid); lit != active_idx_ptr->layers.end()) {
                const auto& lo = lit->second;
                full_s    = lo.full_slots;
                scores_va = lo.scores_va;
                const uint32_t C      = (max_pos < 0) ? 0u : static_cast<uint32_t>(max_pos + 1) / lo.ratio;
                const uint32_t nb     = (C + 7u) / 8u;
                const uint32_t need_n = lo.use_cand ? (8u * std::min(nb, lo.cand)) : C;
                uint32_t       cand_s = 128u;
                if (need_n <= 2048u) {
                    while (cand_s < need_n && cand_s < lo.full_slots) cand_s <<= 1u;
                } else {
                    cand_s = ((need_n + 511u) / 512u) * 512u;
                }
                cand_s = std::min(cand_s, lo.full_slots);
                const uint64_t trimmed_bytes = uint64_t(cand_s) * uint64_t(R) * sizeof(uint16_t);
                if (cand_s < lo.full_slots && (has_device_bf16_ar || trimmed_bytes <= scratch_cap)) {
                    s_act = cand_s;
                }
            }
        }
        const bool trimmed = (!skip_idx_query && s_act > 0u && s_act < full_s && scores_va != 0ULL);

        static const DdBucketKvLayerIndex kEmptyKv{};
        const DdBucketKvLayerIndex& kv_idx   = (li < bidx.kv_layers.size()) ? bidx.kv_layers[li] : kEmptyKv;
        const auto&                 pre_recs = skip_idx_query ? kv_idx.pre_skip : kv_idx.pre_full;
        const auto&                 post_recs = skip_idx_query ? kv_idx.post_skip : kv_idx.post_full;
        const banz::OpDispatchRecord* ar_rec  = skip_idx_query ? nullptr : kv_idx.ar_rec;

        uint64_t ar_va    = scores_va;
        size_t   ar_elems = 0u;
        if (ar_rec != nullptr) {
            if (trimmed) {
                ar_elems = static_cast<size_t>(s_act) * static_cast<size_t>(R);
            } else {
                if (!kv_idx.ar_full_valid) {
                    if (e != nullptr) *e = "direct_decode kv_source: invalid idx_allreduce buffer";
                    return false;
                }
                ar_va    = kv_idx.ar_full_va;
                ar_elems = kv_idx.ar_full_elems;
            }
        }
        const bool ar_ksob_ordered =
            (ar_rec == nullptr || r.cfg == nullptr || r.cfg->world <= 1u || ar_elems == 0u) ||
            (r.roce_ksob.ready() && r.roce_ksob.bf16_wire_ready() &&
             r.roce_ksob.supports_payload(ar_elems * sizeof(uint16_t)));

        auto patch_idx_scores_tpc = [&](::ge::TpcLaunchParams& tp, bool is_score_op) -> bool {
            if (!trimmed) return true;
            bool found = false;
            for (::ge::BlockTpcTensor& t : tp.tensors) {
                if (dd_get_tensor_va(t) == scores_va && t.dim_0_size == full_s && t.dim_1_size == R) {
                    const uint32_t orig_cfg = t.tensor_config;
                    const uint32_t orig_pad = t.padding_value;
                    t = ::ge::make_tpc_tensor_2d(scores_va, ::ge::kTpcDtBf16, s_act, R);
                    t.tensor_config = orig_cfg;
                    t.padding_value = orig_pad;
                    found = true;
                    break;
                }
            }
            if (!found) {
                if (e != nullptr) *e = "direct_decode kv_source: failed to patch trimmed idx_scores tensor";
                return false;
            }
            constexpr uint32_t kTpcs = 24u;
            if (is_score_op) {
                const uint32_t st = s_act / 128u;
                const uint32_t d1 = std::min(R, kTpcs);
                const uint32_t d0 = std::max(1u, kTpcs / d1);
                tp.grid_size[0] = st;
                tp.grid_size[1] = R;
                tp.grid_size[2] = 1u;
                tp.box_size[0]  = std::max(1u, (st + d0 - 1u) / d0);
                tp.box_size[1]  = std::max(1u, (R + d1 - 1u) / d1);
                tp.box_size[2]  = 1u;
            } else {
                tp.grid_size[0] = 1u;
                tp.grid_size[1] = R;
                tp.grid_size[2] = 1u;
                tp.box_size[0]  = 1u;
                tp.box_size[1]  = std::max(1u, (R + kTpcs - 1u) / kTpcs);
                tp.box_size[2]  = 1u;
            }
            return true;
        };

        const uint32_t s_act_key = trimmed ? s_act : 0u;
        const uint8_t  skip_flag = skip_idx_query ? 1u : 0u;
        const uint8_t  pre_flags = static_cast<uint8_t>(skip_flag | (has_custom_rope_pos ? 2u : 0u));

        // Phase 1: Pre-AR CSA compression + Indexer Q/K/score ops in ONE SCAL chain (O(1) direct_map hit).
        if (!pre_recs.empty()) {
            const bool            pre_async = use_async_hooks && !dd_mme_attn_host_stage && ar_ksob_ordered;
            const DdDirectHookKey pre_key{bufs.tpc_bind_key, bs->attn_sram.qr_fp8, R, li, s_act_key,
                                          static_cast<uint8_t>(DdHookKind::kKvPre), pre_flags};
            bool pre_ok = false;
            if (!dd_try_exec_direct_hook(r, pre_key, pre_async, pre_ok, e)) {
                std::vector<::ge::ChainOpSpec> chain_ops;
                chain_ops.reserve(pre_recs.size() + 4u);
                uint8_t last_group = 0xFFu;
                for (const banz::OpDispatchRecord* op : pre_recs) {
                    if (op->op_name == "idx_wq_b") {
                        uint64_t a_va = 0ULL;
                        uint64_t c_va = 0ULL;
                        if (!bufs.mme_addrs_cb || !bufs.mme_addrs_cb(*op, a_va, c_va, e)) return false;
                        // Reuse SRAM-resident `qr_fp8` + `qr_s` emitted by `attn_glue_bf16` Mode 0!
                        if (!dd_append_dense_fp8_op(r, *op, R, bs->attn_sram.qr_fp8, c_va,
                                                    bs->attn_sram.qr_fp8, bs->attn_sram.qr_s,
                                                    ::ge::MmeMemorySpace::SRAM, /*skip_input_quant=*/true,
                                                    chain_ops, last_group, e)) {
                            return false;
                        }
                    } else if (op->op_kind == banz::StepOpKind::MME) {
                        if (!dd_append_bf16_mme_op(r, bufs, *op, chain_ops, last_group, e)) return false;
                    } else if (op->op_kind == banz::StepOpKind::TPC) {
                        ::ge::TpcLaunchParams tp{};
                        if (!dd_bind_tpc_op(bp.driver, bufs, *op, tp, e)) return false;
                        if (has_custom_rope_pos && op->tpc_kernel_name == "rope_tail_bf16" &&
                            tp.tensors.size() >= 2u) {
                            dd_set_tensor_va(tp.tensors[1], ws.rope_pos_va);
                        }
                        if (op->op_name == "idx_score" && !patch_idx_scores_tpc(tp, /*is_score_op=*/true)) return false;
                        dd_append_tpc_op(chain_ops, last_group, std::move(tp));
                    }
                }
                pre_ok = pre_async ? dd_exec_chain_async(r, chain_ops, e, &pre_key)
                                   : dd_exec_chain_sync(r, chain_ops, e, &pre_key);
            }
            if (!pre_ok) return false;
        }

        // Phase 2: Canonical BF16 `idx_allreduce` (never mutates `r.fast_ar_seq`!).
        if (ar_rec != nullptr) {
            if (!dd_allreduce_bf16_safe(r, ar_va, ar_elems, e)) return false;
        }

        // Phase 3: Post-AR `idx_cand_select` / `idx_cand_emit` / `idx_select` / `idx_emit` in ONE SCAL chain.
        if (!post_recs.empty()) {
            const bool            post_async = use_async_hooks && !dd_mme_attn_host_stage;
            const DdDirectHookKey post_key{bufs.tpc_bind_key, 0ULL, R, li, s_act_key,
                                           static_cast<uint8_t>(DdHookKind::kKvPost), skip_flag};
            bool post_ok = false;
            if (!dd_try_exec_direct_hook(r, post_key, post_async, post_ok, e)) {
                std::vector<::ge::ChainOpSpec> chain_ops;
                chain_ops.reserve(post_recs.size());
                uint8_t last_group = 0xFFu;
                for (const banz::OpDispatchRecord* op : post_recs) {
                    if (op->op_kind != banz::StepOpKind::TPC) continue;
                    ::ge::TpcLaunchParams tp{};
                    if (!dd_bind_tpc_op(bp.driver, bufs, *op, tp, e)) return false;
                    if ((op->op_name == "idx_cand_select" || op->op_name == "idx_select") &&
                        !patch_idx_scores_tpc(tp, /*is_score_op=*/false)) {
                        return false;
                    }
                    dd_append_tpc_op(chain_ops, last_group, std::move(tp));
                }
                post_ok = post_async ? dd_exec_chain_async(r, chain_ops, e, &post_key)
                                     : dd_exec_chain_sync(r, chain_ops, e, &post_key);
            }
            if (!post_ok) return false;
        }
        if (dd_mme_attn_host_stage && !dd_stage_mme_attn_key_lists(r, bp, *bs, li, dd_row_slots, e)) {
            return false;
        }
        return true;
    };

    // Hook 4: Target hidden-state tap capture on L37/L38/L39 (`L36.hc`, `L37.hc`, `L38.hc`) for DSpark/MTP.
    // Only bind when `req.has_target_taps` (rank 0 with `tap_sink`), so ranks 1..3 skip unnecessary work.
    if (req.has_target_taps) {
        req.hooks.target_tap_fn = [&r, &bp, &bufs, &plan, &ws, R, use_async_hooks](uint32_t li, std::string* e) -> bool {
            if (r.rank != 0u || !r.tap_sink || li < 37u) return true;
            const size_t tap_idx = static_cast<size_t>(li - 37u);
            const auto&  taps    = bp.driver.tap_buffers();
            if (tap_idx >= taps.size()) return true;
            const act::PlannedBuffer* pb = plan.find(taps[tap_idx]);
            if (pb == nullptr) {
                if (e != nullptr) *e = "direct_decode target_tap: missing tap buffer " + taps[tap_idx];
                return false;
            }
            const uint64_t hc_bytes = uint64_t(R) * uint64_t(r.direct_decode.dims().hc_mult) *
                                      uint64_t(r.direct_decode.dims().hidden_size) * sizeof(uint16_t);
            const uint64_t nbytes   = std::min<uint64_t>(pb->bytes, hc_bytes);
            const uint64_t dst_va   = bp.arena + pb->offset;
            const DdDirectHookKey tap_key{bufs.tpc_bind_key, dst_va, R, li, static_cast<uint32_t>(nbytes),
                                          static_cast<uint8_t>(DdHookKind::kTargetTap), 0u};
            return dd_copy_hbm_tpc(r, bp, dst_va, ws.x_res_va, nbytes, use_async_hooks, e, &tap_key);
        };
    }

    // Hook 5, ONE chain: L39 post-FFN residual update + `final_norm` (`ws.x_res_va`, `ws.pre_mix_va` ->
    // `step.final`) + vocab-sharded `lm_head_sram_shortlist` (`step.final` -> `step.logits` in `bp.arena`).
    req.hooks.after_layers_fn = [&r, &bp, &bufs, &bidx, &ws, lm_hint, R, comm_rx_va,
                                 use_async_hooks](std::string* e) -> bool {
        const bool skip_lm = (lm_hint != nullptr && lm_hint->active && lm_hint->runs.empty() && skip_prefill_lm_head_on());
        if (skip_lm) {
            const DdDirectHookKey skip_key{bufs.tpc_bind_key, comm_rx_va, R, 0u, 0u,
                                           static_cast<uint8_t>(DdHookKind::kAfterSkipLm), 0u};
            bool ok = false;
            if (dd_try_exec_direct_hook(r, skip_key, use_async_hooks, ok, e)) return ok;
            std::vector<::ge::ChainOpSpec> ep_ops;
            ep_ops.reserve(1u);
            uint8_t last_group = 0xFFu;
            if (!dd_append_mhc_post_ffn_op(r, R, comm_rx_va, ep_ops, last_group, e)) return false;
            return use_async_hooks ? dd_exec_chain_async(r, ep_ops, e, &skip_key)
                                   : dd_exec_chain_sync(r, ep_ops, e, &skip_key);
        }
        const bool may_slim = (R >= 64u && lm_hint != nullptr && lm_hint->active && skip_prefill_lm_head_on());
        const DdDirectHookKey full_key{bufs.tpc_bind_key, comm_rx_va, R, 0u, 0u,
                                       static_cast<uint8_t>(DdHookKind::kAfterFull), 0u};
        if (!may_slim) {
            bool ok = false;
            if (dd_try_exec_direct_hook(r, full_key, use_async_hooks, ok, e)) return ok;
        }
        std::vector<::ge::ChainOpSpec> ep_ops;
        ep_ops.reserve(5u);
        uint8_t last_group = 0xFFu;
        if (!dd_append_mhc_post_ffn_op(r, R, comm_rx_va, ep_ops, last_group, e)) return false;
        const banz::OpDispatchRecord* fn_op = bidx.final_norm_op;
        const banz::OpDispatchRecord* lm_op = bidx.lm_head_op;
        if (fn_op == nullptr || lm_op == nullptr) {
            if (e != nullptr) *e = "direct_decode after_layers: missing final_norm or lm_head_sram_shortlist";
            return false;
        }
        ::ge::TpcLaunchParams ftp{};
        if (!dd_bind_tpc_op(bp.driver, bufs, *fn_op, ftp, e)) return false;
        if (ftp.tensors.size() < 5u) {
            if (e != nullptr) *e = "direct_decode final_norm: expected >= 5 tensors";
            return false;
        }
        // The trace binds `pre` to the arena's `last.ffn_pre` (L39's FFN Sinkhorn pre), which only the
        // StepExecutor writes. Direct decode keeps that mix in `ws.pre_mix_va` (written by L39's ffn_prep
        // Sinkhorn), so both the 4-stream state and its collapse mix must come from the workspace.
        dd_set_tensor_va(ftp.tensors[0], ws.x_res_va);
        dd_set_tensor_va(ftp.tensors[1], ws.pre_mix_va);
        dd_append_tpc_op(ep_ops, last_group, std::move(ftp));

        uint64_t lm_a_va = 0ULL;
        uint64_t lm_c_va = 0ULL;
        if (!bufs.mme_addrs_cb || !bufs.mme_addrs_cb(*lm_op, lm_a_va, lm_c_va, e)) return false;
        const uint64_t lm_w_va = dd_resolve_mme_weight_va(bufs, *lm_op);
        if (lm_a_va == 0ULL || lm_w_va == 0ULL || lm_c_va == 0ULL) {
            if (e != nullptr) *e = "direct_decode lm_head: zero tensor VA";
            return false;
        }
        bool used_slim = false;
        if (may_slim) {
            const ::ge::MmeShapeKey& s = lm_op->mme_shape;
            const uint64_t row_a_bytes = uint64_t(s.k) * sizeof(uint16_t);
            const uint64_t row_c_bytes = uint64_t(s.n) * sizeof(float);
            if (s.m == R && s.k > 0u && s.n > 0u && s.batch <= 1u && s.trans_a == 0u && s.trans_b == 1u &&
                s.dtype == ::ge::MmeDType::BF16 && s.out_dtype == ::ge::MmeDType::FP32 &&
                (row_a_bytes % 128u) == 0u && (row_c_bytes % 128u) == 0u) {
                const auto slices = plan_slim_lm_head_slices(s.m, lm_hint->runs);
                if (!slices.empty()) {
                    bool all_ok = true;
                    std::vector<::ge::ChainOpSpec> slim_ops;
                    slim_ops.reserve(slices.size());
                    uint8_t slim_last = last_group;
                    for (const SlimLmHeadSlice& sl : slices) {
                        ::ge::MmeShapeKey key = s;
                        key.m = sl.rows;
                        const ::ge::MmeDescriptorTemplate* tmpl = dd_get_bf16_mme_tmpl(r, key, nullptr);
                        if (tmpl == nullptr) {
                            all_ok = false;
                            break;
                        }
                        ::ge::ChainOpSpec mop{};
                        mop.engine_group = ::ge::kScalGroupMme;
                        mop.wait_before  = dd_wait_mode_for(slim_last);
                        mop.signal_after = true;
                        mop.mme_tmpl     = tmpl;
                        mop.mme_addr_a   = lm_a_va + uint64_t(sl.first_row) * row_a_bytes;
                        mop.mme_addr_b   = lm_w_va;
                        mop.mme_addr_c   = lm_c_va + uint64_t(sl.first_row) * row_c_bytes;
                        slim_ops.push_back(std::move(mop));
                        slim_last = ::ge::kScalGroupMme;
                    }
                    if (all_ok && !slim_ops.empty()) {
                        for (auto& mop : slim_ops) ep_ops.push_back(std::move(mop));
                        last_group = slim_last;
                        used_slim = true;
                    }
                }
            }
        }
        if (!used_slim) {
            if (!dd_append_bf16_mme_op(r, bufs, *lm_op, ep_ops, last_group, e)) return false;
        }
        const DdDirectHookKey* dkey_ptr = used_slim ? nullptr : &full_key;
        return use_async_hooks ? dd_exec_chain_async(r, ep_ops, e, dkey_ptr)
                               : dd_exec_chain_sync(r, ep_ops, e, dkey_ptr);
    };

    std::vector<uint16_t> dd_l0_attn, dd_l0_ffn, dd_l0_xres_a, dd_l0_xres_f, dd_final;
    std::vector<float>    dd_logits, dd_l0_pre;
    struct DdAttnSramSnap {
        double x_norm = -1, qa_kv = -1, q_all = -1, mla_pv = -1, woa = -1, attn_raw = -1, comm_tx = -1;
        size_t tpc_sites = 0;
    } dd_snap{};
    if (do_oracle) {
        req.hooks.debug_phase_fn = [&r, &ws, bs, R, &dd_l0_attn, &dd_l0_ffn, &dd_l0_xres_a, &dd_l0_xres_f,
                                    &dd_l0_pre, &dd_snap](
                                       uint32_t li, const char* phase, uint64_t buf_va, size_t elems) {
            if (r.rank != 0u || li != 0u || buf_va == 0ULL || elems == 0u) return;
            std::string gerr;
            // The kSob AllReduce is an async compute0 CCB that `wait_chain` does not track, and PDMA D2H is not
            // ordered against compute0: retire it first or `comm_rx_hbm_va` reads back the previous contents.
            if (r.roce_ksob.has_inflight()) (void)r.roce_ksob.wait_inflight(kRoceFp32TimeoutMs, &gerr);
            const size_t xres_elems = size_t(R) * 4u * 5120u;
            auto get_bf16_norm = [&](uint64_t va, size_t ne) -> double {
                if (va == 0ULL || ne == 0u) return -1.0;
                std::vector<uint16_t> tmp(ne);
                std::string te;
                if (!r.card.get(va, tmp.data(), ne * sizeof(uint16_t), te)) return -2.0;
                double s = 0.0;
                for (uint16_t h : tmp) {
                    uint32_t u = uint32_t(h) << 16u;
                    float f = 0.0f;
                    std::memcpy(&f, &u, sizeof(f));
                    s += double(f) * double(f);
                }
                return std::sqrt(s);
            };
            if (std::strcmp(phase, "attn_ar") == 0) {
                dd_l0_attn.resize(elems);
                (void)r.card.get(buf_va, dd_l0_attn.data(), elems * sizeof(uint16_t), gerr);
                dd_l0_xres_a.resize(xres_elems);
                (void)r.card.get(ws.x_res_va, dd_l0_xres_a.data(), xres_elems * sizeof(uint16_t), gerr);
                dd_l0_pre.resize(size_t(R) * 4u);
                (void)r.card.get(ws.attn_hc_pre_va, dd_l0_pre.data(), dd_l0_pre.size() * sizeof(float), gerr);
                if (bs != nullptr) {
                    dd_snap.tpc_sites = bs->attn_chains[0].patches.tpc_sites.size();
                    dd_snap.x_norm    = get_bf16_norm(bs->attn_sram.x_norm, 5120u);
                    dd_snap.qa_kv     = get_bf16_norm(bs->attn_sram.qa_kv_raw, 1792u);
                    dd_snap.q_all     = get_bf16_norm(bs->attn_sram.q_all, 8192u);
                    dd_snap.mla_pv    = get_bf16_norm(bs->attn_sram.mla_pv, 8192u);
                    dd_snap.woa       = get_bf16_norm(bs->attn_sram.woa_raw[0], 2048u);
                    dd_snap.attn_raw  = get_bf16_norm(bs->attn_sram.attn_raw, 5120u);
                    dd_snap.comm_tx   = get_bf16_norm(ws.comm_tx_hbm_va, 5120u);
                }
            } else if (std::strcmp(phase, "ffn_ar") == 0) {
                dd_l0_ffn.resize(elems);
                (void)r.card.get(buf_va, dd_l0_ffn.data(), elems * sizeof(uint16_t), gerr);
                dd_l0_xres_f.resize(xres_elems);
                (void)r.card.get(ws.x_res_va, dd_l0_xres_f.data(), xres_elems * sizeof(uint16_t), gerr);
            }
        };
    }

    if (!r.direct_decode.can_handle_request(req)) {
        return false;
    }
    // A kernel reload may bring a route ELF of another generation: drop the published ABI tag (nothing is
    // in flight here), so the first 2-tier launch of this epoch has to prove its kernel again.
    if (const uint64_t k_epoch = r.card.dev().kernel_epoch(); r.direct_decode_live.route_abi_epoch != k_epoch) {
        const uint32_t no_tag = 0u;
        std::string    tag_err;
        if (!r.card.put(ws.dev_route_meta_va + 2u * sizeof(uint32_t), &no_tag, sizeof(no_tag), tag_err)) {
            err = "direct_decode: route ABI tag reset failed: " + tag_err;
            return false;
        }
        r.direct_decode_live.route_abi_epoch = k_epoch;
    }
    r.direct_decode.sync_kernel_epoch(r.card.dev().kernel_epoch());
    r.direct_decode.sync_fast_ar_seq(r.fast_ar_seq);
    dw::DirectDecodeStepStats stats{};
    std::string dd_err;
    const bool ran = r.direct_decode.try_step(req, &stats, &dd_err);
    r.fast_ar_seq = r.direct_decode.fast_ar_seq();
    async_engram_drain_all(r);
    r.deferred_l1_hook  = nullptr;
    r.deferred_l14_hook = nullptr;
    if (!ran) {
        if (!dd_err.empty()) err = std::move(dd_err);
        return false;
    }
    if (do_oracle) {
        oracle_hits.fetch_add(1u, std::memory_order_relaxed);
        const act::PlannedBuffer* log_pb = plan.find("step.logits");
        const act::PlannedBuffer* fin_pb = plan.find("step.final");
        if (r.rank == 0u && log_pb != nullptr && log_pb->bytes >= sizeof(float)) {
            dd_logits.resize(log_pb->bytes / sizeof(float));
            std::string gerr;
            (void)r.card.get(bp.arena + log_pb->offset, dd_logits.data(), log_pb->bytes, gerr);
        }
        if (r.rank == 0u && fin_pb != nullptr && fin_pb->bytes >= sizeof(uint16_t)) {
            dd_final.resize(fin_pb->bytes / sizeof(uint16_t));
            std::string gerr;
            (void)r.card.get(bp.arena + fin_pb->offset, dd_final.data(), fin_pb->bytes, gerr);
        }
        // Run gold StepExecutor on the exact same inputs across all 4 ranks and compare on rank 0!
        std::string gerr;
        if (execute_on(r, bp.driver, bp.arena, in, collective_on(r, bp.driver, bp.arena), gerr, lm_hint)) {
            if (r.rank == 0u) {
                auto bf16_f32 = [](uint16_t h) noexcept -> float {
                    uint32_t u = uint32_t(h) << 16u;
                    float f = 0.0f;
                    std::memcpy(&f, &u, sizeof(f));
                    return f;
                };
                auto norm_bf16 = [&](const std::vector<uint16_t>& v, size_t row0_elems) {
                    double s = 0.0, mx = 0.0;
                    const size_t lim = std::min(v.size(), row0_elems);
                    for (size_t i = 0u; i < lim; ++i) {
                        const double a = bf16_f32(v[i]);
                        s += a * a;
                        mx = std::max(mx, std::abs(a));
                    }
                    return std::pair<double, double>{std::sqrt(s), mx};
                };
                const auto [nx_a, mx_a] = norm_bf16(dd_l0_xres_a, 4u * 5120u);
                const auto [na_a, ma_a] = norm_bf16(dd_l0_attn, 5120u);
                const auto [nx_f, mx_f] = norm_bf16(dd_l0_xres_f, 4u * 5120u);
                const auto [na_f, ma_f] = norm_bf16(dd_l0_ffn, 5120u);
                std::fprintf(stderr,
                             "[DD_ORACLE] real_step max_pos=%d row0: xres_a=%.3f(mx=%.3f) attn_ar=%.3f(mx=%.3f) "
                             "xres_f=%.3f(mx=%.3f) ffn_ar=%.3f(mx=%.3f) pre0=(%.3f,%.3f,%.3f,%.3f)\n"
                             "[DD_ORACLE] L0_attn_pipe sites=%zu x_norm=%.3f qa_kv=%.3f q_all=%.3f mla_pv=%.3f "
                             "woa=%.3f attn_raw=%.3f comm_tx=%.3f\n",
                             max_pos, nx_a, mx_a, na_a, ma_a, nx_f, mx_f, na_f, ma_f,
                             dd_l0_pre.size() >= 4u ? dd_l0_pre[0] : -1.0f,
                             dd_l0_pre.size() >= 4u ? dd_l0_pre[R] : -1.0f,
                             dd_l0_pre.size() >= 4u ? dd_l0_pre[2u * R] : -1.0f,
                             dd_l0_pre.size() >= 4u ? dd_l0_pre[3u * R] : -1.0f,
                             dd_snap.tpc_sites, dd_snap.x_norm, dd_snap.qa_kv, dd_snap.q_all,
                             dd_snap.mla_pv, dd_snap.woa, dd_snap.attn_raw, dd_snap.comm_tx);
                auto cos_bf16_vs_arena = [&](const char* buf_name, const std::vector<uint16_t>& dd_v, size_t n_check) {
                    const act::PlannedBuffer* pb = plan.find(buf_name);
                    if (pb == nullptr || dd_v.empty()) return -9.0;
                    const size_t lim = std::min({n_check, dd_v.size(), size_t(pb->bytes / sizeof(uint16_t))});
                    std::vector<uint16_t> gv(lim);
                    std::string ce;
                    if (!r.card.get(bp.arena + pb->offset, gv.data(), lim * sizeof(uint16_t), ce)) return -8.0;
                    double dot = 0.0, na = 0.0, nb = 0.0;
                    for (size_t i = 0u; i < lim; ++i) {
                        const double a = bf16_f32(dd_v[i]), b = bf16_f32(gv[i]);
                        if (std::isfinite(a) && std::isfinite(b)) { dot += a * b; na += a * a; nb += b * b; }
                    }
                    return (na > 0.0 && nb > 0.0) ? (dot / std::sqrt(na * nb)) : -7.0;
                };
                // The gold arena packs buffers by lifetime (first fit), so every L0 buffer has been reused by a
                // later layer once the gold step returns. Only the end-of-step survivors compare validly.
                std::fprintf(stderr, "[DD_ORACLE] step.final cos=%.6f\n",
                             cos_bf16_vs_arena("step.final", dd_final, dd_final.size()));
                if (log_pb != nullptr && !dd_logits.empty()) {
                    std::vector<float> gold(dd_logits.size());
                    std::string ce;
                    if (r.card.get(bp.arena + log_pb->offset, gold.data(), log_pb->bytes, ce)) {
                        double dot = 0.0, na = 0.0, nb = 0.0, maxd = 0.0;
                        size_t non_finite = 0u;
                        for (size_t i = 0u; i < dd_logits.size(); ++i) {
                            const double a = dd_logits[i], b = gold[i];
                            if (std::isfinite(a) && std::isfinite(b)) {
                                dot += a * b; na += a * a; nb += b * b;
                                maxd = std::max(maxd, std::abs(a - b));
                            } else {
                                ++non_finite;
                            }
                        }
                        const double cos = (na > 0.0 && nb > 0.0) ? (dot / std::sqrt(na * nb)) : 0.0;
                        std::fprintf(stderr,
                                     "[DD_ORACLE] step.logits cos=%.6f max_diff=%.4f dd_norm=%.3f gold_norm=%.3f "
                                     "non_finite=%zu\n",
                                     cos, maxd, std::sqrt(na), std::sqrt(nb), non_finite);
                    }
                }
                std::fflush(stderr);
            }
        }
    }
    if (stats.tp4_pp_layers > 0u && !r.direct_decode_live.tp4_pp_logged) {
        r.direct_decode_live.tp4_pp_logged = true;
        if (r.rank == 0u) {
            std::fprintf(stderr, "[DIRECT] tp4_pingpong=on rows=%u active=%zu layers=%u route_reads=%u\n",
                         R, l.at.size(), stats.tp4_pp_layers, stats.route_reads);
        }
    }
    if (stats.ep4_pp_layers > 0u) {
        if (r.direct_decode_live.ep4_pp_overflow_flag_va != 0ULL) {
            if (use_async_hooks) {
                std::string werr;
                (void)r.card.dev().wait_chain(&werr, 5000.0);
            }
            int32_t     ep4_ovf = 0;
            std::string ovf_err;
            const bool  read_ok  = r.card.get(r.direct_decode_live.ep4_pp_overflow_flag_va, &ep4_ovf,
                                              sizeof(ep4_ovf), ovf_err);
            const bool  local_ok = read_ok && (ep4_ovf == 0);
            if (!local_ok) {
                std::fprintf(stderr,
                             "[WARN] ep4_pingpong overflow on rank=%u (n_active > k_sram); failing closed to fallback\n",
                             r.rank);
            }
            bool all_ok = local_ok;
            if (auto mesh = cp4_mesh_of(r.cfg); mesh != nullptr) {
                std::string bwhy;
                all_ok = mesh->barrier_all_ok(r.rank, local_ok, &bwhy);
            }
            if (!all_ok) {
                // Always clear sticky overflow latch so subsequent steps stay on fast primary k_sram.
                // Only permanently promote to wider fallback k_sram when opted in (`BANZ_DSV41_DD_EP4_PP_FALLBACK_LATCH=1`).
                const int32_t zero_ovf = 0;
                std::string zerr;
                (void)r.card.put(r.direct_decode_live.ep4_pp_overflow_flag_va, &zero_ovf, sizeof(zero_ovf), zerr);
                if (dw::dd_env_flag("BANZ_DSV41_DD_EP4_PP_FALLBACK_LATCH", false) &&
                    r.direct_decode_live.ep4_pp_fb_on && !r.direct_decode.ep4_pingpong_using_fallback(R)) {
                    if (r.direct_decode.promote_ep4_pingpong_to_fallback(R) && r.rank == 0u) {
                        std::fprintf(stderr,
                                     "[INFO] ep4_pingpong promoted bucket R=%u to fallback k_sram tier after spike\n",
                                     R);
                    }
                }
                return false;
            }
        }
        if (!r.direct_decode_live.ep4_pp_logged) {
            r.direct_decode_live.ep4_pp_logged = true;
            if (r.rank == 0u) {
                std::fprintf(stderr, "[DIRECT] ep4_pingpong=on rows=%u active=%zu layers=%u route_reads=%u\n",
                             R, l.at.size(), stats.ep4_pp_layers, stats.route_reads);
            }
        }
    }
    if (stats.vmoe_a2_layers > 0u && !r.direct_decode_live.vmoe_a2_logged) {
        r.direct_decode_live.vmoe_a2_logged = true;
        if (r.rank == 0u) {
            std::fprintf(stderr, "[DIRECT] vmoe_a2=on rows=%u layers=%u shared_tp4=%d route_reads=%u\n",
                         R, stats.vmoe_a2_layers, r.direct_decode_live.shared_tp4_on ? 1 : 0, stats.route_reads);
        }
    }
    if (stats.vmoe_layers > 0u && !r.direct_decode_live.vmoe_logged) {
        r.direct_decode_live.vmoe_logged = true;
        if (r.rank == 0u) {
            std::fprintf(stderr, "[DIRECT] vmoe=on layout=%s rows=%u layers=%u route_reads=%u\n",
                         r.direct_decode.vmoe_layout_name(), R, stats.vmoe_layers, stats.route_reads);
        }
    }
    // Every rank prints its own line: the routed tile counts (`n_used_*`) differ per rank, and the slowest
    // rank's count is what separates the fixed MoE cost of a layer from its per-expert cost.
    if (sl_prof) {
        std::fprintf(stderr,
                     "[PROF_DD] rank=%u b=%u rows=%zu tot_ms=%.3f attn_ms=%.3f moe_ms=%.3f ar_ms=%.3f hooks_ms=%.3f "
                     "ar=%s ksob_ring128=%d ksob_wrap_waits=%llu attn_patch_us=%.1f moe_patch_us=%.1f n_used_min=%u n_used_max=%u n_used_sum=%u "
                     "route_reads=%u tp4_pp_layers=%u ep4_pp_layers=%u vmoe_layers=%u vmoe_a2_layers=%u shared_tp4=%d mme_attn_layers=%u rmw_chains=%u host_drains=%u mid_drains=%u warm_entries=%u "
                     "hook_chains_reused=%llu hook_chains_staged=%llu\n",
                     r.rank, R, l.at.size(), stats.step_us / 1000.0, stats.attn_us / 1000.0, stats.moe_us / 1000.0,
                     stats.ar_us / 1000.0, stats.hooks_us / 1000.0,
                     (stats.fast_ar_calls > 0u) ? "fast_ar" : "roce_ksob",
                     r.roce_ksob.small_ring128_active() ? 1 : 0,
                     static_cast<unsigned long long>(r.roce_ksob.ring_telemetry().ring_wrap_waits),
                     stats.attn_patch_us, stats.moe_patch_us, stats.n_used_min, stats.n_used_max, stats.n_used_sum,
                     stats.route_reads, stats.tp4_pp_layers, stats.ep4_pp_layers, stats.vmoe_layers, stats.vmoe_a2_layers,
                     r.direct_decode_live.shared_tp4_on ? 1 : 0, stats.mme_attn_layers,
                     stats.rmw_moe_chains_run, stats.host_drains, stats.rmw_mid_drains, stats.warm_entry_chains,
                     static_cast<unsigned long long>(r.direct_decode_live.hook_chains.hits),
                     static_cast<unsigned long long>(r.direct_decode_live.hook_chains.misses));
    }
    return true;
}

// One launch on its bucket's plan (a one row bucket on the one row plan): tables, seq_meta and lists, step inputs,
// the live step with one collective a layer for every row, the tap sink when set, then the wanted rows' logits.
inline bool step_launch(Rank& r, const BatchRow* rows, const Launch& l, std::vector<std::vector<float>>& out,
                        std::string& err, std::vector<RankArgmax>* argmax_out = nullptr,
                        std::vector<RankTopkRow>* topk_out = nullptr, const Launch* next_l = nullptr,
                        const BatchRow* next_rows = nullptr) {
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
    std::vector<uint32_t> tree_metas;
    bool                  has_tree_meta = false;
    for (size_t j = 0; j < l.at.size(); ++j) {
        if (rows[l.at[j]].tree_meta != 0u) {
            has_tree_meta = true;
            break;
        }
    }
    const bool defer_meta_h2d =
        dw::mme_attn_on() && l.bucket >= 256u && r.cfg != nullptr && r.cfg->indexer && !has_tree_meta;
    if (has_tree_meta) {
        tree_metas.assign(l.bucket, 0u);
        for (size_t j = 0; j < l.at.size(); ++j) tree_metas[j] = rows[l.at[j]].tree_meta;
    }
    if (!write_batch_meta(r, *b, launch_positions(rows, l), err, defer_meta_h2d,
                          has_tree_meta ? &tree_metas : nullptr)) {
        return false;
    }
    const auto t2 = do_p ? clk::now() : t0;
    if (!batch_inputs(r, rows, l, b->driver.activation_plan(), in, err, next_rows, next_l)) return false;
    const auto t3 = do_p ? clk::now() : t0;
    LmHeadHint lm_hint{};
    if (skip_prefill_lm_head_on()) {
        lm_hint.active = true;
        lm_hint.runs   = logit_runs(rows, l, argmax_out != nullptr, topk_out != nullptr);
    }
    bool has_custom_rope_pos = false;
    const std::vector<int32_t> rope_pos = launch_rope_positions(rows, l, has_custom_rope_pos);
    std::string dd_err;
    const bool ran_direct_decode = try_step_launch_direct_decode(
        r, *b, in, rows, l, lm_hint.active ? &lm_hint : nullptr, has_tree_meta, has_custom_rope_pos,
        has_custom_rope_pos ? &rope_pos : nullptr, dd_err);
    if (!ran_direct_decode && !dd_err.empty()) {
        err = std::move(dd_err);
        if (r.rank == 0u && r.reduce != nullptr) SharedEngramState::for_crew(r.reduce)->join_prefetch();
        return false;
    }
    std::vector<std::pair<uint32_t, const uint16_t*>> batch_vis;
    for (size_t j = 0u; j < l.at.size(); ++j) {
        if (rows[l.at[j]].embed != nullptr) batch_vis.emplace_back(static_cast<uint32_t>(j), rows[l.at[j]].embed);
    }
    if (!ran_direct_decode &&
        !execute_on(r, b->driver, b->arena, in, collective_on(r, b->driver, b->arena), err,
                    lm_hint.active ? &lm_hint : nullptr,
                    has_custom_rope_pos ? &rope_pos : nullptr, has_tree_meta,
                    batch_vis.empty() ? nullptr : &batch_vis)) {
        if (r.rank == 0u && r.reduce != nullptr) SharedEngramState::for_crew(r.reduce)->join_prefetch();
        return false;
    }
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

// Forward declaration for CP4 prefill lead/tail TP4 remainder handoff.
inline bool step_batched(Rank& r, const BatchRow* rows, size_t n, uint32_t padded, std::vector<std::vector<float>>& out,
                         std::string& err, std::vector<RankArgmax>* argmax_out = nullptr,
                         std::vector<RankTopkRow>* topk_out = nullptr,
                         const BatchRow* next_hint_rows = nullptr, size_t next_hint_n = 0u);

// ---- Concrete Live Gaudi 2 CP4 Prefill Execution (`BANZ_DSV41_CP4_PREFILL=1`) ----

inline std::vector<dw::Cp4LayerKvTarget> cp4_build_kv_targets(const Rank& r, const dw::Cp4ModelDims& dims) {
    std::vector<dw::Cp4LayerKvTarget> targets(dims.num_layers);
    for (size_t i = 0u; i < r.views.kv.size(); ++i) {
        const dw::DenseKvVa& kv = r.views.kv[i];
        if (kv.layer < 0 || static_cast<uint32_t>(kv.layer) >= dims.num_layers) continue;
        dw::Cp4LayerKvTarget& t = targets[static_cast<size_t>(kv.layer)];
        t.layer              = kv.layer;
        t.kv_source          = kv.kv_source;
        t.kv_row             = kv.kv_row;
        t.window             = kv.window;
        t.ring               = kv.ring;
        t.ratio              = kv.ratio;
        t.read_ratio         = kv.read_ratio;
        t.pool_rows_per_slot = r.pool.rows;
        t.max_slots          = slots_of(r);
        t.kv_block_tokens    = ::ge::kDsv41KvBlockTokens;
        t.pool_va            = kv.pool_va;
        t.cache_va           = kv.cache_va;
        if (i < r.pool.write.size()) t.write_block_table = r.pool.write[i];
    }
    for (const dw::IndexerVa& x : r.views.indexer) {
        if (x.layer < 0 || static_cast<uint32_t>(x.layer) >= dims.num_layers) continue;
        dw::Cp4LayerKvTarget& t = targets[static_cast<size_t>(x.layer)];
        t.idx_key_source      = x.key_source;
        t.idx_ratio           = x.ratio;
        t.idx_head_dim        = x.head_dim;
        t.idx_blocks_per_slot = x.blocks;
        t.idx_keys_va         = x.keys_va;
    }
    for (const dw::CompressorTailsVa& ct : r.views.tails) {
        if (ct.layer < 0 || static_cast<uint32_t>(ct.layer) >= dims.num_layers) continue;
        dw::Cp4LayerKvTarget& t = targets[static_cast<size_t>(ct.layer)];
        t.tail_ring      = ct.ring;
        t.kv_state_va    = ct.kv_state_va;
        t.score_state_va = ct.score_state_va;
    }
    return targets;
}

inline bool cp4_bind_tpc_op(dw::RankDriver& drv, const banz::LiveStepBuffers& bufs,
                            const banz::OpDispatchRecord& rec, ::ge::TpcLaunchParams& out_p, std::string* err) {
    const ::ge::TpcKernelSlot* slot = drv.executor().tpc_registry().find(rec.tpc_kernel_name);
    if (slot == nullptr) {
        if (err != nullptr) *err = "cp4: TPC kernel not loaded: " + rec.tpc_kernel_name;
        return false;
    }
    out_p                    = ::ge::TpcLaunchParams{};
    out_p.kernel_text_hbm_va = slot->hbm_va;
    out_p.small_vlm          = slot->image.small_vlm;
    out_p.code_hash          = (slot->code_hash != 0ULL) ? slot->code_hash : slot->fnv1a_hash;
    out_p.grid_size[0]       = rec.tpc_grid_x;
    out_p.box_size[0]        = 1u;
    if (!bufs.tpc_params_cb || !bufs.tpc_params_cb(rec, out_p, err)) return false;
    return true;
}

inline bool cp4_check_chain_vas(const ::ge::DirectScalCard& dev, const std::vector<::ge::ChainOpSpec>& ops,
                                std::string* err) {
    const auto sram = dev.query_sram_window();
    const uint64_t sram_end = sram.has_value() ? (sram->base + sram->bytes) : 0ULL;
    auto bad_va = [&](uint64_t va) noexcept -> bool {
        if (va == 0ULL) return true;
        if (va >= 0x1001000000000000ULL && va < 0x1001040000000000ULL) return true;
        if (sram.has_value() && va >= sram->base && va >= sram_end && va < 0x1001600000000000ULL) return true;
        return false;
    };
    for (size_t i = 0u; i < ops.size(); ++i) {
        const auto& op = ops[i];
        if (op.engine_group == ::ge::kScalGroupMme) {
            if (bad_va(op.mme_addr_a) || bad_va(op.mme_addr_b) || bad_va(op.mme_addr_c)) {
                std::fprintf(stderr, "[VA_GUARD] cp4 MME op[%zu/%zu] bad VA: A=0x%llx B=0x%llx C=0x%llx sram_end=0x%llx\n",
                             i, ops.size(), (unsigned long long)op.mme_addr_a, (unsigned long long)op.mme_addr_b,
                             (unsigned long long)op.mme_addr_c, (unsigned long long)sram_end);
                std::fflush(stderr);
                if (err != nullptr) *err = "cp4 VA_GUARD rejected bad MME VA";
                return false;
            }
        } else if (op.engine_group == ::ge::kScalGroupTpc) {
            for (size_t ti = 0u; ti < op.tpc.tensors.size(); ++ti) {
                const auto& t = op.tpc.tensors[ti];
                const uint64_t va = uint64_t(t.base_addr_low) | (uint64_t(t.base_addr_high) << 32u);
                if (bad_va(va)) {
                    std::fprintf(stderr, "[VA_GUARD] cp4 TPC op[%zu/%zu] t[%zu] bad VA=0x%llx d=(%u,%u,%u,%u) sram_end=0x%llx\n",
                                 i, ops.size(), ti, (unsigned long long)va, t.dim_0_size, t.dim_1_size, t.dim_2_size,
                                 t.dim_3_size, (unsigned long long)sram_end);
                    std::fflush(stderr);
                    if (err != nullptr) *err = "cp4 VA_GUARD rejected bad TPC VA";
                    return false;
                }
            }
        }
    }
    return true;
}

inline bool cp4_exec_chain_sync(::ge::DirectScalCard& dev, const std::vector<::ge::ChainOpSpec>& ops,
                                std::string* err) {
    if (ops.empty()) return true;
    if (!cp4_check_chain_vas(dev, ops, err)) return false;
    ::ge::ChainBuildOptions copts{};
    copts.in_chain_sob_reset           = true;
    copts.enable_qman_delta_compaction = false;
    copts.enable_qman_compaction       = true;
    return dev.launch_temp_chain_sync(ops, copts, err, 10000.0);
}

inline bool cp4_append_dense_fp8(Rank& r, const dw::DenseFp8Cache::WeightEntry& we,
                                 const dw::DenseFp8Cache::DispatchArgs& dargs,
                                 std::vector<::ge::ChainOpSpec>& ops, std::string* err) {
    const uint32_t need_k = std::max<uint32_t>(r.dense_fp8.max_k, std::max<uint32_t>(1u, we.groups) * we.k);
    if ((dargs.a_f8_va == 0ULL || dargs.row_scale_va == 0ULL) &&
        !r.dense_fp8.ensure_scratch(r.card.dev(), dargs.rows, need_k, err)) {
        return false;
    }
    return r.dense_fp8.append_gemm_ops(we, dargs, ops, err);
}

inline const ::ge::MmeDescriptorTemplate* cp4_get_bf16_mme_tmpl(Rank& r, dw::RankDriver& drv,
                                                                const ::ge::MmeShapeKey& shape, std::string* err) {
    uint64_t hk = 14695981039346656037ULL;
    auto mix = [&](uint64_t v) noexcept { hk ^= v; hk *= 1099511628211ULL; };
    mix(shape.m); mix(shape.k); mix(shape.n); mix(shape.batch);
    mix(static_cast<uint64_t>(shape.dtype) | (static_cast<uint64_t>(shape.out_dtype) << 8u) |
        (static_cast<uint64_t>(shape.trans_a) << 16u) | (static_cast<uint64_t>(shape.trans_b) << 24u) |
        (static_cast<uint64_t>(shape.batch_interleaved ? 1u : 0u) << 32u));
    if (const auto it = r.cp4_live.bf16_mme_tmpls.find(hk); it != r.cp4_live.bf16_mme_tmpls.end()) {
        return &it->second;
    }
    if (const auto tmpl = drv.executor().mme_cache().lookup(shape); tmpl.has_value()) {
        return &r.cp4_live.bf16_mme_tmpls.emplace(hk, *tmpl).first->second;
    }
    ::ge::NativeMmeOptions opts{};
    opts.mem_a           = ::ge::MmeMemorySpace::HBM;
    opts.mem_b           = ::ge::MmeMemorySpace::HBM;
    opts.mem_c           = ::ge::MmeMemorySpace::HBM;
    opts.enable_sb_reuse = true;
    auto res = ::ge::compile_gaudi2_mme_descriptor(shape, opts);
    if (res.ok && !res.tmpl.descs.empty()) {
        return &r.cp4_live.bf16_mme_tmpls.emplace(hk, std::move(res.tmpl)).first->second;
    }
    if (err != nullptr) *err = "cp4: failed to synthesize BF16 MME template";
    return nullptr;
}

inline bool cp4_append_bf16_mme(Rank& r, dw::RankDriver& drv, const ::ge::MmeShapeKey& shape,
                                uint64_t a_va, uint64_t b_va, uint64_t c_va, ::ge::ChainBarrierMode wait,
                                std::vector<::ge::ChainOpSpec>& ops, std::string* err) {
    const ::ge::MmeDescriptorTemplate* tmpl = cp4_get_bf16_mme_tmpl(r, drv, shape, err);
    if (tmpl == nullptr) return false;
    ::ge::ChainOpSpec mop{};
    mop.engine_group = ::ge::kScalGroupMme;
    mop.wait_before  = wait;
    mop.signal_after = true;
    mop.mme_tmpl     = tmpl;
    mop.mme_addr_a   = a_va;
    mop.mme_addr_b   = b_va;
    mop.mme_addr_c   = c_va;
    ops.push_back(std::move(mop));
    return true;
}

inline std::array<dw::MmeAttnPlanIndex, dw::kCp4WorldSize>* cp4_ensure_ma_plans(
    Rank& r, BucketPlan& bp, banz::LiveStepBuffers& bufs) {
    if (!dw::mme_attn_on()) return nullptr;
    auto& dev = r.card.dev();
    const uint32_t b_rows = bp.driver.rows();
    const uint64_t epoch  = dev.kernel_epoch();
    auto it = r.cp4_live.ma_plans.find(b_rows);
    if (it != r.cp4_live.ma_plans.end() && it->second[0].usable && it->second[0].epoch == epoch) {
        return &it->second;
    }
    dw::MmeAttnPlanIndex* base = r.mme_attn.plan_for(dev, bp.driver, bp.arena, bufs, r.cfg->elfs, r.rank);
    if (base == nullptr || !base->usable) return nullptr;
    std::array<dw::MmeAttnPlanIndex, dw::kCp4WorldSize> arr{};
    const auto& wb = r.cp4_prefill.weight_bank();
    const uint32_t loc_h = r.cp4_prefill.dims().local_heads(dw::kCp4WorldSize);
    for (uint32_t s = 0u; s < dw::kCp4WorldSize; ++s) {
        arr[s] = *base;
        // Silicon law: keep MME FlashAttention strictly BF16 (`BANZ_DSV41_MME_ATTN_FP8=0`).
        arr[s].fp8_usable         = false;
        arr[s].fp8_pv_usable      = false;
        arr[s].deep_fp8_usable    = false;
        arr[s].deep_fp8_pv_usable = false;
        for (auto& [lid, lp] : arr[s].layers) {
            if (lid >= 0 && static_cast<size_t>(lid) < wb.layers.size()) {
                const uint64_t sink_va = wb.layers[static_cast<size_t>(lid)].attn_sink_all_f32 +
                                         uint64_t(s) * uint64_t(loc_h) * sizeof(float);
                lp.attn_sink_t.base_addr_low  = static_cast<uint32_t>(sink_va & 0xFFFFFFFFULL);
                lp.attn_sink_t.base_addr_high = static_cast<uint32_t>(sink_va >> 32u);
            }
        }
    }
    return &r.cp4_live.ma_plans.insert_or_assign(b_rows, std::move(arr)).first->second;
}

static_assert(static_cast<uint8_t>(dw::Cp4Wait::kNone) == static_cast<uint8_t>(::ge::ChainBarrierMode::kNone) &&
                  static_cast<uint8_t>(dw::Cp4Wait::kTpc) == static_cast<uint8_t>(::ge::ChainBarrierMode::kWaitTpc) &&
                  static_cast<uint8_t>(dw::Cp4Wait::kMme) == static_cast<uint8_t>(::ge::ChainBarrierMode::kWaitMme),
              "Cp4Wait must keep the chain compiler's barrier values");

inline constexpr ::ge::ChainBarrierMode cp4_barrier_mode(dw::Cp4Wait w) noexcept {
    return static_cast<::ge::ChainBarrierMode>(static_cast<uint8_t>(w));
}

// What `plan_cp4_index_scores` reads for the index-source layer ops `lo` and one rank's rows: the bucket plan's
// compiled score slots, the 4-plane scratch pool (`moe_acc_f32_va`, as large as the workspace sized it from its
// clamped `max_tp_per_rank`), and the rows a slot's index key pool holds when the layer owns one (`kv`).
inline dw::Cp4IndexScoreInputs cp4_index_score_inputs(const Rank& r, const ActiveIdxLayerOps& lo,
                                                      const dw::Cp4LayerKvTarget& kv, uint32_t pos_beg,
                                                      uint32_t tp_per_rank) {
    const dw::Cp4Workspace& ws = r.cp4_prefill.workspace();
    dw::Cp4IndexScoreInputs in{};
    in.pos_beg        = pos_beg;
    in.tp_per_rank    = tp_per_rank;
    in.bucket_rows    = lo.rows;
    in.ratio          = lo.ratio;
    in.use_cand       = lo.use_cand;
    in.cand_blocks    = lo.cand;
    in.full_slots     = lo.full_slots;
    in.pool_base_va   = ws.moe_acc_f32_va;
    in.pool_cap_bytes = (ws.moe_acc_f32_bytes != 0ULL)
                            ? ws.moe_acc_f32_bytes
                            : (uint64_t(dw::kCp4WorldSize) * ws.max_tp_per_rank *
                               r.cp4_prefill.dims().hidden_size * sizeof(float));
    in.key_rows_per_slot = kv.index_key_rows_per_slot();
    in.tight_512_slots   = r.cp4_prefill.config().tight_idx_slots;
    in.tpc_cores         = banz::kG2DefaultTpcCores;
    return in;
}

// The `[full_slots, rows]` scores tensor of a bound `idx_score` launch (the one step 7b points at a head-shard
// plane), or nullptr when the launch binds none.
inline ::ge::BlockTpcTensor* cp4_find_scores_tensor(::ge::TpcLaunchParams& score, const ActiveIdxLayerOps& lo) {
    for (::ge::BlockTpcTensor& t : score.tensors) {
        const uint64_t tva = uint64_t(t.base_addr_low) | (uint64_t(t.base_addr_high) << 32u);
        if (tva == lo.scores_va && t.dim_0_size == lo.full_slots && t.dim_1_size == lo.rows) return &t;
    }
    return nullptr;
}

// Whether every index-source layer of bucket plan `bp` can run this rank's score launch for `rd`: its plan
// holds, and its bound launch has the scores tensor step 7b retargets. A refusal here is taken before any KV
// row is written, so the request falls back to TP4 prefill untouched.
inline bool cp4_index_scores_plannable(Rank& r, BucketPlan& bp, const dw::Cp4RoundSpan& rd,
                                       const std::vector<dw::Cp4LayerKvTarget>& kv_targets, std::string& why) {
    if (!r.cfg->indexer) return true;
    const ActiveIdxPlanIndex&    idx  = r.active_idx.index_for(bp.driver, bp.arena);
    const banz::LiveStepBuffers& bufs = bp.driver.step_buffers(bp.arena);
    for (const auto& [lid, lo] : idx.layers) {
        if (lid < 0 || static_cast<size_t>(lid) >= kv_targets.size()) continue;
        const std::string at = " (layer " + std::to_string(lid) + ")";
        const dw::Cp4IndexScorePlan sp = dw::plan_cp4_index_scores(cp4_index_score_inputs(
            r, lo, kv_targets[static_cast<size_t>(lid)], rd.rank_start_pos(r.rank), rd.tp_per_rank));
        if (!sp.ok) {
            why = sp.why + at;
            return false;
        }
        ::ge::TpcLaunchParams score{};
        if (!cp4_bind_tpc_op(bp.driver, bufs, *lo.score, score, &why)) {
            why += at;
            return false;
        }
        if (cp4_find_scores_tensor(score, lo) == nullptr) {
            why = "cp4 idx: idx_score binds no [full_slots, rows] scores tensor" + at;
            return false;
        }
    }
    return true;
}

// Coalesced row-scatter copy into standard TP4 KV pool or window ring (merges adjacent HBM rows into 1 copy).
inline bool cp4_scatter_rows_coalesced(Rank& r, uint64_t src_base_va, uint32_t n_rows, uint64_t row_bytes,
                                       const std::function<uint64_t(uint32_t)>& dst_va_of, std::string* err) {
    uint32_t i = 0u;
    while (i < n_rows) {
        const uint64_t d0 = dst_va_of(i);
        if (d0 == 0ULL) {
            ++i;
            continue;
        }
        uint32_t j = i + 1u;
        while (j < n_rows && dst_va_of(j) == d0 + uint64_t(j - i) * row_bytes) {
            ++j;
        }
        const uint64_t src_va = src_base_va + uint64_t(i) * row_bytes;
        const uint64_t bytes  = uint64_t(j - i) * row_bytes;
        if (!cp4_copy_hbm(r, d0, src_va, bytes, err)) return false;
        i = j;
    }
    return true;
}

// 1x Global EP4 Routed MoE pass: runs this rank's 96 local experts ONCE across ALL `4 * Tp` global tokens
// via `CompactMoE` Tight-M (`M=8..256`), gathering directly from `all_x_fp8_va` + `all_xs_va` and writing
// canonical ascending-expert-id BF16 partials to `moe_all_bf16_va`.
inline bool cp4_run_global_moe_ep4(Rank& r, BucketPlan& bp, dw::CompactMoePlanIndex& cmp, uint32_t li,
                                   const dw::Cp4RoundSpan& round, uint64_t all_x_fp8_va, uint64_t all_xs_va,
                                   uint64_t all_topk_ids_va, uint64_t all_topk_w_va, uint64_t moe_all_bf16_va,
                                   std::string* err) {
    auto& dev = r.card.dev();
    const auto lit = cmp.layers.find(static_cast<int32_t>(li));
    if (lit == cmp.layers.end() || !cmp.use_fp8 || !cmp.tight_m_ready ||
        !r.compact_moe.fp8_scales.has_layer(static_cast<int32_t>(li))) {
        if (err != nullptr) *err = "cp4_moe: CompactMoE FP8 Tight-M plan unavailable on layer " + std::to_string(li);
        return false;
    }
    const dw::CompactMoeLayerPlan& lp = lit->second;
    const uint32_t n_all   = round.round_tokens;
    const uint32_t top_k   = lp.top_k;
    const uint32_t n_local = lp.n_local;
    const uint32_t hidden  = lp.hidden;
    const uint32_t inter   = lp.inter;
    const size_t   n_tk    = size_t(n_all) * size_t(top_k);
    const size_t   ids_b   = n_tk * sizeof(int32_t);
    const size_t   w_b     = n_tk * sizeof(float);

    std::vector<int32_t> h_ids(n_tk);
    std::vector<float>   h_w(n_tk);
    if (!r.card.get(all_topk_ids_va, h_ids.data(), ids_b, *err) ||
        !r.card.get(all_topk_w_va, h_w.data(), w_b, *err)) {
        return false;
    }

    std::vector<uint32_t> counts(n_local, 0u);
    std::vector<dw::TightMRoutedItem> routed(n_tk);
    const uint32_t n_routed = dw::collect_tight_m_routed_into(
        h_ids.data(), h_w.data(), n_all, top_k, cmp.owner.rank, cmp.owner.world, n_local, counts.data(), routed.data());

    if (n_routed == 0u) {
        return zero_device(r, moe_all_bf16_va, uint64_t(n_all) * hidden * sizeof(uint16_t), *err);
    }

    const ::ge::TpcKernelSlot* comb_slot = bp.driver.executor().tpc_registry().find("banz_dsv4_moe_combine_f32");
    if (comb_slot == nullptr || r.compact_moe.gather_va == 0ULL || !r.cp4_live.bf16_reduce_kern.valid()) {
        if (err != nullptr) *err = "cp4_moe: missing combine/gather/bf16_reduce kernel";
        return false;
    }
    const uint64_t comb_va   = comb_slot->hbm_va;
    const uint64_t comb_hash = (comb_slot->code_hash != 0ULL) ? comb_slot->code_hash : comb_slot->fnv1a_hash;
    const bool     comb_svlm = comb_slot->image.small_vlm;
    const uint8_t  tmask     = static_cast<uint8_t>(cmp.tight_m_mask & dw::kTightMNoM4Mask);

    // Partition [0..n_local) into minimal contiguous expert waves fitting in `lp.cap` (1-2 waves; every expert read 1x!).
    auto est_padded = [&](uint32_t c) noexcept -> uint32_t {
        if (c == 0u) return 0u;
        uint32_t tot = 0u;
        uint32_t rem = c;
        while (rem > 0u) {
            const uint32_t take = std::min<uint32_t>(rem, 256u);
            uint32_t bkt = 256u;
            for (int bi = 0; bi < int(dw::kTightMBucketCount); ++bi) {
                if ((tmask & (1u << bi)) != 0u && dw::kTightMBuckets[bi] >= take) {
                    bkt = dw::kTightMBuckets[bi];
                    break;
                }
            }
            tot += bkt;
            rem -= take;
        }
        return tot;
    };

    const uint64_t up_scale_base = r.compact_moe.fp8_scales.up_scale_va(static_cast<int32_t>(li), 0u);
    const uint32_t up_scale_str  = static_cast<uint32_t>(r.compact_moe.fp8_scales.up_scale_stride / sizeof(float));
    const uint64_t dn_scale_base = r.compact_moe.fp8_scales.w2_scale_va(static_cast<int32_t>(li), 0u);
    const uint32_t dn_scale_str  = static_cast<uint32_t>(r.compact_moe.fp8_scales.dn_scale_stride / sizeof(float));
    const auto&    ws            = r.cp4_prefill.workspace();

    const uint64_t b0 = lp.up_bank_vas.size() >= 2u ? lp.up_bank_vas[0] : 0ULL;
    const uint64_t b1 = lp.up_bank_vas.size() >= 2u ? lp.up_bank_vas[1] : 0ULL;
    const uint64_t up_tile_b = (lp.up_quad_tile_bytes != 0ULL)
                                   ? lp.up_quad_tile_bytes
                                   : dw::detail::align_up_256(uint64_t(hidden) * uint64_t(inter));
    const bool up_quad_ok = lp.has_up_slot1 || lp.has_up_fast_slot1 || lp.has_up_dual_slot1;
    const uint64_t up_slots[4] = {b0, b1, up_quad_ok ? (b0 + up_tile_b) : b0, up_quad_ok ? (b1 + up_tile_b) : b1};

    const uint64_t dn_b0 = lp.down_bank_vas.size() >= 2u ? lp.down_bank_vas[0] : b0;
    const uint64_t dn_b1 = lp.down_bank_vas.size() >= 2u ? lp.down_bank_vas[1] : b1;
    const uint64_t dn_tile_b = (lp.dn_quad_tile_bytes != 0ULL)
                                   ? lp.dn_quad_tile_bytes
                                   : dw::detail::align_up_256(uint64_t(inter) * uint64_t(hidden));
    const bool dn_quad_ok = lp.has_dn_fast_quad || lp.has_dn_quad_slots;
    const uint64_t dn_slots[4] = {dn_b0, dn_b1, dn_quad_ok ? (dn_b0 + dn_tile_b) : dn_b0,
                                  dn_quad_ok ? (dn_b1 + dn_tile_b) : dn_b1};

    uint32_t e_beg = 0u;
    uint32_t wave_idx = 0u;
    dw::TightMPackPlan wplan{};
    std::vector<uint32_t> wcounts(n_local, 0u);
    std::vector<uint32_t> write_cur(n_local, 0u);
    std::vector<int32_t>  bkt_tok;
    std::vector<float>    bkt_w;
    std::vector<int32_t>  bkt_exp;
    std::vector<int32_t>  slot_row(n_tk, -1);
    std::vector<::ge::ChainOpSpec> ops;

    while (e_beg < n_local) {
        while (e_beg < n_local && counts[e_beg] == 0u) ++e_beg;
        if (e_beg >= n_local) break;

        uint32_t e_end = e_beg;
        uint32_t acc_p = 0u;
        std::fill(wcounts.begin(), wcounts.end(), 0u);
        while (e_end < n_local) {
            const uint32_t ep = est_padded(counts[e_end]);
            if (ep > 0u && acc_p > 0u && acc_p + ep > lp.cap) break;
            if (ep > lp.cap) {
                if (err != nullptr) *err = "cp4_moe: single expert count exceeds CompactMoE lp.cap";
                return false;
            }
            wcounts[e_end] = counts[e_end];
            acc_p += ep;
            ++e_end;
        }

        if (!dw::build_tight_m_plan(n_local, lp.cap, tmask, wcounts.data(), wplan, n_local)) {
            if (err != nullptr) *err = "cp4_moe: build_tight_m_plan failed";
            return false;
        }
        const uint32_t m_tot = wplan.total_packed_rows;
        if (m_tot == 0u) {
            e_beg = e_end;
            continue;
        }

        bkt_tok.assign(m_tot, -1);
        bkt_w.assign(m_tot, 0.0f);
        bkt_exp.assign(m_tot, -1);
        std::fill(slot_row.begin(), slot_row.end(), -1);
        std::fill(write_cur.begin(), write_cur.end(), 0u);
        for (const auto& g : wplan.groups) {
            if (g.local_e < n_local) write_cur[g.local_e] = g.chunk_beg;
        }
        for (uint32_t gi = 0u; gi < wplan.groups.size(); ++gi) {
            const auto& g = wplan.groups[gi];
            for (uint32_t ci = g.chunk_beg; ci < g.chunk_end; ++ci) {
                const auto& ch = wplan.chunks[ci];
                for (uint32_t k = 0u; k < ch.m_rows; ++k) {
                    bkt_exp[ch.row_off + k] = static_cast<int32_t>(g.local_e);
                }
            }
        }
        std::vector<uint32_t> e_pos(n_local, 0u);
        for (uint32_t ri = 0u; ri < n_routed; ++ri) {
            const auto& it = routed[ri];
            if (it.local_slot < e_beg || it.local_slot >= e_end) continue;
            const uint32_t e = it.local_slot;
            const uint32_t idx_in_e = e_pos[e]++;
            // Find chunk holding `idx_in_e`.
            const uint32_t g_ci = write_cur[e];
            uint32_t off_acc = 0u;
            uint32_t dst_r = 0u;
            bool found = false;
            for (uint32_t ci = g_ci; ci < wplan.chunks.size() && wplan.chunks[ci].local_e == e; ++ci) {
                const auto& ch = wplan.chunks[ci];
                if (idx_in_e < off_acc + ch.real_cnt) {
                    dst_r = ch.row_off + (idx_in_e - off_acc);
                    found = true;
                    break;
                }
                off_acc += ch.real_cnt;
            }
            if (!found) continue;
            bkt_tok[dst_r]  = it.tok;
            bkt_w[dst_r]    = it.w;
            slot_row[it.tk] = static_cast<int32_t>(dst_r);
        }

        // H2D wave routing metadata.
        const std::vector<ct::Card::PutSlice> slices = {
            ct::Card::PutSlice{lp.bkt_tok_va, bkt_tok.data(), size_t(m_tot) * sizeof(int32_t), 0ULL},
            ct::Card::PutSlice{lp.route_w_va, bkt_w.data(), size_t(m_tot) * sizeof(float), 0ULL},
            ct::Card::PutSlice{lp.ovf_tok_va, bkt_exp.data(), size_t(m_tot) * sizeof(int32_t), 0ULL},
            ct::Card::PutSlice{r.cp4_live.moe_slot_row_va, slot_row.data(), n_tk * sizeof(int32_t), 0ULL},
        };
        if (!r.card.put_batch(slices, *err)) return false;

        ops.clear();
        ops.reserve(wplan.groups.size() * 6u + 16u);

        // 1. Native FP8 Gather (Mode 0, flags=0): packs `all_x_fp8_va` + `all_xs_va` -> `lp.x_f8_va` + `lp.x_row_scale_va`.
        {
            const uint32_t tpcs = std::min<uint32_t>(std::max<uint32_t>(1u, m_tot), banz::kG2DefaultTpcCores);
            const uint32_t box0 = std::max<uint32_t>(1u, (m_tot + tpcs - 1u) / tpcs);
            ::ge::ChainOpSpec gop{};
            gop.engine_group = ::ge::kScalGroupTpc;
            gop.wait_before  = ::ge::ChainBarrierMode::kNone;
            gop.signal_after = true;
            gop.tpc.kernel_text_hbm_va = r.compact_moe.gather_va;
            gop.tpc.code_hash          = r.compact_moe.gather_hash;
            gop.tpc.small_vlm          = r.compact_moe.gather_small_vlm;
            gop.tpc.grid_size[0]       = m_tot;
            gop.tpc.grid_size[1]       = 1u;
            gop.tpc.box_size[0]        = box0;
            gop.tpc.box_size[1]        = 1u;
            gop.tpc.tensors = {
                ::ge::make_tpc_tensor_2d(all_x_fp8_va, ::ge::kTpcDtUint8, hidden, n_all),
                ::ge::make_tpc_tensor_2d(lp.bkt_tok_va, ::ge::kTpcDtInt32, m_tot, 1u),
                ::ge::make_tpc_tensor_2d(all_xs_va, ::ge::kTpcDtFp32, n_all, 1u),
                ::ge::make_tpc_tensor_2d(lp.x_f8_va, ::ge::kTpcDtUint8, hidden, m_tot),
                ::ge::make_tpc_tensor_2d(lp.x_row_scale_va, ::ge::kTpcDtFp32, m_tot, 1u),
                ::ge::make_tpc_tensor_2d(lp.dummy_sc_va, ::ge::kTpcDtFp32, 1u, 1u),
            };
            gop.tpc.srfs = {0u, hidden, m_tot, 0u, 0u, 0u};
            ops.push_back(std::move(gop));
        }

        // One routed expert's SRAM unpack launches. Serial order: the first waits (every MME before it, or the
        // TPC ahead of expert 0) and the rest follow it on their engines. Overlapped (`b.same_group`): every
        // launch is a sibling of the MME group ahead and waits that group's entry snapshot itself, so none of
        // them can reach a slot an earlier expert's MME still reads.
        std::vector<const ::ge::TpcLaunchParams*> unpack_parts;
        auto push_unpack = [&](dw::Cp4UnpackBarrier b) {
            bool first = true;
            for (const ::ge::TpcLaunchParams* tp_l : unpack_parts) {
                ::ge::ChainOpSpec u{};
                u.engine_group = ::ge::kScalGroupTpc;
                u.signal_after = true;
                u.tpc          = *tp_l;
                u.wait_before  = (first || b.same_group) ? cp4_barrier_mode(b.wait) : ::ge::ChainBarrierMode::kNone;
                if (!first || b.same_group) u.flags |= ::ge::kChainOpSameGroupAsPrev;
                ops.push_back(std::move(u));
                first = false;
            }
        };
        const bool     overlap_on = dw::cp4_overlap_unpack_on();
        const uint32_t n_groups   = static_cast<uint32_t>(wplan.groups.size());

        // 2. Up projections (w1, w3): unpack MXFP4 -> FP8 SRAM + Dual-MME FP8 (or coop fallback).
        auto up_slot_of = [&](uint32_t gi) noexcept -> uint32_t { return (up_quad_ok && (gi & 1u) != 0u) ? 1u : 0u; };
        auto emit_up_unpack = [&](uint32_t gi, dw::Cp4UnpackBarrier b) {
            const uint32_t e  = wplan.groups[gi].local_e;
            const uint32_t sh = up_slot_of(gi);
            unpack_parts.clear();
            if (sh == 0u && lp.has_up_dual_slot0) {
                unpack_parts.push_back(&lp.up_dual_fast_slot0[e]);
            } else if (sh == 1u && lp.has_up_dual_slot1) {
                unpack_parts.push_back(&lp.up_dual_fast_slot1[e]);
            } else if (sh == 0u && lp.has_up_fast_slot0) {
                for (uint32_t p2 = 0u; p2 < 2u; ++p2) unpack_parts.push_back(&lp.up_fast_slot0[e * 2u + p2]);
            } else if (sh == 1u && lp.has_up_fast_slot1) {
                for (uint32_t p2 = 0u; p2 < 2u; ++p2) unpack_parts.push_back(&lp.up_fast_slot1[e * 2u + p2]);
            } else {
                const auto& slot_ex = (sh == 1u && lp.has_up_slot1) ? lp.up_expands_slot1 : lp.up_expands_slot0;
                for (uint32_t p2 = 0u; p2 < 2u; ++p2) {
                    for (const auto& tp_l : slot_ex[e * 2u + p2]) unpack_parts.push_back(&tp_l);
                }
            }
            push_unpack(b);
        };
        // Expert `gi`'s up GEMMs: the chunk that opens the expert waits the TPC (its unpack), every later chunk
        // the MME ahead of it. `head` emits the expert's first barrier group only (the opening chunk's dual
        // pair, or its w1 GEMM alone: the coop w3 GEMM waits the MME and opens a group of its own); the other
        // call emits every GEMM left.
        auto emit_up_mme = [&](uint32_t gi, bool head) -> bool {
            const auto&    g       = wplan.groups[gi];
            const uint32_t sh      = up_slot_of(gi);
            const uint64_t sram_w1 = up_slots[sh * 2u];
            const uint64_t sram_w3 = up_slots[sh * 2u + 1u];
            for (uint32_t ci = g.chunk_beg; ci < g.chunk_end; ++ci) {
                const bool opens = (ci == g.chunk_beg);
                if (head && !opens) break;
                const auto& ch = wplan.chunks[ci];
                const int bi = dw::tight_m_bucket_idx(ch.m_rows);
                if (bi < 0) {
                    if (err != nullptr) *err = "cp4_moe: invalid tight_m bucket height";
                    return false;
                }
                const uint64_t a_va  = lp.x_f8_va + uint64_t(ch.row_off) * uint64_t(hidden);
                const uint64_t gu_va = lp.moe_gu_va + uint64_t(ch.row_off) * uint64_t(2u * inter) * sizeof(uint16_t);
                const bool use_dual = ((cmp.tight_dual_up & (1u << bi)) != 0u) &&
                                      !cmp.tight_up_e0[bi].descs.empty() && !cmp.tight_up_e1[bi].descs.empty();
                const ::ge::ChainBarrierMode mw = opens ? ::ge::ChainBarrierMode::kWaitTpc
                                                        : ::ge::ChainBarrierMode::kWaitMme;
                const bool emit_w1 = (head == opens);
                const bool emit_w3 = use_dual ? emit_w1 : !head;
                if (emit_w1) {
                    ::ge::ChainOpSpec m0{};
                    m0.engine_group = ::ge::kScalGroupMme;
                    m0.wait_before  = mw;
                    m0.signal_after = true;
                    m0.mme_tmpl     = use_dual ? &cmp.tight_up_e0[bi] : &cmp.tight_up[bi];
                    m0.mme_addr_a   = a_va;
                    m0.mme_addr_b   = sram_w1;
                    m0.mme_addr_c   = gu_va;
                    ops.push_back(std::move(m0));
                }
                if (!emit_w3) continue;

                ::ge::ChainOpSpec m1{};
                m1.engine_group = ::ge::kScalGroupMme;
                m1.wait_before  = use_dual ? mw : ::ge::ChainBarrierMode::kWaitMme;
                m1.signal_after = true;
                if (use_dual) m1.flags |= ::ge::kChainOpSameGroupAsPrev;
                m1.mme_tmpl     = use_dual ? &cmp.tight_up_e1[bi] : &cmp.tight_up[bi];
                m1.mme_addr_a   = a_va;
                m1.mme_addr_b   = sram_w3;
                m1.mme_addr_c   = gu_va + uint64_t(inter) * sizeof(uint16_t);
                ops.push_back(std::move(m1));
            }
            return true;
        };
        bool phase_ok = true;
        // Slot pairs (w1, w3) alternate between experts only with the quad up slots; one pair cannot overlap.
        dw::cp4_emit_expert_phase(
            n_groups, dw::cp4_unpack_overlaps(overlap_on, up_quad_ok ? 2u : 1u), emit_up_unpack,
            [&](uint32_t gi) { phase_ok = phase_ok && emit_up_mme(gi, /*head=*/true); },
            [&](uint32_t gi) { phase_ok = phase_ok && emit_up_mme(gi, /*head=*/false); });
        if (!phase_ok) return false;

        // 3. Mid step: fused Mode 6 when `inter` is a multiple of 256 (EP4 = 2304), or unfused 3-op
        // (batched Up Rescale -> SwiGLU+Q32 -> FP8 row quant) when `inter` has a 64-wide tail (TP4 = 576).
        if ((inter & 255u) == 0u) {
            ::ge::ChainOpSpec mid{};
            mid.engine_group = ::ge::kScalGroupTpc;
            mid.wait_before  = ::ge::ChainBarrierMode::kWaitMme;
            mid.signal_after = true;
            dw::fill_fused_up_swiglu_q32_f8_params_into(
                mid.tpc, r.compact_moe.gather_va, r.compact_moe.gather_hash, r.compact_moe.gather_small_vlm,
                lp.moe_gu_va, up_scale_base, up_scale_str, n_local, lp.ovf_tok_va,
                lp.act_f8_va, lp.x_row_scale_va, lp.act_row_scale_va, lp.route_w_va,
                inter, m_tot, 0u, /*mode6_flags=*/8u, banz::kG2DefaultTpcCores);
            ops.push_back(std::move(mid));
        } else {
            if (cmp.swiglu_va == 0ULL || r.compact_moe.fp8_scales.row_va == 0ULL || lp.moe_act_va == 0ULL) {
                if (err != nullptr) *err = "cp4_moe: missing swiglu/row_quant/moe_act for unfused TP4 mid step";
                return false;
            }
            ::ge::ChainOpSpec urs{};
            urs.engine_group = ::ge::kScalGroupTpc;
            urs.wait_before  = ::ge::ChainBarrierMode::kWaitMme;
            urs.signal_after = true;
            dw::fill_tight_m_batched_rescale_params_into(
                urs.tpc, r.compact_moe.gather_va, r.compact_moe.gather_hash, r.compact_moe.gather_small_vlm,
                lp.moe_gu_va, up_scale_base, up_scale_str, n_local, lp.ovf_tok_va,
                lp.x_row_scale_va, lp.dummy_sc_va, 2u * inter, m_tot, banz::kG2DefaultTpcCores,
                /*skip_invalid_store=*/true);
            ops.push_back(std::move(urs));

            ::ge::ChainOpSpec sw{};
            sw.engine_group = ::ge::kScalGroupTpc;
            sw.wait_before  = ::ge::ChainBarrierMode::kWaitTpc;
            sw.signal_after = true;
            dw::CompactMoeCache::fill_swiglu_params_into(
                sw.tpc, cmp.swiglu_va, cmp.swiglu_hash, cmp.swiglu_small_vlm,
                lp.moe_gu_va, lp.route_w_va, lp.moe_act_va, inter, m_tot);
            ops.push_back(std::move(sw));

            ::ge::ChainOpSpec qop{};
            qop.engine_group = ::ge::kScalGroupTpc;
            qop.wait_before  = ::ge::ChainBarrierMode::kWaitTpc;
            qop.signal_after = true;
            dw::CompactMoeCache::fill_bf16_to_f8_quant_params_into(
                qop.tpc, r.compact_moe.fp8_scales.row_va, r.compact_moe.fp8_scales.row_hash,
                r.compact_moe.fp8_scales.row_small_vlm, lp.moe_act_va, lp.act_f8_va,
                lp.act_row_scale_va, lp.dummy_sc_va, inter, m_tot);
            ops.push_back(std::move(qop));
        }

        // 4. Down projections (w2): unpack MXFP4 -> FP8 SRAM + Dual-MME FP8 (or coop fallback).
        auto dn_slot_of = [&](uint32_t gi) noexcept -> uint32_t { return dn_quad_ok ? (gi & 3u) : (gi & 1u); };
        auto emit_dn_unpack = [&](uint32_t gi, dw::Cp4UnpackBarrier b) {
            const uint32_t e    = wplan.groups[gi].local_e;
            const uint32_t sidx = dn_slot_of(gi);
            unpack_parts.clear();
            if (lp.has_dn_fast_quad || (sidx < 2u && lp.has_dn_fast_base)) {
                unpack_parts.push_back(&lp.down_fast_slot[sidx][e]);
            } else {
                for (const auto& tp_l : lp.down_expands_slot[sidx][e]) unpack_parts.push_back(&tp_l);
            }
            push_unpack(b);
        };
        // Expert `gi`'s down GEMMs, one 4-MME cooperative full-N launch per chunk (`tight_down[bi]`; `tight_down_e0/e1`
        // are full-N 2-MME templates for pairing two distinct experts, never half-N column splits of one expert).
        auto emit_dn_mme = [&](uint32_t gi, bool head) -> bool {
            const auto&    g       = wplan.groups[gi];
            const uint64_t sram_w2 = dn_slots[dn_slot_of(gi)];
            for (uint32_t ci = g.chunk_beg; ci < g.chunk_end; ++ci) {
                const bool opens = (ci == g.chunk_beg);
                if (head != opens) {
                    if (head) break;
                    continue;
                }
                const auto& ch = wplan.chunks[ci];
                const int bi = dw::tight_m_bucket_idx(ch.m_rows);
                if (bi < 0 || cmp.tight_down[bi].descs.empty()) {
                    if (err != nullptr) *err = "cp4_moe: invalid tight_m down bucket height";
                    return false;
                }
                const uint64_t a_va = lp.act_f8_va + uint64_t(ch.row_off) * uint64_t(inter);
                const uint64_t c_va = lp.moe_rout_va + uint64_t(ch.row_off) * uint64_t(hidden) * sizeof(uint16_t);
                const ::ge::ChainBarrierMode mw = opens ? ::ge::ChainBarrierMode::kWaitTpc
                                                        : ::ge::ChainBarrierMode::kWaitMme;
                ::ge::ChainOpSpec m0{};
                m0.engine_group = ::ge::kScalGroupMme;
                m0.wait_before  = mw;
                m0.signal_after = true;
                m0.mme_tmpl     = &cmp.tight_down[bi];
                m0.mme_addr_a   = a_va;
                m0.mme_addr_b   = sram_w2;
                m0.mme_addr_c   = c_va;
                ops.push_back(std::move(m0));
            }
            return true;
        };
        // The down slots always alternate between experts (2 banks, 4 with the quad slots).
        dw::cp4_emit_expert_phase(
            n_groups, dw::cp4_unpack_overlaps(overlap_on, dn_quad_ok ? 4u : 2u), emit_dn_unpack,
            [&](uint32_t gi) { phase_ok = phase_ok && emit_dn_mme(gi, /*head=*/true); },
            [&](uint32_t gi) { phase_ok = phase_ok && emit_dn_mme(gi, /*head=*/false); });
        if (!phase_ok) return false;

        // 5. Batched Down Rescale in-place on `lp.moe_rout_va` (Mode 2, flags=18).
        {
            ::ge::ChainOpSpec drs{};
            drs.engine_group = ::ge::kScalGroupTpc;
            drs.wait_before  = ::ge::ChainBarrierMode::kWaitMme;
            drs.signal_after = true;
            dw::fill_tight_m_batched_rescale_params_into(
                drs.tpc, r.compact_moe.gather_va, r.compact_moe.gather_hash, r.compact_moe.gather_small_vlm,
                lp.moe_rout_va, dn_scale_base, dn_scale_str, n_local, lp.ovf_tok_va,
                lp.act_row_scale_va, lp.dummy_sc_va, hidden, m_tot, banz::kG2DefaultTpcCores,
                /*skip_invalid_store=*/true);
            ops.push_back(std::move(drs));
        }

        // 6. Ascending-expert-id FP32 Combine (`banz_dsv4_moe_combine_f32` Mode 0) -> `ws.moe_acc_f32_va`.
        {
            const uint32_t d_chunks = (hidden + 127u) / 128u;
            const uint32_t d1 = std::min<uint32_t>(n_all, banz::kG2DefaultTpcCores);
            const uint32_t d0 = std::max<uint32_t>(1u, banz::kG2DefaultTpcCores / d1);
            ::ge::ChainOpSpec cb{};
            cb.engine_group           = ::ge::kScalGroupTpc;
            cb.wait_before            = ::ge::ChainBarrierMode::kWaitTpc;
            cb.signal_after           = true;
            cb.tpc.kernel_text_hbm_va = comb_va;
            cb.tpc.code_hash          = comb_hash;
            cb.tpc.small_vlm          = comb_svlm;
            cb.tpc.grid_size[0]       = d_chunks;
            cb.tpc.grid_size[1]       = n_all;
            cb.tpc.box_size[0]        = std::max<uint32_t>(1u, (d_chunks + d0 - 1u) / d0);
            cb.tpc.box_size[1]        = std::max<uint32_t>(1u, (n_all + d1 - 1u) / d1);
            cb.tpc.tensors = {
                ::ge::make_tpc_tensor_2d(lp.moe_rout_va, ::ge::kTpcDtBf16, hidden, m_tot),
                ::ge::make_tpc_tensor_2d(r.cp4_live.moe_slot_row_va, ::ge::kTpcDtInt32, top_k, n_all),
                ::ge::make_tpc_tensor_2d(all_topk_ids_va, ::ge::kTpcDtInt32, top_k, n_all),
                ::ge::make_tpc_tensor_2d(ws.moe_acc_f32_va, ::ge::kTpcDtFp32, hidden, n_all),
                ::ge::make_tpc_tensor_2d(moe_all_bf16_va, ::ge::kTpcDtBf16, hidden, n_all),
                ::ge::make_tpc_tensor_2d(moe_all_bf16_va, ::ge::kTpcDtBf16, hidden, n_all),
            };
            cb.tpc.srfs = {0u, top_k};
            ops.push_back(std::move(cb));
        }

        // 7. Cast `ws.moe_acc_f32_va` -> BF16 (direct into `moe_all_bf16_va` on wave 0, else add into it).
        {
            const uint64_t cast_dst = (wave_idx == 0u) ? moe_all_bf16_va : r.cp4_live.shard_attn_out_va[0];
            ::ge::ChainOpSpec cast_op{};
            cast_op.engine_group = ::ge::kScalGroupTpc;
            cast_op.wait_before  = ::ge::ChainBarrierMode::kWaitTpc;
            cast_op.signal_after = true;
            if (!dw::ksob_detail::build_bf16_cast_tpc_params(
                    r.cp4_live.bf16_reduce_kern.dev_va(), r.cp4_live.bf16_reduce_kern.code_hash,
                    r.cp4_live.bf16_reduce_kern.small_vlm, ws.moe_acc_f32_va, cast_dst,
                    size_t(n_all) * size_t(hidden), /*f32_to_bf16=*/true, cast_op.tpc, err)) {
                return false;
            }
            ops.push_back(std::move(cast_op));

            if (wave_idx > 0u) {
                banz::DeterministicReduceDesc rdesc{};
                rdesc.world_size      = 2u;
                rdesc.local_rank      = 0u;
                rdesc.numel           = size_t(n_all) * size_t(hidden);
                rdesc.elem_bytes      = sizeof(uint16_t);
                rdesc.dst_hbm_va      = moe_all_bf16_va;
                rdesc.slot_hbm_vas[0] = moe_all_bf16_va;
                rdesc.slot_hbm_vas[1] = r.cp4_live.shard_attn_out_va[0];
                ::ge::ChainOpSpec add_op{};
                add_op.engine_group = ::ge::kScalGroupTpc;
                add_op.wait_before  = ::ge::ChainBarrierMode::kWaitTpc;
                add_op.signal_after = true;
                if (!banz::build_roce_reduce_tpc_params(
                        banz::RoceReduceKernelKind::BanzRoceReduceBf16,
                        r.cp4_live.bf16_reduce_kern.dev_va(), r.cp4_live.bf16_reduce_kern.code_hash,
                        rdesc, add_op.tpc, 0ULL, banz::kG2DefaultTpcCores, err)) {
                    return false;
                }
                add_op.tpc.small_vlm = r.cp4_live.bf16_reduce_kern.small_vlm;
                ops.push_back(std::move(add_op));
            }
        }

        if (static_cast<int32_t>(li) == dw::cp4_trace_layer()) {
            std::fprintf(stderr,
                         "[CP4_TRACE] r=%u li=%u moe_wave=%u m_tot=%u cap=%u n_grp=%zu b0=0x%llx b1=0x%llx "
                         "up_tb=%llu dn_tb=%llu up_q=%d dn_q=%d gu=0x%llx rout=0x%llx ops=%zu\n",
                         r.rank, li, wave_idx, m_tot, lp.cap, wplan.groups.size(),
                         (unsigned long long)b0, (unsigned long long)b1, (unsigned long long)up_tile_b,
                         (unsigned long long)dn_tile_b, up_quad_ok ? 1 : 0, dn_quad_ok ? 1 : 0,
                         (unsigned long long)lp.moe_gu_va, (unsigned long long)lp.moe_rout_va, ops.size());
            std::fflush(stderr);
        }
        if (!cp4_exec_chain_sync(dev, ops, err)) return false;
        ++wave_idx;
        e_beg = e_end;
    }
    return true;
}

inline dw::Cp4RunStatus try_run_cp4_prefill(
    Rank& r, const BatchRow* rows, size_t n, uint32_t padded, uint32_t max_positions,
    std::vector<std::vector<float>>& out, std::string& err,
    std::vector<RankArgmax>* argmax_out, std::vector<RankTopkRow>* topk_out) {
    if (!r.cp4_prefill.is_ready() || !r.cp4_live.ready || r.cp4_live.mesh == nullptr || r.roce == nullptr) {
        return dw::Cp4RunStatus::kFallbackTp4;
    }

    std::vector<dw::Cp4TokenRow> cp4_rows(n);
    for (size_t i = 0u; i < n; ++i) {
        cp4_rows[i].slot_id       = rows[i].slot_id;
        cp4_rows[i].position      = rows[i].position;
        cp4_rows[i].token         = rows[i].token;
        cp4_rows[i].want_logits   = rows[i].want_logits;
        cp4_rows[i].want_greedy   = rows[i].want_greedy;
        cp4_rows[i].want_topk     = rows[i].want_topk;
        cp4_rows[i].want_tap      = rows[i].want_tap;
        cp4_rows[i].rope_position = rows[i].rope_position;
        cp4_rows[i].tree_meta     = rows[i].tree_meta;
    }

    const dw::Cp4SplitPlan preview = dw::plan_cp4_prefill(
        r.cp4_prefill.config(), r.cfg->world, cp4_rows.data(), n, r.cfg->mtp, max_positions);
    if (!preview.eligible) return dw::Cp4RunStatus::kFallbackTp4;
    // Fail-closed guard: live session CP4 wiring assumes contiguous per-rank intervals; refuse
    // kZigZag rounds until full two-interval KV/window/index wiring is implemented.
    for (const auto& rd : preview.rounds) {
        if (rd.layout == dw::Cp4ShardLayout::kZigZag || rd.is_zigzag()) {
            if (r.rank == 0u) {
                std::fprintf(stderr,
                             "[WARN] dsv41 cp4_prefill: refusing kZigZag layout (session wiring pending); "
                             "falling back to TP4 prefill\n");
            }
            return dw::Cp4RunStatus::kFallbackTp4;
        }
    }

    const dw::Cp4ModelDims& dims = r.cp4_prefill.dims();
    const std::vector<dw::Cp4LayerKvTarget> kv_targets = cp4_build_kv_targets(r, dims);

    // Pre-verify every round's BucketPlan + CompactMoE FP8 Tight-M availability and this rank's indexer score
    // plans unanimously across all 4 ranks.
    auto& mesh = *r.cp4_live.mesh;
    std::string prep_err;
    if (!mesh.sync_clear_abort(r.rank, &prep_err)) {
        if (r.rank == 0u) {
            std::fprintf(stderr, "[WARN] dsv41 cp4_prefill: mesh reset declined, TP4 prefill runs it (%s)\n",
                         prep_err.c_str());
        }
        return dw::Cp4RunStatus::kFallbackTp4;
    }
    bool prep_ok = true;
    std::unordered_map<uint32_t, BucketPlan*> round_bps;
    std::unordered_map<uint32_t, dw::CompactMoePlanIndex*> round_cmps;
    for (const auto& rd : preview.rounds) {
        const uint32_t b_rows = banz::padded_row_bucket(rd.tp_per_rank);
        if (b_rows == 0u || b_rows > r.max_bucket) {
            prep_ok  = false;
            prep_err = "bucket " + std::to_string(b_rows) + " exceeds r.max_bucket=" + std::to_string(r.max_bucket);
            break;
        }
        if (round_bps.find(b_rows) == round_bps.end()) {
            BucketPlan* bp = bucket_of(r, b_rows, prep_err);
            if (bp == nullptr) { prep_ok = false; break; }
            banz::LiveStepBuffers& bufs = bp->driver.step_buffers(bp->arena);
            dw::CompactMoePlanIndex* cmp = r.compact_moe.plan_for(
                r.card.dev(), bp->driver, bp->arena, bufs, r.cfg->elfs, r.rank, r.cfg->world);
            if (cmp == nullptr || !cmp->use_fp8 || !cmp->tight_m_ready) {
                prep_ok  = false;
                prep_err = "CompactMoE FP8 Tight-M unavailable for bucket " + std::to_string(b_rows);
                break;
            }
            round_bps.emplace(b_rows, bp);
            round_cmps.emplace(b_rows, cmp);
        }
        if (!cp4_index_scores_plannable(r, *round_bps.at(b_rows), rd, kv_targets, prep_err)) {
            prep_ok = false;
            break;
        }
    }
    if (!mesh.barrier_all_ok(r.rank, prep_ok, &prep_err)) {
        if (!prep_ok && r.rank == 0u) {
            std::fprintf(stderr, "[WARN] dsv41 cp4_prefill: round declined, TP4 prefill runs it (%s)\n",
                         prep_err.c_str());
        }
        return dw::Cp4RunStatus::kFallbackTp4;
    }

    dw::Cp4CollectiveOps coll = make_rank_cp4_collectives(r, mesh);

    // Per-round mutable state shared by the 12 live Gaudi 2 `Cp4LayerOps` callbacks.
    struct RoundCtx {
        BucketPlan*                                           bp       = nullptr;
        dw::CompactMoePlanIndex*                              cmp      = nullptr;
        std::array<dw::MmeAttnPlanIndex, dw::kCp4WorldSize>*  ma_plans = nullptr;
        banz::LiveStepBuffers*                                bufs     = nullptr;
        uint32_t                                              slot_id  = 0u;
        uint32_t                                              tp       = 0u;
        uint32_t                                              b_rows     = 0u;
        uint32_t                                              pos_beg    = 0u;
        uint32_t                                              my_row_beg = 0u;
        std::vector<uint8_t>                                  attn_pre_done;
        std::unordered_map<std::string, const banz::OpDispatchRecord*> op_lut;
        std::vector<TapRow>                                   mtp_tap_rows;

        const banz::OpDispatchRecord* find_op(int32_t lid, std::string_view name) const {
            const std::string k = (lid >= 0) ? ("L" + std::to_string(lid) + "." + std::string(name))
                                             : std::string(name);
            const auto it = op_lut.find(k);
            return (it == op_lut.end()) ? nullptr : it->second;
        }
        uint64_t buf_va(std::string_view name) const {
            const act::PlannedBuffer* pb = bp->driver.activation_plan().find(std::string(name));
            return (pb != nullptr) ? (bp->arena + pb->offset) : 0ULL;
        }
        uint64_t layer_buf_va(uint32_t li, std::string_view suffix) const {
            return buf_va("L" + std::to_string(li) + "." + std::string(suffix));
        }
    } rctx{};

    auto prepare_round_ctx = [&](uint32_t slot_id, const dw::Cp4RoundSpan& rd, std::string* e) -> bool {
        const uint32_t b_rows = banz::padded_row_bucket(rd.tp_per_rank);
        rctx.bp       = round_bps.at(b_rows);
        rctx.cmp      = round_cmps.at(b_rows);
        rctx.bufs     = &rctx.bp->driver.step_buffers(rctx.bp->arena);
        rctx.ma_plans = cp4_ensure_ma_plans(r, *rctx.bp, *rctx.bufs);
        rctx.slot_id  = slot_id;
        rctx.tp       = rd.tp_per_rank;
        rctx.b_rows     = b_rows;
        rctx.pos_beg    = rd.rank_start_pos(r.rank);
        rctx.my_row_beg = rd.rank_batch_offset(r.rank);
        rctx.attn_pre_done.assign(dims.num_layers, 0u);
        rctx.mtp_tap_rows.clear();
        rctx.op_lut.clear();
        for (const auto& op : rctx.bp->driver.trace().ops) {
            const std::string k = (op.layer_idx >= 0)
                                      ? ("L" + std::to_string(op.layer_idx) + "." + op.op_name)
                                      : op.op_name;
            rctx.op_lut.emplace(k, &op);
        }

        // Point block tables to `slot_id` for rows [0..tp) and -1 for padding rows [tp..b_rows).
        std::vector<int32_t> sl_vec(b_rows, -1);
        std::vector<int32_t> pos_vec(b_rows, -1);
        for (uint32_t j = 0u; j < rctx.tp; ++j) {
            sl_vec[j]  = static_cast<int32_t>(slot_id);
            pos_vec[j] = static_cast<int32_t>(rctx.pos_beg + j);
        }
        std::string serr;
        if (!point_batch_tables(r, *rctx.bp, sl_vec, serr) ||
            !write_batch_meta(r, *rctx.bp, pos_vec, serr, /*defer_meta_h2d=*/false)) {
            if (e != nullptr) *e = std::move(serr);
            return false;
        }

        // Build rank-local StepIn buffers (including rank-local Engram gather + full-round NgramState advance).
        Inputs in;
        const auto& plan = rctx.bp->driver.activation_plan();
        const uint32_t hc = dims.hc_mult;
        const uint32_t my_row_beg = rd.rank_batch_offset(r.rank);
        std::vector<int32_t> tok_vec(b_rows, 0);
        std::vector<int32_t> img_vec(b_rows, 0);
        std::vector<int32_t> eg_keep(b_rows, 0);
        for (uint32_t j = 0u; j < rctx.tp; ++j) {
            tok_vec[j] = rows[my_row_beg + j].token;
            img_vec[j] = rows[my_row_beg + j].embed != nullptr ? 1 : 0;
            eg_keep[j] = 1 - img_vec[j];
        }
        in["step.token_ids"] = raw_bytes(tok_vec);
        in["step.positions"] = raw_bytes(pos_vec);
        in["step.row_slots"] = raw_bytes(sl_vec);
        in["step.is_image"]  = raw_bytes(img_vec);
        in["step.eg_keep"]   = raw_bytes(eg_keep);

        // Identity pre-mix for layer 0: row-fastest {b_rows, hc}, copy 0 = 1.0f.
        std::vector<float> pre_f(size_t(b_rows) * hc, 0.0f);
        for (uint32_t j = 0u; j < b_rows; ++j) pre_f[j] = 1.0f;
        in["step.ffn_pre"] = raw_bytes(pre_f);

        for (const dw::DenseKvVa& kv : r.views.kv) {
            if (kv.ratio == 0u) continue;
            const std::string cname = "L" + std::to_string(kv.layer) + ".csa_positions";
            if (plan.find(cname) == nullptr) continue;
            std::vector<int32_t> cpos(b_rows, 0);
            const int32_t rat = static_cast<int32_t>(kv.ratio);
            for (uint32_t j = 0u; j < rctx.tp; ++j) {
                cpos[j] = std::max<int32_t>(0, pos_vec[j] + 1 - rat);
            }
            in[cname] = raw_bytes(cpos);
        }

        if (r.cfg->engram != nullptr && slot_id < r.ngram.size()) {
            const dw::EngramTables& et = r.cfg->engram->tables();
            const uint32_t elayers = et.layers();
            const uint32_t ecols   = et.cols();
            const size_t   stride  = size_t(elayers) * size_t(ecols);
            std::vector<int64_t> all_toks(rd.round_tokens);
            for (uint32_t i = 0u; i < rd.round_tokens; ++i) {
                all_toks[i] = rows[rd.batch_start_idx + i].token;
            }
            std::vector<int64_t> all_ids(size_t(rd.round_tokens) * stride);
            if (!dw::engram_hash(et, r.ngram[slot_id], all_toks.data(), nullptr, rd.round_tokens,
                                 all_ids.data(), e)) {
                return false;
            }
            const int64_t* my_ids = all_ids.data() + size_t(r.rank) * size_t(rctx.tp) * stride;
            const uint32_t eg_thr = std::max<uint32_t>(4u, engram_threads() / 4u);
            for (uint32_t el = 0u; el < elayers; ++el) {
                const std::string ename = "L" + std::to_string(et.layer_ids[el]) + ".eg_rows";
                const act::PlannedBuffer* epb = plan.find(ename);
                if (epb == nullptr) continue;
                Bytes eb(epb->bytes, 0u);
                if (!r.cfg->engram->gather(el, my_ids, rctx.tp, r.cfg->world, eg_thr,
                                           reinterpret_cast<uint16_t*>(eb.data()), e)) {
                    return false;
                }
                in[ename] = std::move(eb);
            }
        }

        r.step_in_dev_va.clear();
        if (!ct::fill_inputs(r.card, plan, rctx.bp->arena, in, serr)) {
            if (e != nullptr) *e = std::move(serr);
            return false;
        }

        // Prime `r.mme_attn` host metadata for this rank's local positions.
        if (rctx.ma_plans != nullptr) {
            r.mme_attn.begin_step();
            r.mme_attn.set_host_row_slots(sl_vec.data(), sl_vec.size());
            if (rctx.bp->slab != nullptr) {
                for (size_t i = 0u; i < rctx.bp->views.kv.size(); ++i) {
                    const auto& sl = rctx.bp->slab->slice(i);
                    r.mme_attn.set_host_seq_meta(
                        rctx.bp->views.kv[i].meta_va,
                        reinterpret_cast<const int32_t*>(rctx.bp->slab->data() + sl.seq_meta_offset),
                        sl.seq_meta_bytes / sizeof(int32_t));
                    const bool is_src = (i < r.list_slice.size() && r.list_slice[i] == i);
                    if (is_src && sl.mask_bytes > 0u) {
                        r.mme_attn.set_host_mask_list(
                            rctx.bp->views.kv[i].mask_va,
                            reinterpret_cast<const int32_t*>(rctx.bp->slab->data() + sl.mask_offset),
                            sl.mask_bytes / sizeof(int32_t));
                    }
                }
            }
        }
        return true;
    };

    // Helper: runs `mhc_pre_attn -> mla_qkv_a_proj -> mla_q_norm -> mla_kv_norm -> mla_kv_rope -> mla_kv_act_quant`
    // ONCE per layer `li`, syncing `x_res_va` into `prev.hc` in `bp->arena`.
    auto ensure_attn_pre_done = [&](uint32_t li, uint64_t x_res_va, std::string* e) -> bool {
        if (rctx.attn_pre_done[li] != 0u) return true;
        const uint64_t prev_hc_va = (li == 0u) ? rctx.buf_va("step.hc") : rctx.layer_buf_va(li - 1u, "hc");
        const uint64_t x_bytes = uint64_t(rctx.tp) * dims.hc_mult * dims.hidden_size * sizeof(uint16_t);
        if (prev_hc_va != 0ULL && prev_hc_va != x_res_va) {
            if (!cp4_copy_hbm(r, prev_hc_va, x_res_va, x_bytes, e)) return false;
        }
        std::vector<::ge::ChainOpSpec> ops;
        ops.reserve(12u);
        auto push_tpc = [&](const char* name, ::ge::ChainBarrierMode wait) -> bool {
            const auto* rec = rctx.find_op(static_cast<int32_t>(li), name);
            if (rec == nullptr) {
                if (e != nullptr) *e = "cp4: missing op L" + std::to_string(li) + "." + name;
                return false;
            }
            ::ge::ChainOpSpec cop{};
            cop.engine_group = ::ge::kScalGroupTpc;
            cop.wait_before  = wait;
            cop.signal_after = true;
            if (!cp4_bind_tpc_op(rctx.bp->driver, *rctx.bufs, *rec, cop.tpc, e)) return false;
            ops.push_back(std::move(cop));
            return true;
        };
        if (!push_tpc("mhc_pre_attn_collapse/banz_dsv4_hc_mixes_f32", ::ge::ChainBarrierMode::kNone) ||
            !push_tpc("mhc_pre_attn_collapse/mhc_sinkhorn_f32", ::ge::ChainBarrierMode::kWaitTpc) ||
            !push_tpc("mhc_pre_attn_collapse/banz_dsv4_hc_norm_q32_bf16", ::ge::ChainBarrierMode::kWaitTpc)) {
            return false;
        }
        const auto* qkva_we = r.dense_fp8.find(static_cast<int32_t>(li), "mla_qkv_a_proj");
        if (qkva_we == nullptr) {
            if (e != nullptr) *e = "cp4: missing DenseFp8 mla_qkv_a_proj on layer " + std::to_string(li);
            return false;
        }
        dw::DenseFp8Cache::DispatchArgs da{};
        da.a_bf16_va      = rctx.layer_buf_va(li, "attn_in_q8");
        da.c_bf16_va      = rctx.layer_buf_va(li, "qkv_a");
        da.rows           = rctx.b_rows;
        da.allow_dual_mme = dw::dual_mme_on();
        da.entry_wait     = ::ge::ChainBarrierMode::kWaitTpc;
        if (!cp4_append_dense_fp8(r, *qkva_we, da, ops, e)) return false;

        if (!push_tpc("mla_q_norm", ::ge::ChainBarrierMode::kWaitTpc) ||
            !push_tpc("mla_kv_norm", ::ge::ChainBarrierMode::kWaitTpc) ||
            !push_tpc("mla_kv_rope", ::ge::ChainBarrierMode::kWaitTpc) ||
            !push_tpc("mla_kv_act_quant", ::ge::ChainBarrierMode::kWaitTpc)) {
            return false;
        }
        if (!cp4_exec_chain_sync(r.card.dev(), ops, e)) return false;
        // Preserve `q_lat_q8` in `moe_all_bf16_va` (unused until step 2f global MoE): static lifetime planning in
        // `bp->arena` aliases `idx_bits`/`attn_o` over `q_lat_q8` once shard 0 runs, corrupting shards 1..3.
        const uint64_t q_lat_src = rctx.layer_buf_va(li, "q_lat_q8");
        const uint64_t q_lat_dst = r.cp4_prefill.workspace().moe_all_bf16_va;
        const uint64_t q_lat_b   = uint64_t(rctx.b_rows) * dims.q_lora_rank * sizeof(uint16_t);
        if (!cp4_copy_hbm(r, q_lat_dst, q_lat_src, q_lat_b, e)) return false;
        rctx.attn_pre_done[li] = 1u;
        return true;
    };

    dw::Cp4LayerOps ops{};

    // 1. Embedding lookup for this rank's `tp` tokens into `x_res_va`.
    ops.run_embed = [&](uint32_t /*rank*/, const int32_t* /*local_tokens*/, uint32_t tp,
                        uint32_t /*rank_start_pos*/, uint64_t x_res_va, std::string* e) -> bool {
        std::vector<::ge::ChainOpSpec> chain;
        chain.reserve(dims.hc_mult);
        for (uint32_t c = 0u; c < dims.hc_mult; ++c) {
            const std::string ename = "embedding_lookup/hc" + std::to_string(c);
            const auto* rec = rctx.find_op(-1, ename);
            if (rec == nullptr) {
                if (e != nullptr) *e = "cp4: missing " + ename;
                return false;
            }
            ::ge::ChainOpSpec cop{};
            cop.engine_group = ::ge::kScalGroupTpc;
            cop.wait_before  = (c == 0u) ? ::ge::ChainBarrierMode::kNone : ::ge::ChainBarrierMode::kWaitTpc;
            cop.signal_after = true;
            if (!cp4_bind_tpc_op(rctx.bp->driver, *rctx.bufs, *rec, cop.tpc, e)) return false;
            chain.push_back(std::move(cop));
        }
        if (!cp4_exec_chain_sync(r.card.dev(), chain, e)) return false;
        const uint64_t step_hc_va = rctx.buf_va("step.hc");
        const uint64_t bytes = uint64_t(tp) * dims.hc_mult * dims.hidden_size * sizeof(uint16_t);
        if (!cp4_copy_hbm(r, x_res_va, step_hc_va, bytes, e)) return false;
        std::vector<std::vector<uint16_t>> vis_payloads;
        std::vector<ct::Card::PutSlice>    vis_slices;
        const uint64_t vis_row_b = uint64_t(dims.hc_mult) * dims.hidden_size * sizeof(uint16_t);
        for (uint32_t j = 0u; j < tp; ++j) {
            const uint16_t* emb = rows[rctx.my_row_beg + j].embed;
            if (emb == nullptr) continue;
            vis_payloads.push_back(banz::dsv41::vision_cpu::hc_payload(emb, 1u, dims.hidden_size, dims.hc_mult));
            const auto& p = vis_payloads.back();
            vis_slices.push_back(ct::Card::PutSlice{x_res_va + uint64_t(j) * vis_row_b,
                                                    p.data(), p.size() * sizeof(uint16_t), 0ULL});
        }
        std::string verr;
        if (!vis_slices.empty() && !r.card.put_batch(vis_slices, verr)) {
            if (e != nullptr) *e = "cp4 run_embed vision put_batch: " + verr;
            return false;
        }
        return true;
    };

    // 2. Engram wkv + gate fuse (L1, L14).
    ops.run_engram = [&](uint32_t /*rank*/, uint32_t li, uint32_t /*slot_id*/, uint32_t /*rank_start_pos*/,
                         uint32_t tp, uint64_t x_res_va, std::string* e) -> bool {
        const auto* wkv_we = r.dense_fp8.find(static_cast<int32_t>(li), "engram_wkv");
        const auto* g_rec  = rctx.find_op(static_cast<int32_t>(li), "engram_gate");
        if (wkv_we == nullptr || g_rec == nullptr) return true;
        const uint64_t prev_hc_va = (li == 0u) ? rctx.buf_va("step.hc") : rctx.layer_buf_va(li - 1u, "hc");
        const uint64_t x_bytes = uint64_t(tp) * dims.hc_mult * dims.hidden_size * sizeof(uint16_t);
        if (!cp4_copy_hbm(r, prev_hc_va, x_res_va, x_bytes, e)) return false;

        std::vector<::ge::ChainOpSpec> chain;
        dw::DenseFp8Cache::DispatchArgs da{};
        da.a_bf16_va      = rctx.layer_buf_va(li, "eg_rows");
        da.c_bf16_va      = rctx.layer_buf_va(li, "eg_kv");
        da.rows           = rctx.b_rows;
        da.allow_dual_mme = dw::dual_mme_on();
        if (!cp4_append_dense_fp8(r, *wkv_we, da, chain, e)) return false;

        ::ge::ChainOpSpec gop{};
        gop.engine_group = ::ge::kScalGroupTpc;
        gop.wait_before  = ::ge::ChainBarrierMode::kWaitTpc;
        gop.signal_after = true;
        if (!cp4_bind_tpc_op(rctx.bp->driver, *rctx.bufs, *g_rec, gop.tpc, e)) return false;
        chain.push_back(std::move(gop));
        if (!cp4_exec_chain_sync(r.card.dev(), chain, e)) return false;
        return cp4_copy_hbm(r, x_res_va, prev_hc_va, x_bytes, e);
    };

    // 3. KV-source local compressor & index key producer (L2/L8/L14 ratio=2, L20 ratio=1).
    ops.run_kv_source_local = [&](uint32_t /*rank*/, uint32_t li, uint32_t /*slot_id*/, const dw::Cp4RoundSpan& rd,
                                  uint64_t x_res_va, uint64_t comp_send_va, uint64_t idxk_send_va,
                                  const dw::Cp4LayerKvTarget& /*kv*/, std::string* e) -> bool {
        if (!ensure_attn_pre_done(li, x_res_va, e)) return false;
        const uint32_t ratio = std::max<uint32_t>(1u, dims.compress_ratio(li));
        std::vector<::ge::ChainOpSpec> chain;
        chain.reserve(16u);
        uint8_t prev_grp = 0xFFu;
        auto cur_wait = [&]() noexcept -> ::ge::ChainBarrierMode {
            if (prev_grp == ::ge::kScalGroupTpc) return ::ge::ChainBarrierMode::kWaitTpc;
            if (prev_grp == ::ge::kScalGroupMme) return ::ge::ChainBarrierMode::kWaitMme;
            return ::ge::ChainBarrierMode::kNone;
        };
        auto emit_mme_named = [&](const char* name) -> bool {
            const auto* rec = rctx.find_op(static_cast<int32_t>(li), name);
            if (rec == nullptr) {
                if (e != nullptr) *e = "cp4: missing MME op L" + std::to_string(li) + "." + name;
                return false;
            }
            uint64_t a_va = 0ULL, c_va = 0ULL;
            if (!rctx.bufs->mme_addrs_cb || !rctx.bufs->mme_addrs_cb(*rec, a_va, c_va, e)) return false;
            const std::string wkey = "L" + std::to_string(li) + "." + std::string(name);
            const auto wit = rctx.bufs->op_weight_vas.find(wkey);
            if (wit == rctx.bufs->op_weight_vas.end() || wit->second == 0ULL) {
                if (e != nullptr) *e = "cp4: missing weight VA for " + wkey;
                return false;
            }
            if (!cp4_append_bf16_mme(r, rctx.bp->driver, rec->mme_shape, a_va, wit->second, c_va,
                                     cur_wait(), chain, e)) {
                return false;
            }
            prev_grp = ::ge::kScalGroupMme;
            return true;
        };
        auto emit_tpc_named = [&](const char* name) -> bool {
            const auto* rec = rctx.find_op(static_cast<int32_t>(li), name);
            if (rec == nullptr) {
                if (e != nullptr) *e = "cp4: missing TPC op L" + std::to_string(li) + "." + name;
                return false;
            }
            ::ge::ChainOpSpec cop{};
            cop.engine_group = ::ge::kScalGroupTpc;
            cop.wait_before  = cur_wait();
            cop.signal_after = true;
            if (!cp4_bind_tpc_op(rctx.bp->driver, *rctx.bufs, *rec, cop.tpc, e)) return false;
            chain.push_back(std::move(cop));
            prev_grp = ::ge::kScalGroupTpc;
            return true;
        };

        if (ratio == 1u) {
            if (!emit_mme_named("csa_wkv_r1")) return false;
        } else {
            if (!emit_mme_named("csa_wkv") || !emit_mme_named("csa_wgate") || !emit_tpc_named("csa_pool")) {
                return false;
            }
        }
        if (!emit_tpc_named("csa_norm")) return false;
        // Important: `idx_wk` reads RoPE-free `csa_lat` BEFORE `csa_kv_rope` modifies it in-place!
        const bool has_idx_k = (rctx.find_op(static_cast<int32_t>(li), "idx_wk") != nullptr);
        if (has_idx_k) {
            if (!emit_mme_named("idx_wk") || !emit_tpc_named("idx_k_norm") ||
                !emit_tpc_named("idx_k_rope") || !emit_tpc_named("idx_k_fp4")) {
                return false;
            }
        }
        if (!emit_tpc_named("csa_kv_rope") || !emit_tpc_named("csa_kv_fp4")) return false;
        if (!cp4_exec_chain_sync(r.card.dev(), chain, e)) return false;

        // Pack the `tp / ratio` completed rows from `csa_lat` and `idx_k` into `comp_send_va` / `idxk_send_va`.
        const uint32_t comp_n  = rd.tp_per_rank / ratio;
        const uint64_t csa_va  = rctx.layer_buf_va(li, "csa_lat");
        const uint64_t idxk_va = rctx.layer_buf_va(li, "idx_k");
        const uint32_t kv_rowb = dims.kv_lora_rank * sizeof(uint16_t);
        const uint32_t ik_rowb = dims.idx_head_dim * sizeof(uint16_t);
        if (ratio == 1u) {
            if (!cp4_copy_hbm(r, comp_send_va, csa_va, uint64_t(comp_n) * kv_rowb, e)) return false;
            if (has_idx_k && idxk_va != 0ULL) {
                if (!cp4_copy_hbm(r, idxk_send_va, idxk_va, uint64_t(comp_n) * ik_rowb, e)) return false;
            }
        } else {
            auto pack_r2 = [&](uint64_t src_va, uint64_t dst_va, uint32_t row_b) -> bool {
                const uint32_t tpcs = std::min<uint32_t>(std::max<uint32_t>(1u, comp_n), banz::kG2DefaultTpcCores);
                const uint32_t box0 = std::max<uint32_t>(1u, (comp_n + tpcs - 1u) / tpcs);
                ::ge::TpcLaunchParams p{};
                p.kernel_text_hbm_va = r.cp4_live.moe_ops_va;
                p.code_hash          = r.cp4_live.moe_ops_hash;
                p.small_vlm          = r.cp4_live.moe_ops_svlm;
                p.grid_size[0]       = comp_n;
                p.grid_size[1]       = 1u;
                p.box_size[0]        = box0;
                p.box_size[1]        = 1u;
                p.tensors = {
                    ::ge::make_tpc_tensor_2d(src_va, ::ge::kTpcDtUint8, row_b, rd.tp_per_rank),
                    ::ge::make_tpc_tensor_2d(r.cp4_live.comp_r2_idx_va, ::ge::kTpcDtInt32, comp_n, 1u),
                    ::ge::make_tpc_tensor_2d(r.cp4_live.dummy_sc_va, ::ge::kTpcDtFp32, 1u, 1u),
                    ::ge::make_tpc_tensor_2d(dst_va, ::ge::kTpcDtUint8, row_b, comp_n),
                    ::ge::make_tpc_tensor_2d(r.cp4_live.dummy_sc_va, ::ge::kTpcDtFp32, 1u, 1u),
                    ::ge::make_tpc_tensor_2d(r.cp4_live.dummy_sc_va, ::ge::kTpcDtFp32, 1u, 1u),
                };
                p.srfs = {0u, row_b, comp_n, 0u, 4u, 0u};
                return r.card.dev().launch_tpc_sync(p, nullptr, e);
            };
            if (!pack_r2(csa_va, comp_send_va, kv_rowb)) return false;
            if (has_idx_k && idxk_va != 0ULL) {
                if (!pack_r2(idxk_va, idxk_send_va, ik_rowb)) return false;
            }
        }
        return true;
    };

    // 4. Scatter gathered compressed KV & index keys directly into this rank's standard TP4 pools.
    ops.scatter_kv_to_tp4_pool = [&](uint32_t /*rank*/, uint32_t /*li*/, uint32_t slot_id,
                                     const dw::Cp4RoundSpan& rd, uint64_t gathered_comp_va,
                                     uint64_t gathered_idxk_va, const dw::Cp4LayerKvTarget& kv,
                                     std::string* e) -> bool {
        const uint32_t ratio      = std::max<uint32_t>(1u, kv.ratio);
        const uint32_t start_ci   = rd.start_pos / ratio;
        const uint32_t total_comp = rd.round_tokens / ratio;
        const uint64_t kv_rowb    = uint64_t(kv.kv_row) * sizeof(uint16_t);
        if (!cp4_scatter_rows_coalesced(
                r, gathered_comp_va, total_comp, kv_rowb,
                [&](uint32_t i) noexcept { return kv.compressed_kv_row_va(slot_id, start_ci + i); }, e)) {
            return false;
        }
        if (kv.idx_keys_va != 0ULL && gathered_idxk_va != 0ULL) {
            const uint64_t ik_rowb = uint64_t(kv.idx_head_dim) * sizeof(uint16_t);
            const uint64_t dst_ik  = kv.index_key_row_va(slot_id, start_ci);
            if (dst_ik != 0ULL && !cp4_copy_hbm(r, dst_ik, gathered_idxk_va, uint64_t(total_comp) * ik_rowb, e)) {
                return false;
            }
        }
        return true;
    };

    // 5. Compute rank-local trailing window rows (`w_tail` rows) for seam AllGather.
    ops.compute_window_tail = [&](uint32_t /*rank*/, uint32_t li, const dw::Cp4RoundSpan& rd,
                                  uint64_t x_res_va, uint64_t win_send_va, std::string* e) -> bool {
        if (!ensure_attn_pre_done(li, x_res_va, e)) return false;
        const uint32_t w_tail = std::min<uint32_t>(
            rd.tp_per_rank, std::max<uint32_t>(r.cp4_prefill.config().win_tail_rows, dims.sliding_window));
        const uint64_t kv_rowb = uint64_t(dims.kv_lora_rank) * sizeof(uint16_t);
        const uint64_t src_va  = rctx.layer_buf_va(li, "kv") + uint64_t(rd.tp_per_rank - w_tail) * kv_rowb;
        return cp4_copy_hbm(r, win_send_va, src_va, uint64_t(w_tail) * kv_rowb, e);
    };

    // 6. Capture trailing MTP hidden taps (L37..L39): rank 3 broadcasts last `tap_n` rows into rank 0's `bp->arena`.
    ops.capture_mtp_tap = [&](uint32_t rank, uint32_t li, const dw::Cp4RoundSpan& rd,
                              uint64_t x_res_va, std::string* e) -> bool {
        if (!r.cfg->mtp || rctx.bp->driver.tap_buffers().empty()) return true;
        size_t tap_idx = 0u;
        bool matched = false;
        for (size_t ti = 0u; ti < dims.mtp_tap_layers.size(); ++ti) {
            if (dims.mtp_tap_layers[ti] == li) {
                tap_idx = ti;
                matched = true;
                break;
            }
        }
        if (!matched || tap_idx >= rctx.bp->driver.tap_buffers().size()) return true;
        const uint64_t dst_va = rctx.buf_va(rctx.bp->driver.tap_buffers()[tap_idx]);
        if (dst_va == 0ULL) return true;
        const uint32_t tap_n = std::min<uint32_t>(rd.tp_per_rank, dw::mtp::kDefaultMtpRingSize);
        const uint64_t row_b = uint64_t(dims.hc_mult) * dims.hidden_size * sizeof(uint16_t);
        const uint64_t src_va = x_res_va + uint64_t(rd.tp_per_rank - tap_n) * row_b;
        if (!coll.broadcast_bytes(rank, 3u, src_va, dst_va, uint64_t(tap_n) * row_b, e)) return false;
        if (rank == 0u && tap_idx == 0u) {
            rctx.mtp_tap_rows.clear();
            const uint32_t r3_pos_beg = rd.rank_start_pos(3u) + (rd.tp_per_rank - tap_n);
            for (uint32_t j = 0u; j < tap_n; ++j) {
                rctx.mtp_tap_rows.push_back(TapRow{j, rctx.slot_id, static_cast<int32_t>(r3_pos_beg + j)});
            }
        }
        return true;
    };

    // 7. 100% Rank-Local 64-Head Causal BF16 Attention (4 head-shards x 16H, ZERO `mixer_allreduce`!).
    ops.run_attn_64h_local = [&](uint32_t rank, uint32_t li, uint32_t slot_id, const dw::Cp4RoundSpan& rd,
                                 const dw::Cp4LayerWeightView& cw, const dw::Cp4LayerKvTarget& kv,
                                 uint64_t win_recv_all_va, uint64_t x_res_va, std::string* e) -> bool {
        if (!ensure_attn_pre_done(li, x_res_va, e)) return false;
        auto& dev = r.card.dev();
        const uint64_t kv_rowb = uint64_t(dims.kv_lora_rank) * sizeof(uint16_t);
        const uint32_t w_tail  = std::min<uint32_t>(
            rd.tp_per_rank, std::max<uint32_t>(r.cp4_prefill.config().win_tail_rows, dims.sliding_window));

        // `BANZ_DSV41_CP4_TRACE_LAYER`: this layer's sub-steps print on every rank. Every layer launches the same
        // chains; only `BANZ_DSV41_CP4_TRACE_SPLIT=1` runs the traced layer's indexer sub-steps one at a time.
        const bool tr       = (static_cast<int32_t>(li) == dw::cp4_trace_layer());
        const bool tr_split = tr && dw::cp4_trace_split_on();
        auto log_tr = [&](const char* st) {
            if (tr) {
                std::fprintf(stderr, "[CP4_TRACE] r=%u li=%u %s\n", rank, li, st);
                std::fflush(stderr);
            }
        };
        log_tr("7a_win_start");
        // 7a. Write rank (r-1)'s trailing `sliding_window` rows into `cache_va` (rank > 0), then write local `kv` rows.
        if (rank > 0u) {
            const uint32_t pre_n = std::min<uint32_t>(dims.sliding_window, w_tail);
            const uint64_t pre_src = win_recv_all_va +
                                     (uint64_t(rank - 1u) * w_tail + uint64_t(w_tail - pre_n)) * kv_rowb;
            const uint32_t pre_pos0 = rctx.pos_beg - pre_n;
            if (!cp4_scatter_rows_coalesced(
                    r, pre_src, pre_n, kv_rowb,
                    [&](uint32_t j) noexcept { return kv.window_ring_row_va(slot_id, pre_pos0 + j); }, e)) {
                return false;
            }
        }
        {
            const auto* kw_rec = rctx.find_op(static_cast<int32_t>(li), "kv_win_write");
            if (kw_rec == nullptr) {
                if (e != nullptr) *e = "cp4: missing kv_win_write on layer " + std::to_string(li);
                return false;
            }
            ::ge::TpcLaunchParams kwp{};
            if (!cp4_bind_tpc_op(rctx.bp->driver, *rctx.bufs, *kw_rec, kwp, e) ||
                !dev.launch_tpc_sync(kwp, nullptr, e)) {
                return false;
            }
        }
        log_tr("7a_win_done");

        // 7b. Local 32-head Sparse Indexer on index-source layers (L2, L8, L14, L20, L24, L28, L32, L36; ZERO idx_allreduce!).
        if (r.cfg->indexer && dims.is_index_source(li)) {
            log_tr("7b_idx_start");
            const auto& idx_index = r.active_idx.index_for(rctx.bp->driver, rctx.bp->arena);
            const auto iit = idx_index.layers.find(static_cast<int32_t>(li));
            if (iit != idx_index.layers.end()) {
                const ActiveIdxLayerOps& lo = iit->second;
                // The score planes and the kernel grid of this rank's rows; refused here (never clamped) when
                // the bucket's compiled slots, the key pool or the scratch pool cannot hold the rank's reach.
                const dw::Cp4IndexScorePlan sp = dw::plan_cp4_index_scores(
                    cp4_index_score_inputs(r, lo, kv, rctx.pos_beg, rd.tp_per_rank));
                if (!sp.ok) {
                    if (e != nullptr) *e = sp.why + " (layer " + std::to_string(li) + ")";
                    return false;
                }
                const uint32_t s_act = sp.s_act;
                const std::array<uint64_t, dw::kCp4WorldSize>& score_slots = sp.slot_va;

                const uint32_t idx_n_loc = dims.local_idx_heads(dw::kCp4WorldSize) * dims.idx_head_dim;
                const uint32_t idx_h_loc = dims.local_idx_heads(dw::kCp4WorldSize);
                const auto* iqr_rec = rctx.find_op(static_cast<int32_t>(li), "idx_q_rope");
                const auto* iqf_rec = rctx.find_op(static_cast<int32_t>(li), "idx_q_fp4");
                const auto* iwp_rec = rctx.find_op(static_cast<int32_t>(li), "idx_wproj");
                if (iqr_rec == nullptr || iqf_rec == nullptr || iwp_rec == nullptr || lo.score == nullptr) {
                    if (e != nullptr) *e = "cp4: missing indexer op records on layer " + std::to_string(li);
                    return false;
                }
                uint64_t iwp_a_va = 0ULL, iwp_c_va = 0ULL;
                if (!rctx.bufs->mme_addrs_cb || !rctx.bufs->mme_addrs_cb(*iwp_rec, iwp_a_va, iwp_c_va, e)) {
                    return false;
                }

                if (tr) {
                    std::fprintf(stderr,
                                 "[CP4_TRACE] r=%u li=%u 7b_plan s_act=%u need=%u max_comp=%u full=%u rows=%u ratio=%u "
                                 "use_cand=%d grid=(%u,%u) box=(%u,%u) scores_va=0x%llx pool=0x%llx qlat=0x%llx "
                                 "idxq=0x%llx iwp_a=0x%llx iwp_c=0x%llx wproj=0x%llx\n",
                                 rank, li, s_act, sp.need_slots, sp.max_comp, lo.full_slots, lo.rows, lo.ratio,
                                 lo.use_cand ? 1 : 0, sp.grid0, sp.grid1, sp.box0, sp.box1,
                                 static_cast<unsigned long long>(lo.scores_va),
                                 static_cast<unsigned long long>(score_slots[0]),
                                 static_cast<unsigned long long>(rctx.layer_buf_va(li, "q_lat_q8")),
                                 static_cast<unsigned long long>(rctx.layer_buf_va(li, "idx_q")),
                                 static_cast<unsigned long long>(iwp_a_va),
                                 static_cast<unsigned long long>(iwp_c_va),
                                 static_cast<unsigned long long>(cw.idx_wproj_all_bf16));
                    std::fflush(stderr);
                }
                for (uint32_t s = 0u; s < dw::kCp4WorldSize; ++s) {
                    std::vector<::ge::ChainOpSpec> ic;
                    // A sub-step boundary of the traced layer: names the launch and, under the split, runs
                    // what is queued so far as its own chain (the next op then starts a chain and waits nothing).
                    auto step = [&](const char* name) -> bool {
                        if (tr) {
                            std::fprintf(stderr, "[CP4_TRACE] r=%u li=%u s=%u %s\n", rank, li, s, name);
                            std::fflush(stderr);
                        }
                        if (!tr_split) return true;
                        const bool ran = cp4_exec_chain_sync(dev, ic, e);
                        ic.clear();
                        return ran;
                    };
                    const ::ge::ChainBarrierMode after_tpc = tr_split ? ::ge::ChainBarrierMode::kNone
                                                                      : ::ge::ChainBarrierMode::kWaitTpc;
                    const ::ge::ChainBarrierMode after_mme = tr_split ? ::ge::ChainBarrierMode::kNone
                                                                      : ::ge::ChainBarrierMode::kWaitMme;
                    dw::DenseFp8Cache::WeightEntry iqb_we{};
                    iqb_we.key          = "cp4.idx_wq_b";
                    iqb_we.weight_f8_va = cw.idx_wq_b_f8[s];
                    iqb_we.c_scale_va   = cw.idx_wq_b_scale[s];
                    iqb_we.n            = idx_n_loc;
                    iqb_we.k            = dims.q_lora_rank;
                    iqb_we.groups       = 1u;
                    dw::DenseFp8Cache::DispatchArgs ida{};
                    ida.a_bf16_va      = r.cp4_prefill.workspace().moe_all_bf16_va;
                    ida.c_bf16_va      = rctx.layer_buf_va(li, "idx_q");
                    ida.rows           = rctx.b_rows;
                    ida.allow_dual_mme = dw::dual_mme_on();
                    if (!cp4_append_dense_fp8(r, iqb_we, ida, ic, e) || !step("idx_wq_b")) return false;

                    ::ge::ChainOpSpec rp{}, fq{};
                    rp.engine_group = ::ge::kScalGroupTpc; rp.wait_before = after_tpc; rp.signal_after = true;
                    fq.engine_group = ::ge::kScalGroupTpc; fq.wait_before = ::ge::ChainBarrierMode::kWaitTpc; fq.signal_after = true;
                    if (!cp4_bind_tpc_op(rctx.bp->driver, *rctx.bufs, *iqr_rec, rp.tpc, e) ||
                        !cp4_bind_tpc_op(rctx.bp->driver, *rctx.bufs, *iqf_rec, fq.tpc, e)) {
                        return false;
                    }
                    ic.push_back(std::move(rp));
                    ic.push_back(std::move(fq));
                    if (!step("idx_q_rope_fp4")) return false;

                    const uint64_t wproj_b = cw.idx_wproj_all_bf16 +
                                             uint64_t(s) * uint64_t(idx_h_loc) * dims.hidden_size * sizeof(uint16_t);
                    if (!cp4_append_bf16_mme(r, rctx.bp->driver, iwp_rec->mme_shape, iwp_a_va, wproj_b, iwp_c_va,
                                             after_tpc, ic, e) ||
                        !step("idx_wproj")) {
                        return false;
                    }

                    // Opt-in exact BF16 MME DSA Indexer (`BANZ_DSV41_MME_INDEXER=1`): replaces TPC `idx_score`
                    // with 0-ULP BF16 MME GEMM + `<16 KiB` epilogue (saves ~1.0 s on 8K cold prefill).
                    bool ran_mme_indexer = false;
                    if (dw::mme_indexer_on() && rctx.b_rows >= dw::mme_indexer_min_rows()) {
                        auto* mip = r.mme_indexer.plan_for(dev, rctx.bp->driver, rctx.bp->arena, *rctx.bufs,
                                                           r.cfg->elfs);
                        if (mip != nullptr && mip->covers_layer(static_cast<int32_t>(li))) {
                            if (!cp4_exec_chain_sync(dev, ic, e)) return false;
                            std::string mi_err;
                            if (r.mme_indexer.run_cp4_shard(dev, *mip, static_cast<int32_t>(li), score_slots[s],
                                                            s_act, rctx.pos_beg, rd.tp_per_rank, &mi_err)) {
                                ran_mme_indexer = true;
                            } else if (!mi_err.empty()) {
                                if (e != nullptr) *e = std::move(mi_err);
                                return false;
                            }
                        }
                    }
                    if (ran_mme_indexer) {
                        continue;
                    }

                    ::ge::ChainOpSpec sc{};
                    sc.engine_group = ::ge::kScalGroupTpc;
                    sc.wait_before  = after_mme;
                    sc.signal_after = true;
                    if (!cp4_bind_tpc_op(rctx.bp->driver, *rctx.bufs, *lo.score, sc.tpc, e)) return false;
                    // Point the launch's scores at this shard's plane. `cp4_index_scores_plannable` proved the
                    // tensor is there before the round started; an unpatched launch would score into the
                    // layer's own buffer while the reduce below reads the 4 planes, so it is never launched.
                    ::ge::BlockTpcTensor* scores_t = cp4_find_scores_tensor(sc.tpc, lo);
                    if (scores_t == nullptr) {
                        if (e != nullptr) *e = "cp4: idx_score binds no [full_slots, rows] scores tensor on layer " + std::to_string(li);
                        return false;
                    }
                    const uint32_t orig_cfg = scores_t->tensor_config;
                    const uint32_t orig_pad = scores_t->padding_value;
                    *scores_t = ::ge::make_tpc_tensor_2d(score_slots[s], ::ge::kTpcDtBf16, s_act, lo.rows);
                    scores_t->tensor_config = orig_cfg;
                    scores_t->padding_value = orig_pad;
                    sc.tpc.grid_size[0] = sp.grid0;
                    sc.tpc.grid_size[1] = sp.grid1;
                    sc.tpc.grid_size[2] = 1u;
                    sc.tpc.box_size[0]  = sp.box0;
                    sc.tpc.box_size[1]  = sp.box1;
                    sc.tpc.box_size[2]  = 1u;
                    ic.push_back(std::move(sc));
                    if (!step("idx_score") || !cp4_exec_chain_sync(dev, ic, e)) return false;
                }

                log_tr("7b_idx_scores_done");
                // Local canonical 4-shard BF16 sum -> `lo.scores_va` (ZERO `idx_allreduce`!).
                if (!cp4_reduce_bf16_n(r, dw::kCp4WorldSize, score_slots.data(), lo.scores_va,
                                       size_t(s_act) * size_t(lo.rows), e)) {
                    return false;
                }
                log_tr("7b_idx_reduce_done");

                // Run `idx_cand_select/emit` (if producer layer) and `idx_select/emit` trimmed to `s_act`.
                auto run_sel_emit = [&](const banz::OpDispatchRecord* sel_rec, const char* emit_name) -> bool {
                    if (sel_rec == nullptr) return true;
                    const auto* em_rec = rctx.find_op(static_cast<int32_t>(li), emit_name);
                    if (em_rec == nullptr) {
                        if (e != nullptr) *e = "cp4: missing " + std::string(emit_name);
                        return false;
                    }
                    std::vector<::ge::ChainOpSpec> sec;
                    ::ge::ChainOpSpec sop{}, eop{};
                    sop.engine_group = ::ge::kScalGroupTpc; sop.wait_before = ::ge::ChainBarrierMode::kNone; sop.signal_after = true;
                    eop.engine_group = ::ge::kScalGroupTpc; eop.wait_before = ::ge::ChainBarrierMode::kWaitTpc; eop.signal_after = true;
                    if (!cp4_bind_tpc_op(rctx.bp->driver, *rctx.bufs, *sel_rec, sop.tpc, e) ||
                        !cp4_bind_tpc_op(rctx.bp->driver, *rctx.bufs, *em_rec, eop.tpc, e)) {
                        return false;
                    }
                    for (::ge::BlockTpcTensor& t : sop.tpc.tensors) {
                        const uint64_t tva = uint64_t(t.base_addr_low) | (uint64_t(t.base_addr_high) << 32u);
                        if (tva == lo.scores_va && t.dim_0_size == lo.full_slots && t.dim_1_size == lo.rows) {
                            const uint32_t orig_cfg = t.tensor_config;
                            const uint32_t orig_pad = t.padding_value;
                            t = ::ge::make_tpc_tensor_2d(lo.scores_va, ::ge::kTpcDtBf16, s_act, lo.rows);
                            t.tensor_config = orig_cfg;
                            t.padding_value = orig_pad;
                            break;
                        }
                    }
                    sop.tpc.grid_size[0] = 1u;
                    sop.tpc.grid_size[1] = lo.rows;
                    sop.tpc.grid_size[2] = 1u;
                    sop.tpc.box_size[0]  = 1u;
                    sop.tpc.box_size[1]  = std::max<uint32_t>(1u, (lo.rows + banz::kG2DefaultTpcCores - 1u) /
                                                                       banz::kG2DefaultTpcCores);
                    sop.tpc.box_size[2]  = 1u;
                    sec.push_back(std::move(sop));
                    sec.push_back(std::move(eop));
                    return cp4_exec_chain_sync(dev, sec, e);
                };
                if (lo.cand_select != nullptr && !run_sel_emit(lo.cand_select, "idx_cand_emit")) return false;
                if (!run_sel_emit(lo.select, "idx_emit")) return false;
                log_tr("7b_idx_all_done");
            }
        }
        log_tr("7c_head_shards_start");

        // 7c. 4 Head-Shards (4 x 16 = 64 heads) locally on-card: q_b -> q_rope -> BF16 MME FlashAttn ->
        //     inv_rope -> o_act_quant -> wo_a -> oa_act_quant -> wo_b -> shard_attn_out_va[s].
        const uint32_t loc_h   = dims.local_heads(dw::kCp4WorldSize);
        const uint32_t qb_n    = loc_h * dims.head_dim;
        const uint32_t loc_og  = dims.local_o_groups(dw::kCp4WorldSize);
        const uint32_t woa_in  = dims.o_group_in_dim();
        const uint32_t wob_k   = loc_og * dims.o_lora_rank;
        const bool     oa_fp8  = r.cp4_prefill.config().attn_oa_fp8;

        const auto* qr_rec = rctx.find_op(static_cast<int32_t>(li), "attn_causal_paged/rope_tail_bf16");
        const auto* sk_rec = rctx.find_op(static_cast<int32_t>(li), "attn_causal_paged/mla_dsa_attn_decode_sink_bf16");
        if (qr_rec == nullptr) {
            qr_rec = rctx.find_op(static_cast<int32_t>(li), "attn_mla_dsa_sparse/rope_tail_bf16");
            sk_rec = rctx.find_op(static_cast<int32_t>(li), "attn_mla_dsa_sparse/mla_dsa_attn_decode_sink_bf16");
        }
        const auto* oir_rec = rctx.find_op(static_cast<int32_t>(li), "attn_o_rope_inverse");
        const auto* oaq_rec = rctx.find_op(static_cast<int32_t>(li), "attn_o_act_quant");
        const auto* woa_rec = rctx.find_op(static_cast<int32_t>(li), "attn_o_a_proj");
        const auto* oab_rec = rctx.find_op(static_cast<int32_t>(li), "attn_oa_act_quant");
        const auto* pst_rec = rctx.find_op(static_cast<int32_t>(li), "mhc_post_mixer_scatter/mhc_ms_post_bf16");
        if (qr_rec == nullptr || sk_rec == nullptr || oir_rec == nullptr || oaq_rec == nullptr ||
            oab_rec == nullptr || pst_rec == nullptr || (!oa_fp8 && woa_rec == nullptr)) {
            if (e != nullptr) *e = "cp4: missing attention op record on layer " + std::to_string(li);
            return false;
        }

        const uint64_t q_lat_va = r.cp4_prefill.workspace().moe_all_bf16_va;
        const uint64_t q_va     = rctx.layer_buf_va(li, "q");
        const uint64_t attn_o   = rctx.layer_buf_va(li, "attn_o");
        const uint64_t attn_oa  = rctx.layer_buf_va(li, "attn_oa");
        const uint64_t attn_oaq = rctx.layer_buf_va(li, "attn_oa_q8");
        const uint64_t attn_out = rctx.layer_buf_va(li, "attn_out");
        const uint64_t attn_hc  = rctx.layer_buf_va(li, "attn_hc");

        for (uint32_t s = 0u; s < dw::kCp4WorldSize; ++s) {
            // (i) q_b + q_rope
            {
                std::vector<::ge::ChainOpSpec> qc;
                dw::DenseFp8Cache::WeightEntry qb_we{};
                qb_we.key          = "cp4.mla_q_b_proj";
                qb_we.weight_f8_va = cw.qb_f8[s];
                qb_we.c_scale_va   = cw.qb_scale[s];
                qb_we.n            = qb_n;
                qb_we.k            = dims.q_lora_rank;
                qb_we.groups       = 1u;
                dw::DenseFp8Cache::DispatchArgs qda{};
                qda.a_bf16_va      = q_lat_va;
                qda.c_bf16_va      = q_va;
                qda.rows           = rctx.b_rows;
                qda.allow_dual_mme = dw::dual_mme_on();
                if (!cp4_append_dense_fp8(r, qb_we, qda, qc, e)) return false;

                ::ge::ChainOpSpec qr{};
                qr.engine_group = ::ge::kScalGroupTpc;
                qr.wait_before  = ::ge::ChainBarrierMode::kWaitTpc;
                qr.signal_after = true;
                if (!cp4_bind_tpc_op(rctx.bp->driver, *rctx.bufs, *qr_rec, qr.tpc, e)) return false;
                qc.push_back(std::move(qr));
                if (!cp4_exec_chain_sync(dev, qc, e)) return false;
            }

            if (tr) {
                std::fprintf(stderr, "[CP4_TRACE] r=%u li=%u 7c_shard_%u_qb_done ma=%d\n", rank, li, s,
                             (rctx.ma_plans != nullptr && (*rctx.ma_plans)[s].layer_mask[li] != 0u) ? 1 : 0);
                std::fflush(stderr);
            }
            // (ii) 16-head Causal BF16 Attention (`mme_attn` BF16 primary, TPC sink fallback).
            if (rctx.ma_plans != nullptr && (*rctx.ma_plans)[s].layer_mask[li] != 0u) {
                // `crew_key = nullptr, world = 1u` keeps each CP4 rank's distinct causal tile schedule isolated!
                if (!r.mme_attn.run_layer(dev, (*rctx.ma_plans)[s], static_cast<int32_t>(li), rd.tp_per_rank, e,
                                          /*crew_key=*/nullptr, rank, /*world=*/1u, /*prior_async=*/false)) {
                    return false;
                }
                if (tr) {
                    std::fprintf(stderr, "[CP4_TRACE] r=%u li=%u 7c_shard_%u_ma_done\n", rank, li, s);
                    std::fflush(stderr);
                }
            } else {
                ::ge::TpcLaunchParams sp{};
                if (!cp4_bind_tpc_op(rctx.bp->driver, *rctx.bufs, *sk_rec, sp, e)) return false;
                const uint64_t sink_va = cw.attn_sink_all_f32 + uint64_t(s) * uint64_t(loc_h) * sizeof(float);
                sp.tensors[8].base_addr_low  = static_cast<uint32_t>(sink_va & 0xFFFFFFFFULL);
                sp.tensors[8].base_addr_high = static_cast<uint32_t>(sink_va >> 32u);
                if (!dev.launch_tpc_sync(sp, nullptr, e)) return false;
            }

            // (iii) inv_rope -> o_act_quant -> attn_o_a_proj -> oa_act_quant -> attn_o_b_proj -> shard_attn_out_va[s].
            {
                std::vector<::ge::ChainOpSpec> oc;
                ::ge::ChainOpSpec ir{}, oq{}, obq{};
                ir.engine_group  = ::ge::kScalGroupTpc; ir.wait_before  = ::ge::ChainBarrierMode::kNone;    ir.signal_after  = true;
                oq.engine_group  = ::ge::kScalGroupTpc; oq.wait_before  = ::ge::ChainBarrierMode::kWaitTpc; oq.signal_after  = true;
                obq.engine_group = ::ge::kScalGroupTpc; obq.wait_before = ::ge::ChainBarrierMode::kWaitTpc; obq.signal_after = true;
                if (!cp4_bind_tpc_op(rctx.bp->driver, *rctx.bufs, *oir_rec, ir.tpc, e) ||
                    !cp4_bind_tpc_op(rctx.bp->driver, *rctx.bufs, *oaq_rec, oq.tpc, e) ||
                    !cp4_bind_tpc_op(rctx.bp->driver, *rctx.bufs, *oab_rec, obq.tpc, e)) {
                    return false;
                }
                oc.push_back(std::move(ir));
                oc.push_back(std::move(oq));

                if (oa_fp8) {
                    dw::DenseFp8Cache::WeightEntry woa_we{};
                    woa_we.key          = "cp4.attn_o_a_proj";
                    woa_we.weight_f8_va = cw.wo_a_f8[s];
                    woa_we.c_scale_va   = cw.wo_a_scale[s];
                    woa_we.n            = dims.o_lora_rank;
                    woa_we.k            = woa_in;
                    woa_we.groups       = loc_og;
                    dw::DenseFp8Cache::DispatchArgs oada{};
                    oada.a_bf16_va      = attn_o;
                    oada.c_bf16_va      = attn_oa;
                    oada.rows           = rctx.b_rows;
                    oada.allow_dual_mme = false;
                    oada.entry_wait     = ::ge::ChainBarrierMode::kWaitTpc;
                    if (!cp4_append_dense_fp8(r, woa_we, oada, oc, e)) return false;
                } else {
                    if (!cp4_append_bf16_mme(r, rctx.bp->driver, woa_rec->mme_shape, attn_o, cw.wo_a_f8[s], attn_oa,
                                             ::ge::ChainBarrierMode::kWaitTpc, oc, e)) {
                        return false;
                    }
                    obq.wait_before = ::ge::ChainBarrierMode::kWaitMme;
                }
                oc.push_back(std::move(obq));

                dw::DenseFp8Cache::WeightEntry wob_we{};
                wob_we.key          = "cp4.attn_o_b_proj";
                wob_we.weight_f8_va = cw.wo_b_f8[s];
                wob_we.c_scale_va   = cw.wo_b_scale[s];
                wob_we.n            = dims.hidden_size;
                wob_we.k            = wob_k;
                wob_we.groups       = 1u;
                dw::DenseFp8Cache::DispatchArgs obda{};
                obda.a_bf16_va      = attn_oaq;
                obda.c_bf16_va      = r.cp4_live.shard_attn_out_va[s];
                obda.rows           = rctx.b_rows;
                obda.allow_dual_mme = dw::dual_mme_on();
                obda.entry_wait     = ::ge::ChainBarrierMode::kWaitTpc;
                if (!cp4_append_dense_fp8(r, wob_we, obda, oc, e)) return false;

                if (!cp4_exec_chain_sync(dev, oc, e)) return false;
            }
        }

        // 7d. Local canonical 4-shard BF16 reduction `(((Y0 + Y1) + Y2) + Y3)` -> `attn_out` (ZERO `mixer_allreduce`!).
        if (!cp4_reduce_bf16_n(r, dw::kCp4WorldSize, r.cp4_live.shard_attn_out_va.data(), attn_out,
                               size_t(rd.tp_per_rank) * size_t(dims.hidden_size), e)) {
            return false;
        }

        // 7e. `mhc_post_mixer_scatter/mhc_ms_post_bf16` -> `attn_hc` -> `x_res_va`.
        ::ge::TpcLaunchParams post_p{};
        if (!cp4_bind_tpc_op(rctx.bp->driver, *rctx.bufs, *pst_rec, post_p, e) ||
            !dev.launch_tpc_sync(post_p, nullptr, e)) {
            return false;
        }
        const uint64_t x_bytes = uint64_t(rd.tp_per_rank) * dims.hc_mult * dims.hidden_size * sizeof(uint16_t);
        return cp4_copy_hbm(r, x_res_va, attn_hc, x_bytes, e);
    };

    // 8. Persist rank 3's final trailing window rows into EVERY rank's `kv.cache_va` ring so TP4 decode/tail matches.
    ops.scatter_window_ring = [&](uint32_t /*rank*/, uint32_t /*li*/, uint32_t slot_id,
                                  const dw::Cp4RoundSpan& rd, uint64_t win_recv_all_va,
                                  const dw::Cp4LayerKvTarget& kv, std::string* e) -> bool {
        const uint32_t w_tail = std::min<uint32_t>(
            rd.tp_per_rank, std::max<uint32_t>(r.cp4_prefill.config().win_tail_rows, dims.sliding_window));
        const uint32_t keep_n  = std::min<uint32_t>(w_tail, kv.ring);
        const uint64_t kv_rowb = uint64_t(dims.kv_lora_rank) * sizeof(uint16_t);
        const uint64_t r3_src  = win_recv_all_va + (uint64_t(3u) * w_tail + uint64_t(w_tail - keep_n)) * kv_rowb;
        const uint32_t pos0    = rd.start_pos + rd.round_tokens - keep_n;
        return cp4_scatter_rows_coalesced(
            r, r3_src, keep_n, kv_rowb,
            [&](uint32_t j) noexcept { return kv.window_ring_row_va(slot_id, pos0 + j); }, e);
    };

    // 9. FFN prep (`mhc_pre_ffn`), router (`dsv4_moe_gate` + `moe_route`), and per-row FP8 quant of `ffn_in_q8`.
    ops.run_ffn_prep_and_route = [&](uint32_t /*rank*/, uint32_t li, const dw::Cp4RoundSpan& rd,
                                     uint64_t /*x_res_va*/, uint64_t local_x_fp8_va, uint64_t local_xs_va,
                                     uint64_t local_topk_ids_va, uint64_t local_topk_w_va, std::string* e) -> bool {
        std::vector<::ge::ChainOpSpec> fc;
        auto push_tpc = [&](const char* name, ::ge::ChainBarrierMode w) -> bool {
            const auto* rec = rctx.find_op(static_cast<int32_t>(li), name);
            if (rec == nullptr) {
                if (e != nullptr) *e = "cp4: missing L" + std::to_string(li) + "." + name;
                return false;
            }
            ::ge::ChainOpSpec op{};
            op.engine_group = ::ge::kScalGroupTpc;
            op.wait_before  = w;
            op.signal_after = true;
            if (!cp4_bind_tpc_op(rctx.bp->driver, *rctx.bufs, *rec, op.tpc, e)) return false;
            fc.push_back(std::move(op));
            return true;
        };
        if (!push_tpc("mhc_pre_ffn_collapse/banz_dsv4_hc_mixes_f32", ::ge::ChainBarrierMode::kNone) ||
            !push_tpc("mhc_pre_ffn_collapse/mhc_sinkhorn_f32", ::ge::ChainBarrierMode::kWaitTpc) ||
            !push_tpc("mhc_pre_ffn_collapse/banz_dsv4_hc_norm_q32_bf16", ::ge::ChainBarrierMode::kWaitTpc)) {
            return false;
        }
        const auto* gate_rec = rctx.find_op(static_cast<int32_t>(li), "dsv4_moe_gate");
        if (gate_rec == nullptr) {
            if (e != nullptr) *e = "cp4: missing dsv4_moe_gate on layer " + std::to_string(li);
            return false;
        }
        uint64_t ga_va = 0ULL, gc_va = 0ULL;
        const std::string gkey = "L" + std::to_string(li) + ".dsv4_moe_gate";
        const auto git = rctx.bufs->op_weight_vas.find(gkey);
        if (!rctx.bufs->mme_addrs_cb || !rctx.bufs->mme_addrs_cb(*gate_rec, ga_va, gc_va, e) ||
            git == rctx.bufs->op_weight_vas.end() || git->second == 0ULL) {
            if (e != nullptr && e->empty()) *e = "cp4: missing dsv4_moe_gate buffers";
            return false;
        }
        if (!cp4_append_bf16_mme(r, rctx.bp->driver, gate_rec->mme_shape, ga_va, git->second, gc_va,
                                 ::ge::ChainBarrierMode::kWaitTpc, fc, e)) {
            return false;
        }
        if (!push_tpc("moe_route", ::ge::ChainBarrierMode::kWaitMme)) return false;

        // Quantize `ffn_in_q8` [tp, hidden] BF16 -> `local_x_fp8_va` + `local_xs_va`.
        {
            ::ge::ChainOpSpec qop{};
            qop.engine_group = ::ge::kScalGroupTpc;
            qop.wait_before  = ::ge::ChainBarrierMode::kWaitTpc;
            qop.signal_after = true;
            qop.tpc          = dw::build_bf16_to_f8_row_launch(
                r.dense_fp8.row_va, r.dense_fp8.row_hash, r.dense_fp8.row_small_vlm,
                rctx.layer_buf_va(li, "ffn_in_q8"), local_x_fp8_va, local_xs_va, r.cp4_live.dummy_sc_va,
                dims.hidden_size, rd.tp_per_rank);
            fc.push_back(std::move(qop));
        }
        if (!cp4_exec_chain_sync(r.card.dev(), fc, e)) return false;

        const uint64_t tk_bytes = uint64_t(rd.tp_per_rank) * dims.top_k * sizeof(int32_t);
        if (!cp4_copy_hbm(r, local_topk_ids_va, rctx.layer_buf_va(li, "topk_ids"), tk_bytes, e) ||
            !cp4_copy_hbm(r, local_topk_w_va, rctx.layer_buf_va(li, "topk_w"), tk_bytes, e)) {
            return false;
        }
        return true;
    };

    // 10. Local unsharded Shared Expert (`dsv4_shared_up -> swiglu -> dsv4_shared_down`, ZERO AllReduce!).
    ops.run_shared_expert_slices = [&](uint32_t /*rank*/, uint32_t li, const dw::Cp4RoundSpan& rd,
                                       uint32_t slice_beg, uint32_t slice_end, const dw::Cp4LayerWeightView& cw,
                                       uint64_t local_x_fp8_va, uint64_t local_xs_va, uint64_t se_out_va,
                                       std::string* e) -> bool {
        const ::ge::TpcKernelSlot* sw_slot = rctx.bp->driver.executor().tpc_registry().find("banz_dsv4_swiglu_q32_bf16");
        if (sw_slot == nullptr) {
            if (e != nullptr) *e = "cp4: missing banz_dsv4_swiglu_q32_bf16 kernel";
            return false;
        }
        const uint64_t sh_gu_va  = rctx.layer_buf_va(li, "sh_gu");
        const uint64_t sh_act_va = rctx.layer_buf_va(li, "sh_act");
        const uint64_t dummy_w   = rctx.layer_buf_va(li, "topk_w");

        dw::DenseFp8Cache::WeightEntry up_we{};
        up_we.key          = "cp4.dsv4_shared_up";
        up_we.weight_f8_va = cw.shared_up_f8[0];
        up_we.c_scale_va   = cw.shared_up_scale[0];
        up_we.n            = 2u * dims.shared_inter;
        up_we.k            = dims.hidden_size;
        up_we.groups       = 1u;

        dw::DenseFp8Cache::WeightEntry dn_we{};
        dn_we.key          = "cp4.dsv4_shared_down";
        dn_we.weight_f8_va = cw.shared_dn_f8[0];
        dn_we.c_scale_va   = cw.shared_dn_scale[0];
        dn_we.n            = dims.hidden_size;
        dn_we.k            = dims.shared_inter;
        dn_we.groups       = 1u;

        for (uint32_t si = slice_beg; si < slice_end && si < rd.slices.size(); ++si) {
            const auto& sl = rd.slices[si];
            if (sl.real_rows == 0u) continue;
            std::vector<::ge::ChainOpSpec> sc;
            dw::DenseFp8Cache::DispatchArgs uda{};
            uda.a_bf16_va        = rctx.layer_buf_va(li, "ffn_in_q8") +
                                   uint64_t(sl.local_offset) * dims.hidden_size * sizeof(uint16_t);
            uda.c_bf16_va        = sh_gu_va;
            uda.a_f8_va          = local_x_fp8_va + uint64_t(sl.local_offset) * dims.hidden_size;
            uda.row_scale_va     = local_xs_va + uint64_t(sl.local_offset) * sizeof(float);
            uda.rows             = sl.real_rows;
            uda.allow_dual_mme   = dw::dual_mme_on();
            uda.skip_input_quant = true;
            if (!cp4_append_dense_fp8(r, up_we, uda, sc, e)) return false;

            ::ge::ChainOpSpec sw{};
            sw.engine_group = ::ge::kScalGroupTpc;
            sw.wait_before  = ::ge::ChainBarrierMode::kWaitTpc;
            sw.signal_after = true;
            sw.tpc          = dw::CompactMoeCache::make_swiglu_params(
                *sw_slot, sh_gu_va, dummy_w, sh_act_va, dims.shared_inter, sl.real_rows);
            sw.tpc.srfs[1]  = 0u; // use_weight = 0 for shared expert
            sc.push_back(std::move(sw));

            dw::DenseFp8Cache::DispatchArgs dda{};
            dda.a_bf16_va      = sh_act_va;
            dda.c_bf16_va      = se_out_va + uint64_t(sl.local_offset) * dims.hidden_size * sizeof(uint16_t);
            dda.rows           = sl.real_rows;
            dda.allow_dual_mme = dw::dual_mme_on();
            dda.entry_wait     = ::ge::ChainBarrierMode::kWaitTpc;
            if (!cp4_append_dense_fp8(r, dn_we, dda, sc, e)) return false;

            if (!cp4_exec_chain_sync(r.card.dev(), sc, e)) return false;
        }
        return true;
    };

    // 11. 1x Global EP4 Routed MoE pass across all `4 * Tp` tokens.
    ops.run_global_moe_local_experts = [&](uint32_t /*rank*/, uint32_t li, const dw::Cp4RoundSpan& rd,
                                           uint64_t all_x_fp8_va, uint64_t all_xs_va,
                                           uint64_t all_topk_ids_va, uint64_t all_topk_w_va,
                                           uint64_t moe_all_bf16_va, std::string* e) -> bool {
        return cp4_run_global_moe_ep4(r, *rctx.bp, *rctx.cmp, li, rd, all_x_fp8_va, all_xs_va,
                                      all_topk_ids_va, all_topk_w_va, moe_all_bf16_va, e);
    };

    // 12. Add reduced routed MoE + local shared expert -> `ffn_out`, run `mhc_post_ffn_scatter` -> `x_res_va`.
    ops.run_ffn_combine_post = [&](uint32_t /*rank*/, uint32_t li, const dw::Cp4RoundSpan& rd,
                                   uint64_t moe_local_bf16_va, uint64_t se_out_va, uint64_t x_res_va,
                                   std::string* e) -> bool {
        const uint64_t ffn_out_va = rctx.layer_buf_va(li, "ffn_out");
        const uint64_t hc_out_va  = rctx.layer_buf_va(li, "hc");
        const uint64_t pair_vas[2] = {moe_local_bf16_va, se_out_va};
        if (!cp4_reduce_bf16_n(r, 2u, pair_vas, ffn_out_va,
                               size_t(rd.tp_per_rank) * size_t(dims.hidden_size), e)) {
            return false;
        }
        const auto* pf_rec = rctx.find_op(static_cast<int32_t>(li), "mhc_post_ffn_scatter/mhc_ms_post_bf16");
        if (pf_rec == nullptr) {
            if (e != nullptr) *e = "cp4: missing mhc_post_ffn_scatter on layer " + std::to_string(li);
            return false;
        }
        ::ge::TpcLaunchParams pfp{};
        if (!cp4_bind_tpc_op(rctx.bp->driver, *rctx.bufs, *pf_rec, pfp, e) ||
            !r.card.dev().launch_tpc_sync(pfp, nullptr, e)) {
            return false;
        }
        const uint64_t x_bytes = uint64_t(rd.tp_per_rank) * dims.hc_mult * dims.hidden_size * sizeof(uint16_t);
        return cp4_copy_hbm(r, x_res_va, hc_out_va, x_bytes, e);
    };

    // 13. Final-token LM head on all 4 ranks (vocab-sharded) when `tail_cnt == 0` and last row wants logits.
    ops.run_final_lm_head = [&](uint32_t rank, const dw::Cp4RoundSpan& rd,
                                uint64_t last_token_x_va, std::string* e) -> bool {
        const uint32_t last_li    = dims.num_layers - 1u;
        const uint32_t last_owner = rd.last_token_owner_rank();
        const uint64_t ffn_pre_bp = rctx.layer_buf_va(last_li, "ffn_pre");
        std::array<float, 4> pre_vals = {1.0f, 0.0f, 0.0f, 0.0f};
        bool local_pre_ok = true;
        if (rank == last_owner && ffn_pre_bp != 0ULL) {
            // `ffn_pre` in `bp->arena` is row-fastest {b_rows, hc}: copy c of row (tp-1) is at (tp-1) + c * b_rows.
            std::vector<float> all_pre(size_t(rctx.b_rows) * dims.hc_mult, 0.0f);
            std::string gerr;
            if (!r.card.get(ffn_pre_bp, all_pre.data(), all_pre.size() * sizeof(float), gerr)) {
                local_pre_ok = false;
                if (e != nullptr) *e = std::move(gerr);
                mesh.abort();
            } else {
                for (uint32_t c = 0u; c < std::min<uint32_t>(4u, dims.hc_mult); ++c) {
                    pre_vals[c] = all_pre[size_t(c) * rctx.b_rows + (rd.tp_per_rank - 1u)];
                }
            }
        }
        if (!local_pre_ok) return false;
        uint64_t w0 = 0ULL, w1 = 0ULL;
        std::memcpy(&w0, &pre_vals[0], sizeof(w0));
        std::memcpy(&w1, &pre_vals[2], sizeof(w1));
        uint64_t bw0 = 0ULL, bw1 = 0ULL;
        if (!mesh.broadcast_u64_checked(rank, last_owner, w0, bw0, e) ||
            !mesh.broadcast_u64_checked(rank, last_owner, w1, bw1, e)) {
            return false;
        }
        std::memcpy(&pre_vals[0], &bw0, sizeof(bw0));
        std::memcpy(&pre_vals[2], &bw1, sizeof(bw1));

        // Run 1-row `final_norm` + `lm_head_sram_shortlist` on `r.driver` / `r.arena`.
        const auto& one_plan = r.driver.activation_plan();
        const act::PlannedBuffer* b_hc   = one_plan.find("L" + std::to_string(last_li) + ".hc");
        const act::PlannedBuffer* b_pre  = one_plan.find("L" + std::to_string(last_li) + ".ffn_pre");
        const act::PlannedBuffer* b_fin  = one_plan.find("step.final");
        const act::PlannedBuffer* b_log  = one_plan.find("step.logits");
        if (b_hc == nullptr || b_pre == nullptr || b_fin == nullptr || b_log == nullptr) {
            if (e != nullptr) *e = "cp4: missing 1-row final_norm / lm_head buffers";
            return false;
        }
        const uint64_t tok_bytes = uint64_t(dims.hc_mult) * dims.hidden_size * sizeof(uint16_t);
        if (!cp4_copy_hbm(r, r.arena + b_hc->offset, last_token_x_va, tok_bytes, e)) return false;
        std::string perr;
        if (!r.card.put(r.arena + b_pre->offset, pre_vals.data(), dims.hc_mult * sizeof(float), perr)) {
            if (e != nullptr) *e = std::move(perr);
            return false;
        }

        banz::LiveStepBuffers& one_bufs = r.driver.step_buffers(r.arena);
        const banz::OpDispatchRecord* fn_rec = nullptr;
        const banz::OpDispatchRecord* lm_rec = nullptr;
        for (const auto& op : r.driver.trace().ops) {
            if (op.op_name == "final_norm") fn_rec = &op;
            else if (op.op_name == "lm_head_sram_shortlist") lm_rec = &op;
        }
        if (fn_rec == nullptr || lm_rec == nullptr) {
            if (e != nullptr) *e = "cp4: missing final_norm or lm_head_sram_shortlist op";
            return false;
        }
        uint64_t lm_a = 0ULL, lm_c = 0ULL;
        const auto lmw = one_bufs.op_weight_vas.find("lm_head_sram_shortlist");
        if (!one_bufs.mme_addrs_cb || !one_bufs.mme_addrs_cb(*lm_rec, lm_a, lm_c, e) ||
            lmw == one_bufs.op_weight_vas.end() || lmw->second == 0ULL) {
            if (e != nullptr && e->empty()) *e = "cp4: missing lm_head weight VA";
            return false;
        }
        std::vector<::ge::ChainOpSpec> lmc;
        ::ge::ChainOpSpec fnop{};
        fnop.engine_group = ::ge::kScalGroupTpc;
        fnop.wait_before  = ::ge::ChainBarrierMode::kNone;
        fnop.signal_after = true;
        if (!cp4_bind_tpc_op(r.driver, one_bufs, *fn_rec, fnop.tpc, e)) return false;
        lmc.push_back(std::move(fnop));
        if (!cp4_append_bf16_mme(r, r.driver, lm_rec->mme_shape, lm_a, lmw->second, lm_c,
                                 ::ge::ChainBarrierMode::kWaitTpc, lmc, e)) {
            return false;
        }
        if (!cp4_exec_chain_sync(r.card.dev(), lmc, e)) return false;

        const size_t last_idx = n - 1u;
        const BatchRow& lw = rows[last_idx];
        std::vector<float> lbuf;
        if (!read_logits(r, lbuf, perr)) {
            if (e != nullptr) *e = std::move(perr);
            return false;
        }
        if (lw.want_greedy && argmax_out != nullptr && last_idx < argmax_out->size()) {
            (*argmax_out)[last_idx] = scan_argmax_shard(lbuf.data(), lbuf.size());
        }
        if (lw.want_topk && topk_out != nullptr && last_idx < topk_out->size()) {
            (*topk_out)[last_idx] = scan_topk64_shard(lbuf.data(), lbuf.size());
        }
        if (lw.want_logits && last_idx < out.size()) {
            out[last_idx] = std::move(lbuf);
        }
        return true;
    };

    // TP4 subrange callback for optional 1-token odd lead and trailing `< 256`-token tail.
    auto run_tp4_subrange = [&](uint32_t start_idx, uint32_t count, std::string* e) -> bool {
        if (count == 0u) return true;
        std::vector<std::vector<float>> sub_out(count);
        std::vector<RankArgmax>         sub_am;
        std::vector<RankTopkRow>        sub_tk;
        if (argmax_out != nullptr) sub_am.assign(count, RankArgmax{});
        if (topk_out != nullptr) sub_tk.assign(count, RankTopkRow{});
        std::string serr;
        const bool ok = step_batched(r, rows + start_idx, count, padded, sub_out, serr,
                                     argmax_out != nullptr ? &sub_am : nullptr,
                                     topk_out != nullptr ? &sub_tk : nullptr);
        if (!ok) {
            if (e != nullptr) *e = std::move(serr);
            return false;
        }
        for (uint32_t j = 0u; j < count; ++j) {
            const size_t dst_i = size_t(start_idx) + j;
            if (dst_i < out.size()) out[dst_i] = std::move(sub_out[j]);
            if (argmax_out != nullptr && dst_i < argmax_out->size()) (*argmax_out)[dst_i] = sub_am[j];
            if (topk_out != nullptr && dst_i < topk_out->size()) (*topk_out)[dst_i] = sub_tk[j];
        }
        return true;
    };

    // Execute leading odd token (if any), all CP4 rounds, MTP tap sink, and trailing `< 256`-token TP4 tail.
    if (preview.leading_tp4_count > 0u) {
        if (!run_tp4_subrange(preview.leading_tp4_start_idx, preview.leading_tp4_count, &err)) {
            return dw::Cp4RunStatus::kError;
        }
    }
    for (const dw::Cp4RoundSpan& rd : preview.rounds) {
        if (!prepare_round_ctx(preview.slot_id, rd, &err)) return dw::Cp4RunStatus::kError;
        if (r.cp4_direct_chain.is_ready() && r.cp4_direct_chain_live.ready) {
            const dw::Cp4LayerOps direct_ops = r.cp4_direct_chain.make_layer_ops();
            if (!r.cp4_prefill.run_prefill_4rank(preview.slot_id, cp4_rows.data(), rd, kv_targets, direct_ops, coll,
                                                 &err)) {
                return dw::Cp4RunStatus::kError;
            }
        } else if (!r.cp4_prefill.run_prefill_4rank(preview.slot_id, cp4_rows.data(), rd, kv_targets, ops, coll,
                                                    &err)) {
            return dw::Cp4RunStatus::kError;
        }
        if (rd.capture_mtp_taps && r.rank == 0u && r.tap_sink && !r.cp4_direct_chain_live.ready &&
            !rctx.mtp_tap_rows.empty()) {
            if (!r.tap_sink(rctx.bp->driver, rctx.bp->arena, rctx.mtp_tap_rows, err)) {
                return dw::Cp4RunStatus::kError;
            }
        }
    }
    if (preview.trailing_tp4_count > 0u) {
        if (!run_tp4_subrange(preview.trailing_tp4_start_idx, preview.trailing_tp4_count, &err)) {
            return dw::Cp4RunStatus::kError;
        }
    }
    return dw::Cp4RunStatus::kHandled;
}

// Layer-Major multi-chunk prefill (`BANZ_DSV41_LAYER_MAJOR_PREFILL=1`):
// unpacks all 96 local MXFP4 routed experts ONCE per layer across C chunks (up to 4x fewer MoE unpacks)
// while preserving 100% bit-exact KV ring/tail/compressed causality, Engram state, and MTP hidden taps.
inline dw::Cp4RunStatus try_run_layer_major_prefill(Rank& r,
                                                    const BatchRow* rows,
                                                    size_t n,
                                                    uint32_t padded,
                                                    std::vector<std::vector<float>>& out,
                                                    std::string& err,
                                                    std::vector<RankArgmax>* argmax_out,
                                                    std::vector<RankTopkRow>* topk_out) {
    if (!dw::layer_major_prefill_on() || r.cfg == nullptr || !r.card.dev().is_open() ||
        !dw::compact_moe_mme_on() || n <= size_t(r.chunk)) {
        return dw::Cp4RunStatus::kFallbackTp4;
    }

    // 1. Pure-CPU eligibility & chunk partition check (ZERO state mutation before all checks pass).
    std::vector<dw::LayerMajorChunkRowDesc> descs(n);
    for (size_t i = 0u; i < n; ++i) {
        descs[i].slot_id     = rows[i].slot_id;
        descs[i].pos         = rows[i].position;
        descs[i].rope_pos    = rows[i].rope_position;
        descs[i].tree_meta   = rows[i].tree_meta;
        descs[i].has_embed   = (rows[i].embed != nullptr);
        descs[i].want_logits = rows[i].want_logits ||
                               (argmax_out != nullptr && rows[i].want_greedy) ||
                               (topk_out != nullptr && rows[i].want_topk);
        descs[i].want_tap    = rows[i].want_tap;
    }
    const dw::LayerMajorChunkPlan plan = dw::plan_layer_major_chunks(
        descs.data(), n, r.chunk, dw::layer_major_max_chunks(), slots_of(r), padded);
    if (!plan.eligible) return dw::Cp4RunStatus::kFallbackTp4;

    // Verify chunk_limits accepts r.chunk chunks for this slot (no serial fallback rows).
    const BatchSplit split = split_rows(rows, plan.covered_rows, slots_of(r));
    if (!split.serial.empty()) return dw::Cp4RunStatus::kFallbackTp4;
    const ChunkLimits clim = chunk_limits(r.views, r.chunk, r.max_bucket);
    if (clim.chunk < r.chunk) return dw::Cp4RunStatus::kFallbackTp4;

    std::string berr;
    BucketPlan* bp = bucket_of(r, r.chunk, berr);
    if (bp == nullptr || bp->driver.traces_batch_diff()) return dw::Cp4RunStatus::kFallbackTp4;

    const dw::LayerMajorOpSlices* slices = r.layer_major_prefill.get_op_slices(bp->driver, bp->arena);
    if (slices == nullptr) return dw::Cp4RunStatus::kFallbackTp4;
    const dw::LayerMajorBufferLayout* layout =
        r.layer_major_prefill.get_buffer_layout(bp->driver, bp->arena, *slices);
    if (layout == nullptr) return dw::Cp4RunStatus::kFallbackTp4;

    banz::LiveStepBuffers& bufs = bp->driver.step_buffers(bp->arena);
    dw::CompactMoePlanIndex* cmp = r.compact_moe.plan_for(
        r.card.dev(), bp->driver, bp->arena, bufs, r.cfg->elfs, r.rank, r.cfg->world);
    if (cmp == nullptr || !cmp->tight_m_ready || !cmp->use_fp8 || cmp->owner.tp_sharded || cmp->layers.empty()) {
        return dw::Cp4RunStatus::kFallbackTp4;
    }
    for (const auto& lo : slices->layers) {
        if (lo.layer_idx < 0 || static_cast<size_t>(lo.layer_idx) >= cmp->layer_mask.size() ||
            cmp->layer_mask[static_cast<size_t>(lo.layer_idx)] == 0u) {
            return dw::Cp4RunStatus::kFallbackTp4;
        }
    }

    const auto& lp0 = cmp->layers.begin()->second;
    const uint32_t hidden = lp0.hidden;
    const uint32_t inter  = lp0.inter;
    const uint32_t top_k  = lp0.top_k;
    const bool want_tap = (r.tap_sink != nullptr) && [&]() {
        const size_t last_beg = size_t(plan.num_chunks - 1u) * size_t(plan.chunk_rows);
        for (size_t i = last_beg; i < plan.covered_rows; ++i) {
            if (rows[i].want_tap) return true;
        }
        return false;
    }();

    std::string serr;
    if (!r.layer_major_prefill.ensure_ready(r.card.dev(), r.compact_moe, *layout,
                                            plan.num_chunks, plan.chunk_rows, hidden, inter, top_k,
                                            want_tap, r.rank, &serr)) {
        if (r.rank == 0u) {
            std::fprintf(stderr, "[WARN] dsv41 layer_major_prefill: declined (%s)\n", serr.c_str());
        }
        return dw::Cp4RunStatus::kFallbackTp4;
    }

    // 2. All preconditions verified -> prepare C chunk Inputs sequentially (monotonic Engram state).
    LayerMajorExecState lm{};
    lm.slices            = slices;
    lm.layout            = layout;
    lm.cmp               = cmp;
    lm.chunk_active_rows = plan.chunk_active_rows;
    lm.want_tap          = want_tap;
    lm.chunks.resize(plan.num_chunks);

    const auto& aplan = bp->driver.activation_plan();
    uint32_t logit_chunks_cnt = 0u;
    uint32_t single_logit_c   = 0u;
    for (uint32_t c = 0u; c < plan.num_chunks; ++c) {
        auto& ck       = lm.chunks[c];
        const size_t beg = size_t(c) * size_t(plan.chunk_rows);
        const size_t cnt = plan.chunk_active_rows[c];
        ck.bucket        = plan.chunk_rows;
        ck.active_rows   = plan.chunk_active_rows[c];
        ck.want_logits   = (plan.chunk_want_logits[c] != 0u);
        if (ck.want_logits) {
            ++logit_chunks_cnt;
            single_logit_c = c;
        }
        ck.at.resize(cnt);
        for (size_t j = 0u; j < cnt; ++j) ck.at[j] = beg + j;
        Launch l_tmp{ck.at, ck.bucket};
        ck.positions = launch_positions(rows, l_tmp);
        ck.row_slots = launch_slots(rows, l_tmp);
        ck.max_pos   = -1;
        for (int32_t pv : ck.positions) {
            if (pv > ck.max_pos) ck.max_pos = pv;
        }
        if (!batch_inputs(r, rows, l_tmp, aplan, ck.in, err, nullptr, nullptr, /*materialize_in_host=*/true)) {
            if (r.rank == 0u && r.reduce != nullptr) SharedEngramState::for_crew(r.reduce)->join_prefetch();
            return dw::Cp4RunStatus::kError;
        }
    }

    // Slim LM head hint when at most one chunk requests logits (standard cold prompt prefill).
    LmHeadHint lm_hint{};
    const LmHeadHint* lm_hint_ptr = nullptr;
    if (skip_prefill_lm_head_on() && logit_chunks_cnt <= 1u) {
        lm_hint.active = true;
        if (logit_chunks_cnt == 1u) {
            const Launch l_log{lm.chunks[single_logit_c].at, lm.chunks[single_logit_c].bucket};
            lm_hint.runs = logit_runs(rows, l_log, argmax_out != nullptr, topk_out != nullptr);
        }
        lm_hint_ptr = &lm_hint;
    }

    // Point block tables once for chunk 0 (full chunk); refresh only when active row count changes.
    uint32_t last_bt_active_rows = UINT32_MAX;
    auto ensure_chunk_bt = [&](uint32_t c, std::string* e) -> bool {
        if (lm.chunks[c].active_rows == last_bt_active_rows) return true;
        std::string terr;
        if (!point_batch_tables(r, *bp, lm.chunks[c].row_slots, terr)) {
            if (e) *e = std::move(terr);
            return false;
        }
        last_bt_active_rows = lm.chunks[c].active_rows;
        return true;
    };
    {
        std::string terr;
        if (!ensure_chunk_bt(0u, &terr)) {
            err = std::move(terr);
            return dw::Cp4RunStatus::kError;
        }
    }

    auto put_input_keys = [&](uint32_t c, const std::vector<std::string>& keys, std::string* e) -> bool {
        const auto& cin = lm.chunks[c].in;
        std::vector<ct::Card::PutSlice> slices_put;
        slices_put.reserve(keys.size());
        for (const std::string& k : keys) {
            const auto iit = cin.find(k);
            if (iit == cin.end() || iit->second.empty()) continue;
            const act::PlannedBuffer* pb = aplan.find(k);
            if (pb == nullptr || pb->bytes != iit->second.size()) continue;
            slices_put.push_back(ct::Card::PutSlice{bp->arena + pb->offset, iit->second.data(),
                                                    iit->second.size(), 0ULL});
        }
        if (slices_put.empty()) return true;
        std::string perr;
        if (!r.card.put_batch(slices_put, perr)) {
            if (e) *e = std::move(perr);
            return false;
        }
        return true;
    };

    // Pre-cache all csa_positions buffer names per layer so Phase 1 never scans `aplan` per layer.
    std::unordered_map<int32_t, std::string> csa_pos_key_by_layer;
    for (const dw::DenseKvVa& kv : r.views.kv) {
        if (kv.ratio > 0u) {
            csa_pos_key_by_layer[kv.layer] = "L" + std::to_string(kv.layer) + ".csa_positions";
        }
    }

    lm.upload_prologue_fn = [&](uint32_t c, std::string* e) -> bool {
        return put_input_keys(c, {"step.token_ids", "step.ffn_pre", "step.is_image", "step.eg_keep"}, e);
    };
    lm.prepare_phase1_fn = [&](uint32_t c, const dw::LayerMajorLayerBufs& lb, bool mme_attn_all_kv,
                               std::string* e) -> bool {
        if (!ensure_chunk_bt(c, e)) return false;
        std::string merr;
        const bool defer_meta = mme_attn_all_kv && dw::mme_attn_on() && r.cfg->indexer;
        if (!write_batch_meta(r, *bp, lm.chunks[c].positions, merr, defer_meta, nullptr)) {
            if (e) *e = std::move(merr);
            return false;
        }
        if (dw::mme_attn_on() && bp->slab != nullptr) {
            r.mme_attn.begin_step();
            r.mme_attn.set_host_row_slots(lm.chunks[c].row_slots.data(), lm.chunks[c].row_slots.size());
            for (size_t i = 0u; i < bp->views.kv.size(); ++i) {
                const auto& sl = bp->slab->slice(i);
                r.mme_attn.set_host_seq_meta(
                    bp->views.kv[i].meta_va,
                    reinterpret_cast<const int32_t*>(bp->slab->data() + sl.seq_meta_offset),
                    sl.seq_meta_bytes / sizeof(int32_t));
                const bool is_src = (i < r.list_slice.size() && r.list_slice[i] == i);
                if (is_src && sl.mask_bytes > 0u) {
                    r.mme_attn.set_host_mask_list(
                        bp->views.kv[i].mask_va,
                        reinterpret_cast<const int32_t*>(bp->slab->data() + sl.mask_offset),
                        sl.mask_bytes / sizeof(int32_t));
                }
            }
        }
        if (dw::mme_indexer_on() && r.cfg->indexer) {
            r.mme_indexer.begin_step();
        }
        if (dw::mme_idx_on() && r.cfg->indexer) {
            r.mme_idx.begin_step();
            r.mme_idx.set_host_row_slots(lm.chunks[c].row_slots.data(), lm.chunks[c].row_slots.size());
        }
        std::vector<std::string> keys{"step.positions", "step.row_slots", "step.is_image", "step.eg_keep"};
        if (const auto cit = csa_pos_key_by_layer.find(lb.layer_idx); cit != csa_pos_key_by_layer.end()) {
            keys.push_back(cit->second);
        }
        if (lb.has_engram) {
            keys.push_back("L" + std::to_string(lb.layer_idx) + ".eg_rows");
        }
        return put_input_keys(c, keys, e);
    };
    lm.read_logits_fn = [&](uint32_t c, std::string* e) -> bool {
        const Launch l_c{lm.chunks[c].at, lm.chunks[c].bucket};
        std::string rerr;
        if (!read_batch_logits(r, *bp, rows, l_c, out, rerr, argmax_out, topk_out)) {
            if (e) *e = std::move(rerr);
            return false;
        }
        return true;
    };
    if (want_tap && r.tap_sink) {
        lm.finish_tap_fn = [&](std::string* e) -> bool {
            const uint32_t c_last = plan.num_chunks - 1u;
            const Launch l_last{lm.chunks[c_last].at, lm.chunks[c_last].bucket};
            std::string terr;
            if (!r.tap_sink(bp->driver, bp->arena, launch_tap_rows(rows, l_last), terr)) {
                if (e) *e = std::move(terr);
                return false;
            }
            return true;
        };
    }

    // Seed initial `bp->slab` with chunk 0 metadata so `execute_on`'s pre-loop `mme_attn` / `step_has_tree_meta`
    // inspection sees valid non-tree metadata.
    if (!write_batch_meta(r, *bp, lm.chunks[0].positions, err,
                          /*defer_meta_h2d=*/dw::mme_attn_on() && r.cfg->indexer, nullptr)) {
        return dw::Cp4RunStatus::kError;
    }

    static bool logged_active_lm = false;
    if (!logged_active_lm && r.rank == 0u) {
        logged_active_lm = true;
        std::fprintf(stderr,
                     "[INFO] dsv41 layer_major_prefill: active (n=%zu, chunks=%u x %u, covered=%u, tail=%u, "
                     "layers=%zu, step_shared_tp4=%u)\n",
                     n, plan.num_chunks, plan.chunk_rows, plan.covered_rows, plan.tail_rows,
                     slices->layers.size(), dw::step_shared_tp4_on() ? 1u : 0u);
    }

    if (!execute_on(r, bp->driver, bp->arena, lm.chunks[0].in, collective_on(r, bp->driver, bp->arena), err,
                    lm_hint_ptr, nullptr, false, nullptr, &lm)) {
        if (r.rank == 0u && r.reduce != nullptr) SharedEngramState::for_crew(r.reduce)->join_prefetch();
        return dw::Cp4RunStatus::kError;
    }

    // Hand off any small remainder (<= chunk_rows / 2) to standard step_batched cleanly.
    if (plan.tail_rows > 0u) {
        std::vector<std::vector<float>> tail_out(plan.tail_rows);
        std::vector<RankArgmax>         tail_am;
        std::vector<RankTopkRow>        tail_tk;
        if (argmax_out != nullptr) tail_am.assign(plan.tail_rows, RankArgmax{});
        if (topk_out != nullptr) tail_tk.assign(plan.tail_rows, RankTopkRow{});
        if (!step_batched(r, rows + plan.covered_rows, plan.tail_rows, 0u, tail_out, err,
                          argmax_out != nullptr ? &tail_am : nullptr,
                          topk_out != nullptr ? &tail_tk : nullptr)) {
            return dw::Cp4RunStatus::kError;
        }
        for (uint32_t j = 0u; j < plan.tail_rows; ++j) {
            const size_t dst_i = size_t(plan.covered_rows) + j;
            if (dst_i < out.size()) out[dst_i] = std::move(tail_out[j]);
            if (argmax_out != nullptr && dst_i < argmax_out->size()) (*argmax_out)[dst_i] = tail_am[j];
            if (topk_out != nullptr && dst_i < topk_out->size()) (*topk_out)[dst_i] = tail_tk[j];
        }
    }
    return dw::Cp4RunStatus::kHandled;
}

// Several rows in batched launches, each slot's prefill rows in pieces within chunk_limits (with or without the card
// indexer, at any position): rows whose slot may not run batched (chunk_refusal) step alone after the launches (slots
// are independent, each slot's rows keep their order) and count one fallback a step.
inline bool step_batched(Rank& r, const BatchRow* rows, size_t n, uint32_t padded, std::vector<std::vector<float>>& out,
                         std::string& err, std::vector<RankArgmax>* argmax_out,
                         std::vector<RankTopkRow>* topk_out,
                         const BatchRow* next_hint_rows, size_t next_hint_n) {
    const uint32_t positions = std::max(r.cfg->positions, kWindow);
    if (!check_rows(rows, n, slots_of(r), positions, err)) return false;
    for (size_t i = 0; i < n; ++i) {
        if (!position_mapped(r, rows[i].slot_id, rows[i].position, err)) return false;
    }
    if (r.cp4_prefill.is_ready() && r.cp4_live.ready && n >= r.cp4_prefill.config().min_tokens) {
        const dw::Cp4RunStatus st =
            try_run_cp4_prefill(r, rows, n, padded, positions, out, err, argmax_out, topk_out);
        if (st == dw::Cp4RunStatus::kHandled) return true;
        if (st == dw::Cp4RunStatus::kError) return false;
    }
    if (dw::layer_major_prefill_on() && n > size_t(r.chunk)) {
        const dw::Cp4RunStatus st =
            try_run_layer_major_prefill(r, rows, n, padded, out, err, argmax_out, topk_out);
        if (st == dw::Cp4RunStatus::kHandled) return true;
        if (st == dw::Cp4RunStatus::kError) return false;
    }
    const BatchSplit          split = split_rows(rows, n, slots_of(r));
    const std::vector<Launch> all   = launches(rows, split.batched, padded, chunk_limits(r.views, r.chunk, r.max_bucket));
    if (!split.serial.empty()) banz::note_fallback("batch_step", split.why);
    Launch hint_launch{};
    bool   has_hint = false;
    if (next_hint_rows != nullptr && next_hint_n >= 4u && split.serial.empty()) {
        const uint32_t hb = bucket_for(static_cast<uint32_t>(next_hint_n), 0u, r.max_bucket);
        if (hb > 1u && hb <= r.max_bucket) {
            hint_launch.bucket = hb;
            hint_launch.at.resize(next_hint_n);
            for (size_t k = 0u; k < next_hint_n; ++k) hint_launch.at[k] = k;
            has_hint = true;
        }
    }
    for (size_t i = 0; i < all.size(); ++i) {
        const bool      use_hint  = (i + 1u == all.size()) && has_hint;
        const Launch*   next_l    = (i + 1u < all.size()) ? &all[i + 1u] : (use_hint ? &hint_launch : nullptr);
        const BatchRow* next_rows = use_hint ? next_hint_rows : nullptr;
        if (!step_launch(r, rows, all[i], out, err, argmax_out, topk_out, next_l, next_rows)) {
            if (r.rank == 0u && r.reduce != nullptr) SharedEngramState::for_crew(r.reduce)->join_prefetch();
            return (err = launch_label(all[i], i, all.size()) + ": " + err, false);
        }
    }
    if (!has_hint && r.rank == 0u && r.reduce != nullptr) SharedEngramState::for_crew(r.reduce)->join_prefetch();
    return step_rows(r, rows, split.serial, out, err, argmax_out, topk_out);
}

// The rows of step_batch, run: one row with no bucket past 1 on step_slot as is; under BANZ_DSV41_BATCH_STEP=1 in
// batched launches (step_batched), else one at a time.
inline bool run_batch(Rank& r, const BatchRow* rows, size_t n_rows, uint32_t padded_bucket,
                      std::vector<std::vector<float>>& logits_shards, std::string& err,
                      std::vector<RankArgmax>* argmax_out = nullptr,
                      std::vector<RankTopkRow>* topk_out = nullptr,
                      const BatchRow* next_hint_rows = nullptr, size_t next_hint_n = 0u) {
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
    return step_batched(r, rows, n_rows, padded_bucket, logits_shards, err, argmax_out, topk_out,
                        next_hint_rows, next_hint_n);
}

// `n_rows` rows (the scheduler's batch) on the rank: logits_shards gets a shard a row, empty for a row without
// want_logits (run_batch: launches padded to `padded_bucket`, at most the rank's max_bucket). A failure is logged as
// an [ERROR] line naming the rank, the rows and the bucket before it returns. `zero_overhead_sync` is the scheduler's
// hint; the launches sync as the one row step does (BANZ_ASYNC_CHAIN).
inline bool step_batch(Rank& r, const BatchRow* rows, size_t n_rows, uint32_t padded_bucket, bool zero_overhead_sync,
                       std::vector<std::vector<float>>& logits_shards, std::string& err,
                       std::vector<RankArgmax>* argmax_out = nullptr,
                       std::vector<RankTopkRow>* topk_out = nullptr,
                       const BatchRow* next_hint_rows = nullptr, size_t next_hint_n = 0u) {
    (void)zero_overhead_sync;
    if (rows == nullptr || n_rows == 0u) err = "a batched step needs at least one row";
    if (rows != nullptr && n_rows > 0u) {
        logits_shards.resize(n_rows);
        if (argmax_out != nullptr) argmax_out->assign(n_rows, RankArgmax{});
        if (topk_out != nullptr) topk_out->assign(n_rows, RankTopkRow{});
    }
    const bool ok = rows != nullptr && n_rows > 0u &&
                    run_batch(r, rows, n_rows, padded_bucket, logits_shards, err, argmax_out, topk_out,
                              next_hint_rows, next_hint_n);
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

// Fast double-buffered card path for read_hidden_tap: pipelines <=8 MiB async D2H PDMAs into a NUMA-local
// WB-cached THP host buffer (mapped via dev.map_host(), avoiding WC/UC scratch_host_ptr() read stalls), falling back
// to pinned 16 MiB scratch_host_ptr() when map_host() is unavailable.
inline bool read_hidden_tap_card(ct::Card& card, const dw::RankDriver& d, uint64_t arena, uint32_t first, uint32_t n,
                                 std::vector<uint16_t>& out, std::string& err, TapWbBuf* wb = nullptr) {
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

    if (wb != nullptr) (void)wb->ensure(dev);
    const bool   use_wb     = (wb != nullptr && wb->host != nullptr && wb->dev_va != 0ULL && wb->bytes >= 2u * row);

    // On-card 4-stream mHC collapse (mhc_collapse_bf16.o) for multi-row tap reads (`n >= 8`):
    // cuts PCIe D2H volume by 4x (10 KiB/row vs 40 KiB/row per tap), eliminates CPU collapse,
    // and overlaps async TPC collapse (`launch_temp_chain_async`) + async D2H PDMA + CPU scatter.
    if (use_wb && n >= 8u && hc == 4u && (hidden % 128u) == 0u && wb->ensure_collapse(card, d, hidden)) {
        const ge::TpcKernelSlot* reg_slot = const_cast<dw::RankDriver&>(d).registry().find("mhc_collapse_bf16");
        const bool reg_loaded = (reg_slot != nullptr && reg_slot->loaded && reg_slot->hbm_va != 0ULL);
        const uint64_t kern_va   = reg_loaded ? reg_slot->hbm_va : wb->collapse_kern.dev_va();
        const uint64_t kern_hash = reg_loaded
                                       ? (reg_slot->code_hash != 0ULL ? reg_slot->code_hash : reg_slot->fnv1a_hash)
                                       : wb->collapse_kern.code_hash;
        const bool     kern_svlm = reg_loaded ? reg_slot->image.small_vlm : wb->collapse_kern.small_vlm;
        if (kern_va != 0ULL) {
            const size_t   out_row_b  = size_t(hidden) * sizeof(uint16_t);
            const size_t   wb_half    = (wb->bytes / 2u) & ~size_t(4095u);
            const uint32_t chunk_rows = std::min<uint32_t>(
                n, std::min<uint32_t>(wb->collapse_chunk_rows, static_cast<uint32_t>(wb_half / out_row_b)));
            struct OnCardJob {
                size_t   tap_idx   = 0u;
                uint32_t row_off   = 0u;
                uint32_t cnt       = 0u;
                uint64_t src_va    = 0ULL;
                size_t   out_bytes = 0u;
            };
            std::vector<OnCardJob> jobs;
            jobs.reserve(taps * ((size_t(n) + chunk_rows - 1u) / chunk_rows));
            for (size_t t = 0u; t < taps; ++t) {
                const act::PlannedBuffer* b = d.activation_plan().find(d.tap_buffers()[t]);
                if (b == nullptr || b->bytes != row * d.rows()) {
                    return (err = "tap " + d.tap_buffers()[t] + " off shape", false);
                }
                for (uint32_t off = 0u; off < n; off += chunk_rows) {
                    const uint32_t cnt = std::min<uint32_t>(chunk_rows, n - off);
                    jobs.push_back(
                        OnCardJob{t, off, cnt, arena + b->offset + row * (first + off), size_t(cnt) * out_row_b});
                }
            }
            const uint64_t hbm_slot[2] = {wb->collapse_out_buf.dev_va,
                                          wb->collapse_out_buf.dev_va + wb->collapse_slot_bytes};
            const size_t   wb_off[2]   = {0u, wb_half};
            const auto*    sb          = static_cast<const uint8_t*>(wb->host);
            const uint32_t h_tiles     = hidden / 128u;
            auto make_collapse_lp = [&](const OnCardJob& job, uint64_t dst_hbm_va) -> ge::TpcLaunchParams {
                ge::TpcLaunchParams lp{};
                lp.kernel_text_hbm_va = kern_va;
                lp.code_hash          = kern_hash;
                lp.small_vlm          = kern_svlm;
                lp.grid_size[0]       = h_tiles;
                lp.grid_size[1]       = job.cnt;
                lp.grid_size[2]       = 1u;
                if (job.cnt >= 24u) {
                    lp.box_size[0] = h_tiles;
                    lp.box_size[1] = std::max<uint32_t>(1u, (job.cnt + 23u) / 24u);
                } else {
                    lp.box_size[0] = std::max<uint32_t>(1u, (h_tiles + 3u) / 4u);
                    lp.box_size[1] = 1u;
                }
                lp.box_size[2] = 1u;
                lp.tensors     = {
                    banz::binders::to_block(banz::binders::tensor_3d(job.src_va, ge::kTpcDtBf16, hidden, 4u, job.cnt)),
                    banz::binders::to_block(
                        banz::binders::tensor_2d(wb->collapse_pre_buf.dev_va, ge::kTpcDtFp32, job.cnt, 4u)),
                    banz::binders::to_block(banz::binders::tensor_2d(dst_hbm_va, ge::kTpcDtBf16, hidden, job.cnt)),
                };
                return lp;
            };

            if (dev.has_async_chain()) {
                auto submit_collapse_async = [&](const OnCardJob& job, uint64_t dst_hbm_va) -> bool {
                    ::ge::ChainOpSpec cop{};
                    cop.engine_group = ::ge::kScalGroupTpc;
                    cop.wait_before  = ::ge::ChainBarrierMode::kNone;
                    cop.signal_after = true;
                    cop.tpc          = make_collapse_lp(job, dst_hbm_va);
                    ::ge::ChainBuildOptions copts{};
                    copts.in_chain_sob_reset           = true;
                    copts.enable_qman_delta_compaction = false;
                    copts.enable_qman_compaction       = true;
                    return dev.launch_temp_chain_async({std::move(cop)}, copts, &err, 5000.0);
                };
                uint64_t tgt[2]           = {0ULL, 0ULL};
                bool     collapse_pending = false;
                if (!submit_collapse_async(jobs[0], hbm_slot[0]) || !dev.wait_chain(&err, 5000.0)) {
                    return (err = "tap collapse " + d.tap_buffers()[jobs[0].tap_idx] + ": " + err, false);
                }
                if (!dev.submit_pdma_async(::ge::kPdmaDev2Host, wb->dev_va + wb_off[0], hbm_slot[0], jobs[0].out_bytes,
                                           &tgt[0], &err)) {
                    return (err = "tap " + d.tap_buffers()[jobs[0].tap_idx] + ": " + err, false);
                }
                if (jobs.size() > 1u) {
                    if (!submit_collapse_async(jobs[1], hbm_slot[1])) {
                        std::string drain_err;
                        (void)dev.wait_pdma_cg(::ge::kPdmaDev2Host, tgt[0], 5000.0, &drain_err);
                        return (err = "tap collapse " + d.tap_buffers()[jobs[1].tap_idx] + ": " + err, false);
                    }
                    collapse_pending = true;
                }
                for (size_t i = 0u; i < jobs.size(); ++i) {
                    const size_t cur = i & 1u;
                    const size_t nxt = (i + 1u) & 1u;
                    if (!dev.wait_pdma_cg(::ge::kPdmaDev2Host, tgt[cur], 5000.0, &err)) {
                        if (collapse_pending) {
                            std::string drain_err;
                            (void)dev.wait_chain(&drain_err, 5000.0);
                        }
                        return (err = "tap " + d.tap_buffers()[jobs[i].tap_idx] + ": " + err, false);
                    }
                    if (i + 1u < jobs.size()) {
                        if (collapse_pending) {
                            if (!dev.wait_chain(&err, 5000.0)) {
                                return (err = "tap collapse " + d.tap_buffers()[jobs[i + 1u].tap_idx] + ": " + err, false);
                            }
                            collapse_pending = false;
                        }
                        if (!dev.submit_pdma_async(::ge::kPdmaDev2Host, wb->dev_va + wb_off[nxt], hbm_slot[nxt],
                                                   jobs[i + 1u].out_bytes, &tgt[nxt], &err)) {
                            return (err = "tap " + d.tap_buffers()[jobs[i + 1u].tap_idx] + ": " + err, false);
                        }
                        if (i + 2u < jobs.size()) {
                            // `hbm_slot[cur]` is idle after `tgt[cur]` completed above.
                            if (!submit_collapse_async(jobs[i + 2u], hbm_slot[cur])) {
                                std::string drain_err;
                                (void)dev.wait_pdma_cg(::ge::kPdmaDev2Host, tgt[nxt], 5000.0, &drain_err);
                                return (err = "tap collapse " + d.tap_buffers()[jobs[i + 2u].tap_idx] + ": " + err, false);
                            }
                            collapse_pending = true;
                        }
                    }
                    const auto*  src = reinterpret_cast<const uint16_t*>(sb + wb_off[cur]);
                    const size_t t   = jobs[i].tap_idx;
                    for (uint32_t j = 0u; j < jobs[i].cnt; ++j) {
                        std::memcpy(out.data() + ((size_t(jobs[i].row_off) + j) * taps + t) * hidden,
                                    src + size_t(j) * hidden, out_row_b);
                    }
                }
                return true;
            }

            auto launch_collapse_sync = [&](const OnCardJob& job, uint64_t dst_hbm_va) -> bool {
                const ge::TpcLaunchParams lp = make_collapse_lp(job, dst_hbm_va);
                return dev.launch_tpc_sync(lp, nullptr, &err);
            };
            uint64_t tgt[2] = {0ULL, 0ULL};
            if (!launch_collapse_sync(jobs[0], hbm_slot[0])) {
                return (err = "tap collapse " + d.tap_buffers()[jobs[0].tap_idx] + ": " + err, false);
            }
            if (!dev.submit_pdma_async(::ge::kPdmaDev2Host, wb->dev_va + wb_off[0], hbm_slot[0], jobs[0].out_bytes,
                                       &tgt[0], &err)) {
                return (err = "tap " + d.tap_buffers()[jobs[0].tap_idx] + ": " + err, false);
            }
            for (size_t i = 0u; i < jobs.size(); ++i) {
                const size_t cur = i & 1u;
                const size_t nxt = (i + 1u) & 1u;
                if (i + 1u < jobs.size()) {
                    if (!launch_collapse_sync(jobs[i + 1u], hbm_slot[nxt])) {
                        std::string drain_err;
                        (void)dev.wait_pdma_cg(::ge::kPdmaDev2Host, tgt[cur], 5000.0, &drain_err);
                        return (err = "tap collapse " + d.tap_buffers()[jobs[i + 1u].tap_idx] + ": " + err, false);
                    }
                }
                if (!dev.wait_pdma_cg(::ge::kPdmaDev2Host, tgt[cur], 5000.0, &err)) {
                    return (err = "tap " + d.tap_buffers()[jobs[i].tap_idx] + ": " + err, false);
                }
                if (i + 1u < jobs.size()) {
                    if (!dev.submit_pdma_async(::ge::kPdmaDev2Host, wb->dev_va + wb_off[nxt], hbm_slot[nxt],
                                               jobs[i + 1u].out_bytes, &tgt[nxt], &err)) {
                        return (err = "tap " + d.tap_buffers()[jobs[i + 1u].tap_idx] + ": " + err, false);
                    }
                }
                const auto*  src = reinterpret_cast<const uint16_t*>(sb + wb_off[cur]);
                const size_t t   = jobs[i].tap_idx;
                for (uint32_t j = 0u; j < jobs[i].cnt; ++j) {
                    std::memcpy(out.data() + ((size_t(jobs[i].row_off) + j) * taps + t) * hidden,
                                src + size_t(j) * hidden, out_row_b);
                }
            }
            return true;
        }
    }

    const auto*  stage_host = use_wb ? static_cast<const uint8_t*>(wb->host)
                                     : static_cast<const uint8_t*>(dev.scratch_host_ptr());
    const uint64_t stage_dev   = use_wb ? wb->dev_va : dev.scratch_dev_va();
    const size_t   stage_bytes = use_wb ? wb->bytes : dev.scratch_bytes();
    const size_t   half_bytes  = (stage_bytes / 2u) & ~size_t(4095u);
    const bool     can_pipe    = stage_host != nullptr && stage_dev != 0ULL && half_bytes >= row;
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
        const auto*    sb         = stage_host;
        const uint64_t s_dev      = stage_dev;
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

// Direct-SCAL unbroken-chain DSpark `MtpCommit` fast path (zero host drains on `compute0`; fail-closed to StepExecutor).
inline bool try_direct_mtp_dspark_commit_batch(Rank& r, const std::vector<MtpCommitRow>& items, bool& used,
                                               std::string& err) {
    used = false;
    if (!r.direct_mtp_live.ready || !r.direct_mtp.is_dspark() || r.mtp == nullptr || items.empty()) return false;
    r.direct_mtp.sync_kernel_epoch(r.card.dev().kernel_epoch());
    const uint32_t n      = static_cast<uint32_t>(items.size());
    const uint32_t bucket = dw::direct_mtp::select_dspark_commit_bucket(
        n, r.direct_mtp.config().dspark_max_commit_rows);
    if (bucket == 0u || !r.direct_mtp.has_dspark_commit_bucket(bucket)) return false;

    const size_t width = r.direct_mtp.dims().concat_hidden;
    auto& live = r.direct_mtp_live;
    const uint32_t buf_idx = live.commit_buf_idx & 1u;
    if ((live.commit_inflight & (1u << buf_idx)) != 0u) {
        std::string werr;
        if (!r.card.dev().wait_chain(&werr, r.direct_mtp.config().chain_timeout_ms)) {
            used = true;
            err  = "direct_mtp commit drain: " + werr;
            return false;
        }
        live.commit_inflight = 0u;
    }

    live.scratch_tap.assign(size_t(bucket) * width, 0u);
    live.scratch_pos.assign(bucket, -1);
    live.scratch_slots.assign(bucket, -1);
    for (uint32_t j = 0u; j < n; ++j) {
        if (items[j].tap == nullptr) {
            used = true;
            err  = "DSpark batch commit missing tap pointer";
            return false;
        }
        std::memcpy(live.scratch_tap.data() + size_t(j) * width, items[j].tap, width * sizeof(uint16_t));
        live.scratch_pos[j]   = items[j].position;
        live.scratch_slots[j] = static_cast<int32_t>(items[j].slot);
    }

    const std::vector<ct::Card::PutSlice> slices = {
        {live.commit_tap_va[buf_idx],   live.scratch_tap.data(),   live.scratch_tap.size() * sizeof(uint16_t), 0ULL},
        {live.commit_pos_va[buf_idx],   live.scratch_pos.data(),   live.scratch_pos.size() * sizeof(int32_t),  0ULL},
        {live.commit_slots_va[buf_idx], live.scratch_slots.data(), live.scratch_slots.size() * sizeof(int32_t), 0ULL},
    };
    std::string perr;
    if (!r.card.put_batch(slices, perr)) {
        used = true;
        err  = "direct_mtp commit H2D: " + perr;
        return false;
    }

    dw::direct_mtp::DirectMtpDSparkCommitRequest creq{};
    creq.rows         = bucket;
    creq.active_rows  = n;
    creq.tap_src_va   = live.commit_tap_va[buf_idx];
    creq.kv_pos_va    = live.commit_pos_va[buf_idx];
    creq.row_slots_va = live.commit_slots_va[buf_idx];
    creq.commit_slot  = buf_idx; // Disjoint Host-ECB image matching commit_*_va[buf_idx] (0 races!)
    creq.sync_after   = false; // FIFO ordered on compute0; zero host drains!
    dw::direct_mtp::DirectMtpDSparkCommitResult cres{};
    std::string derr;
    if (!r.direct_mtp.execute_dspark_commit(creq, cres, &derr)) {
        if (derr.empty()) return false; // Clean decline -> fall back to StepExecutor.
        used = true;
        err  = derr;
        return false;
    }
    live.commit_inflight |= (1u << buf_idx);
    live.commit_buf_idx = buf_idx ^ 1u;
    used = true;
    return true;
}

inline bool try_direct_mtp_dspark_commit_single(Rank& r, uint32_t slot, int32_t first, uint32_t n,
                                                const uint16_t* tap, bool& used, std::string& err) {
    used = false;
    if (!r.direct_mtp_live.ready || !r.direct_mtp.is_dspark() || r.mtp == nullptr || n == 0u || tap == nullptr) {
        return false;
    }
    const size_t width = r.direct_mtp.dims().concat_hidden;
    std::vector<MtpCommitRow> rows;
    rows.reserve(n);
    for (uint32_t j = 0u; j < n; ++j) {
        rows.push_back(MtpCommitRow{slot, first + static_cast<int32_t>(j), tap + size_t(j) * width});
    }
    return try_direct_mtp_dspark_commit_batch(r, rows, used, err);
}

// Commit oracle helper (BANZ_DSV41_DIRECT_MTP_ORACLE=1): reads back the exact KV ring rows written
// across all 3 DSpark stages so DirectMTP commit can be verified against StepExecutor commit on live HBM.
inline bool direct_mtp_read_commit_kv_snapshot(Rank& r, const std::vector<MtpCommitRow>& items,
                                               std::array<std::vector<uint16_t>, 3>& out,
                                               std::string& err) {
    const auto& live = r.direct_mtp_live;
    const auto& dims = r.direct_mtp.dims();
    const auto& dw_w = r.direct_mtp.dspark_weights();
    const size_t kv_dim    = dims.kv_lora_rank;
    const size_t row_bytes = kv_dim * sizeof(uint16_t);
    if (live.host_mailbox_dev_va == 0ULL || live.host_mailbox_ptr == nullptr ||
        live.host_mailbox_bytes < row_bytes) {
        return false;
    }
    for (uint32_t s = 0u; s < dw::direct_mtp::kDirectMtpDSparkStages; ++s) {
        const auto& st      = dw_w.stages[s];
        const uint32_t ring = (st.kv_ring > 0u) ? st.kv_ring : dims.kv_ring;
        out[s].assign(items.size() * kv_dim, 0u);
        for (size_t j = 0u; j < items.size(); ++j) {
            if (items[j].position < 0 || items[j].slot >= st.kv_slots) continue;
            const uint32_t rr = static_cast<uint32_t>(items[j].position) % ring;
            const uint64_t elem_off =
                uint64_t(items[j].slot) * st.kv_slot_elem_stride + uint64_t(rr) * kv_dim;
            const uint64_t va = st.win_kv_base_va + elem_off * sizeof(uint16_t);
            if (!r.card.dev().memcpy_d2h(live.host_mailbox_dev_va, va, row_bytes, nullptr, &err)) {
                return false;
            }
            std::memcpy(out[s].data() + j * kv_dim, live.host_mailbox_ptr, row_bytes);
        }
    }
    return true;
}

inline void direct_mtp_log_commit_oracle_diff(uint32_t call_id, size_t n_rows,
                                              const std::array<std::vector<uint16_t>, 3>& d_kv,
                                              const std::array<std::vector<uint16_t>, 3>& s_kv) noexcept {
    auto bf16_to_f32 = [](uint16_t b) noexcept -> float {
        const uint32_t u = uint32_t(b) << 16u;
        float f = 0.0f;
        std::memcpy(&f, &u, sizeof(f));
        return f;
    };
    auto bf16_ord = [](uint16_t b) noexcept -> int32_t {
        return (b & 0x8000u) ? (0x8000 - int32_t(b & 0x7FFFu)) : (0x8000 + int32_t(b));
    };
    std::fprintf(stderr, "[DIRECT_MTP_COMMIT_VS_STEPEX] rank=0 call=%u rows=%zu", call_id, n_rows);
    for (uint32_t s = 0u; s < dw::direct_mtp::kDirectMtpDSparkStages; ++s) {
        float    max_diff = 0.0f;
        uint32_t max_ulp  = 0u;
        uint32_t nan_cnt  = 0u;
        const size_t n = std::min(d_kv[s].size(), s_kv[s].size());
        for (size_t i = 0u; i < n; ++i) {
            const uint16_t a = d_kv[s][i];
            const uint16_t b = s_kv[s][i];
            const float fa = bf16_to_f32(a);
            const float fb = bf16_to_f32(b);
            if (!std::isfinite(fa) || !std::isfinite(fb)) {
                if (a != b) ++nan_cnt;
                continue;
            }
            max_diff = std::max(max_diff, std::fabs(fa - fb));
            const uint32_t ulp = static_cast<uint32_t>(std::abs(bf16_ord(a) - bf16_ord(b)));
            max_ulp = std::max(max_ulp, ulp);
        }
        std::fprintf(stderr, " s%u(diff=%.6f ulp=%u nan=%u)", s, max_diff, max_ulp, nan_cnt);
    }
    std::fprintf(stderr, "\n");
}

// Batched multi-slot hidden tap commit: packs up to `kMtpCommitRows.back()` (64) mixed-slot `{slot, pos, tap}` rows
// into one flat launch (padding rows get pos=-1, slot=-1 so kv_win_write and rope skip them safely).
inline bool mtp_commit_batch(Rank& r, const std::vector<MtpCommitRow>& items, std::string& err) {
    if (items.empty()) return true;
    static const bool kCommitOracle = []() noexcept {
        const char* v = std::getenv("BANZ_DSV41_DIRECT_MTP_ORACLE");
        return v != nullptr && v[0] == '1';
    }();
    bool oracle_commit_cmp = false;
    uint32_t oracle_commit_call = 0u;
    std::array<std::vector<uint16_t>, 3> direct_kv_snap{};
    bool direct_used = false;
    if (try_direct_mtp_dspark_commit_batch(r, items, direct_used, err)) {
        if (kCommitOracle && r.mtp != nullptr && commit_plan(*r.mtp, uint32_t(items.size())) != nullptr) {
            static thread_local uint32_t s_commit_batch_cmp = 0u;
            if (s_commit_batch_cmp < 3u) {
                std::string werr;
                if (r.card.dev().wait_chain(&werr, r.direct_mtp.config().chain_timeout_ms)) {
                    r.direct_mtp_live.commit_inflight = 0u;
                    if (direct_mtp_read_commit_kv_snapshot(r, items, direct_kv_snap, werr)) {
                        oracle_commit_call = s_commit_batch_cmp++;
                        oracle_commit_cmp  = true;
                    }
                }
            }
        }
        if (!oracle_commit_cmp) return true;
    }
    if (!oracle_commit_cmp && direct_used) return false;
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
    if (!execute_on(r, p->driver, p->arena, in, collective_on(r, p->driver, p->arena), err)) return false;
    if (oracle_commit_cmp && r.rank == 0u) {
        std::array<std::vector<uint16_t>, 3> stepex_kv_snap{};
        std::string serr;
        if (direct_mtp_read_commit_kv_snapshot(r, items, stepex_kv_snap, serr)) {
            direct_mtp_log_commit_oracle_diff(oracle_commit_call, items.size(), direct_kv_snap, stepex_kv_snap);
        }
    }
    return true;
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
    static const bool kCommitOracleS = []() noexcept {
        const char* v = std::getenv("BANZ_DSV41_DIRECT_MTP_ORACLE");
        return v != nullptr && v[0] == '1';
    }();
    bool oracle_commit_cmp = false;
    uint32_t oracle_commit_call = 0u;
    std::vector<MtpCommitRow> oracle_items;
    std::array<std::vector<uint16_t>, 3> direct_kv_snap{};
    bool direct_used = false;
    if (try_direct_mtp_dspark_commit_single(r, slot, first, n, tap, direct_used, err)) {
        if (kCommitOracleS && r.mtp != nullptr && commit_plan(*r.mtp, n) != nullptr && n > 0u && tap != nullptr) {
            static thread_local uint32_t s_commit_single_cmp = 0u;
            if (s_commit_single_cmp < 3u) {
                const size_t width = r.direct_mtp.dims().concat_hidden;
                oracle_items.reserve(n);
                for (uint32_t j = 0u; j < n; ++j) {
                    oracle_items.push_back(MtpCommitRow{slot, first + int32_t(j), tap + size_t(j) * width});
                }
                std::string werr;
                if (r.card.dev().wait_chain(&werr, r.direct_mtp.config().chain_timeout_ms)) {
                    r.direct_mtp_live.commit_inflight = 0u;
                    if (direct_mtp_read_commit_kv_snapshot(r, oracle_items, direct_kv_snap, werr)) {
                        oracle_commit_call = s_commit_single_cmp++;
                        oracle_commit_cmp  = true;
                    }
                }
            }
        }
        if (!oracle_commit_cmp) return true;
    }
    if (!oracle_commit_cmp && direct_used) return false;
    MtpPlan* p = r.mtp == nullptr ? nullptr : commit_plan(*r.mtp, n);
    if (p == nullptr) return (err = "DSpark commit of " + std::to_string(n) + " rows has no plan", false);
    Inputs         in;
    const uint32_t hc = p->driver.graph().spec().residual.hc_mult;
    const bool ok = mtp_tables(r, *p, slot, err) && mtp_commit_inputs(*p, hc, slot, first, n, tap, in, err) &&
                    execute_on(r, p->driver, p->arena, in, collective_on(r, p->driver, p->arena), err);
    if (ok && oracle_commit_cmp && r.rank == 0u) {
        std::array<std::vector<uint16_t>, 3> stepex_kv_snap{};
        std::string serr;
        if (direct_mtp_read_commit_kv_snapshot(r, oracle_items, stepex_kv_snap, serr)) {
            direct_mtp_log_commit_oracle_diff(oracle_commit_call, oracle_items.size(), direct_kv_snap,
                                              stepex_kv_snap);
        }
    }
    return ok;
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
                                       RankMtpTopK& out, const uint8_t* row_mask = nullptr,
                                       uint32_t dst_row_offset = 0u, uint32_t total_out_rows = 0u) {
    dw::fast_logits::extract_rank_mtp_topk_rows_fast(logits, num_rows, shard_elems, k, out,
                                                     row_mask, dst_row_offset, total_out_rows);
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
    const size_t total_slots = size_t(steps) * k;
    thread_local std::vector<int32_t> ids;
    thread_local std::vector<float>   unary;
    thread_local std::vector<MtpCand> merged;
    ids.assign(total_slots, -1);
    unary.assign(total_slots, -std::numeric_limits<float>::infinity());
    if (merged.capacity() < parts.size() * k) merged.reserve(parts.size() * k);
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

// Direct-SCAL 3-stage DSpark `MtpDraft` fast path (`BANZ_DSV41_DIRECT_MTP=1`):
// builds the exact 128+5 bidirectional BF16 window mask from `meta`/`list`, launches all 3 stages
// with `roce_ksob` `no_host_wait`, reads back only compact per-shard top-64 candidates (2.5 KiB @ R=5
// vs 5.2 MiB full logits), and converts directly into `RankMtpTopK`. Fails closed (`used=false`) on
// disabled/unsupported bucket/multi-slot batches so `StepExecutor` runs untouched.
inline bool try_direct_mtp_dspark_draft_topk(Rank& r, uint32_t active_rows, const int32_t* tok_ids,
                                             const int32_t* positions, const int32_t* row_slots,
                                             const std::vector<int32_t>& meta, const std::vector<int32_t>& list,
                                             uint32_t list_width, uint32_t k, const uint8_t* row_mask,
                                             RankMtpTopK& topk_out, bool& used, std::string& err) {
    used = false;
    if (!r.direct_mtp_live.ready || !r.direct_mtp.is_dspark() || r.mtp == nullptr || active_rows == 0u ||
        tok_ids == nullptr || positions == nullptr || row_slots == nullptr) {
        return false;
    }
    r.direct_mtp.sync_kernel_epoch(r.card.dev().kernel_epoch());
    auto drain_commit_on_decline = [&]() noexcept {
        if (r.direct_mtp_live.commit_inflight != 0u) {
            std::string werr;
            (void)r.card.dev().wait_chain(&werr, r.direct_mtp.config().chain_timeout_ms);
            r.direct_mtp_live.commit_inflight = 0u;
        }
    };
    const auto& cfg  = r.direct_mtp.config();
    const auto& dims = r.direct_mtp.dims();
    if (!cfg.dspark_use_topk64 || k == 0u || k > dw::direct_mtp::kDirectMtpDSparkTopk64) {
        drain_commit_on_decline();
        return false;
    }
    if (meta.size() != 4u * size_t(active_rows) || list.size() != size_t(list_width) * active_rows) {
        drain_commit_on_decline();
        return false;
    }

    const uint32_t bucket = dw::direct_mtp::select_dspark_draft_bucket(active_rows, cfg.dspark_max_draft_rows);
    if (bucket == 0u || !r.direct_mtp.has_dspark_draft_bucket(bucket)) {
        drain_commit_on_decline();
        return false;
    }

    // Single-slot invariant: `mla_qk_w256_f32` (`batch=1`) shares one stage KV ring base across all rows in a call.
    const int32_t slot0 = row_slots[0];
    if (slot0 < 0 || static_cast<uint32_t>(slot0) >= dims.kv_slots) {
        drain_commit_on_decline();
        return false;
    }
    for (uint32_t j = 1u; j < active_rows; ++j) {
        if (row_slots[j] != slot0) {
            drain_commit_on_decline();
            return false;
        }
    }

    auto& live = r.direct_mtp_live;
    const auto& ws = r.direct_mtp.dspark_workspace();
    const uint32_t win_cap = r.direct_mtp.dspark_draft_mla_win_width(bucket);
    const uint32_t kv_ring = dims.kv_ring;

    live.scratch_tok.assign(bucket, 0);
    live.scratch_pos.assign(bucket, -1);
    live.scratch_slots.assign(bucket, -1);
    live.scratch_win_mask.assign(size_t(bucket) * win_cap, uint16_t{0xFF80u}); // BF16 -inf
    live.scratch_pre_mix.assign(size_t(bucket) * dims.hc_mult, 0.0f);
    for (uint32_t j = 0u; j < bucket; ++j) live.scratch_pre_mix[j] = 1.0f; // copy 0 = 1.0f (row-fastest)
    live.scratch_id_comb.assign(size_t(bucket) * dims.hc_mult * dims.hc_mult, 0.0f);
    for (uint32_t c = 0u; c < dims.hc_mult; ++c) {
        const size_t base_c = size_t(c * dims.hc_mult + c) * bucket;
        for (uint32_t j = 0u; j < bucket; ++j) live.scratch_id_comb[base_c + j] = 1.0f;
    }

    for (uint32_t q = 0u; q < active_rows; ++q) {
        live.scratch_tok[q]   = tok_ids[q];
        live.scratch_pos[q]   = positions[q];
        live.scratch_slots[q] = 0; // stage_win_kv_va[s] already shifted by slot0
        const int32_t entries = std::clamp(meta[size_t(q) * 4u + 3u], 0, static_cast<int32_t>(list_width));
        const int32_t* lrow   = list.data() + size_t(q) * list_width;
        uint16_t*      mrow   = live.scratch_win_mask.data() + size_t(q) * win_cap;
        for (int32_t e = 0; e < entries; ++e) {
            const int32_t rr = lrow[e];
            if (rr >= 0 && rr < static_cast<int32_t>(kv_ring) && rr < static_cast<int32_t>(win_cap)) {
                mrow[rr] = 0x0000u; // BF16 +0.0 (allowed)
            }
        }
    }

    const std::vector<ct::Card::PutSlice> slices = {
        {ws.token_ids_va,   live.scratch_tok.data(),      live.scratch_tok.size() * sizeof(int32_t),      0ULL},
        {ws.positions_va,   live.scratch_pos.data(),      live.scratch_pos.size() * sizeof(int32_t),      0ULL},
        {ws.row_slots_va,   live.scratch_slots.data(),    live.scratch_slots.size() * sizeof(int32_t),    0ULL},
        {ws.win_mask_va,    live.scratch_win_mask.data(), live.scratch_win_mask.size() * sizeof(uint16_t), 0ULL},
        {ws.pre_mix_va,     live.scratch_pre_mix.data(),  live.scratch_pre_mix.size() * sizeof(float),    0ULL},
        {ws.ffn_hc_comb_va, live.scratch_id_comb.data(),  live.scratch_id_comb.size() * sizeof(float),    0ULL},
    };
    std::string perr;
    if (!r.card.put_batch(slices, perr)) {
        used = true;
        err  = "direct_mtp draft H2D: " + perr;
        return false;
    }

    dw::direct_mtp::DirectMtpDSparkDraftRequest dreq{};
    dreq.rows            = bucket;
    dreq.active_rows     = active_rows;
    dreq.readback_topk64 = true;
    const auto& dw_w = r.direct_mtp.dspark_weights();
    for (uint32_t s = 0u; s < dw::direct_mtp::kDirectMtpDSparkStages; ++s) {
        const auto& st = dw_w.stages[s];
        const uint64_t slot_bytes = uint64_t(st.kv_slot_elem_stride) * sizeof(uint16_t);
        dreq.stage_win_kv_va[s]   = st.win_kv_base_va + uint64_t(slot0) * slot_bytes;
    }

    dw::direct_mtp::DirectMtpDSparkDraftResult dres{};
    std::string derr;
    const auto t_dm0 = std::chrono::steady_clock::now();
    if (!r.direct_mtp.execute_dspark_draft(dreq, dres, &derr)) {
        if (derr.empty()) {
            if (live.commit_inflight != 0u) {
                std::string werr;
                (void)r.card.dev().wait_chain(&werr, r.direct_mtp.config().chain_timeout_ms);
                live.commit_inflight = 0u;
            }
            return false; // Clean decline -> fall back to StepExecutor.
        }
        used = true;
        err  = derr;
        return false;
    }
    const double dm_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_dm0).count();
    live.commit_inflight = 0u; // Epilogue drained compute0 cleanly.
    static const bool kDirectMtpOracle = []() noexcept {
        const char* v = std::getenv("BANZ_DSV41_DIRECT_MTP_ORACLE");
        return v != nullptr && v[0] == '1';
    }();
    if (kDirectMtpOracle && r.rank == 0u) {
        static std::atomic<uint32_t> s_oracle_logs{0u};
        const uint32_t nlog = s_oracle_logs.fetch_add(1u, std::memory_order_relaxed);
        if (nlog < 4u) {
            std::fprintf(stderr,
                         "[DIRECT_MTP_ORACLE] call=%u b=%u act=%u win_w=%u f32_topk=%d f32_qk=%d "
                         "drains=%u routed=%u ms=%.3f",
                         nlog, bucket, active_rows, win_cap, dres.topk64_is_f32 ? 1 : 0,
                         dres.mla_s_is_f32 ? 1 : 0, dres.host_drains, dres.routed_experts_total, dm_ms);
            for (uint32_t q = 0u; q < std::min<uint32_t>(active_rows, 5u); ++q) {
                const auto& c0 = dres.topk64_pairs[size_t(q) * dw::direct_mtp::kDirectMtpDSparkTopk64];
                std::fprintf(stderr, " r%u=(%d:%.2f)", q, c0.id, c0.logit);
            }
            std::fprintf(stderr, "\n");
        }
    }

    const uint32_t shard_elems = dims.vocab_local();
    const int32_t  vocab_base  = static_cast<int32_t>(r.rank * shard_elems);
    const size_t   expected_pairs = size_t(active_rows) * dw::direct_mtp::kDirectMtpDSparkTopk64;
    if (dres.topk64_pairs.size() < expected_pairs) {
        used = true;
        err  = "direct_mtp draft returned short topk64_pairs";
        return false;
    }

    topk_out.shard_elems = shard_elems;
    topk_out.k           = k;
    topk_out.num_rows    = active_rows;
    topk_out.rows.assign(size_t(active_rows) * k, MtpCand{});
    for (uint32_t row = 0u; row < active_rows; ++row) {
        if (row_mask != nullptr && row_mask[row] == 0u) continue;
        const auto* src = dres.topk64_pairs.data() + size_t(row) * dw::direct_mtp::kDirectMtpDSparkTopk64;
        auto*       dst = topk_out.rows.data() + size_t(row) * k;
        for (uint32_t j = 0u; j < k; ++j) {
            const int32_t gid = src[j].id;
            const float   val = src[j].logit;
            if (gid >= vocab_base && gid < vocab_base + static_cast<int32_t>(shard_elems) && std::isfinite(val)) {
                dst[j] = MtpCand{val, gid - vocab_base};
            }
        }
    }
    used = true;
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
    bool oracle_cmp = false;
    RankMtpTopK direct_saved{};
    if (r.direct_mtp_live.ready && r.direct_mtp.is_dspark()) {
        std::vector<int32_t> tok_v(active_rows, 0), pos_v(active_rows, 0), sl_v(active_rows, -1);
        std::vector<uint8_t> mask_v(active_rows, 0u);
        for (size_t idx = 0u; idx < items.size(); ++idx) {
            const uint32_t keep = std::min(items[idx].depth, kMtpDraftRows);
            for (uint32_t j = 0u; j < kMtpDraftRows; ++j) {
                const size_t row = idx * kMtpDraftRows + j;
                tok_v[row]  = (j == 0u) ? items[idx].anchor : mtp::kDefaultNoiseId;
                pos_v[row]  = items[idx].position + static_cast<int32_t>(j);
                sl_v[row]   = static_cast<int32_t>(items[idx].slot);
                mask_v[row] = (j < keep) ? 1u : 0u;
            }
        }
        bool direct_used = false;
        if (try_direct_mtp_dspark_draft_topk(r, active_rows, tok_v.data(), pos_v.data(), sl_v.data(), meta, list,
                                             kv.list_width, k, mask_v.data(), topk_out, direct_used, err)) {
            static const bool kOracleDiff = []() noexcept {
                const char* v = std::getenv("BANZ_DSV41_DIRECT_MTP_ORACLE");
                return v != nullptr && v[0] == '1';
            }();
            if (kOracleDiff && items.size() == 1u) {
                static thread_local uint32_t s_cmp_calls = 0u;
                if (s_cmp_calls < 2u) {
                    ++s_cmp_calls;
                    oracle_cmp   = true;
                    direct_saved = topk_out;
                }
            }
            if (!oracle_cmp) return true;
        }
        if (!oracle_cmp && direct_used) return false;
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
    auto& row_mask = d->scratch_mask;
    row_mask.assign(active_rows, 0u);
    for (size_t idx = 0u; idx < items.size(); ++idx) {
        const uint32_t keep = std::min(items[idx].depth, kMtpDraftRows);
        for (uint32_t j = 0u; j < keep; ++j) row_mask[idx * kMtpDraftRows + j] = 1u;
    }
    const bool stepex_ok = dw::fast_logits::fast_read_mtp_topk_rows(
        r, d->arena + buf->offset, active_rows, shard_elems, k, topk_out, row_mask.data(), err);
    if (oracle_cmp && stepex_ok) {
        if (r.rank == 0u) {
            std::fprintf(stderr, "[DIRECT_MTP_VS_STEPEX] rank=0 rows=%u", active_rows);
            for (uint32_t q = 0u; q < std::min<uint32_t>(active_rows, 5u); ++q) {
                const auto& dc = direct_saved.rows[size_t(q) * k];
                const auto& sc = topk_out.rows[size_t(q) * k];
                std::fprintf(stderr, " r%u:D(%d:%.2f)vsS(%d:%.2f)", q, dc.id, dc.val, sc.id, sc.val);
            }
            std::fprintf(stderr, "\n");
        }
        topk_out = std::move(direct_saved);
    }
    return stepex_ok;
}

// Variable-depth packed multi-slot DSpark draft block: packs each slot i with clamp(items[i].depth, 1, 5)
// contiguous rows so B=24 (k=3) runs on the 72-row draft plan instead of 120 rows (-40% draft compute & D2H).
inline bool mtp_draft_batch_topk_packed(Rank& r, const std::vector<MtpDraftItem>& items,
                                        const std::vector<int32_t>& meta, const std::vector<int32_t>& list,
                                        uint32_t k, RankMtpTopK& topk_out, std::string& err) {
    if (items.empty()) return (err = "DSpark packed batch draft: no items", false);
    uint32_t active_rows = 0u;
    for (const MtpDraftItem& it : items) {
        active_rows += std::clamp(it.depth, 1u, kMtpDraftRows);
    }
    MtpPlan* d = r.mtp == nullptr ? nullptr : draft_plan(*r.mtp, active_rows);
    if (d == nullptr || d->views.kv.empty()) {
        return (err = "DSpark packed batch draft: no plan for " + std::to_string(active_rows) + " rows", false);
    }
    const dw::DenseKvVa& kv = d->views.kv.front();
    if (meta.size() != 4u * size_t(active_rows) || list.size() != size_t(kv.list_width) * active_rows) {
        return (err = "DSpark packed batch draft: seq_meta or list off " + std::to_string(active_rows) + " rows", false);
    }
    bool oracle_cmp_p = false;
    RankMtpTopK direct_saved_p{};
    if (r.direct_mtp_live.ready && r.direct_mtp.is_dspark()) {
        std::vector<int32_t> tok_v(active_rows, 0), pos_v(active_rows, 0), sl_v(active_rows, -1);
        size_t off_d = 0u;
        for (const MtpDraftItem& it : items) {
            const uint32_t dep = std::clamp(it.depth, 1u, kMtpDraftRows);
            for (uint32_t j = 0u; j < dep; ++j) {
                tok_v[off_d + j] = (j == 0u) ? it.anchor : mtp::kDefaultNoiseId;
                pos_v[off_d + j] = it.position + static_cast<int32_t>(j);
                sl_v[off_d + j]  = static_cast<int32_t>(it.slot);
            }
            off_d += dep;
        }
        bool direct_used = false;
        if (try_direct_mtp_dspark_draft_topk(r, active_rows, tok_v.data(), pos_v.data(), sl_v.data(), meta, list,
                                             kv.list_width, k, nullptr, topk_out, direct_used, err)) {
            static const bool kOracleDiffP = []() noexcept {
                const char* v = std::getenv("BANZ_DSV41_DIRECT_MTP_ORACLE");
                return v != nullptr && v[0] == '1';
            }();
            if (kOracleDiffP && items.size() == 1u) {
                static thread_local uint32_t s_cmp_p = 0u;
                if (s_cmp_p < 3u) {
                    ++s_cmp_p;
                    oracle_cmp_p   = true;
                    direct_saved_p = topk_out;
                }
            }
            if (!oracle_cmp_p) return true;
        }
        if (!oracle_cmp_p && direct_used) return false;
    }
    auto& row_slots = d->scratch_slots;
    row_slots.assign(d->rows, -1);
    const uint32_t rows   = d->rows;
    const uint32_t hc_eff = std::max(1u, d->driver.graph().spec().residual.hc_mult);
    const uint32_t slots  = slots_of(r);
    Bytes          tok_b(size_t(rows) * 4u, 0u);
    Bytes          pos_b(size_t(rows) * 4u);
    Bytes          slot_b(size_t(rows) * 4u);
    auto*          tok_i  = reinterpret_cast<int32_t*>(tok_b.data());
    auto*          pos_i  = reinterpret_cast<int32_t*>(pos_b.data());
    auto*          slot_i = reinterpret_cast<int32_t*>(slot_b.data());
    size_t         off_r  = 0u;
    for (const MtpDraftItem& it : items) {
        const uint32_t dep = std::clamp(it.depth, 1u, kMtpDraftRows);
        for (uint32_t j = 0u; j < dep; ++j) {
            row_slots[off_r + j] = int32_t(it.slot);
            tok_i[off_r + j]     = (j == 0u) ? it.anchor : mtp::kDefaultNoiseId;
            pos_i[off_r + j]     = it.position + int32_t(j);
            slot_i[off_r + j]    = int32_t(it.slot);
        }
        off_r += dep;
    }
    for (size_t row = active_rows; row < rows; ++row) {
        tok_i[row]  = 0;
        pos_i[row]  = -1;
        slot_i[row] = int32_t(slots);
    }
    auto& pad_meta = d->scratch_meta;
    pad_meta.assign(4u * size_t(d->rows), 0);
    std::memcpy(pad_meta.data(), meta.data(), meta.size() * 4u);
    for (uint32_t row = active_rows; row < d->rows; ++row) pad_meta[size_t(row) * 4u + 1u] = -1;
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
    const bool put_ok = r.card.put_batch(ml_slices, err);
    if (put_ok && d->table_slots != row_slots) {
        d->table_slots = row_slots;
        d->table_slot  = -1;
    }
    if (!put_ok) return false;
    Inputs& in = d->cached_in;
    in.clear();
    for (const act::PlannedBuffer& pb : d->driver.activation_plan().buffers) {
        if (pb.kind != act::Role::StepIn) continue;
        if (pb.name == "step.token_ids") {
            in[pb.name] = std::move(tok_b);
        } else if (pb.name == "step.positions") {
            in[pb.name] = std::move(pos_b);
        } else if (pb.name == "step.row_slots") {
            in[pb.name] = std::move(slot_b);
        } else if (pb.name == "step.ffn_pre") {
            const size_t pre_rows = (pb.bytes == size_t(hc_eff) * 4u) ? 1u : size_t(rows);
            Bytes        pre_b(pre_rows * hc_eff * 4u, 0u);
            auto*        pre_f = reinterpret_cast<float*>(pre_b.data());
            for (size_t j = 0u; j < pre_rows; ++j) pre_f[j] = 1.0f;
            in[pb.name] = std::move(pre_b);
        } else {
            in[pb.name] = Bytes(pb.bytes, 0u);
        }
    }
    const auto t_sx0 = std::chrono::steady_clock::now();
    if (!execute_on(r, d->driver, d->arena, in, collective_on(r, d->driver, d->arena), err)) return false;
    const double sx_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_sx0).count();
    const act::PlannedBuffer* buf = d->driver.activation_plan().find("step.logits");
    uint64_t off = 0u, len = 0u;
    if (buf == nullptr || !logit_row(buf->bytes, d->rows, 0u, off, len)) {
        return (err = "DSpark packed batch draft: step.logits not planned for " + std::to_string(d->rows) + " rows",
                false);
    }
    const size_t shard_elems = size_t(len / 4u);
    auto&        row_mask    = d->scratch_mask;
    row_mask.assign(active_rows, 1u);
    const bool sx_ok = dw::fast_logits::fast_read_mtp_topk_rows(
        r, d->arena + buf->offset, active_rows, shard_elems, k, topk_out, row_mask.data(), err);
    if (oracle_cmp_p && sx_ok) {
        if (r.rank == 0u) {
            std::fprintf(stderr, "[DIRECT_MTP_VS_STEPEX] rank=0 rows=%u sx_ms=%.2f", active_rows, sx_ms);
            for (uint32_t q = 0u; q < std::min<uint32_t>(active_rows, 5u); ++q) {
                const auto& dc = direct_saved_p.rows[size_t(q) * k];
                const auto& sc = topk_out.rows[size_t(q) * k];
                std::fprintf(stderr, " r%u:D(%d:%.2f)vsS(%d:%.2f)", q, dc.id, dc.val, sc.id, sc.val);
            }
            std::fprintf(stderr, "\n");
        }
        topk_out = std::move(direct_saved_p);
    }
    return sx_ok;
}

// Compact winning non-contiguous speculative tree branch (Branch B) KV ring rows into contiguous positions
// [root_pos + dst_slot] across all sink layers on rank `r` via pinned scratch bounce (only on Branch B wins).
inline bool compact_tree_kv(Rank& r, uint32_t slot, int32_t root_pos, std::span<const mtp::KvCompactMove> moves,
                            std::string& err) {
    if (moves.empty()) return true;
    auto& dev = r.card.dev();
    if (!dev.is_open() || dev.poisoned()) return (err = "compact_tree_kv: card not open", false);
    if (!r.tap_wb.ensure(dev)) return (err = "compact_tree_kv: failed to ensure pinned bounce buffer", false);
    for (const dw::DenseKvVa& kv : r.views.kv) {
        if (kv.cache_va == 0ULL || kv.ring == 0u || kv.kv_row == 0u || slot >= std::max(1u, kv.slots)) continue;
        const size_t   row_bytes  = size_t(kv.kv_row) * sizeof(uint16_t);
        const uint64_t slot_bytes = (kv.slots > 1u) ? (uint64_t(kv.pool_rows / kv.slots) * row_bytes) : 0ULL;
        const uint64_t base_va    = kv.cache_va + uint64_t(slot) * slot_bytes;
        if (row_bytes > r.tap_wb.bytes) return (err = "compact_tree_kv: row exceeds bounce buffer", false);
        for (const mtp::KvCompactMove& mv : moves) {
            const uint32_t src_idx = static_cast<uint32_t>(root_pos + int32_t(mv.src_node)) % kv.ring;
            const uint32_t dst_idx = static_cast<uint32_t>(root_pos + int32_t(mv.dst_slot)) % kv.ring;
            if (src_idx == dst_idx) continue;
            if (!dev.memcpy_d2h(r.tap_wb.dev_va, base_va + uint64_t(src_idx) * row_bytes, row_bytes, nullptr, &err)) {
                return false;
            }
            if (!dev.memcpy_h2d(base_va + uint64_t(dst_idx) * row_bytes, r.tap_wb.dev_va, row_bytes, nullptr, &err)) {
                return false;
            }
        }
    }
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
    if (r.direct_mtp_live.ready && r.direct_mtp.is_dspark()) {
        std::vector<int32_t> tok_v;
        mtp::build_draft_input_tokens(anchor, kMtpDraftRows, tok_v);
        std::vector<int32_t> pos_v(kMtpDraftRows, 0), sl_v(kMtpDraftRows, static_cast<int32_t>(slot));
        for (uint32_t j = 0u; j < kMtpDraftRows; ++j) pos_v[j] = p + static_cast<int32_t>(j);
        bool direct_used = false;
        if (try_direct_mtp_dspark_draft_topk(r, kMtpDraftRows, tok_v.data(), pos_v.data(), sl_v.data(), meta, list,
                                             kv.list_width, k, nullptr, topk_out, direct_used, err)) {
            return true;
        }
        if (direct_used) return false;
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
    return dw::fast_logits::fast_read_mtp_topk_rows(
        r, d->arena + buf->offset, kMtpDraftRows, shard_elems, k, topk_out, nullptr, err);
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
    const bool ok = mtp_tables(r, *d, slot, err) && r.card.put(kv.meta_va, meta.data(), meta.size() * 4u, err) &&
                    r.card.put(kv.mask_va, list.data(), list.size() * 4u, err) &&
                    mtp_draft_inputs(*d, d->driver.graph().spec().residual.hc_mult, slot, p, anchor, in, err) &&
                    execute_on(r, d->driver, d->arena, in, collective_on(r, d->driver, d->arena), err);
    if (!ok) return false;
    auto& dev = r.card.dev();
    if (const act::PlannedBuffer* buf = d->driver.activation_plan().find("step.logits");
        buf != nullptr && (buf->bytes % 4u) == 0u && r.tap_wb.ensure(dev) && buf->bytes <= r.tap_wb.bytes) {
        if (!dev.memcpy_d2h(r.tap_wb.dev_va, d->arena + buf->offset, buf->bytes, nullptr, &err)) {
            return (err = "DSpark draft logits read back: " + err, false);
        }
        logits.resize(static_cast<size_t>(buf->bytes / 4u));
        std::memcpy(logits.data(), r.tap_wb.host, static_cast<size_t>(buf->bytes));
        return true;
    }
    Bytes raw;
    if (!ct::read_buffer(r.card, d->driver.activation_plan(), d->arena, "step.logits", raw, err)) return false;
    logits.resize(raw.size() / 4u);
    std::memcpy(logits.data(), raw.data(), logits.size() * 4u);
    return true;
}

} // namespace banz::dsv41::session



