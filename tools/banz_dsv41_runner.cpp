// SPDX-License-Identifier: Apache-2.0
// banz_dsv41_runner: DeepSeek V4.1 Flash 1214 behind banz-f1-server's --serve-stdio bridge.
// Flags: --tp N --modules LIST --pack-dir DIR --model-spec FILE --tpc-dir DIR --kv-tokens N --max-seqs N
// [--max-positions N] [--prefill-budget-tokens N] [--indexer-on-card 0|1] [--vision-dir DIR]
// [--engram-tables FILE --engram-table FILE] --serve-stdio.
// Supports protocol v1 (one request at a time when --max-seqs 1) and protocol v2 (continuous batching
// when --max-seqs > 1 or BANZ_DSV41_PROTO_V2=1). stdout carries JSONL frames only; all logs go to stderr.
// BANZ_DSV41_NEXTN (unset or 0: off, every step as before) drafts greedy requests with the on-card DSpark stages
// (CardDrafter) and verifies them on the backbone (SpecDecoder); [STATS] mtp lines report accepted and drafted.

#include "banz/decode_trace.hpp"
#include "banz_dsv41_guided_mask.hpp"
#include "banz_dsv41_kv_oracle.hpp"
#include "banz_dsv41_serve.hpp"
#include "banz_dsv41_session.hpp"
#include "banz_dsv41_vision.hpp"
#include "banz_engram_residency.hpp"

#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <concepts>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <thread>
#include <unordered_set>
#include <vector>

namespace {

namespace dw = banz::dsv41;
namespace gm = banz::dsv41::guided;
namespace sc = banz::dsv41::sched;
namespace ss = banz::dsv41::session;
namespace sv = banz::dsv41::serve;
namespace p3 = banz_glm53_p3;

struct Flags {
    uint32_t    tp = 0u, kv_tokens = 0u, max_seqs = 1u, max_positions = 0u, prefill_budget = 0u;
    uint32_t    indexer          = 0u;
    bool        indexer_explicit = false;
    std::string modules, pack, spec, elfs, vision, tables, table;
    bool        serve_stdio = false;
};

// One value flag into `f`; false with the reason for an unknown flag or a bad number.
bool take_flag(Flags& f, const std::string& name, const std::string& v, std::string& err) {
    uint32_t* n = name == "--tp" ? &f.tp : name == "--kv-tokens" ? &f.kv_tokens : name == "--max-seqs" ? &f.max_seqs
                : name == "--max-positions" ? &f.max_positions
                : name == "--prefill-budget-tokens" ? &f.prefill_budget
                : name == "--indexer-on-card" ? &f.indexer : nullptr;
    if (n != nullptr) {
        char*               end = nullptr;
        const unsigned long x   = std::strtoul(v.c_str(), &end, 10);
        if (v.empty() || *end != '\0' || x > 0xFFFFFFFFul) return (err = name + " takes a number, not " + v, false);
        *n = uint32_t(x);
        if (name == "--indexer-on-card") f.indexer_explicit = true;
        return true;
    }
    std::string* s = name == "--modules" ? &f.modules : name == "--pack-dir" ? &f.pack : name == "--model-spec" ? &f.spec
                   : name == "--tpc-dir" ? &f.elfs : name == "--vision-dir" ? &f.vision
                   : name == "--engram-tables" ? &f.tables : name == "--engram-table" ? &f.table : nullptr;
    if (s == nullptr) return (err = "unknown flag " + name, false);
    *s = v;
    return true;
}

// The module list against the TP and BANZ_ALLOWED_MODULES (set from it when the environment has none).
bool check_modules(const Flags& f, std::string& err) {
    const size_t count = f.modules.empty() ? 0u : size_t(std::count(f.modules.begin(), f.modules.end(), ',')) + 1u;
    if (count != f.tp) {
        return (err = "--modules " + f.modules + " names " + std::to_string(count) + " modules for --tp " +
                      std::to_string(f.tp),
                false);
    }
    const char* env = std::getenv("BANZ_ALLOWED_MODULES");
    if (env != nullptr && f.modules != env) {
        return (err = "--modules " + f.modules + " differs from BANZ_ALLOWED_MODULES " + env, false);
    }
    return env != nullptr || ::setenv("BANZ_ALLOWED_MODULES", f.modules.c_str(), 1) == 0 ||
           (err = "cannot set BANZ_ALLOWED_MODULES", false);
}

bool parse_flags(int argc, char** argv, Flags& f, std::string& err) {
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--serve-stdio") {
            f.serve_stdio = true;
            continue;
        }
        if (i + 1 >= argc) return (err = a + " needs a value", false);
        if (!take_flag(f, a, argv[++i], err)) return false;
    }
    if (!f.serve_stdio) return (err = "the 1214 runner serves --serve-stdio only", false);
    if (f.tp == 0u || f.tp > 8u) return (err = "--tp 1 to 8", false);
    if (f.pack.empty() || f.spec.empty() || f.elfs.empty()) {
        return (err = "--pack-dir, --model-spec and --tpc-dir are required", false);
    }
    if (f.tables.empty()) f.tables = f.pack + "/engram_hash_tables.bin";
    if (f.table.empty()) f.table = f.pack + "/engram_host_table.bin";
    return check_modules(f, err);
}

// Returns true when all three sparse-indexer TPC ELFs are present inside `elf_dir`.
bool has_indexer_elfs(const std::string& elf_dir) {
    namespace fs = std::filesystem;
    std::error_code ec;
    const fs::path  dir(elf_dir);
    if (!fs::is_directory(dir, ec)) return false;
    constexpr std::array<const char*, 3u> kNames = {
        "banz_dsv41_idx_score_bf16",
        "banz_dsv41_idx_select_bf16",
        "banz_dsv41_idx_emit_i32",
    };
    for (const char* name : kNames) {
        const bool ok = fs::is_regular_file(dir / (std::string(name) + ".o"), ec) ||
                        fs::is_regular_file(dir / (std::string(name) + ".elf"), ec);
        if (!ok) return false;
    }
    return true;
}

static_assert(sv::kTailTokens == dw::kEngramMaxNgram - 1u, "a fed tail holds the n-gram look back");

bool device_probe_enabled() noexcept {
    static const bool on = []() noexcept {
        const char* v = std::getenv("BANZ_DSV41_DEVICE_PROBE");
        return v != nullptr && std::strcmp(v, "1") == 0;
    }();
    return on;
}

#if defined(BANZ_DEVICE_TIMELINE)
void dump_device_symbols(ss::Rank& r) {
    if (!device_probe_enabled()) return;
    std::unordered_set<std::string> seen;
    for (const banz::OpDispatchRecord& op : r.driver.trace().ops) {
        if (op.op_kind != banz::StepOpKind::TPC || op.tpc_kernel_name.empty()) continue;
        if (!seen.insert(op.tpc_kernel_name).second) continue;
        const ge::TpcKernelSlot* slot = r.driver.registry().find(op.tpc_kernel_name);
        if (slot == nullptr || !slot->loaded || slot->hbm_va == 0ull) continue;
        std::fprintf(stderr, "DEVICE_SYMBOL,%u,TPC_%llx,%s\n", r.card.dev().module_id(),
                     static_cast<unsigned long long>(slot->hbm_va), slot->name.c_str());
    }
}
#endif

struct Work {
    enum class Order : uint8_t {
        Step, StepBatch, Reset, Rollback, RollbackBatch, CompactTreeKv, MtpCommit, MtpCommitBatch, MtpDraft,
        MtpDraftTopK, MtpDraftBatchTopK, HostIo, Quit
    };

    Order                            order              = Order::Step;
    uint32_t                         slot               = 0u;
    int32_t                          position           = 0;
    int32_t                          token              = 0;
    bool                             logits             = false;
    bool                             greedy_only        = false;
    bool                             topk_only          = false;
    const std::vector<sv::BatchRow>* rows               = nullptr;
    uint32_t                         padded_bucket      = 0u;
    bool                             zero_overhead_sync = false;
    std::span<const int32_t>         tail{};         // Rollback: the slot's last kept tokens
    uint64_t                         committed = 0u; // Rollback: the slot's kept positions
    std::span<const sv::RollbackReq> rollback_reqs{}; // RollbackBatch: multi-slot rollbacks in 1 barrier
    std::span<const sv::mtp::KvCompactMove> compact_moves{}; // CompactTreeKv: Branch-B KV row compaction moves
    uint32_t                         count     = 0u;       // MtpCommit: tap rows; MtpDraftTopK: k
    const uint16_t*                  tap       = nullptr;  // MtpCommit: {count, taps x hidden} BF16
    const std::vector<int32_t>*      meta      = nullptr;  // MtpDraft: every draft row's seq_meta
    const std::vector<int32_t>*      list      = nullptr;  // MtpDraft: every draft row's list
    const std::vector<ss::MtpCommitRow>* commit_rows = nullptr; // MtpCommitBatch: mixed-slot commit rows
    const std::vector<ss::MtpDraftItem>* draft_items = nullptr; // MtpDraftBatchTopK: mixed-slot draft items
    const std::vector<sv::BatchRow>*     next_pf_rows = nullptr; // StepBatch: optional cross-tick prefill hint
};

// A chat slot's DSpark state on the host: the hidden tap rows its backbone steps fed (rank 0 logs them) and its rings'
// committed rows.
struct MtpSlot {
    dw::MtpTapLog taps;
    dw::MtpRing   ring;

    void reset() {
        taps.reset();
        ring.reset();
    }

    void truncate_from(int32_t pos) {
        taps.truncate_from(pos);
        ring.truncate_from(pos);
    }
};

template <typename RankT>
constexpr bool kHasSessionStepBatch = requires(
    RankT& r, const std::vector<sv::BatchRow>& rows, uint32_t padded_bucket, bool zero_overhead_sync,
    std::vector<std::vector<float>>& logits_shards, std::string& err) {
    { step_batch(r, rows, padded_bucket, zero_overhead_sync, logits_shards, err) } -> std::convertible_to<bool>;
};

template <typename SessionRowT>
void assign_session_tree_fields(SessionRowT& dst, const sv::BatchRow& src) noexcept {
    if constexpr (requires(SessionRowT& b) { b.rope_position; b.tree_meta; }) {
        dst.rope_position = src.rope_position;
        dst.tree_meta     = src.tree_meta;
    }
}

template <typename RankT>
constexpr bool kHasSessionPackedMtpDraft = requires(
    RankT& r, const std::vector<ss::MtpDraftItem>& items, const std::vector<int32_t>& meta,
    const std::vector<int32_t>& list, uint32_t k, ss::RankMtpTopK& out, std::string& err) {
    { mtp_draft_batch_topk_packed(r, items, meta, list, k, out, err) } -> std::convertible_to<bool>;
};

template <typename RankT>
bool dispatch_mtp_draft_batch_topk(RankT& r, const std::vector<ss::MtpDraftItem>& items,
                                   const std::vector<int32_t>& meta, const std::vector<int32_t>& list,
                                   uint32_t k, ss::RankMtpTopK& out, std::string& err) {
    if constexpr (kHasSessionPackedMtpDraft<RankT>) {
        return mtp_draft_batch_topk_packed(r, items, meta, list, k, out, err);
    } else {
        return ss::mtp_draft_batch_topk(r, items, meta, list, k, out, err);
    }
}

template <typename RankT>
bool dispatch_compact_tree_kv(RankT& r, uint32_t slot, int32_t root_pos,
                              std::span<const sv::mtp::KvCompactMove> moves, std::string& err) {
    if constexpr (requires(RankT& rk, uint32_t s, int32_t p, std::span<const sv::mtp::KvCompactMove> m,
                           std::string& e) {
                      { compact_tree_kv(rk, s, p, m, e) } -> std::convertible_to<bool>;
                  }) {
        return compact_tree_kv(r, slot, root_pos, moves, err);
    } else {
        (void)r;
        (void)slot;
        (void)root_pos;
        (void)moves;
        (void)err;
        return true;
    }
}

// Expected session::step_batch signature in banz::dsv41::session (swap call below if parameter types differ):
// bool step_batch(Rank&, const std::vector<serve::BatchRow>&, uint32_t, bool,
//                 std::vector<std::vector<float>>&, std::string&);
template <typename RankT, typename FallbackFn>
bool dispatch_session_batch(RankT& r, const std::vector<sv::BatchRow>& rows, uint32_t padded_bucket,
                            bool zero_overhead_sync, std::vector<std::vector<float>>& rank_shards,
                            std::vector<ss::RankArgmax>* rank_argmax,
                            std::vector<ss::RankTopkRow>* rank_topk,
                            FallbackFn&& run_serial_row, std::string& err,
                            const std::vector<sv::BatchRow>* next_pf_rows = nullptr) {
    (void)run_serial_row;
    rank_shards.resize(rows.size());
    std::vector<ss::BatchRow> srows;
    srows.reserve(rows.size());
    for (const sv::BatchRow& row : rows) {
        ss::BatchRow sr{row.slot_id, row.position, row.token, row.want_logits, row.want_greedy,
                        row.want_topk, row.want_tap};
        sr.embed = row.embed;
        assign_session_tree_fields(sr, row);
        srows.push_back(sr);
    }
    std::vector<ss::BatchRow> next_srows;
    if (next_pf_rows != nullptr && !next_pf_rows->empty()) {
        next_srows.reserve(next_pf_rows->size());
        for (const sv::BatchRow& row : *next_pf_rows) {
            ss::BatchRow nsr{row.slot_id, row.position, row.token, row.want_logits, row.want_greedy,
                             row.want_topk, row.want_tap};
            nsr.embed = row.embed;
            next_srows.push_back(nsr);
        }
    }
    return ss::step_batch(r, srows.data(), srows.size(), padded_bucket, zero_overhead_sync,
                          rank_shards, err, rank_argmax, rank_topk,
                          next_srows.empty() ? nullptr : next_srows.data(), next_srows.size());
}

// The ranks on their cards: a thread a rank opens its card, sets up, then serves the request loop's orders (the
// card accepts launches only from its opening thread). A failed rank aborts the collective and the crew refuses
// every later order; the runner then exits and the server restarts it.
class Crew final : public sv::Stepper, public sv::BatchStepper {
public:
    Crew(const ss::Config& cfg, size_t vocab, bool batch_step = false)
        : cfg_(cfg), vocab_(vocab), batch_step_(batch_step), reduce_(cfg.world), shards_(cfg.world),
          batch_shards_(cfg.world), argmax_1_(cfg.world), batch_argmax_(cfg.world), topk_1_(cfg.world),
          batch_topk_(cfg.world), mtp_shards_(cfg.world),
          mtp_topk_(cfg.world),
          mtp_slots_(cfg.mtp ? std::max(1u, cfg.max_slots) : 0u),
          slot_masks_(std::max(1u, cfg.max_slots)), gate_(cfg.world, dw::fanout_spin_us()) {}
    ~Crew() override { stop(); }
    Crew(const Crew&)            = delete;
    Crew& operator=(const Crew&) = delete;

    bool start(std::string& err) {
        for (uint32_t i = 0; i < cfg_.world; ++i) {
            ranks_.push_back(std::make_unique<ss::Rank>());
            ranks_.back()->cfg    = &cfg_;
            ranks_.back()->rank   = i;
            ranks_.back()->reduce = &reduce_;
        }
        for (uint32_t i = 0; i < cfg_.world; ++i) threads_.emplace_back(&Crew::rank_loop, this, i);
        std::unique_lock<std::mutex> lock(mu_);
        gate_.wait_all_done(lock);
        if (failed_) return (err = err_, false);
        if (cfg_.host_kv_bytes > 0u) {  // the ranks agree: same page, same rings, same share
            const ss::Rank& r = *ranks_.front();
            host_.init(cfg_.max_slots, r.host_frames.count(), ss::window_frames(r), r.views.kv.front().ring,
                       uint64_t(r.page.bytes) * cfg_.world);
        }
        return true;
    }

    bool reset(std::string& err) override { return reset_slot(0u, err); }

    // A new sequence on the slot; under DSpark its tap rows and rings start empty too (the card rings need no write:
    // no list reads a row the host ring does not hold).
    bool reset_slot(uint32_t slot_id, std::string& err) override {
        if (!run(Work{Work::Order::Reset, slot_id, 0, 0, false}, err)) return false;
        if (slot_id < mtp_slots_.size()) mtp_slots_[slot_id].reset();
        return true;
    }

    // DSpark: chat slot `slot`'s host state; nullptr without DSpark or past the slots.
    MtpSlot* mtp_slot(uint32_t slot) noexcept { return slot < mtp_slots_.size() ? &mtp_slots_[slot] : nullptr; }

    // DSpark: `n` tap rows of slot `slot` from position `first` committed into every rank's rings.
    bool mtp_commit(uint32_t slot, int32_t first, uint32_t n, const uint16_t* tap, std::string& err) {
        Work w{Work::Order::MtpCommit, slot, first, 0, false};
        w.count = n;
        w.tap   = tap;
        return run(w, err);
    }

    // DSpark batched multi-slot commit (up to 64 mixed-slot tap rows in one launch).
    bool mtp_commit_batch(const std::vector<ss::MtpCommitRow>& rows, std::string& err) {
        if (rows.empty()) return true;
        Work w{Work::Order::MtpCommitBatch, 0u, 0, 0, false};
        w.commit_rows = &rows;
        return run(w, err);
    }

    // DSpark: the draft block of slot `slot` at `p` after `anchor` on every rank; leaves each rank's
    // logits shard in `mtp_shards_` so the caller can read via `mtp_shards_ref()` with zero copy.
    bool mtp_draft_inplace(uint32_t slot, int32_t p, int32_t anchor, const std::vector<int32_t>& meta,
                           const std::vector<int32_t>& list, std::string& err) {
        Work w{Work::Order::MtpDraft, slot, p, anchor, true};
        w.meta = &meta;
        w.list = &list;
        return run(w, err);
    }

    const std::vector<std::vector<float>>& mtp_shards_ref() const noexcept { return mtp_shards_; }

    // DSpark parallel top-k draft: each rank extracts its local top-k per draft row directly from its pinned
    // scratch_host_ptr() D2H buffer in parallel, leaving only `5 * k` pairs per rank in `mtp_topk_`.
    bool mtp_draft_topk_inplace(uint32_t slot, int32_t p, int32_t anchor, const std::vector<int32_t>& meta,
                                const std::vector<int32_t>& list, uint32_t k, std::string& err) {
        Work w{Work::Order::MtpDraftTopK, slot, p, anchor, true};
        w.count = k;
        w.meta  = &meta;
        w.list  = &list;
        return run(w, err);
    }

    // DSpark batched multi-slot parallel top-k draft (up to 8 slots / 40 rows in one launch).
    bool mtp_draft_batch_topk_inplace(const std::vector<ss::MtpDraftItem>& items, const std::vector<int32_t>& meta,
                                      const std::vector<int32_t>& list, uint32_t k, std::string& err) {
        Work w{Work::Order::MtpDraftBatchTopK, 0u, 0, 0, true};
        w.count       = k;
        w.meta        = &meta;
        w.list        = &list;
        w.draft_items = &items;
        return run(w, err);
    }

    const std::vector<ss::RankMtpTopK>& mtp_topk_ref() const noexcept { return mtp_topk_; }

    // DSpark: the draft block of slot `slot` at `p` after `anchor` on every rank; each rank's logits shard of its draft
    // rows into `shards` (ss::gather_draft_rows joins them).
    bool mtp_draft(uint32_t slot, int32_t p, int32_t anchor, const std::vector<int32_t>& meta,
                   const std::vector<int32_t>& list, std::vector<std::vector<float>>& shards, std::string& err) {
        if (!mtp_draft_inplace(slot, p, anchor, meta, list, err)) return false;
        shards = mtp_shards_;
        return true;
    }

    size_t vocab() const noexcept { return vocab_; }

    // Per-slot guided vocabulary bitmask hooks (zero overhead when no slot has an active mask).
    void set_slot_vocab_bitmask(uint32_t slot_id, gm::VocabBitmask mask) {
        slot_masks_.set(slot_id, std::move(mask));
    }
    void set_slot_thinking(uint32_t slot_id, bool in_thinking) noexcept {
        slot_masks_.set_thinking(slot_id, in_thinking);
    }
    void clear_slot_vocab_bitmask(uint32_t slot_id) noexcept {
        slot_masks_.clear(slot_id);
    }
    bool slot_has_active_bitmask(uint32_t slot_id) const noexcept {
        return slot_masks_.active_for(slot_id, vocab_) != nullptr;
    }

    bool step(int32_t p, int32_t token, bool want, std::vector<float>& logits, std::string& err) override {
        return step_slot(0u, p, token, want, logits, err);
    }

    bool step_slot(uint32_t slot_id, int32_t p, int32_t token, bool want, std::vector<float>& logits,
                   std::string& err) override {
        if (!run(Work{Work::Order::Step, slot_id, p, token, want}, err)) return false;
        if (!want) return true;
        logits.clear();
        for (const std::vector<float>& s : shards_) logits.insert(logits.end(), s.begin(), s.end());
        if (logits.size() != vocab_) {
            err = "gathered " + std::to_string(logits.size()) + " logits, not the vocab " + std::to_string(vocab_);
            return false;
        }
        if (const gm::VocabBitmask* bm = slot_masks_.active_for(slot_id, vocab_)) {
            gm::apply_vocab_bitmask_inplace(logits, bm, slot_masks_.in_thinking(slot_id));
        }
        return true;
    }

    bool step_batch(const std::vector<sv::BatchRow>& rows, uint32_t padded_bucket, bool zero_overhead_sync,
                    std::vector<std::vector<float>>& logits_out, std::string& err) override {
        if (!batch_step_ || rows.size() <= 1u) {
            sv::SerialBatchStepper serial(*this);
            return serial.step_batch(rows, padded_bucket, zero_overhead_sync, logits_out, err);
        }
        Work w{Work::Order::StepBatch, 0u, 0, 0, false, false, false, &rows, padded_bucket, zero_overhead_sync};
        w.next_pf_rows = next_pf_hint_rows_.empty() ? nullptr : &next_pf_hint_rows_;
        const bool ok = run(w, err);
        next_pf_hint_rows_.clear();
        if (!ok) return false;
        if (!gather_batch_logits(rows, logits_out, err)) return false;
        if (slot_masks_.any_active()) apply_batch_logit_masks(rows, logits_out);
        return true;
    }

    void set_next_prefill_hint(std::span<const sv::BatchRow> next_rows, uint32_t next_bucket) override {
        (void)next_bucket;
        next_pf_hint_rows_.assign(next_rows.begin(), next_rows.end());
    }

    bool step_batch_greedy(const std::vector<sv::BatchRow>& rows, uint32_t padded_bucket, bool zero_overhead_sync,
                           std::vector<std::vector<float>>& logits_out, std::vector<int32_t>& greedy_out,
                           std::string& err) override {
        if (rows.size() == 1u && rows[0].want_greedy && !rows[0].want_logits && !rows[0].want_topk) {
            if (const gm::VocabBitmask* bm = slot_masks_.active_for(rows[0].slot_id, vocab_)) {
                const Work w{Work::Order::Step, rows[0].slot_id, rows[0].position, rows[0].token, true, false, false};
                if (!run(w, err)) return false;
                logits_out.assign(1u, {});
                greedy_out.assign(1u, -1);
                return gm::masked_argmax_shards(shards_, bm, greedy_out[0], vocab_, err,
                                                slot_masks_.in_thinking(rows[0].slot_id));
            }
            Work w{Work::Order::Step, rows[0].slot_id, rows[0].position, rows[0].token, false, true, false};
            if (!run(w, err)) return false;
            logits_out.assign(1u, {});
            greedy_out.assign(1u, -1);
            return reduce_row_argmax(argmax_1_, greedy_out[0], err);
        }
        if (!batch_step_ || rows.size() <= 1u) {
            return sv::BatchStepper::step_batch_greedy(rows, padded_bucket, zero_overhead_sync,
                                                       logits_out, greedy_out, err);
        }
        if (!any_row_masked(rows)) {
            Work w{Work::Order::StepBatch, 0u, 0, 0, false, false, false, &rows, padded_bucket, zero_overhead_sync};
            w.next_pf_rows = next_pf_hint_rows_.empty() ? nullptr : &next_pf_hint_rows_;
            const bool ok = run(w, err);
            next_pf_hint_rows_.clear();
            if (!ok) return false;
            if (!gather_batch_logits(rows, logits_out, err)) return false;
            return reduce_batch_argmax(rows, greedy_out, err);
        }
        std::vector<sv::BatchRow> eff_rows = build_masked_eff_rows(rows);
        Work w{Work::Order::StepBatch, 0u, 0, 0, false, false, false, &eff_rows, padded_bucket, zero_overhead_sync};
        w.next_pf_rows = next_pf_hint_rows_.empty() ? nullptr : &next_pf_hint_rows_;
        const bool ok = run(w, err);
        next_pf_hint_rows_.clear();
        if (!ok) return false;
        if (!gather_batch_logits(rows, logits_out, err)) return false;
        apply_batch_logit_masks(rows, logits_out);
        return reduce_batch_argmax_masked(rows, greedy_out, err);
    }

    bool step_batch_reduced(const std::vector<sv::BatchRow>& rows, uint32_t padded_bucket, bool zero_overhead_sync,
                            std::vector<std::vector<float>>& logits_out, std::vector<int32_t>& greedy_out,
                            std::vector<sv::TopkRow>& topk_out, std::string& err) override {
        if (rows.size() == 1u && !rows[0].want_logits && (rows[0].want_greedy || rows[0].want_topk)) {
            next_pf_hint_rows_.clear();
            if (const gm::VocabBitmask* bm = slot_masks_.active_for(rows[0].slot_id, vocab_)) {
                const Work w{Work::Order::Step, rows[0].slot_id, rows[0].position, rows[0].token, true, false, false};
                if (!run(w, err)) return false;
                logits_out.assign(1u, {});
                greedy_out.assign(1u, -1);
                topk_out.assign(1u, sv::TopkRow{});
                const bool in_think = slot_masks_.in_thinking(rows[0].slot_id);
                if (rows[0].want_greedy && !gm::masked_argmax_shards(shards_, bm, greedy_out[0], vocab_, err, in_think)) {
                    return false;
                }
                if (rows[0].want_topk && !fill_masked_topk_row_shards(bm, in_think, topk_out[0], err)) return false;
                return true;
            }
            Work w{Work::Order::Step, rows[0].slot_id, rows[0].position, rows[0].token, false,
                   rows[0].want_greedy, rows[0].want_topk};
            if (!run(w, err)) return false;
            logits_out.assign(1u, {});
            greedy_out.assign(1u, -1);
            topk_out.assign(1u, sv::TopkRow{});
            if (rows[0].want_greedy && !reduce_row_argmax(argmax_1_, greedy_out[0], err)) return false;
            if (rows[0].want_topk && !reduce_row_topk(topk_1_, topk_out[0], err)) return false;
            return true;
        }
        if (!batch_step_ || rows.size() <= 1u) {
            next_pf_hint_rows_.clear();
            return sv::BatchStepper::step_batch_reduced(rows, padded_bucket, zero_overhead_sync,
                                                        logits_out, greedy_out, topk_out, err);
        }
        if (!any_row_masked(rows)) {
            Work w{Work::Order::StepBatch, 0u, 0, 0, false, false, false, &rows, padded_bucket, zero_overhead_sync};
            w.next_pf_rows = next_pf_hint_rows_.empty() ? nullptr : &next_pf_hint_rows_;
            const bool ok = run(w, err);
            next_pf_hint_rows_.clear();
            if (!ok) return false;
            if (!gather_batch_logits(rows, logits_out, err)) return false;
            if (!reduce_batch_argmax(rows, greedy_out, err)) return false;
            return reduce_batch_topk(rows, topk_out, err);
        }
        std::vector<sv::BatchRow> eff_rows = build_masked_eff_rows(rows);
        Work w{Work::Order::StepBatch, 0u, 0, 0, false, false, false, &eff_rows, padded_bucket, zero_overhead_sync};
        w.next_pf_rows = next_pf_hint_rows_.empty() ? nullptr : &next_pf_hint_rows_;
        const bool ok = run(w, err);
        next_pf_hint_rows_.clear();
        if (!ok) return false;
        if (!gather_batch_logits(rows, logits_out, err)) return false;
        apply_batch_logit_masks(rows, logits_out);
        if (!reduce_batch_argmax_masked(rows, greedy_out, err)) return false;
        return reduce_batch_topk_masked(rows, topk_out, err);
    }

    bool batch_step_enabled() const noexcept { return batch_step_; }
    void mark_warm() noexcept { warm_.store(true, std::memory_order_relaxed); }

    uint64_t free_hbm_bytes() const override { return free_hbm_; }

    // Config::mtp only: the tightest rank's ss::max_verify_depth (set before start returns), else 0.
    uint32_t max_verify_depth() const override {
        return verify_depth_ == std::numeric_limits<uint32_t>::max() ? 0u : verify_depth_;
    }

    bool rollback_slot(uint32_t slot_id, std::span<const int32_t> tail, uint64_t committed,
                       std::string& err) override {
        Work w{Work::Order::Rollback, slot_id, 0, 0, false};
        w.tail      = tail;
        w.committed = committed;
        return run(w, err);
    }

    bool rollback_slots_batch(std::span<const sv::RollbackReq> reqs, std::string& err) override {
        if (reqs.empty()) return true;
        if (reqs.size() == 1u) return rollback_slot(reqs[0].slot_id, reqs[0].tail, reqs[0].committed, err);
        Work w{Work::Order::RollbackBatch, 0u, 0, 0, false};
        w.rollback_reqs = reqs;
        return run(w, err);
    }

    bool compact_tree_kv(uint32_t slot_id, int32_t root_pos,
                         std::span<const sv::mtp::KvCompactMove> moves, std::string& err) override {
        if (moves.empty()) return true;
        Work w{Work::Order::CompactTreeKv, slot_id, root_pos, 0, false};
        w.compact_moves = moves;
        return run(w, err);
    }

    uint32_t kv_pages_short(uint32_t tokens) const override {
        return cfg_.kv_pages != nullptr ? cfg_.kv_pages->short_of(tokens) : 0u;
    }
    bool kv_reserve(uint32_t slot_id, uint32_t keep, uint32_t tokens, std::string& err) override {
        return cfg_.kv_pages == nullptr || cfg_.kv_pages->reserve(slot_id, keep, tokens, err);
    }
    void kv_release(uint32_t slot_id) override {
        if (cfg_.kv_pages != nullptr) cfg_.kv_pages->release(slot_id);
    }
    dw::kvhost::Store* kv_host() override { return host_.on() ? &host_ : nullptr; }
    bool kv_host_pump(std::string& err) override { return run(Work{Work::Order::HostIo, 0u, 0, 0, false}, err); }
    uint32_t kv_page(uint32_t slot_id, uint32_t p) const override {
        return static_cast<uint32_t>(cfg_.kv_pages->map(slot_id)[p]);
    }

    // Every slot on its slice's share of the shared pages (`on`) for the warm-up steps, which feed rows no request
    // reserved, or on none again.
    bool warm_kv_pages(bool on, std::string& err) {
        if (cfg_.kv_pages == nullptr) return true;
        const uint32_t share = std::min(cfg_.positions, cfg_.kv_pages->slice_pages() * dw::KvPages::kPageTokens);
        for (uint32_t slot = 0u; slot < cfg_.max_slots; ++slot) {
            if (!kv_reserve(slot, 0u, on ? share : 0u, err)) return false;
        }
        return true;
    }

    uint32_t max_prefix_truncate_room() const override {
        return prefix_truncate_room_ == std::numeric_limits<uint32_t>::max() ? 0u : prefix_truncate_room_;
    }

    bool resume_slot(uint32_t slot_id, std::span<const int32_t> tail, uint64_t committed,
                     bool clear_mtp, std::string& err) override {
        (void)clear_mtp;
        if (!rollback_slot(slot_id, tail, committed, err)) return false;
        if (slot_id < mtp_slots_.size()) {
            const int32_t cut = committed > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())
                                    ? std::numeric_limits<int32_t>::max()
                                    : static_cast<int32_t>(committed);
            mtp_slots_[slot_id].truncate_from(cut);
        }
        return true;
    }

    void stop() {
        {
            const std::lock_guard<std::mutex> lock(mu_);
            if (stopped_) return;
            stopped_ = true;
            gate_.post(Work{Work::Order::Quit, 0u, 0, 0, false}, /*reset_done=*/false);
        }
        for (std::thread& t : threads_) t.join();
    }

private:
    static bool open_card_with_retry(uint32_t i, ss::Rank& r, std::string& err) {
        constexpr uint32_t kMaxAttempts   = 3u;
        constexpr uint32_t kRetryDelaySec = 2u;
        for (uint32_t attempt = 0u; attempt < kMaxAttempts; ++attempt) {
            err.clear();
            if (ss::open_card(r, err)) return true;
            if (err.find("fd=-12") == std::string::npos || attempt + 1u == kMaxAttempts) return false;
            std::fprintf(stderr, "[WARN] rank %u: open_card failed with fd=-12 (attempt %u/%u), retrying in %us\n", i,
                         attempt + 1u, kMaxAttempts, kRetryDelaySec);
            r.card.shut();
            std::this_thread::sleep_for(std::chrono::seconds(kRetryDelaySec));
        }
        return false;
    }

    // Waits until every rank finishes open_card before any rank uploads weights (prevents page-cache DMA starvation).
    bool wait_open_barrier(uint32_t i, bool ok, std::string& err) {
        std::unique_lock<std::mutex> lock(open_mu_);
        if (!ok && !open_failed_) {
            open_failed_ = true;
            open_err_    = "rank " + std::to_string(i) + ": " + err;
        }
        ++open_done_;
        if (open_failed_ || open_done_ == cfg_.world) open_cv_.notify_all();
        open_cv_.wait(lock, [this] { return open_done_ == cfg_.world || open_failed_; });
        if (!open_failed_) return true;
        if (ok) err = "aborted after open_card failure (" + open_err_ + ")";
        return false;
    }

    static void log_rank0_sram(ss::Rank& r) {
        const std::optional<ge::SramWindow> win        = r.card.dev().query_sram_window();
        const uint64_t                      sram_bytes = (win.has_value() && win->valid()) ? win->bytes : 0u;
        const char*                         tile_env   = std::getenv("BANZ_DSV41_TILE_MIB");
        const char*                         tile_val   = (tile_env != nullptr && tile_env[0] != '\0') ? tile_env : "auto";
        std::fprintf(stderr, "[INFO] sram: %llu MiB, tile_mib=%s\n",
                     static_cast<unsigned long long>(sram_bytes / (1024ull * 1024ull)), tile_val);
    }

    void rank_loop(uint32_t i) {
        ss::Rank&   r = *ranks_[i];
        std::string err;
        bool        ok = open_card_with_retry(i, r, err);
        ok             = wait_open_barrier(i, ok, err);
        if (ok && i == 0u) log_rank0_sram(r);
        ok = ok && ss::setup(r, err) &&
             r.driver.enable_fast_path(dw::fast_path_from_env(banz::dsv41::cardtool::host_copy(r.card)), &err) &&
             (!batch_step_ || cfg_.max_slots <= 1u || ss::plan_buckets(r, cfg_.max_slots, err)) &&
             ss::kv_quant_oracle(r, err) && ss::map_host_frames(r, cfg_.host_kv_bytes / cfg_.world, err);
        if (ok && i == 0u && cfg_.mtp) r.tap_sink = tap_logger(r);
#if defined(BANZ_DEVICE_TIMELINE)
        if (ok && device_probe_enabled()) dump_device_symbols(r);
#endif
        note_free(r);
        if (ok) note_verify_depth(r);
        report(i, ok, err);
        uint64_t seen = 0u;
        Work     w;
        while (ok && wait_work(seen, w)) {
#if defined(BANZ_DECODE_TRACE)
            const bool     is_step_order = (w.order == Work::Order::Step || w.order == Work::Order::StepBatch);
            const bool     probe_on      = is_step_order && device_probe_enabled();
            const uint32_t trace_batch   = (w.order == Work::Order::StepBatch && w.rows != nullptr)
                                               ? static_cast<uint32_t>(std::min<size_t>(w.rows->size(), 64u))
                                               : 1u;
            BANZ_TRACE_STEP(1u, trace_batch, r.rank, probe_on && warm_.load(std::memory_order_relaxed));
#if defined(BANZ_DEVICE_TIMELINE)
            trace_step.module = r.card.dev().module_id();
            banz_trace::ProbeScope device_probe_scope(probe_on);
#endif
            BANZ_TRACE_SPAN(w.order == Work::Order::StepBatch ? "dsv41_step_batch" : "dsv41_step",
                            trace_batch, w.padded_bucket);
#endif
            ok = host_io(r, w, lanes_[i], err) &&
                 apply(r, w, shards_[i], batch_shards_[i], argmax_1_[i], batch_argmax_[i], topk_1_[i], batch_topk_[i],
                       mtp_shards_[i], mtp_topk_[i], err);
            report(i, ok, err);
        }
        r.card.shut();
    }

    // The host tier's copies ride on every order: finished ones are counted and more submitted with no wait, at most 2 MiB
    // in flight a direction. An order of their own moves 16 MiB and waits for it.
    bool host_io(ss::Rank& r, const Work& w, dw::kvhost::Lane& lane, std::string& err) {
        if (!host_.on()) return true;
        const bool alone = w.order == Work::Order::HostIo;
        ss::HostIo io{r};
        return lane.pump(io, host_.queues(), alone ? 16ull << 20u : 2ull << 20u, alone, err);
    }

    // Rank 0's DSpark tap sink: the collapsed hidden tap of the launch rows `fed` names (ascending; grouped into
    // contiguous row runs so mixed decode+prefill launches do not D2H unused middle prefill rows).
    ss::TapSink tap_logger(ss::Rank& r) {
        auto rows_buf = std::make_shared<std::vector<uint16_t>>();
        return [this, &card = r.card, &tap_wb = r.tap_wb, rows_buf](
                   const dw::RankDriver& d, uint64_t arena, const std::vector<ss::TapRow>& fed, std::string& err) {
            if (fed.empty()) return true;
            std::vector<uint16_t>& rows = *rows_buf;
            for (size_t i = 0u; i < fed.size();) {
                size_t j = i + 1u;
                while (j < fed.size() && fed[j].row <= fed[j - 1u].row + 1u) ++j;
                const uint32_t        first = fed[i].row;
                const uint32_t        last  = fed[j - 1u].row;
                if (last < first) return false;
                const uint32_t        n = last + 1u - first;
                if (!ss::read_hidden_tap_card(card, d, arena, first, n, rows, err, &tap_wb)) return false;
                const size_t width = rows.size() / n;
                for (size_t k = i; k < j; ++k) {
                    const ss::TapRow& t = fed[k];
                    MtpSlot* s = mtp_slot(t.slot);
                    if (s == nullptr || t.row < first || t.row - first >= n) continue;
                    s->taps.put(t.position, std::span<const uint16_t>(rows.data() + (t.row - first) * width, width));
                }
                i = j;
            }
            return true;
        };
    }

    static bool apply_one(ss::Rank& r, uint32_t slot, int32_t pos, int32_t token, bool want, bool want_greedy,
                          bool want_topk, std::vector<float>& shard, ss::RankArgmax* argmax_out,
                          ss::RankTopkRow* topk_out, std::string& err) {
        return ss::step_row(r, ss::BatchRow{slot, pos, token, want, want_greedy, want_topk}, shard, err, argmax_out,
                            topk_out);
    }

    static bool apply_mtp(ss::Rank& r, const Work& w, std::vector<float>& shard, ss::RankMtpTopK& topk_out,
                          std::string& err) {
        if (w.order == Work::Order::MtpCommit) return ss::mtp_commit(r, w.slot, w.position, w.count, w.tap, err);
        if (w.order == Work::Order::MtpCommitBatch) {
            if (w.commit_rows == nullptr) return (err = "DSpark batch commit missing rows", false);
            return ss::mtp_commit_batch(r, *w.commit_rows, err);
        }
        if (w.meta == nullptr || w.list == nullptr) return (err = "DSpark draft work missing its lists", false);
        if (w.order == Work::Order::MtpDraftBatchTopK) {
            if (w.draft_items == nullptr) return (err = "DSpark batch draft missing items", false);
            return dispatch_mtp_draft_batch_topk(r, *w.draft_items, *w.meta, *w.list, w.count, topk_out, err);
        }
        if (w.order == Work::Order::MtpDraftTopK) {
            return ss::mtp_draft_topk(r, w.slot, w.position, w.token, *w.meta, *w.list, w.count, topk_out, err);
        }
        return ss::mtp_draft(r, w.slot, w.position, w.token, *w.meta, *w.list, shard, err);
    }

    static bool apply(ss::Rank& r, const Work& w, std::vector<float>& shard,
                      std::vector<std::vector<float>>& batch_shards, ss::RankArgmax& argmax_1,
                      std::vector<ss::RankArgmax>& batch_argmax, ss::RankTopkRow& topk_1,
                      std::vector<ss::RankTopkRow>& batch_topk, std::vector<float>& mtp_shard,
                      ss::RankMtpTopK& mtp_topk, std::string& err) {
        if (w.order == Work::Order::HostIo) return true;  // host_io did it
        if (w.order == Work::Order::Reset) return ss::reset_slot(r, w.slot, err);
        if (w.order == Work::Order::Rollback) return ss::rollback_slot(r, w.slot, w.tail, w.committed, err);
        if (w.order == Work::Order::RollbackBatch) {
            for (const sv::RollbackReq& req : w.rollback_reqs) {
                if (!ss::rollback_slot(r, req.slot_id, req.tail, req.committed, err)) return false;
            }
            return true;
        }
        if (w.order == Work::Order::CompactTreeKv) {
            return dispatch_compact_tree_kv(r, w.slot, w.position, w.compact_moves, err);
        }
        if (w.order == Work::Order::MtpCommit || w.order == Work::Order::MtpCommitBatch ||
            w.order == Work::Order::MtpDraft || w.order == Work::Order::MtpDraftTopK ||
            w.order == Work::Order::MtpDraftBatchTopK) {
            return apply_mtp(r, w, mtp_shard, mtp_topk, err);
        }
        if (w.order == Work::Order::StepBatch) {
            if (w.rows == nullptr) return (err = "step_batch work missing rows", false);
            return dispatch_session_batch(
                r, *w.rows, w.padded_bucket, w.zero_overhead_sync, batch_shards, &batch_argmax, &batch_topk,
                [&r](const sv::BatchRow& row, std::vector<float>& out, std::string& row_err) {
                    return apply_one(r, row.slot_id, row.position, row.token, row.want_logits, false, false, out,
                                     nullptr, nullptr, row_err);
                },
                err, w.next_pf_rows);
        }
        return apply_one(r, w.slot, w.position, w.token, w.logits, w.greedy_only, w.topk_only, shard,
                         w.greedy_only ? &argmax_1 : nullptr, w.topk_only ? &topk_1 : nullptr, err);
    }

    bool reduce_row_argmax(const std::vector<ss::RankArgmax>& parts, int32_t& tok_out, std::string& err) const {
        size_t  vocab_off = 0u;
        float   best_val  = -std::numeric_limits<float>::infinity();
        int32_t best_id   = -1;
        bool    any_nan   = false;
        for (uint32_t rank = 0u; rank < cfg_.world; ++rank) {
            const ss::RankArgmax& p = parts[rank];
            if (p.any_nan) any_nan = true;
            if (p.best_local_id >= 0 && (best_id < 0 || p.best_val > best_val)) {
                best_val = p.best_val;
                best_id  = static_cast<int32_t>(vocab_off) + p.best_local_id;
            }
            vocab_off += p.shard_elems;
        }
        if (vocab_off != vocab_) {
            err = "argmax reduced " + std::to_string(vocab_off) + " logits, not the vocab " + std::to_string(vocab_);
            return false;
        }
        tok_out = any_nan ? -1 : best_id;
        return true;
    }

    bool reduce_batch_argmax(const std::vector<sv::BatchRow>& rows, std::vector<int32_t>& greedy_out,
                             std::string& err) const {
        greedy_out.assign(rows.size(), -1);
        std::vector<ss::RankArgmax> parts(cfg_.world);
        for (size_t row = 0u; row < rows.size(); ++row) {
            if (!rows[row].want_greedy) continue;
            for (uint32_t rank = 0u; rank < cfg_.world; ++rank) {
                if (row >= batch_argmax_[rank].size()) {
                    err = "rank " + std::to_string(rank) + " returned " +
                          std::to_string(batch_argmax_[rank].size()) + " batch argmax rows, expected " +
                          std::to_string(rows.size());
                    return false;
                }
                parts[rank] = batch_argmax_[rank][row];
            }
            if (!reduce_row_argmax(parts, greedy_out[row], err)) return false;
        }
        return true;
    }

    bool reduce_row_topk(const std::vector<ss::RankTopkRow>& parts, sv::TopkRow& out, std::string& err) const {
        out = sv::TopkRow{};
        size_t vocab_off = 0u;
        std::vector<ss::RankTopkCand> merged;
        merged.reserve(size_t(cfg_.world) * sv::kSampleTopK);
        const bool first_nan = (cfg_.world > 0u && parts[0].first_is_nan);
        for (uint32_t rank = 0u; rank < cfg_.world; ++rank) {
            const ss::RankTopkRow& p = parts[rank];
            for (uint32_t j = 0u; j < p.count; ++j) {
                merged.push_back(ss::RankTopkCand{p.cands[j].val, static_cast<int32_t>(vocab_off) + p.cands[j].id});
            }
            vocab_off += p.shard_elems;
        }
        if (vocab_off != vocab_) {
            err = "topk reduced " + std::to_string(vocab_off) + " logits, not the vocab " + std::to_string(vocab_);
            return false;
        }
        if (first_nan || merged.empty()) return true;
        const size_t keep = std::min<size_t>(merged.size(), sv::kSampleTopK);
        std::partial_sort(merged.begin(), merged.begin() + std::ptrdiff_t(keep), merged.end(),
                          [](const ss::RankTopkCand& a, const ss::RankTopkCand& b) noexcept {
                              return a.val > b.val || (a.val == b.val && a.id < b.id);
                          });
        if (!std::isfinite(merged[0].val)) return true;
        out.count = static_cast<uint32_t>(keep);
        for (size_t j = 0u; j < keep; ++j) {
            out.cands[j] = {banz_topk::f32_to_bf16_rne(merged[j].val), merged[j].id};
        }
        out.valid = true;
        return true;
    }

    bool reduce_batch_topk(const std::vector<sv::BatchRow>& rows, std::vector<sv::TopkRow>& topk_out,
                           std::string& err) const {
        topk_out.assign(rows.size(), sv::TopkRow{});
        std::vector<ss::RankTopkRow> parts(cfg_.world);
        for (size_t row = 0u; row < rows.size(); ++row) {
            if (!rows[row].want_topk) continue;
            for (uint32_t rank = 0u; rank < cfg_.world; ++rank) {
                if (row >= batch_topk_[rank].size()) {
                    err = "rank " + std::to_string(rank) + " returned " +
                          std::to_string(batch_topk_[rank].size()) + " batch topk rows, expected " +
                          std::to_string(rows.size());
                    return false;
                }
                parts[rank] = batch_topk_[rank][row];
            }
            if (!reduce_row_topk(parts, topk_out[row], err)) return false;
        }
        return true;
    }

    bool gather_batch_logits(const std::vector<sv::BatchRow>& rows, std::vector<std::vector<float>>& logits_out,
                             std::string& err) const {
        logits_out.resize(rows.size());
        for (size_t row = 0u; row < rows.size(); ++row) {
            std::vector<float>& dst = logits_out[row];
            dst.clear();
            if (!rows[row].want_logits) continue;
            if (dst.capacity() < vocab_) dst.reserve(vocab_);
            for (uint32_t rank = 0u; rank < cfg_.world; ++rank) {
                if (row >= batch_shards_[rank].size()) {
                    err = "rank " + std::to_string(rank) + " returned " +
                          std::to_string(batch_shards_[rank].size()) + " batch logit rows, expected " +
                          std::to_string(rows.size());
                    return false;
                }
                const std::vector<float>& s = batch_shards_[rank][row];
                dst.insert(dst.end(), s.begin(), s.end());
            }
            if (dst.size() != vocab_) {
                err = "batch row " + std::to_string(row) + " gathered " + std::to_string(dst.size()) +
                      " logits, not the vocab " + std::to_string(vocab_);
                return false;
            }
        }
        return true;
    }

    bool any_row_masked(const std::vector<sv::BatchRow>& rows) const noexcept {
        if (!slot_masks_.any_active()) return false;
        for (const sv::BatchRow& r : rows) {
            if ((r.want_logits || r.want_greedy || r.want_topk) &&
                slot_masks_.active_for(r.slot_id, vocab_) != nullptr) {
                return true;
            }
        }
        return false;
    }

    std::vector<sv::BatchRow> build_masked_eff_rows(const std::vector<sv::BatchRow>& rows) const {
        std::vector<sv::BatchRow> eff = rows;
        for (sv::BatchRow& r : eff) {
            if ((r.want_greedy || r.want_topk) && slot_masks_.active_for(r.slot_id, vocab_) != nullptr) {
                r.want_logits = true;
                r.want_greedy = false;
                r.want_topk   = false;
            }
        }
        return eff;
    }

    void apply_batch_logit_masks(const std::vector<sv::BatchRow>& rows,
                                 std::vector<std::vector<float>>& logits_out) const noexcept {
        for (size_t row = 0u; row < rows.size() && row < logits_out.size(); ++row) {
            if (!rows[row].want_logits || logits_out[row].empty()) continue;
            if (const gm::VocabBitmask* bm = slot_masks_.active_for(rows[row].slot_id, vocab_)) {
                gm::apply_vocab_bitmask_inplace(logits_out[row], bm, slot_masks_.in_thinking(rows[row].slot_id));
            }
        }
    }

    static void pack_masked_topk_row(const std::array<gm::MaskedCand, gm::kTopkMax>& cands,
                                     uint32_t count,
                                     sv::TopkRow& out) noexcept {
        out = sv::TopkRow{};
        const uint32_t keep = std::min<uint32_t>(count, sv::kSampleTopK);
        out.count = keep;
        for (uint32_t j = 0u; j < keep; ++j) {
            out.cands[j] = {banz_topk::f32_to_bf16_rne(cands[j].val), cands[j].id};
        }
        out.valid = (keep > 0u);
    }

    bool fill_masked_topk_row_shards(const gm::VocabBitmask* bm, bool in_think, sv::TopkRow& out,
                                     std::string& err) const {
        std::array<gm::MaskedCand, gm::kTopkMax> cands{};
        uint32_t count = 0u;
        if (!gm::masked_topk64_shards(shards_, bm, cands, count, vocab_, err, in_think)) return false;
        pack_masked_topk_row(cands, count, out);
        return true;
    }

    bool reduce_batch_argmax_masked(const std::vector<sv::BatchRow>& rows, std::vector<int32_t>& greedy_out,
                                    std::string& err) const {
        greedy_out.assign(rows.size(), -1);
        std::vector<ss::RankArgmax> parts(cfg_.world);
        for (size_t row = 0u; row < rows.size(); ++row) {
            if (!rows[row].want_greedy) continue;
            if (const gm::VocabBitmask* bm = slot_masks_.active_for(rows[row].slot_id, vocab_)) {
                if (!gm::masked_argmax_batch_row(batch_shards_, row, bm, greedy_out[row], vocab_, err,
                                                 slot_masks_.in_thinking(rows[row].slot_id))) {
                    return false;
                }
                continue;
            }
            for (uint32_t rank = 0u; rank < cfg_.world; ++rank) {
                if (row >= batch_argmax_[rank].size()) {
                    err = "rank " + std::to_string(rank) + " returned " +
                          std::to_string(batch_argmax_[rank].size()) + " batch argmax rows, expected " +
                          std::to_string(rows.size());
                    return false;
                }
                parts[rank] = batch_argmax_[rank][row];
            }
            if (!reduce_row_argmax(parts, greedy_out[row], err)) return false;
        }
        return true;
    }

    bool reduce_batch_topk_masked(const std::vector<sv::BatchRow>& rows, std::vector<sv::TopkRow>& topk_out,
                                  std::string& err) const {
        topk_out.assign(rows.size(), sv::TopkRow{});
        std::vector<ss::RankTopkRow> parts(cfg_.world);
        for (size_t row = 0u; row < rows.size(); ++row) {
            if (!rows[row].want_topk) continue;
            if (const gm::VocabBitmask* bm = slot_masks_.active_for(rows[row].slot_id, vocab_)) {
                std::array<gm::MaskedCand, gm::kTopkMax> cands{};
                uint32_t count = 0u;
                if (!gm::masked_topk64_batch_row(batch_shards_, row, bm, cands, count, vocab_, err,
                                                 slot_masks_.in_thinking(rows[row].slot_id))) {
                    return false;
                }
                pack_masked_topk_row(cands, count, topk_out[row]);
                continue;
            }
            for (uint32_t rank = 0u; rank < cfg_.world; ++rank) {
                if (row >= batch_topk_[rank].size()) {
                    err = "rank " + std::to_string(rank) + " returned " +
                          std::to_string(batch_topk_[rank].size()) + " batch topk rows, expected " +
                          std::to_string(rows.size());
                    return false;
                }
                parts[rank] = batch_topk_[rank][row];
            }
            if (!reduce_row_topk(parts, topk_out[row], err)) return false;
        }
        return true;
    }

    void note_verify_depth(const ss::Rank& r) {
        const uint32_t depth = cfg_.mtp ? ss::max_verify_depth(r) : 0u;
        const ss::ChunkLimits lim = ss::chunk_limits(r.views, r.chunk, r.max_bucket);
        const uint32_t min_room   = std::min(lim.ring_room, lim.tail_room);
        const uint32_t raw_room   = min_room > 0u ? (min_room - 1u) : 0u;
        const uint32_t troom      = raw_room > 16u ? (raw_room - 16u) : 0u;
        const std::lock_guard<std::mutex> lock(mu_);
        verify_depth_         = std::min(verify_depth_, depth);
        prefix_truncate_room_ = std::min(prefix_truncate_room_, troom);
    }

    void note_free(ss::Rank& r) {
        uint64_t held = 0u;
        for (const ge::HbmAlloc& a : r.card.held()) held += a.bytes;
        const uint64_t free = held < ge::kGaudi2UsableHbmBytes ? ge::kGaudi2UsableHbmBytes - held : 0u;
        const std::lock_guard<std::mutex> lock(mu_);
        free_hbm_ = std::min(free_hbm_, free);
    }

    // The fan-out barrier (dw::FanoutBarrier): a rank spins BANZ_DSV41_FANOUT_SPIN_US for the next order before it
    // parks, and the leader does the same for the reports, so back-to-back orders skip the cold condvar wake.
    bool wait_work(uint64_t& seen, Work& w) {
        std::unique_lock<std::mutex> lock(mu_);
        gate_.wait_work(lock, seen, w);
        return w.order != Work::Order::Quit;
    }

    void report(uint32_t i, bool ok, const std::string& err) {
        const std::lock_guard<std::mutex> lock(mu_);
        if (!ok && !failed_) {
            failed_ = true;
            err_    = "rank " + std::to_string(i) + ": " + err;
            reduce_.abort();
        }
        gate_.report_done();
    }

    bool run(const Work& w, std::string& err) {
        std::unique_lock<std::mutex> lock(mu_);
        if (failed_ || stopped_) return (err = failed_ ? err_ : std::string("the crew stopped"), false);
        gate_.post(w);
        gate_.wait_all_done(lock);
        if (!failed_ && host_.on()) host_.retire({ranks_done(dw::kvhost::kSpill), ranks_done(dw::kvhost::kRestore)});
        return !failed_ || (err = err_, false);
    }

    // Host tier jobs of `d` every rank has finished.
    uint64_t ranks_done(dw::kvhost::Dir d) const {
        uint64_t done = std::numeric_limits<uint64_t>::max();
        for (const dw::kvhost::Lane& lane : lanes_) done = std::min(done, lane.done(d));
        return done;
    }

    const ss::Config&                                   cfg_;
    size_t                                              vocab_;
    bool                                                batch_step_ = false;
    banz::RankOrderReduce                               reduce_;
    std::vector<std::vector<float>>                     shards_;
    std::vector<std::vector<std::vector<float>>>        batch_shards_;
    std::vector<ss::RankArgmax>                         argmax_1_;
    std::vector<std::vector<ss::RankArgmax>>            batch_argmax_;
    std::vector<ss::RankTopkRow>                        topk_1_;
    std::vector<std::vector<ss::RankTopkRow>>           batch_topk_;
    std::vector<std::vector<float>>                     mtp_shards_;  // DSpark: each rank's draft logits shard
    std::vector<ss::RankMtpTopK>                        mtp_topk_;    // DSpark: each rank's parallel top-k draft cands
    std::vector<MtpSlot>                                mtp_slots_;   // DSpark: a chat slot's tap rows and rings
    gm::SlotMaskTable                                   slot_masks_;  // Per-slot guided JSON vocab bitmasks
    dw::kvhost::Store                                   host_;   // BANZ_DSV41_HOST_KV_GIB; the loop thread's
    std::vector<dw::kvhost::Lane> lanes_ = std::vector<dw::kvhost::Lane>(cfg_.world);  // each its rank thread's
    std::vector<std::unique_ptr<ss::Rank>> ranks_;
    std::vector<std::thread>               threads_;
    std::mutex                             open_mu_;
    std::condition_variable                open_cv_;
    uint32_t                               open_done_   = 0u;
    bool                                   open_failed_ = false;
    std::string                            open_err_;
    std::mutex                             mu_;
    dw::FanoutBarrier<Work>                gate_;  // orders out, reports back; guarded by mu_
    bool                                   failed_   = false;
    bool                                   stopped_  = false;
    std::atomic<bool>                      warm_{false};
    uint64_t                               free_hbm_ = ge::kGaudi2UsableHbmBytes;
    uint32_t                               verify_depth_         = std::numeric_limits<uint32_t>::max();
    uint32_t                               prefix_truncate_room_ = std::numeric_limits<uint32_t>::max();
    std::vector<sv::BatchRow>              next_pf_hint_rows_;
    std::string                            err_;
};

// Copies stdout for JSONL frames, then redirects stdout to line-buffered stderr.
std::FILE* protocol_channel() {
    std::fflush(stdout);
    const int fd = ::dup(STDOUT_FILENO);
    if (fd < 0 || ::dup2(STDERR_FILENO, STDOUT_FILENO) < 0) return nullptr;
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    return ::fdopen(fd, "w");
}

int refuse(sv::Wire& wire, const std::string& err) {
    std::fprintf(stderr, "[FAIL] %s\n", err.c_str());
    wire.put(p3::format_error_jsonl(0u, err));
    return 2;
}

struct EngramResidencyRuntime {
    std::unique_ptr<banz::engram::HostTableResidency> residency;
    std::unique_ptr<banz::engram::ResidencyWatchdog>  watchdog;

    ~EngramResidencyRuntime() { reset(); }

    void reset() noexcept {
        if (watchdog) {
            watchdog->stop();
            watchdog.reset();
        }
        if (residency) {
            residency->close();
            residency.reset();
        }
    }
};

banz::dsv41::vision_cpu::Dsv41VisionTower g_vision_tower;

bool prepare(const Flags& f, dw::EngramHost& engram, EngramResidencyRuntime& engram_res, ss::Config& cfg,
             size_t& vocab, std::string& err) {
    ge::ModelGraphSpec spec{};
    if (!ge::ModelGraphSpec::load_file(f.spec, spec, &err)) return false;
    vocab                 = spec.vocab_size;
    const bool indexer_on = f.indexer != 0u || (!f.indexer_explicit && has_indexer_elfs(f.elfs));
    const uint32_t pos    = sc::resolve_max_positions(f.kv_tokens, indexer_on, f.max_positions);
    if (pos < 2u) return (err = "--kv-tokens " + std::to_string(f.kv_tokens) + " leaves no room", false);
    if (!engram.open(f.tables, &err, f.table)) return (err = "engram host table: " + err, false);

    bool skip_cold_warm = false;
    std::string res_warn;
    const banz::engram::ResidencyConfig res_cfg = banz::engram::config_from_env(nullptr, &res_warn);
    if (!res_warn.empty()) {
        std::fprintf(stderr, "[WARN] engram residency: %s\n", res_warn.c_str());
    }
    if (res_cfg.mode != banz::engram::ResidencyMode::Off) {
        std::vector<std::string> res_paths;
        if (!f.table.empty()) res_paths.push_back(f.table);
        if (!f.tables.empty() && f.tables != f.table) res_paths.push_back(f.tables);
        engram_res.reset();
        engram_res.residency = std::make_unique<banz::engram::HostTableResidency>(res_cfg);
        banz::engram::AttachReport rep{};
        std::string res_err;
        if (!res_paths.empty() && engram_res.residency->open_files(res_paths, &res_err) &&
            engram_res.residency->apply_policy(rep, &res_err)) {
            if (rep.keeper_attached) {
                skip_cold_warm = true;
                std::fprintf(stderr,
                             "[INFO] engram residency: attached to running keeper pid=%lld (resident=%.1f%%, "
                             "total=%.2f GiB); skipping cold engram.warm\n",
                             static_cast<long long>(rep.keeper_pid), rep.resident_pct,
                             double(rep.total_bytes) / double(banz::engram::kGiB));
            } else {
                const bool fully_resident =
                    (rep.total_bytes > 0ull) &&
                    ((rep.prewarmed_bytes >= rep.total_bytes) ||
                     (rep.locked_bytes >= rep.total_bytes && !rep.budget_capped));
                skip_cold_warm = fully_resident;
                std::fprintf(stderr,
                             "[INFO] engram residency: mode=%s locked=%.2f GiB prewarmed=%.2f GiB "
                             "resident=%.1f%% capped=%d%s%s\n",
                             banz::engram::mode_name(rep.effective_mode),
                             double(rep.locked_bytes) / double(banz::engram::kGiB),
                             double(rep.prewarmed_bytes) / double(banz::engram::kGiB), rep.resident_pct,
                             rep.budget_capped ? 1 : 0, rep.note.empty() ? "" : " - ", rep.note.c_str());
            }
            if (res_cfg.watchdog_secs > 0u) {
                engram_res.watchdog =
                    std::make_unique<banz::engram::ResidencyWatchdog>(*engram_res.residency, rep.keeper_attached);
                (void)engram_res.watchdog->start_seconds(res_cfg.watchdog_secs);
            }
        } else {
            std::fprintf(stderr, "[WARN] engram residency: %s; falling back to engram.warm\n",
                         res_err.empty() ? "init failed" : res_err.c_str());
            engram_res.reset();
        }
    }
    if (!skip_cold_warm) {
        std::fprintf(stderr, "[INFO] engram warm start (%s)\n", f.table.c_str());
        if (!engram.warm(8u, &err)) return (err = "engram warm: " + err, false);
        std::fprintf(stderr, "[INFO] engram warm done\n");
    }
    if (!f.vision.empty()) {
        namespace vc = banz::dsv41::vision_cpu;
        if (vc::enabled()) {
            if (!g_vision_tower.init(f.vision, &err)) return (err = "vision: " + err, false);
            std::fprintf(stderr, "[INFO] dsv41 vision_cpu: ready (%s, 0 MiB HBM)\n", f.vision.c_str());
        } else {
            std::fprintf(stderr, "[INFO] --vision-dir %s read; set BANZ_DSV41_VISION=1 to enable CPU vision tower\n",
                         f.vision.c_str());
        }
    }
    cfg = ss::Config{f.spec, f.pack, f.elfs, f.tp, spec.num_hidden_layers, 0u, pos, true, &engram, indexer_on,
                     sc::clamp_slots(f.max_seqs)};
    return true;
}

void print_stats(const char* when, const sv::SpecDecoder* spec = nullptr) {
    std::fprintf(stderr, "[STATS] %s fallback_count=%llu\n", when,
                 static_cast<unsigned long long>(banz::fallback_count()));
    if (spec != nullptr) std::fprintf(stderr, "%s\n", sv::format_mtp_stats(spec->stats()).c_str());
}

// BANZ_DSV41_NEXTN: off (unset, empty, 0 or off) leaves the config as it was; on (1 to 5 or auto) checks every rank
// file's DSpark tensors against mtp::MtpGraphPlan before any card opens and sets Config::mtp. Anything else is refused.
bool parse_nextn(const Flags& f, ss::Config& cfg, sv::mtp::MtpConfig& out, std::string& err) {
    bool ok = true;
    out     = sv::mtp::parse_mtp_config_from_env(&ok);
    if (!ok) {
        const char* raw = std::getenv(sv::mtp::kEnvNextN.data());
        return (err = std::string("BANZ_DSV41_NEXTN=") + (raw == nullptr ? "" : raw) +
                      " is neither 0, off, auto nor a draft depth of 1 to 5",
                false);
    }
    if (out.mode == sv::mtp::MtpMode::Off) return true;
    size_t matched = 0u;
    if (!dw::validate_mtp_pack(f.pack, f.tp, matched, &err)) return (err = "BANZ_DSV41_NEXTN: " + err, false);
    std::fprintf(stderr,
                 "[INFO] BANZ_DSV41_NEXTN: DSpark plan of 3 stages matches %zu tensors over %u rank files"
                 " (tree=%d split_p=%.2f tree_max_rows=%u conf_gate=%d conf_min_p=%.2f)\n",
                 matched, f.tp, out.tree_enabled ? 1 : 0, out.tree_split_p, out.tree_max_rows,
                 out.conf_gate ? 1 : 0, out.conf_min_p);
    cfg.mtp = true;
    return true;
}

// The DSpark Markov head (BANZ_DSV41_NEXTN above 0), read on the host from rank 0's file before any card opens; a
// missing or misshaped head fails closed here. Off: nothing is read.
bool load_drafter(const Flags& f, const ss::Config& cfg, dw::MarkovTables& out, std::string& err) {
    out = dw::MarkovTables{};
    if (!cfg.mtp) return true;
    if (!dw::load_markov_tables(f.pack + "/rank0.bnzw", out, &err)) return (err = "BANZ_DSV41_NEXTN: " + err, false);
    std::fprintf(stderr, "[INFO] BANZ_DSV41_NEXTN: DSpark Markov head on the host, two FP32 tables of %u x %u\n",
                 out.vocab, out.rank);
    return true;
}

// The on-card DSpark drafter: its three stages run as the commit and draft graphs on every rank (ss::mtp_commit,
// ss::mtp_draft) while the host keeps each slot's tap rows and rings (MtpSlot) and walks the Markov head.
//   draft:  the window's logged tap rows not committed yet are committed first (flush), then the draft block (the
//           anchor and the noise ids) runs over the window's committed ring rows and every draft row, and the greedy
//           Markov walk picks up to `depth` drafts over the top kWalkCandidates of each draft row's logits.
//   commit: the verify's rejected draft rows taken back on the host ring (mtp::compute_kv_rollback_plan: a length
//           cut, no card write), then the kept rows' tap committed.
// Slots draft one at a time (a draft launch holds one slot's block), so any batch of decode slots drafts. A block
// that would pass the KV room (`positions`: its rows rope and write positions p to p + 4) drafts nothing.
class CardDrafter final : public sv::DraftSource {
public:
    static constexpr uint32_t kWalkCandidates = 64u;

    CardDrafter(Crew& crew, sv::mtp::MtpConfig cfg, dw::MarkovTables tables, uint32_t positions)
        : crew_(crew), cfg_(cfg), tables_(std::move(tables)), positions_(positions),
          prof_mtp_(parse_prof_mtp()), max_slots_per_launch_(resolve_max_slots_per_launch()) {}

    ~CardDrafter() override {
        if (prof_mtp_ && (prof_draft_calls_ > 0u || prof_commit_calls_ > 0u)) {
            std::fprintf(stderr,
                         "[PROF_MTP] summary draft_calls=%llu draft_launches=%llu draft_ms=%.3f "
                         "(flush_ms=%.3f walk_ms=%.3f) commit_calls=%llu commit_launches=%llu "
                         "commit_rows=%llu commit_ms=%.3f\n",
                         static_cast<unsigned long long>(prof_draft_calls_),
                         static_cast<unsigned long long>(prof_draft_launches_), prof_draft_ms_,
                         prof_draft_flush_ms_, prof_draft_walk_ms_,
                         static_cast<unsigned long long>(prof_commit_calls_),
                         static_cast<unsigned long long>(prof_commit_launches_),
                         static_cast<unsigned long long>(prof_commit_rows_), prof_commit_ms_);
        }
    }

    // Host refusals (a slot without DSpark state, a list or logits off shape) draft nothing and warn once: the verify
    // runs the anchor alone, exact as ever. A failed launch returns false: the crew then refuses every later step, as
    // for any failed backbone step (the card's state is unknown).
    bool draft(uint32_t slot, int32_t p, int32_t anchor, uint32_t depth, std::vector<int32_t>& out,
               std::string& err) override {
        out.clear();
        MtpSlot* s = crew_.mtp_slot(slot);
        if (s == nullptr) return skip("slot " + std::to_string(slot) + " has no DSpark state");
        if (p < 0 || uint64_t(p) + ss::kMtpDraftRows > positions_) return true;
        const auto  t0 = prof_mtp_ ? Clock::now() : Clock::time_point{};
        std::string why;
        size_t      flush_rows = 0u, flush_launches = 0u;
        if (!flush(slot, *s, p, err, &flush_rows, &flush_launches)) return false;
        const auto t_after_flush = prof_mtp_ ? Clock::now() : Clock::time_point{};
        if (!s->ring.draft_lists(p, ss::kMtpDraftRows, ss::kMtpListWidth, draft_meta_buf_, draft_list_buf_, &why)) {
            return skip(why);
        }
        if (!crew_.mtp_draft_topk_inplace(slot, p, anchor, draft_meta_buf_, draft_list_buf_, kWalkCandidates, err)) {
            return false;
        }
        const auto t_after_draft = prof_mtp_ ? Clock::now() : Clock::time_point{};
        s->ring.drafted(p, ss::kMtpDraftRows);
        if (!ss::mtp_walk_topk(cfg_, tables_.pairs(), crew_.mtp_topk_ref(), crew_.vocab(), anchor, depth,
                               kWalkCandidates, out, why)) {
            return skip(why);
        }
        trim_after_eos(out);
        if (prof_mtp_) {
            const auto   t_end    = Clock::now();
            const double flush_ms = elapsed_ms(t0, t_after_flush);
            const double draft_ms = elapsed_ms(t_after_flush, t_after_draft);
            const double walk_ms  = elapsed_ms(t_after_draft, t_end);
            const double total_ms = elapsed_ms(t0, t_end);
            prof_draft_calls_ += 1u;
            prof_draft_launches_ += 1u;
            prof_draft_ms_ += draft_ms;
            prof_draft_flush_ms_ += flush_ms;
            prof_draft_walk_ms_ += walk_ms;
            std::fprintf(stderr,
                         "[PROF_MTP] draft slots=1 rows=%u flush_rows=%zu flush_ms=%.3f draft_ms=%.3f "
                         "walk_ms=%.3f total_ms=%.3f\n",
                         ss::kMtpDraftRows, flush_rows, flush_ms, draft_ms, walk_ms, total_ms);
        }
        return true;
    }

    // Lazy/coalesced commit: cuts rejected draft rows on the host ring and truncates rejected tap rows;
    // defers the actual on-card MtpCommit launch to the next neural draft()'s flush() so suffix hits,
    // depth=0 steps, prefill-gated steps, and finishing slots incur zero wasted MtpCommit launches.
    bool commit(uint32_t slot, int32_t p, uint32_t kept, std::string& err) override {
        (void)err;
        MtpSlot* s = crew_.mtp_slot(slot);
        if (s == nullptr || kept == 0u || p < 0) return skip("a commit of " + std::to_string(kept) + " rows");
        const auto t0 = prof_mtp_ ? Clock::now() : Clock::time_point{};
        const dw::mtp::KvRollbackPlan cut = dw::mtp::compute_kv_rollback_plan(
            uint32_t(p), std::min(kept, ss::kMtpDraftRows), ss::kMtpDraftRows, s->ring.window(), s->ring.ring());
        if (!cut.valid) return skip(cut.error);
        s->ring.taken_back(cut);
        s->taps.truncate_from(p + int32_t(kept));
        if (prof_mtp_) {
            const double ms = elapsed_ms(t0, Clock::now());
            prof_commit_calls_ += 1u;
            prof_commit_ms_ += ms;
            std::fprintf(stderr, "[PROF_MTP] commit slots=1 kept=%u deferred=1 commit_ms=%.3f\n", kept, ms);
        }
        return true;
    }

    // Batched multi-slot draft: flushes uncommitted tap rows across all slots in ONE commit batch, then runs
    // up to `max_slots_per_launch_` slots per batched draft launch and extracts greedy or sampled Markov walks.
    bool draft_batch(const std::vector<sv::DraftReq>& reqs, std::vector<sv::DraftOut>& outs,
                     std::string& err) override {
        outs.assign(reqs.size(), sv::DraftOut{});
        if (reqs.empty()) return true;
        const auto t0 = prof_mtp_ ? Clock::now() : Clock::time_point{};
        batch_to_flush_.clear();
        batch_ready_.clear();
        batch_to_flush_.reserve(reqs.size());
        batch_ready_.reserve(reqs.size());
        for (size_t i = 0u; i < reqs.size(); ++i) {
            const sv::DraftReq& r = reqs[i];
            if (r.depth == 0u) continue;
            MtpSlot* s = crew_.mtp_slot(r.slot);
            if (s == nullptr) { skip("slot " + std::to_string(r.slot) + " has no DSpark state"); continue; }
            if (r.p < 0 || uint64_t(r.p) + ss::kMtpDraftRows > positions_) continue;
            batch_to_flush_.push_back({r.slot, r.p});
            batch_ready_.push_back(i);
        }
        if (batch_ready_.empty()) return true;
        size_t flush_rows = 0u, flush_launches = 0u;
        if (!flush_batch(batch_to_flush_, err, &flush_rows, &flush_launches)) return false;
        const auto t_after_flush = prof_mtp_ ? Clock::now() : Clock::time_point{};

        // Fast single-slot path: reuse the 5-row draft plan directly with zero padding.
        if (batch_ready_.size() == 1u) {
            const size_t        idx = batch_ready_[0];
            const sv::DraftReq& r   = reqs[idx];
            MtpSlot*            s   = crew_.mtp_slot(r.slot);
            std::string         why;
            if (!s->ring.draft_lists(r.p, ss::kMtpDraftRows, ss::kMtpListWidth, draft_meta_buf_, draft_list_buf_,
                                     &why)) {
                return skip(why);
            }
            if (!crew_.mtp_draft_topk_inplace(r.slot, r.p, r.anchor, draft_meta_buf_, draft_list_buf_, kWalkCandidates,
                                              err)) {
                return false;
            }
            const auto t_after_draft = prof_mtp_ ? Clock::now() : Clock::time_point{};
            s->ring.drafted(r.p, ss::kMtpDraftRows);
            set_slot_last_draft_rows(r.slot, ss::kMtpDraftRows);
            if (r.allow_tree && cfg_.tree_enabled && r.max_tree_drafts >= 2u) {
                const uint32_t steps = std::min(r.max_depth > 0u ? r.max_depth : r.depth, ss::kMtpDraftRows);
                thread_local std::vector<int32_t> t_ids;
                thread_local std::vector<float>   t_unary;
                if (!merge_mtp_topk_rows(crew_.mtp_topk_ref(), 0u, steps, crew_.vocab(), kWalkCandidates,
                                         t_ids, t_unary, why)) {
                    return skip(why);
                }
                sv::mtp::DraftTree tree = sv::mtp::build_draft_tree_candidates(
                    cfg_, tables_.pairs(), t_ids.data(), t_unary.data(), kWalkCandidates, steps, r.anchor,
                    r.max_tree_drafts, r.max_depth > 0u ? r.max_depth : r.depth, r.shape, r.key, r.base_pos,
                    sv::kEosId);
                if (tree.branched()) {
                    const uint32_t nn = tree.num_nodes();
                    outs[idx].tokens.reserve(nn > 0u ? nn - 1u : 0u);
                    for (uint32_t j = 1u; j < nn; ++j) outs[idx].tokens.push_back(tree.nodes[j].token);
                    outs[idx].tree = std::move(tree);
                } else {
                    const uint32_t nn = tree.num_nodes();
                    for (uint32_t j = 1u; j < nn; ++j) {
                        outs[idx].tokens.push_back(tree.nodes[j].token);
                        if (j < tree.q_rows.size()) outs[idx].q_rows.push_back(std::move(tree.q_rows[j]));
                    }
                    trim_after_eos(outs[idx].tokens, &outs[idx].q_rows);
                }
            } else {
                sv::mtp::MtpConfig walk_cfg = cfg_;
                walk_cfg.conf_gate          = false;
                sv::mtp::MarkovWalkResult wres;
                if (!walk_topk_slice_flex(walk_cfg, crew_.mtp_topk_ref(), 0u, r.depth, r.anchor, r.shape, r.key,
                                          r.base_pos, wres, why)) {
                    return skip(why);
                }
                trim_after_eos(wres.tokens, &wres.q_rows, &wres.cum_probs);
                outs[idx].tokens    = std::move(wres.tokens);
                outs[idx].q_rows    = std::move(wres.q_rows);
                outs[idx].cum_probs = std::move(wres.cum_probs);
            }
            if (prof_mtp_) {
                const auto   t_end    = Clock::now();
                const double flush_ms = elapsed_ms(t0, t_after_flush);
                const double draft_ms = elapsed_ms(t_after_flush, t_after_draft);
                const double walk_ms  = elapsed_ms(t_after_draft, t_end);
                const double total_ms = elapsed_ms(t0, t_end);
                prof_draft_calls_ += 1u;
                prof_draft_launches_ += 1u;
                prof_draft_ms_ += draft_ms;
                prof_draft_flush_ms_ += flush_ms;
                prof_draft_walk_ms_ += walk_ms;
                std::fprintf(stderr,
                             "[PROF_MTP] draft_batch slots=1 rows=%u launches=1 flush_rows=%zu "
                             "flush_ms=%.3f draft_ms=%.3f walk_ms=%.3f total_ms=%.3f\n",
                             ss::kMtpDraftRows, flush_rows, flush_ms, draft_ms, walk_ms, total_ms);
            }
            return true;
        }

        constexpr bool kPackedBatch = kHasSessionPackedMtpDraft<ss::Rank>;
        const size_t max_slots_per_launch = max_slots_per_launch_;
        const size_t max_rows_per_launch  = ss::kMtpDraftBatchRows.back();
        size_t       launches             = 0u;
        size_t       total_rows           = 0u;
        double       draft_exec_ms        = 0.0;
        double       walk_exec_ms         = 0.0;
        for (size_t off = 0u; off < batch_ready_.size();) {
            batch_items_.clear();
            batch_chunk_idx_.clear();
            batch_row_offs_.clear();
            batch_item_rows_.clear();
            batch_meta_all_.clear();
            batch_list_all_.clear();
            size_t chunk_rows = 0u;
            size_t j          = off;
            for (; j < batch_ready_.size() && batch_items_.size() < max_slots_per_launch; ++j) {
                const size_t        idx       = batch_ready_[j];
                const sv::DraftReq& r         = reqs[idx];
                const uint32_t      cap_d     = std::clamp(r.draft_cap > 0u ? r.draft_cap : r.depth, 1u, ss::kMtpDraftRows);
                const uint32_t      item_rows = kPackedBatch ? cap_d : ss::kMtpDraftRows;
                if (!batch_items_.empty() && chunk_rows + item_rows > max_rows_per_launch) break;
                MtpSlot*    s = crew_.mtp_slot(r.slot);
                std::string why;
                batch_meta_one_.clear();
                batch_list_one_.clear();
                if (!s->ring.draft_lists(r.p, item_rows, ss::kMtpListWidth, batch_meta_one_, batch_list_one_, &why)) {
                    skip(why);
                    continue;
                }
                batch_items_.push_back(ss::MtpDraftItem{r.slot, r.p, r.anchor, cap_d});
                batch_chunk_idx_.push_back(idx);
                batch_row_offs_.push_back(static_cast<uint32_t>(chunk_rows));
                batch_item_rows_.push_back(item_rows);
                chunk_rows += item_rows;
                batch_meta_all_.insert(batch_meta_all_.end(), batch_meta_one_.begin(), batch_meta_one_.end());
                batch_list_all_.insert(batch_list_all_.end(), batch_list_one_.begin(), batch_list_one_.end());
            }
            off = (j > off) ? j : (off + 1u);
            if (batch_items_.empty()) continue;
            sv::mtp::MtpConfig walk_cfg = cfg_;
            walk_cfg.conf_gate          = false; // SpecDecoder::propose_batch applies cross-slot redistribution
            if (batch_items_.size() == 1u && !kPackedBatch) {
                const size_t        idx = batch_chunk_idx_[0];
                const sv::DraftReq& r   = reqs[idx];
                MtpSlot*            s   = crew_.mtp_slot(r.slot);
                const auto          td0 = prof_mtp_ ? Clock::now() : Clock::time_point{};
                if (!crew_.mtp_draft_topk_inplace(r.slot, r.p, r.anchor, batch_meta_all_, batch_list_all_,
                                                  kWalkCandidates, err)) {
                    return false;
                }
                const auto td1 = prof_mtp_ ? Clock::now() : Clock::time_point{};
                ++launches;
                total_rows += ss::kMtpDraftRows;
                s->ring.drafted(r.p, ss::kMtpDraftRows);
                set_slot_last_draft_rows(r.slot, ss::kMtpDraftRows);
                sv::mtp::MarkovWalkResult wres;
                std::string               why;
                if (!walk_topk_slice_flex(walk_cfg, crew_.mtp_topk_ref(), 0u, batch_items_[0].depth, r.anchor,
                                          r.shape, r.key, r.base_pos, wres, why)) {
                    skip(why);
                    if (prof_mtp_) {
                        draft_exec_ms += elapsed_ms(td0, td1);
                        walk_exec_ms  += elapsed_ms(td1, Clock::now());
                    }
                    continue;
                }
                trim_after_eos(wres.tokens, &wres.q_rows, &wres.cum_probs);
                outs[idx].tokens    = std::move(wres.tokens);
                outs[idx].q_rows    = std::move(wres.q_rows);
                outs[idx].cum_probs = std::move(wres.cum_probs);
                if (prof_mtp_) {
                    draft_exec_ms += elapsed_ms(td0, td1);
                    walk_exec_ms  += elapsed_ms(td1, Clock::now());
                }
                continue;
            }
            const auto td0 = prof_mtp_ ? Clock::now() : Clock::time_point{};
            if (!crew_.mtp_draft_batch_topk_inplace(batch_items_, batch_meta_all_, batch_list_all_, kWalkCandidates,
                                                    err)) {
                return false;
            }
            const auto td1 = prof_mtp_ ? Clock::now() : Clock::time_point{};
            ++launches;
            total_rows += chunk_rows;
            for (size_t k = 0u; k < batch_items_.size(); ++k) {
                const sv::DraftReq& r = reqs[batch_chunk_idx_[k]];
                MtpSlot*            s = crew_.mtp_slot(r.slot);
                s->ring.drafted(r.p, batch_item_rows_[k]);
                set_slot_last_draft_rows(r.slot, batch_item_rows_[k]);
            }
            if (batch_items_.size() >= 4u) {
                if (!walk_pool_) walk_pool_ = std::make_unique<WalkPool>(8u);
                std::vector<std::string> whys(batch_items_.size());
                std::vector<uint8_t>     ok_flags(batch_items_.size(), 1u);
                const auto&              topk_ref = crew_.mtp_topk_ref();
                walk_pool_->run(batch_items_.size(), [&](size_t k) {
                    const size_t              idx = batch_chunk_idx_[k];
                    const sv::DraftReq&       r   = reqs[idx];
                    sv::mtp::MarkovWalkResult wres;
                    if (!walk_topk_slice_flex(walk_cfg, topk_ref, batch_row_offs_[k], batch_items_[k].depth,
                                              r.anchor, r.shape, r.key, r.base_pos, wres, whys[k])) {
                        ok_flags[k] = 0u;
                        return;
                    }
                    trim_after_eos(wres.tokens, &wres.q_rows, &wres.cum_probs);
                    outs[idx].tokens    = std::move(wres.tokens);
                    outs[idx].q_rows    = std::move(wres.q_rows);
                    outs[idx].cum_probs = std::move(wres.cum_probs);
                });
                for (size_t k = 0u; k < batch_items_.size(); ++k) {
                    if (!ok_flags[k]) skip(whys[k]);
                }
            } else {
                for (size_t k = 0u; k < batch_items_.size(); ++k) {
                    const size_t              idx = batch_chunk_idx_[k];
                    const sv::DraftReq&       r   = reqs[idx];
                    sv::mtp::MarkovWalkResult wres;
                    std::string               why;
                    if (!walk_topk_slice_flex(walk_cfg, crew_.mtp_topk_ref(), batch_row_offs_[k],
                                              batch_items_[k].depth, r.anchor, r.shape, r.key, r.base_pos, wres, why)) {
                        skip(why);
                        continue;
                    }
                    trim_after_eos(wres.tokens, &wres.q_rows, &wres.cum_probs);
                    outs[idx].tokens    = std::move(wres.tokens);
                    outs[idx].q_rows    = std::move(wres.q_rows);
                    outs[idx].cum_probs = std::move(wres.cum_probs);
                }
            }
            if (prof_mtp_) {
                draft_exec_ms += elapsed_ms(td0, td1);
                walk_exec_ms  += elapsed_ms(td1, Clock::now());
            }
        }
        if (prof_mtp_) {
            const double flush_ms = elapsed_ms(t0, t_after_flush);
            const double total_ms = elapsed_ms(t0, Clock::now());
            prof_draft_calls_ += 1u;
            prof_draft_launches_ += launches;
            prof_draft_ms_ += draft_exec_ms;
            prof_draft_flush_ms_ += flush_ms;
            prof_draft_walk_ms_ += walk_exec_ms;
            std::fprintf(stderr,
                         "[PROF_MTP] draft_batch slots=%zu rows=%zu launches=%zu max_slots=%zu "
                         "flush_rows=%zu flush_ms=%.3f draft_ms=%.3f walk_ms=%.3f total_ms=%.3f\n",
                         batch_ready_.size(), total_rows, launches, max_slots_per_launch, flush_rows,
                         flush_ms, draft_exec_ms, walk_exec_ms, total_ms);
        }
        return true;
    }

    // Batched multi-slot lazy/coalesced commit: applies host ring rollback cuts and truncates rejected tap rows,
    // deferring on-card MtpCommit execution to the next neural draft_batch()'s flush_batch().
    bool commit_batch(const std::vector<sv::CommitReq>& reqs, std::string& err) override {
        (void)err;
        if (reqs.empty()) return true;
        const auto t0 = prof_mtp_ ? Clock::now() : Clock::time_point{};
        for (const sv::CommitReq& r : reqs) {
            MtpSlot* s = crew_.mtp_slot(r.slot);
            if (s == nullptr || r.kept == 0u || r.p < 0) {
                skip("a commit of " + std::to_string(r.kept) + " rows");
                continue;
            }
            if (!r.kv_copies.empty()) {
                thread_local std::vector<uint16_t> tap_tmp;
                const size_t                       w = s->taps.width();
                for (const sv::mtp::KvCompactMove& mv : r.kv_copies) {
                    if (const uint16_t* src_ptr = s->taps.row(r.p + int32_t(mv.src_node))) {
                        tap_tmp.assign(src_ptr, src_ptr + w);
                        s->taps.put(r.p + int32_t(mv.dst_slot), std::span<const uint16_t>(tap_tmp));
                    }
                }
            }
            if (!r.from_suffix) {
                const uint32_t drafted_rows = slot_last_draft_rows(r.slot);
                const dw::mtp::KvRollbackPlan cut = dw::mtp::compute_kv_rollback_plan(
                    uint32_t(r.p), std::min(r.kept, drafted_rows), drafted_rows, s->ring.window(),
                    s->ring.ring());
                if (!cut.valid) { skip(cut.error); continue; }
                s->ring.taken_back(cut);
            }
            s->taps.truncate_from(r.p + int32_t(r.kept));
        }
        if (prof_mtp_) {
            const double ms = elapsed_ms(t0, Clock::now());
            prof_commit_calls_ += 1u;
            prof_commit_ms_ += ms;
            std::fprintf(stderr, "[PROF_MTP] commit_batch slots=%zu deferred=1 commit_ms=%.3f\n", reqs.size(), ms);
        }
        return true;
    }

private:
    using Clock = std::chrono::steady_clock;

    static double elapsed_ms(Clock::time_point a, Clock::time_point b) noexcept {
        return std::chrono::duration<double, std::milli>(b - a).count();
    }

    static bool parse_prof_mtp() noexcept {
        const char* v = std::getenv("BANZ_DSV41_PROF_MTP");
        return v != nullptr && std::strcmp(v, "1") == 0;
    }

    static size_t resolve_max_slots_per_launch() noexcept {
        const size_t cap = std::max<size_t>(1u, ss::kMtpDraftBatchRows.back() / ss::kMtpDraftRows);
        const char*  v   = std::getenv("BANZ_DSV41_MTP_DRAFT_MAX_SLOTS");
        if (v == nullptr || v[0] < '0' || v[0] > '9') return cap;
        char* end = nullptr;
        const unsigned long parsed = std::strtoul(v, &end, 10);
        if (end == v || *end != '\0' || parsed == 0ul) return cap;
        return std::min<size_t>(cap, static_cast<size_t>(parsed));
    }

    bool skip(const std::string& why) {
        if (!warned_) {
            std::fprintf(stderr, "[WARN] DSpark: no drafts (%s); later refusals are not logged\n", why.c_str());
        }
        warned_ = true;
        return true;
    }

    static void trim_after_eos(std::vector<int32_t>& toks,
                               std::vector<banz::spec::SparseDist>* q_rows = nullptr,
                               std::vector<float>* cum_probs = nullptr) noexcept {
        for (size_t i = 0u; i < toks.size(); ++i) {
            if (toks[i] == sv::kEosId) {
                const size_t keep = i + 1u;
                toks.resize(keep);
                if (q_rows != nullptr && q_rows->size() > keep) q_rows->resize(keep);
                if (cum_probs != nullptr && cum_probs->size() > keep) cum_probs->resize(keep);
                return;
            }
        }
    }

    void set_slot_last_draft_rows(uint32_t slot, uint32_t rows) {
        if (slot >= slot_last_draft_rows_.size()) slot_last_draft_rows_.resize(size_t(slot) + 1u, ss::kMtpDraftRows);
        slot_last_draft_rows_[slot] = rows;
    }

    uint32_t slot_last_draft_rows(uint32_t slot) const noexcept {
        return slot < slot_last_draft_rows_.size() ? slot_last_draft_rows_[slot] : ss::kMtpDraftRows;
    }

    static bool merge_mtp_topk_rows(const std::vector<ss::RankMtpTopK>& parts, uint32_t row_offset,
                                    uint32_t steps, size_t vocab, uint32_t k, std::vector<int32_t>& ids,
                                    std::vector<float>& unary, std::string& err) {
        if (parts.empty()) return (err = "no draft topk parts", false);
        size_t total_vocab = 0u;
        for (size_t rank = 0u; rank < parts.size(); ++rank) {
            if (parts[rank].shard_elems == 0u || parts[rank].k != k ||
                row_offset + steps > parts[rank].num_rows ||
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
        const size_t total_slots = size_t(steps) * k;
        ids.assign(total_slots, -1);
        unary.assign(total_slots, -std::numeric_limits<float>::infinity());
        if (steps == 0u || k == 0u) return true;
        const auto better = [](const ss::MtpCand& a, const ss::MtpCand& b) noexcept {
            return a.val > b.val || (a.val == b.val && a.id < b.id);
        };
        thread_local std::vector<ss::MtpCand> merged;
        if (merged.capacity() < parts.size() * k) merged.reserve(parts.size() * k);
        for (uint32_t s = 0u; s < steps; ++s) {
            merged.clear();
            size_t base_id = 0u;
            for (size_t rank = 0u; rank < parts.size(); ++rank) {
                const ss::MtpCand* src = parts[rank].rows.data() + size_t(row_offset + s) * k;
                for (uint32_t j = 0u; j < k; ++j) {
                    if (src[j].id < 0) continue;
                    merged.push_back(ss::MtpCand{src[j].val, static_cast<int32_t>(base_id) + src[j].id});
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
        return true;
    }

    bool walk_topk_slice_flex(const sv::mtp::MtpConfig& walk_cfg, const std::vector<ss::RankMtpTopK>& parts,
                              uint32_t row_offset, uint32_t depth, int32_t anchor,
                              const banz::spec::SampleShape& shape, banz::spec::DrawKey key, uint64_t base_pos,
                              sv::mtp::MarkovWalkResult& out, std::string& err) const {
        const uint32_t steps = std::min(depth, ss::kMtpDraftRows);
        thread_local std::vector<int32_t> ids;
        thread_local std::vector<float>   unary;
        if (!merge_mtp_topk_rows(parts, row_offset, steps, crew_.vocab(), kWalkCandidates, ids, unary, err)) {
            return false;
        }
        out = sv::mtp::sample_markov_walk_candidates(walk_cfg, tables_.pairs(), ids.data(), unary.data(),
                                                     kWalkCandidates, steps, anchor, shape, key, base_pos);
        return true;
    }

    // Gathers uncommitted tap rows across all requested `{slot, end}` pairs and commits in <= max_rows batched launches.
    bool flush_batch(const std::vector<std::pair<uint32_t, int32_t>>& reqs, std::string& err,
                     size_t* out_rows = nullptr, size_t* out_launches = nullptr) {
        if (reqs.empty()) return true;
        if (reqs.size() == 1u) {
            MtpSlot* s = crew_.mtp_slot(reqs[0].first);
            return s == nullptr ? true : flush(reqs[0].first, *s, reqs[0].second, err, out_rows, out_launches);
        }
        const uint32_t max_rows = ss::kMtpCommitRows.back();
        flush_all_.clear();
        for (const auto& [slot, end] : reqs) {
            MtpSlot* s = crew_.mtp_slot(slot);
            if (s == nullptr) continue;
            for (const auto& [first, n] : dw::mtp_commit_runs(s->ring, s->taps, end, max_rows)) {
                for (uint32_t j = 0u; j < n; ++j) {
                    const int32_t   pos = first + int32_t(j);
                    const uint16_t* ptr = s->taps.row(pos);
                    if (ptr == nullptr) {
                        return (err = "DSpark batch commit missing tap of slot " + std::to_string(slot) + " at " +
                                      std::to_string(pos),
                                false);
                    }
                    flush_all_.push_back(ss::MtpCommitRow{slot, pos, ptr});
                }
            }
        }
        if (flush_all_.empty()) return true;
        for (size_t off = 0u; off < flush_all_.size(); off += max_rows) {
            const size_t end = std::min(flush_all_.size(), off + max_rows);
            flush_chunk_.assign(flush_all_.begin() + std::ptrdiff_t(off), flush_all_.begin() + std::ptrdiff_t(end));
            if (!crew_.mtp_commit_batch(flush_chunk_, err)) return false;
            if (out_rows != nullptr) *out_rows += flush_chunk_.size();
            if (out_launches != nullptr) *out_launches += 1u;
            for (const ss::MtpCommitRow& item : flush_chunk_) {
                if (MtpSlot* s = crew_.mtp_slot(item.slot)) s->ring.committed(item.position, 1u);
            }
        }
        return true;
    }

    // Every logged tap row of [end - window, end) the rings do not hold yet committed (dw::mtp_commit_runs: runs of
    // consecutive positions, each one launch of at most the largest commit plan).
    bool flush(uint32_t slot, MtpSlot& s, int32_t end, std::string& err,
               size_t* out_rows = nullptr, size_t* out_launches = nullptr) {
        for (const auto& [first, n] : dw::mtp_commit_runs(s.ring, s.taps, end, ss::kMtpCommitRows.back())) {
            if (!s.taps.gather(first, n, flush_run_buf_) ||
                !crew_.mtp_commit(slot, first, n, flush_run_buf_.data(), err)) {
                return (err = "DSpark commit of slot " + std::to_string(slot) + " at " + std::to_string(first) +
                              ": " + err,
                        false);
            }
            if (out_rows != nullptr) *out_rows += n;
            if (out_launches != nullptr) *out_launches += 1u;
            s.ring.committed(first, n);
        }
        return true;
    }

    class WalkPool {
    public:
        explicit WalkPool(uint32_t max_workers) : max_workers_(std::max<uint32_t>(1u, max_workers)) {
            threads_.reserve(max_workers_ - 1u);
            for (uint32_t w = 1u; w < max_workers_; ++w) {
                threads_.emplace_back([this, w] { worker_loop(w); });
            }
        }
        ~WalkPool() {
            {
                const std::lock_guard<std::mutex> lk(mu_);
                stop_ = true;
            }
            start_cv_.notify_all();
            for (auto& th : threads_) {
                if (th.joinable()) th.join();
            }
        }
        WalkPool(const WalkPool&)            = delete;
        WalkPool& operator=(const WalkPool&) = delete;

        template <typename Fn>
        void run(size_t count, Fn&& fn) {
            const uint32_t active = static_cast<uint32_t>(std::min<size_t>(max_workers_, count));
            if (active <= 1u) {
                for (size_t k = 0u; k < count; ++k) fn(k);
                return;
            }
            std::function<void(size_t)> job = [&](size_t k) { fn(k); };
            {
                const std::lock_guard<std::mutex> lk(mu_);
                job_     = &job;
                count_   = count;
                active_  = active;
                pending_ = active - 1u;
                ++gen_;
            }
            start_cv_.notify_all();
            run_slice(0u, count, active, job);
            std::unique_lock<std::mutex> lk(mu_);
            done_cv_.wait(lk, [this] { return pending_ == 0u; });
            job_ = nullptr;
        }

    private:
        static void run_slice(uint32_t w, size_t count, uint32_t active, const std::function<void(size_t)>& fn) {
            const size_t b = count * w / active;
            const size_t e = count * (w + 1u) / active;
            for (size_t k = b; k < e; ++k) fn(k);
        }

        void worker_loop(uint32_t w) {
            uint64_t seen = 0u;
            for (;;) {
                const std::function<void(size_t)>* job = nullptr;
                size_t count = 0u;
                uint32_t active = 0u;
                {
                    std::unique_lock<std::mutex> lk(mu_);
                    start_cv_.wait(lk, [&] { return stop_ || gen_ != seen; });
                    if (stop_) return;
                    seen = gen_;
                    if (w >= active_) continue;
                    job    = job_;
                    count  = count_;
                    active = active_;
                }
                run_slice(w, count, active, *job);
                const std::lock_guard<std::mutex> lk(mu_);
                if (--pending_ == 0u) done_cv_.notify_one();
            }
        }

        uint32_t                           max_workers_ = 1u;
        std::vector<std::thread>           threads_;
        std::mutex                         mu_;
        std::condition_variable            start_cv_;
        std::condition_variable            done_cv_;
        const std::function<void(size_t)>* job_     = nullptr;
        size_t                             count_   = 0u;
        uint32_t                           active_  = 0u;
        uint64_t                           gen_     = 0u;
        uint32_t                           pending_ = 0u;
        bool                               stop_    = false;
    };

    Crew&                                      crew_;
    sv::mtp::MtpConfig                         cfg_;
    dw::MarkovTables                           tables_;
    std::unique_ptr<WalkPool>                  walk_pool_;
    std::vector<uint16_t>                      flush_run_buf_;
    std::vector<int32_t>                       draft_meta_buf_;
    std::vector<int32_t>                       draft_list_buf_;
    std::vector<std::pair<uint32_t, int32_t>>  batch_to_flush_;
    std::vector<size_t>                        batch_ready_;
    std::vector<ss::MtpDraftItem>              batch_items_;
    std::vector<size_t>                        batch_chunk_idx_;
    std::vector<uint32_t>                      batch_row_offs_;
    std::vector<uint32_t>                      batch_item_rows_;
    std::vector<uint32_t>                      slot_last_draft_rows_;
    std::vector<int32_t>                       batch_meta_all_;
    std::vector<int32_t>                       batch_list_all_;
    std::vector<int32_t>                       batch_meta_one_;
    std::vector<int32_t>                       batch_list_one_;
    std::vector<ss::MtpCommitRow>              flush_all_;
    std::vector<ss::MtpCommitRow>              flush_chunk_;
    uint32_t                                   positions_            = 0u;
    bool               warned_               = false;
    bool               prof_mtp_             = false;
    size_t             max_slots_per_launch_ = 1u;
    uint64_t           prof_draft_calls_     = 0u;
    uint64_t           prof_draft_launches_  = 0u;
    double             prof_draft_ms_        = 0.0;
    double             prof_draft_flush_ms_  = 0.0;
    double             prof_draft_walk_ms_   = 0.0;
    uint64_t           prof_commit_calls_    = 0u;
    uint64_t           prof_commit_launches_ = 0u;
    uint64_t           prof_commit_rows_     = 0u;
    double             prof_commit_ms_       = 0.0;
};

void print_timing(const sv::RequestTiming& t) {
    std::fprintf(stderr, "[TIMING] id=%llu prefill_ms=%.3f decode_ms=%.3f step_ms=%.3f fallback_count=%llu\n",
                 static_cast<unsigned long long>(t.id), t.prefill_ms, t.decode_ms, t.step_ms,
                 static_cast<unsigned long long>(banz::fallback_count()));
}

bool env_eq(const char* name, const char* expected) {
    const char* v = std::getenv(name);
    return v != nullptr && std::strcmp(v, expected) == 0;
}

// BANZ_UNIFIED_KV_POOL=1: every chat slot draws 128 token pages from one pool of BANZ_DSV41_KV_POOL_TOKENS tokens
// (unset: every slot's whole room). Refuses the settings whose launches address a slot's slice directly, and the tail
// lender, which would hand out frames of a pool that is full of live chats.
bool prepare_kv_pages(dw::KvPages& pages, ss::Config& cfg, std::string& err) {
    const auto env = banz::kvpool::UnifiedKvPoolEnvConfig::from_env();
    if (!env.valid) return (err = env.error, false);
    if (!env.enabled) return true;
    if (!cfg.split || !cfg.indexer || cfg.max_slots < 2u || !env_eq("BANZ_DSV41_BATCH_STEP", "1") ||
        dw::cp4_prefill_on() || env.tail_borrow_enabled) {
        return (err = "BANZ_UNIFIED_KV_POOL=1 needs --indexer-on-card 1, --max-seqs above 1 and BANZ_DSV41_BATCH_STEP=1, "
                      "with BANZ_DSV41_CP4_PREFILL and BANZ_UNIFIED_KV_TAIL_BORROW off",
                false);
    }
    uint64_t tokens = uint64_t(cfg.max_slots) * cfg.positions;
    if (const char* raw = std::getenv("BANZ_DSV41_KV_POOL_TOKENS"); raw != nullptr && raw[0] != '\0') {
        char* end = nullptr;
        tokens    = std::strtoull(raw, &end, 10);
        if (*end != '\0') return (err = std::string("BANZ_DSV41_KV_POOL_TOKENS=") + raw + " is not a count", false);
    }
    if (!pages.init(cfg.max_slots, cfg.positions, tokens, &err)) return false;
    cfg.kv_pages = &pages;
    std::fprintf(stderr, "[INFO] dsv41 kv pages: %u pages of 128 tokens shared by %u slots of up to %u tokens\n",
                 pages.free_pages(), cfg.max_slots, cfg.positions);
    return true;
}

// Bytes the host can still give out (MemAvailable), 0 when it does not say.
uint64_t host_free_bytes() {
    std::ifstream f("/proc/meminfo");
    std::string   name, unit;
    for (uint64_t kib = 0u; f >> name >> kib;) {
        if (name == "MemAvailable:") return kib << 10u;
        std::getline(f, unit);
    }
    return 0u;
}

// BANZ_DSV41_HOST_KV_GIB: pinned host RAM for KV pages, split evenly over the ranks; unset or 0 is off, 64 the most. It
// must leave the host 32 GiB.
bool prepare_host_kv(ss::Config& cfg, std::string& err) {
    const char* raw = std::getenv("BANZ_DSV41_HOST_KV_GIB");
    if (raw == nullptr || raw[0] == '\0') return true;
    char*               end = nullptr;
    const unsigned long gib = std::strtoul(raw, &end, 10);
    if (*end != '\0' || gib > 64ul || (gib > 0ul && gib < cfg.world)) {
        return (err = std::string("BANZ_DSV41_HOST_KV_GIB=") + raw + " is not 0 or " + std::to_string(cfg.world) + " to 64",
                false);
    }
    if (gib == 0ul) return true;
    if (cfg.kv_pages == nullptr || !dw::kv_quant_on() || !env_eq("BANZ_DSV41_PREFIX_REUSE", "1")) {
        return (err = "BANZ_DSV41_HOST_KV_GIB needs BANZ_UNIFIED_KV_POOL=1, BANZ_DSV41_KV_QUANT=1 and "
                      "BANZ_DSV41_PREFIX_REUSE=1",
                false);
    }
    cfg.host_kv_bytes = uint64_t(gib) << 30u;
    if (host_free_bytes() < cfg.host_kv_bytes + (32ull << 30u)) {
        return (err = "BANZ_DSV41_HOST_KV_GIB=" + std::to_string(gib) + " would leave the host under 32 GiB of " +
                      std::to_string(host_free_bytes() >> 30u) + " GiB available",
                false);
    }
    return true;
}

// BANZ_DSV41_KV_QUANT=1 (FP4 KV pages) refuses every path whose kernels read stored KV rows as BF16.
bool check_kv_quant(const ss::Config& cfg, std::string& err) {
    if (!dw::kv_quant_on()) return true;
    const bool bf16_reader = dw::cp4_prefill_on() || dw::mme_idx_on() || dw::direct_mtp::direct_mtp_on() || dw::dd_mme_attn_on() ||
                             dw::mme_attn_fp8_on() || dw::cascade_prefix_attn_on();
    if (cfg.split && cfg.indexer && !bf16_reader) return true;
    return (err = "BANZ_DSV41_KV_QUANT=1 needs --indexer-on-card 1, with BANZ_DSV41_CP4_PREFILL, BANZ_DSV41_MME_IDX, "
                  "BANZ_DSV41_DIRECT_MTP, BANZ_DSV41_DD_MME_ATTN, BANZ_DSV41_MME_ATTN_FP8 and "
                  "BANZ_DSV41_CASCADE_PREFIX_ATTN off",
            false);
}

std::vector<uint32_t> parse_prewarm_buckets() {
    const char* raw = std::getenv("BANZ_DSV41_PREWARM_BUCKETS");
    if (raw == nullptr) raw = "6,8,24,48,64,96";
    if (raw[0] == '\0' || std::strcmp(raw, "0") == 0) return {};
    std::vector<uint32_t> out;
    const char*           cur = raw;
    while (*cur != '\0') {
        while (*cur == ' ' || *cur == '\t' || *cur == ',') ++cur;
        if (*cur == '\0') break;
        char*               end = nullptr;
        const unsigned long v   = std::strtoul(cur, &end, 10);
        if (end == cur) {
            ++cur;
            continue;
        }
        if (v > 1ul && v <= 96ul) {
            out.push_back(static_cast<uint32_t>(v));
        }
        cur = end;
    }
    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end()), out.end());
    return out;
}

bool prewarm(Crew& crew, const ss::Config& cfg, size_t vocab, std::string& err) {
    if (env_eq("BANZ_DSV41_PREWARM", "0")) return true;
    if (vocab == 0u) return (err = "the spec has no vocab to warm with", false);
    const auto         t0 = std::chrono::steady_clock::now();
    std::vector<float> logits;
    if (!crew.step(0, 0, true, logits, err) || !crew.reset(err)) return false;
    const auto bad = std::count_if(logits.begin(), logits.end(), [](float x) { return !std::isfinite(x); });
    if (bad > 0) return (err = std::to_string(bad) + " warm logits are not finite", false);
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::fprintf(stderr, "[INFO] prewarm: the one row bucket warmed in %.1f ms, KV reset\n", ms);

    if (!crew.batch_step_enabled() || cfg.max_slots <= 1u) return true;
    const std::vector<uint32_t> req_buckets = parse_prewarm_buckets();
    if (req_buckets.empty()) return true;

    ss::Kernels kmode  = ss::Kernels::UnpackSram;
    uint32_t    max_b  = 0u;
    uint32_t    pchunk = ss::kPrefillChunk;
    std::string cfg_err;
    if (!ss::kernels_from_env(kmode, cfg_err) || !ss::max_batch_bucket(kmode, max_b, cfg_err) || max_b <= 1u) {
        return true;
    }
    if (!ss::prefill_chunk(pchunk, cfg_err) || pchunk == 0u) pchunk = ss::kPrefillChunk;
    pchunk = std::min(pchunk, max_b);

    const auto& allowed = ss::allowed_buckets();
    uint32_t    top     = ss::top_bucket(cfg.max_slots, pchunk, max_b);
    if (!allowed.empty()) {
        for (const uint32_t ab : allowed) {
            if (ab <= max_b && ab > top) top = ab;
        }
    }

    std::vector<uint32_t> active_buckets;
    for (const uint32_t b : req_buckets) {
        if (b <= 1u || b > 96u || b > top || b > cfg.positions) continue;
        if (ss::bucket_for(b, b, max_b) != b) continue;
        if (b > pchunk && b > cfg.max_slots) continue;
        active_buckets.push_back(b);
    }
    if (active_buckets.empty()) return true;

    const auto                    tb0 = std::chrono::steady_clock::now();
    std::vector<std::vector<float>> dummy_logits;
    std::vector<int32_t>            dummy_greedy;
    std::vector<sv::TopkRow>        dummy_topk;
    for (const uint32_t b : active_buckets) {
        const auto              tbi = std::chrono::steady_clock::now();
        std::vector<sv::BatchRow> dummy_rows(b);
        const bool                single_slot = (b <= pchunk);
        for (uint32_t k = 0u; k < b; ++k) {
            sv::BatchRow& r = dummy_rows[k];
            r.slot_id       = single_slot ? 0u : k;
            r.position      = single_slot ? static_cast<int32_t>(k) : 0;
            r.token         = 0;
            r.want_logits   = false;
            r.want_greedy   = true;
            r.want_topk     = false;
            r.want_tap      = false;
        }
        if (!crew.step_batch_reduced(dummy_rows, b, /*zero_overhead_sync=*/true,
                                     dummy_logits, dummy_greedy, dummy_topk, err)) {
            err = "bucket=" + std::to_string(b) + ": " + err;
            return false;
        }
        const double b_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tbi).count();
        std::fprintf(stderr, "[INFO] prewarm: bucket=%u warmed in %.1f ms\n", b, b_ms);
    }
    if (!crew.reset(err)) return false;
    const double tot_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tb0).count();
    std::fprintf(stderr, "[INFO] prewarm: bucket=%u..%u (%zu buckets) warmed in %.1f ms, KV reset\n",
                 active_buckets.front(), active_buckets.back(), active_buckets.size(), tot_ms);
    return true;
}

void start_stdin_reader(sv::Inbox& inbox) {
    std::thread reader([&inbox] {
        std::string line;
        while (std::getline(std::cin, line)) inbox.line(line);
        inbox.close();
    });
    reader.detach();
}

bool serve_v1(Crew& crew, sv::Wire& wire, sv::Inbox& inbox, uint32_t positions, size_t vocab, sv::SpecDecoder* spec) {
    const bool           timing = env_eq("BANZ_RUNNER_TIMING", "1");
    sv::Loop             loop(crew, wire, inbox, vocab, positions);
    p3::StdioGenerateReq req;
    loop.set_speculation(spec);
    while (inbox.next(req)) {
        const bool ok = loop.serve(req);
        if (timing && loop.has_timing()) print_timing(loop.last_timing());
        print_stats("request", spec);
        if (!ok) return false;
    }
    return true;
}

bool serve_v2(Crew& crew, sv::Wire& wire, sv::Inbox& inbox, const Flags& f, const ss::Config& cfg, size_t vocab,
              sv::SpecDecoder* spec) {
    sc::SchedConfig scfg{};
    scfg.max_slots      = sc::clamp_slots(f.max_seqs);
    scfg.max_positions  = cfg.positions;
    scfg.indexer_active = cfg.indexer;
    if (f.prefill_budget > 0u) {
        scfg.solo_prefill_budget       = f.prefill_budget;
        scfg.concurrent_prefill_budget = std::min<uint32_t>(f.prefill_budget, 512u);
    }
    if (const char* cb = std::getenv("BANZ_DSV41_CONC_PREFILL_BUDGET"); cb != nullptr && cb[0] != '\0') {
        char*               end = nullptr;
        const unsigned long val = std::strtoul(cb, &end, 10);
        if (end != cb && *end == '\0' && val <= 0xFFFFFFFFul) {
            scfg.concurrent_prefill_budget =
                (val == 0ul) ? scfg.solo_prefill_budget : static_cast<uint32_t>(val);
        }
    }
    scfg.shortest_remaining_prefill_first = !env_eq("BANZ_DSV41_SRPF", "0");
    const bool cp4_active = banz::dsv41::cp4_prefill_on() && cfg.world == banz::dsv41::kCp4WorldSize;
    if (cp4_active) {
        const uint32_t cp4_round_cap = banz::dsv41::kCp4WorldSize * banz::dsv41::kCp4DefaultMaxTp;
        if (scfg.solo_prefill_budget < cp4_round_cap) {
            scfg.solo_prefill_budget = cp4_round_cap;
        }
    }
    {
        uint32_t pc = 0u;
        std::string pc_err;
        if (ss::prefill_chunk(pc, pc_err) && pc > 0u) {
            const uint32_t eff_pc =
                cp4_active ? std::max<uint32_t>(pc, banz::dsv41::kCp4WorldSize *
                                                        std::min<uint32_t>(pc, banz::dsv41::kCp4DefaultMaxTp))
                           : pc;
            if (scfg.solo_prefill_budget > eff_pc || scfg.concurrent_prefill_budget > eff_pc) {
                scfg.max_slot_prefill_chunk = eff_pc;
            }
        }
    }
    // Crew handles multi-row batches directly when BANZ_DSV41_BATCH_STEP=1 (and rows.size() > 1).
    sv::SerialBatchStepper serial_adapter(crew);
    sv::BatchStepper&      adapter = crew.batch_step_enabled()
                                         ? static_cast<sv::BatchStepper&>(crew)
                                         : static_cast<sv::BatchStepper&>(serial_adapter);
    sv::BatchLoop          loop(adapter, wire, inbox, vocab, scfg);
    if (crew.batch_step_enabled()) {
        uint32_t max_b = 0u;
        std::string mb_err;
        if (ss::max_batch_bucket(ss::Kernels::UnpackSram, max_b, mb_err) && max_b > 0u) {
            const uint32_t eff_max_b =
                cp4_active ? std::max<uint32_t>(max_b, banz::dsv41::kCp4WorldSize *
                                                           std::min<uint32_t>(max_b, banz::dsv41::kCp4DefaultMaxTp))
                           : max_b;
            loop.set_max_batch_rows(eff_max_b);
        }
    }
    if (env_eq("BANZ_RUNNER_TIMING", "1")) {
        loop.set_on_timing([](const sv::RequestTiming& t) { print_timing(t); });
    }
    loop.set_speculation(spec);
    loop.set_vision(g_vision_tower.ready() ? &g_vision_tower : nullptr);
    loop.set_on_complete([spec] { print_stats("request", spec); });
    return loop.run();
}

} // namespace

int main(int argc, char** argv) {
    std::FILE* proto = protocol_channel();
    if (proto == nullptr) return 2;
    sv::Wire wire([proto](const std::string& line) {
        std::fputs(line.c_str(), proto);
        std::fputc('\n', proto);
        std::fflush(proto);
    });
    Flags                   f;
    std::string             err;
    dw::EngramHost          engram;
    EngramResidencyRuntime  engram_res;
    dw::KvPages             kv_pages;
    ss::Config              cfg;
    size_t                  vocab = 0u;
    sv::mtp::MtpConfig      nextn;
    dw::MarkovTables        markov;
    if (!parse_flags(argc, argv, f, err) || !prepare(f, engram, engram_res, cfg, vocab, err) ||
        !prepare_kv_pages(kv_pages, cfg, err) || !check_kv_quant(cfg, err) || !prepare_host_kv(cfg, err) ||
        !parse_nextn(f, cfg, nextn, err) || !load_drafter(f, cfg, markov, err)) {
        return refuse(wire, err);
    }
    if (device_probe_enabled()) {
        if (std::getenv("BANZ_DEVICE_PROBE") == nullptr) {
            ::setenv("BANZ_DEVICE_PROBE", "all", 0);
        }
#if defined(BANZ_DECODE_TRACE) && defined(BANZ_DEVICE_TIMELINE)
        std::fprintf(stderr, "[INFO] BANZ_DSV41_DEVICE_PROBE=1: 50 MHz DEVICE_TICK probe active (BANZ_DEVICE_PROBE=%s)\n",
                     std::getenv("BANZ_DEVICE_PROBE") ? std::getenv("BANZ_DEVICE_PROBE") : "unset");
#else
        std::fprintf(stderr,
                     "[WARN] BANZ_DSV41_DEVICE_PROBE=1 set, but binary built without -DBANZ_DECODE_TRACE -DBANZ_DEVICE_TIMELINE\n");
#endif
    }
    wire.put("{\"event\":\"loading\"}");
    const bool batch_step = env_eq("BANZ_DSV41_BATCH_STEP", "1");
    Crew       crew(cfg, vocab, batch_step);
    if (!crew.start(err)) return refuse(wire, "setup: " + err);
    if (!crew.warm_kv_pages(true, err) || !prewarm(crew, cfg, vocab, err) || !crew.warm_kv_pages(false, err)) {
        return refuse(wire, "prewarm: " + err);
    }
    crew.mark_warm();
    std::unique_ptr<CardDrafter> drafter;
    if (cfg.mtp) drafter = std::make_unique<CardDrafter>(crew, nextn, std::move(markov), cfg.positions);
    std::optional<sv::SpecDecoder> spec;
    if (drafter != nullptr) spec.emplace(crew, *drafter, nextn);
    sv::SpecDecoder* spec_on = spec.has_value() ? &*spec : nullptr;
    print_stats("ready");
    const uint32_t max_slots = sc::clamp_slots(f.max_seqs);
    const bool     proto_v2  = max_slots > 1u || env_eq("BANZ_DSV41_PROTO_V2", "1");
    std::string ready_line = sv::format_ready(f.tp, max_slots, proto_v2);
    if (env_eq("BANZ_DSV41_PER_STEP_BITMASK", "1")) {
        ready_line = gm::inject_per_step_vocab_bitmask_cap(std::move(ready_line), true);
    }
    wire.put(ready_line);
    std::fprintf(stderr, "[INFO] ready: %u ranks, %u positions, protocol v%u, max_slots=%u, indexer=%s\n",
                 f.tp, cfg.positions, proto_v2 ? 2u : 1u, max_slots, cfg.indexer ? "on" : "off");
    if (proto_v2 && batch_step) {
        std::fprintf(stderr, "[INFO] batch_step: enabled (BANZ_DSV41_BATCH_STEP=1)\n");
    }
    sv::Inbox inbox(wire, proto_v2);
    start_stdin_reader(inbox);
    const bool ok = proto_v2 ? serve_v2(crew, wire, inbox, f, cfg, vocab, spec_on)
                             : serve_v1(crew, wire, inbox, cfg.positions, vocab, spec_on);
    crew.stop();
    std::fflush(proto);
    std::_Exit(ok ? 0 : 1);
}

