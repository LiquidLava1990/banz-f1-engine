// SPDX-License-Identifier: Apache-2.0
// banz_dsv41_runner: DeepSeek V4.1 Flash 1214 behind banz-f1-server's --serve-stdio bridge.
// Flags: --tp N --modules LIST --pack-dir DIR --model-spec FILE --tpc-dir DIR --kv-tokens N --max-seqs N
// [--max-positions N] [--prefill-budget-tokens N] [--indexer-on-card 0|1] [--vision-dir DIR]
// [--engram-tables FILE --engram-table FILE] --serve-stdio.
// Supports protocol v1 (one request at a time when --max-seqs 1) and protocol v2 (continuous batching
// when --max-seqs > 1 or BANZ_DSV41_PROTO_V2=1). stdout carries JSONL frames only; all logs go to stderr.
// BANZ_DSV41_NEXTN (unset or 0: off, every step as before) drafts greedy requests with the on-card DSpark stages
// (CardDrafter) and verifies them on the backbone (SpecDecoder); [STATS] mtp lines report accepted and drafted.

#include "banz_dsv41_serve.hpp"
#include "banz_dsv41_session.hpp"

#include <unistd.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <concepts>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <thread>
#include <vector>

namespace {

namespace dw = banz::dsv41;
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

struct Work {
    enum class Order : uint8_t {
        Step, StepBatch, Reset, Rollback, MtpCommit, MtpCommitBatch, MtpDraft, MtpDraftTopK, MtpDraftBatchTopK, Quit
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
    uint32_t                         count     = 0u;       // MtpCommit: tap rows; MtpDraftTopK: k
    const uint16_t*                  tap       = nullptr;  // MtpCommit: {count, taps x hidden} BF16
    const std::vector<int32_t>*      meta      = nullptr;  // MtpDraft: every draft row's seq_meta
    const std::vector<int32_t>*      list      = nullptr;  // MtpDraft: every draft row's list
    const std::vector<ss::MtpCommitRow>* commit_rows = nullptr; // MtpCommitBatch: mixed-slot commit rows
    const std::vector<ss::MtpDraftItem>* draft_items = nullptr; // MtpDraftBatchTopK: mixed-slot draft items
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
};

template <typename RankT>
constexpr bool kHasSessionStepBatch = requires(
    RankT& r, const std::vector<sv::BatchRow>& rows, uint32_t padded_bucket, bool zero_overhead_sync,
    std::vector<std::vector<float>>& logits_shards, std::string& err) {
    { step_batch(r, rows, padded_bucket, zero_overhead_sync, logits_shards, err) } -> std::convertible_to<bool>;
};

// Expected session::step_batch signature in banz::dsv41::session (swap call below if parameter types differ):
// bool step_batch(Rank&, const std::vector<serve::BatchRow>&, uint32_t, bool,
//                 std::vector<std::vector<float>>&, std::string&);
template <typename RankT, typename FallbackFn>
bool dispatch_session_batch(RankT& r, const std::vector<sv::BatchRow>& rows, uint32_t padded_bucket,
                            bool zero_overhead_sync, std::vector<std::vector<float>>& rank_shards,
                            std::vector<ss::RankArgmax>* rank_argmax,
                            std::vector<ss::RankTopkRow>* rank_topk,
                            FallbackFn&& run_serial_row, std::string& err) {
    (void)run_serial_row;
    rank_shards.resize(rows.size());
    std::vector<ss::BatchRow> srows;
    srows.reserve(rows.size());
    for (const sv::BatchRow& row : rows) {
        srows.push_back(ss::BatchRow{row.slot_id, row.position, row.token, row.want_logits, row.want_greedy,
                                     row.want_topk, row.want_tap});
    }
    return ss::step_batch(r, srows.data(), srows.size(), padded_bucket, zero_overhead_sync,
                          rank_shards, err, rank_argmax, rank_topk);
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
          mtp_slots_(cfg.mtp ? std::max(1u, cfg.max_slots) : 0u) {}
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
        done_cv_.wait(lock, [this] { return done_ == cfg_.world; });
        return !failed_ || (err = err_, false);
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

    bool step(int32_t p, int32_t token, bool want, std::vector<float>& logits, std::string& err) override {
        return step_slot(0u, p, token, want, logits, err);
    }

    bool step_slot(uint32_t slot_id, int32_t p, int32_t token, bool want, std::vector<float>& logits,
                   std::string& err) override {
        if (!run(Work{Work::Order::Step, slot_id, p, token, want}, err)) return false;
        if (!want) return true;
        logits.clear();
        for (const std::vector<float>& s : shards_) logits.insert(logits.end(), s.begin(), s.end());
        return logits.size() == vocab_ ||
               (err = "gathered " + std::to_string(logits.size()) + " logits, not the vocab " + std::to_string(vocab_),
                false);
    }

    bool step_batch(const std::vector<sv::BatchRow>& rows, uint32_t padded_bucket, bool zero_overhead_sync,
                    std::vector<std::vector<float>>& logits_out, std::string& err) override {
        if (!batch_step_ || rows.size() <= 1u) {
            sv::SerialBatchStepper serial(*this);
            return serial.step_batch(rows, padded_bucket, zero_overhead_sync, logits_out, err);
        }
        const Work w{Work::Order::StepBatch, 0u, 0, 0, false, false, false, &rows, padded_bucket, zero_overhead_sync};
        if (!run(w, err)) return false;
        return gather_batch_logits(rows, logits_out, err);
    }

    bool step_batch_greedy(const std::vector<sv::BatchRow>& rows, uint32_t padded_bucket, bool zero_overhead_sync,
                           std::vector<std::vector<float>>& logits_out, std::vector<int32_t>& greedy_out,
                           std::string& err) override {
        if (rows.size() == 1u && rows[0].want_greedy && !rows[0].want_logits && !rows[0].want_topk) {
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
        const Work w{Work::Order::StepBatch, 0u, 0, 0, false, false, false, &rows, padded_bucket, zero_overhead_sync};
        if (!run(w, err)) return false;
        if (!gather_batch_logits(rows, logits_out, err)) return false;
        return reduce_batch_argmax(rows, greedy_out, err);
    }

    bool step_batch_reduced(const std::vector<sv::BatchRow>& rows, uint32_t padded_bucket, bool zero_overhead_sync,
                            std::vector<std::vector<float>>& logits_out, std::vector<int32_t>& greedy_out,
                            std::vector<sv::TopkRow>& topk_out, std::string& err) override {
        if (rows.size() == 1u && !rows[0].want_logits && (rows[0].want_greedy || rows[0].want_topk)) {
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
            return sv::BatchStepper::step_batch_reduced(rows, padded_bucket, zero_overhead_sync,
                                                        logits_out, greedy_out, topk_out, err);
        }
        const Work w{Work::Order::StepBatch, 0u, 0, 0, false, false, false, &rows, padded_bucket, zero_overhead_sync};
        if (!run(w, err)) return false;
        if (!gather_batch_logits(rows, logits_out, err)) return false;
        if (!reduce_batch_argmax(rows, greedy_out, err)) return false;
        return reduce_batch_topk(rows, topk_out, err);
    }

    bool batch_step_enabled() const noexcept { return batch_step_; }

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

    uint32_t max_prefix_truncate_room() const override {
        return prefix_truncate_room_ == std::numeric_limits<uint32_t>::max() ? 0u : prefix_truncate_room_;
    }

    bool resume_slot(uint32_t slot_id, std::span<const int32_t> tail, uint64_t committed,
                     bool clear_mtp, std::string& err) override {
        (void)clear_mtp;
        if (!rollback_slot(slot_id, tail, committed, err)) return false;
        if (slot_id < mtp_slots_.size()) mtp_slots_[slot_id].reset();
        return true;
    }

    void stop() {
        {
            const std::lock_guard<std::mutex> lock(mu_);
            if (stopped_) return;
            stopped_ = true;
            work_    = Work{Work::Order::Quit, 0u, 0, 0, false};
            ++serial_;
            work_cv_.notify_all();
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
             (!batch_step_ || cfg_.max_slots <= 1u || ss::plan_buckets(r, cfg_.max_slots, err));
        if (ok && i == 0u && cfg_.mtp) r.tap_sink = tap_logger(r);
        note_free(r);
        if (ok) note_verify_depth(r);
        report(i, ok, err);
        uint64_t seen = 0u;
        Work     w;
        while (ok && wait_work(seen, w)) {
            ok = apply(r, w, shards_[i], batch_shards_[i], argmax_1_[i], batch_argmax_[i], topk_1_[i], batch_topk_[i],
                       mtp_shards_[i], mtp_topk_[i], err);
            report(i, ok, err);
        }
        r.card.shut();
    }

    // Rank 0's DSpark tap sink: the collapsed hidden tap of the launch rows `fed` names (ascending; grouped into
    // contiguous row runs so mixed decode+prefill launches do not D2H unused middle prefill rows).
    ss::TapSink tap_logger(ss::Rank& r) {
        auto rows_buf = std::make_shared<std::vector<uint16_t>>();
        return [this, &card = r.card, rows_buf](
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
                if (!ss::read_hidden_tap_card(card, d, arena, first, n, rows, err)) return false;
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
            return ss::mtp_draft_batch_topk(r, *w.draft_items, *w.meta, *w.list, w.count, topk_out, err);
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
        if (w.order == Work::Order::Reset) return ss::reset_slot(r, w.slot, err);
        if (w.order == Work::Order::Rollback) return ss::rollback_slot(r, w.slot, w.tail, w.committed, err);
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
                err);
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

    bool wait_work(uint64_t& seen, Work& w) {
        std::unique_lock<std::mutex> lock(mu_);
        work_cv_.wait(lock, [&] { return serial_ != seen; });
        seen = serial_;
        w    = work_;
        return w.order != Work::Order::Quit;
    }

    void report(uint32_t i, bool ok, const std::string& err) {
        const std::lock_guard<std::mutex> lock(mu_);
        if (!ok && !failed_) {
            failed_ = true;
            err_    = "rank " + std::to_string(i) + ": " + err;
            reduce_.abort();
        }
        ++done_;
        done_cv_.notify_all();
    }

    bool run(const Work& w, std::string& err) {
        std::unique_lock<std::mutex> lock(mu_);
        if (failed_ || stopped_) return (err = failed_ ? err_ : std::string("the crew stopped"), false);
        work_ = w;
        done_ = 0u;
        ++serial_;
        work_cv_.notify_all();
        done_cv_.wait(lock, [this] { return done_ == cfg_.world; });
        return !failed_ || (err = err_, false);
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
    std::vector<std::unique_ptr<ss::Rank>> ranks_;
    std::vector<std::thread>               threads_;
    std::mutex                             open_mu_;
    std::condition_variable                open_cv_;
    uint32_t                               open_done_   = 0u;
    bool                                   open_failed_ = false;
    std::string                            open_err_;
    std::mutex                             mu_;
    std::condition_variable                work_cv_, done_cv_;
    Work                                   work_{};
    uint64_t                               serial_   = 0u;
    uint32_t                               done_     = 0u;
    bool                                   failed_   = false;
    bool                                   stopped_  = false;
    uint64_t                               free_hbm_ = ge::kGaudi2UsableHbmBytes;
    uint32_t                               verify_depth_         = std::numeric_limits<uint32_t>::max();
    uint32_t                               prefix_truncate_room_ = std::numeric_limits<uint32_t>::max();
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

bool prepare(const Flags& f, dw::EngramHost& engram, ss::Config& cfg, size_t& vocab, std::string& err) {
    ge::ModelGraphSpec spec{};
    if (!ge::ModelGraphSpec::load_file(f.spec, spec, &err)) return false;
    vocab                 = spec.vocab_size;
    const bool indexer_on = f.indexer != 0u || (!f.indexer_explicit && has_indexer_elfs(f.elfs));
    const uint32_t pos    = sc::resolve_max_positions(f.kv_tokens, indexer_on, f.max_positions);
    if (pos < 2u) return (err = "--kv-tokens " + std::to_string(f.kv_tokens) + " leaves no room", false);
    if (!engram.open(f.tables, &err, f.table)) return (err = "engram host table: " + err, false);
    std::fprintf(stderr, "[INFO] engram warm start (%s)\n", f.table.c_str());
    if (!engram.warm(8u, &err)) return (err = "engram warm: " + err, false);
    std::fprintf(stderr, "[INFO] engram warm done\n");
    if (!f.vision.empty()) {
        std::fprintf(stderr, "[INFO] --vision-dir %s read; vision is not served yet (P4)\n", f.vision.c_str());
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
    std::fprintf(stderr, "[INFO] BANZ_DSV41_NEXTN: DSpark plan of 3 stages matches %zu tensors over %u rank files\n",
                 matched, f.tp);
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
        : crew_(crew), cfg_(cfg), tables_(std::move(tables)), positions_(positions) {}

    // Host refusals (a slot without DSpark state, a list or logits off shape) draft nothing and warn once: the verify
    // runs the anchor alone, exact as ever. A failed launch returns false: the crew then refuses every later step, as
    // for any failed backbone step (the card's state is unknown).
    bool draft(uint32_t slot, int32_t p, int32_t anchor, uint32_t depth, std::vector<int32_t>& out,
               std::string& err) override {
        out.clear();
        MtpSlot* s = crew_.mtp_slot(slot);
        if (s == nullptr) return skip("slot " + std::to_string(slot) + " has no DSpark state");
        if (p < 0 || uint64_t(p) + ss::kMtpDraftRows > positions_) return true;
        std::vector<int32_t> meta, list;
        std::string          why;
        if (!flush(slot, *s, p, err)) return false;
        if (!s->ring.draft_lists(p, ss::kMtpDraftRows, ss::kMtpListWidth, meta, list, &why)) return skip(why);
        if (!crew_.mtp_draft_topk_inplace(slot, p, anchor, meta, list, kWalkCandidates, err)) return false;
        s->ring.drafted(p, ss::kMtpDraftRows);
        if (!ss::mtp_walk_topk(cfg_, tables_.pairs(), crew_.mtp_topk_ref(), crew_.vocab(), anchor, depth,
                               kWalkCandidates, out, why)) {
            return skip(why);
        }
        return true;
    }

    // The verify kept `kept` rows from p: the plan's cut of the rejected draft rows on the host ring (drafted already
    // left them out of every list; the cut names them by mtp::compute_kv_rollback_plan, no card write), then the kept
    // rows' tap committed.
    bool commit(uint32_t slot, int32_t p, uint32_t kept, std::string& err) override {
        MtpSlot* s = crew_.mtp_slot(slot);
        if (s == nullptr || kept == 0u || p < 0) return skip("a commit of " + std::to_string(kept) + " rows");
        const dw::mtp::KvRollbackPlan cut = dw::mtp::compute_kv_rollback_plan(
            uint32_t(p), std::min(kept, ss::kMtpDraftRows), ss::kMtpDraftRows, s->ring.window(), s->ring.ring());
        if (!cut.valid) return skip(cut.error);
        s->ring.taken_back(cut);
        return flush(slot, *s, p + int32_t(kept), err);
    }

    // Batched multi-slot draft: flushes uncommitted tap rows across all slots in ONE commit batch, then runs
    // up to 8 slots (40 rows) per single batched draft launch and extracts greedy or sampled Markov walks.
    bool draft_batch(const std::vector<sv::DraftReq>& reqs, std::vector<sv::DraftOut>& outs,
                     std::string& err) override {
        outs.assign(reqs.size(), sv::DraftOut{});
        if (reqs.empty()) return true;
        std::vector<std::pair<uint32_t, int32_t>> to_flush;
        to_flush.reserve(reqs.size());
        std::vector<size_t> ready;
        ready.reserve(reqs.size());
        for (size_t i = 0u; i < reqs.size(); ++i) {
            const sv::DraftReq& r = reqs[i];
            if (r.depth == 0u) continue;
            MtpSlot* s = crew_.mtp_slot(r.slot);
            if (s == nullptr) { skip("slot " + std::to_string(r.slot) + " has no DSpark state"); continue; }
            if (r.p < 0 || uint64_t(r.p) + ss::kMtpDraftRows > positions_) continue;
            to_flush.push_back({r.slot, r.p});
            ready.push_back(i);
        }
        if (ready.empty()) return true;
        if (!flush_batch(to_flush, err)) return false;

        // Fast single-slot path: reuse the 5-row draft plan directly with zero padding.
        if (ready.size() == 1u) {
            const size_t        idx = ready[0];
            const sv::DraftReq& r   = reqs[idx];
            MtpSlot*            s   = crew_.mtp_slot(r.slot);
            std::vector<int32_t> meta, list;
            std::string          why;
            if (!s->ring.draft_lists(r.p, ss::kMtpDraftRows, ss::kMtpListWidth, meta, list, &why)) return skip(why);
            if (!crew_.mtp_draft_topk_inplace(r.slot, r.p, r.anchor, meta, list, kWalkCandidates, err)) return false;
            s->ring.drafted(r.p, ss::kMtpDraftRows);
            sv::mtp::MarkovWalkResult wres;
            if (!ss::mtp_walk_topk_slice(cfg_, tables_.pairs(), crew_.mtp_topk_ref(), 0u, crew_.vocab(), r.anchor,
                                         r.depth, kWalkCandidates, r.shape, r.key, r.base_pos, wres, why)) {
                return skip(why);
            }
            outs[idx].tokens = std::move(wres.tokens);
            outs[idx].q_rows = std::move(wres.q_rows);
            return true;
        }

        const size_t max_slots_per_launch = std::max<size_t>(1u, ss::kMtpDraftBatchRows.back() / ss::kMtpDraftRows);
        std::vector<ss::MtpDraftItem> items;
        std::vector<size_t>           chunk_req_idx;
        std::vector<int32_t>          meta_all, list_all, meta_one, list_one;
        for (size_t off = 0u; off < ready.size(); off += max_slots_per_launch) {
            const size_t end = std::min(ready.size(), off + max_slots_per_launch);
            items.clear();
            chunk_req_idx.clear();
            meta_all.clear();
            list_all.clear();
            for (size_t j = off; j < end; ++j) {
                const size_t        idx = ready[j];
                const sv::DraftReq& r   = reqs[idx];
                MtpSlot*            s   = crew_.mtp_slot(r.slot);
                std::string         why;
                meta_one.clear();
                list_one.clear();
                if (!s->ring.draft_lists(r.p, ss::kMtpDraftRows, ss::kMtpListWidth, meta_one, list_one, &why)) {
                    skip(why);
                    continue;
                }
                items.push_back(ss::MtpDraftItem{r.slot, r.p, r.anchor, r.depth});
                chunk_req_idx.push_back(idx);
                meta_all.insert(meta_all.end(), meta_one.begin(), meta_one.end());
                list_all.insert(list_all.end(), list_one.begin(), list_one.end());
            }
            if (items.empty()) continue;
            if (items.size() == 1u) {
                const size_t        idx = chunk_req_idx[0];
                const sv::DraftReq& r   = reqs[idx];
                MtpSlot*            s   = crew_.mtp_slot(r.slot);
                if (!crew_.mtp_draft_topk_inplace(r.slot, r.p, r.anchor, meta_all, list_all, kWalkCandidates, err)) {
                    return false;
                }
                s->ring.drafted(r.p, ss::kMtpDraftRows);
                sv::mtp::MarkovWalkResult wres;
                std::string why;
                if (!ss::mtp_walk_topk_slice(cfg_, tables_.pairs(), crew_.mtp_topk_ref(), 0u, crew_.vocab(), r.anchor,
                                             r.depth, kWalkCandidates, r.shape, r.key, r.base_pos, wres, why)) {
                    skip(why);
                    continue;
                }
                outs[idx].tokens = std::move(wres.tokens);
                outs[idx].q_rows = std::move(wres.q_rows);
                continue;
            }
            if (!crew_.mtp_draft_batch_topk_inplace(items, meta_all, list_all, kWalkCandidates, err)) return false;
            for (size_t k = 0u; k < items.size(); ++k) {
                const size_t        idx = chunk_req_idx[k];
                const sv::DraftReq& r   = reqs[idx];
                MtpSlot*            s   = crew_.mtp_slot(r.slot);
                s->ring.drafted(r.p, ss::kMtpDraftRows);
                sv::mtp::MarkovWalkResult wres;
                std::string why;
                if (!ss::mtp_walk_topk_slice(cfg_, tables_.pairs(), crew_.mtp_topk_ref(),
                                             uint32_t(k) * ss::kMtpDraftRows, crew_.vocab(), r.anchor, r.depth,
                                             kWalkCandidates, r.shape, r.key, r.base_pos, wres, why)) {
                    skip(why);
                    continue;
                }
                outs[idx].tokens = std::move(wres.tokens);
                outs[idx].q_rows = std::move(wres.q_rows);
            }
        }
        return true;
    }

    // Batched multi-slot commit: applies ring rollback cuts per slot and flushes all kept tap rows in <=64-row launches.
    bool commit_batch(const std::vector<sv::CommitReq>& reqs, std::string& err) override {
        if (reqs.empty()) return true;
        std::vector<std::pair<uint32_t, int32_t>> to_flush;
        to_flush.reserve(reqs.size());
        for (const sv::CommitReq& r : reqs) {
            MtpSlot* s = crew_.mtp_slot(r.slot);
            if (s == nullptr || r.kept == 0u || r.p < 0) {
                skip("a commit of " + std::to_string(r.kept) + " rows");
                continue;
            }
            const dw::mtp::KvRollbackPlan cut = dw::mtp::compute_kv_rollback_plan(
                uint32_t(r.p), std::min(r.kept, ss::kMtpDraftRows), ss::kMtpDraftRows, s->ring.window(),
                s->ring.ring());
            if (!cut.valid) { skip(cut.error); continue; }
            s->ring.taken_back(cut);
            to_flush.push_back({r.slot, r.p + int32_t(r.kept)});
        }
        return flush_batch(to_flush, err);
    }

private:
    bool skip(const std::string& why) {
        if (!warned_) {
            std::fprintf(stderr, "[WARN] DSpark: no drafts (%s); later refusals are not logged\n", why.c_str());
        }
        warned_ = true;
        return true;
    }

    // Gathers uncommitted tap rows across all requested `{slot, end}` pairs and commits in <= 64-row batched launches.
    bool flush_batch(const std::vector<std::pair<uint32_t, int32_t>>& reqs, std::string& err) {
        if (reqs.empty()) return true;
        if (reqs.size() == 1u) {
            MtpSlot* s = crew_.mtp_slot(reqs[0].first);
            return s == nullptr ? true : flush(reqs[0].first, *s, reqs[0].second, err);
        }
        const uint32_t max_rows = ss::kMtpCommitRows.back();
        std::vector<ss::MtpCommitRow> all;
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
                    all.push_back(ss::MtpCommitRow{slot, pos, ptr});
                }
            }
        }
        if (all.empty()) return true;
        std::vector<ss::MtpCommitRow> chunk;
        for (size_t off = 0u; off < all.size(); off += max_rows) {
            const size_t end = std::min(all.size(), off + max_rows);
            chunk.assign(all.begin() + std::ptrdiff_t(off), all.begin() + std::ptrdiff_t(end));
            if (!crew_.mtp_commit_batch(chunk, err)) return false;
            for (const ss::MtpCommitRow& item : chunk) {
                if (MtpSlot* s = crew_.mtp_slot(item.slot)) s->ring.committed(item.position, 1u);
            }
        }
        return true;
    }

    // Every logged tap row of [end - window, end) the rings do not hold yet committed (dw::mtp_commit_runs: runs of
    // consecutive positions, each one launch of at most the largest commit plan).
    bool flush(uint32_t slot, MtpSlot& s, int32_t end, std::string& err) {
        std::vector<uint16_t> run;
        for (const auto& [first, n] : dw::mtp_commit_runs(s.ring, s.taps, end, ss::kMtpCommitRows.back())) {
            if (!s.taps.gather(first, n, run) || !crew_.mtp_commit(slot, first, n, run.data(), err)) {
                return (err = "DSpark commit of slot " + std::to_string(slot) + " at " + std::to_string(first) +
                              ": " + err,
                        false);
            }
            s.ring.committed(first, n);
        }
        return true;
    }

    Crew&              crew_;
    sv::mtp::MtpConfig cfg_;
    dw::MarkovTables   tables_;
    uint32_t           positions_ = 0u;
    bool               warned_    = false;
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

bool prewarm(Crew& crew, size_t vocab, std::string& err) {
    if (env_eq("BANZ_DSV41_PREWARM", "0")) return true;
    if (vocab == 0u) return (err = "the spec has no vocab to warm with", false);
    const auto         t0 = std::chrono::steady_clock::now();
    std::vector<float> logits;
    if (!crew.step(0, 0, true, logits, err) || !crew.reset(err)) return false;
    const auto bad = std::count_if(logits.begin(), logits.end(), [](float x) { return !std::isfinite(x); });
    if (bad > 0) return (err = std::to_string(bad) + " warm logits are not finite", false);
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::fprintf(stderr, "[INFO] prewarm: the one row bucket warmed in %.1f ms, KV reset\n", ms);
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
        scfg.concurrent_prefill_budget = f.prefill_budget;
    }
    scfg.shortest_remaining_prefill_first = !env_eq("BANZ_DSV41_SRPF", "0");
    {
        uint32_t pc = 0u;
        std::string pc_err;
        if (ss::prefill_chunk(pc, pc_err) && pc > 0u &&
            (scfg.solo_prefill_budget > pc || scfg.concurrent_prefill_budget > pc)) {
            scfg.max_slot_prefill_chunk = pc;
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
            loop.set_max_batch_rows(max_b);
        }
    }
    if (env_eq("BANZ_RUNNER_TIMING", "1")) {
        loop.set_on_timing([](const sv::RequestTiming& t) { print_timing(t); });
    }
    loop.set_speculation(spec);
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
    Flags          f;
    std::string    err;
    dw::EngramHost engram;
    ss::Config     cfg;
    size_t         vocab = 0u;
    sv::mtp::MtpConfig nextn;
    dw::MarkovTables   markov;
    if (!parse_flags(argc, argv, f, err) || !prepare(f, engram, cfg, vocab, err) || !parse_nextn(f, cfg, nextn, err) ||
        !load_drafter(f, cfg, markov, err)) {
        return refuse(wire, err);
    }
    wire.put("{\"event\":\"loading\"}");
    const bool batch_step = env_eq("BANZ_DSV41_BATCH_STEP", "1");
    Crew       crew(cfg, vocab, batch_step);
    if (!crew.start(err)) return refuse(wire, "setup: " + err);
    if (!prewarm(crew, vocab, err)) return refuse(wire, "prewarm: " + err);
    std::unique_ptr<CardDrafter> drafter;
    if (cfg.mtp) drafter = std::make_unique<CardDrafter>(crew, nextn, std::move(markov), cfg.positions);
    std::optional<sv::SpecDecoder> spec;
    if (drafter != nullptr) spec.emplace(crew, *drafter, nextn);
    sv::SpecDecoder* spec_on = spec.has_value() ? &*spec : nullptr;
    print_stats("ready");
    const uint32_t max_slots = sc::clamp_slots(f.max_seqs);
    const bool     proto_v2  = max_slots > 1u || env_eq("BANZ_DSV41_PROTO_V2", "1");
    wire.put(sv::format_ready(f.tp, max_slots, proto_v2));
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

